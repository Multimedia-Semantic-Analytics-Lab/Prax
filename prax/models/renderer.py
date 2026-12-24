"""Video renderer: Wan2.2-TI2V-5B DiT conditioned on T5 text + projected native-512 plan.

Supports text-to-video, image-to-video (first-frame reference tokens), image editing
(reference tokens) and video editing (per-position source path).  Inference only.
"""

import math
import os
from typing import List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers import AutoencoderKLWan, UniPCMultistepScheduler
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from diffusers.utils.torch_utils import randn_tensor
from diffusers.video_processor import VideoProcessor
from transformers import AutoTokenizer, UMT5EncoderModel
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

from .wan22 import WanTransformer3DModel


class VisualConditionProjector(nn.Module):
    def __init__(self, in_features: int, hidden_size: int):
        super().__init__()
        self.norm = Qwen3VLTextRMSNorm(in_features)
        self.linear_1 = nn.Linear(in_features, 4 * hidden_size, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.linear_2 = nn.Linear(4 * hidden_size, hidden_size, bias=True)

        nn.init.zeros_(self.linear_2.weight)
        if self.linear_2.bias is not None:
            nn.init.zeros_(self.linear_2.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.norm(hidden_states)
        hidden_states = self.linear_1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states


class PraxRenderer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.plan_time_rope = bool(getattr(config.model, "plan_time_rope", True))

        gen_cfg = config.model.gen
        gen_model_path = gen_cfg.pretrained_model_path

        self.gen_vae = AutoencoderKLWan.from_pretrained(
            gen_model_path, subfolder="vae", torch_dtype=torch.bfloat16
        )
        self.gen_vae.requires_grad_(False)

        self.gen_model = WanTransformer3DModel.from_pretrained(
            gen_model_path, subfolder="transformer", torch_dtype=torch.bfloat16
        )
        self.gen_model.requires_grad_(False)

        compressed_dim = int(getattr(config.model, "compressed_visual_condition_dim", 512))
        self.gen_model.compressed_visual_condition_projector = VisualConditionProjector(
            compressed_dim, self.gen_model.inner_dim
        ).to(device=self.gen_model.device, dtype=self.gen_model.dtype)

        # Video editing: per-position source path (constant scale, zero-init conv).
        patch_size = tuple(self.gen_model.config.patch_size)
        self.gen_model.source_patch_embedding = nn.Conv3d(
            self.gen_model.config.in_channels,
            self.gen_model.inner_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        nn.init.zeros_(self.gen_model.source_patch_embedding.weight)
        if self.gen_model.source_patch_embedding.bias is not None:
            nn.init.zeros_(self.gen_model.source_patch_embedding.bias)
        self.source_scale_mode = str(getattr(gen_cfg, "source_scale_mode", "sigma"))

        # Present in the checkpoint's `gen_model` state dict (legacy raw-ViT path); unused
        # at inference, which always conditions on projected native-512 plans.
        cond_hidden_size = int(getattr(getattr(config.model, "und", None), "cond_hidden_size", 2560))
        self.gen_model.visual_condition_projector = VisualConditionProjector(
            cond_hidden_size, self.gen_model.inner_dim
        ).to(device=self.gen_model.device, dtype=self.gen_model.dtype)
        self.gen_model.visual_condition_projector.requires_grad_(False)

        # Frozen UMT5-XXL text encoder for the renderer prompt.
        if os.path.isdir(gen_model_path):
            self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(gen_model_path, "tokenizer"))
            self.text_encoder = UMT5EncoderModel.from_pretrained(
                os.path.join(gen_model_path, "text_encoder"), torch_dtype=torch.bfloat16
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(gen_model_path, subfolder="tokenizer")
            self.text_encoder = UMT5EncoderModel.from_pretrained(
                gen_model_path, subfolder="text_encoder", torch_dtype=torch.bfloat16
            )
        self.text_encoder.requires_grad_(False)
        self.text_encoder_max_sequence_length = 512

        self.gen_scheduler = UniPCMultistepScheduler.from_pretrained(gen_model_path, subfolder="scheduler")
        self.vae_scale_factor_temporal = int(getattr(gen_cfg.vae, "scale_factor_temporal", 4))
        self.vae_scale_factor_spatial = int(getattr(gen_cfg.vae, "scale_factor_spatial", 16))
        self.gen_processor = VideoProcessor(vae_scale_factor=self.vae_scale_factor_spatial)

        self.base_timestep_shift = float(getattr(gen_cfg, "base_timestep_shift", 1.0))
        self.num_attn_token_base_shift = float(getattr(gen_cfg, "num_attn_token_base_shift", 64.0))
        self.timestep_shift_scale = float(getattr(gen_cfg, "timestep_shift_scale", 0.0))
        self.render_dtype = torch.bfloat16

    def load_checkpoint(self, ckpt_dir: str):
        path = os.path.join(ckpt_dir, "gen_model.pth")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing renderer weight: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        missing, unexpected = self.gen_model.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise ValueError(f"Incompatible renderer checkpoint: missing={missing[:5]} unexpected={unexpected[:5]}")
        del state
        return self

    # ── Plan / text conditioning ─────────────────────────────────────────

    def project_compressed_visual_latents(self, compressed_visual_latents: List[torch.Tensor]) -> List[torch.Tensor]:
        projector = self.gen_model.compressed_visual_condition_projector
        return [
            projector(latent.to(device=self.gen_model.device, dtype=self.gen_model.dtype))
            for latent in compressed_visual_latents
        ]

    def _concat_text_and_visual(
        self,
        t5_projected: torch.Tensor,
        visual_projected: List[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.LongTensor]:
        device = t5_projected.device
        dtype = t5_projected.dtype
        batch_size = t5_projected.shape[0]
        l_t5 = t5_projected.shape[1]
        inner_dim = t5_projected.shape[-1]

        vit_lens = [int(v.shape[0]) for v in visual_projected]
        max_vit_len = max(vit_lens) if vit_lens else 0
        total_len = l_t5 + max_vit_len

        combined = torch.zeros(batch_size, total_len, inner_dim, device=device, dtype=dtype)
        seq_lens = torch.zeros(batch_size, device=device, dtype=torch.long)
        for i in range(batch_size):
            combined[i, :l_t5] = t5_projected[i]
            v_len = vit_lens[i]
            if v_len > 0:
                combined[i, l_t5:l_t5 + v_len] = visual_projected[i].to(dtype=dtype)
            seq_lens[i] = l_t5 + v_len
        return combined, seq_lens

    def combine_projected_visual_latents(
        self,
        projected_visual_latents: List[torch.Tensor],
        text_condition_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.LongTensor]:
        return self._concat_text_and_visual(text_condition_states, projected_visual_latents)

    def _normalize_prompt(self, prompt: Optional[Union[str, Sequence]], default: str = ""):
        if prompt is None:
            return default
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, Sequence):
            if len(prompt) == 0:
                return default
            if len(prompt) == 1:
                return self._normalize_prompt(prompt[0], default=default)
            parts = [self._normalize_prompt(part).strip() for part in prompt]
            return " ".join(part for part in parts if part) or default
        return str(prompt)

    @torch.no_grad()
    def _get_prompt_embeds(self, prompts: List[str]) -> torch.Tensor:
        device = self.gen_model.device
        dtype = self.gen_model.dtype
        prompt = [prompt_clean(u) for u in prompts]
        batch_size = len(prompt)
        max_length = self.text_encoder_max_sequence_length
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()
        prompt_embeds = self.text_encoder(
            text_input_ids.to(device), mask.to(device)
        ).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        return torch.stack([
            torch.cat([u, u.new_zeros(max_length - u.size(0), u.size(1))]) for u in prompt_embeds
        ], dim=0)

    def _project_t5(self, prompt_embeds: torch.Tensor) -> torch.Tensor:
        return self.gen_model.condition_embedder.text_embedder(prompt_embeds)

    def encode_prompt(self, prompt: Union[str, Sequence]) -> torch.Tensor:
        return self._project_t5(self._get_prompt_embeds([self._normalize_prompt(prompt)]))

    # ── Source / reference latent encoding (via Wan VAE) ─────────────────

    @torch.no_grad()
    def get_latents(self, pixel_values: torch.Tensor):
        if pixel_values.dim() == 3:
            pixel_values = pixel_values.unsqueeze(1).unsqueeze(0)
        elif pixel_values.dim() == 4:
            pixel_values = pixel_values.unsqueeze(0)
        else:
            raise ValueError("pixel_values must be a 3 or 4 dim tensor")

        pixel_values = pixel_values.to(dtype=self.gen_vae.dtype)
        self.gen_vae.eval()
        posterior = self.gen_vae.encode(pixel_values).latent_dist
        latents = posterior.sample()
        latents_mean = torch.tensor(self.gen_vae.config.latents_mean).view(1, self.gen_vae.config.z_dim, 1, 1, 1).to(latents)
        latents_std = 1.0 / torch.tensor(self.gen_vae.config.latents_std).view(1, self.gen_vae.config.z_dim, 1, 1, 1).to(latents)
        latents = (latents - latents_mean) * latents_std
        return latents.to(dtype=self.gen_model.dtype)

    def build_source_latents(self, pixel_values: torch.Tensor):
        """Per-position source latents for video editing ([C, T, H, W] in [-1, 1])."""
        return self.get_latents(pixel_values)

    def build_ref_latents(self, pixel_values: torch.Tensor):
        """Reference-token latents for image editing / I2V first frame ([C, H, W] or [C, T, H, W])."""
        return [self.get_latents(pixel_values)]

    # ── Scheduler / sampling helpers ─────────────────────────────────────

    def prepare_latents(
        self, batch_size, num_channels_latents, height, width, num_frames,
        dtype, device, generator=None,
    ) -> torch.Tensor:
        num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
        shape = (
            batch_size,
            num_channels_latents,
            num_latent_frames,
            int(height) // self.vae_scale_factor_spatial,
            int(width) // self.vae_scale_factor_spatial,
        )
        return randn_tensor(shape, generator=generator, device=device, dtype=dtype)

    def _get_gen_attention_tokens(self, num_frames: int, height: int, width: int) -> int:
        patch_t, patch_h, patch_w = tuple(self.gen_model.config.patch_size)
        t_latent = (num_frames - 1) // self.vae_scale_factor_temporal + 1
        h_latent = int(height) // self.vae_scale_factor_spatial
        w_latent = int(width) // self.vae_scale_factor_spatial
        return (t_latent // patch_t) * (h_latent // patch_h) * (w_latent // patch_w)

    def get_dynamic_shift(self, num_attention_tokens: float) -> float:
        ratio = num_attention_tokens / self.num_attn_token_base_shift
        if ratio <= 0:
            return self.base_timestep_shift
        dynamic_shift = self.base_timestep_shift + math.log2(ratio) * self.timestep_shift_scale
        return max(self.base_timestep_shift, min(dynamic_shift, 8.0))

    def _set_scheduler_dynamic_shift(self, num_frames: int, height: int, width: int) -> float:
        num_tokens = self._get_gen_attention_tokens(num_frames, height, width)
        shift = self.get_dynamic_shift(float(num_tokens))
        self.gen_scheduler.register_to_config(flow_shift=shift)
        return shift

    def _query_latent_times(self, gen_shape_list, gen_seq_lens, total_lens) -> List[torch.Tensor]:
        p_t, p_h, p_w = self.gen_model.config.patch_size
        times = []
        for shape, gen_len, total_len in zip(gen_shape_list, gen_seq_lens, total_lens):
            per_frame = (shape[-2] // p_h) * (shape[-1] // p_w)
            t = torch.arange(shape[-3] // p_t).repeat_interleave(per_frame)
            assert t.numel() == gen_len, (t.numel(), gen_len)
            times.append(torch.cat([t, t.new_zeros(int(total_len) - int(gen_len))]))
        return times

    @staticmethod
    def _plan_latent_times(num_plan_tokens: int, num_latent_frames: int) -> torch.Tensor:
        if num_latent_frames <= 1 or num_plan_tokens < 3 or num_plan_tokens % 3:
            return torch.zeros(num_plan_tokens, dtype=torch.long)
        num_frames = 4 * (num_latent_frames - 1) + 1
        pixel = [round((num_frames - 1) * k / 4) for k in range(5)]
        latent = [(p + 3) // 4 for p in pixel]
        group_times = [latent[0], round((latent[1] + latent[2]) / 2), round((latent[3] + latent[4]) / 2)]
        return torch.tensor(group_times).repeat_interleave(num_plan_tokens // 3)

    def _plan_time_rope_cross_attn(self, attn, hidden_states, encoder_states, query_times, plan_times, text_len):
        """attn2 with Wan's temporal RoPE applied to the plan keys only."""
        query, key, value, _, key_img = attn.processor.get_qkv(attn, hidden_states, encoder_states)
        assert key_img is None, "plan_time_rope does not support image (I2V) cross-attention keys"
        rope = self.gen_model.rope
        t_dim = rope.t_dim
        freqs_cos_t = rope.freqs_cos[:, :t_dim]
        freqs_sin_t = rope.freqs_sin[:, :t_dim]

        def rotate(x, times):
            cos = freqs_cos_t[times.to(freqs_cos_t.device)].to(x.device, torch.float32)[None, None, :, 0::2]
            sin = freqs_sin_t[times.to(freqs_sin_t.device)].to(x.device, torch.float32)[None, None, :, 1::2]
            x_t = x[..., :t_dim].float()
            x1, x2 = x_t[..., 0::2], x_t[..., 1::2]
            out = torch.empty_like(x_t)
            out[..., 0::2] = x1 * cos - x2 * sin
            out[..., 1::2] = x1 * sin + x2 * cos
            return torch.cat([out.type_as(x), x[..., t_dim:]], dim=-1)

        k_text, k_plan = key[:, :, :text_len], key[:, :, text_len:]
        q2 = torch.cat([query, rotate(query, query_times)], dim=-1)
        k2 = torch.cat([
            torch.cat([k_text, torch.zeros_like(k_text)], dim=-1),
            torch.cat([torch.zeros_like(k_plan), rotate(k_plan, plan_times)], dim=-1),
        ], dim=2)
        out = F.scaled_dot_product_attention(q2, k2, value, scale=query.shape[-1] ** -0.5)
        out = out.transpose(1, 2).flatten(2, 3).type_as(query)
        out = attn.to_out[0](out)
        return attn.to_out[1](out)

    def _block_forward(
        self, gen_hidden_states, gen_block, gen_encoder_hidden_states, gen_encoder_seq_lens,
        gen_timestep_proj, gen_rotary_emb, gen_cu_seq_lens, query_times=None,
    ):
        gen_hidden_states = gen_block.forward_selfattn(
            gen_hidden_states, gen_timestep_proj, gen_rotary_emb, cu_seq_lens=gen_cu_seq_lens
        )
        norm_hidden_states = gen_block.norm2(gen_hidden_states.float()).type_as(gen_hidden_states)
        attn_output_list = []
        for sample_index in range(gen_encoder_hidden_states.shape[0]):
            start = int(gen_cu_seq_lens[sample_index])
            end = int(gen_cu_seq_lens[sample_index + 1])
            local_hidden_states = norm_hidden_states[:, start:end, :]
            local_encoder_len = int(gen_encoder_seq_lens[sample_index])
            local_encoder_states = gen_encoder_hidden_states[sample_index, :local_encoder_len].unsqueeze(0)
            text_len = self.text_encoder_max_sequence_length
            if query_times is not None and local_encoder_len > text_len:
                plan_times = self._plan_latent_times(
                    local_encoder_len - text_len, int(query_times[sample_index].max()) + 1
                )
                attn_output_list.append(self._plan_time_rope_cross_attn(
                    gen_block.attn2, local_hidden_states, local_encoder_states,
                    query_times[sample_index], plan_times, text_len,
                ))
                continue
            attn_output_list.append(gen_block.attn2(local_hidden_states, local_encoder_states, None, None))
        attn_output = torch.cat(attn_output_list, dim=1)
        return gen_block.forward_crossattn_later_layer(gen_hidden_states, attn_output, gen_timestep_proj)

    def forward(
        self,
        gen_hidden_states: List[torch.Tensor],
        gen_timestep: torch.LongTensor,
        gen_encoder_hidden_states: torch.Tensor,
        gen_encoder_seq_lens: Optional[torch.LongTensor] = None,
        source_hidden_states: Optional[List[torch.Tensor]] = None,
        source_scale: Optional[torch.Tensor] = None,
        ref_hidden_states: Optional[List[torch.Tensor]] = None,
    ):
        if source_scale is not None:
            if self.source_scale_mode == "constant":
                source_scale = torch.ones_like(source_scale)
            elif self.source_scale_mode == "sigma_floor":
                source_scale = source_scale.clamp_min(0.2)

        model_encoder_hidden_states = torch.zeros(
            gen_encoder_hidden_states.shape[0], 1, self.gen_model.config.text_dim,
            device=gen_encoder_hidden_states.device, dtype=gen_encoder_hidden_states.dtype,
        )
        (
            gen_hidden_states,
            _,
            gen_timestep_proj,
            gen_rotary_emb,
            gen_temb,
            gen_shape_list,
            gen_cu_seq_lens,
            _gen_sample_index,
            gen_seq_lens,
        ) = self.gen_model.forward_early_layers(
            hidden_states=gen_hidden_states,
            timestep=gen_timestep,
            encoder_hidden_states=model_encoder_hidden_states,
            source_hidden_states=source_hidden_states,
            source_scale=source_scale,
            ref_hidden_states=ref_hidden_states,
        )

        if gen_encoder_seq_lens is None:
            gen_encoder_seq_lens = torch.full(
                (gen_encoder_hidden_states.shape[0],),
                gen_encoder_hidden_states.shape[1],
                device=gen_encoder_hidden_states.device,
                dtype=torch.long,
            )
        query_times = None
        if self.plan_time_rope:
            total_lens = [int(gen_cu_seq_lens[i + 1]) - int(gen_cu_seq_lens[i])
                          for i in range(len(gen_cu_seq_lens) - 1)]
            query_times = self._query_latent_times(gen_shape_list, gen_seq_lens, total_lens)

        for gen_block in self.gen_model.blocks:
            gen_hidden_states = self._block_forward(
                gen_hidden_states, gen_block, gen_encoder_hidden_states, gen_encoder_seq_lens,
                gen_timestep_proj, gen_rotary_emb, gen_cu_seq_lens, query_times,
            )
        return self.gen_model.get_output(
            gen_hidden_states, gen_temb, gen_cu_seq_lens, gen_shape_list, gen_seq_lens
        )

    def forward_gen(
        self,
        gen_hidden_states: torch.Tensor,
        gen_timestep: torch.LongTensor,
        gen_encoder_hidden_states: torch.Tensor,
        gen_encoder_seq_lens: Optional[torch.LongTensor] = None,
        source_hidden_states: Optional[torch.Tensor] = None,
        source_scale: Optional[torch.Tensor] = None,
        ref_hidden_states: Optional[List[torch.Tensor]] = None,
    ):
        outputs = self.forward(
            gen_hidden_states=[gen_hidden_states],
            gen_timestep=gen_timestep,
            gen_encoder_hidden_states=gen_encoder_hidden_states,
            gen_encoder_seq_lens=gen_encoder_seq_lens,
            source_hidden_states=[source_hidden_states] if source_hidden_states is not None else None,
            source_scale=source_scale,
            ref_hidden_states=[ref_hidden_states] if ref_hidden_states is not None else None,
        )
        return outputs[0]

    @torch.no_grad()
    def render(
        self,
        t5_projected: torch.Tensor,
        plan_tokens: torch.Tensor,
        negative_prompt: str,
        text_scale: float = 5.0,
        plan_scale: float = 1.0,
        height: int = 480,
        width: int = 832,
        num_frames: int = 121,
        num_inference_steps: int = 20,
        generator: Optional[torch.Generator] = None,
        source_latents: Optional[torch.Tensor] = None,
        ref_latents: Optional[List[torch.Tensor]] = None,
    ):
        """Sample latents and decode to frames (np.uint8 array [T, H, W, 3], 0-255).

        Decoupled guidance: v = v_u + s_text * (v_text - v_u) + s_plan * (v_full - v_text);
        `plan_scale == text_scale` reduces to standard CFG on (text + plan).
        """
        device = self.gen_model.device
        empty = t5_projected.new_zeros(0, t5_projected.shape[-1])
        full, full_lens = self.combine_projected_visual_latents([plan_tokens], text_condition_states=t5_projected)
        text_states, text_lens = self.combine_projected_visual_latents([empty], text_condition_states=t5_projected)
        negative = self._project_t5(self._get_prompt_embeds([negative_prompt]))
        uncond, uncond_lens = self._concat_text_and_visual(negative, [negative.new_zeros(1, negative.shape[-1])])

        latents = self.prepare_latents(
            batch_size=1,
            num_channels_latents=self.gen_model.config.in_channels,
            height=height,
            width=width,
            num_frames=num_frames,
            dtype=self.render_dtype,
            device=device,
            generator=generator,
        )
        self._set_scheduler_dynamic_shift(num_frames, height, width)
        self.gen_scheduler.set_timesteps(num_inference_steps, device=device)
        for timestep in self.gen_scheduler.timesteps:
            model_input = self.gen_scheduler.scale_model_input(latents, timestep)
            source_scale = (timestep.float() / self.gen_scheduler.config.num_train_timesteps).expand(1).to(device)

            def velocity(states, lens):
                return self.forward_gen(
                    gen_hidden_states=model_input,
                    gen_timestep=timestep.expand(model_input.shape[0]),
                    gen_encoder_hidden_states=states,
                    gen_encoder_seq_lens=lens,
                    source_hidden_states=source_latents,
                    source_scale=source_scale,
                    ref_hidden_states=ref_latents,
                )

            v_uncond, v_full = velocity(uncond, uncond_lens), velocity(full, full_lens)
            if plan_scale == text_scale:
                prediction = v_uncond + text_scale * (v_full - v_uncond)
            else:
                v_text = velocity(text_states, text_lens)
                prediction = v_uncond + text_scale * (v_text - v_uncond) + plan_scale * (v_full - v_text)
            latents = self.gen_scheduler.step(prediction, timestep, latents, return_dict=False)[0]

        latents = latents.to(self.gen_vae.dtype)
        shape = (1, self.gen_vae.config.z_dim, 1, 1, 1)
        mean = torch.tensor(self.gen_vae.config.latents_mean).view(shape).to(latents)
        std = 1.0 / torch.tensor(self.gen_vae.config.latents_std).view(shape).to(latents)
        video = self.gen_vae.decode(latents / std + mean, return_dict=False)[0]
        return self.gen_processor.postprocess_video(video, output_type="np")[0]
