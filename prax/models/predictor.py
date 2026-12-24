"""Plan predictor: Qwen3.5-4B language model + flow-matching head (native-512 plan codec).

Generates a 512-d visual plan from text (`generate_latents`, T2V/T2I) or from a source
image/video + edit instruction (`generate_edit_latents`, editing/I2V).  Inference only.
"""

import math
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from transformers import AutoTokenizer

from .feature_utils import extract_teacher_visual_states
from .flow_matching import FlowMatchingHead, NativeLatentEncoder
from .qwen3_5 import Qwen3_5ForConditionalGeneration


class PraxPredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        pc = config.model.predictor

        self.tokenizer = AutoTokenizer.from_pretrained(
            pc.pretrained_model_path,
            trust_remote_code=True,
        )
        self.vit_bov_token = getattr(pc, "vit_bov_token", "<|vit_bov|>")
        self.vit_eov_token = getattr(pc, "vit_eov_token", "<|vit_eov|>")
        self.vit_patch_token = getattr(pc, "vit_patch_token", "<|vit_patch|>")
        self.vit_image_token = getattr(pc, "vit_image_token", "<|vit_image|>")
        self.vit_video_token = getattr(pc, "vit_video_token", "<|vit_video|>")
        self.vit_area_token = getattr(pc, "vit_area_token", "<|vit_area|>")
        self.special_tokens = [
            self.vit_bov_token, self.vit_eov_token, self.vit_patch_token,
            self.vit_image_token, self.vit_video_token, self.vit_area_token,
        ]
        self.tokenizer.add_special_tokens({"additional_special_tokens": self.special_tokens})
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            pc.pretrained_model_path,
            dtype=torch.bfloat16,
        )
        current_embed_size = self.language_model.embed_tokens.weight.shape[0]
        if len(self.tokenizer) > current_embed_size:
            self._resize_token_embeddings(len(self.tokenizer))

        self.model.model.visual.requires_grad_(False)

        self.use_raw_vit = bool(getattr(pc, "use_raw_vit", False))
        if self.use_raw_vit:
            self.vit_feature_dim = self.model.config.vision_config.hidden_size
        else:
            self.vit_feature_dim = self.model.config.vision_config.out_hidden_size
        self.hidden_size = self.model.config.text_config.hidden_size
        self.enable_thinking = bool(getattr(pc, "enable_thinking", False))

        self.vit_in_projector = nn.Linear(self.vit_feature_dim, self.hidden_size, bias=True)
        self.vit_out_projector = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

        self.native_latent_dim = int(getattr(pc, "native_latent_dim", 512))
        self.native_latent_hidden_dim = int(getattr(pc, "native_latent_hidden_dim", 1024))
        self.native_latent_encoder = NativeLatentEncoder(
            input_dim=self.vit_feature_dim,
            hidden_dim=self.native_latent_hidden_dim,
            latent_dim=self.native_latent_dim,
        )
        self.latent_in_projector = nn.Linear(self.native_latent_dim, self.hidden_size, bias=True)

        self.vit_head = FlowMatchingHead(
            input_dim=self.native_latent_dim,
            cond_dim=self.hidden_size,
            dim=int(getattr(pc, "fm_head_dim", 3072)),
            layers=int(getattr(pc, "fm_head_layers", 16)),
            mlp_ratio=float(getattr(pc, "fm_head_mlp_ratio", 1.0)),
            prediction_type=str(getattr(pc, "prediction_type", "x")),
            t_eps=float(getattr(pc, "fm_t_eps", 1e-3)),
        )

        stats = torch.load(pc.normalization_stat_path, map_location="cpu")
        self.register_buffer("latent_mean", stats["mean"].float().view(1, -1))
        self.register_buffer("latent_var", stats["var"].float().view(1, -1))
        self.norm_eps = 1e-5

        self.source_alignment = bool(getattr(pc, "source_alignment", False))
        if self.source_alignment:
            self.source_align = nn.Linear(self.native_latent_dim, self.hidden_size, bias=False)
            nn.init.zeros_(self.source_align.weight)

        self.cfg_scale = float(getattr(pc, "cfg_scale", 2.0))
        shift_cfg = getattr(pc, "fm_timesteps_shift", None)
        self.fm_timesteps_shift = float(shift_cfg) if shift_cfg is not None else None

        self.vit_bov_token_id = self.tokenizer.convert_tokens_to_ids(self.vit_bov_token)
        self.vit_eov_token_id = self.tokenizer.convert_tokens_to_ids(self.vit_eov_token)
        self.vit_patch_token_id = self.tokenizer.convert_tokens_to_ids(self.vit_patch_token)
        self.vit_image_token_id = self.tokenizer.convert_tokens_to_ids(self.vit_image_token)
        self.vit_video_token_id = self.tokenizer.convert_tokens_to_ids(self.vit_video_token)
        self.vit_area_token_id = self.tokenizer.convert_tokens_to_ids(self.vit_area_token)
        self.im_end_token_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def _resize_token_embeddings(self, new_num_tokens: int):
        old_embed = self.language_model.embed_tokens
        dtype = old_embed.weight.dtype
        new_embed = nn.Embedding(new_num_tokens, old_embed.embedding_dim, dtype=dtype)
        new_embed.weight.data[:old_embed.num_embeddings] = old_embed.weight.data
        self.language_model.embed_tokens = new_embed

        old_head = self.model.lm_head
        new_head = nn.Linear(
            old_head.in_features, new_num_tokens,
            bias=old_head.bias is not None, dtype=old_head.weight.dtype,
        )
        new_head.weight.data[:old_head.out_features] = old_head.weight.data
        if old_head.bias is not None:
            new_head.bias.data[:old_head.out_features] = old_head.bias.data
        self.model.lm_head = new_head

    @property
    def language_model(self):
        return self.model.model.language_model

    @property
    def embed_tokens(self):
        return self.model.model.language_model.embed_tokens

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def load_checkpoint(self, ckpt_dir: str):
        """Load `language_model.pth`, `vit_head.pth`, ... from `ckpt_dir`."""
        components = {
            "language_model": self.language_model,
            "lm_head_module": self.model.lm_head,
            "vit_in_projector": self.vit_in_projector,
            "vit_out_projector": self.vit_out_projector,
            "vit_head": self.vit_head,
            "native_latent_encoder": self.native_latent_encoder,
            "latent_in_projector": self.latent_in_projector,
        }
        if self.source_alignment:
            components["source_align"] = self.source_align
        required = {"language_model", "vit_out_projector", "vit_head", "source_align",
                    "native_latent_encoder", "latent_in_projector"}
        for name, module in components.items():
            path = os.path.join(ckpt_dir, f"{name}.pth")
            if not os.path.isfile(path):
                if name in required:
                    raise FileNotFoundError(f"Missing predictor weight: {path}")
                continue
            state = torch.load(path, map_location="cpu", weights_only=True)
            module.load_state_dict(state, strict=True)
            del state
        return self

    def _normalize_features(self, features_list: List[torch.Tensor]) -> List[torch.Tensor]:
        mean = self.latent_mean.to(dtype=features_list[0].dtype)
        std = (self.latent_var.to(dtype=features_list[0].dtype) + self.norm_eps).sqrt()
        return [(z - mean) / std for z in features_list]

    # ── Sequence building ────────────────────────────────────────────────

    @staticmethod
    def _get_prompt_from_predictor_input(predictor_input) -> str:
        if predictor_input is None:
            return ""
        if isinstance(predictor_input, str):
            return predictor_input
        if isinstance(predictor_input, dict):
            return str(predictor_input.get("prompt", ""))
        return str(predictor_input)

    def _tokenize_text(self, text: str) -> List[int]:
        return self.tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]

    def _build_chat_prefix(self, prompt: str) -> List[int]:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        result = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
            tokenize=True,
        )
        if isinstance(result, dict) or hasattr(result, "input_ids"):
            return list(result["input_ids"])
        return list(result)

    def _chat_prefix_with_source(self, prompt: str, source_input_ids) -> List[int]:
        """Chat prefix with the source's vision block before the prompt."""
        text_ids = self._build_chat_prefix(prompt)
        source_ids = [int(t) for t in source_input_ids]
        common = 0
        while common < min(len(text_ids), len(source_ids)) and text_ids[common] == source_ids[common]:
            common += 1
        vision_end_id = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        vision_end = max(i for i, t in enumerate(source_ids) if t == vision_end_id)
        return source_ids[:vision_end + 1] + text_ids[common:]

    def _source_plan_entries(self, source_inputs_list, predictor_inputs):
        entries = [None] * len(source_inputs_list)
        present = [i for i, inputs in enumerate(source_inputs_list)
                   if hasattr(inputs, "keys") and "input_ids" in inputs]
        if not present:
            return entries
        states_list, _ = extract_teacher_visual_states(
            self.model, [source_inputs_list[i] for i in present], device=self.device,
            output_dtype=self.dtype, use_raw_vit=self.use_raw_vit,
        )
        with torch.no_grad():
            latents = [self.native_latent_encoder(s) for s in self._normalize_features(states_list)]
        for i, states, latent in zip(present, states_list, latents):
            prompt = self._get_prompt_from_predictor_input(predictor_inputs[i])
            entries[i] = {
                "_prefix_ids": self._chat_prefix_with_source(
                    prompt, source_inputs_list[i]["input_ids"][0]
                ),
                "_features": states,
                "_latent": latent,
            }
        return entries

    def _source_condition(self, source_latents, lengths):
        """Flat [sum(lengths), hidden] FM-head condition offset from source plan latents."""
        if not self.source_alignment:
            return None
        weight = self.source_align.weight
        chunks = []
        for latent, length in zip(source_latents, lengths):
            if latent is None or latent.shape[0] != length:
                chunks.append(weight.new_zeros(length, weight.shape[0]))
            else:
                chunks.append(self.source_align(latent.to(weight.dtype)))
        return torch.cat(chunks, dim=0)

    def _plan_grid(self, teacher_metadata: Dict[str, object]):
        grid = teacher_metadata.get("grid")
        if grid is None:
            grid = str(teacher_metadata["area"]).split("x")
        t, h, w = (int(v) for v in grid)
        merge = int(self.model.config.vision_config.spatial_merge_size)
        return t, h // merge, w // merge

    def _build_sample_sequence(self, prompt: str, teacher_metadata: Dict[str, object], source_proc_out=None):
        area_ids = self._tokenize_text(str(teacher_metadata.get("area", "")))
        modality = str(teacher_metadata["modality"])
        modality_token_id = self.vit_video_token_id if modality == "video" else self.vit_image_token_id

        if source_proc_out is not None:
            chat_prefix_ids = source_proc_out["_prefix_ids"]
        else:
            chat_prefix_ids = self._build_chat_prefix(prompt)

        structure_ids = [
            self.vit_bov_token_id,
            modality_token_id,
            self.vit_area_token_id,
            *area_ids,
        ]
        patch_count = int(teacher_metadata["seq_len"])
        patch_ids = [self.vit_patch_token_id] * patch_count
        suffix_ids = [self.vit_eov_token_id, self.im_end_token_id]
        input_ids = chat_prefix_ids + structure_ids + patch_ids + suffix_ids

        patch_mask = [False] * len(input_ids)
        patch_start = len(chat_prefix_ids) + len(structure_ids)
        for i in range(patch_start, patch_start + patch_count):
            patch_mask[i] = True
        return {"input_ids": input_ids, "patch_mask": patch_mask}

    # ── Sampling ─────────────────────────────────────────────────────────

    def _group_noise_table(self, area: str, sequence_length: int, group_noise_correlation: Optional[float]):
        if group_noise_correlation is None:
            return None
        groups, height, width = self._plan_grid({"area": area})
        per_group = height * width
        if groups * per_group != sequence_length:
            raise ValueError(f"area {area} does not match {sequence_length} plan tokens")
        rho = float(group_noise_correlation)
        first = torch.randn(per_group, self.vit_head.input_dim, device=self.device)
        tables = [first] + [
            rho * first + math.sqrt(max(1.0 - rho * rho, 0.0)) * torch.randn_like(first)
            for _ in range(groups - 1)
        ]
        return torch.cat(tables, dim=0)

    @torch.no_grad()
    def generate_latents(
        self,
        prompt: str,
        sequence_length: int,
        modality: str = "video",
        area: str = "",
        cfg_scale: Optional[float] = None,
        num_sampling_steps: int = 20,
        timesteps_shift: Optional[float] = None,
        group_noise_correlation: Optional[float] = None,
    ):
        """Autoregressive plan sampling for generation (T2V / T2I)."""
        if sequence_length <= 0:
            raise ValueError("`sequence_length` must be positive.")
        if cfg_scale is None:
            cfg_scale = self.cfg_scale
        use_cfg = cfg_scale > 1.0
        if timesteps_shift is None:
            timesteps_shift = (math.sqrt(sequence_length) if self.fm_timesteps_shift is None
                               else self.fm_timesteps_shift)

        meta = {"modality": modality, "area": area, "seq_len": 0}
        prefix_seq = self._build_sample_sequence(prompt, meta)["input_ids"][:-2]
        prefix_ids = torch.tensor([prefix_seq], device=self.device, dtype=torch.long)
        prefix_embeds = self.embed_tokens(prefix_ids)
        prefix_out = self.language_model(
            input_ids=None, inputs_embeds=prefix_embeds, use_cache=True, output_hidden_states=True
        )
        cond_cache = prefix_out.past_key_values

        if use_cfg:
            uncond_seq = self._build_sample_sequence("", meta)["input_ids"][:-2]
            uncond_ids = torch.tensor([uncond_seq], device=self.device, dtype=torch.long)
            uncond_out = self.language_model(
                input_ids=None, inputs_embeds=self.embed_tokens(uncond_ids),
                use_cache=True, output_hidden_states=True,
            )
            uncond_cache = uncond_out.past_key_values

        noise_table = self._group_noise_table(area, sequence_length, group_noise_correlation)
        generated_features = []
        for step_idx in range(sequence_length):
            if step_idx == 0:
                cond_hs = prefix_out.last_hidden_state[:, -1:, :]
            else:
                step_embeds = self.latent_in_projector(
                    generated_features[-1].view(1, 1, -1).to(self.embed_tokens.weight.dtype)
                )
                step_out = self.language_model(
                    input_ids=None, inputs_embeds=step_embeds,
                    past_key_values=cond_cache, use_cache=True, output_hidden_states=True,
                )
                cond_cache = step_out.past_key_values
                cond_hs = step_out.last_hidden_state[:, -1:, :]
            cond_z = self.vit_out_projector(cond_hs.squeeze(1))
            condition = cond_z

            if use_cfg:
                if step_idx == 0:
                    uncond_hs = uncond_out.last_hidden_state[:, -1:, :]
                else:
                    u_embeds = self.latent_in_projector(
                        generated_features[-1].view(1, 1, -1).to(self.embed_tokens.weight.dtype)
                    )
                    u_out = self.language_model(
                        input_ids=None, inputs_embeds=u_embeds,
                        past_key_values=uncond_cache, use_cache=True, output_hidden_states=True,
                    )
                    uncond_cache = u_out.past_key_values
                    uncond_hs = u_out.last_hidden_state[:, -1:, :]
                uncond_z = self.vit_out_projector(uncond_hs.squeeze(1))
                condition = torch.cat([cond_z, uncond_z], dim=0)

            next_feature = self.vit_head.sample(
                condition=condition, cfg_scale=cfg_scale,
                noise=None if noise_table is None else noise_table[step_idx:step_idx + 1],
                num_sampling_steps=num_sampling_steps, timesteps_shift=timesteps_shift,
            )[0]
            generated_features.append(next_feature)
        return torch.stack(generated_features, dim=0)

    @torch.no_grad()
    def generate_edit_latents(
        self,
        prompt: str,
        source_inputs,
        sequence_length: int,
        modality: str = "video",
        area: str = "",
        source_scale: float = 1.5,
        instruction_scale: float = 4.0,
        num_sampling_steps: int = 20,
        timesteps_shift: Optional[float] = None,
        group_noise_correlation: Optional[float] = None,
        allow_unaligned_source: bool = False,
    ):
        """Autoregressive plan for an edit (image edit / video edit / I2V).

        Three branches -- full (source + instruction), source only, unconditional -- combined per
        FM step as  v = v_u + source_scale * (v_s - v_u) + instruction_scale * (v_f - v_s).
        """
        if timesteps_shift is None:
            timesteps_shift = (math.sqrt(sequence_length) if self.fm_timesteps_shift is None
                               else self.fm_timesteps_shift)
        meta = {"modality": modality, "area": area, "seq_len": 0}
        full_entry, = self._source_plan_entries([source_inputs], [prompt])
        source_entry, = self._source_plan_entries([source_inputs], [""])
        source_latent = full_entry["_latent"]
        if source_latent.shape[0] != sequence_length and not allow_unaligned_source:
            raise ValueError(f"source plan has {source_latent.shape[0]} tokens, target {sequence_length}")
        offset = self._source_condition([source_latent], [sequence_length])

        def prefill(entry, text):
            ids = self._build_sample_sequence(text, meta, source_proc_out=entry)["input_ids"][:-2]
            ids = torch.tensor([ids], device=self.device, dtype=torch.long)
            embeds = self.embed_tokens(ids).clone()
            if entry is not None:
                mask = ((ids[0] == self.model.config.image_token_id)
                        | (ids[0] == self.model.config.video_token_id))
                embeds[0, mask] = entry["_features"].to(embeds.dtype)
            out = self.language_model(
                input_ids=None, inputs_embeds=embeds, use_cache=True, output_hidden_states=True
            )
            return out.past_key_values, out.last_hidden_state[:, -1:, :]

        branches = [prefill(full_entry, prompt), prefill(source_entry, ""), prefill(None, "")]
        caches = [b[0] for b in branches]
        hidden = [b[1] for b in branches]

        noise_table = self._group_noise_table(area, sequence_length, group_noise_correlation)
        times = torch.linspace(0, 1, num_sampling_steps + 1, device=self.device, dtype=torch.float32)[:-1]
        times = times * timesteps_shift / (1.0 + (timesteps_shift - 1.0) * times)
        times = torch.cat([times, torch.ones(1, device=self.device)])
        generated = []
        for step in range(sequence_length):
            if step > 0:
                step_embeds = self.latent_in_projector(
                    generated[-1].view(1, 1, -1).to(self.embed_tokens.weight.dtype)
                )
                for k in range(3):
                    out = self.language_model(
                        input_ids=None, inputs_embeds=step_embeds, past_key_values=caches[k],
                        use_cache=True, output_hidden_states=True,
                    )
                    caches[k], hidden[k] = out.past_key_values, out.last_hidden_state[:, -1:, :]
            condition = self.vit_out_projector(torch.cat([h.squeeze(1) for h in hidden], dim=0))
            if offset is not None:
                condition = condition + torch.cat([
                    offset[step:step + 1], offset[step:step + 1], torch.zeros_like(offset[step:step + 1])
                ]).to(condition.dtype)
            x = (torch.randn(1, self.vit_head.input_dim, device=self.device) if noise_table is None
                 else noise_table[step:step + 1]).float()
            for current, following in zip(times[:-1], times[1:]):
                t = current.expand(3).to(condition.dtype)
                output = self.vit_head.net(x.expand(3, -1).to(condition.dtype), t, condition).float()
                v_full, v_source, v_uncond = self.vit_head._model_output_to_velocity(
                    output, x.expand(3, -1), current.expand(3)
                ).chunk(3)
                velocity = (v_uncond + source_scale * (v_source - v_uncond)
                            + instruction_scale * (v_full - v_source))
                x = (x - velocity * current) * (1 - following) + (x + velocity * (1 - current)) * following
            generated.append(x[0])
        return torch.stack(generated, dim=0)
