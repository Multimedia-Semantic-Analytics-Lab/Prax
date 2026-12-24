# Modified from diffusers(https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_wan.py)

import math
from typing import Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers.configuration_utils import register_to_config
from diffusers.utils import logging
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import get_1d_rotary_pos_embed
from diffusers.models.normalization import FP32LayerNorm
from diffusers.models.transformers.transformer_wan import (
    WanAttention,
    WanRotaryPosEmbed,
    WanTimeTextImageEmbedding,
    WanAttnProcessor,
    WanTransformerBlock,
    WanTransformer3DModel,
    _get_qkv_projections,
)


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class FP32Conv3d(nn.Conv3d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        y = F.conv3d(
            x.float(),
            self.weight.float(),  # cast weights to fp32 for compute
            None if self.bias is None else self.bias.float(),
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return y.to(orig_dtype)  # hand bf16/whatever back to the rest of the graph


class WanAttnProcessor(WanAttnProcessor):
    _attention_backend = None

    def __init__(self):
        super().__init__()

        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "WanAttnProcessor requires PyTorch 2.0. To use it, please upgrade PyTorch to version 2.0 or higher."
            )

    def get_q(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        query = attn.to_q(hidden_states)
        query = attn.norm_q(query)
        query = query.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:

            def apply_rotary_emb(
                hidden_states: torch.Tensor,
                freqs_cos: torch.Tensor,
                freqs_sin: torch.Tensor,
            ):
                x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
                cos = freqs_cos[..., 0::2]
                sin = freqs_sin[..., 1::2]
                out = torch.empty_like(hidden_states)
                out[..., 0::2] = x1 * cos - x2 * sin
                out[..., 1::2] = x1 * sin + x2 * cos
                return out.type_as(hidden_states)

            query = apply_rotary_emb(query, *rotary_emb)

        # [B, L, Num_heads, Head_dims] -> [B, Num_heads, L, Head_dims]
        query = query.transpose(1, 2)

        return query
    
    def get_qkv(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            # 512 is the context length of the text encoder, hardcoded for now
            image_context_length = encoder_hidden_states.shape[1] - 512
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        query, key, value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:

            def apply_rotary_emb(
                hidden_states: torch.Tensor,
                freqs_cos: torch.Tensor,
                freqs_sin: torch.Tensor,
            ):
                x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
                cos = freqs_cos[..., 0::2]
                sin = freqs_sin[..., 1::2]
                out = torch.empty_like(hidden_states)
                out[..., 0::2] = x1 * cos - x2 * sin
                out[..., 1::2] = x1 * sin + x2 * cos
                return out.type_as(hidden_states)

            query = apply_rotary_emb(query, *rotary_emb)
            key = apply_rotary_emb(key, *rotary_emb)

        # [B, L, Num_heads, Head_dims] -> [B, Num_heads, L, Head_dims]
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        return query, key, value, encoder_hidden_states, encoder_hidden_states_img


class WanTransformerBlock(WanTransformerBlock):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: Optional[int] = None,
    ):
        super().__init__(
            dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps, added_kv_proj_dim
        )

        self.dim = dim
        self.num_heads = num_heads
        self.eps = eps

        # 1. Self-attention
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            cross_attention_dim_head=None,
            processor=WanAttnProcessor(),
        )

        # 2. Cross-attention
        self.attn2 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            added_kv_proj_dim=added_kv_proj_dim,
            cross_attention_dim_head=dim // num_heads,
            processor=WanAttnProcessor(),
        )
        self.norm2 = (
            FP32LayerNorm(dim, eps, elementwise_affine=True)
            if cross_attn_norm
            else nn.Identity()
        )

        # 3. Feed-forward
        self.ffn = FeedForward(dim, inner_dim=ffn_dim, activation_fn="gelu-approximate")
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def get_qkv(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: torch.Tensor,
    ):
        if temb.ndim == 4:
            # temb: batch_size, seq_len, 6, inner_dim (wan2.2 ti2v)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table.unsqueeze(0) + temb.float()
            ).chunk(6, dim=2)
            # batch_size, seq_len, 1, inner_dim
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            c_shift_msa = c_shift_msa.squeeze(2)
            c_scale_msa = c_scale_msa.squeeze(2)
            c_gate_msa = c_gate_msa.squeeze(2)
        else:
            # temb: batch_size, 6, inner_dim (wan2.1/wan2.2 14B)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table + temb.float()
            ).chunk(6, dim=1)

        # Self-attention
        norm_hidden_states = (
            self.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa
        ).type_as(hidden_states)    

        query, key, value, _, _ = self.attn1.processor.get_qkv(
            self.attn1, norm_hidden_states, None, rotary_emb
        )

        return query, key, value

    def forward_selfattn(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: torch.Tensor,
        cu_seq_lens: list = None,
    ) -> torch.Tensor:
        if temb.ndim == 4:
            # temb: batch_size, seq_len, 6, inner_dim (wan2.2 ti2v)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table.unsqueeze(0) + temb.float()
            ).chunk(6, dim=2)
            # batch_size, seq_len, 1, inner_dim
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            c_shift_msa = c_shift_msa.squeeze(2)
            c_scale_msa = c_scale_msa.squeeze(2)
            c_gate_msa = c_gate_msa.squeeze(2)
        else:
            # temb: batch_size, 6, inner_dim (wan2.1/wan2.2 14B)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table + temb.float()
            ).chunk(6, dim=1)

        norm_hidden_states = (self.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(hidden_states)

        if cu_seq_lens is not None and len(cu_seq_lens) > 2:
            attn_outputs =[]
            for i in range(len(cu_seq_lens) - 1):
                start = int(cu_seq_lens[i])
                end = int(cu_seq_lens[i + 1])

                sample_norm_hidden = norm_hidden_states[:, start:end, :]

                if isinstance(rotary_emb, (list, tuple)):
                    sample_rotary = [r[:, start:end, ...] if r is not None else None for r in rotary_emb]
                elif rotary_emb is not None:
                    sample_rotary = rotary_emb[:, start:end, ...]
                else:
                    sample_rotary = None
                sample_attn_output = self.attn1(sample_norm_hidden, None, None, sample_rotary)
                attn_outputs.append(sample_attn_output)

            attn_output = torch.cat(attn_outputs, dim=1)
        else:
            attn_output = self.attn1(norm_hidden_states, None, None, rotary_emb)

        hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)
        
        return hidden_states

    def forward_later_layer(
        self,
        hidden_states: torch.Tensor,
        attn_output: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        gen_cu_seq_lens = None,
    ):
        if temb.ndim == 4:
            # temb: batch_size, seq_len, 6, inner_dim (wan2.2 ti2v)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table.unsqueeze(0) + temb.float()
            ).chunk(6, dim=2)
            # batch_size, seq_len, 1, inner_dim
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            c_shift_msa = c_shift_msa.squeeze(2)
            c_scale_msa = c_scale_msa.squeeze(2)
            c_gate_msa = c_gate_msa.squeeze(2)
        else:
            # temb: batch_size, 6, inner_dim (wan2.1/wan2.2 14B)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table + temb.float()
            ).chunk(6, dim=1)

        hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(
            hidden_states
        )

        # Cross-attention
        norm_hidden_states = self.norm2(hidden_states.float()).type_as(hidden_states)

        if gen_cu_seq_lens != None:
            attn_output_list = []
            for index in range(encoder_hidden_states.shape[0]):
                local_norm_hidden_states = norm_hidden_states[:, gen_cu_seq_lens[index]: gen_cu_seq_lens[index+1], :]
                attn_output_list.append(self.attn2(local_norm_hidden_states, encoder_hidden_states[index].unsqueeze(0), None, None))

            attn_output = torch.cat(attn_output_list, dim=1)
        else:
            attn_output = self.attn2(norm_hidden_states, encoder_hidden_states, None, None)

        hidden_states = hidden_states + attn_output

        # Feed-forward
        norm_hidden_states = (
            self.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa
        ).type_as(hidden_states)
        ff_output = self.ffn(norm_hidden_states)
        hidden_states = (
            hidden_states.float() + ff_output.float() * c_gate_msa
        ).type_as(hidden_states)

        return hidden_states

    def forward_crossattn_later_layer(
        self,
        hidden_states: torch.Tensor,
        attn_output: torch.Tensor,
        temb: torch.Tensor,
    ):
        if temb.ndim == 4:
            # temb: batch_size, seq_len, 6, inner_dim (wan2.2 ti2v)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table.unsqueeze(0) + temb.float()
            ).chunk(6, dim=2)
            # batch_size, seq_len, 1, inner_dim
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            c_shift_msa = c_shift_msa.squeeze(2)
            c_scale_msa = c_scale_msa.squeeze(2)
            c_gate_msa = c_gate_msa.squeeze(2)
        else:
            # temb: batch_size, 6, inner_dim (wan2.1/wan2.2 14B)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table + temb.float()
            ).chunk(6, dim=1)

        hidden_states = hidden_states + attn_output

        # Feed-forward
        norm_hidden_states = (self.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(hidden_states)
        ff_output = self.ffn(norm_hidden_states)
        hidden_states = (
            hidden_states.float() + ff_output.float() * c_gate_msa
        ).type_as(hidden_states)

        return hidden_states


class WanTransformer3DModel(WanTransformer3DModel):
    r"""
    A Transformer model for video-like data used in the Wan model.

    Args:
        patch_size (`Tuple[int]`, defaults to `(1, 2, 2)`):
            3D patch dimensions for video embedding (t_patch, h_patch, w_patch).
        num_attention_heads (`int`, defaults to `40`):
            Fixed length for text embeddings.
        attention_head_dim (`int`, defaults to `128`):
            The number of channels in each head.
        in_channels (`int`, defaults to `16`):
            The number of channels in the input.
        out_channels (`int`, defaults to `16`):
            The number of channels in the output.
        text_dim (`int`, defaults to `512`):
            Input dimension for text embeddings.
        freq_dim (`int`, defaults to `256`):
            Dimension for sinusoidal time embeddings.
        ffn_dim (`int`, defaults to `13824`):
            Intermediate dimension in feed-forward network.
        num_layers (`int`, defaults to `40`):
            The number of layers of transformer blocks to use.
        window_size (`Tuple[int]`, defaults to `(-1, -1)`):
            Window size for local attention (-1 indicates global attention).
        cross_attn_norm (`bool`, defaults to `True`):
            Enable cross-attention normalization.
        qk_norm (`bool`, defaults to `True`):
            Enable query/key normalization.
        eps (`float`, defaults to `1e-6`):
            Epsilon value for normalization layers.
        add_img_emb (`bool`, defaults to `False`):
            Whether to use img_emb.
        added_kv_proj_dim (`int`, *optional*, defaults to `None`):
            The number of channels to use for the added key and value projections. If `None`, no projection is used.
    """

    _supports_gradient_checkpointing = True
    _skip_layerwise_casting_patterns = ["patch_embedding", "condition_embedder", "norm"]
    _no_split_modules = ["WanTransformerBlock"]
    _keep_in_fp32_modules = [
        "time_embedder",
        "scale_shift_table",
        "norm1",
        "norm2",
        "norm3",
    ]
    _keys_to_ignore_on_load_unexpected = ["norm_added_q"]
    _repeated_blocks = ["WanTransformerBlock"]

    @register_to_config
    def __init__(
        self,
        patch_size: Tuple[int] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 16,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        qk_norm: Optional[str] = "rms_norm_across_heads",
        eps: float = 1e-6,
        image_dim: Optional[int] = None,
        added_kv_proj_dim: Optional[int] = None,
        rope_max_seq_len: int = 1024,
        pos_embed_seq_len: Optional[int] = None,
    ):
        super().__init__(
            patch_size,
            num_attention_heads,
            attention_head_dim,
            in_channels,
            out_channels,
            text_dim,
            freq_dim,
            ffn_dim,
            num_layers,
            cross_attn_norm,
            qk_norm,
            eps,
            image_dim,
            added_kv_proj_dim,
            rope_max_seq_len,
            pos_embed_seq_len,
        )

        inner_dim = num_attention_heads * attention_head_dim
        out_channels = out_channels or in_channels
        self.in_channels = in_channels
        self.ffn_dim = ffn_dim
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.attention_head_dim = attention_head_dim
        self.num_attention_heads = num_attention_heads
        self.eps = eps
        self.added_kv_proj_dim = added_kv_proj_dim
        self.num_layers = num_layers
        self.inner_dim = inner_dim

        # 1. Patch & position embedding
        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size, rope_max_seq_len)
        self.patch_embedding = nn.Conv3d(
            in_channels, inner_dim, kernel_size=patch_size, stride=patch_size
        )

        # 2. Condition embeddings
        # image_embedding_dim=1280 for I2V model
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            image_embed_dim=image_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )

        # 3. Transformer blocks
        self.blocks = nn.ModuleList(
            [
                WanTransformerBlock(
                    inner_dim,
                    ffn_dim,
                    num_attention_heads,
                    qk_norm,
                    cross_attn_norm,
                    eps,
                    added_kv_proj_dim,
                )
                for _ in range(num_layers)
            ]
        )

        # 4. Output norm & projection
        self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim, out_channels * math.prod(patch_size))
        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 2, inner_dim) / inner_dim**0.5
        )

        self.gradient_checkpointing = True

    def compute_ref_rotary_emb(
        self,
        ref_shape: Tuple[int, ...],
        time_offset: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 3D RoPE for a ref latent with a custom (typically negative) time offset.

        The spatial (H, W) dimensions use normal indices starting from 0, while
        the temporal dimension uses a constant ``time_offset`` for every frame
        so that all ref frames share the same temporal position embedding.

        Args:
            ref_shape: ``(B, C, T, H, W)`` – shape of the ref latent tensor.
            time_offset: Temporal position index assigned to *every* frame of
                this ref (e.g. ``-10``, ``-20``, …).
            device: Device on which to create the tensors.
        """
        _, _, num_frames, height, width = ref_shape
        p_t, p_h, p_w = self.config.patch_size
        ppf = num_frames // p_t
        pph = height // p_h
        ppw = width // p_w

        rope_module = self.rope
        freqs_dtype = torch.float64

        # --- temporal dimension: all frames share the same time_offset ---
        time_pos = np.array([time_offset] * ppf, dtype=np.float64)
        freq_cos_t, freq_sin_t = get_1d_rotary_pos_embed(
            rope_module.t_dim, time_pos, theta=10000.0,
            use_real=True, repeat_interleave_real=True, freqs_dtype=freqs_dtype,
        )

        # --- spatial dimensions: normal indices [0, 1, …] ---
        split_sizes = [rope_module.t_dim, rope_module.h_dim, rope_module.w_dim]
        precomputed_cos = rope_module.freqs_cos.split(split_sizes, dim=1)
        precomputed_sin = rope_module.freqs_sin.split(split_sizes, dim=1)

        freq_cos_h = precomputed_cos[1][:pph]
        freq_sin_h = precomputed_sin[1][:pph]
        freq_cos_w = precomputed_cos[2][:ppw]
        freq_sin_w = precomputed_sin[2][:ppw]

        # Broadcast to (ppf, pph, ppw, dim_*)
        freq_cos_t = freq_cos_t.to(device).view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freq_cos_h = freq_cos_h.to(device).view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freq_cos_w = freq_cos_w.to(device).view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)

        freq_sin_t = freq_sin_t.to(device).view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freq_sin_h = freq_sin_h.to(device).view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freq_sin_w = freq_sin_w.to(device).view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)

        freqs_cos = torch.cat([freq_cos_t, freq_cos_h, freq_cos_w], dim=-1).reshape(1, ppf * pph * ppw, 1, -1)
        freqs_sin = torch.cat([freq_sin_t, freq_sin_h, freq_sin_w], dim=-1).reshape(1, ppf * pph * ppw, 1, -1)

        return freqs_cos, freqs_sin

    def forward_early_layers(
        self,
        hidden_states: List[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        source_hidden_states: Optional[List[torch.Tensor]] = None,
        source_scale: Optional[torch.Tensor] = None,  # Sigma value for timestep scaling
        ref_hidden_states: Optional[List[torch.Tensor]] = None,  # List of ref latents (not noised), same index as hidden_states
    ):
        hidden_states_list = []
        shape_list = []
        rotary_emb_cos = []
        rotary_emb_sin = []
        cu_seq_lens = [0] # The split index of sequence
        sample_index = [] # The sample index of image/video
        seq_lens = []     # 记录每个样本展平后的序列长度（含 ref 的总长度）
        gen_seq_lens = [] # 记录每个样本原始 hidden_state 的长度（不含 ref，用于只对这部分计算 loss）

        for index, hidden_state in enumerate(hidden_states):
            if hidden_state != None:
                shape = hidden_state.shape

                hidden_state = self.patch_embedding(hidden_state)
                hidden_state = hidden_state.flatten(2).transpose(1, 2) # [1, l, c]

                # Add source video conditioning with learnable gate
                if (source_hidden_states is not None and source_hidden_states[index] is not None and source_scale is not None and hasattr(self, 'source_patch_embedding')):
                    source_input = source_hidden_states[index]
                    source_encoded = self.source_patch_embedding(source_input)
                    source_encoded = source_encoded.flatten(2).transpose(1, 2)  # [1, l, c]
                    hidden_state = hidden_state + source_encoded * source_scale[index]

                # Record original hidden_state length (for loss computation)
                original_seq_len = hidden_state.shape[1]
                gen_seq_lens.append(original_seq_len)

                # Compute rotary_emb for the original hidden_state
                fake_tensor = torch.empty(shape, device=hidden_state.device, dtype=hidden_state.dtype)
                rotary_emb = self.rope(fake_tensor)

                # Concat ref_hidden_states (not noised) after the main hidden_state.
                # Each ref gets a negative temporal position index to distinguish
                # it from the generated video: -10, -20, -30, … for the 1st,
                # 2nd, 3rd ref respectively.
                if (ref_hidden_states is not None and ref_hidden_states[index] is not None):
                    ref_list = ref_hidden_states[index]
                    for ref_idx, ref_input in enumerate(ref_list):
                        ref_encoded = self.patch_embedding(ref_input)
                        ref_encoded = ref_encoded.flatten(2).transpose(1, 2)  # [1, l_ref, c]
                        hidden_state = torch.cat([hidden_state, ref_encoded], dim=1)

                        # Compute rotary_emb with negative temporal offset for this ref
                        ref_time_offset = -10 * (ref_idx + 1)
                        ref_rotary_emb = self.compute_ref_rotary_emb(
                            ref_shape=ref_input.shape,
                            time_offset=ref_time_offset,
                            device=hidden_state.device,
                        )
                        rotary_emb = (
                            torch.cat([rotary_emb[0], ref_rotary_emb[0]], dim=1),
                            torch.cat([rotary_emb[1], ref_rotary_emb[1]], dim=1),
                        )

                hidden_states_list.append(hidden_state)
                rotary_emb_cos.append(rotary_emb[0])
                rotary_emb_sin.append(rotary_emb[1])
                cu_seq_lens.append(cu_seq_lens[-1] + hidden_state.shape[1])
                sample_index.append(index)
                shape_list.append(shape)
                seq_lens.append(hidden_state.shape[1])

        hidden_states = torch.cat(hidden_states_list, dim = 1) # [1, sum(L), c]
        rotary_emb_cos = torch.cat(rotary_emb_cos, dim = 1)
        rotary_emb_sin = torch.cat(rotary_emb_sin, dim = 1)
        rotary_emb = (rotary_emb_cos, rotary_emb_sin)

        # timestep shape: batch_size, or batch_size, seq_len (wan 2.2 ti2v)
        if timestep.ndim == 2:
            ts_seq_len = timestep.shape[1]
            timestep = timestep.flatten()  # batch_size * seq_len
        else:
            ts_seq_len = None

        temb, timestep_proj, encoder_hidden_states, _ = (
            self.condition_embedder(
                timestep,
                encoder_hidden_states,
                timestep_seq_len=ts_seq_len,
            )
        )
        if ts_seq_len is not None:
            # batch_size, seq_len, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            # batch_size, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        num_valid_samples = len(seq_lens)
        if timestep_proj.shape[0] == num_valid_samples and num_valid_samples > 0:
            expanded_timestep_proj = []
            expanded_temb = []
            for i, length in enumerate(seq_lens):
                gen_len = gen_seq_lens[i]
                ref_len = length - gen_len
                if ts_seq_len is None:
                    # Expand timestep_proj for the original gen tokens
                    expanded_timestep_proj.append(timestep_proj[i : i + 1].expand(gen_len, -1, -1))
                    if temb is not None:
                        expanded_temb.append(temb[i : i + 1].expand(gen_len, -1))
                    # Zero out timestep embedding for ref tokens
                    if ref_len > 0:
                        expanded_timestep_proj.append(torch.zeros(ref_len, timestep_proj.shape[1], timestep_proj.shape[2], device=timestep_proj.device, dtype=timestep_proj.dtype))
                        if temb is not None:
                            expanded_temb.append(torch.zeros(ref_len, temb.shape[1], device=temb.device, dtype=temb.dtype))
                else:
                    expanded_timestep_proj.append(timestep_proj[i])
                    if temb is not None:
                        expanded_temb.append(temb[i])
            
            if ts_seq_len is None:
                timestep_proj = torch.cat(expanded_timestep_proj, dim=0).unsqueeze(0) 
                if temb is not None:
                    temb = torch.cat(expanded_temb, dim=0).unsqueeze(0) 
            else:
                timestep_proj = torch.cat(expanded_timestep_proj, dim=0).unsqueeze(0)
                if temb is not None:
                    temb = torch.cat(expanded_temb, dim=0).unsqueeze(0)

        return (
            hidden_states,
            encoder_hidden_states,
            timestep_proj,
            rotary_emb,
            temb,
            shape_list,
            cu_seq_lens,
            sample_index,
            gen_seq_lens,
        )

    def get_output(self, hidden_states: torch.Tensor, temb: torch.Tensor, cu_seq_lens, shape, gen_seq_lens=None):
        """
        Args:
            gen_seq_lens: List[int], optional. The original hidden_state length per sample (excluding ref tokens).
                          When provided, only the first gen_seq_lens[i] tokens of each sample are used for output
                          projection (ref tokens are discarded). If None, uses full cu_seq_lens range.
        """
        output_list = []

        for index in range(len(cu_seq_lens) - 1):
            start_idx = cu_seq_lens[index]
            # Only take the original hidden_state tokens (exclude ref tokens) for output
            if gen_seq_lens is not None:
                end_idx = cu_seq_lens[index] + gen_seq_lens[index]
            else:
                end_idx = cu_seq_lens[index + 1]
            hidden_state = hidden_states[:, start_idx:end_idx, :]
            
            if temb.ndim == 3 and temb.shape[1] == hidden_states.shape[1]:
                sample_temb = temb[:, start_idx:end_idx, :]
            elif temb.ndim == 2 and temb.shape[0] > 1:
                # 兜底：如果未被展平且具有 Batch Size
                sample_temb = temb[index:index+1]
            else:
                sample_temb = temb

            batch_size, num_channels, num_frames, height, width = shape[index]
            p_t, p_h, p_w = self.config.patch_size
            post_patch_num_frames = num_frames // p_t
            post_patch_height = height // p_h
            post_patch_width = width // p_w

            # 使用 sample_temb 计算当前样本的 shift 和 scale
            if sample_temb.ndim == 3:
                # batch_size, seq_len, inner_dim
                shift, scale = (
                    self.scale_shift_table.unsqueeze(0) + sample_temb.unsqueeze(2)
                ).chunk(2, dim=2)
                shift = shift.squeeze(2)
                scale = scale.squeeze(2)
            else:
                # batch_size, inner_dim
                shift, scale = (self.scale_shift_table + sample_temb.unsqueeze(1)).chunk(2, dim=1)

            # Move the shift and scale tensors to the same device as hidden_states.
            # When using multi-GPU inference via accelerate these will be on the
            # first device rather than the last device, which hidden_states ends up
            # on.
            shift = shift.to(hidden_state.device)
            scale = scale.to(hidden_state.device)

            hidden_state = (
                self.norm_out(hidden_state.float()) * (1 + scale) + shift
            ).type_as(hidden_state)
            hidden_state = self.proj_out(hidden_state)

            hidden_state = hidden_state.reshape(
                batch_size,
                post_patch_num_frames,
                post_patch_height,
                post_patch_width,
                p_t,
                p_h,
                p_w,
                -1,
            )
            hidden_state = hidden_state.permute(0, 7, 1, 4, 2, 5, 3, 6)
            output = hidden_state.flatten(6, 7).flatten(4, 5).flatten(2, 3)
            output_list.append(output)

        return output_list


# Unit test
if __name__ == "__main__":
    """
    python -m src.models.transformers.wan22
    """
    from diffusers import WanPipeline, AutoencoderKLWan
    from diffusers.utils import export_to_video

    dtype = torch.bfloat16
    device = "cuda"

    model_path = "checkpoints/Wan2.2-TI2V-5B"
    vae = AutoencoderKLWan.from_pretrained(
        model_path, subfolder="vae", torch_dtype=torch.float32
    )
    transformer = WanTransformer3DModel.from_pretrained(
        model_path, subfolder="transformer", torch_dtype=dtype
    )
    pipe = WanPipeline.from_pretrained(
        model_path, transformer=transformer, vae=vae, torch_dtype=dtype
    )
    pipe.to(device)

    height = 704
    width = 1280
    num_frames = 121
    num_inference_steps = 50
    guidance_scale = 5.0

    prompt = "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."
    negative_prompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

    output = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
    ).frames[0]
    export_to_video(output, "5bit2v_output.mp4", fps=24)
