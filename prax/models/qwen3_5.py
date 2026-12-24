"""
Vendored shim around transformers' Qwen3.5 modeling.

Mirrors `qwen3vl.py` in spirit but is much lighter: Qwen3.5 disables DeepStack
by default (`vision_config.deepstack_visual_indexes == []`), so we do not need
to override any text-side decoder layers. The only addition is
`get_raw_visual_features`, which returns the pre-merger ViT hidden states
([N_patches, 1024]) — the same interface as `qwen3vl.Qwen3VLForConditionalGeneration.get_raw_visual_features`,
so the rest of the codebase (`vit_feature_processor.extract_teacher_visual_states`)
works against either class without branching.

Unlike Qwen3-VL, whose vision tower returns only merged tokens, Qwen3.5's
`Qwen3_5VisionModel.forward` returns a `BaseModelOutputWithPooling` whose
`last_hidden_state` is already the pre-merger sequence ([N, 1024]) and whose
`pooler_output` is the merged sequence ([N/4, 2560]). We just forward through
the vision tower once and pick `last_hidden_state`.
"""

import torch

from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForConditionalGeneration as _Qwen3_5ForConditionalGeneration,
)


class Qwen3_5ForConditionalGeneration(_Qwen3_5ForConditionalGeneration):
    def get_raw_visual_features(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """
        Pre-merger ViT features per patch.

        Args:
            pixel_values: [N_patches, C*T*patch_size**2] packed patches
            grid_thw:     [num_images, 3] temporal/height/width grid sizes

        Returns:
            [N_patches, vision_config.hidden_size]  (1024 for Qwen3.5-4B)
        """
        return self.model.visual(pixel_values, grid_thw).last_hidden_state
