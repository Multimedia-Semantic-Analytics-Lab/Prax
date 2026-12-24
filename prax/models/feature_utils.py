from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch


def get_teacher_visual_modality(sample_inputs: Dict[str, torch.Tensor]) -> str:
    if sample_inputs.get("pixel_values_videos") is not None:
        return "video"
    if sample_inputs.get("pixel_values") is not None:
        return "image"
    raise ValueError(
        "Teacher visual inputs must contain `pixel_values` or `pixel_values_videos`."
    )


def get_teacher_visual_grid(
    sample_inputs: Dict[str, torch.Tensor],
) -> Optional[Tuple[int, ...]]:
    modality = get_teacher_visual_modality(sample_inputs)
    if modality == "video":
        grid = sample_inputs.get("video_grid_thw")
    else:
        grid = sample_inputs.get("image_grid_thw")

    if grid is None:
        return None

    if grid.dim() == 2:
        if grid.shape[0] != 1:
            raise ValueError(
                f"Expected one image/video per sample, but got grid shape {tuple(grid.shape)}."
            )
        grid = grid[0]

    return tuple(int(value) for value in grid.tolist())


def format_teacher_visual_area(sample_inputs: Dict[str, torch.Tensor]) -> str:
    grid = get_teacher_visual_grid(sample_inputs)
    if grid is None:
        return ""
    return "x".join(str(value) for value in grid)


def pad_visual_states(
    states_list: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.LongTensor]:
    if len(states_list) == 0:
        raise ValueError("`states_list` must not be empty.")

    seq_lens = torch.tensor(
        [states.shape[0] for states in states_list],
        device=states_list[0].device,
        dtype=torch.long,
    )
    max_seq_len = int(seq_lens.max().item())
    hidden_size = states_list[0].shape[-1]
    padded_states = states_list[0].new_zeros(
        len(states_list),
        max_seq_len,
        hidden_size,
    )
    for index, states in enumerate(states_list):
        padded_states[index, : states.shape[0]] = states

    return padded_states, seq_lens


def _get_post_merger_features(
    cond_model,
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    modality: str,
) -> torch.Tensor:
    """
    Extract post-merger visual features from the teacher model.

    Handles both Qwen3VL (returns tuple) and Qwen3.5 (returns BaseModelOutputWithPooling).

    Returns:
        [N_merged_tokens, hidden_size]  (e.g. 2560 for Qwen3.5-4B, 4096 for Qwen3VL-8B)
    """
    if modality == "image":
        result = cond_model.model.get_image_features(pixel_values, grid_thw)
    else:
        result = cond_model.model.get_video_features(pixel_values, grid_thw)

    # Qwen3VL's vendored model returns a plain tuple: (list_of_tensors, deepstack)
    if isinstance(result, tuple):
        embeds = result[0]
        return torch.cat(embeds, dim=0)

    # Qwen3.5 (transformers >= 5.x) returns BaseModelOutputWithPooling.
    # pooler_output is set to the split list/tuple of tensors by get_image/video_features.
    pooler = result.pooler_output
    if isinstance(pooler, (list, tuple)):
        return torch.cat(list(pooler), dim=0)
    # Fallback: pooler_output is already a single tensor
    return pooler


def extract_teacher_visual_states(
    cond_model,
    teacher_visual_inputs: List[Dict[str, torch.Tensor]],
    device: torch.device,
    output_dtype: torch.dtype,
    log_fn: Optional[Callable[[int, str, torch.Tensor], None]] = None,
    use_raw_vit: bool = False,
) -> tuple[List[torch.Tensor], List[Dict[str, object]]]:
    """
    Extract visual features from the teacher model.

    Args:
        use_raw_vit: If True, return pre-merger ViT features (1024-dim for Qwen3.5,
                     1152-dim for Qwen3VL, N_patches tokens) instead of post-merger
                     features (2560/4096-dim, N_patches/4 tokens).
    """
    if len(teacher_visual_inputs) == 0:
        raise ValueError("Teacher feature extraction requires at least one sample.")

    cond_dtype = next(cond_model.parameters()).dtype
    cond_model.eval()

    raw_states_list = []
    metadata_list = []
    for sample_index, sample_inputs in enumerate(teacher_visual_inputs):
        pixel_values = sample_inputs.get("pixel_values")
        pixel_values_videos = sample_inputs.get("pixel_values_videos")
        image_grid_thw = sample_inputs.get("image_grid_thw")
        video_grid_thw = sample_inputs.get("video_grid_thw")

        sample_states = []
        modality = get_teacher_visual_modality(sample_inputs)

        with torch.no_grad():
            if pixel_values is not None:
                pv = pixel_values.to(device=device, dtype=cond_dtype)
                grid = image_grid_thw.to(device) if image_grid_thw is not None else None
                if use_raw_vit:
                    # Pre-merger: [N_patches, vision_config.hidden_size] (1024 for Qwen3.5, 1152 for Qwen3VL)
                    image_states = cond_model.get_raw_visual_features(pv, grid)
                else:
                    # Post-merger: [N_merged, hidden_size] (2560 for Qwen3.5, 4096 for Qwen3VL)
                    image_states = _get_post_merger_features(
                        cond_model, pv, grid, "image"
                    )
                if log_fn is not None:
                    log_fn(sample_index, "image", image_states)
                sample_states.append(image_states)

            if pixel_values_videos is not None:
                pv_v = pixel_values_videos.to(device=device, dtype=cond_dtype)
                grid_v = video_grid_thw.to(device) if video_grid_thw is not None else None
                if use_raw_vit:
                    # Pre-merger: [N_patches, vision_config.hidden_size] (1024 for Qwen3.5, 1152 for Qwen3VL)
                    video_states = cond_model.get_raw_visual_features(pv_v, grid_v)
                else:
                    # Post-merger: [N_merged, hidden_size] (2560 for Qwen3.5, 4096 for Qwen3VL)
                    video_states = _get_post_merger_features(
                        cond_model, pv_v, grid_v, "video"
                    )
                if log_fn is not None:
                    log_fn(sample_index, "video", video_states)
                sample_states.append(video_states)

        if len(sample_states) == 0:
            raise ValueError(
                "Each teacher-visual sample must contain `pixel_values` or `pixel_values_videos`."
            )

        sample_visual_states = torch.cat(sample_states, dim=0).to(
            device=device,
            dtype=output_dtype,
        )
        raw_states_list.append(sample_visual_states)
        metadata_list.append(
            {
                "modality": modality,
                "grid": get_teacher_visual_grid(sample_inputs),
                "area": format_teacher_visual_area(sample_inputs),
                "seq_len": int(sample_visual_states.shape[0]),
            }
        )

    return raw_states_list, metadata_list
