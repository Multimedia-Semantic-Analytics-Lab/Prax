"""Pixel -> Qwen3.5 processor inputs for the 1+2 plan layout (images: single group)."""

from typing import List, Optional

import numpy as np
import torch
from PIL import Image

# buckets are (width, height)
IMAGE_RESOLUTION_BUCKETS = {
    "256": [
        (256, 256), (288, 224), (224, 288), (320, 224), (224, 320),
        (352, 192), (192, 352), (384, 160), (160, 384),
    ],
    "640": [
        (640, 640), (704, 544), (544, 704), (768, 512), (512, 768),
        (832, 480), (480, 832), (960, 416), (416, 960),
    ],
    "960": [
        (960, 960), (1088, 864), (864, 1088), (1152, 800), (800, 1152),
        (1280, 704), (704, 1280), (1472, 608), (608, 1472),
    ],
}

VIDEO_RESOLUTION_BUCKETS = {
    "256": [
        (256, 256), (288, 224), (224, 288), (320, 224), (224, 320),
        (352, 192), (192, 352), (384, 160), (160, 384),
    ],
    "640": [
        (640, 640), (704, 544), (544, 704), (768, 512), (512, 768),
        (832, 480), (480, 832), (960, 416), (416, 960),
    ],
    "960": [
        (960, 960), (1088, 864), (864, 1088), (1152, 800), (800, 1152),
        (1280, 704), (704, 1280), (960, 704), (704, 960),
        (1472, 608), (608, 1472),
    ],
}


def get_closest_resolution(width: int, height: int, res_buckets: dict, allowed_buckets: Optional[List[str]] = None):
    original_area = width * height
    original_aspect_ratio = width / height
    available_keys = res_buckets.keys()
    if allowed_buckets is not None:
        available_keys = [k for k in available_keys if k in allowed_buckets]
    if not available_keys:
        raise ValueError("No valid buckets found! Please check your allowed_buckets.")
    closest_bucket_key = min(available_keys, key=lambda k: abs(int(k) ** 2 - original_area))
    closest_resolution = None
    min_aspect_diff = float("inf")
    for res_w, res_h in res_buckets[closest_bucket_key]:
        aspect_diff = abs(res_w / res_h - original_aspect_ratio)
        if aspect_diff < min_aspect_diff:
            min_aspect_diff = aspect_diff
            closest_resolution = (res_h, res_w)
    return closest_resolution


def one_plus_two_frame_indices(num_frames: int) -> list:
    """Frames for a "1+2" plan: [0, 0, T/4, T/2, 3T/4, T-1] (e.g. [0, 0, 30, 60, 90, 120] for 121)."""
    if num_frames < 5:
        raise ValueError(f"one_plus_two needs at least 5 frames, got {num_frames}")
    quarter = (num_frames - 1) / 4
    return [0, 0] + [int(round(quarter * k)) for k in (1, 2, 3, 4)]


class PlanProcessor:
    """Builds the Qwen processor inputs for a source / target media item.

    Images become one temporal group; videos use the 1+2 layout at the 256
    condition bucket (3 groups x 66 tokens = 198 tokens for a 16:9 clip).
    """

    def __init__(self, processor, cond_resolution_buckets=("256",), cond_frame_layout: str = "one_plus_two"):
        self.processor = processor
        self.cond_resolution_buckets = [str(b) for b in cond_resolution_buckets]
        self.cond_frame_layout = cond_frame_layout

    @staticmethod
    def tensor_to_pil(pixels: torch.Tensor) -> Image.Image:
        array = ((pixels.float() * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(array)

    def _resize_and_crop(self, image: Image.Image, res_buckets: dict) -> Image.Image:
        width, height = image.size
        target_height, target_width = get_closest_resolution(
            width, height, res_buckets, self.cond_resolution_buckets
        )
        scale = max(target_width / width, target_height / height)
        new_h, new_w = round(height * scale), round(width * scale)
        image = image.resize((new_w, new_h), Image.BILINEAR)
        left = (new_w - target_width) // 2
        top = (new_h - target_height) // 2
        return image.crop((left, top, left + target_width, top + target_height))

    def _cond_media(self, image: Image.Image, res_buckets: dict) -> Image.Image:
        if not self.cond_resolution_buckets:
            return image
        return self._resize_and_crop(image, res_buckets)

    def plan_inputs(self, pixels: torch.Tensor):
        """Qwen processor inputs for the plan of an image [C,H,W] or clip [C,T,H,W] in [-1, 1]."""
        if pixels.ndim == 3:
            content = [{"type": "image", "image": self._cond_media(
                self.tensor_to_pil(pixels), IMAGE_RESOLUTION_BUCKETS)}]
        else:
            if self.cond_frame_layout != "one_plus_two":
                raise ValueError("source_plan_inputs needs cond_frame_layout one_plus_two for video sources")
            frames = [self.tensor_to_pil(pixels[:, i]) for i in one_plus_two_frame_indices(pixels.shape[1])]
            content = [{"type": "video", "video": [
                self._cond_media(f, VIDEO_RESOLUTION_BUCKETS) for f in frames
            ]}]
        video_processor = getattr(self.processor, "video_processor", None)
        old_do_sample_frames = getattr(video_processor, "do_sample_frames", None)
        if video_processor is not None:
            video_processor.do_sample_frames = False
        try:
            return self.processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
                return_tensors="pt", return_dict=True,
            )
        finally:
            if video_processor is not None:
                video_processor.do_sample_frames = old_do_sample_frames

    def grid_info(self, height: int, width: int, modality: str = "video"):
        """(plan token count, area string "TxHxW") for a target canvas."""
        if modality == "image":
            canvas = torch.zeros(3, height, width)
            key = "image_grid_thw"
        else:
            canvas = torch.zeros(3, 5, height, width)
            key = "video_grid_thw"
        inputs = self.plan_inputs(canvas)
        grid = inputs[key][0]
        length = int(grid[0] * (grid[1] // 2) * (grid[2] // 2))
        area = "x".join(str(int(v)) for v in grid.tolist())
        return length, area
