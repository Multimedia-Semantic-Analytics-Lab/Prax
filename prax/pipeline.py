"""Prax: unified multimodal video generation and editing pipeline.

Two stages:
  1. Plan predictor (Qwen3.5-4B LM + flow-matching head) predicts a 512-d visual plan
     in the native-512 latent space (one temporal group per key frame).
  2. Video renderer (Wan2.2-TI2V-5B DiT + UMT5-XXL) renders the 121-frame 832x480 video
     conditioned on the projected plan and text.

Tasks: text-to-video, text-to-image, image-to-video, image editing, video editing.
"""

import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from transformers import AutoProcessor

from . import media
from .models.predictor import PraxPredictor
from .models.renderer import PraxRenderer
from .processor import PlanProcessor

PROMPT_PREFIXES = {
    "t2v": {"predictor": "Generate a video: ", "renderer": "Generate a video: "},
    "t2i": {"predictor": "Generate an image: ", "renderer": "Generate an image: "},
    "i2v": {"predictor": "Generate a video: ", "renderer": "Generate a video: "},
    "image_edit": {"predictor": "Edit this image:\n\n", "renderer": "Edit this image: "},
    "video_edit": {"predictor": "Edit this video:\n\n", "renderer": "Edit this video: "},
}

VIDEO_SEED_OFFSET = 20000000


class PraxPipeline:
    def __init__(self, config, model_dir: str = ".", device: str = "cuda"):
        self.config = config
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)

        processor_path = str(config.model.predictor.pretrained_model_path)
        processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
        train_cfg = config.data.train
        cond_buckets = getattr(train_cfg, "cond_resolution_buckets", train_cfg.resolution_buckets)
        self.plan_processor = PlanProcessor(
            processor,
            cond_resolution_buckets=cond_buckets,
            cond_frame_layout=str(getattr(train_cfg, "cond_frame_layout", "one_plus_two")),
        )

        stat_path = str(config.model.predictor.normalization_stat_path)
        if not os.path.isabs(stat_path):
            stat_path = str(self.model_dir / stat_path)
        config.model.predictor.normalization_stat_path = stat_path

        self.predictor = PraxPredictor(config)
        self.predictor.load_checkpoint(str(self.model_dir / str(config.paths.predictor)))
        self.predictor.to(self.device, dtype=torch.bfloat16).eval().requires_grad_(False)

        self.renderer = PraxRenderer(config)
        self.renderer.load_checkpoint(str(self.model_dir / str(config.paths.renderer)))
        self.renderer.to(self.device).eval().requires_grad_(False)

        self.negative_prompt = self.renderer._normalize_prompt(
            str(config.generation.negative_prompt)
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str = ".",
        device: str = "cuda",
        qwen_path: str | None = None,
        wan_path: str | None = None,
        config_path: str | None = None,
    ) -> "PraxPipeline":
        """Load pipeline from a local directory (with configs/prax.yaml + weights/).

        `qwen_path` / `wan_path` override the base-model paths (Qwen3.5-4B and
        Wan2.2-TI2V-5B-Diffusers, local directories or HF repo ids).
        `model_dir` may also be a Hub repo id (e.g. "tyfeld/Prax"), which is
        downloaded to the local cache first.
        """
        model_dir = Path(model_dir)
        if not (model_dir / "configs" / "prax.yaml").is_file() and not os.path.exists(config_path or ""):
            from huggingface_hub import snapshot_download
            model_dir = Path(snapshot_download(repo_id=str(model_dir)))
        config_path = config_path or str(model_dir / "configs" / "prax.yaml")
        config = OmegaConf.load(config_path)
        if qwen_path:
            config.model.predictor.pretrained_model_path = qwen_path
            config.model.und.pretrained_model_path = qwen_path
        if wan_path:
            config.model.gen.pretrained_model_path = wan_path
        return cls(config, model_dir=str(model_dir), device=device)

    def _video_plan_grid(self, height: int, width: int):
        return self.plan_processor.grid_info(height, width, modality="video")

    def _image_plan_grid(self, height: int, width: int):
        return self.plan_processor.grid_info(height, width, modality="image")

    @torch.inference_mode()
    def text_to_video(
        self,
        prompt: str,
        height: int = 480,
        width: int = 832,
        num_frames: int = 121,
        seed: int = 42,
        rho: float = 0.3,
        predictor_cfg_scale: float = 2.0,
        predictor_steps: int = 20,
        renderer_steps: int = 20,
        text_scale: float = 5.0,
        plan_scale: float = 1.0,
    ) -> np.ndarray:
        """Text -> video. Returns uint8 frames [T, H, W, 3].

        `rho` controls temporal noise correlation of the plan sampler in [0, 1]:
        0.0 maximizes motion, 0.3 favors consistency; typical range [0.0, 0.3].
        """
        prefixes = PROMPT_PREFIXES["t2v"]
        length, area = self._video_plan_grid(height, width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(seed)
            plan = self.predictor.generate_latents(
                prompt=prefixes["predictor"] + prompt,
                sequence_length=length,
                modality="video",
                area=area,
                cfg_scale=predictor_cfg_scale,
                num_sampling_steps=predictor_steps,
                group_noise_correlation=rho,
            )
            frames = self._render(
                prefixes["renderer"] + prompt, plan, height, width, num_frames,
                renderer_steps, text_scale, plan_scale, seed,
            )
        return media.to_uint8(frames)

    @torch.inference_mode()
    def text_to_image(
        self,
        prompt: str,
        height: int = 480,
        width: int = 832,
        seed: int = 42,
        predictor_cfg_scale: float = 2.0,
        predictor_steps: int = 20,
        renderer_steps: int = 20,
        text_scale: float = 5.0,
        plan_scale: float = 1.0,
    ) -> np.ndarray:
        """Text -> image. Returns uint8 array [H, W, 3]."""
        prefixes = PROMPT_PREFIXES["t2i"]
        length, area = self._image_plan_grid(height, width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(seed)
            plan = self.predictor.generate_latents(
                prompt=prefixes["predictor"] + prompt,
                sequence_length=length,
                modality="image",
                area=area,
                cfg_scale=predictor_cfg_scale,
                num_sampling_steps=predictor_steps,
            )
            frames = self._render(
                prefixes["renderer"] + prompt, plan, height, width, 1,
                renderer_steps, text_scale, plan_scale, seed,
            )
        return media.to_uint8(frames[0])

    @torch.inference_mode()
    def image_to_video(
        self,
        image: Image.Image,
        prompt: str,
        height: int = 480,
        width: int = 832,
        num_frames: int = 121,
        seed: int = 42,
        predictor_steps: int = 20,
        renderer_steps: int = 30,
        text_scale: float = 5.0,
        plan_scale: float = 5.0,
        source_scale: float = 1.5,
        instruction_scale: float = 4.0,
    ) -> np.ndarray:
        """Image + text -> video (the image is the first frame). Returns uint8 frames [T, H, W, 3]."""
        prefixes = PROMPT_PREFIXES["i2v"]
        source_pixels = np.asarray(
            image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        ).copy()
        source = torch.from_numpy(source_pixels).permute(2, 0, 1).float() / 127.5 - 1
        source_inputs = self.plan_processor.plan_inputs(source)
        length, area = self._video_plan_grid(height, width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(seed)
            plan = self.predictor.generate_edit_latents(
                prompt=prefixes["predictor"] + prompt,
                source_inputs=source_inputs,
                sequence_length=length,
                modality="video",
                area=area,
                source_scale=source_scale,
                instruction_scale=instruction_scale,
                num_sampling_steps=predictor_steps,
                group_noise_correlation=1.0,
                allow_unaligned_source=True,
            )
            ref_latents = self.renderer.build_ref_latents(source.to(self.device))
            frames = self._render(
                prefixes["renderer"] + prompt, plan, height, width, num_frames,
                renderer_steps, text_scale, plan_scale, seed, ref_latents=ref_latents,
            )
        return media.to_uint8(frames)

    @torch.inference_mode()
    def edit_image(
        self,
        image: Image.Image,
        instruction: str,
        resolution: float = 640.0,
        seed: int = 42,
        predictor_steps: int = 20,
        renderer_steps: int = 30,
        text_scale: float = 5.0,
        plan_scale: float = 5.0,
        source_scale: float = 1.5,
        instruction_scale: float = 4.0,
    ) -> np.ndarray:
        """Edit an image with a text instruction. Returns uint8 array [H, W, 3]."""
        prefixes = PROMPT_PREFIXES["image_edit"]
        width, height = media.canvas_from_resolution(image.width, image.height, resolution)
        source_pixels = np.asarray(
            image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        ).copy()
        source = torch.from_numpy(source_pixels).permute(2, 0, 1).float() / 127.5 - 1
        source_inputs = self.plan_processor.plan_inputs(source)
        length, area = self._image_plan_grid(height, width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(seed)
            plan = self.predictor.generate_edit_latents(
                prompt=prefixes["predictor"] + instruction,
                source_inputs=source_inputs,
                sequence_length=length,
                modality="image",
                area=area,
                source_scale=source_scale,
                instruction_scale=instruction_scale,
                num_sampling_steps=predictor_steps,
                group_noise_correlation=1.0,
            )
            ref_latents = self.renderer.build_ref_latents(source.to(self.device))
            frames = self._render(
                prefixes["renderer"] + instruction, plan, height, width, 1,
                renderer_steps, text_scale, plan_scale, seed, ref_latents=ref_latents,
            )
        return media.to_uint8(frames[0])

    @torch.inference_mode()
    def edit_video(
        self,
        frames: np.ndarray,
        instruction: str,
        height: int | None = None,
        width: int | None = None,
        seed: int = 42,
        predictor_steps: int = 20,
        renderer_steps: int = 30,
        text_scale: float = 5.0,
        plan_scale: float = 5.0,
        source_scale: float = 1.5,
        instruction_scale: float = 4.0,
    ) -> np.ndarray:
        """Edit a clip with a text instruction. `frames` is uint8 [T, H, W, 3] (T = 1 mod 4).

        Returns uint8 frames [T, H, W, 3] at the same resolution and frame count.
        """
        prefixes = PROMPT_PREFIXES["video_edit"]
        frames = np.asarray(frames)
        height = int(height or frames.shape[1])
        width = int(width or frames.shape[2])
        source = media.frames_to_tensor(frames)
        source_inputs = self.plan_processor.plan_inputs(source)
        length, area = self._video_plan_grid(height, width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(seed)
            plan = self.predictor.generate_edit_latents(
                prompt=prefixes["predictor"] + instruction,
                source_inputs=source_inputs,
                sequence_length=length,
                modality="video",
                area=area,
                source_scale=source_scale,
                instruction_scale=instruction_scale,
                num_sampling_steps=predictor_steps,
                group_noise_correlation=1.0,
            )
            source_latents = self.renderer.build_source_latents(source.to(self.device))
            out = self._render(
                prefixes["renderer"] + instruction, plan, height, width, frames.shape[0],
                renderer_steps, text_scale, plan_scale, seed, source_latents=source_latents,
            )
        return media.to_uint8(out)

    def _render(
        self,
        renderer_prompt: str,
        plan: torch.Tensor,
        height: int,
        width: int,
        num_frames: int,
        renderer_steps: int,
        text_scale: float,
        plan_scale: float,
        seed: int,
        source_latents: torch.Tensor | None = None,
        ref_latents: list | None = None,
    ) -> np.ndarray:
        plan_tokens = self.renderer.project_compressed_visual_latents([plan])[0]
        t5_projected = self.renderer.encode_prompt(renderer_prompt)
        generator = torch.Generator(device=self.device).manual_seed(seed + VIDEO_SEED_OFFSET)
        return self.renderer.render(
            t5_projected,
            plan_tokens,
            self.negative_prompt,
            text_scale=text_scale,
            plan_scale=plan_scale,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=renderer_steps,
            generator=generator,
            source_latents=source_latents,
            ref_latents=ref_latents,
        )
