"""Image / video editing CLI.

Examples:
  python scripts/edit.py --source input.png --instruction "Make it a watercolor painting" --output edited.png
  python scripts/edit.py --source input.mp4 --instruction "Remove the subtitle" --output edited.mp4
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prax import PraxPipeline
from prax import media

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", default=".", help="Directory with configs/prax.yaml and weights/")
    parser.add_argument("--qwen_path", default=None, help="Qwen3.5-4B local path or HF repo id")
    parser.add_argument("--wan_path", default=None, help="Wan2.2-TI2V-5B-Diffusers local path or HF repo id")
    parser.add_argument("--source", required=True, help="Source image or video")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resolution", type=float, default=640.0,
                        help="Canvas area (resolution^2) for image editing; video sources are scaled the same way")
    parser.add_argument("--max_frames", type=int, default=121)
    parser.add_argument("--fps", type=float, default=24.0, help="Target fps when resampling a source video")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--predictor_steps", type=int, default=20)
    parser.add_argument("--renderer_steps", type=int, default=30)
    parser.add_argument("--text_scale", type=float, default=5.0)
    parser.add_argument("--plan_scale", type=float, default=5.0)
    parser.add_argument("--source_scale", type=float, default=1.5)
    parser.add_argument("--instruction_scale", type=float, default=4.0)
    args = parser.parse_args()

    suffix = Path(args.source).suffix.lower()
    started = time.time()
    pipeline = PraxPipeline.from_pretrained(
        args.model_dir, qwen_path=args.qwen_path, wan_path=args.wan_path
    )
    print(f"[prax] pipeline loaded in {time.time() - started:.1f}s", flush=True)

    started = time.time()
    if suffix in IMAGE_EXTENSIONS:
        edited = pipeline.edit_image(
            media.load_image(args.source), args.instruction,
            resolution=args.resolution, seed=args.seed,
            predictor_steps=args.predictor_steps,
            renderer_steps=args.renderer_steps,
            text_scale=args.text_scale, plan_scale=args.plan_scale,
            source_scale=args.source_scale, instruction_scale=args.instruction_scale,
        )
        media.save_image(edited, args.output)
    else:
        frames, info = media.load_video(
            args.source, max_frames=args.max_frames, resolution=args.resolution, fps=args.fps
        )
        edited = pipeline.edit_video(
            frames, args.instruction, seed=args.seed,
            predictor_steps=args.predictor_steps,
            renderer_steps=args.renderer_steps,
            text_scale=args.text_scale, plan_scale=args.plan_scale,
            source_scale=args.source_scale, instruction_scale=args.instruction_scale,
        )
        media.save_video(edited, info["fps"], args.output)
    print(f"[prax] edit done in {time.time() - started:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
