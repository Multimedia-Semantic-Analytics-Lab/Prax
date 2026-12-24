"""Text-to-video / text-to-image / image-to-video CLI.

Examples:
  python scripts/generate.py --prompt "A red sports car driving on a mountain road" --output out.mp4
  python scripts/generate.py --prompt "..." --task i2v --image first.png --output out.mp4
  python scripts/generate.py --prompt "..." --task t2i --output out.png
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prax import PraxPipeline
from prax import media


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", default=".", help="Directory with configs/prax.yaml and weights/")
    parser.add_argument("--qwen_path", default=None, help="Qwen3.5-4B local path or HF repo id")
    parser.add_argument("--wan_path", default=None, help="Wan2.2-TI2V-5B-Diffusers local path or HF repo id")
    parser.add_argument("--task", choices=["auto", "t2v", "t2i", "i2v"], default="auto")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", default=None, help="Source image for image-to-video")
    parser.add_argument("--output", required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num_frames", type=int, default=121)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rho", type=float, default=0.3, help="Plan noise correlation for T2V in [0, 1]")
    parser.add_argument("--predictor_cfg_scale", type=float, default=2.0)
    parser.add_argument("--predictor_steps", type=int, default=20)
    parser.add_argument("--renderer_steps", type=int, default=None, help="Default: 20 for T2V/T2I, 30 for I2V")
    parser.add_argument("--text_scale", type=float, default=5.0)
    parser.add_argument("--plan_scale", type=float, default=None, help="Default: 1.0 for T2V/T2I, 5.0 for I2V")
    args = parser.parse_args()

    task = args.task
    if task == "auto":
        task = "i2v" if args.image else "t2v"

    started = time.time()
    pipeline = PraxPipeline.from_pretrained(
        args.model_dir, qwen_path=args.qwen_path, wan_path=args.wan_path
    )
    print(f"[prax] pipeline loaded in {time.time() - started:.1f}s", flush=True)

    started = time.time()
    if task == "t2v":
        frames = pipeline.text_to_video(
            args.prompt,
            height=args.height, width=args.width, num_frames=args.num_frames,
            seed=args.seed, rho=args.rho,
            predictor_cfg_scale=args.predictor_cfg_scale,
            predictor_steps=args.predictor_steps,
            renderer_steps=args.renderer_steps or 20,
            text_scale=args.text_scale,
            plan_scale=1.0 if args.plan_scale is None else args.plan_scale,
        )
        media.save_video(frames, args.fps, args.output)
    elif task == "t2i":
        image = pipeline.text_to_image(
            args.prompt,
            height=args.height, width=args.width,
            seed=args.seed,
            predictor_cfg_scale=args.predictor_cfg_scale,
            predictor_steps=args.predictor_steps,
            renderer_steps=args.renderer_steps or 20,
            text_scale=args.text_scale,
            plan_scale=1.0 if args.plan_scale is None else args.plan_scale,
        )
        media.save_image(image, args.output)
    else:
        if not args.image:
            raise SystemExit("--image is required for image-to-video")
        frames = pipeline.image_to_video(
            media.load_image(args.image), args.prompt,
            height=args.height, width=args.width, num_frames=args.num_frames,
            seed=args.seed,
            predictor_steps=args.predictor_steps,
            renderer_steps=args.renderer_steps or 30,
            text_scale=args.text_scale,
            plan_scale=5.0 if args.plan_scale is None else args.plan_scale,
        )
        media.save_video(frames, args.fps, args.output)
    print(f"[prax] {task} done in {time.time() - started:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
