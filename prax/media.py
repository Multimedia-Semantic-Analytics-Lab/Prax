"""Image / video IO helpers (ffmpeg via imageio_ffmpeg, PIL, numpy)."""

import shutil
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _ffmpeg_binary() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_image(path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    """PIL image -> [3, H, W] float tensor in [-1, 1]."""
    array = np.asarray(image.convert("RGB"))
    return torch.from_numpy(array).permute(2, 0, 1).float() / 127.5 - 1


def frames_to_tensor(frames: np.ndarray) -> torch.Tensor:
    """uint8 frames [T, H, W, 3] -> [3, T, H, W] float tensor in [-1, 1]."""
    return torch.from_numpy(np.ascontiguousarray(frames)).permute(3, 0, 1, 2).float() / 127.5 - 1


def to_uint8(frames) -> np.ndarray:
    frames = np.asarray(frames)
    if frames.dtype != np.uint8:
        frames = np.round(np.clip(frames, 0, 1) * 255).astype(np.uint8)
    return frames


def save_image(array, path):
    array = to_uint8(array)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = BytesIO()
    Image.fromarray(array).save(data, format="PNG")
    tmp = path.with_name(path.name + ".ready")
    tmp.write_bytes(data.getvalue())
    tmp.replace(path)


def save_video(frames, fps: float, path):
    frames = to_uint8(frames)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prax-encode-") as local:
        encoded = Path(local) / "video.mp4"
        subprocess.run([
            _ffmpeg_binary(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{frames.shape[2]}x{frames.shape[1]}", "-r", str(fps), "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-threads", "1", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(encoded),
        ], input=frames.tobytes(), check=True)
        tmp = path.with_name(path.stem + ".ready.mp4")
        shutil.copyfile(encoded, tmp)
        tmp.replace(path)


def canvas_from_resolution(width: int, height: int, resolution: float = 640.0):
    """Canvas whose pixel area is ~resolution^2, side lengths multiples of 32 (eval protocol)."""
    scale = float(resolution) / (int(width) * int(height)) ** 0.5
    return [max(32, round(int(d) * scale / 32) * 32) for d in (width, height)]


def load_video(path, max_frames: int = 121, resolution: float = 640.0, fps: float = 24.0):
    """Decode a source clip into at most `max_frames` (1 mod 4) frames.

    Mirrors the 121-frame training layout: 24 fps from the start up to `max_frames`;
    a shorter source is sampled over its whole duration.  Frames are scaled so
    width * height ~ resolution^2 (multiples of 32, aspect preserved).

    Returns (frames_uint8 [T, H, W, 3], info dict with frames/fps/width/height).
    """
    import imageio_ffmpeg

    gen = imageio_ffmpeg.read_frames(path)
    meta = next(gen)
    gen.close()
    width, height = (int(v) for v in meta["size"])
    total, duration = imageio_ffmpeg.count_frames_and_secs(path)
    native = total / duration

    count = min(int(max_frames), int((total - 1) * fps / native) + 1)
    count = (count - 1) // 4 * 4 + 1
    if count < 5:
        raise ValueError(f"Source clip is too short: {path}")
    indices = [min(total - 1, round(i * native / fps)) for i in range(count)]
    out_fps = fps
    if len(set(indices)) != count:  # source below target fps: keep distinct frames at native rate
        count = min(int(max_frames), total)
        count = (count - 1) // 4 * 4 + 1
        indices, out_fps = list(range(count)), native

    out_width, out_height = canvas_from_resolution(width, height, resolution)
    select = "+".join(f"eq(n\\,{i})" for i in indices)
    command = [
        _ffmpeg_binary(), "-v", "error", "-threads", "1", "-i", str(path),
        "-vf", f"select={select},scale={out_width}:{out_height}:flags=bicubic",
        "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "pipe:1",
    ]
    data = subprocess.check_output(command)
    frames = np.frombuffer(data, dtype=np.uint8).reshape(-1, out_height, out_width, 3).copy()
    if len(frames) != count:
        raise ValueError(f"Frame sampling failed for {path}: {len(frames)}/{count}")
    return frames, {"frames": count, "fps": out_fps, "width": out_width, "height": out_height}
