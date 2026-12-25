<div align="center">

# Plan Where You Can Predict: Continuous Visual Semantics for Video Generation

[![arXiv](https://img.shields.io/badge/arXiv-2612.41068-b31b1b.svg)](https://arxiv.org/abs/2612.41068)
[![Project Page](https://img.shields.io/badge/Project-Page-2A78D6.svg)](https://multimedia-semantic-analytics-lab.github.io/Prax)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-tyfeld%2FPrax-FFD21E.svg)](https://huggingface.co/tyfeld/Prax)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**[Ye Tian](https://tyfeld.github.io/)<sup>1</sup>, [Chao Tang](https://tangc03.github.io/)<sup>1</sup>, [Qingyu Shi](https://github.com/Shi-qingyu)<sup>1</sup>, [Wanggui He](https://github.com/robooootx)<sup>2</sup>, [Mushui Liu](https://xiaobul.github.io/)<sup>2</sup>, Aixi Zhang<sup>2</sup>, Jason Li<sup>3</sup>, Hao Jiang<sup>2</sup>, [Yunhai Tong](https://sai.pku.edu.cn/info/1362/2252.htm)<sup>1†</sup>**

<sup>1</sup>Peking University &nbsp;&nbsp; <sup>2</sup>Alibaba Group &nbsp;&nbsp; <sup>3</sup>Nanyang Technological University &nbsp;&nbsp; (<sup>†</sup>Corresponding author)

</div>

<p align="center">
  <img src="assets/teaser.png" width="96%" alt="Prax Teaser">
</p>

> **TL;DR:** **Prax** connects an MLLM (`Qwen3.5-4B`) directly to a video diffusion transformer (`Wan2.2-TI2V-5B`) through autoregressively predicted **continuous visual semantic tokens**—avoiding both discrete quantization bottlenecks and secondary MLLM re-encoding. Unified across **text-to-video (T2V)**, **text-to-image (T2I)**, **image-to-video (I2V)**, **image editing**, and **instruction-guided video editing (V2V)** at **121 frames, 832×480, 24 fps**, Prax achieves **82.83 Semantic Score** and **27.93 Overall Consistency** on VBench and **3.26** on OpenVE-Bench with a 5B DiT.

---

## News & Release Status

- [x] **[2026.12]** Inference code (`PraxPipeline`, CLI scripts) & pretrained 121-frame checkpoint released on [Hugging Face (`tyfeld/Prax`)](https://huggingface.co/tyfeld/Prax)
- [x] **[2026.12]** [arXiv preprint (`arXiv:2612.41068`)](https://arxiv.org/abs/2612.41068) & [interactive Project Page](https://multimedia-semantic-analytics-lab.github.io/Prax/) released
- [ ] **[TBA]** Training & DiffusionNFT RL post-training scripts

---

## Method Overview

<p align="center">
  <img src="assets/pipeline.png" width="96%" alt="Prax Pipeline">
</p>

Prax adopts a direct two-stage **semantic prediction → diffusion synthesis** architecture:

1. **Plan Where You Can Predict (512-d Continuous Semantic Bottleneck):** Raw 2560-d vision features provide strong oracle guidance yet lose much of that advantage when predicted autoregressively from text. Compressing each token via a per-token MLP + fixed RMS normalization into a native **512-d** space trades minimal oracle fidelity for a **~17% lower predicted-token FVD** (`483 → 402`). A sparse **1+2 key-frame layout** (`[0, 0, 30, 60, 90, 120]` for 121-frame clips) yields 3 temporal groups with a fixed token count independent of duration.
2. **History-Adaptive Supervision (HAS):** Bridges the teacher-forcing train–test gap by running partial resampling on training histories and transferring the preceding group's feature residual into the next-group target, preserving valid trajectory divergence.
3. **Temporal Semantic Alignment (TSA):** Combines *coupled semantic sampling* (correlating initial flow noise across temporal groups via `rho`) with *time-aware semantic attention* (`plan_time_rope`, binding each semantic group to its video latent timestamp in Wan2.2's temporal 3D RoPE subspace).
4. **End-to-End Joint Fine-Tuning & DiffusionNFT RL:** Follows multi-task 121-frame SFT with 10k steps of truncated-BPTT joint fine-tuning and DiffusionNFT reward post-training on rendered videos.

<p align="center">
  <img src="assets/mechanisms.png" width="92%" alt="HAS and TSA Mechanisms">
</p>

---

## Benchmark Results

### Text-to-Video Generation (VBench & T2V-CompBench)

| Method | DiT | VBench Quality↑ | VBench Overall Consist.↑ | VBench Semantic↑ | CompBench Consist. Attr.↑ | CompBench Dynamic Attr.↑ | CompBench Spatial Rel.↑ | CompBench Motion Bind.↑ | CompBench Action Bind.↑ | CompBench Interact.↑ | CompBench Numeracy↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Wan2.2-TI2V | 5B | 82.79 | 22.41 | 77.01 | 80.50 | 17.50 | 62.61 | 24.49 | 71.33 | 75.50 | 45.28 |
| HunyuanVideo-1.5 | 8.3B | <u>85.09</u> | 26.44 | 75.82 | 64.91 | **25.05** | 64.42 | <u>29.57</u> | 55.62 | 68.30 | **51.42** |
| UniVideo | 13B | 80.41 | 22.62 | 74.21 | -- | -- | -- | -- | -- | -- | -- |
| OmniWeaving | 8.3B | 84.37 | 22.46 | 78.03 | -- | -- | -- | -- | -- | -- | -- |
| VINO | 13B | 84.00 | 26.83 | 78.01 | -- | -- | -- | -- | -- | -- | -- |
| Bernini | 14B | **85.18** | <u>27.83</u> | <u>82.49</u> | -- | -- | -- | -- | -- | -- | -- |
| Wan2.2-5B-FT (control) | 5B | 83.82 | 23.14 | 78.56 | 81.43 | 14.35 | 63.41 | 25.75 | 72.54 | 76.42 | 47.18 |
| **Prax** | 5B | 84.02 | 26.87 | 81.83 | <u>82.14</u> | 13.24 | <u>65.52</u> | 26.43 | <u>74.52</u> | **78.41** | <u>50.58</u> |
| **Prax + RL** | 5B | 84.57 | **27.93** | **82.83** | **82.76** | <u>18.54</u> | **66.02** | **29.64** | **75.84** | <u>78.24</u> | 50.03 |

### Instruction-Guided Video Editing (OpenVE-Bench, 431 clips)

| Method | DiT | Global Style↑ | Backgr. Change↑ | Local Change↑ | Local Remove↑ | Local Add↑ | Creative Edit↑ | Subtitle Edit↑ | Overall↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ditto | 14B | <u>4.01</u> | 1.68 | 2.03 | 1.53 | 1.41 | 1.23 | 2.81 | 2.10 |
| Kiwi-Edit | 5B | 3.62 | 2.57 | 3.76 | <u>3.36</u> | 2.57 | 3.08 | 2.91 | 3.12 |
| OpenVE-Edit | 5B | 3.16 | 2.36 | 2.98 | 1.85 | 2.15 | 2.31 | 2.91 | 2.53 |
| UniVideo | 13B | 3.47 | 2.58 | 3.41 | 2.99 | <u>2.83</u> | 3.07 | 2.87 | 3.05 |
| OmniWeaving | 8.3B | 3.68 | 2.16 | <u>3.78</u> | 2.68 | 1.83 | 2.80 | <u>3.48</u> | 2.92 |
| VINO | 13B | 3.95 | 2.39 | 3.51 | 3.20 | 2.68 | 3.01 | 2.65 | 3.07 |
| Bernini | 14B | **4.45** | **3.31** | **4.85** | **4.16** | **3.43** | **3.91** | **3.57** | **3.97** |
| **Prax** | 5B | 3.85 | 2.56 | 3.54 | 2.82 | 2.25 | 3.31 | 3.37 | 3.10 |
| **Prax + RL** | 5B | 3.96 | <u>2.88</u> | <u>3.78</u> | 3.03 | 2.30 | <u>3.42</u> | 3.47 | <u>3.26</u> |

<p align="center">
  <img src="assets/showcase.png" width="96%" alt="Prax Qualitative Comparisons">
</p>

---

## Installation

Designed for **Python 3.10**, **PyTorch 2.6+ (CUDA 12.4)**, `transformers >= 5.8`, and `diffusers >= 0.39` on a single H20 / H100-class GPU (96 GB+ recommended for 121-frame 480p synthesis).

```bash
git clone https://github.com/Multimedia-Semantic-Analytics-Lab/Prax.git
cd Prax
conda create -n prax python=3.10 -y
conda activate prax
pip install -r requirements.txt
```

---

## Download Checkpoints

Prax weights (~18.9 GB total, end-to-end jointly trained 121-frame checkpoint) are hosted on Hugging Face at **[`tyfeld/Prax`](https://huggingface.co/tyfeld/Prax)**. The two frozen base models are automatically pulled from the Hub (or can be passed locally via `--qwen_path` / `--wan_path`):

| Component | Source |
| :--- | :--- |
| Base LLM & vision encoder | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) |
| Base video DiT, VAE & UMT5 | [`Wan-AI/Wan2.2-TI2V-5B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) |
| Prax semantic predictor + renderer weights | [`tyfeld/Prax`](https://huggingface.co/tyfeld/Prax) |

Download weights into `./weights/`:

```bash
python scripts/download.py
# Or using huggingface-cli directly:
# huggingface-cli download tyfeld/Prax --include "weights/*" --local-dir .
```

---

## Quick Start

### Python API

```python
from prax import PraxPipeline, media

# Loads configs/prax.yaml and ./weights/ (or pass "tyfeld/Prax" to pull via HF cache)
pipe = PraxPipeline.from_pretrained(".", device="cuda")
# Optional local base models:
# pipe = PraxPipeline.from_pretrained(".", qwen_path="/path/Qwen3.5-4B",
#                                     wan_path="/path/Wan2.2-TI2V-5B-Diffusers")

# 1. Text-to-Video (121 frames, 832x480, 24 fps)
frames = pipe.text_to_video("A red sports car driving on a mountain road at sunset.", seed=42)
media.save_video(frames, 24, "outputs/t2v.mp4")

# 2. Text-to-Image
image = pipe.text_to_image("A red apple on a wooden table, soft daylight.", seed=42)
media.save_image(image, "outputs/t2i.png")

# 3. Image-to-Video (first-frame conditioning)
frames = pipe.image_to_video(media.load_image("first.png"), "The camera slowly zooms in.", seed=42)
media.save_video(frames, 24, "outputs/i2v.mp4")

# 4. Image Editing
edited = pipe.edit_image(media.load_image("input.png"), "Make it a watercolor painting.", seed=42)
media.save_image(edited, "outputs/edited.png")

# 5. Instruction-Guided Video Editing
frames, info = media.load_video("input.mp4", max_frames=121, resolution=640, fps=24.0)
edited = pipe.edit_video(frames, "Remove the subtitle.", seed=42)
media.save_video(edited, info["fps"], "outputs/edited.mp4")
```

### Command Line

```bash
# Text-to-Video
python scripts/generate.py \
  --prompt "A red sports car driving on a mountain road at sunset." \
  --output outputs/t2v.mp4

# Text-to-Image / Image-to-Video
python scripts/generate.py --prompt "A red apple on a wooden table." --task t2i --output outputs/t2i.png
python scripts/generate.py --prompt "The camera slowly zooms in." --image first.png --task i2v --output outputs/i2v.mp4

# Image Editing / Video Editing
python scripts/edit.py --source input.png --instruction "Make it a watercolor painting." --output outputs/edited.png
python scripts/edit.py --source input.mp4 --instruction "Remove the subtitle." --output outputs/edited.mp4
```

Pass `--qwen_path` / `--wan_path` to use local copies of `Qwen3.5-4B` or `Wan2.2-TI2V-5B-Diffusers`.

---

## Inference Defaults

| Task | Predictor | Semantic Plan Sampler | Video Synthesizer (Renderer) |
| :--- | :--- | :--- | :--- |
| **Text-to-Video** | Qwen3.5-4B, CFG 2.0, 20 steps | 198 tokens (3 × 66), $\rho = 0.3$ | 20 steps, text 5.0 / plan 1.0 |
| **Text-to-Image** | Qwen3.5-4B, CFG 2.0, 20 steps | 66 tokens | 20 steps, text 5.0 / plan 1.0 |
| **Image-to-Video** | 3-branch edit guidance (source 1.5, instr. 4.0), 20 steps | 198 tokens | 30 steps, CFG 5.0, image as reference tokens |
| **Image Editing** | 3-branch edit guidance (source 1.5, instr. 4.0), 20 steps | 66 tokens | 30 steps, CFG 5.0, image as reference tokens |
| **Video Editing** | 3-branch edit guidance (source 1.5, instr. 4.0), 20 steps | 198 tokens | 30 steps, CFG 5.0, per-position source path |

- `rho` controls coupled noise across temporal groups for T2V (`rho ∈ [0.0, 0.3]`; `0.0` favors larger motion, `0.3` favors stronger temporal consistency).
- Editing tasks use $\rho = 1.0$ and three-branch guidance $v = v_u + s_{\text{src}}(v_s - v_u) + s_{\text{instr}}(v_f - v_s)$.
- The synthesizer uses Wan2.2's default negative prompt and token-count-dependent dynamic flow shift $\alpha(N) = \mathrm{clip}(1 + 0.65\log_2(N/256), 1, 8)$ ($\approx 4.62$ for 121-frame $832\times 480$ clips).

---

## Repository Layout

```text
Prax/
├── configs/
│   └── prax.yaml                 # Inference configuration (121f, 832x480 @ 24fps)
├── prax/
│   ├── pipeline.py               # PraxPipeline (T2V / T2I / I2V / Image Edit / Video Edit)
│   ├── processor.py              # 1+2 key-frame layout & Qwen3.5 processor preparation
│   ├── media.py                  # Video / image IO (imageio-ffmpeg)
│   └── models/
│       ├── predictor.py          # Qwen3.5-4B + 16-layer flow-matching head
│       ├── renderer.py           # Wan2.2-TI2V-5B synthesizer (temporal RoPE, source/ref paths)
│       ├── wan22.py              # Wan2.2 transformer with semantic conditioning
│       ├── flow_matching.py      # Flow-matching head & 512-d semantic codec
│       ├── feature_utils.py      # Feature normalization utilities
│       └── qwen3_5.py            # Qwen3.5 modeling shim
├── scripts/
│   ├── download.py               # Download weights/* from tyfeld/Prax on Hugging Face
│   ├── generate.py               # T2V / T2I / I2V CLI
│   └── edit.py                   # Image / Video editing CLI
├── docs/                         # Static Project Page (ready for GitHub Pages /docs)
├── assets/                       # Paper figures for README
├── requirements.txt
└── LICENSE
```

---

## Citation

If you find Prax useful in your research, please cite our paper:

```bibtex
@article{tian2026prax,
  title   = {Plan Where You Can Predict: Continuous Visual Semantics for Video Generation},
  author  = {Tian, Ye and Tang, Chao and Shi, Qingyu and He, Wanggui and Liu, Mushui and Zhang, Aixi and Li, Jason and Jiang, Hao and Tong, Yunhai},
  journal = {arXiv preprint arXiv:2612.41068},
  year    = {2026}
}
```

## License & Acknowledgements

The Prax code and weights are released under the [Apache-2.0 License](LICENSE) for research use. Base models retain their original licenses (`Qwen/Qwen3.5-4B`: Apache-2.0; `Wan-AI/Wan2.2-TI2V-5B-Diffusers`: see its model card). Our work builds upon [Qwen3.5](https://github.com/QwenLM/Qwen3), [Wan2.2](https://github.com/Wan-Video/Wan2.2), and [DiffusionNFT](https://arxiv.org/abs/2509.16117).
