<div align="center">

# NanoVSR: Towards Real-Time Video Super-Resolution on Edge Devices

### ECCV 2026

[Filip Pawlicki](https://orcid.org/0009-0001-3375-8091) · [Marcel Kańduła](https://orcid.org/0009-0001-1314-5511) · [Marcin Pucek](https://orcid.org/0009-0003-9879-8195) · [Kamil Dobies](https://orcid.org/0009-0007-0441-2140)

Gdańsk University of Technology

[![arXiv](https://img.shields.io/badge/arXiv-2607.10495-b31b1b)](https://arxiv.org/abs/2607.10495)
[![ECCV 2026](https://img.shields.io/badge/ECCV%202026-Springer-1f5fa8)](https://doi.org/10.1007/978-3-032-37356-4_34)
[![🤗 Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-runs%20in%20your%20browser-orange)](https://huggingface.co/spaces/filippawlicki/nanovsr-live)
[![🤗 Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Model-weights-yellow)](https://huggingface.co/filippawlicki/nanovsr)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="assets/teaser.gif" width="640" alt="Bicubic upscaling vs. NanoVSR-644k output (4x)"/>

*4× video super-resolution with NanoVSR-644k — 27.2 FPS on a Jetson Orin NX (25 W). Clip in slow motion, from [REDS](https://seungjunnah.github.io/Datasets/reds.html) (CC BY 4.0).*

**[Try it live in your browser](https://huggingface.co/spaces/filippawlicki/nanovsr-live)** · [Quick start](#quick-start) · [Model zoo](#model-zoo) · [Streaming](#unidirectional-model-for-live-streams) · [Training](docs/training.md) · [Used by](#used-by)

</div>

**NanoVSR** is a family of small, fully convolutional video super-resolution models for edge devices:

- **Bidirectional recurrent** design with direct additive propagation, without optical flow or transformers.
- **Reparameterizable blocks** that fuse into plain 3×3 convolutions: no custom CUDA ops, native ONNX and TensorRT support.
- **28.64 dB on REDS4 at 27.20 FPS** (NanoVSR-644k) or **29.15 dB at 19.58 FPS** (NanoVSR-1.7M) on a Jetson Orin NX 16GB (25 W).

## News

- **2026-12**: Released **NanoVSR-226k-ONEWAY**, the unidirectional variant from the paper for live streams (no look-ahead), plus ONNX files for every model and a [live browser demo](https://huggingface.co/spaces/filippawlicki/nanovsr-live).
- **2026-09**: We presented NanoVSR at **ECCV 2026**.
- **2026-07**: Code and pretrained models are released.
- **2026-06**: NanoVSR is accepted to **ECCV 2026**! 🎉

## Quick Start

Install [PyTorch](https://pytorch.org/get-started/locally/) for your system first, then:

```bash
git clone https://github.com/filippawlicki/nanovsr.git
cd nanovsr
pip install -r requirements.txt

python demo.py --input my_clip.mp4 --compare
```

The weights are downloaded on first use. The result is saved next to the input, here as a side-by-side video with bicubic upscaling; drop `--compare` to get only the upscaled video. Use `--model` to pick `226k`, `644k` (default), `1.7m`, `5.4m` or `226k-oneway`, and `python demo.py --help` for all options. It runs on CUDA, Apple Silicon and CPU.

NanoVSR expects genuinely low-resolution input, such as 180×320 or 270×480. HD input is slow and memory-hungry.

## Model Zoo

To try the larger models on your own clip without installing anything, use the [Gradio demo](https://huggingface.co/spaces/filippawlicki/nanovsr-demo).

| Model | Params | REDS4 | Vid4 | Vimeo-90K-T | H100 (ms) | Orin NX (FPS) | Download |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: | :---: |
| NanoVSR-226k | 226k | 28.23 / 0.8057 | 25.26 / 0.7252 | 34.31 / 0.9130 | 1.910 | 43.86 | [weights](https://github.com/filippawlicki/nanovsr/releases/download/v1.0/nanovsr_226k.pth) · [ONNX](https://github.com/filippawlicki/nanovsr/releases/download/v1.1/nanovsr_226k.onnx) |
| **NanoVSR-644k** (baseline) | 644k | 28.64 / 0.8215 | 26.05 / 0.7761 | 35.00 / 0.9226 | 2.982 | 27.20 | [weights](https://github.com/filippawlicki/nanovsr/releases/download/v1.0/nanovsr_644k.pth) · [ONNX](https://github.com/filippawlicki/nanovsr/releases/download/v1.1/nanovsr_644k.onnx) |
| NanoVSR-1.7M | 1.7M | 29.15 / 0.8364 | 26.44 / 0.7964 | 35.49 / 0.9294 | 4.268 | 19.58 | [weights](https://github.com/filippawlicki/nanovsr/releases/download/v1.0/nanovsr_1.7m.pth) · [ONNX](https://github.com/filippawlicki/nanovsr/releases/download/v1.1/nanovsr_1.7m.onnx) |
| NanoVSR-5.4M | 5.4M | 29.73 / 0.8526 | 26.76 / 0.8089 | 35.85 / 0.9335 | 8.547 | 8.66 | [weights](https://github.com/filippawlicki/nanovsr/releases/download/v1.0/nanovsr_5.4m.pth) · [ONNX](https://github.com/filippawlicki/nanovsr/releases/download/v1.1/nanovsr_5.4m.onnx) |
| NanoVSR-226k-ONEWAY ([streaming](#unidirectional-model-for-live-streams)) | 151k | 28.04 / 0.8005 | 25.00 / 0.7107 | 33.98 / 0.9086 | 1.470 | – | [weights](https://github.com/filippawlicki/nanovsr/releases/download/v1.1/nanovsr_226k_oneway.pth) · [ONNX](https://github.com/filippawlicki/nanovsr/releases/download/v1.1/nanovsr_226k_oneway.onnx) |

PSNR/SSIM on RGB for REDS4 and on the Y channel for Vid4 and Vimeo-90K-T. H100: ms per frame, FP32. Orin NX: 16GB, 25 W, TensorRT FP16. Both for 180×320 input. All weights are also on [Hugging Face](https://huggingface.co/filippawlicki/nanovsr).

<details>
<summary>All architectural configurations (scaling study)</summary>

| Model | Parameters | Blocks N | Channels F | REDS4 PSNR |
| :--- | ---: | ---: | ---: | ---: |
| NanoVSR-22k | 22,107 | 3 | 10 | 27.62 |
| NanoVSR-31k | 31,153 | 4 | 12 | 27.79 |
| NanoVSR-48k | 48,245 | 4 | 16 | 27.96 |
| NanoVSR-226k | 225,797 | 8 | 32 | 28.23 |
| NanoVSR-644k | 644,245 | 12 | 48 | 28.64 |
| NanoVSR-1.7M | 1,709,605 | 20 | 64 | 29.15 |
| NanoVSR-5.4M | 5,447,365 | 30 | 96 | 29.73 |
| NanoVSR-9.6M | 9,630,309 | 30 | 128 | 29.90 |

</details>

<details>
<summary>More Jetson results (TensorRT FP16, T=15)</summary>

| Model | Resolution | Orin NX 8GB / 15 W | Orin NX 16GB / 25 W |
| :--- | :--- | ---: | ---: |
| NanoVSR-226k | 180×320 | 23.55 FPS | 43.86 FPS |
| NanoVSR-644k | 180×320 | 16.12 FPS | 27.20 FPS |
| NanoVSR-1.7M | 180×320 | 11.57 FPS | 19.58 FPS |
| NanoVSR-226k | 270×480 | 10.51 FPS | 19.55 FPS |
| NanoVSR-644k | 270×480 | 7.19 FPS | 12.82 FPS |

</details>

### Unidirectional model for live streams

The other models also read future frames, so a live stream has to wait for a full window. **NanoVSR-226k-ONEWAY**, the unidirectional variant from the [paper](https://doi.org/10.1007/978-3-032-37356-4_34) (Table 4), uses only the current and past frames. It is NanoVSR-226k without the backward branch, which leaves 151k parameters.

```python
import torch
from utils import get_pretrained, load_model

model = load_model(get_pretrained('226k-oneway'), device='cuda')
state = None
with torch.inference_mode():
    for frame in stream:                       # [1, 3, H, W], RGB in [0, 1]
        sr, state = model.step(frame, state)   # [1, 3, 4H, 4W]
```

Frames go in one at a time, but the model is still recurrent: `state` carries features from all previous frames. Passing a whole clip `[B, T, 3, H, W]` to `model(clip)` gives the same result. Reset `state` to `None` after a scene cut.

## ONNX and TensorRT

Ready-made ONNX files are in the [Model Zoo](#model-zoo). They accept any input height and width, with T=15 for the bidirectional models. For the best TensorRT speed, export with a fixed size:

```bash
wget -P checkpoints https://github.com/filippawlicki/nanovsr/releases/download/v1.0/nanovsr_644k.pth
python export_onnx.py --checkpoint checkpoints/nanovsr_644k.pth --num_frames 15 --height 180 --width 320
trtexec --onnx=checkpoints/nanovsr_644k.onnx --saveEngine=checkpoints/nanovsr_644k.engine --fp16
```

NanoVSR-226k-ONEWAY exports as a single step, `(lr, state) → (sr, new_state)`. Start with a `state` of zeros and feed `new_state` back in.

## Training and Evaluation

See [docs/training.md](docs/training.md) for the datasets, training commands and benchmark scripts.

## Used by

Independent projects that run, port or build on NanoVSR:

- [LocAvatar](https://github.com/locraftapp/locavatar) — real-time local AI avatars on CUDA, AMD HIP and MLX
- [VideoWeaver](https://www.videoweaver.app/) — browser video editor, 4× upscaling with NanoVSR-644k
- [vidcut](https://github.com/oittaa/vidcut) — video editor for Linux, Windows and macOS, NanoVSR-5.4M in its own WGSL shaders
- [NanoVSR-CPP](https://github.com/ADCa-D/NanoVSR-CPP) — C++/Vulkan port with a web UI
- [Waifu2x-Mac](https://github.com/aiden0rchad/Waifu2x-Mac) — macOS upscaler, NanoVSR on Core ML
- [synshell](https://github.com/VitaminDB/synshell) — Linux desktop shell whose video player runs NanoVSR on its own Rust/CUDA engine, [synaptix](https://github.com/VitaminDB/synaptix)
- [TinkerBox](https://github.com/RoversCode/TinkerBox) — desktop toolbox for macOS and Windows with NanoVSR-644k built in (ONNX, Core ML)
- [Kraken Upscale](https://github.com/krakenunbound/kraken-upscale) — Windows video and image upscaler, NanoVSR-644k through ONNX on CUDA
- [Lucid](https://github.com/braedonsaunders/lucid) — browser video enhancer for Apple silicon; its own single-frame model adapts the NanoVSR architecture

Using NanoVSR in your project? Open an [issue](https://github.com/filippawlicki/nanovsr/issues) or a pull request and we will add it here.

## Citation

If you find this work useful, please cite:

```bibtex
@InProceedings{pawlicki2026nanovsr,
      author    = {Pawlicki, Filip and Ka{\'n}du{\l}a, Marcel and Pucek, Marcin and Dobies, Kamil},
      title     = {NanoVSR: Towards Real-Time Video Super-Resolution on Edge Devices},
      booktitle = {Computer Vision -- ECCV 2026},
      year      = {2026},
      publisher = {Springer Nature Switzerland},
      address   = {Cham},
      pages     = {620--639},
      isbn      = {978-3-032-37356-4},
      doi       = {10.1007/978-3-032-37356-4_34},
      url       = {https://doi.org/10.1007/978-3-032-37356-4_34},
}
```

## License and Contact

Released under the [MIT License](LICENSE). For questions, open an [issue](https://github.com/filippawlicki/nanovsr/issues) or write to the corresponding author, [Filip Pawlicki](mailto:filip.pawlicki@nask.pl) (filip.pawlicki@nask.pl).
