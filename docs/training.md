# Training and Evaluation

[← Back to the README](../README.md)

Tested with Python 3.13, PyTorch 2.10.0 and CUDA 12.8 on H100 GPUs; TensorRT 10.3 on Jetson Orin NX. Run all commands from the repository root.

## Data Preparation

We train on **Vimeo-90K** (phase 1) and **REDS** (phase 2), and evaluate on **REDS4**, **Vid4** and **Vimeo-90K-T**.

1. **REDS** — download `train_sharp` (GT) and `train_sharp_bicubic` (LR, X4) from the [official REDS page](https://seungjunnah.github.io/Datasets/reds.html). The four REDS4 clips (`000`, `011`, `015`, `020`) are excluded from training automatically and used for testing.
2. **Vimeo-90K** — download the septuplet dataset from the [OpenDataLab page](https://opendatalab.com/OpenDataLab/Vimeo90K) (includes `sep_trainlist.txt` / `sep_testlist.txt`). The 4× LR frames (`vimeo_septuplet_matlabLRx4`) are generated with MATLAB bicubic downsampling, following standard practice ([BasicSR guide](https://github.com/XPixelGroup/BasicSR/blob/master/docs/DatasetPreparation.md)). If the LR folder is missing, the training dataloader falls back to on-the-fly PIL bicubic downsampling — convenient for a quick start, but use the MATLAB LR data to reproduce paper numbers.
3. **Vid4** — download GT and BIx4 using [MMagic dataset guide](https://github.com/open-mmlab/mmagic/blob/main/docs/en/user_guides/dataset_prepare.md).

Organize everything under `data/`:

```
data/
├── REDS/
│   ├── GT/
│   │   └── train/
│   │       └── train_sharp/                # 000, 001, ..., 269
│   └── LR/
│       └── train/
│           └── train_sharp_bicubic/
│               └── X4/                     # 000, 001, ..., 269
├── vimeo_septuplet/
│   ├── sequences/                          # 00001/0001/im1.png ... im7.png
│   ├── sep_trainlist.txt
│   └── sep_testlist.txt
├── vimeo_septuplet_matlabLRx4/
│   └── sequences/
└── Vid4/
    ├── GT/                                 # calendar, city, foliage, walk
    └── BIx4/
```

## Training

The two-stage curriculum is handled automatically: 7-frame Vimeo-90K sequences for the first 50k iterations, then 30-frame REDS sequences until 150k. 256×256 GT patches, Charbonnier loss, cosine annealing from 3e-4 to 1e-7, BF16 AMP and gradient clipping are the script defaults.

**Multi-GPU (paper setup)** — launch with `torchrun`; the paper uses 4 GPUs with a per-GPU batch size of 3 (**global batch size 12**):

```bash
# NanoVSR-644k (baseline)
torchrun --nproc_per_node=4 train.py \
    --vimeo_root data/vimeo_septuplet \
    --reds_root data/REDS \
    --output_dir experiments/nanovsr_644k \
    --num_blocks 12 \
    --num_feat 48 \
    --batch_size 3
```

**Single GPU** — run the same script with plain `python` (DDP is bypassed automatically):

```bash
python train.py \
    --vimeo_root data/vimeo_septuplet \
    --reds_root data/REDS \
    --output_dir experiments/nanovsr_644k \
    --num_blocks 12 \
    --num_feat 48 \
    --batch_size 12
```

The global batch size is `#GPUs × --batch_size`; to reproduce paper results keep it at 12 (reduce `--batch_size` if you run out of memory, at the cost of a slightly different training trajectory).

To train other variants, change the architecture flags according to the [scaling table](../README.md#model-zoo), e.g. `--num_blocks 8 --num_feat 32` for NanoVSR-226k or `--num_blocks 20 --num_feat 64` for NanoVSR-1.7M.

<details>
<summary>All training options</summary>

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--vimeo_root` | — | Path to `vimeo_septuplet/` |
| `--reds_root` | — | Path to `REDS/` |
| `--output_dir` | `output_auto_curriculum` | Checkpoint directory |
| `--num_feat` | 32 | Feature channels F |
| `--num_blocks` | 8 | Propagation blocks N per direction |
| `--batch_size` | 3 | Per-GPU batch size |
| `--lr` | 3e-4 | Initial learning rate |
| `--patch_size` | 256 | GT patch size |
| `--switch_iter` | 50000 | Iteration to switch Vimeo-90K → REDS |
| `--total_iterations` | 150000 | Total iterations |
| `--long_num_frames` | 30 | Sequence length in the REDS phase |
| `--num_workers` | 10 | Dataloader workers per GPU |

</details>

## Evaluation

A single command runs the model on the benchmarks and reports PSNR/SSIM with the paper's protocol (REDS4 in RGB; Vid4 and Vimeo-90K-T on the Y channel; Vimeo-90K-T on the center frame of each septuplet). The architecture is detected from the checkpoint and the model is automatically reparameterized into its fused deploy form:

```bash
wget -P checkpoints https://github.com/filippawlicki/nanovsr/releases/download/v1.0/nanovsr_644k.pth
python evaluate.py --checkpoint checkpoints/nanovsr_644k.pth --data_root data
```

- `--datasets REDS4 Vid4` evaluates a subset; benchmarks missing under `--data_root` are skipped.
- `--save_images` additionally writes the SR frames to `results/NanoVSR/{REDS4,Vid4,Vimeo90K}/<clip>/` (off by default).

Pre-computed SR frames — e.g. produced by a TensorRT engine — can be scored directly, without running the model:

```bash
python evaluate.py --datasets REDS4 \
    --sr_root results/trt/REDS4 \
    --gt_root data/REDS/GT/train/train_sharp
```

Released checkpoints store the multi-branch training topology. `demo.py`, `evaluate.py` and `export_onnx.py` fuse them into the single-branch deploy form on load.
