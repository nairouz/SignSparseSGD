# SignSparseSGD and DynSignSparseSGD

**[On the Few-Shot Adaptation of Vision-Language Models: A Few Gradient Signs Are All You Need](https://arxiv.org/abs/2611.08800)**  
Nairouz Mrabah, Ismail Ben Ayed, Mahdi S. Hosseini and Eric Granger · AAAI 2027

[Supplementary material (PDF)](Supplementary.pdf)

The two optimizers select coordinates by absolute gradient magnitude within each trainable tensor. They use the current gradient signs to update the selected coordinates. [SignSparseSGD](SignSparseSGD/optimizers/SignSparseSGD.py) fixes the mask at the first successful optimizer step. [DynSignSparseSGD](DynSignSparseSGD/optimizers/SignSparseSGD.py) recomputes it at each step.

## Setup

The experiments used Python 3.10.16, PyTorch 2.5.1 and CUDA 12.4. The training scripts use CUDA mixed precision and GPU memory counters. In a Python 3.10 environment with a compatible NVIDIA driver, install the dependencies for the proposed methods.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy scipy pillow ftfy regex tqdm gdown
```

The CLIP loader downloads the pretrained weights to `~/.cache/clip` on first use. Obtain the datasets and splits separately. The [CLIP-LoRA data guide](https://github.com/MaxZanella/CLIP-LoRA/blob/main/DATASETS.md) describes the datasets. Check the case-sensitive paths in the [dataset loaders](SignSparseSGD/datasets). For example, DTD requires `DTD/images/` and `DTD/split_zhou_DescribableTextures.json` under the data root.

## Run a one-shot experiment

From the repository root, set `DATASETS_ROOT` to the parent of the dataset folders. This variable takes precedence over `--root_path`. The following commands run both methods in separate directories. Each directory contains its own command-line parser, training loop and output files.

```bash
export DATASETS_ROOT=/path/to/datasets
for method in SignSparseSGD DynSignSparseSGD; do
  (
    cd "$method" || exit 1
    mkdir -p results_with_aug
    static=True
    if [ "$method" = DynSignSparseSGD ]; then static=False; fi
    python main.py --exp few-shot --dataset dtd --shots 1 --seed 1 \
      --backbone ViT-B/16 --encoder both --position all --use_aug \
      --batch_size 64 --max_epochs 30 --lr 1e-4 --density_ratio 0.001 \
      --sparse_mode topk --static_mask "$static" --mask_refresh 1
  ) || exit 1
done
```

- The sparse branch selects `max(1, floor(density_ratio * tensor_size))` entries per tensor. A nonzero selected gradient gives a step of `0.1 * lr`, or `1e-5` above. The command sets the paper's density explicitly because the dynamic runner defaults to `0.01`.
- The paper uses seeds 1, 2 and 3, shot counts 1, 2, 4, 8 and 16, and CLIP ViT-B/16, ViT-B/32 and ViT-L/14. For base-to-new evaluation, use `--exp base-to-new --split_dir /path/to/splits`. Provide one `<dataset>_seed_<seed>.json` per split with `base` and `new` arrays of zero-based class indices.
- Training writes final metrics to `results_with_aug/`, timing and GPU memory to `time_memory_with_aug/`, and few-shot checkpoints to `models_with_aug/`. Without `--use_aug`, create `results_without_aug/`. Run separate configurations in separate working directories when varying the density or learning rate. These values are absent from output filenames.

This release contains the two proposed methods. The benchmark images, split files and trained checkpoints must be obtained or generated separately.

See [third-party notices](third_party/README.md) for attribution and license texts.
