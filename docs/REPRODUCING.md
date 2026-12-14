# Reproducing the few-shot CLIP experiments

[Paper](https://arxiv.org/abs/2611.08800) · [Supplementary material](../Supplementary.pdf) · [Dataset preparation](DATASETS.md) · [Repository overview](../README.md)

The repository contains the static and dynamic optimizers and their CLIP training code. The examples below use Bash from the repository root. Run the [installation commands](../README.md#installation) once. The standalone optimizer example needs only PyTorch.

## Update rule

For trainable tensor $r$ with $d_r$ coordinates, the optimizer selects the $k_r$ largest absolute gradient entries within that tensor. The quota and coordinate step in the paper are

$$
k_r = \max(1,\lfloor \rho d_r \rfloor), \qquad \lambda = 0.1\eta.
$$

With zero weight decay, the update on index set $S_{t,r}$ is

$$
\theta_{t+1,i} = \theta_{t,i} - \lambda\,\mathbf{1}\{i\in S_{t,r}\}\,\operatorname{sign}(g_{t,i}).
$$

| Method | Selection rule | Arguments |
| --- | --- | --- |
| [SignSparseSGD](../SignSparseSGD/optimizers/SignSparseSGD.py) | Keep the indices from the first optimizer update for each tensor. | `--static_mask True` |
| [DynSignSparseSGD](../DynSignSparseSGD/optimizers/SignSparseSGD.py) | Recompute the indices from the current gradient at every update. | `--static_mask False --mask_refresh 1` |

Both methods compute dense gradients. The sparse update stores flat indices and a step counter for each tensor. The optimizer reads the current gradient signs even when the indices stay fixed. A selected coordinate with a zero gradient does not move. After the step, the optimizer clears each processed gradient. Automatic mixed precision may skip updates with nonfinite gradients.

## Two-step PyTorch example

The two directories expose the same class, `SignSparseSGD`. This example uses the shared implementation to show how the selected coordinates change. A four-element tensor and density 0.5 make the two selected coordinates easy to inspect.

```python
import torch
from SignSparseSGD.optimizers.SignSparseSGD import SignSparseSGD

for fixed in (True, False):
    p = torch.nn.Parameter(torch.zeros(4))
    optimizer = SignSparseSGD(
        [p], lr=1e-4, density_ratio=0.5, static_mask=fixed, mask_refresh=1
    )
    supports = []
    for gradient in ([5.0, -4.0, 1.0, 0.0], [-2.0, 1.0, 8.0, -7.0]):
        optimizer.zero_grad(set_to_none=True)
        loss = (p * torch.tensor(gradient)).sum()
        loss.backward()
        optimizer.step()
        supports.append(sorted(optimizer.state[p]["mask"].tolist()))
    print("Static" if fixed else "Dynamic", supports)
```

Expected output

```text
Static [[0, 1], [0, 1]]
Dynamic [[0, 1], [2, 3]]
```

The first gradient selects indices 0 and 1. At step two, the static optimizer reverses the previous updates at these two indices. The dynamic optimizer updates indices 2 and 3. For a neural network, pass its trainable parameters and replace the example loss with the task loss. Use `density_ratio=0.001` for the paper configuration.

## Benchmark configuration

| Setting | Paper protocol |
| --- | --- |
| Environment | Python 3.10.16, PyTorch 2.5.1, CUDA 12.4 |
| CLIP backbones for all-to-all evaluation | `ViT-B/32`, `ViT-B/16`, `ViT-L/14` |
| CLIP backbones for base-to-new evaluation | `ViT-B/32`, `ViT-B/16` |
| Labeled examples per class | 1, 2, 4, 8, 16 |
| Seeds | 1, 2, 3 |
| Training | 30 epochs, batch size 64, final checkpoint |
| Trainable scope | All Transformer blocks in both encoders, including biases and layer normalization parameters |
| Selection | Top absolute gradients per tensor, nominal density $\rho=0.001$ |
| Learning rate and sign step | $\eta=10^{-4}$ and $\lambda=10^{-5}$ |
| Augmentation | Random resized crops and horizontal flips |

The [training loop](../SignSparseSGD/train.py) freezes all model parameters and then enables the chosen residual blocks. It encodes the class names with the dataset prompt and normalizes both image and text features. Training multiplies the cosine similarities by 100 before computing cross-entropy. Evaluation predicts the class with the highest cosine similarity.

**Use explicit settings.** The dynamic entry point defaults to a density of 0.01. The constructor itself defaults to a fixed mask and a learning rate of 0.001. The commands below set the benchmark parameters explicitly. The legacy `--optimizer` option supplies a file label. Both training scripts instantiate `SignSparseSGD`. Leave the label at its default, `SGD`.

## All-to-all evaluation

Prepare the [DTD images and fixed split](DATASETS.md#check-a-dtd-installation). The following example trains both methods with the same one-shot support sampling seed. The subshells keep the two sets of outputs separate.

```bash
export DATASETS_ROOT="$HOME/datasets"

for method in SignSparseSGD DynSignSparseSGD; do
  (
    cd "$method" || exit 1
    mkdir -p results_with_aug
    fixed=True
    if [ "$method" = DynSignSparseSGD ]; then fixed=False; fi
    python main.py --exp few-shot --dataset dtd --shots 1 --seed 1 \
      --backbone ViT-B/16 --encoder both --position all --use_aug \
      --max_epochs 30 --batch_size 64 --lr 1e-4 --density_ratio 0.001 \
      --sparse_mode topk --static_mask "$fixed" --mask_refresh 1
  ) || break
done
```

For a different experiment, change `--dataset`, `--shots`, `--seed` and `--backbone`. Use the [loader keys](DATASETS.md#benchmark-layout) exactly as listed. The paper reports the mean top-1 test accuracy over three seeds for each dataset. For a fixed backbone and shot count, average the 11 dataset means with equal weight. Appendix J.1 reports the individual results.

## Base-to-new evaluation

Prepare a [class partition](DATASETS.md#base-to-new-evaluation) for the selected dataset and seed. The example uses `$HOME/splits/dtd_seed_1.json`. Reuse that file across both methods. Training restricts the images and text prompts to base classes. Evaluation scores base and new images against their respective class sets.

```bash
(
  cd DynSignSparseSGD || exit 1
  mkdir -p results_with_aug
  python main.py --exp base-to-new --dataset dtd --shots 16 --seed 1 \
    --split_dir "$HOME/splits" --backbone ViT-B/16 \
    --encoder both --position all --use_aug --max_epochs 30 \
    --batch_size 64 --lr 1e-4 --density_ratio 0.001 \
    --sparse_mode topk --static_mask False --mask_refresh 1
)
```

The results file records base accuracy, new accuracy and their harmonic mean. Use the per-run harmonic mean when aggregating these scores. The paper averages the per-dataset results across datasets. Computing the harmonic mean of the two final aggregate accuracies gives a different statistic.

## Outputs and checkpoint evaluation

All paths below are relative to the working directory of `main.py`. Create the results directory before training. The code creates the timing and checkpoint directories as needed.

| Output with `--use_aug` | Contents |
| --- | --- |
| `results_with_aug/final_results_*.txt` | Comma-separated final training accuracy, top-1 test accuracy and loss with run identifiers |
| `results_with_aug/b2n_results_*.txt` | Base, new and harmonic-mean accuracies for base-to-new runs |
| `time_memory_with_aug/time_memory/*.txt` | Training-loop seconds and peak CUDA allocation in GiB, labeled `GB` in the file |
| `models_with_aug/*.pt` | Full model state dictionary for `--exp few-shot` |

Without `--use_aug` the directories end in `_without_aug`. The ImageNet loader retains its own training transforms. Base-to-new training writes metrics without saving a checkpoint. The model checkpoint does not include the optimizer state.

To evaluate the dynamic checkpoint from the one-shot example, run

```bash
(
  cd DynSignSparseSGD || exit 1
  python main.py --exp few-shot --dataset dtd --shots 1 --seed 1 \
    --backbone ViT-B/16 --use_aug --eval_only \
    --weight_file models_with_aug/dataset_dtd_shots_1_backbone_ViT-B-16_opt_sgd_seed_1.pt
)
```

The script prints zero-shot accuracy before loading the specified checkpoint. The second test accuracy is the result for the adapted model.

**Repeated runs.** Results files append rows. Timing files and checkpoints with the same path are overwritten. File names omit the density, learning rate and mask policy. Keep separate working directories when varying these settings. `--save_path` changes only the checkpoint directory.

For the full argument list, use `python SignSparseSGD/main.py --help` or `python DynSignSparseSGD/main.py --help` from the repository root.
