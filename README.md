<h2 align="center">On the Few-Shot Adaptation of Vision-Language Models:<br>A Few Gradient Signs Are&nbsp;All&nbsp;You&nbsp;Need</h2>

<p align="center">
  <strong>AAAI 2027</strong><br>
  <a href="https://scholar.google.com/citations?user=pJm5B2YAAAAJ&amp;hl=en">Nairouz&nbsp;Mrabah</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?user=29vyUccAAAAJ&amp;hl=en">Ismail&nbsp;Ben&nbsp;Ayed</a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://scholar.google.ca/citations?user=SO-FFrgAAAAJ&amp;hl=en">Mahdi&nbsp;S.&nbsp;Hosseini</a><sup>2</sup> &nbsp;·&nbsp;
  <a href="https://scholar.google.ca/citations?user=TmfbdagAAAAJ&amp;hl=en">Eric&nbsp;Granger</a><sup>1</sup><br>
  <sup>1</sup>&nbsp;École de technologie supérieure, Montréal &nbsp;&nbsp; <sup>2</sup>&nbsp;Concordia University, Montréal
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.08800"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="Supplementary.pdf"><strong>Supplementary material</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="docs/DATASETS.md">Datasets</a> &nbsp;·&nbsp;
  <a href="docs/REPRODUCING.md">Reproduction&nbsp;guide</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

![SignSparseSGD and DynSignSparseSGD select high-magnitude gradient coordinates in the image and text encoders and apply fixed-magnitude sign updates.](assets/method.png)

*Figure 2 from the paper.* **SignSparseSGD** selects coordinates on the first minibatch and keeps them fixed. **DynSignSparseSGD** repeats the selection at each step. Both use the current gradient sign to update each selected coordinate.

## Abstract

The limited supervision available for the few-shot adaptation of vision-language models makes gradient estimation particularly noisy. We find that the gradient magnitudes are severely miscalibrated, while the signs of a small top-magnitude subset remain informative. This motivates *SignSparseSGD* and *DynSignSparseSGD*, two optimizers without moment buffers that use gradient magnitudes only to select where to update and fixed-magnitude signs to decide how to update. The static variant fixes the support after the first minibatch. The dynamic variant refreshes it at every step. Across 11 datasets, three CLIP backbones, and five shot levels, the proposed methods are competitive with or outperform parameter-efficient and optimization-based baselines on average, while exhibiting markedly lower sensitivity to long training schedules. They introduce no task-specific modules, maintain no first- or second-moment optimizer states, and use one shared configuration across datasets, backbones, and shot levels.

## Main results

Mean top-1 accuracy (%) in the all-to-all setting across **11 datasets** and **three seeds**. Each column gives the number of labeled images per class. The values are from Table 2 of the paper.

| CLIP backbone | Optimizer | 1 shot | 2 shots | 4 shots | 8 shots | 16 shots |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| ViT-B/32 | SignSparseSGD | 66.4 | 69.6 | 71.8 | 74.4 | 77.4 |
| ViT-B/32 | DynSignSparseSGD | **67.9** | **71.0** | **73.4** | **76.2** | **79.0** |
| ViT-B/16 | SignSparseSGD | 71.5 | 74.2 | 76.6 | 78.8 | 81.5 |
| ViT-B/16 | DynSignSparseSGD | **72.7** | **75.4** | **77.8** | **80.0** | **82.8** |
| ViT-L/14 | SignSparseSGD | 77.8 | 80.6 | 82.3 | 84.4 | 86.4 |
| ViT-L/14 | DynSignSparseSGD | **78.5** | **81.1** | **83.1** | **85.1** | **87.1** |

[Appendix J](Supplementary.pdf#page=39) reports per-dataset results and base-to-new evaluation. [Appendix T](Supplementary.pdf#page=91) covers cross-dataset transfer, training costs, checkpoint storage and gradient diagnostics.

## Quick start

The CLIP experiments use a CUDA GPU. To try the optimizer on a CPU without datasets or pretrained weights, see the [two-step PyTorch example](docs/REPRODUCING.md#two-step-pytorch-example).

### Installation

```bash
git clone https://github.com/nairouz/SignSparseSGD.git
cd SignSparseSGD
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

### Datasets

The benchmark includes ImageNet-1K, SUN397, FGVC-Aircraft, EuroSAT, Stanford Cars, Food-101, Oxford-IIIT Pets, Flowers-102, Caltech-101, DTD and UCF101. The [dataset guide](docs/DATASETS.md#benchmark-layout) lists the download instructions, folder names, split files and command-line identifiers for all 11 datasets.

### First experiment

[Prepare DTD](docs/DATASETS.md#check-a-dtd-installation) and set `DATASETS_ROOT` to the directory containing `DTD/`. From the repository root, run one-shot adaptation with CLIP ViT-B/16. The first run downloads the pretrained weights to `~/.cache/clip`.

```bash
export DATASETS_ROOT="$HOME/datasets"
(
  cd DynSignSparseSGD || exit 1
  mkdir -p results_with_aug
  python main.py --exp few-shot --dataset dtd --shots 1 --seed 1 \
    --backbone ViT-B/16 --encoder both --position all --use_aug \
    --max_epochs 30 --batch_size 64 --lr 1e-4 --density_ratio 0.001 \
    --sparse_mode topk --static_mask False --mask_refresh 1
)
```

For **SignSparseSGD**, use `cd SignSparseSGD` and `--static_mask True`. Keep `--density_ratio 0.001` explicit for both methods. The dynamic entry point defaults to `0.01`.

The run writes final accuracy to `results_with_aug/`, resource measurements to `time_memory_with_aug/` and model weights to `models_with_aug/` inside the chosen method directory. The [reproduction guide](docs/REPRODUCING.md) covers both methods, base-to-new evaluation, checkpoint loading and the experimental protocol.

## Implementation

| Component | SignSparseSGD | DynSignSparseSGD |
| :--- | :--- | :--- |
| Training entry point | [main.py](SignSparseSGD/main.py) | [main.py](DynSignSparseSGD/main.py) |
| Support selection and sign update | [Optimizer](SignSparseSGD/optimizers/SignSparseSGD.py) | [Optimizer](DynSignSparseSGD/optimizers/SignSparseSGD.py) |
| Trainable layers, training and evaluation | [train.py](SignSparseSGD/train.py) | [train.py](DynSignSparseSGD/train.py) |
| Command-line options | [run_utils.py](SignSparseSGD/run_utils.py) | [run_utils.py](DynSignSparseSGD/run_utils.py) |

Both entry points use the same PyTorch optimizer class. The `static_mask` argument determines whether the selected indices stay fixed. The [update rule](docs/REPRODUCING.md#update-rule) explains the per-tensor budget and the relation between the learning rate and the coordinate step.

## Citation

If you use this work, please cite our AAAI paper.

```bibtex
@inproceedings{mrabah2027signsparsesgd,
  title     = {On the Few-Shot Adaptation of Vision-Language Models: A Few Gradient Signs Are All You Need},
  author    = {Mrabah, Nairouz and Ben Ayed, Ismail and Hosseini, Mahdi S. and Granger, Eric},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2611.08800}
}
```

<details>
<summary>BibTeX for the arXiv preprint</summary>

```bibtex
@misc{mrabah2026signsparsesgd,
  title         = {On the Few-Shot Adaptation of Vision-Language Models: A Few Gradient Signs Are All You Need},
  author        = {Mrabah, Nairouz and Ben Ayed, Ismail and Hosseini, Mahdi S. and Granger, Eric},
  year          = {2026},
  eprint        = {2611.08800},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.08800}
}
```

</details>

## Acknowledgments

The experiments used computing resources provided by the Digital Research Alliance of Canada. N. Mrabah acknowledges a B3 postdoctoral fellowship from the Fonds de recherche du Québec (FRQ), Nature et technologies (award 2011136, [doi:10.69777/2011136](https://doi.org/10.69777/2011136)).

We build on [OpenAI CLIP](https://github.com/openai/CLIP) and the few-shot data pipelines described in the [source acknowledgments](docs/NOTICES.md).
