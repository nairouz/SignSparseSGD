"""Command-line arguments and random seeds for DynSignSparseSGD."""

import random
import argparse
import numpy as np
import torch


def set_random_seed(seed):
    """Seed Python, NumPy, and PyTorch on the CPU and all CUDA devices."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_arguments():
    """Parse a single run and choose the checkpoint directory by augmentation."""
    parser = argparse.ArgumentParser(
        description="Run DynSignSparseSGD for few-shot CLIP adaptation."
    )
    parser.add_argument('--seed', default=1, type=int, help='Sampling and training seed.')
    parser.add_argument(
        '--device', type=str, default="cuda" if torch.cuda.is_available() else "cpu",
        help="Model device, e.g. cuda:0. The training loop requires CUDA."
    )

    # Dataset and class partitions
    parser.add_argument(
        '--root_path', type=str, default='~/datasets',
        help='Dataset root. DATASETS_ROOT takes precedence when set.'
    )
    parser.add_argument(
        "--split_dir", default="~/splits",
        help="Directory of <dataset>_seed_<seed>.json base-to-new class partitions."
    )
    parser.add_argument('--dataset', type=str, default='dtd', help='Dataset key from datasets/__init__.py.')
    parser.add_argument('--shots', default=16, type=int, help='Labeled training images per class.')

    # Backbone and parameter scope
    parser.add_argument('--backbone', default='ViT-B/16', type=str, help='CLIP backbone, e.g. ViT-B/16.')
    parser.add_argument(
        '--position', type=str, default='all',
        choices=['bottom', 'mid', 'up', 'half-up', 'half-bottom', 'all', 'top3'],
        help='Transformer blocks eligible for adaptation in the chosen encoders.'
    )
    parser.add_argument(
        '--encoder', type=str, choices=['text', 'vision', 'both'], default='both',
        help='Select the text encoder, vision encoder or both.'
    )

    # Optimization
    parser.add_argument(
        '--optimizer', type=str, default='SGD', choices=['Adam', 'SGD'],
        help='Legacy label for output files. Keep SGD for sparse sign training.'
    )
    parser.add_argument('--lr', default=1e-4, type=float, help='Base rate. Sparse signs use 0.1 times this rate.')
    parser.add_argument("--max_epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument('--batch_size', default=64, type=int, help='Images per training batch.')
    parser.add_argument(
        '--density_ratio', default=0.01, type=float,
        help='Selected fraction per tensor. Use 0.001 for the paper protocol (default %(default)s).'
    )
    parser.add_argument(
        '--static_mask', type=lambda x: x.lower() == 'true', default=False, metavar='BOOL',
        help='True fixes the initial support. False enables mask refresh (default %(default)s).'
    )
    parser.add_argument(
        '--sparse_mode', type=str, default='topk', choices=['topk', 'random'],
        help='Select coordinates by absolute gradient magnitude (topk) or uniform sampling.'
    )
    parser.add_argument(
        "--mask_refresh", type=int, default=1,
        help="Dynamic masks refresh at multiples of this update count. Use 1 for DynSignSparseSGD."
    )
    parser.add_argument(
        '--use_aug', action='store_true',
        help='Use random crops and flips. ImageNet applies its own training transforms.'
    )

    # Checkpoint paths and evaluation
    parser.add_argument(
        '--eval_only', default=False, action='store_true',
        help='Evaluate a saved CLIP checkpoint without training.'
    )
    parser.add_argument(
        '--save_path', default='models',
        help='Checkpoint directory. The default resolves to models_with_aug or models_without_aug.'
    )
    parser.add_argument(
        '--exp', default='few-shot',
        choices=['few-shot', 'domain-generalization', 'cross-transfer', 'base-to-new'],
        help='Choose few-shot adaptation, source checkpoint evaluation on a new domain or dataset, '
             'or adaptation on base classes with separate base and new evaluation.'
    )
    parser.add_argument(
        '--source_dataset', type=str, default='imagenet',
        help="Dataset used to name the source checkpoint for transfer evaluation."
    )
    parser.add_argument(
        '--weight_file', type=str, default=None,
        help="Explicit path to a CLIP state dictionary. Otherwise infer the filename under --save_path."
    )
    args = parser.parse_args()
    if args.save_path is None or args.save_path == 'models':
        args.save_path = 'models_with_aug' if args.use_aug else 'models_without_aug'
    return args
