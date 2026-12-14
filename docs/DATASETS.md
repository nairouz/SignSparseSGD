# Dataset preparation

[SignSparseSGD](../SignSparseSGD/datasets/) and [DynSignSparseSGD](../DynSignSparseSGD/datasets/) use the same data layout. For the [first experiment](../README.md), only the Describable Textures Dataset (DTD) is required. Images and split files are distributed separately.

Set the parent directory of the datasets once in your shell.

```bash
export DATASETS_ROOT="$HOME/datasets"
```

Both entry points give `DATASETS_ROOT` precedence over `--root_path`. To select a different root from the command line, run `unset DATASETS_ROOT` first. The default is `~/datasets`.

## Benchmark layout

Each dataset name links to its download instructions in the [SO dataset guide](https://github.com/nairouz/SO/blob/main/DATASETS.md). Use the case-sensitive paths below after extraction. All paths are relative to `$DATASETS_ROOT`. Place the split file or annotations **inside the dataset folder**, alongside the image directory.

| Dataset | `--dataset` | Dataset folder | Images inside the folder | Split or annotations |
| --- | --- | --- | --- | --- |
| [ImageNet-1K](https://github.com/nairouz/SO/blob/main/DATASETS.md#imagenet) | `imagenet` | `imagenet/` | `train/<class>/` and `val/<class>/` | Original partitions |
| [SUN397](https://github.com/nairouz/SO/blob/main/DATASETS.md#sun397) | `sun397` | `SUN397/` | `SUN397/` | `split_zhou_SUN397.json` |
| [FGVC-Aircraft](https://github.com/nairouz/SO/blob/main/DATASETS.md#fgvcaircraft) | `fgvc` | `fgvc_aircraft/` | `images/` | `variants.txt` and `images_variant_{train,val,test}.txt` |
| [EuroSAT](https://github.com/nairouz/SO/blob/main/DATASETS.md#eurosat) | `eurosat` | `eurosat/` | `2750/` | `split_zhou_EuroSAT.json` |
| [Stanford Cars](https://github.com/nairouz/SO/blob/main/DATASETS.md#stanfordcars) | `stanford_cars` | `StanfordCars/` | `cars_train/` and `cars_test/` | `split_zhou_StanfordCars.json` |
| [Food-101](https://github.com/nairouz/SO/blob/main/DATASETS.md#food101) | `food101` | `Food101/` | `images/` | `split_zhou_Food101.json` |
| [Oxford-IIIT Pets](https://github.com/nairouz/SO/blob/main/DATASETS.md#oxfordpets) | `oxford_pets` | `OxfordPets/` | `images/` | `split_zhou_OxfordPets.json` |
| [Flowers-102](https://github.com/nairouz/SO/blob/main/DATASETS.md#flowers102) | `oxford_flowers` | `Flower102/` | `jpg/` | `split_zhou_OxfordFlowers.json` |
| [Caltech-101](https://github.com/nairouz/SO/blob/main/DATASETS.md#caltech101) | `caltech101` | `Caltech101/` | `101_ObjectCategories/` | `split_zhou_Caltech101.json` |
| [DTD](https://github.com/nairouz/SO/blob/main/DATASETS.md#dtd) | `dtd` | `DTD/` | `images/` | `split_zhou_DescribableTextures.json` |
| [UCF101](https://github.com/nairouz/SO/blob/main/DATASETS.md#ucf101) | `ucf101` | `UCF101/` | `UCF-101-midframes/` | `split_zhou_UCF101.json` |

The [image split reader](../SignSparseSGD/datasets/oxford_pets.py) expects `train`, `val` and `test` arrays. Each entry contains a relative image path, a zero-based integer label and a class name. Paths start at the image directory in the table. Stanford Cars resolves them from `StanfordCars/` because the split already includes the image directory name. UCF101 uses the middle frame of each video.

For **ImageNet**, each partition must contain the same 1,000 class directories in the same sorted order. The [loader](../SignSparseSGD/datasets/imagenet.py) samples K support images and up to four additional validation images per class from `train/`. It evaluates on the original `val/` partition. ImageNet uses its own random crop and horizontal flip during training, even when `--use_aug` is omitted.

For **FGVC-Aircraft**, place the contents of the extracted `data/` directory directly in `fgvc_aircraft/`. The [loader](../SignSparseSGD/datasets/fgvc.py) uses the order of `variants.txt` to assign class indices.

### Reuse existing datasets

An installation prepared for [few-shot-clip-sgd](https://github.com/nairouz/few-shot-clip-sgd/blob/main/docs/DATASETS.md) can use the same root. If you prepared the files for SO, you can instead create symbolic links. For example, on Linux, these commands expose the SO paths for DTD and ImageNet without duplicating images. Run only the commands for datasets you have installed.

```bash
ln -sT dtd "$DATASETS_ROOT/DTD"
ln -sT images/train "$DATASETS_ROOT/imagenet/train"
ln -sT images/val "$DATASETS_ROOT/imagenet/val"
```

## Check a DTD installation

Extract the [DTD images](https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz) under the data root. Rename the extracted `dtd/` directory to `DTD/` or use the link above. Save the [fixed split](https://drive.google.com/file/d/1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x/view?usp=sharing) as `DTD/split_zhou_DescribableTextures.json`. This check reads the split and verifies the image paths before downloading CLIP weights or using a GPU.

```bash
python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["DATASETS_ROOT"]).expanduser() / "DTD"
split = json.loads((root / "split_zhou_DescribableTextures.json").read_text())
for partition in ("train", "val", "test"):
    rows = split[partition]
    labels = {int(label) for _, label, _ in rows}
    if labels != set(range(47)):
        raise ValueError(f"Expected labels 0 to 46 in {partition}")
    for path, _, _ in rows:
        image = root / "images" / path
        if not image.is_file():
            raise FileNotFoundError(image)
    print(f"{partition}: {len(rows)} images, {len(labels)} classes")
PY
```

## Base-to-new evaluation

The standard `--exp few-shot` protocol samples `--shots` training images per class using `--seed`. For `--exp base-to-new`, provide an **additional class partition** in `--split_dir` (default `~/splits`). The filename is `<dataset>_seed_<seed>.json`, for example `dtd_seed_1.json`. The two arrays must be disjoint and together cover all class indices. The entry point filters training images to base classes and evaluates base and new classes separately.

A four-class example illustrates the file format.

```json
{"base": [0, 3], "new": [1, 2]}
```

The paper uses one random, approximately equal partition per dataset and seed. Reuse the same partition across shots, methods and backbones. Exact replication requires the original class partitions, which are not bundled. The following command generates **a new DTD partition** for an independent run. It preserves any existing file.

```bash
python - <<'PY'
import json
import random
from pathlib import Path

seed = 1
labels = list(range(47))
random.Random(seed).shuffle(labels)
cut = (len(labels) + 1) // 2
output = Path.home() / "splits" / f"dtd_seed_{seed}.json"
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("x") as stream:
    json.dump({"base": sorted(labels[:cut]), "new": sorted(labels[cut:])}, stream)
print(output)
PY
```

Use `--exp base-to-new --dataset dtd --seed 1 --split_dir "$HOME/splits"` with the training options in the [README](../README.md).
