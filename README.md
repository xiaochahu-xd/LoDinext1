# LoDiNeXt

LoDiNeXt classifies neutrophil nuclear lobulation from an RGB cell image. It adds spatially adaptive fusion of local and directional features after the third stage of a ConvNeXtV2-Base backbone.

## Installation

Install the dependencies in a Python environment with a PyTorch build suitable for your device.

```bash
python -m pip install -r requirements.txt
```

## Weights

Run `python download_weights.py` to fetch the parts from [release v1.0.0](https://github.com/xiaochahu-xd/lodinext/releases/tag/v1.0.0) and assemble them into `weights/lodinext.pth`. The script verifies the SHA-256 of the complete model state dictionary: `e425a4e567b7133f33cbb97f5bad2e189004ad4970f175d59ba468f3c4f5dafd`.

## Prepare inputs

Supply a CSV manifest for each split with columns `sample_id,image_path,target_index`. Each row refers to one image. Use unique sample IDs and paths relative to the directory passed as `--data-root`. An optional `sha256` column enables image checksum validation.

| Class index | Label |
| ---: | --- |
| 0 | Band |
| 1 | 2 lobes |
| 2 | 3 lobes |
| 3 | 4 lobes |
| 4 | 5 or more lobes |

## Evaluate

```bash
python eval.py --checkpoint weights/lodinext.pth \
  --test-csv /path/to/test.csv --data-root /path/to/images \
  --output-dir outputs/evaluation --device cuda
```

The command writes image-level predictions, metrics, and a confusion matrix to a new directory. For CPU inference, use `--device cpu`.

## Train

```bash
python train.py --train-csv /path/to/train.csv --val-csv /path/to/val.csv \
  --data-root /path/to/images --output-dir outputs/training --device cuda
```

Training uses the ImageNet-pretrained backbone by default. To initialize offline, supply the matching backbone weights via `--pretrained-path`. Training compares raw and exponential moving average weights on the validation set and prints the selected checkpoint path.

The model and fusion block are in `models/`, image loading and transforms in `data/`, and training and evaluation routines in `engine/`. The default configuration is `configs/lodinext.json`.
