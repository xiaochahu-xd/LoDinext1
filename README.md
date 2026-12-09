# LoDiNeXt: A Spatial-Adaptive ConvNeXt Network for Neutrophil Nuclear Lobe Classification

LoDiNeXt is a PyTorch model for five-class neutrophil nuclear lobe classification. It adds the Spatially Adaptive Local–Directional (SALD) module to ConvNeXtV2-Base.

![LoDiNeXt architecture and SALD module](assets/architecture.png)

## Repository Scope

The repository provides the LoDiNeXt and SALD implementation, reference image preprocessing and sampling, and scripts for training and evaluation on custom single-cell microscopy datasets.

## Environment

Use Python 3.10 or newer. The reference dependencies are PyTorch 2.5.1, torchvision 0.20.1, and timm 1.0.27. Use a PyTorch build that supports your device.

```bash
python -m pip install -r requirements.txt
```

## Quick Start

Run a CPU forward check with randomly initialized parameters and a synthetic input of shape `(1, 3, 384, 384)`.

```bash
python -m models.lodinext
```

The check reports an output shape of `(1, 5)` and 299,179 SALD parameters, approximately 0.34% of the five-class backbone's parameter count.

## Training and Evaluation on Custom Data

Provide CSV manifests with three columns. `image_path` is relative to the image root. Class indices 0–4 correspond to band, 2-lobed, 3-lobed, 4-lobed, and ≥5-lobed.

```csv
sample_id,image_path,target_index
sample_0001,cell_0001.png,0
sample_0002,cell_0002.png,4
```

Set the path variables below to your own paths before running these commands. Use the checkpoint reported by the training script for `CHECKPOINT`.

```bash
python train.py --config configs/lodinext.json --train-csv "$TRAIN_CSV" --val-csv "$VAL_CSV" --data-root "$DATA_ROOT" --output-dir "$TRAIN_OUTPUT_DIR"
python eval.py --config configs/lodinext.json --checkpoint "$CHECKPOINT" --test-csv "$TEST_CSV" --data-root "$DATA_ROOT" --output-dir "$EVAL_OUTPUT_DIR"
```

Training uses validation accuracy for checkpoint selection and early stopping. Run either script with `--help` for its complete argument list.

## Data and Pretrained Weights Availability

The clinical single-cell microscopy dataset and trained LoDiNeXt weights are not publicly distributed. Academic requests for de-identified data may be directed to the corresponding author and are subject to institutional review and applicable data-use requirements.

### License

The source code is available under the [MIT License](LICENSE).
