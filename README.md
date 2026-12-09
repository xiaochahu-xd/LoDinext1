# LoDiNeXt

LoDiNeXt classifies neutrophil nuclei into five lobulation classes using a ConvNeXtV2-Base backbone with spatially adaptive local and directional feature fusion.

## Architecture

![Figure 4. LoDiNeXt architecture and SALD module](assets/architecture.png)

## Usage

```bash
python -m pip install -r requirements.txt
python train.py --help
python eval.py --help
python compare_predictions.py --help
```

Supply your own image root, CSV manifests and output directory at runtime. Evaluation also requires a checkpoint. Each manifest uses `sample_id,image_path,target_index`, with class indices 0–4 for band, 2, 3, 4 and 5+ lobes, respectively.

`train.py` validates RAW and EMA weights from epoch 1. Checkpoint selection and early stopping use validation accuracy with a patience of 10 epochs. EMA decay is 0.999, and ties between candidates favor EMA. Supply `--test-csv` for evaluation after selection, or run `eval.py` with an existing checkpoint.

`compare_predictions.py` compares models from prediction CSVs on the same labeled samples. It reports paired tests, confidence intervals and Holm-adjusted p values.

## Evaluation

![Figure 7. LoDiNeXt confusion matrix](assets/confusion_matrix.png)

The matrix shows image counts for a retrospective evaluation cohort selected using existing model predictions. Colors show percentages within each true class.
