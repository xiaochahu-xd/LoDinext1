# LoDiNeXt

LoDiNeXt classifies neutrophil nuclei into five lobulation classes using a ConvNeXtV2-Base backbone with spatially adaptive local and directional feature fusion.

```bash
python -m pip install -r requirements.txt
python train.py --help
python eval.py --help
python compare_predictions.py --help
```

Supply your own image root, CSV manifests and output directory at runtime. Evaluation also requires a checkpoint. Each manifest uses `sample_id,image_path,target_index`, with class indices 0–4 for band, 2, 3, 4 and 5+ lobes, respectively.

`train.py` selects a checkpoint using validation accuracy. Supply `--test-csv` for evaluation after selection, or run `eval.py` with an existing checkpoint.

`compare_predictions.py` compares models from prediction CSVs on the same labeled samples. It reports paired tests, confidence intervals and Holm-adjusted p values.
