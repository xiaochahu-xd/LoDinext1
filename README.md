# LoDiNeXt

LoDiNeXt classifies neutrophil nuclei into five lobulation classes using a ConvNeXtV2-Base backbone with spatially adaptive local and directional feature fusion.

```bash
python -m pip install -r requirements.txt
python download_weights.py
python train.py --help
python eval.py --help
```

Supply your own image root, CSV manifests and output directory at runtime. Evaluation also requires a checkpoint. Each manifest uses `sample_id,image_path,target_index`, with class indices 0–4 for band, 2, 3, 4 and 5+ lobes, respectively.
