"""Read split manifests using either supported column convention."""

import csv
import hashlib
import json
from pathlib import Path

from engine.files import file_digest


CLASSES = dict(enumerate(("Band", "2 lobes", "3 lobes", "4 lobes", ">=5 lobes")))
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "lodinext.json"


def load_config(path=None):
    return json.loads((path or DEFAULT_CONFIG).read_text(encoding="utf-8"))


def read_manifest(path, data_root):
    """Validate a labeled manifest and preserve its row order for evaluation."""
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or ())
        if "image_path" in columns:
            file_key, label_key = "image_path", "target_index"
        else:
            file_key, label_key = "filepath", "label"
        required_columns = {"sample_id", file_key, label_key}
        if not required_columns.issubset(columns):
            raise ValueError(f"Missing sample, path, or label column in {path}")
        digest_fields = sorted(
            name for name in columns & hashlib.algorithms_guaranteed
            if hashlib.new(name).digest_size >= 32
        )

        for line, record in enumerate(reader, 2):
            sample_id = record["sample_id"]
            if not sample_id or sample_id in seen:
                raise ValueError(f"Missing or repeated sample ID at {path}:{line}")
            try:
                label = int(record[label_key])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid class index at {path}:{line}") from error
            if label not in CLASSES:
                raise ValueError(f"Unknown class index {label} at {path}:{line}")
            seen.add(sample_id)

            image_path = record[file_key]
            if not image_path:
                raise ValueError(f"Missing image path at {path}:{line}")
            image = data_root / image_path
            if not image.is_file():
                raise FileNotFoundError(image)
            for name in digest_fields:
                expected = (record[name] or "").strip().lower()
                if expected and file_digest(image, name) != expected:
                    raise ValueError(f"Image content mismatch at {path}:{line}")
            rows.append(dict(sample_id=sample_id, filepath=str(image), label=label))
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows
