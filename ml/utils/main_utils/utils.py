import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import joblib


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"text", "category"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: required columns are text and category")
        return list(reader)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def save_object(path, value):
    """Atomically publish trusted local joblib artifacts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        joblib.dump(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
