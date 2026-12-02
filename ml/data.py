"""Download the original BANKING77 split with immutable local provenance."""
import csv
import hashlib
import json
import ssl
import certifi
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'banking77'
BASE = 'https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/'

def download():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in ['train.csv', 'test.csv']:
        path = DATA / name
        if not path.exists():
            with urlopen(BASE + name, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as response:
                raw = response.read()
            path.write_bytes(raw)
        manifest[name] = {'url': BASE + name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (DATA / 'provenance.json').write_text(json.dumps(manifest, indent=2))
    return manifest

def load():
    download()
    def read(name):
        with (DATA / name).open() as f:
            rows = list(csv.DictReader(f))
        return [r['text'] for r in rows], [r['category'] for r in rows]
    return read('train.csv'), read('test.csv')

if __name__ == '__main__':
    print(json.dumps(download(), indent=2))
