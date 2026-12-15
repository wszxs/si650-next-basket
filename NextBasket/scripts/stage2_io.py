"""Shared file adapters for frozen Stage 1 data and Stage 2 predictions."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps'))
import hashlib
import json
import pandas as pd

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def verify_inputs(paths):
    frozen = json.loads((ROOT / 'data/frozen_manifest.json').read_text(encoding='utf-8'))
    hashes = {record['path']: record['sha256'] for record in frozen['files']}
    result = []
    for relative in paths:
        actual = sha(ROOT / relative)
        if actual != hashes[relative]:
            raise ValueError('Stage 1 input changed: ' + relative)
        result.append({'path': relative, 'sha256': actual})
    return result

def recommendation_truth(split='validation'):
    frame = pd.read_parquet(ROOT / f'data/processed/retail/{split}_samples.parquet')
    catalog = set(pd.read_parquet(ROOT / 'data/processed/retail/catalog.parquet').product_id)
    truth = {str(row.sample_id): set(row.target_product_ids) for row in frame.itertuples()}
    return truth, catalog, frame

def search_truth(split='validation'):
    frame = pd.read_parquet(ROOT / f'data/processed/esci/{split}_candidates.parquet')
    truth = {}
    queries = {}
    for row in frame.itertuples():
        key = str(row.query_id)
        truth.setdefault(key, {})[row.product_id] = row.esci_label
        queries[key] = row.query
    return truth, queries, frame
