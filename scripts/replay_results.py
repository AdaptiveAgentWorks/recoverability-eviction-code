"""Replay both frozen scores using the original question-level bootstrap functions.

Usage: python -X utf8 scripts/replay_results.py HANDOFF.zip
An extracted archive root can also be supplied. Requires NumPy.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIGEST = '3029108f77dce44c677efc322b7515825f59fc472cdbfb0d3e5827737de4b430'


def compare(actual, expected, path='scores'):
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f'{path}: keys differ')
        for key, value in actual.items():
            compare(value, expected[key], f'{path}/{key}')
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError(f'{path}: length differs')
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f'{path}/{i}')
    elif isinstance(actual, float):
        if not math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0):
            raise ValueError(f'{path}: {actual} vs {expected}')
    elif actual != expected:
        raise ValueError(f'{path}: {actual} vs {expected}')


def verify_digest(contents, digest, name):
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f'{name}: SHA-256 differs from the frozen record')


def replay(archive, data):
    inputs = data['inputs']
    for item in inputs.values():
        verify_digest((archive / item['path']).read_bytes(), item['sha256'], item['path'])
    script = archive / inputs['analysis_code']['path']
    spec = importlib.util.spec_from_file_location('historical_analysis', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = [json.loads(line) for line in module.v1.PRED.read_text(encoding='utf8').splitlines() if line.strip()]
    rows, dedup = module.v1.load_rows()
    compare(module.score_consistency(raw), data['validation']['score_consistency'])
    compare(dedup, data['deduplication'])
    with module.v1.META_CSV.open(encoding='utf8') as stream:
        split = {r['question_id']: r['split_label'] for r in csv.DictReader(stream)}
    print(f'{len(raw)} rows, {len(rows)} distinct keys. All input digests and score rules agree.', flush=True)
    for metric, field in module.SCORE_FIELDS.items():
        results = module.original_statistics(rows, split, field)
        module.add_diagnostics(results, rows, split, field)
        compare(results, data['scores'][metric])
        print(f'{metric}: method means, coverage, paired effects, stratified contrasts, seed diagnostics and 10,000-replicate intervals agree.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    archive = parser.parse_args().archive.resolve()
    frozen = (ROOT / 'evidence/analysis.json').read_bytes()
    verify_digest(frozen, ANALYSIS_DIGEST, 'analysis.json')
    data = json.loads(frozen)
    if archive.is_dir():
        replay(archive, data)
        return
    with tempfile.TemporaryDirectory(prefix='rge_replay_') as work, zipfile.ZipFile(archive) as z:
        root = Path(work)
        for item in data['inputs'].values():
            name = item['path']
            contents = z.read('WellPacked/' + name)
            verify_digest(contents, item['sha256'], name)
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(contents)
        replay(root, data)


if __name__ == '__main__':
    main()
