"""Verify Paper A evidence hashes, nested input records, and optional cache ledger."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(manifest_path: Path, deep_ledger: bool = False) -> dict:
    checked: dict[str, str] = {}
    containers: set[str] = set()

    def artifact(item: dict) -> None:
        name, expected = item['path'], item['sha256']
        path = REPO / name
        if name in checked:
            if checked[name] != expected:
                raise ValueError(f'Conflicting digests: {name}')
            return
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f'SHA mismatch: {name}; expected={expected}, observed={observed}')
        checked[name] = observed

    def container(path: Path) -> None:
        if str(path) in containers:
            return
        containers.add(str(path))
        data = json.loads(path.read_text())
        for item in data.get('artifacts', []):
            artifact(item)
        inputs = data.get('inputs', [])
        for item in inputs.values() if isinstance(inputs, dict) else inputs:
            if isinstance(item, dict) and 'path' in item and 'sha256' in item:
                artifact(item)
        for name in data.get('verify_children', []):
            if name not in checked:
                raise ValueError(f'Child container is not hash-bound: {name}')
            container(REPO / name)

    container(manifest_path)
    data = json.loads(manifest_path.read_text())
    ledger_records = 0
    for item in data.get('read_ledgers', []):
        if deep_ledger or item.get('verify_by_default', False):
            artifact(item)
            with gzip.open(REPO / item['path'], 'rt') as stream:
                n = 0
                for line in stream:
                    row = json.loads(line)
                    artifact(row)
                    if (REPO / row['path']).stat().st_size != row['size_bytes']:
                        raise ValueError(f"Size mismatch: {row['path']}")
                    n += 1
                    if n % 50000 == 0:
                        print(f'Verified {n:,} cache-ledger records', flush=True)
            if n != item['n_records']:
                raise ValueError(f'Ledger coverage mismatch: {n}')
            ledger_records += n
    return {'manifest': str(manifest_path.relative_to(REPO)), 'hashes': len(checked),
            'containers': len(containers), 'ledger_records_checked': ledger_records,
            'scope': 'Artifact integrity; does not certify scientific validity of historical model calls.'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=REPO / 'results/paper_a_manifest_v2.json')
    parser.add_argument('--deep-ledger', action='store_true')
    args = parser.parse_args()
    path = args.manifest if args.manifest.is_absolute() else REPO / args.manifest
    print('Paper A manifest PASS: ' + json.dumps(verify(path, args.deep_ledger)), flush=True)


if __name__ == '__main__':
    main()
