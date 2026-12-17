"""Freeze the post-experiment correction without replacing historical v1 evidence."""
from __future__ import annotations
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/paper_a_manifest_v2.json'
CHILDREN = [
    'results/paper_a_manifest_v1.json',
    'paper_a/probe_validation_manifest.json',
    'paper_a/cross_reader_evidence_manifest_v1.json',
    'results/full_500/stats_dual_score_v2/analysis.json',
    'results/full_500/cache_sensitivity_v1/analysis.json',
    'results/full_500/summary_input_audit_v1/summary.json',
]


def record(name: str, role: str) -> dict:
    p = ROOT / name
    return {'path': name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'role': role}


def main() -> None:
    stats = json.loads((ROOT / CHILDREN[3]).read_text())
    backing = json.loads((ROOT / 'results/full_500/backing_survival_v1/summary.json').read_text())
    sensitivity = json.loads((ROOT / CHILDREN[4]).read_text())
    summary = json.loads((ROOT / CHILDREN[5]).read_text())
    cross_path = 'results/paper_a_cross_reader_v1_full/lineage_v2/summary.json'
    cross = json.loads((ROOT / cross_path).read_text())
    files = {name: record(name, 'nested_evidence') for name in CHILDREN}
    for folder in ['stats_dual_score_v2', 'backing_survival_v1', 'cache_sensitivity_v1', 'summary_input_audit_v1']:
        for path in (ROOT / 'results/full_500' / folder).iterdir():
            if path.is_file() and path.suffix in {'.json', '.jsonl', '.gz', '.tiktoken', '.md'}:
                name = str(path.relative_to(ROOT))
                files[name] = record(name, 'revision_evidence')
    for pattern in ['main.tex', 'appendix.tex', 'results_values.tex', 'references.bib', 'citation_verification.json',
                    'sections/*.tex', 'tables/*.tex', 'tables/gen_main_results.py', 'figures/*.tex',
                    'figures/*.pdf', 'figures/gen_*.py', 'scripts/*.py', 'verify_draft.py',
                    'REVISION_PLAN_2026-09-08.md', 'CACHE_SENSITIVITY_CONTRACT_2026-09-08.md']:
        for path in (ROOT / 'paper_a').glob(pattern):
            name = str(path.relative_to(ROOT))
            files[name] = record(name, 'manuscript_or_revision_code')
    for name in ['results/verify_paper_a_manifest.py', 'results/full_500/scripts/audit_backing_survival_v1.py']:
        files[name] = record(name, 'verification_code')
    for name in ['paper_a/main.pdf', 'paper_a/main.bbl', 'paper_a/SOURCE_PACKAGE_2026-09-08.json',
                 'paper_a_overleaf_venue_neutral_20260908.zip']:
        files[name] = record(name, 'compiled_deliverable')
    files[cross_path] = record(cross_path, 'cross_reader_raw_lineage')
    cross_ledger = record(cross['ledger']['path'], 'cross_reader_raw_ledger')
    assert cross_ledger['sha256'] == cross['ledger']['sha256']
    files[cross_ledger['path']] = cross_ledger
    for name, item in cross['source_hashes'].items():
        entry = record(name, 'cross_reader_frozen_source')
        assert entry['sha256'] == item['frozen_sha256'] == item['current_sha256']
        files[name] = entry
    ledger = files['results/full_500/backing_survival_v1/input_hashes.jsonl.gz']
    assert ledger['sha256'] == backing['provenance']['actual_read_hash_ledger_sha256']
    manifest = {
        'manifest_id': 'paper-a-post-experiment-correction-v2',
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'git_head_at_freeze': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'paper': 'Recoverability-Guided Eviction for Agent Memory under Unknown Future Queries',
        'status': 'Revised observed frozen-policy evidence; not a repaired B2 validation or submission-readiness certificate.',
        'primary_metric': stats['primary_metric'], 'secondary_metric': stats['secondary_metric'],
        'score_definitions': stats['score_definitions'], 'statistics': stats['bootstrap'],
        'canonical_claims': {name: {k: data[k] for k in ['methods', 'safe_first_vs_random', 'excess_did',
                              'frequency_vs_random_by_group', 'session_summary_vs_safe_first_75']}
                             for name, data in stats['scores'].items()},
        'sensitivity_claims': {name: {'safe_first_vs_random': data['safe_first_vs_random'],
                                    'excess_did': data['excess_did']} for name, data in sensitivity['scores'].items()},
        'unresolved': {
            'answerable_qa_outcomes': stats['coverage']['n_missing_answerable_rows'],
            'probe_sidecar_lineage': backing['verdict_lineage']['invalid_sidecar_summary'],
            'complete_repaired_B2_validation': False,
            'summary_omissions': summary['n_missing_session_summaries'],
            'summary_affected_stores': summary['n_stores_missing_session_summaries'],
            'closest_baseline': 'MemRefine has no accepted compression action or performance estimate; stop remains active.',
            'testbed': 'Invalid and excluded; stop remains active.',
            'cost_and_venue': 'Provider billing/amortization and official venue formatting remain outstanding.',
        },
        'lineage': {'new_model_calls': 0, 'correction_date_local': '2026-09-08',
                    'main_matrix': 'July 2026; original responses unchanged',
                    'cross_reader': 'August 2026; separate original judge-only protocol',
                    'v1': 'Preserved as historical judge-only analysis, not the current primary-score contract'},
        'artifacts': [files[k] for k in sorted(files)], 'verify_children': CHILDREN,
        'read_ledgers': [{**ledger, 'n_records': backing['provenance']['actual_read_file_records']},
                        {**cross_ledger, 'n_records': cross['ledger']['n_files'], 'verify_by_default': True}],
    }
    OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(f'Frozen {OUT.relative_to(ROOT)}: {len(files)} artifacts plus nested inputs/cache ledger')


if __name__ == '__main__':
    main()
