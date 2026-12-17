"""Check generated numeric claims, raw-row means, scope, and frozen evidence."""
from __future__ import annotations
import importlib.util
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper_a'


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def close(actual: float, expected: float) -> None:
    if abs(actual - expected) > 1e-12:
        raise AssertionError(f'Numeric mismatch: {actual} != {expected}')


def main() -> None:
    verifier = module('paper_manifest_verifier', ROOT / 'results/verify_paper_a_manifest.py')
    integrity = verifier.verify(ROOT / 'results/paper_a_manifest_v2.json')
    renderer = module('paper_revision_renderer', PAPER / 'scripts/build_revision_artifacts.py')
    generated = renderer.rendered_outputs()
    for path, expected in generated.items():
        assert path.read_text() == expected, f'Generated claim drift: {path}'
    stats = json.loads(renderer.ANALYSIS.read_text())
    manifest = json.loads((ROOT / 'results/paper_a_manifest_v2.json').read_text())
    for metric, claims in manifest['canonical_claims'].items():
        for key, value in claims.items():
            assert value == stats['scores'][metric][key], f'Manifest claim drift: {metric}/{key}'
    sensitivity = json.loads(renderer.SENSITIVITY.read_text())
    for metric, claims in manifest['sensitivity_claims'].items():
        for key, value in claims.items():
            assert value == sensitivity['scores'][metric][key], f'Sensitivity claim drift: {metric}/{key}'
    backing = json.loads(renderer.BACKING.read_text())
    summary = json.loads((ROOT / 'results/full_500/summary_input_audit_v1/summary.json').read_text())
    unresolved = manifest['unresolved']
    assert unresolved['answerable_qa_outcomes'] == stats['coverage']['n_missing_answerable_rows']
    assert unresolved['probe_sidecar_lineage'] == backing['verdict_lineage']['invalid_sidecar_summary']
    assert unresolved['summary_omissions'] == summary['n_missing_session_summaries']
    assert unresolved['summary_affected_stores'] == summary['n_stores_missing_session_summaries']
    assert unresolved['complete_repaired_B2_validation'] is False
    v2 = module('paper_dual_score_check', ROOT / 'results/full_500/scripts/analyze_dual_score_v2.py')
    rows, dedup = v2.v1.load_rows()
    raw = [json.loads(line) for line in v2.v1.PRED.read_text().splitlines() if line.strip()]
    assert v2.score_consistency(raw) == stats['validation']['score_consistency']
    assert dedup == stats['deduplication']
    comparisons = 0
    for metric, field in v2.SCORE_FIELDS.items():
        data = stats['scores'][metric]
        for mode, budget in v2.CONFIGURATIONS:
            grouped = v2.grouped_rows(rows, mode, budget)
            means = [statistics.mean(float(r[field]) for r in seeds.values()) for seeds in grouped.values()]
            saved = data['methods'][f'{mode}@{budget}']
            close(statistics.mean(means), saved['accuracy_expected_seed'])
            assert len(grouped) == saved['n_questions']
            assert sum(map(len, grouped.values())) == saved['n_runs']
            comparisons += 1
        for budget in (.75, .5):
            left = v2.complete_scores(rows, 'safe_first', budget, field)
            right = v2.complete_scores(rows, 'random', budget, field)
            common = sorted(left.keys() & right.keys())
            saved = data['safe_first_vs_random'][str(budget)]
            close(statistics.mean(left[q] - right[q] for q in common), saved['safe_first_minus_random'])
            assert len(common) == saved['n_questions_complete_pair']
            assert saved['paired_qid_bootstrap_ci95'][0] > 0
            did_ci = data['excess_did'][f'safe_first@{budget}']['stratified_qid_bootstrap_ci95']
            assert did_ci[1] < 0 if metric == 'co_check' else did_ci[0] < 0 < did_ci[1]
            comparisons += 1
        for budget in (.75, .5):
            ci = data['excess_did'][f'freq@{budget}']['stratified_qid_bootstrap_ci95']
            assert ci[0] > 0 if budget == .5 else ci[0] < 0 < ci[1]
    assert stats['validation']['v1_replay']['passed']
    assert stats['coverage']['n_missing_answerable_rows'] == 4
    sections = sorted((PAPER / 'sections').glob('*.tex'))
    drafted = '\n'.join(p.read_text() for p in sections + [PAPER / 'appendix.tex'])
    values = (PAPER / 'results_values.tex').read_text()
    defined = set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}', values))
    used = set(re.findall(r'\\((?:Primary|Secondary|Basis)[A-Za-z]+)', drafted))
    assert not used - defined, f'Undefined value macros: {used - defined}'
    required = ['initial-store recoverability does not guarantee safe joint deletion',
                'six score mismatches', 'four entries without a required second-model verdict',
                'does not prove that historical traversal order',
                'neither repairs the labels nor measures the accuracy of a corrected B2 implementation',
                '15 session summaries across nine stores', 'post-hoc and unadjusted',
                'not subtracted from the judge-only full-context anchor',
                'not a newly preregistered result', 'correct semantic paraphrase can fail literal containment']
    for phrase in required:
        assert phrase in drafted, f'Missing interpretation boundary: {phrase}'
    keys = set(re.findall(r'@\w+\{([^,]+),', (PAPER / 'references.bib').read_text()))
    cited = {key.strip() for group in re.findall(r'\\cite\{([^}]+)\}', drafted) for key in group.split(',')}
    verified = {r['citation_key'] for r in json.loads((PAPER / 'citation_verification.json').read_text())['sources']}
    assert not cited - keys and not cited - verified, 'Unverified citation'
    print('Paper A draft PASS: ' + json.dumps({'generated_files': len(generated), 'raw_rows': len(raw),
          'method_and_paired_mean_checks': comparisons, 'verified_citations': len(cited),
          'scope_guards': len(required), 'evidence_integrity': integrity}))


if __name__ == '__main__':
    main()
