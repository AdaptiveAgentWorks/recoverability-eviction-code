"""Post-hoc: safe-first vs frequency, overall and within frequency groups.

Reuses the frozen dual-score v2 / clustered v1 functions. Validates by replaying the
published within-group diagnostics with the original diagnostic RNG stream, then
computes new paired contrasts on a separate stream (seed 20261210). No API calls.
"""
import csv, importlib.util, json, random, sys
from pathlib import Path
repo = Path(sys.argv[1]).resolve()
published = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
out = Path(sys.argv[3])
spec = importlib.util.spec_from_file_location('dual_v2', repo / 'results/full_500/scripts/analyze_dual_score_v2.py')
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)
v1 = v2.v1
rows, _ = v1.load_rows()
with open(v1.META_CSV, encoding='utf-8') as f:
    split = {r['question_id']: r['split_label'] for r in csv.DictReader(f)}

result = {'analysis_id': 'paper-a-sf-vs-freq-v1', 'status': 'post-hoc paired diagnostic; no multiplicity adjustment',
          'bootstrap': {'replicates': v1.B, 'validation_seed': v2.DIAGNOSTIC_SEED, 'new_seed': 20261210, 'unit': 'question_id'},
          'validation': {}, 'scores': {}}
for metric, field in v2.SCORE_FIELDS.items():
    # 1) exact replay of published paired_group_changes
    rng = random.Random(v2.DIAGNOSTIC_SEED); maxdiff = 0.0
    for mode in ('freq', 'safe_first'):
        for b in (0.75, 0.50):
            L = v2.complete_scores(rows, mode, b, field); R = v2.complete_scores(rows, 'random', b, field)
            for g in ('low', 'high'):
                rec = v2.pair_record({q: x for q, x in L.items() if split.get(q) == g},
                                     {q: x for q, x in R.items() if split.get(q) == g}, rng)
                pub = published['scores'][metric]['paired_group_changes'][f'{mode}@{b}'][g]
                for k in ('left_minus_right',):
                    maxdiff = max(maxdiff, abs(rec[k] - pub[k]))
                maxdiff = max(maxdiff, *[abs(a - c) for a, c in zip(rec['paired_qid_bootstrap_ci95'], pub['paired_qid_bootstrap_ci95'])])
    result['validation'][metric] = {'max_abs_diff_vs_published': maxdiff, 'passed': maxdiff < 1e-12}
    # 2) new contrasts
    rng = random.Random(20261210); res = {}
    for b in (0.75, 0.50):
        S = v2.complete_scores(rows, 'safe_first', b, field); F = v2.complete_scores(rows, 'freq', b, field)
        res[f'{b}'] = {'all': v2.pair_record(S, F, rng)}
        for g in ('low', 'high'):
            res[f'{b}'][g] = v2.pair_record({q: x for q, x in S.items() if split.get(q) == g},
                                             {q: x for q, x in F.items() if split.get(q) == g}, rng)
        for k in res[f'{b}']:
            res[f'{b}'][k].update({'left_method': f'safe_first@{b}', 'right_method': f'freq@{b}'})
    result['scores'][metric] = res
out.write_text(json.dumps(result, indent=1), encoding='utf-8')
print(json.dumps(result['validation']))
for m, res in result['scores'].items():
    for b, d in res.items():
        for g, r in d.items():
            print(m, b, g, f"{r['left_mean']:.3f} {r['right_mean']:.3f} {r['left_minus_right']:+.3f}", [round(x, 3) for x in r['paired_qid_bootstrap_ci95']], r['n_questions_complete_pair'])
