"""Run original SP-LIME weighted coverage objective on 24 saved validation explanations.

No test-set labels and no new model training are used. This does NOT replicate
human-subject experiments, and coverage is not predictive accuracy or fidelity.
"""
from __future__ import annotations

import csv
import json
import platform
from pathlib import Path

import numpy as np
from sp_lime import explanation_matrix, global_importance, greedy_pick, random_baseline, weighted_coverage

HERE = Path(__file__).resolve().parent
SRC = HERE / 'results' / 'text_lime' / 'explanations.json'
OUT = HERE / 'results' / 'sp_lime'
SEED = 2026
TRIALS = 1000
BUDGETS = [1, 3, 5, 10]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not SRC.is_file():
        raise FileNotFoundError(f'Missing original explanations: {SRC}. Run Source/run_text_lime.py first.')
    examples = json.loads(SRC.read_text(encoding='utf-8'))
    W, vocabulary = explanation_matrix(examples)
    I = global_importance(W)
    OUT.mkdir(parents=True, exist_ok=True)
    total = float(I.sum())
    rows = []
    for B in BUDGETS:
        if B > len(examples):
            continue
        selected, trace = greedy_pick(W, B, I)
        chosen_score = weighted_coverage(W, selected, I)
        samples = random_baseline(W, B, trials=TRIALS, seed=SEED+B)
        rows.append({
            'budget': B, 'n_selected': len(selected),
            'sp_coverage': round(chosen_score, 8),
            'sp_coverage_pct': round(100*chosen_score/total, 5) if total else 0,
            'random_mean_coverage': round(float(samples.mean()), 8),
            'random_mean_pct': round(float(100*samples.mean()/total), 5) if total else 0,
            'random_std_coverage': round(float(samples.std(ddof=1)), 8),
            'random_p025': round(float(np.quantile(samples, .025)), 8),
            'random_p975': round(float(np.quantile(samples, .975)), 8),
            'sp_minus_random_mean': round(float(chosen_score-samples.mean()), 8),
            'selected_rows': selected,
            'marginal_trace': [round(float(x), 8) for x in trace],
        })
    write_csv(OUT / 'comparison.csv', [dict((k,v) for k,v in r.items() if k not in ('selected_rows','marginal_trace')) for r in rows],
              ['budget','n_selected','sp_coverage','sp_coverage_pct','random_mean_coverage',
               'random_mean_pct','random_std_coverage','random_p025','random_p975','sp_minus_random_mean'])
    pick = next(r for r in rows if r['budget'] == 5)
    selected_rows = []
    for rank, ix in enumerate(pick['selected_rows'], 1):
        case = examples[ix]
        selected_rows.append({'rank':rank,'row_index':ix,'train_index':case.get('train_index'),
                              'true_label':case.get('true_label'), 'explained_class':case.get('class_idx'),
                              'heldout_weighted_r2':case.get('heldout_weighted_r2'),
                              'words':'; '.join(f['word'] for f in case['features'])})
    write_csv(OUT / 'selected_cases.csv', selected_rows,
              ['rank','row_index','train_index','true_label','explained_class','heldout_weighted_r2','words'])
    feats = sorted(zip(vocabulary, I), key=lambda v: (-v[1], v[0]))
    write_csv(OUT / 'feature_importance.csv',
              [{'word':w,'global_importance':round(float(imp),9)} for w,imp in feats],
              ['word','global_importance'])
    summary = {
        'source':'Source/results/text_lime/explanations.json',
        'scope':'Adapted SP-LIME on validation text explanations; NOT original human-subject experiments',
        'algorithm':'Ribeiro et al. 2016 Section 4: W_ij=abs(local weight), I_j=sqrt(sum_i W_ij), greedy weighted feature coverage',
        'n_explanations':int(W.shape[0]), 'n_unique_words':int(W.shape[1]),
        'seed':SEED, 'random_trials':TRIALS,
        'budgets':rows,
        'python':platform.python_version(),
        'human_study_status':'Not conducted; no participant responses in this experiment',
    }
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5,4.2))
        ax.plot([r['budget'] for r in rows],[r['sp_coverage_pct'] for r in rows],'-o', label='SP-LIME greedy')
        ax.plot([r['budget'] for r in rows],[r['random_mean_pct'] for r in rows],'-o', label='Random mean (1000 trials)')
        ax.set(xlabel='Number of explanations (B)', ylabel='Weighted coverage (%)', ylim=(0,102))
        ax.set_title('SP-LIME versus random selection on validation explanations')
        ax.legend();fig.tight_layout();fig.savefig(OUT/'coverage.png',dpi=160);plt.close(fig)
    except ImportError:
        print('matplotlib unavailable: skipped plot, numerical results saved')
    for r in rows:
        print(f"B={r['budget']}: SP={r['sp_coverage_pct']:.2f}% random mean={r['random_mean_pct']:.2f}% rows={r['selected_rows']}")
    print('Saved:',OUT)

if __name__ == '__main__':
    main()
