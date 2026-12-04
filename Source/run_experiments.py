"""Tái lập Ý TƯỞNG cốt lõi của LIME với dữ liệu mô phỏng tín dụng.
Chạy: python Source/run_experiments.py từ thư mục gốc dự án.
"""
import json
import platform
from pathlib import Path
import sys
import time
import csv
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from lime_core import explain_tabular

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'results'
FEATURE_NAMES = [
    "Thu nh\u1eadp",
    "T\u1ef7 l\u1ec7 n\u1ee3",
    "L\u1ecbch s\u1eed tr\u1ea3 n\u1ee3",
    "Th\u00e2m ni\u00ean",
    "Ti\u1ebft ki\u1ec7m",
    "M\u00e3 chi\u1ebfn d\u1ecbch (gi\u1ea3)",
]


def make_credit_data(seed, n_train=1050, n_valid=400, n_real=900, strength=.9):
    rng = np.random.default_rng(seed)

    def make(n, match_probability):
        real_features = rng.normal(size=(n, 5))
        score = (1.35 * real_features[:, 0] - 1.15 * real_features[:, 1]
                 + 1.10 * real_features[:, 2] + .38 * real_features[:, 3]
                 + .55 * real_features[:, 4] + rng.normal(size=n) * .78)
        y = (score > 0).astype(int)
        # Biến giả: liên hệ với y trong tập lịch sử nhưng mất liên hệ khi triển khai.
        noise = rng.random(n) > match_probability
        shortcut = np.where(noise, 1 - y, y).astype(float)
        return np.column_stack([real_features, shortcut]), y

    return make(n_train, strength), make(n_valid, strength), make(n_real, .5)


def create_model(seed):
    return RandomForestClassifier(n_estimators=65, max_depth=7,
                                  min_samples_leaf=3, n_jobs=1,
                                  random_state=seed)


def evaluate_for_seed(seed):
    (Xtr, ytr), (Xv, yv), (Xr, yr) = make_credit_data(seed)
    unsafe = create_model(seed + 20).fit(Xtr, ytr)
    safe = create_model(seed + 20).fit(Xtr[:, :5], ytr)
    results = {'seed': seed}
    for key, model, v, r in [('all', unsafe, Xv, Xr),
                              ('no_shortcut', safe, Xv[:, :5], Xr[:, :5])]:
        results[f'{key}_validation_acc'] = float(accuracy_score(yv, model.predict(v)))
        results[f'{key}_deployment_acc'] = float(accuracy_score(yr, model.predict(r)))
        results[f'{key}_deployment_auc'] = float(roc_auc_score(yr, model.predict_proba(r)[:, 1]))
    return results, (Xtr, ytr, Xr, yr, unsafe, safe)


def run():
    OUTPUT.mkdir(exist_ok=True)
    start = time.perf_counter()
    seeds = [7, 17, 27, 37, 47, 57, 67, 77]
    all_rows = []
    reference = None
    for seed in seeds:
        row, artifacts = evaluate_for_seed(seed)
        all_rows.append(row)
        if seed == seeds[0]:
            reference = artifacts
    with open(OUTPUT / 'metrics_by_seed.csv', 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    assert reference is not None, "Không có dữ liệu thực nghiệm"
    Xtr, ytr, Xr, yr, unsafe, safe = reference
    # Một mẫu cố định cho giải thích trực quan; có mặt tất cả 6 đặc trưng.
    x = Xr[15]
    exp = explain_tabular(unsafe.predict_proba, x, Xtr, top_k=4, seed=2026)
    local_rows = [{'feature': FEATURE_NAMES[j], 'weight': float(exp.coefficients[j]),
                   'selected': bool(j in exp.used_features)} for j in range(6)]
    with open(OUTPUT / 'lime_explanation.csv', 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(local_rows[0]))
        writer.writeheader(); writer.writerows(local_rows)
    # Thực nghiệm độ nhạy hạt nhân và số mẫu sinh nhiễu (thực nghiệm bổ sung).
    sensitivity = []
    for num in [300, 700, 1400]:
        for kernel in [1.0, 1.8, 3.0]:
            e = explain_tabular(unsafe.predict_proba, x, Xtr, num_samples=num,
                                kernel_width=kernel, top_k=4, seed=2026)
            sensitivity.append({'samples': num, 'kernel_width': kernel,
                                'fidelity_r2': e.fidelity_r2,
                                'shortcut_weight': float(e.coefficients[-1]),
                                'shortcut_selected': bool(5 in e.used_features)})
    with open(OUTPUT / 'sensitivity.csv', 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(sensitivity[0]))
        writer.writeheader(); writer.writerows(sensitivity)
    summary = {'paper': 'Ribeiro, Singh, Guestrin, KDD 2016',
               'replication_scope': 'adapted core experiment; not the original datasets or human study',
               'seeds': seeds, 'data': 'synthetic credit-like (no personal or bank data)',
               'n_training': 1050, 'n_validation': 400, 'n_deployment': 900,
               'n_features': 6, 'n_trees': 65,
               'mean': {key: round(float(np.mean([r[key] for r in all_rows])), 6)
                        for key in all_rows[0] if key != 'seed'},
               'std': {key: round(float(np.std([r[key] for r in all_rows], ddof=1)), 6)
                       for key in all_rows[0] if key != 'seed'},
               'local_example': {'x': list(map(float, x)), 'r2': exp.fidelity_r2,
                                 'black_box_probability': exp.prediction_black_box,
                                 'surrogate_probability': exp.prediction_surrogate,
                                 'explanation': local_rows},
               'software': {'python': platform.python_version(), 'numpy': np.__version__,
                            'scikit-learn': sklearn.__version__},
               'duration_seconds': round(time.perf_counter() - start, 2)}
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Hình biểu diễn được vẽ bằng phông Unicode.
    plt.rcParams['font.family'] = 'DejaVu Sans'
    fig, ax = plt.subplots(figsize=(9, 4.7))
    keys = ['all_validation_acc', 'no_shortcut_validation_acc',
            'all_deployment_acc', 'no_shortcut_deployment_acc']
    vals = [summary['mean'][k] * 100 for k in keys]
    labels = ['Đầy đủ\nKiểm định', 'Bỏ biến giả\nKiểm định',
              'Đầy đủ\nTriển khai', 'Bỏ biến giả\nTriển khai']
    bars = ax.bar(labels, vals)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, val + .8, f'{val:.1f}%', ha='center', fontsize=10)
    ax.set_ylim(0, 105); ax.set_ylabel('Độ chính xác (%)')
    ax.set_title('Dữ liệu mô phỏng: hiệu quả khi phân phối thay đổi')
    fig.tight_layout(); fig.savefig(OUTPUT / 'accuracy.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.7))
    indices = np.argsort(exp.coefficients)
    ax.barh([FEATURE_NAMES[j] for j in indices], exp.coefficients[indices])
    ax.axvline(0, linewidth=.8, color='black')
    ax.set_xlabel('Trọng số cục bộ (đơn vị chuẩn hóa)')
    ax.set_title('Giải thích LIME cho một quyết định cụ thể')
    fig.tight_layout(); fig.savefig(OUTPUT / 'lime_weights.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.7))
    for num in [300, 700, 1400]:
        selected = [s for s in sensitivity if s['samples'] == num]
        ax.plot([s['kernel_width'] for s in selected], [s['fidelity_r2'] for s in selected],
                marker='o', label=f'{num} mẫu')
    ax.set_xlabel('Độ rộng nhân'); ax.set_ylabel('R² có trọng số')
    ax.set_title('Độ nhạy của chất lượng giải thích')
    ax.legend(); fig.tight_layout(); fig.savefig(OUTPUT / 'sensitivity.png', dpi=160); plt.close(fig)
    print(json.dumps({'mean': summary['mean'], 'duration_seconds': summary['duration_seconds'],
                      'lime_top_features': [FEATURE_NAMES[j] for j in exp.used_features]},
                     ensure_ascii=False, indent=2))
    return summary


if __name__ == '__main__':
    run()
