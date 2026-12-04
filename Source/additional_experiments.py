"""Các thí nghiệm bổ sung kiểm chứng: tần suất phát hiện biến giả,
độ ổn định và đối chứng loại biến; không thuộc kết quả nguyên bản KDD 2016.
Chạy từ thư mục gốc: python Source/additional_experiments.py
"""
from __future__ import annotations
import itertools
import json
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from lime_core import explain_tabular
from run_experiments import make_credit_data, create_model, OUTPUT

SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]


def defined_stat(values, reducer):
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return float(reducer(finite)) if finite else None


def run_additional():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    detection, stability, ablation = [], [], []
    for seed in SEEDS:
        (Xtr, ytr), (Xv, yv), (Xr, yr) = make_credit_data(seed)
        model = create_model(seed+20).fit(Xtr, ytr)
        # 12 trường hợp không trùng nhau tại phân phối triển khai; không dùng nhãn
        # của tập này để chọn mô hình hay điều chỉnh siêu tham số.
        for i in range(12):
            ex = explain_tabular(model.predict_proba, Xr[i*4+3], Xtr,
                                 num_samples=700, kernel_width=1.8, top_k=4,
                                 seed=2026+i)
            v = np.abs(ex.coefficients)
            detection.append({'seed':seed,'case_index':i*4+3,
                              'shortcut_top1':int(np.argmax(v)==5),
                              'shortcut_top4':int(5 in ex.used_features),
                              'r2':ex.fidelity_r2,
                              'shortcut_coefficient':float(ex.coefficients[5])})
        # Năm seed nhiễu khác nhau cho cùng một trường hợp; so sánh tập top-4.
        # Case 15, seed 2029 cũng có trong detection: hai phân tích không độc lập.
        # Giữ thiết kế đã công bố; không gộp hai tập thành các quan sát độc lập.
        exps = [explain_tabular(model.predict_proba, Xr[15], Xtr,
                               num_samples=700, kernel_width=1.8,
                               top_k=4, seed=2026+k) for k in range(5)]
        top_sets = [set(map(int,e.used_features)) for e in exps]
        pairs = list(itertools.combinations(top_sets, 2))
        mean_jaccard = float(np.mean([len(a&b)/len(a|b) for a,b in pairs]))
        stability.append({'seed':seed,'mean_top4_jaccard':mean_jaccard,
                          'r2_mean':defined_stat([e.fidelity_r2 for e in exps], np.mean)})
        # Đối chứng: bỏ từng biến hợp lệ nhưng giữ biến giả; so với việc loại bỏ
        # riêng biến giả. Lợi ích do bỏ biến giả không phải mặc nhiên do giảm chiều.
        for dropped in range(5):
            cols=[j for j in range(6) if j != dropped]
            alt=create_model(seed+20).fit(Xtr[:,cols],ytr)
            acc=accuracy_score(yr,alt.predict(Xr[:,cols]))
            ablation.append({'seed':seed,'removed_feature':dropped,
                             'deployment_accuracy':float(acc)})
    for name, data in [('lime_detection.csv', detection), ('lime_stability.csv', stability),
                       ('control_ablation.csv', ablation)]:
        with (OUTPUT/name).open('w',newline='',encoding='utf-8-sig') as out:
            writer=csv.DictWriter(out,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    summary={
        'sample_count':len(detection),
        'shortcut_top1_rate':float(np.mean([d['shortcut_top1'] for d in detection])),
        'shortcut_top4_rate':float(np.mean([d['shortcut_top4'] for d in detection])),
        'local_r2_mean':defined_stat([d['r2'] for d in detection], np.mean),
        'local_r2_min':defined_stat([d['r2'] for d in detection], np.min),
        'top4_jaccard_mean':float(np.mean([d['mean_top4_jaccard'] for d in stability])),
        'legitimate_feature_ablation_acc':float(np.mean([a['deployment_accuracy'] for a in ablation])),
        'n_legitimate_ablation_models':len(ablation),
        'parameters':{'cases_per_seed':12, 'sample_size':700, 'kernel_width':1.8,
                      'top_k':4, 'replicates_for_stability':5}
    }
    (OUTPUT/'additional_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.rcParams['font.family']='DejaVu Sans'
    fig,axes=plt.subplots(1,2,figsize=(10.5,4))
    vals=[summary['shortcut_top1_rate']*100, summary['shortcut_top4_rate']*100]
    bars=axes[0].bar(['Top-1','Trong top-4'],vals,color=['#195b84','#3c987c'])
    axes[0].set_ylim(0,105);axes[0].set_ylabel('Tỷ lệ phát hiện (%)')
    for b,v in zip(bars,vals):axes[0].text(b.get_x()+b.get_width()/2,v+2,f'{v:.1f}%',ha='center')
    axes[0].set_title('Nhận diện biến tương quan giả (96 giải thích)')
    r2s=[d['r2'] for d in detection if d['r2'] is not None]
    axes[1].hist(r2s,bins=10,color='#195b84',edgecolor='white')
    axes[1].set_title('Độ trung thành cục bộ R²')
    axes[1].set_xlabel('R² có trọng số'); axes[1].set_ylabel('Số giải thích')
    fig.tight_layout();fig.savefig(OUTPUT/'robustness.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary

if __name__=='__main__':run_additional()
