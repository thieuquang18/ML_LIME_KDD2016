"""Prepare an honest A/B participant protocol; summarize ONLY real entered responses.

No participant results are synthesized. Study uses 5 explanations per condition.
This is an *adapted usability/trust-perception protocol*, NOT the original KDD
human experiment. Do not claim a human study was completed until real responses exist.
"""
from __future__ import annotations
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from sp_lime import explanation_matrix, greedy_pick

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'/'sp_lime'
SAMPLES=HERE/'results'/'text_lime'/'explanations.json'
FIELDS=['participant_id','condition','case_order','helpfulness_1to5','trust_understanding_1to5',
        'suspected_metadata_0or1','time_seconds','consent_yes']


def prepare() -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    data=json.loads(SAMPLES.read_text(encoding='utf-8'))
    W,_=explanation_matrix(data)
    sp,_=greedy_pick(W,5)
    random=np.random.default_rng(7026).choice(len(data),size=5,replace=False).tolist()
    conditions={'A':sp,'B':random}
    packets=[]
    for name, selected in conditions.items():
        for order,i in enumerate(selected,1):
            exp=data[i]
            packets.append({'condition':name,'case_order':order,'validation_row':i,
                            'explained_class_idx':exp.get('class_idx'),
                            'predicted_probability':round(float(exp.get('black_box_probability',0)),4),
                            'top_words':exp.get('features',[]),
                            # Public-data excerpt can contain author metadata; omit to reduce disclosure.
                            'text_excerpt':re.sub(r'(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b', '[email]',
                                                  re.sub(r'https?://\S+', '[link]', exp.get('excerpt','')[:300]))})
    (OUT/'study_packets.json').write_text(json.dumps(packets,ensure_ascii=False,indent=2),encoding='utf-8')
    response_file=OUT/'participant_responses.csv'
    if not response_file.exists():
        with response_file.open('w',newline='',encoding='utf-8-sig') as h:
            csv.DictWriter(h,fieldnames=FIELDS).writeheader()
    instructions='''ADAPTED USER STUDY (NOT THE ORIGINAL KDD 2016 STUDY)
Goal: compare perceived helpfulness and model-understanding after seeing 5 LIME
explanations chosen by SP-LIME (condition A) or random sampling (condition B).
Participant allocation: alternate anonymous IDs to A/B before presenting packets;
assign each participant to exactly one condition (between-subjects). Do not
show the condition-selection algorithm to participants before rating.
Before collecting answers, obtain informed, voluntary agreement. Do not record
names, emails, IP addresses, or other identifiers. Anonymous IDs only.
For each of the five cases, show the available text_excerpt, top_words and
model probability from study_packets.json. The excerpt is short and may contain
public historical newsgroup metadata; inspect before showing participants. Explain that weights are LOCAL associations, not causation.
Ask: (1) How helpful is this explanation? 1-5 (2) How well does it help you
understand the model? 1-5 (3) Do you suspect reliance on metadata? 0/1.
Record elapsed seconds and consent_yes=yes for every completed response row.
Use one row per case; case_order=1..5. No simulated responses permitted.
This test DOES NOT establish actual classifier trustworthiness, human trust
calibration, ground-truth feature necessity, or replicate the author's setup.
Comparison is descriptive and participants are independent units of analysis.
Run: py -3.13 Source\\user_study.py analyze
'''
    (OUT/'STUDY_PROTOCOL.txt').write_text(instructions,encoding='utf-8')
    print('Study materials: '+str(OUT))
    print('No human results generated. Recruit participants and enter actual responses.')


def analyze() -> None:
    src=OUT/'participant_responses.csv'
    if not src.exists():
        raise FileNotFoundError(f'Run prepare first: {src}')
    with src.open(encoding='utf-8-sig',newline='') as h:
        rows=list(csv.DictReader(h))
    if not rows:
        print('NO USER STUDY RESULT: response file contains header only.'); return
    by_person=defaultdict(list)
    for row in rows:
        if row.get('consent_yes','').strip().lower() != 'yes':
            raise ValueError('All included responses must have documented consent=yes')
        pid=row['participant_id'].strip()
        con=row['condition'].strip().upper()
        if not pid or con not in ('A','B'):
            raise ValueError('Require anonymous participant_id and condition A/B')
        rank=int(row['case_order'])
        if rank not in range(1,6):
            raise ValueError('case_order must be 1..5')
        for key in ('helpfulness_1to5','trust_understanding_1to5'):
            if int(row[key]) not in range(1,6): raise ValueError(key+' must be 1..5')
        if int(row['suspected_metadata_0or1']) not in (0,1): raise ValueError('metadata response must be 0/1')
        if float(row['time_seconds'])<=0: raise ValueError('Time must be >0')
        by_person[pid].append(row)
    users=[]
    for pid, cases in by_person.items():
        conditions={row['condition'].strip().upper() for row in cases}
        orders=[int(row['case_order']) for row in cases]
        if len(conditions)!=1 or len(cases)!=5 or sorted(orders)!=[1,2,3,4,5]:
            raise ValueError(f'Participant {pid}: exactly 5 distinct cases in a single condition required')
        users.append({'condition':next(iter(conditions)),
                      'helpfulness':float(np.mean([int(x['helpfulness_1to5']) for x in cases])),
                      'understanding':float(np.mean([int(x['trust_understanding_1to5']) for x in cases])),
                      'metadata_fraction':float(np.mean([int(x['suspected_metadata_0or1']) for x in cases])),
                      'seconds':float(sum(float(x['time_seconds']) for x in cases))})
    groups={c:[u for u in users if u['condition']==c] for c in ('A','B')}
    out={'status':'real_participant_responses_analyzed', 'design':'adapted exploratory between-subjects study, not original KDD experiment',
         'n_participants':len(users),
         'groups':{c:{'n':len(v), **({k:round(float(np.mean([u[k] for u in v])),4)
                         for k in ('helpfulness','understanding','metadata_fraction','seconds')} if v else {})}
                   for c,v in groups.items()},
         'caution':'Self-report only; no causal or statistical significance conclusions; small and nonrandom participant samples are exploratory.'}
    (OUT/'user_study_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','analyze'])
    args=parser.parse_args()
    {'prepare':prepare,'analyze':analyze}[args.action]()

