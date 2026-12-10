"""Adapted text experiment: select metadata shortcuts with LIME on validation.
No external test labels/accuracy enter selection. Not a human-user replication.
"""
import json, csv, platform, time, re
from pathlib import Path
from collections import defaultdict
import numpy as np
import sklearn
from sklearn.datasets import fetch_20newsgroups
from sklearn.utils import Bunch
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from compare_paper_text import religion_webpages, CATEGORIES
from lime_text import explain_text, remove_words, TOKEN

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'text_lime'
SEED=2026

def pipeline():
    return Pipeline([('tfidf',TfidfVectorizer(min_df=2,max_features=15000)),
                     ('svm',SVC(kernel='rbf',probability=True,random_state=SEED))])

def main():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    train=fetch_20newsgroups(subset='train',categories=CATEGORIES, return_X_y=False)
    if not isinstance(train, Bunch):
        raise TypeError('Expected sklearn Bunch')
    train_clean=fetch_20newsgroups(subset='train',categories=CATEGORIES,remove=('headers','footers','quotes'), return_X_y=False)
    if not isinstance(train_clean, Bunch):
        raise TypeError('Expected sklearn Bunch')
    fit_idx,val_idx=train_test_split(np.arange(len(train.data)),test_size=.2,
                                   random_state=SEED,stratify=train.target)
    search=GridSearchCV(pipeline(),{'svm__C':[1.,10.], 'svm__gamma':['scale',.1]},cv=3,n_jobs=1)
    print('Fitting discovery model...',flush=True)
    search.fit([train.data[i] for i in fit_idx],train.target[fit_idx])
    discovery=search.best_estimator_
    # Metadata candidates derived only from the fitting portion of the train split.
    # Restrict to tokens with >=3 header documents and <=1 body document.
    headers=defaultdict(int);bodies=defaultdict(int)
    for i in fit_idx:
        header,_,body=train.data[i].partition('\n\n')
        for word in set(TOKEN.findall(header.lower())): headers[word]+=1
        for word in set(TOKEN.findall(body.lower())): bodies[word]+=1
    candidates={w for w,n in headers.items() if n>=3 and bodies[w]<=1}
    scores=defaultdict(float);counts=defaultdict(int);examples=[]
    # Fixed stratified validation cases; do not select by correctness or confidence.
    cases=[]
    for label in [0,1]: cases.extend([int(i) for i in val_idx if train.target[i]==label][:12])
    for n,i in enumerate(cases):
        print(f'Explaining validation {n+1}/{len(cases)}',flush=True)
        e=explain_text(discovery.predict_proba,train.data[i],seed=SEED+n)
        e.update({'train_index':i,'true_label':int(train.target[i]),'excerpt':train.data[i][:350]})
        examples.append(e)
        for row in e['features']:
            if row['word'] in candidates:
                scores[row['word']]+=abs(row['weight']);counts[row['word']]+=1
    selected=sorted(scores,key=lambda w:(-scores[w],w))[:10]
    if not selected: raise RuntimeError('No metadata candidate selected; do not invent a removal list')
    frozen={'seed':SEED,'fit_indices':np.asarray(fit_idx).tolist(),'validation_indices':np.asarray(val_idx).tolist(),
            'explanation_indices':cases,'best_params':search.best_params_,
            'rule':'Top 10 summed absolute LIME weights among tokens in >=3 fitting headers and <=1 fitting bodies',
            'selected_words':[{'word':w,'score':scores[w],'appearances':counts[w]} for w in selected]}
    (OUT/'selection.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'explanations.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
    # Selection is now frozen, before loading either test set.
    test=fetch_20newsgroups(subset='test',categories=CATEGORIES, return_X_y=False)
    if not isinstance(test, Bunch):
        raise TypeError('Expected sklearn Bunch')
    test_clean=fetch_20newsgroups(subset='test',categories=CATEGORIES,remove=('headers','footers','quotes'), return_X_y=False)
    if not isinstance(test_clean, Bunch):
        raise TypeError('Expected sklearn Bunch')
    web,labels,counts_web=religion_webpages()
    configurations=[('original',train.data,test.data,web),
                    ('cleaned_metadata',train_clean.data,test_clean.data,web),
                    ('lime_selected_words',[remove_words(t,selected) for t in train.data],
                     [remove_words(t,selected) for t in test.data],[remove_words(t,selected) for t in web])]
    rows=[]
    for name,tr,te,we in configurations:
        print('Final evaluation:',name,flush=True)
        model=pipeline().set_params(**search.best_params_).fit(tr,train.target)
        rows.append({'configuration':name,'newsgroups_accuracy':float(accuracy_score(test.target,model.predict(te))),
                     'religion_accuracy':float(accuracy_score(labels,model.predict(we)))})
    fidelity=[e['heldout_weighted_r2'] for e in examples if e['heldout_weighted_r2'] is not None]
    summary={'scope':'adapted LIME-guided text experiment, not exact user-study replication',
             'seed':SEED,'n_train':len(train.data),'n_test':len(test.data),'n_external':len(web),
             'external_class_counts':counts_web,'n_explanations':len(examples),'selected_words':selected,
             'heldout_r2_mean':float(np.mean(fidelity)) if fidelity else None,
             'heldout_r2_min':float(np.min(fidelity)) if fidelity else None,
             'results':rows,'software':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__},
             'hardware':{'system':platform.platform(),'machine':platform.machine(),'processor':platform.processor()},
             'duration_seconds':time.perf_counter()-start}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUT/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__': main()
