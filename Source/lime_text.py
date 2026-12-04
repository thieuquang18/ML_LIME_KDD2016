"""Self-implemented binary word-presence LIME surrogate (Ridge + top-K).
Adapted from Ribeiro et al. (KDD 2016), not the original K-LASSO solver.
"""
import re
import numpy as np
from sklearn.linear_model import Ridge
from lime_core import weighted_r2

TOKEN = re.compile(r'(?u)\b\w\w+\b')  # matches default TF-IDF eligibility
REMOVE_TOKEN = re.compile(r'(?u)\b\w+\b')
TEXT_KERNEL_WIDTH = 0.25  # cosine distance in [0, 1]; adapted exponential kernel
TEXT_RIDGE_ALPHA = 1.0


def kernel_weights(masks, kernel_width=TEXT_KERNEL_WIDTH):
    """Exponential cosine-distance weights for binary masks vs. the all-ones mask."""
    masks = np.asarray(masks, dtype=float)
    if (masks.ndim != 2 or masks.shape[1] == 0
            or not np.isin(masks, [0, 1]).all()
            or not np.isfinite(kernel_width) or kernel_width <= 0):
        raise ValueError('Invalid binary masks or kernel width')
    dist = 1 - np.sqrt(masks.mean(axis=1))
    return np.exp(-(dist**2)/(kernel_width**2))

def remove_words(text, words):
    # Removal is intentionally broader than the TF-IDF token vocabulary.
    blocked = {str(word).lower() for word in words}
    return REMOVE_TOKEN.sub(lambda m: ' ' if m.group().lower() in blocked else m.group(), text)

def explain_text(predict_proba, text, *, class_idx=None, seed=2026,
                 num_samples=600, top_k=10, kernel_width=TEXT_KERNEL_WIDTH, max_words=200):
    if num_samples < 20 or top_k < 1 or max_words < 1 or not np.isfinite(kernel_width) or kernel_width <= 0:
        raise ValueError('Invalid LIME parameters')
    words = list(dict.fromkeys(t.lower() for t in TOKEN.findall(text)))[:max_words]
    if not words:
        raise ValueError('Text contains no eligible tokens')
    rng = np.random.default_rng(seed)
    p = len(words)
    # Words beyond max_words stay fixed: this restriction is recorded in output.
    def neighborhood(n):
        masks = np.ones((n,p))
        for i in range(1,n):
            k = int(rng.integers(1,p+1))
            masks[i,rng.choice(p,k,replace=False)] = 0
        texts = [remove_words(text,[words[j] for j in np.flatnonzero(row == 0)]) for row in masks]
        values = np.asarray(predict_proba(texts))
        weights = kernel_weights(masks, kernel_width)
        return masks,values,weights
    z,probs,w = neighborhood(num_samples)
    if class_idx is None: class_idx=int(np.argmax(probs[0]))
    y=probs[:,class_idx]
    initial=Ridge(alpha=TEXT_RIDGE_ALPHA).fit(z,y,sample_weight=w)
    cols=np.argsort(-np.abs(initial.coef_),kind='stable')[:min(top_k,p)]
    model=Ridge(alpha=TEXT_RIDGE_ALPHA).fit(z[:,cols],y,sample_weight=w)
    # Independent perturbations for generalization of the local surrogate.
    ztest,ptest,wtest=neighborhood(max(100,num_samples//2))
    pred=model.predict(ztest[:,cols])
    target=ptest[:,class_idx]
    r2=weighted_r2(target, pred, wtest)
    rows=[{'word':words[j],'weight':float(c)} for j,c in zip(cols,model.coef_)]
    return {'class_idx':class_idx,'black_box_probability':float(y[0]),
            'surrogate_probability':float(model.predict(np.ones((1,len(cols))))[0]),
            'heldout_weighted_r2':None if r2 is None else float(r2),
            'features':rows,'num_samples':num_samples,'seed':seed,
            'kernel_width':kernel_width,'alpha':TEXT_RIDGE_ALPHA,'max_words':max_words,
            'n_perturbed_words':p,'selection':'absolute Ridge coefficients then Ridge refit'}
