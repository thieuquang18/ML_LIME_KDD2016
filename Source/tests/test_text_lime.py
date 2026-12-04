import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import numpy as np
from lime_text import explain_text, remove_words

def model(texts):
    y=np.array([.2 + .5*('good' in t.split()) - .1*('bad' in t.split()) for t in texts])
    return np.column_stack([1-y,y])

def test_word_removal_boundaries():
    assert remove_words('CAT cat catalog', ['cat']).strip() == 'catalog'

def test_text_recovers_known_effects_on_unseen_perturbations():
    e=explain_text(model,'good bad neutral',class_idx=1,top_k=3,num_samples=300)
    w={r['word']:r['weight'] for r in e['features']}
    assert w['good']>.4 and w['bad']<-.07
    assert e['heldout_weighted_r2']>.98

def test_text_explanation_deterministic():
    assert explain_text(model,'good bad neutral',seed=4)==explain_text(model,'good bad neutral',seed=4)

def test_no_tokens_rejected():
    import pytest
    with pytest.raises(ValueError): explain_text(model,'!!!')
