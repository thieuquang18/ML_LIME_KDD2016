from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lime_core import explain_tabular, weighted_r2
from lime_text import explain_text, remove_words, kernel_weights
from sp_lime import explanation_matrix, greedy_pick
from log_wandb import iter_artifact_files


def test_remove_single_character_and_case():
    assert remove_words('good bad a I x AX', ['A', 'i', 'x']).split() == ['good', 'bad', 'AX']


def test_kernel_is_monotone_for_binary_masks():
    masks = [[1,1,1,1], [1,1,1,0], [1,1,0,0], [0,0,0,0]]
    w = kernel_weights(masks)
    assert w[0] == pytest.approx(1.0)
    assert np.all(np.diff(w) < 0)
    assert w[2] == pytest.approx(np.exp(-((1-np.sqrt(.5))/.25)**2))


def test_text_top_k_is_enforced():
    def model(texts):
        y = np.array([.2 + .5*('good' in t.split()) for t in texts])
        return np.column_stack([1-y, y])
    e = explain_text(model, 'good bad neutral other', class_idx=1, top_k=1, num_samples=300)
    assert len(e['features']) == 1
    assert e['features'][0]['word'] == 'good'


def test_constant_tabular_fidelity_is_undefined():
    def model(x):
        return np.tile([.3,.7], (len(x),1))
    bg = np.random.default_rng(3).normal(size=(50,2))
    e = explain_tabular(model, [0.,0.], bg, top_k=2)
    assert e.fidelity_r2 is None
    assert e.prediction_surrogate == pytest.approx(.7)


def test_constant_text_fidelity_is_undefined():
    def model(texts):
        return np.tile([.3,.7], (len(texts),1))
    assert explain_text(model, 'good bad', top_k=1)['heldout_weighted_r2'] is None


def test_weighted_r2_nonconstant_and_near_constant():
    assert weighted_r2([0.,1.], [0.,1.], [1.,2.]) == pytest.approx(1.0)
    assert weighted_r2([.7,.7+1e-10], [.6,.6], [1.,2.]) is None
    assert weighted_r2([0.,1.], [.5,.5], [1.,1.]) == pytest.approx(0.0)


def test_greedy_accepts_tiny_positive_gains():
    W = np.array([[1.,0.],[0.,1.]])
    assert greedy_pick(W, 2, np.array([1e-15,2e-15]))[0] == [1,0]


def test_duplicate_normalized_feature_rejected():
    with pytest.raises(ValueError, match='Duplicate normalized feature'):
        explanation_matrix([{'features':[{'word':'US','weight':.5}, {'word':'us','weight':-.2}]}])


def test_wandb_allowlist_excludes_nested_results(tmp_path):
    (tmp_path/'summary.json').write_text('{}')
    (tmp_path/'unapproved.csv').write_text('private')
    for name in ['text_lime','sp_lime']:
        d = tmp_path/name
        d.mkdir()
        (d/'summary.json').write_text('{}')
    assert [p.name for p in iter_artifact_files(tmp_path)] == ['summary.json']
