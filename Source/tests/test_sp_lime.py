import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sp_lime import explanation_matrix, global_importance, weighted_coverage, greedy_pick, random_baseline


def test_paper_style_weighted_coverage_example():
    W=np.array([[2,0,0],[0,3,0],[1,0,4]],dtype=float)
    I=np.sqrt(W.sum(axis=0))
    ix, progress=greedy_pick(W,2)
    assert ix==[2,1]
    assert progress[-1]==pytest.approx(I.sum())
    assert weighted_coverage(W,ix)==pytest.approx(I.sum())


def test_duplicate_coverage_not_counted_twice():
    W=np.array([[1,2,0],[2,1,0],[0,0,3]],dtype=float)
    assert weighted_coverage(W,[0,1])==pytest.approx(weighted_coverage(W,[0]))
    selected,_=greedy_pick(W,2)
    assert 2 in selected


def test_deterministic_ties_and_no_gain():
    W=np.array([[1,0],[1,0],[0,0]],dtype=float)
    assert greedy_pick(W,3)[0]==[0]
    assert greedy_pick(W,0)==([],[])


def test_importance_matches_original_text_formula():
    W=np.array([[4,0],[5,3]],dtype=float)
    assert np.allclose(global_importance(W),[3,np.sqrt(3)])


def test_explanation_matrix_abs_sign_and_case():
    data=[{'features':[{'word':'LIME','weight':-.7}]}, {'features':[{'word':'lime','weight':.3}]}]
    W,words=explanation_matrix(data)
    assert words==['lime']
    assert np.allclose(W[:,0],[.7,.3])


def test_seeded_random_is_reproducible():
    W=np.array([[1,0],[0,1],[1,1]],dtype=float)
    assert np.array_equal(random_baseline(W,1,40,18),random_baseline(W,1,40,18))


def test_bad_inputs_rejected():
    with pytest.raises(ValueError): greedy_pick(np.array([[np.nan]]),1)
    with pytest.raises(ValueError): greedy_pick(np.ones((2,2)),3)
    with pytest.raises(ValueError): weighted_coverage(np.ones((2,2)),[0,0])
    with pytest.raises(ValueError): explanation_matrix([])
