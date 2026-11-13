import numpy as np
import pytest
from historical_reanalysis import choose_round, scores, vote


def result(rid, train, val, test_prediction):
    y=np.array([0,1])
    return {'round_id':rid,'train':scores(y,np.array(train)),
            'validation':scores(y,np.array(val)),
            'test':scores(y,np.array(test_prediction))}


def test_missing_test_does_not_select_another_round():
    winner=result(1,[0,1],[0,1],[-1,1])
    loser=result(2,[0,1],[0,0],[0,1])
    assert choose_round([winner,loser])['round_id']==1
    assert winner['test']['accuracy'] is None
    assert winner['test']['expected']==2
    assert winner['test']['pessimistic_accuracy']==.5
    assert winner['test']['optimistic_accuracy']==1


def test_missing_training_disqualifies_before_selection():
    assert choose_round([result(1,[-1,1],[0,1],[0,1])]) is None


def test_earliest_round_breaks_tie():
    a=result(7,[0,1],[0,1],[0,0])
    b=result(3,[0,1],[0,1],[0,1])
    assert choose_round([a,b])['round_id']==3


def test_legacy_minimum_train_validation_preserved():
    a=result(1,[0,0],[0,1],[0,1])
    b=result(2,[0,1],[0,1],[0,0])
    assert choose_round([a,b])['round_id']==2


def test_ci_uses_actual_expected_test_count():
    small=scores(np.zeros(20,dtype=int),np.zeros(20,dtype=int))
    large=scores(np.zeros(200,dtype=int),np.zeros(200,dtype=int))
    assert small['ci_low'] < large['ci_low']
    assert small['ci_high']==1


def test_vote_does_not_invent_missing_component():
    got=vote([np.array([0,1]),np.array([0,1]),np.array([-1,0])])
    assert got.tolist()==[-1,1]


def test_all_missing_test_has_no_primary_accuracy():
    got=scores(np.array([0,1]),np.array([-1,-1]))
    assert got['accuracy'] is None
    assert got['observed_only_accuracy'] is None
    assert got['ci_low'] is None
    assert got['pessimistic_accuracy']==0
    assert got['optimistic_accuracy']==1


def test_no_even_ensembles_without_tie_policy():
    with pytest.raises(ValueError):vote([np.array([0]),np.array([1])])
