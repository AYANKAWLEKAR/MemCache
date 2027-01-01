"""Sampler determinism, stratification, and the superset property."""

import pytest

from evals.longmemeval.dataset import ABILITIES, ability, stratified_sample


def _fake(qid, qtype):
    return {"question_id": qid, "question_type": qtype}


def _pool():
    instances = []
    for i in range(20):
        instances.append(_fake(f"ssu-{i}", "single-session-user"))
        instances.append(_fake(f"ms-{i}", "multi-session"))
        instances.append(_fake(f"tr-{i}", "temporal-reasoning"))
        instances.append(_fake(f"ku-{i}", "knowledge-update"))
        instances.append(_fake(f"ab-{i}_abs", "single-session-user"))
    return instances


def test_ability_mapping():
    assert ability(_fake("x", "single-session-user")) == "single-session"
    assert ability(_fake("x", "single-session-assistant")) == "single-session"
    assert ability(_fake("x", "single-session-preference")) == "single-session"
    assert ability(_fake("x", "multi-session")) == "multi-session"
    assert ability(_fake("x", "temporal-reasoning")) == "temporal-reasoning"
    assert ability(_fake("x", "knowledge-update")) == "knowledge-update"
    assert ability(_fake("x_abs", "multi-session")) == "abstention"


def test_stratified_counts_and_determinism():
    sample_a = stratified_sample(_pool(), per_type=3, seed=7)
    sample_b = stratified_sample(_pool(), per_type=3, seed=7)
    assert [i["question_id"] for i in sample_a] == [i["question_id"] for i in sample_b]
    per = {}
    for inst in sample_a:
        per[ability(inst)] = per.get(ability(inst), 0) + 1
    assert per == {a: 3 for a in ABILITIES}


def test_superset_property():
    small = {i["question_id"] for i in stratified_sample(_pool(), per_type=2, seed=7)}
    large = {i["question_id"] for i in stratified_sample(_pool(), per_type=5, seed=7)}
    assert small <= large


def test_insufficient_pool_raises():
    with pytest.raises(ValueError):
        stratified_sample(_pool(), per_type=25, seed=7)


def test_type_filter():
    sample = stratified_sample(_pool(), per_type=2, seed=7, types=["abstention"])
    assert len(sample) == 2
    assert all(ability(i) == "abstention" for i in sample)
