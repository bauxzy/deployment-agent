from decider import (ALLOW, BLOCK, REVIEW, decide,
                                     decision_for_score)
from scorer import WEIGHTS, DeploymentInput, analyze_risk


def make(**overrides):
    base = dict(app_name="app", version="v1", description="small change",
                memory_mb=200, cpu_pct=20, traffic="Low", category="Bug Fix",
                unit_tests="Passed", security_scan="Passed")
    base.update(overrides)
    return DeploymentInput(**base)


def fake_incident(sim=1.0, category="memory", severity="Critical", n=1):
    return {"id": f"INC-X{n}", "title": "t", "similarity": sim, "severity": severity,
            "risk_category": category, "resolution": "fix it"}


def test_weights_sum_to_100():
    assert sum(WEIGHTS.values()) == 100


def test_safe_deployment_scores_low_and_is_allowed():
    inp = make()
    risk = analyze_risk(inp, [])
    assert risk.score <= 30
    assert decide(inp, risk, []).decision == ALLOW


def test_score_never_exceeds_100():
    inp = make(memory_mb=99999, cpu_pct=100, traffic="High", category="Feature Addition",
               unit_tests="Failed", security_scan="Failed")
    incidents = [fake_incident(1.0, "memory", n=i) for i in range(5)]
    assert analyze_risk(inp, incidents).score == 100


def test_more_memory_never_lowers_score():
    scores = [analyze_risk(make(memory_mb=m), []).score for m in (100, 400, 900, 1500, 4000)]
    assert scores == sorted(scores)


def test_failed_unit_tests_block_even_when_score_is_low():
    inp = make(unit_tests="Failed")
    risk = analyze_risk(inp, [])
    assert risk.score <= 60
    d = decide(inp, risk, [])
    assert d.decision == BLOCK and "Unit tests" in d.hard_rule


def test_failed_security_scan_blocks():
    inp = make(security_scan="Failed")
    assert decide(inp, analyze_risk(inp, []), []).decision == BLOCK


def test_threshold_boundaries():
    assert decision_for_score(30) == ALLOW
    assert decision_for_score(31) == REVIEW
    assert decision_for_score(60) == REVIEW
    assert decision_for_score(61) == BLOCK


def test_insufficient_evidence_escalates_borderline_case():
    inp = make(memory_mb=800, cpu_pct=50, traffic="Low", category="Configuration Change")
    risk = analyze_risk(inp, [])
    assert 15 < risk.score <= 30
    assert decide(inp, risk, []).decision == REVIEW


def test_no_evidence_is_not_counted_as_safe_or_risky():
    risk = analyze_risk(make(), [])
    assert risk.factor("history").points == 0
    assert "NOT evidence of safety" in risk.factor("history").detail


def test_no_double_counting_when_metric_already_high():
    incident = [fake_incident(0.5, "memory", "High")]
    low_mem = analyze_risk(make(memory_mb=100), incident).history_items[0]
    high_mem = analyze_risk(make(memory_mb=1800), incident).history_items[0]
    assert not low_mem["discounted"]
    assert high_mem["discounted"]
    assert high_mem["weight"] == low_mem["weight"] * 0.5


def test_invalid_input_rejected():
    import pytest
    with pytest.raises(ValueError):
        analyze_risk(make(cpu_pct=150), [])
