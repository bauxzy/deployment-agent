from decider import BLOCK, decide
from retriever import (IncidentRetriever, load_incidents, load_learned_incidents,
                       reset_learned_incidents, save_learned_incident, build_query)
from scorer import DeploymentInput, analyze_risk
from simulator import (MANUAL, PROMOTED, ROLLED_BACK, build_incident_record,
                       decide_recovery, simulate_rollout)


def risky():
    return DeploymentInput(
        "order-service", "v2.5.0",
        "Add a product recommendation feature that loads the full catalog into an in-memory cache "
        "and runs heavy ranking computation for every request.",
        1800, 85, "High", "Feature Addition", "Passed", "Passed")


def safe():
    return DeploymentInput("api", "v1", "small fix", 180, 20, "Low", "Bug Fix", "Passed", "Passed")


def test_healthy_rollout_is_promoted():
    steps = simulate_rollout(safe(), "Healthy")
    assert [s["traffic_pct"] for s in steps] == [10, 50, 100]
    assert decide_recovery(steps, True) == PROMOTED
    assert build_incident_record(safe(), steps, PROMOTED, 0) is None


def test_memory_leak_stops_at_50_percent_and_rolls_back_when_safe():
    steps = simulate_rollout(risky(), "Memory leak")
    assert steps[-1]["traffic_pct"] == 50 and not steps[-1]["healthy"]
    assert "memory" in steps[-1]["violation_keys"]
    assert decide_recovery(steps, True) == ROLLED_BACK


def test_unsafe_rollback_requires_manual_intervention():
    steps = simulate_rollout(risky(), "CPU spike")
    assert not steps[-1]["healthy"]
    assert decide_recovery(steps, False) == MANUAL


def test_error_burst_is_detected():
    steps = simulate_rollout(safe(), "Error burst")
    assert "error" in steps[-1]["violation_keys"]


def test_incident_record_has_required_fields_and_id():
    inp = risky()
    steps = simulate_rollout(inp, "Memory leak")
    rec = build_incident_record(inp, steps, ROLLED_BACK, 4)
    assert rec["id"] == "INC-L005"
    for field in ("title", "description", "root_cause", "impact", "resolution", "tags",
                  "risk_category", "severity"):
        assert field in rec
    assert rec["risk_category"] == "memory"


def test_learned_incident_file_helpers(tmp_path):
    path = tmp_path / "learned.json"
    assert load_learned_incidents(path) == []
    save_learned_incident({"id": "INC-L001"}, path)
    assert load_learned_incidents(path) == [{"id": "INC-L001"}]
    reset_learned_incidents(path)
    assert load_learned_incidents(path) == []


def test_system_learns_from_a_failed_rollout():
    """After a failed rollout is added to the knowledge base, the same deployment scores higher."""
    inp = risky()
    base = IncidentRetriever(load_incidents())
    before = analyze_risk(inp, base.search(build_query(inp)))
    steps = simulate_rollout(inp, "Memory leak")
    rec = build_incident_record(inp, steps, ROLLED_BACK, 0)
    learned = IncidentRetriever(load_incidents() + [rec])
    results = learned.search(build_query(inp))
    after = analyze_risk(inp, results)
    assert results[0]["id"] == "INC-L001"
    assert after.score > before.score
    assert decide(inp, after, results).decision == BLOCK
