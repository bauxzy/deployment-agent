from retriever import IncidentRetriever, load_incidents

REQUIRED = {"id", "title", "description", "root_cause", "impact", "resolution", "tags"}


def test_knowledge_base_has_enough_complete_incidents():
    incidents = load_incidents()
    assert len(incidents) >= 8
    for inc in incidents:
        assert REQUIRED <= set(inc)


def test_memory_query_finds_memory_incidents():
    r = IncidentRetriever(load_incidents())
    results = r.search("memory leak caused out-of-memory crash")
    assert results and results[0]["id"] == "INC-001"


def test_results_sorted_and_in_range():
    r = IncidentRetriever(load_incidents())
    results = r.search("high cpu usage and high traffic caused instability")
    sims = [x["similarity"] for x in results]
    assert sims == sorted(sims, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in sims)


def test_irrelevant_query_returns_nothing():
    r = IncidentRetriever(load_incidents())
    assert r.search("zebra banana orchestra") == []


def test_empty_query_returns_nothing():
    assert IncidentRetriever(load_incidents()).search("   ") == []
