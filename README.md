# CI/CD Risk Analyser (Phase I prototype)

Run from inside this folder:

    pip install streamlit scikit-learn plotly pytest
    python -m pytest -q          # 23 tests
    streamlit run dashboard.py

Files
- dashboard.py        Streamlit UI + the 10-stage pipeline view (synopsis Fig 01)
- retriever.py        TF-IDF retrieval + learned-incident file helpers
- scorer.py           deterministic 0-100 risk score
- decider.py          policy gate: allow / human approval / block
- simulator.py        SIMULATED staged rollout, health monitoring, rollback, KB record
- incident_data.json  original knowledge base (10 incidents)

Implemented: stages 4, 5, 6, 10.  Simulated: stages 1, 2, 3, 7, 8, 9 (no real GitHub, CI or Kubernetes).
No LLM is used.

Learned incidents (stage 10) are kept per browser session; refreshing the page resets them.
