"""
RAG-Based CI/CD Risk Analyser for Cloud-Native Applications - Streamlit dashboard.
Run with:  streamlit run dashboard.py

Covers the 10 stages of the synopsis workflow (Fig 01). Stages 4-6 and 10 are
implemented; stages 1-3 and 7-9 are SIMULATED (no real GitHub, CI, Kubernetes).
"""
import html

import plotly.graph_objects as go
import streamlit as st

from decider import ALLOW, ALLOW_MAX, BLOCK, REVIEW, REVIEW_MAX, decide
from retriever import (MIN_SIMILARITY, TOP_K, IncidentRetriever, build_query,
                       load_incidents)
from scorer import (CHANGE_CATEGORIES, TRAFFIC_LEVELS, WEIGHTS,
                    DeploymentInput, analyze_risk)
from simulator import (FAULTS, LIMITS, MANUAL, PROMOTED, ROLLED_BACK,
                       build_incident_record, decide_recovery, simulate_rollout)

st.set_page_config(page_title="CI/CD Risk Analyser", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------- scenarios
SCENARIOS = {
    "A": {
        "label": "🟢 A: Safe deployment",
        "values": {
            "app_name": "billing-api", "version": "v1.0.1",
            "description": "Fix a typo in the invoice footer and correct a null check in the login form validation.",
            "memory_mb": 180, "cpu_pct": 20, "traffic": "Low", "category": "Bug Fix",
            "unit_tests": "Passed", "security_scan": "Passed",
            "fault": "Healthy", "rollback_safe": "Yes",
        },
    },
    "B": {
        "label": "🟠 B: Risky deployment (then rollback + learning)",
        "values": {
            "app_name": "order-service", "version": "v2.5.0",
            "description": "Add a product recommendation feature that loads the full catalog into an in-memory cache and runs heavy ranking computation for every request.",
            "memory_mb": 1800, "cpu_pct": 85, "traffic": "High", "category": "Feature Addition",
            "unit_tests": "Passed", "security_scan": "Passed",
            "fault": "Memory leak", "rollback_safe": "Yes",
        },
    },
    "C": {
        "label": "🔴 C: Failed validation",
        "values": {
            "app_name": "payment-gateway", "version": "v3.1.0",
            "description": "Upgrade the payment SDK library to the latest major version.",
            "memory_mb": 600, "cpu_pct": 55, "traffic": "Medium", "category": "Dependency Update",
            "unit_tests": "Failed", "security_scan": "Passed",
            "fault": "Healthy", "rollback_safe": "Yes",
        },
    },
    "D": {
        "label": "🟣 D: Failed rollout, rollback unsafe",
        "values": {
            "app_name": "billing-db", "version": "v4.0.0",
            "description": "Change the order database connection configuration settings and run a schema migration at startup.",
            "memory_mb": 700, "cpu_pct": 50, "traffic": "Medium", "category": "Configuration Change",
            "unit_tests": "Passed", "security_scan": "Passed",
            "fault": "Error burst", "rollback_safe": "No",
        },
    },
}


def reset_run_state() -> None:
    st.session_state["result"] = None
    st.session_state["approval"] = None
    st.session_state["kb_saved_id"] = None


def load_scenario(name: str) -> None:
    for key, value in SCENARIOS[name]["values"].items():
        st.session_state[key] = value
    reset_run_state()


def set_approval(choice: str) -> None:
    st.session_state["approval"] = choice


def save_incident(record: dict) -> None:
    """Learned incidents live in THIS visitor's session only (not shared, not on disk)."""
    st.session_state["learned"] = st.session_state["learned"] + [record]
    st.session_state["kb_saved_id"] = record["id"]


def reset_knowledge() -> None:
    st.session_state["learned"] = []
    st.session_state["kb_saved_id"] = None


for _k, _v in SCENARIOS["A"]["values"].items():
    st.session_state.setdefault(_k, _v)
st.session_state.setdefault("result", None)
st.session_state.setdefault("approval", None)
st.session_state.setdefault("kb_saved_id", None)
st.session_state.setdefault("learned", [])


def get_retriever() -> IncidentRetriever:
    """Per-visitor retriever: original 10 incidents + this session's learned incidents.
    Rebuilt only when the number of learned incidents changes (fast: a few documents)."""
    n = len(st.session_state["learned"])
    if st.session_state.get("retriever_n") != n or "retriever" not in st.session_state:
        st.session_state["retriever"] = IncidentRetriever(load_incidents() + st.session_state["learned"])
        st.session_state["retriever_n"] = n
    return st.session_state["retriever"]


learned = st.session_state["learned"]
retriever = get_retriever()


def banner(title: str, subtitle: str, color: str, extra: str = "") -> None:
    st.markdown(
        f"""<div style="background:{color};padding:16px 24px;border-radius:12px;color:white;">
        <div style="font-size:0.9rem;opacity:0.9;">{subtitle}</div>
        <div style="font-size:1.8rem;font-weight:700;">{title}</div>{extra}</div>""",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("🛡️ Project overview")
    st.write(
        "Before a deployment goes live, the system retrieves similar **past incidents**, "
        "calculates a **risk score** and decides: allow, ask a human, or block. "
        "It then simulates a staged rollout with health monitoring and rollback, and "
        "learns from failures."
    )
    st.caption("Lower score = safer. Retrieval is lexical (TF-IDF). No LLM is used. "
               "Deployment, monitoring and rollback are SIMULATED (no real Kubernetes).")
    with st.expander(f"📚 Incident knowledge base ({len(retriever.incidents)})"):
        for inc in retriever.incidents:
            new = "🆕 " if inc["id"].startswith("INC-L") else ""
            st.markdown(f"{new}**{inc['id']}** {inc['title']}  \n`{inc['risk_category']}` · {inc['severity']}")
        st.caption("Learned incidents last for this browser session only.")
        st.button("Reset learned incidents", key="btn_reset_kb", on_click=reset_knowledge,
                  disabled=len(learned) == 0)
    st.subheader("🎬 Demo scenarios")
    for name, sc in SCENARIOS.items():
        st.button(sc["label"], key=f"btn_{name}", on_click=load_scenario, args=(name,))
    with st.expander("⚙️ Scoring weights (max points)"):
        for k, v in WEIGHTS.items():
            st.write(f"{k}: {v}")
        st.write(f"Thresholds: ALLOW ≤ {ALLOW_MAX}, REVIEW ≤ {REVIEW_MAX}, BLOCK above")
    with st.expander("🩺 Runtime health limits (simulated)"):
        st.write(f"CPU > {LIMITS['cpu_pct']:.0f}%")
        st.write(f"Memory > expected × {LIMITS['memory_factor']}")
        st.write(f"Latency > {LIMITS['latency_ms']:.0f} ms")
        st.write(f"Error rate > {LIMITS['error_pct']}%")

# ------------------------------------------------------------------- header
st.title("RAG-Based CI/CD Risk Analyser for Cloud-Native Applications")
st.caption("Deployment Decision & Continuous Delivery Agent · Phase I prototype · "
           "AI-powered deployment risk assessment")

# --------------------------------------------------------------------- form
st.subheader("1 · Deployment information")
c1, c2 = st.columns(2)
with c1:
    st.text_input("Application name", key="app_name")
    st.text_input("Deployment version", key="version")
with c2:
    st.selectbox("Change category", CHANGE_CATEGORIES, key="category")
    st.radio("Expected traffic level", TRAFFIC_LEVELS, horizontal=True, key="traffic")
st.text_area("Description of code changes", key="description", height=90)
c3, c4, c5, c6 = st.columns(4)
with c3:
    st.number_input("Expected memory usage (MB)", min_value=0, max_value=32768, step=50, key="memory_mb")
with c4:
    st.slider("Expected CPU usage (%)", 0, 100, key="cpu_pct")
with c5:
    st.radio("Unit test status", ["Passed", "Failed"], horizontal=True, key="unit_tests")
with c6:
    st.radio("Security scan status", ["Passed", "Failed"], horizontal=True, key="security_scan")
with st.expander("🧪 Runtime simulation settings (demo only)"):
    st.caption("Used only if the deployment is allowed/approved: what the simulated rollout "
               "does at runtime, and whether a rollback is configured and safe.")
    r1, r2 = st.columns(2)
    with r1:
        st.selectbox("Runtime behaviour after deployment", FAULTS, key="fault")
    with r2:
        st.radio("Rollback configured and safe?", ["Yes", "No"], horizontal=True, key="rollback_safe")

if st.button("ANALYSE DEPLOYMENT RISK", type="primary"):
    s = st.session_state
    inputs = DeploymentInput(
        app_name=s["app_name"], version=s["version"], description=s["description"],
        memory_mb=s["memory_mb"], cpu_pct=s["cpu_pct"], traffic=s["traffic"],
        category=s["category"], unit_tests=s["unit_tests"], security_scan=s["security_scan"],
    )
    query = build_query(inputs)
    retrieved = retriever.search(query)
    risk = analyze_risk(inputs, retrieved)
    decision = decide(inputs, risk, retrieved)
    reset_run_state()
    st.session_state["result"] = {
        "inputs": inputs, "query": query, "retrieved": retrieved, "risk": risk,
        "decision": decision,
        "runtime": {"fault": s["fault"], "rollback_safe": s["rollback_safe"] == "Yes"},
    }

# ------------------------------------------------------------------ results
res = st.session_state["result"]
if res is None:
    st.info("Load a demo scenario from the sidebar (or edit the form) and click **ANALYSE DEPLOYMENT RISK**.")
    st.stop()

inputs, retrieved, risk, decision = res["inputs"], res["retrieved"], res["risk"], res["decision"]
approval = st.session_state["approval"]
validation_failed = decision.hard_rule != ""

# ---- stages 7-9 (simulated) are only reached if allowed or human-approved ----
deploy_ok = decision.decision == ALLOW or (decision.decision == REVIEW and approval == "approved")
steps = recovery = record = None
if deploy_ok:
    steps = simulate_rollout(inputs, res["runtime"]["fault"])
    recovery = decide_recovery(steps, res["runtime"]["rollback_safe"])
    record = build_incident_record(inputs, steps, recovery, len(learned))
kb_id = st.session_state["kb_saved_id"]


def stage_rows() -> list:
    rows = []

    def add(n, name, status, impl):
        rows.append({"#": n, "Stage (synopsis Fig 01)": name, "Status": status, "Implementation": impl})

    pre = "ℹ️ Advisory: " if validation_failed else "✅ "
    add(1, "Developer pushes code", "✅ Event received", "Simulated (form submit)")
    add(2, "CI: build, unit tests, security scan",
        f"⛔ {decision.hard_rule}: pipeline stops" if validation_failed else "✅ Passed",
        "Simulated (Passed/Failed inputs)")
    add(3, "Collect deployment evidence", pre + "collected", "Partly simulated (manual inputs)")
    add(4, "RAG historical knowledge retrieval", pre + f"{len(retrieved)} incident(s)", "Implemented (TF-IDF)")
    add(5, "Deployment risk analysis", pre + f"score {risk.score}/100", "Implemented (rules; no LLM)")
    if decision.decision == ALLOW:
        gate = "✅ ALLOW"
    elif decision.decision == BLOCK:
        gate = "⛔ BLOCKED"
    elif approval == "approved":
        gate = "✅ Human approved"
    elif approval == "rejected":
        gate = "⛔ Human rejected"
    else:
        gate = "⏳ Awaiting human approval"
    add(6, "Policy gate (allow / human approval / block)", gate, "Implemented")
    if deploy_ok:
        add(7, "Deploy to Kubernetes", "✅ Staged rollout 10% → 50% → 100%", "Simulated (no real cluster)")
        last = steps[-1]
        add(8, "Monitor CPU, memory, latency, error rate",
            "✅ Healthy at every stage" if last["healthy"] else f"❌ Violation at {last['traffic_pct']}% traffic",
            "Simulated metrics")
        add(9, "Rollback / manual recovery",
            {PROMOTED: "✅ Not needed: promoted", ROLLED_BACK: "↩️ Rollback performed",
             MANUAL: "🛠️ Manual intervention required"}[recovery], "Simulated")
    else:
        waiting = decision.decision == REVIEW and approval is None
        add(7, "Deploy to Kubernetes", "⏳ Waiting for approval" if waiting else "⏭️ Not deployed", "Simulated")
        add(8, "Monitor CPU, memory, latency, error rate", "—", "Simulated metrics")
        add(9, "Rollback / manual recovery", "—", "Simulated")
    if kb_id:
        kb = f"✅ Saved as {kb_id}"
    elif record:
        kb = "⏳ Incident ready: click Save below"
    elif deploy_ok:
        kb = "✅ Deployment succeeded: no incident to add"
    else:
        kb = "—"
    add(10, "Update historical knowledge base", kb, "Implemented (kept for this browser session)")
    return rows


st.divider()
st.subheader("2 · Assessment result")
extra = (f"<div style='margin-top:4px;'>Hard rule triggered: {html.escape(decision.hard_rule)}</div>"
         if validation_failed else "")
banner(decision.decision,
       f"DEPLOYMENT DECISION · {html.escape(inputs.app_name)} {html.escape(inputs.version)}",
       decision.color, extra)
if validation_failed:
    st.caption("In the full pipeline (Fig 01) the run stops at stage 2. The analysis below is "
               "advisory, shown so the decision can be explained.")
baseline = "STOP (validation failed)" if validation_failed else "ALLOW"
st.info(f"Traditional pipeline (tests + security scan only): **{baseline}**.  "
        f"This system: **{decision.decision}**.")

with st.expander("📋 Pipeline stages (synopsis Fig 01)", expanded=True):
    st.dataframe(stage_rows(), hide_index=True)

left, right = st.columns([1, 1])
with left:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=risk.score, number={"suffix": " / 100"},
        title={"text": "Deployment Risk Score (lower = safer)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": decision.color},
            "steps": [
                {"range": [0, ALLOW_MAX], "color": "#d4f5dd"},
                {"range": [ALLOW_MAX, REVIEW_MAX], "color": "#ffe8c2"},
                {"range": [REVIEW_MAX, 100], "color": "#f9d0d0"},
            ],
        },
    ))
    fig.update_layout(height=300, margin=dict(l=30, r=30, t=60, b=10))
    st.plotly_chart(fig)
with right:
    m1, m2 = st.columns(2)
    m1.metric("Risk score", f"{risk.score}/100")
    m2.metric("Risk level", decision.risk_level)
    m3, m4 = st.columns(2)
    m3.metric("Evidence confidence", decision.confidence)
    m4.metric("Incidents retrieved", len(retrieved))
    st.markdown("**Why this decision?**")
    for reason in decision.reasons:
        st.markdown(f"- {reason}")

st.subheader("3 · Risk factor breakdown")
labels = [f.label for f in risk.factors]
bar = go.Figure()
bar.add_bar(y=labels, x=[f.max_points for f in risk.factors], orientation="h",
            name="Maximum points", marker_color="#e3e6ea")
bar.add_bar(y=labels, x=[f.points for f in risk.factors], orientation="h",
            name="Points scored", marker_color=decision.color)
bar.update_layout(barmode="overlay", height=330, margin=dict(l=10, r=10, t=10, b=10),
                  yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.15))
st.plotly_chart(bar)
st.dataframe(
    [{"Factor": f.label, "Points": round(f.points, 1), "Max": f.max_points, "Why": f.detail}
     for f in risk.factors],
    hide_index=True,
)
st.caption(f"Total = {risk.raw_score:.1f} points, rounded to {risk.score}.")

st.subheader("4 · Retrieved historical incidents")
st.caption(f"TF-IDF + cosine similarity · top {TOP_K} · minimum similarity {MIN_SIMILARITY}")
with st.expander("Search query used (description + keywords added from the form fields)"):
    st.write(res["query"])
if not retrieved:
    st.warning("Insufficient historical evidence: no past incident was similar enough. "
               "This does NOT mean the deployment is safe; the score relies on deployment metrics only.")
contrib = {it["id"]: it for it in risk.history_items}
for n, inc in enumerate(retrieved):
    it = contrib[inc["id"]]
    new = "🆕 learned · " if inc["id"].startswith("INC-L") else ""
    with st.expander(f"{inc['id']} · {inc['title']} · {new}similarity {inc['similarity']:.2f}", expanded=(n == 0)):
        st.progress(min(1.0, inc["similarity"]))
        st.markdown(f"**Description:** {inc['description']}")
        st.markdown(f"**Root cause:** {inc['root_cause']}")
        st.markdown(f"**Impact:** {inc['impact']}")
        st.markdown(f"**Resolution:** {inc['resolution']}")
        st.markdown("**Tags:** " + " ".join(f"`{t}`" for t in inc["tags"]))
        note = " (halved: this hazard is already scored by a metric above)" if it["discounted"] else ""
        st.markdown(f"**Severity:** {inc['severity']} · **Contribution to risk score:** +{it['points']:.1f} pts{note}")

st.subheader("5 · Recommended corrective actions")
for action in decision.actions:
    st.markdown(f"- {action}")

# ------------------------------------------------- stage 6: human approval
if decision.decision == REVIEW:
    st.subheader("6 · Human approval")
    if approval is None:
        st.warning("This deployment needs a human decision before it can proceed.")
        b1, b2, _ = st.columns([1, 1, 3])
        b1.button("✅ Approve and deploy", key="btn_approve", on_click=set_approval, args=("approved",))
        b2.button("⛔ Reject", key="btn_reject", on_click=set_approval, args=("rejected",))
    elif approval == "approved":
        st.success("A human approver approved this deployment.")
    else:
        st.error("A human approver rejected this deployment. Nothing was deployed.")

# ------------------------------------------- stages 7-9: simulated rollout
if deploy_ok:
    st.subheader("7 · Controlled deployment and runtime monitoring (SIMULATED)")
    st.caption("No real Kubernetes cluster is used. Metrics are generated from the form values and the "
               "runtime behaviour chosen in the simulation settings, to demonstrate the control logic.")
    st.dataframe(
        [{"Traffic on new version": f"{s['traffic_pct']}%", "CPU %": round(s["cpu_pct"]),
          "Memory MB": round(s["memory_mb"]), "Latency ms": round(s["latency_ms"]),
          "Error %": round(s["error_pct"], 1),
          "Health": "✅ Healthy" if s["healthy"] else "❌ " + "; ".join(s["violations"])}
         for s in steps],
        hide_index=True,
    )
    color = {PROMOTED: "#2e9e4f", ROLLED_BACK: "#f08c00", MANUAL: "#d63031"}[recovery]
    banner(recovery, "RUNTIME OUTCOME (stages 8-9)", color)

    # --------------------------------------- stage 10: knowledge-base update
    st.subheader("8 · Knowledge-base update")
    if record is None:
        st.success("The deployment was healthy at every stage, so there is no incident to add.")
    elif kb_id:
        st.success(f"Saved as {kb_id}. Re-run **ANALYSE DEPLOYMENT RISK** on the same deployment: "
                   f"the new incident will now be retrieved and the score will change.")
    else:
        st.write("The failed rollout can be added to the knowledge base for future assessments:")
        st.json({k: record[k] for k in ("id", "title", "description", "resolution", "risk_category", "severity")})
        st.button("💾 Save incident to knowledge base", key="btn_save_kb", on_click=save_incident, args=(record,))
