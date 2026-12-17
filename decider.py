"""
Decision engine: turns a risk score + hard rules into a deployment decision.

Rule order (first match wins):
  1. Unit tests failed          -> BLOCK  (hard rule, ignores the score)
  2. Security scan failed       -> BLOCK  (hard rule, ignores the score)
  3. score > REVIEW_MAX         -> BLOCK
  4. score > ALLOW_MAX          -> HUMAN APPROVAL REQUIRED
  5. score <= ALLOW_MAX but NO relevant historical evidence AND
     score > EVIDENCE_ESCALATION_FLOOR -> HUMAN APPROVAL REQUIRED
     (no history is not proof of safety, so borderline cases get a human look)
  6. otherwise                  -> ALLOW (confidence is reported as Low if no evidence)
"""
from dataclasses import dataclass, field

from scorer import DeploymentInput, RiskResult

# ---- Configurable thresholds ------------------------------------------------
ALLOW_MAX = 30                  # 0-30   -> ALLOW
REVIEW_MAX = 60                 # 31-60  -> HUMAN APPROVAL, 61-100 -> BLOCK
EVIDENCE_ESCALATION_FLOOR = 15  # see rule 5 above
# ----------------------------------------------------------------------------

ALLOW = "ALLOW DEPLOYMENT"
REVIEW = "HUMAN APPROVAL REQUIRED"
BLOCK = "BLOCK DEPLOYMENT"

COLORS = {ALLOW: "#2e9e4f", REVIEW: "#f08c00", BLOCK: "#d63031"}


@dataclass
class Decision:
    decision: str
    risk_level: str
    color: str
    confidence: str
    hard_rule: str = ""                      # non-empty if a hard rule forced the decision
    reasons: list = field(default_factory=list)
    actions: list = field(default_factory=list)


def risk_level(score: int) -> str:
    if score <= ALLOW_MAX:
        return "Low"
    if score <= REVIEW_MAX:
        return "Medium"
    return "High"


def decision_for_score(score: int) -> str:
    if score <= ALLOW_MAX:
        return ALLOW
    if score <= REVIEW_MAX:
        return REVIEW
    return BLOCK


def decide(inp: DeploymentInput, risk: RiskResult, retrieved: list) -> Decision:
    score = risk.score
    has_evidence = len(retrieved) > 0
    reasons, hard_rule = [], ""

    # Confidence in the assessment (evidence quality), separate from the risk itself
    if not has_evidence:
        confidence = "Low"
    elif retrieved[0]["similarity"] >= 0.3:
        confidence = "High"
    else:
        confidence = "Medium"

    if inp.unit_tests == "Failed":
        decision, hard_rule = BLOCK, "Unit tests failed"
    elif inp.security_scan == "Failed":
        decision, hard_rule = BLOCK, "Security scan failed"
    else:
        decision = decision_for_score(score)
        if decision == ALLOW and not has_evidence and score > EVIDENCE_ESCALATION_FLOOR:
            decision = REVIEW
            reasons.append(
                "No relevant historical incident was found. The absence of history is not "
                "treated as proof of safety, so a human should review this borderline case."
            )

    # ---- Reasons -----------------------------------------------------------
    if hard_rule:
        reasons.append(f"HARD RULE: {hard_rule}. Deployment is blocked regardless of the "
                       f"calculated risk score ({score}/100).")
    reasons.append(f"Calculated risk score is {score}/100 ({risk_level(score)} risk).")
    top = sorted((f for f in risk.factors if f.points > 0), key=lambda f: f.points, reverse=True)[:3]
    for f in top:
        reasons.append(f"{f.label}: +{f.points:.1f} of {f.max_points:.0f} points ({f.detail}).")
    if has_evidence:
        best = retrieved[0]
        reasons.append(f"Most similar past incident: {best['id']} - {best['title']} "
                       f"(similarity {best['similarity']:.2f}).")
    else:
        reasons.append("Insufficient historical evidence: no past incident was similar enough. "
                       "The decision rests on deployment metrics only (lower confidence).")

    return Decision(decision, risk_level(score), COLORS[decision], confidence,
                    hard_rule, reasons, recommend(inp, risk, retrieved, has_evidence))


def recommend(inp: DeploymentInput, risk: RiskResult, retrieved: list, has_evidence: bool) -> list:
    """Rule-based corrective actions (templates, not LLM-generated text)."""
    actions = []
    if inp.unit_tests == "Failed":
        actions.append("Fix the failing unit tests and re-run the pipeline before redeploying.")
    if inp.security_scan == "Failed":
        actions.append("Resolve the security scan findings (update vulnerable packages, fix flagged code) and re-scan.")
    if risk.factor("memory").fraction >= 0.5:
        actions.append("Profile memory usage, set container memory limits and run a soak test to check for leaks.")
    if risk.factor("cpu").fraction >= 0.5:
        actions.append("Profile CPU hot paths, load test the change and configure CPU-based autoscaling.")
    if inp.traffic == "High":
        actions.append("Use a canary / gradual rollout, avoid peak-traffic windows and prepare a rollback plan.")
    if inp.category == "Dependency Update":
        actions.append("Pin exact dependency versions and run compatibility / integration tests.")
    if inp.category == "Configuration Change":
        actions.append("Validate the configuration in staging and add a startup smoke test.")
    for inc in retrieved[:2]:
        actions.append(f"Apply lessons from {inc['id']}: {inc['resolution']}")
    if not has_evidence:
        actions.append("Add comparable past incidents to the knowledge base to improve future assessments.")
    if not actions:
        actions.append("No special action needed; follow the normal release process and monitor after deployment.")
    return actions
