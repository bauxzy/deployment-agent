"""
Deterministic risk scoring. No LLM, no randomness: same input -> same score.

SCORE = sum of 7 factors. Each factor has a maximum number of points (WEIGHTS,
which add up to exactly 100). Each factor earns a FRACTION (0.0 - 1.0) of its
maximum, taken from the simple bands/tables below.

    points(factor) = WEIGHTS[factor] x fraction

0 = very low risk, 100 = very high risk.

Avoiding double-counting: historical incidents are scored by
(similarity x severity). If an incident describes a hazard that a structured
factor has ALREADY charged for (e.g. a memory incident while memory is already
scored high), its contribution is multiplied by DOUBLE_COUNT_DISCOUNT.
"""
from dataclasses import dataclass

# ---- Configurable weights (maximum points per factor, must sum to 100) -----
WEIGHTS = {
    "memory": 20,
    "cpu": 15,
    "traffic": 10,
    "change_type": 10,
    "unit_tests": 10,
    "security_scan": 10,
    "history": 25,
}

# (upper bound inclusive, fraction of max points). Above the last bound -> 1.0
MEMORY_BANDS = [(256, 0.0), (512, 0.2), (1024, 0.5), (2048, 0.8)]   # MB
CPU_BANDS = [(40, 0.0), (60, 0.25), (75, 0.5), (90, 0.8)]           # percent

TRAFFIC_FRACTION = {"Low": 0.0, "Medium": 0.5, "High": 1.0}
CHANGE_FRACTION = {
    "Bug Fix": 0.2,
    "Configuration Change": 0.7,
    "Dependency Update": 0.8,
    "Feature Addition": 1.0,
}
SEVERITY_WEIGHT = {"Low": 0.25, "Medium": 0.5, "High": 0.75, "Critical": 1.0}

# TF-IDF similarities are numerically small even for good matches, so the
# combined incident evidence is multiplied by this factor (then capped at 1.0).
HISTORY_SCALE = 2.0
DOUBLE_COUNT_DISCOUNT = 0.5   # applied if the hazard is already scored elsewhere
ALREADY_SCORED_FRACTION = 0.5  # a factor at/above this "already covers" the hazard
# ----------------------------------------------------------------------------

TRAFFIC_LEVELS = list(TRAFFIC_FRACTION)
CHANGE_CATEGORIES = list(CHANGE_FRACTION)


@dataclass
class DeploymentInput:
    app_name: str
    version: str
    description: str
    memory_mb: float
    cpu_pct: float
    traffic: str          # Low / Medium / High
    category: str         # Bug Fix / Feature Addition / ...
    unit_tests: str       # Passed / Failed
    security_scan: str    # Passed / Failed


@dataclass
class FactorScore:
    key: str
    label: str
    points: float
    max_points: float
    detail: str

    @property
    def fraction(self) -> float:
        return self.points / self.max_points if self.max_points else 0.0


@dataclass
class RiskResult:
    score: int                 # final 0-100 integer score
    raw_score: float
    factors: list              # list[FactorScore]
    history_items: list        # per-incident contribution details

    def factor(self, key: str) -> FactorScore:
        return next(f for f in self.factors if f.key == key)


def _band_fraction(value: float, bands: list) -> float:
    for upper, fraction in bands:
        if value <= upper:
            return fraction
    return 1.0


def _validate(inp: DeploymentInput) -> None:
    if inp.memory_mb < 0:
        raise ValueError("memory_mb must be >= 0")
    if not 0 <= inp.cpu_pct <= 100:
        raise ValueError("cpu_pct must be between 0 and 100")
    if inp.traffic not in TRAFFIC_FRACTION:
        raise ValueError(f"traffic must be one of {TRAFFIC_LEVELS}")
    if inp.category not in CHANGE_FRACTION:
        raise ValueError(f"category must be one of {CHANGE_CATEGORIES}")
    for name, value in (("unit_tests", inp.unit_tests), ("security_scan", inp.security_scan)):
        if value not in ("Passed", "Failed"):
            raise ValueError(f"{name} must be 'Passed' or 'Failed'")


def _already_scored(category: str, inp: DeploymentInput, fractions: dict) -> bool:
    """Has a structured factor already charged for the hazard this incident describes?"""
    if category == "memory":
        return fractions["memory"] >= ALREADY_SCORED_FRACTION
    if category == "cpu":
        return fractions["cpu"] >= ALREADY_SCORED_FRACTION
    if category == "traffic":
        return fractions["traffic"] >= ALREADY_SCORED_FRACTION
    if category == "dependency":
        return inp.category == "Dependency Update"
    if category == "configuration":
        return inp.category == "Configuration Change"
    if category == "security":
        return inp.security_scan == "Failed"
    return False


def analyze_risk(inp: DeploymentInput, retrieved: list, weights: dict = None) -> RiskResult:
    """Calculate the risk score. `retrieved` = incidents from IncidentRetriever.search()."""
    _validate(inp)
    w = weights or WEIGHTS
    factors = []

    def add(key, label, fraction, detail):
        factors.append(FactorScore(key, label, w[key] * fraction, w[key], detail))

    mem_f = _band_fraction(inp.memory_mb, MEMORY_BANDS)
    add("memory", "Memory usage", mem_f, f"{inp.memory_mb:.0f} MB -> {mem_f:.0%} of max")
    cpu_f = _band_fraction(inp.cpu_pct, CPU_BANDS)
    add("cpu", "CPU usage", cpu_f, f"{inp.cpu_pct:.0f}% -> {cpu_f:.0%} of max")
    traf_f = TRAFFIC_FRACTION[inp.traffic]
    add("traffic", "Traffic level", traf_f, f"{inp.traffic} traffic -> {traf_f:.0%} of max")
    chg_f = CHANGE_FRACTION[inp.category]
    add("change_type", "Change type", chg_f, f"{inp.category} -> {chg_f:.0%} of max")
    ut_f = 1.0 if inp.unit_tests == "Failed" else 0.0
    add("unit_tests", "Unit tests", ut_f, f"Unit tests {inp.unit_tests}")
    sec_f = 1.0 if inp.security_scan == "Failed" else 0.0
    add("security_scan", "Security scan", sec_f, f"Security scan {inp.security_scan}")

    # ---- Historical incident evidence (with double-count protection) ----
    fractions = {"memory": mem_f, "cpu": cpu_f, "traffic": traf_f}
    items, strength = [], 0.0
    for inc in retrieved:
        sev = SEVERITY_WEIGHT.get(inc.get("severity", "Medium"), 0.5)
        dup = _already_scored(inc.get("risk_category", ""), inp, fractions)
        weight = inc["similarity"] * sev * (DOUBLE_COUNT_DISCOUNT if dup else 1.0)
        strength += weight
        items.append({
            "id": inc["id"], "title": inc["title"], "similarity": inc["similarity"],
            "severity": inc.get("severity", "Medium"), "discounted": dup,
            "weight": weight, "points": 0.0,
        })
    hist_f = min(1.0, strength * HISTORY_SCALE)
    hist_points = w["history"] * hist_f
    for it in items:
        it["points"] = hist_points * it["weight"] / strength if strength > 0 else 0.0
    n = len(items)
    detail = (f"{n} relevant incident(s) found" if n else
              "No relevant incident found (adds 0 points - NOT evidence of safety)")
    factors.append(FactorScore("history", "Historical incidents", hist_points, w["history"], detail))

    raw = sum(f.points for f in factors)
    return RiskResult(score=int(round(min(100.0, raw))), raw_score=raw,
                      factors=factors, history_items=items)
