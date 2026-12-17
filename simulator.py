"""
SIMULATED controlled deployment, runtime monitoring and recovery
(synopsis Fig 01 stages 7, 8, 9) and knowledge-base record creation (stage 10).

IMPORTANT: this is a simulator. No real Kubernetes cluster, container, metric
source or rollback is involved. It demonstrates the CONTROL LOGIC of the
workflow (staged rollout -> health policy -> stop -> rollback-or-manual).
Runtime numbers are generated deterministically from the form values plus the
fault chosen for the demo, so results are repeatable.
"""
from scorer import DeploymentInput

# ---- Configurable health policy ---------------------------------------------
ROLLOUT_STEPS = [10, 50, 100]          # % of traffic on the new version
LIMITS = {
    "cpu_pct": 90.0,                   # CPU above this is unhealthy
    "memory_factor": 1.3,              # memory above expected x 1.3 is unhealthy
    "latency_ms": 500.0,               # latency above this is unhealthy
    "error_pct": 2.0,                  # error rate above this is unhealthy
}
BASE_LATENCY_MS = {"Low": 120.0, "Medium": 200.0, "High": 300.0}
BASE_ERROR_PCT = 0.3
# ------------------------------------------------------------------------------

FAULTS = ["Healthy", "Memory leak", "CPU spike", "Error burst"]
# per-step effect of each injected fault (index = rollout step)
MEM_MULT = [1.0, 1.35, 1.8]
CPU_FAULT = [None, 95.0, 99.0]
ERR_FAULT = [None, 6.0, 12.0]
LAT_MULT = [1.0, 2.5, 4.0]

PROMOTED = "DEPLOYMENT SUCCESSFUL: PROMOTED"
ROLLED_BACK = "ROLLOUT STOPPED: ROLLBACK PERFORMED"
MANUAL = "ROLLOUT STOPPED: MANUAL INTERVENTION REQUIRED"

_SUMMARY = {"memory": "memory limit exceeded", "cpu": "CPU limit exceeded",
            "latency": "latency limit exceeded", "error": "error rate limit exceeded"}


def simulate_rollout(inp: DeploymentInput, fault: str = "Healthy") -> list:
    """Staged rollout. Returns one dict per step reached; stops after the first unhealthy step."""
    if fault not in FAULTS:
        raise ValueError(f"fault must be one of {FAULTS}")
    mem_limit = inp.memory_mb * LIMITS["memory_factor"]
    steps = []
    for i, pct in enumerate(ROLLOUT_STEPS):
        mem = inp.memory_mb * (1 + 0.01 * i)
        cpu = inp.cpu_pct
        lat = BASE_LATENCY_MS[inp.traffic]
        err = BASE_ERROR_PCT
        if fault == "Memory leak":
            mem = inp.memory_mb * MEM_MULT[i]
        elif fault == "CPU spike" and CPU_FAULT[i] is not None:
            cpu = max(cpu, CPU_FAULT[i])
        elif fault == "Error burst":
            lat = lat * LAT_MULT[i]
            if ERR_FAULT[i] is not None:
                err = ERR_FAULT[i]

        keys, notes = [], []
        if cpu > LIMITS["cpu_pct"]:
            keys.append("cpu")
            notes.append(f"CPU {cpu:.0f}% exceeds limit {LIMITS['cpu_pct']:.0f}%")
        if mem > mem_limit:
            keys.append("memory")
            notes.append(f"memory {mem:.0f} MB exceeds limit {mem_limit:.0f} MB")
        if lat > LIMITS["latency_ms"]:
            keys.append("latency")
            notes.append(f"latency {lat:.0f} ms exceeds limit {LIMITS['latency_ms']:.0f} ms")
        if err > LIMITS["error_pct"]:
            keys.append("error")
            notes.append(f"error rate {err:.1f}% exceeds limit {LIMITS['error_pct']:.1f}%")

        steps.append({"traffic_pct": pct, "cpu_pct": cpu, "memory_mb": mem,
                      "latency_ms": lat, "error_pct": err,
                      "violation_keys": keys, "violations": notes, "healthy": not keys})
        if keys:
            break
    return steps


def decide_recovery(steps: list, rollback_safe: bool) -> str:
    """All steps healthy -> promote. Otherwise rollback if safe and configured, else manual."""
    if steps[-1]["healthy"]:
        return PROMOTED
    return ROLLED_BACK if rollback_safe else MANUAL


def build_incident_record(inp: DeploymentInput, steps: list, recovery: str, learned_count: int):
    """Knowledge-base record for a failed rollout (None if the rollout succeeded)."""
    bad = steps[-1]
    if bad["healthy"]:
        return None
    keys = bad["violation_keys"]
    summary = " and ".join(_SUMMARY[k] for k in keys)
    category = "memory" if "memory" in keys else "cpu" if "cpu" in keys else "rollback"
    rolled_back = recovery == ROLLED_BACK
    return {
        "id": f"INC-L{learned_count + 1:03d}",
        "title": f"{inp.app_name} {inp.version} rollout stopped at {bad['traffic_pct']}% traffic: {summary}",
        "description": (f"{inp.description} During the staged rollout at {bad['traffic_pct']}% traffic, "
                        f"health monitoring detected: {'; '.join(bad['violations'])}. The rollout was stopped."),
        "root_cause": "Detected by runtime health monitoring (simulated). Detailed root cause analysis pending.",
        "impact": f"Simulated incident: rollout stopped at {bad['traffic_pct']}% of traffic.",
        "resolution": ("Rolled back to the previous version." if rolled_back
                       else "Rollback was not safe; manual recovery by an engineer was required."),
        "tags": [category, "rollout failure", "learned", inp.category.lower()],
        "risk_category": category,
        "severity": "High" if rolled_back else "Critical",
    }
