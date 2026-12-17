"""GPU budget, repaint triage and joint windows (WP-25B package 1; docs/VID_WP25B_ARRANGEMENT_STRATEGY.md 4.11).

B027 (wp24prec060, 18/18 calls, 0 accepted hits): all 14 repaint calls went to hits preflight had already reported in a
BLOCKING DENSITY_CONFLICT, whose targets sat off the 16th grid (repaint has no timing control: 0/14 outputs had an event
within 40 ms of the target, chance 0.22); 9 calls regenerated ONE identical window for 3 hits with only the seed changed;
repaint ran cue by cue, so cue-001 used 12 calls and starved cue-002. Policy here:

  1. Reservation: generation calls can be reserved; repaint never consumes an outstanding reservation.
  2. CPU first: every cue runs NATIVE / WARP / BAR_EDIT / ACCENT before any GPU step (Arranger.run_cpu); REPAINT
     requests are only collected.
  3. Triage before spending (Arranger.regen_jobs): a hit in a blocking DENSITY_CONFLICT is not called
     (CLUSTER_TREATMENT_REQUIRED: needs an owner decision such as ALT_CLUSTER_FILL / ALT_TEMPO / ALT_SPLIT_CUE), a hit
     off the measured 16th grid by more than its tolerance is not called (TRIAGED_LOW_SUCCESS). Typed, with numbers.
  4. Joint windows: hits whose repaint window is identical are served by ONE call (at most REPAINT_MAX_ATTEMPTS = 2
     seeds per window); every target is then verified individually.
  5. Fairness: calls are allocated round-robin over cues (by job priority within a cue), seed round by seed round.
  6. Stop rules: a window stops at its first accepted candidate or after its seeds; all repaint stops after
     REGEN_STOP_AFTER_REJECTIONS consecutive rejected calls (REGEN_YIELD_LOW for the rest).
  7. Predicted cost (calls, wall from the measured mean wall of this job's calls) is reported before any call.

Nothing here judges audio; acceptance stays the arranger's measured rule (WP-13 + WP-24 mix criterion + paired-null
continuity guards, arrange/evaluate.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .. import scoring_config as sc

R_TRIAGED = "TRIAGED_LOW_SUCCESS"
R_CLUSTER = "CLUSTER_TREATMENT_REQUIRED"
R_YIELD_LOW = "REGEN_YIELD_LOW"
REASONS = (R_TRIAGED, R_CLUSTER, R_YIELD_LOW)


def _gpu_budget_code() -> str:
    from ...l23.errors import ErrorCode
    return ErrorCode.GPU_BUDGET_EXCEEDED.value


@dataclass
class Budget:
    """Per-job GPU budget (design section 9). An exhausted budget is a typed outcome, never a silent skip.
    `reserved`: calls set aside for generation (cue takes + drift regeneration); `can_call(purpose="repaint")` never
    uses them."""
    max_calls: int
    max_wall_s: float
    calls: int = 0
    wall_s: float = 0.0
    refused: int = 0
    reserved: int = 0
    repaint_calls: int = 0

    def reserve(self, n: int) -> None:
        self.reserved = max(0, int(self.reserved) + int(n))

    def release(self, n: Optional[int] = None) -> None:
        self.reserved = 0 if n is None else max(0, self.reserved - int(n))

    def can_call(self, purpose: str = "generation") -> bool:
        cap = self.max_calls - (self.reserved if purpose == "repaint" else 0)
        ok = self.calls + 1 <= cap and self.wall_s < self.max_wall_s
        if not ok:
            self.refused += 1
        return ok

    def charge(self, wall_s: float, purpose: str = "generation") -> None:
        self.calls += 1
        self.wall_s += float(wall_s)
        if purpose == "repaint":
            self.repaint_calls += 1
        elif self.reserved:
            self.reserved -= 1

    @property
    def exceeded(self) -> bool:
        return self.refused > 0

    @property
    def mean_wall_s(self) -> Optional[float]:
        return None if self.calls == 0 else self.wall_s / self.calls

    def to_dict(self) -> dict:
        return {"calls": self.calls, "wall_s": round(self.wall_s, 3),
                "budget": {"max_calls": self.max_calls, "max_wall_s": self.max_wall_s},
                "refused_calls": self.refused, "exceeded": self.exceeded,
                "code": _gpu_budget_code() if self.exceeded else None,
                "repaint_calls": self.repaint_calls, "reserved_outstanding": self.reserved}


@dataclass
class RegenJob:
    """One repaint window of one cue, serving every target whose window it is (charged once per seed)."""
    cue_id: str
    window: tuple                   # (a, b) samples of the cue's base audio
    targets: tuple                  # hit ids, priority order
    priority: tuple                 # (best class rank, -max weight, first target sample): smaller first
    seeds_max: int = sc.REPAINT_MAX_ATTEMPTS
    seeds_used: int = 0
    done: bool = False
    result: Optional[str] = None    # honoured | rejected | budget | fatal | yield_low | nothing_left
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"cue_id": self.cue_id, "window_samples": [int(self.window[0]), int(self.window[1])],
                "targets": list(self.targets), "seeds_max": self.seeds_max, "seeds_used": self.seeds_used,
                "result": self.result, **({"detail": self.detail} if self.detail else {})}


def interleave(jobs_by_cue: dict) -> list:
    """Round-robin over cues (cue order as given), each cue's jobs in priority order."""
    queues = [sorted(js, key=lambda j: j.priority) for js in jobs_by_cue.values()]
    out, k = [], 0
    while any(k < len(q) for q in queues):
        out += [q[k] for q in queues if k < len(q)]
        k += 1
    return out


def predict(jobs_by_cue: dict, budget: Budget, triaged: list) -> dict:
    """Expected cost BEFORE any call: every eligible window at its full seed allowance (upper bound)."""
    jobs = [j for js in jobs_by_cue.values() for j in js]
    calls = sum(j.seeds_max for j in jobs)
    mw = budget.mean_wall_s
    return {"predicted_gpu_calls_max": calls, "predicted_wall_s_max": None if mw is None else round(calls * mw, 1),
            "mean_wall_s_basis": None if mw is None else round(mw, 3), "eligible_windows": len(jobs),
            "eligible_targets": sum(len(j.targets) for j in jobs), "triaged_hits": len(triaged),
            "repaint_calls_available": max(0, budget.max_calls - budget.reserved - budget.calls)}


def run_regen_phase(arrangers: dict, budget: Budget) -> dict:
    """GPU phase over all cues: collect + triage each Arranger's pending REPAINT requests, then spend calls fairly
    (round-robin over cues, seed round by seed round), stop early. `arrangers`: {cue_id: Arranger} in cue order.
    Returns the report block (prediction, jobs, triaged hits, calls made, stop reason)."""
    jobs_by_cue, triaged = {}, []
    for cid, arr in arrangers.items():
        js, tr = arr.regen_jobs()
        if js:
            jobs_by_cue[cid] = js
        triaged += tr
    plan = predict(jobs_by_cue, budget, triaged)
    order = interleave(jobs_by_cue)
    calls0 = budget.calls
    consecutive = 0
    stop = None
    max_seeds = max([j.seeds_max for j in order] or [0])
    for k in range(max_seeds):
        for job in order:
            if job.done or k >= job.seeds_max:
                continue
            if stop is not None:
                break
            arr = arrangers[job.cue_id]
            res = arr.execute_regen(job, k)
            if res == "nothing_left":
                job.done, job.result = True, res
                continue
            if res in ("budget", "fatal"):
                stop = res
                job.done, job.result = True, res
                break
            job.seeds_used += 1
            if res == "honoured":
                job.done, job.result = True, res
                consecutive = 0
            else:
                job.result = res
                consecutive += 1
                if job.seeds_used >= job.seeds_max:
                    job.done = True
                if consecutive >= sc.REGEN_STOP_AFTER_REJECTIONS:
                    stop = "yield_low"
                    break
        if stop is not None:
            break
    if stop is not None:
        for job in order:
            if not job.done:
                job.done, job.result = True, "not_called_" + stop
                arrangers[job.cue_id].abandon_regen(job, stop)
    return {"policy": "WP-25B package 1: CPU first, triage, joint windows, round-robin over cues, early stop",
            "prediction": plan, "jobs": [j.to_dict() for j in order], "triaged": triaged,
            "calls_made": budget.calls - calls0, "stop": stop,
            "stop_rule": {"seeds_per_window": sc.REPAINT_MAX_ATTEMPTS,
                          "consecutive_rejections": sc.REGEN_STOP_AFTER_REJECTIONS}}
