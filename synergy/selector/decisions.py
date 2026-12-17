"""Decision rows of the Pilot C selector from generator episodes (DECISIONS.md D50).

WHEN. PLAN.md §4.6: the decision rule runs every chunk and at primitive boundaries. A row
is step 0, every step on which the generator's active set changes, and ``CHUNK_STEPS``
steps after the last decision while it does not (``decision_steps``).

INPUT (``model.pack_features`` layout). What is known BEFORE the decision: the 39 state
numbers the step observes; the task (one-hot family + the plan's parameters, the numbers
the instruction carries); the set that ran up to this step and the seconds it has run.
The new label is never in the input: at a boundary the input holds the old set.

LABELS. The generator's own columns on that step: active set, weights, done,
post-conditions, and ``failing`` (``failing_rows``). The ``params`` head is not trained:
the parameters are already in the input.

A row after the task is done has an empty active set, which every prediction set covers;
``running`` marks the others, and coverage is fitted and reported on those only.

Pure numpy (a ``dataset_manifest.LogicalDataset`` to iterate over needs pyarrow).
"""

from __future__ import annotations

import numpy as np

from synergy import failures, generator, primitives, schema, start_states

CHUNK_STEPS = 16  # PLAN.md §4.2: an action chunk
FAMILIES = tuple(
    generator.ALL_FAMILIES
)  # all of them, so the input layout is the same in every split
TASK_DIM = len(FAMILIES) + primitives.PARAM_DIM
TOUCH_LOSS_STEPS = 15  # steps after the injection in which the touch must go to count as lost
_IX = {n: i for i, n in enumerate(schema.STATE_NAMES)}


def decision_steps(active) -> np.ndarray:
    """The steps of one episode on which a decision is taken (see the module text)."""
    a = np.asarray(active)
    out, last = [], None
    for t in range(len(a)):
        if last is None or t - last >= CHUNK_STEPS or (a[t] != a[t - 1]).any():
            out.append(t)
            last = t
    return np.asarray(out, dtype=int)


def running_before(active, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Per step: the set that ran on the step before (zeros at step 0) and for how many
    seconds each of its primitives has been active without a break."""
    a = np.asarray(active, dtype=np.float32)
    prev = np.zeros_like(a)
    prev[1:] = a[:-1]
    secs = np.zeros_like(a)
    for t in range(1, len(a)):
        secs[t] = np.where(prev[t] > 0, secs[t - 1] + dt, 0.0)
    return prev, secs


def touch_rows(meta: dict, data: dict) -> np.ndarray:
    """Per step: does the touch the episode's scheduled failure breaks exist in the observed
    state? Re-read from the logged state, independent of the injector."""
    s = data["observation.state"]
    if failures.ANCHOR[meta["failure_type"]] == failures.CONTACT:
        return s[:, _IX["contact_force.z"]] >= failures.CONTACT_MIN_N
    width = 2 * start_states.DEXCUBE_HALF * float(meta["dr"]["object_scale"])
    opening = s[:, _IX["gripper_width"]]
    gap = (
        s[:, _IX["obj_pos.x"] : _IX["obj_pos.x"] + 3] - s[:, _IX["ee_pos.x"] : _IX["ee_pos.x"] + 3]
    )
    closed = np.concatenate([[False], data["action"][:-1, 6] > 0.5])  # the last command sent
    return (
        closed
        & (opening >= primitives.MIN_GRASP_WIDTH)
        & (opening <= width + primitives.GRASP_WIDTH_SLACK)
        & (np.linalg.norm(gap, axis=1) <= primitives.HELD_TOL)
    )


def failing_rows(meta: dict, data: dict) -> np.ndarray:
    """Per step: the attempt is failing = the touch broken by the injected failure is gone
    and not back yet (the object is out of the hand / the hand is off the surface). A
    failure that does not break the touch within ``TOUCH_LOSS_STEPS`` (an object that
    slips but stays in the hand) gives no failing row."""
    out = np.zeros(len(data["action"]), dtype=bool)
    k = int(meta["failure_step"])
    if k < 0:
        return out
    touch = touch_rows(meta, data)
    lost = np.flatnonzero(~touch[k : k + TOUCH_LOSS_STEPS + 1])
    if not len(lost):
        return out
    a = k + int(lost[0])
    back = np.flatnonzero(touch[a:])
    out[a : a + int(back[0]) if len(back) else len(out)] = True
    return out & (np.asarray(data["active_primitives"]).sum(1) > 0)


def task_vector(meta: dict) -> np.ndarray:
    """(TASK_DIM,) the family one-hot and the plan's parameters."""
    out = np.zeros(TASK_DIM, dtype=np.float32)
    out[FAMILIES.index(meta["task_family"])] = 1.0
    for stage in meta["plan"]["stages"]:
        out[len(FAMILIES) :] += primitives.pack_params(stage["params"])
    return out


def episode_rows(meta: dict, data: dict, dt: float) -> dict[str, np.ndarray]:
    """The decision rows of one episode (arrays of equal length)."""
    active = np.asarray(data["active_primitives"], dtype=np.float32)
    steps = decision_steps(active)
    prev, secs = running_before(active, dt)
    n = len(steps)
    changed = np.array([t > 0 and bool((active[t] != active[t - 1]).any()) for t in steps])
    return {
        "state": data["observation.state"][steps].astype(np.float32),
        "task": np.tile(task_vector(meta), (n, 1)),
        "was_active": prev[steps],
        "time_in": secs[steps],
        "active": active[steps],
        "weights": np.asarray(data["weights"], np.float32)[steps],
        "postcond": np.asarray(data["postcond"], np.float32)[steps],
        "done": np.asarray(data["task_done"]).reshape(-1)[steps].astype(np.float32),
        "failing": failing_rows(meta, data)[steps].astype(np.float32),
        "running": active[steps].sum(1) > 0,
        "boundary": changed,
        "step": steps,
        "episode": np.full(n, int(meta["seed"]), dtype=np.int64),
        "split": np.full(n, meta["split"]),
    }


def episode_facts(meta: dict, data: dict) -> dict:
    """What the episode-level evaluation needs, one dict per episode."""
    k = int(meta["failure_step"])
    out = {
        "seed": int(meta["seed"]),
        "family": meta["task_family"],
        "object_instance": meta["dr"]["object_instance"],
        "failure_type": meta["failure_type"],
        "failure_step": k,
        "task_done": bool(meta["task_done"]),
        "steps": int(meta["steps"]),
        "recoveries_started": int(meta["recoveries_started"]),
        "recoveries_completed": int(meta["recoveries_completed"]),
        "touch_before": None,
        "lost_after": None,
    }
    if k >= 0:
        touch = touch_rows(meta, data)
        # the last state before the event acts: an object offset already changed row k, a forced
        # hand motion starts there, so its row k is the state the injector fired on
        row = k if meta["failure"]["event"]["kind"] == "action_override" else k - 1
        out["touch_before"] = bool(row >= 0 and touch[row])
        out["lost_after"] = bool((~touch[k : k + TOUCH_LOSS_STEPS + 1]).any())
    elif meta["failure_type"] == "none":
        out["touch_s"] = nominal_touch_seconds(meta, data)
    return out


def nominal_touch_seconds(meta: dict, data: dict, dt: float = 0.02) -> dict[str, float]:
    """Nominal episode: seconds each primitive a failure can interrupt goes on after its
    first touch. A failure with a longer offset would miss."""
    out = {}
    for ft, prim in failures.PRIMITIVE_OF.items():
        rows = np.flatnonzero(data["active_primitives"][:, primitives.VOCAB.index(prim)] > 0.5)
        if not len(rows):
            continue
        touch = touch_rows({**meta, "failure_type": ft}, data)[rows]
        if touch.any():
            out[ft] = float(rows[-1] - rows[int(np.argmax(touch))]) * dt
    return out


def build(episodes, dt: float = 0.02) -> tuple[dict[str, np.ndarray], list[dict]]:
    """-> (columns of every decision row, one fact dict per episode) from an iterable of
    ``(meta, data)``, e.g. a ``dataset_manifest.LogicalDataset``."""
    rows, facts = [], []
    for meta, data in episodes:
        rows.append(episode_rows(meta, data, dt))
        facts.append(episode_facts(meta, data))
    if not rows:
        raise ValueError("no episode")
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}, facts
