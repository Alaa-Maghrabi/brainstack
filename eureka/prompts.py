"""Eureka prompts: initial reward request and reward reflection (PLAN.md 4.4).

What goes out (rule 7): the task description below and the environment code
(the primitive's state module, eureka/<primitive>_state.py, up to its end marker). Nothing
else from the repo, no split names, no paper text, and never a hand-written reference
reward (DECISIONS.md D19). The reflection adds the previous best reward code (LLM output)
and its training statistics (numbers only), plus a table of EVERY candidate of that
round (reward sha256 prefix, ok / diverged / code error, success, stage diagnostics). ``llm.check_outbound`` re-checks every
prompt before it is sent or looked up.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
END_MARKER = "# --- end of environment code ---"

# One entry per primitive the harness can run. ``family`` names the env + val scorer pair
# (eureka/isaac_reward_train.py): "lift" = the stock Isaac Lab lift scored by
# isaaclab/lift_eval.py, "held" = the Synergy held-object envs (isaaclab/primitive_envs.py,
# task-space action) scored by isaaclab/primitive_eval.py. ``val_error`` is the val summary's
# tie-break metric (lower is better, harness.rank_key) and ``val_error_label`` its name in
# winner.json. Transport and tilt are separate primitives with separate runs, cache keys and
# GPU-hour ledgers; they are never trained together (transport+tilt is a held-out pair).
PRIMITIVES = {
    "lift": {
        "task": "Isaac-Lift-Cube-Franka-v0",
        "state_module": "lift_state.py",
        "family": "lift",
        "val_error": "height_err_median",
        "val_error_label": "median height error",
        "description": (
            "Lift: the Franka arm must grasp the cube on the table and raise it to the commanded "
            "goal position (goal_pos), then keep holding it there until the 5 s episode ends. "
            "The episode counts as solved when, at its last step, the cube's height is within "
            "1 cm of the goal height, the cube is still held (within 5 cm of the gripper tool "
            "centre point) and the cube never fell off the table."
        ),
    },
    "transport": {
        "task": "Isaac-Synergy-Transport-Franka-v0",
        "state_module": "transport_state.py",
        "family": "held",
        "val_error": "error_median",
        "val_error_label": "median distance to the target",
        "error_text": "|box centre - target|",
        "error_unit": "m",
        "description": (
            "Transport: the Franka arm starts every episode already holding a small box in its "
            "closed gripper, in the air above the table. It must carry the box to the commanded "
            "target position (target_pos) without letting go, and keep it there until the 5 s "
            "episode ends. The episode counts as solved when, at its last step, the box centre is "
            "within 3 cm of the target and the box is still held: the gripper is commanded closed, "
            "the finger opening is between 5 mm and the box width plus 5 mm, and the box centre is "
            "within 5 cm of the gripper tool centre point. An episode in which the box was let go "
            "(more than 10 cm from the tool centre point at any step) is not solved."
        ),
    },
    "tilt": {
        "task": "Isaac-Synergy-Tilt-Franka-v0",
        "state_module": "tilt_state.py",
        "family": "held",
        "val_error": "error_median",
        "val_error_label": "median tilt angle error",
        "error_text": "|tilt angle - commanded angle|",
        "error_unit": "rad",
        "description": (
            "Tilt: the Franka arm starts every episode already holding a small box in its closed "
            "gripper, in the air above the table. It must tilt the box by the commanded angle "
            "(tilt_angle_goal, between 30 and 60 degrees) about the commanded horizontal axis "
            "(tilt_axis) without letting go, and keep it tilted until the 5 s episode ends. The "
            "episode counts as solved when, at its last step, the box's rotation about that axis "
            "since the start of the episode (tilt_angle) is within 10 degrees of the commanded "
            "angle and the box is still held: the gripper is commanded closed, the finger opening "
            "is between 5 mm and the box width plus 5 mm, and the box centre is within 5 cm of the "
            "gripper tool centre point. An episode in which the box was let go (more than 10 cm "
            "from the tool centre point at any step) is not solved."
        ),
    },
    # Push and press (t_b10c0e5c, DECISIONS D41): family "contact" = the Synergy unheld-object
    # envs, scored by the same isaaclab/primitive_eval.py. Separate primitives, runs, cache keys
    # and ledgers; never co-active (press+push is the held-out wipe pair).
    "push": {
        "task": "Isaac-Synergy-Push-Franka-v0",
        "state_module": "push_state.py",
        "family": "contact",
        "val_error": "error_median",
        "val_error_label": "median push distance error",
        "error_text": "|distance moved along push_dir - push_distance|",
        "error_unit": "m",
        "early_text": "box fell off the table",
        "description": (
            "Push: the Franka arm starts every episode with its gripper closed on nothing, above "
            "the table, and a small box resting on the table in front of it. It must push the box "
            "along the table, without picking it up, by the commanded distance (push_distance, "
            "5 to 12 cm) in the commanded horizontal direction (push_dir), and leave it there "
            "until the 5 s episode ends. The episode counts as solved when, at its last step, the "
            "box centre has moved along push_dir by the commanded distance within 20 % of it, has "
            "moved less than 2 cm sideways (across push_dir) and the box is not held: it is held "
            "when the gripper is commanded closed, the finger opening is between 5 mm and the box "
            "width plus 5 mm and the box centre is within 5 cm of the gripper tool centre point. "
            "An episode in which the box fell off the table (its centre more than 5 cm below the "
            "table top) is not solved."
        ),
    },
    "press": {
        "task": "Isaac-Synergy-Press-Franka-v0",
        "state_module": "press_state.py",
        "family": "contact",
        "val_error": "error_median",
        "val_error_label": "median force outside the band",
        "error_text": "newtons outside the force band",
        "error_unit": "N",
        "early_text": "box fell off the plate",
        "description": (
            "Press: the Franka arm starts every episode with its gripper closed on nothing, above "
            "a flat plate lying on the table. It must press its closed fingertips down on the "
            "plate at the commanded point (press_point) with a contact force between force_min "
            "and force_max newtons, and keep the force in that band. The force is the plate's "
            "push on the two fingertips along the plate's upward normal (normal_force). The "
            "episode counts as solved when, at its last step (the 5 s episode end), the force is "
            "inside the band and has stayed inside it without a break for at least 0.5 s "
            "(in_band_time). Where on the plate the fingertips press is not part of that check. "
            "An episode in which the small box lying on the plate fell off it (its centre more "
            "than 5 cm below the plate top) is not solved."
        ),
    },
}

# The scorer families of the Synergy envs (isaaclab/primitive_envs.py + primitive_eval.py):
# what the trainer, the val fitness, the full run's eval and the reference arm have in common.
SYNERGY_FAMILIES = ("held", "contact")


def family(primitive: str) -> str:
    return PRIMITIVES[primitive]["family"]


def synergy(primitive: str) -> bool:
    """A Synergy primitive env (held or contact family), not the stock lift task."""
    return family(primitive) in SYNERGY_FAMILIES

SYSTEM = (
    "You are a reward engineer writing reward functions for reinforcement learning. Your goal "
    "is a reward function that lets a PPO agent learn the task described below as well as "
    "possible. Write it in Python with this exact signature:\n\n"
    "    def compute_reward(s: dict) -> tuple[torch.Tensor, dict]:\n\n"
    "s is the state dict documented in the environment code. Return the total reward, a float "
    "tensor of shape (num_envs,), and a dict mapping each reward component's name to its "
    "tensor of shape (num_envs,). Rules: only `torch` and `math` are available (both already "
    "imported; no other imports); fully vectorised over environments; do not modify the "
    "tensors in s; no file, network or process access; the reward must stay finite. Put the "
    "whole function in a single ```python code block."
)

INITIAL = (
    "Task description:\n{description}\n\n"
    "Environment code (the state your reward receives):\n```python\n{env_code}```\n\n"
    "Write a reward function for this task."
)

TIPS = (
    "Tips for analysing the feedback and improving the reward:\n"
    "(1) If the success rate stays near zero, rewrite the whole reward function.\n"
    "(2) If a component's values are nearly identical throughout training, RL cannot optimise "
    "it: rescale it, change its form or drop it.\n"
    "(3) If one component's magnitude is much larger than the others, rescale it so that the "
    "components that matter for the task are not drowned out.\n"
    "(4) Consider temperature parameters inside exponential transforms and the relative weights "
    "of the components.\n"
    "Analyse each component first, then write a new reward function in a single ```python block."
)

REFLECTION = (
    "We trained a PPO policy with the reward function above for {iterations} iterations "
    "({env_steps} environment steps). Statistics of each reward component over training "
    "(mean over environments, sampled at {points} evenly spaced iterations), and the "
    "policy's results:\n\n{feedback}\n\n{tips}"
)

ERROR_FEEDBACK = (
    "Running the reward function above failed:\n\n{error}\n\n"
    "Fix the problem and write a new reward function in a single ```python block."
)


def env_code(primitive: str) -> str:
    text = (HERE / PRIMITIVES[primitive]["state_module"]).read_text()
    if END_MARKER not in text:
        raise RuntimeError(f"{PRIMITIVES[primitive]['state_module']} lacks its end marker")
    return text.split(END_MARKER)[0].rstrip() + "\n"


def initial_messages(primitive: str) -> list[dict]:
    p = PRIMITIVES[primitive]
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": INITIAL.format(description=p["description"],
                                                   env_code=env_code(primitive))},
    ]


def _fmt(v: float) -> str:
    return f"{v:.3g}"


def format_feedback(stats: dict, val: dict | None, primitive: str = "lift") -> str:
    """Eureka's policy feedback from a candidate result (``stats`` from
    eureka/stats.py, ``val`` = the val-split summary of that primitive's scorer)."""
    lines = []
    for name, c in sorted(stats.get("components", {}).items()):
        series = ", ".join(_fmt(x) for x in c["series"])
        lines.append(f"{name}: [{series}], Max: {_fmt(c['max'])}, Mean: {_fmt(c['mean'])}, "
                     f"Min: {_fmt(c['min'])}")
    for key, label in (("total", "total_reward"), ("train_success", "training_success_rate")):
        c = stats.get(key)
        if c:
            series = ", ".join(_fmt(x) for x in c["series"])
            lines.append(f"{label}: [{series}], Max: {_fmt(c['max'])}, Mean: {_fmt(c['mean'])}, "
                         f"Min: {_fmt(c['min'])}")
    if val and family(primitive) == "held":
        lines.append(held_val_line(val, primitive))
    elif val and family(primitive) == "contact":
        lines.append(contact_val_line(val, primitive))
    elif val:
        lines.append(f"evaluation success rate (held-out episodes, deterministic policy): "
                     f"{_fmt(val['success_rate'])} ({val['successes']}/{val['episodes']}); "
                     f"episodes ended early (cube dropped): {val.get('early_done', 0)}; "
                     f"cube reached the goal height at some step: {val.get('ever_at_height', 0)}; "
                     f"median |cube height - goal height| at the end: "
                     f"{_fmt(val.get('height_err_median', float('nan')))} m")
        lines += stage_lines(val)
    return "\n".join(lines)


def _pct(k, n) -> str:
    return f"{100.0 * k / n:.1f}% ({k}/{n})" if n else "n/a"


def held_val_line(val: dict, primitive: str) -> str:
    """The val result of a held-object primitive (isaaclab/primitive_eval.py's summary)."""
    p = PRIMITIVES[primitive]
    n = val["episodes"]
    err = val.get("error_median")
    return (f"evaluation success rate (held-out episodes, deterministic policy): "
            f"{_fmt(val['success_rate'])} ({val['successes']}/{n}); "
            f"episodes ended early (box let go): {val.get('early_done', 0)}; "
            f"box still held at the last step: {_pct(val.get('held_final') or 0, n)}; "
            f"the success condition was true at some step: {_pct(val.get('ever_success') or 0, n)}; "
            f"median {p['error_text']} at the last step: "
            f"{_fmt(err) if err is not None else 'n/a'} {p['error_unit']}")


def contact_val_line(val: dict, primitive: str) -> str:
    """The val result of a push / press primitive (isaaclab/primitive_eval.py's summary). No
    "still held" figure: nothing is held in these tasks."""
    p = PRIMITIVES[primitive]
    n = val["episodes"]
    err = val.get("error_median")
    return (f"evaluation success rate (held-out episodes, deterministic policy): "
            f"{_fmt(val['success_rate'])} ({val['successes']}/{n}); "
            f"episodes ended early ({p['early_text']}): {val.get('early_done', 0)}; "
            f"the success condition was true at some step: {_pct(val.get('ever_success') or 0, n)}; "
            f"median {p['error_text']} at the last step: "
            f"{_fmt(err) if err is not None else 'n/a'} {p['error_unit']}")


def stage_lines(val: dict) -> list[str]:
    """Which stage of the task the policy reaches, from the state at every evaluation step."""
    if val.get("ever_near") is None:
        return []
    n = val["episodes"]
    return [f"stage reach: the gripper tool centre point came within 2 cm of the cube centre at some step "
            f"in {_pct(val['ever_near'], n)} of episodes",
            f"stage grasp: the cube was held (within 5 cm of the tool centre point while at least 2 cm above "
            f"its start height) at some step in {_pct(val['ever_held'], n)} of episodes"]


def format_round_table(rows: list[dict], primitive: str = "lift") -> str:
    """All candidates of the previous round, one row each (ok, diverged and broken ones)."""
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    if family(primitive) == "held":
        return _held_round_table(rows, counts, primitive)
    if family(primitive) == "contact":
        return _contact_round_table(rows, counts, primitive)
    L = [f"All {len(rows)} reward functions of the previous round (statuses: "
         + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + "). "
         "'diverged' = PPO became numerically unstable and stopped at the given iteration; "
         "'code error' = the reward function failed its checks or raised.",
         "| # | reward sha256 | status | success | reached goal height | median height error (m) "
         "| TCP within 2 cm | held off the table |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        status = r["status"]
        if status == "diverged" and r.get("diverged_at_iteration") is not None:
            status = f"diverged at iteration {r['diverged_at_iteration']}"
        if r.get("episodes"):
            n = r["episodes"]
            cells = [f"{r['successes']}/{n}", _pct(r.get("ever_at_height") or 0, n),
                     _fmt(r["height_err_median"]) if r.get("height_err_median") is not None else "-",
                     _pct(r["ever_near"], n) if r.get("ever_near") is not None else "-",
                     _pct(r["ever_held"], n) if r.get("ever_held") is not None else "-"]
        else:
            cells = ["-"] * 5
        L.append(f"| {r['index']} | {(r.get('reward_sha256') or '-')[:12]} | {status} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def _held_round_table(rows: list[dict], counts: dict, primitive: str) -> str:
    unit = PRIMITIVES[primitive]["error_unit"]
    L = [f"All {len(rows)} reward functions of the previous round (statuses: "
         + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + "). "
         "'diverged' = PPO became numerically unstable and stopped at the given iteration; "
         "'code error' = the reward function failed its checks or raised.",
         f"| # | reward sha256 | status | success | success condition true at some step "
         f"| median final error ({unit}) | held at the last step | ended early (box let go) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        status = r["status"]
        if status == "diverged" and r.get("diverged_at_iteration") is not None:
            status = f"diverged at iteration {r['diverged_at_iteration']}"
        if r.get("episodes"):
            n = r["episodes"]
            cells = [f"{r['successes']}/{n}", _pct(r.get("ever_success") or 0, n),
                     _fmt(r["error_median"]) if r.get("error_median") is not None else "-",
                     _pct(r.get("held_final") or 0, n), _pct(r.get("early_done") or 0, n)]
        else:
            cells = ["-"] * 5
        L.append(f"| {r['index']} | {(r.get('reward_sha256') or '-')[:12]} | {status} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def _contact_round_table(rows: list[dict], counts: dict, primitive: str) -> str:
    p = PRIMITIVES[primitive]
    L = [f"All {len(rows)} reward functions of the previous round (statuses: "
         + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + "). "
         "'diverged' = PPO became numerically unstable and stopped at the given iteration; "
         "'code error' = the reward function failed its checks or raised.",
         f"| # | reward sha256 | status | success | success condition true at some step "
         f"| median final error ({p['error_unit']}) | ended early ({p['early_text']}) |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        status = r["status"]
        if status == "diverged" and r.get("diverged_at_iteration") is not None:
            status = f"diverged at iteration {r['diverged_at_iteration']}"
        if r.get("episodes"):
            n = r["episodes"]
            cells = [f"{r['successes']}/{n}", _pct(r.get("ever_success") or 0, n),
                     _fmt(r["error_median"]) if r.get("error_median") is not None else "-",
                     _pct(r.get("early_done") or 0, n)]
        else:
            cells = ["-"] * 4
        L.append(f"| {r['index']} | {(r.get('reward_sha256') or '-')[:12]} | {status} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def reflection_messages(primitive: str, best_response: str, result: dict,
                        round_table: list[dict] | None = None) -> list[dict]:
    """Eureka's conversation: system, initial request, the best reply, the feedback, and (when
    given) a table of every candidate of that round."""
    msgs = initial_messages(primitive)
    msgs.append({"role": "assistant", "content": best_response})
    table = format_round_table(round_table, primitive) if round_table else ""
    if result.get("ok"):
        feedback = format_feedback(result["stats"], result.get("val"), primitive)
        content = REFLECTION.format(
            iterations=result["iterations"], env_steps=result["env_steps"],
            points=len(next(iter(result["stats"]["components"].values()))["series"])
            if result["stats"].get("components") else 0,
            feedback=feedback + ("\n\n" + table if table else ""), tips=TIPS)
    else:
        content = ERROR_FEEDBACK.format(error=result.get("error", "unknown error")[-2000:])
        if table:
            content = table + "\n\n" + content
    msgs.append({"role": "user", "content": content})
    return msgs
