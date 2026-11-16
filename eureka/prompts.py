"""Eureka prompts: initial reward request and reward reflection (PLAN.md 4.4).

What goes out (rule 7): the task description below and the environment code
(eureka/lift_state.py up to its end marker). Nothing else from the repo, no split
names, no paper text. The reflection adds the previous best reward code (LLM output)
and its training statistics (numbers only). ``llm.check_outbound`` re-checks every
prompt before it is sent or looked up.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
END_MARKER = "# --- end of environment code ---"

PRIMITIVES = {
    "lift": {
        "task": "Isaac-Lift-Cube-Franka-v0",
        "state_module": "lift_state.py",
        "description": (
            "Lift: the Franka arm must grasp the cube on the table and raise it to the commanded "
            "goal position (goal_pos), then keep holding it there until the 5 s episode ends. "
            "The episode counts as solved when, at its last step, the cube's height is within "
            "1 cm of the goal height, the cube is still held (within 5 cm of the gripper tool "
            "centre point) and the cube never fell off the table."
        ),
    },
}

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


def format_feedback(stats: dict, val: dict | None) -> str:
    """Eureka's policy feedback from a candidate result (``stats`` from
    eureka/stats.py, ``val`` = the val-split summary)."""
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
    if val:
        lines.append(f"evaluation success rate (held-out episodes, deterministic policy): "
                     f"{_fmt(val['success_rate'])} ({val['successes']}/{val['episodes']}); "
                     f"episodes ended early (cube dropped): {val.get('early_done', 0)}; "
                     f"cube reached the goal height at some step: {val.get('ever_at_height', 0)}; "
                     f"median |cube height - goal height| at the end: "
                     f"{_fmt(val.get('height_err_median', float('nan')))} m")
    return "\n".join(lines)


def reflection_messages(primitive: str, best_response: str, result: dict) -> list[dict]:
    """Eureka's conversation: system, initial request, the best reply, the feedback."""
    msgs = initial_messages(primitive)
    msgs.append({"role": "assistant", "content": best_response})
    if result.get("ok"):
        content = REFLECTION.format(
            iterations=result["iterations"], env_steps=result["env_steps"],
            points=len(next(iter(result["stats"]["components"].values()))["series"])
            if result["stats"].get("components") else 0,
            feedback=format_feedback(result["stats"], result.get("val")), tips=TIPS)
    else:
        content = ERROR_FEEDBACK.format(error=result.get("error", "unknown error")[-2000:])
    msgs.append({"role": "user", "content": content})
    return msgs
