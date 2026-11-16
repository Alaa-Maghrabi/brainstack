"""Per-term reward statistics during PPO (in-image: works on torch tensors by duck typing).

``RewardRecorder`` wraps a candidate's ``compute_reward``: it checks every call's output
(shape, finiteness), returns the total, and accumulates each component's mean over
environments. Every ``steps_per_iter`` calls (one PPO iteration = num_steps_per_env env
steps) the accumulated means become one point of that component's series. The reward
reflection prompt reads ``summary()`` (Eureka's per-component Max / Mean / Min + series).
"""

from __future__ import annotations


class RewardError(RuntimeError):
    pass


class RewardRecorder:
    def __init__(self, compute_reward, steps_per_iter: int, success_fn=None):
        self.fn = compute_reward
        self.steps_per_iter = int(steps_per_iter)
        self.success_fn = success_fn
        self.frozen = False
        self.calls = 0
        self._acc: dict[str, float] = {}
        self._n = 0
        self.series: dict[str, list[float]] = {}

    def __call__(self, s: dict):
        out = self.fn(s)
        if not (isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict)):
            raise RewardError("compute_reward must return (total, components_dict)")
        total, comps = out
        n = s["object_pos"].shape[0]
        if tuple(total.shape) != (n,):
            raise RewardError(f"total reward has shape {tuple(total.shape)}, expected ({n},)")
        if not bool(total.isfinite().all()):
            raise RewardError("total reward is not finite (NaN or inf)")
        if self.frozen:
            return total.float()
        self.calls += 1
        means = {"__total__": float(total.float().mean())}
        for name, v in comps.items():
            if not hasattr(v, "shape"):
                raise RewardError(f"component {name!r} is not a tensor")
            if tuple(v.shape) not in ((n,), ()):
                raise RewardError(f"component {name!r} has shape {tuple(v.shape)}, expected ({n},)")
            if not bool(v.isfinite().all()):
                raise RewardError(f"component {name!r} is not finite (NaN or inf)")
            means[str(name)] = float(v.float().mean())
        if self.success_fn is not None:
            means["__success__"] = float(self.success_fn(s).float().mean())
        for k, v in means.items():
            self._acc[k] = self._acc.get(k, 0.0) + v
        self._n += 1
        if self._n >= self.steps_per_iter:
            self._flush()
        return total.float()

    def _flush(self):
        if not self._n:
            return
        for k, v in self._acc.items():
            self.series.setdefault(k, []).append(v / self._n)
        self._acc = {}
        self._n = 0

    def freeze(self):
        """Stop recording (evaluation steps after training are not training statistics)."""
        self._flush()
        self.frozen = True

    def summary(self, points: int = 10) -> dict:
        def pack(xs):
            if not xs:
                return None
            if len(xs) > points:
                idx = [round(i * (len(xs) - 1) / (points - 1)) for i in range(points)]
                sampled = [xs[i] for i in idx]
            else:
                sampled = list(xs)
            return {"series": sampled, "max": max(xs), "mean": sum(xs) / len(xs), "min": min(xs),
                    "iterations": len(xs)}

        comps = {k: pack(v) for k, v in self.series.items() if not k.startswith("__")}
        return {"components": comps, "total": pack(self.series.get("__total__", [])),
                "train_success": pack(self.series.get("__success__", [])),
                "reward_calls": self.calls}
