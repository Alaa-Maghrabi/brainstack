"""synergy/ — the v2 "Synergy" Phase 0 task generator (PLAN.md §4.3, §4.9, §6.5).

Pure modules (numpy + stdlib, importable on the host and in the Isaac Lab image):

    primitives   vocabulary v0, parameter layout, post-condition checkers on sim state
    splits       the six never-mixed splits, seed blocks, DR partitions, held-out pairs
    start_states saved / restorable per-episode start states (paired arms)
    failures     the induced-failure suite (PLAN.md §6.5): types, windows, schedules
    schema       the LeRobot v3 feature set + episode metadata, and the dataset writer
    generator    task families -> plans, the scripted expert, the episode runner
    fake_sim     a kinematic stand-in for the Franka scene (offline tests only)

Torch (the Isaac Lab image; CPU is enough): ``executor/``, the Pilot B executor core
(flow matching, F1 / F2 / F3 fusion, DAgger; PLAN.md §4.5). The package itself imports
without torch.

Isaac-only (Kit python, needs a GPU): ``franka_adapter.py`` and ``generate.py``.
"""

SCHEMA_VERSION = "synergy-v0.1"
