"""synergy/ — the v2 "Synergy" Phase 0 task generator (PLAN.md §4.3, §4.9, §6.5).

Pure modules (numpy + stdlib, importable on the host and in the Isaac Lab image):

    primitives   vocabulary v0, parameter layout, post-condition checkers on sim state
    splits       the six never-mixed splits, seed blocks, DR partitions, held-out pairs
    start_states saved / restorable per-episode start states (paired arms)
    failures     the induced-failure suite (PLAN.md §6.5): types, windows, schedules
    schema       the LeRobot v3 feature set + episode metadata, and the dataset writer
    generator    task families -> plans, the scripted expert, the episode runner
    held_tool    the scripted expert of the held-stamp compound (T7)
    compound_eval  paired evaluation of one training compound (train / val only)
    fake_sim     a kinematic stand-in for the Franka scene (offline tests only)

Torch (the Isaac Lab image; CPU is enough): ``executor/``, the Pilot B executor core
(flow matching, F1 / F2 / F3 fusion, DAgger; PLAN.md §4.5). The package itself imports
without torch.

Isaac-only (Kit python, needs a GPU): ``franka_adapter.py``, ``generate.py`` and
``compound_run.py``.
"""

# v0.2 (DECISIONS.md D30): a lost object in a transport / tilt stage that follows a lift is
# recovered by a lift-labelled stage, and the episode metadata records it. The per-step
# columns are those of v0.1; readers accept both (schema.SCHEMA_VERSIONS).
SCHEMA_VERSION = "synergy-v0.2"
SCHEMA_VERSIONS = ("synergy-v0.1", "synergy-v0.2")
