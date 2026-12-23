#!/usr/bin/env bash
#
# make test — the offline gate: the checks that must pass on any checkout with
# no GPU and no tracking service.
#
#   milestones  scripts/track.py show-milestones lists all 9 roadmap gates (+ both archives)
#   tracking    scripts/test_track_offline.py (host python3, stdlib — TRACKING_URI
#               resolution: explicit > .env > probe nas then 127.0.0.1)
#   repo tools  scripts/test_repo_tools_offline.py (host python3, stdlib — repo_lint on
#               throw-away git repos, deps_lock on a fake image, the brainstack_log formats)
#   worldmodels worldmodels/test_frame_unwrap.py inside brainstack-worldmodels
#   isaac       the make isaac.test suites inside brainstack-isaac (harvest, Z1 USD
#               cache, the closed-loop eval on fakes) + the isaac_eval.sh wrapper test
#   isaaclab    isaaclab/test_isaaclab_offline.py inside brainstack-isaaclab (Isaac Lab
#               pairing, torch sm_120, rsl_rl, task registry) + scripts/test_isaaclab_wrapper.py
#   synergy     synergy/test_synergy_offline.py on the host + in brainstack-isaaclab on the
#               TREE (splits/leakage, post-conditions, start states, failures, LeRobot v3 schema)
#   executor    synergy/executor/test_executor_offline.py on the host (torch-free cases) + in
#               brainstack-isaaclab on the TREE, CPU (flow matching, F1/F2/F3, DAgger on a toy)
#   selector    synergy/selector/test_selector_offline.py on the host (conformal, decision rule,
#               report, rule switch) + in brainstack-isaaclab on the TREE, CPU (the network)
#   eureka      eureka/test_eureka_offline.py on the host (cache, D2, ledger, 8x3 loop on
#               fixtures) + in brainstack-isaaclab on the TREE (fixture rewards on torch)
#   z1          isaaclab/test_z1_offline.py on the host (Z1 + gripper facts, IK contract,
#               wrapper) + in brainstack-isaaclab on the TREE (Isaac Lab configs, gym id)
#   ik          isaaclab/test_ik_offline.py on the host (Franka IK check cases, metrics,
#               confirmation rule, wrapper, tracking) + in brainstack-isaaclab on the TREE
#               (offset Jacobian vs a numerical TCP Jacobian, rotated offset refused)
#   primitive   isaaclab/test_primitive_envs_offline.py on the host (transport / tilt scorer vs
#               synergy.primitives, tolerance pins, DR partition, wrapper) + in
#               brainstack-isaaclab on the TREE (Isaac Lab configs, torch scorer, rollout)
#   executor teacher   isaaclab/test_executor_teacher_offline.py on the host (the executor's
#               shared observation priv-v1, pour mapping, split refusal, restore tolerances) +
#               in brainstack-isaaclab on the TREE (teacher adapter on a fake port, torch, CPU)
#   force       isaaclab/test_force_offline.py on the host (normal_force on mocked sensor
#               tensors, trace analysis, wrapper, tracking) + in brainstack-isaaclab on the
#               TREE (torch, the sensored scene config)
#   pour        isaaclab/test_pour_offline.py on the host (bead-fraction success on hand-built
#               and recorded states, start-state save / restore, PLAN.md 4.9 post-condition
#               columns, wrapper, tracking) + in brainstack-isaaclab on the TREE (torch, the
#               scene config: no bead fraction, no env)
#   wipe        isaaclab/test_wipe_offline.py on the host (force-band success on hand-built
#               and recorded episodes, start-state save / restore, press + push
#               post-conditions, wrapper, tracking) + in brainstack-isaaclab on the TREE
#               (torch, the scene config: no force band, no env)
#   compound    synergy/test_compound_offline.py on the host (T7 family, held starts, compound
#               evaluator) + in brainstack-isaaclab (the runner's dataset half, the executor
#               policy and its trace); synergy/test_pilot_b_offline.py on the host (Pilot B's
#               paired table and choice rule, D61)
#   stamp       isaaclab/test_stamp_offline.py on the host (T7 press + tilt: both
#               post-conditions together, the known-load gate, range rule, wrapper) + in
#               brainstack-isaaclab on the TREE (torch, the scene config)
#   lerobot     scripts/test_lerobot_wrappers.py (host python3, stdlib, shimmed docker)
#   reasoner    reasoner/test_subgoals_offline.py (host python3, stdlib — the parser
#               the Cosmos-Reason2 smoke judges its reply by) and
#               reasoner/test_loop_offline.py (host: the M5 loop's switching rule,
#               episode runner on fakes, summary, wrapper; in brainstack-groot with
#               the NFS model store mounted: the real LiberoEnv on osmesa stepped
#               through the real ZMQ protocol to a stub policy) and
#               reasoner/test_recover_offline.py (M5 criterion 3 — host: failure
#               injector, judge + re-plan flow, summary, wrapper --recover; in
#               brainstack-groot: the injector and the arms on the real LiberoEnv) and
#               reasoner/test_edge_s2_offline.py (E0(b') — host: judge frames, confusion
#               matrix, cap probe, co-residency report)
#   groot       scripts/test_groot_wrappers.py (host, shimmed docker),
#               groot/test_libero_v3_offline.py inside brainstack-groot (the
#               LeRobot-v3 bridge the fine-tune reads the NFS dataset through) and
#               groot/test_policy_client_offline.py inside brainstack-groot on the
#               TREE copy (the 8604 policy-server protocol: client framing, server
#               loop over a stub policy, real-observation loader, and the edge
#               paths over real ZMQ: edge block, OOM under the cap, remote eval shim)
#   edge        make edge.test (host python3, stdlib): groot/test_edge_offline.py —
#               the Jetson cap + OOM path on a fake torch.cuda, recorder maths,
#               tegrastats fixtures, bind refusal — and the EdgeWrapperTest cases of
#               scripts/test_groot_wrappers.py
#   notebooks   notebooks/test_common_offline.py (host python3, stdlib: the test-split
#               guard refuses today, MLflow/GPU-job/archive helpers on fakes), the strip
#               check (no committed notebook has outputs) and every notebooks/*.ipynb
#               through nbclient in FAST mode inside brainstack-notebooks
#
# Each check prints exactly one PASS/FAIL line, or SKIP when its container
# image has not been built yet — a skip is not a failure. The script exits
# non-zero if and only if a check that ran actually failed.
#
# Image names follow the Makefile's ?= defaults and can be overridden the same
# way (make test ISAAC_IMAGE=...).

set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

WORLDMODELS_IMAGE="${WORLDMODELS_IMAGE:-brainstack-worldmodels:latest}"
ISAAC_IMAGE="${ISAAC_IMAGE:-brainstack-isaac:latest}"
GROOT_IMAGE="${GROOT_IMAGE:-brainstack-groot:latest}"
# S0..S8 — the active gates in MILESTONES.md (v2 "Synergy", 2026-11-16, PLAN.md);
# E0..E5 — the interim edge-direction gates, archived in the same file;
# M0..M6 — the v1 gates, archived in the same file with their evidence.
EXPECT_GATES=9
EXPECT_EDGE_GATES=6
EXPECT_V1_GATES=7

fails=0

pass() { printf '\033[32mPASS\033[0m  %s\n' "$*"; }
fail() { printf '\033[31mFAIL\033[0m  %s\n' "$*"; fails=$((fails + 1)); }
skip() { printf '\033[33mSKIP\033[0m  %s\n' "$*"; }

# The suites print "  ok <test>" lines plus a "<name>: N failed, M passed"
# summary; the summary is the one-line detail a PASS verdict carries.
suite_summary() { printf '%s\n' "$1" | grep -oE '[0-9]+ failed, [0-9]+ passed' | tr '\n' ' '; }

# --------------------------------------------------------------------------- #
# 1. milestones — the roadmap table still lists every gate.
#
# show-milestones exits 0 as long as ANY row parses, so a deleted row is only
# caught by counting: all nine active gates, all six archived interim edge gates and all
# seven archived v1 gates.
# --------------------------------------------------------------------------- #
if ms="$(python3 scripts/track.py show-milestones 2>/dev/null)"; then
    gates="$(printf '%s\n' "$ms" | grep -cE '^[[:space:]]*S[0-8][[:space:]]')"
    edge="$(python3 scripts/track.py show-milestones --gates edge 2>/dev/null | grep -cE '^[[:space:]]*E[0-5][[:space:]]')"
    v1="$(python3 scripts/track.py show-milestones --gates v1 2>/dev/null | grep -cE '^[[:space:]]*M[0-6][[:space:]]')"
    if [ "$gates" -eq "$EXPECT_GATES" ] && [ "$edge" -eq "$EXPECT_EDGE_GATES" ] && [ "$v1" -eq "$EXPECT_V1_GATES" ]; then
        pass "milestones: $gates/$EXPECT_GATES gates listed (S0-S8), edge archive $edge/$EXPECT_EDGE_GATES (E0-E5), v1 archive $v1/$EXPECT_V1_GATES (M0-M6)"
    else
        fail "milestones: expected $EXPECT_GATES gates (S0-S8), $EXPECT_EDGE_GATES archived edge (E0-E5) and $EXPECT_V1_GATES archived v1 (M0-M6), got $gates, $edge and $v1"
        printf '%s\n' "$ms" | sed 's/^/    /'
    fi
else
    fail "milestones: scripts/track.py show-milestones failed (missing or unparsable MILESTONES.md?)"
fi

# --------------------------------------------------------------------------- #
# 2. worldmodels — the frame-unwrap suite, in-image where imageio/ffmpeg exist.
# --------------------------------------------------------------------------- #
if ! timeout 60 docker image inspect "$WORLDMODELS_IMAGE" >/dev/null 2>&1; then
    skip "worldmodels: $WORLDMODELS_IMAGE not built yet (make wm.build)"
elif wm_out="$(timeout 300 docker run --rm --platform linux/amd64 \
        "$WORLDMODELS_IMAGE" python /opt/brainstack/test_frame_unwrap.py 2>&1)"; then
    pass "worldmodels: test_frame_unwrap.py ok — $(suite_summary "$wm_out")"
else
    fail "worldmodels: test_frame_unwrap.py failed in $WORLDMODELS_IMAGE"
    printf '%s\n' "$wm_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3. isaac — the offline harvest suites, reusing make isaac.test so the two
#    stay in step. The image check guards the whole suite.
# --------------------------------------------------------------------------- #
if ! timeout 60 docker image inspect "$ISAAC_IMAGE" >/dev/null 2>&1; then
    skip "isaac: $ISAAC_IMAGE not built yet (make isaac.build)"
elif isaac_out="$(timeout 900 make isaac.test ISAAC_IMAGE="$ISAAC_IMAGE" 2>&1)"; then
    pass "isaac: isaac.test ok — $(suite_summary "$isaac_out")"
else
    fail "isaac: isaac.test failed in $ISAAC_IMAGE"
    printf '%s\n' "$isaac_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3b. isaaclab — the Isaac Lab install (brainstack-isaaclab, a sibling image FROM
#     brainstack-isaac): pairing with Sim 6.0.1, torch 2.10.0+cu128 with sm_120,
#     rsl_rl at Isaac Lab's pin, the Franka lift registration, lift_check.evaluate;
#     then scripts/isaaclab.sh's argv/marker logic on the host (shimmed docker).
#     The in-image half SKIPs until make isaaclab.build; the host half never does.
# --------------------------------------------------------------------------- #
ISAACLAB_IMAGE="${ISAACLAB_IMAGE:-brainstack-isaaclab:latest}"
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "isaaclab: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — in-image install test"
elif il_out="$(timeout 300 docker run --rm --platform linux/amd64 \
        "$ISAACLAB_IMAGE" /opt/brainstack-isaaclab/test_isaaclab_offline.py 2>&1)"; then
    pass "isaaclab: test_isaaclab_offline.py ok — $(suite_summary "$il_out")"
else
    fail "isaaclab: test_isaaclab_offline.py failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$il_out" | sed 's/^/    /' | tail -25
fi
# rollout.py (trace + video for `make isaaclab.eval --video` / `isaaclab.z1.reach --video`):
# the trace cases on the host; the mp4 writer where imageio-ffmpeg lives, on the TREE.
if ro_out="$(timeout 120 python3 isaaclab/test_rollout_offline.py 2>&1)"; then
    pass "isaaclab: test_rollout_offline.py (host) ok — $(suite_summary "$ro_out")"
else
    fail "isaaclab: test_rollout_offline.py (host) failed"
    printf '%s\n' "$ro_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "isaaclab: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — rollout video writer"
elif roi_out="$(timeout 300 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_rollout_offline.py --require-video 2>&1)"; then
    pass "isaaclab: test_rollout_offline.py in-image (video) ok — $(suite_summary "$roi_out")"
else
    fail "isaaclab: test_rollout_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$roi_out" | sed 's/^/    /' | tail -25
fi
if ilw_out="$(timeout 120 python3 scripts/test_isaaclab_wrapper.py 2>&1)"; then
    pass "isaaclab: test_isaaclab_wrapper.py ok — $(printf '%s\n' "$ilw_out" | grep -oE 'Ran [0-9]+ tests')"
else
    fail "isaaclab: test_isaaclab_wrapper.py failed"
    printf '%s\n' "$ilw_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3c. synergy — the v2 Phase 0 task generator (synergy/): split assignment and
#     held-out-pair leakage, the PLAN.md 4.3 post-condition checkers, start states,
#     failure hooks, the schema and every family end to end on the kinematic fake
#     (host python3 + numpy, never SKIPs; its pyarrow cases skip there), then the
#     same suite in brainstack-isaaclab on the TREE with --require-pyarrow (LeRobot
#     v3 write + read-back per split, the writer's leak refusals). SKIPs without the image.
#     Plus synergy/test_stats_offline.py (host, numpy): the PLAN.md 8 statistics
#     (Wilson, paired bootstrap, McNemar, Clopper-Pearson coverage, ECE, effect size).
#     Plus synergy/test_status_offline.py (host, stdlib): the MILESTONES/DECISIONS
#     parsers and the notebook-00 environment probes (never raise on missing targets).
#     Plus synergy/test_toy_offline.py (host, numpy): the toy stand-ins behind notebooks
#     07-09 (contract.py real-module loader + no-text check, toy_executor fusion F1/F2/F3,
#     toy_decision conformal sets + decision rule, toy_forward surprise threshold).
#     Plus synergy/test_system_offline.py (host, numpy): the modules behind notebooks
#     10-12 (toy_loop end-to-end loop + correction arms, budget.py PLAN 4.8 parser and
#     memory arithmetic, baselines.py paired GR00T / ACT rows from notebooks/recorded/).
# --------------------------------------------------------------------------- #
if st_out="$(timeout 120 python3 synergy/test_stats_offline.py 2>&1)"; then
    pass "synergy: test_stats_offline.py (host) ok — $(suite_summary "$st_out")"
else
    fail "synergy: test_stats_offline.py (host) failed"
    printf '%s\n' "$st_out" | sed 's/^/    /' | tail -25
fi
if su_out="$(timeout 120 python3 synergy/test_status_offline.py 2>&1)"; then
    pass "synergy: test_status_offline.py (host) ok — $(suite_summary "$su_out")"
else
    fail "synergy: test_status_offline.py (host) failed"
    printf '%s\n' "$su_out" | sed 's/^/    /' | tail -25
fi
if ty_out="$(timeout 300 python3 synergy/test_toy_offline.py 2>&1)"; then
    pass "synergy: test_toy_offline.py (host) ok — $(suite_summary "$ty_out")"
else
    fail "synergy: test_toy_offline.py (host) failed"
    printf '%s\n' "$ty_out" | sed 's/^/    /' | tail -25
fi
if ts_out="$(timeout 300 python3 synergy/test_system_offline.py 2>&1)"; then
    pass "synergy: test_system_offline.py (host) ok — $(suite_summary "$ts_out")"
else
    fail "synergy: test_system_offline.py (host) failed"
    printf '%s\n' "$ts_out" | sed 's/^/    /' | tail -25
fi
if sy_out="$(timeout 300 python3 synergy/test_synergy_offline.py 2>&1)"; then
    pass "synergy: test_synergy_offline.py (host) ok — $(suite_summary "$sy_out")"
else
    fail "synergy: test_synergy_offline.py (host) failed"
    printf '%s\n' "$sy_out" | sed 's/^/    /' | tail -25
fi
if pc_out="$(timeout 300 python3 synergy/test_pilot_c_offline.py 2>&1)"; then
    pass "synergy: test_pilot_c_offline.py (host) ok — $(suite_summary "$pc_out")"
else
    fail "synergy: test_pilot_c_offline.py (host) failed"
    printf '%s\n' "$pc_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "synergy: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — dataset write/read-back"
elif syi_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/synergy/test_synergy_offline.py --require-pyarrow 2>&1)" \
     && printf '%s\n' "$syi_out" | grep -q '^  ok    test_writer_roundtrips_a_lerobot_v3_dataset_per_split$'; then
    pass "synergy: test_synergy_offline.py in-image (pyarrow) ok — $(suite_summary "$syi_out")"
else
    fail "synergy: test_synergy_offline.py in-image failed or the dataset case did not run in $ISAACLAB_IMAGE"
    printf '%s\n' "$syi_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3c2. executor — the Pilot B executor core (synergy/executor/, PLAN.md 4.5, 9.3): the
#     torch-free cases on the host (package import, the contract's NotReady skip, the
#     synergy/w3 tracking argv, import hygiene; never SKIPs), then the whole suite on CPU
#     in brainstack-isaaclab on the TREE (no --gpus): config, flow-matching loss +
#     condition dropout, Euler sampling, F1 / F2 / F3, one network call per Euler step,
#     weight schedules, DAgger on the 2-D toy, the size report. SKIPs without the image.
# --------------------------------------------------------------------------- #
if ex_out="$(timeout 120 python3 synergy/executor/test_executor_offline.py 2>&1)"; then
    pass "executor: test_executor_offline.py (host, torch-free cases) ok — $(suite_summary "$ex_out")"
else
    fail "executor: test_executor_offline.py (host) failed"
    printf '%s\n' "$ex_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "executor: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — torch cases (toy DAgger, fusion)"
elif exi_out="$(timeout 900 docker run --rm --platform linux/amd64 \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/synergy/executor/test_executor_offline.py --require-torch 2>&1)" \
     && printf '%s\n' "$exi_out" | grep -qE '^synergy executor offline: 0 failed, [0-9]+ passed, 0 skipped'; then
    pass "executor: test_executor_offline.py in-image (torch, CPU) ok — $(suite_summary "$exi_out")"
else
    fail "executor: test_executor_offline.py in-image failed or skipped cases in $ISAACLAB_IMAGE"
    printf '%s\n' "$exi_out" | grep -v 'WARNING\|INFO' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3c3. selector — the Pilot C selector core (synergy/selector/, PLAN.md 4.6, 9.4): the
#     numpy cases on the host (split conformal on calib rows only with the prereg 3.2
#     quantile, held-out coverage on synthetic rows, the decision rule with the gripper
#     constraint, the per-split report, the rule-switch baseline; never SKIPs), then the
#     whole suite on CPU in brainstack-isaaclab on the TREE (no --gpus): heads, size
#     report, training on train rows only, coverage of the trained net. SKIPs without
#     the image.
# --------------------------------------------------------------------------- #
if sel_out="$(timeout 300 python3 synergy/selector/test_selector_offline.py 2>&1)"; then
    pass "selector: test_selector_offline.py (host, numpy cases) ok — $(suite_summary "$sel_out")"
else
    fail "selector: test_selector_offline.py (host) failed"
    printf '%s\n' "$sel_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "selector: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — torch cases (heads, training, size report)"
elif seli_out="$(timeout 900 docker run --rm --platform linux/amd64 \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/synergy/selector/test_selector_offline.py --require-torch 2>&1)" \
     && printf '%s\n' "$seli_out" | grep -qE '^synergy selector offline: 0 failed, [0-9]+ passed, 0 skipped'; then
    pass "selector: test_selector_offline.py in-image (torch, CPU) ok — $(suite_summary "$seli_out")"
else
    fail "selector: test_selector_offline.py in-image failed or skipped cases in $ISAACLAB_IMAGE"
    printf '%s\n' "$seli_out" | grep -v 'WARNING\|INFO' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3d. eureka — the Eureka harness (eureka/, PLAN.md 4.4, S0 W2): reward cache, D2 LLM
#     resolution, outbound guard, GPU-hour ledger + hard stop, the 8 x 3 loop on the
#     recorded fixtures with a fake container (host python3, stdlib; never SKIPs), then
#     the fixture rewards compiled and run on torch through the per-term recorder in
#     brainstack-isaaclab on the TREE. The in-image half SKIPs without the image.
# --------------------------------------------------------------------------- #
if eu_out="$(timeout 300 python3 eureka/test_eureka_offline.py 2>&1)"; then
    pass "eureka: test_eureka_offline.py (host) ok — $(suite_summary "$eu_out")"
else
    fail "eureka: test_eureka_offline.py (host) failed"
    printf '%s\n' "$eu_out" | grep -v '^dry run' | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "eureka: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — fixture rewards on torch"
elif eui_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/eureka:/opt/brainstack-tree/eureka:ro" -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/eureka/test_eureka_offline.py --require-torch 2>&1)" \
     && printf '%s\n' "$eui_out" | grep -q '^  ok    test_fixture_rewards_run_through_the_recorder_with_per_term_series$'; then
    pass "eureka: test_eureka_offline.py in-image (torch) ok — $(suite_summary "$eui_out")"
else
    fail "eureka: test_eureka_offline.py in-image failed or the torch cases did not run in $ISAACLAB_IMAGE"
    printf '%s\n' "$eui_out" | grep -v '^dry run' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3e. z1 — the Unitree Z1 + gripper in Isaac Lab (isaaclab/z1_*.py, PLAN.md 4.2, S3
#     groundwork): robot facts read from the vendored Unitree files, gripper [0, 1] map,
#     TCP, reachable target box (URDF IK), scripted controller under Isaac Lab's
#     delta-pose convention, the GPU check's verdict, scripts/z1_reach.sh argv (host,
#     numpy); then the real Isaac Lab configs + gym id on the TREE in brainstack-isaaclab
#     (no Kit). The in-image half SKIPs without the image.
# --------------------------------------------------------------------------- #
if z1_out="$(timeout 300 python3 isaaclab/test_z1_offline.py 2>&1)"; then
    pass "z1: test_z1_offline.py (host) ok — $(suite_summary "$z1_out")"
else
    fail "z1: test_z1_offline.py (host) failed"
    printf '%s\n' "$z1_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "z1: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — Isaac Lab configs"
elif z1i_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_z1_offline.py --require-isaaclab 2>&1)" \
     && printf '%s\n' "$z1i_out" | grep -qE '^z1 offline: 0 failed, [0-9]+ passed'; then
    # --require-isaaclab exits 1 when Isaac Lab is missing; the only in-image skips
    # are the wrapper cases (scripts/ is not mounted; they run in the host half).
    pass "z1: test_z1_offline.py in-image (Isaac Lab configs) ok — $(suite_summary "$z1i_out")"
else
    fail "z1: test_z1_offline.py in-image failed or skipped cases in $ISAACLAB_IMAGE"
    printf '%s\n' "$z1i_out" | grep -v 'DeprecationWarning\|f1(\*args' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3e2. ik — the shared differential-IK term and the Franka IK check (isaaclab/ik_actions.py,
#     ik_lab.py, franka_ik_check.py): the check's cases, metrics and confirmation rule,
#     scripts/franka_ik_check.sh argv and refusals, the tracking argv (host, numpy); then
#     offset_jacobian against a numerical TCP Jacobian with a non-identity body orientation,
#     the refusal of a rotated offset, and the stock Franka IK scene's config, on the TREE in
#     brainstack-isaaclab (no Kit). The in-image half SKIPs without the image.
# --------------------------------------------------------------------------- #
if ik_out="$(timeout 300 python3 isaaclab/test_ik_offline.py 2>&1)"; then
    pass "ik: test_ik_offline.py (host) ok — $(suite_summary "$ik_out")"
else
    fail "ik: test_ik_offline.py (host) failed"
    printf '%s\n' "$ik_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "ik: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — offset Jacobian on torch"
elif iki_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_ik_offline.py --require-isaaclab 2>&1)" \
     && printf '%s\n' "$iki_out" | grep -q '^ik offline: all checks passed$'; then
    pass "ik: test_ik_offline.py in-image (offset Jacobian, stock scene config) ok — $(suite_summary "$iki_out")"
else
    fail "ik: test_ik_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$iki_out" | grep -v 'DeprecationWarning\|f1(\*args' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3f. primitive envs — the Synergy transport / tilt RL envs (isaaclab/primitive_*.py,
#     Pilot A): the vectorised scorer against synergy.primitives.Transport / Tilt on fake
#     states (pass, fail, dropped object), both tolerances pinned at their boundary, the
#     train/val-only seed guard, DR inside the ID partition, the GPU check's verdict,
#     scripts/primitive.sh argv (host, numpy); then the Isaac Lab configs (task-space
#     action, reward=handwritten, log-std PPO) and the scorer + rollout on torch, on the
#     TREE in brainstack-isaaclab (no Kit). The in-image half SKIPs without the image.
# --------------------------------------------------------------------------- #
if pr_out="$(timeout 300 python3 isaaclab/test_primitive_envs_offline.py 2>&1)"; then
    pass "primitive: test_primitive_envs_offline.py (host) ok — $(suite_summary "$pr_out")"
else
    fail "primitive: test_primitive_envs_offline.py (host) failed"
    printf '%s\n' "$pr_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "primitive: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — Isaac Lab configs + torch scorer"
elif pri_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_primitive_envs_offline.py --require-isaaclab 2>&1)" \
     && printf '%s\n' "$pri_out" | grep -qE '^primitive offline: 0 failed, [0-9]+ passed'; then
    # the only in-image skips are the wrapper cases (scripts/ is not mounted; the host half runs them)
    pass "primitive: test_primitive_envs_offline.py in-image (Isaac Lab configs, torch) ok — $(suite_summary "$pri_out")"
else
    fail "primitive: test_primitive_envs_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$pri_out" | grep -v 'DeprecationWarning\|f1(\*args' | sed 's/^/    /' | tail -25
fi
# push / press (DECISIONS D41): the vectorised scorers + the press timer against
# synergy.primitives.Push / Press (host, numpy), then the env configs, command terms, press
# clock and shared observation on fakes in the image (no Kit).
if pp_out="$(timeout 300 python3 isaaclab/test_primitive_push_press_offline.py 2>&1)"; then
    pass "primitive: test_primitive_push_press_offline.py (host) ok — $(suite_summary "$pp_out")"
else
    fail "primitive: test_primitive_push_press_offline.py (host) failed"
    printf '%s\n' "$pp_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "primitive: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — push / press configs + torch"
elif ppi_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_primitive_push_press_offline.py --require-isaaclab 2>&1)" \
     && printf '%s\n' "$ppi_out" | grep -qE '^push/press offline: 0 failed, [0-9]+ passed(, [0-9]+ skipped)?$'; then
    # the in-image skips are the wrapper dry-run and the tracking test (scripts/ is not
    # mounted; the host half above runs both)
    pass "primitive: test_primitive_push_press_offline.py in-image (configs, terms, torch) ok — $(suite_summary "$ppi_out")"
else
    fail "primitive: test_primitive_push_press_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$ppi_out" | grep -v 'DeprecationWarning\|f1(\*args' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3f2. executor teacher — the executor's shared privileged observation
#     (synergy/executor/observation.py, priv-v1) and the teacher adapter of Pilot B
#     (isaaclab/executor_teacher.py): every observation field with a moved and turned root,
#     the pour mapping on a start state, split refusal, the committed restore tolerances,
#     the wrapper argv (host, numpy); then raw action <-> command, the teachers' 48 values,
#     16-step chunks from a restored state on a fake port, the restore-fidelity check and
#     DAgger through the adapter (torch on CPU, on the TREE). The in-image half SKIPs
#     without the image.
# --------------------------------------------------------------------------- #
if xt_out="$(timeout 300 python3 isaaclab/test_executor_teacher_offline.py 2>&1)"; then
    pass "executor teacher: test_executor_teacher_offline.py (host) ok — $(suite_summary "$xt_out")"
else
    fail "executor teacher: test_executor_teacher_offline.py (host) failed"
    printf '%s\n' "$xt_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "executor teacher: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — torch half (adapter, restore check)"
elif xti_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_executor_teacher_offline.py --require-torch 2>&1)" \
     && printf '%s\n' "$xti_out" | grep -qE '^executor teacher offline: 0 failed, [0-9]+ passed'; then
    # the only in-image skip is the wrapper case (scripts/ is not mounted; the host half runs it)
    pass "executor teacher: test_executor_teacher_offline.py in-image (torch, CPU) ok — $(suite_summary "$xti_out")"
else
    fail "executor teacher: test_executor_teacher_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$xti_out" | grep -v 'DeprecationWarning\|WARNING\|INFO' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3g. contact force — the press / wipe force signal (isaaclab/force*.py): normal_force on
#     mocked ContactSensor tensors (filtered pair, force_matrix_w = None, per-env normal,
#     history), the trace analysis and the 5 % static verdict, scripts/force_check.sh argv,
#     scripts/force_track.py (host, numpy); then the same on torch and the scene config
#     (one body per filtered sensor, history = decimation) on the TREE in
#     brainstack-isaaclab (no Kit). The in-image half SKIPs without the image.
# --------------------------------------------------------------------------- #
if fo_out="$(timeout 300 python3 isaaclab/test_force_offline.py 2>&1)"; then
    pass "force: test_force_offline.py (host) ok — $(suite_summary "$fo_out")"
else
    fail "force: test_force_offline.py (host) failed"
    printf '%s\n' "$fo_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "force: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — torch + scene config"
elif foi_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_force_offline.py --require-isaaclab 2>&1)" \
     && printf '%s\n' "$foi_out" | grep -qE '^force offline: 0 failed, [0-9]+ passed'; then
    # the only in-image skips are the wrapper and tracking cases (scripts/ is not mounted)
    pass "force: test_force_offline.py in-image (torch, scene config) ok — $(suite_summary "$foi_out")"
else
    fail "force: test_force_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$foi_out" | grep -v 'DeprecationWarning\|f1(\*args' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3h. pour — the Pilot B pour scene (isaaclab/pour*.py, isaaclab/postcond.py), a held-out
#     pair: the bead-fraction success function on hand-built states (all in, none in, just
#     above / below a FIXTURE fraction; no fraction raises) and on states recorded by the GPU
#     check, start states (seed -> draw, save / load, restore errors at 1e-5, test seeds
#     refused), the transport / tilt post-conditions against synergy.primitives and the
#     PLAN.md 4.9 columns, scripts/pour_check.sh argv, scripts/pour_track.py (host, numpy);
#     then torch and the scene config on the TREE in brainstack-isaaclab (no Kit). The
#     in-image half SKIPs without the image.
# --------------------------------------------------------------------------- #
if po_out="$(timeout 300 python3 isaaclab/test_pour_offline.py 2>&1)"; then
    pass "pour: test_pour_offline.py (host) ok — $(suite_summary "$po_out")"
else
    fail "pour: test_pour_offline.py (host) failed"
    printf '%s\n' "$po_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "pour: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — torch + scene config"
elif poi_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_pour_offline.py --require-isaaclab 2>&1)" \
     && printf '%s\n' "$poi_out" | grep -qE '^pour offline: 0 failed, [0-9]+ passed'; then
    # the only in-image skips are the wrapper and tracking cases (scripts/ is not mounted)
    pass "pour: test_pour_offline.py in-image (torch, scene config) ok — $(suite_summary "$poi_out")"
else
    fail "pour: test_pour_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$poi_out" | grep -v 'DeprecationWarning\|f1(\*args' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3i. wipe — the Pilot B wipe scene (isaaclab/wipe*.py, press + push in
#     isaaclab/postcond.py), a held-out pair: the force-band success function on hand-built
#     episodes (79 % vs 81 % of the path in band, force above / below a FIXTURE band; no
#     band raises) and on episodes recorded by the GPU check, start states (seed -> draw,
#     save / load, restore errors at 1e-5, test seeds refused), the press / push
#     post-conditions against synergy.primitives and the PLAN.md 4.9 columns,
#     scripts/wipe_check.sh argv, scripts/wipe_track.py (host, numpy); then torch and the
#     scene config on the TREE in brainstack-isaaclab (no Kit). The in-image half SKIPs
#     without the image.
# --------------------------------------------------------------------------- #
if wo_out="$(timeout 300 python3 isaaclab/test_wipe_offline.py 2>&1)"; then
    pass "wipe: test_wipe_offline.py (host) ok — $(suite_summary "$wo_out")"
else
    fail "wipe: test_wipe_offline.py (host) failed"
    printf '%s\n' "$wo_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "wipe: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — torch + scene config"
elif woi_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_wipe_offline.py --require-isaaclab 2>&1)" \
     && printf '%s\n' "$woi_out" | grep -qE '^wipe offline: 0 failed, [0-9]+ passed'; then
    # the only in-image skips are the wrapper and tracking cases (scripts/ is not mounted)
    pass "wipe: test_wipe_offline.py in-image (torch, scene config) ok — $(suite_summary "$woi_out")"
else
    fail "wipe: test_wipe_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$woi_out" | grep -v 'DeprecationWarning\|f1(\*args' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3j. stamp — the T7 scene "rock a held stamp" (isaaclab/stamp*.py), press + tilt, a TRAINING
#     compound: success needs both post-conditions together (force-only, tilt-only, dropped and
#     interrupted episodes fail), force-based success stays off without a passing known-load
#     record, the shared press-force interface, geometry, the range rule, calib / test seeds
#     refused, scripts/stamp_check.sh argv (host, numpy); then torch and the scene config on the
#     TREE in brainstack-isaaclab (no Kit). The in-image half SKIPs without the image.
# --------------------------------------------------------------------------- #
if st_out="$(timeout 300 python3 isaaclab/test_stamp_offline.py 2>&1)"; then
    pass "stamp: test_stamp_offline.py (host) ok — $(suite_summary "$st_out")"
else
    fail "stamp: test_stamp_offline.py (host) failed"
    printf '%s\n' "$st_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "stamp: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — torch + scene config"
elif sti_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_stamp_offline.py --require-isaaclab 2>&1)" \
     && printf '%s\n' "$sti_out" | grep -qE '^stamp offline: 0 failed, [0-9]+ passed'; then
    # the only in-image skips are the wrapper cases (scripts/ is not mounted)
    pass "stamp: test_stamp_offline.py in-image (torch, scene config) ok — $(suite_summary "$sti_out")"
else
    fail "stamp: test_stamp_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$sti_out" | grep -v 'DeprecationWarning\|f1(\*args' | sed 's/^/    /' | tail -25
fi

# The single-primitive stamp envs (DECISIONS D49, isaaclab/stamp_prim*.py, stamp_exec*.py): the gate,
# the episodes and surface starts, press and tilt never co-active, wrapper argv (host, numpy); then
# the env configs, the terms on a fake env, data collection and both executor fits (torch, CPU).
if sp_out="$(timeout 300 python3 isaaclab/test_stamp_prim_offline.py 2>&1)"; then
    pass "stamp: test_stamp_prim_offline.py (host) ok — $(suite_summary "$sp_out")"
else
    fail "stamp: test_stamp_prim_offline.py (host) failed"
    printf '%s\n' "$sp_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "stamp: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — single-primitive envs + executors"
elif spi_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_stamp_prim_offline.py --require-isaaclab 2>&1)" \
     && printf '%s\n' "$spi_out" | grep -qE '^stamp prim offline: 0 failed, [0-9]+ passed'; then
    # the only in-image skips are the wrapper cases (scripts/ is not mounted)
    pass "stamp: test_stamp_prim_offline.py in-image (configs, terms, executors) ok — $(suite_summary "$spi_out")"
else
    fail "stamp: test_stamp_prim_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$spi_out" | grep -v 'DeprecationWarning\|f1(\*args' | sed 's/^/    /' | tail -25
fi

# The push teacher's distillation (DECISIONS D57, isaaclab/push_distill*.py, push_script.py): the
# committed schedule, checkpoint rule, gate, split guards and wrapper argv (host, no torch); then the
# batched scripted push against the generator's, the policy adapter, the DAgger rollout and the fit
# (torch, CPU).
if pd_out="$(timeout 300 python3 isaaclab/test_push_distill_offline.py 2>&1)"; then
    pass "primitive: test_push_distill_offline.py (host) ok — $(suite_summary "$pd_out")"
else
    fail "primitive: test_push_distill_offline.py (host) failed"
    printf '%s\n' "$pd_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "primitive: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — scripted push + DAgger with torch"
elif pdi_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/isaaclab/test_push_distill_offline.py --require-isaaclab 2>&1)" \
     && printf '%s\n' "$pdi_out" | grep -qE '^push distill offline: 0 failed, [0-9]+ passed'; then
    # the only in-image skips are the wrapper cases (scripts/ is not mounted)
    pass "primitive: test_push_distill_offline.py in-image (scripted push, DAgger, fit) ok — $(suite_summary "$pdi_out")"
else
    fail "primitive: test_push_distill_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$pdi_out" | grep -v 'DeprecationWarning\|f1(\*args' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 3k. compound — the T7 generator family, held start states and compound evaluator (synergy/
#     compound_eval.py, compound_run.py, held_tool.py): offered for train / val only, press + tilt
#     the only co-active pair, every restored quantity checked, calib / test splits refused,
#     fixture rows -> stats.py, scripts/synergy_compound.sh argv (host, numpy); then the whole
#     runner on the fake scene with pyarrow in brainstack-isaaclab. SKIPs without the image.
# --------------------------------------------------------------------------- #
if co_out="$(timeout 300 python3 synergy/test_compound_offline.py 2>&1)"; then
    pass "compound: test_compound_offline.py (host) ok — $(suite_summary "$co_out")"
else
    fail "compound: test_compound_offline.py (host) failed"
    printf '%s\n' "$co_out" | sed 's/^/    /' | tail -25
fi
# Pilot B's paired table and choice rule (synergy/pilot_b.py, D61): host, numpy, fixture rows
if pb_out="$(timeout 300 python3 synergy/test_pilot_b_offline.py 2>&1)"; then
    pass "compound: test_pilot_b_offline.py (host) ok — $(suite_summary "$pb_out")"
else
    fail "compound: test_pilot_b_offline.py (host) failed"
    printf '%s\n' "$pb_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$ISAACLAB_IMAGE" >/dev/null 2>&1; then
    skip "compound: $ISAACLAB_IMAGE not built yet (make isaaclab.build) — dataset half of the runner"
elif coi_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/synergy:/opt/brainstack-tree/synergy:ro" -v "$repo_root/isaac:/opt/brainstack-tree/isaac:ro" \
        -v "$repo_root/isaaclab:/opt/brainstack-tree/isaaclab:ro" \
        "$ISAACLAB_IMAGE" /opt/brainstack-tree/synergy/test_compound_offline.py --require-pyarrow 2>&1)" \
     && printf '%s\n' "$coi_out" | grep -qE '^compound offline: 0 failed, [0-9]+ passed'; then
    # the only in-image skips are the wrapper cases (scripts/ is not mounted)
    pass "compound: test_compound_offline.py in-image (pyarrow) ok — $(suite_summary "$coi_out")"
else
    fail "compound: test_compound_offline.py in-image failed in $ISAACLAB_IMAGE"
    printf '%s\n' "$coi_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 1b. tracking — how track.py resolves TRACKING_URI (explicit > .env > probe nas
#     then 127.0.0.1), on a fake probe. Pure stdlib, host-only, so it never SKIPs.
# --------------------------------------------------------------------------- #
if tk_out="$(timeout 120 python3 scripts/test_track_offline.py 2>&1)"; then
    pass "tracking: test_track_offline.py ok — $(printf '%s\n' "$tk_out" | grep -oE 'Ran [0-9]+ tests')"
else
    fail "tracking: test_track_offline.py failed"
    printf '%s\n' "$tk_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 1c. repo tools — what `make lint` and `make deps.check` are built on: the secrets /
#     Makefile / ARCHITECTURE.md checks, lock round trip and drift, log formats.
#     Pure stdlib, host-only, so it never SKIPs.
# --------------------------------------------------------------------------- #
if rt_out="$(timeout 120 python3 scripts/test_repo_tools_offline.py 2>&1)"; then
    pass "repo tools: test_repo_tools_offline.py ok — $(printf '%s\n' "$rt_out" | grep -oE 'Ran [0-9]+ tests')"
else
    fail "repo tools: test_repo_tools_offline.py failed"
    printf '%s\n' "$rt_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 4. lerobot — train/eval wrapper logic (run names, finetuned flag, argv) with
#    docker and track.sh shimmed. Host-only, so it never SKIPs.
# --------------------------------------------------------------------------- #
if lr_out="$(timeout 300 python3 scripts/test_lerobot_wrappers.py 2>&1)"; then
    pass "lerobot: test_lerobot_wrappers.py ok — $(printf '%s\n' "$lr_out" | grep -oE 'Ran [0-9]+ tests')"
else
    fail "lerobot: test_lerobot_wrappers.py failed"
    printf '%s\n' "$lr_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 5. reasoner — the subgoal parser/validator (valid JSON, 2..8 entries, no echo
#    of the instruction). Pure stdlib, host-only, so it never SKIPs.
# --------------------------------------------------------------------------- #
if rs_out="$(timeout 120 python3 reasoner/test_subgoals_offline.py 2>&1)"; then
    pass "reasoner: test_subgoals_offline.py ok — $(suite_summary "$rs_out")"
else
    fail "reasoner: test_subgoals_offline.py failed"
    printf '%s\n' "$rs_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 5b. reasoner loop (host) — the M5 loop's switching rule, run_episode on a fake
#     env + client, summarize(), the CLI dry run and scripts/reasoner_loop.sh
#     with docker/track.sh shimmed. Never SKIPs (the in-image cases skip here).
# --------------------------------------------------------------------------- #
if rl_out="$(timeout 300 python3 reasoner/test_loop_offline.py 2>&1)"; then
    pass "reasoner: test_loop_offline.py ok — $(suite_summary "$rl_out")"
else
    fail "reasoner: test_loop_offline.py failed"
    printf '%s\n' "$rl_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 5c. reasoner recovery (host) — M5 criterion 3: the failure injector on a fake
#     simulator, the re-plannable feed, the judge + re-plan flow through
#     run_episode, summarize(), the CLI and scripts/reasoner_loop.sh --recover
#     with docker/track.sh shimmed. Never SKIPs (the in-image cases skip here).
# --------------------------------------------------------------------------- #
if rr_out="$(timeout 300 python3 reasoner/test_recover_offline.py 2>&1)"; then
    pass "reasoner: test_recover_offline.py ok — $(suite_summary "$rr_out")"
else
    fail "reasoner: test_recover_offline.py failed"
    printf '%s\n' "$rr_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 5d. reasoner under the edge budget (host) — E0(b'): judge-call -> video-frame
#     mapping, confusion matrix, latency/token maths, the cap probe on a fake
#     torch, the nvidia-smi log parser and the co-residency report. Never SKIPs.
# --------------------------------------------------------------------------- #
if re_out="$(timeout 120 python3 reasoner/test_edge_s2_offline.py 2>&1)"; then
    pass "reasoner: test_edge_s2_offline.py ok — $(printf '%s\n' "$re_out" | grep -oE 'Ran [0-9]+ tests')"
else
    fail "reasoner: test_edge_s2_offline.py failed"
    printf '%s\n' "$re_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 6. groot (host) — train/eval wrapper logic: run names, metrics, the blocked
#    path for the gated backbone, the fresh-artifact guard. Never SKIPs.
# --------------------------------------------------------------------------- #
if gw_out="$(timeout 300 python3 scripts/test_groot_wrappers.py 2>&1)"; then
    pass "groot: test_groot_wrappers.py ok — $(printf '%s\n' "$gw_out" | grep -oE 'Ran [0-9]+ tests')"
else
    fail "groot: test_groot_wrappers.py failed"
    printf '%s\n' "$gw_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 6b. edge (host) — the edge-measurement harness (make edge.test): the Jetson
#     memory cap and its OOM -> fits_jetson_budget=false path on a fake
#     torch.cuda, the recorder's p50/p99/Hz maths, the tegrastats parser on
#     fixtures, the 0.0.0.0 bind refusal, and --edge-budget / --bind / --host
#     through the groot wrappers; groot/test_failure_modes_offline.py (the
#     failure-mode rules + the real E0 teacher fixture) and the host cases of
#     groot/test_eval_paired_offline.py (records, summary.json, wrapper).
#     stdlib only, so it never SKIPs.
# --------------------------------------------------------------------------- #
if ed_out="$(timeout 300 make edge.test 2>&1)"; then
    pass "edge: edge.test ok — $(printf '%s\n' "$ed_out" | grep -oE 'Ran [0-9]+ tests' | tr '\n' ' ')"
else
    fail "edge: edge.test failed"
    printf '%s\n' "$ed_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 7. groot (in-image) — the LeRobot-v3 bridge on a synthetic dataset: view,
#    index/timestamp slicing, gripper remap, upstream loader API. Needs av +
#    pyarrow + gr00t, so it runs in the image and SKIPs until it is built.
# --------------------------------------------------------------------------- #
if ! timeout 60 docker image inspect "$GROOT_IMAGE" >/dev/null 2>&1; then
    skip "groot: $GROOT_IMAGE not built yet (make groot.build)"
elif gv_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        "$GROOT_IMAGE" python /opt/brainstack/test_libero_v3_offline.py 2>&1)"; then
    pass "groot: test_libero_v3_offline.py ok — $(printf '%s\n' "$gv_out" | grep -oE 'Ran [0-9]+ tests')"
else
    fail "groot: test_libero_v3_offline.py failed in $GROOT_IMAGE"
    printf '%s\n' "$gv_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 8. groot (in-image, TREE copy) — the policy-server protocol: policy_client's
#    framing byte-identical to upstream's MsgSerializer, serve_policy's loop
#    over a stub policy on an ephemeral port, serve_check's assertions, the
#    real-observation loader on a synthetic v3 dataset. Needs pyzmq + msgpack +
#    gr00t + av, so it runs in the image — mounted from the tree so an edit is
#    tested before `make groot.build`. SKIPs until the image is built.
# --------------------------------------------------------------------------- #
if ! timeout 60 docker image inspect "$GROOT_IMAGE" >/dev/null 2>&1; then
    skip "groot: $GROOT_IMAGE not built yet (make groot.build) — policy-server protocol test"
elif gp_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/groot:/opt/brainstack-tree:ro" \
        "$GROOT_IMAGE" python /opt/brainstack-tree/test_policy_client_offline.py 2>&1)"; then
    pass "groot: test_policy_client_offline.py ok — $(printf '%s\n' "$gp_out" | grep -oE 'Ran [0-9]+ tests')"
else
    fail "groot: test_policy_client_offline.py failed in $GROOT_IMAGE"
    printf '%s\n' "$gp_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 8b. groot (in-image, TREE copy) — the Z1 embodiment for GR00T: the modality
#     config (arm 6 + gripper 1, arm relative / gripper absolute, 16 steps,
#     registered under new_embodiment), the view over a harvest-shaped v3
#     dataset, the inline-PNG loader, relative-action statistics, the served
#     observation, finetune_z1's recipe and data check. SKIPs until the image is built.
# --------------------------------------------------------------------------- #
if ! timeout 60 docker image inspect "$GROOT_IMAGE" >/dev/null 2>&1; then
    skip "groot: $GROOT_IMAGE not built yet (make groot.build) — Z1 embodiment test"
elif gz_out="$(timeout 600 docker run --rm --platform linux/amd64 \
        -v "$repo_root/groot:/opt/brainstack-tree:ro" \
        "$GROOT_IMAGE" python /opt/brainstack-tree/test_z1_v3_offline.py 2>&1)"; then
    pass "groot: test_z1_v3_offline.py ok — $(printf '%s\n' "$gz_out" | grep -oE 'Ran [0-9]+ tests')"
else
    fail "groot: test_z1_v3_offline.py failed in $GROOT_IMAGE"
    printf '%s\n' "$gz_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 9. reasoner loop (in-image, TREE copy) — the real LiberoEnv (libero_spatial
#    task 0, CPU osmesa) stepped by run_episode through the real ZMQ protocol to
#    the stub policy of groot/test_policy_client_offline.py: the instruction
#    switches at the budget, both modes start from the same seeded frame; and
#    task 4's saved start state restores the planned frame for both modes. Needs
#    gr00t + LIBERO + the NFS model store (LIBERO assets), so it SKIPs without
#    the groot image or the NFS mount.
# --------------------------------------------------------------------------- #
NAS_MODELS="${NAS_CHECKPOINTS:-/mnt/nas/checkpoints/brainstack}/models"
if ! timeout 60 docker image inspect "$GROOT_IMAGE" >/dev/null 2>&1; then
    skip "reasoner: $GROOT_IMAGE not built yet (make groot.build) — loop integration test"
elif [ ! -d "$NAS_MODELS/libero-assets" ]; then
    skip "reasoner: $NAS_MODELS/libero-assets not on NFS (make models.pull NAME=libero-assets) — loop integration test"
elif rli_out="$(timeout 900 docker run --rm --platform linux/amd64 \
        -v "$repo_root/reasoner:/opt/brainstack-reasoner:ro" -v "$NAS_MODELS:/models:ro" \
        -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa \
        "$GROOT_IMAGE" python /opt/brainstack-reasoner/test_loop_offline.py 2>&1)" \
     && printf '%s\n' "$rli_out" | grep -q '^  ok test_flat_and_subgoal_episodes_share_the_seeded_start_and_switch_once$' \
     && printf '%s\n' "$rli_out" | grep -q '^  ok test_saved_start_state_restores_the_planned_frame_for_both_modes_on_task_4$'; then
    pass "reasoner: test_loop_offline.py in-image (real LiberoEnv + stub server) ok — $(suite_summary "$rli_out")"
else
    fail "reasoner: test_loop_offline.py in-image failed or the LiberoEnv case did not run in $GROOT_IMAGE"
    printf '%s\n' "$rli_out" | grep -v 'robosuite WARNING\|task orders' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 9b. reasoner recovery (in-image, TREE copy) — M5 criterion 3 on the real
#     LiberoEnv (libero_spatial task 0, CPU osmesa): the failure injector puts
#     the real bowl back through its free joint and the frame follows; the drop
#     after a reset does not fire the move trigger; the four arms run from the
#     same restored start through the real ZMQ protocol to the stub policy, with
#     a scripted judge. Same needs and SKIPs as check 9.
# --------------------------------------------------------------------------- #
if ! timeout 60 docker image inspect "$GROOT_IMAGE" >/dev/null 2>&1; then
    skip "reasoner: $GROOT_IMAGE not built yet (make groot.build) — recovery integration test"
elif [ ! -d "$NAS_MODELS/libero-assets" ]; then
    skip "reasoner: $NAS_MODELS/libero-assets not on NFS (make models.pull NAME=libero-assets) — recovery integration test"
elif rri_out="$(timeout 900 docker run --rm --platform linux/amd64 \
        -v "$repo_root/reasoner:/opt/brainstack-reasoner:ro" -v "$NAS_MODELS:/models:ro" \
        -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa \
        "$GROOT_IMAGE" python /opt/brainstack-reasoner/test_recover_offline.py 2>&1)" \
     && printf '%s\n' "$rri_out" | grep -q '^  ok test_teleport_puts_the_real_target_object_back_and_the_frame_follows$' \
     && printf '%s\n' "$rri_out" | grep -q '^  ok test_real_drop_after_the_reset_does_not_fire_the_move_trigger$' \
     && printf '%s\n' "$rri_out" | grep -q '^  ok test_recovery_arms_on_a_real_env_through_the_stub_server$' \
     && printf '%s\n' "$rri_out" | grep -q '^  ok test_run_phase_end_to_end_writes_episodes_videos_and_the_summary$'; then
    pass "reasoner: test_recover_offline.py in-image (real LiberoEnv + stub server) ok — $(suite_summary "$rri_out")"
else
    fail "reasoner: test_recover_offline.py in-image failed or the LiberoEnv cases did not run in $GROOT_IMAGE"
    printf '%s\n' "$rri_out" | grep -v 'robosuite WARNING\|task orders' | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
# 10. notebooks — the notebook infrastructure (notebooks/, objective t_507b2ec6, W8).
#     Host (python3, stdlib; never SKIPs): notebooks/test_common_offline.py — the
#     test-split guard REFUSES test_id/test_shift/test_compound on today's
#     PREREGISTRATION.md (D7, D11), FAST/FULL flag, device=rtx5090 labelling, the MLflow
#     logger on a loopback fake, the one-GPU-job rule on a fake robolab-job, the NAS
#     archive, the stripper, the notebook rules, the loopback-only server wrapper — and
#     the strip check: no committed notebook carries outputs.
#     In brainstack-notebooks (no network, no GPU, tree read-only): every
#     notebooks/*.ipynb through nbclient in FAST mode (NB_FULL unset), failing on any cell
#     error, with nbstripout --verify as a cross-check. SKIPs until make notebooks.build.
# --------------------------------------------------------------------------- #
NOTEBOOKS_IMAGE="${NOTEBOOKS_IMAGE:-brainstack-notebooks:latest}"
if nbc_out="$(timeout 300 python3 notebooks/test_common_offline.py 2>&1)" \
   && printf '%s\n' "$nbc_out" | grep -q '^  ok    test_guard_refuses_every_test_split_on_the_repo_today$'; then
    pass "notebooks: test_common_offline.py (host) ok — $(suite_summary "$nbc_out")"
else
    fail "notebooks: test_common_offline.py (host) failed or the guard case did not run"
    printf '%s\n' "$nbc_out" | sed 's/^/    /' | tail -25
fi
if nbs_out="$(timeout 60 python3 notebooks/nbstrip.py --check notebooks 2>&1)"; then
    pass "notebooks: strip check ok — $(printf '%s\n' "$nbs_out" | tail -1)"
else
    fail "notebooks: a notebook under notebooks/ carries outputs (make notebooks.strip)"
    printf '%s\n' "$nbs_out" | sed 's/^/    /' | tail -25
fi
if ! timeout 60 docker image inspect "$NOTEBOOKS_IMAGE" >/dev/null 2>&1; then
    skip "notebooks: $NOTEBOOKS_IMAGE not built yet (make notebooks.build) — headless FAST run of notebooks/*.ipynb"
elif nbr_out="$(timeout 900 docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" --group-add 1234 \
        --network none -e BRAINSTACK_REPO=/repo -w /repo -v "$repo_root:/repo:ro" \
        "$NOTEBOOKS_IMAGE" /repo/notebooks/run_notebooks.py 2>&1)" \
     && printf '%s\n' "$nbr_out" | grep -qE '^  ok    99_smoke\.ipynb '; then
    pass "notebooks: nbclient FAST run in-image ok — $(suite_summary "$nbr_out")"
else
    fail "notebooks: a notebook failed (or the smoke notebook did not run) in $NOTEBOOKS_IMAGE"
    printf '%s\n' "$nbr_out" | sed 's/^/    /' | tail -25
fi

# --------------------------------------------------------------------------- #
if [ "$fails" -gt 0 ]; then
    printf '\033[31m%d offline check(s) failed\033[0m\n' "$fails"
    exit 1
fi
echo "all offline checks passed"
