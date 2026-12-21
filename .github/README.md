<div align="center">

# brainstack

**A small robot brain built from movements that add up.**

Eleven base movements, trained in simulation with rewards written by an LLM,<br>
distilled into one network that can run several of them **at the same time**,<br>
and steered by a tiny decision model that knows when it is unsure.<br>
Sized to run on a **Jetson Orin NX** next to a **Unitree Z1** arm.

</div>

<p align="center">
  <img src="assets/architecture.svg" alt="brainstack architecture: Eureka and PPO train primitive teachers in Isaac Lab, DAgger distils them into one flow-matching executor, and on the robot a calibrated decision model picks which primitives the executor runs and how to blend them" width="100%">
</p>

## The idea

Most robot policies learn every task from scratch. People don't: pouring is *moving* and
*tilting* at once, wiping is *pressing* and *pushing* at once. brainstack builds manipulation
the same way.

1. **Primitives.** A repertoire of about eleven base movements: reach, grasp, release, lift,
   place, transport, tilt, rotate, press, push, pull. Each is learned with PPO in Isaac Lab
   from a reward written by an LLM (Eureka). Every primitive works in task space (a
   change of hand pose and a gripper command), so it carries over between arms.
2. **One executor that fuses.** All teachers are distilled with DAgger into a single
   flow-matching network conditioned on the primitive. Because each primitive is a velocity
   field, two of them can be **added**. Pour = transport + tilt, with no pouring data.
3. **A calibrated decision model.** A network of about 90k parameters reads the scene and
   outputs a *set* of primitives with a split-conformal guarantee (90% coverage). One
   primitive: run it. Several compatible ones: blend them. A conflict: ask a bigger model
   or a human. Nothing fits: log it as a skill the robot does not have yet.
4. **On the edge.** Everything on the robot is built for a Jetson Orin NX 16 GB, with a
   budget of at most 6 GB resident and at least 20 actions per second, both measured on the
   device rather than estimated.

## What it can do

### LLM-written rewards that train working skills

Eureka asks an LLM for eight reward functions per round, trains each one with PPO for a
short proxy run, and feeds the results back for the next round. The winner then gets a full
training run. On the Franka arm in Isaac Lab, the search for **transport** and **tilt** found
rewards that succeed on 4095 / 4096 and 4096 / 4096 validation episodes, each within
8 GPU-hours.

<p align="center"><img src="assets/eureka_search.png" alt="Validation success of 24 Eureka candidate rewards per primitive over three rounds; the best reward in each round reaches 1.000 for transport and tilt" width="92%"></p>

### Many skills, one small network

The executor learns every teacher at once by DAgger: it acts, the teachers label what it
should have done from the states it actually reached, and it retrains on all of it. One
network of **0.5M parameters (0.94 MiB in FP16)** keeps the teachers' skill, scored on the
same 4096 start states.

<p align="center"><img src="assets/distill.png" alt="Validation success with 95% Wilson intervals: teachers 1.000 on transport and tilt, distilled executor 0.979 on transport and 0.996 on tilt" width="80%"></p>

### A selector that knows when it is unsure

The decision model is calibrated with split conformal prediction, so its prediction sets
cover the true active primitives at the rate it promises. On held-out episodes the
coverage sits at the 90% target from small calibration sets on, and the sets stay small:
about one primitive per decision. Its failure head catches 94% of injected failures
(knocked objects, lost contact, slips) at a 4% false-alarm rate.

<p align="center"><img src="assets/calibration.png" alt="Left: share of decisions covered against calibration-set size, staying at about 0.90 with a narrowing 5th to 95th percentile band. Right: mean prediction-set size near 0.91 primitives at every size" width="92%"></p>

## How it is evaluated

Four questions, each with its falsification rule written down **before** the runs
([`PREREGISTRATION.md`](../PREREGISTRATION.md)):

| | Question | Proven wrong if |
|---|---|---|
| **H1** | Does adding primitives create new movements? | fusion is no better than running them one after another, or a monolithic small VLA on the same data and budget matches it |
| **H2** | Is a small calibrated selector enough? | coverage misses its target by more than 5 points under distribution shift, or recovery is no better than rule-based switching |
| **H3** | Do Eureka + RL primitives combine better than imitated ones? | no difference in compound-task success |
| **H4** | Should corrections add on top, or interrupt? | stop-and-replan matches adding in both recovery rate and time |

Twelve compound tasks (pour, wipe, open a door, slide and turn, ...) each use at least one
pair of primitives that are **never active together in training**, so success has to come
from composition. Every comparison is paired over the same seeds and start states, with
at least 50 episodes per arm and 95% intervals. Test splits are never used for training,
tuning or model choice, and negative results are reported.

Baselines: a monolithic small VLA (VLA-Adapter recipe), GR00T N1.7 compressed for the edge,
sequencing only, a VLM planner with rule-based switching, MCP-style gating, a text VLM
selector, imitation-only primitives and ACT.

## Under the hood

| | |
|---|---|
| **Simulation** | Isaac Sim 6 + Isaac Lab 3, Franka Panda for development, Unitree Z1 + gripper as the target arm; thousands of parallel envs on one RTX 5090 |
| **Rewards** | Eureka harness with a reward cache, per-primitive GPU-hour ledger and a prompt leak scan; a locally hosted open-weight LLM (no API spend) |
| **Teachers** | RSL-RL PPO on a held-target differential-IK action, with randomised object size, mass, friction and pose |
| **Executor** | flow matching with condition-dropout null, fusion operators F1 (convex mix), F2 (compositional guidance: added deviations from "do nothing"), F3 (action-space sum), 8 Euler steps per 16-step chunk |
| **Selector** | residual MLP with activation, weight, done, parameter and failure heads; split conformal at alpha = 0.1, ECE 0.002 |
| **Data** | task generator with free per-step labels (active primitives, parameters, post-conditions), LeRobot v3 shards, six fixed splits, induced-failure injection |
| **Contact** | force sensors on the body that touches, checked against known loads before force-based success is enabled |
| **Tracking** | MLflow for every run, a decision log ([`DECISIONS.md`](../DECISIONS.md)) with each rule committed before the run it judges, independent verification of every result |

## Repository map

```
isaaclab/     Isaac Lab envs: primitives, pour, wipe and stamp scenes, force sensing, PPO, evaluation
eureka/       Eureka harness: prompts, LLM client, reward cache, GPU-hour ledger, reports
synergy/      task generator, splits, executor (flow matching + fusion), selector (conformal), statistics
isaac/        Isaac Sim scenes and the Unitree Z1 assets
groot/        GR00T N1.7 baseline: serving, LIBERO evaluation, edge compression
notebooks/    explanatory notebooks from the first env to the end-to-end loop and the edge budget
paper/        preregistration sign-off, literature watch, verified references
base/         shared Blackwell (sm_120) base image; every stack builds from it
```

Docs: [`OVERVIEW.md`](../OVERVIEW.md) (the short version) · [`PLAN.md`](../PLAN.md) (the full design) ·
[`ARCHITECTURE.md`](../ARCHITECTURE.md) · [`RUNNING.md`](../RUNNING.md) · [`isaaclab/README.md`](../isaaclab/README.md) ·
[`synergy/README.md`](../synergy/README.md) · [`eureka/README.md`](../eureka/README.md)

## Running it

Everything runs in Docker on Linux with an NVIDIA GPU (built and tested on an RTX 5090).

```bash
make help                 # every target
make install              # prerequisites, tool images, notebook git filter
make test                 # offline test suite, no GPU needed
make isaaclab.check       # boot Isaac Lab and step a Franka env on the GPU
make notebooks            # JupyterLab with the walkthrough notebooks
```

## Author

Alaa Maghrabi
