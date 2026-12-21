<div align="center">

# brainstack

### Compositional robot skills that add up

*A research initiative on robot manipulation built from small learned movements<br>
that combine at run time, under a decision model that knows when it is unsure.*

</div>

<p align="center">
  <img src="assets/architecture.svg" alt="brainstack architecture: Eureka and PPO train primitive teachers in Isaac Lab, DAgger distils them into one flow-matching executor, and on the robot a calibrated decision model picks which primitives the executor runs and how to blend them" width="100%">
</p>

## Goal

**A robot brain small enough for a 16 GB embedded board that performs manipulation tasks it was
never trained on, by running the movements it already knows at the same time, and that
can tell, with a statistical guarantee, when none of them fits.**

## The question

Pouring is *carrying* while *tilting*. Wiping is *pressing* while *pushing*. Opening a door is
*grasping* while *pulling along an arc*. People do not learn these as separate skills. They
run the motions they already have, together.

Today's robot policies mostly don't work that way. A vision-language-action model learns
each task from demonstrations, inside billions of parameters, and a new combination of
familiar motions is a new task to collect data for. Hierarchical planners swap one skill for
the next but rarely run two at once. And almost none of these systems say when they are out
of their depth.

brainstack asks how far the opposite design can go:

- **Can movements be added?** If every skill is a velocity field in a shared action space,
  is the sum of two fields a sensible behaviour, or noise?
- **Is a tiny selector enough?** Can a decision model of about 90k parameters choose and
  blend skills as well as a large planner, if it is calibrated rather than merely confident?
- **Does the way a skill is learned matter for composition?** Do skills learned by
  reinforcement learning from LLM-written rewards combine better than skills imitated from
  demonstrations?
- **Should a correction interrupt or add?** When something goes wrong, is it better to stop
  and re-plan, or to add a corrective movement on top of the one already running?

## The approach

**1. A repertoire of primitives.** Eleven base movements cover tabletop manipulation:
reach, grasp, release, lift, place, transport, push, pull, rotate, tilt and press. Each has a
parameter (a target, an axis, a force band) and a post-condition that says when it is done.
All of them act in task space (a change of hand pose plus a gripper command), so a skill
learned on one arm transfers to another.

**2. Rewards written by an LLM.** Each primitive is trained with PPO in Isaac Lab, from a
reward function that an LLM writes, tests and improves over several rounds (Eureka).
Thousands of simulated arms train in parallel, under a fixed GPU-hour budget per skill.

**3. One executor that fuses.** All teachers are distilled with DAgger into a single
flow-matching network conditioned on the primitive and its parameter. Because each primitive
defines a velocity field, several can run at once:

$$v \;=\; v_\varnothing \;+\; \sum_k w_k \,\bigl(v_k - v_\varnothing\bigr)$$

where $v_\varnothing$ is the learned field of "doing nothing". Three fusion rules are
compared head to head: a convex mix, this compositional sum, and a sum of actions.

**4. A decision model with a guarantee.** A small network predicts which primitives should
be active, their weights, and whether the current one is done or failing. Split conformal
prediction turns its scores into a *set* of primitives that contains the right ones with a
promised probability. The set size is the decision: one primitive runs, compatible ones
blend, a conflict escalates to a larger model or a human, and an empty set marks a skill
the robot does not have yet.

**5. On the edge.** The whole on-robot stack targets a Jetson Orin NX 16 GB with a Unitree Z1
arm: at most 6 GB resident and at least 20 actions per second, measured on the device rather
than estimated.

## Results

### LLM-written rewards train working skills

Eureka asks an LLM for eight reward functions per round, trains each one briefly with PPO and
feeds the outcome back for the next round. For **transport** and **tilt** on a Franka arm, the
search found rewards that succeed on 4095 / 4096 and 4096 / 4096 validation episodes, each
search within 8 GPU-hours on one RTX 5090.

<p align="center"><img src="assets/eureka_search.png" alt="Validation success of 24 Eureka candidate rewards per primitive over three rounds; the best reward in each round reaches 1.000 for transport and tilt" width="92%"></p>

### Many skills, one small network

The executor learns every teacher at once with DAgger: it acts, the teachers label what it
should have done in the states it actually reached, and it retrains on everything gathered.
A single network of **0.5M parameters (0.94 MiB in FP16)** keeps the teachers' skill, scored
on the same 4096 start states.

<p align="center"><img src="assets/distill.png" alt="Validation success with 95% Wilson intervals: teachers 1.000 on transport and tilt, distilled executor 0.979 on transport and 0.996 on tilt" width="80%"></p>

### A selector that knows when it is unsure

On held-out episodes the decision model's prediction sets cover the true active primitives
at the promised 90%, from small calibration sets on, while staying small: about one
primitive per decision. Its failure head detects 94% of injected failures (knocked objects,
lost contact, slips) at a 4% false-alarm rate. The whole model is 89,542 parameters.

<p align="center"><img src="assets/calibration.png" alt="Left: share of decisions covered against calibration-set size, staying at about 0.90 with a narrowing 5th to 95th percentile band. Right: mean prediction-set size near 0.91 primitives at every size" width="92%"></p>

## How claims are tested

The four questions are stated as hypotheses whose **falsification rules are written down
before any test run** ([`PREREGISTRATION.md`](../PREREGISTRATION.md)).

| | Hypothesis | Proven wrong if |
|---|---|---|
| **H1** | Adding primitives solves held-out compound tasks zero-shot, better than sequencing them and better than a monolithic small VLA with the same data and budget | fusion is no better than sequencing, or the monolithic VLA matches it within the 95% CI |
| **H2** | A conformally calibrated selector keeps its coverage under distribution shift and recovers from failures better than rule-based switching or a VLM planner, at under a tenth of its latency | coverage misses its target by more than 5 points, or recovery is no better than rule-based switching |
| **H3** | Primitives learned with Eureka rewards and RL fuse better than the same primitives imitated | no difference in compound-task success |
| **H4** | Adding a corrective primitive recovers faster and more often than stopping to re-plan | stop-and-replan matches it in both recovery rate and time |

**Held-out compositions.** Twelve compound tasks (pour, wipe, open a hinged door, slide and turn,
carry around an obstacle, press and turn a cap, ...) each use at least one pair of primitives
that is **never active together in training**, checked from per-step labels over every
training episode. Success there has to come from composition.

**Paired and preregistered.** Every comparison runs on the same seeds and start states, with at
least 50 episodes per arm, Wilson intervals and paired bootstrap tests. Every choice of
threshold, reward variant or operator is logged in [`DECISIONS.md`](../DECISIONS.md) and
committed before the run that judges it. Test splits are never touched for training, tuning
or model choice, and negative results are reported alongside positive ones.

**Baselines.** A monolithic small VLA (VLA-Adapter recipe), GR00T N1.7 compressed for the edge,
sequencing only, a VLM planner with rule-based switching, MCP-style gating, GPC-style convex
mixing, a text-VLM selector, imitation-only primitives, stop-and-replan, and ACT.

## Where it sits

| Line of work | What brainstack takes from it | What it adds |
|---|---|---|
| Vision-language-action models | task-space actions, chunked flow-matching control | composition of skills at run time instead of one task per dataset |
| Composable diffusion and guidance | adding score or velocity fields | applied to closed-loop robot skills with a learned "do nothing" field |
| Eureka-style reward design | LLM-written rewards refined by RL outcomes | asks whether such skills compose better than imitated ones |
| Conformal prediction for robots | calibrated sets with coverage guarantees | the set size itself drives run, blend, escalate or "new skill" |
| Hierarchical skill libraries | reusable primitives with post-conditions | co-active skills, not only sequences, on an embedded budget |

## Open questions worth exploring

- Which pairs of primitives add cleanly, and can that be predicted from the fields alone?
- What should "doing nothing" mean for a learned skill, and how much does that choice decide
  what fusion does?
- Can an empty prediction set become a reliable trigger for learning a new primitive?
- How much of a skill learned on one arm survives the move to another through a task-space
  interface?
- Where does a 0.5M-parameter executor stop being enough?

## Under the hood

| | |
|---|---|
| **Simulation** | Isaac Sim 6 and Isaac Lab 3; Franka Panda for development and Unitree Z1 with gripper as the target arm; thousands of parallel environments on one RTX 5090 |
| **Rewards** | Eureka harness with a reward cache, a GPU-hour ledger per primitive and a prompt leak scan; open-weight LLM served locally |
| **Teachers** | RSL-RL PPO on a held-target differential-IK action; object size, mass, friction and pose randomised |
| **Executor** | flow matching with a condition-dropout null; fusion by convex mix (F1), compositional guidance (F2) or action sum (F3); 8 Euler steps per 16-step chunk |
| **Selector** | residual MLP with activation, weight, done, parameter and failure heads; split conformal at alpha = 0.1; ECE 0.002 |
| **Data** | task generator with free per-step labels (active primitives, parameters, post-conditions), LeRobot v3 shards, six fixed splits, induced-failure injection |
| **Contact** | force sensors on the body that touches, checked against known loads before force-based success is used |
| **Tracking** | MLflow for every run; a decision log with each rule committed before the run it judges |

## Repository map

```
isaaclab/     Isaac Lab environments: primitives, pour, wipe and stamp scenes, force sensing, PPO, evaluation
eureka/       Eureka harness: prompts, LLM client, reward cache, GPU-hour ledger, reports
synergy/      task generator, splits, executor (flow matching + fusion), selector (conformal), statistics
isaac/        Isaac Sim scenes and the Unitree Z1 assets
groot/        GR00T N1.7 baseline: serving, LIBERO evaluation, edge compression
notebooks/    walkthrough notebooks, from the first environment to the end-to-end loop and the edge budget
paper/        preregistration material, literature watch, verified references
base/         shared Blackwell (sm_120) base image that every stack builds on
```

Further reading: [`OVERVIEW.md`](../OVERVIEW.md) · [`PLAN.md`](../PLAN.md) ·
[`ARCHITECTURE.md`](../ARCHITECTURE.md) · [`isaaclab/README.md`](../isaaclab/README.md) ·
[`synergy/README.md`](../synergy/README.md) · [`eureka/README.md`](../eureka/README.md)

## Running it

Everything runs in Docker on Linux with an NVIDIA GPU (built on an RTX 5090).

```bash
make help                 # every target
make install              # prerequisites, tool images, notebook git filter
make test                 # offline test suite, no GPU needed
make isaaclab.check       # boot Isaac Lab and step a Franka environment on the GPU
make notebooks            # JupyterLab with the walkthrough notebooks
```

## Citing

```bibtex
@misc{maghrabi2026brainstack,
  author = {Alaa Maghrabi},
  title  = {brainstack: Compositional Robot Skills That Add Up},
  year   = {2026},
  howpublished = {\url{https://github.com/Alaa-Maghrabi/brainstack}}
}
```

## Contact

Alaa Maghrabi. Researchers interested in skill composition, calibrated decision-making or
edge robotics are welcome to get in touch through GitHub.
