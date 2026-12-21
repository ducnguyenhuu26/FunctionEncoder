# ALLOY: environment selection and expanded experiments (proposal v3, 20 Dec 2026)

Status: **proposal, not approved.** Method frozen (`rdt_spec/spec/METHOD.md`). Goal of this file: pick the environments that **best illustrate our problem**: MuJoCo-style robot simulators (MuJoCo, PyBullet, Isaac, analytic rigid-body models) plus a few external, community-made environments. After approval: spec `review-4`, declared before any result of a new system is seen; every added system is reported.

Literature notes are from abstracts (20 Dec 2026). Open each paper before citing.

---

## 1. Selection criteria

Our problem: several physical factors change at once, training sees only single changes, and the factors act **through the matrix that multiplies the acceleration**, so their effects do not add. A good environment shows exactly this. Score each criterion 0 / 1 / 2.

| # | Criterion | 2 means |
|---|---|---|
| K1 | Inertia-type factors | at least two of mass, inertia, payload, armature, added mass, so the interaction ρ is large |
| K2 | Several editable factors | k ≥ 4, each a named physical parameter that can be set per episode |
| K3 | Realistic combinations | the factors plausibly change together in deployment (payload + wear + battery, payload + water density, ...) |
| K4 | External credibility | built and used by others, ideally with a parameter-intervention API |
| K5 | Control task | tracking or planning task exists, so downstream evaluation is possible |
| K6 | Theory regime | no contact (theory applies) = 2; contact (boundary) = 1 |
| K7 | Feasible by 22 Jan | python step function, parameters settable, CPU-cheap = 2 |

Interaction size, computed per task from exact simulator singles:
$\rho_\lambda=\|f_\lambda-a^{\rm exact}_\lambda\|/\|f_\lambda-f_0\|$. Before declaring the final list, compute ρ on 32 random combinations per candidate **from the simulator only** (no learned model, no method result). Low-ρ systems become additive controls, not main systems. This screening uses the ground-truth physics only, so it does not violate "never pick systems after seeing results".

---

## 2. Candidate environments, scored

### Group 1. Already in the repository (MuJoCo, our XMLs)

| System | Factors | K1 | K2 | K3 | K4 | K5 | K6 | K7 | Total | Role |
|---|---|---|---|---|---|---|---|---|---|---|
| Quad3D_fixg | mass, inertia, gear, density | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 12 | main |
| ArmPayload_fixg | root, limb mass, gear, damping | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 12 | main |
| AUV | mass, inertia, gear, density, viscosity | 2 | 2 | 2 | 0 | 1 | 2 | 2 | 11 | main |
| Arm7 | root, limb, gear, damping, armature | 2 | 2 | 1 | 0 | 2 | 2 | 1 | 10 | main |
| Reacher_free, IDP_free | 4 factors | 2 | 2 | 1 | 1 | 1 | 2 | 2 | 11 | appendix |
| Swimmer | root, limb, gear, viscosity | 1 | 2 | 1 | 1 | 0 | 1 | 2 | 8 | boundary |

Weakness of the whole group: K4 = 0. All XMLs are ours, so a reviewer can say the systems were built to suit the method. The external groups below fix this.

### Group 2. External MuJoCo-family models

| System | Source | Factors | K1 | K2 | K3 | K4 | K5 | K6 | K7 | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| **Panda7_payload** | MuJoCo Menagerie Franka model, fixed base, no contact | payload mass, payload inertia, proximal mass, distal mass, armature, damping | 2 | 2 | 2 | 2 | 2 | 2 | 1 | **13** |
| UR5e_payload | Menagerie UR5e | same as Panda | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 13 (pick one of the two) |
| dm_control acrobot / cartpole | DeepMind Control Suite | link masses, damping, gear | 2 | 1 | 1 | 2 | 2 | 2 | 2 | 12 |
| Gym MuJoCo HalfCheetah / Ant | CaDM, TMCL benchmark (mass, damping) | mass, damping, armature, gear | 1 | 2 | 1 | 2 | 2 | 1 | 2 | 11, contact boundary |

### Group 3. External simulators outside MuJoCo

| System | Source | Factors | K1 | K2 | K3 | K4 | K5 | K6 | K7 | Total | Why it is a good illustration |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **TriFinger, free space** | CausalWorld (PyBullet, arXiv 2010.04296), which exposes interventions on link masses | 9 link masses (3 fingers × 3 links), or grouped into 4 to 6 factors | 2 | 2 | 1 | 2 | 2 | 2 | 1 | **12** | made for interventions on individual causal variables; same robot as CaPS (2610.29088), so the comparison with the closest rival is direct; large k |
| **BlueROV2, Fossen model** | real BlueROV2-Heavy parameters with Fossen's equations, as released for Isaac Sim (arXiv 2610.04949); MarineGym (2503.09203) as the simulator alternative | rigid mass, added mass, damping, buoyancy, thruster gain | 2 | 2 | 2 | 2 | 2 | 2 | 2 | **14** | added mass is literally an extra term in the matrix that multiplies acceleration; real vehicle parameters; payload + water density + thruster wear is a real combination |
| **safe-control-gym quadrotor / cartpole** | arXiv 2109.06325 (PyBullet with a symbolic CasADi model) | mass, inertia, and disturbances on inertial properties provided by the suite | 2 | 1 | 2 | 2 | 2 | 2 | 2 | **13** | the suite itself perturbs inertial properties; the symbolic model gives exact singles and exact ρ |
| **Crazyflie** | gym-pybullet-drones (arXiv 2103.02142) | mass, inertia, thrust coefficient, torque coefficient, drag | 2 | 2 | 2 | 2 | 2 | 2 | 1 | **13** | standard drone model with real constants; payload + battery sag + propeller wear |
| Isaac Lab / Aerial Gym | Isaac Gym based | many | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 12 | too heavy to set up by the deadline; skip |

### Group 4. Real data (stretch)

Real flights with varying payloads exist (e.g. ARCADE 2512.14331, DroneDiffusion 2409.11292, payload meta-RL 2004.11345). For our test we need **joint changes with labels** (for example payload × known propeller change). We did not find such a dataset. Tier 3: check whether any of these releases data with two labelled factors at once. Otherwise no real-data claim.

---

## 3. Proposed final list

**Main table (no contact, theory applies), 7 systems:**
Quad3D_fixg, ArmPayload_fixg, AUV, Arm7 (existing) + **BlueROV2-Fossen**, **Panda7_payload**, **TriFinger-free (CausalWorld)**.
The last three are external models with real parameters. That answers "systems built to suit the method".

**Second table (external, illustrate realism):** Crazyflie (gym-pybullet-drones) and safe-control-gym quadrotor. Keep both only if ρ screening shows they are not redundant with Quad3D; otherwise keep Crazyflie.

**Boundary:** Swimmer, Quad3D/ArmPayload with gravity (E5), HalfCheetah (contact, CaDM factors), one level per factor (E3).

**Additive controls:** Quad3D and ArmPayload editing only gear, stiffness, external force. Joint must ≈ sum here. This is the expected result, **not** the CLAUDE.md stop condition; write that into the spec.

**Appendix:** Reacher_free, IDP_free, dm_control acrobot. PowerGrid and Circuit dropped, and "non-mechanical" removed from the abstract.

---

## 4. Scenarios

| ID | Axis | Levels | Systems |
|---|---|---|---|
| S1 | number of edits | 1 … k | main |
| S2 | severity | interpolation / mixed / extrapolation | main |
| S3 | levels per factor | 1, 2, 4 at equal label budget | Quad3D, ArmPayload, BlueROV2 |
| S4 | combination data for rivals | M ∈ {0, 4, 16, 64} | Quad3D, ArmPayload |
| S5 | label budget per single task | N/4, N/2, N, 2N | main |
| S6 | query states | reference states vs states visited on the target system | main |
| S7 | rollouts | 1, 5, 10, 25, 50 steps | main |
| S8 | control on the combined system | tracking + switch test; MPC where a task exists | ArmPayload, Arm7, Panda7, BlueROV2, Crazyflie |
| S9 | unknown descriptor, n transitions | 3, 5, 10, 20 | main 4 |
| S10 | descriptor error | ±0.05, ±0.1, ±0.2 | main 4 |
| S11 | factor count k | grouped TriFinger masses k = 2, 3, 6, 9 | TriFinger |

---

## 5. Metrics

Primary unchanged (weighted task nRMSE, five seeds, paired intervals). Added: interaction size ρ per task; paired gain over same-head sum against ρ, pooled over all systems (key figure); worst-10% tail; rollout error and divergence rate; tracking RMS and MPC cost with failures kept; descriptor MAE; parameters, wall time and memory. Across systems: per-system results always, plus interquartile mean with stratified bootstrap (rliable; verify before citing).

---

## 6. Baselines to add

| Group | ID | Source | Why |
|---|---|---|---|
| A | `film_ctx` | FiLM conditioning on λ | stronger standard conditioning |
| A | `caps_adapt` | CaPS (2610.29088) | closest structural rival, same TriFinger robot; train on single changes only |
| A | `picr_adapt` | PICR (2611.19251) | context-conditioned inertia, payloads on Panda |
| B | `cadm`, `tmcl` | 2005.06800, 2010.13303 | standard dynamics-generalization baselines |
| B | `jaca` | 2612.16033 | Jacobian-based closed-form inference, close to our Gauss–Newton step |

Novelty risks to read in full before the freeze: CaPS, PICR, JaCA, GraphOp-WM (2608.20936), GHP-MDP (2002.03072).

---

## 7. Plan (deadline 22 Jan 2027)

| Phase | Content | Target |
|---|---|---|
| P0 | ρ screening of all candidates (simulator only); BlueROV2-Fossen and Panda7 adapters; CausalWorld install check | 24 Dec |
| P1 | gate runs on the 7 main systems, 5 seeds | 29 Dec |
| P2 | Group A, E2, ρ figure, additive controls | 3 Jan |
| P3 | E3, E4, E5, S6, external second table | 8 Jan |
| P4 | Group B, rollouts, control, TriFinger k scaling | 15 Jan |
| P5 | appendix, writing | 22 Jan |

## 8. Layout of the Experiments section (end of page 5 to page 8)

Model: the BREED paper (ES in place of diffusion, tabular), Section 6: one setup subsection, one big benchmark table, one table of systems "of other shapes", a theory-predicted failure figure, a multi-panel figure against a difficulty axis, small tables of finer views and ablations, and a cost paragraph. About 2.7 pages, 5 tables, 4 to 5 figures. Same budget here.

Figure 1 (concept, in the Introduction, not counted): 1-DoF body with two payloads; singles, sum, chain, joint against the truth.

### Research questions and where each is answered

| § | RQ | Artefact | Content | Metrics | Spec |
|---|---|---|---|---|---|
| 6.1 | — | text | systems, levels, strata, seeds, baselines (official / adapted / proxy), one setting for every system | — | — |
| 6.2 | **RQ1** Does ALLOY predict unseen combinations zero-shot better than methods that see the same single changes? | **Table 1 (full width, big)** | rows: oracle-free Group A methods + ALLOY. Columns: the 7 main systems. **Upper block**: weighted one-step nRMSE ↓ and worst-10% tail ↓. **Lower block**: extrapolation-stratum nRMSE ↓ and 10-step rollout nRMSE ↓. Mean ± std over 5 seeds, best bold, paired interval vs ALLOY marked | nRMSE, tail, extrap nRMSE, rollout@10 | E1, E6 |
| 6.3 | **RQ2** Do the gains hold on external systems, and vanish where they should? | **Table 2 (one column, big)** | columns: Crazyflie, safe-control-gym quad, Reacher, IDP, acrobot, HalfCheetah (contact), additive control. First row: **interaction size ρ** of the targets (analogue of BREED's "real rows" row). Then nRMSE ↓ for every method | ρ, nRMSE | E1 extended, Track C |
| 6.4 | **RQ3** Is the gain caused by the composition rule, not by a better fit? | **Figure 2 (full width, key figure, 4 to 7 panels)** | x: number of simultaneous edits 1…k; y: nRMSE; joint, sum, chain from **one checkpoint**, plus ctx, ctx_spd. Curves coincide at 1 edit by construction | nRMSE per edit count, paired gain | E2 |
| 6.5 | **RQ4** When do single changes determine a combination? (theory as a switch) | **Figure 3 (one column, two rows, like BREED's width wall)** | top: combination nRMSE with 1, 2, 4 training levels; bottom: single-edit nRMSE (flat). Expected: equal singles, very different combinations. Right panel: paired gain over sum against ρ, all systems pooled | combo nRMSE, single nRMSE, gain vs ρ | E3 |
| 6.6 | **RQ5** How robust is the prediction? (finer views) | **Table 3 (small)** | rows: methods. Columns averaged over main systems: interpolation, mixed, extrapolation, 2 edits, seen levels, descriptor error ±0.1, divergence rate of 50-step rollouts | nRMSE per stratum, divergence % | E1 strata, E9, E6 |
| 6.7 | **RQ6** What does each part of the structure add? | **Table 4 (small ablation)** + **Figure 4 (per-task dots)** | Table 4 rows: ALLOY (psd_v2), psd_v1, free operator (lft), no metric (add_linear), additive quadratic (add_quad), positive inertia without factor split (ctx_spd). Columns: single-edit nRMSE (fit), combination nRMSE, interaction capture, κ(M) median, failure count. Figure 4: per task, error of joint / error of same-head sum, one strip per system (below 1 = joint helps), coloured by ρ | fit vs combo nRMSE, capture, κ, ratio per task | Interaction table of PROTOCOL, E2 |
| 6.8 | **RQ7** What are combination data worth to the rivals? | **Figure 5 (one column)** | nRMSE against M ∈ {0, 4, 16, 64} combination tasks for ctx, ctx_spd; ALLOY (no combinations) as a horizontal line; crossing point stated | nRMSE vs M | E4 |
| 6.9 | **RQ8** Does it matter downstream, and without the descriptor? | **Table 5 (small)** | left: tracking RMS on ArmPayload, Arm7, Panda7 at gain 5 and the switch test (first 50 steps). Right: unknown descriptor, n = 5 and 20 transitions, nRMSE and descriptor MAE vs CaDM, FE, CAMEL, JaCA | tracking RMS, switch RMS, nRMSE, λ-MAE | E7, E8 |
| 6.10 | Cost | text (+ appendix table) | parameters, training minutes, prediction latency per query, against the baselines | — | — |

Appendix: E5 (mass × gravity and its repair), E9 full curves, all strata per system, boundary Swimmer, raw seed values, the oracle diagnostics.

### Rules for the tables

- Same rows (methods) and order in Tables 1, 2, 3 so readers compare across tables.
- Arrows ↓/↑ in every header; mean ± std over 5 seeds; bold = best, and a paired 95% interval mark when it excludes 0.
- Every system and seed stays in, including Arm7 and HalfCheetah if ALLOY loses. Say so in the text of the same subsection.
- Privileged entries (true anchors, best chain order chosen on test labels) never appear in Tables 1 to 3; appendix only.
- Missing numbers before the freeze stay in `%` comments, never visible placeholders.

## 9. Decisions needed

1. Approve the 3 new main systems (BlueROV2-Fossen, Panda7_payload, TriFinger-free).
2. Approve ρ screening on the simulator as the rule that decides main / second table / additive control.
3. Drop PowerGrid and Circuit (and "non-mechanical" in the abstract).

## Implemented (20 Dec 2026, not yet in plan.json; needs spec review-4)

Interaction size rho = ||f_lam - exact sum of singles|| / ||f_lam - f0|| on 600 sampled states,
40 random combinations with >= 3 edits at levels {0.4, -0.4, 0.75} (simulator only, no model).

| System | Source of parameters | nq/nv/nu | factors | rho median (p10-p90) |
|---|---|---|---|---|
| BlueROV2 | von Benzon et al. 2022 (JMSE 10:1898), Fossen 6-DOF | 6/6/8 | mass, inertia, added mass, damping, gear | 0.31 (0.13-0.76) |
| Panda7 | Franka DH spec; Gaz et al. RA-L 2019 inertials and friction | 7/7/7 | payload, links, gear, damping | 0.30 (0.16-1.25) |
| TriFinger | robot_properties_fingers TriFingerPro URDF; trifinger_simulation torque limit and safety_kd | 9/9/9 | payload (20 g cube), links, gear, damping | 0.31 (0.12-0.76) |
| Crazyflie | gym-pybullet-drones cf2x.urdf (from Foerster 2015) | 7/6/4 | mass, inertia, gear, air density | 0.26 (0.03-1.55) |
| HalfCheetah(_free) | gymnasium 1.3.0 asset, verbatim | 9/9/6 | torso, links, gear, damping, armature | 0.21 (0.14-0.33) |
| Hopper(_free) | gymnasium 1.3.0 asset, verbatim (RK4) | 6/6/3 | same | 0.19 (0.07-2.2) |
| Walker2d(_free) | gymnasium 1.3.0 asset, verbatim (RK4) | 9/9/6 | same | 0.32 (0.13-2.3) |
| Pusher(_free) | gymnasium 1.3.0 asset, verbatim | 11/11/7 | links, gear, damping, armature | 0.27 (0.09-0.90) |

Plain HalfCheetah/Hopper/Walker2d/Pusher keep ground contact and joint limits: boundary cases
outside the joint law. The _free variants disable constraints. Hopper and Walker2d use RK4, so the
law holds only to O(dt) there; the exact-law test covers Panda7 and TriFinger (implicitfast).

New n-shot baselines (adapted, dagger in tables): CaDM (Lee et al. ICML 2020) and T-MCL
(Seo et al. NeurIPS 2020), `rdt/models/context_models.py`; method ids `cadm`, `tmcl`.
