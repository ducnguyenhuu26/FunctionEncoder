# RDT (ICML 2027): code, protocol and run order

The `rdt/` package implements the method, all baselines and experiments E1–E9 from `rdt_spec/`
(spec version `rdt-2027-review-3`). This repository (a FunctionEncoder 0.2.0 fork) is the host,
by the user's decision. It replaces the FEtransfer clone that `rdt_spec/CLAUDE.md` names. The
FEtransfer baselines run unchanged from a pinned clone in `external/`; see "Host decision" below.
Nothing in `rdt/` imports this repository's `FunctionEncoder` package.

## Layout

| Path | Content |
|---|---|
| `rdt/config.py`, `rdt/rng.py` | Versioned run configuration. Every RNG is keyed by (seed, role, purpose). |
| `rdt/envs/` | MuJoCo systems (asset bytes hashed and checked) and the archived ODE systems |
| `rdt/tasks.py`, `rdt/data.py` | Manifest (verified against `plan.json`), keyed task generators, training data, panels (500 queries, 20-transition contexts, cached) |
| `rdt/core.py`, `rdt/_starter_core.py`, `rdt/gn.py`, `rdt/infer.py` | Math core. It is identical to `starter/`, plus psd_v1, lft and GN with rejected-step logging. |
| `rdt/models/` | psd_v2, psd_v1, lft, lftx, add_quad, add_linear, psd_v2_pair; ctx, ctx_spd, RTE (adapted), CAMEL; host adapter |
| `rdt/train.py`, `rdt/pipeline.py` | Seed-batched trainer with per-seed clipping, atomic checkpoints and exact resume |
| `rdt/predictors.py`, `rdt/evaluate.py` | Uniform zero-shot and n-shot predictors, composition rules, privileged oracles, per-task records |
| `rdt/protocol.py`, `rdt/stats.py`, `rdt/report.py` | DEV export, two-stage gate (the spec's own `decide`), freeze, test lock, bootstrap, tables |
| `rdt/experiments/` | E1, E2, E8, E9, secondary/boundary (`group_a.py`); E3, E4, E5, cover (`variants.py`); E6 (`rollout.py`); E7 (`control.py`) |
| `rdt/launch.py` | Launcher: two queues (Arm7 alone), mapped to GPUs cyclically; `--gpus 0` runs both on one A100 |
| `rdt/parity.py` | CPU/GPU parity with checkpoint and resume (required before full budgets) |
| `rdt/bench.py` | Optional: time per training step at full shapes |
| `notebooks/rdt_colab.ipynb` | Main runner: Colab, 1 x A100, state on Google Drive |
| `notebooks/rdt_kaggle.ipynb` | Alternative runner: Kaggle, 2 x T4 |
| `tests/rdt/` | Unit and regression tests (ACCEPTANCE.md) |

## Install

```bash
pip install -r requirements-rdt.txt        # plus the torch build for your GPU
python -m rdt setup-external                # pinned FEtransfer, CAMEL, TaskExtrapolation, FunctionEncoder 0.1.1
python -m rdt check                         # the four spec reference checks
python -m pytest tests/rdt -q               # 34 tests, about 1 minute on CPU
```

## Run order (BENCHMARK.md "Compute order")

All outputs go to fresh, config-scoped paths `runs/<tag>/<env>/<method>/<config hash>/`.
A final checkpoint is reused only if its stored config hash matches. Nothing is ever deleted.
`--smoke` uses a tiny budget and a separate `runs/smoke` tree.

```bash
# 1. correctness: unit tests, CPU/GPU parity with checkpoint + resume, smoke end to end
python -m pytest tests/rdt -q && python -m rdt.parity
python -m rdt.launch --stage dev --gpus 0 --smoke && python -m rdt gate --smoke

# 2. three heads, four systems, five seeds -> DEV.csv -> gate -> freeze
python -m rdt.launch --stage dev          # add --gpus 0 on a single GPU
python -m rdt gate                          # writes DEV.csv, selection.json, freeze.json (never overwritten)

# 3. external tuning on axis validation (single edits only), then E1 and E2
python -m rdt.launch --stage tune,e1,e2
# 4. E3 (+ cover), E4 on Quad3D_fixg and ArmPayload_fixg first
python -m rdt e3 --env Quad3D_fixg,ArmPayload_fixg ; python -m rdt cover --env Quad3D_fixg,ArmPayload_fixg,Arm7
python -m rdt e4 --env Quad3D_fixg,ArmPayload_fixg
# 5. E5 (Quad3D, negative control, Swimmer), E6, E8, then E7
python -m rdt e5 ; python -m rdt.launch --stage e6,e8 ; python -m rdt e7 --env ArmPayload_fixg,Arm7
# 6. boundary / secondary panels, E9, appendix systems
python -m rdt secondary --env boundary ; python -m rdt.launch --stage secondary,e9
python -m rdt report                        # reports/E1_test.md, E2.md, missing.md
```

Test, E2–E9 and the secondary panels refuse to run until `freeze.json` exists and the plan,
manifest and code hash match it. Only `dev` and `axis` are open before that. A code change after
the freeze needs `--allow-code-change`, and the changed code hash is recorded.

`report` prints a **STOP** banner in either of two cases: joint does not beat same-head sum on at
least 3 of 4 systems, or they are numerically identical (BENCHMARK, "What each outcome means").

## Outputs

* `records/<exp>/<env>[_<split>].csv` has one row per run × split × method × seed × task × mode ×
  context size. The fields are the ones ACCEPTANCE asks for: run_id, split, method, track, env,
  seed, task_id, full descriptor, edits, stratum, weight, n_ctx, mode, panel_hash, n_query, rmse,
  lam_mae, status, ckpt_hash, config_hash.
* `*_diag.csv` holds the companion diagnostics: condition numbers of D, M and P, min singular value
  of P, FP64 recomposition error, chain order counts, and GN rejected steps.
* Every fit directory holds `fit.json`: parameter count, parameter order, updates, wall time,
  ms/step, peak GPU memory, loss trace, optimizer, and state hash.
* E7 writes `records/e7/<env>_candidates.csv`: every candidate with its tuple hash, its saturation
  at gain 2, and whether it was selected. It also writes `_episodes.csv` (per episode, gain,
  method and mode) and `_traces.npz` (per-step squared position error).
* `failures/` lists failed fits. They stay visible as `failed` cells in every table.

## Method IDs (never renamed)

| Group | IDs |
|---|---|
| Ours | `psd_v2`, `psd_v1`, `lft` (+ optional `lftx`) |
| Rules on one checkpoint | `same_sum:<head>`, `same_chain:<head>` (mean over ≤24 orders), `same_chain_best:<head>` (privileged) |
| Group A | `add_quad`, `add_linear`, `ctx` (control-affine, main entry), `ctx_host` (host Oracle unchanged), `ctx_spd` (local proxy), `rte_adapt` (RTE adapted), `camel_phi_r{k,2k}` |
| Privileged | `exact_sum`, `exact_singles_op:<head>`, `same_chain_best:<head>`, `rte_privileged` (matched track, true anchors) |
| Group B | heads and `ctx`, `ctx_spd`, `add_quad` with GN; `camel_r{k,2k}`, `fe_b100`, `fe_b<small>`, `maml1`, `maml5`, `transformer`, `split_search` (adapted), `span` (ridge proxy) |
| E5 | `psd_v2_pair@r=<r>` |

## Decisions where the spec left room (please confirm)

1. **Host.** This repository, not FEtransfer (user decision). FEtransfer algorithms are imported
   from `external/FEtransfer` with FunctionEncoder 0.1.1 from `external/fe011`. A host run must
   be in a process that has not imported this repository's 0.2.0 package; the CLI and launcher
   guarantee this. The host dataset (`RDTHostDataset`) draws from all tasks (trap 1), and it has a
   test.
2. **E5 negative control.** `Quad3D_fixg` has no gravity factor, so the repair term is run on the
   pair (`mass_only`, `gear`), where the law already holds. Swimmer uses (`root_mass`, `viscosity`).
3. **E9.** Every coordinate of λ gets independent U[−a, a] noise, keyed by (seed, task, a), and the
   result is clipped at the GN box lower end (−0.85).
4. **RTE training.** Target and both anchors are drawn uniformly over the nominal task and the
   single-edit tasks, with keyed RNG. At test, a1 is nominal and a2 is the nearest single edit,
   with ties broken by factor order.
5. **Host Group B training.** 10 functions per update, `n_examples=20`, `n_queries=batch/10`, and
   `cfg.steps` updates. Checkpoints are written every 2000 updates; resume works at those chunk
   boundaries.
6. **Tuning grid.** RTE and CAMEL use lr × {1, 0.3, 3}. The MAML inner rate starts from the
   upstream MuJoCo-Ant entry and uses × {1, 0.3, 3}. The smaller FE basis is picked from {20, 50}.
   The score is the uniform mean RMSE on the axis panel: zero-shot for Group A entries, and the
   mean over n ∈ {3, 5, 10, 20} for Group B entries.
7. **E6.** R = 16 rollouts per target and seed start from the test query states. The control
   sequence is keyed. A rollout counts as diverged when its normalized error exceeds 10 or the
   state is nonfinite. Diverged rollouts keep the capped error in the mean.
8. **E7.** The oracle uses the same regularized least-squares solver and numerical floor as every
   model, instead of the archive's exact square solve. In the unknown-descriptor switch track,
   updates continue every 10 steps until the episode ends; the archive stopped them at step 200.

## Missing or limited comparisons (known now)

* `coda` is optional and not implemented. The spec says to add it only after Groups A and B are
  complete.
* `transformer`: the host code asks for CUDA memory; on CPU it runs only at smoke size.
* `rte_adapt` is not in E7 because its head is not affine in u (BASELINES, Group C).
* Licensing: FEtransfer, CAMEL and TaskExtrapolation have no license file. Release only `rdt/`,
  `tests/rdt/`, the notebook and the patches. Never release `external/`.
