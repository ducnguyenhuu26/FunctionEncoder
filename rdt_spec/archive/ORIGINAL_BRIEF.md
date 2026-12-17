# RDT: Reusable Task Transformations for Unseen Dynamics

Target: ICML 2027. Abstract 14 Jan 2027, full paper 22 Jan 2027 (AoE).
Talk to the user in Vietnamese, concisely. Write the paper in English (LaTeX). State as of 16 Dec 2026.

## Problem
Each dynamics is one task. Train only on the reference task and on tasks that change ONE physical factor. Predict tasks that change SEVERAL factors at once.
- Factor j has multiplier 1 + lam_j. Training levels: -0.5, -0.25, 0.25, 0.5. New test levels: -0.6, -0.4, 0.4, 0.75.
- Output: normalised one-step acceleration. Zero-shot: lam is given. n-shot: lam is inferred from n transitions.

## Method (LOCKED 16 Dec 2026; do not redesign without asking the user)
(D(q) + sum_j lam_j D_j(q)) f_lam = D(q) (f_0(x,u) + sum_j lam_j b_j(x,u)),  with D_j = L_j L_j^T, D = sum_{i=0..k} D_i.
- Equivalent to A_j = D^-1 D_j in P_lam f = f_0 + sum_j lam_j b_j, P_lam = I + sum_j lam_j A_j.
- f_0 and b_j are affine in the control u. L_i depend on the configuration q only.
- D_0 includes a small positive remainder. The solve is stable for every lam_j > -1.
- Loss: Huber on single-change data plus a small penalty on D_j. Optimiser: AdamW.
- Task inference: damped Gauss-Newton on lam.
- In code: `psd` = main method, `lft` = ablation with free A_j, `add` = A_j = 0, `lftx` = A_j also depends on velocity (no benefit found).

Pre-registered switch rule: if `psd` is worse than `lft` (95% CI excludes 0, zero-shot, new levels) on 2 or more of the 4 main systems, `lft` becomes the main method.

## Theory (full proofs: docs/RDT_Theory.pdf; priority of the results is unverified)
- Prop 1: exact interaction omitted by addition.
- Theorem 1: singles identify all combinations on a support S iff U_j = V_S for every j in S (unrestricted A_j).
- Corollary 1: number of levels needed, at least nu_j + 1.
- Theorem 2 (shared-metric completion): theory only. Its estimator fails under small noise.
- Theorem 3: transfer of error. Corollary 2: stability of the PSD head.
- Counterexample: f_0 = 0, b_i = e_i, A_1 = diag(0,c), A_2 = 0. Worst-case error at least 1/12 for any method.
- **PSD gives stability, NOT identification.** The counterexample with 0 <= c < 1 satisfies the PSD constraint. Theorem 1's necessity is proved for unrestricted A_j, not for the PSD class. Never claim otherwise.

## Claims
- Main: zero-shot from single changes. Free-A version, 5 seeds, new levels: 29-86% lower error than the best baseline on Quad3D, ArmPayload, AUV.
- Secondary: competitive with few target transitions; better torque tracking than additive when the task is known and gravity is fixed.
- Do NOT claim: always best with target data, better control in general, or that the problem setting or the fractional form is new.
- Report every pre-declared system, including losses. Arm7 is a main system and must be reported. Never drop a seed.
- Numbers: results/notebook1.md. They are for free A, NOT psd.

## Systems
- Main: Quad3D, ArmPayload, AUV, Arm7 (gravity fixed). Planned additions: Reacher, double pendulum.
- Boundary: Swimmer, Circuit, variants with gravity changes. Mass x gravity cannot be seen in single changes.
- Appendix: CartPole, Acrobot, Vehicle, Satellite, PowerGrid, Enzyme.
- Excluded: Hopper, Walker, Ant, HalfCheetah, Humanoid (contact-dominated).

## Related work to cite and separate from
- RTE, "Learning to Extrapolate to New Tasks", arXiv 2605.30132, github.com/yixinw-lab/TaskExtrapolation
- Function Encoders, ICML 2025, arXiv 2501.18373, project page tyler-ingebrand.github.io/FEtransfer
- CAMEL, ICLR 2024, arXiv 2312.00477 (official repository not found yet)
- Same setting already studied: Compositional Shift Algebra arXiv 2609.13651; Scaling to Adapt arXiv 2611.38657
- Linear fractional form: Drenth et al. arXiv 2605.12203. PSD inertia networks: Deep Lagrangian Networks (Lutter et al., ICLR 2019)
Check every citation against the source before it goes into the paper.

## Code
- code/gpu_suite.py: training, evaluation and tracking for one system, batched over seeds
- code/run_kaggle.py: runs all systems over the available GPUs, restartable. `--smoke` is a quick test. RDT_SET=2 selects the second set of systems.
- code/report.py <results_dir>: tables and figures. It relabels `psd` as "Ours" when present.
- code/mujoco_envs.py, code/ext_envs.py, code/assets/: systems
- code/theory_check.py, code/identif_check.py: numerical checks of the theory (need analysis.py, lft_test.py)
- Tested with Python 3, torch 2.15, mujoco 4.1, numpy 2.5. matplotlib is needed for reports.
Use the CPU for smoke tests only. Full runs go to a GPU (Kaggle 2xT4). Arm7 took about 46 min per method there.

## Next steps
1. Adapters for the official RTE, Function Encoders and CAMEL code: same data, same metric, same splits, comparable tuning. Note that RTE* here also receives the true anchor output.
2. Run psd, lft and baselines with 5 seeds on all main and boundary systems, then apply the switch rule.
3. Arm7, free A: sd over seeds is 0.108 against about 0.035 for the baselines. One diverging seed is suspected, not confirmed. Check per-seed errors and the smallest singular value of P_lam.
4. Control: add RTE, and measure the error right after the dynamics change. With online inference all methods currently tie.
5. Mass x gravity: test whether a few paired tasks repair the failure.
6. Report new levels split into interpolation (+-0.4) and extrapolation (-0.6, +0.75), worst-tail error, and the oracle columns (exact sum; exact singles + learned A).

## Working rules
- Ask before starting long runs on the user's computer.
- If a result is bad, say so plainly. Do not pick systems after seeing results.
