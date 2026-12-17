# RDT: implementation brief for ICML 2027

Package version review-3, 17 December 2026. This file supersedes everything in `archive/`.
Talk to the user in Vietnamese, briefly. Write paper material in English. Deadlines: abstract 14 Jan 2027, paper 22 Jan 2027 (AoE).

## The question
Each dynamics is a task. Train on the reference and on tasks that change **one** physical factor. Predict tasks that change **several** at once, at new severities, with no target data.

## The method (locked, see spec/METHOD.md)
$(D+\sum_j\lambda_jD_j(q))f=D(f_0+\sum_j\lambda_jb_j)$, all $D_i\succeq0$, $D=\sum_iD_i$. ID `psd_v2`, floor 0.001. `psd_v1` and `lft` are run beside it and a fixed two-stage rule picks one for the paper. Do not redesign. Do not add heads.

## Host repository
Work inside a clone of **github.com/tyler-ingebrand/FEtransfer** at commit d1350280, on a branch named `rdt`. Reuse its training entry point and its FE, MAML, Transformer and Oracle baselines. Add our code as a new package `rdt/`. Put this bundle in `rdt_spec/` and the other repositories in `external/` (git-ignored). Install `FunctionEncoder==0.1.1`, not 0.1.0. Read "Host repository traps" in spec/BASELINES.md before writing the data adapter.

## Read in this order
1. spec/METHOD.md and starter/ (executable definitions)
2. spec/BENCHMARK.md (systems, experiments E1 to E9, order, stop rules)
3. spec/BASELINES.md (what to implement, exact inputs, pinned commits)
4. spec/PROTOCOL.md and spec/plan.json (data, splits, statistics)
5. spec/ACCEPTANCE.md (known bugs in the archive, required tests)
6. spec/THEORY.md, spec/NOVELTY.md (claims and their limits)
7. evidence/pilots.md (exploratory numbers, never for the paper)

If two files disagree: METHOD, then BASELINES, then BENCHMARK, then PROTOCOL, then ACCEPTANCE. Tell the user about the conflict.

## Working order
1. Run the checks below. Then propose a short plan and **wait for approval**.
2. Data adapter, heads, E1 evaluation, E2. Tests. CPU smoke.
3. One GPU seed to measure time. Report the estimated total. Wait for approval.
4. Development runs, gate, freeze. Then test metrics.
5. Baselines, then E3 to E9 in the order of BENCHMARK.md.

```bash
pip install -r requirements-checks.txt
python checks/protocol.py
python checks/check_math.py
python checks/check_gn.py
python checks/smoke.py
```

## Rules
- Never train on combinations, except in E4 and E5 where the spec says so.
- Never drop a seed, a system or a failed run. Never pick systems after seeing results.
- Test metrics stay closed until selection is frozen.
- Official code and local proxies have different names. An adapted method is called adapted.
- Historical tracking and gravity tables are invalid (replay and tagging bugs). Do not quote them.
- No invented numbers or citations. Open each paper before citing it.
- If `same_sum` matches the joint solve, stop and tell the user.

## Folders
`spec/` specification, `starter/` reference operations, `checks/` runnable checks, `evidence/` their logs, `pilots/` throwaway pilot code, `archive/` untouched history.
