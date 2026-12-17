# Engineering checklist and research decisions

## What Claude should deliver

- The host repository is FEtransfer (see CLAUDE.md). Keep its training entry point and baselines working. Put our code in a new top-level package `rdt/`, importable and tested.
- Importable environment, data, model, inference, evaluation, controller, reporting and experiment modules. No training on import. Versioned configuration and a single documented Kaggle notebook for smoke, fit, dev selection, test and reports. Keep legacy asset bytes and check model parameter order at startup.
- A structured per-task table with run ID, split, method, information track, system, seed, task ID, full ordered descriptor, edit count, level stratum, weight, context size, mode, panel hash, number of queries, RMSE, descriptor MAE where defined, status, checkpoint hash and config hash. Store diagnostics in a companion table, keyed to these records. Retain episode IDs and per-step traces for the controller.
- Code, CLI examples, dependency lock, CPU and GPU smoke logs, unit tests, resume test and missing-comparison list. Provide raw records along with generated tables. Never infer the number of context points from table order.

## Legacy findings and required regressions

| Location in archive/code | Observed risk | Required regression |
|---|---|---|
| gpu_suite.py, LFT.parts and Psd | Exact class checks route subclasses incorrectly. A free head is created then replaced. | Use standalone modules with explicit parts. Compare fixed inputs, gradients and model counts. No unused free head in PSD. |
| gpu_suite.py, seed setup | The first seed and batched RNG order affect every fit. | Key each RNG by immutable run seed, role and purpose. Match raw data, minibatches and initial weights for a seed run alone, reordered, and resumed. Use tolerances for different batched GEMMs. |
| gpu_suite.py, okE and err | True outcomes above ten nominal SD are dropped. An empty mask could report zero. | Score every predefined finite query. Reject invalid simulation panels for all methods before scoring. Model failures are recorded. Check an extreme synthetic label and an empty input. |
| gpu_suite.py, mg and mxg | The first two positions are assumed to be masses. | Test named tags for every support of Quad3D. Publish the whole gravity panel. |
| gpu_suite.py, pick and idT | Replay IDs are renumbered after screening. Noise depends on batch shape. | Intentionally reorder candidates and check descriptor, desired trajectory, noise and initial state hashes across all methods and gains. |
| gpu_suite.py, Rte | Matched panels and clean true anchor outputs provide extra information. | Test that primary evaluation can run with simulator access disabled after datasets are constructed. Isolate privileged diagnostics. |
| gpu_suite.py, infer | Finite differences with a clipped score and an inconsistent update. | Compare PSD analytic Jacobian against central differences and autodiff. Verify that padded transitions do not affect solutions, and log rejected steps. |
| gpu_suite.py, xsum | Exact sum is only exported if lft runs. | Compute target diagnostics independently of method order. Require same-head reconstruction within FP64 tolerance. |
| run_kaggle.py | Environment-only .done flags allow stale reuse. Smoke removes its output tree. | Use fresh scoped paths. Test changes of method, split, seed or config. Never recursively delete user output. Resume optimizer, scheduler, data cursor, RNG, scaler and weights atomically. |
| report.py | Auto-renaming and intersection of incomplete pairs can hide missing results. | Keep canonical IDs. Load the frozen choice. Reject duplicates or incomplete panels and mark failed runs. Test mixed runs and missing files. |

## Compute and sequencing

Start one worker per GPU, two workers total, with Arm7 occupying its own device. Avoid replicating the entire context cross-product. Cache source panels and stream query chunks. Start with one or two seeds per chunk on Arm7 and measure peak memory. If splitting batches for memory, preserve the effective per-seed optimizer update, clipping and scheduler. Measure throughput before increasing concurrency. Run one small CPU and GPU parity case including a saved checkpoint and resumption before using full budgets.

| Stage | Data and comparison | Decision |
|---|---|---|
| 1. Correctness | Reference checks, new unit tests, end-to-end smoke, paired IDs | Any protocol or numerical failure blocks official reporting. |
| 2. Operator | Four systems, five seeds, three heads, dev CSV | Freeze a single primary model using the two-stage gate. Keep all heads in test. |
| 3. Mechanism | Same-head sum, same-head chain, add_quad, ctx, ctx_spd, exact sum and exact singles + operator | If only singles fit improves, restrict the claim. If operator improvements persist across systems, report effect sizes and exceptions. |
| 4. External validity | RTE matched track, FE and CAMEL when applicable, boundary panels | State information differences and model mismatch. Account for losses including Arm7. |
| 5. Downstream | Context sizes and two tracking modes | Report separately. Null effects remain valid negative evidence. |

If the compute budget contracts, cut optional new systems, paired-repair experiments and extra hyperparameter sweeps first. Keep the four systems, all five seeds, the simple comparators and the interaction ablation. An incomplete official comparison remains explicitly incomplete.
