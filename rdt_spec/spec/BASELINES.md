# Baselines: what to compare, why, and exactly how

Every method gets the same transitions, noise, normalization, split, minibatch budget and number of seeds. Report parameter counts (aim within 10% of psd_v2), updates and wall time. Tuning: at most two extra learning rates per external method, chosen on the axis-validation panel only (single changes, never combinations).

Notation: $x$ = features of $(q,v)$, $u$ = control, $\lambda$ = known descriptor, $y$ = normalized one-step acceleration.

## Pinned sources

| Repository | Commit inspected | License file |
|---|---|---|
| github.com/tyler-ingebrand/FEtransfer (host) | d1350280ea1a8cde1ba0c2ac22ef2b1b2e50f9c6 | none found |
| github.com/MB-29/CAMEL | 44ad224729316d5e85a3e3dd65da01e3189a7321 | none found |
| github.com/yixinw-lab/TaskExtrapolation | 6fe384665fb586bab73a7c04a52237df81d558c8 | none found |
| github.com/yuan-yin/CoDA (optional) | 17b73521394f2a5986e5418c32ad2965c97cd8c0 | present |

No license file means no default right to redistribute. Use locally, and release only our own files and patches unless the authors agree.

## Group A. Zero-shot, descriptor known. Main table. All required.

| ID | Question it answers | Definition |
|---|---|---|
| `same_sum` | Is the joint rule better than adding **the very same** learned singles? Rule used by CSA for dynamics, and the small-step limit of operator splitting. | $f_0+\sum_j(f_{\lambda_je_j}-f_0)$ from the **same checkpoint** as ours. No training. |
| `same_chain` | Does it matter that edits act jointly and not one after another? | `rdt_core.chain` on the same checkpoint. Average the error over all orders (at most 24, else 24 fixed random orders). Also report the best order chosen with test labels, marked **privileged**. |
| `add_quad` | Best additive regressor, trained directly | $f_0+\sum_j(\lambda_jb_j+\lambda_j^2c_j)$, all affine in $u$. Same trunk. |
| `ctx` | Plain conditioning | Host class `Oracle`: an MLP on $[x,u,\lambda]$. Run the host class unchanged, **and** a control-affine version $g_0(x,\lambda)+G(x,\lambda)u$ that shares our inductive bias. The affine one is the main-table entry. |
| `ctx_spd` | Is positive inertia alone enough? Stand-in for context-conditioned Lagrangian networks. | $f=H(q,\lambda)^{-1}g(x,u,\lambda)$, $H=LL^\top$ divided by its mean trace plus $10^{-3}I$, $g$ affine in $u$. Reference code: `CtxSpd` in `pilots/gpu_suite.py`. Call it a local proxy. Do not call it DeLaN. |
| `lft` | Is the positive structure useful? Linear fractional family. | Free $A_j(q)$. Already specified in METHOD.md. |
| `rte_adapt` | Relational transfer | See below. |
| `camel_phi` | Official CAMEL with known parameters | Train CAMEL, then call its `calibrate` with the training descriptors, and predict with the resulting linear map. Pass $[1,\lambda]$, not $\lambda$, because `calibrate` fits no intercept and the nominal task has $\lambda=0$. The result is affine in $\lambda$. |

### rte_adapt, precisely

The released `FuncExtrapWithDynamicDistances` takes the query, the true outputs of two reference tasks at that query, the first half of the target outputs, and two task distances. At zero-shot we have neither true reference outputs at a new query nor any target output. So the official script cannot run on this problem unchanged. Implement:

- Network: input $[x,u,\hat y_{a_1},\hat y_{a_2},\lambda_t-\lambda_{a_1},\lambda_t-\lambda_{a_2}]$. Same three-part MLP layout as the release (block1, block2, out), hidden width set by the parameter budget.
- Anchors: predictions $\hat y_a$ of a frozen model trained on single changes only. Use `ctx`. Training pairs draw target and anchors among the nominal and single-edit tasks. Never from combinations.
- At test: $a_1$ = nominal, $a_2$ = the single edit nearest to $\lambda_t$ in Euclidean distance. Break ties by factor order.
- Name it **RTE (adapted)** and list the changes in the appendix. A version with true simulator anchors goes to a separate privileged table. The archived `rte` was of that privileged kind, so its scores are not comparable.

## Group B. Descriptor unknown, n transitions from the target. Secondary table.

| ID | Source | Required changes |
|---|---|---|
| `fe` | Host, algorithm `FE`, package `FunctionEncoder==0.1.1` | Data adapter only. Report 100 basis functions and one smaller value picked on axis validation. |
| `maml` | Host, `MAML1` and `MAML5` | Data adapter. The internal rate table is keyed by dataset class, so add an entry for ours and tune it on axis validation. |
| `transformer` | Host, `Transformer` | Data adapter. The code asks for CUDA memory, so it needs a GPU. |
| `camel` | Official repository | The release assumes scalar targets in `adapt_task_model` (`view(-1)`). Give each output its own block of $V$ with a **shared** task vector $w$: $\hat y=c(x,u)+V(x,u)w$, $V\in\mathbb R^{d\times r}$. Solve the least squares over all $nd$ residuals with their ridge. Try $r=k$ and $r=2k$. Add a parity test: $d=1$ must reproduce the release. |
| `split_search` | Our adaptation of Serrano et al. No released code was found. | Dictionary = our frozen single-edit residuals at the training levels. Beam search (width 8, length at most 5, stop when improvement is below 5%) over sums of residuals, scored on the $n$ context transitions. This is the one-step limit of splitting. Name it **splitting search (adapted)**. |
| `span` | Local ridge proxy | Keep it under this name only. Never call it Function Encoder. |
| `coda` | Official CoDA | Optional. Only if Groups A and B above are complete. |

All our heads also run here with the Gauss-Newton inference in `starter/gn.py`.

## Group C. Control. Only after tracking is fixed.

`oracle` (simulator), psd_v2 or the selected head, `lft`, `add_quad`, `ctx`, `ctx_spd`. `rte_adapt` is affine in $u$ only if its head is made so. Otherwise omit it and say so.

## Host repository traps (all verified by running the code)

1. **`MujoCoAntDataset.sample()` uses only the first 10 tasks.** It draws indices with `torch.randint(0, self.n_functions, ...)`, where `n_functions` is the batch size 10, not the number of stored tasks. With 50 stored tasks, 500 batches only returned tasks 0 to 9. Our dataset class must draw from all stored tasks. Add a test.
2. The README pins `FunctionEncoder==0.1.0`. That version rejects the `optimizer` argument used here. The GitHub main version rejects `n_functions`. **0.1.1 works.**
3. The `.pt` format holds `example_xs, example_ys, xs, ys, hidden_params`. The host predicts the next state. **We predict normalized acceleration.** Convert at export and keep the scales with the data.
4. We have only $1+4k$ training tasks (17 to 21), against 10,000 in the host's Ant data. Few-task training can hurt meta-learners. Say so in the paper. Do not add combination tasks to help them, except in experiment E4 where every method gets them.
5. `learn2learn`, needed by CAMEL's MAML, failed to build on Python 3.12 with our setup. Use the host's MAML instead.
