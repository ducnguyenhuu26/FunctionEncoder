# Novelty check, 17 December 2026

Based on abstracts, arXiv pages and automatic summaries of full texts. Items marked (read) were checked beyond the abstract. **Open every paper and confirm its statements before citing it.** This is a targeted search, not an exhaustive review.

## Verdict

"Train on single changes, test on combinations" is **not new**. Do not claim it. What we did not find in prior work is the combination of these three points:

1. Factors that multiply the acceleration (mass, inertia, armature), so that effects do **not** add, not even in an instant of time.
2. A condition stating **when** single changes determine a joint change in this non-additive case, with an explicit ambiguity when they do not.
3. A learned joint solve with **no order** and a bounded inverse, separated from fit quality by comparing composition rules on one checkpoint.

## Closest work

| Work | What it already does | What separates us |
|---|---|---|
| **Serrano et al., Test-time Generalization for Physics through Neural Operator Splitting**, ICML 2026, PMLR 306, [2602.00884](https://arxiv.org/abs/2602.00884) (read) | Trains each physical phenomenon alone, tests unseen combinations of PDE terms. Searches over compositions with Lie or Strang splitting. | **Closest empirical work.** Needs an observed target trajectory to search. Splitting targets a sum of vector fields (THEORY section 6). Terms multiplying the time derivative are not addressed. No identification theory. |
| **Kekic et al., Learning Joint Interventional Effects from Single-Variable Interventions in Additive Models**, ICML 2025, PMLR 267, [2506.04945](https://arxiv.org/abs/2506.04945) | Shows that joint effects are not identified from single interventions in general, and that they are under an additive outcome model. | **Closest theory.** Additive outcome, causal setting with confounding. Ours is a non-additive implicit model with a necessary and sufficient span condition. Cite it next to our counterexample: the general impossibility message is theirs too. |
| **Hang and Cai, Compositional Shift Algebra**, [2609.13651](https://arxiv.org/abs/2609.13651) (read) | Robot shifts learned one at a time, tested on mixtures. Additive generators, affine one-step residual for dynamics. | Their rule is the Sum rule for dynamics. They report that order matters for action delay. No theorem. |
| **Pokel and Grewe, Vector Networks**, [2605.28007](https://arxiv.org/abs/2605.28007) (read) | Trains on single-force n-body systems, tests several forces at once. | Forces superpose linearly at each instant, so the instantaneous target is additive. |
| **Yi, Wang and Dong, Compositional Embodied World Models via Implicit Coupling**, [2612.07233](https://arxiv.org/abs/2612.07233) (read) | Composes separately trained robot and payload models with a linear implicit solve. | Composes **entities** through a contact wrench, not parameter edits of one system. No identification theory. **Avoid "implicit coupling" in our title.** |
| **von Kugelgen et al., Extrapolation Guarantees for Perturbation Modeling**, [2504.18522](https://arxiv.org/abs/2504.18522) | Extrapolation guarantees when perturbations add in a latent space. | Additive in latent space. Ours is not additive in any fixed output coordinates. Cite for identification. |
| **Ousherovitch and Wang, Learning to Extrapolate to New Tasks (RTE)**, ICML 2026, [2605.30132](https://arxiv.org/abs/2605.30132) (code read) | Relates a target task to reference tasks. | No dynamics or control experiment. Released code consumes true reference outputs at the query and part of the target output. |
| Yan et al., Scaling to Adapt, [2611.38657](https://arxiv.org/abs/2611.38657) | In-context adaptation, evaluated on unseen combinations of familiar mechanisms. | Visual world models, needs context. We could not confirm that training used single changes only. |
| Drenth et al., [2605.12203](https://arxiv.org/abs/2605.12203) | Learns linear fractional parameter-varying models. | The fractional form is **not ours**. Free A is a member of this family. |
| DeLaN, Lutter et al., ICLR 2019, [1907.04490](https://arxiv.org/abs/1907.04490), and context-conditioned variants such as BoBDeLaN, [2611.21209](https://arxiv.org/abs/2611.21209) | Positive definite learned inertia, with latent context. | Positivity is **not ours**. These condition on context. They do not decompose inertia by edit and do not study single-to-joint transfer. Compared through `ctx_spd`. |

## Allowed wording

- "Prior work composes separately observed physical effects by summation or splitting. We study edits whose effects do not add."
- "We give a necessary and sufficient condition for a local class of implicit linear models." Always with the class and the slack condition.

## Forbidden wording

- "First to generalize from single to combined dynamics changes."
- "We introduce a rational / fractional / positive definite dynamics model."
- "Our theorem guarantees that the trained network extrapolates."

## Title candidates

1. When Do Single Dynamics Changes Determine Their Combination?
2. Changes That Do Not Add: Learning Combined Dynamics from Single Edits
