# Experimental protocol | freeze before GPU runs

## Main estimand

The archive trained only on level zero and the four nonzero levels of one factor at a time. Retain those levels, reference sampling and the original budget of two nominal blocks plus one block per nonzero axis task, each of size N. Noise has SD 0.05 in normalized units on training labels and observed context. Use clean held-out query labels. Keep identical noise realizations and data for all competitors within an information track. Sample separate short reference trajectories for train, tuning, development, test and context with distinct RNG keys independent of method order. Save configuration, seed, stream purpose and query IDs. Use one common 500-input held-out reference panel per split, system and seed across all primary descriptors. The results concern reference-state prediction, with target visitation evaluated separately through control.

- Use the four main environment IDs from plan.json. The input file main_new.csv enumerates dev and test descriptors. The same trained checkpoints from five fresh seeds are reused across the two splits for compute efficiency. Train once, evaluate dev, record selection and the checkpoint hashes, then evaluate test. These are distinct task/trajectory panels with shared fitted models. Intervals do not measure uncertainty over the choice of panel. Reserve a separate axis-validation panel for any routine hyperparameter tuning. Use the declared defaults for RDT. For external baselines start with upstream defaults, allow at most two additional learning-rate choices on axis validation, and record compute.
- At each of 3 and 4 edits, split the grid into all-interpolation (absolute level 0.4), all-extrapolation (−0.6 or +0.75) and mixed. Evaluate 8, 8 and 16 respectively per split. Task IDs never repeat within a system across dev and test. The design oversamples pure cases. Use the supplied weights for the aggregate. Within an edit count c the three masses are $2^{-c},2^{-c},1-2^{1-c}$, with equal weighting of 3 and 4 edits. Within a stratum average uniformly. This preserves the population weighting of uniform NEW draws. It changes the realized sample and the old outcome filter, so historical scores cannot be merged.
- For each task compute $\sqrt{\sum_{i,r}(\hat y_{ir}-y_{ir})^2/(500d)}$. Average task RMSE with the manifest weights per seed, then report mean, sample SD, and all five seed values. Report strata separately, the weighted mean of the worst 10% of task error mass per seed (split a boundary weight if needed), and the worst seed. Give task-level oracle diagnostics on the same panel. Secondary tests include single-axis fit, 2 edits, seen levels and the boundary environments. For those use independent keyed streams, 30 uniform tasks per edit count per regime and seed as in the archive. They never decide the head.
- The secondary boundary panel includes Swimmer, Circuit, Quad3D and ArmPayload with gravity variable in the last two. Report **all** boundary tasks and separately mass times gravity and its complement where meaningful. Use named factors. A mass edit is mass_only, root_mass or limb_mass. Inertia_only does not count. A gravity and mass product can break the affine premise, though cancellations can occur. Paired training with those factors is a separate exploratory experiment and must not enter the single-only tables. Reacher_free and IDP_free can follow core runs. The other archived appendix systems are optional. Do not retrospectively replace Arm7.

## Selection and uncertainty

This is a prospective revision made before any GPU run. The two-of-four rule is kept and applied twice on the development panel. **Stage 1:** psd_v2 against psd_v1. If psd_v2 loses on two or more systems, psd_v1 becomes the survivor. **Stage 2:** the survivor against lft. If it loses on two or more systems, lft is selected. For each duel and system form five paired seed differences, candidate RMSE **minus** rival RMSE, using the weighted primary score. Enumerate all $5^5$ ordered bootstrap draws and take linear-interpolated 2.5 and 97.5 percentiles. A loss requires the lower endpoint strictly above zero. Retaining a head is not evidence of equivalence or of a win. All duels are exported. This is not an external preregistration or a confirmatory significance test.

Export only three heads in DEV.csv, with exactly 3,840 rows plus header and the following fields.

~~~text
split,env,seed,method,task_id,mode,status,n_query,rmse
~~~

Use dev, canonical system ID, one of the five seeds, method ID, supplied task ID, zero, ok, 500 and a finite nonnegative number. Run from the package root.

~~~bash
python checks/protocol.py gate DEV.csv > selection.json
~~~

Freeze plan, manifest, data hashes, exact code revision, fit hashes and selection together before test metrics are accessible. The gate rejects missing, failed, duplicate or extra cells. A failed run remains visible. Investigate implementation or numerical failure before locking. Any changed protocol must be versioned and all affected comparisons rerun. No seed deletion or winner by default on incomplete data.

On test publish all heads and paired contrasts with each prespecified comparator. The primary mechanism comparison uses same-head sum. The primary independent simple baseline is add_quad. Give paired seed intervals, all raw differences and leave-one-seed-out sensitivity. With five seeds intervals are descriptive and can be unstable. Avoid post-hoc confidence intervals against the best observed method. Do not treat queries as independent replications.

## Interaction and falsification

For each checkpoint and each target use $a=f_0+\sum_j d_j$, $d_j=f_{\lambda_j e_j}-f_0$ and the exact model identity

$$
\hat f_\lambda=a-M_\lambda^{-1}\sum_j\lambda_jD_j\sum_{i\ne j}d_i .
$$

For free A use $M=P,D_j=A_j$. For predicted singles the recomposed value must match the full solve. Save four columns separately.

| Column | Inputs | Question |
|---|---|---|
| Full | Learned head | Does end-to-end error improve? |
| Same-head sum | Its own predicted nominal and singles, no interaction | Does composition help after controlling for learned single responses? |
| Exact sum | Simulator nominal and target-level singles | How large is the physical interaction? |
| Exact singles + learned operator | Same exact inputs plus learned correction | Does the estimated interaction improve the exact additive rule? |

The last two are privileged diagnostics. Neither is an upper bound. Report signs and magnitudes of both paired gains. If Full improves but the oracle comparison worsens, test error cancellation and limit the mechanism claim. If tail behavior improves alone, restrict claims to stability. For Arm7 report each seed's error, minimum singular value of P, condition numbers of D and M where applicable, weighted tail, and the above gains. Inspect correlations without declaring a cause.

## Baseline information budgets

1. In the primary unpaired track every learner trains on the same labeled tuples. At zero-shot evaluation it has the query input and known target descriptor. No true anchor is available. Include add_linear, add_quad, ctx, free A and both PSD heads. A relational implementation requiring matched data must use a clearly marked training-only reconstruction or a separately matched track.
2. For the paired comparison, use N shared input tuples at every source task and a separate N reference tuples. Every learner receives this same panel and label count. Use fixed observation noise on anchors as on all labels. Report N unique matched inputs and the extra reference block. Supply predicted anchors from a common reference-only predictor for deployable relational evaluation, counting its cost. A true simulator anchor belongs exclusively to a privileged table, clearly marked even when it strengthens the rival. No evaluation at an unseen factor value can supply an ordinary anchor. Name local implementations as proxies.
3. Baseline definitions, adapters and information budgets are in `spec/BASELINES.md`, which takes precedence over this list. Evaluate native Function Encoders and CAMEL with equal target context. Include a zero-shot entry only if a source-trained descriptor map exists and is documented as an adaptation. Keep Span as a separate ridge baseline. Record upstream revision, licensing, modifications and a parity check. If a dependency is unavailable, report the gap instead of silently changing the method.

## Control on ArmPayload_fixg and Arm7

First reproduce the legacy known-target setting with 12 episodes per seed, 400 steps and gains 2, 5 and 15. Preserve the full candidate tuple containing seed, original candidate ID, descriptor, trajectory coefficients, initial state and time grid. Screen at gain 2 using the oracle and saturation below 2%. Replay the exact tuple for all methods and gains. Save the candidate panel, selected fraction and saturation at every gain. If fewer than 12 qualify, report the count and the unscreened panel, never silently fill with rejected cases. Compare all methods on the same episodes. Use the same constrained or clipped control solver and regularization, including a shared numerical floor.

Secondary switch test uses the same trajectories with nominal dynamics for steps 0–99, a single change to the target at step 100, and continuation through step 399. Report a known-descriptor track and a separate known-switch-time, unknown-descriptor track. Reset the latter's history at the switch, update every ten completed transitions with at most 100 recent observations and the same observation noise for all methods. No future data. Report position RMS over the first 10 and 50 post-switch steps, the rest and the full episode, saturation and failure rate. Flag nonfinite actions or states before any sanitization. Retain failed episodes with the archived capped score of 5 rad alongside uncapped valid-run scores. Include oracle, add_quad, ctx, lft and psd_v2. For a nonlinear relational control map use a documented local control Jacobian or a common nonlinear controller for all competitors. State any missing control baseline. This experiment is tracking under specified feedback, with no policy-return claim.
