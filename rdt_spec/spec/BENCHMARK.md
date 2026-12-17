# Benchmark and experiments

## Systems (fixed)

| Role | Systems | Why |
|---|---|---|
| **Main** | Quad3D_fixg, ArmPayload_fixg, AUV, Arm7 | Declared before the five-seed run. Floating base, fully actuated arm, fluid forces, seven joints. All are reported, wins and losses. |
| **Boundary** | Swimmer, Quad3D and ArmPayload with gravity | Theory or physics says the law can fail. |
| **Appendix** | Reacher_free, IDP_free, CartPole, PowerGrid | Standard tasks, underactuated tasks, and one system outside mechanics. |
| Excluded | Hopper, Walker2d, Ant, HalfCheetah, Humanoid | Contact changes the effective equations. Say so in the limitations. |

Training levels −0.5, −0.25, 0.25, 0.5. New levels −0.6, −0.4, 0.4, 0.75. Fixed target list in `main_new.csv`. Five seeds.

## The story the experiments must tell

1. Effects of dynamics changes do not add (E2, first curve).
2. Singles can still determine the combination. Theory says when (E3).
3. Where it says yes, a joint solve learned from singles works zero-shot (E1, E2).
4. Seeing combinations is an expensive substitute (E4).
5. Where the law breaks, we show it and repair it (E5).
6. It matters downstream (E6, E7).

## Experiments

### E1. Zero-shot on unseen combinations (P0, Table 1)
All Group A baselines, four main systems, targets with 3 or 4 edits at new levels. Protocol, weights and gate in PROTOCOL.md. Report interpolation, mixed and extrapolation strata separately.

### E2. Same network, three composition rules (P0, Figure 2, the key figure)
Error against the number of simultaneous edits, from 1 to $k$, for joint, chain and sum on **one checkpoint**. At one edit the three curves coincide by construction. Any gap after that is caused by the composition rule. Use 32 fixed targets per edit count, or all combinations if fewer. Costs no training.
**Claim allowed if** joint beats both others with a paired 95% interval excluding 0 on at least 3 of 4 systems.

### E3. The theory as a switch (P0, Figure 3)
Train with one level (+0.5), two (±0.5) and four levels per factor, **with the same total number of labelled transitions**. Evaluate combinations at +0.5 only, a level every model has seen. So failure cannot be blamed on severity. Theory: with one level $U_j=\{0\}$ and combinations are ambiguous. With two levels and rich probes they are determined.
Plot single-edit error next to combination error. The expected signature is **equal single-edit error, very different combination error**. Run psd_v2 and lft on Quad3D and ArmPayload first, then the rest.
Second panel, exact and training-free: `pilots/cover.py`. Reduce the richness of probing (number of actuators excited at one velocity) and plot contrast rank against error.
Caution: ambiguity means that some compatible model fails. A trained network may still do well by its implicit bias. Report what happens.

### E4. What are combinations worth? (P0, Figure 4)
Give `ctx` and `ctx_spd` extra labelled transitions from $M\in\{0,4,16,64\}$ random combination tasks at training levels, for a fixed extra budget of $4N$ transitions. Our model gets none. Test combinations must not appear among them. Plot error against $M$ with ours as a horizontal line. Report where, if anywhere, the curves cross. If they cross early, say so.
Also give ours the same extra data in one additional curve, for fairness.

### E5. Where the law breaks, and the repair (P1, Figure 5)
Quad3D with gravity. Mass times gravity is a product that no single change shows. Compare targets with and without the pair (`mass_only`, `gravity`). Tag by **factor name**. `inertia_only` is not mass.
Repair: add one numerator term $\lambda_m\lambda_g\,b_{mg}(x,u)$ and train on $r\in\{0,1,2,4\}$ pair tasks. In exact dynamics one pair is enough: relative error on four unseen pairs falls from 0.62 to rounding level (`pilots/pair_check.py`, `evidence/pair.txt`). With a trained network this is untested. Also run the repair term on fixed-gravity data as a negative control.
Add Swimmer as a case without a simple repair.

### E6. Long rollouts (P1, Figure 6)
Open-loop prediction for 1, 5, 10, 25 and 50 steps on E1 targets with the same control sequence. Report normalized state error and the fraction of rollouts that diverge, for ours, `same_sum`, `same_chain`, `ctx`, `ctx_spd`. Keep diverged runs in the count.

### E7. Control (P1, Table 3)
Torque tracking on ArmPayload and Arm7, known descriptor, gains 2, 5, 15. Fix the replay bug first (PROTOCOL.md). Then the switch test: dynamics change at step 100 and we measure the first 10 and 50 steps. This answers "why not just adapt online?".

### E8. Few transitions, unknown descriptor (P1, Table 2)
Group B, $n\in\{3,5,10,20\}$.

### E9. Wrong descriptor (P2)
Give every zero-shot method $\tilde\lambda=\lambda+\epsilon$, uniform error of ±0.05, ±0.1 and ±0.2. Find where inferring from five transitions becomes better than trusting the label.

## Compute order

| Step | Runs | Gate |
|---|---|---|
| 1 | Smoke on CPU, then one seed of Quad3D on GPU to **measure** time | Extrapolate the total before launching. Arm7 took about 46 minutes per method for five seeds on a T4 in an earlier run. |
| 2 | psd_v2, psd_v1, lft, on 4 systems, 5 seeds | Two-stage gate on dev |
| 3 | E1 training of add_quad, ctx, ctx_spd, rte_adapt, camel. E2 from checkpoints. | Draft Table 1 and Figure 2 |
| 4 | E3 and E4 on Quad3D and ArmPayload | Figures 3 and 4 |
| 5 | E5, E6, E8, then E7 | |
| 6 | Appendix systems, E9 | Cut these first if time is short |

Target dates: steps 1 to 3 by 28 December, steps 4 and 5 by 8 January, writing from 2 January, abstract on 14 January, full paper on 22 January 2027 (AoE).

## What each outcome means

| Result | Paper consequence |
|---|---|
| Joint beats sum and chain, and beats ctx and ctx_spd on 3 or 4 systems | Full claim |
| Joint beats sum, but ctx_spd is equal | Claim theory and data efficiency (E3, E4). Drop the architecture claim. |
| Joint is not better than sum on the same checkpoint | No mechanism claim. Stop and tell the user before doing anything else. |
| Arm7 still loses to a baseline | Report it in the main table and discuss it |
