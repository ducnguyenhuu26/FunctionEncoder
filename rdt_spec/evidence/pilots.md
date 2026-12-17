# CPU pilots, 17 December 2026

**Exploratory.** Two seeds (0 and 1), short training, historical code and evaluation in `pilots/`, including its known flaws (10-sigma filter). These runs shaped the plan, so they can never be reported as confirmation. Seeds 41 to 45 are reserved for the official run. Values are normalized RMSE, lower is better. In `pilots/`, `psd` means psd_v1, `psd2` means psd_v2, `cspd` means ctx_spd.

## Heads, zero-shot at new levels
| System | Updates | lft | psd_v1 | psd_v2, floor 0.01 | psd_v2, smaller floor |
|---|---|---|---|---|---|
| Quad3D_fixg | 6000 | 0.0516 | 0.0262 | 0.0273 | 0.0265 (floor 1e-4) |
| Arm7 | 9000 | 0.2429 | 0.2162 | 0.2157 | not run |
| Swimmer | 7000 | 0.1014 | 0.0543 | 0.0506 | not run |
| CartPole | 5000 | 0.0317 | 0.0187 | 0.0344 | 0.0249 (1e-3), 0.0243 (1e-4) |
| AUV | 7000 | 0.0763 | 0.0694 | not run | not run |

The chosen floor 1e-3 was itself tested only on CartPole, and on Quad3D with two training levels (below).

## E2: same psd_v1 checkpoint, three rules (`rules.py`, 400 queries, 12 to 16 targets per count)
| System | Edits | Joint | Sum | Chain |
|---|---|---|---|---|
| Quad3D_fixg | 1 | 0.018 | 0.018 | 0.018 |
| | 2 | 0.018 | 0.053 | 0.036 |
| | 3 | 0.025 | 0.305 | 0.171 |
| | 4 | 0.035 | 0.509 | 0.422 |
| AUV | 3 | 0.061 | 0.149 | 0.107 |
| | 5 | 0.071 | 0.330 | 0.255 |
| Arm7 | 3 | 0.160 | 0.214 | 0.186 |
| | 5 | 0.224 | 0.349 | 0.273 |

## E3: number of training levels, Quad3D_fixg, psd_v2 floor 1e-3, 6000 updates
| Levels | Single-edit error | Combinations at training levels | New levels |
|---|---|---|---|
| +0.5 only | 0.0178 | 0.1216 | 0.4656 |
| -0.5, +0.5 | 0.0173 | 0.0264 | 0.0285 |

Not matched in number of labels, and "training levels" differs between the two rows. The official design fixes both.

## E4: extra combination tasks for a conditioned baseline, Quad3D_fixg, new levels
| M | 0 | 4 | 16 | 64 |
|---|---|---|---|---|
| ctx | 0.2351 | 0.1488 | 0.1190 | 0.0833 |

psd_v2 without any combination: 0.0273. Extra tasks were drawn at random. Their supports may coincide with test supports, at different levels.

## ctx_spd, zero-shot at new levels
Quad3D_fixg 0.2274, against ctx 0.2351 and psd_v2 0.0273. AUV 0.1774, against psd_v1 0.0694. Not tuned.

## Not piloted
E5 repair, E6, E7 switch, E9, every external baseline on our data.
