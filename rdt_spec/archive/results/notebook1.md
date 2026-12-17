# Notebook 1: 5 seeds, Kaggle 2xT4, 16 Dec 2026

**"Free A" below is the `lft` method (unconstrained A_j), which is now the ABLATION. The main method `psd` has not been run at this scale.**
Values: mean (sd over 5 seeds) normalised RMSE, lower is better. CI: best baseline minus free A, paired 95% bootstrap; positive favours us.
Targets change at least 3 factors. "New levels" are -0.6, -0.4, +0.4, +0.75. RTE* and Span are our re-implementations, not official code.
The n of the n-shot tables was inferred from the order in which the tables were sent, and n=20 agrees with the run log.

## Single changes (fit check)
| System | Free A | Additive (A=0) | Context | A(q,v) | CI |
|---|---|---|---|---|---|
| Quad3D | 0.012 (0.002) | 0.026 (0.001) | 0.013 (0.002) | 0.013 (0.002) | Context [0.000, 0.001] |
| ArmPayload | 0.018 (0.002) | 0.019 (0.003) | 0.017 (0.002) | 0.019 (0.003) | Context [-0.002, -0.000] |
| AUV | 0.031 (0.003) | 0.035 (0.004) | 0.031 (0.003) | 0.031 (0.004) | Context [-0.002, 0.001] |
| Arm7 | 0.058 (0.005) | 0.061 (0.005) | 0.056 (0.005) | 0.058 (0.004) | Context [-0.003, -0.000] |
| Swimmer (boundary) | 0.011 (0.001) | 0.014 (0.001) | 0.011 (0.001) | 0.011 (0.001) | Context [-0.000, 0.000] |
| Quad3D + gravity change | 0.012 (0.002) | 0.022 (0.001) | 0.012 (0.002) | 0.012 (0.002) | Context [0.000, 0.001] |
| ArmPayload + gravity change | 0.018 (0.005) | 0.019 (0.004) | 0.017 (0.003) | 0.018 (0.005) | Context [-0.004, -0.000] |

## Zero-shot, seen levels
| System | Free A | Additive | Context | RTE* | A(q,v) | CI |
|---|---|---|---|---|---|---|
| Quad3D | 0.021 (0.002) | 0.176 (0.014) | 0.139 (0.023) | 0.127 (0.016) | 0.022 (0.002) | RTE* [0.087, 0.126] |
| ArmPayload | 0.044 (0.003) | 0.074 (0.002) | 0.074 (0.007) | 0.056 (0.004) | 0.046 (0.003) | RTE* [0.007, 0.019] |
| AUV | 0.045 (0.006) | 0.111 (0.007) | 0.099 (0.014) | 0.091 (0.013) | 0.045 (0.007) | RTE* [0.038, 0.056] |
| Arm7 | 0.102 (0.013) | 0.126 (0.017) | 0.108 (0.008) | 0.090 (0.009) | 0.102 (0.014) | RTE* [-0.021, -0.003] |
| Swimmer (boundary) | 0.051 (0.016) | 0.102 (0.012) | 0.048 (0.009) | 0.074 (0.013) | 0.051 (0.016) | Context [-0.012, 0.005] |
| Quad3D + gravity change | 0.020 (0.004) | 0.149 (0.033) | 0.151 (0.038) | 0.098 (0.017) | 0.021 (0.004) | RTE* [0.057, 0.101] |
| ArmPayload + gravity change | 0.040 (0.003) | 0.061 (0.003) | 0.065 (0.009) | 0.044 (0.005) | 0.041 (0.003) | RTE* [-0.001, 0.011] |

## Zero-shot, new levels (headline table)
| System | Free A | Additive | Context | RTE* | A(q,v) | CI |
|---|---|---|---|---|---|---|
| Quad3D | 0.036 (0.003) | 0.409 (0.019) | 0.262 (0.045) | 0.287 (0.054) | 0.038 (0.003) | Context [0.185, 0.270] |
| ArmPayload | 0.076 (0.006) | 0.146 (0.007) | 0.136 (0.008) | 0.107 (0.008) | 0.079 (0.006) | RTE* [0.024, 0.041] |
| AUV | 0.074 (0.011) | 0.248 (0.031) | 0.254 (0.031) | 0.182 (0.037) | 0.072 (0.010) | RTE* [0.084, 0.145] |
| Arm7 | 0.223 (0.108) | 0.237 (0.035) | 0.199 (0.033) | 0.197 (0.037) | 0.227 (0.113) | RTE* [-0.127, 0.031] |
| Swimmer (boundary) | 0.139 (0.053) | 0.224 (0.028) | 0.102 (0.016) | 0.161 (0.015) | 0.140 (0.054) | Context [-0.079, -0.005] |
| Quad3D + gravity change | 0.028 (0.004) | 0.263 (0.044) | 0.258 (0.071) | 0.177 (0.018) | 0.029 (0.004) | RTE* [0.115, 0.188] |
| ArmPayload + gravity change | 0.067 (0.012) | 0.128 (0.022) | 0.126 (0.018) | 0.090 (0.015) | 0.070 (0.012) | RTE* [0.012, 0.036] |

## Unknown target, n transitions, new levels: free A / best baseline, CI
| System | n=3 | n=5 | n=10 | n=20 |
|---|---|---|---|---|
| Quad3D | 0.045 / 0.055 Span [0.005, 0.017] | 0.039 / 0.049 Span [0.005, 0.015] | 0.035 / 0.044 Span [0.005, 0.015] | 0.032 / 0.041 Span [0.005, 0.015] |
| ArmPayload | 0.092 / 0.092 Span [-0.005, 0.005] | 0.077 / 0.076 Span [-0.005, 0.004] | 0.066 / 0.063 Span [-0.007, 0.002] | 0.061 / 0.058 Span [-0.007, 0.000] |
| AUV | 0.077 / 0.123 Context [0.032, 0.063] | 0.068 / 0.113 RTE* [0.039, 0.052] | 0.064 / 0.104 RTE* [0.034, 0.048] | 0.061 / 0.098 RTE* [0.032, 0.043] |
| Arm7 | 0.129 / 0.132 Context [-0.002, 0.009] | 0.117 / 0.123 Context [0.000, 0.014] | 0.109 / 0.115 Span [0.001, 0.010] | 0.105 / 0.109 Span [-0.001, 0.008] |
| Swimmer (boundary) | 0.097 / 0.084 Span [-0.028, -0.001] | 0.086 / 0.070 Span [-0.030, -0.003] | 0.078 / 0.059 Span [-0.033, -0.006] | 0.073 / 0.054 Span [-0.032, -0.007] |

## Limit: mass and gravity change together, zero-shot, seen levels
| System | Free A | Additive | Context | RTE* | A(q,v) | CI |
|---|---|---|---|---|---|---|
| Quad3D | 0.094 (0.012) | 0.124 (0.015) | 0.138 (0.017) | 0.127 (0.014) | 0.095 (0.012) | Additive [0.002, 0.053] |
| ArmPayload | 0.040 (0.006) | 0.058 (0.008) | 0.059 (0.009) | 0.044 (0.005) | 0.041 (0.005) | RTE* [0.000, 0.009] |

## Torque tracking, rms error in rad (CI: additive minus free A, target known)
| System | gain | Free A | Additive | Context | Free A + infer | Additive + infer | Context + infer | true model | CI |
|---|---|---|---|---|---|---|---|---|---|
| ArmPayload | 2 | 0.1572 | 0.2074 | 0.2576 | 0.1200 | 0.1149 | 0.1312 | 0.0038 | [0.0157, 0.0961] |
| ArmPayload | 5 | 0.0402 | 0.0564 | 0.0631 | 0.0360 | 0.0366 | 0.0416 | 0.0028 | [0.0061, 0.0286] |
| ArmPayload | 15 | 0.0068 | 0.0090 | 0.0095 | 0.0084 | 0.0082 | 0.0087 | 0.0022 | [0.0009, 0.0038] |
| Arm7 | 2 | 0.5536 | 0.7930 | 0.8003 | 0.3311 | 0.3428 | 0.3452 | 0.0009 | [0.0600, 0.4604] |
| Arm7 | 5 | 0.1676 | 0.2074 | 0.2438 | 0.1144 | 0.1200 | 0.1066 | 0.0006 | [0.0042, 0.0812] |
| Arm7 | 15 | 0.0268 | 0.0457 | 0.0913 | 0.0454 | 0.0160 | 0.0206 | 0.0002 | [-0.0013, 0.0584] |
| ArmPayload + gravity | 2 | 0.1760 | 0.1698 | 0.2189 | 0.1072 | 0.1160 | 0.1086 | 0.0064 | [-0.0524, 0.0388] |
| ArmPayload + gravity | 5 | 0.0452 | 0.0448 | 0.0549 | 0.0400 | 0.0385 | 0.0361 | 0.0051 | [-0.0101, 0.0101] |
| ArmPayload + gravity | 15 | 0.0094 | 0.0095 | 0.0105 | 0.0106 | 0.0107 | 0.0103 | 0.0045 | [-0.0011, 0.0014] |

# CPU pilot: psd against free A (2 seeds, short training, NOT comparable with the tables above)
Zero-shot, new levels. "Interaction" replaces the single effects by exact simulator values, so only the composition rule is tested.
| System | Total: free A | Total: psd | Interaction: free A | Interaction: psd |
|---|---|---|---|---|
| Arm7 | 0.243 | 0.216 | 0.135 | 0.092 |
| AUV | 0.076 | 0.069 | 0.038 | 0.021 |
| Swimmer | 0.101 | 0.054 | 0.094 | 0.044 |
| CartPole | 0.032 | 0.019 | 0.027 | 0.013 |
