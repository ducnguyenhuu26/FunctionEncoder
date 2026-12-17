# Method contract

## Inputs and estimand

Use the exact factor order from the JSON and assert equality to the simulator. The multiplier is $1+\lambda_j$, with zero denoting no change. For MuJoCo use a **single integration step**, as in the original suite with frame skip 1, including in tracking. Record the integrator, step and flags. Predict $y=S^{-1}(v^+-v)/\Delta t$ where $S$ is diagonal with clean reference-training standard deviations plus $10^{-6}$. Do not center the target. Reuse the same training-only scales for every method and invert them before control. External ODE systems keep their declared derivative outputs.

Use the legacy features and training-only feature standardization. The metric network sees configuration features alone. It must never see velocity, action, a target label or a task descriptor. Zeroed velocity channels are acceptable for dimensional compatibility. Let $d$ denote the output size, $m$ the control size and $k$ the number of factors.

## Two networks and one solve

- The numerator MLP takes $(q,v)$ features, uses three hidden layers of the configured width with SiLU, and emits $(k+1)d(1+m)$ coefficients. Contract with $[1,u]$ to obtain $h=(f_0,b_1,\ldots,b_k)$ in normalized coordinates. The final affine layer uses legacy initialization scaled by 0.1.
- The metric MLP takes $q$ features, uses two hidden layers of width 64 with SiLU and emits $(k+1)d^2$ raw values $Z_i$. Scale the final affine initialization by 0.01. Set $L_0=I+Z_0$ and $L_j=0.3I+Z_j$ for $j>0$. These are dense. Symmetry comes from the product.
- Form the following blocks independently for **every** configuration and seed. There is one common scale across all blocks at that configuration.

$$
G_i=L_iL_i^\top,\quad s=\max\{10^{-12},\operatorname{tr}(\sum_iG_i)/d\},
\quad D_i=G_i/s+\mathbf1_{i=0}\delta I,\qquad \delta=0.001 .
$$

$$
D=\sum_{i=0}^kD_i,\qquad M_\lambda=D_0+\sum_{j=1}^k(1+\lambda_j)D_j,\qquad
\widehat f_\lambda=\operatorname{solve}\left(M_\lambda,D(f_0+\sum_j\lambda_j b_j)\right).
$$

Compute the positive weighted sum directly. Do not form inverses. Keep all products, solves, loss reductions and inference at least FP32 outside autocast. Disable TF32 for the reference run. Check solve status and nonfinite values. An optimized batched solve or Cholesky route must match the reference, gradients included. Reuse parts for queries at different descriptors and chunk tasks to fit memory. No implicit fallback to a pseudoinverse or per-method row removal.

This choice removes common factor scale from the predicted law and penalty above the clamp. The old absolute ridge breaks exact scale symmetry. Trace normalization alone would leave the solve unchanged if applied to all final blocks equally. **The relative floor changes the admissible anisotropy** and can hurt real systems. The value 0.001 replaces 0.01 after a two-seed CPU pilot (evidence/pilots.md): 0.01 raised the CartPole error from 0.025 to 0.034 and changed nothing visible on Quad3D. It is fixed from here on. The price is a looser condition bound, given in the theory note. Compare to the legacy head explicitly. If attribution is needed, use a development-only control with the old forward pass and penalty computed on trace-normalized final blocks. Two simultaneous changes cannot isolate which one helps.

## Training

Per seed minimize twice the sample-coordinate mean Huber loss with threshold 3 plus $10^{-3}$ times the mean squared entry over samples, edited blocks and both matrix indices. Exclude $D_0$ from this penalty. Sum independent seed losses and clip the gradient norm of each seed at 1. Use AdamW, weight decay $10^{-5}$, OneCycle max LR 0.002 and pct_start 0.05 as in the legacy run. Record scheduler defaults. Use final checkpoints at the stated step budgets. Share numerator initialization across compatible heads, sample indices and label noise using independent deterministic streams. Report parameter counts, fit error, peak memory, updates and runtime.

| ID | Meaning |
|---|---|
| psd_v1 | Original unnormalized $G_i$, absolute $10^{-3}I$ in block 0, old raw penalty. |
| psd_v2 | Common trace scale and relative ridge above. |
| lft | Original unconstrained $A_j(q)$, $P=I+\sum_j\lambda_j A_j$, original mean squared entry penalty. |
| add_linear | Same numerator with $A_j=0$ and no quadratic terms. |
| add_quad | Legacy additive regressor with independent $\lambda_j$ and $\lambda_j^2$ terms. |
| ctx | Direct nonlinear descriptor-conditioning baseline with the same affine control head. |
| lftx | Optional velocity-dependent free operator for model mismatch. |

## Unknown descriptor

Context contains $n$ noisy support transitions, conditioning inputs and actions, without the descriptor, its support, the query answer or a simulator anchor. Each model sees the same prefix of a fixed 20-transition context. Fit one descriptor per context with the prior and robust objective

$$
\min_{\lambda\in[-.85,1.5]^k}\;
\frac{\sum_{a,r}\mathrm{mask}_a\,\rho_3(y_{ar}-\hat f_{ar})}{0.05^2+0.02^2}
+\frac{\|\lambda\|^2}{2(0.5)^2}.
$$

Use standard Huber $\rho_3$ and IRLS weight $\min(1,3/|r|)$ with weight 1 at zero. This replaces the mismatched clipped acceptance score and quadratic update in the archive. Damped Gauss–Newton uses 12 steps from each of 0 and uniform −0.15. Start damping at 0.01, divide by 3 on acceptance, multiply by 10 on rejection, clip to $[10^{-6},10^8]$. Use the lower final objective. For PSD use the multi-right-hand-side derivative

$$
\partial_j \widehat f_\lambda=M_\lambda^{-1}(D b_j-D_j\widehat f_\lambda).
$$

For free A replace $M,D,D_j$ by $P,I,A_j$. Other descriptor models use autodiff or checked differences. The context Jacobian has shape [...,n,d,k]. Context and query must be disjoint. Methods with native latent inference may use their own estimator under the same information budget. A latent estimate need not have a physical parameter MAE. No convergence or descriptor recovery guarantee follows from differentiability.
