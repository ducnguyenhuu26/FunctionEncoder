# Mathematical note for independent proof review

The attached PDF is the original draft. Its Theorem 1 proves necessity for unrestricted operators. The derivation below supplies a separate necessity proof in a local PSD class under a strict slack condition. It does not attribute this extension to the PDF or establish priority.

## 1. A bounded metric

Let $\ell=\min(1,\min_j(1+\lambda_j))>0$, $h=\max(1,\max_j(1+\lambda_j))$. By the trace bound on the normalized PSD sum,

$$
\delta I\preceq D\preceq(d+\delta)I,\quad
\ell D\preceq M_\lambda\preceq hD.
$$

Consequently, for $P=D^{-1}M_\lambda$,

$$
\kappa_2(D)\le 1+d/\delta,\qquad
\kappa_2(M_\lambda)\le (h/\ell)(1+d/\delta),\qquad
\|P^{-1}\|_2\le\sqrt{1+d/\delta}/\ell.
$$

The last inequality follows by conjugating with $D^{1/2}$ and using the lower eigenvalue bound in those coordinates. On the main grid $d\le7$, $\ell\ge0.4$, $h\le1.75$, so with $\delta=10^{-3}$ the three ceilings are 7001, 30629.375 and below 209.2 respectively. The inverse gain in the D norm is at most 2.5. These are exact arithmetic bounds, potentially loose. The GN box has a different lower bound 0.15. Arbitrarily close to −1 the displayed estimate is not uniform. A condition bound cannot ensure small bias, good optimization or stable closed-loop control.

An absolute ridge alone permits large Euclidean amplification. In the included stress test $L=\mathrm{diag}(1,a)$, $B=0.8vv^\top$, $v=(1,1)^\top/\sqrt 2$, $G_1=LBL^\top$, $G_0=L(I-B)L^\top$. At $\lambda=-0.6$, the old pencil keeps positive eigenvalues while the off-diagonal gain grows with $a$. This is a constructed family. Arm7 has not been diagnosed from this example.

## 2. Pointwise identification with positive remainder

Fix $q$ and a common observed input domain $w=(v,u)\in W$. Consider all local coefficient tuples with $D_0\succ0$, $D_j\succeq0$, $D=\sum_iD_i$, $A_j=D^{-1}D_j$ and a numerator class closed under adding a constant matrix times a single-task response. Control-affine functions with unrestricted dependence on velocity have this closure. Assume at least one exact fit to the nominal and all single-axis response functions, with distinct nonzero training levels $L_j\subset(-1,\infty)$ and $r_j\in L_j$. Write

$$
F_{jt}(w)=f_{te_j}(w),\quad
U_j=\mathrm{span}\{F_{jt}(w)-F_{jr_j}(w):t\in L_j,\ w\in W\}.
$$

**Proposition.** Take any fit, any query $w\in W$, any descriptor in the admissible box and its output $z=f_\lambda(w)$. All compatible local PSD fits have that output exactly when

$$
z-F_{jr_j}(w)\in U_j\qquad\text{for every }j\text{ with }\lambda_j\ne0.
$$

**Sufficiency.** Subtract the two single equations after division by the nonzero level. This gives $\Delta b_j(w)=\Delta A_jF_{jr_j}(w)$ and $\Delta A_j U_j=0$. At $z$ the alternative equation has residual $\sum_j\lambda_j\Delta A_j(z-F_{jr_j}(w))=0$. Its solve is unique.

**Necessity.** When the condition fails, choose an active $j$ and a unit Euclidean vector $v\perp U_j$ with $v^\top(z-F_{jr_j}(w))\ne0$. Here $v$ is a witness direction, unrelated to velocity. Pick $0<\tau<(v^\top D_0^{-1}v)^{-1}$, and let $E=\tau vv^\top$. Define

$$
D'_0=D_0-E,\quad D'_j=D_j+E,\quad
b'_j(w')=b_j(w')+D^{-1}E F_{jr_j}(w')\quad(w'\in W).
$$

Keep all other blocks and numerators fixed. The rank-one bound gives $D'_0\succ0$ by congruence with $D_0^{-1/2}$. The total $D$ stays fixed. All training equations are unchanged because $E$ annihilates $U_j$. At the chosen query the alternative residual is nonzero. In fact the exact displacement follows from a rank-one inverse update,

$$
z'-z=
-\frac{\lambda_j\tau\,v^\top(z-F_{jr_j}(w))}
       {1+\lambda_j\tau v^\top M_\lambda^{-1}v}
 M_\lambda^{-1}v .
$$

The denominator is positive since both pencils are positive definite. The maximum error of any single-data predictor across these two indistinguishable worlds is at least $\|z'-z\|_2/2$ by the triangle inequality. The vector and the modified coefficient functions are fixed across all training inputs. No target labels are needed to preserve the axes.

**Normalized variant.** For a fit in the normalized class require $D_0-\delta I\succ0$ and use this slack in the bound for $\tau$. The normalized pre-ridge total, hence its trace, stays fixed. The changed blocks can be factored locally by dense square roots, with the same original common scale, and diagonal offsets can be absorbed into the raw outputs. It suffices that the compatible local class contains an interior witness fit. If all fits have singular slack this necessity argument does not apply. Strict positivity of $D_0$ alone does not establish strict slack above a prescribed floor.

## 3. Uniform corollary and limits

For support $S$, let $V_S$ span $F_{it}(w)-f_0(w)$ for all $i\in S$ and training levels and inputs. Under the preceding local assumptions, agreement for all inputs on a nonempty open set of descriptors on $S$ is equivalent to $U_j=V_S$ for every $j\in S$.

For necessity apply the pointwise result to an interior fit. The projection of $f_\lambda(w)-F_{jr_j}(w)$ onto $U_j^\perp$ is rational in the active coordinates. Vanishing on an open set forces its numerator polynomial to vanish identically. Evaluating at zero and each observed axis and subtracting gives $V_S\subseteq U_j$. The opposite inclusion is automatic. For sufficiency the axis equations give $A_j(F_{jt}-F_{js})=(F_{js}-f_0)/s-(F_{jt}-f_0)/t$. Hence $V_S$ is invariant under each active operator. Also $b_j-A_j f_0=(F_{jt}-f_0)/t+A_j(F_{jt}-f_0)$ lies in $V_S$. The invertible pencil preserves this subspace in both directions, giving $z-f_0\in V_S$. Apply the pointwise result.

A finite test grid requires the pointwise statement. There is no assumption that the MLP can realize an arbitrary change of local coefficients simultaneously at every configuration. No claim concerns arbitrary new inputs, unpaired noisy samples, or environments with incompatible implicit dynamics. The PDF's shared-metric completion result additionally assumes a range inclusion. PSD alone does not supply that inclusion.

**Strict example.** Take $f_0=0$, $b_i=e_i$, $D=(1+\delta) I$, $D_1=(1+\delta)\,\mathrm{diag}(0,c)$, $D_2=0$, $D_0=D-D_1$. Both $c=0$ and $0.8$ have strict normalized slack. All axes coincide, while $f_{(s,t)}=(s,t/(1+cs))^\top$. At $(1/2,1/2)$ the gap is $1/7$, giving a $1/14$ lower bound. The archived $c=1$ endpoint gives $1/12$ for the wider class but has a singular remainder. Keep the two statements separate.

## 4. Falsifiable diagnostic

Use exact matched probes only as a post-fit diagnostic. At a fixed configuration, stack axis contrasts over velocity and action probes. For each factor inspect the singular spectrum and weak left directions of the contrast matrix with vectors as columns. Perturb using half the admissible slack. Re-evaluate both training-axis displacement and mixed displacement. For a near-null direction, the single-axis displacement obeys the same rank-one formula with $\lambda=te_j$. Report both displacements, and repeat on held-out inputs. An approximate null space is evidence of sensitivity, never a proof of exact nonidentification. Keep this experiment independent of model selection. The checked synthetic instance and a negative control are in the math log.

## 5. Where the strict-slack hypothesis holds physically

Section 2 proves necessity only when the remainder $D_0$ is strictly positive (strictly above the floor in the normalized class). We computed the physical one-step inertia of the simulator, $M(q)+\Delta t\,\mathrm{diag}(\text{damping})$, split by factor (`pilots/floor_check.py`). **On Quad3D, AUV and Arm7 the physical remainder is zero** to rounding, because the edited factors together contain all of the inertia. On ArmPayload its smallest normalized eigenvalue is about 0.047.

Consequences for the paper.

- State the necessity result for the local class, and say that three of the four main systems sit on the boundary of that class. Do not write that the theorem characterizes those systems.
- Sufficiency does not use slack. It applies on all four.
- On the boundary the rank-one move from $D_0$ to $D_j$ is unavailable, so PSD structure may itself remove some ambiguity. This is an open question, not a result.
- With a positive floor the exact physical law is outside the fitted class on those three systems. The trained head is an approximation. Never call the learned $D$ the mass matrix.

## 6. Three ways to compose the same singles

All three rules agree with every single-edit prediction of one checkpoint, so differences between them isolate the composition rule.

| Rule | Formula | Error relative to the joint solve |
|---|---|---|
| Joint (ours) | $P_\lambda f=f_0+\sum_j\lambda_jb_j$ | none under the model |
| Sum | $f_0+\sum_jd_j$ | $f-a=-P_\lambda^{-1}\sum_j\lambda_jA_j\sum_{i\ne j}d_i$ |
| Chain, edit 1 then 2 | $z=P_2^{-1}(P_1^{-1}(f_0+\lambda_1b_1)+\lambda_2b_2)$ | $z-f=\lambda_1\lambda_2P_\lambda^{-1}A_1(b_2-A_2z)$ |

**Proof of the chain row.** Multiply by $P_2$, then by $P_1$: $P_1P_2z=f_0+\lambda_1b_1+\lambda_2P_1b_2$. Expand $P_1P_2=P_\lambda+\lambda_1\lambda_2A_1A_2$ and $P_1b_2=b_2+\lambda_1A_1b_2$, then subtract $P_\lambda f=f_0+\lambda_1b_1+\lambda_2b_2$. $\square$

The chain is exact when $A_1=0$, and in general depends on the order. The joint rule has no order. `checks/check_math.py` verifies the identity.

Remark on operator splitting. If a target vector field is $f_0+\sum_jd_j$, Lie or Strang splitting of its parts converges to the Sum rule as the step shrinks. Splitting therefore targets the additive law, and cannot recover the interaction term above by taking smaller steps.

## 7. One level is not enough

With a single nonzero training level for factor $j$, $U_j=\{0\}$, so by Section 2 any active query with $z\ne F_{jr_j}(w)$ is ambiguous whenever slack exists. With two levels and probes rich enough that $U_j=V_S$, the prediction is determined. Local exact computation agrees (`evidence/cover.txt`): relative error is 0.32 to 0.61 with one level, and at rounding level with two on Quad3D and ArmPayload. Arm7 keeps a 5 to 7% error with two or four levels because one factor has contrast rank 6 of 7.
