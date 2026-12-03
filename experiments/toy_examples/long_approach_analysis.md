# Long-approach circular example: analytical setup

This is a separate example with x1(0)=(-2,0.4), x2(0)=(-2,-0.4), Sigma=I2,
and gamma3=0.04. All other values are unchanged from `same_side_circle.yaml`.
In particular, epsilon=0.5, gamma1=gamma2=2, d0=0.2, input box c=1,
obstacles (0,+/-3) of radius 0.2, dc=2.1, epsilon_c=0.1, connectivity threshold
chi=0.1, tau=0.002, xi=0.5, and all initial w/z/y are zero.
The input YAML retains 300000 steps; the smoke and full horizons are explicit
5000- and 120000-step overrides. Only initial positions and the CLF gain change.

The active submitted-model controller has no added connectivity robustness
margin. The general algebraic Proposition P is used unchanged on these actual
rows. This argument does not validate the later revised robust controller.

## 1. Candidate trajectory, independently derived

Write q=||x_i||^2-1/2, W=q exp(-1/q), and
a=2 exp(-1/q)(1+1/q)x_i for q>0. At zero allocation the minimum-norm CLF
halfspace solution, with selected-row slack **eta=0**, is

\[
u_i^0=-\frac{\gamma W}{\|a\|^2}a=-k(q)x_i,\qquad
k(q)=\frac{\gamma q^2}{2(q+1)(q+1/2)},\quad \gamma=0.04.
\]

This is initially a candidate, not an assumption about which rows are active.
It gives qdot=-gamma q^2/(q+1). With F(q)=1/q-log(q),

\[
F(q(t))=F(183/50)+t/25,\quad
r(t)=\sqrt{q(t)+1/2},\quad
x_{1,2}(t)=\frac{r(t)}{\sqrt{26}}(-5,\ \pm1).
\]

Since F decreases from +infinity to -infinity, this defines a unique smooth
q(t)>0 for every finite t>=0, decreasing to zero. Thus
1/sqrt(2)<r(t)<=2sqrt(26)/5. Both agents move rightward and inward; their
velocities differ in their vertical components. Outer-target entry is q=1/2:

\[
T_\Omega=25\left(2-\frac{50}{183}+\log\frac{183}{25}\right)
=92.93465710643433\ {m s}\quad\text{(decimal evaluation)}.
\]

After entry, q decreases further, so the exact path remains in the outer
target. It approaches the inner circle asymptotically. These are new bounds
for the new ray y=-x/5, not the old example's ray.

## 2. All-time physical and constraint bounds

The following inequalities hold on the entire closed radial segment
1/sqrt(2)<=r<=2sqrt(26)/5, including all times after outer-target entry.
All residuals use the convention g<=0. The numerical values below merely
evaluate explicit analytical expressions; no grid or sampled trajectory is
used to establish them.

**Separation and pair CBF.** d=2r/sqrt(26), hence

\[
1/\sqrt{13}\le d\le4/5,\qquad \inf_{t\ge0}d(t)=0.2773500981>0.2.
\]

The infimum is approached, not attained at finite time. For
H12=d^2-d0^2, H12dot=-2k d^2. Since 0<=k<gamma/2=0.02,

\[
\dot H_{12}+2H_{12}=2[(1-k)d^2-0.04]
\ge2(0.98/13-0.04)>0.
\]

Each allocated local row at z=0 satisfies
g_pair/h12=k d^2-(d^2-0.04)<=0.04-0.98/13=-0.03538461538.
The communication gate h12 is strictly positive since d<=0.8<dc.

**Obstacles and their CBFs.** For either agent, the two squared distances are
D_near^2=r^2+9-6r/sqrt(26) and D_far^2=r^2+9+6r/sqrt(26).
Both increase with r on the segment, since r>=1/sqrt(2)>3/sqrt(26).
Therefore D^2>=19/2-3/sqrt(13), and surface clearance is at least
sqrt(19/2-3/sqrt(13))-1/5=2.7441381940.
For Hobs=D^2-0.04,

\[
\dot H_{\rm obs}=-2k(r^2\mp3r/\sqrt{26})\ge-0.04(4.16+1.2)=-0.2144,
\]
\[
\dot H_{\rm obs}+2H_{\rm obs}
\ge2(9.46-3/\sqrt{13})-0.2144=17.0414994113>0.
\]

This verifies every obstacle row, not only geometric clearance.

**Connectivity and its CBF.** With D=dc-epsilon_c=2, define
c_w=log(2)/16 and E(d)=exp[c_w(4-d^2)^2]. The implemented weighted eigenvalue
is lambda2=2(E-1). Since ddot=-kd and d<=0.8<2,

\[
\dot\lambda_2=8c_w k d^2(4-d^2)E\ge0,\qquad
\lambda_2\ge2(2^{441/625}-1)=1.2616455278>\chi.
\]

Reflection gives beta_i^T u_i=lambda2dot/2>=0. Consequently
g_conn=-beta_i^T u_i-(lambda2-chi)/2<=-0.5808227639,
and lambda2dot+(lambda2-chi)>0. This uses exactly the active connectivity
row, with no additional delta_c.

**Actuators.** k(q) is increasing: its logarithmic derivative is
2/q-1/(q+1)-1/(q+1/2)>0. Both k and r decrease in time. Therefore
||u_i||infinity<=2k(183/50)=0.02764031034<1 and
||u_i||2<=(2sqrt(26)/5)k(183/50)=0.02818769636.

**CLF and Proposition P.** At every finite time q>0 and a!=0. With
I={CLF}, ell_I=gamma W>0 and eta=0, the unchanged right-inverse construction
is precisely u_i^0 above and gives g_CLF=0. Every omitted row and box bound
has the strict slack established above. It thus satisfies Proposition P and
is also the unique full-QP minimizer: it minimizes the norm over the CLF
halfspace and belongs to the intersection with all other rows.
Although a tends to zero as q tends to zero, the cancelled expression -k(q)x
is regular and tends to zero. No uniform gradient lower bound is assumed.
At the limiting q=0 configuration, the CLF is the zero row and the empty
selection with u=0 is feasible. Floating-point gradient underflow is a
separate numerical concern, not a gap in the finite-time argument.

## 3. Full projected auxiliary dynamics and noncircular justification

First prescribe the smooth radial candidate path above. Stack every row,
including both obstacles and all four actuator rows at each agent, as
G=M(t)p+b(t), with p=(w,z), R=diag(I_w,xi I_z). The actual continuous auxiliary
system is

\[
\tau\dot p=-Rp-M^Ty,\qquad \tau\dot y=[Mp+b]^+_y,\quad y\ge0.
\]

M and b are smooth and bounded on the compact path closure; gated CLF
coefficients extend smoothly to zero at q=0. Orthant reflection supplies a
direct existence argument: for each dual coordinate the reflected integral
is Y(t)-min(0,inf_{s<=t}Y(s)), where Y=y(0)+tau^{-1} integral(Mp+b).
This map is Lipschitz in the sup norm, so together with the integral equation
for p it is a contraction on sufficiently short intervals with bounded
coefficients. It yields a unique local absolutely continuous solution.
Equivalently, use the orthant normal-cone inclusion; monotonicity gives
tau*d(||Delta p||^2+||Delta y||^2)/2dt<=-Delta p^T R Delta p for two
solutions driven by the same prescribed path.

For E=(||p||^2+||y||^2)/2, projection gives y^T[Mp+b]^+_y=y^T(Mp+b), so
tau*Edot=-p^T R p+y^T b<=B sqrt(2E), where B bounds ||b||. Hence
sqrt(E(t))<=sqrt(E(0))+Bt/(sqrt(2)tau): no finite-time escape is possible.
No assumption of physical-QP feasibility or vanishing duals enters this step.

Exchange agents and reflect spatial vectors using S=diag(1,-1). The full
system is equivariant: Sigma=I commutes with S; the upper/lower obstacle rows
are exchanged; horizontal actuator rows retain their signs and vertical
ones exchange signs. In the implemented auxiliary actuator order
[+x,+y,-x,-y], this is the permutation [0,3,2,1]. Pair, connectivity and CLF
dual rows exchange across agents. Orthant projection respects these row
permutations. Uniqueness and zero initialization imply w2=S w1 and equal
corresponding pair, connectivity and CLF duals, even when these duals are
nonzero. The actual mismatch equations are

\[
\tau\dot z_i^r=-\xi z_i^r-\omega_r(y_i^r-y_j^r),\quad
\omega_{\rm pair}=\omega_c=h_{12},\quad
\omega_{\rm CLF}=h_{12}e^{-1/q_i}e^{-1/q_j}.
\]

Thus each of the six canonical mismatch coordinates satisfies
tau*zdot=-xi*z and stays zero. Obstacle and actuator duals have not been
discarded; their reflected equality is part of this full-system argument.
Stored neighbor fields are redundant caches; the implementation reads live
neighbor self-components, and caches initialized to zero remain unchanged.

The preceding row inequalities now identify the prescribed u_i^0 as the
actual full-QP optimizer along this auxiliary solution. At any finite time,
a!=0, ell_CLF>0 and omitted rows have strict slack. These properties persist
in a neighborhood, where the full optimizer is the explicit smooth CLF-only
formula. The coupled reflected integral system is locally Lipschitz there
and locally unique. The globally constructed solution is therefore the
actual forward-complete exact closed-loop trajectory; another solution
cannot depart from it. This ordering avoids assuming the desired feasibility
or zero mismatch to establish them.

**Conclusion (exact continuous model).** For these data, all t>=0 and both
agents satisfy C_i(vartheta(t),z(t);{CLF},0), and their local QPs are nonempty.
The conclusions are specific to the exact symmetric data and the active
submitted-model rows. They do not prove the same statement for perturbed
initializations, arbitrary allocations, finite-precision OSQP solutions or
sampled integration. Numerical checks below retain every positive residual.

## 4. Numerical validation protocol

Use the unchanged diagnostic runner with dt=0.001, 20 fast substeps,
eps_abs=eps_rel=1e-8, polishing off, full auxiliary snapshots every 100
steps, and every-step independent LP and residual checks. Keep the normalized
alert at 1e-6. First validate a five-second smoke run; only then run 120 seconds.
All numerical claims must come from actual recorded controls and allocations,
not replacement by the radial reference or resetting mismatch variables.

## 5. Recorded results (2026-11-09)

The analytical gate and five-second smoke test passed before the full run.
The smoke run had 10000 optimal/LP-feasible QPs, 100 passing snapshot checks,
no mismatch or reflection drift, and maximum normalized residual 3.6174e-11.
The full output is `outputs/toy_examples/circle_long_approach_20261109/`;
`validation_results.json` contains the full review, and `commands.json` plus
the toy README contain the exact reproduction commands. No guard triggered.

| Quantity | 120-second recorded result |
|---|---:|
| Completed steps / optimal and LP-feasible QPs | 120000 / 240000 |
| Agent 1 first outer-target entry | step 92934, t=92.934 s |
| Agent 2 first outer-target entry | step 92934, t=92.934 s |
| Observed timestamp minus analytical T | -0.0006571064 s for both |
| Remain inside afterward | Every subsequent recorded sample through 120 s |
| Minimum LP margin m=-s* | 0.3786534491371914 |
| Attaining agents / step | Both agents, step 0 |
| Minimum separation | 0.3642194465 |
| Minimum obstacle surface clearance | 2.7613517839 |
| Minimum weighted lambda2 | 1.2616455278 |
| Maximum input infinity / L2 norm | 0.02764031030 / 0.02818769632 |
| Maximum absolute mismatch | 2.7265314923e-19, CLF block |
| Maximum physical reflection error | 2.7755575616e-17 |
| Maximum shared CLF-dual difference | 9.5409791179e-18 |
| Simulation elapsed / peak RSS | 376.30 s / 333.44 MiB |
| Streaming analysis elapsed / peak RSS | 47.94 s / 284.52 MiB |

The minimum LP margin is attained with pairwise and connectivity rows binding
in the margin LP. Their initial separation is still 0.8, explaining why this
minimum equals that of the earlier short-approach circle despite the changed
CLF. LP feasibility is not a claim about exact satisfaction by returned controls.

| Family | Maximum raw residual | Maximum normalized residual |
|---|---:|---:|
| CLF | +1.3592164894e-10 | +3.6174235535e-11 |
| Pairwise CBF | -0.05191375368 | -0.1267913755 |
| Obstacle CBF | -17.45779967 | -2.947606286 |
| Connectivity CBF | -0.5892213157 | -0.3878349603 |
| Actuator | -0.9723596897 | -0.9723596897 |

All 240000 positive CLF residuals were retained; none exceeded the unchanged
1e-6 normalized alert. Every solve took 75 OSQP iterations. Actual-allocation
Proposition P checks passed at 1200 QP snapshot times (2400 agent checks),
with two additional checks at the recorded final 120-second state. Thus all
1201 snapshot times are covered: **2402/2402 pass with the existing numerical
certificate tolerance**, selected slack eta=0 throughout, and maximum
normalized certificate residual 7.0672e-18. The final-state checks apply no
additional control. No allocation was interpolated or replaced by zero.

In the 92--94 s entry window, all 4002 QPs were optimal; minimum LP margin was
0.4988500853, maximum normalized residual 3.9700e-13, and all 42 snapshot
checks passed. At t=92.933, ||x_i||^2-1=+3.93145e-6; at t=92.934 it is
-2.73529e-6. The first-inside timestamp has 1 ms sampling resolution; its
sub-millisecond difference from the exact reference is not a claim of finer
event-time accuracy. The CLF stays active across the outer boundary.

Pair/connectivity mismatches and their dual differences remain zero in the
recorded monitor. CLF mismatch has small signed numerical drift; its final
components are approximately (-1.32627e-21,+1.32627e-21). No symmetry or
mismatch reset was imposed. Final positions are
(-0.910548612948, +/-0.182109723259), with ||x_i||^2-1=-0.1377372722.
These finite-precision differences are consistent with numerical integration
and solver error; the exact continuous-model proof remains a separate claim.

The existing `analysis/plot_toy_trajectory.py --zoom together` creates the
full-scenario and shared-zoom panels from all 120001 recorded positions per
agent. Verified exports are `figures/circle_trajectories_120s.pdf` (vector) and
`figures/circle_trajectories_120s.png` (3925 by 2882 pixels, 600 dpi). Both use
equal axes and the saved target/obstacle geometry. No new plotting script was
introduced. Hashes verify that the protected controller, simulator, original
configurations, and all files in the original validated circular output
directory remain unchanged. No changes were committed.
