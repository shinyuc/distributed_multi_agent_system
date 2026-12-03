# Obstacle-active symmetric circle: all-time feasibility and regularity

> **Audit status (r25, 2026-11-16).** This note was independently audited. The audited, self-contained version is
> the LaTeX note `~/Documents/TCNS_Feasibility_Research/analysis/r25_obstacle_active_example/obstacle_active_example.pdf`,
> with the audit report `~/Documents/TCNS_Feasibility_Research/note/research_note_r25_obstacle_active_audit.md`.
> The corrections are applied in place below and summarized here:
> 1. At exit the CLF and obstacle gradients are **not** orthogonal: x_eᵀ(x_e − s₀) ∈ [3.1681320, 3.1681321]e−11 > 0
>    (cos ≈ 8.97e−11). The earlier "1.0 / orthogonal" was a float display of an interval within 1e−20 of 1.
> 2. L1 now lists all hypotheses: both obstacles, pair, connectivity, box, and zero mismatch differences.
> 3. The "phase II starts at the activation point" check had compared float midpoints. It is replaced by an
>    analytic argument (two circles, certified side A2); the interval check is consistency only.
> 4. Angles in degrees are float displays of certified cos/sin enclosures, not certified bounds.
> 5. Proposition N now proves continuity of the minimizer (Berge, from Slater) before using inactivity.
> 6. Reported certified bounds are now rounded outward. The certificate is `proof/interval_proof_audited.json`,
>    which supersedes `interval_proof_final.json`.

**Date:** 2026-11-16. **Config:** `configs/same_side_circle_obstacle_active.yaml`. This is the
long-approach circle with only the obstacles changed: s₀ = (−1.6, 0.26) and s₁ = (−1.6, −0.26),
both of radius r = 0.22. Everything else is unchanged: x(0) = (−2, ±0.4), Σ = I, ε = 0.5, γ₃ = 0.04,
γ₁ = γ₂ = 2, d₀ = 0.2, c = 1, d_c = 2.1, ε_c = 0.1, χ = 0.1, τ = 0.002, ξ = 0.5, and
w(0) = z(0) = y(0) = 0. The model is the submitted distributed controller, rows (17) with the
projected auxiliary system (18). There is no robust connectivity margin (δ_c absent). The
controller and the formulation are unchanged.

**Labels.**
- **[Proved]**: an analytic argument given here.
- **[Proved, computer-assisted]**: an explicit inequality over a compact interval, verified by
  outward-rounded interval arithmetic (`analysis/obstacle_active_interval_proof.py`, §3).
- **[Numerical]**: a sampled floating-point observation of the Euler/OSQP simulation (§7). It is
  never used as a premise of a proof.

Sections 1–5 concern the **exact continuous-time model**. Section 7 concerns the **discretized
simulation**.

## 1. Rows along reflection-symmetric states

Write agent 1 (code agent 0, upper) as x = (ξ, y), and agent 2 = Sx with S = diag(1, −1). Take
z = 0. Define

- q = ‖x‖² − ½ and X = q + ½
- σ = e^{−1/q}, W = qσ
- α(q) = γ₃q²/(2(q+1))
- F(q) = 1/q − ln q
- H = ‖x − s₀‖² − r²
- m = xᵀ(x − s₀)
- B = αm − HX
- Δ = X‖x − s₀‖² − m² = (x × (x − s₀))²
- d = 2y
- E = exp(c_w(4 − d²)²), with c_w = ln 2/16, and λ₂ = 2(E − 1)

The nine rows of agent 1, with residual convention g ≤ 0, are:

| Row | Residual |
|---|---|
| CLF | 2σ(1+1/q)xᵀu + γ₃W; tight ⇔ xᵀu = −α |
| near obstacle s₀ | −2(x−s₀)ᵀu − 2H; tight ⇔ (x−s₀)ᵀu = −H |
| far obstacle s₁ | −2(x−s₁)ᵀu − 2(‖x−s₁‖² − r²) |
| pair | h(d)[−4y u_y − 4y² + d₀²], with h = e^{−1/(d_c−d)} > 0 for d < d_c |
| connectivity | 16c_w E(4−d²) y u_y − (λ₂ − χ)/2, for d ≤ 2 |
| box | ±u_x − 1, ±u_y − 1 |

The interval transcription of these rows is tested against `build_local_qp_data` at phase-I and
phase-II states (`tests/test_toy_certificates.py`, agreement 1e−12).

## 2. Analytical lemmas [Proved]

**L1 (CLF tightness and an obstacle-independent q(t)).**
- *Claim.* Let q > 0 and let every mismatch difference in the agent's rows vanish (e.g. z = 0). Suppose
  u = 0 satisfies every non-CLF row: H ≥ 0 for **both** obstacles, h·(d² − d₀²) ≥ 0 for the pair row,
  λ₂ ≥ χ for connectivity, and the box (c > 0). Then the local minimizer, if the QP is feasible,
  satisfies the CLF row with equality.
- *Proof.* If the CLF row were slack, KKT would make u* the minimizer over the remaining rows. That
  minimizer is 0, and 0 violates the CLF row because γ₃W > 0.
- *Consequence.* Along any such solution q̇ = 2xᵀu = −γ₃q²/(q+1), so F(q(t)) = F(q₀) + γ₃t
  **whatever the direction of motion**. The obstacles therefore cannot change q(t). The entry time
  is T_Ω = 25(2 − 50/183 + ln(183/25)) = 92.934657106434329910… s, the same as in the
  long-approach example.

**L2 (two-row KKT system).**
- *Setting.* Let q > 0 and Δ > 0. The unique u with xᵀu = −α and (x−s₀)ᵀu = −H is
  u = −μ_c x + μ_o(x−s₀), where

  μ_c = (α‖x−s₀‖² − mH)/Δ, μ_o = B/Δ.

  These are KKT multipliers for the positively rescaled CLF and obstacle rows, so their signs are
  those of the raw-row multipliers.
- *The CLF-only point.* For u₀ = −(α/X)x the obstacle residual is g_obs(u₀) = 2B/X. So the
  CLF-only point is the minimizer iff B ≤ 0 and the other rows hold. If B > 0, the obstacle row is
  necessarily active.
- *Sign of μ_c.* B ≥ 0 together with Δ > 0 implies μ_c > 0. If m ≤ 0 this is immediate. If m > 0,
  then mH ≤ αm²/X < α‖x−s₀‖².

**L3 (explicit sliding arc).**
- *Hypothesis.* Both rows are tight on [t_a, t₁] and Δ > 0 there.
- *Conclusion.* Writing P = ‖x−s₀‖²:
  - X(t) = q(t) + ½;
  - P(t) = r² + H_a e^{−2(t−t_a)}, because Ṗ = −2H;
  - x(t) = s₀ + √P(cos φ ŝ + sin φ ν), with cos φ = (X − ‖s₀‖² − P)/(2√P‖s₀‖), sin φ = +√(1 − cos²φ),
    ŝ = s₀/‖s₀‖ and ν = (ŝ_y, −ŝ_x) the normal pointing away from the axis.
- *Sign of sin φ.* It is fixed by continuity, since Δ = ‖s₀‖²P sin²φ > 0.
- *Converse.* The explicit curve satisfies ẋ = u wherever Δ > 0, by differentiating X and P and
  using the uniqueness in L2.
- *Parametrization by q.* Since t is a function of q, e^{−2(t−t_a)} = exp(−50(F(q) − F(q_a))).
  The whole arc is then an **elementary function of q ∈ [q_e, q_a]**.

**L4 (rank).**
- *Selected matrix.* A_I = [c₁xᵀ; −2(x−s₀)ᵀ] with c₁ = 2σ(1+1/q). Then |det A_I| = 2c₁√Δ, so
  rank A_I < 2 ⇔ Δ = 0 ⇔ x, s₀ and the target center are collinear. Moreover
  σ_min(A_I) ≥ |det A_I|/‖A_I‖_F = 2c₁√Δ/√(c₁²X + 4P). With rows normalized,
  sin∠(∇W, n_obs) = √(Δ/(XP)).
- *CLF-only selection.* It has full row rank iff ∇W = c₁x ≠ 0, i.e. iff q > 0.

**L5 (C¹ switching).** If B = 0 at a state with Δ > 0, then μ_o = 0 and u₀ coincides with the
two-row point. The closed-loop velocity is therefore continuous at activation and at exit.

**L6 (rays).** Along a ray x = Rê with p = s₀·ê:
- H(R) = (R − p)² + H_min, where H_min = ‖s₀‖² − p² − r².
- b(R) := B = α(R² − ½)(R² − Rp) − H(R)R².
- If H_min > 0, then b < 0 for every R ≤ p, because α ≥ 0 and R² − Rp ≤ 0.
- If b(R*) = 0 and b′ > 0 on [p, R*], then b < 0 on [p, R*).
- If b(R*) = 0 and b′ < 0 on [R*, R*+δ], then b < 0 on (R*, R*+δ].

## 3. Candidate trajectory and verified inequalities [Proved, computer-assisted]

**Candidate.**
- **Phase I (t ≤ t_a).** Radial motion x = R(t) d̂, with d̂ = x₀/‖x₀‖ and u = −(α/X)x. t_a is the
  first zero of b along d̂.
- **Phase II (t_a ≤ t ≤ t_e).** The explicit arc of L3. t_e is the first zero of B on the arc.
- **Phase III (t ≥ t_e).** Radial motion along ê = x_e/‖x_e‖ for R ∈ (1/√2, R_e], which covers
  all t ≥ t_e and the limit t → ∞.

In every phase q(t) is the closed form of L1. Agent 2 is Sx.

**Enclosures** (interval width ≤ 3.3e−37; digits are common to both endpoints):

| Quantity | Value |
|---|---|
| Activation radius R_a / q_a | 1.8439235209193679522973… / 2.9000539509996787823958… |
| **Activation time t_a** | **7.6082733577565713531457… s** |
| H_a, contact angle φ_a | 5.2394400952853e−3, ≈16.796° (display) |
| Exit q_e − q_tangent | 6.3018e−11 (q_tangent = ‖s₀‖² − r² − ½ = 2.0792) |
| **Exit time t_e** | **19.3302528116576498072166… s** |
| Duration t_e − t_a | 11.7219794539010784540709… s |
| H_e, exit point, exit-ray polar angle | 3.449077e−13, (−1.5355676058558, 0.4703531948538), ≈17.030128° (display) |
| Target entry T_Ω (phase III) | 92.9346571064343299102399… s |

**Verified checks.** The column "certified bound" lists the worst enclosure endpoint over the
whole cover. Normalized residuals are g/‖a_row‖, so their negatives are slacks.

| # | Check | Domain | Certified bound |
|---|---|---|---|
| A1 | b(R_a^lo) > 0 > b(R_a^hi), b′ < 0 on the enclosure (unique root) | R ∈ [R_a] | b′ ≤ −1.4249 |
| A2 | Activation lies on the outer side: (x_a − s₀)·ν > 0 | point | 0.06693 |
| I1 | b′ < 0 right of activation; B < 0 beyond (near obstacle slack) | [R_a, R_a+1e−3], [R_a+1e−3, R₀] | b′ ≤ −1.4241; B ≤ −1.127e−4 |
| I2 | Pair, connectivity, far obstacle, box strict; y > 0; d < 2; λ₂ > 0 | R ∈ [R_a, R₀] | pair ≤ −0.3286, conn ≤ −0.3873, far ≤ −0.5685, box ≤ −0.9722 |
| II1 | Ḃ > 0 near activation (Ḃ = −α² − 2αα′m + H(α + 2X)) | q ∈ [q_a − 0.01, q_a] | Ḃ ≥ 0.02584 |
| II2 | B > 0 in the interior | q ∈ [q_tan + 0.01, q_a − 0.01] | B ≥ 1.411e−4 |
| II3 | Ḃ < 0 near exit; sign change of B encloses q_e | q ∈ [q_e, q_tan + 0.01] | Ḃ ≤ −7.881e−4 |
| II4 | **Δ > 0 on the closed arc incl. switching instants** | q ∈ [q_e, q_a] | Δ ≥ 0.011033 |
| II5 | sin∠(∇W, n_obs) and raw σ_min(A_I) | q ∈ [q_e, q_a] | ≥ 0.24596; ≥ 0.11291 |
| II6 | μ_c numerator > 0 (μ_c > 0 on the closed arc); μ_o = B/Δ > 0 in the interior via II1–II3 | q ∈ [q_e, q_a] | ≥ 1.385e−4 |
| II7 | Pair, connectivity, far obstacle, box strict; y > 0; d < 2 | q ∈ [q_e, q_a] | pair ≤ −0.3224, conn ≤ −0.2950, far ≤ −0.5630, box ≤ −0.9602 |
| III1 | Exit ray clears the obstacle: H_min = H_e − m_e²/X_e > 0 | point | 3.449e−13 (two formulas agree) |
| III2 | b′ > 0 on [p_e, R_e]; B < 0 on [1/√2, p_e] | ray | b′ ≥ 0.04509; B ≤ −7.48e−15 |
| III3 | Pair, connectivity, far obstacle, box strict; y > 0; d < 2 | R ∈ [1/√2, R_e] | pair ≤ −0.1553, conn ≤ −0.3076, far ≤ −0.6379, box ≤ −0.9827 |
| III4 | q_e > ½ (entry occurs in phase III) | point | — |

Point values at the switching instants:

| Instant | Δ | sin∠(∇W, n_obs) | raw σ_min ≥ | μ_o | Gradients |
|---|---|---|---|---|---|
| Activation | 0.0117694 | 0.254034 | 0.116660 | 0 (enclosure ±9e−36) | — |
| Exit | 0.124833 | 1 − 4.02e−21 | 0.435156 | 0 (enclosure ±9e−36) | **nearly but not exactly** orthogonal: x_eᵀ(x_e−s₀) = 3.168e−11 > 0; exit 6.3e−11 (in V) before the tangent level |

The selected matrix is never closer to singular than at activation.

**Trust base.**
- The decimal arithmetic: `+ − × ÷` with directed rounding; `exp`, `ln` and `sqrt` correctly
  rounded and widened by one ulp. This is libmpdec, per the decimal specification.
- Correct transcription of the formulas (tested above).
- The analytic lemmas of §2.

No floating-point simulation output is used.

## 4. Theorem (exact continuous-time model)

**Theorem [Proved, computer-assisted].** For these data, the submitted model (17)–(18) with zero
auxiliary initialization has a unique forward-complete solution. Along it:

**(a) Symmetry.** z(t) ≡ 0, x₂ = Sx₁, w₂ = Sw₁, and the corresponding duals are equal. This
includes the obstacle duals (exchanged) and the actuator duals (permutation [0, 3, 2, 1]).

**(b) Trajectory.** x₁ follows phases I–III with t_a and t_e as enclosed above. Agent 2 mirrors it.

**(c) Active sets.** The exact active set is:
- {CLF} on [0, t_a) ∪ (t_e, ∞);
- {CLF, near obstacle} on (t_a, t_e), with μ_c, μ_o > 0;
- at t = t_a and t = t_e, the near obstacle row is weakly active (μ_o = 0).

No other row is ever active, and never more than two rows.

**(d) Rank and LICQ.**
- **Gradient independence:** the CLF and near-obstacle gradients are linearly independent on the
  closed interval [t_a, t_e], with Δ ≥ 0.01103, sin∠ ≥ 0.2459 and σ_min(A_I) ≥ 0.1129.
- **LICQ:** it holds for the complete active set at every finite t. On [0, t_a) ∪ (t_e, ∞) this
  follows from ∇W ≠ 0.

**(e) Feasibility and certificates.**
- Every local QP is feasible, and in fact Slater feasible, at every t ≥ 0.
- The switching selection I = {CLF} or {CLF, near obstacle} with η = 0 satisfies Proposition P at
  every t: full row rank, the box, and every omitted row strict, with the margins of I2, II7 and
  III3.
- The multiplier signs of (c) make u_cert the **unique QP minimizer** at every t.

**(f) Safety.**
- Obstacles: H > 0 for all t. The exact-flow infimum of H is H_min = 3.449e−13, so the surface
  clearance is ≈ 7.8e−13 > 0.
- Separation: d ≥ 0.414 > d₀ (the infimum is approached as t → ∞).
- Connectivity: λ₂ ≥ 1.015 > χ.
- Inputs: ‖u‖∞ ≤ 0.040.

**(g) Target.** Entry into the outer target at T_Ω = 92.93465710643433 s, and the agents remain
inside afterwards. q → 0 as t → ∞ but q > 0 at every finite t.

*Proof.*
1. **The candidate.** It is C¹ (L5), and in each phase it satisfies ẋ = u_cert(x, Sx) with z = 0,
   by L2, L3 and the radial formula.
2. **z ≡ 0.** Freeze the candidate path. The auxiliary system τṗ = −Rp − Mᵀy,
   τẏ = [Mp + b]⁺_y has continuous, locally bounded coefficients. Long-approach §3 then gives a
   unique, forward-complete solution: Skorokhod-map contraction on short intervals plus the energy
   bound against finite escape. That argument used no smoothness beyond continuity. Reflection
   with agent exchange is a symmetry of the full row set: the mirror obstacles are exchanged,
   horizontal box rows are kept and vertical box rows are exchanged. Uniqueness then gives
   equivariance, and the mismatch equations τż = −ξz − ω(y_i − y_j) with equal duals give z ≡ 0.
3. **The candidate controls are the actual QP minimizers.** At z = 0, the checks I1–III4 and the
   KKT signs (L2, II6) show that the certified u is the unique minimizer.
4. **Uniqueness.** By §5 the minimizer map (x, z) ↦ u* is locally Lipschitz near the trajectory.
   With the Lipschitz reflection map, the coupled (x, p, y) system is therefore locally unique. A
   continuation argument identifies the candidate with the solution.
5. **Remaining items.** (f) and (g) follow from the certified bounds and L1. ∎

## 5. LICQ, feasibility and Lipschitz regularity in neighbourhoods [Proved]

**Proposition N.** For every finite t ≥ 0 there is an open neighbourhood N_t of (x(t), Sx(t), z = 0)
in (x₁, x₂, z)-space on which:
1. both local QPs are Slater feasible;
2. the active set at the minimizer is contained in A_t, where A_t = {CLF} for t ∉ [t_a, t_e] and
   A_t = {CLF, near obstacle} for t ∈ [t_a, t_e];
3. LICQ holds at the minimizer;
4. the minimizer is a locally Lipschitz, piecewise-smooth function of (x, z).

For t ∉ {t_a, t_e} it is smooth.

*Proof.*
- **Continuity of the row data.** All row data (A_i(x), B_i(x)z + b_i(x)) are C^∞ in
  (x, z) near the trajectory. This includes h, λ₂, β and the gated CLF weight hσ_iσ_j.
- **Continuity of the minimizer (audit addition).** The Slater point below makes the feasible-set map
  lower hemicontinuous; it has compact values (box) and a closed graph. Berge's maximum theorem and strict
  convexity then make the minimizer continuous.
- **Inactive rows stay inactive.** Rows outside A_t have strict slack at the certificate (I2, II7,
  III3, III2). By continuity of the minimizer they remain strictly slack on a neighbourhood.
- **LICQ is open.** The rows in A_t have independent gradients (∇W ≠ 0, or Δ > 0 by II4).
  Independence is an open condition, and every subset of an independent set is independent.
- **Slater point.** Take u_cert − εA_Iᵀ(A_IA_Iᵀ)⁻¹𝟙 for small ε. It satisfies the selected rows
  strictly and keeps the omitted rows strict. This persists on a neighbourhood.
- **Lipschitz minimizer.** Locally the minimizer is the min-norm projection onto at most two
  independent half-spaces. That is a finite family of explicit smooth formulas which agree where
  they meet, hence piecewise smooth and locally Lipschitz. Equivalently, LICQ plus the strongly
  convex objective give Robinson strong regularity. ∎

**What is and is not claimed.**
- **Transitions.** At t_a and t_e the near-obstacle row is active with μ_o = 0, so strict
  complementarity fails exactly on the switching surface B = 0. There the minimizer is Lipschitz
  but not differentiable. LICQ, Slater feasibility and Lipschitz continuity all still hold at and
  around the transitions.
- **No uniform radius.** As t → ∞, ‖∇W‖ → 0 because σ = e^{−1/q} → 0. The neighbourhood radii are
  not claimed to be uniform in time. LICQ fails only in the limit q = 0, which is never reached.
  The gated mismatch weight hσ₁σ₂ keeps the z-sensitivity of the CLF row bounded.
- **No quantitative robustness.** No radius is given for perturbed initial states or nonzero
  allocations. The proposition is local around this trajectory.

## 6. Answers to the requested items

1. **Activation and exit bounds.** t_a and t_e are enclosed to < 4e−37 s (§3; A1, II1–II3, III1).
   Their uniqueness as first crossings comes from the derivative checks.
2. **Gradient independence.** It holds on [t_a, t_e] including the switching instants: II4/II5 and
   the point table. The analytic reason is L4 (rank loss ⇔ collinearity with the target center).
   The certified Δ ≥ 0.01103 keeps the arc away from collinearity. No monotonicity bootstrap is
   needed, because the arc is explicit.
3. **Strict slack of all other rows.** Pair, connectivity, far obstacle and box rows have strict
   slack in every phase (I2, II7, III3), including t → ∞. The near-obstacle row outside
   [t_a, t_e] is strictly slack: I1, III2 and L6. Its slack tends to 0 only at the switching
   instants.
4. **KKT signs.** In phases I and III, μ_CLF = α/X > 0 for q > 0. In phase II, μ_c > 0 on the
   closed arc and μ_o > 0 in the interior; μ_o = 0 at the switching instants.
5. **Neighbourhoods.** LICQ, Slater feasibility and a locally Lipschitz minimizer hold in a
   neighbourhood of every trajectory point, including the transitions (§5). Differentiability fails
   only on the switching surface.
6. **Proof versus numerics.** §§2–5 contain no simulation data. §7 is numerical evidence only.

## 7. Numerical validation of the discretized system [Numerical]

The validated settings are unchanged: dt = 0.001, 20 fast substeps, OSQP eps 1e−8 with
polishing off, an every-step independent HiGHS LP, a 1e−6 normalized residual alert, a 1e−8
symmetry guard and snapshots every 100 steps.

The revised diagnostics were validated before the long run in four ways:
- **Tests.** 9 new tests, 17 existing toy tests and 300 related tests all pass.
- **Default-mode regression.** On the validated long-approach smoke run, `analyze_toy_examples`
  in its default mode reproduces the stored summary and the certificate, row and QP CSVs
  byte-for-byte.
- **Smoke run.** The 5 s smoke run is clean.
- **30 s run.** Switching mode passes on the 30 s run.

**120 s run** (`outputs/toy_examples/circle_obstacle_active_20261116/run`). It completed 120 000
steps without any guard firing, in 384 s wall time at 340 MiB peak memory. All 240 000 QPs are
`optimal` and LP-verified. Each QP was rebuilt from the recorded position and the every-step
monitored z; the reconstruction difference is 0.

| Quantity | Result |
|---|---|
| Target entry (first sample inside) | 92.934 s for both agents (analytic 92.93466; −0.66 ms, Euler); all later samples inside |
| Final positions at 120 s | (−0.887864, ±0.271958), ‖x‖² = 0.86226 |
| ‖x‖² − ½ − q_closed-form | ≤ 1.23e−5 for all t |
| Active-set transitions (both agents) | enter {CLF, obs} at step 7609, leave at step 19330; exactly 2 each |
| Exact-flow t_a / t_e | 7.60827 / 19.33025 s |
| Active sets | {CLF} on 108 279 QPs, {CLF, obs} on 11 721 QPs; never > 2 rows; LICQ failures 0; weakly active rows at samples 0; far obstacle never active |
| Selected σ_min (raw / row-normalized) | 0.11672 / 0.18114, at t = 7.609 s (certified exact-flow bounds 0.1129 / point value 0.11666) |
| Min angle between gradients | 14.72° (certified ≥ 14.24°; point value at activation 14.72°) |
| ‖∇W‖ minimum | 0.4418 at 120 s (q = 0.3623) |
| \|φ\| | 16.80° → 97.80°, non-decreasing at every step |
| Min LP margin overall | 0.05136 at t = 7.736 s; LP binding rows obstacle, connectivity, CLF |
| Min LP margin by phase | before 0.05221; obstacle phase 0.05136; after 0.29909; final 0.41871 |
| LP rechecks | 2400 snapshot recomputations, difference 0 |
| Switching certificate | pass at 120 000/120 000 QPs per agent; KKT optimal at all; rule equals exact active set at all QPs; negative multipliers 0 |
| Certificate accuracy | equals exact minimizer to 1.9e−16; differs from OSQP by ≤ 6.0e−8 |
| Certificate margins | min omitted slack 0.2953 on {CLF, obs}; 6.1e−7 on {CLF}, which is the near-obstacle row next to a switch |
| CLF-only selection | fails at exactly the 11 721 obstacle-active QPs per agent, all LP-feasible: **failure of a sufficient condition, not infeasibility** |
| Snapshot P (existing analyzer, switching mode) | 2400/2400 pass, KKT optimal (2166 CLF-only, 234 CLF+obstacle) |

Signed residuals at the applied OSQP controls, over all 240 000 QPs:

| Row | Max raw | Max normalized | Positive count | Alerts (>1e−6) |
|---|---:|---:|---:|---:|
| CLF | +3.38e−8 | +9.81e−9 | 195 648 | 0 |
| Near obstacle | +3.45e−9 | +7.63e−9 | 6 734 per agent | 0 |
| Far obstacle | < 0 | ≤ −0.5630 (phase II) | 0 | 0 |
| Pair | −0.1342 | −0.2346 | 0 | 0 |
| Connectivity | −0.4561 | −0.2953 | 0 | 0 |
| Box (worst) | −0.9611 | −0.9611 | 0 | 0 |

The positive values are OSQP accuracy on active rows and every one is kept in the counts. From
t ≈ 66 s the CLF residual and the OSQP–exact gap step up to ~1e−8, still two orders below the alert.

By phase, the observed maxima lie inside the certified bounds. Phase I: pair −0.3294 vs
≤ −0.3286, connectivity −0.3878 vs ≤ −0.3873. Phase II: pair −0.3295 vs ≤ −0.3224, connectivity
−0.2953 vs ≤ −0.2950, box −0.9611 vs ≤ −0.9602. Phase III: pair −0.2346 vs ≤ −0.1553 (the
certified bound covers t → ∞), connectivity −0.3107 vs ≤ −0.3076.

**Mismatch.**
- z_pair and z_c are exactly 0 at all 120 001 steps.
- z_clf is 0 until 9.671 s. During the obstacle phase it is rounding noise of at most 8.7e−18. It
  decays to the subnormal floor 1.9e−322 by about 15 s, is re-excited at 98.6 s (after target
  entry) to ≤ 2.9e−20, and trends down to 2.0e−21 by 120 s.
- It is exactly antisymmetric: |z₀ + z₁| ≤ 6e−36.
- This matches the validated obstacle-free long-approach run, which had 3.5e−20 in the same window.
- Dual differences: pair 0, connectivity 0, CLF ≤ 4.9e−17.
- Obstacle and actuator dual reflection error ≤ 1.7e−16, while the near-obstacle duals reach
  0.2894. Far-obstacle and actuator duals stay 0.
- w and physical reflection errors are ≤ 4.5e−17 and 5.6e−17.
- No variable was reset.

**Geometry.**
- Minimum separation 0.5439. This is not yet the asymptotic 0.414, which is approached only as
  t → ∞.
- Minimum λ₂ 1.01526.
- Maximum ‖u‖∞ 0.0389 and ‖u‖₂ 0.0502.
- Outward bulge 0.161.
- Final polar angle 17.03014°, against the certified exit ray at 17.03013°.

**Where the discretization differs from the exact flow.**
- **Clearance.** The numerical minimum clearance is 3.6e−7, whereas the exact flow gives 7.8e−13.
  The explicit-Euler term dt²‖u‖² holds H near dt‖u‖²/2 ≈ 1.5e−7.
- **Exit time.** The larger H moves the exit condition m = HX/α, so the discrete exit occurs about
  1 ms early. The last active sample is 19.329, against t_e = 19.33025.
- **Neither affects the conclusions.** These effects are consistent with the theorem, but the
  theorem does not cover the discrete Euler/OSQP system.

## 8. Limits

- **The safety margin is tiny.** The exact flow comes within ~7.8e−13 of the obstacle surface,
  strictly positive but tiny. This follows from γ₂ = 2 acting over an 11.7 s sliding phase. It is
  a property of the unchanged controller, not a numerical artefact. It should be stated if the
  example is shown to collaborators.
- **The proof is computer-assisted.** It relies on the stated trust base. It covers the exact
  model only, not Euler integration, OSQP tolerances or the revised robust model with δ_c > 0.
- **The result is local.** Perturbed initial states and nonzero allocations are covered only
  qualitatively, by the neighbourhoods of §5. No uniform-in-time robustness radius is established.

## 9. Files and reproduction

New files (untracked; nothing committed):
- `analysis/toy_certificates.py`
- `analysis/analyze_obstacle_active_toy.py`
- `analysis/obstacle_active_interval_proof.py`
- `tests/test_toy_certificates.py`
- this note and the config

`analysis/analyze_toy_examples.py` gained an opt-in `--certificate switching` mode. Its default
mode is regression-identical.

Outputs and commands: `outputs/toy_examples/circle_obstacle_active_20261116/` (`smoke`,
`short30`, `run`, `proof/interval_proof_final.json`, `figures/circle_trajectories_120s.{pdf,png}`
and `provenance.json`, which records every command and file hash).

```bash
export MPLCONFIGDIR=/tmp/tcns_mpl
.venv/bin/python -m analysis.obstacle_active_interval_proof --out <new>/interval_proof.json
.venv/bin/python -m diagnostics.run_toy_example --config experiments/toy_examples/configs/same_side_circle_obstacle_active.yaml --out <new>/run --max-steps 120000 --snapshot-every 100 --osqp-eps 1e-8 --osqp-polishing off --alert 1e-6
.venv/bin/python -m analysis.analyze_toy_examples --run <new>/run --out <new>/run/toy_analysis_switching --certificate switching
.venv/bin/python -m analysis.analyze_obstacle_active_toy --run <new>/run --out <new>/run/obstacle_analysis --workers 8 --proof <new>/interval_proof.json
.venv/bin/python -m analysis.plot_toy_trajectory --data <new>/run --output-dir <new>/figures --zoom together
```
