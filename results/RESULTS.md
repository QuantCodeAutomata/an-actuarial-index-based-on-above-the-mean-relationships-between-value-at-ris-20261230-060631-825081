# Results

**Paper:** Georgios I. Papayiannis and Georgios Psarrakos, *An actuarial index based on above the mean
relationships between Value at Risk and Expected Shortfall* (2026), arXiv:2507.13562v3.

Verdicts: *reproduced* = within 10% of the paper's value with the same sign and the paper's qualitative
statement holds; *not reproduced* = opposite sign, more than 50% away, or the statement does not hold;
*partially reproduced* otherwise. Where the paper gives a statement rather than a number, the verdict
refers to the statement. "Read from Figure" values are approximate readings of a plot.

## Numerical computation and validation of the theta-index for standard parametric loss models, and theta-ordering comparisons

Nine loss families (Examples 1-9, Section 6), checked against direct quadrature of the definition.
No market data. Files: `exp1_metrics.json`, `exp1_table1_comparison.csv`, `exp1_validation.csv`,
`exp1_es_ratios.csv`, `exp1_family_ordering.csv`, `exp1_transformations.csv`, `exp1_profile_values.csv`,
`exp1_figure1_shape_invariant.png`, `exp1_figure2_shape_varying.png`, `exp1_figure3_es_ratio.png`.

| Metric | Paper | This repository | Verdict |
|---|---|---|---|
| Table 1 entries equal at the printed precision | 120 | 116 of 120 | partially reproduced (four entries below) |
| Gamma(20), p = 0.90 | 0.0500 | 0.0450 | reproduced (10.0% below) |
| Pareto II(2), p = 0.95 | 0.0555 | 0.0905 | not reproduced |
| Pareto II(4), p = 0.95 | 0.0164 | 0.0451 | not reproduced |
| Pareto II(10), p = 0.95 | 0.0138 | 0.0315 | not reproduced |
| Closed forms vs. definition, max relative error | equal | 1.6e-10 | reproduced |
| Lower end of D_X^+, max absolute error | formulas of Examples 1-9 | 2.4e-14 | reproduced |
| Location-scale invariance, max relative error | exact | 1.3e-10 | reproduced |
| Convex/concave transformation inequalities | hold | 15 of 15 | reproduced |
| Strictly decreasing models (Proposition 4) | all | 24 of 24 | reproduced |
| Derivative formula of Proposition 4, max relative error | exact | 9.7e-8 | reproduced |
| Families ordered by shape parameter at all levels | yes | 6 of 6 | reproduced |
| LogNormal(1) vs. t(2) ordering reverses between p = 0.90 and 0.95 | yes | 0.1440 > 0.1250; 0.0478 < 0.0556 | reproduced |
| R_p LN(1)/LN(0.5) at p = 0.80, 0.85, 0.90, 0.95, 1.00 (Figure 3) | 3.2, 3.4, 3.6, 4.0, 8.5 | 3.17, 3.35, 3.59, 4.00, 8.50 | reproduced |
| R_p LN(1)/t(2) at p = 0.80, 0.85, 0.90, 0.9259, 1.00 (Figure 3) | 1.06, 1.09, 1.12, 1.13, 0.38 | 1.058, 1.095, 1.124, 1.129, 0.370 | reproduced |
| Crossing level p* | 0.9259 | 0.92587 | reproduced |
| R at p* | 1.1293 | 1.1293 | reproduced |

The four differing Table 1 entries disagree with the paper's own formulas (Example 8 for Pareto II,
Example 6 for Gamma): the closed forms here agree with quadrature of the definition, for example
Pareto II(2) at p = 0.95 is 0.05 / (1 - 2 sqrt(0.05)) = 0.0905. All other entries of the same columns
match.

## Nonparametric estimation of the theta-index: plug-in estimator, kernel smoothing, strong consistency, and Theorem 2 integral representations

Plug-in estimator of equation (6), kernel version of Remark 3, consistency (Theorem 1) and the
representations of Theorem 2 on simulated Exponential, Normal, LogNormal(0.5), LogNormal(1) and
Pareto II(2) samples (500 replications, n = 100 to 100,000). The paper reports no numbers for these.
Files: `exp2_*.csv`, `exp2_metrics.json`, `exp2_consistency.png`, `exp2_kernel_smoothing.png`.

| Metric | Paper statement | This repository | Verdict |
|---|---|---|---|
| Series (model, level) with decreasing RMSE | strong consistency (Theorem 1) | 15 of 15, median log-log slope -0.51 | reproduced |
| Max absolute relative bias at n = 100,000 | vanishes | 0.0028 | reproduced |
| Max relative RMSE at n = 100,000 | vanishes | 0.111 (smallest share within a 10% band: 0.74) | reproduced |
| Largest trajectory error at p = 0.95, n from 100,000 to 1,000,000 | vanishes | 0.072 (1.06 for n from 200 to 1,000) | reproduced |
| Equations (7)-(8), max relative error with the closed-form profile | exact | ES 3.8e-12, VaR 1.3e-15 | reproduced |
| Identity (9), max relative error | exact | 5.7e-12 | reproduced |
| dES_p/dp = (ES_p - VaR_p)/(1-p), max relative error | exact | 6.4e-8 | reproduced |
| Theorem 2 from the plug-in profile, max RMS relative error at n = 100,000 | nonparametric use possible | 0.037 (ratios computed directly from the sample: 0.037) | reproduced |
| Theorem 2 from the kernel profile, same measure | nonparametric use possible | 0.358 | not reproduced |
| Kernel/plug-in ratio of RMSE | smoother for small samples (Remark 3) | 0.23 to 0.83 | reproduced |
| Kernel/plug-in ratio of local fluctuation | smoother | 0.21 to 0.55 | reproduced |
| Kernel/plug-in ratio of median absolute error | not stated | 1.06 to 2.60 | (no paper value) |

The error of the kernel route comes from boundary bias of the Nadaraya-Watson weights: applying the
same smoother to the exact profile gives a VaR-ratio error of 0.359
(`exp2_theorem2_smoothing_bias.csv`). The smoother lowers RMSE and fluctuation but raises the typical
(median) error.

## Euler risk contributions for VaR via the theta-index and FES: Monte Carlo validation of allocation formulas and the coherent FES upper bound

Three LogNormal components (log-sigma 0.3, 0.6, 1.0) with a Gaussian copula (correlation 0, 0.5,
0.9), p = 0.95, 0.99, 0.995, 1,000,000 scenarios and 50 replications (Section 4). The paper reports no
numbers for this section. VaR_j = E[X_j | X = VaR_p] is estimated by local-linear Gaussian-kernel
regression; since the components add up to the regressor, these estimates add up to VaR_p, so the
equation (19) row holds by construction. Files: `exp3_*.csv`, `exp3_metrics.json`, `exp3_upper_bounds.png`,
`exp3_var_contribution_stability.png`.

| Metric | Paper statement | This repository | Verdict |
|---|---|---|---|
| FES_p(X; theta_p(X)) vs. VaR_p(X), max relative gap | equal (equation 18) | 3.3e-16 | reproduced |
| FES contributions add up to FES, max relative error | equal (Proposition 7) | 3.6e-14 | reproduced |
| FES contribution vs. numerical derivative, max relative error | equation (17) | 1.9e-4 | reproduced |
| Sum of theta contributions (equation 19), relative to the sum of their absolute values | zero (Proposition 9) | at most 3.2e-13 | reproduced |
| Sum of theta contributions from numerical differentiation, same measure | zero (Proposition 9) | 0.05 to 0.40 across the nine cases | not reproduced (differencing noise) |
| Sum of kernel VaR_j vs. VaR, max relative gap | full allocation | 2.8e-15 | reproduced |
| Sum of equation (20) VaR_j (numerical theta_j) vs. VaR, max relative gap | full allocation | 9.7e-3 | reproduced |
| Equation (20) vs. kernel VaR_j, max gap in Monte Carlo standard deviations | equal (Proposition 8(ii)) | 0.25 | reproduced |
| Standard deviation of equation (20) over kernel estimate (range; median) | equation (20) is more stable (Remark 7) | 1.06 to 5.13; 1.74 | not reproduced |
| RMSE of equation (20) over kernel estimate, median | more accurate | 1.73 | not reproduced |
| VaR <= sum FES_i <= sum ES_i, share of replications | holds (Proposition 10) | 1.00 | reproduced |
| Position of sum FES_i between VaR and sum ES_i | less conservative than sum ES (Remark 8) | 0.04 to 0.33 | reproduced |
| Sign rule of Remark 6 | holds | one violation, in a case with VaR_j below E[X_j]; none with VaR_j above E[X_j] | reproduced where VaR_j > E[X_j] |

Remark 7: equation (20) needs theta_p(X_j|X), obtained by simple differentiation of the theta-index.
Here this is a finite difference of theta_p(X + h X_j), and the resulting VaR_j is numerically a
central difference of VaR estimates (correlation at least 0.998 between the two). It therefore carries
the noise of differencing empirical quantiles, which exceeds that of kernel averaging over the tested
bandwidths and steps (`exp3_var_contribution_stability.csv`). The paper does not specify the Monte
Carlo differentiation scheme; a smoother scheme may behave differently.

## Threshold-based theta-index analysis: GPD characterization, relative decay rate, ratio bounds, and curvature-based regime classification

Proposition 6 and Section 5 on GP(alpha, 1) with alpha = 0.5, 0.25, 0.001, -0.25, -0.5 and a
LogNormal(1) comparison model, 100,000 observations, 200 replications for the empirical ratios.
The paper reports no numbers for these simulations. Files: `exp4_*.csv`, `exp4_metrics.json`,
`exp4_theta.png`, `exp4_decay_rate.png`, `exp4_curvature.png`.

| Metric | Paper statement | This repository | Verdict |
|---|---|---|---|
| Equation (12) vs. definition, max relative error | equal for GPD (Proposition 6) | 4.4e-15 | reproduced |
| Threshold form vs. level form, max relative error | equal (equation 23) | 1.6e-15 | reproduced |
| Empirical mean excess vs. alpha u + beta, max relative error | affine | 0.063 | reproduced |
| Equation (24) vs. numerical derivative, max relative error | equal | 7.9e-6 | reproduced |
| Decay rate negative at all thresholds | yes | yes | reproduced |
| Ratio integral of Proposition 11, max relative error | equal | 5.6e-15 | reproduced |
| Exact and empirical ratios within the m/M bounds | yes | all; share 1.00 | reproduced |
| Sign of the curvature criterion, exact curves | Proposition 12 | correct for every model | reproduced |
| Sign of the criterion from estimated curves, alpha away from 0 | Proposition 12 | correct at every point | reproduced |
| Near-exponential tail (alpha = 0.001), share labelled transition at epsilon = 0.25 | transition regime (Remark 9) | exact 1.00; empirical 0.68 | partially reproduced |

## Empirical analysis of the Danish fire insurance dataset with the theta-index framework

`danishuni` from the CASdatasets package (2,167 losses, 1980-1990, millions of DKK in 1985 prices).
Thresholds 10 to 120, attachment pairs u2 = u1 + 15, single GPD fit above the 0.90 quantile (shape
0.58, scale 4.51). Files: `exp5_*.csv`, `exp5_metrics.json`, `exp5_descriptive.png`,
`exp5_mean_excess_theta_hill.png`, `exp5_decay_ratio_bounds.png`, `exp5_regimes.png`. The text of
Section 7 states no values of theta(u), so the comparison uses readings of the figures.

| Metric | Paper (read from Figure) | This repository | Verdict |
|---|---|---|---|
| Observations | 2,167 | 2,167 | reproduced |
| Q1, median, Q3 (Figure 4) | about 1.3, 1.8, 3 | 1.32, 1.78, 2.97 | reproduced |
| Mean excess at u = 10, 20, 30, 40, 50 (Figure 5) | about 15, 25, 43, 53, 72 | 14.1, 24.6, 42.9, 52.5, 62.8 | partially reproduced (u = 50 is 13% lower) |
| theta(u) at u = 10, 20, 30 (Figure 5) | about 0.107, 0.024, 0.012 | 0.1071, 0.0246, 0.0112 | reproduced |
| theta(u) at u = 40, 50, 60 (Figure 5) | about 0.0065, 0.0045, 0.003 | 0.0066, 0.0044, 0.0031 | reproduced |
| theta(u) decreasing on [10, 60] | yes | no violation | reproduced |
| Hill tail index range (Figure 5) | about 1.3 to 2.0 | 1.30 to 1.97 | reproduced |
| Hill tail index at k = 10 (Figure 5) | about 1.7 | 1.48; 1.73 with the k-th largest loss as threshold | partially reproduced (main estimator) |
| Decay rate at u = 10, 20, 30, 40, 50 (Figure 6) | about -0.22, -0.10, -0.065, -0.05, -0.037 | -0.222, -0.101, -0.061, -0.046, -0.037 | reproduced |
| GPD-based decay rate close to the empirical one | yes | median gap 5%, largest 12% | reproduced |
| theta ratio at attachment 5.5, 10, 15, 20, 30 (Figure 6) | about 20, 6.5, 3.9, 2.8, 2.0 | 19.9, 6.3, 3.86, 2.84, 2.08 (at 30.5) | reproduced |
| Small departures from the bounds at high attachments | observed | none; share within bounds 1.00 | not reproduced |
| Range u in [10, 35.5]: increasing mean excess (Figure 7) | labelled e' > 0 | 90% of points | reproduced |
| Range [35.5, 69]: transition (Figure 7) | labelled transition | 16% of points; 84% increasing | not reproduced |
| Range [69, 120]: constant mean excess (Figure 7) | labelled e' ~ 0 | 3% transition; 94% decreasing | not reproduced |
| theta at p = 0.95 (Figure 7) | about 0.107 | 0.109 | reproduced |
| theta at p = 0.975 (Figure 7, lower right) | about 0.002 | 0.038 | not reproduced |
| Regime transitions above p = 0.95 | transition, then e' ~ 0 | transition for 0.95-0.96, then increasing up to 0.99 | not reproduced |

Regime labels: the shares depend on the smoothing window and the tolerance
(`exp5_regime_shares.csv`; windows 10, 20, 30 million DKK, epsilon 0.1, 0.25, 0.5). In none of these
combinations do the middle and upper ranges reproduce both labels of Figure 7. The curvature here does
not show the oscillations of Figure 7 at the same amplitude. The paper specifies neither the smoother nor the labelling rule, so
the cause of the label differences is not identified.

Probability coordinates: the level-based theta at p equals theta(u) at u = VaR_p, so theta(0.975) is
theta at u = 16.1. The lower panels of Figure 7 instead repeat the shape of the upper panels, as if
u = 10 to 120 had been relabelled linearly as p = 0.95 to 0.999.

## Deviations from the paper

- Weibull (Example 7): the printed distribution function is not a valid one; the standard
  F(x) = 1 - exp(-(lambda x)^alpha) is used, which reproduces the Weibull columns of Table 1.
- Parameters that do not affect the index or that the paper does not specify (location and scale values,
  invariance and transformation checks) are listed in `src/config.py`. The level p = 1.00 of Figure 3 is
  evaluated at p = 0.9999.
- Equation (6): the bracket in the order-statistic index is the ceiling, with order statistics taken in
  descending order, as in the paper's proof of Theorem 1.
- Kernel estimator (Remark 3): 50 levels starting 0.05 above the lower end of D_X^+, no boundary
  correction, bandwidth 1.06 sd(p_k) m^(-1/5), with 0.25 and 0.5 times this value as sensitivity cases.
- Consistency, allocation and threshold simulations: models, sample sizes, replications, levels,
  dependence, bandwidths, derivative steps and tolerances are not specified in the paper
  (`src/config.py`). VaR_j is estimated by local-linear Gaussian-kernel regression. The theta
  contributions are computed from equation (19) with these estimates, and by finite differences for the
  route of equation (20).
- Curvature (Sections 5 and 7): equation (27) with a Savitzky-Golay estimate of the slope of the
  empirical mean excess. A smoothed second difference of log theta is reported as a sensitivity case.
- GPD-based curves: maximum-likelihood fit; the paper does not specify the method or threshold. For the
  Danish data one fit above the 0.90 quantile is the main curve, with a refit at each threshold as a
  comparison.
- Ratio bounds (Figure 6): the paper does not specify the pairs; u2 = u1 + 15 reproduces the ratio at
  the first attachment level.
- Hill plot (Figure 5): the tail index 1/gamma with the (k+1)-th largest loss as threshold, with an
  asymptotic-normal 95% band (the paper does not specify the band). The k-th-largest-threshold variant,
  which follows Figure 5 more closely at small k, is reported beside it.

## Not reproduced

- Table 1: the entries for Pareto II(2), (4) and (10) at p = 0.95 (they disagree with Example 8).
- Proposition 9 for theta contributions obtained by numerical differentiation (they sum to zero only up
  to differencing noise).
- Remark 7: the lower variance of VaR contributions from equation (20) compared with kernel estimation.
- Section 7: the departures from the Proposition 11 bounds (Figure 6), the transition and e' ~ 0 labels
  of the middle and upper threshold ranges (Figure 7), and the lower, probability-level panels of
  Figure 7.
