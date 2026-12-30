"""Experiment parameters. Probability levels and thetas are dimensionless,
thresholds and losses are in the units of the loss variable."""

# --- Shared -------------------------------------------------------------------
# Random seed of all simulations (integer); not specified in the paper.
SEED = 20261230
# Relative tolerance of adaptive quadrature (dimensionless); not specified in the paper.
QUAD_RTOL = 1e-11
# Maximum number of quadrature subintervals (count); not specified in the paper.
QUAD_LIMIT = 500

# --- Experiment 1: parametric loss models (paper Section 6) --------------------
# Probability levels of the theta-index table (dimensionless); paper Table 1.
TABLE1_LEVELS = (0.90, 0.95, 0.975, 0.99, 0.995)
# Levels of the profile value table (dimensionless); axis ticks of paper Figures 1-2.
FIGURE_LEVELS = (0.80, 0.85, 0.90, 0.95)
# Range of the plotted theta profiles (dimensionless); paper Figures 1-2.
PROFILE_P_MIN = 0.80
PROFILE_P_MAX = 0.999
# Number of grid points of each plotted profile (count); not specified in the paper.
PROFILE_POINTS = 200
# Uniform support [a, b] (loss units), with a + b >= 0; paper Example 1, values not specified in the paper.
UNIFORM_SUPPORT = (0.0, 1.0)
# Normal mean and standard deviation (loss units), mean > 0; paper Example 2, values not specified in the paper.
NORMAL_PARAMS = (1.0, 1.0)
# Exponential rate (1 / loss units); paper Example 3, value not specified in the paper.
EXPONENTIAL_RATE = 1.0
# Student-t degrees of freedom (dimensionless); paper Table 1.
STUDENT_NU = (2.0, 4.0, 20.0)
# LogNormal log-scale sigma (dimensionless); paper Table 1.
LOGNORMAL_SIGMA = (0.2, 0.5, 1.0)
# Weibull shape (dimensionless); paper Table 1.
WEIBULL_ALPHA = (0.75, 1.5, 10.0)
# Gamma shape (dimensionless); paper Table 1.
GAMMA_ALPHA = (0.25, 0.5, 1.5, 20.0)
# GEV shape xi (dimensionless); paper Table 1.
GEV_XI = (-1.0, 0.0, 0.2, 0.4)
# Pareto II (Lomax) shape (dimensionless); paper Table 1.
PARETO_ALPHA = (1.5, 2.0, 4.0, 10.0)
# Location shift and scale factor of the invariance check (loss units, dimensionless); not specified in the paper.
INVARIANCE_SHIFT = 3.0
INVARIANCE_SCALE = 2.5
# Gamma shape and rate of the base loss of the transformation check; not specified in the paper.
TRANSFORM_BASE_GAMMA = (2.0, 4.0)
# Levels of the transformation check (dimensionless); not specified in the paper.
TRANSFORM_LEVELS = (0.90, 0.95, 0.99)
# Points per D_X^+ interval of the monotonicity and derivative checks (count); not specified in the paper.
MONOTONICITY_POINTS = 60
# Upper end of the monotonicity grid (dimensionless); not specified in the paper.
MONOTONICITY_P_MAX = 0.999
# Half-width of the central difference in p, as a fraction of 1 - p (dimensionless); not specified in the paper.
DERIVATIVE_STEP = 1e-4
# Levels of the mean-centred ES ratio (dimensionless); paper Figure 3.
RATIO_LEVELS = (0.80, 0.85, 0.90, 0.925, 0.95)
# Level that stands for p -> 1 in the ratio figure (dimensionless); not specified in the paper.
RATIO_P_END = 0.9999
# Bracket that contains the crossing of the t(2) and LogNormal(1) profiles (dimensionless); paper Figure 3.
CROSSING_BRACKET = (0.90, 0.95)
# Reported theta values, one row per level of TABLE1_LEVELS and one column per model in
# table order (Exp, Normal, Uniform, t, LogNormal, Weibull, Gamma, GEV, Pareto); paper Table 1.
PAPER_TABLE1 = (
    (0.0767, 0.0369, 0.0125, 0.1250, 0.0630, 0.0406, 0.0490, 0.0737, 0.1440, 0.1064, 0.0541,
     0.0267, 0.1422, 0.0989, 0.0684, 0.0500, 0.0059, 0.0613, 0.0998, 0.1745, 0.5655, 0.2721,
     0.1332, 0.0946),
    (0.0250, 0.0127, 0.0028, 0.0555, 0.0251, 0.0144, 0.0170, 0.0255, 0.0478, 0.0336, 0.0181,
     0.0091, 0.0398, 0.0306, 0.0227, 0.0155, 0.0014, 0.0212, 0.0355, 0.0620, 0.1687, 0.0555,
     0.0164, 0.0138),
    (0.0092, 0.0048, 0.0007, 0.0263, 0.0110, 0.0056, 0.0065, 0.0099, 0.0184, 0.0123, 0.0068,
     0.0034, 0.0137, 0.0110, 0.0085, 0.0059, 0.0003, 0.0081, 0.0142, 0.0255, 0.0672, 0.0366,
     0.0177, 0.0120),
    (0.0027, 0.0014, 0.0001, 0.0102, 0.0039, 0.0018, 0.0020, 0.0031, 0.0058, 0.0036, 0.0020,
     0.0010, 0.0038, 0.0032, 0.0026, 0.0018, 0.0001, 0.0025, 0.0047, 0.0088, 0.0232, 0.0125,
     0.0058, 0.0037),
    (0.0011, 0.0006, 0.0000, 0.0050, 0.0019, 0.0008, 0.0008, 0.0013, 0.0025, 0.0015, 0.0008,
     0.0004, 0.0015, 0.0013, 0.0011, 0.0008, 0.0000, 0.0011, 0.0021, 0.0041, 0.0109, 0.0058,
     0.0026, 0.0016),
)
# Printed precision of the table entries (dimensionless); paper Table 1.
TABLE1_DECIMALS = 4
# Ratio R_p read from paper Figure 3 at p = 0.80, 0.85, 0.90, 0.95, 1.00 for LogNormal(1) over LogNormal(0.5).
PAPER_RATIO_LN_LEVELS = (0.80, 0.85, 0.90, 0.95, 1.00)
PAPER_RATIO_LN = (3.2, 3.4, 3.6, 4.0, 8.5)
# Ratio R_p read from paper Figure 3 at p = 0.80, 0.85, 0.90, 0.9259, 1.00 for LogNormal(1) over t(2).
PAPER_RATIO_T_LEVELS = (0.80, 0.85, 0.90, 0.9259, 1.00)
PAPER_RATIO_T = (1.06, 1.09, 1.12, 1.13, 0.38)
# Crossing level and ratio there (dimensionless); paper Section 6, Figure 3.
PAPER_CROSSING_P = 0.9259
PAPER_CROSSING_RATIO = 1.1293

# --- Experiment 2: nonparametric estimation (paper Section 3) ------------------
# Simulated loss models as (label, family, shape); not specified in the paper.
EXP2_MODELS = (
    ("Exp", "exponential", None),
    ("Normal", "normal", None),
    ("LogNormal(0.5)", "lognormal", 0.5),
    ("LogNormal(1)", "lognormal", 1.0),
    ("Pareto(2)", "pareto", 2.0),
)
# Sample sizes of the consistency study (count); not specified in the paper.
SAMPLE_SIZES = (100, 500, 1000, 5000, 20000, 100000)
# Monte Carlo replications per model and sample size (count); not specified in the paper.
REPLICATIONS = 500
# Probability levels of the consistency study (dimensionless); not specified in the paper.
CONSISTENCY_LEVELS = (0.90, 0.95, 0.99)
# Smallest n(1-p) for which an estimate is reported (count of exceedances); not specified in the paper.
MIN_EXPECTED_EXCEEDANCES = 10
# Relative half-width of the tolerance band around the true theta (dimensionless); not specified in the paper.
TOLERANCE_BAND = 0.10
# Sample size of the single-sample trajectories (count); not specified in the paper.
TRAJECTORY_N = 1_000_000
# Level of the single-sample trajectories (dimensionless); not specified in the paper.
TRAJECTORY_LEVEL = 0.95
# Number of kernel-smoother levels p_k (count); not specified in the paper.
KERNEL_LEVELS = 50
# Distance of the first p_k above the lower end of D_X^+ (dimensionless); not specified in the paper.
KERNEL_DOMAIN_MARGIN = 0.05
# Sample sizes of the kernel-smoother study (count); not specified in the paper.
KERNEL_SAMPLE_SIZES = (200, 500)
# Multiples of the Silverman bandwidth in the sensitivity check (dimensionless); 1.0 is the rule of paper Remark 3.
BANDWIDTH_MULTIPLIERS = (0.25, 0.5, 1.0)
# Factor of the normal-reference Silverman rule h = c * sd(p_k) * m^(-1/5); paper Remark 3 names the rule.
SILVERMAN_FACTOR = 1.06
# Models of the Theorem 2 check; not specified in the paper.
THEOREM2_MODELS = (("LogNormal(1)", "lognormal", 1.0), ("Pareto(2)", "pareto", 2.0))
# Base level p0 and upper levels p of the Theorem 2 check (dimensionless); not specified in the paper.
THEOREM2_P0 = 0.90
THEOREM2_LEVELS = (0.925, 0.95, 0.975, 0.99)
# Grid points of the empirical theta profile on [p0, max p] (count); not specified in the paper.
THEOREM2_GRID_POINTS = 200
# Sample sizes and replications of the empirical Theorem 2 check (count); not specified in the paper.
THEOREM2_SAMPLE_SIZES = (5000, 20000, 100000)
THEOREM2_REPLICATIONS = 200

# --- Experiment 3: Euler risk contributions (paper Section 4) ------------------
# Log-scale sigmas of the d = 3 lognormal components, log-mean 0 (dimensionless); not specified in the paper.
MARGINAL_SIGMAS = (0.3, 0.6, 1.0)
# Equicorrelation of the Gaussian copula (dimensionless); not specified in the paper.
CORRELATIONS = (0.0, 0.5, 0.9)
# Probability levels of the allocation study (dimensionless); not specified in the paper.
ALLOCATION_LEVELS = (0.95, 0.99, 0.995)
# Scenarios per replication (count); not specified in the paper.
ALLOCATION_SCENARIOS = 1_000_000
# Monte Carlo replications (count); not specified in the paper.
ALLOCATION_REPLICATIONS = 50
# Kernel bandwidths of E[X_j | X = VaR] relative to VaR (dimensionless); not specified in the paper.
KERNEL_REL_BANDWIDTHS = (0.005, 0.01, 0.02)
# Main relative bandwidth (dimensionless); not specified in the paper.
KERNEL_REL_BANDWIDTH_MAIN = 0.01
# Truncation of the Gaussian kernel window (multiples of the bandwidth); not specified in the paper.
KERNEL_TRUNCATION = 5.0
# Central-difference steps h of theta_p(X + h X_j) (dimensionless); not specified in the paper.
DERIVATIVE_STEPS = (0.02, 0.05, 0.10)
# Main central-difference step (dimensionless); not specified in the paper.
DERIVATIVE_STEP_MAIN = 0.05
# Fixed theta for the FES contribution identity, paper equation (17); value not specified in the paper.
FES_TEST_THETA = 0.10
# Nodes per dimension and half-width of the reference quadrature over the latent normals; not specified in the paper.
REFERENCE_NODES = 801
REFERENCE_HALF_WIDTH = 8.0

# --- Experiment 4: threshold analysis (paper Section 5) ------------------------
# GP(alpha, beta) mean-excess slopes and intercept (Nair et al. parameterization); values not specified in the paper.
GPD_ALPHAS = (0.5, 0.25, 0.001, -0.25, -0.5)
GPD_BETA = 1.0
# Levels whose quantiles define the thresholds u (dimensionless); not specified in the paper.
EXP4_THRESHOLD_LEVELS = (0.75, 0.90, 0.95, 0.975, 0.99)
# Number of points of the continuous threshold grid (count); not specified in the paper.
EXP4_GRID_POINTS = 200
# Level of the largest threshold of the continuous grid (dimensionless); not specified in the paper.
EXP4_GRID_MAX_LEVEL = 0.995
# Sample size per simulated model (count); not specified in the paper.
EXP4_SAMPLE_SIZE = 100_000
# Replications of the empirical ratio-bound check (count); not specified in the paper.
EXP4_REPLICATIONS = 200
# Tolerances of the transition regime (dimensionless); paper Remark 9, values not specified in the paper.
TRANSITION_EPSILONS = (0.1, 0.25, 0.5)
# Relative step (fraction of u - mu) of the finite-difference check of equations (24) and (27); numerical setting.
EXP4_DIFF_STEP = 1e-4
# Relative slack of the bound checks (dimensionless); numerical setting.
BOUND_RTOL = 1e-10
# Highest level of the GPD-versus-empirical summary metric (dimensionless); not specified in the paper.
EXP4_FIT_REPORT_LEVEL = 0.975
# Affine sub-cases (name, alpha, beta, tail family, tail parameters) of paper Section 3; parameter values not specified in the paper.
GPD_SUBCASES = (
    ("Exponential(lambda=1)", 1e-9, 1.0, "exponential", 1.0),
    ("Pareto II(a=3, kappa=2)", 0.5, 1.0, "pareto", (3.0, 2.0)),
    ("Rescaled Beta(c=3, omega=4)", -0.25, 1.0, "beta", (3.0, 4.0)),
    ("Uniform[0, 2]", -0.5, 1.0, "beta", (1.0, 2.0)),
)
# Scaled curvature below minus this value switches the axis to symmetric-log with this linear width; plotting setting.
CURVATURE_PLOT_LINTHRESH = 3.0
# Non-affine mean-excess comparison model: LogNormal sigma (dimensionless); not specified in the paper.
EXP4_LOGNORMAL_SIGMA = 1.0
# Savitzky-Golay window of the empirical mean-excess slope as a fraction of the grid range; not specified in the paper.
EXP4_SMOOTHING_FRACTION = 0.3

# --- Experiment 5: Danish fire losses (paper Section 7) ------------------------
# Mean-excess plot thresholds in million DKK: first, last and step; not specified in the paper.
DANISH_U_MIN = 1.0
DANISH_U_MAX = 120.0
DANISH_U_STEP = 0.5
# Theta curve: first threshold (million DKK); paper Figure 5 starts near 10.
DANISH_THETA_U_MIN = 10.0
# Level whose quantile is the first threshold of the decay and ratio curves (dimensionless); paper Figure 6.
DANISH_DECAY_LEVEL = 0.90
# Largest threshold of the decay and ratio curves (million DKK); paper Figure 6.
DANISH_DECAY_U_MAX = 57.0
# Threshold range of the curvature panels (million DKK); paper Figure 7.
DANISH_CURVE_U_MIN = 10.0
DANISH_CURVE_U_MAX = 120.0
# Threshold ranges labelled e' > 0, transition and e' ~ 0 in paper Figure 7 (million DKK).
PAPER_REGIME_RANGES = ((10.0, 35.5), (35.5, 69.0), (69.0, 120.0))
# Threshold step of the theta, decay, ratio and curvature curves (million DKK); not specified in the paper.
DANISH_CURVE_STEP = 0.25
# Main tolerance of the transition regime (dimensionless); not specified in the paper (Remark 9).
TRANSITION_EPSILON = 0.25
# Fewest exceedances for an empirical curve point (count); not specified in the paper.
DANISH_MIN_EXCEEDANCES = 3
# Fewest exceedances for a GPD fit (count); not specified in the paper.
GPD_MIN_EXCEEDANCES = 10
# Thresholds reported in the comparison tables (million DKK); paper Figures 5-6.
DANISH_REPORT_THRESHOLDS = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
# Upper attachment level is u + this offset in the ratio bounds (million DKK); not specified in the
# paper, value that reproduces the ratio and lower bound of Figure 6.
RATIO_OFFSET = 15.0
# Level whose quantile is the base threshold of the single GPD fit (dimensionless); not specified in the paper.
GPD_FIT_LEVEL = 0.90
# Numbers of upper order statistics of the Hill plot: first and last (count); paper Figure 5.
HILL_K_MIN = 10
HILL_K_MAX = 2000
# Values of k reported in the Hill table (count); paper Figure 5.
HILL_REPORT_K = (10, 20, 50, 100, 200, 500, 1000, 2000)
# Confidence level of the asymptotic-normal Hill band (dimensionless); paper Figure 5 shows a band.
HILL_CONFIDENCE = 0.95
# Savitzky-Golay window (million DKK) and polynomial order for derivatives of log theta; not specified in the paper.
SMOOTHING_WINDOW = 20.0
SMOOTHING_WINDOWS_SENSITIVITY = (10.0, 20.0, 30.0)
SMOOTHING_POLYORDER = 3
# Thresholds of the curvature table (million DKK); paper Figure 7.
CURVATURE_REPORT_THRESHOLDS = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100)
# Probability levels of the level-based theta curve: first, last (dimensionless); paper Figure 7.
DANISH_P_MIN = 0.95
DANISH_P_MAX = 0.998
# Levels of the probability-coordinate table (dimensionless); paper Figure 7.
DANISH_P_REPORT = (0.95, 0.955, 0.96, 0.965, 0.97, 0.975, 0.98, 0.99)
