"""Confirmatory paired statistical analysis, non-inferiority verdicts, and sample-size estimation."""
import math
import numpy as np


def _binom_pmf(k: int, n: int, p: float = 0.5) -> float:
    log_c = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(log_c + k * math.log(p) + (n - k) * math.log(1.0 - p))


def mcnemar_exact(gains: int, losses: int) -> dict:
    """Exact McNemar binomial test on paired discordant outcomes.
    - gains:  candidate correct, reference wrong (b)
    - losses: reference correct, candidate wrong (c)
    Returns two-sided p-value and one-sided p-value testing whether losses > gains.
    """
    n_disc = int(gains) + int(losses)
    if n_disc == 0:
        return {"discordant": 0, "p_two_sided": 1.0, "p_one_sided_regression": 1.0}
    k_min = min(gains, losses)
    tail = sum(_binom_pmf(k, n_disc, 0.5) for k in range(k_min + 1))
    p_two = min(1.0, 2.0 * tail)
    # One-sided H1: losses > gains (candidate worse than reference)
    p_reg = sum(_binom_pmf(k, n_disc, 0.5) for k in range(int(losses), n_disc + 1))
    return {
        "discordant": n_disc,
        "p_two_sided": float(min(1.0, max(0.0, p_two))),
        "p_one_sided_regression": float(min(1.0, max(0.0, p_reg))),
    }


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation for the standard normal inverse CDF (accurate to ~1e-9)."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if p == 0.5:
        return 0.0
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
            ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def paired_proportion_score_ci(both_ok: int, gains: int, losses: int, both_wrong: int,
                               one_sided_alpha: float = 0.05) -> list[float]:
    """Tango (1998) asymptotic score confidence interval for paired proportion difference
    delta = P(cand) - P(ref) = (gains - losses) / N, returned in percentage points [lo, hi]
    at central (1 - 2*one_sided_alpha) level (i.e., one-sided 95% lower and upper bounds).
    Valid and non-degenerate even when gains == 0 and losses == 0!
    """
    n = both_ok + gains + losses + both_wrong
    if n <= 0:
        return [-100.0, 100.0]
    z = _norm_ppf(1.0 - one_sided_alpha)
    z2 = z * z
    # p12 = losses / n (ref ok, cand wrong), p21 = gains / n (ref wrong, cand ok)
    # delta = p21 - p12 in [-1, 1]
    f12 = float(losses)
    f21 = float(gains)
    diff_obs = (f21 - f12) / n

    def score_stat_sq(delta: float) -> float:
        # Tango (1998) constrained MLE for q21 = p21 + p12 under H0: p21 - p12 = delta
        # Solve quadratic for q_hat in [|delta|, 1]:
        # Let a = 2*n, b = -f21 - f12 + (2*n - f21 + f12)*delta ...
        # Using Tango's exact closed form with q12 = p12 (ref ok, cand wrong):
        # We want p21 - p12 = delta => p21 = p12 + delta.
        # Constrained MLE p12_hat maximizes f12*ln(p12) + f21*ln(p12+delta) + (n-f12-f21)*ln(1 - 2*p12 - delta)
        # Equivalent quadratic: A*p12^2 + B*p12 + C = 0
        A = 2.0 * n
        B = -(f12 + f21) + (2.0 * n - f12 + f21) * delta  # wait: verify sign carefully!
        # Let's derive cleanly: d/dp [f12/p + f21/(p+d) - 2*(n-f12-f21)/(1-2p-d)] = 0
        # => f12*(p+d)*(1-2p-d) + f21*p*(1-2p-d) - 2*(n-f12-f21)*p*(p+d) = 0
        # Expand coeff of p^2: -2*f12 - 2*f21 - 2*(n-f12-f21) = -2*n
        # Coeff of p: f12*(1-3d) + f21*(1-d) - 2*(n-f12-f21)*d
        #           = f12 + f21 - d*(3*f12 + f21 + 2*n - 2*f12 - 2*f21)
        #           = f12 + f21 - d*(2*n + f12 - f21)
        # Const term: f12*d*(1-d)
        # Multiply by -1: 2*n*p^2 + [d*(2*n + f12 - f21) - (f12 + f21)]*p - f12*d*(1-d) = 0
        B = delta * (2.0 * n + f12 - f21) - (f12 + f21)
        C = -f12 * delta * (1.0 - delta)
        disc = max(0.0, B * B - 4.0 * A * C)
        p12_hat = (-B + math.sqrt(disc)) / (2.0 * A)
        # Clamp within feasible region [max(0, -delta), (1-delta)/2]
        lo_p = max(0.0, -delta)
        hi_p = max(lo_p, 0.5 * (1.0 - delta))
        p12_hat = min(hi_p, max(lo_p, p12_hat))
        var_term = max(1e-15, 2.0 * p12_hat + delta * (1.0 - delta))
        return n * (diff_obs - delta) ** 2 / var_term

    # Bisect lower bound in [-1.0, diff_obs] and upper bound in [diff_obs, 1.0]
    def find_root(lo_x: float, hi_x: float, increasing: bool) -> float:
        for _ in range(60):
            mid = 0.5 * (lo_x + hi_x)
            val = score_stat_sq(mid)
            if (val > z2) == increasing:
                hi_x = mid
            else:
                lo_x = mid
        return 0.5 * (lo_x + hi_x)

    lo = -1.0 if score_stat_sq(-1.0 + 1e-12) <= z2 else find_root(-1.0 + 1e-12, diff_obs, increasing=False)
    hi = 1.0 if score_stat_sq(1.0 - 1e-12) <= z2 else find_root(diff_obs, 1.0 - 1e-12, increasing=True)
    return [100.0 * lo, 100.0 * hi]


def paired_bootstrap_ci(values, replicates: int = 10000, seed: int = 42,
                        trace: bool = False, clusters=None, alpha: float = 0.05) -> list[float]:
    """Paired bootstrap CI returning [q_alpha, q_{1-alpha}] (one-sided 95% bounds for alpha=0.05).
    When clusters (e.g. doc_id or MMLU subject) are provided, resamples clusters as units.
    """
    rng = np.random.default_rng(seed)
    data = np.asarray(values, dtype=float)
    n = len(data)
    if n == 0:
        return [0.0, 0.0]

    if clusters is not None:
        # Group indices by cluster label and resample clusters with replacement
        groups = {}
        for idx, cid in enumerate(clusters):
            groups.setdefault(cid, []).append(idx)
        cluster_list = list(groups.values())
        m = len(cluster_list)
        if trace:
            # Collapse each cluster to (sum_delta_nll, sum_tokens)
            c_arr = np.array([data[idxs].sum(axis=0) for idxs in cluster_list], dtype=float)
            estimates = []
            batch = max(1, min(256, 1000000 // max(1, m)))
            for i in range(0, replicates, batch):
                b = min(batch, replicates - i)
                s = rng.integers(m, size=(b, m))
                totals = c_arr[s].sum(axis=1)
                estimates.extend(np.expm1(totals[:, 0] / np.maximum(totals[:, 1], 1e-12)))
            return np.quantile(estimates, [alpha, 1.0 - alpha]).tolist()
        else:
            c_sums = np.array([data[idxs].sum() for idxs in cluster_list], dtype=float)
            c_cnts = np.array([len(idxs) for idxs in cluster_list], dtype=float)
            estimates = []
            batch = max(1, min(256, 1000000 // max(1, m)))
            for i in range(0, replicates, batch):
                b = min(batch, replicates - i)
                s = rng.integers(m, size=(b, m))
                estimates.extend(100.0 * c_sums[s].sum(axis=1) / c_cnts[s].sum(axis=1))
            return np.quantile(estimates, [alpha, 1.0 - alpha]).tolist()

    if trace:
        estimates = []
        batch = max(1, min(256, 1000000 // n))
        for i in range(0, replicates, batch):
            s = rng.integers(n, size=(min(batch, replicates - i), n))
            totals = data[s].sum(axis=1)
            estimates.extend(np.expm1(totals[:, 0] / np.maximum(totals[:, 1], 1e-12)))
    else:
        counts = np.bincount(data.astype(int) + 1, minlength=3)
        boot = rng.multinomial(n, counts / n, size=replicates)
        estimates = 100.0 * (boot[:, 2] - boot[:, 0]) / n
    return np.quantile(estimates, [alpha, 1.0 - alpha]).tolist()


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values for multiple primary comparisons."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def non_inferiority_verdict(paired_count: int,
                            expected_count: int,
                            ci_lo: float,
                            ci_hi: float,
                            margin: float | None,
                            trace: bool,
                            integrity_errors: list[str] | None = None,
                            min_samples: int = 30) -> str:
    """Confirmatory 4-state non-inferiority verdict:
    - INVALID:       experimental integrity violated (missing pairs, non-finite values, hash/wire failure)
    - PASS:          one-sided 95% bound clears predeclared non-inferiority margin
    - FAIL:          one-sided 95% bound lies wholly beyond acceptable degradation
    - INCONCLUSIVE:  interval crosses margin or sample size below minimum threshold
    - descriptive:   no predeclared margin set (and integrity ok)
    """
    if integrity_errors:
        return "INVALID"
    if paired_count < expected_count:
        return "incomplete"
    if margin is None:
        return "descriptive"
    if paired_count < min_samples:
        return "INCONCLUSIVE"
    if trace:
        if ci_hi <= margin:
            return "PASS"
        if ci_lo > margin:
            return "FAIL"
        return "INCONCLUSIVE"
    else:
        if ci_lo >= -margin:
            return "PASS"
        if ci_hi < -margin:
            return "FAIL"
        return "INCONCLUSIVE"


def estimate_sample_size(discordance_rate: float,
                         margin_pp: float,
                         power: float = 0.80,
                         alpha: float = 0.05) -> dict:
    """Analytical sample size estimate for a paired binary non-inferiority study.
    Under H0: delta = -margin, H1: delta = 0, Var(delta_hat) = p_disc / N:
        N >= (z_{1-alpha} + z_{power})^2 * p_disc / margin^2
    Also computes the zero-discordance Rule-of-Three minimum N for non-inferiority.
    """
    margin = margin_pp / 100.0
    if margin <= 0:
        raise ValueError("margin_pp must be positive")
    if not (0.0 <= discordance_rate <= 1.0):
        raise ValueError("discordance_rate must be in [0, 1]")
    z_a = _norm_ppf(1.0 - alpha)
    z_b = _norm_ppf(power)
    n_normal = math.ceil(((z_a + z_b) ** 2) * discordance_rate / (margin ** 2)) if discordance_rate > 0 else 0
    # Zero-discordance score lower bound requires N >= z_{1-alpha}^2 / margin
    n_zero_disc = math.ceil((z_a ** 2) / margin)
    return {
        "discordance_rate": discordance_rate,
        "margin_pp": margin_pp,
        "alpha": alpha,
        "power": power,
        "recommended_n": max(n_normal, n_zero_disc),
        "asymptotic_n": n_normal,
        "min_n_zero_discordance": n_zero_disc,
    }
