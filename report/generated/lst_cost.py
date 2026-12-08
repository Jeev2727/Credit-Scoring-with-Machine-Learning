def bayes_threshold(k: float) -> float:
    """Decline iff p >= 1 / (1 + k).

    Declining is strictly cheaper when k * p > (1 - p) * 1; at p = 1 / (1 + k) both actions
    have the same risk, and ties are declined, as in every rule below (p >= t).
    """
    return 1.0 / (1.0 + k)

def expected_cost(y, p, t, k) -> float:
    """Average cost per applicant: declined good -> 1, approved bad -> k. Decline iff p >= t."""
    decline = p >= t
    fp = np.sum(decline & (y == 0))
    fn = np.sum(~decline & (y == 1))
    return float((fp + k * fn) / len(y))

def cost_curve(y, p, k, n_grid=400):
    """Cost for every candidate threshold (quantiles of p plus the extremes)."""
    grid = np.unique(np.r_[0.0, np.quantile(p, np.linspace(0, 1, n_grid)), 1.0 + 1e-9])
    order = np.argsort(-p)
    ps, ys = p[order], y[order]
    n_bad_tot = ys.sum()
    costs = np.empty(len(grid))
    for j, t in enumerate(grid):
        m = np.searchsorted(-ps, -t, side="right")    # number declined (p >= t)
        bad_declined = ys[:m].sum()
        fp = m - bad_declined
        fn = n_bad_tot - bad_declined
        costs[j] = (fp + k * fn) / len(y)
    return grid, costs

def empirical_threshold(y, p, k) -> float:
    grid, costs = cost_curve(y, p, k)
    return float(grid[np.argmin(costs)])