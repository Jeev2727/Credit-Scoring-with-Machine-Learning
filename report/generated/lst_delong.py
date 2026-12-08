def _delong_components(y, scores):
    """Fast DeLong (Sun & Xu, 2014). scores: (n_models, n)."""
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx = np.vstack([rankdata(pos[i]) for i in range(k)])
    ty = np.vstack([rankdata(neg[i]) for i in range(k)])
    tz = np.vstack([rankdata(np.r_[pos[i], neg[i]]) for i in range(k)])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, S

def delong_test(y, p1, p2):
    """Two-sided DeLong test for AUC(p1) = AUC(p2) on the same samples."""
    aucs, S = _delong_components(np.asarray(y), np.vstack([p1, p2]))
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, EPS))
    return dict(auc1=aucs[0], auc2=aucs[1], diff=aucs[0] - aucs[1], se=np.sqrt(max(var, 0)),
                z=z, p_value=2 * norm.sf(abs(z)))