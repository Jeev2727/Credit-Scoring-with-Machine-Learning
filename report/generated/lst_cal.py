def select_calibrator(p, y, folds=C.CV_FOLDS, seed=C.SEED):
    """Return (fitted calibrator on all of V1, table of CV scores)."""
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    rows = []
    for m in METHODS:
        b, ll = [], []
        for tr, te in cv.split(p, y):
            q = Calibrator(m).fit(p[tr], y[tr]).transform(p[te])
            b.append(brier_score_loss(y[te], q))
            ll.append(log_loss(y[te], np.clip(q, EPS, 1 - EPS)))
        rows.append(dict(method=m, cv_brier=np.mean(b), cv_logloss=np.mean(ll)))
    tab = pd.DataFrame(rows)
    best = tab.loc[tab["cv_logloss"].idxmin(), "method"]
    tab["chosen"] = tab["method"] == best
    return Calibrator(best).fit(p, y), tab