def _bin_feature(self, xs, ys, mode):
    edges = self._initial_edges(xs)
    idx = np.searchsorted(edges, xs, side="left")
    nb = len(edges) + 1
    cnt = np.bincount(idx, minlength=nb).astype(float)
    ev = np.bincount(idx, weights=ys, minlength=nb).astype(float)
    # Edges are observed values strictly below the maximum, so no bin is empty.

    direction = None
    if mode in ("increasing", "decreasing"):
        direction = mode
    elif mode == "auto" and len(np.unique(xs)) > 1:
        rho = spearmanr(xs, ys).statistic
        direction = "increasing" if rho >= 0 else "decreasing"

    if direction is not None:                    # 2. monotone trend
        while len(cnt) > 1:
            r = ev / cnt
            d = np.diff(r)
            bad = np.flatnonzero(d < 0) if direction == "increasing" else np.flatnonzero(d > 0)
            if len(bad) == 0:
                break
            edges, cnt, ev = self._merge(edges, cnt, ev, bad[0])

    n = cnt.sum()                                # 3. size / purity
    while len(cnt) > 1:
        small = (cnt < self.min_bin_share * n) | (ev == 0) | (ev == cnt)
        if not small.any():
            break
        i = int(np.argmin(np.where(small, cnt, np.inf)))
        r = ev / cnt
        if i == 0:
            j = 0
        elif i == len(cnt) - 1:
            j = i - 1
        else:
            j = i - 1 if abs(r[i] - r[i - 1]) <= abs(r[i] - r[i + 1]) else i
        edges, cnt, ev = self._merge(edges, cnt, ev, j)

    while len(cnt) > self.max_bins:              # 4. cap the number of bins
        r = ev / cnt
        edges, cnt, ev = self._merge(edges, cnt, ev, int(np.argmin(np.abs(np.diff(r)))))
    return edges, cnt, ev, direction or "none"