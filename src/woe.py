"""Supervised weight-of-evidence (WoE) binning, implemented from scratch.

Steps per feature (Algorithm 2 in the report):
  1. up to ``n_init_bins`` quantile bins, plus a separate bin for missing values;
  2. merge adjacent bins that break the monotone trend (not for 'none' features);
  3. merge bins smaller than ``min_bin_share`` or without goods / bads;
  4. merge the closest adjacent pairs until at most ``max_bins`` are left.

WoE = ln(%goods / %bads) with smoothing ``a``; IV = sum_i (%goods_i - %bads_i) * WoE_i.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin

# Features whose risk is not monotone in the raw value (U-shapes are common for the
# number of credit lines and real-estate loans), so trend enforcement is switched off.
DEFAULT_MONOTONIC = {"open_lines": "none", "real_estate": "none", "debt_ratio": "none"}


def _fmt(v):
    if np.isinf(v):
        return "inf"
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.3g}"


class WoEBinner(TransformerMixin, BaseEstimator):
    def __init__(self, n_init_bins=20, min_bin_share=0.05, max_bins=8,
                 monotonic=None, smoothing=0.5, min_iv=0.0):
        self.n_init_bins = n_init_bins
        self.min_bin_share = min_bin_share
        self.max_bins = max_bins
        self.monotonic = monotonic
        self.smoothing = smoothing
        self.min_iv = min_iv

    def _initial_edges(self, xs):
        u = np.unique(xs)
        if len(u) <= self.n_init_bins:
            return u[:-1].astype(float)
        q = np.quantile(xs, np.linspace(0, 1, self.n_init_bins + 1)[1:-1], method="lower")
        e = np.unique(q)
        return e[e < u[-1]].astype(float)

    @staticmethod
    def _merge(edges, cnt, ev, i):
        """Merge bin i with bin i+1."""
        cnt = np.r_[cnt[:i], cnt[i] + cnt[i + 1], cnt[i + 2:]]
        ev = np.r_[ev[:i], ev[i] + ev[i + 1], ev[i + 2:]]
        edges = np.delete(edges, i)
        return edges, cnt, ev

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

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        mono = dict(DEFAULT_MONOTONIC)
        mono.update(self.monotonic or {})
        a = self.smoothing
        G_tot, B_tot = (1 - y).sum(), y.sum()
        self.bins_, self.iv_, self.tables_ = {}, {}, {}
        for col in X.columns:
            x = X[col].to_numpy(dtype=float)
            miss = np.isnan(x)
            edges, cnt, ev, direction = self._bin_feature(x[~miss], y[~miss], mono.get(col, "auto"))
            m_cnt, m_ev = float(miss.sum()), float(y[miss].sum())
            all_cnt = np.r_[cnt, m_cnt] if m_cnt > 0 else cnt
            all_ev = np.r_[ev, m_ev] if m_cnt > 0 else ev
            K = len(all_cnt)
            goods, bads = all_cnt - all_ev, all_ev
            pg = (goods + a) / (G_tot + a * K)
            pb = (bads + a) / (B_tot + a * K)
            woe = np.log(pg / pb)
            iv_i = (pg - pb) * woe
            bounds = np.r_[-np.inf, edges, np.inf]
            labels = []
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                if np.isinf(lo) and np.isinf(hi):
                    labels.append("all")
                elif np.isinf(lo):
                    labels.append(f"<= {_fmt(hi)}")
                elif np.isinf(hi):
                    labels.append(f"> {_fmt(lo)}")
                else:
                    labels.append(f"({_fmt(lo)}, {_fmt(hi)}]")
            if m_cnt > 0:
                labels.append("missing")
            self.bins_[col] = dict(edges=edges, woe=woe[: len(cnt)],
                                   missing_woe=float(woe[-1]) if m_cnt > 0 else 0.0,
                                   direction=direction)
            self.iv_[col] = float(iv_i.sum())
            self.tables_[col] = pd.DataFrame(dict(
                bin=labels, count=all_cnt.astype(int), events=all_ev.astype(int),
                event_rate=all_ev / all_cnt, woe=woe, iv=iv_i))
        self.selected_ = [c for c in X.columns if self.iv_[c] >= self.min_iv]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        out = {}
        for col in self.selected_:
            b = self.bins_[col]
            x = X[col].to_numpy(dtype=float)
            w = b["woe"][np.searchsorted(b["edges"], np.nan_to_num(x, nan=0.0), side="left")]
            w = np.where(np.isnan(x), b["missing_woe"], w)
            out[col] = w
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_, dtype=object)

    def iv_table(self):
        rows = [dict(feature=c, iv=v, n_bins=len(self.tables_[c]), direction=self.bins_[c]["direction"],
                     selected=c in self.selected_) for c, v in self.iv_.items()]
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
