"""Figures for the report (vector PDF, Times-like serif fonts)."""
from __future__ import annotations

import matplotlib


def _in_notebook():
    try:
        from IPython import get_ipython
        return get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except Exception:
        return False


SHOW = _in_notebook()          # notebooks: display figures inline as well as saving them
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config as C

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
LAB, COL = C.MODEL_LABELS, C.MODEL_COLORS
SKEWED = {"util", "debt_ratio", "income"}


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.pdf")
    if SHOW:
        plt.show()
    else:
        plt.close(fig)


def eda_quality(df, audit):
    y = df[C.TARGET].to_numpy()
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
    counts = np.bincount(y)
    ax[0].bar(["Repaid (0)", "Delinquent (1)"], counts, color=["#9ecae1", "#d62728"])
    for i, c in enumerate(counts):
        ax[0].text(i, c, f"{c:,}\n({c / len(y):.1%})", ha="center", va="bottom", fontsize=7.5)
    ax[0].set_ylim(0, counts.max() * 1.25)
    ax[0].set_title("(a) Class balance")
    ax[0].set_ylabel("Borrowers")

    miss = df[[c for c in C.FEATURES]].isna().mean() * 100
    miss = miss[miss > 0].sort_values()
    ax[1].barh(miss.index, miss.values, color="#7f7f7f")
    for i, v in enumerate(miss.values):
        ax[1].text(v, i, f" {v:.1f}%", va="center", fontsize=7.5)
    ax[1].set_xlim(0, max(miss.max() * 1.35, 1))
    ax[1].set_title("(b) Missing values")
    ax[1].set_xlabel("% of rows")

    sent = df[C.LATE_COLS].isin(C.SENTINEL_CODES).any(axis=1)
    inc_na = df["income"].isna()
    groups = {"All": np.ones(len(y), bool), "Income\nmissing": inc_na, "Income\npresent": ~inc_na,
              "96/98\ncode": sent}
    rates = [y[m].mean() * 100 for m in groups.values()]
    ax[2].bar(list(groups), rates, color=["#bdbdbd", "#fdae6b", "#9ecae1", "#d62728"])
    for i, (r, m) in enumerate(zip(rates, groups.values())):
        ax[2].text(i, r, f"{r:.1f}%\nn={m.sum():,}", ha="center", va="bottom", fontsize=7)
    ax[2].set_ylim(0, max(rates) * 1.3)
    ax[2].set_title("(c) Default rate by data-quality group")
    ax[2].set_ylabel("Default rate (%)")
    fig.tight_layout()
    _save(fig, "eda_quality")


def eda_distributions(df):
    y = df[C.TARGET].to_numpy()
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.3))
    sent = df[C.LATE_COLS].isin(C.SENTINEL_CODES).any(axis=1).to_numpy()
    for ax, f in zip(axes.ravel(), C.FEATURES):
        x = df[f].to_numpy(dtype=float)
        ok = ~np.isnan(x) & (~sent if f in C.LATE_COLS else True)
        if f in SKEWED:
            x = np.log10(1 + x)
            xl = f"log10(1 + {f})"
        else:
            x = np.minimum(x, np.nanquantile(x[ok], 0.995))
            xl = f
        bins = np.histogram_bin_edges(x[ok], bins=30)
        for cls, c in ((0, "#6baed6"), (1, "#d62728")):
            ax.hist(x[ok & (y == cls)], bins=bins, density=True, histtype="stepfilled" if cls == 0 else "step",
                    alpha=0.55 if cls == 0 else 1, color=c, lw=1.1, label=["Repaid", "Delinquent"][cls])
        ax.set_xlabel(xl, fontsize=7.5)
        ax.set_yticks([])
    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    _save(fig, "eda_distributions")


def eda_risk_profiles(df):
    y = df[C.TARGET]
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.2), sharey=False)
    base = y.mean() * 100
    for ax, f in zip(axes.ravel(), C.FEATURES):
        x = df[f]
        if f in C.LATE_COLS:
            x = x.mask(x.isin(C.SENTINEL_CODES))
        is_count = f in C.LATE_COLS or f in ("real_estate", "dependents")
        if x.nunique() > 12 and not is_count:
            q = pd.qcut(x, 10, duplicates="drop")
            g = y.groupby(q, observed=True).mean() * 100
            labels = [f"{iv.right:.2g}" for iv in g.index]
        else:
            g = y.groupby(x.clip(upper=6)).mean() * 100
            labels = [("6+" if v == 6 else f"{v:.0f}") for v in g.index]
        ax.plot(range(len(g)), g.values, "o-", ms=3, color="#d62728", lw=1)
        if df[f].isna().any():
            ax.plot(len(g), y[df[f].isna()].mean() * 100, "s", color="#ff7f0e", ms=4)
            labels = labels + ["NA"]
        ax.axhline(base, color="k", lw=0.6, ls=":")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_title(f, fontsize=8)
    for a in axes[:, 0]:
        a.set_ylabel("Default rate (%)")
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    _save(fig, "eda_risk_profiles")


def eda_correlation(df):
    X = df[C.FEATURES].copy()
    X[C.LATE_COLS] = X[C.LATE_COLS].mask(X[C.LATE_COLS].isin(C.SENTINEL_CODES))
    corr = X.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(3.9, 3.3))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    _save(fig, "eda_correlation")
    return corr


def woe_profiles(binner, features):
    fig, axes = plt.subplots(1, len(features), figsize=(7.2, 2.4))
    for ax, f in zip(axes, features):
        t = binner.tables_[f]
        c = ["#d62728" if w < 0 else "#2ca02c" for w in t["woe"]]
        ax.bar(range(len(t)), t["woe"], color=c)
        ax.set_xticks(range(len(t)))
        ax.set_xticklabels(t["bin"], rotation=90, fontsize=6)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{f} (IV = {binner.iv_[f]:.2f})", fontsize=8)
    axes[0].set_ylabel("WoE = ln(%good / %bad)")
    fig.tight_layout(w_pad=0.5)
    _save(fig, "woe_profiles")


def lr_verification(hist_plain, hist_acc, f_star, coef_ours, coef_sk, names):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax[0].semilogy(np.maximum(hist_plain - f_star, 1e-16), label="Gradient descent (step 1/L)", color="#7f7f7f")
    ax[0].semilogy(np.maximum(hist_acc - f_star, 1e-16), label="Nesterov + restart (used)", color="#1f77b4")
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel(r"$J(\theta_t) - J^\star$")
    ax[0].set_title("(a) Convergence of our implementation")
    ax[0].legend(frameon=False)
    lim = np.abs(np.r_[coef_ours, coef_sk]).max() * 1.1
    ax[1].plot([-lim, lim], [-lim, lim], "k:", lw=0.7)
    ax[1].scatter(coef_sk, coef_ours, s=14, color="#d62728", zorder=3)
    for x, y_, n in zip(coef_sk, coef_ours, names):
        ax[1].annotate(n, (x, y_), fontsize=6, xytext=(3, -3), textcoords="offset points")
    ax[1].set_xlabel("scikit-learn coefficient")
    ax[1].set_ylabel("Our coefficient")
    ax[1].set_title("(b) Coefficients, raw-feature model")
    fig.tight_layout()
    _save(fig, "lr_verification")


def roc_pr(y, preds):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for m, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        ax[0].plot(fpr, tpr, color=COL[m], lw=1.2, label=LAB[m])
        ax[1].plot(rc, pr, color=COL[m], lw=1.2, label=LAB[m])
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.6)
    ax[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="(a) ROC curves (test)")
    ax[1].axhline(y.mean(), color="k", ls=":", lw=0.6, label=f"No skill ({y.mean():.3f})")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision-recall curves (test)")
    ax[0].legend(frameon=False, loc="lower right")
    ax[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    _save(fig, "roc_pr")


def reliability(y, raw, cal):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for a, preds, title in ((ax[0], raw, "(a) Before calibration"), (ax[1], cal, "(b) After calibration (V1)")):
        top = max(np.quantile(np.concatenate(list(preds.values())), 0.995), 0.3)
        a.plot([0, top], [0, top], "k:", lw=0.7)
        for m, p in preds.items():
            fy, fx = calibration_curve(y, p, n_bins=15, strategy="quantile")
            a.plot(fx, fy, "o-", ms=2.5, lw=1, color=COL[m], label=LAB[m])
        a.set_xlim(0, top)
        a.set_ylim(0, top)
        a.set(xlabel="Mean predicted PD", title=title)
    ax[0].set_ylabel("Observed default rate")
    ax[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    _save(fig, "reliability")


def cost_curves(curves_v2, k_show, bayes_t, chosen_t, norm_cost_vs_k):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for m, (grid, costs) in curves_v2.items():
        ax[0].plot(grid, costs, color=COL[m], lw=1.1, label=LAB[m])
        ax[0].plot(chosen_t[m], np.interp(chosen_t[m], grid, costs), "v", color=COL[m], ms=5)
    ax[0].axvline(bayes_t, color="k", ls="--", lw=0.7, label=f"Bayes $t^*=1/(1+k)$ = {bayes_t:.3f}")
    ax[0].set_xlim(0, min(0.6, max(4 * bayes_t, 0.25)))
    ax[0].set(xlabel="Decline threshold $t$ on calibrated PD", ylabel="Cost per applicant",
              title=f"(a) Cost vs threshold on V2, k = {k_show}")
    ax[0].legend(frameon=False, fontsize=6.5)
    for m, g in norm_cost_vs_k.groupby("model", sort=False):
        ax[1].plot(g["k"], g["normalized_cost"], "o-", ms=2.5, lw=1, color=COL[m], label=LAB[m])
    ax[1].axhline(1, color="k", ls=":", lw=0.7, label="Best trivial policy")
    ax[1].set_xscale("log")
    ax[1].set(xlabel="Cost ratio k (log scale)", ylabel="Cost / best trivial cost",
              title="(b) Normalized test cost vs cost ratio")
    ax[1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    _save(fig, "cost_curves")


def score_distribution(scores, y, cut_scores):
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    bins = np.linspace(np.quantile(scores, 0.002), np.quantile(scores, 0.998), 45)
    ax.hist(scores[y == 0], bins=bins, density=True, alpha=0.6, color="#6baed6", label="Repaid")
    ax.hist(scores[y == 1], bins=bins, density=True, histtype="step", lw=1.3, color="#d62728", label="Delinquent")
    for k, s in cut_scores.items():
        ax.axvline(s, color="k", lw=0.7, ls="--")
        ax.text(s, ax.get_ylim()[1] * 0.92, f" k={k}", fontsize=6.5, rotation=90, va="top")
    ax.set(xlabel="Scorecard points (higher = safer)", ylabel="Density")
    ax.legend(frameon=False)
    _save(fig, "score_distribution")


def permutation_bars(pi):
    wide = pi.pivot(index="feature", columns="model", values="importance")
    order = wide.mean(axis=1).sort_values().index
    wide = wide.loc[order, [m for m in C.MODEL_ORDER if m in wide.columns]]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    h = 0.8 / wide.shape[1]
    for i, m in enumerate(wide.columns):
        ax.barh(np.arange(len(wide)) + i * h - 0.4 + h / 2, wide[m], height=h, color=COL[m], label=LAB[m])
    ax.set_yticks(range(len(wide)))
    ax.set_yticklabels(wide.index)
    ax.set_xlabel("Decrease in test ROC-AUC when feature is permuted")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "permutation_importance")


def pdp_panel(curves, features):
    """curves[feature][model] = (grid, values)."""
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0))
    for ax, f in zip(axes.ravel(), features):
        for m in C.MODEL_ORDER:
            if m not in curves[f]:
                continue
            g, v = curves[f][m]
            ds = "steps-mid" if m == "scorecard" else "default"
            ax.plot(g, v, color=COL[m], lw=1.6 if m == "scorecard" else 1.1, drawstyle=ds, label=LAB[m])
        ax.axhline(0, color="k", lw=0.4)
        ax.set_title(f, fontsize=8.5)
    for a in axes[:, 0]:
        a.set_ylabel("Centered log-odds of default")
    axes[0, 0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    _save(fig, "pdp_vs_scorecard")


def age_fairness(tab, models):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(tab))
    ax[0].plot(x, tab["default_rate"] * 100, "ks-", ms=4, lw=1, label="Observed")
    for m in models:
        ax[0].plot(x, tab[f"pd_{m}"] * 100, "o--", ms=3, lw=1, color=COL[m], label=f"Mean PD, {LAB[m]}")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(tab["band"])
    ax[0].set(xlabel="Age band", ylabel="%", title="(a) Default rate vs predicted PD (test)")
    ax[0].legend(frameon=False, fontsize=6.5)
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        ax[1].bar(x + i * w - 0.4 + w / 2, tab[f"decline_{m}"] * 100, width=w, color=COL[m], label=LAB[m])
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(tab["band"])
    ax[1].set(xlabel="Age band", ylabel="Decline rate (%)", title="(b) Decline rate at k = 10 (test)")
    ax[1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    _save(fig, "age_fairness")


def tuning_traces(cv_tables):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    t = cv_tables.get("hgb")
    if t is not None:
        sc = axes[0].scatter(t["learning_rate"].astype(float), t["nll_mean"], c=t["max_leaf_nodes"].astype(float),
                             cmap="viridis", s=16)
        axes[0].set_xscale("log")
        axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        fig.colorbar(sc, ax=axes[0], label="max_leaf_nodes")
        axes[0].set(xlabel="learning_rate", ylabel="CV log-loss", title="(a) Gradient boosting candidates")
    t = cv_tables.get("rf")
    if t is not None:
        sc = axes[1].scatter(t["min_samples_leaf"].astype(float), t["nll_mean"],
                             c=t["max_features"].astype(float), cmap="plasma", s=16)
        axes[1].set_xscale("log")
        axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        fig.colorbar(sc, ax=axes[1], label="max_features")
        axes[1].set(xlabel="min_samples_leaf", ylabel="CV log-loss", title="(b) Random forest candidates")
    fig.tight_layout()
    _save(fig, "tuning_traces")
