"""Write the pipeline's results as LaTeX: report/generated/results.tex and tab_*.tex."""
from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pandas as pd

from . import config as C

T = lambda n: pd.read_csv(C.TABLES_DIR / f"{n}.csv")
LAB = C.MODEL_LABELS
LOW = {"lr_raw": "the raw-feature logistic regression", "scorecard": "the WoE scorecard",
       "rf": "the random forest", "hgb": "gradient boosting"}
ORDER = C.MODEL_ORDER
RES: dict[str, str] = {}


def tt(s):
    return r"\texttt{" + str(s).replace("_", r"\_") + "}"


def esc(s):
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("<=", r"$\le$").replace(">", r"$>$").replace("inf", r"$\infty$"))


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def n_(x):
    return f"{int(x):,}"


def sci(x, d=1):
    """6.4e-06 -> 6.4\\times10^{-6} (math mode); exact powers of ten -> 10^{-5}."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    if abs(m - 1) < 1e-9:
        return f"10^{{{e}}}"
    return f"{m:.{d}f}\\times10^{{{e}}}"


def nz(txt):
    """Remove the minus sign from a formatted zero ("-0.0000" -> "0.0000")."""
    return txt[1:] if txt.startswith("-") and float(txt) == 0 else txt


def pval(p):
    return r"$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def put(key, val):
    RES[key] = str(val)


def write_table(name, body, cols, caption, label, size=r"\small", note=None, star=False, sep=None, long=False):
    if long:
        return write_longtable(name, body, cols, caption, label, size)
    lines = [r"\begin{table}[htbp]", r"\centering", size,
             (r"\setlength{\tabcolsep}{" + sep + "}") if sep else "", r"\caption{" + caption + "}",
             r"\label{" + label + "}", r"\begin{tabular}{" + cols + "}", r"\toprule"]
    lines += body
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\vspace{2pt}\parbox{0.95\linewidth}{\footnotesize " + note + "}"]
    lines += [r"\end{table}"]
    (C.GEN_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n")


def write_longtable(name, body, cols, caption, label, size):
    head = body[0]
    lines = [r"\begingroup" + size, r"\begin{longtable}{" + cols + "}",
             r"\caption{" + caption + r"}\label{" + label + r"}\\", r"\toprule", head, r"\midrule",
             r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    lines += body[2:] + [r"\end{longtable}", r"\endgroup"]
    (C.GEN_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n")


def row(*cells):
    return " & ".join(str(c) for c in cells) + r" \\"


def ci(est, lo, hi, fmt=f3):
    return f"{fmt(est)} [{fmt(lo)}, {fmt(hi)}]"


def export_data():
    a = json.loads((C.RESULTS_DIR / "audit.json").read_text())
    m = json.loads((C.RESULTS_DIR / "meta.json").read_text())
    put("source", "synthetic stand-in data (smoke test)" if m["source"] == "synthetic" else "Give Me Some Credit")
    put("nrows", n_(a["n_rows"]))
    put("npos", n_(a["n_pos"]))
    put("prev", pct(a["prevalence"], 2))
    put("acc_trivial", pct(1 - a["prevalence"], 1))
    put("miss_income", pct(a["missing_frac"].get("income", 0)))
    put("miss_income_n", n_(a["missing"].get("income", 0)))
    put("miss_dep", pct(a["missing_frac"].get("dependents", 0)))
    put("miss_dep_n", n_(a["missing"].get("dependents", 0)))
    put("dep_and_inc", n_(a["dependents_missing_and_income_missing"]))
    # label-dependent rates quoted in Section II-C: training split only (whole-file fallback for old caches)
    tr = a.get("train", a)
    put("dr_inc_miss", pct(tr["default_rate_income_missing"], 2))
    put("dr_inc_pres", pct(tr["default_rate_income_present"], 2))
    put("sent_dr", pct(tr["sentinel_default_rate"]))
    put("sent_rows", n_(a["sentinel_rows"]))
    put("sent_all3", n_(a["sentinel_all_three"]))
    put("sent_all3_txt", "in every one of them" if a["sentinel_all_three"] == a["sentinel_rows"]
        else f"in {n_(a['sentinel_all_three'])} of them")
    sc = a["sentinel_counts"]["late_90"]
    put("sent_96", n_(sc.get("96", 0)))
    put("sent_98", n_(sc.get("98", 0)))
    mx = a["max_late_non_sentinel"]
    put("max_late", f"{max(mx.values())}")
    put("age_removed", n_(a["cleaning"]["removed_age"]))
    nr = a["cleaning"]["removed_age"]
    put("age_removed_txt", "One record with an age below 18 (an age of 0) was" if nr == 1 else
        f"{n_(nr)} records with an age below 18 were")
    put("n_clean", n_(a["cleaning"]["n_after_cleaning"]))
    put("dups", n_(a["duplicates"]))
    put("util_gt1", n_(a["util_gt_1"]))
    put("util_gt10", n_(a["util_gt_10"]))
    put("util_max", f"{a['quantiles']['util']['1.0']:,.0f}")
    put("debt_gt10", n_(a["debt_ratio_gt_10"]))
    put("debt_gt10_incmiss", pct(a["debt_ratio_gt_10_income_missing"] / max(a["debt_ratio_gt_10"], 1)))
    put("debt_max", f"{a['quantiles']['debt_ratio']['1.0']:,.0f}")
    put("income_zero", n_(a["income_zero"]))
    put("rho_raw", f"{a['raw_pearson_late_30_90']:.3f}")
    put("rho_clean", f"{a['clean_pearson_late_30_90']:.3f}")

    fs = T("feature_summary")
    body = [row("Feature", "Description", "Miss. (\\%)", "Median", "99th pct.", "Max"), r"\midrule"]
    for _, r in fs.iterrows():
        body.append(row(tt(r.feature), r.description, f"{r.missing_pct:.1f}", f"{r['median']:,.3g}",
                        f"{r.p99:,.3g}", f"{r['max']:,.4g}"))
    write_table("tab_features", body, "llrrrr", "The ten input features (before cleaning). Late-payment "
                "maxima include the 96/98 codes.", "tab:features", size=r"\footnotesize", sep="4pt")

    sp = T("split_summary")
    body = [row("Split", "Rows", "Share", "Defaults", "Default rate"), r"\midrule"]
    for _, r in sp.iterrows():
        body.append(row(r.split, n_(r.n), pct(r.share), n_(r.positives), pct(r.prevalence, 2)))
    write_table("tab_splits", body, "lrrrr", "Stratified data splits and their roles.", "tab:splits")
    for key, ix in zip(["train", "v1", "v2", "test"], range(4)):
        put(f"n_{key}", n_(sp.n[ix]))
        put(f"pos_{key}", n_(sp.positives[ix]))

    # software versions and seed (Appendix: reproducibility)
    v = m.get("versions", {})
    for key, name in (("python", "python"), ("sklearn", "scikit-learn"), ("numpy", "numpy"),
                      ("pandas", "pandas"), ("scipy", "scipy"), ("mpl", "matplotlib")):
        put(f"v_{key}", v.get(name, "--"))
    put("seed", str(m.get("seed", C.SEED)))


def export_profiles():
    """Training-split check of the monotone-binning exemptions (Section II-B, Appendix table)."""
    f = C.TABLES_DIR / "risk_profile_check.csv"
    if not f.exists():
        put("sent:eda_rule", "")
        return
    t = pd.read_csv(f)
    body = [row("Feature", "Groups", r"Trend $\rho$", r"$\rho(x,y)$", "Default-rate range", "Monotone (rule)",
                "Monotone (model)"), r"\midrule"]
    for _, r in t.iterrows():
        body.append(row(tt(r.feature), int(r.n_groups), f"{r.profile_trend:+.2f}", f"{r.spearman_xy:+.3f}",
                        f"{100 * r.rate_min:.1f}--{100 * r.rate_max:.1f}\\%",
                        "no" if r.exempt_by_rule else "yes", "no" if r.exempt_in_model else "yes"))
    write_table("tab_profiles", body, "lrrrrcc",
                "Monotone-binning check on the training partition only. Trend $\\rho$: Spearman correlation between "
                "the group index and the default rate of the risk profile in Figure~\\ref{fig:eda-profiles}; "
                "$\\rho(x,y)$: Spearman correlation between the feature and the label, whose sign sets the direction "
                "of monotone binning. Rule: bin monotonically unless $|$trend $\\rho|<0.5$ (no consistent trend) or "
                "the two correlations have opposite signs (a U-shaped profile).", "tab:profiles", size=r"\footnotesize")
    rule = t[t.exempt_by_rule].feature.tolist()
    model = t[t.exempt_in_model].feature.tolist()
    lead = "A simple rule applied to the training partition alone (Appendix, Table~\\ref{tab:profiles}) "
    if set(rule) == set(model):
        put("sent:eda_rule", lead + f"exempts exactly {_join([tt(x) for x in model])} from monotone binning, as our "
            "scorecard does. A preliminary exploratory pass on the whole file, test labels included, had led to "
            "the same choices.")
    else:
        put("sent:eda_rule", lead + f"selects {_join([tt(x) for x in rule]) or 'no feature'}, whereas our "
            f"scorecard exempts {_join([tt(x) for x in model]) or 'no feature'}, a choice first made from a "
            "whole-file exploratory pass.")


def export_duplicates():
    """Exact duplicates across the splits: limitation sentence (Section II-C) and Appendix table."""
    a = json.loads((C.RESULTS_DIR / "audit.json").read_text())
    f = C.TABLES_DIR / "duplicate_sensitivity.csv"
    d = a.get("duplicates_split")
    if d is None or not f.exists():
        put("dup_test_fit", "some")
        put("sent:dup", "We did not measure how much this affects the test results.")
        return
    t = pd.read_csv(f).set_index("model").reindex(ORDER).dropna(how="all")
    put("dup_test_fit", n_(d["test_with_copy_in_fit"]))
    d_auc = float((t.auc_dedup - t.auc_full).abs().max())
    d_refit = float((t.auc_refit - t.auc_dedup).abs().max())
    d_cost = float((t.cost10_dedup - t.cost10_full).abs().max())
    small = max(d_auc, d_refit) < 0.002
    put("sent:dup",
        f"Dropping those test rows changes no model's test ROC-AUC by more than {d_auc:.4f}, and refitting every "
        f"model without duplicates changes it by at most {d_refit:.4f} (Appendix, Table~\\ref{{tab:dups}}), "
        + ("so the duplicates do not measurably inflate our results." if small else
           "so the duplicates inflate our test results slightly and the figures should be read with this in mind."))
    body = [row("Model", "ROC-AUC", "dedup.", "refit", "PR-AUC", "dedup.", "refit", "Cost $k$=10", "dedup."),
            r"\midrule"]
    for m, r in t.iterrows():
        body.append(row(LAB[m], f4(r.auc_full), f4(r.auc_dedup), f4(r.auc_refit), f4(r.ap_full), f4(r.ap_dedup),
                        f4(r.ap_refit), f4(r.cost10_full), f4(r.cost10_dedup)))
    r0 = t.iloc[0]
    write_table("tab_duplicates", body, "lrrrrrrrr",
                f"Sensitivity to exact duplicates. The file has {n_(d['duplicate_rows'])} duplicate rows in "
                f"{n_(d['groups'])} groups, {n_(d['groups_across_splits'])} of which span more than one partition; "
                f"they are mostly sparse records ({pct(d['income_missing_in_groups'], 0)} lack income; default rate "
                f"{pct(d['default_rate_in_groups'])}). ``dedup.'': the fitted models on the {n_(r0.n_test_dedup)} test "
                f"rows without an exact copy in the training, V1 or V2 partitions (calibrators and V2 thresholds "
                f"unchanged). ``refit'': each tuned pipeline refit on the {n_(r0.n_train_dedup)} training rows left "
                "after removing duplicates and rows copied in the test split, scored on the same test rows "
                "(uncalibrated, so ranking metrics only).", "tab:dups", size=r"\footnotesize", sep="4pt")


def export_cleaning():
    t = T("ablation_cleaning")
    body = [row("Model", "96/98 $\\to$ NaN", "Missing flags", "ROC-AUC", "PR-AUC", "Brier", "Log-loss"), r"\midrule"]
    lab = {"lr_clean": "Logistic regression", "hgb": "Gradient boosting"}
    for m in ("lr_clean", "hgb"):
        for _, r in t[t.model == m].iterrows():
            body.append(row(lab[m], "yes" if r.sentinel_to_nan else "no", "yes" if r.missing_flags else "no",
                            f"{r.auc:.4f} $\\pm$ {r.auc_sd:.4f}", f"{r.ap:.4f}", f4(r.brier), f4(r.nll)))
        if m == "lr_clean":
            body.append(r"\midrule")
    write_table("tab_cleaning", body, "lccrrrr",
                "Effect of the cleaning choices (stratified CV on the training split; mean $\\pm$ s.d. over folds).",
                "tab:cleaning", size=r"\footnotesize")
    g = lambda m, s, f, c: float(t[(t.model == m) & (t.sentinel_to_nan == s) & (t.missing_flags == f)][c].iloc[0])
    d_lr = g("lr_clean", True, True, "auc") - g("lr_clean", False, True, "auc")
    d_hgb = g("hgb", True, True, "auc") - g("hgb", False, True, "auc")
    f_lr = g("lr_clean", True, True, "auc") - g("lr_clean", True, False, "auc")
    f_hgb = g("hgb", True, True, "auc") - g("hgb", True, False, "auc")
    put("clean_d_lr", f"{d_lr:+.3f}")
    put("clean_d_hgb", nz(f"{d_hgb:+.4f}"))
    put("flag_d_lr", f"{f_lr:+.4f}")
    put("flag_d_hgb", f"{f_hgb:+.4f}")
    big = "a large" if d_lr > 0.02 else "a modest" if d_lr > 0.005 else "a negligible"
    put("sent:cleaning",
        f"Recoding the 96/98 values as unknown (with an indicator) has {big} effect on the linear model "
        f"(CV ROC-AUC change {d_lr:+.3f}) but changes the gradient-boosting ROC-AUC by only {nz(f'{d_hgb:+.4f}')}: "
        f"trees isolate the extreme codes with a single split, while a linear model must give them a slope. "
        f"Adding missing-value indicators on top of median imputation changes ROC-AUC by {f_lr:+.4f} "
        f"(logistic regression) and {f_hgb:+.4f} (boosting), "
        + ("so the indicator matters little once the sentinels are handled." if max(abs(f_lr), abs(f_hgb)) < 0.003
           else "so the fact that income is missing carries information of its own."))


def export_tuning():
    ss = T("search_spaces")
    bp = json.loads((C.RESULTS_DIR / "best_params.json").read_text())
    body = [row("Model", "Search", "Hyper-parameter", "Search space", "Selected"), r"\midrule"]
    prev = None
    for _, r in ss.iterrows():
        sel = None
        for k, v in bp[r.model].items():
            if k.split("__")[-1] == r.parameter:
                sel = v
        sel = "None" if sel is None else (f"{sel:.4g}" if isinstance(sel, float) else str(sel))
        if prev is not None and r.model != prev:
            body.append(r"\midrule")
        body.append(row(LAB[r.model] if r.model != prev else "", r.search if r.model != prev else "",
                        tt(r.parameter), r["values"], sel))
        prev = r.model
    b = json.loads((C.RESULTS_DIR / "meta.json").read_text()).get("budget", "full")
    bud = C.BUDGETS[b]
    write_table("tab_search", body, "lllll",
                f"Hyper-parameter search spaces (stratified {C.CV_FOLDS}-fold CV on the training split, "
                f"refit on log-loss). Random forest: {bud['rf_iter']} random candidates with "
                f"{bud['rf_trees']} trees; gradient boosting: {bud['hgb_iter']} random candidates, up to 1000 "
                "boosting iterations with early stopping (patience 30) on a 10\\% internal hold-out.",
                "tab:search", size=r"\footnotesize")
    put("hgb_iters", str(bp["hgb"].get("n_iter_early_stopping", "--")))
    put("rf_iter", str(bud["rf_iter"]))
    put("hgb_iter", str(bud["hgb_iter"]))
    put("rf_trees", str(bud["rf_trees"]))
    put("lam_raw", sci(bp["lr_raw"]["lr__lam"]))
    put("lam_sc", sci(bp["scorecard"]["lr__lam"]))
    put("minshare_sc", f"{bp['scorecard']['woe__min_bin_share']:g}")

    # top-5 candidates per model (appendix)
    body = []
    for m in ORDER:
        t = T(f"cv_{m}").head(5)
        pcols = [c for c in t.columns if not any(c.endswith(s) for s in ("_mean", "_std")) and c != "rank"]
        body += [r"\midrule" if body else "", r"\multicolumn{5}{l}{\textbf{" + LAB[m] + "}} \\\\"]
        for _, r in t.iterrows():
            ptxt = ", ".join(f"{p}={_short(r[p])}" for p in pcols)
            body.append(row(int(r["rank"]), r"\parbox[t]{8.2cm}{\raggedright " + esc(ptxt) + "}",
                            f4(r.nll_mean), f4(r.auc_mean), f4(r.ap_mean)))
    body = [row("Rank", "Hyper-parameters", "Log-loss", "ROC-AUC", "PR-AUC")] + body
    write_table("tab_cv_top", body, "rlrrr", "Five best candidates per model (CV means on the training split).",
                "tab:cvtop", size=r"\scriptsize")


def _short(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "None"
    try:
        f = float(v)
        return f"{f:.3g}"
    except (TypeError, ValueError):
        return "None" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v)


def export_verification():
    v = T("lr_verification")
    body = [row("Model", "$d$", "$\\lambda$", "sklearn $C$", "Iter. (Nesterov)", "Iter. (plain)",
                "$\\max|\\Delta w_j|$", "$\\max|\\Delta p_i|$", "$J_{\\rm ours}-J_{\\rm sk}$"), r"\midrule"]
    for _, r in v.iterrows():
        plain = f"{int(r.iters_plain):,}" + ("" if r.plain_converged else "$^\\dagger$")
        body.append(row(LAB[r.model], int(r.n_features), f"{r.lam:g}", f"{r.sklearn_C:.3g}",
                        f"{int(r.iters_accelerated):,}", plain, f"{r.max_abs_coef_diff:.1e}",
                        f"{r.max_abs_prob_diff:.1e}", f"{r.J_ours - r.J_sklearn:.1e}"))
    write_table("tab_verify", body, "lrrrrrrrr",
                "Our gradient-descent logistic regression versus scikit-learn (L-BFGS, tol $10^{-12}$) on the "
                "training split, at the tuned $\\lambda$. $^\\dagger$Plain gradient descent stopped at its iteration "
                "cap before reaching the tolerance.", "tab:verify", size=r"\footnotesize")
    r0 = v.set_index("model")
    put("ver_coef_max", "$" + sci(v.max_abs_coef_diff.max()) + "$")
    put("ver_prob_max", "$" + sci(v.max_abs_prob_diff.max()) + "$")
    put("ver_it_acc_raw", f"{int(r0.loc['lr_raw', 'iters_accelerated']):,}")
    put("ver_it_plain_raw", f"{int(r0.loc['lr_raw', 'iters_plain']):,}")
    put("ver_it_acc_sc", f"{int(r0.loc['scorecard', 'iters_accelerated']):,}")
    put("ver_it_plain_sc", f"{int(r0.loc['scorecard', 'iters_plain']):,}")


def export_scorecard():
    iv = T("iv")
    body = [row("Feature", "IV", "Bins", "Trend", "Strength", "Kept"), r"\midrule"]
    def strength(x):
        return ("unpredictive" if x < 0.02 else "weak" if x < 0.1 else "medium" if x < 0.3
                else "strong" + ("$^\\ast$" if x > 0.5 else ""))
    for _, r in iv.iterrows():
        body.append(row(tt(r.feature), f3(r.iv), int(r.n_bins), r.direction, strength(r.iv),
                        "yes" if r.selected else "no"))
    write_table("tab_iv", body, "lrrllc", "Information value of the binned features (training split). Bins "
                "include the missing bin where present; strength labels follow Siddiqi~\\cite{siddiqi}. $^\\ast$IV above 0.5 "
                "is unusually high and calls for a check for leakage; see the text.", "tab:iv",
                size=r"\footnotesize")
    put("iv_top", ", ".join(tt(f) for f in iv.feature[:3]))
    put("iv_top1", tt(iv.feature[0]))
    put("iv_top1_v", f3(iv.iv[0]))
    high = iv[iv.iv > 0.5].feature.tolist()
    put("sent:iv_high",
        (f"{_join([tt(f) for f in high])} {'has' if len(high) == 1 else 'have'} IV above 0.5, which Siddiqi "
         "treats as suspiciously high and worth checking for leakage. Here the values are plausible: they are "
         "the borrower's own past delinquency and utilisation, recorded before the two-year outcome window, "
         "and they are the strongest known predictors of default.") if high else "")
    dropped = iv[~iv.selected].feature.tolist()
    put("iv_dropped", ("the only feature below the 0.02 cut-off, " + ", ".join(tt(f) for f in dropped)
                       + ", was dropped") if dropped else "no feature fell below the 0.02 cut-off")
    put("n_sc_feats", str(int(iv.selected.sum())))

    pts = T("scorecard_points")
    body = [row("Feature", "Attribute (bin)", "Count", "Default rate", "WoE", "Points"), r"\midrule"]
    prev = None
    for _, r in pts.iterrows():
        if prev is not None and r.feature != prev:
            body.append(r"\midrule")
        body.append(row(tt(r.feature) if r.feature != prev else "", esc(r.bin), n_(r["count"]),
                        pct(r.event_rate), f"{r.woe:+.3f}", f"{r.points:.0f}"))
        prev = r.feature
    F = C.SCORE_PDO / np.log(2)
    rf = C.TABLES_DIR / "score_rounding.csv"
    if rf.exists():
        sr = pd.read_csv(rf).iloc[0]
        rnd = (" Points are rounded to whole numbers for display, so a sum of table entries can differ slightly from "
               f"the exact score: on the test split by at most {sr.max_abs_diff:.1f} points (mean "
               f"{sr.mean_abs_diff:.2f}).")
    else:
        rnd = (" Points are rounded to whole numbers for display, so a sum of table entries can differ slightly from "
               "the exact score.")
    write_table("tab_points", body, "llrrrr",
                f"The final scorecard. Score $=\\sum$ points; {C.SCORE_BASE} points correspond to good:bad odds of "
                f"{C.SCORE_BASE_ODDS}:1 and every {C.SCORE_PDO} points double the odds (factor {F:.2f}). "
                "Missing bins of the late-payment counts contain the 96/98 codes." + rnd, "tab:points",
                size=r"\scriptsize", long=True)
    rc = T("reason_codes")
    body = [row("Applicant", "Score", "Reason 1", "Reason 2", "Reason 3"), r"\midrule"]
    for _, r in rc.iterrows():
        body.append(row(int(r.applicant), f"{r.score:.0f}", esc(r.reason_1), esc(r.reason_2), esc(r.reason_3)))
    write_table("tab_reasons", body, "rrlll", "Adverse-action reason codes for the three lowest-scoring test "
                "applicants: the features whose points fall furthest below the best attainable points.",
                "tab:reasons", size=r"\footnotesize")
    cut = T("score_cutoffs").set_index("k")["score_cutoff"]
    for k in C.COST_RATIOS:
        put(f"cut_k{k}", f"{cut[k]:.0f}")


def export_calibration():
    t = T("calibration_selection")
    met = T("test_metrics")
    body = [row("Model", "CV log-loss: none", "sigmoid", "isotonic", "Chosen", "Test ECE before", "Test ECE after"),
            r"\midrule"]
    chosen = {}
    for m in ORDER:
        g = t[t.model == m].set_index("method")
        c = g.index[g.chosen.astype(bool)][0]
        chosen[m] = c
        e = met[met.model == m].set_index("probs")
        cells = [(f"\\textbf{{{f4(g.loc[x, 'cv_logloss'])}}}" if x == c else f4(g.loc[x, "cv_logloss"]))
                 for x in ("none", "sigmoid", "isotonic")]
        body.append(row(LAB[m], *cells, c, f4(e.loc["raw", "ece"]), f4(e.loc["calibrated", "ece"])))
    write_table("tab_calibration", body, "lrrrlrr",
                "Calibration-method selection by 5-fold CV log-loss inside V1, and the expected calibration "
                "error (15 equal-mass bins) on the untouched test split before and after calibration.",
                "tab:calibration", size=r"\footnotesize")
    names = {"none": "no recalibration", "sigmoid": "Platt scaling", "isotonic": "isotonic regression"}
    groups = {}
    for m, c in chosen.items():
        groups.setdefault(c, []).append(LOW[m])
    parts = [f"{names[c]} for {_join(v)}" for c, v in groups.items()]
    put("sent:calibration", "The V1 cross-validation selected " + "; ".join(parts) + ".")
    for m in ORDER:
        put(f"cal_{m}", names[chosen[m]])


def _join(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def export_test():
    ci_ = T("bootstrap_ci")
    met = T("test_metrics")
    dl = T("delong")
    g = lambda m, k: ci_[(ci_.model == m) & (ci_.metric == k)].iloc[0]
    body = [row("Model", "ROC-AUC", "PR-AUC", "Brier", "Log-loss", "ECE", "KS"), r"\midrule"]
    for m in ORDER:
        e = met[(met.model == m)].set_index("probs")
        body.append(row(LAB[m], ci(*g(m, "roc_auc")[["estimate", "lo", "hi"]]),
                        ci(*g(m, "pr_auc")[["estimate", "lo", "hi"]]),
                        ci(*g(m, "brier")[["estimate", "lo", "hi"]], fmt=f4),
                        f4(e.loc["calibrated", "log_loss"]), f4(e.loc["calibrated", "ece"]),
                        f3(e.loc["raw", "ks"])))
    nb = json.loads((C.RESULTS_DIR / "meta.json").read_text()).get("budget", "full")
    write_table("tab_test", body, "lllllrr",
                f"Test-set performance ({RES['n_test']} applicants, {RES['pos_test']} defaults) with 95\\% "
                f"percentile bootstrap intervals ({C.BUDGETS[nb]['n_boot']} replicates). Ranking metrics use the "
                "models' own scores; Brier, log-loss and ECE use the calibrated probabilities.",
                "tab:test", size=r"\footnotesize", sep="4pt")
    auc = {m: float(g(m, "roc_auc").estimate) for m in ORDER}
    ap = {m: float(g(m, "pr_auc").estimate) for m in ORDER}
    br = {m: float(g(m, "brier").estimate) for m in ORDER}
    for m in ORDER:
        put(f"auc_{m}", f3(auc[m]))
        put(f"ap_{m}", f3(ap[m]))
        put(f"brier_{m}", f4(br[m]))
        put(f"auc_ci_{m}", f"[{f3(g(m, 'roc_auc').lo)}, {f3(g(m, 'roc_auc').hi)}]")
    rank = sorted(ORDER, key=lambda m: -auc[m])
    put("best_auc_model", LOW[rank[0]])
    put("best_auc", f3(auc[rank[0]]))
    rank_ap = sorted(ORDER, key=lambda m: -ap[m])
    put("best_ap_model", LOW[rank_ap[0]])
    put("best_ap", f3(ap[rank_ap[0]]))
    prev = json.loads((C.RESULTS_DIR / "audit.json").read_text())["prevalence"]
    put("ap_lift", f"{ap[rank_ap[0]] / prev:.1f}")
    put("sent:discrimination",
        "Ordered by test ROC-AUC the models rank " + ", ".join(f"{LOW[m]} ({f3(auc[m])})" for m in rank)
        + ". The PR-AUC ordering is " + ", ".join(f"{LOW[m]} ({f3(ap[m])})" for m in rank_ap) + ".")
    gap = auc["scorecard"] - auc["lr_raw"]
    put("gap_sc_raw", f3(gap))

    # significance table
    bd = T("bootstrap_diffs")
    body = [row("Comparison", "$\\Delta$ROC-AUC", "$z$", "$p$", "$\\Delta$PR-AUC [95\\% CI]",
                "$\\Delta$cost, $k=10$ [95\\% CI]"), r"\midrule"]
    sig_sent = []
    for _, r in dl[dl.reference != "(CI)"].iterrows():
        d_ap = bd[(bd.model == r.model) & (bd.reference == r.reference) & (bd.metric == "pr_auc")]
        d_c = bd[(bd.model == r.model) & (bd.reference == r.reference) & (bd.metric == "cost_k10_empirical")]
        apc = ci(*d_ap.iloc[0][["diff", "lo", "hi"]], fmt=lambda x: f"{x:+.3f}") if len(d_ap) else "--"
        cc = ci(*d_c.iloc[0][["diff", "lo", "hi"]], fmt=lambda x: f"{x:+.4f}") if len(d_c) else "--"
        body.append(row(f"{LAB[r.model]} $-$ {LAB[r.reference]}", f"{r['diff']:+.4f}", f"{r.z:.2f}",
                        pval(r.p_value), apc, cc))
        if r.reference == "scorecard" and r.model in ("rf", "hgb"):
            s = "significant" if r.p_value < 0.05 else "not significant"
            sig_sent.append(f"{LOW[r.model]} {'+' if r['diff'] >= 0 else '$-$'}{abs(r['diff']):.4f} "
                            f"({s}, {pval(r.p_value)})")
        if r.model == "hgb" and r.reference == "scorecard":
            put("dl_hgb_sc_p", pval(r.p_value))
            put("dl_hgb_sc_d", f"{r['diff']:+.4f}")
            put("hgb_sc_sig", "yes" if r.p_value < 0.05 else "no")
            if len(d_c):
                lo, hi = d_c.iloc[0][["lo", "hi"]]
                put("cost_hgb_sc_excl0", "yes" if (hi < 0 or lo > 0) else "no")
                put("cost_hgb_sc_ci", f"[{lo:+.4f}, {hi:+.4f}]")
    write_table("tab_significance", body, "lrrrll",
                "Paired comparisons on the test split. $z$ and $p$: DeLong's test for correlated ROC curves~\\cite{delong}; "
                "PR-AUC and cost differences use paired bootstrap percentile intervals. "
                "Negative cost differences favour the first model.", "tab:significance", size=r"\footnotesize",
                sep="3.5pt")
    put("sent:significance", "Relative to the scorecard, the ROC-AUC differences are " + "; ".join(sig_sent) + ".")
    r = dl[(dl.model == "hgb") & (dl.reference == "scorecard")].iloc[0]
    if r.p_value < 0.05 and r["diff"] > 0:
        txt = ("The test set is large, so even small differences are statistically significant. Whether a gain of "
               "this size justifies giving up the scorecard's transparency depends on the costs "
               "(Section~\\ref{sec:res-cost}).")
    elif r.p_value < 0.05:
        txt = ("Here the scorecard ranks borrowers significantly better than gradient boosting, so on this data "
               "the transparent model loses nothing in discrimination.")
    else:
        txt = ("With this test set the difference cannot be distinguished from sampling noise, so the simpler "
               "model gives up no measurable ranking power.")
    put("sent:sig_meaning", txt)


def export_costs():
    c = T("test_costs")
    ci_ = T("bootstrap_ci")
    triv = T("trivial_costs").set_index("k")
    bd = T("bootstrap_diffs")
    body = [row("$k$", "$t^*_{\\rm Bayes}$", "Model", "$t$ (V2)", "Cost, V2 threshold [95\\% CI]",
                "Cost, Bayes $t^*$", "Normalized", "Declined", "Caught"), r"\midrule"]
    best_by_k = {}
    e10 = c[(c.k == 10) & (c.rule == "empirical")].set_index("model")
    put("_best10", e10.cost.idxmin())
    for k in C.COST_RATIOS:
        tb = triv.loc[k]
        first = True
        sub = c[(c.k == k)]
        e = sub[sub.rule == "empirical"].set_index("model")
        bay = sub[sub.rule == "bayes"].set_index("model")
        best_by_k[k] = e.cost.idxmin()
        for m in ORDER:
            g = ci_[(ci_.model == m) & (ci_.metric == f"cost_k{k}_empirical")].iloc[0]
            cost_txt = ci(g.estimate, g.lo, g.hi, fmt=f4)
            if m == best_by_k[k]:
                cost_txt = r"\textbf{" + cost_txt + "}"
            body.append(row(str(k) if first else "", f3(1 / (1 + k)) if first else "", LAB[m],
                            f3(e.loc[m, "threshold"]), cost_txt, f4(bay.loc[m, "cost"]),
                            f3(e.loc[m, "normalized_cost"]), pct(e.loc[m, "decline_rate"]),
                            pct(e.loc[m, "tpr"])))
            first = False
        body.append(row("", "", r"\textit{Approve / decline all}", "", f"{f4(tb.approve_all)} / {f4(tb.decline_all)}",
                        "", "1.000", "", ""))
        if k != C.COST_RATIOS[-1]:
            body.append(r"\midrule")
    write_table("tab_costs", body, "rrllllrrr",
                "Expected cost per applicant on the test split (declined good = 1, approved default = $k$). "
                "``Normalized'' divides by the cheaper trivial policy. Declined: share of applicants declined; "
                "Caught: share of defaulters declined (both at the V2 threshold). Bold: lowest cost for each $k$.",
                "tab:costs", size=r"\footnotesize", sep="3pt")
    e = c[c.rule == "empirical"]
    for k in C.COST_RATIOS:
        bm = best_by_k[k]
        r = e[(e.k == k) & (e.model == bm)].iloc[0]
        put(f"bestcost_k{k}_model", LOW[bm])
        put(f"bestcost_k{k}", f4(r.cost))
        put(f"bestnorm_k{k}", f3(r.normalized_cost))
        put(f"bestsave_k{k}", pct(1 - r.normalized_cost, 0))
        sc = e[(e.k == k) & (e.model == "scorecard")].iloc[0]
        put(f"scnorm_k{k}", f3(sc.normalized_cost))
        put(f"sc_tpr_k{k}", pct(sc.tpr, 0))
        put(f"sc_decl_k{k}", pct(sc.decline_rate, 0))
        tb = triv.loc[k]
        put(f"triv_k{k}", "approving everyone" if tb.approve_all < tb.decline_all else "declining everyone")
    groups = {}
    for k in C.COST_RATIOS:
        groups.setdefault(RES[f"triv_k{k}"], []).append(f"$k={k}$")
    parts = [f"{pol} for {_join(ks)}" for pol, ks in groups.items()]
    put("sent:triv", "The cheaper trivial policy is " + "; it is ".join(parts) + ".")
    raw10 = e[(e.k == 10) & (e.model == "lr_raw")].iloc[0]
    put("rawnorm_k10", f3(raw10.normalized_cost))
    # Bayes vs empirical
    piv = c[c.k.isin(C.COST_RATIOS)].pivot_table(index=["model", "k"], columns="rule", values="cost")
    rel = ((piv.bayes - piv.empirical) / piv.empirical)
    put("bayes_emp_meanabs", pct(rel.abs().mean(), 1))
    put("bayes_emp_max", pct(rel.abs().max(), 1))
    nb = int((piv.bayes <= piv.empirical + 1e-12).sum())
    put("bayes_wins", f"{nb} of {len(piv)}")
    # Table 11 shows 4 decimals, so near-ties can look like ties there: say so explicitly.
    diff = piv.bayes - piv.empirical
    ties = int((diff.abs() <= 1e-12).sum())
    near = diff[(diff > 1e-12) & (piv.bayes.round(4) <= piv.empirical.round(4))]
    n_test = int(T("split_summary").n.iloc[3])
    txt = (f"On unrounded costs, the data-free Bayes threshold is at least as good as the V2-optimised one in "
           f"{nb} of {len(piv)} model--$k$ combinations"
           + ("" if ties == 0 else " (one of them an exact tie)" if ties == 1 else f" ({ties} of them exact ties)")
           + ".")
    if len(near):
        who = _join([f"{LOW[m].replace('the raw-feature logistic regression', 'the raw-feature baseline')} at $k={k}$"
                     for m, k in near.index])
        units = _join([f"{v * n_test:.0f}" for v in near.values])
        txt += (f" In {'one more' if len(near) == 1 else f'{len(near)} more'} ({who}) the Bayes threshold is worse by "
                f"only {units} cost unit{'s' if near.values.max() * n_test > 1.5 else ''} over all {n_test:,} test "
                "applicants, which rounds to a tie in Table~\\ref{tab:costs}.")
    put("sent:bayes_wins", txt)
    th = T("thresholds")
    put("thr_absdiff", f3((th.empirical - th.bayes).abs().mean()))
    # are the tree-model gains over the scorecard distinguishable?
    sent = []
    for k in C.COST_RATIOS:
        d = bd[(bd.model == best_by_k[k]) & (bd.reference == "scorecard") & (bd.metric == f"cost_k{k}_empirical")]
        if best_by_k[k] == "scorecard":
            sent.append(f"at $k={k}$ the scorecard itself is cheapest")
        elif len(d):
            r = d.iloc[0]
            s = "an interval that excludes zero" if r.hi < 0 else "an interval that includes zero"
            sent.append(f"at $k={k}$ {LOW[best_by_k[k]]} saves {abs(r['diff']):.4f} units per applicant "
                        f"over the scorecard ({s}, [{r.lo:+.4f}, {r.hi:+.4f}])")
    put("sent:cost_gap", "In paired bootstrap terms, " + "; ".join(sent) + ".")


def export_classweight():
    t = T("ablation_class_weight")
    body = [row("Model", "Class weight", "ROC-AUC", "PR-AUC", "Brier", "Mean PD", "Cost $k$=10 at $t^*$",
                "Brier (recal.)", "Cost (recal.)"), r"\midrule"]
    for m in [x for x in ORDER if x in set(t.model)]:
        for _, r in t[t.model == m].iterrows():
            body.append(row(LAB[m] if r.class_weight == "none" else "", r.class_weight, f4(r.auc), f4(r.ap),
                            f4(r.brier), f3(r.mean_pd), f4(r.cost_k10_bayes_uncal), f4(r.brier_recal),
                            f4(r.cost_k10_bayes_recal)))
    write_table("tab_classweight", body, "llrrrrrrr",
                f"Class weighting versus threshold-only handling of imbalance (out-of-fold predictions, training "
                f"split; prevalence {pct(t.prevalence.iloc[0], 2)}). ``Recal.'' applies out-of-fold Platt scaling "
                "before the Bayes threshold $t^*=1/11$.", "tab:classweight", size=r"\scriptsize")
    h = t[t.model == "hgb"].set_index("class_weight")
    put("cw_meanpd", f3(h.loc["balanced", "mean_pd"]))
    put("cw_brier_none", f4(h.loc["none", "brier"]))
    put("cw_brier_bal", f4(h.loc["balanced", "brier"]))
    put("cw_dauc", f"{h.loc['balanced', 'auc'] - h.loc['none', 'auc']:+.4f}")
    put("cw_cost_uncal", f4(h.loc["balanced", "cost_k10_bayes_uncal"]))
    put("cw_cost_none", f4(h.loc["none", "cost_k10_bayes_uncal"]))
    put("cw_cost_recal", f4(h.loc["balanced", "cost_k10_bayes_recal"]))
    d_auc = (t[t.class_weight == "balanced"].set_index("model").auc - t[t.class_weight == "none"].set_index("model").auc)
    put("cw_dauc_max", f"{d_auc.abs().max():.4f}")


def export_explain():
    pi = T("permutation_importance")
    ag = T("importance_agreement")
    rg = T("scorecard_ranges")
    top = {m: pi[pi.model == m].sort_values("importance", ascending=False).feature.tolist()[:3] for m in ORDER}
    for m in ORDER:
        put(f"pi_top_{m}", ", ".join(tt(f) for f in top[m]))
    put("sc_range_top", ", ".join(tt(f) for f in rg.feature[:3]))
    put("sc_range_top1_pts", f"{rg.points_range.iloc[0]:.0f}")
    gtau = lambda a, b: float(ag[((ag.a == a) & (ag.b == b)) | ((ag.a == b) & (ag.b == a))].tau.iloc[0])
    put("tau_hgb_sc", f"{gtau('hgb', 'scorecard_points'):.2f}")
    put("tau_rf_sc", f"{gtau('rf', 'scorecard_points'):.2f}")
    put("tau_hgb_rf", f"{gtau('hgb', 'rf'):.2f}")
    put("tau_raw_sc", f"{gtau('lr_raw', 'scorecard_points'):.2f}")
    wide = pd.read_csv(C.TABLES_DIR / "importance_wide.csv").set_index("feature")
    order = wide[["scorecard", "rf", "hgb"]].mean(axis=1).sort_values(ascending=False).index
    body = [row("Feature", "Scorecard pts range", *[LAB[m] for m in ORDER]), r"\midrule"]
    for f in order:
        body.append(row(tt(f), f"{wide.loc[f, 'scorecard_points']:.0f}",
                        *[nz(f"{wide.loc[f, m]:.4f}") for m in ORDER]))
    write_table("tab_importance", body, "lrrrrr",
                "Feature importance: range of scorecard points, and permutation importance (mean drop in test "
                "ROC-AUC) for every model on the same original features.", "tab:importance", size=r"\footnotesize")
    agree = gtau("hgb", "scorecard_points")
    put("sent:agreement",
        f"Kendall's rank correlation between the gradient-boosting permutation ranking and the scorecard's points "
        f"ranking is $\\tau={agree:.2f}$ (random forest: $\\tau={gtau('rf', 'scorecard_points'):.2f}$), "
        + ("so the black-box models and the scorecard largely agree on what drives risk."
           if agree >= 0.6 else
           "a moderate agreement: the models share the leading drivers but order the weaker features differently."))


def export_age():
    ab = T("ablation_age")
    bands = T("age_bands")
    body = [row("Model", "Age used", "ROC-AUC", "PR-AUC", "Brier"), r"\midrule"]
    for m in ("scorecard", "hgb"):
        for _, r in ab[ab.model == m].iterrows():
            body.append(row(LAB[m] if r.age_used else "", "yes" if r.age_used else "no",
                            f"{r.auc:.4f} $\\pm$ {r.auc_sd:.4f}", f4(r.ap), f4(r.brier)))
    write_table("tab_age_ablation", body, "llrrr", "Dropping age (stratified CV on the training split).",
                "tab:ageabl", size=r"\footnotesize")
    g = lambda m, u, c: float(ab[(ab.model == m) & (ab.age_used == u)][c].iloc[0])
    put("age_dauc_sc", f"{g('scorecard', False, 'auc') - g('scorecard', True, 'auc'):+.4f}")
    put("age_dauc_hgb", f"{g('hgb', False, 'auc') - g('hgb', True, 'auc'):+.4f}")
    body = [row("Age band", "Test $n$", "Default rate", "Mean PD (SC)", "Mean PD (GB)", "Decline (SC)",
                "Decline (GB)"), r"\midrule"]
    for _, r in bands.iterrows():
        body.append(row(r.band, n_(r.n), pct(r.default_rate), pct(r.pd_scorecard), pct(r.pd_hgb),
                        pct(r.decline_scorecard), pct(r.decline_hgb)))
    write_table("tab_age_bands", body, "lrrrrrr", "Outcomes by age band on the test split at $k=10$ "
                "(V2 thresholds). SC = scorecard, GB = gradient boosting.", "tab:agebands", size=r"\footnotesize")
    y_, o_ = bands.iloc[0], bands.iloc[-1]
    put("age_young_dr", pct(y_.default_rate))
    put("age_old_dr", pct(o_.default_rate))
    put("age_young_decl", pct(y_.decline_hgb, 0))
    put("age_old_decl", pct(o_.decline_hgb, 0))
    put("age_young_band", y_.band)
    put("age_old_band", o_.band)
    gap = np.max(np.abs(bands.pd_hgb - bands.default_rate))
    put("age_max_calgap", pct(gap, 1))


def export_regb():
    f = C.TABLES_DIR / "age_points.csv"
    if not f.exists():
        put("sent:regb", "Age was not retained by the scorecard, so the Regulation~B condition does not arise.")
        return
    t = pd.read_csv(f)
    old = t[t.age >= 62].points_rel.min()
    young = t[t.age < 62].points_rel.max()
    ok = old >= young - 1e-9
    put("regb_gap", f"{old - young:+.0f}")
    put("sent:regb",
        ((f"Every age of 62 or above receives at least as many age points as the most favoured age below 62"
          + (" (the bin that contains 62 also contains the ages just below it, so they score the same)"
             if abs(old - young) < 0.5 else f" (by {old - young:.0f} points)")
          + ", so the fitted scorecard satisfies the specific age-point condition of Regulation~B that we "
          "examine. This does not by itself establish regulatory compliance or fairness "
          "(Section~\\ref{sec:discussion}).")
         if ok else
         f"Some ages of 62 or above receive fewer age points ({old - young:+.0f}) than the most favoured age "
         f"below 62, so as fitted the scorecard would \\emph{{not}} meet the Regulation~B condition; capping the "
         f"age points of applicants aged 62+ at that maximum would be required before deployment."))


def export_failure():
    fa = T("failure_analysis")
    body = [row("Group", "$n$", "Mean PD", "Any prior late", "Median util", "Median age", "Income missing"),
            r"\midrule"]
    for _, r in fa.iterrows():
        body.append(row(r.group, n_(r.n), pct(r.mean_pd), pct(r.any_late, 0), f"{r.median_util:.2f}",
                        f"{r.median_age:.0f}", pct(r.income_missing, 0)))
    m = fa.model.iloc[0]
    write_table("tab_failure", body, "lrrrrrr",
                f"Who {LOW[m]} gets wrong at $k=10$ (test split, V2 threshold).",
                "tab:failure", size=r"\footnotesize")
    f = fa.set_index("group")
    fn, tp = f.loc["Missed defaulters (FN)"], f.loc["Caught defaulters (TP)"]
    put("fail_model", LOW[m])
    put("fn_n", n_(fn.n))
    put("fn_share", pct(fn.n / (fn.n + tp.n), 0))
    put("fn_anylate", pct(fn.any_late, 0))
    put("tp_anylate", pct(tp.any_late, 0))
    put("fn_util", f"{fn.median_util:.2f}")
    put("tp_util", f"{tp.median_util:.2f}")
    put("fn_pd", pct(fn.mean_pd))
    if fn.any_late < tp.any_late and fn.median_util < tp.median_util:
        put("sent:failure", "On the variables in the data, the missed defaulters therefore look much like good "
            "borrowers: the ten features carry only weak signals of their default, which suggests that many of "
            "these errors reflect the limits of the available data rather than of this particular model.")
    else:
        put("sent:failure", "The missed defaulters do not differ much from the caught ones, which suggests that "
            "better features would help more than a different learner.")


def export_extra():
    """Sentences used by the Discussion and Conclusions."""
    dl = T("delong")
    r = dl[(dl.model == "hgb") & (dl.reference == "scorecard")].iloc[0]
    d = r["diff"]
    word = ("no" if abs(d) < 0.002 else "a very small" if abs(d) < 0.006 else "a small" if abs(d) < 0.015
            else "a substantial")
    put("gap_word", word)
    put("sent:gap",
        f"Gradient boosting and the scorecard differ by {d:+.4f} in test ROC-AUC, {word} difference"
        + (" in favour of boosting." if d > 0 else " in favour of the scorecard." if d < 0 else "."))
    t = T("ablation_class_weight")
    h = t[t.model == "hgb"].set_index("class_weight")
    put("sent:cw",
        f"With balanced weights the boosting model's mean predicted PD becomes {h.loc['balanced', 'mean_pd']:.3f} "
        f"against a true prevalence of {t.prevalence.iloc[0]:.3f}, and its Brier score moves from "
        f"{h.loc['none', 'brier']:.4f} to {h.loc['balanced', 'brier']:.4f}, while ROC-AUC changes by only "
        f"{h.loc['balanced', 'auc'] - h.loc['none', 'auc']:+.4f}. Applying the Bayes threshold $t^*=1/11$ to "
        f"the weighted probabilities gives a cost of {h.loc['balanced', 'cost_k10_bayes_uncal']:.4f} per "
        f"applicant, against {h.loc['none', 'cost_k10_bayes_uncal']:.4f} without weights; after out-of-fold Platt "
        f"recalibration the weighted model costs {h.loc['balanced', 'cost_k10_bayes_recal']:.4f}.")
    # tuning sensitivity
    spreads = {}
    for m in ("rf", "hgb"):
        t5 = T(f"cv_{m}").head(5)
        spreads[m] = float(t5.nll_mean.max() - t5.nll_mean.min())
    mx = max(spreads.values())
    put("sent:tuning_spread",
        f"The CV log-loss of the five best candidates spans only {spreads['rf']:.4f} (random forest) and "
        f"{spreads['hgb']:.4f} (boosting), "
        + ("so the ensembles are insensitive to the exact hyper-parameters within the explored ranges."
           if mx < 0.002 else "so the choice of hyper-parameters matters at the margin."))
    # agreement of the raw baseline
    ag = T("importance_agreement")
    vs = ag[(ag.a == "scorecard_points") | (ag.b == "scorecard_points")].copy()
    vs["other"] = np.where(vs.a == "scorecard_points", vs.b, vs.a)
    vs = vs[vs.other != "scorecard"]
    lowest = vs.loc[vs.tau.idxmin(), "other"]
    put("sent:raw_tau",
        (f"The raw-feature baseline agrees least with the scorecard's points (Kendall $\\tau={RES['tau_raw_sc']}$), "
         "consistent with the sentinel codes distorting its use of the late-payment counts."
         if lowest == "lr_raw" else
         f"The raw-feature baseline's ranking has Kendall $\\tau={RES['tau_raw_sc']}$ with the scorecard's points."))
    # age calibration by band
    b = T("age_bands")
    gap = float(np.max(np.abs(b.pd_hgb - b.default_rate)))
    gap_sc = float(np.max(np.abs(b.pd_scorecard - b.default_rate)))
    put("sent:age_cal",
        (f"The calibrated PDs track these rates closely (largest band-level gap {100 * max(gap, gap_sc):.1f} "
         "percentage points), so neither model systematically over- or under-predicts risk for any age group, and "
         "the differences in decline rates across ages are consistent with the differences in observed default "
         "rates. Calibration alone, however, cannot show that repayment risk is the only reason for these "
         "differences, or that they are fair."
         if max(gap, gap_sc) < 0.015 else
         f"The calibrated PDs deviate from these rates by up to {100 * max(gap, gap_sc):.1f} percentage points "
         "in some band, so part of the difference in decline rates across ages is a calibration error rather than a "
         "difference in observed repayment."))
    cw = T("ablation_class_weight")
    dd = (cw[cw.class_weight == "balanced"].set_index("model").auc - cw[cw.class_weight == "none"].set_index("model").auc)
    good = [m for m in ("scorecard", "rf", "hgb") if m in dd.index]
    dgood = float(dd[good].abs().max())
    raw = cw[cw.model == "lr_raw"].set_index("class_weight")
    draw = float(dd.get("lr_raw", 0.0))
    sc_cost = float(cw[(cw.model == "scorecard") & (cw.class_weight == "none")].cost_k10_bayes_recal.iloc[0])
    names = _join([LOW[m].replace("the WoE scorecard", "the scorecard") for m in good])
    txt = (f"For {names}, reweighting changes ROC-AUC by at most {dgood:.4f}, so it achieves nothing that moving "
           "the threshold cannot, and it makes the probabilities worse calibrated. We therefore leave the "
           "training data unweighted." if dgood < 0.005 else
           f"For {names}, reweighting changes ROC-AUC by up to {dgood:.4f}, but it hurts calibration, so any gain "
           "has to be weighed against the recalibration it then needs.")
    # models for which weighting is worse even after recalibration
    rc = cw.pivot(index="model", columns="class_weight", values="cost_k10_bayes_recal")
    worse = [m for m in good if rc.loc[m, "balanced"] > rc.loc[m, "none"] + 0.003]
    for m in worse:
        txt += (f" For {LOW[m]}, weighting even raises the recalibrated cost at $k=10$ "
                f"({rc.loc[m, 'balanced']:.4f} against {rc.loc[m, 'none']:.4f}).")
    if abs(draw) >= 0.01:
        txt += (f" The raw-feature baseline behaves differently: balanced weights raise its ROC-AUC from "
                f"{raw.loc['none', 'auc']:.3f} to {raw.loc['balanced', 'auc']:.3f}, and after recalibration its cost "
                f"falls from {raw.loc['none', 'cost_k10_bayes_recal']:.4f} to {raw.loc['balanced', 'cost_k10_bayes_recal']:.4f}. "
                "We attribute this to misspecification. When a linear model cannot fit the data, changing the "
                "weights changes which errors its best linear fit makes, and here the weighted fit happens to rank "
                f"better. Its cost is still much higher than that of the unweighted scorecard ({sc_cost:.4f}).")
        put("sent:cw_exception",
            "The raw-feature baseline does gain from weighting, but only because it is misspecified "
            "(Section~\\ref{sec:res-imb}), and fixing its feature coding helps it much more.")
    else:
        put("sent:cw_exception", "")
    put("sent:cw_verdict", txt)
    # raw baseline: features whose permutation *raises* AUC (wrong-signed coefficients)
    import joblib
    wide = pd.read_csv(C.TABLES_DIR / "importance_wide.csv").set_index("feature")
    neg = wide["lr_raw"][wide["lr_raw"] < -0.01].sort_values()
    txt = ""
    vh = C.RESULTS_DIR / "verify_history.joblib"
    if len(neg) and vh.exists():
        h = joblib.load(vh)["lr_raw"]
        coef = dict(zip(h[5], h[3]))
        f = neg.index[0]
        if coef.get(f, 0) < 0:
            txt = (f"Permuting {tt(f)} actually \\emph{{raises}} the baseline's test ROC-AUC by {-neg.iloc[0]:.3f}. "
                   f"Its fitted coefficient is negative (${coef[f]:.2f}$ on the standardised scale, "
                   "Figure~\\ref{fig:verify}b), i.e. the model has learned that more delinquencies mean lower "
                   "risk. The most likely cause is the 98 code, which appears in all three late-payment columns "
                   "at once: the negative weight partly cancels the huge positive contribution the other two "
                   "columns make for those rows. None of the models that handle the codes show this.")
    put("sent:raw_negpi", txt)
    # why the scorecard declines more than boosting in every age band
    th = T("thresholds").query("k == 10").set_index("model")
    c10 = T("test_costs").query("k == 10 and rule == 'empirical'").set_index("model")
    if {"scorecard", "hgb"} <= set(th.index):
        ts, tg = th.loc["scorecard", "empirical"], th.loc["hgb", "empirical"]
        ds, dg = c10.loc["scorecard", "decline_rate"], c10.loc["hgb", "decline_rate"]
        put("sent:age_thr",
            (f"The two models' decline rates differ at every age mainly because their V2 thresholds at $k=10$ "
             f"differ ({ts:.3f} for the scorecard, {tg:.3f} for boosting, against the Bayes value 0.091), so "
             f"overall they decline {100 * ds:.1f}\\% and {100 * dg:.1f}\\% of applicants; the shape of the "
             "age gradient is the same for both.") if abs(ts - tg) > 0.01 else
            (f"The two models use similar V2 thresholds at $k=10$ ({ts:.3f} and {tg:.3f}) and decline similar "
             f"shares overall ({100 * ds:.1f}\\% and {100 * dg:.1f}\\%), with the same age gradient."))
    tau = float(RES["tau_hgb_sc"])
    agree = tau >= 0.6
    put("sent:agree_disc",
        ("Their importance rankings agree well with the scorecard's points (Section~\\ref{sec:res-explain}), so "
         "the ensembles rely on the same main risk drivers as the scorecard."
         if agree else
         "Their importance rankings agree only moderately with the scorecard's points (Section~\\ref{sec:res-explain}), "
         "so the ensembles weigh the weaker features differently, and an analyst would want to see why before relying on them."))
    put("sent:concl_explain",
        ("the ensembles can be explained at the global level and rely on the same risk drivers as the scorecard, "
         if agree else "the ensembles can be explained at the global level, although their rankings of the weaker "
         "risk drivers differ from the scorecard's, ")
        + "but only the scorecard provides individual reason codes and a directly checkable treatment of age.")
    # costs
    c = T("test_costs")
    e = c[(c.rule == "empirical") & (c.model == RES["_best10"])].sort_values("k")
    kmin = int(e.loc[e.normalized_cost.idxmin(), "k"])
    put("sent:k_min", f"In Figure~\\ref{{fig:cost}}(b) the normalised cost of {LOW[RES['_best10']]}, the cheapest model "
        f"at $k=10$, is lowest at $k={kmin}$"
        + (", close to that crossover." if 7 <= kmin <= 20 else "."))
    e10 = c[(c.rule == "empirical") & (c.k == 10) & (c.model.isin(["scorecard", "rf", "hgb"]))]
    spread = float(e10.normalized_cost.max() - e10.normalized_cost.min())
    gain = 1 - float(e10.normalized_cost.min())
    small = spread < 0.5 * gain
    put("sent:cost_vs_trivial",
        (f"At $k=10$ the normalised costs of the scorecard and the two ensembles span only {spread:.3f}, small "
         f"compared with the {gain:.3f} by which the best of them beats the trivial policies; the paired bootstrap "
         "intervals in Table~\\ref{tab:significance} show which of these differences can be told apart from noise."
         if small else
         f"At $k=10$ the normalised costs of the scorecard and the two ensembles span {spread:.3f}, a substantial "
         f"part of the {gain:.3f} by which the best of them beats the trivial policies, so the choice of model "
         "matters economically."))
    rel = float(RES["bayes_emp_meanabs"].rstrip("%").rstrip("\\"))
    close = rel < 3.0
    put("sent:bayes_disc",
        ("because the calibrated probabilities are reliable (Figure~\\ref{fig:reliability}), the data-free Bayes "
         "threshold $1/(1+k)$ performs about as well as a threshold tuned on V2 (Section~\\ref{sec:res-cost}). A "
         "lender can therefore change its cost assumption without re-estimating anything, which matters because "
         "the true $k$ is uncertain and changes with the economic cycle." if close else
         "the Bayes threshold $1/(1+k)$ and the V2-tuned threshold give noticeably different costs "
         "(Section~\\ref{sec:res-cost}), a sign that the calibrated probabilities are not yet reliable enough to "
         "be thresholded directly; the empirically tuned threshold is the safer choice here."))
    put("sent:concl_bayes",
        ("once probabilities are calibrated, the Bayes rule $t^*=1/(1+k)$ gives decisions about as good as a "
         "threshold optimised on held-out data, so a lender can change its cost assumption without refitting."
         if close else
         "the Bayes rule $t^*=1/(1+k)$ and a threshold optimised on held-out data still give different costs, "
         "so the thresholds should be tuned rather than derived."))
    put("sent:concl_governance",
        ("Since the scorecard and the ensembles differ little in cost, choosing between them is mainly a question "
         "of governance. We would keep the scorecard as the default and use an ensemble only if its savings at the "
         "lender's own cost ratio justify the extra complexity and its explanations are good enough for regulators."
         if small else
         "Here the ensembles' cost advantage is large enough to justify the extra governance work they need, such "
         "as local explanations, monotonicity checks and a fairness review before deployment."))
    v = T("lr_verification").set_index("model").loc["lr_raw"]
    put("sent:gd_lesson",
        f"on the collinear raw features plain gradient descent {'had not converged' if not v.plain_converged else 'needed'} "
        f"{'after ' if not v.plain_converged else ''}{int(v.iters_plain):,} iterations, while Nesterov's method "
        f"with restart converged in {int(v.iters_accelerated):,}.")
    # age discussion
    ab = T("ablation_age")
    d_sc = float(ab[(ab.model == "scorecard") & (~ab.age_used)].auc.iloc[0] - ab[(ab.model == "scorecard") & (ab.age_used)].auc.iloc[0])
    b = T("age_bands")
    put("sent:age_disc",
        f"Removing age changes the scorecard's CV ROC-AUC by {d_sc:+.4f} (Appendix, Table~\\ref{{tab:ageabl}}), so age "
        + ("carries information the other features do not fully replace. " if d_sc < -0.002 else
           "adds little beyond the other features. ")
        + f"Observed default rates fall from {100 * b.default_rate.iloc[0]:.1f}\\% in the youngest band to "
        f"{100 * b.default_rate.iloc[-1]:.1f}\\% in the oldest, and the calibrated PDs and decline rates follow "
        "them (Section~\\ref{sec:res-age}). Calibration within each band rules out one specific problem, "
        "systematic over- or under-prediction of risk for an age group; it does not establish fairness under "
        "other criteria, such as equal error rates across groups.")
    put("sent:abstract_explain",
        f"Permutation importance shows that the ensembles {'rank risk drivers much like' if tau >= 0.6 else 'only partly share the risk drivers of'} "
        f"the scorecard (Kendall $\\tau={tau:.2f}$).")


def export_abstract():
    best = RES["best_auc_model"]
    if "scorecard" in best:
        put("sent:abstract",
            f"On {RES['n_test']} held-out borrowers the scorecard achieved the highest ROC-AUC, {RES['best_auc']} "
            f"(gradient boosting {RES['auc_hgb']}, raw baseline {RES['auc_lr_raw']}); at a 10:1 cost ratio the best "
            f"policy cut expected cost by {RES['bestsave_k10']} versus the best trivial rule.")
        return
    put("sent:abstract",
        f"On {RES['n_test']} held-out borrowers, {best} achieved the highest ROC-AUC, {RES['best_auc']} "
        f"(scorecard {RES['auc_scorecard']}, raw baseline {RES['auc_lr_raw']}); at a 10:1 cost ratio the best "
        f"policy cut expected cost by {RES['bestsave_k10']} versus the best trivial rule.")


def export_all():
    C.GEN_DIR.mkdir(parents=True, exist_ok=True)
    RES.clear()
    for f in (export_data, export_profiles, export_duplicates, export_cleaning, export_tuning,
              export_verification, export_scorecard,
              export_calibration, export_test, export_costs, export_classweight, export_explain,
              export_age, export_regb, export_failure, export_extra, export_abstract, export_listings):
        f()
    RES.pop("_best10", None)
    m = json.loads((C.RESULTS_DIR / "meta.json").read_text())
    lines = ["% AUTO-GENERATED by src/report_export.py - do not edit by hand",
             r"\newif\ifsynthetic", r"\synthetic" + ("true" if m["source"] == "synthetic" else "false")]
    for k, v in RES.items():
        lines.append(r"\expandafter\def\csname res:" + k + r"\endcsname{" + v + "}")
    (C.GEN_DIR / "results.tex").write_text("\n".join(lines) + "\n")
    print(f"exported {len(RES)} values and tables to {C.GEN_DIR}")


def export_listings():
    """Copy the source of the key algorithms into the appendix (always current)."""
    import inspect
    from . import calibration, evaluation, logreg_gd, woe
    items = {
        "lst_gd": [logreg_gd.GDLogisticRegression._loss_grad, logreg_gd.GDLogisticRegression.fit],
        "lst_woe": [woe.WoEBinner._bin_feature],
        "lst_cost": [evaluation.bayes_threshold, evaluation.expected_cost, evaluation.cost_curve,
                     evaluation.empirical_threshold],
        "lst_delong": [evaluation._delong_components, evaluation.delong_test],
        "lst_cal": [calibration.select_calibrator],
    }
    for name, fns in items.items():
        src = "\n\n".join(_dedent(inspect.getsource(f))
                           for f in fns)
        (C.GEN_DIR / f"{name}.py").write_text(src)


def _dedent(src):
    import textwrap
    return textwrap.dedent(src).rstrip()


def compile_report():
    if shutil.which("latexmk") is None and shutil.which("pdflatex") is None:
        print("No LaTeX found: compile report/main.tex yourself (e.g. Overleaf).")
        return None
    if shutil.which("latexmk"):
        cmds = [["latexmk", "-pdf", "-g", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]]
    else:  # three passes so cross-references and citations resolve
        cmds = [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]] * 3
    for cmd in cmds:
        r = subprocess.run(cmd, cwd=C.REPORT_DIR, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise RuntimeError("LaTeX compilation failed")
    m = json.loads((C.RESULTS_DIR / "meta.json").read_text())
    suffix = "_DRAFT_SYNTHETIC" if m["source"] == "synthetic" else ""
    out = C.ROOT / f"TPG15-EECE5644_2026Fall_Term_Project_Report{suffix}.pdf"
    shutil.copy(C.REPORT_DIR / "main.pdf", out)
    print("wrote", out)
    return out
