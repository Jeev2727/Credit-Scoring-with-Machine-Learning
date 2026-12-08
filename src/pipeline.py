"""Pipeline stages: data, tune, verify, calibrate, evaluate, explain, ablate, report.

Each stage reads and writes ``results/``, so stages can be rerun on their own.
"""
from __future__ import annotations

import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from . import config as C
from . import data as D
from . import evaluation as E
from . import explain as X_
from . import models as M
from . import plots as P
from .calibration import Calibrator, select_calibrator
from .logreg_gd import GDLogisticRegression


def _dirs():
    for d in (C.RESULTS_DIR, C.MODELS_DIR, C.TABLES_DIR, C.FIG_DIR, C.GEN_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def save_table(df: pd.DataFrame, name: str):
    df.to_csv(C.TABLES_DIR / f"{name}.csv", index=False)


def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(C.TABLES_DIR / f"{name}.csv")


def meta() -> dict:
    p = C.RESULTS_DIR / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _update_meta(**kw):
    m = meta()
    m.update(kw)
    (C.RESULTS_DIR / "meta.json").write_text(json.dumps(m, indent=2, default=str))


def budget() -> dict:
    return C.BUDGETS[meta().get("budget", "full")]


def load_data():
    """Return (X, y, splits) for the cleaned data."""
    d = joblib.load(C.RESULTS_DIR / "data.joblib")
    df = d["df"]
    return df[C.FEATURES], df[C.TARGET].to_numpy(), d["splits"]


def load_models(names=C.MODEL_ORDER):
    return {m: joblib.load(C.MODELS_DIR / f"{m}.joblib") for m in names
            if (C.MODELS_DIR / f"{m}.joblib").exists()}


def stage_data(source="real", budget_name="full"):
    import shutil
    old = meta().get("source")
    if old is not None and old != source:
        _log(f"data source changed ({old} -> {source}): clearing cached results")
        for p in C.RESULTS_DIR.iterdir():
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    _dirs()
    _update_meta(source=source, budget=budget_name, started=datetime.now())
    _log(f"loading {source} data")
    _update_meta(versions=_versions(), seed=C.SEED)
    raw = D.load_raw(source)
    aud = D.audit(raw)                    # whole file, documentation only
    df, clog = D.clean(raw)               # label-free: removes age < 18
    y = df[C.TARGET].to_numpy()
    splits = D.make_splits(y)
    joblib.dump({"df": df, "splits": splits}, C.RESULTS_DIR / "data.joblib")
    aud["cleaning"] = clog
    # correlation of the raw late counts (inflated by the sentinels) for the text
    aud["raw_pearson_late_30_90"] = float(raw["late_30_59"].corr(raw["late_90"]))
    nonsent = ~raw[C.LATE_COLS].isin(C.SENTINEL_CODES).any(axis=1)
    aud["clean_pearson_late_30_90"] = float(raw.loc[nonsent, "late_30_59"].corr(raw.loc[nonsent, "late_90"]))
    # Everything that uses the labels and informs a modelling decision sees the training split only.
    train = df.iloc[splits.train]
    aud["train"] = D.label_audit(train)
    aud["duplicates_split"] = D.duplicate_overlap(df, splits)
    (C.RESULTS_DIR / "audit.json").write_text(json.dumps(aud, indent=2))
    save_table(D.describe_features(raw), "feature_summary")
    save_table(D.split_summary(y, splits), "split_summary")
    save_table(D.risk_profile_check(train), "risk_profile_check")
    _log("EDA figures (training split)")
    P.eda_quality(train, aud)
    P.eda_distributions(train)
    P.eda_risk_profiles(train)
    corr = P.eda_correlation(train)
    corr.to_csv(C.TABLES_DIR / "spearman_corr.csv")
    return aud


def _versions() -> dict:
    import platform
    import matplotlib
    import scipy
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__, "joblib": joblib.__version__}


def stage_tune(names=C.MODEL_ORDER):
    X, y, s = load_data()
    Xtr, ytr = X.iloc[s.train], y[s.train]
    b = budget()
    params_path = C.RESULTS_DIR / "best_params.json"
    best_params = json.loads(params_path.read_text()) if params_path.exists() else {}
    timings = json.loads((C.RESULTS_DIR / "timings.json").read_text()) if (C.RESULTS_DIR / "timings.json").exists() else {}
    for name in names:
        _log(f"tuning {name}")
        t0 = time.time()
        search, best = M.tune(name, Xtr, ytr, b)
        timings[name] = time.time() - t0
        joblib.dump(best, C.MODELS_DIR / f"{name}.joblib")
        save_table(M.cv_table(search), f"cv_{name}")
        bp = {k: (None if v is None else v.item() if hasattr(v, "item") else v)
              for k, v in search.best_params_.items()}
        if name == "hgb":
            bp["n_iter_early_stopping"] = int(best.named_steps["model"].n_iter_)
        best_params[name] = bp
        _log(f"  {name}: best {bp}  ({timings[name]:.0f}s)")
    params_path.write_text(json.dumps(best_params, indent=2))
    (C.RESULTS_DIR / "timings.json").write_text(json.dumps(timings, indent=2))
    save_table(M.search_space_table(), "search_spaces")


def _sk_equivalent(ours: GDLogisticRegression, Z, y):
    sk = LogisticRegression(C=ours.to_sklearn_C(), tol=1e-12, max_iter=100000)
    return sk.fit(Z, y)


def stage_verify():
    """Check the from-scratch logistic regression against scikit-learn."""
    X, y, s = load_data()
    Xtr, ytr = X.iloc[s.train], y[s.train]
    mods = load_models(["lr_raw", "scorecard"])
    rows, hist = [], {}
    for name, pipe in mods.items():
        Z = pipe[:-1].transform(Xtr)
        lam = pipe.named_steps["lr"].lam
        t0 = time.time()
        acc = GDLogisticRegression(lam=lam, record_history=True, tol=1e-9, max_iter=50000).fit(Z, ytr)
        t_acc = time.time() - t0
        plain = GDLogisticRegression(lam=lam, accelerated=False, record_history=True, tol=1e-9,
                                     max_iter=min(20000, 10 * acc.n_iter_ + 2000)).fit(Z, ytr)
        sk = _sk_equivalent(acc, Z, ytr)
        p_ours, p_sk = acc.predict_proba(Z)[:, 1], sk.predict_proba(Z)[:, 1]
        # our objective evaluated at the sklearn solution
        A = acc._design(Z)
        sw = np.ones_like(ytr, dtype=float)
        reg = np.r_[np.ones(A.shape[1] - 1), 0.0]
        J_sk, _ = acc._loss_grad(np.r_[sk.coef_[0], sk.intercept_[0]], A, ytr.astype(float), sw, len(ytr), reg)
        rows.append(dict(model=name, n_features=Z.shape[1], lam=lam, sklearn_C=acc.to_sklearn_C(),
                         iters_accelerated=acc.n_iter_, iters_plain=plain.n_iter_,
                         plain_converged=bool(plain.converged_), seconds_accelerated=t_acc,
                         J_ours=acc.final_loss_, J_sklearn=J_sk,
                         max_abs_coef_diff=float(np.max(np.abs(acc.coef_[0] - sk.coef_[0]))),
                         intercept_diff=float(abs(acc.intercept_[0] - sk.intercept_[0])),
                         max_abs_prob_diff=float(np.max(np.abs(p_ours - p_sk))),
                         auc_ours=roc_auc_score(ytr, p_ours), auc_sklearn=roc_auc_score(ytr, p_sk)))
        hist[name] = (plain.loss_history_, acc.loss_history_, min(acc.final_loss_, J_sk),
                      acc.coef_[0], sk.coef_[0], list(Z.columns))
        _log(f"  verify {name}: max|dcoef|={rows[-1]['max_abs_coef_diff']:.2e} "
             f"iters acc={acc.n_iter_} plain={plain.n_iter_}")
    save_table(pd.DataFrame(rows), "lr_verification")
    if "lr_raw" in hist:
        h = hist["lr_raw"]
        P.lr_verification(h[0], h[1], h[2], h[3], h[4], h[5])
    joblib.dump(hist, C.RESULTS_DIR / "verify_history.joblib")


def stage_calibrate():
    X, y, s = load_data()
    mods = load_models()
    splits = {"val_cal": s.val_cal, "val_thr": s.val_thr, "test": s.test}
    out = {"y": {k: y[ix] for k, ix in splits.items()}, "raw": {}, "cal": {},
           "calibrators": {}, "thr": {}, "curves_v2": {}}
    cal_rows = []
    for name, model in mods.items():
        raw = {k: model.predict_proba(X.iloc[ix])[:, 1] for k, ix in splits.items()}
        calib, tab = select_calibrator(raw["val_cal"], out["y"]["val_cal"])
        cal = {k: calib.transform(p) for k, p in raw.items()}
        out["raw"][name], out["cal"][name], out["calibrators"][name] = raw, cal, calib
        tab.insert(0, "model", name)
        tab["detail"] = np.where(tab["chosen"], calib.describe(), "")
        cal_rows.append(tab)
        out["thr"][name] = {}
        out["curves_v2"][name] = {}
        for k in C.COST_CURVE_K:
            out["thr"][name][k] = {"bayes": E.bayes_threshold(k),
                                   "empirical": E.empirical_threshold(out["y"]["val_thr"], cal["val_thr"], k)}
        for k in C.COST_RATIOS:
            out["curves_v2"][name][k] = E.cost_curve(out["y"]["val_thr"], cal["val_thr"], k)
        _log(f"  calibrate {name}: {calib.describe()}")
    save_table(pd.concat(cal_rows), "calibration_selection")
    thr_rows = [dict(model=m, k=k, bayes=v["bayes"], empirical=v["empirical"])
                for m, d in out["thr"].items() for k, v in d.items() if k in C.COST_RATIOS]
    save_table(pd.DataFrame(thr_rows), "thresholds")
    joblib.dump(out, C.RESULTS_DIR / "predictions.joblib")


def stage_evaluate():
    b = budget()
    P_ = joblib.load(C.RESULTS_DIR / "predictions.joblib")
    X, y_all, s = load_data()
    y = P_["y"]["test"]
    names = [m for m in C.MODEL_ORDER if m in P_["cal"]]
    raw = {m: P_["raw"][m]["test"] for m in names}
    cal = {m: P_["cal"][m]["test"] for m in names}

    # point metrics, raw vs calibrated
    rows = []
    for m in names:
        for kind, p in (("raw", raw[m]), ("calibrated", cal[m])):
            rows.append(dict(model=m, probs=kind, **E.metrics(y, p)))
    met = pd.DataFrame(rows)
    save_table(met, "test_metrics")

    # cost under each policy
    cost_rows, policies = [], {m: {} for m in names}
    triv = {k: E.trivial_costs(y, k) for k in C.COST_CURVE_K}
    for m in names:
        for k in C.COST_CURVE_K:
            for rule in ("bayes", "empirical"):
                t = P_["thr"][m][k][rule]
                c = E.expected_cost(y, cal[m], t, k)
                best_triv = min(triv[k].values())
                cost_rows.append(dict(model=m, k=k, rule=rule, threshold=t, cost=c,
                                      normalized_cost=c / best_triv, **E.confusion_at(y, cal[m], t)))
                if k in C.COST_RATIOS:
                    policies[m][f"k{k}_{rule}"] = (t, k)
    costs = pd.DataFrame(cost_rows)
    save_table(costs, "test_costs")
    save_table(pd.DataFrame([dict(k=k, **v) for k, v in triv.items()]), "trivial_costs")

    # bootstrap CIs and paired differences vs the scorecard
    _log(f"bootstrap ({b['n_boot']} replicates)")
    boot = E.bootstrap(y, cal, policies, n_boot=b["n_boot"], seed=C.SEED, rank_preds=raw)
    # ranking metrics from the model's own scores, probability metrics after calibration
    point = met[met.probs == "raw"].set_index("model")[["roc_auc", "pr_auc"]].copy()
    point["brier"] = met[met.probs == "calibrated"].set_index("model")["brier"]
    for m in names:
        for lab, (t, k) in policies[m].items():
            point.loc[m, f"cost_{lab}"] = E.expected_cost(y, cal[m], t, k)
    save_table(E.summarize_bootstrap(boot, point), "bootstrap_ci")
    diffs = [E.paired_differences(boot, point, ref="scorecard")]
    if {"hgb", "rf"} <= set(names):
        d = E.paired_differences(boot[boot.model.isin(["hgb", "rf"])], point, ref="rf")
        diffs.append(d)
    save_table(pd.concat(diffs), "bootstrap_diffs")

    # DeLong
    dl = []
    pairs = [(m, "scorecard") for m in names if m != "scorecard"] + [("hgb", "rf")]
    for a, bb in pairs:
        if a in cal and bb in cal:
            r = E.delong_test(y, raw[a], raw[bb])
            dl.append(dict(model=a, reference=bb, **r))
    for m in names:
        a, lo, hi = E.delong_ci(y, raw[m])
        dl.append(dict(model=m, reference="(CI)", auc1=a, auc2=np.nan, diff=np.nan, se=np.nan,
                       z=np.nan, p_value=np.nan, ci_lo=lo, ci_hi=hi))
    save_table(pd.DataFrame(dl), "delong")

    _log("duplicate sensitivity")
    save_table(duplicate_sensitivity(X, y_all, s, P_), "duplicate_sensitivity")

    # failure analysis at k = 10 for the best-cost model
    c10 = costs[(costs.k == 10) & (costs.rule == "empirical")].set_index("model")["cost"]
    best = c10.idxmin()
    Xt = X.iloc[s.test].reset_index(drop=True)
    t = P_["thr"][best][10]["empirical"]
    dec = cal[best] >= t
    groups = {"Caught defaulters (TP)": dec & (y == 1), "Missed defaulters (FN)": ~dec & (y == 1),
              "Wrongly declined (FP)": dec & (y == 0), "Correctly approved (TN)": ~dec & (y == 0)}
    fr = []
    anylate = (Xt[C.LATE_COLS].fillna(0) > 0).any(axis=1).to_numpy()
    for g, msk in groups.items():
        sub = Xt[msk]
        fr.append(dict(group=g, n=int(msk.sum()), mean_pd=float(cal[best][msk].mean()) if msk.any() else np.nan,
                       any_late=float(anylate[msk].mean()) if msk.any() else np.nan,
                       median_util=float(sub["util"].median()), median_age=float(sub["age"].median()),
                       income_missing=float(sub["income"].isna().mean())))
    fa = pd.DataFrame(fr)
    fa.insert(0, "model", best)
    save_table(fa, "failure_analysis")

    # figures
    P.roc_pr(y, raw)
    P.reliability(y, raw, cal)
    k_show = 10
    curves = {m: P_["curves_v2"][m][k_show] for m in names}
    chosen = {m: P_["thr"][m][k_show]["empirical"] for m in names}
    ck = costs[costs.rule == "empirical"][["model", "k", "normalized_cost"]]
    P.cost_curves(curves, k_show, E.bayes_threshold(k_show), chosen, ck)
    if "scorecard" in names:
        sc = load_models(["scorecard"])["scorecard"]
        scores = M.credit_score(sc, Xt)
        calib = P_["calibrators"]["scorecard"]
        # score cut-off equivalent to the empirical threshold (monotone mapping)
        grid = np.linspace(scores.min(), scores.max(), 2000)
        from scipy.special import expit
        F, O = M.score_scaling()
        pd_grid = calib.transform(expit((O - grid) / F))
        cuts = {}
        for k in C.COST_RATIOS:
            tk = P_["thr"]["scorecard"][k]["empirical"]
            above = grid[pd_grid < tk]
            cuts[k] = float(above.min()) if len(above) else float(grid.max())
        P.score_distribution(scores, y, cuts)
        save_table(pd.DataFrame([dict(k=k, score_cutoff=v) for k, v in cuts.items()]), "score_cutoffs")
        # Table A1 shows whole points: how far is the sum of rounded points from the exact score?
        diff = M.feature_points(sc, Xt).round().sum(axis=1).to_numpy() - scores
        save_table(pd.DataFrame([dict(max_abs_diff=float(np.abs(diff).max()),
                                      mean_abs_diff=float(np.abs(diff).mean()),
                                      share_within_1=float((np.abs(diff) <= 1).mean()))]), "score_rounding")


def duplicate_sensitivity(X, y, s, P_) -> pd.DataFrame:
    """Do exact duplicates shared between the splits inflate the test results?

    (a) the fitted models on the test split without the rows that have an exact copy in
        train/V1/V2 (calibrators and V2 thresholds unchanged);
    (b) each tuned pipeline refit on a training split with exact duplicates removed and
        with every row that has a copy in the test split removed, scored on (a)'s test rows.
    """
    from sklearn.base import clone
    df = X.assign(**{C.TARGET: y})
    overlap = D.test_overlap_mask(df, s)
    keep = ~overlap
    cols = [C.TARGET] + C.FEATURES
    key = pd.util.hash_pandas_object(df[cols], index=False).to_numpy()
    tr = df.iloc[s.train]
    tr_ok = ~tr.duplicated(cols).to_numpy() & ~np.isin(key[s.train], key[s.test])
    Xtr_d, ytr_d = tr.loc[tr_ok, C.FEATURES], tr.loc[tr_ok, C.TARGET].to_numpy()
    yt, Xt = P_["y"]["test"], X.iloc[s.test]
    rows = []
    for m, model in load_models().items():
        raw, cal = P_["raw"][m]["test"], P_["cal"][m]["test"]
        t10 = P_["thr"][m][10]["empirical"]
        refit = clone(model).fit(Xtr_d, ytr_d).predict_proba(Xt.iloc[keep])[:, 1]
        rows.append(dict(model=m, n_test=len(yt), n_test_dedup=int(keep.sum()),
                         n_train_dedup=int(tr_ok.sum()),
                         auc_full=roc_auc_score(yt, raw), auc_dedup=roc_auc_score(yt[keep], raw[keep]),
                         ap_full=average_precision_score(yt, raw),
                         ap_dedup=average_precision_score(yt[keep], raw[keep]),
                         brier_full=brier_score_loss(yt, cal), brier_dedup=brier_score_loss(yt[keep], cal[keep]),
                         cost10_full=E.expected_cost(yt, cal, t10, 10),
                         cost10_dedup=E.expected_cost(yt[keep], cal[keep], t10, 10),
                         auc_refit=roc_auc_score(yt[keep], refit),
                         ap_refit=average_precision_score(yt[keep], refit)))
        _log(f"  {m}: AUC full {rows[-1]['auc_full']:.4f}  dedup {rows[-1]['auc_dedup']:.4f}  "
             f"refit {rows[-1]['auc_refit']:.4f}")
    return pd.DataFrame(rows)


def stage_explain():
    b = budget()
    X, y, s = load_data()
    mods = load_models()
    Xt, yt = X.iloc[s.test].reset_index(drop=True), y[s.test]
    _log("permutation importance")
    pi = X_.permutation_importances(mods, Xt, yt, n_repeats=b["perm_repeats"], rows=b["perm_rows"])
    save_table(pi, "permutation_importance")
    P.permutation_bars(pi)

    sc = mods["scorecard"]
    binner = sc.named_steps["woe"]
    save_table(binner.iv_table(), "iv")
    pts = M.points_table(sc)
    save_table(pts, "scorecard_points")
    rng_ = X_.scorecard_ranges(sc)
    save_table(rng_, "scorecard_ranges")
    agree, wide = X_.importance_agreement(pi, rng_)
    save_table(agree, "importance_agreement")
    wide.reset_index().to_csv(C.TABLES_DIR / "importance_wide.csv", index=False)
    P.woe_profiles(binner, [f for f in ["util", "age", "late_30_59", "open_lines"] if f in binner.selected_][:4])

    _log("partial dependence")
    top = pi.groupby("feature")["importance"].mean().sort_values(ascending=False).index[:6].tolist()
    rng = np.random.default_rng(C.SEED)
    Xs = Xt.iloc[rng.choice(len(Xt), min(b["pdp_rows"], len(Xt)), replace=False)]
    Xref = X.iloc[s.train]
    curves = {}
    for f in top:
        g = X_.pd_grid(Xref, f)
        curves[f] = {m: (g, X_.partial_dependence_logodds(mod, Xs, f, g)) for m, mod in mods.items()}
    P.pdp_panel(curves, top)
    joblib.dump(curves, C.RESULTS_DIR / "pdp_curves.joblib")

    # Regulation B check: points awarded at every age (scorecard)
    if "age" in binner.selected_:
        ages = pd.DataFrame({c: np.full(86, np.nan) for c in C.FEATURES})
        ages["age"] = np.arange(18, 104)
        w = binner.transform(sc.named_steps["sentinel"].transform(ages))["age"].to_numpy()
        beta = dict(zip(binner.selected_, sc.named_steps["lr"].coef_[0]))["age"]
        F, _ = M.score_scaling()
        save_table(pd.DataFrame({"age": ages["age"], "points_rel": -F * beta * w}), "age_points")

    # reason codes for the three riskiest test applicants
    scores = M.credit_score(sc, Xt)
    worst = Xt.iloc[np.argsort(scores)[:3]]
    save_table(M.reason_codes(sc, worst), "reason_codes")

    # age / fairness on calibrated test predictions at k = 10 (V2-chosen thresholds)
    P_ = joblib.load(C.RESULTS_DIR / "predictions.joblib")
    show = [m for m in ("scorecard", "hgb") if m in P_["cal"]]
    tab = X_.age_band_table(yt, Xt["age"].to_numpy(), {m: P_["cal"][m]["test"] for m in show},
                            {m: P_["thr"][m][10]["empirical"] for m in show})
    save_table(tab, "age_bands")
    P.age_fairness(tab, show)
    cvt = {m: load_table(f"cv_{m}") for m in ("rf", "hgb") if (C.TABLES_DIR / f"cv_{m}.csv").exists()}
    P.tuning_traces(cvt)


def _cv_scores(pipe, X, y, cv):
    r = cross_validate(pipe, X, y, cv=cv, scoring=M.SCORING, n_jobs=1)
    return dict(auc=r["test_auc"].mean(), auc_sd=r["test_auc"].std(), ap=r["test_ap"].mean(),
                ap_sd=r["test_ap"].std(), brier=-r["test_brier"].mean(), nll=-r["test_nll"].mean())


def stage_ablate():
    """Ablations by stratified CV on the training split only (test is not touched)."""
    b = budget()
    X, y, s = load_data()
    Xtr, ytr = M.subsample(X.iloc[s.train], y[s.train], b["ablation_rows"])
    cv = StratifiedKFold(b["ablation_folds"], shuffle=True, random_state=C.SEED + 7)
    bp = json.loads((C.RESULTS_DIR / "best_params.json").read_text())
    clean_p = lambda m: {k: v for k, v in bp[m].items() if "__" in k}
    lam = bp["lr_raw"]["lr__lam"]

    _log("ablation A: cleaning choices")
    rows = []
    for sentinel in (False, True):
        for flags in (False, True):
            for m in ("lr_clean", "hgb"):
                params = {"lr__lam": lam} if m == "lr_clean" else clean_p("hgb")
                pipe = M.build(m, sentinel=sentinel, impute_flags=flags, **params)
                rows.append(dict(model=m, sentinel_to_nan=sentinel, missing_flags=flags,
                                 **_cv_scores(pipe, Xtr, ytr, cv)))
    save_table(pd.DataFrame(rows), "ablation_cleaning")

    _log("ablation B: class weighting")
    rows = []
    for m in C.MODEL_ORDER:
        for cw in (None, "balanced"):
            pipe = M.build(m, class_weight=cw, rf_trees=b["rf_trees"], **clean_p(m))
            p = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
            q = cross_val_predict_calibrated(p, ytr)
            rows.append(dict(model=m, class_weight=cw or "none", auc=roc_auc_score(ytr, p),
                             ap=average_precision_score(ytr, p), brier=brier_score_loss(ytr, p),
                             mean_pd=p.mean(), cost_k10_bayes_uncal=E.expected_cost(ytr, p, E.bayes_threshold(10), 10),
                             brier_recal=brier_score_loss(ytr, q),
                             cost_k10_bayes_recal=E.expected_cost(ytr, q, E.bayes_threshold(10), 10)))
    tab = pd.DataFrame(rows)
    tab["prevalence"] = ytr.mean()
    save_table(tab, "ablation_class_weight")

    _log("ablation C: age")
    rows = []
    for m in ("scorecard", "hgb"):
        for drop in ((), ("age",)):
            pipe = M.build(m, drop=drop, **clean_p(m))
            rows.append(dict(model=m, age_used=not drop, **_cv_scores(pipe, Xtr, ytr, cv)))
    save_table(pd.DataFrame(rows), "ablation_age")


def cross_val_predict_calibrated(p, y, seed=C.SEED):
    """Out-of-fold Platt recalibration of out-of-fold probabilities."""
    q = np.empty_like(p)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(p, y):
        q[te] = Calibrator("sigmoid").fit(p[tr], y[tr]).transform(p[te])
    return q


def stage_report(compile_pdf=True):
    from .report_export import export_all, compile_report
    export_all()
    if compile_pdf:
        return compile_report()


STAGES = {"data": stage_data, "tune": stage_tune, "verify": stage_verify, "calibrate": stage_calibrate,
          "evaluate": stage_evaluate, "explain": stage_explain, "ablate": stage_ablate, "report": stage_report}
