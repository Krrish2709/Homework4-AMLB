"""
backtest_chrono.py  --  chronological backtest of the three tests on 2025 data.

For every simulated decision date D:
  * vectors are built with make_vectors.build_vectors() using only filings public on D
    (13F holdings and filings.csv rows with filing_date <= D; company features come from each
    company's own dated SEC filing, see build_external.py);
  * Test 1 / Test 2 score only the 2025 H2 listings that list AFTER D, against ownership at
    their first quarter-end on or after the listing date (>= 3 holders among the filers);
  * Test 3 ranks, for every investor that filed for Dec 2025, the stocks trading at the base
    quarter-end (the latest quarter whose reports were public on D) that it did not hold
    then; outcome = reported in Dec 2025. Stocks with < 3 new holders are dropped, AUC is
    taken within 4 popularity groups and averaged, then averaged over investors;
  * the SAME stock and investor vectors are used for all three tests inside a fold.

Comparisons between two models are paired: the same bootstrap resample of listings (Test 1
and 2) or investors (Test 3) is used for both, 2000 resamples, seed 0.

Run:  python backtest_chrono.py            (writes experiments_log.md, takes ~1 minute)
"""
import numpy as np
import pandas as pd
import make_vectors as mv

Q = [pd.Timestamp(x) for x in ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]]
# (decision date, base quarter for Test 3 = latest quarter whose reports were public then)
FOLDS = {
    "Aug15": (pd.Timestamp("2025-08-15"), Q[1]),
    "Sep30": (pd.Timestamp("2025-09-30"), Q[1]),
    "Nov01": (pd.Timestamp("2025-11-01"), Q[1]),
    "Nov15": (pd.Timestamp("2025-11-15"), Q[2]),
}
OUTCOME_Q = Q[3]
N_BOOT, SEED = 2000, 0

h, f, c, m, ext = mv.load_data()
MANAGERS = list(m.manager_id)
CI = c.set_index("stock_id")


# ----------------------------------------------------------------------------- helpers
def auc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(scores).rank(method="average").values
    return (r[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cosine(S, V):
    """managers x stocks cosine matrix"""
    Sn = S.values / np.linalg.norm(S.values, axis=1, keepdims=True)
    Vn = V.values / np.linalg.norm(V.values, axis=1, keepdims=True)
    return pd.DataFrame(Vn @ Sn.T, index=V.index, columns=S.index)


def score_views(S, V, parts):
    """full model, IPO-buyer signal alone, company-specific (d2..d16) signal alone"""
    full = cosine(S, V)
    ipo = pd.DataFrame(np.outer(parts["p_inv"].loc[V.index].values, S["d1"].values), index=V.index, columns=S.index)
    cols = [col for col in S.columns if col != "d1"]
    Vc = V[cols].copy()
    Vc[np.abs(Vc.values).sum(1) == 0] = 1e-6      # investor with no public holdings at all
    comp = cosine(S[cols], Vc)
    return {"full": full, "ipo_only": ipo, "company_only": comp}


def first_qe(d):
    return [q for q in Q if q >= d][0]


def holders(sid, q):
    return set(h[(h.stock_id == sid) & (h.quarter_end == q)].manager_id)


# ----------------------------------------------------------------------------- fold setup
def fold_units(D, base_q):
    """everything about a fold that does not depend on the model"""
    # Test 1 listings: list after D
    t1 = []
    for sid, r in CI[(CI.status == "ipo_2025H2") & (CI.listing_date > D)].iterrows():
        q = first_qe(r.listing_date)
        filers = list(f[f.quarter_end == q].manager_id.unique())
        held = holders(sid, q) & set(filers)
        if len(held) >= 3:
            t1.append(dict(sid=sid, filers=filers, held=held))
    # Test 3
    base = h[h.quarter_end == base_q]
    out = h[h.quarter_end == OUTCOME_Q]
    trading = [s for s in CI.index if CI.loc[s, "status"] == "established" or CI.loc[s, "listing_date"] <= base_q]
    base_held = base.groupby("stock_id").manager_id.apply(set).to_dict()
    out_held = out.groupby("stock_id").manager_id.apply(set).to_dict()
    new = {s: len(out_held.get(s, set()) - base_held.get(s, set())) for s in trading}
    cands = [s for s in trading if new[s] >= 3]
    pop = pd.Series({s: len(base_held.get(s, set())) for s in cands})
    group = pd.qcut(pop.rank(method="first"), 4, labels=False)
    inv_base = base.groupby("manager_id").stock_id.apply(set).to_dict()
    inv_out = out.groupby("manager_id").stock_id.apply(set).to_dict()
    t3 = []
    for i in f[f.quarter_end == OUTCOME_Q].manager_id.unique():
        groups = []
        for g in range(4):
            ss = [s for s in cands if group[s] == g and s not in inv_base.get(i, set())]
            lab = [s in inv_out.get(i, set()) for s in ss]
            if len(ss) >= 3 and 0 < sum(lab) < len(ss):
                groups.append((ss, lab))
        if groups:
            t3.append(dict(mid=i, groups=groups))
    return dict(t1=t1, t3=t3)


# ----------------------------------------------------------------------------- per-unit scores
def unit_scores(score, U):
    """per-listing Test 1 AUC, Test 2 pair matrix (nan = no comparisons), per-investor Test 3 AUC,
    plus the share of Test 2 comparisons that are exact ties"""
    t1 = np.array([auc(score.loc[u["filers"], u["sid"]].values, [i in u["held"] for i in u["filers"]]) for u in U["t1"]])
    n = len(U["t1"])
    t2 = np.full((n, n), np.nan)
    ties = total = 0
    for a in range(n):
        for b in range(a + 1, n):
            A, B = U["t1"][a], U["t1"][b]
            oa, ob = sorted(A["held"] - B["held"]), sorted(B["held"] - A["held"])
            if not oa or not ob:
                continue
            match = score.loc[oa, A["sid"]].values[:, None] + score.loc[ob, B["sid"]].values[None, :]
            cross = score.loc[oa, B["sid"]].values[:, None] + score.loc[ob, A["sid"]].values[None, :]
            d = match - cross
            tie = np.abs(d) <= 1e-12
            t2[a, b] = t2[b, a] = np.mean(np.where(tie, 0.5, d > 0))
            ties += tie.sum(); total += tie.size
    t3 = np.array([np.mean([auc(score.loc[u["mid"], ss].values, lab) for ss, lab in u["groups"]]) for u in U["t3"]])
    return dict(t1=t1, t2=t2, t3=t3, tie_share=ties / total if total else np.nan)


def summarise(us, w1=None, w3=None):
    """test values, optionally with bootstrap weights (counts per listing / per investor)"""
    n = len(us["t1"])
    w1 = np.ones(n) if w1 is None else w1
    w3 = np.ones(len(us["t3"])) if w3 is None else w3
    T1 = np.sum(w1 * us["t1"]) / w1.sum() if n else np.nan
    W = np.outer(w1, w1); np.fill_diagonal(W, 0)
    ok = ~np.isnan(us["t2"])
    T2 = np.sum((W * np.nan_to_num(us["t2"]))[ok]) / W[ok].sum() if W[ok].sum() > 0 else np.nan
    T3 = np.sum(w3 * us["t3"]) / w3.sum()
    return np.array([T1, T2, T3])


def paired_ci(ua, ub, seed=SEED):
    """mean and 95% bootstrap interval of (b - a) for the three tests"""
    rng = np.random.default_rng(seed)
    n1, n3 = len(ua["t1"]), len(ua["t3"])
    diffs = []
    for _ in range(N_BOOT):
        w1 = np.bincount(rng.integers(0, n1, n1), minlength=n1).astype(float) if n1 else None
        w3 = np.bincount(rng.integers(0, n3, n3), minlength=n3).astype(float)
        diffs.append(summarise(ub, w1, w3) - summarise(ua, w1, w3))
    diffs = np.array(diffs)
    point = summarise(ub) - summarise(ua)
    lo, hi = np.nanpercentile(diffs, 2.5, axis=0), np.nanpercentile(diffs, 97.5, axis=0)
    return point, lo, hi


# ----------------------------------------------------------------------------- experiment
VARIANTS = {
    "V0 first-version settings": mv.FALLBACK_CONFIG,
    "V1 = V0 + empty-report fix": dict(mv.FALLBACK_CONFIG, latest_from_filings=True),
    "V2 = V1 + 4-digit SIC": dict(mv.FALLBACK_CONFIG, latest_from_filings=True, features=("sic2", "office", "ipo", "sic4")),
    "V3 = V1 + form/state/FYE": dict(mv.FALLBACK_CONFIG, latest_from_filings=True, features=("sic2", "office", "ipo", "form", "state", "fye")),
    "V4 = V1 + all header fields": dict(mv.FALLBACK_CONFIG, latest_from_filings=True, features=("sic2", "office", "ipo", "sic4", "form", "state", "fye")),
    "V5 = V4, ridge lambda 3": dict(mv.FALLBACK_CONFIG, latest_from_filings=True, ridge_lam=3.0, features=("sic2", "office", "ipo", "sic4", "form", "state", "fye")),
    "V6 = V1, IPO weight 1.5": dict(mv.FALLBACK_CONFIG, latest_from_filings=True, ipo_gamma=1.5),
    "V7 = V1 without SEC office": dict(mv.FALLBACK_CONFIG, latest_from_filings=True, features=("sic2", "ipo")),
}


def run(variants=VARIANTS, ext_override=None, log_path="experiments_log.md"):
    global ext
    if ext_override is not None:
        ext = ext_override
    lines = ["# Chronological backtest log (generated by backtest_chrono.py)", ""]
    units = {k: fold_units(D, bq) for k, (D, bq) in FOLDS.items()}

    lines += ["## Eligible units per fold", "", "| fold | decision date | Test 3 base | IPOs (Test 1) | IPO pairs with comparisons (Test 2) | investors (Test 3) |", "|---|---|---|---|---|---|"]
    per = {}
    for name, cfg in variants.items():
        per[name] = {}
        for k, (D, bq) in FOLDS.items():
            S, V, parts = mv.build_vectors(h, f, c, m, ext, D, cfg)
            views = score_views(S, V, parts)
            us = {v: unit_scores(sc, units[k]) for v, sc in views.items()}
            tgt = [u["sid"] for u in units[k]["t1"]]
            all_after = list(CI[(CI.status == "ipo_2025H2") & (CI.listing_date > D)].index)
            distinct = S.loc[all_after].round(10).drop_duplicates().shape[0]
            empty = (f[(f.filing_date <= D)].groupby("manager_id").quarter_end.max().reset_index()
                     .merge(h[h.filing_date <= D].groupby(["manager_id", "quarter_end"]).size().rename("n").reset_index(), how="left"))
            per[name][k] = dict(us=us, distinct=distinct, n_after=len(all_after), empty=int(empty.n.isna().sum()))
    first = list(variants)[0]
    for k, (D, bq) in FOLDS.items():
        us = per[first][k]["us"]["full"]
        n_pairs = int((~np.isnan(np.triu(us["t2"], 1)) & (np.triu(np.ones_like(us["t2"]), 1) > 0)).sum())
        lines.append(f"| {k} | {D.date()} | {bq.date()} | {len(us['t1'])} | {n_pairs} | {len(us['t3'])} |")

    lines += ["", "## Results per variant (full model)", "", "| variant | fold | Test 1 | Test 2 | Test 3 | distinct vectors / listings after D | Test 2 tie share |", "|---|---|---|---|---|---|---|"]
    for name in variants:
        for k in FOLDS:
            p = per[name][k]; t = summarise(p["us"]["full"])
            lines.append(f"| {name} | {k} | {t[0]:.3f} | {t[1]:.3f} | {t[2]:.3f} | {p['distinct']}/{p['n_after']} | {p['us']['full']['tie_share']:.1%} |")

    lines += ["", "## Signal decomposition (V0 and V4): IPO-buyer signal alone vs company signal alone vs full", "", "| variant | fold | view | Test 1 | Test 2 | Test 3 |", "|---|---|---|---|---|---|"]
    for name in [n for n in variants if n.startswith(("V0", "V4"))]:
        for k in FOLDS:
            for v in ["ipo_only", "company_only", "full"]:
                t = summarise(per[name][k]["us"][v])
                lines.append(f"| {name} | {k} | {v} | {t[0]:.3f} | {t[1]:.3f} | {t[2]:.3f} |")

    lines += ["", f"## Paired differences vs {first} (point, 95% bootstrap interval)", "", "| variant | fold | ΔTest 1 | ΔTest 2 | ΔTest 3 |", "|---|---|---|---|---|"]
    for name in list(variants)[1:]:
        for k in FOLDS:
            pt, lo, hi = paired_ci(per[first][k]["us"]["full"], per[name][k]["us"]["full"])
            cells = [f"{pt[j]:+.3f} [{lo[j]:+.3f}, {hi[j]:+.3f}]" for j in range(3)]
            lines.append(f"| {name} | {k} | " + " | ".join(cells) + " |")

    lines += ["", "## Choosing the SVD rank: Test 3 of the SVD part alone (no IPO axis), V1 settings", "",
              "| fold | rank 8 | rank 12 | rank 15 | rank 16 | rank 30 |", "|---|---|---|---|---|---|"]
    for k, (D, bq) in FOLDS.items():
        cells = []
        for r in (8, 12, 15, 16, 30):
            cfg = dict(variants[list(variants)[1]], k_collab=r, ipo_gamma=0.0)
            S, V, parts = mv.build_vectors(h, f, c, m, ext, D, cfg)
            cells.append(f"{summarise(unit_scores(cosine(S, V), units[k]))[2]:.3f}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")

    # re-buy rate behind the 0.5 weight for dropped positions (Q1/Q2 2025 -> dropped by Sep -> Dec)
    pairs = lambda q: set(map(tuple, h[h.quarter_end == q][["manager_id", "stock_id"]].values))
    early, sep, dec = pairs(Q[0]) | pairs(Q[1]), pairs(Q[2]), pairs(Q[3])
    filed = set(f[f.quarter_end == Q[2]].manager_id) & set(f[f.quarter_end == Q[3]].manager_id)
    held_sep = set(h[h.quarter_end == Q[2]].stock_id)
    dropped = [p for p in early if p not in sep and p[0] in filed and p[1] in held_sep]
    never = [(i, s) for i in filed for s in held_sep if (i, s) not in early and (i, s) not in sep]
    lines += ["", "## Re-buy rate", "",
              f"- dropped by September, held again in December: {np.mean([p in dec for p in dropped]):.1%} of {len(dropped)} pairs",
              f"- never held in 2025 before December: {np.mean([p in dec for p in never]):.1%}"]

    lines += ["", "## Investors whose latest public report had zero positions in the 197 stocks", ""]
    lines += [f"- {k}: {per[first][k]['empty']}" for k in FOLDS]
    open(log_path, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return per


if __name__ == "__main__":
    run()
