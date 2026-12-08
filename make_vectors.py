"""
make_vectors.py  --  HW4 "Who Should Be in the Room"
Krrish Singhania, U20240056

Builds stocks.csv and managers.csv (16 numbers per stock / per investor) from the four
files in data/ plus external.parquet (SIC code and SEC review office as recorded on each
company's dated SEC filing; see design.md and build_external.py).

The same function, build_vectors(), is used by backtest_chrono.py with an earlier cutoff,
so the backtests test exactly the code that makes the submitted tables.

How the 16 numbers are laid out
    d1       : the "IPO axis". For a stock it is 3 if the stock is a recent listing and 0
               if it is an established name. For an investor it is sqrt(number of recent
               listings it reported in the last two public quarter-ends), rescaled so the
               biggest IPO buyer gets 3.
    d2..d16  : 15-dim truncated SVD of the investor x stock holdings matrix. Investors get
               U*S, stocks get V (both normalised to unit length). Stocks with no holdings
               history get their 15 numbers from a ridge regression of the known stocks'
               SVD vectors on company features that were public before the cutoff / IPO.

Everything is deterministic (numpy SVD + closed form ridge, no random numbers).
Run:   python make_vectors.py
"""
import numpy as np
import pandas as pd

CUTOFF = pd.Timestamp("2026-03-02")   # only holdings public by this date may be used
K = 16

# the submitted configuration (see design.md); backtest_chrono.py compares variants of it
CONFIG = dict(
    k_collab=15,             # SVD dims, the 16th is the IPO axis
    ipo_gamma=3.0,           # weight of the IPO axis
    ridge_lam=1.0,           # ridge penalty for the cold-start regression
    hist_tau=0.5,            # weight for positions held in an earlier report but not the latest
    recent_days=400,         # a listing counts as "recent" if it listed < 400 days before the cutoff
    latest_from_filings=True,  # latest report = latest *filed* report, even if it has 0 positions
    features=("sic2", "office", "ipo"),   # finer header fields were tested and rejected (experiments_log.md)
)

# the first submission (kept in fallback_v1/); identical tables at the real cutoff
FALLBACK_CONFIG = dict(CONFIG, latest_from_filings=False)


# ----------------------------------------------------------------------------- loading
def load_data():
    h = pd.read_csv("data/holdings.csv", parse_dates=["quarter_end", "filing_date"])
    f = pd.read_csv("data/filings.csv", parse_dates=["quarter_end", "filing_date"])
    c = pd.read_csv("data/companies.csv", parse_dates=["listing_date"])
    m = pd.read_csv("data/manager_info.csv")
    ext = pd.read_parquet("external.parquet")
    return h, f, c, m, ext


def holding_matrix(h_pub, f_pub, managers, stocks, tau, latest_from_filings):
    """investors x stocks matrix. 1 if the stock is in the investor's latest public report,
    tau if it was only in an earlier public report, else 0.
    latest_from_filings=True takes the latest report from filings.csv, so an investor whose
    latest report has none of the 197 stocks gets no 1s (instead of falling back to an
    older report, which is what the first version did)."""
    if latest_from_filings:
        last_q = f_pub.groupby("manager_id").quarter_end.max()
    else:
        last_q = h_pub.groupby("manager_id").quarter_end.max()
    latest = h_pub[h_pub.quarter_end.values == last_q.reindex(h_pub.manager_id).values]
    M = pd.DataFrame(0.0, index=managers, columns=stocks)
    for mid, sid in zip(h_pub.manager_id, h_pub.stock_id):      # anything held before -> tau
        M.at[mid, sid] = tau
    for mid, sid in zip(latest.manager_id, latest.stock_id):    # in the latest report -> 1
        M.at[mid, sid] = 1.0
    return M


# ----------------------------------------------------------------------------- pieces
def truncated_svd(M, k):
    """investors = U*S, stocks = V"""
    U, s, Vt = np.linalg.svd(M.values, full_matrices=False)
    U, s, Vt = U[:, :k], s[:k], Vt[:k]
    # SVD signs are arbitrary -> make the largest-magnitude entry of every stock component positive
    for j in range(k):
        i = np.argmax(np.abs(Vt[j]))
        if Vt[j, i] < 0:
            Vt[j] *= -1
            U[:, j] *= -1
    return pd.DataFrame(U * s, index=M.index), pd.DataFrame(Vt.T, index=M.columns)


def stock_features(ext, c, features):
    """one-hot company features, all taken from the company's own dated EDGAR filing header"""
    e = ext.merge(c[["stock_id", "status"]], on="stock_id")
    # every field is as recorded in the SEC header of the company's dated evidence filing
    # (pre-IPO S-1/F-1, or last 10-K / 20-F / 40-F before 2 March 2026); see build_external.py
    sic = e.sic.astype(int).astype(str).str.zfill(4)
    parts = []
    if "sic2" in features:
        parts.append(pd.get_dummies(sic.str[:2].values, prefix="sic2"))
    if "sic4" in features:
        parts.append(pd.get_dummies(sic.values, prefix="sic4"))
    if "office" in features:
        parts.append(pd.get_dummies(e.sec_office.values, prefix="off"))
    extra = pd.DataFrame(index=range(len(e)))
    if "ipo" in features:
        extra["ipo"] = (e.status != "established").astype(float).values
    if "form" in features:    # foreign private issuer (F-1) vs US issuer (S-1)
        extra["f1"] = (e.ev_form == "F-1").astype(float).values
    if "state" in features:   # incorporated in Delaware or not
        extra["not_de"] = (e.state_inc != "DE").astype(float).values
    if "fye" in features:     # fiscal year does not end in December
        extra["fye_not_dec"] = (~e.fye.astype(str).str.startswith("12")).astype(float).values
    parts.append(extra)
    X = pd.concat(parts, axis=1).astype(float)
    X.index = e.stock_id.values
    return X


def ridge(X, Y, lam):
    """closed-form ridge with an unpenalised intercept. returns a predict function"""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    R = lam * np.eye(Xb.shape[1])
    R[-1, -1] = 0.0
    W = np.linalg.solve(Xb.T @ Xb + R, Xb.T @ Y)
    return lambda Xn: np.hstack([Xn, np.ones((len(Xn), 1))]) @ W


def unit_rows(A):
    n = np.linalg.norm(A, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return A / n


# ----------------------------------------------------------------------------- builder
def build_vectors(h, f, c, m, ext, cutoff, cfg=CONFIG, verbose=False):
    """vectors for every stock in c and every investor in m, using only filings public by `cutoff`.
    returns (stocks, managers) DataFrames with columns d1..d16, plus a dict of the parts."""
    cutoff = pd.Timestamp(cutoff)
    managers, all_stocks = list(m.manager_id), list(c.stock_id)

    # 1. cutoff: keep only reports that were public on the decision date
    h_pub = h[h.filing_date <= cutoff]
    f_pub = f[f.filing_date <= cutoff]
    known = sorted(h_pub.stock_id.unique())

    # 2. collaborative part
    M = holding_matrix(h_pub, f_pub, managers, known, cfg["hist_tau"], cfg["latest_from_filings"])
    inv, stk = truncated_svd(M, cfg["k_collab"])

    # 3. cold start from company features
    X = stock_features(ext, c, cfg["features"])
    predict = ridge(X.loc[stk.index].values, stk.values, cfg["ridge_lam"])
    unknown = [s for s in all_stocks if s not in stk.index]
    stk_new = pd.DataFrame(predict(X.loc[unknown].values), index=unknown)
    R_stock = unit_rows(pd.concat([stk, stk_new]).loc[all_stocks].values)
    R_inv = unit_rows(inv.loc[managers].values)

    # 4. IPO axis
    cinfo = c.set_index("stock_id")
    recent = (cinfo.status != "established") & (cinfo.listing_date >= cutoff - pd.Timedelta(days=cfg["recent_days"]))
    w_stock = recent.loc[all_stocks].astype(float).values * cfg["ipo_gamma"]
    last2 = sorted(h_pub.quarter_end.unique())[-2:]
    recent_ids = [s for s in known if recent.get(s, False)]
    hh = h_pub[h_pub.quarter_end.isin(last2) & h_pub.stock_id.isin(recent_ids)]
    n_ipo = hh.groupby("manager_id").stock_id.nunique().reindex(managers).fillna(0.0)
    p_inv = np.sqrt(n_ipo.values)
    p_inv = p_inv / p_inv.max() * cfg["ipo_gamma"] if p_inv.max() > 0 else p_inv

    # 5. glue together; an investor with nothing public at all gets a tiny constant vector
    S = np.hstack([w_stock[:, None], R_stock])
    V = np.hstack([p_inv[:, None], R_inv])
    V[np.abs(V).sum(1) == 0] = 1e-6
    cols = [f"d{j}" for j in range(1, S.shape[1] + 1)]   # 16 for the submitted config
    stocks = pd.DataFrame(S, index=all_stocks, columns=cols)
    mgrs = pd.DataFrame(V, index=managers, columns=cols)
    if verbose:
        print(f"{len(h_pub)} holding rows public by {cutoff.date()}, {len(known)} stocks with history")
        print(f"{len(unknown)} stocks got cold-start vectors from features")
        print(f"{(n_ipo > 0).sum()} of {len(managers)} investors held at least one recent listing")
    parts = dict(p_inv=pd.Series(p_inv, index=managers), known=known, unknown=unknown, M=M)
    return stocks, mgrs, parts


def write_tables(stocks, mgrs, s_path="stocks.csv", m_path="managers.csv"):
    cols = list(stocks.columns)
    assert len(cols) == K, "the submitted tables must have exactly 16 numbers per row"
    assert np.isfinite(stocks.values).all() and np.isfinite(mgrs.values).all()
    assert (np.abs(stocks.values).sum(1) > 0).all() and (np.abs(mgrs.values).sum(1) > 0).all()
    stocks.rename_axis("stock_id").reset_index()[["stock_id"] + cols].to_csv(s_path, index=False, float_format="%.8f")
    mgrs.rename_axis("manager_id").reset_index()[["manager_id"] + cols].to_csv(m_path, index=False, float_format="%.8f")


def main():
    h, f, c, m, ext = load_data()
    stocks, mgrs, _ = build_vectors(h, f, c, m, ext, CUTOFF, CONFIG, verbose=True)
    write_tables(stocks, mgrs)
    print("wrote stocks.csv and managers.csv")


if __name__ == "__main__":
    main()
