#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data analysis: daily FRP over Kalimantan (NOAA-20, 148 cells of 0.5 x 0.625 degrees), 1 Jan 2023 - 25 Nov 2026.
Dynamic Dirichlet-multinomial weight against the fixed Queen weight.

  python3 analisis_data.py --xlsx FRP_Pulau_Kalimantan.xlsx --shp GRID_05_x_0625_148.shp --out hasil_data

Outputs: printed tables, hasil_data/hasil.npz and hasil_data/fig_hasil.png
Split: training 2023-01-01..2025-12-31 (validation for kappa, delta: 2025-07-01..2025-12-31), test 2026-01-01..2026-11-25.
"""
import argparse, os, warnings, time
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.metrics import adjusted_rand_score as ARI
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--xlsx", default="data/FRP_Pulau_Kalimantan.xlsx")
ap.add_argument("--sheet", default="2023-2025 (Kalimantan)")
ap.add_argument("--shp", default="data/GRID_05_x_0625_148.shp", help="grid shapefile, 148 cells in the order of the data columns")
ap.add_argument("--out", default="hasil_data")
ap.add_argument("--kappa", type=float, default=3.0)
ap.add_argument("--decay", type=float, default=0.99)
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)

# ---------------------------------------------------------------- data
d = pd.read_excel(args.xlsx, sheet_name=args.sheet); d["ACQ_DATE"] = pd.to_datetime(d.ACQ_DATE)
d = d[d.ACQ_DATE <= "2026-11-25"].reset_index(drop=True)
dates = d.ACQ_DATE; cells = [str(i) for i in range(1, 149)]
F = d[cells].values.astype(float); T, N = F.shape
import shapefile
_sh = shapefile.Reader(args.shp); polys = [np.array(sp.points) for sp in _sh.shapes()]; assert len(polys) == N
_bb = np.array([sp.bbox for sp in _sh.shapes()]); lon = (_bb[:, 0] + _bb[:, 2]) / 2; lat = (_bb[:, 1] + _bb[:, 3]) / 2
_w, _h = np.median(_bb[:, 2] - _bb[:, 0]), np.median(_bb[:, 3] - _bb[:, 1])
rc = np.c_[np.round((lat.max() - lat) / _h).astype(int), np.round((lon - lon.min()) / _w).astype(int)]   # (row, col) on the grid
E = (F > 0).astype(float); Y = np.log1p(F)
i_tr = int(np.where(dates == "2025-12-31")[0][0]); i_val0 = int(np.where(dates == "2025-07-01")[0][0]); i_te0 = i_tr + 1
act = F[:i_tr + 1].sum(0) > 0; allact = F.sum(0) > 0
dr = np.abs(rc[:, None, 0] - rc[None, :, 0]); dc = np.abs(rc[:, None, 1] - rc[None, :, 1]); diag = np.eye(N, dtype=bool)
Q = ((dr <= 1) & (dc <= 1) & ~diag).astype(float); R2 = ((dr <= 2) & (dc <= 2) & ~diag).astype(float)
for M in (Q, R2): M[~allact, :] = 0; M[:, ~allact] = 0
rn = lambda A: np.divide(A, A.sum(1, keepdims=True), out=np.zeros_like(A), where=A.sum(1, keepdims=True) > 0)
P = rn(Q)
season = ((dates.dt.month >= 7) & (dates.dt.month <= 10)).values   # burning season Jul-Oct


def dyn_iter(kappa, decay, callback):
    """Runs the recursion of Section 1 and calls callback(t, W, n) for every day."""
    n = np.zeros((N, N))
    for t in range(T):
        if t >= 1: n = decay * n + (E[t] * (1 - E[t - 1]))[:, None] * E[t - 1][None, :] * R2
        W = P if kappa is None else (kappa * P + n) / (kappa + n.sum(1, keepdims=True))
        callback(t, W, n)


def signals(var, kappa, decay, lags):
    """S[l, t] = W(t) x_{t-l}, for l = 0..lags-1, with x = E (occurrence) or Y (intensity)."""
    S = np.zeros((lags, T, N))
    def cb(t, W, n):
        for l in range(lags):
            if t - l >= 0: S[l, t] = W @ var[t - l]
    dyn_iter(kappa, decay, cb); return S


cs = np.cumsum(np.vstack([np.zeros((1, N)), E]), axis=0); f30 = np.zeros((T, N))
for t in range(T): f30[t] = (cs[t + 1] - cs[max(0, t - 29)]) / (t + 1 - max(0, t - 29))
share = E[:, allact].mean(1); cols = np.where(allact)[0]


def occ_build(idx, S, lags):
    f = [E[idx - l][:, cols].ravel() for l in range(lags)] + [S[l, idx][:, cols].ravel() for l in range(lags)]
    f += [f30[idx][:, cols].ravel(), np.repeat(share[idx], len(cols))]
    return sm.add_constant(np.c_[tuple(f)], has_constant="add"), E[idx + 1][:, cols].ravel()


def occ_fit(S, lags, tr, ev):
    Xt, yt = occ_build(tr, S, lags); Xe, ye = occ_build(ev, S, lags)
    m = sm.Logit(yt, Xt).fit(disp=0); p = np.clip(m.predict(Xe), 1e-9, 1 - 1e-9)
    return p, ye


def dm(e1, e2, lag=7):
    """Diebold-Mariano on daily loss differences, Newey-West variance, Student t."""
    e = e1 - e2; n = len(e); ec = e - e.mean(); v = ec @ ec / n
    for k in range(1, lag + 1): v += 2 * (1 - k / (lag + 1)) * (ec[k:] @ ec[:-k]) / n
    t = e.mean() / np.sqrt(v / n) * np.sqrt((n - 1) / n); return t, 2 * (1 - stats.t.cdf(abs(t), n - 1))


t0 = time.time()
# ---------------------------------------------------------------- 1. description
print("== Description")
print("days", T, "cells", N, "cells with any fire", allact.sum(), "cells active in training", act.sum())
print("cell-days with FRP>0: %.2f%%" % (100 * E[:, allact].mean()))
for y in (2023, 2024, 2025, 2026):
    m = (dates.dt.year == y).values
    print(y, "share burning %.1f%%" % (100 * E[m][:, allact].mean()), "season %.1f%%" % (100 * E[m & season][:, allact].mean()),
          "off-season %.1f%%" % (100 * E[m & ~season][:, allact].mean()), "peak day share %.1f%%" % (100 * E[m][:, allact].mean(1).max()))
print("total FRP (MW) by year", {y: round(F[(dates.dt.year == y).values].sum()) for y in (2023, 2024, 2025, 2026)})

# ---------------------------------------------------------------- 2. choice of kappa, delta (validation occurrence log-loss)
print("\n== Choice of (kappa, delta): occurrence log-loss on 2025-07-01..2025-12-31, one lag")
tr1 = np.arange(30, i_val0 - 1); val = np.arange(i_val0, i_tr)
kg, dg = [1, 3, 10, 30, 100], [0.90, 0.95, 0.97, 0.99]
grid = np.zeros((len(kg), len(dg)))
pq, yq = occ_fit(signals(E, None, 0.99, 1), 1, tr1, val); llq_val = log_loss(yq, pq)
for a, kp in enumerate(kg):
    for b, dl in enumerate(dg):
        p, y_ = occ_fit(signals(E, kp, dl, 1), 1, tr1, val); grid[a, b] = log_loss(y_, p)
print("Queen %.5f" % llq_val); print("kappa\\delta", dg)
for a, kp in enumerate(kg): print(kp, np.round(grid[a], 5))
ia, ib = np.unravel_index(grid.argmin(), grid.shape); print("selected kappa=%g delta=%g" % (kg[ia], dg[ib]))

# ---------------------------------------------------------------- 3. weight diagnostics: lambda2(t), ring-two share, zones
print("\n== Dynamic weight on the data (kappa=%g, delta=%g)" % (args.kappa, args.decay))
ai = np.where(allact)[0]; lam = np.zeros(T); ring2 = np.zeros(T); Qm = (Q > 0)
want = [pd.Timestamp(x) for x in ["2023-03-15", "2023-09-15", "2024-09-15", "2025-08-15", "2026-03-15", "2026-09-15"]]
wi = {int(np.where(dates == w)[0][0]): w for w in want}; snap = {}


def lap2(W):
    S = (W[np.ix_(ai, ai)] + W[np.ix_(ai, ai)].T) / 2; Lp = np.diag(S.sum(1)) - S; w, v = np.linalg.eigh(Lp); return w[1], S


def cb(t, W, n):
    lam[t] = lap2(W)[0]; ring2[t] = (W[ai] * (~Qm[ai])).sum() / len(ai)
    if t in wi: snap[t] = W.copy()


dyn_iter(args.kappa, args.decay, cb); lq, SQ = lap2(P)
x = pd.Series(lam, index=dates)
print("lambda2 Queen %.4f; dynamic min %.4f median %.4f max %.4f" % (lq, x[30:].min(), x[30:].median(), x.max()))
print("lambda2 mean burning season (Jul-Oct) %.4f, other months %.4f" % (x[season].mean(), x[~season][30:].mean()))
print("share of weight outside the Queen ring: season %.3f, other months %.3f" % (ring2[season].mean(), ring2[~season][30:].mean()))
tot = np.log1p(F.sum(1)); print("corr(lambda2, log total FRP) %.3f, corr(lambda2, share burning) %.3f" % (np.corrcoef(lam[30:], tot[30:])[0, 1], np.corrcoef(lam[30:], share[30:])[0, 1]))


def bisect(S, idx, depth):
    if depth == 0 or len(idx) < 8: return [idx]
    sub = S[np.ix_(idx, idx)]; w, v = np.linalg.eigh(np.diag(sub.sum(1)) - sub); f = v[:, 1]; a_, b_ = idx[f < 0], idx[f >= 0]
    if min(len(a_), len(b_)) < 4: return [idx]
    return bisect(S, a_, depth - 1) + bisect(S, b_, depth - 1)


def labels(S, depth=2):
    zs = sorted(bisect(S, np.arange(len(ai)), depth), key=lambda z: lon[ai[z]].mean()); lab = np.zeros(len(ai), int)
    for k, z in enumerate(zs): lab[z] = k
    return lab


labQ = labels(SQ); zon = {t: labels(lap2(snap[t])[1]) for t in wi}
print("ARI of dynamic zones against Queen zones:", {str(wi[t].date()): round(ARI(labQ, zon[t]), 2) for t in wi})
ks = list(wi); print("ARI between dates:"); [print("  ", [round(ARI(zon[a_], zon[b_]), 2) for b_ in ks]) for a_ in ks]


# ---------------------------------------------------------------- 3b. order identification with the dynamic weight (training 2023-2025)
print("\n== Order identification (dynamic weight, training period)")
ntr = i_tr + 1; ia_ = np.where(act)[0]; Kmax = 7
Yc = Y - Y[:ntr].mean(0); Sc = signals(Yc, args.kappa, args.decay, Kmax)
rws = np.arange(Kmax, ntr - 1)
def stacf(k):
    a = Yc[rws + 1][:, ia_]; b = Sc[k - 1, rws][:, ia_]; return (a * b).mean() / np.sqrt((a ** 2).mean() * (b ** 2).mean())
def stpacf(k):
    y = Yc[rws + 1][:, ia_].ravel(); X = []
    for s_ in range(1, k + 1): X += [Yc[rws - s_ + 1][:, ia_].ravel(), Sc[s_ - 1, rws][:, ia_].ravel()]
    b = np.linalg.lstsq(np.c_[tuple(X)], y, rcond=None)[0]; return b[-2], b[-1]
print("k  STACF(neighbour)  STPACF own  STPACF neighbour"); stp = []
for k in range(1, Kmax + 1): stp.append(stpacf(k)); print("%d  %.3f  %.3f  %.3f" % (k, stacf(k), *stp[-1]))
print("2/sqrt(nN) = %.4f" % (2 / np.sqrt(len(rws) * len(ia_))))
pmax = 5; tt = np.arange(pmax, ntr); ti = np.arange(pmax, i_val0); vi = np.arange(i_val0, ntr)
def design(p, idx):
    c = [np.ones((len(idx), len(ia_)))]
    for s_ in range(p): c.append(Y[idx - s_][:, ia_])
    for s_ in range(p): c.append(Sy5[s_, idx][:, ia_])
    return np.stack(c, axis=2)
Sy5 = signals(Y, args.kappa, args.decay, pmax)
print("model  params  AIC/obs  BIC/obs  validation RMSE"); ident = []
for p in range(1, pmax + 1):
    X = design(p, tt); y = Y[tt + 1][:, ia_]; n = len(tt); q = X.shape[2]; RSS = np.zeros(len(ia_))
    for j in range(len(ia_)):
        b = np.linalg.lstsq(X[:, j, :], y[:, j], rcond=None)[0]; r = y[:, j] - X[:, j, :] @ b; RSS[j] = r @ r
    aic = (n * np.log(RSS / n) + 2 * q).sum() / (n * len(ia_)); bic = (n * np.log(RSS / n) + q * np.log(n)).sum() / (n * len(ia_))
    Xa = design(p, ti); ya = Y[ti + 1][:, ia_]; Xv = design(p, vi); pv = np.zeros((len(vi), len(ia_)))
    for j in range(len(ia_)):
        b = np.linalg.lstsq(Xa[:, j, :], ya[:, j], rcond=None)[0]; pv[:, j] = Xv[:, j, :] @ b
    rv = np.sqrt(np.mean((pv - Y[vi + 1][:, ia_]) ** 2)); ident.append((p, q * len(ia_), aic, bic, rv))
    print("GSTAR(%d;1)  %5d  %.4f  %.4f  %.4f" % (p, q * len(ia_), aic, bic, rv))

# stationarity and residual checks (Stages C of the algorithm)
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings; warnings.filterwarnings("ignore")
ytr = Y[:i_tr + 1][:, ia_]; adf_p = np.array([adfuller(ytr[:, j], regression="c", autolag="AIC")[1] for j in range(len(ia_))]); kp_p = np.array([kpss(ytr[:, j], regression="c", nlags="auto")[1] for j in range(len(ia_))])
print("ADF rejects unit root (5%%): %.1f%% of cells; KPSS does not reject stationarity (5%%): %.1f%%" % (100 * (adf_p < .05).mean(), 100 * (kp_p > .05).mean()))
X2 = design(2, tt); y2 = Y[tt + 1][:, ia_]; lb_p = np.zeros(len(ia_)); lb_p_h = np.zeros(len(ia_))
for j in range(len(ia_)):
    b = np.linalg.lstsq(X2[:, j, :], y2[:, j], rcond=None)[0]; r = y2[:, j] - X2[:, j, :] @ b
    lb_p[j] = acorr_ljungbox(r, lags=[10], return_df=True)["lb_pvalue"].iloc[0]; lb_p_h[j] = np.corrcoef(r[1:], r[:-1])[0, 1]
print("Ljung-Box (lag 10) residuals GSTAR(2;1) dynamic: %.1f%% of cells with p<0.05 (median p %.3f); median residual lag-1 autocorrelation %.3f, 90th pct of |r1| %.3f" % (100 * (lb_p < .05).mean(), np.median(lb_p), np.median(lb_p_h), np.percentile(abs(lb_p_h), 90)))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
fs = plt.figure(figsize=(14, 5.2), constrained_layout=True); gsp = fs.add_gridspec(2, 2, height_ratios=[1.15, 1])
a = fs.add_subplot(gsp[0, :]); ym = Y[:, ia_].mean(1); d_ = dates
a.axvspan(d_.iloc[0], d_.iloc[i_tr], color="#cfe3f3", alpha=.7, lw=0); a.axvspan(d_.iloc[i_te0], d_.iloc[-1], color="#f6c9c4", alpha=.7, lw=0)
a.plot(d_, ym, color="#333333", lw=.8); a.set_ylabel("mean $\\log(1+\\mathrm{FRP})$ over the cells"); a.set_xlim(d_.iloc[0], d_.iloc[-1]); a.set_ylim(0, None)
a.xaxis.set_major_locator(mdt.MonthLocator(bymonth=[1, 4, 7, 10])); a.xaxis.set_major_formatter(mdt.DateFormatter("%b %Y"))
yt = a.get_ylim()[1] * .93
a.text(d_.iloc[i_tr // 2], yt, "training", ha="center", fontsize=10); a.text(d_.iloc[(i_te0 + len(d_)) // 2], yt, "test", ha="center", fontsize=10)
a.text(0.005, 1.03, "(a)", transform=a.transAxes, fontsize=11, fontweight="bold")
for c_, (pv_, ttl_, col_) in enumerate([(adf_p, "ADF test (null: unit root)", "#2c7fb8"), (kp_p, "KPSS test (null: stationarity)", "#c0392b")]):
    b_ = fs.add_subplot(gsp[1, c_]); b_.hist(pv_, bins=(np.linspace(0, .3, 31) if c_ == 0 else np.linspace(.01, .1, 10)), color=col_, alpha=.85, edgecolor="white"); b_.axvline(.05, color="k", ls="--", lw=1)
    b_.set_xlabel("$p$-value across cells" + (" (KPSS $p$-values are reported within 0.01 to 0.10)" if c_ else "")); b_.set_ylabel("number of cells"); b_.text(0.005, 1.04, "(%s) %s" % ("bc"[c_], ttl_), transform=b_.transAxes, fontsize=10, fontweight="bold")
fs.savefig(os.path.join(args.out, "fig_split.png")); plt.close(fs)
print("split dates: train %s to %s; validation %s to %s; test %s to %s" % (d_.iloc[0].date(), d_.iloc[i_val0 - 1].date(), d_.iloc[i_val0].date(), d_.iloc[i_tr].date(), d_.iloc[i_te0].date(), d_.iloc[-1].date()), i_val0, i_tr, i_te0, len(d_))
print("ADF median p %.4f; KPSS median p %.3f, KPSS p at 0.01 floor (reject strongly): %.1f%%" % (np.median(adf_p), np.median(kp_p), 100 * (kp_p <= .011).mean()))

# ---------------------------------------------------------------- 4. occurrence forecasts (test 2026)
print("\n== Occurrence forecast, test 2026 (n=%d days), kappa=%g delta=%g" % (T - 1 - i_te0, args.kappa, args.decay))
tr2 = np.arange(30, i_tr); te = np.arange(i_te0, T - 1)
Sq3, Sd3 = signals(E, None, 0.99, 3), signals(E, args.kappa, args.decay, 3)
occ_rows = []; dll = {}
for lags in (1, 2, 3):
    pq, ye = occ_fit(Sq3, lags, tr2, te); pd_, _ = occ_fit(Sd3, lags, tr2, te)
    ld = lambda p: (-(ye * np.log(p) + (1 - ye) * np.log(1 - p))).reshape(len(te), -1).mean(1)
    lq_, ld_ = ld(pq), ld(pd_); t_, p_ = dm(ld_, lq_)
    occ_rows.append((lags, lq_.mean(), ld_.mean(), 100 * (ld_.mean() / lq_.mean() - 1), roc_auc_score(ye, pq), roc_auc_score(ye, pd_), p_))
    dll[lags] = lq_ - ld_
    if lags == 2:
        cnt = lambda p: p.reshape(len(te), -1).sum(1); cnt_obs, cnt_q, cnt_d = cnt(ye), cnt(pq), cnt(pd_)
        np.savez(os.path.join(args.out, 'occ_counts.npz'), obs=cnt_obs, q=cnt_q, d=cnt_d, te=te)
        print('daily count RMSE: queen %.3f dynamic %.3f; MAE %.3f/%.3f; bias %.3f/%.3f' % (np.sqrt(((cnt_q-cnt_obs)**2).mean()), np.sqrt(((cnt_d-cnt_obs)**2).mean()), abs(cnt_q-cnt_obs).mean(), abs(cnt_d-cnt_obs).mean(), (cnt_q-cnt_obs).mean(), (cnt_d-cnt_obs).mean()))
    print("lags=%d Queen %.5f dynamic %.5f (%+.2f%%, DM p=%.1e)  AUC %.4f / %.4f" % (lags, lq_.mean(), ld_.mean(), occ_rows[-1][3], p_, occ_rows[-1][4], occ_rows[-1][5]))
# by season
lq2, ld2 = dll[2] * 0, dll[2]
mm = season[te + 1]; print("mean daily gain (Queen minus dynamic log-loss) lags=2: burning season %.5f, other months %.5f" % (dll[2][mm].mean(), dll[2][~mm].mean()))

# ---------------------------------------------------------------- 5. GSTAR intensity forecasts (test 2026)
print("\n== GSTAR(p;1) for log(1+FRP): one-step RMSE, test 2026")
Sq_y, Sd_y = signals(Y, None, 0.99, 3), signals(Y, args.kappa, args.decay, 3)
iact = np.where(act)[0]; int_rows = []; e_store = {}; pred_store = {}; coef_store = {}
for p in (1, 2, 3):
    rows = np.arange(p - 1, T - 1); out = {}
    for nm, S in (("Queen", Sq_y), ("Dynamic", Sd_y)):
        pred = np.zeros((T, N))
        for i in iact:
            X = np.c_[tuple([np.ones(len(rows))] + [Y[rows - s, i] for s in range(p)] + [S[s, rows, i] for s in range(p)])]
            tgt = Y[rows + 1, i]; m = (rows + 1) <= i_tr
            b = np.linalg.lstsq(X[m], tgt[m], rcond=None)[0]; pred[rows + 1, i] = X @ b; coef_store[(p, nm, i)] = b
        out[nm] = pred
    e = {nm: ((out[nm][te + 1][:, iact] - Y[te + 1][:, iact]) ** 2).mean(1) for nm in out}
    t_, p_ = dm(e["Dynamic"], e["Queen"]); rq, rd = np.sqrt(e["Queen"].mean()), np.sqrt(e["Dynamic"].mean())
    int_rows.append((p, rq, rd, 100 * (rd / rq - 1), p_)); e_store[p] = e; pred_store[p] = out
    print("GSTAR(%d;1): Queen %.4f dynamic %.4f (%+.2f%%, DM p=%.2f)" % (p, rq, rd, 100 * (rd / rq - 1), p_))

for nm in ("Queen", "Dynamic"):
    B = np.array([coef_store[(2, nm, i)] for i in iact])
    print("GSTAR(2;1) %s median coefficients: const %.3f phi1 %.3f phi2 %.3f psi1 %.3f psi2 %.3f" % ((nm,) + tuple(np.median(B, 0))), " | IQR psi1 %.3f-%.3f" % tuple(np.percentile(B[:, 3], [25, 75])))
np.savez(os.path.join(args.out, "pred_p2.npz"), yq=pred_store[2]["Queen"], yd=pred_store[2]["Dynamic"], Y=Y, te=te, iact=iact, dates=dates.values.astype("datetime64[D]"))
np.savez(os.path.join(args.out, "hasil.npz"), lam=lam, ring2=ring2, dates=dates.values.astype("datetime64[D]"), share=share, season=season,
         dll=dll[2], te=te, lq=lq, grid=grid, kg=kg, dg=dg, occ=np.array(occ_rows), ident=np.array(ident), stp=np.array(stp), inten=np.array(int_rows),
         tot=F.sum(1), zon=np.array([zon[t] for t in wi]), labQ=labQ, zdates=np.array([str(wi[t].date()) for t in wi]), lon=lon[ai], lat=lat[ai])

# ---------------------------------------------------------------- figure: weight outside the Queen ring and cumulative gain
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.patches
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), constrained_layout=True)
a = ax[0]; a.plot(dates[30:], ring2[30:], color="#1f4e79", lw=1.3, label="weight outside the Queen ring"); a.set_ylabel("mean row weight"); a.set_ylim(0, None)
b = a.twinx(); b.fill_between(dates[30:], 100 * share[30:], color="#e67e22", alpha=.25, lw=0); b.set_ylabel("cells burning (%)"); b.set_ylim(0, None); b.spines["right"].set_visible(True)
a.set_title("(a) Dynamic weight beyond the Queen ring", fontsize=9, loc="left")
a = ax[1]; a.plot(dates[te + 1], np.cumsum(dll[2]), color="#c0392b", lw=1.4); a.axhline(0, color="k", lw=.6)
import matplotlib.dates as mdt; a.xaxis.set_major_locator(mdt.MonthLocator(interval=2)); a.xaxis.set_major_formatter(mdt.DateFormatter("%b")); a.set_xlabel("2026")
a.set_ylabel("cumulative log-loss gain over Queen"); a.set_title("(b) Occurrence forecast, 2026 test period", fontsize=9, loc="left")
fig.savefig(os.path.join(args.out, "fig_hasil.png")); print("done in %.0fs" % (time.time() - t0))

# ---------------------------------------------------------------- figure: the weight on the map and as a matrix
import json
from matplotlib.patches import Polygon as MPoly, FancyArrowPatch
import matplotlib.patheffects as pe
GEO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_geo")
PROV = {"KALIMANTAN BARAT": ("West Kalimantan", "#cfe3c4"), "KALIMANTAN TENGAH": ("Central Kalimantan", "#f4dfa9"),
        "KALIMANTAN SELATAN": ("South Kalimantan", "#f2c6c0"), "KALIMANTAN TIMUR": ("East Kalimantan", "#c6d9ec"),
        "KALIMANTAN UTARA": ("North Kalimantan", "#e0d2ea")}


def rings(geom):
    if geom["type"] == "Polygon": return [geom["coordinates"][0]]
    return [p[0] for p in geom["coordinates"]]


prov_feats = json.load(open(os.path.join(GEO, "prov_indonesia.geojson")))["features"]
ctx_feats = json.load(open(os.path.join(GEO, "borneo_context.json")))["features"]


def basemap(a, legend=False):
    a.set_facecolor("#e6f0f8")
    for f in ctx_feats:
        for r in rings(f["geometry"]): a.add_patch(MPoly(r, closed=True, fc="#ececec", ec="#9a9a9a", lw=.4, zorder=1))
    for f in prov_feats:
        nm = f["properties"]["Propinsi"]
        if nm in PROV:
            for r in rings(f["geometry"]): a.add_patch(MPoly(r, closed=True, fc="#f6f6f2", ec="#555555", lw=.7, zorder=1.2))
    a.set_xlim(108.4, 119.4); a.set_ylim(-4.5, 4.9); a.set_aspect(1.0); a.set_xticks([]); a.set_yticks([])


want2 = {"wet season, 1 Feb 2025": "2025-02-01", "season onset, 20 Jul 2025": "2025-07-20", "season peak, 20 Sep 2025": "2025-09-20"}
wi2 = {int(np.where(dates == v)[0][0]): k for k, v in want2.items()}; keep2 = {}
def cb2(t, W, n):
    if t in wi2: keep2[t] = (W.copy(), E[t].copy(), lam[t])
dyn_iter(args.kappa, args.decay, cb2)
order = np.lexsort((rc[ai, 1], rc[ai, 0])); ord_ai = ai[order]
panels = [("Queen (fixed)", P, E[int(np.where(dates == "2025-09-20")[0][0])], lq)] + [(wi2[t], keep2[t][0], keep2[t][1], keep2[t][2]) for t in sorted(wi2)]
fl = E[:, ai].mean(0); targets = []
for c_ in ai[np.argsort(fl)[::-1]]:
    if all(np.hypot(lon[c_] - lon[t_], lat[c_] - lat[t_]) > 3.0 for t_ in targets): targets.append(c_)
    if len(targets) == 3: break
tcols = ["#c0392b", "#0b6e3a", "#5b2a86"]
fig = plt.figure(figsize=(16, 11.2), constrained_layout=True); gs = fig.add_gridspec(3, 12, height_ratios=[1.0, 0.75, 0.8])
axs = np.empty((2, 4), dtype=object)
for k in range(4): axs[0, k] = fig.add_subplot(gs[0, 3 * k:3 * k + 3]); axs[1, k] = fig.add_subplot(gs[1, 3 * k:3 * k + 3])
for k, (ttl, W, Et, l2) in enumerate(panels):
    a = axs[0, k]; basemap(a)
    for i in ai:
        a.add_patch(MPoly(polys[i], closed=True, fc="#e8590c" if Et[i] > 0 else "none", ec="#ffffff" if Et[i] > 0 else "#7a7a7a", lw=.35, alpha=.6 if Et[i] > 0 else .8, zorder=2))
    for ti, col in zip(targets, tcols):
        row = W[ti]; top = np.argsort(row)[::-1][:8]
        for jj in top:
            if row[jj] < 0.02: continue
            a.add_patch(FancyArrowPatch((lon[jj], lat[jj]), (lon[ti], lat[ti]), arrowstyle="-|>", mutation_scale=8, lw=0.7 + 22 * row[jj], color=col, alpha=.92, shrinkA=2, shrinkB=3, zorder=5,
                                        path_effects=[pe.withStroke(linewidth=1.8 + 22 * row[jj], foreground="white", alpha=.7)]))
        a.plot(lon[ti], lat[ti], "o", ms=6, mfc="white", mec=col, mew=1.8, zorder=6)
    a.set_title("%s\n$\\lambda_2=%.4f$" % (ttl, l2), fontsize=10)
    if k == 0: a.text(0.01, 1.2, "(a)", transform=a.transAxes, fontsize=11, fontweight="bold")
    a = axs[1, k]; Wm = W[np.ix_(ord_ai, ord_ai)]
    im = a.imshow(Wm, cmap="Blues", norm=matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=0.25), interpolation="nearest")
    a.set_xticks([]); a.set_yticks([]); a.set_xlabel("source cell $j$"); a.set_ylabel("target cell $i$" if k == 0 else "")
    if k == 0: a.text(0.01, 1.02, "(b)", transform=a.transAxes, fontsize=11, fontweight="bold")
    if k == 3: cbar = fig.colorbar(im, ax=axs[1, :], shrink=.8, pad=.01); cbar.set_label("weight $W_{ij}$")

# ---------------------------------------------------------------- figures: Dirichlet-multinomial form of the weight, and the network
from scipy.stats import beta as _beta
snapd = {"Queen (fixed)": None, "wet season, 10 Mar 2025": "2025-03-10", "burning season, 20 Sep 2025": "2025-09-20", "burning season, 15 Sep 2026": "2026-09-15"}
gif0, gif1 = int(np.where(dates == "2025-05-01")[0][0]), int(np.where(dates == "2025-11-30")[0][0])
sid = {int(np.where(dates == v)[0][0]): k for k, v in snapd.items() if v}
ti0 = targets[0]; nrow = np.zeros((T, N)); Wrow = np.zeros((T, N)); gifW = {}; snapW = {}
def cb3(t, W, n):
    nrow[t] = n[ti0]; Wrow[t] = W[ti0]
    if t in sid: snapW[t] = W.copy()
    if gif0 <= t <= gif1 and (t - gif0) % 4 == 0: gifW[t] = W.copy()
dyn_iter(args.kappa, args.decay, cb3)
zcol = ["#2e9e7b", "#7f78b8", "#d63f8f", "#e07b1a", "#4c8dc9", "#999999"]


def draw_graph(a, W, Et, title, thr=0.05, node_ms=14):
    basemap(a)
    for ptch in list(a.patches): ptch.set_facecolor("#fbfbf8"); ptch.set_alpha(.9)
    lam_, S = lap2(W); lab = labels(S); Sm = S.copy(); iu = np.triu_indices(len(ai), 1)
    sel = np.where(Sm[iu] > thr)[0]
    for q_ in sel:
        i_, j_ = iu[0][q_], iu[1][q_]; w_ = Sm[i_, j_]
        a.plot([lon[ai[i_]], lon[ai[j_]]], [lat[ai[i_]], lat[ai[j_]]], color="#5c6b7a", lw=0.3 + 11 * w_, alpha=.4, zorder=3, solid_capstyle="round")
    a.scatter(lon[ai], lat[ai], s=node_ms, c=[zcol[z % 6] for z in lab], edgecolors=["#000000" if Et[i] > 0 else "white" for i in ai], linewidths=[1.2 if Et[i] > 0 else 0.4 for i in ai], zorder=5)
    a.set_title("%s\n$\\lambda_2=%.4f$, %d links" % (title, lam_, len(sel)), fontsize=9)
    return lab


# --- network figure: four snapshots, lambda_2(t), cumulative gain
fig_bobot, gs_b = fig, gs
import matplotlib.dates as mdt
pp = np.load(os.path.join(args.out, "pred_p2.npz"))
fig_g = plt.figure(figsize=(13, 15), constrained_layout=True); gs_g = fig_g.add_gridspec(3, 2, height_ratios=[0.8, 1.25, 0.8])
oc = np.load(os.path.join(args.out, "occ_counts.npz")); a = fig_g.add_subplot(gs_g[0, 0]); to = oc["te"] + 1
a.fill_between(dates[to], oc["obs"], color="#bdbdbd", alpha=.55, lw=0, label="observed"); a.plot(dates[to], oc["obs"], color="#777777", lw=.8)
a.plot(dates[to], oc["q"], color="#2c7fb8", lw=1.3, ls="--", label="logistic model, Queen weight"); a.plot(dates[to], oc["d"], color="#c0392b", lw=1.3, label="logistic model, dynamic weight")
a.xaxis.set_major_locator(mdt.MonthLocator(interval=2)); a.xaxis.set_major_formatter(mdt.DateFormatter("%b")); a.set_xlim(dates[to].iloc[0], dates[to].iloc[-1]); a.set_ylabel("cells burning per day"); a.legend(loc="upper left", fontsize=8, frameon=False)
a.text(0.005, 1.03, "(a)", transform=a.transAxes, fontsize=11, fontweight="bold")
a = fig_g.add_subplot(gs_g[0, 1]); tt = te + 1; ia = pp["iact"]
yo, yq_, yd_ = pp["Y"][tt][:, ia].mean(1), pp["yq"][tt][:, ia].mean(1), pp["yd"][tt][:, ia].mean(1)
a.fill_between(dates[tt], yo, color="#bdbdbd", alpha=.55, lw=0, label="observed"); a.plot(dates[tt], yo, color="#777777", lw=.8)
a.plot(dates[tt], yq_, color="#2c7fb8", lw=1.5, ls="--", label="GSTAR(2;1), Queen"); a.plot(dates[tt], yd_, color="#c0392b", lw=1.5, label="GSTAR(2;1), dynamic")
a.xaxis.set_major_locator(mdt.MonthLocator(interval=2)); a.xaxis.set_major_formatter(mdt.DateFormatter("%b")); a.set_xlim(dates[tt].iloc[0], dates[tt].iloc[-1])
a.set_ylabel("mean $\\log(1+\\mathrm{FRP})$ over the cells"); a.legend(loc="upper left", fontsize=9, frameon=False)
a.text(0.005, 1.03, "(b)", transform=a.transAxes, fontsize=11, fontweight="bold")
dstar = int(np.where(dates == "2025-09-20")[0][0])
for k, (ttl, W) in enumerate([("Queen (fixed) weight", P), ("Dynamic weight, 20 Sep 2025", snapW[dstar])]):
    ax_ = fig_g.add_subplot(gs_g[1, k]); draw_graph(ax_, W, E[dstar], ttl)
    ax_.text(0.01, 1.13, "(c)" if k == 0 else "(d)", transform=ax_.transAxes, fontsize=11, fontweight="bold")
a = fig_g.add_subplot(gs_g[2, 0]); a.plot(dates[30:], lam[30:], color="#1f4e79", lw=1.4, label="dynamic"); a.axhline(lq, color="#777777", ls="--", lw=1, label="Queen")
a.set_ylim(0, None); a.set_ylabel("$\\lambda_2(t)$"); a.legend(loc="lower left", fontsize=8, frameon=False); a.xaxis.set_major_locator(mdt.MonthLocator(bymonth=[1, 7])); a.xaxis.set_major_formatter(mdt.DateFormatter("%b %Y"))
a.text(0.01, 1.03, "(e)", transform=a.transAxes, fontsize=11, fontweight="bold")
a = fig_g.add_subplot(gs_g[2, 1]); a.plot(dates[te + 1], np.cumsum(dll[2]), color="#c0392b", lw=1.5); a.axhline(0, color="k", lw=.6)
a.xaxis.set_major_locator(mdt.MonthLocator(interval=2)); a.xaxis.set_major_formatter(mdt.DateFormatter("%b")); a.set_ylabel("cumulative log-loss gain over Queen")
a.text(0.01, 1.03, "(f)", transform=a.transAxes, fontsize=11, fontweight="bold")
fig_g.savefig(os.path.join(args.out, "fig_main.png")); plt.close(fig_g)
print("rmse of mean series: queen %.4f dynamic %.4f; corr obs-queen %.3f obs-dyn %.3f" % (np.sqrt(((yq_-yo)**2).mean()), np.sqrt(((yd_-yo)**2).mean()), np.corrcoef(yo,yq_)[0,1], np.corrcoef(yo,yd_)[0,1]))

# --- Dirichlet-multinomial panels, drawn into the third row of the same figure
fig_bobot, gs_b = fig, gs
tdate = int(np.where(dates == "2025-09-20")[0][0]); kap = args.kappa
w_t = Wrow[tdate]; top3 = [j for j in np.argsort(w_t)[::-1][:3]]; ring = np.where(R2[ti0] > 0)[0]
fig = fig_bobot; ax = [fig.add_subplot(gs_b[2, 0:4]), fig.add_subplot(gs_b[2, 4:8]), fig.add_subplot(gs_b[2, 8:12])]
a = ax[0]; idx = ring[np.argsort(P[ti0][ring] * kap + nrow[tdate][ring])[::-1]]
x_ = np.arange(len(idx)); a.bar(x_, kap * P[ti0][idx], color="#bdbdbd", label="prior $\\kappa P_{ij}$"); a.bar(x_, nrow[tdate][idx], bottom=kap * P[ti0][idx], color="#c0392b", label="counts $n_{ij}(t)$")
a.set_xticks([]); a.set_xlabel("cells of the $5\\times5$ window, sorted by $\\alpha_j$"); a.set_ylabel("Dirichlet parameter $\\alpha_j=\\kappa P_{ij}+n_{ij}$"); a.legend(fontsize=8, frameon=False)
a.set_title("(c) Prior and counts, 20 Sep 2025 (red target)", fontsize=9, loc="left")
a = ax[1]; xx = np.linspace(0, 0.8, 400); cc = ["#c0392b", "#0b6e3a", "#5b2a86"]
a0 = kap + nrow[tdate].sum()
for j, c_ in zip(top3, cc):
    pj = kap * P[ti0][j]; aj = pj + nrow[tdate][j]
    if pj > 0: a.plot(xx, _beta.pdf(xx, pj, kap - pj), color=c_, lw=1, ls="--")
    a.plot(xx, _beta.pdf(xx, aj, a0 - aj), color=c_, lw=1.8, label="cell %d: $\\alpha=%.1f$" % (j + 1, aj))
a.set_ylim(0, 12); a.set_xlabel("$\\theta_{ij}$ (probability that $i$ ignites after $j$)"); a.set_ylabel("density"); a.legend(fontsize=8, frameon=False)
a.set_title("(d) Marginals of the Dirichlet: prior (dashed), posterior (solid)", fontsize=9, loc="left")
a = ax[2]; sl = slice(int(np.where(dates == "2025-03-01")[0][0]), int(np.where(dates == "2025-12-31")[0][0]) + 1); tx = dates[sl]
for j, c_ in zip(top3, cc):
    aj = kap * P[ti0][j] + nrow[sl, j]; a0_ = kap + nrow[sl].sum(1)
    lo, hi = _beta.ppf(.05, aj, a0_ - aj), _beta.ppf(.95, aj, a0_ - aj)
    a.fill_between(tx, lo, hi, color=c_, alpha=.2, lw=0); a.plot(tx, Wrow[sl, j], color=c_, lw=1.5)
a.set_ylabel("weight $W_{ij}(t)$ and 90% credible band"); a.xaxis.set_major_locator(mdt.MonthLocator(interval=2)); a.xaxis.set_major_formatter(mdt.DateFormatter("%b")); a.set_xlabel("2025")
a.set_title("(e) Posterior mean weight of the three largest links", fontsize=9, loc="left")
fig.savefig(os.path.join(args.out, "fig_bobot_sel.png")); plt.close(fig); print("graph and dirichlet figures saved; target cell", ti0 + 1, "top3", [j + 1 for j in top3])

# --- animation of the network through the 2025 burning season (supplementary)
from matplotlib.animation import FuncAnimation, PillowWriter
fr = sorted(gifW); fig, a = plt.subplots(figsize=(6.4, 6.6)); 
def upd(f):
    a.clear(); t = fr[f]; draw_graph(a, gifW[t], E[t], str(dates[t].date()))
FuncAnimation(fig, upd, frames=len(fr)).save(os.path.join(args.out, "graf_dinamis_2025.gif"), writer=PillowWriter(fps=3), dpi=80); plt.close(fig); print("gif saved", len(fr), "frames")
print("DM numbers: date", dates[tdate].date(), "alpha0 %.1f" % (kap + nrow[tdate].sum()), "N_i %.1f" % nrow[tdate].sum(),
      "alphas", [round(kap * P[ti0][j] + nrow[tdate][j], 2) for j in top3], "W", [round(Wrow[tdate][j], 3) for j in top3],
      "P", [round(P[ti0][j], 3) for j in top3], "prior mass share %.2f" % (kap / (kap + nrow[tdate].sum())))

# ---------------------------------------------------------------- descriptive statistics by period
print("\n== Descriptive statistics by period")
from scipy.stats import skew
per = {"All": np.arange(T), "Training": np.arange(0, i_tr + 1), "Validation": np.arange(i_val0, i_tr + 1), "Test": np.arange(i_te0, T)}
rows_d = []
for nm, ix in per.items():
    Fx = F[ix][:, allact]; Ex = E[ix][:, allact]; Yx = Y[ix][:, allact]; pos = Fx[Fx > 0]
    r = dict(days=len(ix), burn_pct=100 * Ex.mean(), mean_pos=pos.mean(), med_pos=np.median(pos), sd_pos=pos.std(ddof=1), max_pos=pos.max(),
             y_mean=Yx.mean(), y_sd=Yx.std(ddof=1), y_skew=skew(Yx.ravel()), cells_day_mean=100 * Ex.mean(), cells_day_max=100 * Ex.mean(1).max(),
             season_pct=100 * season[ix].mean(), total=Fx.sum() / 1e6, mean_daily_pct_season=100 * Ex[season[ix]].mean(), mean_daily_pct_off=100 * Ex[~season[ix]].mean(),
             ac1=np.corrcoef(Ex.mean(1)[1:], Ex.mean(1)[:-1])[0, 1])
    rows_d.append((nm, r)); print(nm, {k: round(float(v), 3) for k, v in r.items()})
np.save(os.path.join(args.out, "desc.npy"), dict(rows_d), allow_pickle=True)
