#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulation: GSTAR with a fixed (Queen) weight vs. the dynamic Dirichlet-multinomial weight.

Data-generating process (one process, two scenarios)
  W*(t) : true, hidden, row-stochastic, directed weight matrix
          S1 "static" : W*(t) = P (Queen) for all t
          S2 "regime" : W*(t) = P in the wet season, W_dry in the dry season (stronger east-ward and
                        ring-2 links), seasons alternating every `--half` days
  Y_{t+1,i} = a + g*s_t + phi*Y_{t,i} + psi*(W*(t) Y_t)_i + sigma*eps          (latent log-FRP-like process)
  B_{t,i}   = 1{Y_{t,i} > tau}                                                  (fire / no fire)

Weights compared (same data, same GSTAR regressors [1, season, Y_t, (W Y_t)_i], pooled OLS)
  Fixed   : W = P
  Dynamic : W(t) = (kappa P + n(t)) / (kappa + N(t)),  n(t) = delta n(t-1) + z(t), built from B only
  Oracle  : W = W*(t)   (lower bound on the error)

Figures (written to --out):
  fig1_pembentukan_matriks.png   W*, z, n, W(t), P and errors at four dates (6x6 grid)
  fig1b_sel_target.png           the same weights into one target cell, drawn on the grid
  fig2_lintasan_bobot.png        W*_ij(t), reference, W_ij(t) and P_ij, error and lambda_2 over time
  fig3_dampak_estimasi.png       forecast error over time, excess error vs weight error, bias of psi
  fig4_konvergensi.png           Layer A: error -> 0 with T (exact multinomial); delta/kappa sensitivity
  tabel_ringkasan.csv            test RMSE and parameter estimates per scenario and model

Usage:  python3 simulasi_dirichlet.py --reps 100            (about a few minutes)
        python3 simulasi_dirichlet.py --reps 20 --quick      (fast check)
"""
import argparse, os, time, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--G", type=int, default=8, help="grid side for the experiments (G*G cells)")
ap.add_argument("--T", type=int, default=1200)
ap.add_argument("--half", type=int, default=150, help="length of each season (days)")
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--kappa", type=float, default=3.0)
ap.add_argument("--decay", type=float, default=0.99)
ap.add_argument("--credit", choices=["all", "split"], default="all",
                help="all: an ignition credits every burning neighbour (method of the paper); split: one unit of credit shared equally")
ap.add_argument("--strength", type=float, default=1.0,
                help="how far the dry-season network departs from Queen: 0 = identical, 1 = full departure")
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--out", default="sim_out")
ap.add_argument("--skip_c", action="store_true", help="skip the parameter-convergence experiment (Layer C)")
ap.add_argument("--quick", action="store_true", help="smaller layer-A experiment")
args, _unknown = ap.parse_known_args()      # tolerant of the extra "-f kernel.json" that Jupyter/Colab passes
os.makedirs(args.out, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 200})
C = dict(star="#111111", dyn="#c0392b", fix="#2c6fbb", orc="#2e8b57", ref="#888888", dry="#f3e3c3")

# ------------------------------------------------------------------ model pieces
PHI, PSI, A0, SIG = 0.30, 0.45, 0.80, 0.50      # intensity model (coefficients of the GSTAR recursion)
RHO = 0.36                                       # contagion strength: P(ignite from j) = RHO * W*_ij
EPS = (0.006, 0.016)                             # background ignition probability (wet, dry)
STAY = 0.60                                      # probability that a burning cell keeps burning


def geometry(G):
    r, c = np.divmod(np.arange(G * G), G)
    dr = r[None, :] - r[:, None]          # source j relative to target i
    dc = c[None, :] - c[:, None]
    cheb = np.maximum(abs(dr), abs(dc))
    R1 = ((cheb == 1)).astype(float)
    R2 = ((cheb >= 1) & (cheb <= 2)).astype(float)
    return r, c, dr, dc, R1, R2


def rownorm(M):
    s = M.sum(1, keepdims=True)
    return M / np.where(s > 0, s, 1)


def make_weights(G):
    r, c, dr, dc, R1, R2 = geometry(G)
    P = rownorm(R1)
    Wd = np.zeros_like(P)
    Wd[(dr == 0) & (dc == -1)] = 12.0      # source immediately west of i
    Wd[(dr == 0) & (dc == 1)] = 2.0
    Wd[(abs(dr) == 1) & (dc == 0)] = 0.3   # north / south
    Wd[(abs(dr) == 1) & (abs(dc) == 1)] = 0.5
    Wd[(dr == 0) & (dc == -2)] = 8.0       # ring-2, west
    Wd[(dr == 0) & (dc == 2)] = 0.5
    Wd = rownorm((1 - args.strength) * P + args.strength * rownorm(Wd * R2))
    return P, Wd, R2, (r, c, dr, dc)


def season(T, half):
    t = np.arange(T)
    return ((t // half) % 2).astype(int)   # 0 wet, 1 dry


def step(B, Y, W, sea, rng):
    """One day: noisy-OR contagion through the true weight W, then GSTAR-type intensity on burning cells."""
    N = len(B)
    p_inf = 1 - (1 - EPS[sea]) * np.prod(1 - np.minimum(1.0, RHO * W) * B[None, :], axis=1)
    p = np.where(B == 1, STAY + (1 - STAY) * p_inf, p_inf)
    Bn = (rng.random(N) < p).astype(float)
    Z = A0 + 0.1 * sea + PHI * Y + PSI * (W @ Y) + SIG * rng.normal(0, 1, N)
    Yn = Bn * np.maximum(0.1, Z)
    return Bn, Yn


def simulate(scn, G, T, half, rng, burn=None):
    burn = 2 * half if burn is None else burn          # a whole number of years, so the season calendar stays aligned
    P, Wd, R2, _ = make_weights(G)
    N = G * G
    s = season(T + burn, half)
    Wt = np.where(s[:, None, None] == 1, Wd[None], P[None]) if scn == "S2" else np.repeat(P[None], T + burn, 0)
    B = np.zeros((T + burn, N)); Y = np.zeros((T + burn, N))
    B[0] = (rng.random(N) < 0.05); Y[0] = B[0]
    for t in range(T + burn - 1):
        B[t + 1], Y[t + 1] = step(B[t], Y[t], Wt[t], s[t], rng)
    return Y[burn:], B[burn:], s[burn:], Wt[burn:], P, Wd, R2


def trans(Bp, Bc, R2):
    """Ignition transitions z_ij: cell i ignites on day t while source j (in its window) burned on day t-1."""
    m = Bp[None, :] * R2
    if args.credit == "split":
        m = m / np.maximum(m.sum(1, keepdims=True), 1.0)
    return (Bc * (1 - Bp))[:, None] * m


def dyn_weights(B, P, R2, kappa, delta, keep=False):
    """W(t) built from B up to t; returns array (T,N,N) if keep else a generator-like list of lags."""
    T, N = B.shape
    n = np.zeros((N, N))
    out = np.empty((T, N, N)) if keep else None
    Ws = []
    for t in range(T):
        if t >= 1:
            z = trans(B[t - 1], B[t], R2)
            n = delta * n + z
        W = (kappa * P + n) / (kappa + n.sum(1, keepdims=True))
        if keep:
            out[t] = W
        else:
            Ws.append(W)
    return out if keep else np.array(Ws)


def gstar_fit_predict(Y, s, Wt, Ttr, t0=30):
    """Pooled OLS on [1, season, Y_t, (W_t Y_t)_i] -> Y_{t+1}. Returns (phi, psi, pred (T-1,N))."""
    T, N = Y.shape
    L = np.einsum("tij,tj->ti", Wt, Y)
    X = np.stack([np.ones((T, N)), np.repeat(s[:, None], N, 1), Y, L], axis=2)[:-1]   # (T-1,N,4), t=0..T-2
    y = Y[1:]
    m = np.arange(T - 1)
    tr = (m >= t0) & (m < Ttr - 1)
    b = np.linalg.lstsq(X[tr].reshape(-1, 4), y[tr].ravel(), rcond=None)[0]
    pred = X @ b
    return b[2], b[3], pred


def occ_fit_predict(B, s, Wt, Ttr, t0=30):
    """Pooled logistic regression for B_{t+1,i} on [1, season, B_t, (W_t B_t)_i] (IRLS). Returns (beta_exposure, p (T-1,N))."""
    T, N = B.shape
    L = np.einsum("tij,tj->ti", Wt, B)
    X = np.stack([np.ones((T, N)), np.repeat(s[:, None], N, 1), B, L], axis=2)[:-1]
    y = B[1:]
    m = np.arange(T - 1)
    tr = (m >= t0) & (m < Ttr - 1)
    Xt = X[tr].reshape(-1, 4); yt = y[tr].ravel()
    b = np.zeros(4)
    for _ in range(25):
        eta = np.clip(Xt @ b, -30, 30); p = 1 / (1 + np.exp(-eta)); w = p * (1 - p) + 1e-9
        H = Xt.T @ (Xt * w[:, None]) + 1e-8 * np.eye(4)
        step_ = np.linalg.solve(H, Xt.T @ (yt - p))
        b = b + step_
        if np.abs(step_).max() < 1e-8: break
    P_ = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    return b[3], P_


def logloss_day(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(1)


def lam2(W):
    S = (W + W.T) / 2
    L = np.diag(S.sum(1)) - S
    return np.linalg.eigvalsh(L)[1]


# ------------------------------------------------------------------ main experiment (S1, S2)
def run_scenario(scn, G, reps, kappa, delta, seed, keep_traj=False, deltas=None):
    T, half = args.T, args.half
    Ttr = T // 2
    rng = np.random.default_rng(seed)
    res = dict(ll={k: [] for k in ("fix", "dyn", "orc")}, dll={k: [] for k in ("fix", "dyn", "orc")}, beta={k: [] for k in ("fix", "dyn", "orc")},
               rmse={k: [] for k in ("fix", "dyn", "orc")}, phi={k: [] for k in ("fix", "dyn", "orc")},
               psi={k: [] for k in ("fix", "dyn", "orc")}, dse={k: [] for k in ("fix", "dyn", "orc")},
               werr_dyn=[], werr_fix=[], traj=[], lam_dyn=[], dsens={})
    P = Wd = R2 = None
    for rep in range(reps):
        Y, B, s, Wstar, P, Wd, R2 = simulate(scn, G, T, half, rng)
        Wdyn = dyn_weights(B, P, R2, kappa, delta, keep=True)
        Wfix = np.repeat(P[None], T, 0)
        for nm, Wt in (("fix", Wfix), ("dyn", Wdyn), ("orc", Wstar)):
            ph, ps, pred = gstar_fit_predict(Y, s, Wt, Ttr)
            err = (pred - Y[1:]) ** 2                       # (T-1,N), index t -> target t+1
            te = np.arange(Ttr, T - 1)
            res["rmse"][nm].append(np.sqrt(err[te].mean()))
            res["phi"][nm].append(ph); res["psi"][nm].append(ps)
            res["dse"][nm].append(err.mean(1))
            bb, pp = occ_fit_predict(B, s, Wt, Ttr)
            dl = logloss_day(pp, B[1:])
            res["dll"][nm].append(dl); res["ll"][nm].append(dl[te].mean()); res["beta"][nm].append(bb)
        # dynamic weight with (kappa, delta) chosen on a validation block, as in the application
        Tv = Ttr - 150
        best = None
        for kk in (3, 10, 30, 100):
            for dd in (0.97, 0.99, 1.0):
                Wc = dyn_weights(B, P, R2, kk, dd, keep=True)
                _, pp = occ_fit_predict(B, s, Wc, Tv)
                v = logloss_day(pp, B[1:])[np.arange(Tv, Ttr - 1)].mean()
                if best is None or v < best[0]: best = (v, kk, dd)
        Wc = dyn_weights(B, P, R2, best[1], best[2], keep=True)
        _, pp = occ_fit_predict(B, s, Wc, Ttr)
        res.setdefault("ll_tun", []).append(logloss_day(pp, B[1:])[te].mean())
        _, _, pr = gstar_fit_predict(Y, s, Wc, Ttr)
        res.setdefault("rmse_tun", []).append(np.sqrt(((pr - Y[1:]) ** 2)[te].mean()))
        res.setdefault("pick", []).append((best[1], best[2]))
        res["werr_dyn"].append(np.sqrt(((Wdyn - Wstar) ** 2).sum((1, 2))))
        res["werr_fix"].append(np.sqrt(((Wfix - Wstar) ** 2).sum((1, 2))))
        if keep_traj:
            tg = (G // 2) * G + G // 2
            res.setdefault("trow", []).append(Wdyn[:, tg, :].copy())          # weights into the target cell, every replication
            if len(res["traj"]) < 15:
                res["traj"].append(Wdyn.astype(np.float32))                   # full matrices only for a few replications
        if deltas:
            for d in deltas:
                Wd_ = dyn_weights(B, P, R2, kappa, d, keep=True)
                _, pp = occ_fit_predict(B, s, Wd_, Ttr)
                res["dsens"].setdefault(("d", d), []).append(logloss_day(pp, B[1:])[np.arange(Ttr, T - 1)].mean())
            for kk in (1, 3, 10, 30, 100):
                Wk = dyn_weights(B, P, R2, kk, delta, keep=True)
                _, pp = occ_fit_predict(B, s, Wk, Ttr)
                res["dsens"].setdefault(("k", kk), []).append(logloss_day(pp, B[1:])[np.arange(Ttr, T - 1)].mean())
    for k in ("rmse", "phi", "psi", "dse", "ll", "dll", "beta"):
        for m in res[k]:
            res[k][m] = np.array(res[k][m])
    res["ll_tun"] = np.array(res["ll_tun"]); res["rmse_tun"] = np.array(res["rmse_tun"])
    res["werr_dyn"] = np.array(res["werr_dyn"]); res["werr_fix"] = np.array(res["werr_fix"])
    return res


# ------------------------------------------------------------------ reference (population credit share) per regime
def reference_share(G, regime, T=60000, seed=7):
    rng = np.random.default_rng(seed)
    P, Wd, R2, _ = make_weights(G)
    N = G * G
    Wt = Wd if regime == "dry" else P
    sea = 1 if regime == "dry" else 0
    B = (rng.random(N) < 0.05).astype(float); Y = B.copy()
    n = np.zeros((N, N))
    for t in range(T):
        Bn, Yn = step(B, Y, Wt, sea, rng)
        n += trans(B, Bn, R2)
        B, Y = Bn, Yn
    return rownorm(n)


# ------------------------------------------------------------------ FIGURE 1: formation of the matrix (6x6 grid, one run)
def figure1():
    G = 6; N = G * G
    rng = np.random.default_rng(args.seed + 1)
    Y, B, s, Wstar, P, Wd, R2 = simulate("S2", G, 900, args.half, rng)
    kappa, delta = args.kappa, args.decay
    n = np.zeros((N, N)); Zs, Ns, Ws = [], [], []
    for t in range(len(B)):
        z = np.zeros((N, N))
        if t >= 1:
            z = trans(B[t - 1], B[t], R2)
            n = delta * n + z
        Zs.append(z); Ns.append(n.copy()); Ws.append((kappa * P + n) / (kappa + n.sum(1, keepdims=True)))
    # dates chosen relative to the season calendar: wet established, onset of dry, mid-dry, back to wet
    h = args.half
    dates = [h - 10, h + 5, 2 * h - 20, 2 * h + 20]
    # nearest day to each target date, in the same season, on which a few transitions occur
    dates = [min([u for u in range(d0 - 8, d0 + 12) if s[u] == s[d0]], key=lambda u: (Zs[u].sum() < 2, abs(u - d0))) for d0 in dates]
    labels = ["wet season\n(day %d)" % dates[0], "dry-season onset\n(day %d)" % dates[1],
              "mid dry season\n(day %d)" % dates[2], "back to wet\n(day %d)" % dates[3]]
    rows = [("$W^{*}(t)$ true", lambda t: Wstar[t], 0.6, "Blues"),
            ("$z_{ij}(t)$ today's transitions", lambda t: Zs[t], 1.0, "Greys"),
            ("$n_{ij}(t)$ decay-weighted counts", lambda t: Ns[t], None, "Oranges"),
            ("$W(t)$ dynamic Dirichlet", lambda t: Ws[t], 0.6, "Blues"),
            ("$P$ fixed (Queen)", lambda t: P, 0.6, "Blues"),
            ("$|W(t)-W^{*}(t)|$", lambda t: abs(Ws[t] - Wstar[t]), 0.4, "Reds"),
            ("$|P-W^{*}(t)|$", lambda t: abs(P - Wstar[t]), 0.4, "Reds")]
    fig, ax = plt.subplots(len(rows), 4, figsize=(10.5, 17), constrained_layout=True)
    nmax = max(Ns[t].max() for t in dates)
    for i, (nm, fn, vmax, cm) in enumerate(rows):
        for j, t in enumerate(dates):
            a = ax[i, j]
            v = vmax if vmax else nmax
            a.imshow(fn(t), cmap=cm, vmin=0, vmax=v, interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values(): sp.set_visible(False)
            if i == 0: a.set_title(labels[j], fontsize=9)
            if j == 0: a.set_ylabel(nm, fontsize=9)
    fig.suptitle("Formation of the weight matrix (6x6 grid, 36 cells; rows = target i, columns = source j)\n"
                 "evidence z(t) -> decay-weighted counts n(t) -> W(t) = (kappa P + n)/(kappa + N);  the fixed P never changes", fontsize=10)
    fig.savefig(os.path.join(args.out, "fig1_pembentukan_matriks.png")); plt.close(fig)

    # fig 1b : weights into one target cell on the grid
    inner = np.array([2 <= u // G <= G - 3 and 2 <= u % G <= G - 3 for u in range(N)])
    tgt = int(np.argmax(np.where(inner, Ns[dates[2]].sum(1), -1)))   # interior cell with the richest evidence in mid dry season
    fig, ax = plt.subplots(3, 4, figsize=(9.5, 7.2), constrained_layout=True)
    for i, (nm, fn) in enumerate([("true $W^{*}$", lambda t: Wstar[t]), ("dynamic $W(t)$", lambda t: Ws[t]), ("fixed $P$", lambda t: P)]):
        for j, t in enumerate(dates):
            a = ax[i, j]
            M = fn(t)[tgt].reshape(G, G)
            a.imshow(M, cmap="Blues", vmin=0, vmax=0.55)
            rr, cc = divmod(tgt, G)
            a.add_patch(plt.Rectangle((cc - .5, rr - .5), 1, 1, fill=False, ec="#c0392b", lw=2))
            for u in range(G):
                for v in range(G):
                    if M[u, v] > 0.005:
                        a.text(v, u, "%.2f" % M[u, v], ha="center", va="center", fontsize=6.5,
                               color="white" if M[u, v] > .3 else "black")
            a.set_xticks([]); a.set_yticks([])
            if i == 0: a.set_title(labels[j], fontsize=9)
            if j == 0: a.set_ylabel(nm)
    fig.suptitle("Weights into the target cell (red frame): which neighbours carry its weight", fontsize=10)
    fig.savefig(os.path.join(args.out, "fig1b_sel_target.png")); plt.close(fig)


# ------------------------------------------------------------------ Layer C: convergence of the GSTAR coefficients
def layerC(G, reps, Tgrid, seed):
    """Correctly specified GSTAR(1;1) for a fully observed intensity Y, with ignitions B generated by contagion through the same
    hidden W*(t). Coefficients (phi, psi) are estimated by OLS with the oracle, the fixed and two dynamic weights, on the first T days
    of one long path."""
    rng = np.random.default_rng(seed)
    P, Wd, R2, _ = make_weights(G); N = G * G
    half = args.half; Tmax = max(Tgrid); burn = 2 * half
    cfgs = [("oracle", None), ("fixed", None), ("dynamic (3, 0.99)", (3.0, 0.99)), ("dynamic (10, 1.0)", (10.0, 1.0))]
    est = {c[0]: np.zeros((reps, len(Tgrid), 2)) for c in cfgs}
    for rep in range(reps):
        sea = season(Tmax + burn, half)
        Wt = np.where(sea[:, None, None] == 1, Wd[None], P[None])
        B = np.zeros((Tmax + burn, N)); Y = np.zeros((Tmax + burn, N))
        B[0] = rng.random(N) < 0.05; Y[0] = rng.normal(0, 1, N)
        for t in range(Tmax + burn - 1):
            pinf = 1 - (1 - EPS[sea[t]]) * np.prod(1 - np.minimum(1.0, RHO * Wt[t]) * B[t][None, :], axis=1)
            p = np.where(B[t] == 1, STAY + (1 - STAY) * pinf, pinf)
            B[t + 1] = rng.random(N) < p
            Y[t + 1] = A0 + 0.1 * sea[t] + PHI * Y[t] + PSI * (Wt[t] @ Y[t]) + SIG * rng.normal(0, 1, N)
        B, Y, sea, Wt = B[burn:], Y[burn:], sea[burn:], Wt[burn:]
        weights = {"oracle": Wt, "fixed": np.repeat(P[None], Tmax, 0)}
        for nm, hp in cfgs[2:]:
            weights[nm] = dyn_weights(B, P, R2, hp[0], hp[1], keep=True)
        for nm in weights:
            for k, T in enumerate(Tgrid):
                ph, ps, _ = gstar_fit_predict(Y[:T], sea[:T], weights[nm][:T], T)
                est[nm][rep, k] = (ph, ps)
        del weights
    return est


# ------------------------------------------------------------------ main runs
t0 = time.time()
print("Figure 1 ...", flush=True)
figure1()

G = args.G
print("S1/S2 experiments (G=%d, T=%d, reps=%d) ..." % (G, args.T, args.reps), flush=True)
r1 = run_scenario("S1", G, args.reps, args.kappa, args.decay, args.seed + 10)
r2 = run_scenario("S2", G, args.reps, args.kappa, args.decay, args.seed + 20, keep_traj=True,
                  deltas=[0.90, 0.95, 0.97, 0.99, 1.0])
print("  done in %.0fs" % (time.time() - t0), flush=True)

T, half = args.T, args.half
Ttr = T // 2
P, Wd, R2, (rr, cc, drr, dcc) = make_weights(G)
sT = season(T, half)

# ---- summary table
rows = []
print("\n=== Test period, mean over %d replications" % args.reps)
for scn, r in (("S1 static", r1), ("S2 regime", r2)):
    print(scn)
    for nm, lab in (("fix", "Fixed (Queen)"), ("dyn", "Dynamic Dirichlet"), ("orc", "Oracle W*")):
        print("  %-18s occurrence log-loss %.5f | intensity RMSE %.4f | beta_exposure %.3f | psi %.3f"
              % (lab, r["ll"][nm].mean(), r["rmse"][nm].mean(), r["beta"][nm].mean(), r["psi"][nm].mean()))
        rows.append([scn, lab, r["ll"][nm].mean(), r["rmse"][nm].mean(), r["beta"][nm].mean(), r["psi"][nm].mean(),
                     100 * (r["ll"][nm] / r["ll"]["fix"] - 1).mean(), 100 * (r["rmse"][nm] / r["rmse"]["fix"] - 1).mean()])
    print("  %-18s occurrence log-loss %.5f | intensity RMSE %.4f   (chosen on validation; modal pick %s)"
          % ("Dynamic, tuned", r["ll_tun"].mean(), r["rmse_tun"].mean(), max(set(r["pick"]), key=r["pick"].count)))
    rows.append([scn, "Dynamic, tuned", r["ll_tun"].mean(), r["rmse_tun"].mean(), np.nan, np.nan,
                 100 * (r["ll_tun"] / r["ll"]["fix"] - 1).mean(), 100 * (r["rmse_tun"] / r["rmse"]["fix"] - 1).mean()])
    print("  tuned dynamic vs fixed: log-loss %+.2f%% (better in %.0f%% of replications)"
          % (100 * (r["ll_tun"] / r["ll"]["fix"] - 1).mean(), 100 * (r["ll_tun"] < r["ll"]["fix"]).mean()))
    d = r["ll"]["dyn"] - r["ll"]["fix"]; e = r["rmse"]["dyn"] - r["rmse"]["fix"]
    print("  dynamic vs fixed: log-loss %+.2f%% (better in %.0f%% of replications); RMSE %+.2f%% (better in %.0f%%)"
          % (100 * (r["ll"]["dyn"] / r["ll"]["fix"] - 1).mean(), 100 * (d < 0).mean(),
             100 * (r["rmse"]["dyn"] / r["rmse"]["fix"] - 1).mean(), 100 * (e < 0).mean()))
with open(os.path.join(args.out, "tabel_ringkasan.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["scenario", "weight", "logloss", "rmse", "beta_exposure", "psi_hat", "logloss_vs_fixed_pct", "rmse_vs_fixed_pct"]); w.writerows(rows)

# ---- arrays for the panel figures (figuras_panel.py draws them)
print("Collecting results ...", flush=True)
tgt = (G // 2) * G + G // 2
def edge(dr_, dc_):
    return np.where((drr[tgt] == dr_) & (dcc[tgt] == dc_))[0][0]
j2 = edge(0, -2)                                           # link two cells west of the central cell (absent in Queen)
refw = reference_share(G, "wet"); refd = reference_share(G, "dry")
trow = np.array(r2["trow"]); traj = np.array(r2["traj"])
Wstar2 = np.where(sT[:, None, None] == 1, Wd[None], P[None])
sub = np.arange(0, T, 3)
ld = np.array([[lam2(traj[r, t]) for t in sub] for r in range(min(15, traj.shape[0]))])
dk = sorted(k for k in r2["dsens"] if k[0] == "d"); kk_ = sorted(k for k in r2["dsens"] if k[0] == "k")

# ---- Layer A: weight convergence from exact multinomial counts
RA = 30 if args.quick else 100
Tgrid = [100, 200, 400, 800, 1600, 3200]
Pg, Wdg, R2g, _ = make_weights(6)
Ng = 36
theta = Wdg                                   # true multinomial probabilities (dry regime)
rate = 0.30                                   # probability that row i records one credit on a day
rngA = np.random.default_rng(args.seed + 5)
cum = np.cumsum(theta, 1)
cfg = [("delta=1, kappa=3", 1.0, 3.0), ("delta=1, kappa=0 (raw shares)", 1.0, 0.0),
       ("delta=0.99, kappa=3", 0.99, 3.0), ("delta=0.97, kappa=3", 0.97, 3.0), ("delta=0.90, kappa=3", 0.90, 3.0)]
nn = [np.zeros((RA, Ng, Ng)) for _ in cfg]
errA = np.zeros((len(cfg), len(Tgrid)))
for t in range(1, max(Tgrid) + 1):
    ev = rngA.random((RA, Ng)) < rate
    u = rngA.random((RA, Ng, 1))
    jj = (u > cum[None]).sum(-1).clip(0, Ng - 1)            # credited neighbour
    z = np.zeros((RA, Ng, Ng)); ri, ci = np.where(ev)
    z[ri, ci, jj[ri, ci]] = 1.0
    for k, (_, d, kap) in enumerate(cfg):
        nn[k] = d * nn[k] + z
        if t in Tgrid:
            Nk = nn[k].sum(2, keepdims=True)
            W = (kap * Pg[None] + nn[k]) / np.maximum(kap + Nk, 1e-12)
            errA[k, Tgrid.index(t)] = np.sqrt(((W - theta[None]) ** 2).sum((1, 2)) / Ng).mean()
print("Weight convergence: row RMS error at T =", Tgrid)
for k, (lab, d, kap) in enumerate(cfg):
    print("  %-32s" % lab, np.round(errA[k], 4))

# ---- coefficient recovery (correctly specified GSTAR)
Tc = [300, 600, 1200, 2400, 4800, 9600]
est = None
if not args.skip_c:
    print("\nCoefficient recovery ...", flush=True)
    RC = 20 if args.quick else 100
    est = layerC(G, RC, Tc, args.seed + 30)
    truth = np.array([PHI, PSI])
    print("%-20s %6s %9s %9s %9s %9s" % ("weight", "T", "phi", "psi", "rmse phi", "rmse psi"))
    rows_c = []
    for nm, e in est.items():
        rm = np.sqrt(((e - truth) ** 2).mean(axis=0))
        for k, Tk in enumerate(Tc):
            rows_c.append([nm, Tk, e[:, k, 0].mean(), e[:, k, 1].mean(), rm[k, 0], rm[k, 1]])
            print("%-20s %6d %9.4f %9.4f %9.4f %9.4f" % tuple(rows_c[-1]))
    with open(os.path.join(args.out, "tabel_konvergensi_parameter.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["weight", "T", "phi_mean", "psi_mean", "phi_rmse", "psi_rmse"]); w.writerows(rows_c)

pack = dict(T=T, half=half, Ttr=Ttr, Tgrid=np.array(Tgrid), errA=errA, cfg=np.array([c[0] for c in cfg]),
            Tc=np.array(Tc), truth=np.array([PHI, PSI]),
            link_q=trow[:, :, j2].astype(np.float32), link_star=Wstar2[:, tgt, j2], link_P=np.full(T, P[tgt, j2]),
            link_ref=np.where(sT == 1, refd[tgt, j2], refw[tgt, j2]),
            werr_dyn=r2["werr_dyn"], werr_fix=r2["werr_fix"],
            dll_fix=r2["dll"]["fix"], dll_dyn=r2["dll"]["dyn"], dll_orc=r2["dll"]["orc"],
            lam_sub=sub, lam_dyn=ld, lam_star=np.array([lam2(Wstar2[t]) for t in range(T)]), lam_P=lam2(P),
            d_val=np.array([k[1] for k in dk]), d_ll=np.array([np.mean(r2["dsens"][k]) for k in dk]),
            k_val=np.array([k[1] for k in kk_]), k_ll=np.array([np.mean(r2["dsens"][k]) for k in kk_]),
            ll_fix=r2["ll"]["fix"].mean(), ll_orc=r2["ll"]["orc"].mean(),
            kappa=args.kappa, decay=args.decay, strength=args.strength)
if est is not None:
    for nm, e in est.items():
        pack["est_" + nm.split(" ")[0] + ("_" + nm.split(" ")[1].strip("(,") if nm.startswith("dynamic") else "")] = e
np.savez_compressed(os.path.join(args.out, "hasil.npz"), **pack)
print("\nAll done in %.0fs. Results in %s/hasil.npz; draw the panels with: python3 figuras_panel.py --out %s" % (time.time() - t0, args.out, args.out))
print("\nSensitivity (occurrence log-loss, S2): fixed %.5f oracle %.5f" % (r2["ll"]["fix"].mean(), r2["ll"]["orc"].mean()))
for k in sorted(r2["dsens"]): print("  ", k, round(float(np.mean(r2["dsens"][k])), 5))
