#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Panel figures for the simulation study, drawn from the results saved by simulasi_dirichlet.py.

  fig_A_dinamika.png     how the weight moves and what it does to the forecast (5 panels)
  fig_B_konvergensi.png  convergence of the weight and of the GSTAR coefficients (3 panels)
  fig_C_kekuatan.png     strength of the regime change, and sensitivity to delta and kappa (4 panels)

Usage:  python3 figuras_panel.py --out sim_out --weak sim_k025 --moderate sim_k050
        (--weak / --moderate are the output folders of runs with --strength 0.25 and 0.5;
         the folder given by --out is the full-strength run.)
"""
import argparse, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="sim_out")
ap.add_argument("--weak", default="sim_k025")
ap.add_argument("--moderate", default="sim_k050")
args, _ = ap.parse_known_args()

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 200})
C = dict(star="#111111", dyn="#c0392b", fix="#2c6fbb", orc="#2e8b57", ref="#888888", dry="#f3e3c3")
Z = np.load(os.path.join(args.out, "hasil.npz"), allow_pickle=True)
T, half, Ttr = int(Z["T"]), int(Z["half"]), int(Z["Ttr"])
tt = np.arange(T)


def shade(a, test=True):
    for st in range(0, T, 2 * half):
        a.axvspan(st + half, st + 2 * half, color=C["dry"], alpha=.45, lw=0, zorder=0)
    if test:
        a.axvline(Ttr, color="k", lw=.6, ls=":")


def title(a, s):
    a.set_title(s, fontsize=9, loc="left")


# ------------------------------------------------------------------ figure A: dynamics and effect
fig = plt.figure(figsize=(10.5, 9.5), constrained_layout=True)
gs = fig.add_gridspec(3, 2)
a = fig.add_subplot(gs[0, :])
q = Z["link_q"]
a.fill_between(tt, np.quantile(q, .05, 0), np.quantile(q, .95, 0), color=C["dyn"], alpha=.2, lw=0)
a.plot(tt, q.mean(0), color=C["dyn"], lw=1.4, label="dynamic $W_{ij}(t)$ (mean, 90% band)")
a.plot(tt, Z["link_star"], color=C["star"], lw=1.6, label="true $W^{*}_{ij}(t)$")
a.plot(tt, Z["link_ref"], color=C["ref"], lw=1.2, ls="--", label="limit of the counts (share of ignition credits)")
a.plot(tt, Z["link_P"], color=C["fix"], lw=1.4, label="fixed $P_{ij}$")
shade(a); a.set_xlim(0, T); a.set_ylabel("weight"); a.set_xlabel("day $t$")
a.set_ylim(-0.01, 0.40); a.legend(fontsize=7.5, frameon=False, ncol=4, loc="upper center", columnspacing=1.0, handlelength=1.5)
title(a, "(a) The link two cells west of a central cell: absent in Queen, active in the dry season")

b = fig.add_subplot(gs[1, 0])
b.plot(tt, Z["werr_dyn"].mean(0), color=C["dyn"], label="dynamic")
b.plot(tt, Z["werr_fix"].mean(0), color=C["fix"], label="fixed $P$")
shade(b); b.set_xlim(0, T); b.set_xlabel("day $t$"); b.set_ylabel("$\\|W-W^{*}\\|_F$"); b.legend(fontsize=7.5, frameon=False)
title(b, "(b) Error of the weight")

c = fig.add_subplot(gs[1, 1])
ls_, ld = Z["lam_sub"], Z["lam_dyn"]
c.fill_between(ls_, np.quantile(ld, .05, 0), np.quantile(ld, .95, 0), color=C["dyn"], alpha=.2, lw=0)
c.plot(ls_, ld.mean(0), color=C["dyn"], label="dynamic")
c.plot(tt, Z["lam_star"], color=C["star"], label="true")
c.axhline(float(Z["lam_P"]), color=C["fix"], label="Queen")
shade(c); c.set_xlim(0, T); c.set_xlabel("day $t$"); c.set_ylabel("$\\lambda_2(t)$"); c.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper right")
title(c, "(c) Algebraic connectivity")

d = fig.add_subplot(gs[2, 0])
te = np.arange(Ttr, T - 1)
for key, col, lab in (("dll_fix", C["fix"], "fixed $P$"), ("dll_dyn", C["dyn"], "dynamic")):
    y = (Z[key] - Z["dll_orc"]).mean(0)[te]
    d.plot(te + 1, np.convolve(y, np.ones(7) / 7, mode="same"), color=col, label=lab, lw=1.3)
d.axhline(0, color=C["orc"], lw=1.2, label="oracle")
shade(d, test=False); d.set_xlim(Ttr, T); d.set_xlabel("day $t$ (test period)"); d.set_ylabel("log-loss above oracle")
d.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper left")
title(d, "(d) Forecast error, 7-day mean")

e = fig.add_subplot(gs[2, 1])


def binned(x, y, nb=8):
    qq = np.quantile(x, np.linspace(0, 1, nb + 1)); idx = np.clip(np.digitize(x, qq[1:-1]), 0, nb - 1)
    ok = [k for k in range(nb) if (idx == k).any()]
    return np.array([x[idx == k].mean() for k in ok]), np.array([y[idx == k].mean() for k in ok])


for wk, key, col, mk, lab in (("werr_dyn", "dll_dyn", C["dyn"], "o", "dynamic"), ("werr_fix", "dll_fix", C["fix"], "s", "fixed $P$")):
    x = Z[wk][:, te]; y = (Z[key] - Z["dll_orc"])[:, te]
    bx, by = binned(x.ravel(), y.ravel()); e.plot(bx, by, marker=mk, color=col, label=lab)
e.set_xlabel("$\\|W-W^{*}\\|_F$ on the day"); e.set_ylabel("log-loss above oracle"); e.legend(fontsize=7.5, frameon=False)
title(e, "(e) Weight error carries into the forecast")
fig.savefig(os.path.join(args.out, "fig_A_dinamika.png")); plt.close(fig)

# ------------------------------------------------------------------ figure B: convergence
Tg, errA, cfg = Z["Tgrid"], Z["errA"], [str(x) for x in Z["cfg"]]
Tc, truth = Z["Tc"], Z["truth"]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
cols = [C["dyn"], "#999999", "#e08a1e", "#8e44ad", C["fix"]]
nice = lambda s: s.replace("delta", "$\\delta$").replace("kappa", "$\\kappa$")
for k, lab in enumerate(cfg):
    ax[0].loglog(Tg, errA[k], "o-", color=cols[k], label=nice(lab), lw=1.3, ms=4)
ax[0].loglog(Tg, errA[0][0] * (Tg / Tg[0]) ** -0.5, "k:", lw=1, label="slope $-1/2$")
ax[0].set_xlabel("number of days $T$"); ax[0].set_ylabel("error of the weight row")
ax[0].legend(fontsize=7, frameon=False); title(ax[0], "(a) Weight, exact multinomial counts")

if "est_oracle" in Z.files:
    names = [("est_oracle", "oracle $W^{*}$", C["orc"], "^"), ("est_fixed", "fixed $P$", C["fix"], "s"),
             ("est_dynamic_3", "dynamic ($\\kappa=3,\\delta=0.99$)", "#e08a1e", "o"), ("est_dynamic_10", "dynamic ($\\kappa=10,\\delta=1$)", C["dyn"], "D")]
    r0 = None
    for key, lab, col, mk in names:
        e_ = Z[key]
        rm = np.sqrt(((e_ - truth) ** 2).mean(axis=0))
        tot = np.sqrt((rm ** 2).sum(1))
        if r0 is None: r0 = tot[0]
        ax[1].loglog(Tc, tot, marker=mk, color=col, label=lab, lw=1.3, ms=4)
        ax[2].plot(Tc, e_[:, :, 1].mean(0), marker=mk, color=col, lw=1.3, ms=4)
    ax[1].loglog(Tc, r0 * (Tc / Tc[0]) ** -0.5, "k:", lw=1, label="slope $-1/2$")
    ax[1].set_xlabel("number of days $T$"); ax[1].set_ylabel("RMSE of $(\\hat\\phi,\\hat\\psi)$"); ax[1].legend(fontsize=7, frameon=False)
    title(ax[1], "(b) Coefficients of the GSTAR")
    ax[2].axhline(truth[1], color="k", ls="--", lw=1); ax[2].set_xscale("log")
    ax[2].set_xlabel("number of days $T$"); ax[2].set_ylabel("mean $\\hat\\psi$ (true %.2f)" % truth[1])
    title(ax[2], "(c) Spatial coefficient")
fig.savefig(os.path.join(args.out, "fig_B_konvergensi.png")); plt.close(fig)


# ------------------------------------------------------------------ figure C: strength and sensitivity
def read(d):
    out = {}
    for r in csv.DictReader(open(os.path.join(d, "tabel_ringkasan.csv"))):
        out[(r["scenario"], r["weight"])] = (float(r["logloss_vs_fixed_pct"]), float(r["rmse_vs_fixed_pct"]))
    return out


R = {"weak": read(args.weak), "moderate": read(args.moderate), "strong": read(args.out)}
names = [("Dynamic Dirichlet", "fixed $\\kappa=3,\\delta=0.99$", "#e08a1e", "o"), ("Dynamic, tuned", "tuned on validation", C["dyn"], "s"), ("Oracle W*", "oracle $W^{*}$", C["orc"], "^")]
xl = ["static", "weak\n$a=0.25$", "moderate\n$a=0.5$", "strong\n$a=1$"]
fig, ax = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
for j, (idx, t) in enumerate([(0, "(a) Occurrence log-loss"), (1, "(b) Intensity RMSE")]):
    a = ax[0, j]
    for key, lab, col, mk in names:
        y = [R["weak"][("S1 static", key)][idx]] + [R[n][("S2 regime", key)][idx] for n in ("weak", "moderate", "strong")]
        a.plot(range(4), y, marker=mk, color=col, label=lab, lw=1.4)
    a.axhline(0, color=C["fix"], ls="--", lw=1.2, label="fixed $P$ (= 0)")
    a.set_xticks(range(4)); a.set_xticklabels(xl, fontsize=8); a.set_ylabel("change vs. fixed weight (%)"); title(a, t)
ax[0, 0].legend(fontsize=7.5, frameon=False)
a = ax[1, 0]
a.plot(Z["d_val"], Z["d_ll"], "o-", color=C["dyn"], label="dynamic")
a.axhline(float(Z["ll_fix"]), color=C["fix"], ls="--", label="fixed $P$"); a.axhline(float(Z["ll_orc"]), color=C["orc"], ls="--", label="oracle")
a.set_xlabel("decay factor $\\delta$"); a.set_ylabel("test log-loss"); a.legend(fontsize=7.5, frameon=False)
title(a, "(c) Sensitivity to $\\delta$ ($\\kappa=%g$, strong change)" % float(Z["kappa"]))
a = ax[1, 1]
a.semilogx(Z["k_val"], Z["k_ll"], "o-", color=C["dyn"], label="dynamic")
a.axhline(float(Z["ll_fix"]), color=C["fix"], ls="--", label="fixed $P$"); a.axhline(float(Z["ll_orc"]), color=C["orc"], ls="--", label="oracle")
a.set_xlabel("prior strength $\\kappa$"); a.set_ylabel("test log-loss"); a.legend(fontsize=7.5, frameon=False)
title(a, "(d) Sensitivity to $\\kappa$ ($\\delta=%g$)" % float(Z["decay"]))
fig.savefig(os.path.join(args.out, "fig_C_kekuatan.png")); plt.close(fig)
print("figures written to", args.out)
