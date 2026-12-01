#!/usr/bin/env python3
"""Compact figure for the simulation study: (a) weight convergence, (b) a link that changes with the regime, (c) coefficient error."""
import argparse, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="sim_out"); a_, _ = ap.parse_known_args()
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
C = dict(star="#111111", dyn="#c0392b", fix="#2c6fbb", orc="#2e8b57", ref="#888888", dry="#f3e3c3")
Z = np.load(os.path.join(a_.out, "hasil.npz"), allow_pickle=True)
T, half = int(Z["T"]), int(Z["half"]); tt = np.arange(T)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
Tg, errA, cfg = Z["Tgrid"], Z["errA"], [str(x) for x in Z["cfg"]]
cols = [C["dyn"], "#999999", "#e08a1e", "#8e44ad", C["fix"]]
nice = lambda s: s.replace("delta", "$\\delta$").replace("kappa", "$\\kappa$")
for k in (0, 2, 3, 4):
    ax[0].loglog(Tg, errA[k], "o-", color=cols[k], label=nice(cfg[k]), lw=1.3, ms=4)
ax[0].loglog(Tg, errA[0][0] * (Tg / Tg[0]) ** -0.5, "k:", lw=1, label="slope $-1/2$")
ax[0].set_xlabel("number of days $T$"); ax[0].set_ylabel("error of the weight row"); ax[0].legend(fontsize=7, frameon=False)
ax[0].set_title("(a) Weight convergence", fontsize=9, loc="left")
q = Z["link_q"]; b = ax[1]
for st in range(0, T, 2 * half): b.axvspan(st + half, st + 2 * half, color=C["dry"], alpha=.45, lw=0)
b.fill_between(tt, np.quantile(q, .05, 0), np.quantile(q, .95, 0), color=C["dyn"], alpha=.2, lw=0)
b.plot(tt, q.mean(0), color=C["dyn"], lw=1.4, label="dynamic $W_{ij}(t)$")
b.plot(tt, Z["link_star"], color=C["star"], lw=1.6, label="true $W^{*}_{ij}(t)$")
b.plot(tt, Z["link_P"], color=C["fix"], lw=1.4, label="fixed $P_{ij}$")
b.set_ylim(-0.01, 0.42); b.set_xlim(0, T); b.set_xlabel("day $t$"); b.set_ylabel("weight"); b.legend(fontsize=7, frameon=False, ncol=3, loc="upper center")
b.set_title("(b) Link two cells west, regime change", fontsize=9, loc="left")
Tc, truth = Z["Tc"], Z["truth"]
for key, lab, col, mk in (("est_oracle", "oracle $W^{*}$", C["orc"], "^"), ("est_fixed", "fixed $P$", C["fix"], "s"), ("est_dynamic_3", "dynamic ($\\kappa=3,\\delta=0.99$)", "#e08a1e", "o")):
    rm = np.sqrt(((Z[key] - truth) ** 2).mean(0)); ax[2].loglog(Tc, np.sqrt((rm ** 2).sum(1)), marker=mk, color=col, label=lab, lw=1.3, ms=4)
ax[2].set_xlabel("number of days $T$"); ax[2].set_ylabel("RMSE of $(\\hat\\phi,\\hat\\psi)$"); ax[2].legend(fontsize=7, frameon=False)
ax[2].set_title("(c) Coefficient error, strong change", fontsize=9, loc="left")
fig.savefig(os.path.join(a_.out, "fig_S_ringkas.png"))
