"""Surface-code study of the two reset archetypes (input-resolved, with |f>-state ZZ errors).

S1  logical error per round vs reset duration tau, d = 3 and 5, Z and X memory (passive reset)
S2  |f>-state ZZ shift sweep at each archetype's best tau, for passive and f-mediated
    resets: where does the fast reset (low dwell time in |f>) win?
S3  error-suppression factor Lambda = eps(d=3) / eps(d=5) at the best tau
Outputs: figures/fig_surface.png, analysis/surface_results.json, printed summary
"""
import os, sys, json
from dataclasses import replace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from surface_sim import SCParams, simulate
from reset_models import archetypes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, MUTED = "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})

SHOTS = {3: int(os.environ.get("SHOTS3", 30000)), 5: int(os.environ.get("SHOTS5", 30000))}
ROUNDS = 15
TAUS = [20, 30, 45, 60, 80, 100, 130, 180]
DZ = [0.0, 0.3, 1.0, 2.0, 3.0, 4.5, 6.0]


def eps(d, basis, seed=5, **kw):
    p = SCParams(d=d, rounds=ROUNDS, basis=basis, **kw)
    return simulate(p, SHOTS[d], rng=seed)[1]


def eps_avg(d, **kw):
    ez, ex = eps(d, "Z", **kw), eps(d, "X", **kw)
    return 0.5 * (ez + ex), ez, ex


def main():
    arch = archetypes()
    res = {"taus": TAUS, "dz": DZ, "S1": {}, "S2": {}, "S3": {}}
    ideal = {d: eps_avg(d, tau_ns=0.0)[0] for d in (3, 5)}
    res["ideal"] = ideal
    print(f"ideal instantaneous reset: eps(d=3)={ideal[3]:.2e}  eps(d=5)={ideal[5]:.2e}  "
          f"Lambda={ideal[3]/ideal[5]:.2f}")
    print("S1  (avg of Z/X memory)")
    best = {}
    for m in arch:
        res["S1"][m.name] = {}
        for d in (3, 5):
            vals = [eps_avg(d, **m.sc_kwargs(t))[0] for t in TAUS]
            res["S1"][m.name][d] = vals
        k = int(np.argmin(res["S1"][m.name][5]))
        best[m.name] = TAUS[k]
        e3, e5 = res["S1"][m.name][3][k], res["S1"][m.name][5][k]
        res["S3"][m.name] = dict(tau=TAUS[k], eps3=e3, eps5=e5, Lambda=e3 / e5)
        print(f"  {m.name:26s} best tau={TAUS[k]:3d} ns  eps(d=5)={e5:.2e}  eps(d=3)={e3:.2e}  "
              f"Lambda={e3/e5:.2f}")
    print("S2  ZZ sweep at d=5 (avg / X-memory)")
    for mode in ("passive", "f-mediated"):
        res["S2"][mode] = {}
        for m in arch:
            rows = [eps_avg(5, **m.sc_kwargs(best[m.name], dzeta_MHz=dz, mode=mode)) for dz in DZ]
            res["S2"][mode][m.name] = [list(r) for r in rows]
            print(f"  {mode:10s} {m.name:26s} " + " ".join(f"{r[0]:.2e}" for r in rows))
        a0, a1 = [np.array([r[0] for r in res["S2"][mode][m.name]]) for m in arch]
        diff = np.log(a0) - np.log(a1)          # >0 : chain-free worse
        cross = None
        for i in range(1, len(DZ)):
            if diff[i - 1] <= 0 < diff[i]:
                f = -diff[i - 1] / (diff[i] - diff[i - 1])
                lo = max(DZ[i - 1], 0.03)
                cross = float(10 ** (np.log10(lo) + f * (np.log10(DZ[i]) - np.log10(lo))))
        res["S2"][mode]["crossover_MHz"] = cross
        print(f"  {mode}: crossover |f>-state ZZ shift dzeta*/2pi = "
              f"{'none in range' if cross is None else f'{cross:.2f} MHz'}")
    json.dump(res, open(os.path.join(ROOT, "analysis", "surface_results.json"), "w"), indent=1)
    plot(res, arch)


def plot(res, arch):
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3), constrained_layout=True)
    for m in arch:
        for d, lw, alpha in ((5, 2, 1.0), (3, 1.2, 0.55)):
            v = res["S1"][m.name][d] if d in res["S1"][m.name] else res["S1"][m.name][str(d)]
            ax[0].semilogy(TAUS, v, color=m.color, ls=m.ls, marker=m.marker, ms=4.5, lw=lw, alpha=alpha)
            ax[0].text(TAUS[-1] + 4, v[-1], f"{m.name.split(' (')[0]}, d={d}", fontsize=7.5,
                       color=INK, va="center")
    ideal = res["ideal"]
    for d in (3, 5):
        y = ideal[d] if d in ideal else ideal[str(d)]
        ax[0].axhline(y, color=MUTED, lw=0.9, ls="-.")
        ax[0].text(22, y * (0.88 if d == 3 else 1.04), f"ideal reset, d={d}", fontsize=7.5,
                   color=MUTED, va="top" if d == 3 else "bottom")
    ax[0].set_xlim(15, 250)
    ax[0].set_xlabel("reset duration $\\tau$ (ns)")
    ax[0].set_ylabel("logical error / round (avg Z,X memory)")
    ax[0].set_title("(a) surface code, passive reset", loc="left", fontsize=9)
    x = np.array(DZ); x[0] = 0.04
    for m in arch:
        for mode, ls in (("f-mediated", "-"), ("passive", ":")):
            y = [r[0] for r in res["S2"][mode][m.name]]
            ax[1].loglog(x, y, color=m.color, ls=ls, marker=m.marker, ms=4.5)
            ax[1].text(x[-1] * 1.08, y[-1], f"{m.name.split(' (')[0]}, {mode}", fontsize=7.5,
                       color=INK, va="center")
    ax[1].set_xlim(0.03, 12)
    ax[1].set_xlabel("$|f\\rangle$-state ZZ shift $\\delta\\zeta/2\\pi$ (MHz; leftmost = 0)")
    ax[1].set_ylabel("logical error / round, d=5")
    ax[1].set_title("(b) leakage-conditioned phase errors", loc="left", fontsize=9)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "fig_surface.png"), dpi=200)


if __name__ == "__main__":
    if "replot" in sys.argv:
        r = json.load(open(os.path.join(ROOT, "analysis", "surface_results.json")))
        plot(r, archetypes())
    else:
        main()
