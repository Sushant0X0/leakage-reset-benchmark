"""Publication figures for the manuscript (vector PDF + PNG), built from the saved results.

fig1_model.pdf      (a) schematic of the multi-mode dissipative reset, (b) P_f(t) from an |f>
                    input, (c) P_e(t) from an |e> input, for the two calibrated archetypes
fig2_surface.pdf    (a) logical error vs reset duration, (b) |f>-state ZZ sweep, d = 5
fig3_crossover.pdf  (a) collapse u - u0 vs p_Z (one code constant), (b) dz* vs t_ef: formula
                    vs simulation, with the d = 3 and d = 7 points
fig4_device.pdf     (a) switchable Purcell lifetime, (b) |f>-input trajectory, (c) logical
                    error vs hold time for three bath occupations
Inputs: surface_results.json, tef_results.json, crossover_results.json, d7_results.json,
        device_results.json
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

sys.path.insert(0, os.path.dirname(__file__))
from minimal_model import populations, calibrate, biexp_fit_chain, ABLATION
from reset_models import archetypes, _pZ

A = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(A), "figures", "paper")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, GREEN, GREY, INK = "#0072B2", "#D55E00", "#009E73", "#7a7a7a", "#1a1a1a"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4,
    "lines.markersize": 4, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False})
W2 = 7.0   # two-column width (inches)


def load(name):
    return json.load(open(os.path.join(A, name)))


def g(d, k):
    """json dicts may have int or str keys"""
    return d[k] if k in d else d[str(k)]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)


def panel(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontweight="bold", va="bottom", ha="right")


# ---------------------------------------------------------------- figure 1
def fig1():
    fig = plt.figure(figsize=(W2, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], wspace=0.42)
    ax0 = fig.add_subplot(gs[0]); ax0.set_axis_off(); ax0.set_xlim(0, 10.2); ax0.set_ylim(0.6, 5.9)
    ax0.set_aspect("equal")
    # transmon
    ax0.add_patch(FancyBboxPatch((0.2, 2.2), 1.6, 1.6, boxstyle="round,pad=0.05", fc="#e8f1f8", ec=BLUE))
    for k, y in enumerate((2.55, 3.0, 3.45)):
        ax0.plot([0.45, 1.3], [y, y], color=BLUE, lw=1)
        ax0.text(1.42, y, "gef"[k], fontsize=6.5, va="center", color=BLUE)
    ax0.text(1.0, 4.05, "transmon\n" r"$\omega_q(t)$", ha="center", va="bottom", fontsize=7.5)
    # chain
    xs = [3.0, 4.4, 5.8, 7.2]
    for i, x in enumerate(xs):
        ax0.add_patch(Circle((x, 3.0), 0.42, fc="#fbe9e0", ec=ORANGE))
        ax0.text(x, 3.0, f"$a_{i+1}$", ha="center", va="center", fontsize=7.5)
    ax0.plot([1.85, 2.58], [3.0, 3.0], color=INK, lw=0.8); ax0.text(2.2, 3.55, "$g$", ha="center", fontsize=7.5)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        ax0.plot([x0 + 0.42, x1 - 0.42], [3.0, 3.0], color=INK, lw=0.8)
        ax0.text(0.5 * (x0 + x1), 3.55, "$J$", ha="center", fontsize=7.5)
    ax0.text(5.1, 2.25, "coupled-mode chain", ha="center", va="top", fontsize=7.5)
    # bath
    ax0.annotate("", xy=(8.9, 3.0), xytext=(7.65, 3.0),
                 arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9))
    ax0.text(8.3, 3.55, r"$\kappa$", ha="center", fontsize=7.5)
    ax0.add_patch(FancyBboxPatch((8.9, 2.4), 1.0, 1.2, boxstyle="round,pad=0.05", fc="#f2f2f2", ec=GREY))
    ax0.text(9.4, 3.0, r"bath" "\n" r"$\bar n$", ha="center", va="center", fontsize=7)
    ax0.text(0.0, 1.0, "(a)", transform=ax0.transAxes, fontweight="bold", va="bottom", ha="left")
    # trajectories
    cal = calibrate()
    (Ab, t1, t2), _ = biexp_fit_chain()
    t = np.linspace(0, 120, 1201)
    Pf_free = np.exp(-t / ABLATION["chain-free"]["Lf"]) + ABLATION["chain-free"]["Pf_final"]
    Pf_chain = Ab * np.exp(-t / t1) + (1 - Ab) * np.exp(-t / t2) + ABLATION["chain"]["Pf_final"]
    ax1 = fig.add_subplot(gs[1])
    ax1.semilogy(t, Pf_free, color=BLUE, label="chain-free")
    ax1.semilogy(t, Pf_chain, color=ORANGE, ls="--", label="chain")
    ax1.set_ylim(1e-8, 1.5); ax1.set_xlim(0, 120)
    ax1.set_xlabel("time (ns)"); ax1.set_ylabel(r"$P_f$ from an $|f\rangle$ input")
    ax1.text(60, 2e-2, r"$\mathcal{L}_f=8.56$ ns", color=BLUE, fontsize=7)
    ax1.text(3, 1.5e-5, r"$\mathcal{L}_f=0.78$ ns", color=ORANGE, fontsize=7)
    ax1.legend(loc="lower left", handlelength=1.8, fontsize=7)
    panel(ax1, "(b)")
    ax2 = fig.add_subplot(gs[2])
    for key, col, ls, gk in (("chain-free", BLUE, "-", "g_Lf"), ("chain", ORANGE, "--", "g_ts3")):
        P = populations(cal[key][gk], cal[key]["n"], t, (0.0, 1.0, 0.0))
        ax2.semilogy(t, np.maximum(P[:, 1], 1e-9), color=col, ls=ls)
    ax2.set_ylim(1e-4, 1.5); ax2.set_xlim(0, 120)
    ax2.set_xlabel("time (ns)"); ax2.set_ylabel(r"$P_e$ from an $|e\rangle$ input")
    ax2.text(2, 2.2e-3, r"floor $\simeq\bar n_{\rm eff}=0.027$", color=ORANGE, fontsize=7)
    panel(ax2, "(c)")
    save(fig, "fig1_model")


# ---------------------------------------------------------------- figure 2
def fig2():
    sr = load("surface_results.json")
    arch = archetypes()
    taus = sr["taus"]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw=dict(wspace=0.32))
    cols = {arch[0].name: BLUE, arch[1].name: ORANGE}
    lss = {arch[0].name: "-", arch[1].name: "--"}
    mks = {arch[0].name: "o", arch[1].name: "s"}
    for m in arch:
        for d, alpha, fill in ((3, 0.55, "none"), (5, 1.0, None)):
            v = g(sr["S1"][m.name], d)
            ax[0].semilogy(taus, v, color=cols[m.name], ls=lss[m.name], marker=mks[m.name],
                           alpha=alpha, mfc=fill if fill else cols[m.name])
    for d in (3, 5):
        ax[0].axhline(g(sr["ideal"], d), color=GREY, lw=0.8, ls=":")
        ax[0].text(taus[-1], g(sr["ideal"], d) * 0.94, f"ideal, $d={d}$", color=GREY, fontsize=6.5,
                   ha="right", va="top")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=BLUE, marker="o", label="chain-free"),
         Line2D([], [], color=ORANGE, ls="--", marker="s", label="chain"),
         Line2D([], [], color=INK, marker="o", mfc="none", alpha=0.55, label="$d=3$ (open)"),
         Line2D([], [], color=INK, marker="o", label="$d=5$ (filled)")]
    ax[0].set_ylim(2.2e-3, 2.6e-2)
    ax[0].legend(handles=h, loc="upper center", ncol=2, fontsize=6.5, columnspacing=1.0)
    ax[0].set_xlabel(r"reset duration $\tau$ (ns)")
    ax[0].set_ylabel(r"logical error per round $\varepsilon_L$")
    panel(ax[0], "(a)")
    dz = np.array(sr["dz"], float); x = dz.copy(); x[0] = 0.1
    for m in arch:
        for mode, ls, mfc in (("f-mediated", "-", None), ("passive", ":", "none")):
            y = [r[0] for r in sr["S2"][mode][m.name]]
            ax[1].loglog(x, y, color=cols[m.name], ls=ls, marker=mks[m.name],
                         mfc=mfc if mfc else cols[m.name])
    h = [Line2D([], [], color=BLUE, marker="o", label="chain-free"),
         Line2D([], [], color=ORANGE, marker="s", label="chain"),
         Line2D([], [], color=INK, ls="-", label="$f$-mediated"),
         Line2D([], [], color=INK, ls=":", marker="o", mfc="none", label="passive")]
    ax[1].legend(handles=h, loc="upper left", fontsize=7)
    ax[1].set_xticks([0.1, 0.3, 1, 3, 6]); ax[1].set_xticklabels(["0", "0.3", "1", "3", "6"])
    ax[1].set_xlabel(r"$|f\rangle$-state ZZ shift $\delta\zeta/2\pi$ (MHz)")
    ax[1].set_ylabel(r"$\varepsilon_L$ at $d=5$")
    tr = load("tef_results.json")
    c = tr["cross"].get("0.0", tr["cross"].get(0.0))   # fine-grid crossover, same as the text
    if c:
        ax[1].axvline(c, color=GREY, lw=0.8, ls="-.")
        ax[1].text(c * 0.93, 1.6e-2, r"$\delta\zeta^\star$", color=GREY, fontsize=7.5, ha="right")
    panel(ax[1], "(b)")
    save(fig, "fig2_surface")


# ---------------------------------------------------------------- figure 3
def fig3():
    cr, tr = load("crossover_results.json"), load("tef_results.json")
    d7 = load("d7_results.json")
    arch = archetypes(); slow, fast = arch
    r5 = cr["d5"]; G = r5["Gamma"]; u0 = r5["u0"]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw=dict(wspace=0.32))
    mk = {0.0: "o", 20.0: "^", 40.0: "D"}
    for t in (0.0, 20.0, 40.0):
        for a, col in ((slow, BLUE), (fast, ORANGE)):
            eps = g(tr["eps"], t)[a.name] if isinstance(tr["eps"], dict) else None
            eps = tr["eps"][str(t)][a.name] if str(t) in tr["eps"] else tr["eps"][t][a.name]
            pz = [_pZ(a.f_dwell_mix, dz, 0.5 * t) for dz in tr["dz"]]
            du = [e ** (1 / 3) - u0[a.name] for e in eps]
            ok = [i for i, e in enumerate(eps) if e < 0.05]
            ax[0].loglog([pz[i] for i in ok], [du[i] if du[i] > 0 else np.nan for i in ok],
                         ls="none", marker=mk[t], color=col, mfc="none" if a is fast else col)
    xx = np.logspace(-5, -1.3, 50)
    ax[0].loglog(xx, G * xx, color=INK, lw=0.9)
    ax[0].text(1.2e-5, G * 1e-3, rf"slope $\Gamma={G:.2f}$", fontsize=7.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="none", marker="o", color=BLUE, label="chain-free"),
         Line2D([], [], ls="none", marker="o", mfc="none", color=ORANGE, label="chain")] + \
        [Line2D([], [], ls="none", marker=mk[t], color=GREY, label=rf"$t_{{ef}}={t:.0f}$ ns")
         for t in (0.0, 20.0, 40.0)]
    ax[0].legend(handles=h, loc="lower right", fontsize=7, borderaxespad=0.2)
    ax[0].set_xlabel(r"phase-error probability per transit $p_Z$")
    ax[0].set_ylabel(r"$\varepsilon_L^{1/3}-\varepsilon_{L,0}^{1/3}$  ($d=5$)")
    panel(ax[0], "(a)")
    # crossover vs t_ef
    from crossover_theory import moments
    tt = np.linspace(0, 50, 101)
    pred = []
    for t in tt:
        mus, EX2s, _ = moments(slow.f_dwell_mix, 0.5 * t)
        muf, EX2f, _ = moments(fast.f_dwell_mix, 0.5 * t)
        pred.append(np.sqrt((u0[fast.name] - u0[slow.name]) / (G * np.pi ** 2 *
                    ((EX2s - EX2f) + t * (mus - muf)))) * 1e3)
    ax[1].plot(tt, pred, color=INK, lw=1.0, label="Eq. (crossover), $d=5$")
    sim5 = cr["sim5"]
    ts = sorted(float(k) for k in sim5)
    ax[1].plot(ts, [sim5[str(t)] if str(t) in sim5 else sim5[t] for t in ts], ls="none",
               marker="o", color=GREEN, label="simulation, $d=5$")
    if cr.get("sim3"):
        ax[1].plot([-1.2], [cr["sim3"]], ls="none", marker="v", color=GREY, mfc="none", label="simulation, $d=3$")
    if d7.get("cross"):
        ax[1].plot([1.2], [d7["cross"]], ls="none", marker="^", color=GREY, label="simulation, $d=7$")
    ax[1].set_xlabel(r"$e\to f$ pulse duration $t_{ef}$ (ns)")
    ax[1].set_ylabel(r"crossover $\delta\zeta^\star/2\pi$ (MHz)")
    ax[1].set_ylim(0, 2.6); ax[1].legend(loc="upper right", fontsize=7)
    panel(ax[1], "(b)")
    save(fig, "fig3_crossover")


# ---------------------------------------------------------------- figure 4
def fig4():
    dres = load("device_results.json")
    data, qec = dres["device_data"], dres["qec"]
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw=dict(wspace=0.42))
    s = data["static"]; w = np.array(s["w"]); dv = data["device"]
    ax[0].semilogy(w, 1 / np.array(s["ge"]) / 1e3, color=BLUE, label=r"$g$–$e$")
    ax[0].semilogy(w, 1 / np.array(s["fe"]) / 1e3, color=ORANGE, ls="--", label=r"$e$–$f$")
    for x, lab in ((dv["w_idle"], "idle"), (dv["w_on"], "reset")):
        ax[0].axvline(x, color=GREY, lw=0.7, ls=":")
    ax[0].text(dv["w_idle"] - 0.04, 3e-3, "idle", ha="right", fontsize=7, color=GREY)
    ax[0].text(dv["w_on"] - 0.04, 1e4, "reset", ha="right", fontsize=7, color=GREY)
    ax[0].set_xlabel(r"qubit frequency $\omega_{ge}/2\pi$ (GHz)")
    ax[0].set_ylabel(r"chain-limited lifetime ($\mu$s)")
    ax[0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.13), fontsize=7)
    panel(ax[0], "(a)")
    ref = next(r for r in data["runs"] if "traj" in r and r["inp"] == "f")
    tr = ref["traj"]
    ax[1].semilogy(tr["t"], np.maximum(tr["Pe"], 1e-7), color=BLUE, label="$P_e$")
    ax[1].semilogy(tr["t"], np.maximum(tr["Pf"], 1e-7), color=ORANGE, ls="--", label="$P_f$")
    ax[1].set_ylim(1e-5, 1.5)
    ax[1].set_xlabel("time (ns)"); ax[1].set_ylabel(r"population ($|f\rangle$ input)")
    ax[1].legend(loc="upper right", fontsize=7)
    panel(ax[1], "(b)")
    seq = {0.002: "#9ecae1", 0.01: "#3182bd", 0.03: "#08306b"}
    taus = sorted(int(t) for t in qec[str(0.01)])
    for nb, col in seq.items():
        y = [g(g(qec[str(nb)], t), 5) for t in taus]
        ax[2].semilogy(taus, y, color=col, marker="o", label=rf"$\bar n={nb}$")
    ax[2].axhline(g(qec["ideal"], 5), color=GREY, lw=0.8, ls=":")
    ax[2].set_ylim(2.0e-3, None)
    ax[2].text(taus[-1], g(qec["ideal"], 5) * 0.92, "ideal", color=GREY, fontsize=7, ha="right", va="top")
    ax[2].set_xlabel(r"hold time $\tau$ (ns)"); ax[2].set_ylabel(r"$\varepsilon_L$ at $d=5$")
    ax[2].legend(loc="upper right", fontsize=7)
    panel(ax[2], "(c)")
    save(fig, "fig4_device")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4"]
    for k in which:
        {"1": fig1, "2": fig2, "3": fig3, "4": fig4}[k]()
        print("fig", k, "done")
