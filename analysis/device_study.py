"""Switchable multi-mode reset: device trajectories -> surface-code logical error.

1. For each bath occupation nbar and reset duration tau, simulate the full flux pulse
   (ramp on, hold tau, ramp off) from |g>, |e> and |f> with a 4-level transmon and 3-level
   chain modes (converged; see device_model.convergence). Runs in parallel.
2. Feed the input-resolved residuals into the surface-code simulator (passive reset; the
   |f>-state ZZ channel is irrelevant here, as shown in run_surface_study.py).
3. Figure: figures/fig_device.png; data: analysis/device_results.json
"""
import os, sys, json
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from device_model import Device, reset_run, static_rates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAUS = [15, 25, 40, 60, 90]
NBARS = [0.002, 0.01, 0.03]
PROD = dict(nq=4, nc=3)
REF_TAU, REF_NBAR = 60, 0.01          # trajectory shown in the figure


def _job(args):
    nbar, tau, inp = args
    dev = replace(Device(), nbar=nbar, **PROD)
    t, P = reset_run(dev, tau, inp)
    out = dict(nbar=nbar, tau=tau, inp=inp, Pg=float(P[-1, 0]), Pe=float(P[-1, 1]),
               Pf=float(P[-1, 2]), Lf=float(np.trapezoid(P[:, 2], t)),
               pulse_ns=float(t[-1]))
    if nbar == REF_NBAR and tau == REF_TAU:
        out["traj"] = dict(t=t.tolist(), Pe=P[:, 1].tolist(), Pf=P[:, 2].tolist())
    return out


def run_device():
    jobs = [(n, t, i) for n in NBARS for t in TAUS for i in ("g", "e", "f")]
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(_job, jobs))
    dev = Device()
    w = np.linspace(4.5, 6.2, 171)
    static = dict(w=w.tolist(),
                  ge=[static_rates(dev, x, "ge")[0] for x in w],
                  fe=[static_rates(dev, x, "ef")[0] for x in w])
    return dict(runs=res, static=static, device=dict(vars(replace(dev, **PROD))))


def table(data, nbar):
    """residuals[tau][inp] = (Pf, Pe)"""
    tab = {}
    for r in data["runs"]:
        if r["nbar"] == nbar:
            tab.setdefault(r["tau"], {})[r["inp"]] = (r["Pf"], r["Pe"])
    return tab


def run_qec(data):
    from surface_sim import SCParams, simulate
    shots = int(os.environ.get("SHOTS", 30000))
    def eps_avg(d, **kw):
        e = [simulate(SCParams(d=d, rounds=15, basis=b, **kw), shots, rng=5)[1] for b in ("Z", "X")]
        return 0.5 * sum(e)
    out = {"ideal": {d: eps_avg(d, tau_ns=0.0) for d in (3, 5)}}
    for nbar in NBARS:
        tab = table(data, nbar)
        out[str(nbar)] = {}
        for tau in TAUS:
            r = tab[tau]
            pulse = next(x["pulse_ns"] for x in data["runs"] if x["nbar"] == nbar and x["tau"] == tau)
            kw = dict(tau_ns=pulse - 10.0,     # pulse incl. ramps, minus the 10 ns of settling
                      Pf_g=r["g"][0], Pe_g=r["g"][1], Pf_e=r["e"][0], Pe_e=r["e"][1],
                      Pf_f=r["f"][0], Pe_f=r["f"][1])
            out[str(nbar)][tau] = {d: eps_avg(d, **kw) for d in (3, 5)}
        print(f"  nbar={nbar}: " + "  ".join(
            f"tau={t}: e5={out[str(nbar)][t][5]:.2e} (L={out[str(nbar)][t][3]/out[str(nbar)][t][5]:.2f})"
            for t in TAUS))
    print(f"  ideal: e5={out['ideal'][5]:.2e}  Lambda={out['ideal'][3]/out['ideal'][5]:.2f}")
    return out


def plot(data, qec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED = "#1f1f1f", "#6b6b6b"
    SEQ = {0.002: "#84b9f3", 0.01: "#257de0", 0.03: "#0f4a96"}   # one-hue ramp: nbar magnitude
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), constrained_layout=True)
    s = data["static"]
    w = np.array(s["w"])
    ax[0].semilogy(w, 1 / np.array(s["ge"]) / 1e3, color="#257de0", label="g-e")
    ax[0].semilogy(w, 1 / np.array(s["fe"]) / 1e3, color="#f47230", ls="--", label="e-f")
    dv = data["device"]
    ax[0].axvline(dv["w_idle"], color=MUTED, lw=0.9, ls="-.")
    ax[0].axvline(dv["w_on"], color=MUTED, lw=0.9, ls="-.")
    ax[0].text(dv["w_idle"] - 0.03, 3e1, "idle", ha="right", color=MUTED, fontsize=8)
    ax[0].text(dv["w_on"] + 0.03, 2e4, "reset", color=MUTED, fontsize=8)
    ax[0].text(5.45, 1 / s["ge"][int(np.argmin(abs(w - 5.45)))] / 1e3 * 2.5, "g–e", color=INK, fontsize=8, ha="right")
    ax[0].text(5.3, 1 / s["fe"][int(np.argmin(abs(w - 5.3)))] / 1e3 * 0.35, "e–f", color=INK, fontsize=8)
    ax[0].set_xlabel("qubit frequency $\\omega_{ge}/2\\pi$ (GHz)")
    ax[0].set_ylabel("Purcell lifetime via chain ($\\mu$s)")
    ax[0].set_title("(a) flux-switchable coupling", loc="left", fontsize=9)
    ref = next(r for r in data["runs"] if "traj" in r and r["inp"] == "f")
    tr = ref["traj"]
    ax[1].semilogy(tr["t"], np.maximum(tr["Pf"], 1e-7), color="#f47230", ls="--")
    ax[1].semilogy(tr["t"], np.maximum(tr["Pe"], 1e-7), color="#257de0")
    ax[1].text(40, 4e-2, "$P_e$", color=INK); ax[1].text(30, 2.5e-3, "$P_f$", color=INK)
    ax[1].set_ylim(1e-5, 1.5)
    ax[1].set_xlabel("time (ns)"); ax[1].set_ylabel("population")
    ax[1].set_title(f"(b) |f⟩ input, $\\tau$={REF_TAU} ns, $\\bar n$={REF_NBAR}", loc="left", fontsize=9)
    for nbar in NBARS:
        y = [qec[str(nbar)][t][5] if t in qec[str(nbar)] else qec[str(nbar)][str(t)]["5"] for t in TAUS]
        ax[2].semilogy(TAUS, y, color=SEQ[nbar], marker="o", ms=4.5)
        ax[2].text(TAUS[-1] + 3, y[-1], f"$\\bar n$={nbar}", color=INK, fontsize=8, va="center")
    idl = qec["ideal"][5] if 5 in qec["ideal"] else qec["ideal"]["5"]
    ax[2].axhline(idl, color=MUTED, lw=0.9, ls="-.")
    ax[2].text(18, idl * 1.04, "ideal reset", color=MUTED, fontsize=8, va="bottom"); ax[2].set_ylim(bottom=4e-3)
    ax[2].set_xlim(10, 115)
    ax[2].set_xlabel("reset hold time $\\tau$ (ns)"); ax[2].set_ylabel("logical error / round, d=5")
    ax[2].set_title("(c) surface code with the device reset", loc="left", fontsize=9)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "fig_device.png"), dpi=200)


if __name__ == "__main__":
    path = os.path.join(ROOT, "analysis", "device_results.json")
    if "replot" in sys.argv:
        d = json.load(open(path)); plot(d["device_data"], d["qec"]); sys.exit()
    if "requec" in sys.argv:      # reuse the Lindblad trajectories, redo only the surface code
        d = json.load(open(path)); data = d["device_data"]
        for r in data["runs"]:
            r["tau"] = int(r["tau"])
        qec = run_qec(data)
        json.dump({"device_data": data, "qec": qec}, open(path, "w"), indent=1, default=float)
        plot(data, qec); sys.exit()
    data = run_device()
    print("device runs done")
    for r in sorted(data["runs"], key=lambda r: (r["nbar"], r["tau"], r["inp"])):
        print(f"  nbar={r['nbar']:<6} tau={r['tau']:3d} in={r['inp']}: Pf={r['Pf']:.2e} Pe={r['Pe']:.2e} "
              f"Lf={r['Lf']:.3f} ns")
    qec = run_qec(data)
    json.dump({"device_data": data, "qec": qec}, open(path, "w"), indent=1, default=float)
    plot(data, qec)
    print("saved")
