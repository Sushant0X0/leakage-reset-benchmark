"""Closed-form ZZ crossover for f-mediated resets, tested against the surface-code simulations.

Model. Below threshold eps_L ~ C p_eff^m with m = (d+1)/2. The |f>-state ZZ adds a data
Z-error rate proportional to the per-transit phase-error probability p_Z of an |e>-input
ancilla, so with u = eps_L^(1/m):
        u(dz) = u0 + Gamma * p_Z(dz),        one code constant Gamma for every reset.
Small angle: p_Z = pi^2 dz^2 M2 (dz in GHz, M2 = E[T^2] in ns^2). An |e>-input dwell is
T = t_ef/2 + X, X the dissipative dwell, so M2 = t_ef^2/4 + t_ef mu + E[X^2]. The crossover
u_slow = u_fast gives
        dz*^2 = (u0_fast - u0_slow) / (Gamma pi^2 [dE[X^2] + t_ef d mu])
(the t_ef^2/4 term cancels). Predictions tested here:
  (i)   one Gamma fits both resets: slope ratio = M2 ratio (parameter-free)
  (ii)  dz*(t_ef) follows the formula with Gamma fitted at t_ef = 0 only
  (iii) dz* is independent of the distance (d = 3 vs d = 5)
Inputs: tef_results.json (d = 5), surface_results.json (zero-ZZ eps). Runs a d = 3 sweep.
Output: crossover_log.txt via redirect, crossover_results.json
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from reset_models import archetypes, _pZ
from run_surface_study import eps_avg, ROOT

A = os.path.join(ROOT, "analysis")


def moments(mix, T0):
    mu = sum(w * m for w, m in mix)
    EX2 = sum(w * 2 * m * m for w, m in mix)
    return mu, EX2, T0 * T0 + 2 * T0 * mu + EX2


def fit_gamma(pz, u, u0):
    """least-squares slope through a fixed intercept"""
    pz, u = np.asarray(pz), np.asarray(u)
    return float(np.sum(pz * (u - u0)) / np.sum(pz * pz))


def crossing_exact(slow, fast, u0s, u0f, G, tef):
    """solve u0s + G pZ_s(dz) = u0f + G pZ_f(dz) with the exact (non-small-angle) p_Z"""
    f = lambda dz: (u0s + G * _pZ(slow.f_dwell_mix, dz * 1e3, 0.5 * tef)
                    - u0f - G * _pZ(fast.f_dwell_mix, dz * 1e3, 0.5 * tef))
    lo, hi = 1e-5, 0.006   # below the first oscillation of p_Z for t_ef <= 40 ns
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(lo) * f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi) * 1e3


def analyse(d, eps0, sweep, dz_list, tefs, arch, fit_tefs=(0.0,), eps_max=0.05):
    m = (d + 1) / 2
    slow, fast = arch
    u0 = {a.name: eps0[a.name] ** (1 / m) for a in arch}
    out = {"m": m, "u0": u0}
    # (i) separate slopes at t_ef = 0
    G = {}
    for a in arch:
        pts = [(_pZ(a.f_dwell_mix, dz, 0.0), e ** (1 / m))
               for dz, e in zip(dz_list, sweep[0.0][a.name]) if e < eps_max]
        G[a.name] = fit_gamma(*zip(*pts), u0[a.name])
    out["Gamma_separate"] = G
    pts = [(_pZ(a.f_dwell_mix, dz, 0.5 * t), e ** (1 / m))
           for t in fit_tefs for a in arch for dz, e in zip(dz_list, sweep[t][a.name]) if e < eps_max]
    Gc = fit_gamma(*zip(*pts), 0.0) if False else None
    # common Gamma with each reset's own intercept
    num = den = 0.0
    for t in fit_tefs:
        for a in arch:
            for dz, e in zip(dz_list, sweep[t][a.name]):
                if e < eps_max:
                    p = _pZ(a.f_dwell_mix, dz, 0.5 * t)
                    num += p * (e ** (1 / m) - u0[a.name]); den += p * p
    Gc = num / den
    out["Gamma"] = Gc
    out["pred"] = {}
    for t in tefs:
        mus, EX2s, M2s = moments(slow.f_dwell_mix, 0.5 * t)
        muf, EX2f, M2f = moments(fast.f_dwell_mix, 0.5 * t)
        dM2 = (EX2s - EX2f) + t * (mus - muf)
        small = np.sqrt((u0[fast.name] - u0[slow.name]) / (Gc * np.pi ** 2 * dM2)) * 1e3
        exact = crossing_exact(slow, fast, u0[slow.name], u0[fast.name], Gc, t)
        out["pred"][t] = dict(dM2=dM2, M2s=M2s, M2f=M2f, small_angle=small, exact=exact)
    return out


def sim_crossover(dz, a_s, a_f):
    diff = np.log(a_s) - np.log(a_f)
    for i in range(1, len(dz)):
        if diff[i - 1] <= 0 < diff[i]:
            f = -diff[i - 1] / (diff[i] - diff[i - 1])
            return float(10 ** (np.log10(dz[i - 1]) + f * (np.log10(dz[i]) - np.log10(dz[i - 1]))))
    return None


def main():
    arch = archetypes()
    slow, fast = arch
    tr = json.load(open(os.path.join(A, "tef_results.json")))
    sr = json.load(open(os.path.join(A, "surface_results.json")))
    best = {a.name: sr["S3"][a.name]["tau"] for a in arch}
    DZ = tr["dz"]
    sweep5 = {float(k): v for k, v in tr["eps"].items()}
    eps0_5 = {a.name: sr["S3"][a.name]["eps5"] for a in arch}
    sim5 = {float(k): v for k, v in tr["cross"].items()}

    print("dwell moments of an |e>-input ancilla (ns, ns^2)")
    for a in arch:
        mu, EX2, _ = moments(a.f_dwell_mix, 0)
        print(f"  {a.name:26s} mu = {mu:6.3f}   E[X^2] = {EX2:8.3f}")

    r5 = analyse(5, eps0_5, sweep5, DZ, sorted(sweep5), arch)
    Gs = r5["Gamma_separate"]
    print("\n(i) one code constant? d = 5, t_ef = 0, u = eps^(1/3) vs p_Z, separate fits:")
    for a in arch:
        print(f"  {a.name:26s} Gamma = {Gs[a.name]:.3f}")
    print(f"  ratio slow/fast = {Gs[slow.name]/Gs[fast.name]:.2f}   (1 if the model holds)")
    print(f"  common Gamma (t_ef = 0 data only) = {r5['Gamma']:.3f}")

    print("\n(ii) d = 5 crossover vs t_ef: formula (Gamma from t_ef = 0 only) vs simulation (MHz)")
    print(f"{'t_ef':>5} {'dM2 (ns^2)':>11} {'small-angle':>12} {'exact p_Z':>10} {'simulated':>10}")
    for t, p in r5["pred"].items():
        print(f"{t:5.0f} {p['dM2']:11.1f} {p['small_angle']:12.2f} "
              f"{p['exact'] if p['exact'] else float('nan'):10.2f} {sim5[t]:10.2f}")

    print("\n(iii) distance: d = 3 sweep at t_ef = 0 (running) ...", flush=True)
    eps0_3 = {a.name: sr["S3"][a.name]["eps3"] for a in arch}
    sweep3 = {0.0: {}}
    for a in arch:
        sweep3[0.0][a.name] = [eps_avg(3, **a.sc_kwargs(best[a.name], dzeta_MHz=dz,
                                                        mode="f-mediated"))[0] for dz in DZ]
        print(f"  d=3 {a.name:26s} " + " ".join(f"{e:.2e}" for e in sweep3[0.0][a.name]), flush=True)
    r3 = analyse(3, eps0_3, sweep3, DZ, [0.0], arch, eps_max=0.2)
    sim3 = sim_crossover(DZ, *[np.array(sweep3[0.0][a.name]) for a in arch])
    p3 = r3["pred"][0.0]
    print(f"  d=3 separate Gamma ratio slow/fast = "
          f"{r3['Gamma_separate'][slow.name]/r3['Gamma_separate'][fast.name]:.2f}")
    print(f"  d=3 crossover: formula {p3['small_angle']:.2f} (exact {p3['exact'] or float('nan'):.2f}) MHz,"
          f" simulated {sim3 if sim3 else float('nan'):.2f} MHz;  d=5 simulated {sim5[0.0]:.2f} MHz")

    # physical form: equivalent extra data-dephasing of the warm reset
    for d, r in ((3, r3), (5, r5)):
        dp = (r["u0"][fast.name] - r["u0"][slow.name]) / r["Gamma"]
        print(f"  d={d}: the warm reset costs as much as an extra per-transit p_Z of {dp:.2e} "
              f"on the slow reset")
    json.dump(dict(d5=r5, d3=r3, sim5=sim5, sim3=sim3, sweep3=sweep3), open(
        os.path.join(A, "crossover_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
