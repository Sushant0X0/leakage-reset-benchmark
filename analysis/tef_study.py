"""How the e->f pulse duration moves the ZZ crossover of f-mediated resets.

For t_ef in {0, 20, 40} ns, sweep the |f>-state ZZ shift at d = 5 (avg of Z/X memory), each
archetype at its best tau from run_surface_study.py (surface_results.json), and locate the
crossover dzeta* where the fast (chain) reset starts to win.
t_ef = 0 reproduces the S2 f-mediated row of surface_log.txt (same seed).
Output: analysis/tef_log.txt (via stdout redirect), analysis/tef_results.json
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from run_surface_study import eps_avg, ROOT
from reset_models import archetypes

TEF = [0.0, 20.0, 40.0]
DZ = [0.3, 0.6, 1.0, 1.4, 1.8, 2.2, 3.0, 4.5]


def crossover(dz, a_free, a_chain):
    diff = np.log(a_free) - np.log(a_chain)          # > 0 : chain-free worse
    for i in range(1, len(dz)):
        if diff[i - 1] <= 0 < diff[i]:
            f = -diff[i - 1] / (diff[i] - diff[i - 1])
            return float(10 ** (np.log10(dz[i - 1]) + f * (np.log10(dz[i]) - np.log10(dz[i - 1]))))
    return None


def main():
    arch = archetypes()
    sr = json.load(open(os.path.join(ROOT, "analysis", "surface_results.json")))
    best = {m.name: sr["S3"][m.name]["tau"] for m in arch}
    out = {"tef": TEF, "dz": DZ, "best_tau": best, "eps": {}, "cross": {}}
    for tef in TEF:
        out["eps"][tef] = {}
        for m in arch:
            v = [eps_avg(5, **m.sc_kwargs(best[m.name], dzeta_MHz=dz, mode="f-mediated",
                                          t_ef_ns=tef))[0] for dz in DZ]
            out["eps"][tef][m.name] = v
            print(f"t_ef={tef:4.0f} ns  {m.name:26s} " + " ".join(f"{x:.2e}" for x in v), flush=True)
        c = crossover(DZ, *[np.array(out["eps"][tef][m.name]) for m in arch])
        out["cross"][tef] = c
        print(f"t_ef={tef:4.0f} ns  crossover dzeta*/2pi = "
              f"{'none in range' if c is None else f'{c:.2f} MHz'}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "analysis", "tef_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
