"""d = 7 point: does the warm-reset penalty keep growing with distance, and does the ZZ
crossover dz* keep rising (F10)?

Runs at d = 7 (15 rounds, avg of Z/X memory), each archetype at its d = 5 best tau:
  ideal reset; slow and fast resets at zero ZZ  -> Lambda_5/7 for each
  f-mediated ZZ sweep (t_ef = 0)                -> simulated dz*(d=7), compared with d = 3, 5
Output: analysis/d7_log.txt (stdout redirect), analysis/d7_results.json
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from surface_sim import SCParams, simulate
from reset_models import archetypes
from run_surface_study import ROOT, ROUNDS
from crossover_theory import sim_crossover

SHOTS7 = int(os.environ.get("SHOTS7", 60000))
DZ = [0.3, 0.6, 1.0, 1.4, 1.8, 2.2, 3.0, 4.5]
A = os.path.join(ROOT, "analysis")


def eps7(**kw):
    e = [simulate(SCParams(d=7, rounds=ROUNDS, basis=b, **kw), SHOTS7, rng=5)[1] for b in "ZX"]
    return 0.5 * (e[0] + e[1])


def main():
    arch = archetypes()
    sr = json.load(open(os.path.join(A, "surface_results.json")))
    cr = json.load(open(os.path.join(A, "crossover_results.json")))
    best = {a.name: sr["S3"][a.name]["tau"] for a in arch}
    out = {"shots": SHOTS7, "dz": DZ}
    e_ideal = eps7(tau_ns=0.0)
    out["ideal"] = e_ideal
    print(f"d=7 ideal: eps = {e_ideal:.2e}  Lambda_5/7 = {sr['ideal']['5']/e_ideal:.2f}", flush=True)
    out["zero"] = {}
    for a in arch:
        e = eps7(**a.sc_kwargs(best[a.name]))
        e5 = sr["S3"][a.name]["eps5"]
        out["zero"][a.name] = e
        print(f"d=7 {a.name:26s} tau={best[a.name]} eps = {e:.2e}  Lambda_5/7 = {e5/e:.2f}", flush=True)
    s, f = arch
    print(f"eps ratio fast/slow: d=3 {sr['S3'][f.name]['eps3']/sr['S3'][s.name]['eps3']:.2f}  "
          f"d=5 {sr['S3'][f.name]['eps5']/sr['S3'][s.name]['eps5']:.2f}  "
          f"d=7 {out['zero'][f.name]/out['zero'][s.name]:.2f}", flush=True)
    out["sweep"] = {}
    for a in arch:
        v = [eps7(**a.sc_kwargs(best[a.name], dzeta_MHz=dz, mode="f-mediated")) for dz in DZ]
        out["sweep"][a.name] = v
        print(f"d=7 ZZ sweep {a.name:26s} " + " ".join(f"{x:.2e}" for x in v), flush=True)
    c7 = sim_crossover(DZ, *[np.array(out["sweep"][a.name]) for a in arch])
    out["cross"] = c7
    print(f"simulated crossover dz*/2pi: d=3 {cr['sim3']:.2f}  d=5 {cr['sim5']['0.0']:.2f}  d=7 "
          f"{'none in range' if c7 is None else f'{c7:.2f}'} MHz", flush=True)
    json.dump(out, open(os.path.join(A, "d7_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
