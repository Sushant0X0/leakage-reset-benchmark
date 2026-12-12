"""Input-resolved reset models for QEC simulations.

Inside a QEC cycle an ancilla enters reset in |g>, |e> or, if it has leaked, in |f>.
The manuscript's trajectories (and L_f) all start from |f>. Here every reset quantity is
resolved by the input state:

    residuals    P_f(tau | in), P_e(tau | in)        for in in {g, e, f}
    dwell time   distribution of the time T_f spent in |f> during reset, given the input

Two operating modes:
  'passive'     |e> decays directly to |g> (the manuscript's dissipative reset). Only a
                leaked (|f>-input) ancilla spends time in |f>.
  'f-mediated'  |e> is first transferred to |f> (as in e->f + f0g1 resets: Magnard 2018,
                Egger 2018). Every |e>-input ancilla then has the same |f> dwell as a
                |f>-input one (the short e->f pulse is neglected).

Leakage-conditioned phase error (ZZ mechanism). While the ancilla is in |f>, each
neighbouring data qubit precesses at an extra rate dzeta (the |f>-state ZZ shift). With a
random dwell T_f, the Pauli-twirled Z-error probability per neighbour is
    p_Z = E[ sin^2(dzeta T_f / 2) ].
For an exponential dwell with mean mu: p_Z = (a mu)^2 / (2 (1 + (a mu)^2)), with a = dzeta.
This is set by the dwell distribution, quadratic in mu for small a mu, and NOT linear in
L_f = E[T_f]. Mixtures of exponentials are summed with their weights.
"""
import numpy as np
from minimal_model import populations, calibrate, biexp_fit_chain, ABLATION


def _pZ(mix, dzeta_MHz, T0=0.0):
    """E[sin^2(a T / 2)] for T = T0 + X, X a mixture of exponentials [(w, mu), ...].
    Uses E[cos(a T)] = Re[ e^{i a T0} sum_k w_k / (1 - i a mu_k) ]. For T0 = 0 this reduces
    to sum_k w_k (a mu_k)^2 / (2 (1 + (a mu_k)^2))."""
    a = 2 * np.pi * dzeta_MHz * 1e-3      # rad/ns
    phi = np.exp(1j * a * T0) * sum(w / (1 - 1j * a * mu) for w, mu in mix)
    return float(0.5 * (1 - phi.real))


class ResetModel:
    def __init__(self, name, gamma, n, f_dwell_mix, color, marker, ls):
        self.name, self.gamma, self.n = name, gamma, n
        self.f_dwell_mix = f_dwell_mix      # list of (weight, mean dwell ns) for |f> input
        self.color, self.marker, self.ls = color, marker, ls

    def residuals(self, tau):
        out = {}
        for lab, P0 in (("g", (1, 0, 0)), ("e", (0, 1, 0)), ("f", (0, 0, 1))):
            P = populations(self.gamma, self.n, tau, P0)[0]
            out[lab] = (float(P[2]), float(P[1]))     # (P_f, P_e)
        return out

    def Lf_from_f(self):
        return sum(w * mu for w, mu in self.f_dwell_mix)

    def pZ(self, dzeta_MHz, mode, t_ef_ns=0.0):
        """t_ef_ns: duration of the e->f pi pulse in f-mediated resets. During the pulse the
        mean |f> population is 1/2, so an |e>-input ancilla gets an extra deterministic
        effective dwell t_ef/2 before the dissipative dwell starts. A leaked (|f>-input)
        ancilla is pumped by the f0g1 drive directly (simultaneous drives, as in Magnard 2018)."""
        pf = _pZ(self.f_dwell_mix, dzeta_MHz)
        pe = _pZ(self.f_dwell_mix, dzeta_MHz, T0=0.5 * t_ef_ns) if mode == "f-mediated" else 0.0
        return pe, pf

    def sc_kwargs(self, tau, dzeta_MHz=0.0, mode="passive", t_ef_ns=0.0):
        r = self.residuals(tau)
        pe, pf = self.pZ(dzeta_MHz, mode, t_ef_ns)
        return dict(tau_ns=float(tau),
                    Pf_g=r["g"][0], Pe_g=r["g"][1],
                    Pf_e=r["e"][0], Pe_e=r["e"][1],
                    Pf_f=r["f"][0], Pe_f=r["f"][1],
                    pZ_e=pe, pZ_f=pf)


def archetypes():
    cal = calibrate()
    (A, t1, t2), _ = biexp_fit_chain()
    return [
        ResetModel("chain-free (slow, cold)", cal["chain-free"]["g_Lf"], cal["chain-free"]["n"],
                   [(1.0, ABLATION["chain-free"]["Lf"])], "#257de0", "o", "-"),
        ResetModel("chain (fast, warm)", cal["chain"]["g_ts3"], cal["chain"]["n"],
                   [(A, t1), (1 - A, t2)], "#f47230", "s", "--"),
    ]


if __name__ == "__main__":
    for m in archetypes():
        print(m.name, " L_f(from f) = %.3f ns" % m.Lf_from_f())
        for tau in (30, 60, 100):
            r = m.residuals(tau)
            print(f"  tau={tau:3d}  " + "  ".join(f"in={k}: Pf={v[0]:.1e} Pe={v[1]:.1e}" for k, v in r.items()))
        for dz in (0.1, 0.3, 1.0, 3.0):
            print(f"  dzeta/2pi={dz:4.1f} MHz: p_Z per neighbour per |f>-transit = {m.pZ(dz, 'f-mediated')[1]:.2e}")
