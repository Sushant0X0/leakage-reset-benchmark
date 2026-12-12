"""Minimal (Gamma, nbar) model of three-level transmon reset into a thermal bath.

Rate equations (bosonic-ladder matrix elements, so Gamma_fe = 2 Gamma_eg = 2*gamma):
    f -> e : 2 gamma (1+n)      e -> f : 2 gamma n
    e -> g :   gamma (1+n)      g -> e :   gamma n
Steady state is Boltzmann-like: P_g : P_e : P_f = 1 : x : x^2 with x = n/(1+n).

Key analytic results (small n):
    P_f(t)   ~= exp(-2 gamma (1+n) t) + P_f^ss
    P_f^ss   ~= x^2 ~= n^2,     P_e^ss ~= n
    L_f(T)   = L_trans + P_f^ss * T,   L_trans ~= 1/(2 gamma)
So a reset that couples more strongly to a warmer bath is faster (smaller L_trans) but has
a higher floor. Two configurations (gamma1, n1) and (gamma2, n2) are ranked differently by
endpoint and by L_f whenever gamma1 > gamma2 and n1 > n2: the ranking reversal is generic
cooling physics (speed vs final temperature), not a special feature of the multi-mode chain.

Running this script:
  1. checks the closed form against a QuTiP Lindblad simulation;
  2. calibrates the model to the manuscript's ablation numbers (Table 3);
  3. computes the analysis window beyond which L_f itself flips the ranking.
"""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, least_squares


def rate_matrix(gamma, n):
    """dP/dt = M P with P = (P_g, P_e, P_f)."""
    ge_d, ge_u = gamma * (1 + n), gamma * n
    ef_d, ef_u = 2 * gamma * (1 + n), 2 * gamma * n
    return np.array([
        [-ge_u, ge_d, 0.0],
        [ge_u, -ge_d - ef_u, ef_d],
        [0.0, ef_u, -ef_d],
    ])


def populations(gamma, n, t, P0=(0.0, 0.0, 1.0)):
    M = rate_matrix(gamma, n)
    P0 = np.asarray(P0, float)
    return np.array([expm(M * ti) @ P0 for ti in np.atleast_1d(t)])


def steady_state(n):
    x = n / (1 + n)
    Z = 1 + x + x * x
    return np.array([1, x, x * x]) / Z


def integrated_leakage(gamma, n, T, P0=(0.0, 0.0, 1.0)):
    """Exact L_f(T) = int_0^T P_f dt using the augmented-matrix trick."""
    M = rate_matrix(gamma, n)
    A = np.zeros((6, 6))
    A[:3, :3] = M
    A[3:, :3] = np.eye(3)
    E = expm(A * T)
    integral = E[3:, :3] @ np.asarray(P0, float)
    return integral[2]


def transient_leakage(gamma, n):
    """L_trans = int_0^inf (P_f - P_f^ss) dt."""
    T = 200.0 / gamma
    return integrated_leakage(gamma, n, T) - steady_state(n)[2] * T


def sustained_time(Pf_func, eps, t_max):
    """Time after which P_f stays below eps (P_f monotone here)."""
    if Pf_func(t_max) >= eps:
        return np.inf
    return brentq(lambda t: Pf_func(t) - eps, 0.0, t_max)


# ---------------------------------------------------------------- QuTiP check
def qutip_check(gamma=0.1, n=0.03, T=100.0):
    import qutip as qt
    a = qt.destroy(3)
    c_ops = [np.sqrt(gamma * (1 + n)) * a, np.sqrt(gamma * n) * a.dag()]
    tlist = np.linspace(0, T, 401)
    res = qt.mesolve(qt.qzero(3), qt.fock_dm(3, 2), tlist, c_ops,
                     e_ops=[qt.fock_dm(3, k) for k in range(3)])
    P_qt = np.array(res.expect).T
    P_an = populations(gamma, n, tlist)
    return np.max(np.abs(P_qt - P_an))


# ---------------------------------------------------- manuscript calibration
ABLATION = {
    # Table 3 of the manuscript (300 ns window, sustained thresholds)
    "chain-free": dict(Pf_final=1.52e-8, Lf=8.561, ts2=39.53, ts3=59.30),
    "chain": dict(Pf_final=6.55e-4, Lf=0.783, ts2=9.76, ts3=20.27),
}
T_WIN = 300.0


def n_from_floor(Pf_ss):
    # solve x^2/(1+x+x^2) = Pf_ss, then n = x/(1-x)
    x = brentq(lambda x: x * x / (1 + x + x * x) - Pf_ss, 0, 1)
    return x / (1 - x)


def calibrate():
    out = {}
    for name, d in ABLATION.items():
        n = n_from_floor(d["Pf_final"])
        # single-rate fits from each observable separately
        g_from_Lf = brentq(lambda g: integrated_leakage(g, n, T_WIN) - d["Lf"], 1e-4, 50)
        g_from_ts3 = brentq(
            lambda g: populations(g, n, d["ts3"])[0, 2] - 1e-3, 1e-4, 50)
        g_from_ts2 = brentq(
            lambda g: populations(g, n, d["ts2"])[0, 2] - 1e-2, 1e-4, 50)
        out[name] = dict(n=n, g_Lf=g_from_Lf, g_ts2=g_from_ts2, g_ts3=g_from_ts3)
    return out


def biexp_fit_chain():
    """The chain trajectory is not single-exponential. Fit
    P_f = A e^{-t/t1} + (1-A) e^{-t/t2} + floor to (L_f, t_s(1e-2), t_s(1e-3))."""
    d = ABLATION["chain"]
    fl = d["Pf_final"]

    def Pf(t, A, t1, t2):
        return A * np.exp(-t / t1) + (1 - A) * np.exp(-t / t2) + fl

    def resid(p):
        A, t1, t2 = p
        Lf = A * t1 * (1 - np.exp(-T_WIN / t1)) + (1 - A) * t2 * (1 - np.exp(-T_WIN / t2)) + fl * T_WIN
        return [(Lf - d["Lf"]) / d["Lf"],
                np.log(Pf(d["ts2"], A, t1, t2) / 1e-2),
                np.log(Pf(d["ts3"], A, t1, t2) / 1e-3)]

    sol = least_squares(resid, x0=[0.98, 0.4, 4.0],
                        bounds=([0.5, 0.01, 0.5], [0.99999, 2.0, 50.0]))
    return sol.x, sol.fun


if __name__ == "__main__":
    print("1) Closed form vs QuTiP Lindblad: max |dP| =", f"{qutip_check():.2e}")

    print("\n2) Calibration to manuscript ablation (Table 3)")
    cal = calibrate()
    for name, c in cal.items():
        Pss = steady_state(c["n"])
        print(f"  {name:10s}: n_eff = {c['n']:.3g}   (=> P_e^ss = {Pss[1]:.2%}, P_f^ss = {Pss[2]:.2e})")
        print(f"              1/Gamma_f from L_f: {1/(2*c['g_Lf']):6.3f} ns | "
              f"from t_s(1e-2): {1/(2*c['g_ts2']):6.3f} ns | from t_s(1e-3): {1/(2*c['g_ts3']):6.3f} ns")
    print("  -> chain-free: all three observables agree on one rate: a single exponential "
          "with tau_f ~ 8.6 ns. The 'slow-cold' archetype.")
    print("  -> chain: the floor implies n_eff ~ 0.026, close to the manuscript's nbar_filter = 0.03,")
    print("     i.e. the floor is the Boltzmann population of a qubit thermalised to the chain.")
    print("     The three observables imply different rates: the trajectory is multi-exponential.")
    (A, t1, t2), r = biexp_fit_chain()
    print(f"     bi-exponential fit: {A:.4f} e^(-t/{t1:.3f} ns) + {1-A:.4f} e^(-t/{t2:.2f} ns) + floor"
          f"   (residuals {np.round(r, 4)})")

    print("\n3) Window dependence of L_f")
    fl_c, fl_f = ABLATION["chain"]["Pf_final"], ABLATION["chain-free"]["Pf_final"]
    Ltr_c = ABLATION["chain"]["Lf"] - fl_c * T_WIN
    Ltr_f = ABLATION["chain-free"]["Lf"] - fl_f * T_WIN
    print(f"  chain: floor contributes {fl_c*T_WIN:.3f} ns of L_f = 0.783 ns "
          f"({fl_c*T_WIN/0.783:.0%}); transient part {Ltr_c:.3f} ns")
    T_star = (Ltr_f - Ltr_c) / (fl_c - fl_f)
    print(f"  L_f ranking itself flips for analysis windows T > {T_star/1e3:.1f} us")
    print("  -> L_f over a fixed window mixes speed and floor. Report L_trans and P_f^ss "
          "separately, or define L_f over the actual reset duration tau.")
