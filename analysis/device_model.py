"""Switchable multi-mode reset: a flux-tunable transmon and a coupled-mode bandpass chain.

Design (all frequencies cyclic, GHz; the code multiplies by 2*pi):
  transmon   3 levels, alpha = -0.22; idles at w_ge = 6.00, tuned to w_on for reset
  chain      N = 4 identical modes at w_c = 4.80, nearest-neighbour hopping J = 0.15, so the
             normal modes span about w_c +/- 2J cos(pi/(N+1)) = 4.56 to 5.04 GHz
  coupling   g = 0.05 between the transmon and chain mode 1
  loss       only chain mode N is damped, kappa = 2J x 2pi (matched termination), into a bath with
             thermal occupation nbar
In the on-state both the g-e (w_on) and e-f (w_on + alpha) transitions sit inside the band,
so the reset is passive (|e> -> |g> directly) and also empties |f>. In the off-state the
qubit is detuned by 1.2 GHz and the chain acts as an N-stage Purcell filter.

Flux pulse: w_q(t) = w_idle + (w_on - w_idle) s(t), with tanh edges (rise time t_r), held
for the reset duration tau and returned to idle. Simulated in a frame rotating at w_c.

Contents
  static_rates()   decay rate of the qubit-like dressed state vs qubit frequency
                   (non-Hermitian single-excitation analysis): on/off ratio, idle T1 limit
  reset_run()      Lindblad simulation of a full flux-pulse reset from |g>, |e> or |f>
  convergence()    2-level vs 3-level chain modes, 3- vs 4-level transmon
"""
from dataclasses import dataclass, replace
import numpy as np
import qutip as qt

TWO_PI = 2 * np.pi


@dataclass
class Device:
    N: int = 4
    w_idle: float = 6.00
    w_on: float = 4.91          # = w_c + |alpha|/2: g-e and e-f symmetric in the band
    alpha: float = -0.22
    w_c: float = 4.80
    J: float = 0.15
    g: float = 0.05
    kappa: float = 2 * 0.15 * 2 * np.pi   # ns^-1; = 2J (angular): matched termination
    nbar: float = 0.01
    T1_q_ns: float = 50e3
    t_rise: float = 2.0          # tanh edge width (ns)
    nq: int = 3                  # transmon levels
    nc: int = 3                  # levels per chain mode (2 is NOT converged for |f> input)


# ------------------------------------------------------------ static analysis
def static_rates(dev: Device, w_q, manifold="ge"):
    """Decay rate (ns^-1) of the most qubit-like eigenmode of the non-Hermitian
    single-excitation Hamiltonian. manifold 'ef' uses coupling sqrt(2) g at w_q + alpha."""
    N = dev.N
    gg = dev.g * (np.sqrt(2) if manifold == "ef" else 1.0)
    wq = w_q + (dev.alpha if manifold == "ef" else 0.0)
    H = np.zeros((N + 1, N + 1), complex)
    H[0, 0] = wq
    for j in range(N):
        H[1 + j, 1 + j] = dev.w_c
    H[N, N] -= 0.5j * dev.kappa / TWO_PI          # kappa is in ns^-1; H in GHz
    H[0, 1] = H[1, 0] = gg
    for j in range(N - 1):
        H[1 + j, 2 + j] = H[2 + j, 1 + j] = dev.J
    E, V = np.linalg.eig(H)
    k = np.argmax(np.abs(V[0, :]) ** 2 / np.sum(np.abs(V) ** 2, axis=0))
    return -2 * TWO_PI * E[k].imag, np.abs(V[0, k]) ** 2 / np.sum(np.abs(V[:, k]) ** 2)


# ------------------------------------------------------------ dynamics
def _ops(dev: Device):
    dims = [dev.nq] + [dev.nc] * dev.N
    def emb(op, k):
        ops = [qt.qeye(d) for d in dims]
        ops[k] = op
        return qt.tensor(ops)
    a = emb(qt.destroy(dev.nq), 0)
    b = [emb(qt.destroy(dev.nc), 1 + j) for j in range(dev.N)]
    return dims, a, b, emb


def pulse_shape(t, tau, t_rise):
    """0 at idle, 1 during reset; rises at t = 2 t_rise, falls at t = tau + 2 t_rise."""
    t0, t1 = 2 * t_rise, tau + 2 * t_rise
    return 0.5 * (np.tanh((t - t0) / t_rise) - np.tanh((t - t1) / t_rise))


def reset_run(dev: Device, tau, inp="f", n_t=600, t_extra=10.0):
    dims, a, b, emb = _ops(dev)
    n_q = a.dag() * a
    H0 = TWO_PI * (dev.alpha / 2 * a.dag() * a.dag() * a * a
                   + (dev.w_c - dev.w_c) * sum(bj.dag() * bj for bj in b)
                   + dev.g * (a.dag() * b[0] + a * b[0].dag())
                   + dev.J * sum(b[j].dag() * b[j + 1] + b[j] * b[j + 1].dag() for j in range(dev.N - 1)))
    det_idle, det_on = dev.w_idle - dev.w_c, dev.w_on - dev.w_c
    T = tau + 4 * dev.t_rise + t_extra
    tlist = np.linspace(0, T, n_t)
    coeff = lambda t: TWO_PI * (det_idle + (det_on - det_idle) * pulse_shape(t, tau, dev.t_rise))
    H = [H0, [n_q, coeff]]
    bN = b[-1]
    c_ops = [np.sqrt(dev.kappa * (1 + dev.nbar)) * bN, np.sqrt(dev.kappa * dev.nbar) * bN.dag(),
             np.sqrt(1 / dev.T1_q_ns) * a]
    # start: transmon in |inp>, chain thermal (in equilibrium with its bath)
    lev = {"g": 0, "e": 1, "f": 2}[inp]
    rho_c = [qt.thermal_dm(dev.nc, dev.nbar) for _ in range(dev.N)]
    rho0 = qt.tensor([qt.fock_dm(dev.nq, lev)] + rho_c)
    proj = [emb(qt.fock_dm(dev.nq, k), 0) for k in range(3)]
    res = qt.mesolve(H, rho0, tlist, c_ops, e_ops=proj,
                     options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 200000, "max_step": 0.02})
    P = np.array(res.expect).T          # columns g, e, f
    return tlist, P


def summarize(t, P):
    Pf, Pe = P[-1, 2], P[-1, 1]
    Lf = np.trapezoid(P[:, 2], t)
    return dict(Pf=float(Pf), Pe=float(Pe), Lf=float(Lf))


def convergence(tau=30.0):
    base = Device()
    out = {}
    for label, dev in [("q3 c2", replace(base, nq=3, nc=2)),
                       ("q3 c3", replace(base, nq=3, nc=3)),
                       ("q4 c3", replace(base, nq=4, nc=3))]:
        t, P = reset_run(dev, tau, "f")
        out[label] = (t, P)
    ref = out["q4 c3"][1]
    for k, (t, P) in out.items():
        print(f"  {k}: final P_f={P[-1,2]:.3e} P_e={P[-1,1]:.3e}  L_f={np.trapezoid(P[:,2], t):.4f} ns  "
              f"max|dP| vs q4c3 = {np.max(np.abs(P - ref)):.2e}")
    return out


if __name__ == "__main__":
    dev = Device()
    print("Static analysis (decay rate of qubit-like mode):")
    for w in (6.0, 5.6, 5.3, 5.1, 4.91):
        g_ge, p_ge = static_rates(dev, w, "ge")
        g_ef, p_ef = static_rates(dev, w, "ef")
        print(f"  w_q={w:4.2f} GHz: Gamma_ge = {g_ge:.3e} /ns (T1 = {1/g_ge/1e3:10.3f} us, qubit wt {p_ge:.3f})"
              f" | Gamma_fe = {g_ef:.3e} /ns")
    g_off = static_rates(dev, dev.w_idle, "ge")[0]
    g_on = static_rates(dev, dev.w_on, "ge")[0]
    print(f"  on/off ratio = {g_on/g_off:.2e}; idle Purcell T1 limit = {1/g_off/1e6:.1f} ms")
    print("Convergence test (|f> input, tau = 30 ns):")
    convergence()
