"""|f>-state ZZ along the flux trajectory of the switchable reset (device_model.Device).

The ancilla idles at 6.00 GHz and is tuned to w_on = 4.91 GHz for the reset (alpha = -0.22 GHz,
tanh edges, t_rise = 2 ns). A data neighbour sits at w_d (alpha_d = -0.20 GHz), coupled either
  (A) directly, g = 5 MHz, or
  (B) through a tunable coupler held at the bias that minimises the idle ZZ.
The chain is left out: it dresses the ancilla but does not couple to the data qubit.

P1  static: zeta_1(w_a) and zeta_f(w_a) over the trajectory, for several w_d. The value at w_on
    multiplies the |f> dwell during the hold. Points within 3g of a level crossing are flagged.
P2  dynamic: Schroedinger evolution of the two transmons through the actual ramp, from the four
    inputs |g,g>, |g,e>, |e,g>, |f,g>, |f,e> (ancilla, data). Reports the probability of leaving
    the input's dressed state (swap / Landau-Zener errors) and the conditional phase picked up
    by the data qubit when the ancilla is in |f>, ramps only (hold excluded).
Output: analysis/zz_path_log.txt via redirect.
"""
import numpy as np
from scipy.linalg import expm, eigh

N = 5
W_IDLE, W_ON, ALPHA_A, ALPHA_D = 6.00, 4.91, -0.22, -0.20
T_RISE = 2.0
TWO_PI = 2 * np.pi


def duff(w, a):
    n = np.arange(N)
    return w * n + 0.5 * a * n * (n - 1)


b = np.diag(np.sqrt(np.arange(1, N)), 1)
x = b + b.T
I = np.eye(N)


def H_direct(wa, wd, g=0.005):
    return (np.kron(np.diag(duff(wa, ALPHA_A)), I) + np.kron(I, np.diag(duff(wd, ALPHA_D)))
            + g * np.kron(x, x))


def H_coupler(wa, wd, wc, gq=0.10, gad=0.007, ac=-0.2):
    k3 = lambda A, B, C: np.kron(np.kron(A, B), C)
    return (k3(np.diag(duff(wa, ALPHA_A)), I, I) + k3(I, np.diag(duff(wc, ac)), I)
            + k3(I, I, np.diag(duff(wd, ALPHA_D)))
            + gq * k3(x, x, I) + gq * k3(I, x, x) + gad * k3(x, I, x))


def zetas(H, dims, lab):
    """lab(k, j) -> bare index tuple. Returns zeta_1, zeta_f (GHz) and the minimum overlap of
    the assigned dressed states (low overlap = near a crossing, assignment unreliable)."""
    E, V = eigh(H)
    en, ov = {}, []
    for k in range(3):
        for j in range(2):
            idx = np.ravel_multi_index(lab(k, j), dims)
            p = np.abs(V[idx, :]) ** 2
            m = int(np.argmax(p))
            en[(k, j)] = E[m]
            ov.append(p[m])
    z = lambda k: (en[(k, 1)] - en[(k, 0)]) - (en[(0, 1)] - en[(0, 0)])
    return z(1), z(2), min(ov)


def best_coupler(wd):
    grid = np.linspace(6.6, 8.5, 77)
    zs = [abs(zetas(H_coupler(W_IDLE, wd, wc), (N, N, N), lambda k, j: (k, 0, j))[0]) for wc in grid]
    return grid[int(np.argmin(zs))]


def static(wd):
    wa_grid = np.linspace(4.85, 6.05, 241)
    wc = best_coupler(wd)
    rows = []
    for wa in wa_grid:
        zA = zetas(H_direct(wa, wd), (N, N), lambda k, j: (k, j))
        zB = zetas(H_coupler(wa, wd, wc), (N, N, N), lambda k, j: (k, 0, j))
        rows.append((wa, zA, zB))
    return wc, rows


def shape(t, tau):
    t0, t1 = 2 * T_RISE, tau + 2 * T_RISE
    return 0.5 * (np.tanh((t - t0) / T_RISE) - np.tanh((t - t1) / T_RISE))


def ramp_errors(Hfun, dims, lab, wd, dt=0.005):
    """Evolve through ramp-on (0..4 t_rise + margin) and ramp-off with a zero-length hold
    removed: we run the on-ramp and the off-ramp separately and compose them, with the hold
    replaced by free evolution at w_on in the dressed basis (which only adds dynamical phases
    that cancel in the error measures used here)."""
    T = 6 * T_RISE
    ts = np.arange(0, T, dt)
    up = 0.5 * (1 + np.tanh((ts - 3 * T_RISE) / T_RISE))
    def evolve(profile):
        U = np.eye(np.prod(dims), dtype=complex)
        for s in profile:
            wa = W_IDLE + (W_ON - W_IDLE) * s
            U = expm(-1j * TWO_PI * Hfun(wa, wd) * dt) @ U
        return U
    U_up, U_dn = evolve(up), evolve(up[::-1])
    E0, V0 = eigh(Hfun(W_IDLE, wd))
    E1, V1 = eigh(Hfun(W_ON, wd))
    def dressed(V, k, j):
        idx = np.ravel_multi_index(lab(k, j), dims)
        return V[:, int(np.argmax(np.abs(V[idx, :]) ** 2))]
    out = {}
    for k, j in ((0, 0), (0, 1), (1, 0), (2, 0), (2, 1)):
        psi0 = dressed(V0, k, j)
        a_on = abs(dressed(V1, k, j).conj() @ (U_up @ psi0)) ** 2
        psi = U_dn @ dressed(V1, k, j)
        a_back = abs(dressed(V0, k, j).conj() @ psi) ** 2
        out[(k, j)] = (1 - a_on, 1 - a_back)
    # conditional phase on the data when the ancilla is in |f>, ramps only:
    # arg of <f1|U|f1> <f0|U|f0>* relative to the same with the ancilla in |g>, minus the
    # adiabatic dynamical phases of the uncoupled problem cancels because it is a ZZ combination.
    def amp(U, Va, Vb, k, j):
        return dressed(Vb, k, j).conj() @ (U @ dressed(Va, k, j))
    phi = 0.0
    for U, Va, Vb in ((U_up, V0, V1), (U_dn, V1, V0)):
        c = (amp(U, Va, Vb, 2, 1) * np.conj(amp(U, Va, Vb, 2, 0))
             * np.conj(amp(U, Va, Vb, 0, 1)) * amp(U, Va, Vb, 0, 0))
        phi += np.angle(c)
    return out, phi


def main():
    WD = [4.30, 4.55, 5.20, 5.50, 5.75]
    print("P1  static |f>-state ZZ. (A) direct g = 5 MHz; (B) coupler at its idle min-ZZ bias.")
    print("    zeta at idle (6.00) and at the reset point (4.91); max |zeta_f| on the path away from")
    print("    crossings (dressed-state overlap > 0.9). Units: MHz.")
    print(f"{'w_d':>5} | {'A: zf idle':>10} {'zf on':>8} {'max zf':>8} | {'w_c':>5} "
          f"{'B: zf idle':>10} {'zf on':>8} {'max zf':>8} | crossings (A)")
    for wd in WD:
        wc, rows = static(wd)
        idle = rows[-1] if abs(rows[-1][0] - W_IDLE) < abs(rows[0][0] - W_IDLE) else rows[0]
        idle = min(rows, key=lambda r: abs(r[0] - W_IDLE))
        on = min(rows, key=lambda r: abs(r[0] - W_ON))
        okA = [r for r in rows if r[1][2] > 0.9]
        okB = [r for r in rows if r[2][2] > 0.9]
        mA = max(abs(r[1][1]) for r in okA) * 1e3
        mB = max(abs(r[2][1]) for r in okB) * 1e3
        cross = sorted({round(r[0], 2) for r in rows if r[1][2] <= 0.9})
        crs = (f"{cross[0]:.2f}-{cross[-1]:.2f} GHz ({len(cross)} pts)") if cross else "none"
        print(f"{wd:5.2f} | {idle[1][1]*1e3:10.3f} {on[1][1]*1e3:8.3f} {mA:8.3f} | {wc:5.2f} "
              f"{idle[2][1]*1e3:10.3f} {on[2][1]*1e3:8.3f} {mB:8.3f} | {crs}", flush=True)
    print()
    print("P2  ramp dynamics, direct coupling g = 5 MHz. Error = 1 - population left in the")
    print("    input's dressed state after the on-ramp / after the off-ramp. phi_f = conditional")
    print("    phase on the data from the two ramps when the ancilla is in |f> (rad).")
    for wd in WD:
        errs, phi = ramp_errors(H_direct, (N, N), lambda k, j: (k, j), wd)
        s = "  ".join(f"|{'gef'[k]}{'ge'[j]}>: {e[0]:.1e}/{e[1]:.1e}" for (k, j), e in errs.items())
        print(f"w_d={wd:.2f}  {s}  phi_f={phi:+.3f}", flush=True)


if __name__ == "__main__":
    main()
