"""How large is the |f>-state ZZ shift between an ancilla and a neighbouring data transmon?

delta_zeta = shift of the data qubit's 0->1 frequency when the ancilla is in |f> rather than |g>:
    zeta_k = (E[k,1] - E[k,0]) - (E[0,1] - E[0,0])   for ancilla level k (k=1: usual ZZ, k=2: |f>)
Energies are dressed eigenvalues of Duffing transmons, identified by maximum overlap.

Two architectures:
 (A) fixed capacitive coupling g between ancilla and data (e.g. IBM-style fixed-frequency, or
     a flux-tunable pair at its idle point)
 (B) a tunable coupler between them, biased where the |1,1> ZZ vanishes (the usual idle choice).
     The question is how much |f>-state ZZ remains at that point.
Outputs: printed tables, analysis/zz_log.txt via redirect.
"""
import numpy as np
from itertools import product

N = 5   # levels per transmon


def duffing(w, a):
    n = np.arange(N)
    return w * n + 0.5 * a * n * (n - 1)


def ops():
    b = np.diag(np.sqrt(np.arange(1, N)), 1)
    return b, b.T


def dressed(H, labels, dims):
    E, V = np.linalg.eigh(H)
    out = {}
    for lab in labels:
        idx = np.ravel_multi_index(lab, dims)
        k = int(np.argmax(np.abs(V[idx, :]) ** 2))
        out[lab] = E[k]
    return out


def zz_direct(wa, wd, aa, ad, g):
    b, bd = ops()
    I = np.eye(N)
    H = (np.kron(np.diag(duffing(wa, aa)), I) + np.kron(I, np.diag(duffing(wd, ad)))
         + g * (np.kron(b + bd, b + bd)))
    labs = [(k, j) for k in range(3) for j in range(2)]
    E = dressed(H, labs, (N, N))
    return [(E[(k, 1)] - E[(k, 0)]) - (E[(0, 1)] - E[(0, 0)]) for k in (1, 2)]


def zz_coupler(wa, wd, wc, aa, ad, ac, ga, gd, gad):
    b, bd = ops()
    I = np.eye(N)
    k3 = lambda A, B, C: np.kron(np.kron(A, B), C)
    x = b + bd
    H = (k3(np.diag(duffing(wa, aa)), I, I) + k3(I, np.diag(duffing(wc, ac)), I)
         + k3(I, I, np.diag(duffing(wd, ad)))
         + ga * k3(x, x, I) + gd * k3(I, x, x) + gad * k3(x, I, x))
    labs = [(k, 0, j) for k in range(3) for j in range(2)]
    E = dressed(H, labs, (N, N, N))
    return [(E[(k, 0, 1)] - E[(k, 0, 0)]) - (E[(0, 0, 1)] - E[(0, 0, 0)]) for k in (1, 2)]


def main():
    MHz = 1e-3   # energies in GHz; print in MHz/kHz
    print("(A) fixed coupling. alpha = -0.30 GHz for both. zeta_1 = usual ZZ, zeta_2 = |f>-state ZZ")
    print(f"{'g (MHz)':>8} {'Delta (GHz)':>11} {'zeta_1 (kHz)':>13} {'zeta_2 (MHz)':>13} {'ratio':>7}")
    for g, D in product((3, 5, 10, 15), (-0.8, -0.5, -0.2, 0.2, 0.5, 0.8)):
        z1, z2 = zz_direct(5.0 + D, 5.0, -0.30, -0.30, g * MHz)
        print(f"{g:8.0f} {D:11.2f} {z1*1e6:13.1f} {z2*1e3:13.3f} {z2/z1:7.1f}")
    print()
    print("(B) tunable coupler, ancilla 5.0, data 5.6 GHz (Delta = -0.6 GHz), alpha = -0.2 GHz,"
          " g_qc = 100 MHz, g_ad = 7 MHz.")
    print("    Coupler swept; the row where |zeta_1| is smallest is the usual idle point.")
    print(f"{'w_c (GHz)':>9} {'zeta_1 (kHz)':>13} {'zeta_2 (MHz)':>13}")
    rows = []
    for wc in np.linspace(6.3, 8.0, 69):
        z1, z2 = zz_coupler(5.0, 5.6, wc, -0.2, -0.2, -0.2, 0.1, 0.1, 0.007)
        rows.append((wc, z1, z2))
    for wc, z1, z2 in rows[::6]:
        print(f"{wc:9.3f} {z1*1e6:13.1f} {z2*1e3:13.3f}")
    i = int(np.argmin([abs(r[1]) for r in rows]))
    wc, z1, z2 = rows[i]
    print(f"zero-ZZ idle point: w_c = {wc:.3f} GHz, zeta_1 = {z1*1e6:.1f} kHz, "
          f"|f>-state zeta_2 = {z2*1e3:.3f} MHz")


if __name__ == "__main__":
    main()
