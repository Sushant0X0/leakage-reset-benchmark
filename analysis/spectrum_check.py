"""Check whether the transmon's g-e transition is hybridized with the auxiliary chain.

Uses only the parameters printed in the manuscript (Eqs. 2-5). In the single-excitation
sector, the Hamiltonian (2) reduces to an (N_f + 2) x (N_f + 2) matrix over
{|e,0..0>, |g,1_j>, |g,1_r>}. We diagonalise it and report how much qubit character
each dressed mode carries. If the qubit's |e> is spread over strongly damped modes,
the idle qubit has a Purcell-limited T1, so the reset is always on.

The e<->f manifold is treated the same way, with coupling sqrt(2) g (transmon matrix
element) and the bare transition at omega_ef.
"""
import numpy as np

GHz = 1.0  # work in GHz (cyclic); 2*pi factors cancel in the participation analysis

w_ge, alpha, w_r = 4.88, -0.26, 6.4
g_qf, J, g_qr = 0.25, 0.5, 0.15
w_ef = w_ge + alpha


def chain_freqs(N):
    j = np.arange(1, N + 1)
    return w_ef - 0.13 + 0.26 * (j - 1) / N  # Eq. (5)


def single_excitation_H(N, w_q, g_scale=1.0):
    wf = chain_freqs(N)
    dim = N + 2
    H = np.zeros((dim, dim))
    H[0, 0] = w_q
    H[1:N + 1, 1:N + 1] = np.diag(wf)
    for j in range(N - 1):
        H[1 + j, 2 + j] = H[2 + j, 1 + j] = J
    H[0, 1] = H[1, 0] = g_scale * g_qf
    H[0, N + 1] = H[N + 1, 0] = g_scale * g_qr
    H[N + 1, N + 1] = w_r
    return H


def report(N, w_q, g_scale, label):
    H = single_excitation_H(N, w_q, g_scale)
    E, V = np.linalg.eigh(H)
    part_q = V[0, :] ** 2
    part_chain = (V[1:N + 1, :] ** 2).sum(axis=0)
    part_r = V[N + 1, :] ** 2
    print(f"\n{label}  (N_f={N}, bare qubit transition {w_q:.3f} GHz)")
    print("  bare chain modes:", np.round(chain_freqs(N), 3))
    chain_only = np.linalg.eigvalsh(H[1:N + 1, 1:N + 1])
    print("  chain normal modes:", np.round(chain_only, 3),
          f"-> band {chain_only.min():.2f}-{chain_only.max():.2f} GHz")
    print("  dressed E (GHz) | qubit wt | chain wt | resonator wt")
    for e, a, b, c in zip(E, part_q, part_chain, part_r):
        print(f"   {e:7.3f}        | {a:7.3f}  | {b:7.3f}  | {c:7.3f}")
    k = np.argmax(part_q)
    return part_q[k], part_chain[k]


if __name__ == "__main__":
    print("=== Single-excitation hybridisation from manuscript parameters ===")
    for N in (3, 5, 7):
        qmax, cw = report(N, w_ge, 1.0, "g<->e manifold")
        print(f"  -> most qubit-like dressed state: {qmax:.2f} qubit, {cw:.2f} chain")
    qmax, cw = report(5, w_ef, np.sqrt(2), "e<->f manifold (sqrt2 g)")
    print(f"  -> most qubit-like dressed state: {qmax:.2f} qubit, {cw:.2f} chain")
    print("\nImplication: any chain mode linewidth kappa_f puts Purcell decay on the idle "
          "qubit of order (chain weight) x kappa_f. If chain weight is O(0.1-0.5), "
          "the idle T1 is a few times 1/kappa_f, i.e. nanoseconds. Coupling must be switchable.")
