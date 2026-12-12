"""Leakage-aware Pauli-frame simulation of the rotated surface code with a dynamical reset.

Same reset interface as qec_sim.py (P_f(tau), P_e(tau), L_f(tau), tau), but now with full
X and Z error tracking, so leakage-conditioned *phase* errors can be studied.

Circuit per round (standard hook-safe N/Z CNOT order, as in Stim's generated circuits):
    reset ancillas (duration tau)  [residual leak P_f, residual excitation P_e,
                                    optional during-reset hazard on neighbouring data]
    data idle for T_cyc = tau + t_gates + t_meas (Pauli-twirled T1/T2)
    H on X-ancillas, 4 CNOT layers, H on X-ancillas, measure ancillas
Memory experiment in the Z or X basis, with perfect data initialisation and noisy final
data readout.

Leakage model: Pauli + leakage flag. A CNOT with a leaked partner applies a uniformly random
Pauli to the computational qubit and transports leakage with prob p_transport. A leaked qubit
reads out randomly. Data leakage seeps back with prob p_seep per round (random Pauli).
Ancilla leakage is removed by the next reset, except for the residual P_f(tau).

Decoding: MWPM (PyMatching) on Stim's detector error model for the *same* circuit with the
leakage replaced by its Pauli approximation. This is a leakage-unaware decoder with priors
matched to the reset, as in current experiments.
"""
from dataclasses import dataclass, replace
import numpy as np
import stim
import pymatching


@dataclass
class SCParams:
    d: int = 3
    rounds: int = 15
    basis: str = "Z"            # memory basis: 'Z' (detects X errors) or 'X' (detects Z errors)
    T1_data_ns: float = 50e3
    T2_data_ns: float = 40e3
    t_gates_ns: float = 4 * 40 + 2 * 25
    t_meas_ns: float = 500.0
    p1: float = 5e-4
    p2: float = 2e-3
    p_meas: float = 5e-3
    p_leak_gate: float = 1e-4
    p_transport: float = 0.05
    p_seep: float = 0.03
    q_e: float = 0.5            # prob. a non-leaked ancilla enters reset in |e>
    tau_ns: float = 100.0
    # input-resolved reset residuals (P_f, P_e after reset | input state), see reset_models.py
    Pf_g: float = 0.0
    Pe_g: float = 0.0
    Pf_e: float = 0.0
    Pe_e: float = 0.0
    Pf_f: float = 0.0
    Pe_f: float = 0.0
    # per-neighbour Z-error prob. from the |f>-state ZZ shift during reset, given the input
    pZ_e: float = 0.0           # nonzero only for f-mediated resets
    pZ_f: float = 0.0


# ------------------------------------------------------------------ layout
class Layout:
    def __init__(self, d):
        self.d = d
        data = [(x, y) for x in range(1, 2 * d, 2) for y in range(1, 2 * d, 2)]
        self.data = data
        idx = {q: i for i, q in enumerate(data)}
        anc = []
        for x in range(0, 2 * d + 1, 2):
            for y in range(0, 2 * d + 1, 2):
                typ = "X" if ((x + y) // 2) % 2 == 0 else "Z"
                interior = 0 < x < 2 * d and 0 < y < 2 * d
                top_bot = (y in (0, 2 * d)) and 0 < x < 2 * d and typ == "X"
                left_right = (x in (0, 2 * d)) and 0 < y < 2 * d and typ == "Z"
                if interior or top_bot or left_right:
                    anc.append(((x, y), typ))
        assert len(anc) == d * d - 1, len(anc)
        self.nd = len(data)
        self.anc = anc
        self.na = len(anc)
        self.nq = self.nd + self.na
        # hook errors (last two CNOTs) must run perpendicular to the logical of the same type:
        # X logical is vertical -> X hooks horizontal; Z logical horizontal -> Z hooks vertical
        # Hook errors (last two CNOTs of a check) must run perpendicular to the logical of the
        # same type: X logical vertical -> X hooks horizontal; Z logical horizontal -> Z hooks
        # vertical. Verified: circuit distance = d (shortest_graphlike_error). Fixed 2026-12-12.
        x_order = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
        z_order = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        self.layers = [[] for _ in range(4)]   # list of (control, target) qubit indices
        self.anc_data = []
        for k, ((x, y), typ) in enumerate(anc):
            a = self.nd + k
            order = x_order if typ == "X" else z_order
            nbrs = []
            for l, (dx, dy) in enumerate(order):
                q = (x + dx, y + dy)
                if q in idx:
                    nbrs.append(idx[q])
                    self.layers[l].append((a, idx[q]) if typ == "X" else (idx[q], a))
            self.anc_data.append(nbrs)
        self.x_anc = np.array([self.nd + k for k, (_, t) in enumerate(anc) if t == "X"])
        self.z_anc = np.array([self.nd + k for k, (_, t) in enumerate(anc) if t == "Z"])
        self.layers = [np.array(L).T for L in self.layers]   # shape (2, n_pairs)
        # logical operators: find a data row/column commuting with the opposite-type checks
        self.logical = {}
        lines = [[idx[(x, y)] for y in range(1, 2 * d, 2)] for x in range(1, 2 * d, 2)] + \
                [[idx[(x, y)] for x in range(1, 2 * d, 2)] for y in range(1, 2 * d, 2)]
        for L, other in (("Z", "X"), ("X", "Z")):
            for line in lines:
                ok = all(len(set(line) & set(self.anc_data[k])) % 2 == 0
                         for k, (_, t) in enumerate(anc) if t == other)
                if ok:
                    self.logical[L] = line
                    break
        assert set(self.logical) == {"X", "Z"}
        # (data, ancilla) adjacency list for the hazard channel
        self.adj = np.array([(q, k) for k in range(self.na) for q in self.anc_data[k]])

    def sector(self, basis):
        """Ancilla indices (0..na-1) whose detectors are deterministic in this basis."""
        return np.array([k for k, (_, t) in enumerate(self.anc) if t == basis])


def _idle_probs(p: SCParams):
    T = p.tau_ns + p.t_gates_ns + p.t_meas_ns
    px = (1 - np.exp(-T / p.T1_data_ns)) / 4
    pz = max(0.0, (1 - np.exp(-T / p.T2_data_ns)) / 2 - px)
    return px, px, pz


# ------------------------------------------------------- Stim decoder circuit
def stim_circuit(p: SCParams, lay: Layout):
    """Pauli approximation of the same circuit, used for decoder priors (and verification)."""
    c = stim.Circuit()
    D = list(range(lay.nd))
    A = list(range(lay.nd, lay.nq))
    XA, ZA = list(lay.x_anc), list(lay.z_anc)
    sec = lay.sector(p.basis)
    c.append("R" if p.basis == "Z" else "RX", D)
    px, py, pz = _idle_probs(p)
    q_f = min(0.5, p.Pf_g + 8 * p.p_leak_gate)          # rough leaked-input probability
    q_e = (1 - q_f) * p.q_e
    q_g = 1 - q_f - q_e
    Pe_avg = q_g * p.Pe_g + q_e * p.Pe_e + q_f * p.Pe_f
    Pf_avg = q_g * p.Pf_g + q_e * p.Pf_e + q_f * p.Pf_f
    Pe_eff = min(0.5, Pe_avg + 0.5 * Pf_avg)
    lamZ = q_e * p.pZ_e + q_f * p.pZ_f
    lamX = 0.0
    for r in range(p.rounds):
        c.append("R", A)
        if Pe_eff > 0:
            c.append("X_ERROR", A, Pe_eff)
        for q, k in lay.adj:
            if lamZ > 0:
                c.append("Z_ERROR", [int(q)], lamZ)
            if lamX > 0:
                c.append("X_ERROR", [int(q)], lamX)
        c.append("PAULI_CHANNEL_1", D, [px, py, pz])
        c.append("H", XA)
        c.append("DEPOLARIZE1", XA, p.p1)
        for L in lay.layers:
            pairs = [int(v) for pr in L.T for v in pr]
            c.append("CX", pairs)
            c.append("DEPOLARIZE2", pairs, p.p2)
        c.append("H", XA)
        c.append("DEPOLARIZE1", XA, p.p1)
        c.append("X_ERROR", A, p.p_meas)
        c.append("M", A)
        for k in sec:
            rec_now = stim.target_rec(-lay.na + k)
            if r == 0:
                c.append("DETECTOR", [rec_now])
            else:
                c.append("DETECTOR", [rec_now, stim.target_rec(-2 * lay.na + k)])
    c.append("X_ERROR" if p.basis == "Z" else "Z_ERROR", D, p.p_meas)
    c.append("M" if p.basis == "Z" else "MX", D)
    for k in sec:
        targets = [stim.target_rec(-lay.nd + q) for q in lay.anc_data[k]]
        targets.append(stim.target_rec(-lay.nd - lay.na + k))
        c.append("DETECTOR", targets)
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-lay.nd + q) for q in lay.logical[p.basis]], 0)
    return c


def build_decoder(p: SCParams, lay: Layout):
    dem = stim_circuit(p, lay).detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)


# ------------------------------------------------------- leakage simulator
def _rand_pauli(rng, shape):
    k = rng.integers(0, 4, size=shape)       # 0 I, 1 X, 2 Y, 3 Z
    return (k == 1) | (k == 2), (k == 2) | (k == 3)


def sample(p: SCParams, lay: Layout, S: int, rng):
    X = np.zeros((S, lay.nq), bool)
    Z = np.zeros((S, lay.nq), bool)
    L = np.zeros((S, lay.nq), bool)
    D = np.arange(lay.nd)
    A = np.arange(lay.nd, lay.nq)
    sec = lay.sector(p.basis)
    px, py, pz = _idle_probs(p)
    meas = np.zeros((p.rounds, S, len(sec)), bool)
    q_adj, k_adj = lay.adj[:, 0], lay.adj[:, 1]
    for r in range(p.rounds):
        # --- reset ancillas, resolved by input state
        f_in = L[:, A].copy()
        e_in = ~f_in & (rng.random((S, lay.na)) < p.q_e)
        g_in = ~f_in & ~e_in
        Pf = np.where(f_in, p.Pf_f, np.where(e_in, p.Pf_e, p.Pf_g))
        Pe = np.where(f_in, p.Pe_f, np.where(e_in, p.Pe_e, p.Pe_g))
        X[:, A] = False; Z[:, A] = False
        L[:, A] = rng.random((S, lay.na)) < Pf
        X[:, A] |= (~L[:, A]) & (rng.random((S, lay.na)) < Pe)
        if p.pZ_e > 0 or p.pZ_f > 0:
            pz_anc = np.where(f_in, p.pZ_f, np.where(e_in, p.pZ_e, 0.0))   # (S, na)
            hits = rng.random((S, len(q_adj))) < pz_anc[:, k_adj]
            for j in range(len(q_adj)):          # data may neighbour several ancillas
                Z[:, q_adj[j]] ^= hits[:, j]
        # --- data idle + seepage
        u = rng.random((S, lay.nd))
        X[:, D] ^= u < px + py
        Z[:, D] ^= (u >= px) & (u < px + py + pz)
        seep = L[:, D] & (rng.random((S, lay.nd)) < p.p_seep)
        rx, rz = _rand_pauli(rng, (S, lay.nd))
        X[:, D] ^= seep & rx; Z[:, D] ^= seep & rz
        L[:, D] &= ~seep
        # --- H on X ancillas
        _hadamard(rng, p, X, Z, L, lay.x_anc)
        # --- CNOT layers
        for pairs in lay.layers:
            _cx_layer(rng, p, X, Z, L, pairs[0], pairs[1])
        _hadamard(rng, p, X, Z, L, lay.x_anc)
        # --- measure ancillas
        out = X[:, A] ^ (rng.random((S, lay.na)) < p.p_meas)
        out = np.where(L[:, A], rng.random((S, lay.na)) < 0.5, out)
        meas[r] = out[:, sec]
    # final data readout
    flip = X[:, D] if p.basis == "Z" else Z[:, D]
    flip = flip ^ (rng.random((S, lay.nd)) < p.p_meas)
    flip = np.where(L[:, D], rng.random((S, lay.nd)) < 0.5, flip)
    final = np.stack([flip[:, lay.anc_data[k]].sum(1) % 2 == 1 for k in sec], axis=1)
    det = np.concatenate([meas[:1], meas[1:] ^ meas[:-1], (final ^ meas[-1])[None]], axis=0)
    det = det.transpose(1, 0, 2).reshape(S, -1)
    obs = flip[:, lay.logical[p.basis]].sum(1) % 2 == 1
    return det, obs


def _hadamard(rng, p, X, Z, L, q):
    xq, zq = X[:, q].copy(), Z[:, q].copy()
    X[:, q], Z[:, q] = zq, xq
    S = X.shape[0]
    e = rng.random((S, len(q))) < p.p1
    rx, rz = _rand_pauli(rng, (S, len(q)))
    X[:, q] ^= e & rx; Z[:, q] ^= e & rz


def _cx_layer(rng, p, X, Z, L, c, t):
    S = X.shape[0]
    n = len(c)
    xc, zc, lc = X[:, c], Z[:, c], L[:, c]
    xt, zt, lt = X[:, t], Z[:, t], L[:, t]
    normal = ~lc & ~lt
    xt = xt ^ (xc & normal)
    zc = zc ^ (zt & normal)
    # leaked control -> random Pauli on target, maybe transport
    m = lc & ~lt
    rx, rz = _rand_pauli(rng, (S, n))
    xt ^= m & rx; zt ^= m & rz
    lt = lt | (m & (rng.random((S, n)) < p.p_transport))
    m = lt & ~lc & ~(m & lt)          # leaked target (originally) -> random on control
    rx, rz = _rand_pauli(rng, (S, n))
    xc ^= m & rx; zc ^= m & rz
    lc = lc | (m & (rng.random((S, n)) < p.p_transport))
    # two-qubit depolarising
    e = normal & (rng.random((S, n)) < p.p2)
    k = rng.integers(1, 16, size=(S, n))
    a, b = k // 4, k % 4
    xc ^= e & ((a == 1) | (a == 2)); zc ^= e & ((a == 2) | (a == 3))
    xt ^= e & ((b == 1) | (b == 2)); zt ^= e & ((b == 2) | (b == 3))
    lc = lc | (rng.random((S, n)) < p.p_leak_gate)
    lt = lt | (rng.random((S, n)) < p.p_leak_gate)
    X[:, c], Z[:, c], L[:, c] = xc, zc, lc
    X[:, t], Z[:, t], L[:, t] = xt, zt, lt


def simulate(p: SCParams, shots: int, rng=None):
    rng = np.random.default_rng(rng)
    lay = Layout(p.d)
    det, obs = sample(p, lay, shots, rng)
    pred = build_decoder(p, lay).decode_batch(det.astype(np.uint8))[:, 0].astype(bool)
    PL = (pred != obs).mean()
    eps = 0.5 * (1 - max(1e-12, 1 - 2 * PL) ** (1.0 / p.rounds))
    return PL, eps


# ------------------------------------------------------------ verification
def verify(shots=40000):
    """With leakage switched off, the frame simulator must reproduce Stim's own sampler."""
    for d in (3, 5):
        for basis in ("Z", "X"):
            p = SCParams(d=d, basis=basis, p_leak_gate=0.0, q_e=1.0,
                         Pe_e=0.01, Pe_g=0.01, pZ_e=1e-3)
            lay = Layout(d)
            circ = stim_circuit(p, lay)
            m = build_decoder(p, lay)
            det_s, obs_s = circ.compile_detector_sampler().sample(shots, separate_observables=True)
            PL_stim = (m.decode_batch(det_s)[:, 0] != obs_s[:, 0]).mean()
            PL_mine = simulate(p, shots, rng=11)[0]
            nd = circ.num_detectors
            ok = abs(PL_stim - PL_mine) < 4 * np.sqrt(PL_stim * (1 - PL_stim) / shots) + 1e-4
            print(f"d={d} {basis}-memory: detectors={nd}, P_L stim={PL_stim:.4f}  mine={PL_mine:.4f}  "
                  f"{'OK' if ok else 'MISMATCH'}")


if __name__ == "__main__":
    verify()
