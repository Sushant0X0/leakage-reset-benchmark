# Residual excitation, leakage dwell time and the surface-code logical error

Simulation code for the paper *What should a qubit reset be optimized for? Residual
excitation, leakage dwell time and the surface-code logical error* (S. Sharma).

## Contents

| File | What it does |
|---|---|
| `analysis/minimal_model.py` | Three-level thermal rate model and its calibration on the ablation data |
| `analysis/reset_models.py` | Input-resolved reset residuals and the ZZ phase-error probability |
| `analysis/surface_sim.py` | Rotated surface-code memory with Pauli noise and leakage flags (Stim + PyMatching) |
| `analysis/run_surface_study.py` | Logical error against reset duration and against the \|f>-state ZZ shift |
| `analysis/tef_study.py` | Effect of the e→f transfer-pulse length on the crossover |
| `analysis/crossover_theory.py` | Closed-form crossover and its test against simulation |
| `analysis/d7_study.py` | Distance-7 runs |
| `analysis/device_model.py`, `device_study.py` | Switchable multi-mode reset: Lindblad trajectories and code-level performance |
| `analysis/spectrum_check.py` | Dressed spectrum of the original (always-on) parameter set |
| `analysis/zz_estimate.py`, `zz_path.py` | \|f>-state ZZ estimates and errors along the flux excursion |
| `analysis/paper_figures.py` | Figures 1–4 of the paper |

## Running

```bash
pip install -r requirements.txt
bash analysis/rerun_all.sh
```

Results are written to `analysis/` and figures to `figures/`. The surface-code and
device studies take a few hours on a desktop machine; each script can also be run on
its own. Tested with Python 3.13, QuTiP 5.3, Stim 1.16 and PyMatching 2.4.

## License

MIT (see `LICENSE`).
