#!/usr/bin/env bash
# Reproduce every result in the paper, in dependency order.
# Usage: bash analysis/rerun_all.sh      (set PY to choose the Python interpreter)
# Results (*.json, logs) are written to analysis/, figures to figures/.
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
echo "== minimal model";  $PY minimal_model.py     > minimal_log.txt
echo "== spectrum";       $PY spectrum_check.py    > spectrum_log.txt
echo "== ZZ estimates";   $PY zz_estimate.py       > zz_log.txt
echo "== ZZ along path";  $PY zz_path.py           > zz_path_log.txt
echo "== surface code";   $PY run_surface_study.py > surface_log.txt
echo "== t_ef study";     $PY tef_study.py
echo "== crossover";      $PY crossover_theory.py
echo "== d = 7";          $PY d7_study.py
echo "== device";         $PY device_study.py      > device_log.txt
echo "== figures";        $PY paper_figures.py
echo "== ALL DONE"
