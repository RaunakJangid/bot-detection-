#!/bin/bash
# Rerun of P2 Model A chain after the topology coordinate fix (2026-11-19). Each step resumes from its output.
set -e
cd /c/Users/Prakash/shield
PY=.venv/Scripts/python.exe
O=/d/shield_run/outputs_v5/p2
step() { echo "[$(date '+%F %T')] START $*"; "$@"; echo "[$(date '+%F %T')] END $1 $2"; }
step $PY scripts/78_p2v4_modelA.py 20 >> $O/modelA_v4.log 2>&1
step $PY scripts/81_p2v4_modelA_summary.py >> $O/modelA_summary.log 2>&1
step $PY scripts/94_p2v4_shift_search.py 20 >> $O/shift_search.log 2>&1
step $PY scripts/94_p2v4_shift_search.py 20 207,307,407 >> $O/shift_search_ext.log 2>&1
step $PY scripts/95_p2v4_shift_search_analysis.py >> $O/shift_search_stats.log 2>&1
step $PY scripts/113_p2v4_shift_feasibility.py >> $O/shift_feasibility.log 2>&1
step $PY scripts/106_p2v4_ehoaco_ablation_shift.py 20 >> $O/ablation_shift.log 2>&1
step $PY scripts/106_p2v4_ehoaco_ablation_shift.py --analyse >> $O/ablation_shift.log 2>&1
step $PY scripts/116_p2v4_ablation_budget_check.py >> $O/ablation_budget_check.log 2>&1
echo "[$(date '+%F %T')] CHAIN DONE"
