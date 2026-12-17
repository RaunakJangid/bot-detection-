# Paper tables: where each printed value comes from

Each table of the two papers is exported, exactly as printed, to `results/paper_tables/<paper>/table_<number>.csv`
(with `index.csv` giving the caption and notes). The papers' builders read only the result files listed here, so a
reader can trace every printed value to a script. Raw datasets are not redistributed; all are public.

## P1: When the Alarm Threshold Breaks (IEEE IoT-J), builder version v11

| Table | Content | Result file(s) | Script(s) |
|---|---|---|---|
| I | closest studies | literature only | |
| II | data, settings and model counts | `outputs_v4/exp12_v4.json` (`n_models`) | `scripts/70_v4_exp12.py` |
| III | experimental design | text only | |
| IV | lab threshold vs Step 1, per group | `outputs_v4/exp12_v4.json` | `scripts/70_v4_exp12.py` |
| V | where the IoT-23 false alarms fall | `outputs_v5/p1_audit/fp_attribution.json` | `scripts/110_p1audit_fp_attribution.py` |
| VI | ROC-AUC vs R*1% in Case 2, with and without scan-like flows | `outputs_v5/p1_audit/auc_label_sensitivity.json`, `case2_label_sensitivity.json` | `scripts/132_p1_auc_label_sensitivity.py`, `scripts/121_p1_case2_label_sensitivity.py` |
| VII | attack flows in the commissioning window | `outputs_v4/regime_v4.json` (`F_contamination`) | `scripts/67_regime_v4_analysis.py` |
| VIII | label-free signals for Case 2 | `outputs_v5/reanalysis_v5.json` (`A5`) | `scripts/72_v5_reanalysis.py` |
| IX | live ablation | `outputs_v4/live_v4_summary.json`, `outputs_v5/live_v5_summary.json` | `scripts/71_live_v4_summary.py`, `scripts/75_v5_live_summary.py` |
| X | procedure on the nRF52832 | `mcu/board_results_v2.json` | `scripts/80_export_live_mcu.py` (firmware export), board log |
| XI | published results next to this work | published papers; this work from the files above | |

Real-home per-model rates in the text are computed in the builder from `outputs_v4/regime/unsw.npz`
(`scripts/68_unsw_v4_dump.py`) and checked against `exp12_v4.json`.

## P2: Bounded Escalation and Controller Placement (IEEE TNSM), builder version v10

Filled in when the v10 build is final.
