"""P1 review item (Strengthening Plan 1): is the ROC-AUC versus operating-point divergence robust to the contested
IoT-23 labels? Read-only; no earlier result file changes.

Per IoT-23 setting and model: test ROC-AUC (all benign flows; the median must reproduce auc_median of
outputs_v4/exp12_v4.json) and ROC-AUC without the candidate benign flows of scripts/110/121 (scan-like connection
attempts of the infected host labelled benign); R*_1% for both from scripts/121. Count of settings with
AUC >= 0.95 and R*_1% <= 0.10 under each labelling, over all 18 settings (CIC settings: original labels only).
Output: outputs_v5/p1_audit/auc_label_sensitivity.json."""
import glob
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path("D:/shield_run/outputs_v5/p1_audit/auc_label_sensitivity.json")
_l = lambda f: (lambda s: (s.loader.exec_module(m := importlib.util.module_from_spec(s)), m)[1])(
    importlib.util.spec_from_file_location(f[:-3], Path(__file__).with_name(f)))
m110 = _l("110_p1audit_fp_attribution.py")


def main():
    from shield.utils.config import Paths
    P = Paths(False)
    E = json.load(open("D:/shield_run/outputs_v4/exp12_v4.json"))
    LS = json.load(open("D:/shield_run/outputs_v5/p1_audit/case2_label_sensitivity.json"))
    df = pd.read_parquet(P.v3 / "iot23" / "sample.parquet", columns=["capture", "ts", "y", "oh", "proto", "conn_state"])
    bot = df[df.y == 1].groupby("capture").oh.agg(lambda s: s.value_counts().index[0]).to_dict()
    df["cand"] = (df.y == 0) & (df.oh == df.capture.map(bot)) & (df.proto == "tcp") & df.conn_state.isin(m110.SCAN_STATES)
    res = {}
    for s, v in E.items():
        if s == "real_home":
            continue
        row = {"auc_all_median": v["auc_median"], "rstar_all_median": v["rstar_median"]}
        f = f"D:/shield_run/outputs_v4/regime/{s}.npz"
        if s.startswith("iot23"):
            Z = np.load(f, allow_pickle=True)
            m = pd.DataFrame({"capture": Z["cap"], "ts": Z["ts"]}).merge(df, on=["capture", "ts"], how="left")
            yt = Z["yt"].astype(bool); cand = m.cand.values.astype(bool)
            aa, an = [], []
            for i in range(len(Z["models"])):
                st = Z["st"][i].astype(np.float64)
                aa.append(roc_auc_score(yt, st)); keep = ~(cand & ~yt); an.append(roc_auc_score(yt[keep], st[keep]))
            row.update(auc_all_check=float(np.median(aa)), auc_no_cand_median=float(np.median(an)),
                       rstar_no_cand_median=LS[s]["rstar_no_cand_median"])
            row["reproduces_exp12_auc"] = bool(abs(row["auc_all_check"] - v["auc_median"]) < 1e-6)
        res[s] = row
        print(f"{s[-48:]:48s} AUC {row['auc_all_median']:.3f} R* {row['rstar_all_median']:.2f} | no cand: AUC "
              f"{row.get('auc_no_cand_median', float('nan')):.3f} R* {row.get('rstar_no_cand_median', float('nan')):.2f} "
              f"| reproduces {row.get('reproduces_exp12_auc', '-')}", flush=True)
    hit = lambda a, r: a >= 0.95 and r <= 0.10
    summ = {"settings": len(res),
            "count_all": [s for s, r in res.items() if hit(r["auc_all_median"], r["rstar_all_median"])],
            "count_no_cand": [s for s, r in res.items()
                              if hit(r.get("auc_no_cand_median", r["auc_all_median"]), r.get("rstar_no_cand_median", r["rstar_all_median"]))],
            "count_all_auc085_rstar050": [s for s, r in res.items() if r["auc_all_median"] >= 0.85 and r["rstar_all_median"] < 0.5]}
    print(summ)
    json.dump({"settings": res, "summary": summ}, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
