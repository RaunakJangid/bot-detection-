"""P1 open risk (Yang, SSRN 7669118, Sec. 5.3 / App. F): the real-home detectors' lab threshold is the 1% quantile of
IoT-23 VALIDATION benign scores, and most IoT-23 benign flows are mislabelled scans. Does the real-home FPR change when
the threshold is set without them? Read-only, saved scores only (outputs_v4/regime/unsw.npz, scripts/68).

The validation slice is rebuilt exactly as scripts/48 and 68: sample.parquet -> featurize -> dedup_mask -> rng(7) < 0.15.
Its labels must equal unsw.npz yv. Scan-like = the candidate benign flows of scripts/110/121 (TCP, S0/REJ/RSTO/RSTOS0/SH,
from the capture's infected host). Per model: lab threshold on all validation benign (must reproduce P1's per-model
real-home FPR) and on validation benign without scan-like flows; real-home FPR over the three days at each; lab
recall on IoT-23 validation attacks at each. The models were still TRAINED on the published labels (not retrained).
Output: outputs_v5/p1_audit/realhome_threshold_without_scans.json."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shield.data.preprocess import dedup_mask, row_hash
from shield.utils.config import Paths

OUT = Path("D:/shield_run/outputs_v5/p1_audit/realhome_threshold_without_scans.json")
_l = lambda f: (lambda s: (s.loader.exec_module(m := importlib.util.module_from_spec(s)), m)[1])(
    importlib.util.spec_from_file_location(f[:-3], Path(__file__).with_name(f)))


def main():
    u48, m110 = _l("48_unsw_realhome.py"), _l("110_p1audit_fp_attribution.py")
    P = Paths(False)
    df = pd.read_parquet(P.v3 / "iot23" / "sample.parquet")
    bot = df[df.y == 1].groupby("capture").oh.agg(lambda s: s.value_counts().index[0]).to_dict()
    cand = ((df.y == 0) & (df.oh == df.capture.map(bot)) & (df.proto == "tcp")
            & df.conn_state.isin(m110.SCAN_STATES)).to_numpy()
    A, names = u48.i23.featurize(df)
    A = A[:, [j for j, n in enumerate(names) if not n.startswith("svc_")]]
    y = df.y.to_numpy()
    k, _ = dedup_mask(row_hash(pd.DataFrame(np.nan_to_num(A, nan=-9.0))), y)
    yk, ck, capk = y[k], cand[k], df.capture.to_numpy()[k]
    vm = np.random.default_rng(7).random(len(yk)) < 0.15
    yv, cv, capv = yk[vm], ck[vm], capk[vm]
    Z = np.load("D:/shield_run/outputs_v4/regime/unsw.npz", allow_pickle=True)
    assert len(yv) == len(Z["yv"]) and (yv.astype(int) == Z["yv"].astype(int)).all(), "validation slice not reproduced"
    days = [str(d) for d in Z["days"]]
    ben = yv == 0
    res = {"n_val_benign": int(ben.sum()), "n_val_benign_scanlike": int((ben & cv).sum()),
           "share_scanlike": float((ben & cv).sum() / ben.sum()), "n_val_attack": int((~ben).sum()), "models": {}}
    print(f"validation benign {ben.sum():,}, scan-like {(ben & cv).sum():,} ({100 * res['share_scanlike']:.1f}%)")
    for i, m in enumerate(Z["models"]):
        sv = Z["sv"][i].astype(np.float64); u = np.concatenate([Z[f"u_{d}"][i] for d in days]).astype(np.float64)
        t_all = np.quantile(sv[ben], 0.99); t_cln = np.quantile(sv[ben & ~cv], 0.99)
        r = {"t_all": float(t_all), "t_clean": float(t_cln),
             "home_fpr_all": float((u > t_all).mean()), "home_fpr_clean": float((u > t_cln).mean()),
             "val_recall_all": float((sv[~ben] > t_all).mean()), "val_recall_clean": float((sv[~ben] > t_cln).mean()),
             "val_fpr_clean_benign_at_t_all": float((sv[ben & ~cv] > t_all).mean()),
             # mechanism check: where the scan-like flows sit relative to the old (all-normal) 99th percentile
             "scanlike_share_above_t_all": float((sv[ben & cv] > t_all).mean()),
             "share_of_above_t_all_that_is_scanlike": float((sv[ben & cv] > t_all).sum() / max(1, (sv[ben] > t_all).sum())),
             "scanlike_share_above_t_clean": float((sv[ben & cv] > t_cln).mean()),
             "scanlike_score_median": float(np.median(sv[ben & cv])) if (ben & cv).any() else None,
             "clean_benign_score_median": float(np.median(sv[ben & ~cv])),
             # score-level comparison (user question 2026-12-17): where each group sits, median and upper tail
             "scanlike_q": {q: float(np.quantile(sv[ben & cv], q)) for q in (0.5, 0.9, 0.99)},
             "clean_q": {q: float(np.quantile(sv[ben & ~cv], q)) for q in (0.5, 0.9, 0.99)},
             "scanlike_mean": float(sv[ben & cv].mean()), "clean_mean": float(sv[ben & ~cv].mean()),
             "attack_median": float(np.median(sv[~ben]))}
        res["models"][str(m)] = r
        print(f"{str(m):14s} t {t_all:.4f} -> {t_cln:.4f} | home FPR {100 * r['home_fpr_all']:5.2f}% -> "
              f"{100 * r['home_fpr_clean']:5.2f}% | val recall {100 * r['val_recall_all']:5.1f}% -> "
              f"{100 * r['val_recall_clean']:5.1f}% | clean val benign FPR at old t {100 * r['val_fpr_clean_benign_at_t_all']:.2f}%")
    M = res["models"].values()
    res["summary"] = {"home_fpr_all_range": [min(x["home_fpr_all"] for x in M), max(x["home_fpr_all"] for x in M)],
                      "home_fpr_clean_range": [min(x["home_fpr_clean"] for x in M), max(x["home_fpr_clean"] for x in M)],
                      "home_fpr_all_median": float(np.median([x["home_fpr_all"] for x in M])),
                      "home_fpr_clean_median": float(np.median([x["home_fpr_clean"] for x in M]))}
    print(res["summary"])
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
