"""P1/P2 review (IoT-PRISM, Noura and Salman, arXiv 2612.10484): is the official CICIoMT2024 train/test split a cut
in time of the same recordings? Read-only check on our ingested copy (data/interim/ciciomt/{train,test}.parquet).

IoT-PRISM (Appendix B.2) states that the published IAT column is a capture clock (x 20 for floods / x 10 gives the
date) and that the official test rows of a class start within a second of its last training row. Check: per class,
rows with IAT > 1e6 (non-clock zeros dropped); test 5th percentile >= train 95th percentile ("test bulk after train
bulk"); share of test rows after the last training row. Normal traffic: IAT x 10 read as Unix seconds gives the
training and test spans in hours. Output: outputs_v5/p1_audit/ciciomt_time_split.json."""
import json

import numpy as np
import pandas as pd

OUT = "D:/shield_run/outputs_v5/p1_audit/ciciomt_time_split.json"


def main():
    tr = pd.read_parquet("D:/shield_run/data/interim/ciciomt/train.parquet", columns=["IAT", "label"])
    te = pd.read_parquet("D:/shield_run/data/interim/ciciomt/test.parquet", columns=["IAT", "label"])
    res = {"per_class": {}}
    for lab in sorted(set(te.label)):
        a = tr.IAT[(tr.label == lab) & (tr.IAT > 1e6)].astype(float).values
        b = te.IAT[(te.label == lab) & (te.IAT > 1e6)].astype(float).values
        if len(a) < 10 or len(b) < 10:
            continue
        res["per_class"][lab] = {"n_train": int(len(a)), "n_test": int(len(b)),
                                 "test_bulk_after_train_bulk": bool(np.quantile(b, 0.05) >= np.quantile(a, 0.95)),
                                 "share_test_after_last_train": float(np.mean(b > a.max()))}
    pc = res["per_class"]
    res["classes"] = len(pc)
    res["classes_test_after_train"] = sum(v["test_bulk_after_train_bulk"] for v in pc.values())
    a = tr.IAT[(tr.label == "Benign") & (tr.IAT > 1e6)].astype(float).values * 10
    b = te.IAT[(te.label == "Benign") & (te.IAT > 1e6)].astype(float).values * 10
    res["benign"] = {"train_hours": float((a.max() - a.min()) / 3600), "test_hours": float((b.max() - b.min()) / 3600),
                     "train_start_unix": float(a.min()), "train_end_unix": float(a.max()),
                     "test_start_unix": float(b.min()), "test_end_unix": float(b.max()),
                     "share_test_after_last_train": float(np.mean(b > a.max()))}
    json.dump(res, open(OUT, "w"), indent=1)
    print(res["classes_test_after_train"], "of", res["classes"], "classes: test after train;", res["benign"])


if __name__ == "__main__":
    main()
