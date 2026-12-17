"""P2 strengthening E2: BudgetBank (Dung, RiskGate-IDS, Int. J. Crit. Infrastruct. Prot. 54:100876, 2026, Sec. 3.9,
Algorithm 2) replayed on the P2 escalation streams, with and without escalation flooding. CPU only, no training.

BudgetBank, exactly as Algorithm 2: micro-batches of N flows; bank C_t = C_{t-1} + rho N_t (C_0 = 0); candidates =
flows with risk >= tau (tau = (1 - rho) quantile of calibration risk = the validation 90th percentile of student
entropy here, rho = 10%); local cap L_t = floor(min(1, lambda rho) N_t); B_t = min(|candidates|, L_t, floor(C_t));
escalate the top-B_t candidates by risk; C_t -= B_t. lambda in {1.5, 2.5 (their setting), 4}; N in {300, 1,000,
10,000 (their micro-batch)}.
Compared with the three P2 rules on the same streams: fixed threshold (entropy > tau), moving threshold (running 90th
percentile of the previous 300 entropies, scripts/85), quota (moving threshold + at most 30 escalations among the
previous 300 flows, scripts/88).
Streams and attack exactly as scripts/88: CICIoMT2024 6-class and 19-class (teacher expert, fixed random order),
IoT-23 1-1 (ensemble expert, time order), 5 student seeds; injection ratio in {0 (no attack), 0.1, 0.25, 0.5, 1, 2,
3.2}, spread and burst; plus 'quiet_burst' (RiskGate's motivating case): 10,000 genuine flows with entropy below
tau first (the bank fills), then the whole injection as one flood, then the remaining genuine flows.
Per rule: overall escalated share; the most escalations in any 300 consecutive flows (the quota allows 30); share of
300-flow windows above 30; worst 1,000-flow block share and its capacity ratio mu_c(e) / mu_c(0.10) (batch 256,
scripts/88); genuine flows escalated; macro-F1 on genuine flows.
Output: outputs_v5/p2/budgetbank/replay.json."""
import importlib.util
import json
from pathlib import Path

import numpy as np

OUT = Path("D:/shield_run/outputs_v5/p2/budgetbank"); OUT.mkdir(parents=True, exist_ok=True)
RHO_B, Q, W = 0.10, 30, 300
LAMBDAS, NBATCH = (1.5, 2.5, 4.0), (300, 1000, 10000)
QUIET = 10_000                                       # quiet flows (student entropy below tau) before the flood
ATTACK = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.2)
_l = lambda f: (lambda s: (s.loader.exec_module(m := importlib.util.module_from_spec(s)), m)[1])(
    importlib.util.spec_from_file_location(f[:-3], Path(__file__).with_name(f)))
m85, m88 = _l("85_p2v4_cap_quality.py"), _l("88_p2v4_escalation_attack.py")


def budgetbank(H, tau, lam, N, rho=RHO_B):
    esc = np.zeros(len(H), bool); C = 0.0; bank_max = 0.0
    for a in range(0, len(H), N):
        h = H[a:a + N]; Nt = len(h); C += rho * Nt; bank_max = max(bank_max, C)
        cand = np.flatnonzero(h >= tau)
        B = min(len(cand), int(np.floor(min(1.0, lam * rho) * Nt)), int(np.floor(C)))
        if B > 0:
            esc[a + cand[np.argsort(-h[cand], kind="stable")[:B]]] = True
        C -= B
    return esc, bank_max


def window_stats(esc):
    cs = np.r_[0, np.cumsum(esc)]; w = cs[W:] - cs[:-W]
    return int(w.max()), float((w > Q).mean())


def main():
    from shield.utils.config import Paths
    P = Paths(False); T = json.load(open("D:/shield_run/outputs_v5/p2/throughput_v4.json"))
    cost = {"ciciomt_category": ("ciciomt_category", "teacher"), "ciciomt_attack": ("ciciomt_attack", "teacher"),
            "iot23_1-1": ("iot23_capture_shift", "ensemble")}
    rows = []
    for st, seed, (y, pe, ps, Hv, Ht) in m88.streams(P):
        ck, ex = cost[st]; ms, mt = T[ck]["256"]["student_fp32"]["throughput"], T[ck]["256"][ex]["throughput"]
        ratio = lambda e: (1 / ms + 0.10 / mt) / (1 / ms + e / mt)
        tv = np.quantile(Hv, 0.9); n = len(y); top = np.flatnonzero(Ht >= np.quantile(Ht, 0.9))
        for rho in ATTACK:
            for pattern in (("none",) if rho == 0 else ("spread", "burst", "quiet_burst")):
                if rho == 0:
                    H, mask = Ht, np.zeros(n, bool)
                elif pattern == "quiet_burst":            # RiskGate's motivating case: quiet period fills the bank, then a flood
                    rng = np.random.default_rng(1000 * seed + int(100 * rho) + 7)
                    k = int(round(rho * n)); quiet = np.flatnonzero(Ht < tv)
                    qi = np.sort(rng.choice(quiet, min(QUIET, len(quiet)), replace=False))
                    gi = np.setdiff1d(np.arange(n), qi); src = rng.choice(top, k, replace=True)
                    order = np.r_[qi, gi]                 # genuine flows reordered: quiet ones first
                    H = np.r_[Ht[qi], Ht[src], Ht[gi]]; mask = np.r_[np.zeros(len(qi), bool), np.ones(k, bool), np.zeros(len(gi), bool)]
                    y_, pe_, ps_ = y[order], pe[order], ps[order]
                if pattern in ("spread", "burst"):       # identical draws to scripts/88
                    rng = np.random.default_rng(1000 * seed + int(100 * rho) + (pattern == "burst"))
                    k = int(round(rho * n)); src = rng.choice(top, k, replace=True); mask = m88.inject(n, k, pattern, rng)
                    H = np.empty(n + k); H[~mask] = Ht; H[mask] = Ht[src]
                if pattern != "quiet_burst":
                    y_, pe_, ps_ = y, pe, ps
                g = ~mask
                rules = {"fixed": (H > tv, None), "moving": (m85.online(H, tv), None), "quota": (m88.quota(H, tv), None)}
                for lam in LAMBDAS:
                    for N in NBATCH:
                        rules[f"bank_l{lam}_N{N}"] = budgetbank(H, tv, lam, N)
                for name, (esc, bank_max) in rules.items():
                    wmax, wover = window_stats(esc); blk = max(m85.blocks(esc))
                    rows.append({"setting": st, "seed": seed, "attack": rho, "pattern": pattern, "rule": name,
                                 "e": float(esc.mean()), "win300_max": wmax, "win300_over_share": wover,
                                 "block_max": blk, "ratio_worst": ratio(blk), "ratio_win300": ratio(wmax / W),
                                 "genuine_escalated": float(esc[g].mean()),
                                 "f1_genuine": m85.mf1(y_, np.where(esc[g], pe_, ps_)), "bank_max": bank_max})
                q = [r for r in rows[-len(rules):]]
                print(st, seed, rho, pattern, " | ".join(f"{r['rule']} {r['win300_max']}/{r['ratio_worst']:.2f}"
                                                         for r in q if r["rule"] in ("fixed", "moving", "quota", "bank_l2.5_N300",
                                                                                     "bank_l2.5_N10000")), flush=True)
    summ = {}
    for key in sorted({(r["setting"], r["attack"], r["pattern"], r["rule"]) for r in rows}):
        R = [r for r in rows if (r["setting"], r["attack"], r["pattern"], r["rule"]) == key]
        summ["|".join(map(str, key))] = {k: float(np.median([r[k] for r in R])) for k in R[0]
                                         if isinstance(R[0][k], (int, float)) and k not in ("seed", "attack")}
    json.dump({"rows": rows, "summary": summ}, open(OUT / "replay.json", "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
