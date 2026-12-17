"""P2 results-comparison table: the instances of Mohanty and Sahoo (CPE 2024, e8254), solved exactly and by our search.

Model: failure-foresight capacitated placement of Killi and Rao (their Eq. 4-13; scripts/57): K reference controllers
per switch, closest assignment, a controller's load = sum of the loads of all switches that list it at any level,
capacity U = 7,800 kreq/s; objective = worst latency from a switch to its K-th closest controller.
Instances as in their Sec. 5: Topology Zoo Abilene, ATT North America (AttMpls), GEANT (Geant2012), IRIS (Iris);
latency = shortest path over the links, haversine distance at 200 km/ms (fixed loader of 2026-11-19; with it our
exact optimum equals their published AT&T values 15.671 ms (K = 2, k = 2) and 15.109 ms (K = 3, k = 4));
switch loads U(400, 500) kreq/s, seeded (their draws are not published); K = 2 (one failure), K = 3 (two failures);
controller counts k as in their Tables 8 and 9.
Two versions per instance:
  uncap: no capacity check. This is what their fitness function (Algorithm 1) scores: nearest assignment, no load
         test. Exact optimum by binary search on z with a covering ILP (scripts/124).
  cap:   capacity enforced (their Eq. 10). Exact optimum by the Killi-Rao ILP of scripts/57 (HiGHS, 600 s limit).
Search: ga, pso, sa, gwo, gwo_sa, pso_sa, hybrid_eho_aco (tuned settings of v3), 10 seeds x 20,000 evaluations.
Published values of Mohanty and Sahoo (Tables 8, 9, 27) are stored in PUB for the comparison.
Usage: 125_mohanty_matched_search.py [workers] | --analyse"""

import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("D:/shield_run/outputs_v5/p2/mohanty_matched")
NETS = {"Abilene": "Abilene", "AT&T": "AttMpls", "GEANT": "Geant2012", "IRIS": "Iris"}
KS = {2: {"Abilene": range(2, 8), "AT&T": range(2, 8), "GEANT": range(3, 8), "IRIS": range(3, 8)},
      3: {"Abilene": range(3, 8), "AT&T": range(3, 8), "GEANT": range(4, 9), "IRIS": range(4, 9)}}
ALGS = ("ga", "pso", "sa", "gwo", "gwo_sa", "pso_sa", "hybrid_eho_aco")
SEEDS, U = 10, 7800.0
# Budget: 20,000 by default; MOHANTY_BUDGET=2000 matches their setting (100 iterations x population 20, Table 7).
BUDGET = int(os.environ.get("MOHANTY_BUDGET", 20_000))
SUFFIX = "" if BUDGET == 20_000 else f"_b{BUDGET}"
BIG = 1e12

# Mohanty and Sahoo, CPE 2024: Worst-SCL (ms), Table 8 (r = 2) and Table 9 (r = 3); GWO equals HPSOSA in their tables.
PUB = {2: {"Abilene": {"Optimal": [18.146, 11.977, 9.6687, 8.2056, 5.693, 5.6378],
                       "SA": [18.391, 12.38, 10.17, 8.5729, 5.987, 5.984],
                       "EGA": [18.2068, 12.22, 9.85, 8.3759, 5.85, 5.79],
                       "PSO": [18.2065, 12.26, 9.868, 8.38, 5.88, 5.8],
                       "HPSOSA/GWO": [18.189, 11.998, 9.708, 8.2132, 5.73, 5.67]},
           "AT&T": {"Optimal": [15.671, 13.72, 9.16, 9.002, 7.536, 7.214],
                    "SA": [15.68, 14.02, 9.46, 9.302, 7.771, 7.452],
                    "EGA": [15.674, 13.94, 9.33, 9.15, 7.68, 7.345],
                    "PSO": [15.673, 13.94, 9.37, 9.152, 7.69, 7.384],
                    "HPSOSA/GWO": [15.672, 13.92, 9.28, 9.11, 7.64, 7.314]},
           "GEANT": {"Optimal": [14.393, 12.14, 11.958, 11.536, 10.42],
                     "SA": [14.588, 12.48, 12.502, 11.981, 10.835],
                     "EGA": [14.472, 12.41, 12.252, 11.682, 10.74],
                     "PSO": [14.473, 12.43, 12.37, 11.794, 10.779],
                     "HPSOSA/GWO": [14.417, 12.34, 12.11, 11.64, 10.63]},
           "IRIS": {"Optimal": [1.47, 1.34, 1.23, 1.18, 1.06],
                    "SA": [1.54, 1.438, 1.363, 1.298, 1.2],
                    "EGA": [1.50, 1.381, 1.2914, 1.227, 1.147],
                    "PSO": [1.51, 1.386, 1.297, 1.234, 1.15],
                    "HPSOSA/GWO": [1.485, 1.358, 1.241, 1.2, 1.1]}},
       3: {"Abilene": {"Optimal": [12.665, 10.18, 8.2088, 7.518, 7.0912],
                       "SA": [12.881, 10.62, 8.58, 7.84, 7.35],
                       "EGA": [12.78, 10.46, 8.43, 7.67, 7.25],
                       "PSO": [12.78, 10.45, 8.46, 7.69, 7.28],
                       "HPSOSA/GWO": [12.75, 10.41, 8.4, 7.63, 7.2]},
           "AT&T": {"Optimal": [17.261, 15.109, 12.886, 10.377, 9.136],
                    "SA": [17.392, 15.437, 13.26, 10.702, 9.571],
                    "EGA": [17.316, 15.286, 12.981, 10.434, 9.371],
                    "PSO": [17.318, 15.297, 12.98, 10.452, 9.39],
                    "HPSOSA/GWO": [17.314, 15.275, 12.96, 10.394, 9.276]},
           "GEANT": {"Optimal": [14.458, 13.582, 12.636, 11.903, 10.571],
                     "SA": [14.614, 13.967, 12.981, 12.394, 11.06],
                     "EGA": [14.512, 13.735, 12.784, 12.012, 10.78],
                     "PSO": [14.578, 13.756, 12.81, 12.091, 10.84],
                     "HPSOSA/GWO": [14.5, 13.609, 12.68, 11.938, 10.64]},
           "IRIS": {"Optimal": [1.78, 1.56, 1.38, 1.29, 1.20],
                    "SA": [1.87, 1.68, 1.53, 1.45, 1.36],
                    "EGA": [1.815, 1.613, 1.45, 1.353, 1.274],
                    "PSO": [1.817, 1.62, 1.46, 1.367, 1.28],
                    "HPSOSA/GWO": [1.79, 1.58, 1.396, 1.31, 1.22]}}}
# Their Table 27: average execution time (s); i7-8700, MATLAB.
PUB_TIME = {"Abilene": {"Optimal": 1.0335, "SA": 0.3509, "EGA": 0.3186, "PSO": 0.2129, "HPSOSA": 0.5166, "GWO": 0.2645},
            "AT&T": {"Optimal": 5.1546, "SA": 1.6052, "EGA": 1.5075, "PSO": 0.7705, "HPSOSA": 2.3439, "GWO": 0.9002},
            "GEANT": {"Optimal": 54.123, "SA": 3.5199, "EGA": 3.8226, "PSO": 2.3749, "HPSOSA": 5.7268, "GWO": 2.7596},
            "IRIS": {"Optimal": 83.138, "SA": 3.7907, "EGA": 4.1869, "PSO": 2.2717, "HPSOSA": 6.3686, "GWO": 2.6158}}


def _load(name):
    s = importlib.util.spec_from_file_location(name[:-3].replace("-", "_"), HERE / name)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


_W = {}


def _init():
    sys.path.insert(0, str(HERE.parent / "src"))
    from shield.placement.runner import topology_and_latency, tuned_cfg
    from shield.utils.config import Paths, load_config
    from shield.utils.io import load_json
    _W["kr"], _W["m124"] = _load("57_killi_rao.py"), _load("124_mohanty_matched.py")
    P = Paths(False)
    _W["pcfg"], _W["tuned"] = load_config("placement", False), load_json(P.v3 / "placement" / "tuned_params.json")
    _W["tuned_cfg"] = tuned_cfg
    cache = str(HERE.parent / "data" / "topologies")
    _W["inst"] = {}
    for lab, name in NETS.items():
        topo, D = topology_and_latency(name, cache)
        L = np.random.default_rng(7800 + topo.n).uniform(400.0, 500.0, topo.n)
        _W["inst"][lab] = (np.ascontiguousarray(D), L)


class _Topo:
    pass


class Prob:
    """Closest-assignment FFCCP score; U = BIG gives the uncapacitated version their fitness function scores."""

    def __init__(self, D, L, k, K, cap):
        self.D, self.lam, self.L, self.n, self.k, self.K, self.U = D, L, L, len(D), k, K, (U if cap else BIG)

    def __call__(self, C):
        return float(_W["kr"].ffccp_z(self.D, self.L, np.asarray(C, np.int64), self.K, self.U))


def _search(task):
    lab, K, k, mode, alg, seed = task
    from shield.placement.runner import run_algorithm
    D, L = _W["inst"][lab]
    prob = Prob(D, L, k, K, mode == "cap")
    t = time.time()
    if alg == "pso_sa":                 # as in scripts/82: PSO for 70% of the budget, then SA (scripts/58), default cfg
        if "ext" not in _W:
            _W["ext"] = _load("58_ffccp_extended.py")
        best, F, _ = _W["ext"].run_pso_sa(prob, _W["pcfg"], seed, BUDGET)
    else:
        res = run_algorithm(alg, prob, _Topo(), _W["tuned_cfg"](_W["pcfg"], alg, _W["tuned"]), seed, budget=BUDGET)
        best, F = res.best, res.best_F
    return {"net": lab, "K": K, "k": k, "mode": mode, "alg": alg, "seed": seed, "C": np.asarray(best).tolist(),
            "z": float(F), "seconds": time.time() - t}


def _exact(task):
    lab, K, k, mode = task
    D, L = _W["inst"][lab]
    t = time.time()
    if mode == "uncap":
        z, C = _W["m124"].exact_uncap(D, k, K)
        r = {"z": z, "C": C.tolist(), "status": 0}
    else:
        r = _W["kr"].milp_ffccp(D, L, k, K, time_limit=1800) or {"z": None}      # 57 uses U = 7,800
    return {"net": lab, "K": K, "k": k, "mode": mode, "n": len(D), **r, "seconds": time.time() - t,
            "min_k_lower_bound": int(np.ceil(K * L.sum() / U))}


def _init_light():
    if "inst" not in _W:
        _init()


def run(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    inst = [(lab, K, k, "uncap") for K in (2, 3) for lab in NETS for k in KS[K][lab]]
    # cap mode: their k values are mostly below the capacity lower bound ceil(K sum L / U) (no feasible plan exists),
    # so the capacitated instances use k = LB .. LB + 4 for every network and K.
    _init_light()
    for K in (2, 3):
        for lab in NETS:
            lb = int(np.ceil(K * _W["inst"][lab][1].sum() / U))
            inst += [(lab, K, k, "cap") for k in range(max(lb, K), max(lb, K) + 5)]
    ex_f, sr_f = OUT / "exact.jsonl", OUT / f"search_runs{SUFFIX}.jsonl"
    done_ex = {(r["net"], r["K"], r["k"], r["mode"]) for r in map(json.loads, open(ex_f))} if ex_f.exists() else set()
    done_sr = ({(r["net"], r["K"], r["k"], r["mode"], r["alg"], r["seed"]) for r in map(json.loads, open(sr_f))}
               if sr_f.exists() else set())
    tasks = [(lab, K, k, m, a, s) for lab, K, k, m in inst for a in ALGS for s in range(SEEDS)
             if (lab, K, k, m, a, s) not in done_sr]
    print(f"{len(inst)} instances, {len(tasks)} search runs to do", flush=True)
    with mp.get_context("spawn").Pool(workers, initializer=_init) as pool:
        with open(ex_f, "a") as f:
            for r in pool.imap_unordered(_exact, [t for t in inst if t not in done_ex]):
                f.write(json.dumps(r) + "\n"); f.flush(); print("exact", r["net"], r["K"], r["k"], r["mode"], r.get("z"),
                                                              flush=True)
        with open(sr_f, "a") as f:
            for i, r in enumerate(pool.imap_unordered(_search, tasks, chunksize=4)):
                f.write(json.dumps(r) + "\n"); f.flush()
                if i % 500 == 0:
                    print(i, r["net"], r["K"], r["k"], r["mode"], r["alg"], round(r["z"], 4), flush=True)


if __name__ == "__main__":
    if "--analyse" in sys.argv:
        print("analysis is in scripts/126")
    else:
        run(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
