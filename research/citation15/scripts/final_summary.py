"""Collect the final numbers from saved result files only (no training, no new evaluation) -> results/final/summary.json"""
import json, os
D = "results/cite15/dist/"; g = lambda p: json.load(open(p))
K = ["logscore", "crps_k0.01", "crps_k1.0", "ae_med_k0.01", "ae_med_k1.0", "pinball_k1.0", "is80_k1.0", "poisson_dev_mean", "cover50", "cover80", "cover90", "pit_max_dev", "frac_actual_zero"]
pick = lambda t: {k: g(f"{D}{t}.json")["test"][k] for k in K}
C = ["logscore", "crps_k1.0", "ae_med_k1.0", "poisson_dev_mean"]
S = {"generated_from": "saved result files; nothing was retrained", "stopped": "2026-12-15 23:35 JST, owner instruction",
 "final_distribution_model_wpool3": {"test_2011": {t: pick(f"d_{t}_wpool3_2011") for t in ("full", "content")},
   "test_2010_pool_weights_fitted_on_the_same_year": {t: pick(f"base_{t}_wpool3_2010") for t in ("full", "content")},
   "climatology_2011": pick("d_full_clim_2011"), "bands_full_2011": g(D + "d_full_wpool3_2011.json")["test"]["bands"]},
 "point_model_L1_test_2011": {t: {k: g(f"results/cite15/err01_{t}_l1_2011.json")["test"][k] for k in ("n", "gm_err_factor", "median_err_factor", "within2x", "within1_5x", "spearman_aux")} for t in ("full", "content")},
 "references_R1_not_adopted": {f"{t}_{y}": g(f"{D}cmp_r1_{t}_wpool3_{y}__vs__base_{t}_wpool3_{y}.json") for t in ("full", "content") for y in (2011, 2010)},
 "references_R1c_incomplete": {"content_2011": g(D + "cmp_c_r1c_content_wpool3_2011__vs__c_base_content_wpool3_2011.json"), "full_2011": None, "content_2010": None, "full_2010": None}}
def cut(d):  # keep the primary metrics of each paired comparison
    return None if d is None else {k: v for k, v in (d.get("metrics", d)).items() if k in C or not isinstance(v, (dict, list))}
for s in ("references_R1_not_adopted", "references_R1c_incomplete"): S[s] = {k: cut(v) for k, v in S[s].items()}
os.makedirs("results/final", exist_ok=True); json.dump(S, open("results/final/summary.json", "w"), indent=1, ensure_ascii=False)
