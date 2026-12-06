"""Milestone 3, Member B: export per-edge scores for error analysis.

Member A's CSVs hold one row of metrics per run, which is enough for the
easy-vs-HeaRT comparison and the seed variance, but not for questions about
single edges ("which test links does GAE miss?", "how do models do on pairs
with no common neighbour?"). This script re-trains the models with Member A's
code and settings and saves every score.

What is saved (results/m3/scores/, ignored by git because it is large):
    <dataset>_<model>_seed<k>.npz
        valid_pos (P,)  valid_hard (P, K)  valid_easy (N,)
        test_pos  (P,)  test_hard  (P, K)  test_easy  (N,)
    <dataset>_meta.npz
        test_pos / valid_pos edge lists, node degrees, CN and AA of every
        positive edge (computed on the training graph only)

What is committed (small):
    results/m3/per_edge_ranks.csv.gz
        one row per test positive, model, seed and setting:
        dataset, model, seed, setting, edge_id, u, v, score, rank
    results/m3/export_check.csv
        metrics recomputed from the saved scores, next to Member A's numbers
        for the same seed, to show that the re-run reproduces them.

Models and settings
    CN, AA      deterministic, one "seed"
    GAE, VGAE   PyG defaults (32 -> 16, lr 0.01, 400 epochs). This is the
                configuration with the best validation HeaRT MRR in Member A's
                runs (the tuned grid did worse), so it is the one we analyse.
    SEAL        Member A's chosen configuration (src/seal_model.py); slow,
                only with --models ... SEAL and a GPU. No PubMed (as in M2).

Usage (Colab, GPU recommended for SEAL; CN/AA/GAE/VGAE run on CPU in minutes)
    python src/export_scores_m3.py --datasets cora citeseer pubmed --seeds 5
    python src/export_scores_m3.py --datasets cora citeseer --models SEAL --seeds 3
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from evaluate import compute_metrics, ranks
from heart_data import check_no_leak, load_heart

SCORE_DIR = os.path.join("results", "m3", "scores")
RANKS_CSV = os.path.join("results", "m3", "per_edge_ranks.csv.gz")
CHECK_CSV = os.path.join("results", "m3", "export_check.csv")
A_RAW_CSV = os.path.join("results", "m3", "unified_raw_results.csv")

DETERMINISTIC = ("CN", "AA")
A_CONFIG = {"CN": "default", "AA": "default", "GAE": "default", "VGAE": "default"}


def _score_chunks(fn, edges, chunk=200_000):
    out = []
    for i in range(0, len(edges), chunk):
        s = fn(edges[i:i + chunk])
        if hasattr(s, "detach"):
            s = s.detach().cpu().numpy()
        out.append(np.asarray(s, dtype=np.float32).reshape(-1))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def score_all(fn, data) -> dict:
    """Scores of every positive and negative edge in validation and test."""
    out = {}
    for split in ("valid", "test"):
        hard = data.hard_neg[split]
        out[f"{split}_pos"] = _score_chunks(fn, data.pos(split))
        out[f"{split}_easy"] = _score_chunks(fn, data.easy_neg[split])
        out[f"{split}_hard"] = _score_chunks(fn, hard.reshape(-1, 2)).reshape(hard.shape[0], hard.shape[1])
    return out


def make_scorer(model: str, data, seed: int):
    if model in DETERMINISTIC:
        from baselines_m2 import HEURISTICS
        return HEURISTICS[model](data), A_CONFIG[model]
    if model in ("GAE", "VGAE"):
        from baselines_m2 import train_autoencoder
        return train_autoencoder(data, variational=(model == "VGAE"), seed=seed), A_CONFIG[model]
    if model == "SEAL":
        import seal_model
        if data.name not in seal_model.BEST_CONFIGS:
            raise ValueError(f"No SEAL configuration for {data.name}")
        cfg = seal_model.BEST_CONFIGS[data.name]
        x, edge_index = data.to_torch()
        fn, _ = seal_model.train_and_build_scorer(data, x, edge_index, cfg, seed)
        return fn, seal_model.config_name(cfg)
    raise ValueError(model)


def save_meta(data, out_dir=SCORE_DIR):
    from baselines_m2 import make_adamic_adar, make_common_neighbours
    cn, aa = make_common_neighbours(data), make_adamic_adar(data)
    deg = np.asarray(data.adj.sum(axis=1)).ravel().astype(np.int64)
    meta = {"degree": deg}
    for split in ("valid", "test"):
        p = data.pos(split)
        meta[f"{split}_pos_edges"] = p
        meta[f"{split}_pos_cn"] = cn(p).astype(np.int64)
        meta[f"{split}_pos_aa"] = aa(p).astype(np.float32)
    np.savez_compressed(os.path.join(out_dir, f"{data.name}_meta.npz"), **meta)


def per_edge_rows(dataset, model, seed, data, s) -> pd.DataFrame:
    """Rank of each test positive in both settings (1 = best, ties averaged as in evaluate.py)."""
    p = data.test_pos
    frames = []
    for setting, neg in (("easy", s["test_easy"]), ("heart", s["test_hard"])):
        frames.append(pd.DataFrame({
            "dataset": dataset, "model": model, "seed": seed, "setting": setting,
            "edge_id": np.arange(len(p)), "u": p[:, 0], "v": p[:, 1],
            "score": s["test_pos"], "rank": ranks(s["test_pos"], neg),
        }))
    return pd.concat(frames, ignore_index=True)


def a_reference(raw, dataset, model, config, seed, setting, split):
    if raw is None:
        return None
    m = raw[(raw.dataset == dataset) & (raw.model == model) & (raw.config == config) & (raw.seed == seed)
            & (raw.setting == setting) & (raw.split == split)]
    return m.iloc[0] if len(m) else None


def main(datasets, models, seeds, root):
    os.makedirs(SCORE_DIR, exist_ok=True)
    raw = pd.read_csv(A_RAW_CSV) if os.path.exists(A_RAW_CSV) else None
    rank_frames, checks = [], []
    if os.path.exists(RANKS_CSV):                 # keep rows of other models/datasets from earlier calls
        old = pd.read_csv(RANKS_CSV)
        rank_frames.append(old[~(old.dataset.isin(datasets) & old.model.isin(models))])
    if os.path.exists(CHECK_CSV):
        old = pd.read_csv(CHECK_CSV)
        checks.extend(old[~(old.dataset.isin(datasets) & old.model.isin(models))].to_dict("records"))

    for name in datasets:
        data = load_heart(name, root=root)
        check_no_leak(data, verbose=False)
        print(data.summary())
        save_meta(data)
        for model in models:
            if model == "SEAL" and name == "pubmed":
                print("  SEAL on PubMed skipped (no M2 test runs, compute budget)")
                continue
            for seed in ([0] if model in DETERMINISTIC else seeds):
                t0 = time.time()
                fn, config = make_scorer(model, data, seed)
                s = score_all(fn, data)
                np.savez_compressed(os.path.join(SCORE_DIR, f"{name}_{model}_seed{seed}.npz"), **s)
                rank_frames.append(per_edge_rows(name, model, seed, data, s))
                for split in ("valid", "test"):
                    for setting, neg in (("easy", s[f"{split}_easy"]), ("heart", s[f"{split}_hard"])):
                        m = compute_metrics(s[f"{split}_pos"], neg)
                        ref = a_reference(raw, name, model, config, seed, setting, split)
                        checks.append({"dataset": name, "model": model, "config": config, "seed": seed,
                                       "split": split, "setting": setting,
                                       "MRR_rerun": round(m["MRR"], 4), "AUC_rerun": round(m["AUC"], 4),
                                       "MRR_memberA": None if ref is None else ref["MRR"],
                                       "AUC_memberA": None if ref is None else ref["AUC"]})
                last = checks[-1]
                print(f"  {model:5s} seed {seed}: test heart MRR {last['MRR_rerun']:.2f} "
                      f"(Member A: {last['MRR_memberA']})  {time.time() - t0:.0f}s")

    pd.concat(rank_frames, ignore_index=True).to_csv(RANKS_CSV, index=False, compression="gzip")
    chk = pd.DataFrame(checks)
    chk["MRR_diff"] = chk["MRR_rerun"] - chk["MRR_memberA"]
    chk.to_csv(CHECK_CSV, index=False)
    print(f"\nSaved {RANKS_CSV} and {CHECK_CSV}")
    print("Largest |MRR difference| to Member A's runs:", np.nanmax(np.abs(chk["MRR_diff"].values.astype(float)))
          if chk["MRR_diff"].notna().any() else "n/a")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer", "pubmed"])
    ap.add_argument("--models", nargs="+", default=["CN", "AA", "GAE", "VGAE"])
    ap.add_argument("--seeds", type=int, default=5, help="seeds 0 .. n-1 for trained models (>= 3)")
    ap.add_argument("--root", default="data")
    a = ap.parse_args()
    if a.seeds < 3:
        raise SystemExit("Milestone 3 asks for at least 3 seeds")
    main(a.datasets, a.models, list(range(a.seeds)), a.root)
