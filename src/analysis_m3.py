"""Milestone 3, Member B: error analysis, figures and tables.

Part 1 needs only Member A's results (results/m3/unified_raw_results.csv):
  1. drop        easy vs HeaRT performance, mean +- std over seeds, % drop
  2. seeds       variance across seeds, how often a GNN beats the heuristics
  3. tuning      default vs tuned GAE/VGAE (validation-only selection check)

Part 2 needs the per-edge scores from src/export_scores_m3.py:
  4. cn_buckets  MRR / Hits@10 by number of common neighbours (0, 1-2, >=3)
                 and by endpoint degree; CN of the hard negatives
  5. failures    test links one model gets right and another gets wrong,
                 per-edge instability across seeds, example table
  6. fusion      GAE + CN score fusion, weight chosen on validation only

Outputs
  results/m3/analysis/*.csv, *.md   tables (markdown ready for the report)
  results/m3/figures/*.png          figures (300 dpi)

Usage
  python src/analysis_m3.py              # everything that the available files allow
  python src/analysis_m3.py --part 1     # only the parts based on Member A's CSV
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

RAW = os.path.join("results", "m3", "unified_raw_results.csv")
SCORE_DIR = os.path.join("results", "m3", "scores")
RANKS_CSV = os.path.join("results", "m3", "per_edge_ranks.csv.gz")
OUT = os.path.join("results", "m3", "analysis")
FIG = os.path.join("results", "m3", "figures")

DATASETS = ["cora", "citeseer", "pubmed"]
MODELS = ["CN", "AA", "GAE", "VGAE", "SEAL"]
GNNS = ["GAE", "VGAE", "SEAL"]
# fixed categorical order: a model keeps its colour in every figure
COLORS = {"CN": "#257de0", "AA": "#f47230", "GAE": "#00b894", "VGAE": "#f2a600", "SEAL": "#ee7fac",
          "GAE+CN": "#6a4ce2"}
SETTING_COLORS = {"easy": "#84b9f3", "heart": "#1757ac"}
SETTING_LABEL = {"easy": "Random negatives (easy)", "heart": "HeaRT hard negatives"}
CN_BUCKETS = [(0, 0, "0"), (1, 2, "1–2"), (3, np.inf, "≥3")]
DS_LABEL = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}
DEG_BUCKETS = [(0, 1, "1"), (2, 3, "2–3"), (4, 9, "4–9"), (10, np.inf, "≥10")]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "axes.edgecolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666", "legend.frameon": False})
    return plt


def fmt(mean, std, nd=2):
    if pd.isna(mean):
        return "–"
    return f"{mean:.{nd}f} ± {std:.{nd}f}" if not pd.isna(std) else f"{mean:.{nd}f}"


def save_table(df: pd.DataFrame, name: str, md_df: pd.DataFrame | None = None):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    md = (md_df if md_df is not None else df)
    with open(os.path.join(OUT, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write(_to_markdown(md) + "\n")
    print(f"  table  -> {OUT}/{name}.csv/.md")


def _to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def save_fig(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, f"{name}.pdf"), bbox_inches="tight")
    print(f"  figure -> {FIG}/{name}.png/.pdf")


def load_raw() -> pd.DataFrame:
    raw = pd.read_csv(RAW)
    raw["dataset"] = raw["dataset"].str.lower()
    return raw


def select_configs(raw: pd.DataFrame) -> pd.DataFrame:
    """One configuration per dataset and model, chosen on VALIDATION HeaRT MRR only.

    Candidates are configurations with test runs for >= 3 seeds (heuristics: the single
    deterministic run). The test split plays no part in the choice.
    """
    rows = []
    for (ds, model), g in raw.groupby(["dataset", "model"]):
        n_test = g[g.split == "test"].groupby("config").seed.nunique()
        min_seeds = 1 if model in ("CN", "AA") else 3
        cands = n_test[n_test >= min_seeds].index
        if len(cands) == 0:
            continue
        v = (g[(g.split == "valid") & (g.setting == "heart") & g.config.isin(cands)]
             .groupby("config").MRR.mean())
        best = v.idxmax()
        rows.append({"dataset": ds, "model": model, "config": best, "valid_heart_MRR": round(v[best], 2),
                     "n_seeds": int(n_test[best])})
    return pd.DataFrame(rows)


def final_runs(raw, chosen) -> pd.DataFrame:
    key = chosen[["dataset", "model", "config"]]
    return raw.merge(key, on=["dataset", "model", "config"])


def _order(models):
    return [m for m in MODELS if m in set(models)]


# ----------------------------------------------------------------------------
# 1. easy vs HeaRT drop
# ----------------------------------------------------------------------------

def part_drop(raw, chosen):
    print("\n[1] Easy vs HeaRT performance drop")
    fr = final_runs(raw, chosen)
    test = fr[fr.split == "test"]
    rows, md = [], []
    for (ds, model), g in test.groupby(["dataset", "model"]):
        for metric in ("AUC", "MRR", "Hits@10"):
            e = g[g.setting == "easy"][metric]
            h = g[g.setting == "heart"][metric]
            # per-seed drop, so the std of the drop is also available
            paired = g.pivot_table(index="seed", columns="setting", values=metric)
            rel = 100 * (paired["easy"] - paired["heart"]) / paired["easy"]
            rows.append({"dataset": ds, "model": model, "metric": metric, "n_seeds": len(paired),
                         "easy_mean": e.mean(), "easy_std": e.std(ddof=1),
                         "heart_mean": h.mean(), "heart_std": h.std(ddof=1),
                         "abs_drop": (paired["easy"] - paired["heart"]).mean(),
                         "rel_drop_pct": rel.mean(), "rel_drop_std": rel.std(ddof=1)})
    df = pd.DataFrame(rows)
    df["model"] = pd.Categorical(df.model, MODELS, ordered=True)
    df["dataset"] = pd.Categorical(df.dataset, DATASETS, ordered=True)
    df = df.sort_values(["metric", "dataset", "model"]).reset_index(drop=True)
    md = df.assign(**{
        "Easy": [fmt(a, b) for a, b in zip(df.easy_mean, df.easy_std)],
        "HeaRT": [fmt(a, b) for a, b in zip(df.heart_mean, df.heart_std)],
        "Drop (%)": [fmt(a, b, 1) for a, b in zip(df.rel_drop_pct, df.rel_drop_std)],
    })[["metric", "dataset", "model", "n_seeds", "Easy", "HeaRT", "Drop (%)"]]
    save_table(df.round(4), "drop_table", md)

    # Figure 1: easy vs HeaRT, MRR and Hits@10, one panel per dataset
    plt = _plt()
    metrics = ["MRR", "AUC"]
    dss = [d for d in DATASETS if d in set(df.dataset.astype(str))]
    fig, axes = plt.subplots(len(metrics), len(dss), figsize=(3.2 * len(dss), 2.6 * len(metrics)), squeeze=False)
    for i, metric in enumerate(metrics):
        for j, ds in enumerate(dss):
            ax = axes[i, j]
            d = df[(df.dataset == ds) & (df.metric == metric)]
            models = _order(d.model.astype(str))
            x = np.arange(len(models))
            w = 0.38
            for k, s in enumerate(("easy", "heart")):
                m = [d[d.model == mo][f"{s}_mean"].iloc[0] for mo in models]
                sd = [np.nan_to_num(d[d.model == mo][f"{s}_std"].iloc[0]) for mo in models]
                ax.bar(x + (k - 0.5) * w, m, w * 0.92, yerr=sd, capsize=2, color=SETTING_COLORS[s],
                       label=SETTING_LABEL[s], error_kw={"elinewidth": 0.8, "ecolor": "#333333"})
            for xi, mo in zip(x, models):
                r = d[d.model == mo].rel_drop_pct.iloc[0]
                dm = d[d.model == mo].iloc[0]
                top = max(dm.easy_mean + np.nan_to_num(dm.easy_std), dm.heart_mean + np.nan_to_num(dm.heart_std))
                ax.text(xi, top * 1.02, f"−{r:.0f}%", ha="center", va="bottom", fontsize=7, color="#191919")
            ax.set_xticks(x, models)
            ax.set_title(f"{DS_LABEL.get(ds, ds)} · {metric}", fontsize=9, loc="left")
            if j == 0:
                ax.set_ylabel(f"Test {metric} (%)")
            ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, fontsize=8, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Random vs HeaRT hard negatives (mean ± std over seeds; label = relative drop)",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_fig(fig, "fig1_easy_vs_heart")
    plt.close(fig)
    return df


# ----------------------------------------------------------------------------
# 2. seed variance
# ----------------------------------------------------------------------------

def part_seeds(raw, chosen):
    print("\n[2] Variance across seeds")
    fr = final_runs(raw, chosen)
    test = fr[fr.split == "test"]
    rows = []
    for (ds, model, setting), g in test.groupby(["dataset", "model", "setting"]):
        for metric in ("MRR", "Hits@10", "AUC"):
            v = g[metric]
            rows.append({"dataset": ds, "model": model, "setting": setting, "metric": metric,
                         "n_seeds": len(v), "mean": v.mean(), "std": v.std(ddof=1),
                         "cv_pct": 100 * v.std(ddof=1) / v.mean() if len(v) > 1 else np.nan,
                         "min": v.min(), "max": v.max()})
    var = pd.DataFrame(rows)
    save_table(var.round(4), "seed_variance")

    # how often does each GNN seed beat the best heuristic (HeaRT test MRR)?
    win = []
    for ds in DATASETS:
        h = test[(test.dataset == ds) & (test.setting == "heart") & test.model.isin(["CN", "AA"])]
        if h.empty:
            continue
        best_h = h.groupby("model").MRR.mean()
        for model in GNNS:
            g = test[(test.dataset == ds) & (test.setting == "heart") & (test.model == model)]
            if g.empty:
                continue
            for hm, hv in best_h.items():
                win.append({"dataset": ds, "gnn": model, "heuristic": hm, "heuristic_MRR": round(hv, 2),
                            "gnn_MRR_mean": round(g.MRR.mean(), 2),
                            "seeds_gnn_wins": int((g.MRR > hv).sum()), "n_seeds": len(g)})
    save_table(pd.DataFrame(win), "seed_wins_vs_heuristics")

    # Figure 2: per-seed HeaRT MRR (dots) with heuristic levels (lines)
    plt = _plt()
    dss = [d for d in DATASETS if d in set(test.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(3.2 * len(dss), 2.6), squeeze=False)
    rng = np.random.default_rng(0)
    for j, ds in enumerate(dss):
        ax = axes[0, j]
        g = test[(test.dataset == ds) & (test.setting == "heart")]
        gm = [m for m in GNNS if m in set(g.model)]
        for xi, m in enumerate(gm):
            v = g[g.model == m].MRR.values
            ax.scatter(xi + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=COLORS[m], zorder=3,
                       edgecolor="white", linewidth=0.6)
            ax.errorbar(xi + 0.28, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=4, color="#191919",
                        capsize=2, elinewidth=0.8)
        for hm in ("CN", "AA"):
            hv = g[g.model == hm].MRR
            if len(hv):
                ax.axhline(hv.mean(), color=COLORS[hm], lw=1.5, ls="--" if hm == "CN" else ":")
                ax.text(len(gm) - 0.45, hv.mean(), hm, color="#191919", fontsize=7, va="bottom", ha="right")
        ax.set_xticks(range(len(gm)), gm)
        ax.set_xlim(-0.5, len(gm) - 0.3)
        ax.set_title(f"{DS_LABEL.get(ds, ds)}", fontsize=9, loc="left")
        if j == 0:
            ax.set_ylabel("Test HeaRT MRR (%)")
    fig.suptitle("Seed-to-seed spread of the GNNs (dots = seeds, black = mean ± std); dashed/dotted = CN/AA",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, "fig2_seed_spread")
    plt.close(fig)
    return var


# ----------------------------------------------------------------------------
# 3. default vs tuned
# ----------------------------------------------------------------------------

def part_tuning(raw):
    print("\n[3] Default vs tuned GAE/VGAE")
    rows = []
    g = raw[raw.model.isin(["GAE", "VGAE"]) & (raw.setting == "heart")]
    for (ds, model, cfg), h in g.groupby(["dataset", "model", "config"]):
        n = h[h.split == "test"].seed.nunique()
        if n < 3:
            continue
        rows.append({"dataset": ds, "model": model, "config": cfg, "n_seeds": n,
                     "valid_MRR": fmt(h[h.split == "valid"].MRR.mean(), h[h.split == "valid"].MRR.std()),
                     "test_MRR": fmt(h[h.split == "test"].MRR.mean(), h[h.split == "test"].MRR.std())})
    save_table(pd.DataFrame(rows), "default_vs_tuned")


# ----------------------------------------------------------------------------
# per-edge data
# ----------------------------------------------------------------------------

def load_meta(ds):
    p = os.path.join(SCORE_DIR, f"{ds}_meta.npz")
    return dict(np.load(p)) if os.path.exists(p) else None


def load_scores(ds, model):
    out = {}
    for f in sorted(glob.glob(os.path.join(SCORE_DIR, f"{ds}_{model}_seed*.npz"))):
        seed = int(re.search(r"seed(\d+)", f).group(1))
        out[seed] = dict(np.load(f))
    return out


def edge_table(ranks: pd.DataFrame) -> pd.DataFrame:
    """Per-edge ranks with CN and degree of the positive pair attached."""
    frames = []
    for ds, g in ranks.groupby("dataset"):
        meta = load_meta(ds)
        if meta is None:
            raise SystemExit(f"Missing {SCORE_DIR}/{ds}_meta.npz: run src/export_scores_m3.py first")
        cn = meta["test_pos_cn"]
        deg = meta["degree"]
        g = g.copy()
        g["cn"] = cn[g.edge_id.values]
        du, dv = deg[g.u.values], deg[g.v.values]
        g["min_deg"] = np.minimum(du, dv)
        g["max_deg"] = np.maximum(du, dv)
        frames.append(g)
    t = pd.concat(frames, ignore_index=True)
    t["rr"] = 1.0 / t["rank"]
    t["hit10"] = (t["rank"] <= 10).astype(float)
    t["cn_bucket"] = pd.cut(t.cn, [-0.5, 0.5, 2.5, np.inf], labels=[b[2] for b in CN_BUCKETS])
    t["deg_bucket"] = pd.cut(t.min_deg, [-0.5, 1.5, 3.5, 9.5, np.inf], labels=[b[2] for b in DEG_BUCKETS])
    return t


def _bucket_stats(t, by):
    # metric per seed first, then mean +- std over seeds
    per_seed = (t.groupby(["dataset", "model", "setting", by, "seed"], observed=True)
                .agg(MRR=("rr", "mean"), Hits10=("hit10", "mean"), n=("rr", "size")).reset_index())
    per_seed[["MRR", "Hits10"]] *= 100
    return (per_seed.groupby(["dataset", "model", "setting", by], observed=True)
            .agg(MRR_mean=("MRR", "mean"), MRR_std=("MRR", "std"), Hits10_mean=("Hits10", "mean"),
                 Hits10_std=("Hits10", "std"), n_edges=("n", "first"), n_seeds=("seed", "nunique"))
            .reset_index())


# ----------------------------------------------------------------------------
# 4. common-neighbour buckets
# ----------------------------------------------------------------------------

def part_buckets(t):
    print("\n[4] Performance by number of common neighbours")
    st = _bucket_stats(t, "cn_bucket")
    share = (t[(t.model == "CN") & (t.setting == "heart")].groupby(["dataset", "cn_bucket"], observed=True)
             .size().rename("n").reset_index())
    share["share_pct"] = 100 * share.n / share.groupby("dataset").n.transform("sum")
    save_table(share.round(2), "cn_bucket_sizes")
    h = st[st.setting == "heart"].copy()
    md = h.assign(**{"MRR": [fmt(a, b) for a, b in zip(h.MRR_mean, h.MRR_std)],
                     "Hits@10": [fmt(a, b) for a, b in zip(h.Hits10_mean, h.Hits10_std)]})
    md = md[["dataset", "cn_bucket", "model", "n_edges", "n_seeds", "MRR", "Hits@10"]]
    save_table(st.round(4), "cn_bucket_metrics", md)

    deg = _bucket_stats(t, "deg_bucket")
    save_table(deg.round(4), "degree_bucket_metrics")

    # CN of the hard negatives, by the CN bucket of their positive
    neg_rows = []
    for ds in t.dataset.unique():
        sc = load_scores(ds, "CN")
        meta = load_meta(ds)
        if not sc:
            continue
        hard_cn = next(iter(sc.values()))["test_hard"]           # (P, K): CN of every hard negative
        pos_cn = meta["test_pos_cn"]
        for lo, hi, lab in CN_BUCKETS:
            m = (pos_cn >= lo) & (pos_cn <= hi)
            if m.sum() == 0:
                continue
            hn = hard_cn[m]
            neg_rows.append({"dataset": ds, "positive_cn_bucket": lab, "n_positives": int(m.sum()),
                             "neg_cn_mean": round(float(hn.mean()), 3),
                             "neg_share_cn0_pct": round(100 * float((hn == 0).mean()), 2),
                             "neg_share_cn_ge_pos_pct": round(100 * float((hn >= pos_cn[m, None]).mean()), 2)})
    save_table(pd.DataFrame(neg_rows), "hard_negative_cn")

    # Figure 3: HeaRT MRR per CN bucket
    plt = _plt()
    dss = [d for d in DATASETS if d in set(h.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(3.8 * len(dss), 2.9), squeeze=False)
    for j, ds in enumerate(dss):
        ax = axes[0, j]
        d = h[h.dataset == ds]
        models = _order(d.model)
        buckets = [b[2] for b in CN_BUCKETS if b[2] in set(d.cn_bucket.astype(str))]
        w = 0.8 / len(models)
        for k, m in enumerate(models):
            dm = d[d.model == m].set_index(d[d.model == m].cn_bucket.astype(str))
            y = [dm.MRR_mean.get(b, np.nan) for b in buckets]
            e = [np.nan_to_num(dm.MRR_std.get(b, 0)) for b in buckets]
            ax.bar(np.arange(len(buckets)) + (k - (len(models) - 1) / 2) * w, y, w * 0.9, yerr=e, capsize=1.5,
                   color=COLORS[m], label=m, error_kw={"elinewidth": 0.7})
        sz = share[share.dataset == ds].set_index(share[share.dataset == ds].cn_bucket.astype(str))
        ax.set_xticks(range(len(buckets)),
                      [f"CN {b}\n{sz.share_pct.get(b, 0):.0f}% of edges" for b in buckets])
        ax.set_title(DS_LABEL.get(ds, ds), fontsize=9, loc="left")
        if j == 0:
            ax.set_ylabel("Test HeaRT MRR (%)")
    axes[0, -1].legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("HeaRT MRR by number of common neighbours of the true pair (mean ± std over seeds)",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, "fig3_cn_buckets")
    plt.close(fig)
    return st


# ----------------------------------------------------------------------------
# 5. failure cases
# ----------------------------------------------------------------------------

def part_failures(t, gnn="GAE", good=10, bad=100):
    print("\n[5] Failure cases")
    h = t[t.setting == "heart"]
    mean_rank = (h.groupby(["dataset", "edge_id", "model"]).agg(rank=("rank", "mean"), rank_std=("rank", "std"))
                 .reset_index())
    wide = mean_rank.pivot_table(index=["dataset", "edge_id"], columns="model", values="rank")
    info = h.drop_duplicates(["dataset", "edge_id"]).set_index(["dataset", "edge_id"])[
        ["u", "v", "cn", "min_deg", "max_deg"]]
    wide = wide.join(info)
    models = [m for m in MODELS if m in wide.columns]

    cats = {
        f"{gnn} fails, CN succeeds": (wide[gnn] > bad) & (wide["CN"] <= good),
        f"{gnn} succeeds, CN fails": (wide[gnn] <= good) & (wide["CN"] > bad),
        "all models fail": (wide[models] > bad).all(axis=1),
        "all models succeed": (wide[models] <= good).all(axis=1),
    }
    rows = []
    for ds in wide.index.get_level_values(0).unique():
        w = wide.loc[ds]
        rows.append({"dataset": ds, "category": "all test edges", "n": len(w), "share_pct": 100.0,
                     "median_cn": w.cn.median(), "share_cn0_pct": 100 * (w.cn == 0).mean(),
                     "median_min_deg": w.min_deg.median(), "median_max_deg": w.max_deg.median()})
        for name, mask in cats.items():
            c = w[mask.loc[ds]]
            rows.append({"dataset": ds, "category": name, "n": len(c), "share_pct": 100 * len(c) / len(w),
                         "median_cn": c.cn.median() if len(c) else np.nan,
                         "share_cn0_pct": 100 * (c.cn == 0).mean() if len(c) else np.nan,
                         "median_min_deg": c.min_deg.median() if len(c) else np.nan,
                         "median_max_deg": c.max_deg.median() if len(c) else np.nan})
    summary = pd.DataFrame(rows).round(2)
    save_table(summary, "failure_summary")

    # examples: the 15 largest gaps in each direction per dataset
    ex = []
    for ds in wide.index.get_level_values(0).unique():
        w = wide.loc[ds].copy()
        w["gap"] = w[gnn] - w["CN"]
        for name, part in ((f"{gnn} fails, CN succeeds", w.nlargest(15, "gap")),
                           (f"{gnn} succeeds, CN fails", w.nsmallest(15, "gap"))):
            part = part.reset_index().assign(dataset=ds, category=name)
            ex.append(part)
    ex = pd.concat(ex, ignore_index=True)
    cols = ["dataset", "category", "edge_id", "u", "v", "cn", "min_deg", "max_deg"] + models + ["gap"]
    save_table(ex[cols].round(1), "failure_examples")

    # per-edge instability across seeds: does the edge's Hits@10 status flip between seeds?
    inst = []
    for (ds, m), g in h[h.model.isin(GNNS)].groupby(["dataset", "model"]):
        hit = g.pivot_table(index="edge_id", columns="seed", values="hit10")
        if hit.shape[1] < 2:
            continue
        flips = ((hit.min(axis=1) == 0) & (hit.max(axis=1) == 1)).mean()
        rk = g.pivot_table(index="edge_id", columns="seed", values="rank")
        inst.append({"dataset": ds, "model": m, "n_seeds": hit.shape[1],
                     "edges_flipping_hits10_pct": round(100 * flips, 2),
                     "median_rank_std_across_seeds": round(float(rk.std(axis=1).median()), 2),
                     "always_in_top10_pct": round(100 * (hit.min(axis=1) == 1).mean(), 2),
                     "never_in_top10_pct": round(100 * (hit.max(axis=1) == 0).mean(), 2)})
    save_table(pd.DataFrame(inst), "per_edge_seed_instability")

    # Figure 4: GNN rank vs CN rank per test edge (log scale)
    plt = _plt()
    dss = [d for d in DATASETS if d in set(wide.index.get_level_values(0))]
    fig, axes = plt.subplots(1, len(dss), figsize=(3.2 * len(dss), 3.0), squeeze=False)
    for j, ds in enumerate(dss):
        ax = axes[0, j]
        w = wide.loc[ds]
        col = np.where(w.cn == 0, "#ec4647", np.where(w.cn <= 2, "#f2a600", "#257de0"))
        ax.scatter(w["CN"], w[gnn], s=5, c=col, alpha=0.5, linewidths=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        lim = (0.8, 600)
        ax.plot(lim, lim, color="#999999", lw=0.8)
        ax.axhline(bad, color="#cccccc", lw=0.6)
        ax.axvline(good, color="#cccccc", lw=0.6)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("CN rank of the true link")
        if j == 0:
            ax.set_ylabel(f"{gnn} rank (mean over seeds)")
        ax.set_title(DS_LABEL.get(ds, ds), fontsize=9, loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=c, label=l)
               for c, l in (("#ec4647", "CN = 0"), ("#f2a600", "CN 1–2"), ("#257de0", "CN ≥ 3"))]
    axes[0, -1].legend(handles=handles, fontsize=7, loc="lower right")
    fig.suptitle(f"Per-edge rank among 500 HeaRT negatives: {gnn} vs Common Neighbours (lower = better)",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, "fig4_rank_scatter")
    plt.close(fig)
    return summary


# ----------------------------------------------------------------------------
# 6. GAE + CN fusion
# ----------------------------------------------------------------------------

def _mrr(pos, neg):
    from evaluate import ranks
    return 100 * float((1.0 / ranks(pos, neg)).mean())


def _z(x, mu, sd):
    return (x - mu) / (sd if sd > 0 else 1.0)


def part_fusion(gnn="GAE", partner="CN", alphas=np.round(np.arange(0, 1.0001, 0.05), 2)):
    """score = alpha * z(GNN) + (1 - alpha) * z(log1p(partner)).

    z-scores use the mean/std of each model's VALIDATION candidate scores (positives + hard
    negatives). alpha is chosen per seed on validation HeaRT MRR; test is scored once.
    """
    print(f"\n[6] {gnn} + {partner} fusion (alpha chosen on validation)")
    rows, curves = [], []
    for ds in DATASETS:
        g_scores, p_scores = load_scores(ds, gnn), load_scores(ds, partner)
        if not g_scores or not p_scores:
            continue
        p = next(iter(p_scores.values()))
        tp = {k: np.log1p(np.maximum(v, 0)) for k, v in p.items()}
        pv = np.concatenate([tp["valid_pos"], tp["valid_hard"].ravel()])
        for seed, s in g_scores.items():
            gv = np.concatenate([s["valid_pos"], s["valid_hard"].ravel()])
            gm, gs, pm, ps = gv.mean(), gv.std(), pv.mean(), pv.std()

            def fused(split, kind, a):
                return a * _z(s[f"{split}_{kind}"], gm, gs) + (1 - a) * _z(tp[f"{split}_{kind}"], pm, ps)

            val = [_mrr(fused("valid", "pos", a), fused("valid", "hard", a)) for a in alphas]
            tst = [_mrr(fused("test", "pos", a), fused("test", "hard", a)) for a in alphas]
            best = int(np.argmax(val))
            curves += [{"dataset": ds, "seed": seed, "alpha": a, "valid_MRR": v, "test_MRR": te}
                       for a, v, te in zip(alphas, val, tst)]
            rows.append({"dataset": ds, "seed": seed, "alpha_star": alphas[best],
                         f"{partner}_test_MRR": _mrr(tp["test_pos"], tp["test_hard"]),
                         f"{gnn}_test_MRR": _mrr(s["test_pos"], s["test_hard"]),
                         "fused_valid_MRR": val[best], "fused_test_MRR": tst[best]})
    if not rows:
        print("  no score files; skipped")
        return None
    per_seed = pd.DataFrame(rows)
    save_table(per_seed.round(3), "fusion_per_seed")
    summ = []
    for ds, g in per_seed.groupby("dataset", sort=False):
        summ.append({"dataset": ds, "n_seeds": len(g),
                     partner: fmt(g[f"{partner}_test_MRR"].mean(), np.nan),
                     gnn: fmt(g[f"{gnn}_test_MRR"].mean(), g[f"{gnn}_test_MRR"].std()),
                     f"{gnn}+{partner}": fmt(g.fused_test_MRR.mean(), g.fused_test_MRR.std()),
                     "alpha* (per seed)": ", ".join(f"{a:.2f}" for a in g.alpha_star)})
    save_table(pd.DataFrame(summ), "fusion_summary")
    cur = pd.DataFrame(curves)
    cur.round(4).to_csv(os.path.join(OUT, "fusion_curves.csv"), index=False)

    plt = _plt()
    dss = list(per_seed.dataset.unique())
    fig, axes = plt.subplots(1, len(dss), figsize=(3.2 * len(dss), 2.6), squeeze=False)
    for j, ds in enumerate(dss):
        ax = axes[0, j]
        c = cur[cur.dataset == ds].groupby("alpha")
        for col, ls, lab in (("valid_MRR", "-", "validation"), ("test_MRR", "--", "test")):
            m, sd = c[col].mean(), c[col].std().fillna(0)
            ax.plot(m.index, m.values, ls, color=COLORS["GAE+CN"], lw=2, label=lab)
            ax.fill_between(m.index, m - sd, m + sd, color=COLORS["GAE+CN"], alpha=0.12, lw=0)
        for a in per_seed[per_seed.dataset == ds].alpha_star:
            ax.axvline(a, color="#999999", lw=0.6, alpha=0.6)
        ax.set_xlabel(f"α  (0 = only {partner}, 1 = only {gnn})")
        ax.set_title(DS_LABEL.get(ds, ds), fontsize=9, loc="left")
        if j == 0:
            ax.set_ylabel("HeaRT MRR (%)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{gnn}+{partner} fusion: MRR vs weight (mean ± std over seeds; grey lines = α chosen on validation)",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, "fig5_fusion")
    plt.close(fig)
    return per_seed


# ----------------------------------------------------------------------------

def main(part):
    raw = load_raw()
    chosen = select_configs(raw)
    save_table(chosen, "chosen_configs")
    if part in ("all", "1"):
        part_drop(raw, chosen)
        part_seeds(raw, chosen)
        part_tuning(raw)
    if part in ("all", "2"):
        if not os.path.exists(RANKS_CSV):
            print(f"\n{RANKS_CSV} not found: run src/export_scores_m3.py first. Part 2 skipped.")
            return
        t = edge_table(pd.read_csv(RANKS_CSV))
        part_buckets(t)
        part_failures(t)
        part_fusion("GAE", "CN")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "1", "2"], default="all")
    main(ap.parse_args().part)
