"""Build the LaTeX result tables of the report from the results CSV files.

    python scripts/make_tables.py                      # uses data/raw_*.csv
    python scripts/make_tables.py --raw "path/to/m3/raw_*.csv"

Writes tables/reproduction.tex (Milestone 1) and tables/main_results.tex.

Selection rule for the main table: for each dataset, model and setting, every
configuration that has test rows is a candidate (the untuned default
included), and the one with the best mean VALIDATION score is reported
(AUC for easy negatives, MRR for HeaRT negatives). Test scores never decide.
"""
import argparse
import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = [("cora", "Cora"), ("citeseer", "CiteSeer"), ("pubmed", "PubMed")]
MODELS = [("CN", "CN"), ("AA", "AA"), ("GAE", "GAE"), ("VGAE", "VGAE"), ("SEAL", "SEAL")]
SELECT = {"easy": "AUC", "heart": "MRR"}


def pm(mean, std, n, bold=False):
    s = f"{mean:.2f}" if n == 1 else f"{mean:.2f}\\,$\\pm$\\,{std:.2f}"
    return f"\\textbf{{{s}}}" if bold else s


def reproduction(path):
    df = pd.read_csv(path)
    names = {"Common Neighbors": "CN", "Adamic-Adar": "AA", "GAE": "GAE", "VGAE": "VGAE"}
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{Milestone~1: reproduction on random splits (10 runs, random negatives). Paper values from~\cite{kipf2016vgae}.}",
             r"\label{tab:reproduction}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{llccc}", r"\toprule",
             r"Dataset & Model & AUC (\%) & AP (\%) & Paper AUC / AP \\", r"\midrule"]
    for i, (_, dname) in enumerate(DS):
        d = df[df.dataset == dname]
        for j, (raw, short) in enumerate(names.items()):
            r = d[d.model == raw].iloc[0]
            paper = "--" if pd.isna(r["Paper AUC"]) else f"{r['Paper AUC']:.1f} / {r['Paper AP']:.1f}"
            first = f"\\multirow{{4}}{{*}}{{{dname}}}" if j == 0 else ""
            lines.append(f"{first} & {short} & {pm(r.AUC_mean, r.AUC_std, 10)} & {pm(r.AP_mean, r.AP_std, 10)} & {paper} \\\\")
        if i < len(DS) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def load_raw(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no files match {pattern}")
    raw = pd.concat([pd.read_csv(p, dtype={"config": str}) for p in paths], ignore_index=True)
    raw["dataset"] = raw["dataset"].str.lower()
    raw["config"] = raw["config"].fillna("default")
    return raw.drop_duplicates(["dataset", "model", "config", "setting", "split", "seed"], keep="last")


def select(raw):
    """dict[(dataset, model, setting)] -> (mean row, std row, n seeds, config)."""
    out = {}
    g = raw.groupby(["dataset", "model", "config", "setting", "split"])
    mean, std, n = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0), g["seed"].nunique()
    for (dataset, model, setting) in raw[["dataset", "model", "setting"]].drop_duplicates().itertuples(index=False):
        best, best_score = None, None
        for config in raw[(raw.dataset == dataset) & (raw.model == model)].config.unique():
            kt, kv = (dataset, model, config, setting, "test"), (dataset, model, config, setting, "valid")
            if kt not in mean.index or kv not in mean.index:
                continue
            score = mean.loc[kv, SELECT[setting]]
            if best_score is None or score > best_score:
                best, best_score = config, score
        if best is not None:
            k = (dataset, model, best, setting, "test")
            out[(dataset, model, setting)] = (mean.loc[k], std.loc[k], int(n.loc[k]), best)
    return out


def main_table(sel):
    cols = [("easy", "AUC"), ("easy", "AP"), ("heart", "MRR"), ("heart", "Hits@10")]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Easy vs.\ hard negatives on the fixed HeaRT split (test edges, mean\,$\pm$\,std over seeds, \%). "
             r"Configurations chosen on validation edges only. Best per dataset and column in bold.}",
             r"\label{tab:main}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{llcccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{Easy (random)} & \multicolumn{2}{c}{HeaRT (hard)} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Dataset & Model & AUC & AP & MRR & Hits@10 \\", r"\midrule"]
    for i, (dkey, dname) in enumerate(DS):
        present = [(m, s) for m, s in MODELS if (dkey, m, "easy") in sel or (dkey, m, "heart") in sel]
        best = {}
        for setting, metric in cols:
            vals = [sel[(dkey, m, setting)][0][metric] for m, _ in present if (dkey, m, setting) in sel]
            best[(setting, metric)] = max(vals) if vals else None
        for j, (m, short) in enumerate(present):
            cells = []
            for setting, metric in cols:
                if (dkey, m, setting) not in sel:
                    cells.append("--")
                    continue
                mu, sd, n, _ = sel[(dkey, m, setting)]
                cells.append(pm(mu[metric], sd[metric], n, abs(mu[metric] - best[(setting, metric)]) < 1e-9))
            first = f"\\multirow{{{len(present)}}}{{*}}{{{dname}}}" if j == 0 else ""
            lines.append(f"{first} & {short} & " + " & ".join(cells) + r" \\")
        if i < len(DS) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "raw_*.csv"))
    ap.add_argument("--m1", default=os.path.join(ROOT, "data", "m1_summary_results.csv"))
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    open(os.path.join(ROOT, "tables", "reproduction.tex"), "w").write(reproduction(a.m1) + "\n")
    sel = select(load_raw(a.raw))
    open(os.path.join(ROOT, "tables", "main_results.tex"), "w").write(main_table(sel) + "\n")
    print("Chosen configurations (on validation):")
    for (d, m, s), (_, _, n, c) in sorted(sel.items()):
        print(f"  {d:9s} {m:5s} {s:6s} {c:50s} seeds={n}")
