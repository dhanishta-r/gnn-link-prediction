# Milestone 3 report (IEEE two-column, max. 6 pages)

PDF: `TCM_Dynamics_Milestone3_Report.pdf`. Build: upload this folder to Overleaf (New Project > Upload Project > this zip), or run `latexmk -pdf main.tex`.

| File | Owner | Status |
|---|---|---|
| sections/abstract.tex, introduction.tex, related_work.tex, discussion.tex, conclusion.tex | C | drafted; red TODOs wait for A/B |
| sections/method.tex | C | drafted; A to confirm final settings |
| sections/results.tex | C | drafted from Milestone 1-2 numbers; update with A's runs |
| sections/analysis.tex | B | skeleton: paste your text, put figures in figures/ |
| tables/*.tex | generated | run `python scripts/make_tables.py --raw "path/to/raw_*.csv"` |

Rules
- Unfinished text uses `\todo{...}` and shows in red. Before submitting set `\finaltrue` in main.tex: the build then fails if any TODO is left.
- Figures: PDF, `width=\columnwidth`, readable at that size.
- Tables are generated from the raw results CSVs (shared format from Milestone 2). The script picks each model's configuration by validation score only (the untuned default is a candidate) and never looks at test scores.
