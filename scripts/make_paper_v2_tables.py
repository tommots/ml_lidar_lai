#!/usr/bin/env python
"""The paper's synthetic and transfer result tables, and fig:synthetic, for the second model
generation (exp21* main set, exp23* return-channel ablation; see scripts/make_paper_v2.py).

Every float is rebuilt by the generator that made its first-generation version (the source
comments of the manuscript's results and appendix sections), with the same options; only
the models are swapped. The first generation's --exclude lists are mapped to the second through
make_paper_v2.ROLE_OF. The generators are imported, not copied or edited:
    - make_paper_v2.extend_ppf() adds the second generation's keys and short labels to the
      shared order and labels of scripts/plot_paper_figures (ppf), through which
      plot_synthetic_bars, plot_paper_figures and make_table_appendix_results order and label
      their models (make_table_error_metrics and make_table_indomain_base_only map experiment
      suffixes to the same short labels themselves, and read the rest from ppf's tables);
    - make_table_indomain_base_only.published, the one input path that is not an option, is
      rebound to make_paper_v2.SUMMARY_F/results_long.csv;
    - each generator's main() is then called with sys.argv set.
Nothing outside runs/summary/exp21_23/ is written; runs/summary/exp14_17/ stays as it is.

Inputs
------
    P2.SUMMARY_F = runs/summary/exp21_23/v2_foliage_max75_zshift/results_{long,wide}.csv
        (scripts/make_paper_v2.py summary): fig:synthetic; validation of the base-only table
    P2.TG_OUT/paper_basis = runs/summary/exp21_23/trap_groups/paper_basis/results_{long,wide}.csv
        (scripts/make_paper_v2.py trapgroups): every table below
    runs/v2_foliage_max75_zshift_exp21*/eval/predictions_{total.csv,profile.npz}
        (the Random Forest under random_forest/eval/): synthetic MAE_fit, base-only re-scoring

Outputs  (paper file <- output: generator and options)
-------
FIG_OUT = runs/summary/exp21_23/v2_foliage_max75_zshift_paper_nofusion_nopointnet/
    fig:synthetic  figures/fig_synthetic_bars.pdf <- fig_synthetic_bars.{pdf,png}:
        plot_synthetic_bars.py --results-dir P2.SUMMARY_F --outdir FIG_OUT
            --exclude exp23 exp23b exp23d exp21e exp21f exp21g exp21a
TAB_OUT = runs/summary/exp21_23/trap_groups/paper_tables/
    (input of the tables below) table_transfer.{csv,tex}, table_synthetic.{csv,tex}, and, as for
        the first generation, fig_synthetic, fig_synthetic_error, fig_transfer_r2,
        fig_transfer_mae, fig_transfer_rmse (.pdf, .png):
        plot_paper_figures.py --dataset v2_foliage_max75_zshift --results-dir P2.TG_OUT/paper_basis
            --outdir TAB_OUT --exclude exp23 exp23b exp23d
    tab:synthetic      tables/appendix_synthetic.tex <- table_appendix_synthetic.{csv,tex}
    tab:transfer-rmse  tables/transfer_rmse.tex <- table_appendix_transfer_rmse.{csv,tex}:
        make_table_appendix_results.py --dataset v2_foliage_max75_zshift
            --results-dir P2.TG_OUT/paper_basis --outdir TAB_OUT --exclude exp23 exp23b exp23d
    tab:transfer-mae   tables/transfer_error.tex <- table_transfer_error.{csv,tex}
        (and table_synthetic_error.{csv,tex}):
        make_table_error_metrics.py --dataset v2_foliage_max75_zshift --exp-family exp21
            --outdir TAB_OUT
    tab:transfer-r2    typed by hand in sections/appendix.tex <- table_transfer_r2.{csv,tex}:
        written here from table_transfer.csv, in the typed sub-table's layout (row order, group
        names, 3 decimals, negative values in math mode, best per column in bold, the group
        "parametric baseline" and \\softsep for the gap-fraction row)
    tab:baseonly       tables/synthetic_base_only.tex <- table_synthetic_base_only.{csv,tex}:
        make_table_indomain_base_only.py --dataset v2_foliage_max75_zshift --exp-family exp21
            --outdir TAB_OUT, with published() rebound as above. Its caption names the
        first generation's summary file as the one the full-set columns reproduce, so the
        caption is replaced by the paper's short one (BASEONLY_CAPTION), and the source comment
        of the paper's file is added.

What --dataset does: in plot_paper_figures.py and make_table_appendix_results.py it only sets
the defaults of --results-dir and --outdir, which are both passed, so it has no effect there
(it is passed for the record). In make_table_error_metrics.py and
make_table_indomain_base_only.py it is the run-bundle prefix, runs/<dataset>_<exp-family><sfx>*.

Run with the project env from the repo root, after scripts/make_paper_v2.py summary and
trapgroups:
    python scripts/make_paper_v2_tables.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2  # noqa: E402
import synthetic_data as SD  # noqa: E402  (rel: provenance strings)


@P2.under_out
def _paths() -> None:
    """The inputs and outputs under P2.OUT (rebound by --out-root)."""
    global PAPER_BASIS, FIG_OUT, TAB_OUT
    PAPER_BASIS = P2.TG_OUT / "paper_basis"
    FIG_OUT = P2.OUT / f"{P2.DATASET_F}_paper_nofusion_nopointnet"
    TAB_OUT = P2.TG_OUT / "paper_tables"



# The first generation's --exclude lists, as in the paper's "% source:" comments (fig:synthetic
# in results.tex; tab:transfer in appendix.tex), and their second-generation equivalents.
GEN1_EXCLUDE_FIG = ["exp17", "exp17b", "exp17d", "exp16e", "exp16f", "exp16g", "exp16a"]
GEN1_EXCLUDE_TABLES = ["exp17", "exp17b", "exp17d"]
_GEN2_OF = {gen1: gen2 for gen2, gen1 in P2.ROLE_OF.items()}
EXCLUDE_FIG = [_GEN2_OF[k] for k in GEN1_EXCLUDE_FIG]
EXCLUDE_TABLES = [_GEN2_OF[k] for k in GEN1_EXCLUDE_TABLES]

# The base-only caption names the first generation's summary as the one its full-set columns
# reproduce. The second generation's path would put dataset and experiment names into a visible
# caption and carries sentences the paper dropped, so the paper's short caption replaces it.
BASEONLY_CAPTION = (r"\caption{$R^2_{1:1}$ on the full synthetic test partition ($n=4{,}410$) and on "
                    r"the $490$ base prediction columns alone, with the eight augmentation variants "
                    r"of each removed (Section~\ref{sec:eval-synth}).}")
BASEONLY_SOURCE = (r"% source: scripts/make_paper_v2_tables.py (scripts/make_table_indomain_base_only.py"
                   r" --dataset {dataset} --exp-family {family}), in {path}")

# The transfer R2 sub-table (tab:transfer-r2), as typed in sections/appendix.tex.
R2_REFS = ["DHP", "LT", "HDHP"]
R2_TEX = r"""  \begin{{subtable}}{{\linewidth}}
    \centering
    \small
    \caption{{Agreement, as $R^2$. $R^2_{{1:1}}$ is the coefficient of determination about the
      identity line and $R^2_\text{{fit}}$ the calibration-invariant correlation.}}
    \label{{tab:transfer-r2}}
    \resizebox{{\ifdim\width>\linewidth\linewidth\else\width\fi}}{{!}}{{%
  \begin{{tabular}}{{llcccccc}}
    \toprule
    & & \multicolumn{{3}}{{c}}{{$R^2_{{1:1}}$ (uncalibrated)}} & \multicolumn{{3}}{{c}}{{$R^2_\text{{fit}}$ (calibrated)}} \\
    \cmidrule(lr){{3-5}}\cmidrule(lr){{6-8}}
    Model & Group & DHP-LAI & LT-LAI & HDHP-LAI & DHP-LAI & LT-LAI & HDHP-LAI \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}}}
  \end{{subtable}}
"""


def _call(module, argv: list[str]) -> None:
    """Run a generator as `python scripts/<module>.py <argv>`, in this process."""
    sys.argv = [module.__file__, *argv]
    print(f"\n$ {Path(module.__file__).name} {' '.join(argv)}", flush=True)
    rc = module.main()
    if rc not in (None, 0):
        raise SystemExit(f"{module.__name__}.main() returned {rc}")


def _published_v2(_dataset: str) -> pd.DataFrame:
    """make_table_indomain_base_only.published for the second generation."""
    df = pd.read_csv(P2.SUMMARY_F / "results_long.csv")
    return df[df["domain"] == "synthetic"]


def transfer_r2(paper_dir: Path, order: list[str]) -> pd.DataFrame:
    """R2(1:1) and R2(fit) per method and reference from table_transfer.csv, one row per method,
    in the given label order (columns as in the sibling table_appendix_transfer_rmse.csv)."""
    t = pd.read_csv(paper_dir / "table_transfer.csv")
    wide = t.pivot(index=["Model", "Group"], columns="Target", values=["R2_1to1", "R2_fit"])
    wide.columns = [f"{m}_{k}" for m, k in wide.columns]
    wide = wide.reset_index()
    missing = sorted(set(order) - set(wide["Model"]))
    extra = sorted(set(wide["Model"]) - set(order))
    if missing or extra:
        raise SystemExit(f"table_transfer.csv rows differ from the R2 table's order: "
                         f"missing {missing}, not placed {extra}")
    return wide.set_index("Model").loc[order].reset_index()


def transfer_r2_tex(df: pd.DataFrame) -> str:
    """The typed R2 sub-table's layout: best (largest) value per column in bold, over all rows."""
    cols = [f"R2_1to1_{k}" for k in R2_REFS] + [f"R2_fit_{k}" for k in R2_REFS]
    best = {c: df[c].idxmax() for c in cols}

    def cell(i: int, col: str) -> str:
        v = f"{df.at[i, col]:.3f}"
        v = f"${v}$" if v.startswith("-") else v
        return rf"\textbf{{{v}}}" if best[col] == i else v

    lines = []
    for i in df.index:
        gap = df.at[i, "Model"] == "Gap fraction"
        group = "parametric baseline" if gap else df.at[i, "Group"]
        lines.append(f"    {df.at[i, 'Model']:<13} & {group:<{21 if gap else 18}} & "
                     + " & ".join(cell(i, c) for c in cols) + r" \\")
        if gap:
            lines.append(r"    \softsep{8}")
    return R2_TEX.format(body="\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    P2.add_out_root(ap)
    P2.set_out_root(ap.parse_args().out_root)
    for d in (FIG_OUT, TAB_OUT):
        if P2.OUT not in d.parents:
            raise SystemExit(f"{d} is outside {P2.OUT}")
        d.mkdir(parents=True, exist_ok=True)

    ppf = P2.extend_ppf()      # before the generators that order and label through it
    import make_table_appendix_results as tar
    import make_table_error_metrics as tem
    import make_table_indomain_base_only as bo
    import plot_synthetic_bars as psb

    # The fixed label orders of the generators must be exactly the second generation's labels.
    gen2_labels = {P2.LABEL[k] for k in ["plot_gap", *P2.MAIN_KEYS]}
    for name, order in (("make_table_appendix_results", tar.TRANSFER_ORDER),
                        ("make_table_error_metrics", tem.TRANSFER_ORDER)):
        if set(order) != gen2_labels:
            raise SystemExit(f"{name}.TRANSFER_ORDER {order} != {sorted(gen2_labels)}")

    # (1) fig:synthetic
    _call(psb, ["--results-dir", str(P2.SUMMARY_F), "--outdir", str(FIG_OUT),
                "--exclude", *EXCLUDE_FIG])

    # (3a) table_transfer.csv and table_synthetic.csv, which (2) and (3b) read from TAB_OUT
    tables = ["--results-dir", str(PAPER_BASIS), "--outdir", str(TAB_OUT),
              "--exclude", *EXCLUDE_TABLES]
    _call(ppf, ["--dataset", P2.DATASET_F, *tables])

    # (2) tab:synthetic and the RMSE part of tab:transfer. The synthetic part reads the synthetic
    # summary, which carries the profile's calibrated errors; paper_basis carries them only if
    # make_paper_v2.py trapgroups ran after the summary (its synthetic rows are the same).
    _call(tar, ["--dataset", P2.DATASET_F, "--results-dir", str(P2.OUT / P2.DATASET_F),
                "--outdir", str(TAB_OUT), "--exclude", *EXCLUDE_TABLES])

    # (3b) the MAE part of tab:transfer (and the synthetic MAE_fit table)
    _call(tem, ["--dataset", P2.DATASET_F, "--exp-family", P2.MAIN, "--outdir", str(TAB_OUT)])

    # (3c) the R2 part of tab:transfer, typed by hand in the paper
    r2 = transfer_r2(TAB_OUT, tar.TRANSFER_ORDER)
    r2.to_csv(TAB_OUT / "table_transfer_r2.csv", index=False)
    (TAB_OUT / "table_transfer_r2.tex").write_text(transfer_r2_tex(r2))
    print(f"\nwrote {TAB_OUT / 'table_transfer_r2.csv'}\nwrote {TAB_OUT / 'table_transfer_r2.tex'}")

    # (4) tab:baseonly
    bo.published = _published_v2
    _call(bo, ["--dataset", P2.DATASET_F, "--exp-family", P2.MAIN, "--outdir", str(TAB_OUT)])
    print(f"(the full-set metrics above were validated against "
          f"{P2.SUMMARY_F / 'results_long.csv'})")
    tex_path = TAB_OUT / "table_synthetic_base_only.tex"
    tex = tex_path.read_text()
    lines = tex.split("\n")
    i = next(k for k, line in enumerate(lines) if line.startswith(r"\caption{"))
    if not lines[i].endswith("}") or r"\label{tab:baseonly}" not in lines[i + 1]:
        raise SystemExit(f"{tex_path}: the caption of the base-only table changed")
    lines[i:i + 1] = [BASEONLY_CAPTION, BASEONLY_SOURCE.format(
        dataset=P2.DATASET_F, family=P2.MAIN, path=SD.rel(tex_path))]
    tex_path.write_text("\n".join(lines))

    print(f"\nDone. Figure in {FIG_OUT}\n      tables in {TAB_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
