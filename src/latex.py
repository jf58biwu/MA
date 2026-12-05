"""
Prepare tables to export as .tex files for thesis
"""

import json
from pathlib import Path
import yaml
import pandas as pd
from plotting_new import _cluster_display, _normalise_names
from config import BASE_DATA_DIR, OUT_DIR
from utils import load_params

def export_nearest_neighbors(df, out_dir, keyword):
    _DE = {"time_bin": "Jahrzehnt", "rank": "Rang", "neighbor": "Wort",
           "cosine_sim": r"$\mathrm{sim}$"}

    def _to_de(label):
        """German label if known (case-insensitive), otherwise unchanged."""
        return _DE.get(str(label).lower(), label)

    df = df.copy()
    df = df.rename(index=_to_de, columns=_to_de)                         # labels, all levels
    df.index = df.index.set_names([_to_de(n) for n in df.index.names])   # axis names
    df.columns = df.columns.set_names([_to_de(n) for n in df.columns.names])

    # Escape the cell contents by hand (words may contain & % _ ...), so that
    # to_latex can run with escape=False and leave the math in the headers alone.
    df = df.apply(lambda col: col.map(lambda v: _esc(v) if isinstance(v, str) else v))

    tex = df.to_latex(
        index=True,
        float_format="%.2f",
        escape=False,
        multicolumn_format="c",        # centred year headers
    )

    path = Path(out_dir) / f"{keyword}_nearest_neighbors_per_decade.tex"
    path.write_text(tex, encoding="utf-8")
    print(f"Tex saved to {path}")

def build_cluster_table(keyword, pivot, json_path, out_dir):
    """
    Combine the cluster metadata from the JSON with the token counts and
    shares from the pivot (as returned by cluster_distribution).

    Saves {keyword}_clusters_full.csv and {keyword}_clusters_full.tex (the
    tabular environment only) and returns (DataFrame, latex string).
    """
    with open(json_path, encoding="utf-8") as f:
        meta = json.load(f)[keyword]

    # Counts per cluster from the pivot's 'total' row; shares are computed
    # from them (not read from the rounded 'relative' row).
    counts = pivot.loc["total"].drop("total")
    shares = counts / pivot.loc["total", "total"]
    labels = [int(c) for c in counts.index]

    # The JSON lists are parallel: position i belongs to cluster i.
    for key in ("cluster_names", "cluster_descriptions", "cluster_examples"):
        if len(meta[key]) <= max(labels):
            raise ValueError(f"'{key}' for '{keyword}' has {len(meta[key])} "
                             f"entries, but the pivot has cluster {max(labels)}.")

    names = _normalise_names(meta["cluster_names"])   # list -> {'0': 'name', ...}

    df = pd.DataFrame({
        "Cluster":     labels,
       
        "Name":        [_cluster_display(i, names) for i in labels],   # e.g. "0_name"
        "Share":       shares.round(3).to_numpy(),
        "Tokens":      counts.astype(int).to_numpy(),
        
        "Description": [meta["cluster_descriptions"][i] for i in labels],
        "Examples":    [", ".join(f"“{e}”" for e in meta["cluster_examples"][i])
                        for i in labels],
       
    })
    df = df.sort_values(by="Share", ascending=False)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{keyword}_clusters_full.csv"
    df.to_csv(path, index=False)
    print(f"Table saved to {path}")


    tex_df = df.copy()
   
    tex_df["Share"] = tex_df["Share"].map("{:.1%}".format)
    tex_df["Examples"] = tex_df["Cluster"].map(
    lambda i: "@@NL@@".join(f"“{e}”" for e in meta["cluster_examples"][i])
)
    tex_df = tex_df.drop(columns=["Cluster", "Tokens"])
    tex_df = tex_df.rename(columns = {
        "Share":"Anteil", 
        "Description": "Beschreibung", 
        "Examples":"Beispiele"
        })

    latex = tex_df.to_latex(
        index=False,
        escape=True,                                # & % _ etc. in all cells
        column_format="p{0.15\\linewidth}rp{0.2\\linewidth}p{0.5\\linewidth}",           # wrap the two text columns
    )
    latex = latex.replace("@@NL@@", r"\newline ")
    latex = latex.replace(r"\_", r"\_\allowbreak{}")
    lines = latex.splitlines()
    rows = [i for i, l in enumerate(lines) if l.endswith(r"\\")]   # header + body rows
    for i in rows[1:-1]:
        lines[i] += "\n" + r"\midrule[0.2pt]"                      # thin line
    latex = "\n".join(lines)

    path = out_dir / f"{keyword}_clusters_full.tex"
    (path).write_text(latex, encoding="utf-8")
    print(f"Tex saved to {path}")
    return df, latex

SYMBOLS = {
    "step_years":        "s",
    "min_tokens":        r"{n_{min}}^{tok}",
    "min_docs":          r"{n_{min}}^{dok}",
    "ci":                r"\mathrm{ci}",
    # "half_window_years": "h",
    "n_perm":            "B",
    "window_years":      "L",
}

def _esc(s: str) -> str:
    """Escape the LaTeX special characters that can occur in names and values."""
    for ch, rep in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                    ("#", r"\#"), ("_", r"\_")):
        s = s.replace(ch, rep)
    return s


def export_params_table(path, out_dir, name="parameters",
                        symbols=SYMBOLS, skip=("perm_chunk", "seed","n_perm_sim")):
    """Write the parameter file as one table (CSV and LaTeX tabular only);
    returns the DataFrame."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df = pd.DataFrame(
        [(symbols.get(k, ""), k, "" if v is None else str(v))
         for params in cfg.values() for k, v in params.items() if k not in skip],
        columns=["Variable", "Parameter", "Value"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)       # raw symbols and names

    # LaTeX version: symbols in math mode, parameter names in \texttt.
    tex_df = pd.DataFrame({
        "Variable":  [f"${s}$" if s else "" for s in df["Variable"]],
        "Parameter": [rf"\texttt{{{_esc(p)}}}" for p in df["Parameter"]],
        "Value":     [_esc(v) for v in df["Value"]],
    })
    tex_df = tex_df.rename(columns = {
            "Value":"Wert"
            })
    latex = tex_df.to_latex(index=False, escape=False, column_format="lll")
    path = out_dir / f"{name}.tex"
    path.write_text(latex, encoding="utf-8")
    print(f"Saved params table to {path}")
    return df

def export_top_table(df: pd.DataFrame, path, decimals: int = 3,
                     cluster_frac: float = 0.4, gap_pt: float = 5,
                     row_pad_pt: float = 2, row_rules: bool = True) -> str:
    """
    Write a table from jsd_top_table / prt_top_table as a bare tabular.

    PRT table: plain tabular with eight right-aligned columns.
    JSD table: fixed-width columns. The driving-clusters column is
    cluster_frac of the text width, each of the eight metric columns is
    (1 - cluster_frac) / 8 of it. gap_pt is the space between columns.

    row_rules:  thin rule between consecutive rows (not after the last one).
    row_pad_pt: extra vertical space above and below each of those rules.
    Expects the columns year, <jsd|prt>, null_mean, excess, band_units,
    p_value, n_tokens_before, n_tokens_after (and clusters for JSD).
    """
    value_col = "jsd" if "jsd" in df.columns else "prt"
    f  = f"{{:.{decimals}f}}".format
    fs = f"{{:+.{decimals}f}}".format
    fb = "{:.2f}".format                       # band units: two decimals
    jsd_layout = "clusters" in df.columns

    # Right-aligned cell; \par must sit INSIDE the group.
    rl = (lambda s: r"{\raggedleft " + s + r"\par}") if jsd_layout else (lambda s: s)

    tex = pd.DataFrame({
        rl("Year"):             df["year"].map("{:d}".format).map(rl),
        rl(value_col.upper()):  df[value_col].map(f).map(rl),
        rl("Null mean"):        df["null_mean"].map(f).map(rl),
        rl("Excess"):           df["excess"].map(fs).map(rl),
        rl("Band units"):       df["band_units"].map(fb).map(rl),
        rl("$p$"):              df["p_value"].map(f).map(rl),
        rl("Tokens before"):    df["n_tokens_before"].map("{:d}".format).map(rl),
        rl("Tokens after"):     df["n_tokens_after"].map("{:d}".format).map(rl),
    })

    tex = tex.rename(columns={
        rl("Year"):          rl("Jahr"),
        # rl("Null mean"):     rl("Null-Mittelwert"),
        # rl("Excess"):        rl("Überschuss"),
        # rl("Band units"):    rl("Bandeinheiten"),
        rl("Tokens before"): rl("Tokens davor"),
        rl("Tokens after"):  rl("Tokens danach"),
    })
    

    if jsd_layout:
        brk = lambda s: _esc(s).replace(r"\_", r"\_\allowbreak{}")
        tex["Treibende Cluster"] = [
            r"{\raggedright " + r"\newline ".join(brk(c) for c in cl) + r"\par}"
            for cl in df["clusters"]]

        # Column width = fraction of the text width minus one gap, so the nine
        # columns and eight gaps add up to the text width.
        m = (1 - cluster_frac) / 8
        width = lambda frac: rf"p{{\dimexpr {frac:.5f}\textwidth-{gap_pt}pt\relax}}"
        gap = rf"@{{\hspace{{{gap_pt}pt}}}}"
        spec = "@{}" + gap.join([width(m)] * 8 + [width(cluster_frac)]) + "@{}"
    else:
        spec = "r" * 8

    latex = tex.to_latex(index=False, escape=False, column_format=spec)

    if jsd_layout and row_rules:
        # Between \midrule (under the header) and \bottomrule, add a thin rule
        # after every row except the last.
        lines = latex.split("\n")
        first = next(i for i, l in enumerate(lines) if l.strip() == r"\midrule") + 1
        last = next(i for i, l in enumerate(lines) if l.strip() == r"\bottomrule") - 1
        out = []
        for i, l in enumerate(lines):
            out.append(l)
            if first <= i < last and l.rstrip().endswith(r"\\"):
                out += [rf"\addlinespace[{row_pad_pt}pt]",
                        r"\midrule[\lightrulewidth]",
                        rf"\addlinespace[{row_pad_pt}pt]"]
        latex = "\n".join(out)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(latex, encoding="utf-8")
    print(f"Written to {path}")
    return latex

def main():
    p = load_params(BASE_DATA_DIR/"raw"/"params.yaml")
    export_params_table(BASE_DATA_DIR/"raw"/"params.yaml", OUT_DIR / "implementation")

if __name__ == "__main__":
    main()