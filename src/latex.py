import json
from pathlib import Path
import yaml

import pandas as pd
from src.plotting import _cluster_display, _normalise_names

def export_nearest_neighbors(df, out_dir, keyword):

   

    tex = df.to_latex(
        index=True, 
        float_format="%.2f", 
        escape=True,
       
        ).replace('{r}','{c}')

    path = out_dir / f"{keyword}_nearest_neighbors_per_decade.tex"
    (path).write_text(tex, encoding="utf-8")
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
    "min_tokens":        r"t_{\mathrm{min}}",
    "min_docs":          r"d_{\mathrm{min}}",
    "ci":                r"\mathrm{ci}",
    "half_window_years": "h",
    "n_perm":            r"n_{\mathrm{perm}}",
    "window_years":      "w",
}


def _esc(s: str) -> str:
    """Escape the LaTeX special characters that can occur in names and values."""
    for ch, rep in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                    ("#", r"\#"), ("_", r"\_")):
        s = s.replace(ch, rep)
    return s


def export_params_table(path, out_dir, name="parameters",
                        symbols=SYMBOLS, skip=("perm_chunk", "seed")):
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
    latex = tex_df.to_latex(index=False, escape=False, column_format="lll")
    (out_dir / f"{name}.tex").write_text(latex, encoding="utf-8")
    return df