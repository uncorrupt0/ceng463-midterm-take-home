"""Helpers that turn results into LaTeX tables, report macros and figures."""

import json
import logging
import numbers
import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl
import pandas as pd
from matplotlib.figure import Figure

from ceng463 import config

# One fixed colour per model family, so a family keeps its colour in every figure.
FAMILY_COLORS: dict[str, str] = {
    "Dummy": "#7F7F7F",
    "Logistic regression": "#0072B2",
    "Naive Bayes": "#E69F00",
    "k-NN": "#009E73",
    "Decision tree": "#D55E00",
    "Random forest": "#CC79A7",
    "AdaBoost": "#56B4E9",
    "Gradient boosting": "#222222",
}

_LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_MACRO_NAME = re.compile(r"^[A-Za-z]+$")


def escape_latex(text: object) -> str:
    """Escape LaTeX special characters in ``text``."""
    return "".join(_LATEX_SPECIALS.get(char, char) for char in str(text))


def format_int(value: int) -> str:
    """Format an integer with a LaTeX-safe thousands separator, e.g. ``9{,}105``."""
    return f"{int(value):,}".replace(",", "{,}")


def format_mean_sd(mean: float, sd: float, decimals: int = 3) -> str:
    """Format a mean and its standard deviation as LaTeX text with a plus-minus sign."""
    return f"{mean:.{decimals}f} $\\pm$ {sd:.{decimals}f}"


def _cell(value: object, float_format: str, *, escape: bool) -> str:
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return format_int(int(value))
    if isinstance(value, numbers.Real):
        if pd.isna(value):
            return "--"
        return float_format.format(value)
    return escape_latex(value) if escape else str(value)


def write_latex_table(
    frame: pd.DataFrame,
    path: Path,
    caption: str,
    label: str,
    column_format: str,
    *,
    float_format: str = "{:.3f}",
    raw_columns: Sequence[str] = (),
    size: str = r"\small",
    tabcolsep: str | None = None,
    long: bool = False,
) -> Path:
    r"""Write ``frame`` as a booktabs table with caption and label.

    Parameters
    ----------
    frame : pandas.DataFrame
        Table body. Column names are written as given, so they may contain
        LaTeX. Cell text is escaped unless its column is listed in ``raw_columns``.
    path : Path
        Destination ``.tex`` file, input by the report.
    caption, label : str
        Caption text (placed above the table) and ``\\label`` key.
    column_format : str
        The ``tabular`` column specification, e.g. ``"lrr"``.
    float_format : str
        Format applied to floating-point cells.
    raw_columns : sequence of str
        Columns whose cells already contain LaTeX and are written unchanged.
    size : str
        Font-size command applied to the table body.
    tabcolsep : str, optional
        Horizontal padding between columns, e.g. ``"3pt"``, to fit wide tables.
    long : bool
        Use ``longtable`` so that the table may break across pages.

    """
    header = " & ".join(str(name) for name in frame.columns) + r" \\"
    columns = list(frame.columns)
    rows = [
        " & ".join(
            _cell(value, float_format, escape=column not in raw_columns)
            for column, value in zip(columns, values, strict=True)
        )
        + r" \\"
        for values in frame.itertuples(index=False, name=None)
    ]
    spacing = [rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}"] if tabcolsep else []
    if long:
        lines = [
            size,
            *spacing,
            rf"\begin{{longtable}}{{{column_format}}}",
            rf"\caption{{{caption}}}\label{{{label}}}\\",
            r"\toprule",
            header,
            r"\midrule\endfirsthead",
            r"\toprule",
            header,
            r"\midrule\endhead",
            r"\bottomrule\endfoot",
            *rows,
            r"\end{longtable}",
        ]
    else:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            size,
            *spacing,
            rf"\begin{{tabular}}{{{column_format}}}",
            r"\toprule",
            header,
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_result_macros(values: dict[str, str], path: Path) -> None:
    """Write LaTeX macros for every number quoted in the report text.

    Parameters
    ----------
    values : dict[str, str]
        Macro name (letters only, as LaTeX requires) mapped to the already
        formatted value, e.g. ``{"BestValMacroF": "0.712"}``.
    path : Path
        Destination ``.tex`` file, normally ``artifacts/tables/results_macros.tex``.

    Raises
    ------
    ValueError
        If a macro name contains characters other than letters.

    """
    for name in values:
        if not _MACRO_NAME.match(name):
            msg = f"macro name {name!r} must consist of letters only"
            raise ValueError(msg)
    lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(values.items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_macros(group: str, values: dict[str, str]) -> Path:
    """Store the macros of one notebook and rebuild ``results_macros.tex``.

    Every notebook keeps its own JSON file, so rerunning one notebook never
    erases the macros of another. The report input file is the union of all.

    Raises
    ------
    ValueError
        If two notebooks define the same macro name differently.

    """
    config.METRICS.mkdir(parents=True, exist_ok=True)
    (config.METRICS / f"macros_{group}.json").write_text(
        json.dumps(values, indent=2, sort_keys=True), encoding="utf-8"
    )
    merged: dict[str, str] = {}
    for file in sorted(config.METRICS.glob("macros_*.json")):
        for name, value in json.loads(file.read_text(encoding="utf-8")).items():
            if name in merged and merged[name] != value:
                msg = f"macro {name} is defined with different values"
                raise ValueError(msg)
            merged[name] = value
    target = config.TABLES / "results_macros.tex"
    write_result_macros(merged, target)
    return target


def set_figure_style() -> None:
    """Apply the common figure style: serif text, 6.5 x 3.8 inch, vector fonts."""
    # Some bundled font files carry a very early build date, which fontTools reports as a
    # harmless notice every time such a font is embedded in a PDF.
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.figsize": (6.5, 3.8),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: Figure, name: str) -> Path:
    """Save ``fig`` as ``artifacts/figures/<name>.pdf`` and return the path."""
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    return path
