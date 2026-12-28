"""House chart style for every figure in the report.

The style is shared with the author's other projects: the title states
the takeaway, the subtitle says what was measured, gray carries
context and one accent carries the point, uncertainty is shown, values
are labelled directly, and every figure has a source line.

The categorical order below passed the dataviz palette validator on
white (adjacent pairs: worst colour-blind distance 11.8, normal vision
20.5). Orange, aqua, yellow and pink are below 3:1 contrast on white:
they are used for fills and marks with direct labels, never for text
or thin lines. Figures look for the Inter typeface in the user's font
folder and fall back to the next available family, so a machine
without Inter redraws them in another sans serif.
"""

import io
import os
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects, transforms
from matplotlib.colors import LinearSegmentedColormap

PAPER = "#ffffff"  # white, as in journal and Datawrapper charts
INK = "#191919"
MUTED = "#666666"
GRID = "#ececec"
CONTEXT = "#b8b8b8"
OTHER = "#d9d9d9"
ACCENT = "#1f5fa6"
SECOND = "#e8743b"
THIRD = "#16a08a"

# blue, orange, teal, yellow, pink, green, violet, red (fixed order;
# checked with the dataviz validator on white, all pairs of the first
# three and adjacent pairs of all eight)
CATEGORICAL = (
    "#1f5fa6",
    "#e8743b",
    "#16a08a",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
ALL_PAIRS_CAP = 3

# one-hue blue ramp (light to dark) for magnitude
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "house_seq",
    ["#f3f7fc", "#cfe0f3", "#8db6e3", "#4a87c9", "#1f5fa6", "#0e3a70"],
)
# blue <-> red with a gray midpoint for signed differences
DIVERGING = LinearSegmentedColormap.from_list(
    "house_div",
    ["#0e3a70", "#4a87c9", "#efefef", "#e8743b", "#a5431b"],
)

FONT_PREFERENCE = (
    "Inter",
    "Inter 18pt",
    "Geist",
    "Schibsted Grotesk",
    "Segoe UI",
    "Helvetica",
    "Arial",
    "DejaVu Sans",
)
_LOCAL = os.environ.get("LOCALAPPDATA")
FONT_DIRS = (
    (Path(_LOCAL) / "Microsoft" / "Windows" / "Fonts",) if _LOCAL else ()
)

# widths in inches (full and half page)
FULL, HALF = 6.5, 3.2


def _register_colormaps():
    """Register the house colormaps by name (once per session)."""
    for cmap in (SEQUENTIAL, DIVERGING):
        if cmap.name not in mpl.colormaps:
            mpl.colormaps.register(cmap)


def _register_fonts():
    """Add .ttf/.otf files from the user font folder, if present."""
    for folder in FONT_DIRS:
        if not folder.is_dir():
            continue
        for path in list(folder.glob("*.ttf")) + list(folder.glob("*.otf")):
            if "Variable" in path.name:
                continue  # static cuts give reliable weights
            try:
                font_manager.fontManager.addfont(str(path))
            except (OSError, RuntimeError):
                continue


def font_family():
    """Return the first preferred font family that is available."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in FONT_PREFERENCE:
        if name in available:
            return name
    return "DejaVu Sans"


def use_style():
    """Apply the house style to matplotlib and return the font name."""
    _register_fonts()
    _register_colormaps()
    family = font_family()
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 9,
            "text.color": INK,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "axes.titlesize": 9.5,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 6,
            "axes.labelsize": 8.5,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": CONTEXT,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Datawrapper style: gridlines replace the value axis line.
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=list(CATEGORICAL)),
            "axes.xmargin": 0.02,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.size": 3,
            "xtick.major.width": 0.6,
            "ytick.major.size": 0,
            "ytick.major.pad": 4,
            "lines.linewidth": 1.8,
            "lines.markersize": 5,
            "patch.linewidth": 0,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "image.cmap": "house_seq",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
            "svg.fonttype": "path",
            "pdf.fonttype": 42,
            "figure.constrained_layout.use": True,
        }
    )
    return family


def headline(fig, title, subtitle=None, wrap=110):
    """Lay out a title and subtitle above constrained axes.

    The text sits at fixed point offsets from the top edge, and the
    space reserved for it is set in inches, so short and tall figures
    get the same gap between title, subtitle and plot.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure with a constrained layout engine.
    title : str
        The takeaway, one line.
    subtitle : str, optional
        What was measured and how to read it; wrapped at ``wrap``
        characters.
    wrap : int, optional
        Line length of the subtitle in characters.

    Returns
    -------
    matplotlib.figure.Figure
        The same figure.
    """
    lines = textwrap.wrap(subtitle, wrap) if subtitle else []
    top = transforms.offset_copy(
        fig.transFigure, fig=fig, y=-2, units="points"
    )
    fig.text(
        0.0,
        1.0,
        title,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="semibold",
        color=INK,
        transform=top,
    )
    if lines:
        below = transforms.offset_copy(
            fig.transFigure, fig=fig, y=-20, units="points"
        )
        fig.text(
            0.0,
            1.0,
            "\n".join(lines),
            ha="left",
            va="top",
            fontsize=8.5,
            color=MUTED,
            linespacing=1.3,
            transform=below,
        )
    reserve = (22 + 13 * len(lines)) / 72
    height = fig.get_figheight()
    fig.get_layout_engine().set(
        rect=(0, 0, 1, 1 - reserve / height), h_pad=0.02
    )
    return fig


def source_line(fig, text):
    """Add the source line (data, size, seed) at the bottom left."""
    # A labelled source line, as in Datawrapper's chart footers.
    if not text.startswith("Source"):
        text = f"Source: {text}"
    fig.text(0.0, -0.02, text, ha="left", va="top", fontsize=7, color=MUTED)
    return fig


def label_end(axis, x, y, text, color=INK, **kwargs):
    """Direct label at a line end, with a paper-coloured halo."""
    return axis.annotate(
        text,
        (x, y),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=color,
        path_effects=[patheffects.withStroke(linewidth=3, foreground=PAPER)],
        **kwargs,
    )


def zero_line(axis, orientation="h"):
    """Draw the zero reference heavier than the grid."""
    draw = axis.axhline if orientation == "h" else axis.axvline
    return draw(0, color=MUTED, linewidth=0.8, zorder=1)


def save(fig, name, folder="figures", alt=None):
    """Save PNG (300 dpi), SVG and PDF, plus an alt-text sidecar."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    # No dates and a fixed SVG id salt, so an unchanged figure redraws
    # byte for byte and git shows only real changes.
    plt.rcParams["svg.hashsalt"] = "vgcwin"
    for ext in ("png", "svg", "pdf"):
        meta = {"Date": None} if ext in ("svg", "pdf") else None
        if ext == "pdf":
            meta["CreationDate"] = None
            del meta["Date"]
        if ext == "svg":
            # Write bytes, so SVGs keep LF line endings on Windows.
            buffer = io.BytesIO()
            fig.savefig(buffer, format="svg", metadata=meta)
            (out / f"{name}.svg").write_bytes(buffer.getvalue())
        else:
            fig.savefig(out / f"{name}.{ext}", metadata=meta)
    if alt:
        (out / f"{name}.alt.txt").write_text(
            alt.rstrip() + "\n", encoding="utf-8", newline="\n"
        )
    return fig


def new_figure(width=FULL, height=3.6, **kwargs):
    """Create a figure at print size with the house style applied."""
    use_style()
    return plt.subplots(figsize=(width, height), **kwargs)
