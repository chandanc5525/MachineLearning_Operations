"""Plot helpers.

Every lesson script saves its figures into an `outputs/` folder next to the
script, so the class can open them later or paste them into notes.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed; works on servers and in CI
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "figure.figsize": (6.4, 4.2),
    "figure.dpi": 110,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def out_dir(script_file: str) -> Path:
    """Return <script folder>/outputs, creating it if needed."""
    folder = Path(script_file).resolve().parent / "outputs"
    folder.mkdir(exist_ok=True)
    return folder


def save(fig, script_file: str, name: str) -> Path:
    """Save a figure as PNG next to the calling script and close it."""
    path = out_dir(script_file) / f"{name}.png"
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figure -> {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")
    return path
