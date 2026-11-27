"""The dataset's numerical uncertainty across its design space: drag's and lift's U_num against the
angle of attack, coloured by thickness.

    uv run --group plots python studies/dataset/plot.py

Reads ``manifest.csv`` (the levels of record) and writes ``uncertainty.png``. Drag's U_num is shown
as a share of drag; lift's as a value, because lift passes through zero inside the design space.
In each panel a case whose quantity misses the stop rule is drawn open; a quantity without a U_num
cannot be drawn and is counted in the panel's title.
"""

# matplotlib annotates the keyword arguments of some of its functions only in part (suptitle,
# savefig), which a strict type check reports at every call.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
PANELS = (
    ("Cd", "Drag", "U_num of drag, per cent of drag", True),
    ("Cl", "Lift", "U_num of lift", False),
)
#: Plain tick values for a log axis spanning about a decade, where powers of ten read badly.
TICKS = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0)


def u_num(row: dict[str, str], quantity: str, relative: bool) -> float:
    """The quantity's U_num, as a share of its fine-grid value in per cent if ``relative``."""
    value = float(row[f"{quantity}_u_num"])
    return 100.0 * value / abs(float(row[f"{quantity}_fine"])) if relative else value


def main() -> None:
    with (HERE / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    cmap = plt.get_cmap("viridis")
    norm = Normalize(min(float(r["t"]) for r in rows), max(float(r["t"]) for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), constrained_layout=True)
    for ax, (quantity, name, label, relative) in zip(axes, PANELS, strict=True):
        drawn = [r for r in rows if r[f"{quantity}_u_num"] != ""]
        for misses in (False, True):
            part = [r for r in drawn if (r[f"{quantity}_rule"] == "miss") == misses]
            colours: Any = cmap(norm([float(r["t"]) for r in part]))
            ax.scatter(
                [float(r["alpha_deg"]) for r in part],
                [u_num(r, quantity, relative) for r in part],
                s=16,
                facecolors="none" if misses else colours,
                edgecolors=colours,
                linewidths=0.8,
                label=f"{name.lower()} misses the stop rule"
                if misses
                else f"{name.lower()} passes the stop rule",
            )
        ax.set_yscale("log")
        if relative:  # about a decade: plain ticks read better than powers of ten
            low, high = ax.get_ylim()
            ticks = [tick for tick in TICKS if low <= tick <= high]
            ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(low, high)
        ax.set_xlabel("Angle of attack, degrees")
        ax.set_ylabel(label)
        left_out = len(rows) - len(drawn)
        ax.set_title(f"{name}: {len(drawn)} cases ({left_out} without a U_num not shown)")
        ax.grid(True, which="major", color="#d5d8dc", linewidth=0.6)
        ax.set_axisbelow(True)
    for ax in axes:
        ax.legend(frameon=False, loc="best")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, label="Thickness, t/c")
    fig.suptitle(
        f"The dataset's {len(rows)} cases: the numerical uncertainty of the fine grid "
        "(foam-verify's three-grid study) at the levels of record",
        fontsize=11,
    )
    fig.savefig(HERE / "uncertainty.png", dpi=150, metadata={"Software": "foam-surrogate"})
    print(f"wrote {HERE / 'uncertainty.png'}")


if __name__ == "__main__":
    main()
