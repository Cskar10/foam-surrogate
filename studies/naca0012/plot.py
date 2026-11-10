"""The NACA 0012 check on one figure: lift, drag and the differences against their tolerances.

    uv run --group plots python studies/naca0012/plot.py

Reads ``check.json`` (written by ``check.py``) and the files under ``reference/``, and writes
``naca0012.png``. The experiment is Ladson's (NASA TM 4074, 1988): Re = 6 million, Mach 0.15,
transition tripped with three grit sizes. It is on the figure for context and carries no
tolerance: the check is code against code.
"""

# matplotlib annotates the keyword arguments of some of its functions only in part (suptitle,
# savefig), which a strict type check reports at every call.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from foam_surrogate import tecplot  # noqa: E402

HERE = Path(__file__).resolve().parent
OURS, NASA, TUNNEL, BAND = "#b03a2e", "#1b4f72", "#7f8c8d", "#d6eaf8"
FINE = "this project, fine grid with its numerical uncertainty"
EXTRAPOLATED = "this project, extrapolated (the value compared)"


def points(check: dict[str, Any], quantity: str) -> list[dict[str, float]]:
    """Per angle: the reference, the fine-grid value with its uncertainty, the compared value."""
    out: list[dict[str, float]] = []
    for row in check["checks"]:
        if row["quantity"] != quantity:
            continue
        study = next(s for s in check["studies"] if s["alpha_deg"] == row["alpha_deg"])
        qoi = study["qoi"].get(quantity)
        k = row.get("lift_factor", 1.0)
        out.append(
            {
                "alpha": row["alpha_deg"],
                "reference": row["reference"],
                "compared": row["compared"],
                "fine": k * qoi["values"]["fine"] if qoi else row["compared"],
                "u_num": k * qoi["u_num"] if qoi else 0.0,
                "tolerance_percent": float(row["tolerance"].rstrip("%"))
                if row["tolerance"].endswith("%")
                else float("nan"),
            }
        )
    return out


def main() -> None:
    check: dict[str, Any] = json.loads((HERE / "check.json").read_text())
    names, zones = tecplot.read_zones(HERE / "reference" / "CLCD_Ladson_expdata.dat")
    fig, axes = plt.subplots(
        1, 3, figsize=(15.0, 4.8), constrained_layout=True, width_ratios=(1.0, 1.0, 0.95)
    )
    panels = (("Cl", "cl", "Lift coefficient"), ("Cd", "cd", "Drag coefficient"))
    for ax, (quantity, column, label) in zip(axes[:2], panels, strict=True):
        for marker, (grit, table) in zip("os^", zones.items(), strict=True):
            attached = table[:, 0] < 17.5  # the points beyond are stalled
            ax.plot(
                tecplot.column(names, table, "alpha, deg")[attached],
                tecplot.column(names, table, column)[attached],
                marker,
                color=TUNNEL,
                markerfacecolor="none",
                markersize=5,
                label=f"Ladson, experiment, {grit}",
            )
        rows = points(check, quantity)
        ax.plot(
            [r["alpha"] for r in rows],
            [r["reference"] for r in rows],
            "D",
            color=NASA,
            markerfacecolor="none",
            markeredgewidth=1.6,
            markersize=11,
            label="NASA TMR, Spalart-Allmaras",
        )
        ax.errorbar(
            [r["alpha"] for r in rows],
            [r["fine"] for r in rows],
            yerr=[r["u_num"] for r in rows],
            fmt="o",
            color=OURS,
            markersize=4,
            capsize=4,
            label=FINE,
        )
        ax.plot(
            [r["alpha"] for r in rows],
            [r["compared"] for r in rows],
            "x",
            color=OURS,
            markersize=8,
            markeredgewidth=1.6,
            label=EXTRAPOLATED,
        )
        ax.set_xlabel("Angle of attack, degrees")
        ax.set_ylabel(label)
        ax.set_xlim(-5.0, 18.0)
        ax.grid(True, color="#d5d8dc", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[1].set_ylim(0.006, 0.027)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[2]
    labels: list[str] = []
    for quantity in ("Cl", "Cd"):
        for r in sorted(points(check, quantity), key=lambda r: r["alpha"]):
            if r["tolerance_percent"] != r["tolerance_percent"]:  # absolute tolerance: not here
                continue
            y = len(labels)
            labels.append(f"{quantity}, {r['alpha']:g} deg")
            tolerance, reference = r["tolerance_percent"], r["reference"]
            ax.barh(y, 2.0 * tolerance, left=-tolerance, height=0.55, color=BAND, zorder=1)
            ax.errorbar(
                100.0 * (r["fine"] - reference) / reference,
                y,
                xerr=100.0 * r["u_num"] / reference,
                fmt="o",
                color=OURS,
                markersize=4,
                capsize=4,
                zorder=3,
            )
            ax.plot(
                100.0 * (r["compared"] - reference) / reference,
                y,
                "x",
                color=OURS,
                markersize=8,
                markeredgewidth=1.6,
                zorder=4,
            )
    ax.axvline(0.0, color=NASA, linewidth=1.2, zorder=2)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(-7.0, 7.0)
    ax.set_xlabel("Difference from NASA TMR, per cent")
    ax.set_title("Shaded: the tolerance set before any run", fontsize=9)
    ax.grid(True, axis="x", color="#d5d8dc", linewidth=0.6)
    ax.set_axisbelow(True)

    fig.suptitle(
        "NACA 0012, Re = 6 million, Spalart-Allmaras: simpleFoam on this project's grids "
        "against NASA TMR (lift after the Mach 0.15 factor)",
        fontsize=10,
    )
    fig.savefig(HERE / "naca0012.png", dpi=150, metadata={"Software": "foam-surrogate"})
    print(f"wrote {HERE / 'naca0012.png'}")


if __name__ == "__main__":
    main()
