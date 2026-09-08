"""Plot a partial Zhang et al. PRB 101, 064501 reproduction run.

The production driver deliberately refuses to aggregate an incomplete array.
This helper is therefore read-only with respect to the run tree: it discovers
completed point ``result.json`` files, loads their compact final checkpoints,
and writes figures whose titles and legends retain the partial/convergence
status.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import tdgl


MANIFEST_NAME = "zhang_2020_manifest.json"
REPRESENTATIVE_LABELS = (
    "fig2_m1",
    "fig3_m2_dimer",
    "fig5_fig6_q2",
)


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def completed_points(root: Path) -> list[dict]:
    points = []
    for path in sorted(root.glob("tasks/*/branches/*/points/*/result.json")):
        result = read_json(path)
        if result.get("status") != "complete":
            continue
        checkpoint = root / result["checkpoint"]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint for {path}: {checkpoint}")
        points.append({**result, "_result_path": path, "_checkpoint": checkpoint})
    return points


def validate_run(root: Path) -> dict:
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}")
    manifest = read_json(manifest_path)
    if manifest.get("paper", {}).get("id") != "PhysRevB.101.064501":
        raise ValueError(f"Not a Zhang PRB 101, 064501 run: {manifest_path}")
    if manifest.get("preset") != "paper":
        raise ValueError("The manuscript figures require a paper-preset run.")
    return manifest


def representative_plot(points: list[dict], output: Path) -> None:
    by_label = {point["label"]: point for point in points}
    missing = [label for label in REPRESENTATIVE_LABELS if label not in by_label]
    if missing:
        raise RuntimeError("Missing representative states: " + ", ".join(missing))

    rows = [by_label[label] for label in REPRESENTATIVE_LABELS]
    fig, axes = plt.subplots(
        len(rows), 4, figsize=(11.5, 8.0), constrained_layout=True, squeeze=False
    )
    column_titles = (r"$|\psi_d|$", r"$|\psi_s|$", r"$B/B_{c2}$", r"$\cos\theta_{sd}$")
    for axis, title in zip(axes[0], column_titles):
        axis.set_title(title)

    for row_index, (point, row_axes) in enumerate(zip(rows, axes)):
        solution = tdgl.MagneticPeriodicSolution.from_hdf5(
            str(point["_checkpoint"])
        )
        fields = (
            np.abs(solution.psi_d),
            np.abs(solution.psi_s),
            solution.induction,
            np.cos(np.angle(solution.psi_s * np.conj(solution.psi_d))),
        )
        cmaps = ("viridis", "viridis", "magma", "coolwarm")
        ranges = ((None, None), (None, None), (None, None), (-1.0, 1.0))
        extent = (
            float(solution.cell.origin[0]),
            float(solution.cell.origin[0] + solution.cell.dimensionless_lengths[0]),
            float(solution.cell.origin[1]),
            float(solution.cell.origin[1] + solution.cell.dimensionless_lengths[1]),
        )
        for axis, field, cmap, (vmin, vmax) in zip(row_axes, fields, cmaps, ranges):
            image = axis.imshow(
                field,
                origin="lower",
                extent=extent,
                cmap=cmap,
                interpolation="nearest",
                aspect="equal",
                vmin=vmin,
                vmax=vmax,
            )
            axis.set_xticks([])
            axis.set_yticks([])
            fig.colorbar(image, ax=axis, fraction=0.046, pad=0.025)

        quality = "converged" if point["equilibrium_reached"] else r"$t=500$ cap"
        charge = float(point["topological_charge"])
        row_axes[0].set_ylabel(
            rf"$\alpha_s={point['alpha_s']:.2f}$, $m={point['flux_quanta']}$"
            + "\n"
            + rf"$Q={charge:.0f}$; {quality}",
            rotation=90,
            labelpad=7,
        )

    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)


def energy_plot(points: list[dict], manifest: dict, output: Path) -> None:
    figure7 = [point for point in points if "figure_7" in point.get("figures", [])]
    if not figure7:
        raise RuntimeError("No completed Figure 7 points were found.")

    planned = sum(
        len(branch.get("aspect_ratios", []))
        for branch in manifest["branches"]
        if "figure_7" in branch.get("figures", [])
    )
    grouped: dict[float, list[dict]] = defaultdict(list)
    for point in figure7:
        grouped[float(point["aspect_ratio"])].append(point)

    fig, axis = plt.subplots(figsize=(7.4, 5.0), constrained_layout=True)
    charges = np.array([round(float(point["topological_charge"])) for point in figure7])
    colors = {14: "#6a51a3", 15: "#de2d26", 16: "#2171b5"}
    for charge in sorted(set(charges)):
        selected = [
            point
            for point, point_charge in zip(figure7, charges)
            if point_charge == charge
        ]
        axis.scatter(
            [point["aspect_ratio"] for point in selected],
            [point["helmholtz_free_energy_density"] for point in selected],
            s=28,
            facecolors="none",
            edgecolors=colors.get(int(charge), "0.45"),
            linewidths=0.9,
            alpha=0.85,
            label=rf"rounded $Q={int(charge)}$ ({len(selected)})",
        )

    gammas = sorted(grouped)
    envelope = [
        min(point["helmholtz_free_energy_density"] for point in grouped[gamma])
        for gamma in gammas
    ]
    axis.plot(
        gammas,
        envelope,
        color="black",
        marker="o",
        markersize=3.4,
        linewidth=1.2,
        label="lowest available state",
        zorder=4,
    )
    axis.set_xlabel(r"cell aspect ratio $\gamma=L_x/L_y$")
    axis.set_ylabel(r"Helmholtz free-energy density")
    axis.set_title(
        rf"Partial $m=16$, $\alpha_s=0.86$ landscape: "
        rf"{len(figure7)} of {planned} planned points"
    )
    axis.grid(alpha=0.22)
    axis.legend(frameon=False, fontsize=8, ncol=2)
    axis.text(
        0.02,
        0.02,
        r"All available $m=16$ points reached the $t=500$ cap.",
        transform=axis.transAxes,
        fontsize=8.5,
        va="bottom",
    )
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()

    root = args.result_root.expanduser().resolve()
    output_directory = args.output_directory.expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest = validate_run(root)
    points = completed_points(root)
    representative_plot(points, output_directory / "zhang_partial_textures.png")
    energy_plot(points, manifest, output_directory / "zhang_partial_figure7_energy.png")
    print(
        json.dumps(
            {
                "completed_points": len(points),
                "equilibrium_reached": sum(
                    bool(point["equilibrium_reached"]) for point in points
                ),
                "outputs": [
                    str(output_directory / "zhang_partial_textures.png"),
                    str(output_directory / "zhang_partial_figure7_energy.png"),
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
