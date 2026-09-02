"""Overlay the available Goncalves continuation path on the paper's Figure 2."""

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import tdgl
from matplotlib.lines import Line2D

from my_scripts.plots.goncalves_plotting import (
    MIN_CONDENSATE_DENSITY,
    area_average,
    gauge_covariant_winding,
    magnetization_and_field,
    stationary_gibbs_free_energy,
)
from my_scripts.plots.plot_h_dependence import result_files


# Pixel bounds of the three data axes in latex/images/goncalves_fig2.png.
# Coordinates use the source image's upper-left origin.
PANEL_BOUNDS = {
    "magnetization": (187, 33, 570, 416),
    "energy": (686, 33, 1069, 416),
    "vorticity": (455, 503, 838, 886),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-directory",
        type=Path,
        required=True,
        help="Directory containing goncalves_Ha_*.h5 checkpoints.",
    )
    parser.add_argument(
        "--paper-figure",
        type=Path,
        default=REPOSITORY_ROOT / "latex/images/goncalves_fig2.png",
        help="Paper Figure 2 image used as the overlay background.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=REPOSITORY_ROOT / "latex/images/goncalves_ourpath.png",
        help="Output PNG path.",
    )
    return parser.parse_args()


def load_observables(result_directory):
    rows = []
    for step, nominal_field, filename in result_files(result_directory, sweep=None):
        try:
            solution = tdgl.Solution.from_hdf5(filename)
        except (KeyError, OSError, RuntimeError) as exc:
            print(f"Skipping unreadable output {filename}: {exc}")
            continue
        if not solution.tdgl_data.state.get("equilibrium_reached", False):
            print(f"Skipping unconverged output {filename}.")
            continue

        field, magnetization = magnetization_and_field(solution, nominal_field)
        mean_rho_d = area_average(
            np.abs(solution.tdgl_data.psi2) ** 2, solution.device.mesh
        )
        if mean_rho_d < MIN_CONDENSATE_DENSITY:
            vorticity = np.nan
        else:
            winding, _, _ = gauge_covariant_winding(solution)
            vorticity = float(np.sum(np.abs(winding)))
        rows.append(
            (
                step,
                field,
                -4 * np.pi * magnetization,
                stationary_gibbs_free_energy(solution),
                vorticity,
            )
        )
    return rows


def overlay_axis(fig, image_shape, bounds, xlim, ylim):
    height, width = image_shape[:2]
    x0, y0, x1, y1 = bounds
    axis = fig.add_axes(
        [x0 / width, (height - y1) / height, (x1 - x0) / width, (y1 - y0) / height],
        facecolor="none",
    )
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    axis.set_axis_off()
    return axis


def plot_branch(axis, x, y, peak_index):
    axis.plot(
        x[: peak_index + 1],
        y[: peak_index + 1],
        color="#0066ff",
        linewidth=2.8,
        solid_capstyle="round",
        clip_on=True,
    )
    if peak_index < len(x) - 1:
        axis.plot(
            x[peak_index:],
            y[peak_index:],
            color="#00a6a6",
            linewidth=2.8,
            linestyle=(0, (4, 2)),
            dash_capstyle="round",
            clip_on=True,
        )


def main():
    args = parse_args()
    background = mpimg.imread(args.paper_figure.resolve())
    rows = load_observables(args.result_directory.resolve())
    if not rows:
        raise SystemExit("No readable converged checkpoints found.")

    fields = np.asarray([row[1] for row in rows])
    magnetization = np.asarray([row[2] for row in rows])
    energy = np.asarray([row[3] for row in rows])
    vorticity = np.asarray([row[4] for row in rows])
    peak_index = int(np.argmax(fields))

    height, width = background.shape[:2]
    dpi = 150
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    image_axis = fig.add_axes([0, 0, 1, 1])
    image_axis.imshow(background)
    image_axis.set_axis_off()

    panels = (
        ("magnetization", magnetization, (0, 2.5), (-0.06, 0.12)),
        ("energy", energy, (0, 2.5), (-0.5, 0.0)),
        ("vorticity", vorticity, (0, 2.5), (0, 20)),
    )
    for name, values, xlim, ylim in panels:
        axis = overlay_axis(fig, background.shape, PANEL_BOUNDS[name], xlim, ylim)
        plot_branch(axis, fields, values, peak_index)

    fig.legend(
        handles=[
            Line2D([0], [0], color="#0066ff", linewidth=2.8, label="Our sweep up"),
            Line2D(
                [0],
                [0],
                color="#00a6a6",
                linewidth=2.8,
                linestyle=(0, (4, 2)),
                label="Our available sweep down",
            ),
        ],
        loc="center",
        bbox_to_anchor=(0.18, 0.47),
        frameon=True,
        fontsize=8,
    )

    output_file = args.output_file.resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=dpi)
    plt.close(fig)
    print(f"Plot saved to '{output_file}'.")


if __name__ == "__main__":
    main()
