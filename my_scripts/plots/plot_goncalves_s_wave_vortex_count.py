"""Plot the s-wave phase-singularity count for a Goncalves field sweep."""

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import tdgl
from matplotlib.ticker import MaxNLocator

from my_scripts.plots.goncalves_plotting import (
    MIN_S_WAVE_DENSITY_FOR_WINDING,
    area_average,
    gauge_covariant_winding,
    interior_site_mask,
)
from my_scripts.plots.plot_h_dependence import result_files


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-directory",
        type=Path,
        required=True,
        help="Directory containing goncalves_Ha_*.h5 checkpoints.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Output PNG path.",
    )
    return parser.parse_args()


def load_counts(result_directory):
    rows = []
    for step, field, filename in result_files(result_directory, sweep=None):
        print(f"Loading {filename} (H_a/H_c2={field}, step={step})...")
        try:
            solution = tdgl.Solution.from_hdf5(filename)
        except (KeyError, OSError, RuntimeError) as exc:
            print(f"Skipping unreadable output {filename}: {exc}")
            continue
        if not solution.tdgl_data.state.get("equilibrium_reached", False):
            print(f"Skipping unconverged output {filename}.")
            continue

        mesh = solution.device.mesh
        rho_s = np.abs(solution.tdgl_data.psi1) ** 2
        mean_rho_s = area_average(rho_s, mesh)
        if mean_rho_s < MIN_S_WAVE_DENSITY_FOR_WINDING:
            count = np.nan
        else:
            winding, _, triangles = gauge_covariant_winding(
                solution, component="s"
            )
            interior = interior_site_mask(mesh, boundary_layers=2)
            interior_triangles = np.all(interior[triangles], axis=1)
            count = float(np.sum(np.abs(winding[interior_triangles])))
        rows.append((step, field, mean_rho_s, count))
    return rows


def main():
    args = parse_args()
    rows = load_counts(args.result_directory.resolve())
    if not rows:
        raise SystemExit("No readable converged checkpoints found.")

    fields = np.asarray([row[1] for row in rows])
    counts = np.asarray([row[3] for row in rows])
    peak_index = int(np.argmax(fields))

    fig, axis = plt.subplots(figsize=(8.0, 5.2))
    axis.plot(
        fields[: peak_index + 1],
        counts[: peak_index + 1],
        "o-",
        color="#0057b8",
        linewidth=1.8,
        markersize=4.5,
        label="Sweep up",
    )
    if peak_index < len(fields) - 1:
        axis.plot(
            fields[peak_index:],
            counts[peak_index:],
            "s--",
            color="#c9252d",
            linewidth=1.8,
            markersize=4.5,
            label="Available sweep down",
        )

    axis.set_xlabel(r"Applied field $H_a/H_{c2}$")
    axis.set_ylabel(r"S-wave vortex number $N_s=\sum_{\triangle}|w_s|$")
    axis.set_title("Induced s-wave phase singularities")
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_xlim(-0.03, 2.53)
    axis.set_ylim(bottom=0)
    axis.grid(True, alpha=0.3)
    axis.legend(loc="upper left")
    fig.tight_layout()

    output_file = args.output_file.resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to '{output_file}'.")


if __name__ == "__main__":
    main()
