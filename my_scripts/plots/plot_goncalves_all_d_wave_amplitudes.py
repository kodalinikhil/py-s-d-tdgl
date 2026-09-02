"""Plot an order-parameter amplitude or density across Goncalves checkpoints."""

import argparse
import math
import re
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


CHECKPOINT_PATTERN = re.compile(
    r"^goncalves_Ha_([-+0-9.]+)_(\d+)(?:-\d+)?\.h5$"
)


def checkpoint_files(result_directory):
    """Return the newest checkpoint file for each continuation step."""
    by_step = {}
    for path in result_directory.glob("goncalves_Ha_*.h5"):
        match = CHECKPOINT_PATTERN.match(path.name)
        if match is None:
            print(f"Skipping unrecognized checkpoint: {path.name}")
            continue
        field = float(match.group(1))
        step = int(match.group(2))
        candidate = (path.stat().st_mtime_ns, path.name, field, path)
        if step not in by_step or candidate[:2] > by_step[step][:2]:
            by_step[step] = candidate
    return [
        (step, field, path)
        for step, (_, _, field, path) in sorted(by_step.items())
    ]


def up_sweep_only(checkpoints):
    """Keep checkpoints through the first occurrence of the maximum field."""
    if not checkpoints:
        return checkpoints
    fields = np.asarray([field for _, field, _ in checkpoints])
    peak_index = int(np.argmax(fields))
    return checkpoints[: peak_index + 1]


def load_order_parameter(path, dataset, density=False):
    """Load the latest saved order-parameter map and mesh directly from HDF5."""
    with h5py.File(path, "r") as h5file:
        numbered_groups = sorted(
            (
                (int(name), group)
                for name, group in h5file["data"].items()
                if name.isdigit()
            ),
            key=lambda item: item[0],
        )
        state_groups = [item for item in numbered_groups if dataset in item[1]]
        if not state_groups:
            raise ValueError(f"checkpoint does not contain a saved {dataset} state")
        _, state_group = state_groups[-1]
        equilibrium_group = numbered_groups[-1][1]
        equilibrium_reached = bool(
            equilibrium_group.attrs.get("equilibrium_reached", False)
        )

        if "mesh" in h5file:
            mesh = h5file["mesh"]
        else:
            mesh = h5file["solution/device/mesh"]
        sites = np.asarray(mesh["sites"])
        elements = np.asarray(mesh["elements"])
        values = np.abs(np.asarray(state_group[dataset]))
        if density:
            values = values**2
    return sites, elements, values, equilibrium_reached


def load_amplitude(path):
    """Load ``|psi_d|`` for compatibility with existing callers."""
    return load_order_parameter(path, "psi2")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot an order-parameter amplitude or density for all available "
            "Goncalves checkpoints."
        )
    )
    parser.add_argument(
        "--result-directory",
        type=Path,
        required=True,
        help="Directory containing goncalves_Ha_*.h5 checkpoints.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        help="Output PNG path (default is based on component and quantity).",
    )
    parser.add_argument(
        "--all-branches",
        action="store_true",
        help="Include down-sweep checkpoints as well as the up sweep.",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=5,
        help="Number of subplot columns (default: 5).",
    )
    parser.add_argument(
        "--component",
        choices=("d", "s"),
        default="d",
        help="Order-parameter component to plot (default: d).",
    )
    parser.add_argument(
        "--density",
        action="store_true",
        help="Plot |psi|^2 instead of |psi|.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.columns <= 0:
        raise SystemExit("--columns must be positive.")
    result_directory = args.result_directory.resolve()
    checkpoints = checkpoint_files(result_directory)
    if not args.all_branches:
        checkpoints = up_sweep_only(checkpoints)
    if not checkpoints:
        raise SystemExit("No Goncalves checkpoints found.")

    states = []
    dataset = "psi2" if args.component == "d" else "psi1"
    for step, field, path in checkpoints:
        try:
            sites, elements, values, equilibrium_reached = load_order_parameter(
                path, dataset, density=args.density
            )
        except (KeyError, OSError, ValueError) as exc:
            print(f"Skipping unreadable checkpoint {path.name}: {exc}")
            continue
        print(
            f"Loaded {path.name}: H/Hc2={field:g}, step={step}, "
            f"equilibrium={equilibrium_reached}"
        )
        states.append(
            (field, sites, elements, values, equilibrium_reached)
        )
    if not states:
        raise SystemExit("No readable Goncalves checkpoints found.")

    columns = args.columns
    rows = math.ceil(len(states) / columns)
    maximum_value = max(float(np.max(state[3])) for state in states)
    if args.component == "d" and not args.density:
        maximum_value = max(1.0, maximum_value)
    maximum_value = max(np.finfo(float).eps, maximum_value)
    levels = np.linspace(0.0, maximum_value, 101)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(15, 3 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    contour = None
    for index, (field, sites, elements, values, equilibrium_reached) in enumerate(
        states
    ):
        row, column = divmod(index, columns)
        ax = axes[row, column]
        contour = ax.tricontourf(
            sites[:, 0],
            sites[:, 1],
            elements,
            values,
            levels=levels,
            cmap="turbo",
        )
        status = "" if equilibrium_reached else " (partial)"
        ax.set_title(rf"$H/H_{{c2}}={field:.1f}${status}", fontsize=9)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        if column == 0:
            ax.set_ylabel(r"$y/\xi$", fontsize=9)
        if row == rows - 1:
            ax.set_xlabel(r"$x/\xi$", fontsize=9)

    for index in range(len(states), rows * columns):
        axes.flat[index].set_visible(False)

    sweep = "field sweep" if args.all_branches else "up sweep"
    branch = "all downloaded states"
    quantity = rf"|\psi_{args.component}|^2" if args.density else rf"|\psi_{args.component}|"
    fig.suptitle(
        rf"Goncalves {sweep}: ${quantity}$ for {branch} ($h=0.1$)",
        fontsize=15,
    )
    fig.subplots_adjust(
        left=0.055,
        right=0.91,
        bottom=0.055,
        top=0.94,
        wspace=0.09,
        hspace=0.20,
    )
    colorbar_axis = fig.add_axes([0.925, 0.14, 0.018, 0.72])
    colorbar = fig.colorbar(contour, cax=colorbar_axis)
    colorbar.set_label(rf"${quantity}$")
    colorbar.ax.tick_params(labelsize=8)

    quantity_name = "density" if args.density else "amplitude"
    branch_name = "all_available" if args.all_branches else "all_available_up"
    default_name = (
        f"goncalves_psi_{args.component}_{quantity_name}_{branch_name}.png"
    )
    output_file = (
        args.output_file.resolve()
        if args.output_file is not None
        else result_directory / default_name
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=300)
    plt.close(fig)
    print(f"Plot saved to '{output_file}'.")


if __name__ == "__main__":
    main()
