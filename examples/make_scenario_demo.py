"""Simulate one bare-soil column under several rainfall scenarios; independent of the research datasets.

The Richards equation is solved in mixed form with van Genuchten-Mualem soil. Rain enters at the
surface, evaporation is taken from the top 0.03 m and water drains freely at the bottom.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
import yaml

THETA_R, THETA_S, ALPHA, N_VG = 0.078, 0.43, 3.6, 1.56  # loam; alpha in 1/m
M_VG = 1 - 1 / N_VG
EVAPORATION_DEPTH = 0.03
DEPTH, DZ, DT = 0.5, 0.01, 0.002  # m, m, day


def saturation(h):
    return (1 + (ALPHA * np.maximum(-h, 0)) ** N_VG) ** -M_VG


def capacity(h):
    suction = np.maximum(-h, 1e-12)
    return ((THETA_S - THETA_R) * M_VG * N_VG * ALPHA * (ALPHA * suction) ** (N_VG - 1)
            * (1 + (ALPHA * suction) ** N_VG) ** (-M_VG - 1))


def conductivity(h, ks):
    s = saturation(h)
    return ks * np.sqrt(s) * (1 - (1 - s ** (1 / M_VG)) ** M_VG) ** 2


def water_content(h):
    return THETA_R + (THETA_S - THETA_R) * saturation(h)


def pressure(theta):
    s = (theta - THETA_R) / (THETA_S - THETA_R)
    return -((s ** (-1 / M_VG) - 1) ** (1 / N_VG)) / ALPHA


def saturated_conductivity(column, z):
    """m/day; uniform, or smoothly decreasing with depth."""
    if column == "homogeneous":
        return np.full(z.size, 0.2496)
    weight = (1 - np.cos(np.pi * z / z[-1])) / 2
    return 0.40 * (0.10 / 0.40) ** weight


def simulate(ks, z, initial, rain, evaporation, output_every):
    """Water content every output_every steps. Forcing is one constant rate in m/day per day."""
    volume = np.full(z.size, DZ)
    volume[[0, -1]] = DZ / 2
    edges = np.concatenate(([0], np.cumsum(volume)))
    share = np.clip(np.minimum(edges[1:], EVAPORATION_DEPTH) - edges[:-1], 0, None) / EVAPORATION_DEPTH
    h, theta, saved, steps = pressure(initial), initial.copy(), [initial], round(1 / DT)
    for step in range(rain.size * steps):
        day = step // steps
        sink = evaporation[day] * share * np.clip((theta - 0.09) / 0.03, 0, 1)  # the soil cannot dry below 0.09
        new = h.copy()
        for _ in range(300):  # a dry surface at -116 m (0.09) needs over 230 steps of 0.5 m when rain starts
            k = conductivity(new, ks)
            between, c = (k[1:] + k[:-1]) / 2, capacity(new)
            flux = np.concatenate(([rain[day]], between * (1 - np.diff(new) / DZ), [k[-1]]))  # positive downward
            residual = volume * (water_content(new) - theta) / DT + np.diff(flux) + sink
            matrix = np.zeros((3, z.size))
            matrix[0, 1:] = matrix[2, :-1] = -between / DZ
            matrix[1] = volume * c / DT
            matrix[1, :-1] += between / DZ
            matrix[1, 1:] += between / DZ
            change = solve_banded((1, 1), matrix, -residual)
            new += np.clip(change, -0.5, 0.5)
            if np.abs(residual).max() < 1e-9:
                break
        else:
            raise RuntimeError(f"No convergence at day {step * DT:g}")
        h, theta = new, water_content(new)
        if (step + 1) % output_every == 0:
            saved.append(theta)
    return np.stack(saved)


def make(column, n, days, seed):
    rng = np.random.default_rng(seed)
    z = np.round(np.arange(round(DEPTH / DZ) + 1) * DZ, 10)
    ks = saturated_conductivity(column, z)
    rain = np.where(rng.random((n, days)) < 0.5, rng.uniform(0.005, 0.04, (n, days)), 0).round(4)
    evaporation = rng.uniform(0.001, 0.006, (n, days)).round(4)
    x = z / DEPTH
    initial = np.clip(rng.uniform(0.18, 0.32, (n, 1)) + rng.uniform(-0.06, 0.06, (n, 1)) * (x - 0.5), 0.15, 0.35)
    every = round(0.05 / DT)
    theta = np.stack([simulate(ks, z, *row, every) for row in zip(initial, rain, evaporation)])
    split = np.full(n, "train", dtype="<U10")
    held = max(2, n // 8)
    split[-2 * held:-held], split[-held:] = "validation", "test"
    return dict(scenario_ids=np.array([f"s{i:02d}" for i in range(n)]), split=split,
                times=np.round(np.arange(theta.shape[1]) * 0.05, 10), depths=z[::2], theta=theta[:, :, ::2].round(8),
                forcing_edges=np.arange(days + 1.0), precipitation=rain, evaporation=evaporation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new dataset folder")
    parser.add_argument("--column", choices=("homogeneous", "smooth"), default="homogeneous")
    parser.add_argument("--scenarios", type=int, default=16)
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.scenarios < 5 or args.days < 1:
        parser.error("at least 5 scenarios and 1 day are required")
    args.folder.mkdir(parents=True, exist_ok=False)
    data = make(args.column, args.scenarios, args.days, args.seed)
    np.savez_compressed(args.folder / "scenarios.npz", **data)
    metadata = dict(schema_version=1, name=args.folder.name, kind="synthetic", observations="scenarios.npz",
                    units=dict(time="day", depth="m", water_content="fraction"), depth_positive="down",
                    time_origin="start_of_simulation", source="Simulated by examples/make_scenario_demo.py", license="MIT",
                    column=dict(lower_boundary="free_drainage", vegetation="none", evaporation_depth=EVAPORATION_DEPTH,
                                evaporation_kind="potential"),
                    details=dict(generator="examples/make_scenario_demo.py", column=args.column, scenarios=args.scenarios,
                                 days=args.days, seed=args.seed))
    with (args.folder / "metadata.yaml").open("x", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(metadata, stream, sort_keys=False)
    print(f"Saved {args.scenarios} scenarios at {args.folder}")


if __name__ == "__main__":
    main()
