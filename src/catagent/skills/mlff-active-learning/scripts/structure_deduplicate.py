"""
Deduplicate structures by minimum-image atomic displacement.

Structures are compared only when they have the same number of atoms, the same
species (in the same order) and the same cell.  A new structure is kept when it
is farther than ``min_dist`` from *all* already kept structures, which avoids
the chaining problem of single-linkage clustering.

For POSCAR input, the script writes a JSON file listing the paths of kept and
discarded POSCARs:

    {
        "kept": ["path/to/POSCAR1", "path/to/POSCAR2"],
        "discarded": ["path/to/POSCAR3"]
    }

For extxyz input, all frames of all extxyz files are compared together, and the
script writes a JSON list with one entry per file:

    [
        {
            "path": "path/to/extxyz1",
            "kept": [0, 5, 6],
            "discarded": [7, 8, 9]
        }
    ]

Usage:
# Deduplicate POSCARs under a directory
python3 structure_deduplicate.py --type poscar --input_path runs --json poscar_dedup.json

# Deduplicate extxyz files under a directory
python3 structure_deduplicate.py --type extxyz --input_path rattle --json extxyz_dedup.json --min_dist 0.05
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase.io import read

LOG = logging.getLogger("structure_deduplicate")


def _displacements(
    frac_new: np.ndarray,
    frac_kept: np.ndarray,
    cells_kept: np.ndarray,
) -> np.ndarray:
    """Minimum-image displacements (cartesian) between one new and K kept structures."""
    delta = frac_new[None, :, :] - frac_kept
    delta -= np.round(delta)                       # 先折回主胞，仅作数值预处理
    cart = np.einsum("kna,kab->knb", delta, cells_kept)   # (K, N, 3)

    out = np.empty_like(cart)
    for k in range(cart.shape[0]):
        out[k], _ = find_mic(cart[k], cells_kept[k], pbc=True)
    return out


def _distance(cart: np.ndarray, metric: str) -> np.ndarray:
    """Distance of one structure to K kept ones, given their cartesian displacements."""
    squared = np.einsum("kna,kna->kn", cart, cart)
    if metric == "max":
        return np.sqrt(squared.max(axis=1))
    total = squared.sum(axis=1)
    if metric == "total":
        return np.sqrt(total)
    return np.sqrt(total / cart.shape[1])  # rmsd


def _grow(array: np.ndarray, capacity: int) -> np.ndarray:
    grown = np.empty((capacity,) + array.shape[1:], dtype=array.dtype)
    grown[: len(array)] = array
    return grown


class _Group:
    """Kept structures with an identical composition, stored for vectorized compares."""

    __slots__ = ("size", "frac", "cells")

    def __init__(self, natoms: int, capacity: int = 64):
        self.size = 0
        self.frac = np.empty((capacity, natoms, 3))
        self.cells = np.empty((capacity, 3, 3))

    def append(self, frac: np.ndarray, cell: np.ndarray) -> None:
        if self.size == len(self.frac):
            capacity = 2 * len(self.frac)
            self.frac = _grow(self.frac, capacity)
            self.cells = _grow(self.cells, capacity)
        self.frac[self.size] = frac
        self.cells[self.size] = cell
        self.size += 1


def canonicalize_atoms(atoms: Atoms) -> Atoms:
    """Reorder one frame into the canonical element order (heavy elements first)."""
    order = np.argsort(-atoms.numbers, kind="stable")
    if np.array_equal(order, np.arange(len(atoms))):
        return atoms
    return atoms[order]


def deduplicate(configs: list[Atoms], min_dist: float, metric: str) -> list[int]:
    """Greedily drop configurations closer than ``min_dist`` to a kept one.

    Structures are compared only when they have the same number of atoms, the
    same species (in the same order) and the same cell; a new structure is kept
    when it is farther than ``min_dist`` from *all* already kept structures.
    This avoids the chaining problem of single-linkage clustering, where a
    chain of pairwise-close structures collapses into a single one.

    The metric is ``rmsd`` (per-atom root-mean-square displacement, A),
    ``max`` (largest atomic displacement, A) or ``total`` (sqrt of the summed
    squared displacements, A).
    """
    groups: dict[tuple[int, tuple[str, ...]], _Group] = {}
    kept: list[int] = []

    for index, atoms in enumerate(configs):
        symbols = tuple(atoms.get_chemical_symbols())
        key = (len(atoms), symbols)
        group = groups.get(key)
        if group is None:
            group = groups[key] = _Group(len(atoms))

        frac = atoms.get_scaled_positions()
        cell = np.asarray(atoms.get_cell())

        if group.size:
            kept_frac = group.frac[: group.size]
            kept_cells = group.cells[: group.size]
            cart = _displacements(frac, kept_frac, kept_cells)
            distance = _distance(cart, metric)
            same_cell = np.all(np.isclose(kept_cells, cell), axis=(1, 2))
            if np.any(same_cell & (distance < min_dist)):
                continue

        group.append(frac, cell)
        kept.append(index)

    return kept


def _read_frames(path: Path, file_type: str) -> list[Atoms]:
    """Read all structures from one POSCAR or extxyz file."""
    if file_type == "poscar":
        return [read(path, format="vasp")]
    frames = read(path, index=":", format="extxyz")
    if isinstance(frames, Atoms):
        return [frames]
    return list(frames)


def _deduplicate_poscar(args: argparse.Namespace) -> int:
    root = Path(args.input_path)
    paths = sorted(path for path in root.rglob("POSCAR*") if path.is_file())
    if not paths:
        LOG.error("No POSCAR files found under %s.", root)
        return 1

    structures: list[Atoms] = []
    kept_paths: list[Path] = []
    for path in paths:
        try:
            atoms = _read_frames(path, "poscar")[0]
        except Exception as exc:
            LOG.warning("Skipping %s: cannot read POSCAR (%s).", path, exc)
            continue
        structures.append(canonicalize_atoms(atoms))
        kept_paths.append(path)

    if not structures:
        LOG.error("No readable POSCAR files found under %s.", root)
        return 1

    kept_indices = deduplicate(structures, args.min_dist, args.metric)
    kept_set = set(kept_indices)
    result = {
        "kept": [str(kept_paths[i]) for i in kept_indices],
        "discarded": [
            str(kept_paths[i]) for i in range(len(kept_paths)) if i not in kept_set
        ],
    }

    if len(result["discarded"]) == 0:
        print(
            "The structures are all distinct with the criteria "
            f"min_dist={args.min_dist:g} A, metric={args.metric}, "
            "no json is written"
        )
        return 0

    with open(args.json, "w") as fh:
        json.dump(result, fh, indent=2)
    print(
        f"{len(result['kept'])} POSCAR(s) kept, {len(result['discarded'])} "
        f"discarded; written to {args.json}"
    )
    return 0


def _deduplicate_extxyz(args: argparse.Namespace) -> int:
    root = Path(args.input_path)
    paths = sorted(path for path in root.rglob("*.extxyz") if path.is_file())
    if not paths:
        LOG.error("No extxyz files found under %s.", root)
        return 1

    structures: list[Atoms] = []
    owners: list[tuple[Path, int]] = []
    file_nframes: dict[Path, int] = {}

    for path in paths:
        try:
            frames = _read_frames(path, "extxyz")
        except Exception as exc:
            LOG.warning("Skipping %s: cannot read extxyz (%s).", path, exc)
            continue
        file_nframes[path] = len(frames)
        for index, atoms in enumerate(frames):
            structures.append(canonicalize_atoms(atoms))
            owners.append((path, index))

    if not structures:
        LOG.error("No readable extxyz files found under %s.", root)
        return 1

    kept_indices = deduplicate(structures, args.min_dist, args.metric)
    kept_set = set(kept_indices)

    kept_by_file: dict[Path, list[int]] = {path: [] for path in file_nframes}
    for i in kept_indices:
        path, frame_index = owners[i]
        kept_by_file[path].append(frame_index)

    result = []
    for path, nframes in file_nframes.items():
        kept = kept_by_file[path]
        kept_frame_set = set(kept)
        result.append(
            {
                "path": str(path),
                "kept": kept,
                "discarded": [i for i in range(nframes) if i not in kept_frame_set],
            }
        )

    if len(result) == 0 or all(len(entry["discarded"]) == 0 for entry in result):
        print(
            "The structures are all distinct with the criteria "
            f"min_dist={args.min_dist:g} A, metric={args.metric}, "
            "no json is written"
        )
        return 0

    with open(args.json, "w") as fh:
        json.dump(result, fh, indent=2)

    n_kept = len(kept_indices)
    print(
        f"{n_kept} structure(s) kept, {len(structures) - n_kept} discarded "
        f"from {len(result)} extxyz file(s); written to {args.json}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deduplicate POSCARs or extxyz structures by atomic displacement."
    )
    parser.add_argument(
        "--type",
        required=True,
        choices=("poscar", "extxyz"),
        help="Input file type: 'poscar' or 'extxyz'. Do not mix both types.",
    )
    parser.add_argument(
        "--input_path",
        required=True,
        type=str,
        help="Directory containing the POSCARs or extxyz files.",
    )
    parser.add_argument(
        "--json",
        required=True,
        type=str,
        help="Name of the output JSON file.",
    )
    parser.add_argument(
        "--min_dist",
        type=float,
        default=0.05,
        help="Two structures closer than this value (in the unit of --metric) are "
        "considered identical. Default 0.05.",
    )
    parser.add_argument(
        "--metric",
        choices=("rmsd", "max", "total"),
        default="rmsd",
        help="Distance used for deduplication: 'rmsd' (per-atom RMSD), 'max' "
        "(largest atomic displacement) or 'total' (sqrt of the summed squared "
        "displacements, no size normalization). Default rmsd.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    if args.min_dist < 0:
        parser.error("--min_dist must be >= 0")

    root = Path(args.input_path)
    if not root.is_dir():
        LOG.error("--input_path %s is not a directory.", root)
        return 1

    if args.type == "poscar":
        return _deduplicate_poscar(args)
    return _deduplicate_extxyz(args)


if __name__ == "__main__":
    sys.exit(main())
