"""
Helper functions for parsing defect supercell calculations.
"""

import contextlib
import itertools
import os
import re
import warnings
from collections.abc import Iterable
from copy import deepcopy
from functools import cache, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from monty.io import reverse_readfile
from monty.serialization import loadfn
from numpy.typing import ArrayLike
from pymatgen.analysis.defects.core import DefectType
from pymatgen.core.periodic_table import Element
from pymatgen.core.structure import Composition, Lattice, PeriodicSite, SiteCollection, Structure
from pymatgen.core.structure_matcher import get_linear_assignment_solution, pbc_shortest_vectors
from pymatgen.electronic_structure.core import Spin
from pymatgen.io.vasp.inputs import POTCAR_STATS_PATH, Incar, Kpoints, UnknownPotcarWarning
from pymatgen.io.vasp.outputs import Locpot, Outcar, Procar, Vasprun
from pymatgen.optimization.neighbors import find_points_in_spheres
from pymatgen.util.coord import all_distances, lattice_points_in_supercell
from pymatgen.util.typing import PathLike, SpeciesLike
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree

from doped.utils import _warn_parameter_order
from doped.utils.efficiency import _parse_site_species_str, get_element_indices

if TYPE_CHECKING:
    from doped.core import DefectEntry


@lru_cache(maxsize=1)  # cache POTCAR summary stats loading, to speed up parsing
def _get_potcar_summary_stats() -> dict:
    # the returned (large, nested) dict is a shared cached object: treat as read-only!
    return loadfn(POTCAR_STATS_PATH)


def find_archived_fname(fname, raise_error=True):
    """
    Find a suitable filename, taking account of possible use of compression
    software.
    """
    if os.path.exists(fname):
        return fname
    # Check for archive files
    for ext in [".gz", ".xz", ".bz", ".lzma"]:
        if os.path.exists(fname + ext):
            return fname + ext
    if raise_error:
        raise FileNotFoundError
    return None


def get_vasprun(vasprun_path: PathLike, **kwargs):
    """
    Read the ``vasprun.xml(.gz)`` file as a ``pymatgen`` |Vasprun| object.
    """
    vasprun_path = str(vasprun_path)  # convert to string if Path object
    warnings.filterwarnings(
        "ignore", category=UnknownPotcarWarning
    )  # Ignore unknown POTCAR warnings when loading vasprun.xml
    # pymatgen assumes the default PBE with no way of changing this within get_vasprun())
    warnings.filterwarnings(
        "ignore", message="No POTCAR file with matching TITEL fields"
    )  # `message` only needs to match start of message
    default_kwargs = {"parse_dos": False, "exception_on_bad_xml": False}
    default_kwargs.update(kwargs)

    try:
        with warnings.catch_warnings(record=True) as w:
            vasprun = Vasprun(find_archived_fname(vasprun_path), **default_kwargs)
        for warning in w:
            if "XML is malformed" in str(warning.message):
                warnings.warn(
                    f"vasprun.xml file at {vasprun_path} is corrupted/incomplete. Attempting to "
                    f"continue parsing but may fail!"
                )
            else:  # show warning, preserving original category:
                warnings.warn(warning.message, category=warning.category)

    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"vasprun.xml not found at {vasprun_path}(.gz/.xz/.bz/.lzma). Needed for parsing calculation "
            f"output!"
        ) from exc
    return vasprun


def get_locpot(locpot_path: PathLike):
    """
    Read the ``LOCPOT(.gz)`` file as a ``pymatgen`` ``Locpot`` object.
    """
    locpot_path = str(locpot_path)  # convert to string if Path object
    try:
        locpot = Locpot.from_file(find_archived_fname(locpot_path))
    except FileNotFoundError:
        raise FileNotFoundError(
            f"LOCPOT file not found at {locpot_path}(.gz/.xz/.bz/.lzma). Needed for calculating the "
            f"Freysoldt (FNV) image charge correction!"
        ) from None
    return locpot


def get_transformed_planar_averages(
    data: np.ndarray, matrix: ArrayLike, translation: ArrayLike, lengths: Iterable[int]
) -> dict[str, np.ndarray]:
    """
    Get the planar averages of volumetric (grid) ``data`` along each lattice
    vector of a transformed (re-oriented) cell definition.

    The transformation is that for which the fractional coordinates in the new
    cell are ``frac_coords @ matrix + translation`` (as returned by
    ``orient_defect_supercell_like_bulk``). The planar average along axis ``i``
    of the new cell is a periodic 1D function, whose Fourier component of
    frequency ``h`` (an integer; the number of oscillations along that axis) is
    the Fourier coefficient of ``data`` at the reciprocal grid point
    ``h * matrix[:, i]``, with a phase factor from ``translation``. The planar
    averages are thus computed here from the FFT of ``data`` along these lines
    of reciprocal grid points, which is exact (band-limited interpolation) for
    any such transformation, including those where the new lattice vectors are
    not just permutations of the original ones (e.g. 120° rotations in
    hexagonal cells), or where the translation is not commensurate with the
    grid.

    Args:
        data (np.ndarray):
            Volumetric data on the (3D) grid of the original cell (e.g.
            ``Locpot.data["total"]``).
        matrix (ArrayLike):
            Integer (3x3) transformation matrix.
        translation (ArrayLike):
            Fractional translation vector (in the new cell).
        lengths (Iterable[int]):
            Number of grid points for the planar average along each axis of
            the new cell.

    Returns:
        dict[str, np.ndarray]:
            Planar averages along each axis of the new cell, in the format of
            the ``bulk_locpot_dict``/``defect_locpot_dict`` entries in
            ``DefectEntry.calculation_metadata`` (keys ``"0"``, ``"1"``,
            ``"2"``).
    """
    coefficients = np.fft.fftn(data) / data.size
    shape, matrix, translation = np.array(data.shape), np.rint(matrix).astype(int), np.asarray(translation)
    planar_averages = {}
    for i, length in enumerate(lengths):
        h_max = min(shape[j] // (2 * abs(matrix[j, i])) for j in range(3) if matrix[j, i])  # band limit
        h = np.arange(-h_max, h_max + 1)  # frequencies of the planar average along this axis
        grid_idxs = h[:, None] * matrix[:, i][None, :]  # (H, 3); line in reciprocal grid of original cell
        # terms at the Nyquist frequency are split equally between the +/- indices:
        weights = np.where((2 * np.abs(grid_idxs) == shape).any(axis=1), 0.5, 1.0)
        phases = np.exp(-2j * np.pi * h * translation[i])
        line = weights * phases * coefficients[tuple((grid_idxs % shape).T)]
        frac_grid = np.arange(length) / length
        planar_averages[str(i)] = (line * np.exp(2j * np.pi * frac_grid[:, None] * h)).sum(axis=1).real

    return planar_averages


def _get_outcar_path(outcar_path: PathLike, raise_error=True):
    outcar_path = str(outcar_path)  # convert to string if Path object
    try:
        return find_archived_fname(outcar_path)
    except FileNotFoundError:
        if raise_error:
            raise FileNotFoundError(
                f"OUTCAR file not found at {outcar_path}(.gz/.xz/.bz/.lzma). Needed for calculating the "
                f"Kumagai (eFNV) image charge correction."
            ) from None


def get_outcar(outcar_path: PathLike):
    """
    Read the ``OUTCAR(.gz)`` file as a ``pymatgen`` |Outcar| object.
    """
    outcar_path = _get_outcar_path(outcar_path)
    return Outcar(outcar_path)


def get_core_potentials_from_outcar(
    outcar_path: PathLike, dir_type: str = "", total_energy: list | float | None = None
):
    """
    Get the core potentials from the ``OUTCAR`` file, which are needed for the
    Kumagai-Oba (eFNV) finite-size correction.

    This parser skips the full ``pymatgen`` |Outcar| initialisation/parsing,
    to expedite parsing and make it more robust (doesn't fail if ``OUTCAR`` is
    incomplete, as long as it has the core potentials information).

    Args:
        outcar_path (PathLike):
            The path to the ``OUTCAR`` file.
        dir_type (str):
            The type of directory the ``OUTCAR`` is in (e.g. ``bulk`` or
            ``defect``) for informative error messages.
        total_energy (list | float | None):
            The already-parsed total energy for the structure. If provided,
            will check that the total energy of the ``OUTCAR`` matches this
            value / one of these values, and throw a warning if not.

    Returns:
        np.ndarray:
            The core potentials from the last ionic step in the ``OUTCAR``.
    """
    # initialise Outcar class without running __init__ method:
    outcar = Outcar.__new__(Outcar)
    outcar.filename = _get_outcar_path(outcar_path)
    core_pots_list = outcar.read_avg_core_poten()
    if not core_pots_list:
        _raise_incomplete_outcar_error(outcar_path, dir_type=dir_type)

    _check_outcar_energy(outcar_path, total_energy=total_energy)

    return -1 * np.array(core_pots_list[-1])  # core potentials from last step


def _get_final_energy_from_outcar(outcar_path):
    """
    Get the final total energy from an ``OUTCAR`` file, even if the calculation
    was not completed.

    Templated on the ``OUTCAR`` parsing code from ``pymatgen``, but works even
    if the ``OUTCAR`` is incomplete.
    """
    e0_pattern = re.compile(r"energy\(sigma->0\)\s*=\s+([\d\-\.]+)")
    e0 = None
    for line in reverse_readfile(outcar_path):
        clean = line.strip()
        if e0 is None and (match := e0_pattern.search(clean)):
            e0 = float(match[1])

    return e0


def _get_core_potentials_from_outcar_obj(
    outcar: Outcar, dir_type: str = "", total_energy: list | float | None = None
):
    site_potentials = outcar.electrostatic_potential
    if site_potentials is None or len(site_potentials) == 0:  # else average core potentials (last step)
        if not (avg_core_potentials := outcar.read_avg_core_poten()):
            _raise_incomplete_outcar_error(outcar, dir_type=dir_type)
        site_potentials = avg_core_potentials[-1]
    _check_outcar_energy(outcar, total_energy=total_energy)

    return -1 * np.array(site_potentials)


def _check_outcar_energy(outcar: Outcar | PathLike, total_energy: list | float | None = None):
    if total_energy:
        outcar_energy = (
            outcar.final_energy if isinstance(outcar, Outcar) else _get_final_energy_from_outcar(outcar)
        )
        total_energy = total_energy if isinstance(total_energy, list) else [total_energy]
        total_energies = set(np.round(total_energy, 3))
        formatted_total_energy = "eV, ".join(f"{energy:.3f}" for energy in total_energies) + " eV"
        if len(total_energies) == 2:  # most cases, final energy and last electronic step energy
            formatted_total_energy += "; final energy & last electronic step energy"
        if not any(np.isclose(outcar_energy, energy, atol=0.025) for energy in total_energy):
            # 0.025 eV tolerance
            warnings.warn(
                f"The total energies of the provided (bulk) `OUTCAR` ({outcar_energy:.3f} eV), "
                f"used to obtain the atomic core potentials for the eFNV correction, and the "
                f"`vasprun.xml` ({formatted_total_energy}), used for energies and structures, do not "
                f"match. Please make sure the correct file combination is being used!"
            )


def _raise_incomplete_outcar_error(outcar: PathLike | Outcar, dir_type: str = ""):
    """
    Raise error about supplied ``OUTCAR`` not having atomic core potential
    info.

    Input outcar is either a path or a ``pymatgen`` |Outcar| object
    """
    outcar_info = f"`OUTCAR` at {outcar}" if isinstance(outcar, PathLike) else "`OUTCAR` object"
    dir_type = f"{dir_type} " if dir_type else ""
    raise ValueError(
        f"Unable to parse atomic core potentials from {dir_type}{outcar_info}. This can happen if "
        f"`ICORELEVEL` was not set to 0 (= default) in the `INCAR`, the calculation was finished "
        f"prematurely with a `STOPCAR`, or the calculation crashed. The Kumagai (eFNV) charge correction "
        f"cannot be computed without this data!"
    )


def get_procar(procar_path: PathLike) -> Procar:
    """
    Read the ``PROCAR(.gz)`` file as a ``pymatgen`` |Procar| object.

    Previously, ``pymatgen`` |Procar| parsing did not support SOC calculations,
    however this was updated in
    https://github.com/materialsproject/pymatgen/pull/3890 to use code from
    ``easyunfold`` (https://smtg-bham.github.io/easyunfold -- a package for
    unfolding electronic band structures for symmetry-broken / defect /
    dopant systems, with many plotting & analysis tools).
    """
    try:
        procar_path = find_archived_fname(str(procar_path))  # convert to string if Path object
    except FileNotFoundError:
        raise FileNotFoundError(f"PROCAR file not found at {procar_path}(.gz/.xz/.bz/.lzma)!") from None

    return Procar(procar_path)


def _get_output_files_and_check_if_multiple(
    output_file: PathLike = "vasprun.xml", path: PathLike = "."
) -> tuple[PathLike, bool]:
    """
    Search for all files with filenames matching ``output_file``, case-
    insensitive.

    Args:
        output_file (PathLike):
            The filename to search for (case-insensitive). Should be either
            ``vasprun.xml``, ``OUTCAR``, ``LOCPOT`` or ``PROCAR``.
        path (PathLike):
            The path to the directory to search in.

    Returns:
        Tuple[PathLike, bool]:
            The path to the identified file, and a boolean indicating whether
            multiple files were found.
    """
    if output_file.lower() == "vasprun.xml":
        search_patterns = ["vasprun", ".xml"]
    else:
        search_patterns = [output_file.lower()]

    files = os.listdir(path)
    output_files = [
        filename
        for filename in files
        if all(i in filename.lower() for i in search_patterns) and not filename.startswith(".")
    ]
    # sort by direct match to {output_file}, direct match to {output_file}.gz, then alphabetically:
    if output_files := sorted(
        output_files,
        key=lambda x: (x == output_file, x == f"{output_file}.gz", x),
        reverse=True,
    ):
        output_path = os.path.join(path, output_files[0])
        return (output_path, True) if len(output_files) > 1 else (output_path, False)
    return (
        os.path.join(path, output_file),
        False,
    )  # so `get_X()` will raise an informative FileNotFoundError


_CALC_OUTPUT_MASK = ("vasprun.xml", "vasprun.xml.gz")
"""
Filename patterns that identify calculation output files.
"""

_SUBFOLDER_PRIORITY = [
    "vasp_ncl",
    "singlepoint",
    "final",
    "relax",
    "vasp_std",
    "vasp_nkred_std",
    "vasp_gam",
]
"""
Priority order when auto-detecting calculation subfolders.
"""


def _dataframe_of_files(root: Path) -> pd.DataFrame:
    """
    Get a dataframe with one row per file under ``root``, found recursively.

    Hidden files/directories (names starting with ``"."``) and files
    sitting directly in ``root`` (i.e. with only one path component
    relative to ``root``) are excluded.

    Columns: ``filename``, ``full_path``, ``folder_path``,
    ``folder_in_root`` (the first path component relative to ``root``).

    Args:
        root (Path):
            Path to the root directory.

    Returns:
        pd.DataFrame:
            One row per discovered file.
    """
    root = Path(root)
    rows: list[dict[str, Any]] = []
    for f in root.rglob("*"):  # recursively find all files under root, ignoring hidden folders/files
        if f.is_file():
            relative_parts = f.relative_to(root).parts
            if any(part.startswith(".") for part in relative_parts) or len(relative_parts) < 2:
                continue  # ignore hidden files and folders, and files in root directory itself
            rows.append(
                {
                    "filename": f.name,
                    "full_path": f,
                    "folder_path": f.parent,
                    "folder_in_root": relative_parts[0],
                }
            )
    return pd.DataFrame(rows)


def _get_calc_files_df(root: Path, calc_output_mask: Iterable[str] = _CALC_OUTPUT_MASK) -> pd.DataFrame:
    """
    Get a DataFrame of calculation output files (matching ``calc_output_mask``)
    found recursively under ``root``, excluding hidden files/directories and
    files sitting directly in ``root``.

    This is a filtered view of :func:`_dataframe_of_files`.

    Args:
        root (Path):
            Path to the root directory.
        calc_output_mask (Iterable[str]):
            Iterable of filename patterns to match.  Defaults to
            ``_CALC_OUTPUT_MASK`` (``("vasprun.xml", "vasprun.xml.gz")``).
            Filenames containing any of these patterns are matched
            (case-sensitive).

    Returns:
        pd.DataFrame:
            One row per matching calculation output file.
    """
    files_df = _dataframe_of_files(root)
    if files_df.empty:
        return pd.DataFrame()
    pattern = "|".join(map(re.escape, calc_output_mask))
    return files_df[files_df["filename"].str.contains(pattern, regex=True, na=False)]


def _determine_subfolder(
    files_df: pd.DataFrame,
    candidate_folders: list[str] | None = None,
    subfolder_priority: list[str] = _SUBFOLDER_PRIORITY,
) -> str:
    """
    Pick the highest-priority calculation subfolder name present in
    ``files_df`` (restricted to rows whose ``folder_in_root`` is in
    ``candidate_folders``), or ``"."`` if none of the priority names are found.

    Args:
        files_df (pd.DataFrame):
            DataFrame produced by :func:`_dataframe_of_files`, filtered
            to calculation output files.
        candidate_folders (list[str]):
            Top-level folder names to consider. If ``None`` (default),
            considers all top-level folder names.
        subfolder_priority (list[str]):
            Priority order for subfolder names. Defaults to
            ``_SUBFOLDER_PRIORITY`` (``["vasp_ncl", "singlepoint", "final",
            "relax", "vasp_std", "vasp_nkred_std", "vasp_gam"]``) where folder
            names are compared case-insensitively.

    Returns:
        str:
            The detected subfolder name, or ``"."``.
    """
    candidate_folder_df = (
        files_df[files_df["folder_in_root"].isin(candidate_folders)]
        if candidate_folders is not None
        else files_df
    )
    folder_names = sorted({p.name for p in candidate_folder_df["folder_path"]})  # sorted for determinism
    for subfolder in subfolder_priority:
        if match := next((name for name in folder_names if name.lower() == subfolder), None):
            return match  # return matched name (not ``subfolder`` key which may differ)
    return "."


def _find_calc_outputs(
    output_path: PathLike,
    subfolder: PathLike | None = None,
) -> tuple[pd.DataFrame, list[str], str]:
    """
    Recursively find calculation output files under ``output_path`` and auto-
    detect the calculation subfolder when ``subfolder`` is ``None``.

    Shared discovery logic used by both :class:`~doped.analysis.DefectsParser`
    and :class:`~doped.chemical_potentials.CompetingPhasesAnalyzer`.

    Args:
        output_path (PathLike):
            Root directory to search.
        subfolder (PathLike | None):
            Explicit subfolder name (e.g. ``"vasp_std"``). If ``None``,
            auto-detected using ``_SUBFOLDER_PRIORITY`` (``["vasp_ncl",
            "singlepoint", "final", "relax", "vasp_std", "vasp_nkred_std",
            "vasp_gam"]``) where folder names are compared case-insensitively.

    Returns:
        tuple[pd.DataFrame, list[str], str]:
            ``(calc_files_df, candidate_folders, resolved_subfolder)``
            where ``resolved_subfolder`` is the auto-detected subfolder name
            (or ``"."`` when no priority subfolder is found), or ``subfolder``
            if set.
    """
    calc_files_df = _get_calc_files_df(Path(output_path))
    if calc_files_df.empty:
        return pd.DataFrame(), [], "."

    candidate_folders = calc_files_df["folder_in_root"].unique().tolist()
    resolved_subfolder = (
        _determine_subfolder(calc_files_df, candidate_folders) if subfolder is None else str(subfolder)
    )
    return calc_files_df, candidate_folders, resolved_subfolder


def get_composition_diff(
    composition_1: Structure | Composition, composition_2: Structure | Composition
) -> dict[str, int]:
    """
    Get the composition difference between |Structure|/|Composition| objects.

    Used in ``doped`` to get the composition differences between defect and
    bulk supercells.

    Args:
        composition_1 (|Structure| | |Composition|):
            The defect structure or composition.
        composition_2 (|Structure| | |Composition|):
            The bulk structure or composition.

    Returns:
        dict[str, int]:
            The (non-zero) differences in the number of atoms of each element
            in ``composition_1`` relative to ``composition_2`` (e.g.
            ``{"Cd": -1, "Te": 1}`` for a ``Te_Cd`` antisite).
    """
    comp_1_dict = (
        composition_1.composition if isinstance(composition_1, Structure) else composition_1
    ).get_el_amt_dict()
    comp_2_dict = (
        composition_2.composition if isinstance(composition_2, Structure) else composition_2
    ).get_el_amt_dict()
    return {
        element: diff
        for element in comp_1_dict | comp_2_dict
        if (diff := int(comp_1_dict.get(element, 0) - comp_2_dict.get(element, 0))) != 0
    }


def guess_defect_type_from_composition_diff(
    defect: Structure | Composition,
    bulk: Structure | Composition,
    _parameter_order_warn: bool = True,
) -> str:
    """
    Guess the defect type from the difference in composition between a defect
    structure and a bulk structure (see ``get_composition_diff``).

    Note that the composition difference alone cannot distinguish e.g. a
    substitution from a separated vacancy + interstitial pair; see
    ``get_point_defect_types_and_site_indices`` for the point defects
    identified by site matching. This function assumes a point defect (i.e.
    substitution rather than vacancy + interstitial pair) where possible,
    otherwise a defect complex ("complex").

    Args:
        defect (|Structure| | |Composition|):
            The defect structure or composition.
        bulk (|Structure| | |Composition|):
            The bulk structure or composition.

    Returns:
        str:
            The guessed defect type (``interstitial``, ``vacancy``,
            ``substitution`` or ``complex``).
    """
    if _parameter_order_warn:
        _warn_parameter_order("guess_defect_type_from_composition_diff")  # TODO: Remove in doped v4.1
    composition_diff = get_composition_diff(defect, bulk)

    if len(composition_diff) == 1 and next(iter(composition_diff.values())) == 1:
        defect_type = "interstitial"
    elif len(composition_diff) == 1 and next(iter(composition_diff.values())) == -1:
        defect_type = "vacancy"
    elif len(composition_diff) == 2 and all(i in composition_diff.values() for i in [-1, 1]):
        defect_type = "substitution"
    else:
        defect_type = "complex"

    if len(composition_diff) > 5:  # likely a mistake, warn user:
        warnings.warn(
            f"The composition difference between the defect and bulk structures ({composition_diff}) is "
            f"quite large, suggesting either a large complex defect or a mistake in the inputs. Beware!"
        )

    return defect_type


def _is_split_interstitial(
    site_frac_coords: ArrayLike,
    pair_frac_coords: ArrayLike,
    bulk_frac_coords: ArrayLike,
    lattice: Lattice,
) -> bool:
    """
    Determine whether two atoms form a split interstitial about a bulk site.

    This requires the two atoms to be:

    - Similarly displaced from the site, with their distances to the site
      within 15% of each other.
    - Split across the site, with the midpoint of the pair closer to the site
      than half the distance from the site to the nearer atom.
    - Local to the site, with both atoms closer to the site than its shortest
      bond length (i.e. its distance to the nearest bulk site, of any species;
      floored at 1 Å).

    Args:
        site_frac_coords (ArrayLike):
            Fractional coordinates of the (vacated / shared) bulk site.
        pair_frac_coords (ArrayLike):
            Fractional coordinates of the two atoms.
        bulk_frac_coords (ArrayLike):
            Fractional coordinates of all bulk sites (including the site
            itself).
        lattice (Lattice):
            The lattice of the structures.

    Returns:
        bool: Whether the two atoms form a split interstitial about the site.
    """
    site_frac_coords = np.reshape(np.asarray(site_frac_coords, dtype=float), (1, 3))
    vecs = pbc_shortest_vectors(lattice, site_frac_coords, np.asarray(pair_frac_coords, dtype=float))[0]
    dists = np.linalg.norm(vecs, axis=1)
    site_bond_length = max(  # shortest bond length of the site, floored at 1 Å (as for ``site_tol``)
        np.partition(lattice.get_all_distances(site_frac_coords, bulk_frac_coords)[0], 1)[1], 1
    )  # (``np.partition(..., 1)[1]``: second-smallest distance, as the smallest is the site itself)
    return bool(
        abs(dists[0] - dists[1]) < 0.15 * dists.max()  # similar displacements from the site
        and np.linalg.norm(vecs.sum(axis=0) / 2) < 0.5 * dists.min()  # split across the site
        and dists.max() <= site_bond_length  # both local to the site
    )


def _get_site_dist_tols(
    bulk_supercell: Structure,
    site_tol: float | None,
    abs_tol: bool,
    site_indices: list[int] | np.ndarray | None = None,
) -> np.ndarray:
    """
    Get the distance tolerance for site matching of each bulk site (or only
    ``site_indices``), as used in ``get_defect_site_indices``.

    This is ``inf`` if ``site_tol`` is ``None`` (then only unmatched sites are
    considered defect sites), otherwise ``site_tol`` x the shortest bond length
    of the site (to any species, floored at 1 Å), or ``site_tol`` in Å if
    ``abs_tol``.
    """
    indices = (
        np.arange(len(bulk_supercell)) if site_indices is None else np.asarray(site_indices, dtype=int)
    )
    site_dist_tols = np.full(len(indices), np.inf if site_tol is None else site_tol, dtype=float)
    if site_tol is not None and not abs_tol:
        dists = bulk_supercell.lattice.get_all_distances(
            bulk_supercell.frac_coords[indices], bulk_supercell.frac_coords
        )
        dists[np.arange(len(indices)), indices] = np.inf  # exclude self-distances
        site_dist_tols *= np.maximum(dists.min(axis=1), 1)  # shortest bond lengths, floored at 1 Å
    return site_dist_tols


def get_defect_site_indices(
    defect_supercell: Structure,
    bulk_supercell: Structure,
    site_tol: float | None = None,  # TODO: Change to 0.4 and add complex defect handling
    abs_tol: bool = False,
    use_oxi_states: bool = False,
    rms: bool = False,
) -> tuple[list[int], list[int]]:
    """
    Get the indices of defect sites in the bulk (vacancies / substitutions) and
    defect (interstitials / substitutions) supercells.

    Defect sites are determined by matching sites in the bulk and defect
    structures (by element and distances), according to ``site_tol``. If
    ``site_tol`` is set, split interstitials are also identified (see
    ``_is_split_interstitial``), with the bulk site returned as a missing site
    (even if the split-interstitial atoms are within the distance tolerance)
    and both atoms as additional defect sites. See
    ``get_point_defect_types_and_site_indices`` for the point defects (and
    their types) which these sites correspond to.

    Note that this assumes consistent cell definitions (lattice vectors and
    bases) for the input defect and bulk supercells, and does not perform any
    structural re-orientations (for which ``orient_defect_supercell_like_bulk``
    can be used).

    Args:
        defect_supercell (|Structure|):
            The defect supercell structure.
        bulk_supercell (|Structure|):
            The bulk supercell structure.
        site_tol (float | None):
            The (fractional) tolerance for matching sites between the defect
            and bulk structures. If ``abs_tol`` is ``False`` (default), then
            the distance threshold for matching each bulk site is set to the
            product of ``site_tol`` and the shortest bond length of that site
            in the bulk structure (i.e. its distance to the nearest other site,
            of any species; floored at 1 Å), otherwise the value is used
            directly (as a length in Å). Values around 0.4 are recommended.
            If ``None`` (default), we assume a single point defect and return
            the site of largest mismatch.
        abs_tol (bool):
            Whether to use ``site_tol`` as an absolute distance tolerance (in
            Å) instead of a fractional tolerance (in terms of the shortest bond
            length of each bulk site). Default is ``False``.
        use_oxi_states (bool):
            Whether to use the oxidation states of the sites in the bulk and
            defect structures when considering matching sites (such that e.g.
            ``Fe3+`` and ``Fe2+`` would be considered different species).
            Default is ``False``.
        rms (bool):
            Site mapping (using linear assignment) -- used to determine defect
            sites -- will be that which minimises either the summed `squared`
            distances (i.e. the RMS displacement; if ``rms`` is ``True``) or
            the summed distances (if ``False``, default) between all paired
            sites.

    Returns:
        missing_bulk_site_indices (list[int]):
            Indices of sites in the bulk structure that do not match any site
            in the defect structure (according to ``site_tol`` choice).
        additional_defect_site_indices (list[int]):
            Indices of sites in the defect structure that do not match any site
            in the bulk structure (according to ``site_tol`` choice).
    """
    bulk_composition = bulk_supercell.composition
    defect_composition = defect_supercell.composition

    defect_type = guess_defect_type_from_composition_diff(
        defect_composition, bulk_composition, _parameter_order_warn=False
    )  # internal call with correct (defect, bulk) ordering; don't warn

    if site_tol is None and defect_type == "complex":
        comp_diff = get_composition_diff(defect_composition, bulk_composition)
        raise ValueError(
            f"Based on the composition difference between defect and bulk structures ({comp_diff}), "
            f"the defect is a complex defect, but ``site_tol`` is set to ``None`` which enforces the "
            f"assumption of a point defect. Please set ``site_tol`` to allow parsing of complex defect "
            f"sites."
        )

    oxi_state_decorated = [  # if all sites in both structures are not oxi-state decorated / neutral
        any(i in site.species_string for i in ["+", "-", "0"])
        for site in [*bulk_supercell.sites, *defect_supercell.sites]
    ]
    if len(set(oxi_state_decorated)) > 1 and use_oxi_states:  # not consistent, ignore oxi states:
        warnings.warn(
            "`use_oxi_states` was set to `True`, but not all sites in the bulk and defect structures are "
            "oxidation state decorated. Setting `use_oxi_states` to `False`."
        )
        use_oxi_states = False

    elt_symbols = (  # species strings as parsed by ``get_coords_and_idx_of_species``:
        {_parse_site_species_str(site) for site in [*bulk_supercell, *defect_supercell]}
        if use_oxi_states
        else {species.symbol for species in bulk_composition.elements + defect_composition.elements}
    )
    additional_defect_site_indices = []
    missing_bulk_site_indices = []

    site_dist_tols = _get_site_dist_tols(bulk_supercell, site_tol, abs_tol)

    for elt_symbol in elt_symbols:
        bulk_species_fcoords, bulk_species_indices = get_coords_and_idx_of_species(
            bulk_supercell, elt_symbol, use_oxi_states=use_oxi_states
        )
        defect_species_fcoords, defect_species_indices = get_coords_and_idx_of_species(
            defect_supercell, elt_symbol, use_oxi_states=use_oxi_states
        )
        site_mapping = _get_site_mapping_from_coords_and_indices(
            defect_species_fcoords,
            bulk_species_fcoords,
            lattice=bulk_supercell.lattice,
            s1_indices=defect_species_indices,
            s2_indices=bulk_species_indices,
            rms=rms,
        )
        defect_site_mappings = [
            mapping
            for mapping in site_mapping
            if mapping[0] is None or mapping[0] > site_dist_tols[mapping[2]]
        ]

        # for split interstitials, we treat it as 2X_i + V_X even if either X_i is within the matching
        # tolerance of V_X, so flag any matched X which forms a split interstitial with an additional X_i:
        extra_idxs = [m[1] for m in defect_site_mappings if m[1] is not None]  # additional defect sites
        if site_tol is not None and bulk_species_indices.size and extra_idxs:
            matched = {m[2]: m for m in site_mapping if m[0] is not None and m[0] <= site_dist_tols[m[2]]}
            _dists, nearest_idxs = _get_closest_coords(
                defect_supercell.frac_coords[extra_idxs], bulk_species_fcoords, bulk_supercell.lattice
            )
            for extra_idx, nearest_idx in zip(extra_idxs, nearest_idxs, strict=True):
                mapping = matched.get(bulk_species_indices[nearest_idx])
                if mapping and _is_split_interstitial(
                    bulk_species_fcoords[nearest_idx],
                    defect_supercell.frac_coords[[extra_idx, mapping[1]]],
                    bulk_supercell.frac_coords,
                    bulk_supercell.lattice,
                ):
                    defect_site_mappings.append(matched.pop(mapping[2]))  # pop: ensure not added twice

        for _dist, defect_idx, bulk_idx in defect_site_mappings:
            if bulk_idx is not None:  # missing bulk site
                missing_bulk_site_indices.append(bulk_idx)
            if defect_idx is not None:  # additional defect site (may be from same matched tuple if dist
                additional_defect_site_indices.append(defect_idx)  # greater than site_dist_tol)

    # Sanity checks; reasonable number of defects detected, and matching lattice definitions:
    n_defect_sites = max(len(missing_bulk_site_indices), len(additional_defect_site_indices))
    if not n_defect_sites:
        comp_diff = get_composition_diff(defect_composition, bulk_composition)
        warnings.warn(
            f"No defect sites could be identified from the defect and bulk supercells (composition "
            f"difference: {comp_diff}) with ``site_tol`` = {site_tol}, suggesting that ``site_tol`` is "
            f"too large, or that the defect and bulk supercells are equivalent."
        )
        return missing_bulk_site_indices, additional_defect_site_indices

    if n_defect_sites > 0.1 * len(bulk_supercell):  # >10% of sites flagged; likely spurious
        warnings.warn(
            f"{n_defect_sites} sites were identified as defect sites (more than 10% of the "
            f"{len(bulk_supercell)} sites in the bulk supercell) with ``site_tol`` = {site_tol}, "
            f"suggesting that ``site_tol`` is too small, or that the defect and bulk supercells do not "
            f"match -- unless this is expected (e.g. alloying / defect-ordering)."
        )

    # check lattice definitions; use a detected site as the reference position for the atom-mapping
    # diagnostic; any site in the cell will do if the supercells globally mismatch
    check_atom_mapping_far_from_defect(
        defect_supercell,
        bulk_supercell,
        defect_supercell[additional_defect_site_indices[0]].frac_coords
        if additional_defect_site_indices
        else bulk_supercell[missing_bulk_site_indices[0]].frac_coords,
    )  # throws informative warning about global site (lattice definition) mismatch
    # Note: This function checks (and warns, if necessary) for large mismatches between defect and bulk
    # supercells, where a common case is a symmetry-equivalent bulk supercell but with a different
    # basis/definition for the atomic positions (discussion:
    # doped.readthedocs.io/en/latest/Troubleshooting.html#mis-matching-bulk-and-defect-supercells ).
    # Such supercells are re-oriented to match upon parsing (``orient_defect_supercell_like_bulk``, in
    # ``DefectParser.from_paths``; with the electrostatic potential data for finite-size corrections
    # treated accordingly), so this warning should only be seen there for supercells which could not be
    # matched in this way. Note that the matching orientation (and thus defect site) is typically one of
    # many equivalent choices in such cases.

    return missing_bulk_site_indices, additional_defect_site_indices


def get_point_defect_types_and_site_indices(
    defect_supercell: Structure,
    bulk_supercell: Structure,
    site_tol: float | None = 0.4,
    abs_tol: bool = False,
    use_oxi_states: bool = False,
    rms: bool = False,
) -> list[tuple[str, int | None, int | None]]:
    """
    Determine the point defects present in the defect supercell, as their types
    and indices of the defect sites in the bulk (vacancies / substitutions) and
    defect (interstitials / substitutions) supercells.

    Defect sites are determined with ``get_defect_site_indices`` (matching
    sites in the bulk and defect structures by element and distance, according
    to ``site_tol``, and identifying split interstitials). Missing bulk sites
    are then paired with additional defect sites of a `different` species
    within the site's distance tolerance as substitutions, with the remaining
    missing bulk sites and additional defect sites giving vacancies and
    interstitials respectively. Multiple point defects thus correspond to a
    defect complex (e.g. a split vacancy, as a vacancy + interstitial +
    vacancy).

    Note that this assumes consistent cell definitions (lattice vectors and
    bases) for the input defect and bulk supercells, and does not perform any
    structural re-orientations (for which ``orient_defect_supercell_like_bulk``
    can be used).

    Args:
        defect_supercell (|Structure|):
            The defect supercell structure.
        bulk_supercell (|Structure|):
            The bulk supercell structure.
        site_tol (float | None):
            The (fractional) tolerance for matching sites between the defect
            and bulk structures. If ``abs_tol`` is ``False`` (default), then
            the distance threshold for matching each bulk site is set to the
            product of ``site_tol`` and the shortest bond length of that site
            in the bulk structure (i.e. its distance to the nearest other site,
            of any species; floored at 1 Å), otherwise the value is used
            directly (as a length in Å). If ``None``, a single point defect is
            assumed, with its type determined by the composition difference
            and its site as the site of largest mismatch. Default is 0.4.
        abs_tol (bool):
            Whether to use ``site_tol`` as an absolute distance tolerance (in
            Å) instead of a fractional tolerance (in terms of the shortest bond
            length of each bulk site). Default is ``False``.
        use_oxi_states (bool):
            Whether to use the oxidation states of the sites in the bulk and
            defect structures when considering matching sites (such that e.g.
            ``Fe3+`` and ``Fe2+`` would be considered different species).
            Default is ``False``.
        rms (bool):
            Site mapping (using linear assignment) -- used to determine defect
            sites -- will be that which minimises either the summed `squared`
            distances (i.e. the RMS displacement; if ``rms`` is ``True``) or
            the summed distances (if ``False``, default) between all paired
            sites.

    Returns:
        list[tuple[str, int | None, int | None]]:
            The point defects found, as ``(defect_type, bulk_site_index,
            defect_site_index)`` tuples, where ``defect_type`` is
            ``"vacancy"``, ``"substitution"`` or ``"interstitial"``, and the
            bulk / defect site index is ``None`` for interstitials / vacancies
            respectively.
    """
    missing_idxs, additional_idxs = get_defect_site_indices(
        defect_supercell,
        bulk_supercell,
        site_tol=site_tol,
        abs_tol=abs_tol,
        use_oxi_states=use_oxi_states,
        rms=rms,
    )
    if site_tol is None:  # single point defect, typed by the composition difference
        return [
            (
                guess_defect_type_from_composition_diff(
                    defect_supercell, bulk_supercell, _parameter_order_warn=False
                ),
                missing_idxs[0] if missing_idxs else None,
                additional_idxs[0] if additional_idxs else None,
            )
        ]

    pairs: list[tuple[int, int]] = []  # (missing bulk site, additional defect site) substitution pairs
    if missing_idxs and additional_idxs:
        dists = bulk_supercell.lattice.get_all_distances(
            bulk_supercell.frac_coords[missing_idxs], defect_supercell.frac_coords[additional_idxs]
        )
        bulk_species, defect_species = (
            [_parse_site_species_str(structure[i], wout_charge=not use_oxi_states) for i in idxs]
            for structure, idxs in ((bulk_supercell, missing_idxs), (defect_supercell, additional_idxs))
        )
        site_dist_tols = _get_site_dist_tols(bulk_supercell, site_tol, abs_tol, site_indices=missing_idxs)
        valid = (dists <= site_dist_tols[:, None]) & (
            np.array(bulk_species)[:, None] != np.array(defect_species)[None, :]
        )  # substituting species differs from the bulk site species, and within the site's tolerance
        rows, cols = linear_sum_assignment(np.where(valid, dists**2 if rms else dists, 1e6))
        pairs = [
            (missing_idxs[r], additional_idxs[c]) for r, c in zip(rows, cols, strict=True) if valid[r, c]
        ]

    paired_missing, paired_additional = ({pair[i] for pair in pairs} for i in (0, 1))
    return [
        *(("substitution", bulk_idx, defect_idx) for bulk_idx, defect_idx in pairs),
        *(("vacancy", idx, None) for idx in missing_idxs if idx not in paired_missing),
        *(("interstitial", None, idx) for idx in additional_idxs if idx not in paired_additional),
    ]


def get_coords_and_idx_of_species(
    structure_or_sites: SiteCollection,
    species_name: str,
    frac_coords: bool = True,
    use_oxi_states: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Get arrays of the coordinates and indices of the given species in the
    structure/list of sites.
    """
    coords = []
    idx = []
    for i, site in enumerate(structure_or_sites):
        if _parse_site_species_str(site, wout_charge=not use_oxi_states) == species_name:
            coords.append(site.frac_coords if frac_coords else site.coords)
            idx.append(i)

    return np.array(coords), np.array(idx)


def get_matching_site(
    site: PeriodicSite | np.ndarray, structure: Structure, anonymous: bool = False, tol: float = 0.5
) -> PeriodicSite:
    """
    Get the (closest) matching |PeriodicSite| in ``structure`` for the input
    ``site``, which can be a |PeriodicSite| or fractional coordinates.

    If the closest matching site in ``structure`` is > ``tol`` Å (0.5 Å by
    default) away from the input ``site`` coordinates, an error is raised.

    Automatically accounts for possible differences in assigned oxidation
    states, site property dicts etc.

    Args:
        site (|PeriodicSite| | np.ndarray):
            The site for which to find the closest matching site in
            ``structure``, either as a |PeriodicSite| or fractional
            coordinates array. If fractional coordinates, then ``anonymous``
            is set to ``True``.
        structure (|Structure|):
            The structure in which to search for matching sites to ``site``.
        anonymous (bool):
            Whether to use anonymous matching, allowing different
            species/elements to match each other (i.e. just matching based on
            coordinates). Default is ``False`` if ``site`` is a
            |PeriodicSite|, and ``True`` if ``site`` is fractional
            coordinates.
        tol (float):
            A distance tolerance (in Å), where an error will be thrown if the
            closest matching site is > ``tol`` Å away from the input ``site``.
            Default is 0.5 Å.

    Returns:
        PeriodicSite:
            The closest matching site in ``structure`` to the input ``site``.
    """
    from doped.core import remove_site_oxi_state

    if (
        isinstance(site, PeriodicSite) and not anonymous
    ):  # try directly match first         if site in structure:
        if site in structure:
            return site

        site_w_no_ox_state = deepcopy(site)
        remove_site_oxi_state(site_w_no_ox_state)
        site_w_no_ox_state.properties = {}

        bulk_sites_w_no_ox_state = structure.copy().sites
        for bulk_site in bulk_sites_w_no_ox_state:
            remove_site_oxi_state(bulk_site)
            bulk_site.properties = {}

        if site_w_no_ox_state in bulk_sites_w_no_ox_state:
            return structure.sites[bulk_sites_w_no_ox_state.index(site_w_no_ox_state)]

    site_frac_coords = (
        site.frac_coords if hasattr(site, "frac_coords") else np.array(site, dtype=float)
    )  # ensure site is in fractional coords

    # else get closest site in structure, raising error if not within tol Å:
    if isinstance(site, PeriodicSite) and not anonymous:  # reduce to only matching species
        candidate_frac_coords, candidate_indices = get_coords_and_idx_of_species(
            structure, site.specie.symbol
        )
    else:
        candidate_frac_coords = structure.frac_coords
        candidate_indices = np.arange(len(structure))

    closest_site_idx = candidate_indices[
        np.argmin(structure.lattice.get_all_distances(site_frac_coords, candidate_frac_coords).ravel())
    ]
    closest_site = structure.sites[closest_site_idx]

    closest_site_dist = closest_site.distance_and_image_from_frac_coords(site_frac_coords)[0]
    if closest_site_dist > tol:
        raise ValueError(
            f"Closest site to input defect site ({site}) in bulk supercell is {closest_site} "
            f"with distance {closest_site_dist:.2f} Å (greater than {tol} Å and suggesting a likely "
            f"mismatch in sites/structures here!)."
        )

    if (
        not anonymous
        and isinstance(site, PeriodicSite)
        and site.specie.symbol != closest_site.specie.symbol
    ):
        raise ValueError(
            f"Closest site to input defect site ({site}) in bulk supercell is {closest_site} "
            f"with distance {closest_site_dist:.2f} Å which is a different element! Set `anonymous=True` "
            f"to allow matching of different elements/species if this is desired."
        )

    return closest_site


def _create_unrelaxed_defect_structure(
    defect_supercell: Structure,
    bulk_supercell: Structure,
    defect_site_idx: int | None = None,
    bulk_site_idx: int | None = None,
    defect_coords: bool = False,
) -> Structure:
    """
    Create the unrelaxed defect structure, which corresponds to the bulk
    supercell with the `"unrelaxed"` defect site.

    The unrelaxed defect site corresponds to the vacancy/substitution site in
    the pristine (bulk) supercell for vacancies/substitutions, and the
    `relaxed` interstitial site for interstitials (as the assignment of their
    initial site is ambiguous).

    Args:
        defect_supercell (Structure):
            The defect structure.
        bulk_supercell (Structure):
            The bulk structure.
        defect_site_idx (int):
            The index of the defect site to use in the `"unreleaxed"` defect
            structure. Just for consistency with the relaxed defect structure.
        bulk_site_idx (int):
            The index of the site in the bulk structure that corresponds to the
            defect site in the defect structure.
        defect_coords (bool):
            Whether to use the fractional coordinates of the defect site in the
            defect structure, or the bulk structure. Irrelevant for vacancies.
            Parent functions in ``doped`` use ``True`` for interstitials, and
            ``False`` for substitutions (i.e. use bulk site coords).

    Returns:
        Structure:
            The `"unrelaxed"` defect structure.
    """
    unrelaxed_defect_structure = bulk_supercell.copy()  # create unrelaxed defect structure

    if bulk_site_idx is not None:
        unrelaxed_defect_structure.remove_sites([bulk_site_idx])

    if defect_site_idx is not None:
        defect_site_in_defect = defect_supercell[defect_site_idx]
        if not defect_coords and bulk_site_idx is not None:
            defect_coords = bulk_supercell[bulk_site_idx].frac_coords
        else:
            defect_coords = defect_site_in_defect.frac_coords

        unrelaxed_defect_structure.insert(defect_site_idx, defect_site_in_defect.species, defect_coords)

    return unrelaxed_defect_structure


def _get_interstitial_frac_coords_via_primitive(
    bulk_supercell: Structure, symprec: float = 0.01, **interstitial_gen_kwargs
) -> np.ndarray:
    """
    Get the fractional coordinates of all candidate interstitial sites in
    ``bulk_supercell`` (from ``get_interstitial_sites``).

    The candidate sites are generated in the primitive cell of
    ``bulk_supercell`` and then unfolded to the supercell, which is faster.

    Args:
        bulk_supercell (|Structure|):
            Bulk supercell structure.
        symprec (float):
            Symmetry precision (in Å) for determining the primitive cell, also
            used as the distance tolerance for mapping ``bulk_supercell`` onto
            it. (Default: 0.01)
        **interstitial_gen_kwargs:
            Keyword arguments for ``get_interstitial_sites``.

    Returns:
        np.ndarray:
            ``(N, 3)`` array of candidate interstitial fractional coordinates
            in ``bulk_supercell``.
    """
    from doped.generation import get_interstitial_sites
    from doped.utils.symmetry import _get_supercell_to_prim_fold_map, get_primitive_structure

    primitive = get_primitive_structure(bulk_supercell, symprec=symprec)
    fold_map = (  # ``None`` if already primitive, or if no strict supercell -> primitive map is found
        _get_supercell_to_prim_fold_map(bulk_supercell, primitive, symprec=symprec)
        if len(primitive) < len(bulk_supercell)
        else None
    )
    host = bulk_supercell if fold_map is None else primitive
    equiv_fpos = np.array(
        [fpos for *_, equiv in get_interstitial_sites(host, **interstitial_gen_kwargs) for fpos in equiv]
    )
    if fold_map is None:
        return equiv_fpos

    # invert the fold map (supercell -> primitive frac coords: ``f @ M + t``), and add the primitive
    # lattice points within the supercell to get all images of each site in the supercell:
    M, translation = fold_map
    cosets = lattice_points_in_supercell(M)
    return ((equiv_fpos - translation) @ np.linalg.inv(M) + cosets[:, None]).reshape(-1, 3) % 1


def _guess_initial_defect_structure(
    unrelaxed_defect_structure: Structure,
    bulk_supercell: Structure,
    defect_type: str,
    defect_site: PeriodicSite,
    defect_site_in_bulk: PeriodicSite,
    defect_site_index: int | None,
) -> tuple[Structure, PeriodicSite]:
    """
    Guess the initial defect structure, corresponding to
    ``unrelaxed_defect_structure`` but with interstitials placed at the closest
    candidate interstitial site in the bulk supercell (based on default
    ``doped`` interstitial generation settings) to the relaxed interstitial
    site -- as this is likely the `initial` interstitial site.

    ``defect_site_in_bulk`` is updated to this guessed initial site if it is
    within 1 Å of the relaxed site, otherwise left unchanged (the relaxed
    site). For vacancies/substitutions, just returns a copy of
    ``unrelaxed_defect_structure`` and the unchanged ``defect_site_in_bulk``.

    Returns:
        tuple[Structure, PeriodicSite]:
            The guessed initial defect structure, and the (possibly updated)
            ``defect_site_in_bulk``.
    """
    guessed_initial_defect_structure = unrelaxed_defect_structure.copy()
    if defect_type != "interstitial":
        return guessed_initial_defect_structure, defect_site_in_bulk

    # (if defect_site_index was out of range interstitial will have been added at end)
    defect_site_index = min(cast("int", defect_site_index), len(guessed_initial_defect_structure) - 1)
    from doped.generation import _H_INTERSTITIAL_GEN_KWARGS

    # get closest candidate interstitial site in bulk supercell (based on default interstitial gen
    # settings) to the relaxed interstitial site, as this is likely the _initial_ interstitial site
    int_site = guessed_initial_defect_structure.pop(defect_site_index)
    int_gen_kwargs: dict[str, Any] = _H_INTERSTITIAL_GEN_KWARGS if int_site.species_string == "H" else {}
    all_equiv_fpos = _get_interstitial_frac_coords_via_primitive(bulk_supercell, **int_gen_kwargs)
    closest_cand_int_fcoords = all_equiv_fpos[  # closest candidate interstitial frac coords
        np.argmin(bulk_supercell.lattice.get_all_distances(defect_site.frac_coords, all_equiv_fpos))
    ]
    guessed_initial_defect_structure.insert(
        defect_site_index,  # place defect at same position as in supercell calculation
        int_site.species_string,
        closest_cand_int_fcoords,
        coords_are_cartesian=False,
        validate_proximity=True,
    )
    # if guessed initial site is sufficiently close to the relaxed site, then use it as
    # "defect_site_in_bulk", otherwise use the relaxed site:
    if defect_site_in_bulk.distance_and_image_from_frac_coords(closest_cand_int_fcoords)[0] < 1:
        defect_site_in_bulk = guessed_initial_defect_structure[defect_site_index]

    return guessed_initial_defect_structure, defect_site_in_bulk


def _guess_initial_complex_structure(
    unrelaxed_defect_structure: Structure,
    bulk_supercell: Structure,
    interstitial_sites: list[PeriodicSite],
    interstitial_site_indices: list[int],
) -> tuple[Structure, list[PeriodicSite]]:
    """
    Guess the initial defect structure, corresponding to
    ``unrelaxed_defect_structure`` but with each interstitial placed at the
    closest candidate interstitial site in the bulk supercell (based on default
    ``doped`` interstitial generation settings) to the relaxed interstitial
    site -- as this is likely the `initial` interstitial site.

    Returns the guessed initial (unrelaxed) site for each interstitial: this is
    the guessed initial site if it is within 1 Å of the relaxed site, otherwise
    the relaxed site itself. Interstitials whose closest candidate site is
    shared with another interstitial are not assigned (their relaxed sites are
    kept, and a warning is issued).

    Args:
        unrelaxed_defect_structure (Structure):
            The unrelaxed defect supercell structure.
        bulk_supercell (Structure):
            The bulk supercell structure, used to generate candidate
            interstitial sites.
        interstitial_sites (list[PeriodicSite]):
            The relaxed interstitial sites.
        interstitial_site_indices (list[int]):
            The indices of the interstitial sites in the defect supercell.

    Returns:
        tuple[Structure, list[PeriodicSite]]:
            The guessed initial defect structure, and the guessed initial
            (unrelaxed) site for each interstitial.
    """
    guessed_initial_defect_structure = unrelaxed_defect_structure.copy()
    interstitial_sites_in_bulk = list(interstitial_sites)  # copy

    if not interstitial_sites:
        return guessed_initial_defect_structure, interstitial_sites_in_bulk

    from doped.generation import _H_INTERSTITIAL_GEN_KWARGS

    # get candidate interstitials (for H present or not)
    int_is_H = [site.species_string == "H" for site in interstitial_sites]
    candidate_fpos = {
        is_H: _get_interstitial_frac_coords_via_primitive(
            bulk_supercell, **(_H_INTERSTITIAL_GEN_KWARGS if is_H else {})
        )
        for is_H in set(int_is_H)
    }

    # get closest candidate interstitials
    closest_candidate_list = []  # closest candidate interstitial frac coords in the bulk, per interstitial
    for defect_site, is_H in zip(interstitial_sites, int_is_H, strict=True):
        all_equiv_fpos = candidate_fpos[is_H]
        closest_candidate_list.append(
            all_equiv_fpos[
                np.argmin(
                    bulk_supercell.lattice.get_all_distances(defect_site.frac_coords, all_equiv_fpos)
                )
            ]
        )

    # TODO draft prevent collisions between interstitials to same candidate - how likely is this actually?
    # are there other similar issues?
    closest_candidates = np.array(closest_candidate_list)
    _vals, idxs, counts = np.unique(closest_candidates, axis=0, return_index=True, return_counts=True)
    accepted_candidates = idxs[counts == 1]
    rejected_candidates = [idx for idx in range(len(closest_candidates)) if idx not in accepted_candidates]

    if rejected_candidates:
        rejected_sites = [interstitial_sites[int_idx] for int_idx in rejected_candidates]
        warnings.warn(
            "The following relaxed interstitial(s) could not be assigned to guessed initial sites "
            "(multiple relaxed interstitials mapped to the same candidate site), so their relaxed "
            "sites are used instead:\n"
            + "\n".join(f"  - {site.species_string} at {site.frac_coords}" for site in rejected_sites)
        )

    # only use guessed sites if only correspond to one relaxed interstitial
    for int_idx in accepted_candidates:
        defect_site = interstitial_sites[int_idx]
        defect_site_index = interstitial_site_indices[int_idx]
        closest_cand_int_fcoords = closest_candidates[int_idx]

        int_site = guessed_initial_defect_structure.pop(defect_site_index)
        guessed_initial_defect_structure.insert(
            defect_site_index,  # place defect at same position as in supercell calculation
            int_site.species_string,
            closest_cand_int_fcoords,
            coords_are_cartesian=False,
            validate_proximity=True,
        )
        # if guessed initial site is sufficiently close to the relaxed site, then use it as
        # "defect_site_in_bulk", otherwise use the relaxed site:
        if defect_site.distance_and_image_from_frac_coords(closest_cand_int_fcoords)[0] < 1:
            interstitial_sites_in_bulk[int_idx] = guessed_initial_defect_structure[defect_site_index]

    return guessed_initial_defect_structure, interstitial_sites_in_bulk


def find_missing_idx(
    frac_coords1: list | np.ndarray,
    frac_coords2: list | np.ndarray,
    lattice: Lattice,
):
    """
    Find the missing/outlier index between two sets of fractional coordinates
    (differing in size by 1), by grouping the coordinates based on the minimum
    distances between coordinates or, if that doesn't give a unique match, the
    site combination that gives the minimum summed squared distances between
    paired sites.

    The index returned is the index of the missing/outlier coordinate in the
    larger set of coordinates.

    Args:
        frac_coords1 (list | np.ndarray):
            First set of fractional coordinates.
        frac_coords2 (list | np.ndarray):
            Second set of fractional coordinates.
        lattice (|Lattice|):
            The lattice object to use with the fractional coordinates.
    """
    # the unmatched entry (i.e. that with a ``dist`` of ``None``) has exactly one non-``None`` index,
    # which is that of the missing/outlier coordinate in the larger set of coordinates:
    return next(
        idx1 if idx2 is None else idx2
        for dist, idx1, idx2 in _get_site_mapping_from_coords_and_indices(
            frac_coords1, frac_coords2, lattice=lattice, rms=True
        )
        if dist is None
    )


def _create_unrelaxed_complex_structure(
    defect_supercell: Structure,
    bulk_supercell: Structure,
    point_defects: list[tuple[str, int | None, int | None]],
    defect_coords: list[bool] | None = None,
) -> Structure:
    """
    Create the unrelaxed defect structure, which corresponds to the bulk
    supercell with the unrelaxed defect site.

    The unrelaxed defect site corresponds to the vacancy/substitution site in
    the pristine (bulk) supercell for vacancies/substitutions, and the `final`
    relaxed interstitial site for interstitials (as the assignment of their
    initial site is ambiguous).

    Args:
        defect_supercell (Structure):
            The defect structure.
        bulk_supercell (Structure):
            The bulk structure.
        point_defects (list[tuple[str, int | None, int | None]]):
            List of tuples of (point defect type, bulk site index, defect site
            index), eg as returned by get_point_defect_types_and_site_indices.
        defect_coords (list[bool]):
            Whether to use the fractional coordinates of the defect site in the
            defect structure, or the bulk structure. Irrelevant for vacancies.
            Parent functions in ``doped`` use ``True`` for interstitials, and
            ``False`` for substitutions (i.e. use bulk site coords), as is
            default here (if defect_coords is None).

    Returns:
        Structure:
            The unrelaxed defect structure.
    """
    unrelaxed_defect_structure = bulk_supercell.copy()  # create unrelaxed defect structure

    # to try to match defect_site_idxs
    point_defects = sorted(point_defects, key=lambda x: (x[2] is None, x[2]))

    # remove bulk sites
    bulk_site_idxs = [pd[1] for pd in point_defects if pd[1] is not None]
    unrelaxed_defect_structure.remove_sites(bulk_site_idxs)

    # default behaviour of defect_coords
    defect_coords = defect_coords or [point_defect[0] == "interstitial" for point_defect in point_defects]

    point_defects_info = zip(point_defects, defect_coords, strict=True)
    for (_defect_type, bulk_site_idx, defect_site_idx), defect_coord in point_defects_info:
        if defect_site_idx is None:  # vacancy
            continue
        defect_site_in_defect = defect_supercell[defect_site_idx]
        if not defect_coord and bulk_site_idx is not None:
            defect_fc = bulk_supercell[bulk_site_idx].frac_coords
        else:
            defect_fc = defect_site_in_defect.frac_coords

        unrelaxed_defect_structure.insert(defect_site_idx, defect_site_in_defect.species, defect_fc)

    return unrelaxed_defect_structure


def get_half_max_face_distance(lattice: Structure | Lattice) -> float:
    """
    Get half the largest distance between parallel faces of the cell.

    This is the default defect region radius for eFNV potential sampling in
    ``pydefect`` (and ``doped``).

    Templated on the ``calc_max_sphere_radius`` function from ``pydefect``,
    but rewritten to avoid calling ``vise`` which causes hanging on Windows.
    (https://github.com/SMTG-Bham/doped/issues/147).

    Args:
        lattice (|Structure| | |Lattice|):
            The lattice of the structure (either a ``pymatgen`` |Structure|
            or |Lattice| object).

    Returns:
        float:
            Half the largest distance between parallel cell faces (in Å).
    """
    lattice_matrix = lattice.matrix if isinstance(lattice, Lattice) else lattice.lattice.matrix
    distances = np.zeros(3, dtype=float)  # copied over from pydefect v0.9.4; avoid vise issues
    for i in range(3):
        a_i_a_j = np.cross(lattice_matrix[i - 2], lattice_matrix[i - 1])
        a_k = lattice_matrix[i]
        distances[i] = abs(np.dot(a_i_a_j, a_k)) / np.linalg.norm(a_i_a_j)
    return max(distances) / 2.0


# TODO different version for complex defects? or should still be ok outside WS radius?
def check_atom_mapping_far_from_defect(
    defect_supercell: Structure,
    bulk_supercell: Structure,
    defect_coords: np.ndarray,
    coords_are_cartesian: bool = False,
    displacement_tol: float = 0.5,
    fraction_tol: float = 0.2,
    warning: bool | str = "verbose",
) -> bool:
    """
    Check the displacement of atoms far from the determined defect site, and
    warn the user if they are large (often indicates a mismatch between the
    bulk and defect supercell definitions).

    For sites of a given species further from the defect than half the largest
    distance between parallel cell faces, a 'large' displacement is flagged if
    either the *mean* displacement exceeds ``displacement_tol`` Ångströms
    (capturing a systematic/global mismatch), *or* the *fraction* of such sites
    individually displaced by more than ``displacement_tol`` exceeds
    ``fraction_tol`` (capturing a partial mismatch without being triggered by
    single outlier sites).

    Args:
        defect_supercell (|Structure|):
            The defect structure.
        bulk_supercell (|Structure|):
            The bulk structure.
        defect_coords (np.ndarray):
            The coordinates of the defect site.
        coords_are_cartesian (bool):
            Whether the defect coordinates are in Cartesian or fractional
            coordinates. Default is ``False`` (fractional).
        displacement_tol (float):
            The tolerance for the displacement of individual atoms far from the
            defect site, in Ångströms. Default is 0.5 Å.
        fraction_tol (float):
            The tolerance for the fraction of far-from-defect sites (of a given
            species) displaced by more than ``displacement_tol``, above which a
            mismatch is flagged. Default is 0.2 (i.e. 20%).
        warning (bool, str):
            Whether to throw a warning if a mismatch is detected. If
            ``warning = "verbose"`` (default), the individual atomic
            displacements are included in the warning message.

    Returns:
        bool:
            Returns ``False`` if a mismatch is detected, else ``True``.
    """
    far_radius = get_half_max_face_distance(bulk_supercell.lattice)
    defect_frac_coords = (
        defect_coords
        if not coords_are_cartesian
        else bulk_supercell.lattice.get_fractional_coords(defect_coords)
    )

    bulk_sites_outside_or_at_far_radius = [  # vectorised for fast computation
        bulk_supercell[i]
        for i in np.where(
            bulk_supercell.lattice.get_all_distances(
                bulk_supercell.frac_coords, defect_frac_coords
            ).ravel()
            > np.max((far_radius - 1, 1))
        )[0]
    ]
    defect_sites_outside_far_radius = [  # vectorised for fast computation
        defect_supercell[i]
        for i in np.where(
            defect_supercell.lattice.get_all_distances(
                defect_supercell.frac_coords, defect_frac_coords
            ).ravel()
            > far_radius
        )[0]
    ]

    disps_outside_far: dict[str, list[float]] = {site.specie.symbol: [] for site in bulk_supercell}
    for species in bulk_supercell.composition.elements:  # divide and vectorise calc for efficiency
        bulk_species_outside_near_far_fcoords = get_coords_and_idx_of_species(
            bulk_sites_outside_or_at_far_radius, species.name
        )[0]
        defect_species_outside_far_fcoords = get_coords_and_idx_of_species(
            defect_sites_outside_far_radius, species.name
        )[0]
        if not (len(bulk_species_outside_near_far_fcoords) and len(defect_species_outside_far_fcoords)):
            continue  # no sites of this species outside the WS radius, skip

        site_mapping_outside_far = _get_site_mapping_from_coords_and_indices(
            defect_species_outside_far_fcoords,
            bulk_species_outside_near_far_fcoords,
            lattice=bulk_supercell.lattice,
        )
        displacement_dists = [dist for dist, _i, _j in site_mapping_outside_far if dist is not None]
        disps_outside_far[species.name].extend(np.round(displacement_dists, 2))

    if large_disps_outside_far := {
        specie: list
        for specie, list in disps_outside_far.items()
        if list
        and (
            np.mean(list) > displacement_tol  # mean displacement of ``specie`` sites exceeds tolerance
            or np.mean(np.array(list) > displacement_tol) > fraction_tol  # significant fraction exceed
        )
    }:
        message = (
            f"Detected atoms far from the defect site (>{far_radius:.2f} Å) with major "
            f"displacements (>{displacement_tol} Å) in the defect supercell. This likely indicates a "
            f"mismatch between the bulk and defect supercell definitions (-> see troubleshooting docs) or "
            f"an unconverged supercell size, both of which could cause errors in parsing. The mean (or at "
            f"least {fraction_tol:.0%}) of displacements of the following species, at sites far from the "
            f"determined defect position, is >{displacement_tol} Å: {list(large_disps_outside_far.keys())}"
        )
        if warning == "verbose":
            message += f", with displacements (Å): {large_disps_outside_far}"
        if warning:
            warnings.warn(message)

        return False

    return True


_PBC = np.array([1, 1, 1], dtype=np.int64)  # for ``find_points_in_spheres``, takes ints not bools for PBC


def _min_separation(coords: np.ndarray, lattice: Lattice) -> float | None:
    """
    Get the minimum separation (under PBC) between the given fractional
    coordinates.

    Cached for efficiency. Returns ``None`` if no non-coincident neighbour is
    found within ~twice the mean site spacing -- geometrically impossible (by
    sphere packing) unless sites are stacked at identical positions (degenerate
    input).
    """
    # keyed on the raw coordinate bytes, which is both exact (no hash collisions) and much cheaper than
    # tuple conversion for arrays this size (~0.03 vs ~1.7 ms for 7k sites):
    return _cached_min_separation(np.asarray(coords, dtype=float).tobytes(), lattice)


@lru_cache(maxsize=int(1e2))  # maxsize on the order of 20 Mb for typical (large) supercells
def _cached_min_separation(coords_bytes: bytes, lattice: Lattice) -> float | None:
    coords = np.frombuffer(coords_bytes, dtype=float).reshape(-1, 3)
    cart = lattice.get_cartesian_coords(coords)  # C-contiguous float64 arrays, as required for:
    *_, self_dists = find_points_in_spheres(  # <- find_points_in_spheres
        all_coords=cart,
        center_coords=cart,
        r=2 * (lattice.volume / len(coords)) ** (1 / 3),  # ~2x mean site spacing; always sufficient
        pbc=_PBC,
        lattice=np.ascontiguousarray(lattice.matrix, dtype=float),  # (can be a non-contiguous view)
        tol=1e-8,
    )
    separations = self_dists[self_dists > 1e-8]  # excluding each site's distance to itself
    return float(separations.min()) if separations.size else None


def _nearest_neighbour_site_mapping(
    subset_coords: np.ndarray, superset_coords: np.ndarray, lattice: Lattice | None, r: float | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Get the site mapping from a neighbour list search, rather than the global
    distance matrix, or ``None`` if this is not provably the exact solution.

    Matching each ``subset`` site to its nearest ``superset`` site (i.e.
    allowing duplicates) minimises each term of the cost independently, and so
    lower-bounds the cost of `any` assignment. If those nearest matches happen
    to all be distinct (no duplicate matches), then this assignment is the
    linear assignment solution -- whether for linear or squared distance cost
    functions. This is almost always the case (for defect supercells), and
    avoids both the ``O(N*M)`` distance matrix and ``O(N^3)`` assignment,
    giving large speedups for big (>~1,000 atom) supercells.

    Only the search radius is a heuristic here (and never a correctness
    concern); by default, the minimum separation within ``superset`` is used,
    which is ample for any physically-reasonable displacement, and ``None`` is
    returned if some ``subset`` site has no ``superset`` site within it (so its
    nearest is unknown).

    Args:
        subset_coords (np.ndarray[float]):
            Fractional coordinates of the smaller set of sites.
        superset_coords (np.ndarray[float]):
            Fractional coordinates of the larger set of sites.
        lattice (Lattice | None):
            The lattice of the structures, for PBC distances. If ``None``
            (i.e. Cartesian coordinates, no PBC), the neighbour search is
            skipped (returning ``None``).
        r (float | None):
            Search radius in Å. Only affects the acceptance rate and not
            correctness. Default is the minimum separation between ``superset``
            sites.

    Returns:
        tuple | None:
            The matched distances and matching ``superset`` indices, for each
            ``subset`` site, or ``None`` if this could not be shown to be the
            exact solution.
    """
    if lattice is None or (r := r or _min_separation(superset_coords, lattice)) is None:
        return None

    # anything found within ``r`` is that site's true nearest neighbour (nothing closer can lie outside the
    # search radius), so the conditions reduce to each subset site having found a match, and no two subset
    # sites having matched the same superset site:
    centres, neighbours, _offsets, dists = find_points_in_spheres(
        all_coords=lattice.get_cartesian_coords(superset_coords),  # = np.dot; C-contiguous f64, required
        center_coords=lattice.get_cartesian_coords(subset_coords),
        r=r,
        pbc=_PBC,
        lattice=np.ascontiguousarray(lattice.matrix, dtype=float),  # (can be a non-contiguous view)
        tol=1e-8,
    )
    # sort by distance within each subset site, then take the first entry per site (= its nearest):
    order = np.lexsort((dists, centres))
    nearest = order[np.unique(centres[order], return_index=True)[1]]
    matched_dists, site_matches = dists[nearest], neighbours[nearest]

    if len(site_matches) == len(subset_coords) == len(np.unique(site_matches)):
        return matched_dists, site_matches
    return None  # some site with no match within ``r``, or two sites matched to the same superset site


def _get_site_mapping_from_coords_and_indices(
    s1_coords: ArrayLike,
    s2_coords: ArrayLike,
    s1_indices: np.ndarray | list[int] | None = None,
    s2_indices: np.ndarray | list[int] | None = None,
    lattice: Lattice | None = None,
    rms: bool = False,
) -> list[tuple[float | None, int | None, int | None]]:
    """
    Get the site mapping between two sets of coordinates and indices, based on
    the shortest distances between sites.

    Args:
        s1_coords (np.ndarray[float]):
            The coordinates of the first set of sites; fractional if
            ``lattice`` is given, otherwise Cartesian.
        s2_coords (np.ndarray[float]):
            The coordinates of the second set of sites; fractional if
            ``lattice`` is given, otherwise Cartesian.
        s1_indices (np.ndarray[int] | None):
            The indices of the first set of sites. If ``None``, assumed to be
            the range of the number of sites in ``s1_coords``.
        s2_indices (np.ndarray[int] | None):
            The indices of the second set of sites. If ``None``, assumed to be
            the range of the number of sites in ``s2_coords``.
        lattice (Lattice | None):
            The lattice of the structures, for which the input coordinates are
            fractional and distances are computed under PBC. If ``None``
            (default), the inputs are instead taken as Cartesian coordinates
            and distances are computed directly, with no consideration of PBC.
        rms (bool):
            The returned site mapping (using linear assignment) will be that
            which minimises either the summed `squared` distances (i.e. the RMS
            displacement; if ``rms`` is ``True``) or the summed distances (if
            ``False``, default) between all paired sites.

    Returns:
        list:
            A list of lists containing the distance, index from ``s1_indices``
            and index from ``s2_indices`` for each matched site.
    """
    s1_coords = np.asarray(s1_coords)
    s2_coords = np.asarray(s2_coords)
    if s1_indices is None:
        s1_indices = np.arange(len(s1_coords))
    if s2_indices is None:
        s2_indices = np.arange(len(s2_coords))

    for empty_coords, indices, tuple_idx in [  # handle case of empty input coords
        (s1_coords, s2_indices, 2),
        (s2_coords, s1_indices, 1),
    ]:
        if empty_coords.size == 0:
            if indices is None:
                return [(None, None, None)]
            return [
                (None, None if tuple_idx == 2 else int(i), None if tuple_idx == 1 else int(i))
                for i in indices
            ]

    s1_is_subset = len(s1_coords) < len(s2_coords)
    subset_coords, subset_indices = (s1_coords, s1_indices) if s1_is_subset else (s2_coords, s2_indices)
    superset_coords, superset_indices = (
        (s2_coords, s2_indices) if s1_is_subset else (s1_coords, s1_indices)
    )
    # try the (much faster) neighbour list search first; only valid under PBC and when it can prove itself
    # exact, otherwise fall back to the global distance matrix and linear assignment:
    nn_mapping = _nearest_neighbour_site_mapping(subset_coords, superset_coords, lattice)
    if nn_mapping is not None:
        matched_dists, site_matches = nn_mapping
    else:
        dists = (  # ``pbc_shortest_vectors`` only gives squared distances, so sqrt for matched dists
            all_distances(subset_coords, superset_coords)
            if lattice is None
            else np.sqrt(pbc_shortest_vectors(lattice, subset_coords, superset_coords, return_d2=True)[1])
        )
        # summed distances are degenerate for collinear sites (I -> V vs I -> k -> V, with k on the I-V
        # line; common in unrelaxed structures), so add a tiny concave term to favour fewer moved sites:
        cost = dists**2 if rms else (dists + 1e-6 * np.sqrt(dists))
        site_matches, _ = get_linear_assignment_solution(cost)
        matched_dists = dists[np.arange(len(site_matches)), site_matches]

    # convert to native Python types:
    matched_dists = matched_dists.tolist()
    site_matches = site_matches.tolist()
    subset_indices = np.asarray(subset_indices).tolist()
    superset_indices = np.asarray(superset_indices).tolist()

    site_mapping = [  # site_matches -> matching superset indices, of len(subset)
        (matched_dists[i], subset_indices[i], superset_indices[j]) for i, j in enumerate(site_matches)
    ]
    for missing_index in set(range(len(superset_coords))) - set(site_matches):
        site_mapping.append((None, None, superset_indices[missing_index]))  # unmatched sites

    if not s1_is_subset:  # swap tuple order, to match (dist, s1_index, s2_index)
        site_mapping = [(dist, index2, index1) for dist, index1, index2 in site_mapping]

    return site_mapping


def _get_closest_coords(
    coords1: ArrayLike, coords2: ArrayLike, lattice: Lattice | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Get the distance to, and index of, the closest entry in ``coords2`` for
    each entry in ``coords1``, using a ``KDTree`` (much faster than computing
    the full distance matrix, for larger structures).

    Args:
        coords1 (ArrayLike):
            Coordinates to get the closest ``coords2`` entries for.
        coords2 (ArrayLike):
            Coordinates to match ``coords1`` against.
        lattice (|Lattice| | None):
            If provided, ``coords1``/``coords2`` are taken as `fractional`
            coordinates in this lattice, and minimum-image (PBC) distances
            returned -- by including the neighbouring periodic images of
            ``coords2`` in the search, which is exact whenever the closest
            image is nearer than half the shortest lattice vector (any entries
            for which it is not are recomputed exactly). Default is ``None``;
            Cartesian coordinates without PBC.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            The distances to, and indices of, the closest ``coords2`` entries.
    """
    coords1, coords2 = np.asarray(coords1), np.asarray(coords2)
    if lattice is None:  # ``np.asarray``s: ``KDTree.query`` is typed as returning scalars or arrays
        distances, matches = KDTree(coords2).query(coords1)
        return np.asarray(distances), np.asarray(matches)

    # ``pymatgen``'s (Cython) minimum-image routine is faster below this size, and only above it does
    # avoiding its N x M temporary array matter (which is the main gain here; ~50x less peak memory). The
    # ``KDTree`` is built over 27 x ``len(coords2)`` image points, so only pays off above ~300 ``coords1``,
    # unless the distance matrix would itself be large. It is also used for non-fully-periodic lattices
    # (e.g. slabs), where the image search would be invalid:
    num_pairs = len(coords1) * len(coords2)
    if num_pairs < 1e5 or (len(coords1) < 300 and num_pairs < 1e7) or not all(lattice.pbc):
        distance_matrix = lattice.get_all_distances(coords1, coords2)
        return distance_matrix.min(axis=1), distance_matrix.argmin(axis=1)

    # the +/-1 image search is only reliable in a reduced basis -- in a skewed (non-reduced) cell it
    # could return a non-minimum-image match -- so work in the LLL-reduced lattice:
    reduced = lattice.get_lll_reduced_lattice()
    to_reduced = lattice.matrix @ np.linalg.inv(reduced.matrix)
    lattice_vectors = np.array(list(itertools.product((-1, 0, 1), repeat=3))) @ reduced.matrix
    image_coords = (np.mod(coords2 @ to_reduced, 1) @ reduced.matrix)[None] + lattice_vectors[:, None]
    distances, matches = KDTree(image_coords.reshape(-1, 3)).query(
        np.mod(coords1 @ to_reduced, 1) @ reduced.matrix
    )
    distances, matches = np.asarray(distances), np.asarray(matches) % len(coords2)

    # a match at least half the shortest (reduced) lattice vector away is not guaranteed to be the minimum
    # image, so recompute just those entries exactly:
    vector_lengths = np.linalg.norm(lattice_vectors, axis=1)
    unreliable = distances >= 0.5 * vector_lengths[vector_lengths > 0].min()
    if unreliable.any():
        distance_matrix = lattice.get_all_distances(coords1[unreliable], coords2)
        distances[unreliable] = distance_matrix.min(axis=1)
        matches[unreliable] = distance_matrix.argmin(axis=1)

    return distances, matches


def get_site_mappings(
    struct1: Structure,
    struct2: Structure,
    species: SpeciesLike | None = None,
    allow_duplicates: bool = False,
    threshold: float = 2.0,
    anonymous: bool = False,
    ignored_species: list[str] | None = None,
    frac_coords: bool = True,
    rms: bool = False,
) -> list[tuple[float | None, int | None, int | None]]:
    """
    Get the site mappings between two structures (from ``struct1`` to
    ``struct2``), based on the shortest distances between sites.

    The two structures may have different species orderings.

    NOTE: If ``frac_coords = True`` (default), this assumes that both
    structures have the same lattice definitions (i.e. that they match, and
    aren't rigidly translated/rotated with respect to each other), which is
    mostly the case unless we have a mismatching defect/bulk supercell (in
    which case the ``check_atom_mapping_far_from_defect`` warning should be
    thrown anyway during parsing).

    Args:
        struct1 (|Structure|):
            The first structure, for which the mappings to sites in ``struct2``
            will be returned in the order of its sites.
        struct2 (|Structure|):
            The second structure, for which to determine the mappings to sites
            in ``struct1``.
        species (str):
            If provided, only sites of this species will be considered when
            matching sites. Default is ``None`` (all species).
        allow_duplicates (bool):
            If ``True``, allow multiple sites in ``struct1`` to be matched to
            the same site in ``struct2``. Default is ``False``.
        threshold (float):
            If the distance between a pair of matched sites is larger than
            this, then a warning will be thrown. Default is 2.0 Å.
        anonymous (bool):
            If ``True``, the species of the sites will not be considered when
            matching sites. Default is ``False`` (only matching species can be
            matched together).
        ignored_species (list[str]):
            A list of species to ignore when matching sites. Default is no
            species ignored.
        frac_coords (bool):
            Whether to match sites based on their fractional coordinate
            distances (i.e. assuming PBC with matching lattice definitions,
            using the lattice of ``struct1``)(default). If ``False``, instead
            matches sites based on distances between their Cartesian
            coordinates, with no consideration of PBC.
        rms (bool):
            The returned site mapping (using linear assignment -- only
            applicable when ``allow_duplicates`` is ``False``) will be that
            which minimises either the summed `squared` distances (i.e. the RMS
            displacement; if ``rms`` is ``True``) or the summed distances (if
            ``False``, default) between all paired sites.

    Returns:
        list:
            A list of lists containing the distance, index in ``struct1`` and
            index in ``struct2`` for each matched site.
    """

    def get_coords(site: PeriodicSite):
        return list(site.frac_coords) if frac_coords else list(site.coords)

    # Generate a site matching table between the input and the template
    min_dist_with_index: list[tuple] = []
    s1_species_symbols: list[Any] = (
        [
            species.symbol
            for species in struct1.composition.elements
            if species.symbol not in (ignored_species or [])
        ]
        if not anonymous
        else [None]
    )
    s1_idx_dict, s2_idx_dict = (  # {symbol: indices} for each structure, in one pass over sites
        {None: list(range(len(struct)))} if anonymous else get_element_indices(struct, s1_species_symbols)
        for struct in (struct1, struct2)
    )

    for s1_species_symbol in s1_species_symbols:
        if species is not None and s1_species_symbol != species and not anonymous:
            continue
        s1_species_indices = s1_idx_dict[s1_species_symbol]
        s1_coords = [get_coords(struct1[i]) for i in s1_species_indices]
        s2_species_indices = s2_idx_dict[s1_species_symbol]
        s2_coords = [get_coords(struct2[i]) for i in s2_species_indices]

        if not s2_coords:  # no sites of this species in struct2
            min_dist_with_index.extend((None, index, None) for index in s1_species_indices)
            continue

        # mapping entries are (dist, species-local struct1 index, species-local struct2 index):
        lattice = struct1.lattice if frac_coords else None
        if allow_duplicates:  # each input independently picks its closest template
            dists, matches = _get_closest_coords(s1_coords, s2_coords, lattice)
            mapping: list[tuple[float | None, int | None, int | None]] = [
                (float(dist), i, int(match))
                for i, (dist, match) in enumerate(zip(dists, matches, strict=True))
            ]

        else:  # linear assignment, for order-independent optimal matching
            mapping = _get_site_mapping_from_coords_and_indices(
                s1_coords,
                s2_coords,
                lattice=lattice,
                rms=rms,
            )

        # struct2 sites with no matching struct1 site aren't reported by this function, so are dropped:
        matched_s1 = [(dist, i, j) for dist, i, j in mapping if i is not None]

        for dist, i, j in sorted(matched_s1, key=lambda entry: entry[1]):  # keep ``struct1`` ordering
            index = s1_species_indices[i]  # map species-local indices to global ``struct1/2`` indices
            s2_index = s2_species_indices[j] if j is not None else None
            if dist is not None and dist > threshold:
                warnings.warn(
                    f"Large site displacement {dist:.2f} Å detected when matching atomic sites: "
                    f"{struct1[index]} -> {struct2[s2_index]}."
                )
            min_dist_with_index.append((dist, index, s2_index))

    if not min_dist_with_index:
        raise RuntimeError(
            f"No matching sites for species {species} found between the two structures!\n"
            f"Struct1 composition: {struct1.composition}, Struct2 composition: {struct2.composition}"
        )

    return min_dist_with_index


def reorder_s2_like_s1(s1_structure: Structure, s2_structure: Structure, threshold=5.0) -> Structure:
    """
    Reorder the atoms of a (relaxed) structure, ``s2_structure``, to match the
    ordering of the atoms in ``s1_structure``.

    s1/s2 structures may have a different species orderings.

    NOTE: This assumes that both structures have the same lattice definitions
    (i.e. that they match, and aren't rigidly translated/rotated with respect
    to each other), which is mostly the case unless we have a mismatching
    defect/bulk supercell (in which case the
    ``check_atom_mapping_far_from_defect`` warning should be thrown anyway
    during parsing).

    Args:
        s1_structure (|Structure|):
            The template structure.
        s2_structure (|Structure|):
            The structure to reorder, to match ``s1_structure``.
        threshold (float):
            If the distance between a pair of matched sites is larger than
            this value in Å, then a warning will be thrown. Default is 5.0 Å.

    Returns:
        Structure:
            ``s2_structure`` reordered to match ``s1_structure``.
    """
    # This function was previously used to ensure correct site matching when pulling site potentials for
    # the eFNV Kumagai correction, though no longer used for this purpose. If threshold is set to a low
    # value, it will raise a warning if there is a large site displacement detected.
    if len(s2_structure) != len(s1_structure):
        raise ValueError("Structure reordering not possible, structures have different number of sites.")

    # Obtain site mapping between the initial_relax_structure and the unrelaxed structure
    mapping = get_site_mappings(s1_structure, s2_structure, threshold=threshold)
    mapping = sorted(mapping, key=lambda x: cast("int", x[1]))  # sort by s1 index (to match s1 ordering)

    # Reorder s2_structure so that it matches the ordering of s1_structure
    reordered_sites = [s2_structure[mapping_tuple[-1]] for mapping_tuple in mapping]

    # Avoid warning about selective_dynamics properties (can happen if user explicitly set "T T T" (or
    # otherwise) for the bulk):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Not all sites have property")
        return Structure.from_sites(reordered_sites)


def _element_from_potcar_symbol(potcar_symbol: dict) -> str:
    """
    Get the element symbol from a ``POTCAR`` symbol dictionary (i.e. an entry
    in ``Vasprun.potcar_spec``), which contains a ``"titel"`` key, e.g.
    ``potcar_symbol["titel"] = "PAW_PBE Cd_sv 06Sep2000"`` -> ``"Cd"``.
    """
    return potcar_symbol["titel"].split()[1].split("_")[0]


def compare_potcar_symbols(
    potcar_symbols_1: list[dict],
    potcar_symbols_2: list[dict],
    only_matching_elements: bool = False,
    symbols_1_is_superset: bool = True,
    name_1: str = "defect",
    name_2: str = "bulk",
    warn: bool = True,
) -> list[list[dict]]:
    """
    Check all ``POTCAR`` symbols in ``potcar_symbols_2`` are also present in
    ``potcar_symbols_1``.

    Used in ``doped`` to compare ``POTCAR`` symbols in defect/bulk supercell
    calculations, and in phase diagram / competing phases (chemical potential)
    calculations, to test parameter consistency (and thus compatibility of DFT
    energies).

    By default this check is one-way, as ``potcar_symbols_1`` is taken to be a
    superset of ``potcar_symbols_2`` (e.g. a defect supercell can contain
    extrinsic species which are absent from the bulk, but not vice versa); set
    ``symbols_1_is_superset = False`` to also flag symbols which are present in
    ``potcar_symbols_1`` but not ``potcar_symbols_2`` (i.e. symmetric check).

    Args:
        potcar_symbols_1 (list[dict]):
            The first list of ``POTCAR`` symbol dictionaries (i.e.
            ``Vasprun.potcar_spec``), each with a ``"titel"`` key.
        potcar_symbols_2 (list[dict]):
            The second list of ``POTCAR`` symbol dictionaries, to compare
            against ``potcar_symbols_1``.
        only_matching_elements (bool):
            Whether to only compare ``POTCAR`` symbols for `elements` which are
            present in `both` sets (useful when comparing calculations of
            different compositions, such as competing phases). Default is
            ``False``.
        symbols_1_is_superset (bool):
            Whether ``potcar_symbols_1`` is expected to be a superset of
            ``potcar_symbols_2``, in which case elements present only in
            ``potcar_symbols_1`` are `not` flagged. If ``False``, the check is
            also performed in the reverse direction (i.e. symmetric check).
            This has no effect when ``only_matching_elements = True``. Default
            is ``True``.
        name_1 (str):
            Name of the first calculation, used in the warning message. Default
            is ``"defect"``.
        name_2 (str):
            Name of the second calculation, used in the warning message.
            Default is ``"bulk"``.
        warn (bool):
            Whether to warn if mismatching ``POTCAR`` symbols are found.
            Default is ``True``.

    Returns:
        list[list[dict]]:
            A list of both ``POTCAR`` symbols if these mismatch, just the
            mismatching symbols if ``only_matching_elements = True``, or an
            empty list if they match.
    """

    def _get_symbols_missing_from_1(potcar_symbols_1, potcar_symbols_2, name_1, name_2):
        """
        Get the ``POTCAR`` symbols which are present in ``potcar_symbols_2``
        but missing from ``potcar_symbols_1``, in the same output format as the
        parent function.
        """
        titels_1 = [symbol["titel"] for symbol in potcar_symbols_1]
        symbols_1_by_element = {  # reversed, so the first symbol for each element takes precedence:
            _element_from_potcar_symbol(symbol): symbol for symbol in reversed(potcar_symbols_1)
        }
        if only_matching_elements:
            symbols_to_check = [
                symbol
                for symbol in potcar_symbols_2
                if _element_from_potcar_symbol(symbol) in symbols_1_by_element
            ]
        else:
            symbols_to_check = potcar_symbols_2

        mismatching_symbols = [symbol for symbol in symbols_to_check if symbol["titel"] not in titels_1]
        if not mismatching_symbols:
            return []
        if not only_matching_elements:  # both full lists returned, so only warn about the first mismatch:
            mismatching_symbols = mismatching_symbols[:1]

        if warn:
            for symbol in mismatching_symbols:
                warnings.warn(
                    f"The POTCAR symbols for your {name_1} and {name_2} calculations do not match, "
                    f"which is likely to cause severe errors in the parsed results. Found the following "
                    f"symbol in the {name_2} calculation:\n{symbol['titel']}\n"
                    f"but not in the {name_1} calculation:\n{titels_1}\n"
                    f"The same POTCAR settings should be used for all calculations for accurate results!"
                )

        if not only_matching_elements:
            return [potcar_symbols_1, potcar_symbols_2]
        return [
            [symbols_1_by_element[_element_from_potcar_symbol(symbol)] for symbol in mismatching_symbols],
            mismatching_symbols,
        ]

    if mismatches := _get_symbols_missing_from_1(potcar_symbols_1, potcar_symbols_2, name_1, name_2):
        return mismatches
    if symbols_1_is_superset:
        return []

    # also check the other direction, swapping the returned lists back to (1, 2) order:
    reverse = _get_symbols_missing_from_1(potcar_symbols_2, potcar_symbols_1, name_2, name_1)
    return [reverse[1], reverse[0]] if reverse else []


def compare_kpoints(
    actual_kpoints_1: ArrayLike,
    actual_kpoints_2: ArrayLike,
    kpoints_1: Kpoints | None = None,
    kpoints_2: Kpoints | None = None,
    name_1: str = "defect",
    name_2: str = "bulk",
    warn: bool = True,
) -> list[list[list[float]]]:
    """
    Check the ``KPOINTS`` in ``actual_kpoints_1`` are the same as
    ``actual_kpoints_2``, using the ``Vasprun.actual_kpoints`` lists (i.e. the
    VASP ``IBZKPT`` k-points essentially), independent of the ordering.

    Used in ``doped`` to compare k-points in defect/bulk supercell
    calculations, to test parameter consistency (and thus compatibility of DFT
    energies).

    As different symmetry settings (e.g. ``ISYM``) can give different
    irreducible k-point sets (``actual_kpoints``) for the same input mesh, the
    input ``KPOINTS`` objects (``kpoints_1``/``kpoints_2``) are also compared
    if provided, and taken to match if their meshes (``kpts``) and shifts
    (``kpts_shift``) are equal, even if ``actual_kpoints`` differ.

    Args:
        actual_kpoints_1 (ArrayLike):
            The first list of (irreducible) k-points (i.e.
            ``Vasprun.actual_kpoints``).
        actual_kpoints_2 (ArrayLike):
            The second list of (irreducible) k-points, to compare against
            ``actual_kpoints_1``.
        kpoints_1 (Kpoints):
            The input ``KPOINTS`` settings for the first calculation (i.e.
            ``Vasprun.kpoints``), used for the fallback check described above.
            Default is ``None``.
        kpoints_2 (Kpoints):
            The input ``KPOINTS`` settings for the second calculation. Default
            is ``None``.
        name_1 (str):
            Name of the first calculation, used in the warning message. Default
            is ``"defect"``.
        name_2 (str):
            Name of the second calculation, used in the warning message.
            Default is ``"bulk"``.
        warn (bool):
            Whether to warn if mismatching k-points are found. Default is
            ``True``.

    Returns:
        list[list[list[float]]]:
            A list of both (sorted) k-point lists if these mismatch, or an
            empty list if they match.
    """
    # sort kpoints, in case same KPOINTS just different ordering:
    kpoints_list_2 = sorted(np.array(actual_kpoints_2), key=tuple)
    kpoints_list_1 = sorted(np.array(actual_kpoints_1), key=tuple)

    actual_kpoints_eq = len(kpoints_list_2) == len(kpoints_list_1) and np.allclose(
        kpoints_list_2, kpoints_list_1
    )
    # if different symmetry settings used (e.g. for bulk), actual_kpoints can differ but are the same
    # input kpoints, which we assume is fine:
    kpoints_eq = (
        (kpoints_2.kpts == kpoints_1.kpts and np.allclose(kpoints_2.kpts_shift, kpoints_1.kpts_shift))
        if kpoints_2 and kpoints_1
        else False
    )

    if not (actual_kpoints_eq or kpoints_eq):
        if warn:
            formatted_kpts_1 = [[float(kpt) for kpt in kpoints] for kpoints in kpoints_list_1]
            formatted_kpts_2 = [[float(kpt) for kpt in kpoints] for kpoints in kpoints_list_2]
            warnings.warn(  # list form is more readable
                f"The KPOINTS for your {name_1} and {name_2} calculations do not match, which is likely "
                f"to cause errors in the parsed results. Found the following KPOINTS in the {name_1} "
                f"calculation:\n{formatted_kpts_1}\nand in the {name_2} calculation:\n{formatted_kpts_2}\n"
                f"In general, the same KPOINTS settings should be used for all final calculations for "
                f"accurate results!"
            )
        return [
            [list(kpoints) for kpoints in kpoints_list_1],
            [list(kpoints) for kpoints in kpoints_list_2],
        ]

    return []


@cache
def _prefix_matchable_incar_values(tag: str) -> tuple[str, ...]:
    """
    Get the allowed ``VASP`` values for an ``INCAR`` tag (lowercased), if these
    can be safely matched on their leading characters, otherwise an empty
    tuple.

    ``VASP`` matches some string ``INCAR`` values on their leading characters
    only, so e.g. ``PREC = A`` is equivalent to ``PREC = Accurate``. This is
    only unambiguous if, for any two allowed values sharing a first character,
    one is a prefix of the other -- true for e.g. ``PREC`` and ``LREAL``
    (``A``/``Auto``), but not for ``GGA`` (``PE``/``PZ``) or ``ALGO``
    (``Normal``/``None``), for which exact comparison is used instead.
    """
    allowed = [
        val.lower()
        for val in (Incar.INCAR_PARAMS.get(tag) or {}).get("values") or []
        if isinstance(val, str) and val
    ]
    unambiguous = all(
        val_2.startswith(val_1)
        for val_1, val_2 in itertools.permutations(allowed, 2)
        if val_1[0] == val_2[0] and len(val_1) <= len(val_2)
    )
    return tuple(allowed) if unambiguous else ()


def _resolve_incar_str_value(tag: str, val: str | float) -> str:
    """
    Normalise an ``INCAR`` value to a lowercase string, dropping any trailing
    ``INCAR`` comment and expanding ``VASP`` leading-character abbreviations
    (e.g. ``PREC = A`` -> ``"accurate"``) where the allowed values for ``tag``
    make this unambiguous.

    ``VASP`` writes trailing ``INCAR`` comments into the ``vasprun.xml`` value;
    e.g. ``"Accurate  ! precision level"``.
    """
    val_str = next(iter(str(val).split()), "").lower()  # first token; drops any ``INCAR`` comment
    allowed_values = _prefix_matchable_incar_values(tag) if val_str else ()  # "" prefixes everything
    matches = [allowed for allowed in allowed_values if allowed.startswith(val_str)]
    return max(matches, key=len) if matches else val_str


default_energy_affecting_incar_tags: dict[str, str | int | float] = {
    "AEXX": 0.25,
    "ENCUT": 0,
    "LREAL": False,
    "HFSCREEN": 0,
    "GGA": "PE",
    "METAGGA": "None",
    "LHFCALC": False,
    "ADDGRID": False,
    "ISIF": 2,
    "LASPH": False,
    "PREC": "Normal",
    "PRECFOCK": "Normal",
    "LDAU": False,
    "NKRED": 1,
    "LSORBIT": False,
}
"""
``INCAR`` tags which can affect calculated energies in ``VASP``, and so should
match between calculations whose energies are being compared, along with their
typical default values in ``VASP`` (used when a tag is absent from an
``INCAR``).

Used as the default ``energy_affecting_incar_tags`` in
:func:`compare_incar_tags`.
"""


def compare_incar_tags(
    incar_dict_1: dict[str, str | int | float],
    incar_dict_2: dict[str, str | int | float],
    energy_affecting_incar_tags: dict[str, str | int | float] | None = None,
    ignore_tags: set[str] | None = None,
    rtol: float = 1e-3,
    name_1: str = "defect",
    name_2: str = "bulk",
    warn: bool = True,
) -> list[tuple[str, str | int | float, str | int | float]]:
    """
    Check that ``INCAR`` tags which can affect energies in ``incar_dict_1`` are
    the same as ``incar_dict_2``.

    Used in ``doped`` to compare ``INCAR`` tags in defect/bulk supercell
    calculations, and in phase diagram / competing phases (chemical potential)
    calculations, to test parameter consistency (and thus compatibility of DFT
    energies).

    Only the tags in ``energy_affecting_incar_tags`` are compared, in `both`
    directions, with any missing tags assumed to adopt the VASP default value
    (as given by ``energy_affecting_incar_tags``, which default to
    :data:`default_energy_affecting_incar_tags`). String values are compared
    case-insensitively, ignoring any trailing comments and expanding ``VASP``'s
    leading-character abbreviations (e.g. ``PREC = A`` and ``PREC = Accurate``)
    for tags whose allowed values make this unambiguous; numeric values are
    compared within a relative tolerance of ``rtol`` (default = 1e-3).

    Args:
        incar_dict_1 (dict):
            The first dictionary of ``INCAR`` tags and values (i.e.
            ``Vasprun.incar``).
        incar_dict_2 (dict):
            The second dictionary of ``INCAR`` tags and values, to compare
            against ``incar_dict_1``.
        energy_affecting_incar_tags (dict):
            Dictionary of the ``INCAR`` tags to compare, and their assumed
            default values in ``VASP``. If ``None`` (default),
            :data:`default_energy_affecting_incar_tags` is used.
        ignore_tags (set):
            Set of ``INCAR`` tags to exclude from the comparison
            (e.g. ``{"NKRED"}``). Default is ``None``.
        rtol (float):
            Relative tolerance for comparing numeric ``INCAR`` values. Default
            is 1e-3.
        name_1 (str):
            Name of the first calculation, used in the warning message if
            mismatches are detected and ``warn`` is ``True``. Default is
            ``"defect"``.
        name_2 (str):
            Name of the second calculation, used in the warning message if
            mismatches are detected and ``warn`` is ``True``. Default is
            ``"bulk"``.
        warn (bool):
            Whether to warn if mismatching ``INCAR`` tags are found. Default is
            ``True``.

    Returns:
        list[tuple[str, str | int | float, str | int | float]]:
            A list of the mismatching tags, as ``(tag, value_1, value_2)``
            tuples, where ``value_N`` is the value in ``incar_dict_N`` or its
            assumed ``VASP`` default if the tag is absent from it. Empty if no
            mismatching tags are found.
    """
    if energy_affecting_incar_tags is None:
        energy_affecting_incar_tags = default_energy_affecting_incar_tags
    if ignore_tags is not None:
        energy_affecting_incar_tags = {
            key: val for key, val in energy_affecting_incar_tags.items() if key not in ignore_tags
        }

    def _compare_incar_vals(tag, val1, val2):
        if isinstance(val1, str) or isinstance(val2, str):  # stringify both, order-independent
            return _resolve_incar_str_value(tag, val1) == _resolve_incar_str_value(tag, val2)
        if isinstance(val1, int | float) and isinstance(val2, int | float):
            return np.isclose(val1, val2, rtol=rtol)

        return val1 == val2

    mismatch_list = []
    for tag, default in energy_affecting_incar_tags.items():  # default assumed if tag absent from INCAR
        val_1, val_2 = incar_dict_1.get(tag, default), incar_dict_2.get(tag, default)
        if not _compare_incar_vals(tag, val_1, val_2):
            mismatch_list.append((tag, val_1, val_2))

    if mismatch_list and warn:
        warnings.warn(
            f"There are mismatching INCAR tags for your {name_1} and {name_2} calculations which are "
            f"likely to cause errors in the parsed results (energies). Found the following differences:\n"
            f"(in the format: (INCAR tag, value in {name_1} calculation, value in {name_2} calculation)):"
            f"\n{mismatch_list}\n"
            f"In general, the same INCAR settings should be used in all final calculations for these tags "
            f"which can affect energies!"
        )

    return mismatch_list


def _format_mismatching_incar_warning(mismatching_INCAR_warnings: list[tuple[str, tuple]]) -> str:
    """
    Convenience function to generate a formatted warning string listing
    mismatching INCAR tags and their values in a clean output.

    Used in ``doped.analysis`` and ``doped.chemical_potentials`` when checking
    calculation compatibilities.

    Args:
        mismatching_INCAR_warnings (list[tuple[str, tuple]]):
            A list of tuples containing the INCAR tag and the tuple of
            mismatching values for that tag.

    Returns:
        str:
            A formatted string listing the mismatching INCAR tags and their
            values.
    """
    # group by the mismatching tags, so we can print them together:
    mismatching_tags_name_list_dict = {
        tuple(mismatching_tags): sorted(
            [
                name
                for name, other_mismatching_tags in mismatching_INCAR_warnings
                if other_mismatching_tags == mismatching_tags
            ]
        )  # sort for consistency
        for mismatching_tags in [mismatching for name, mismatching in mismatching_INCAR_warnings]
    }
    return "\n".join(
        [
            f"{entry_list}:\n{list(mismatching)}"
            for mismatching, entry_list in mismatching_tags_name_list_dict.items()
        ]
    )


def get_magnetization_from_vasprun(vasprun: Vasprun) -> int | float | np.ndarray:
    """
    Determine the total magnetization from a |Vasprun| object.

    For spin-polarised calculations, this is the difference between the number
    of spin-up vs spin-down electrons. For non-spin-polarised calculations,
    there is no magnetization. For non-collinear (NCL) magnetization (e.g.
    spin-orbit coupling (SOC) calculations), the magnetization becomes a vector
    (spinor), in which case we take the vector norm as the total magnetization.

    VASP does not write the total magnetization to ``vasprun.xml`` file (but
    does to the ``OUTCAR`` file), and so here we have to reverse-engineer it
    from the eigenvalues (for normal spin-polarised calculations) or the
    projected magnetization & eigenvalues (for NCL calculations). For NCL
    calculations, we sum the projected orbital magnetizations for all occupied
    states, weighted by the `k`-point weights and normalised by the total
    orbital projections for each band and `k`-point. This gives the best
    estimate of the total magnetization from the projected magnetization array,
    but due to incomplete orbital projections and orbital-dependent non-uniform
    scaling factors (i.e. completeness of orbital projects for `s` vs `p` vs
    `d` orbitals etc.), there can be inaccuracies up to ~30% in the estimated
    total magnetization for tricky cases.

    Args:
        vasprun (|Vasprun|):
            The |Vasprun| object from which to extract the total
            magnetization.

    Returns:
        int or float or np.ndarray:
            The total magnetization of the system.
    """
    # in theory should be able to use vasprun.idos (integrated dos), but this doesn't show
    # spin-polarisation / account for NELECT changes from neutral apparently
    eigenvalues_and_occs = vasprun.eigenvalues
    kweights = np.array(vasprun.actual_kpoints_weights)

    # first check if it's a spin-polarised calculation:
    if len(eigenvalues_and_occs) == 1 or not vasprun.is_spin:
        # non-spin-polarised or NCL calculation:
        if not vasprun.parameters.get("LNONCOLLINEAR", False):
            return 0  # non-spin polarised calculation
        if getattr(vasprun, "projected_magnetization", None) is None:
            raise RuntimeError(
                "Cannot determine magnetization from non-collinear Vasprun calculation, as this requires "
                "the `Vasprun.projected_magnetization` attribute, which is parsed with "
                "`Vasprun(parse_projected_eigen=True)` (default in `doped`)."
            )

        # else NCL calculation:
        # need to scale by the summed orbital projections for each band (which should be 1):
        # vasprun.projected_eigenvalues[Spin.up].shape -> (nkpoints, nbands, natoms, norbitals)
        summed_orbital_projections = vasprun.projected_eigenvalues[Spin.up].sum(axis=(-2, -1))
        summed_orbital_projections = np.where(
            summed_orbital_projections == 0, 1, summed_orbital_projections
        )  # avoid division by zero, by setting any zero values to 1
        normalisation_factors = 1 / summed_orbital_projections

        # vasprun.projected_magnetization.shape -> (nkpoints, nbands, natoms, norbitals, 3 -- x/y/z)
        # sum the projected magnetization over atoms and orbitals, then multiply by per-band/kpoint
        # normalisation factors:
        normalised_proj_mag_per_kpoint_band_direction = (
            vasprun.projected_magnetization.sum(axis=(-3, -2)) * normalisation_factors[..., None]
        )  # [..., None] adds new axis, which allows broadcasting (i.e.
        # (nkpoints, nbands, 3) * (nkpoints, nbands, 1) -- adding the "(...,1 )" dimension)

        # then multiply by occupancies, sum over bands, multiply by k-point weights, sum over k-points:
        return (
            (
                normalised_proj_mag_per_kpoint_band_direction
                * eigenvalues_and_occs[Spin.up][:, :, 1][..., None]
            ).sum(axis=1)
            * kweights[..., None]
        ).sum(axis=0)

    # product of the sum of occupations over all bands, times the k-point weights:
    n_spin_up = np.sum(eigenvalues_and_occs[Spin.up][:, :, 1].sum(axis=1) * kweights)
    n_spin_down = np.sum(eigenvalues_and_occs[Spin.down][:, :, 1].sum(axis=1) * kweights)

    return n_spin_up - n_spin_down


def get_nelect_from_vasprun(vasprun: Vasprun) -> int | float:
    """
    Determine the number of electrons (``NELECT``) from a |Vasprun| object.

    Args:
        vasprun (|Vasprun|):
            The |Vasprun| object from which to extract ``NELECT``.

    Returns:
        int or float: The number of electrons in the system.
    """
    # can also obtain this (NELECT), charge and magnetization from Outcar objects, worth keeping in mind
    # but not needed atm
    # in theory should be able to use vasprun.idos (integrated dos), but this doesn't show
    # spin-polarisation / account for NELECT changes from neutral apparently

    eigenvalues_and_occs = vasprun.eigenvalues
    kweights = vasprun.actual_kpoints_weights

    # product of the sum of occupations over all bands, times the k-point weights:
    nelect = np.sum(eigenvalues_and_occs[Spin.up][:, :, 1].sum(axis=1) * kweights)
    if len(eigenvalues_and_occs) > 1:
        nelect += np.sum(eigenvalues_and_occs[Spin.down][:, :, 1].sum(axis=1) * kweights)
    elif not vasprun.parameters.get("LNONCOLLINEAR", False):
        nelect *= 2  # non-spin-polarised or SOC calc

    return round(nelect, 2)


def get_neutral_nelect_from_vasprun(vasprun: Vasprun, skip_potcar_init: bool = False) -> int:
    """
    Determine the number of electrons (``NELECT``) from a |Vasprun| object,
    corresponding to a neutral charge state for the structure.

    Args:
        vasprun (|Vasprun|):
            The |Vasprun| object from which to extract ``NELECT``.
        skip_potcar_init (bool):
            Whether to skip the initialisation of the ``POTCAR`` statistics
            (i.e. the auto-charge determination) and instead try to reverse
            engineer ``NELECT`` using the ``DefectDictSet``.

    Returns:
        int:
            The number of electrons in the system for a neutral charge state.
    """
    nelect = None
    if not skip_potcar_init:
        with contextlib.suppress(Exception):  # try determine charge without POTCARs first:
            grouped_symbols = [list(group) for key, group in itertools.groupby(vasprun.atomic_symbols)]
            potcar_summary_stats = _get_potcar_summary_stats()

            for trial_functional in ["PBE_64", "PBE_54", "PBE_52", "PBE", potcar_summary_stats.keys()]:
                if all(
                    potcar_summary_stats[trial_functional].get(
                        vasprun.potcar_spec[i]["titel"].replace(" ", ""), False
                    )
                    for i in range(len(grouped_symbols))
                ):
                    break

            nelect = sum(  # this is always the NELECT for the bulk
                np.array([len(i) for i in grouped_symbols])
                * np.array(
                    [
                        potcar_summary_stats[trial_functional][
                            vasprun.potcar_spec[i]["titel"].replace(" ", "")
                        ][0]["ZVAL"]
                        for i in range(len(grouped_symbols))
                    ]
                )
            )

    if nelect is not None:
        return int(nelect)

    # else try reverse engineer NELECT using DefectDictSet
    from doped.vasp import DefectDictSet

    potcar_symbols = [titel.split()[1] for titel in vasprun.potcar_symbols]
    potcar_settings = {symbol.split("_")[0]: symbol for symbol in potcar_symbols}
    with warnings.catch_warnings():  # ignore POTCAR warnings if not available
        warnings.simplefilter("ignore", UserWarning)
        return int(
            DefectDictSet(
                vasprun.structures[-1],
                charge_state=0,
                user_potcar_settings=potcar_settings,
            ).nelect
        )


def _get_bulk_supercell(defect_entry: "DefectEntry"):
    if hasattr(defect_entry, "bulk_supercell") and defect_entry.bulk_supercell:
        return defect_entry.bulk_supercell

    if (
        hasattr(defect_entry, "bulk_entry")
        and defect_entry.bulk_entry
        and hasattr(defect_entry.bulk_entry, "structure")
        and defect_entry.bulk_entry.structure
    ):
        return defect_entry.bulk_entry.structure

    return None


def _get_defect_supercell(defect_entry: "DefectEntry"):
    if hasattr(defect_entry, "defect_supercell") and defect_entry.defect_supercell:
        return defect_entry.defect_supercell

    if (
        hasattr(defect_entry, "sc_entry")
        and defect_entry.sc_entry
        and hasattr(defect_entry.sc_entry, "structure")
        and defect_entry.sc_entry.structure
    ):
        return defect_entry.sc_entry.structure

    return None


def _get_unrelaxed_defect_structure(defect_entry: "DefectEntry", **kwargs) -> Structure | None:
    if (
        hasattr(defect_entry, "calculation_metadata")
        and defect_entry.calculation_metadata
        and "unrelaxed_defect_structure" in defect_entry.calculation_metadata
    ):
        return defect_entry.calculation_metadata["unrelaxed_defect_structure"]

    bulk_supercell = _get_bulk_supercell(defect_entry)

    if bulk_supercell is not None:  # reparse info:
        _update_defect_entry_structure_metadata(defect_entry, **kwargs)

    return defect_entry.calculation_metadata.get("unrelaxed_defect_structure")


def _get_defect_supercell_frac_coords(
    defect_entry: "DefectEntry", relaxed=True
) -> np.ndarray | tuple[float, float, float] | None:
    sc_defect_frac_coords: np.ndarray | tuple[float, float, float] | None = (
        defect_entry.sc_defect_frac_coords
    )
    site = None

    if not relaxed:
        site = _get_defect_supercell_site(defect_entry, relaxed=False)
    if sc_defect_frac_coords is None and site is None:
        site = _get_defect_supercell_site(defect_entry)
    if site is not None:
        sc_defect_frac_coords = site.frac_coords

    return sc_defect_frac_coords


# TODO merge with complex function
def _get_defect_supercell_site(defect_entry: "DefectEntry", relaxed=True, **kwargs) -> PeriodicSite | None:
    def _return_defect_supercell_site(defect_entry: "DefectEntry", relaxed=True):
        if relaxed or defect_entry.defect.defect_type == DefectType.Interstitial:
            # always relaxed site for interstitials (note that "bulk_site" may be guessed initial site if
            # it is close enough to the relaxed site):
            if site := getattr(defect_entry, "defect_supercell_site", None):
                return site

            if defect_entry.sc_defect_frac_coords is not None:
                return PeriodicSite(
                    defect_entry.defect.site.species,
                    defect_entry.sc_defect_frac_coords,
                    _get_defect_supercell(defect_entry).lattice,
                )

        # otherwise we use ``bulk_site``, for relaxed = False (vacancies & substitutions)
        if (
            hasattr(defect_entry, "calculation_metadata")
            and defect_entry.calculation_metadata
            and defect_entry.calculation_metadata.get("bulk_site")
        ):
            return defect_entry.calculation_metadata.get("bulk_site")

        return None

    if defect_supercell_site := _return_defect_supercell_site(defect_entry, relaxed=relaxed):
        return defect_supercell_site

    # otherwise need to reparse info:
    _update_defect_entry_structure_metadata(defect_entry, **kwargs)

    return _return_defect_supercell_site(defect_entry, relaxed=relaxed)


def _get_defect_supercell_sites(
    defect_entry: "DefectEntry", relaxed=True, unwrapped: bool = False, **kwargs
) -> list[PeriodicSite] | None:
    """
    Get the constituent point defect sites of a defect `complex`, in the defect
    supercell frame (the complex analogue of ``_get_defect_supercell_site``),
    in the order of the constituents in ``defect_entry.defect.defects``.

    The bulk site is always used for vacancies, and the relaxed site for
    interstitials. For substitutions, the relaxed site is used if ``relaxed``
    (default), otherwise the bulk site.

    Args:
        defect_entry (|DefectEntry|):
            The defect entry to get the constituent sites for.
        relaxed (bool):
            Whether to use the relaxed (``True``; default) or bulk (``False``)
            sites of substitutions (see above).
        unwrapped (bool):
            If ``True``, the sites are unwrapped to a single contiguous complex
            (with ``_get_unwrapped_complex_frac_coords``), rather than each
            being wrapped into the unit cell (``False``; default). Note that
            this unwrapping is determined here, from the returned sites, so for
            constituents with multiple equidistant periodic images (e.g. half a
            lattice vector apart) it can differ from that of the stored complex
            centroid (``defect_entry.sc_defect_frac_coords``).
        **kwargs:
            Keyword arguments for ``_update_defect_entry_structure_metadata``
            (e.g. ``site_tol``), which is used to (re)parse the constituent
            site information -- updating ``defect_entry`` in place -- if it is
            not already stored.

    Returns:
        list[|PeriodicSite|] | None:
            The constituent point defect sites, or ``None`` if ``defect_entry``
            is not a defect complex, or if its constituent site information
            could not be determined.
    """
    from doped.core import DefectComplex

    if not isinstance(defect_entry.defect, DefectComplex):
        return None

    def _return_defect_supercell_sites(defect_entry: "DefectEntry", relaxed=True):
        if relaxed and (sites := getattr(defect_entry, "defect_supercell_sites", None)):
            return sites

        metadata = getattr(defect_entry, "calculation_metadata", None) or {}
        if metadata.get("bulk_sites") and metadata.get("defect_site_indices"):
            defect_supercell = _get_defect_supercell(defect_entry)
            return [  # defect_site_indices is ``None`` for vacancies
                defect_supercell[index]
                if index is not None and (relaxed or constituent.defect_type == DefectType.Interstitial)
                else bulk_site  # always the relaxed site for interstitials
                for constituent, bulk_site, index in zip(
                    defect_entry.defect.defects,
                    metadata["bulk_sites"],
                    metadata["defect_site_indices"],
                    strict=True,
                )
            ]
        return None

    if not (sites := _return_defect_supercell_sites(defect_entry, relaxed=relaxed)):
        # otherwise need to reparse info:
        _update_defect_entry_structure_metadata(defect_entry, **kwargs)
        if not (sites := _return_defect_supercell_sites(defect_entry, relaxed=relaxed)):
            return None

    if not unwrapped:
        return [site.to_unit_cell() for site in sites]

    from doped.utils.supercells import _get_unwrapped_complex_frac_coords  # avoid circular import

    lattice = sites[0].lattice
    return [
        PeriodicSite(site.species, frac_coords, lattice, properties=site.properties)
        for site, frac_coords in zip(
            sites, _get_unwrapped_complex_frac_coords(lattice, sites), strict=True
        )
    ]


def _update_defect_entry_structure_metadata(
    defect_entry: "DefectEntry", overwrite: bool = False, **kwargs
):
    """
    Helper function to reparse the defect site information for a given
    |DefectEntry|, updating the relevant attributes and calculation metadata.

    Args:
        defect_entry (|DefectEntry|):
            The |DefectEntry| object for which to update the defect site
            information.
        overwrite (bool):
            Whether to overwrite existing |DefectEntry| attributes with the
            newly parsed values. Default is ``False`` (i.e. only update if the
            attributes are not already set).
        **kwargs:
            Keyword arguments to pass to ``get_equiv_frac_coords_in_primitive``
            (such as ``symprec`` and ``dist_tol_factor``) and/or |Defect|
            initialization (such as ``oxi_state``, ``multiplicity``,
            ``symprec``, ``dist_tol_factor``) in the
            ``defect_and_info_from_structures`` function.
    """
    from doped.analysis import defect_and_info_from_structures
    from doped.core import DefectComplex

    bulk_supercell = _get_bulk_supercell(defect_entry)
    defect_supercell = _get_defect_supercell(defect_entry)
    calculation_metadata = getattr(defect_entry, "calculation_metadata", None) or {}
    (
        defect,
        defect_site,
        defect_structure_metadata,
    ) = defect_and_info_from_structures(
        defect_supercell,
        bulk_supercell,
        _parameter_order_warn=False,
        **{  # reuse the stored ``site_tol`` (``None`` is a valid value) when re-parsing, unless given;
            # otherwise (older entries) keep the stored defect's identity (point defect vs complex):
            "site_tol": (
                calculation_metadata["site_tol"]
                if "site_tol" in calculation_metadata
                else 0.4
                if getattr(defect_entry, "defect", None) is None
                or isinstance(defect_entry.defect, DefectComplex)
                else None
            ),
            **kwargs,  # pass any additional kwargs (e.g. oxidation state, multiplicity, etc.)
        },
    )
    if not getattr(defect_entry, "calculation_metadata", None):
        defect_entry.calculation_metadata = {}

    # update any missing calculation_metadata (``is None`` rather than falsiness, for e.g. "..._index" = 0)
    for k, v in defect_structure_metadata.items():
        if defect_entry.calculation_metadata.get(k) is None or overwrite:
            defect_entry.calculation_metadata[k] = v

    for attr_name, value in {
        "defect": defect,
        "sc_defect_frac_coords": defect_site.frac_coords,  # _relaxed_ defect site
        "defect_supercell_site": defect_site,
        "defect_supercell": defect_supercell,
        "bulk_supercell": bulk_supercell,
    }.items():
        if getattr(defect_entry, attr_name, None) is None or overwrite:
            setattr(defect_entry, attr_name, value)


def _num_electrons_from_charge_state(structure: Structure, charge_state: int = 0) -> int:
    """
    Get the total number of electrons (including core electrons! -- so
    different to ``NELECT`` in VASP in most cases) for a given structure and
    charge state.

    Args:
        structure (|Structure|):
            The structure for which to get the total number of electrons.
        charge_state (int):
            The charge state of the system. Default is 0.

    Returns:
        int:
            The total number of electrons in the system, including core
            electrons.
    """
    total_Z = int(
        sum(Element(elt).Z * num for elt, num in structure.composition.get_el_amt_dict().items())
    )
    return int(total_Z + charge_state)


def spin_degeneracy_from_vasprun(vasprun: Vasprun, charge_state: int | None = None) -> int:
    """
    Get the spin degeneracy (multiplicity) of a system from a ``VASP`` vasprun
    output.

    Spin degeneracy is determined by first getting the total magnetization and
    thus electron spin (S = N_μB/2 -- where N_μB is the magnetization in Bohr
    magnetons (i.e. electronic units, as used in VASP), and using the spin
    multiplicity equation: ``g_spin = 2S + 1``. The total magnetization
    ``N_μB`` is determined using ``get_magnetization_from_vasprun`` (see
    docstring for details), and if this fails, then simple spin behaviour is
    assumed with singlet (S = 0) behaviour for even-electron systems and
    doublet behaviour (S = 1/2) for odd-electron systems.

    For non-collinear (NCL) magnetization (e.g. spin-orbit coupling (SOC)
    calculations), the magnetization ``N_μB`` becomes a vector (spinor), in
    which case we take the vector norm as the total magnetization. This can be
    non-integer in these cases (e.g. due to SOC mixing of spin states, as
    **_S_** is no longer a good quantum number). As an approximation for these
    cases, we round ``N_μB`` to the nearest integer which would be allowed
    under collinear magnetism (i.e. even numbers for even-electron systems, odd
    numbers for odd-electron systems).

    Args:
        vasprun (|Vasprun|):
            ``pymatgen`` |Vasprun| for which to determine spin degeneracy.
        charge_state (int):
            The charge state of the system, which can be used to determine the
            number of electrons. If ``None`` (default), automatically
            determines the number of electrons using
            ``get_nelect_from_vasprun(vasprun)``.

    Returns:
        int: Spin degeneracy of the system.
    """
    if charge_state is None:
        num_electrons = get_nelect_from_vasprun(vasprun)
    else:
        num_electrons = _num_electrons_from_charge_state(vasprun.final_structure, charge_state)

    try:
        raw_magnetization = get_magnetization_from_vasprun(vasprun)
        # take the vector norm as the total magnetization (for NCL (SOC) / vector magnetization):
        magnetization = float(np.linalg.norm(raw_magnetization))

        # round to nearest possible value (even numbers for even-electron systems, odd for odd-electron):
        if num_electrons % 2 == 0:  # even-electron system, spin degeneracy = 1, 3, 5, ...
            magnetization = round(magnetization / 2) * 2  # nearest even number
        else:
            magnetization = round((magnetization - 1) / 2) * 2 + 1  # nearest odd number

        # spin multiplicity = 2S + 1 = 2(mag/2) + 1 = mag + 1 (where mag is in Bohr magnetons
        # i.e. number of electrons, as in VASP):
        return abs(magnetization) + 1

    except (RuntimeError, TypeError):  # NCL calculation without parsed projected magnetization:
        return _simple_spin_degeneracy_from_num_electrons(int(num_electrons))  # guess from charge


def _simple_spin_degeneracy_from_num_electrons(num_electrons: int = 0) -> int:
    """
    Get the spin degeneracy of a system from the total number of electrons,
    assuming simple singlet (S=0) behaviour for even-electron systems or
    doublet (S=1/2) behaviour for odd-electron systems.

    Spin multiplicity is equal to ``2S + 1``, so 1 for singlets (S = 0), 2 for
    doublets (S = 1/2), 3 for triplets (S = 1) etc.

    Args:
        num_electrons (int): The total number of electrons.

    Returns:
        int:
            The spin multiplicity assuming singlet or doublet behaviour.
    """
    return int(num_electrons % 2 + 1)


def total_charge_from_vasprun(vasprun: Vasprun) -> int | None:
    """
    Determine the total charge state of a system from the vasprun, and compare
    to the expected charge state if provided.

    Note that if the system is charged, then this function relies on access to
    ``POTCAR`` data, which can be setup with ``pymatgen`` as detailed on the
    :ref:`installation page <setup_potcars_mp_api>`.

    Args:
        vasprun (|Vasprun|):
            ``pymatgen`` |Vasprun| object for which to determine the total
            charge.

    Returns:
        int or None:
            The total charge state, or ``None`` if it cannot be determined.
    """
    if (nelect := vasprun.incar.get("NELECT")) is None:
        return 0  # neutral if NELECT not specified

    auto_charge = None
    with contextlib.suppress(Exception):  # otherwise determine neutral NELECT from vasprun & POTCARs:
        neutral_nelect = get_neutral_nelect_from_vasprun(vasprun)
        auto_charge = -1 * (nelect - neutral_nelect)

        if abs(auto_charge) >= 10:
            neutral_nelect = get_neutral_nelect_from_vasprun(vasprun, skip_potcar_init=True)
            auto_charge = -1 * (nelect - neutral_nelect)

    return auto_charge


def _get_bulk_locpot_dict(bulk_path, quiet=False):
    bulk_locpot_path, multiple = _get_output_files_and_check_if_multiple("LOCPOT", bulk_path)
    if multiple and not quiet:
        _multiple_files_warning(
            "LOCPOT",
            bulk_path,
            bulk_locpot_path,
            dir_type="bulk",
        )
    bulk_locpot = get_locpot(bulk_locpot_path)
    return {str(k): bulk_locpot.get_average_along_axis(k) for k in [0, 1, 2]}


def _get_bulk_site_potentials(
    bulk_path: PathLike, quiet: bool = False, total_energy: list | float | None = None
):
    bulk_outcar_path, multiple = _get_output_files_and_check_if_multiple("OUTCAR", bulk_path)
    if multiple and not quiet:
        _multiple_files_warning(
            "OUTCAR",
            bulk_path,
            bulk_outcar_path,
            dir_type="bulk",
        )
    return get_core_potentials_from_outcar(bulk_outcar_path, dir_type="bulk", total_energy=total_energy)


def _update_defect_entry_charge_corrections(defect_entry, charge_correction_type):
    meta = defect_entry.calculation_metadata[f"{charge_correction_type}_meta"]
    corr = (
        meta[f"{charge_correction_type}_electrostatic"]
        + meta[f"{charge_correction_type}_potential_alignment_correction"]
    )
    defect_entry.corrections.update({f"{charge_correction_type}_charge_correction": corr})


_vasp_file_parsing_action_dict = {
    "vasprun.xml": "parse the calculation energy and metadata.",
    "OUTCAR": "parse core levels and compute the Kumagai (eFNV) image charge correction.",
    "LOCPOT": "parse the electrostatic potential and compute the Freysoldt (FNV) charge correction.",
    "PROCAR": "parse orbital projections for eigenvalue analysis.",
}


def _multiple_files_warning(file_type, directory, chosen_filepath, action=None, dir_type="bulk"):
    filename = os.path.basename(chosen_filepath)
    if action is None:
        action = _vasp_file_parsing_action_dict[file_type]
    warnings.warn(
        f"Multiple `{file_type}` files found in {dir_type} directory: {directory}. Using {filename} to "
        f"{action}"
    )


def get_dimer_bonds(structure: Structure, rtol: float = 1.05) -> dict[str, list[float]]:
    """
    Get a dictionary of all homoionic (dimer) bonds in the structure.

    This function uses the ``get_homoionic_bonds`` and
    ``get_dimer_bond_length`` functions from ``shakenbreak`` to identify dimer
    bonds in the structure (where any pair of atoms of the same element with
    distance < ``rtol * get_dimer_bond_length(elt, elt)`` are considered a
    dimer bond), returning a dictionary of the site names and the dimer bond
    length.

    Args:
        structure (|Structure|): The structure to get the dimer bond lengths
            for.
        rtol (float):
            The relative tolerance to use for classifying bonds as dimer bonds,
            where distances < ``rtol * get_dimer_bond_length(elt, elt)`` are
            considered dimer bonds. Default is 1.05.

    Returns:
        dict[str, list[float]]:
            A dictionary of element names with values being sub-dictionaries of
            site names and their homoionic neighbours and distances (in Å)
            which are classified as dimer bonds.
            (e.g. {'O': {'O(1)': {'O(3)': '1.44 Å'}}})
    """
    from shakenbreak.analysis import get_homoionic_bonds
    from shakenbreak.distortions import get_dimer_bond_length

    dimer_bond_dict = {
        str(elt): get_homoionic_bonds(
            structure=structure,
            elements=str(elt),
            radius=rtol * get_dimer_bond_length(elt, elt),
            verbose=False,
        )
        for elt in structure.composition.elements
    }
    return {k: v for k, v in dimer_bond_dict.items() if v}
