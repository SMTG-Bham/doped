"""
Calculator-agnostic utilities for handling calculation input/output files; for
locating calculation output files and folders, reducing volumetric potentials
(planar averages and atomic site potentials) for finite-size charge
corrections, and warning about mismatching calculation settings.

These are generic algorithms parameterised by calculator-specific filename
masks, subfolder priority lists and mismatch warning specifications, which are
supplied by each ``doped.io.<calculator>`` backend (see e.g. their usage in
``doped.io.vasp.outputs``).
"""

import os
import re
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from pymatgen.io.common import VolumetricData
from pymatgen.util.typing import PathLike
from scipy.ndimage import map_coordinates

BOHR_TO_ANGSTROM = 0.529177

# fmt: off
PAW_COMPENSATION_RADII: dict[str, float] = {
    "H": 0.2846, "He": 0.4743, "Li": 0.6325, "Be": 0.4743,
    "B": 0.3795, "C": 0.3795, "N": 0.3447, "O": 0.3984,
    "F": 0.3795, "Ne": 0.5692, "Na": 0.7052, "Mg": 0.6166,
    "Al": 0.6483, "Si": 0.6325, "P": 0.5692, "S": 0.4522,
    "Cl": 0.4743, "Ar": 0.5060, "K": 0.6609, "Ca": 0.6957,
    "Sc": 0.7336, "Ti": 0.7273, "V": 0.7084, "Cr": 0.6641,
    "Mn": 0.7242, "Fe": 0.6325, "Co": 0.6008, "Ni": 0.6894,
    "Cu": 0.6325, "Zn": 0.6957, "Ga": 0.6957, "Ge": 0.6008,
    "As": 0.6325, "Se": 0.5060, "Br": 0.6641, "Kr": 0.6957,
    "Rb": 0.7273, "Sr": 0.7495, "Y": 0.7621, "Zr": 0.7495,
    "Nb": 0.7589, "Mo": 0.7178, "Ru": 0.7368, "Rh": 0.7242,
    "Pd": 0.7115, "Ag": 0.7495, "Cd": 0.7147, "In": 0.6799,
    "Sn": 0.7147, "Sb": 0.6894, "Te": 0.6831, "I": 0.6957,
    "Xe": 0.6356, "Cs": 0.6325, "Ba": 0.6957, "La": 0.6594,
    "Ce": 0.6594, "Pr": 0.6594, "Nd": 0.6594, "Pm": 0.6594,
    "Sm": 0.6594, "Eu": 0.6594, "Gd": 0.6594, "Tb": 0.6594,
    "Dy": 0.6594, "Ho": 0.6594, "Er": 0.6594, "Tm": 0.6594,
    "Yb": 0.6594, "Lu": 0.6594, "Hf": 0.7748, "Ta": 0.7874,
    "W": 0.7621, "Re": 0.7906, "Os": 0.7463, "Ir": 0.7558,
    "Pt": 0.7716, "Au": 0.7906, "Hg": 0.7684, "Tl": 0.7115,
    "Pb": 0.7242, "Bi": 0.7242, "Rn": 0.6388,
}
# fmt: on
r"""
Gaussian compensation-charge radii (``rc``, in bohr) of the default ``GPAW``
PAW datasets (``gpaw-data`` 1.1.0).

These are used directly as the default per-element Gaussian smearing width when
sampling atomic site potentials from a volumetric potential file, i.e.
``beta = rc`` (see :func:`get_atomic_site_potentials`). Note that it is
``rc / sqrt(2)`` which exactly reproduces ``GPAW``'s own compensation-charge
weighting (its shape function is ``exp(-(r/rc)^2)``, i.e. ``exp(-G^2 rc^2/4)``
in reciprocal space), but the quantity being matched here is the core
electrostatic potential (following the VASP convention, as expected by
``pydefect``'s eFNV implementation), which is a wider average; ``beta = rc``.
These defaults are checked against the VASP ``OUTCAR`` core potentials, using
the ``LOCPOT``\s of the same calculations, in the ``doped`` test suite
(``tests/test_corrections.py``).
"""
_FALLBACK_SMEARING_WIDTH = float(np.median(list(PAW_COMPENSATION_RADII.values())))  # bohr, ~0.66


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


def _get_output_files_and_check_if_multiple(
    output_file: PathLike, path: PathLike = ".", search_patterns: list[str] | None = None
) -> tuple[PathLike, bool]:
    """
    Search for all files with filenames matching ``output_file``, case-
    insensitive.

    Args:
        output_file (PathLike):
            The filename to search for (case-insensitive).
        path (PathLike):
            The path to the directory to search in.
        search_patterns (list[str]):
            Patterns which must `all` appear in a (lower-cased) filename for
            it to match. Defaults to ``[output_file.lower()]``; calculator
            backends can supply looser patterns (e.g. ``["vasprun", ".xml"]``
            for ``vasprun.xml`` with VASP).

    Returns:
        Tuple[PathLike, bool]:
            The path to the identified file, and a boolean indicating whether
            multiple files were found.
    """
    if search_patterns is None:
        search_patterns = [str(output_file).lower()]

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


def _get_calc_files_df(root: Path, calc_output_mask: Iterable[str]) -> pd.DataFrame:
    """
    Get a DataFrame of calculation output files (matching ``calc_output_mask``)
    found recursively under ``root``, excluding hidden files/directories and
    files sitting directly in ``root``.

    This is a filtered view of :func:`_dataframe_of_files`.

    Args:
        root (Path):
            Path to the root directory.
        calc_output_mask (Iterable[str]):
            Iterable of filename patterns identifying calculation output
            files for the calculator used (e.g. ``("vasprun.xml",
            "vasprun.xml.gz")`` for VASP). Filenames containing any of these
            patterns are matched (case-sensitive).

    Returns:
        pd.DataFrame:
            One row per matching calculation output file.
    """
    files_df = _dataframe_of_files(root)
    if files_df.empty:
        return pd.DataFrame()
    pattern = "|".join(map(re.escape, calc_output_mask))
    return files_df[files_df["filename"].str.contains(pattern, regex=True, na=False)]


def _get_outputs_from_directory(path: PathLike, backend: Any, **kwargs):
    """
    Parse an already selected directory without changing calculation stages.

    Backends with file-selection rules can expose ``find_calc_output`` to
    select a file directly in this directory before parsing it.
    """
    if (find_calc_output := getattr(backend, "find_calc_output", None)) is not None:
        path = find_calc_output(path)
    return backend.get_calculation_outputs(path, **kwargs)


def _determine_subfolder(
    files_df: pd.DataFrame,
    candidate_folders: list[str] | None = None,
    *,
    subfolder_priority: list[str],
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
            Priority order for subfolder names for the calculator used
            (e.g. ``["vasp_ncl", ..., "vasp_gam"]`` for VASP), compared
            case-insensitively.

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
    *,
    calc_output_mask: Iterable[str],
    subfolder_priority: list[str],
) -> tuple[pd.DataFrame, list[str], str]:
    """
    Recursively find calculation output files under ``output_path`` and auto-
    detect the calculation subfolder when ``subfolder`` is ``None``.

    Shared discovery logic used by both :func:`~doped.parsing.DefectsParser`
    and :meth:`~doped.chemical_potentials.CompetingPhasesAnalyzer`.

    Args:
        output_path (PathLike):
            Root directory to search.
        subfolder (PathLike | None):
            Explicit subfolder name (e.g. ``"vasp_std"``). If ``None``,
            auto-detected using ``subfolder_priority``.
        calc_output_mask (Iterable[str]):
            Filename patterns identifying calculation output files for the
            calculator used; see :func:`_get_calc_files_df`.
        subfolder_priority (list[str]):
            Priority order for subfolder names for the calculator used; see
            :func:`_determine_subfolder`.

    Returns:
        tuple[pd.DataFrame, list[str], str]:
            ``(calc_files_df, candidate_folders, resolved_subfolder)``
            where ``resolved_subfolder`` is the auto-detected subfolder name
            (or ``"."`` when no priority subfolder is found), or ``subfolder``
            if set.
    """
    calc_files_df = _get_calc_files_df(Path(output_path), calc_output_mask)
    if calc_files_df.empty:
        return pd.DataFrame(), [], "."

    candidate_folders = calc_files_df["folder_in_root"].unique().tolist()
    resolved_subfolder = (
        _determine_subfolder(calc_files_df, candidate_folders, subfolder_priority=subfolder_priority)
        if subfolder is None
        else str(subfolder)
    )
    return calc_files_df, candidate_folders, resolved_subfolder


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
            ``Locpot.data["total"]`` with VASP).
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
            the ``bulk_planar_averaged_potentials`` /
            ``defect_planar_averaged_potentials`` entries in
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


def get_planar_averages(
    volumetric_data: VolumetricData | np.ndarray, transformation: dict | None = None
) -> dict[str, np.ndarray]:
    """
    Get the planar averages of volumetric (grid) data along each lattice
    vector, or along those of a re-oriented cell if ``transformation`` is given
    (see :func:`get_transformed_planar_averages`).

    Args:
        volumetric_data (VolumetricData | np.ndarray):
            ``pymatgen`` ``VolumetricData`` object (e.g. a VASP ``Locpot``, for
            which the ``spin_up`` data is used if spin-polarised), or the 3D
            grid data itself.
        transformation (dict):
            ``matrix``, ``translation`` and ``lengths`` keyword arguments for
            :func:`get_transformed_planar_averages`. Default is ``None`` (no
            transformation).

    Returns:
        dict[str, np.ndarray]:
            Planar averages along each axis (keys ``"0"``, ``"1"``, ``"2"``).
    """
    if isinstance(volumetric_data, VolumetricData):
        if not transformation:  # ``pymatgen``'s own averaging
            return {str(i): volumetric_data.get_average_along_axis(i) for i in range(3)}
        # ``data_key`` is ``spin_up`` for spin-polarised data (for which ``total`` is a deprecated alias):
        volumetric_data = volumetric_data.data[volumetric_data.data_key]
    if transformation:
        return get_transformed_planar_averages(volumetric_data, **transformation)
    return {str(i): volumetric_data.mean(axis=tuple(j for j in range(3) if j != i)) for i in range(3)}


def get_atomic_site_potentials(
    volumetric_data: VolumetricData, beta: float | dict[str, float] | None = None
) -> dict[str, Any]:
    """
    Calculate the Gaussian-averaged site potentials from a volumetric
    electrostatic potential, for the Kumagai (eFNV) finite-size charge
    correction.

    Used for calculators which give the electrostatic potential on a grid but
    not the potentials at the atomic sites (e.g. espresso ``pp.x`` cubes),
    following the VASP ``OUTCAR`` core-potential convention (see
    :data:`PAW_COMPENSATION_RADII`).

    Args:
        volumetric_data (VolumetricData):
            ``pymatgen`` ``VolumetricData`` object of the electrostatic
            potential, in eV (e.g. a VASP ``Locpot``, for which the ``spin_up``
            data is used if spin-polarised). As the sampling is linear in the
            potential, data in other units (e.g. Ry, for espresso ``pp.x``
            cubes) can be given as-is, with the returned site potentials then
            converted.
        beta (float | dict[str, float]):
            Gaussian broadening width at the atomic sites, in Å. If ``None``
            (default), a per-element width is used for each site: ``rc``, that
            element's PAW compensation-charge radius
            (:data:`PAW_COMPENSATION_RADII`). Can be set to a single float
            (used for every site) or to a ``{element symbol: width}`` dict,
            with any elements not given taking the default ``rc`` value.
            Elements missing from the table take the median tabulated radius
            (~0.66 bohr = 0.35 Å), with a warning.

    Returns:
        dict:
            ``{"positions": Cartesian site coordinates (Å), "site_potentials":
            potentials at those sites (eV), "atoms": site element symbols}``,
            each ordered as ``VolumetricData.structure.sites``. The site
            potentials are negated, for the ``doped``/``pydefect`` eFNV sign
            convention (matching ``OUTCAR`` core potentials).
    """
    nx, ny, nz = volumetric_data.dim
    lattice = volumetric_data.structure.lattice

    reci_latt = lattice.reciprocal_lattice
    # integer Miller indices along each reciprocal axis, in the same order as ``np.fft.fftn`` output
    nx_idx, ny_idx, nz_idx = (np.fft.fftfreq(n, 1 / n) for n in (nx, ny, nz))

    Nx, Ny, Nz = np.meshgrid(nx_idx, ny_idx, nz_idx, indexing="ij")
    # G = n1*b1 + n2*b2 + n3*b3; compute |G|^2 using the reciprocal metric tensor to correctly handle
    # non-orthorhombic cells:
    recip_matrix = reci_latt.matrix  # rows are b1, b2, b3
    metric = recip_matrix @ recip_matrix.T  # G_ij = bi . bj
    g2 = (
        Nx**2 * metric[0, 0]
        + Ny**2 * metric[1, 1]
        + Nz**2 * metric[2, 2]
        + 2 * Nx * Ny * metric[0, 1]
        + 2 * Nx * Nz * metric[0, 2]
        + 2 * Ny * Nz * metric[1, 2]
    )
    # ``data_key`` is ``spin_up`` for spin-polarised LOCPOTs (identical to ``spin_down`` for the
    # electrostatic potential), for which ``total`` is a deprecated alias in ``pymatgen-core``:
    pot = -volumetric_data.data[volumetric_data.data_key]  # negated for the eFNV sign convention
    # ``beta`` and the lattice are both in Å, so the broadening needs no unit handling (``g2`` in Å^-2):
    sites = volumetric_data.structure.sites
    atoms = [site.specie.symbol for site in sites]
    betas = _site_smearing_widths(atoms, beta)

    v_G = np.fft.fftn(pot)  # forward transform shared by all widths
    frac_coords = np.mod(volumetric_data.structure.frac_coords, 1.0)
    v_R_atomic_sites = np.empty(len(atoms))
    for width in np.unique(betas):  # one broadening + inverse FFT + interpolation per distinct width
        sampled = betas == width
        v_R = np.real(np.fft.ifftn(v_G * np.exp(-0.5 * width**2 * g2)))  # Gaussian broadening
        v_R_atomic_sites[sampled] = interpolate_potentials_at_atomic_sites(
            v_R, volumetric_data, frac_coords=frac_coords[sampled]
        )

    return {
        "positions": np.array([site.coords for site in sites]),  # (N, 3) array, not 1D-array list
        "site_potentials": v_R_atomic_sites,
        "atoms": atoms,
    }


def _site_smearing_widths(atoms: list[str], beta: float | dict[str, float] | None) -> np.ndarray:
    """
    Gaussian smearing width (in Å) for each site, for sampling atomic-site
    potentials.

    Args:
        atoms (list[str]):
            Element symbol of each site.
        beta (float | dict[str, float]):
            A single width (Å) to use for every site, or a
            ``{element symbol: width (Å)}`` dict setting the width for some
            or all elements. Elements not given -- and every element if
            ``None`` -- take the default ``rc``, from
            :data:`PAW_COMPENSATION_RADII`, or its median (with a warning)
            for elements absent from that table.

    Returns:
        np.ndarray: The smearing width (Å) for each site.
    """
    if beta is not None and not isinstance(beta, dict):
        return np.full(len(atoms), float(beta))

    # note no warning for ``beta`` keys absent from ``atoms``: the same dict is used for the bulk and every
    # defect supercell, so an element missing from `one` of them is normal:
    beta = beta or {}
    defaulted = {atom for atom in atoms if atom not in beta}
    if missing := sorted(defaulted.difference(PAW_COMPENSATION_RADII)):
        warnings.warn(
            f"No PAW compensation-charge radius is tabulated for {missing}, so the median tabulated "
            f"radius ({_FALLBACK_SMEARING_WIDTH:.2f} bohr) is used as the Gaussian smearing width for "
            f"these sites when sampling the atomic site potentials. Set `beta` explicitly to override "
            f"this."
        )

    # ``PAW_COMPENSATION_RADII`` is tabulated in bohr (atomic units, as PAW/pseudopotential datasets give
    # it) while ``beta`` is in Å throughout the public API, so the defaults are converted here:
    widths = []
    for atom in atoms:
        if atom in beta:
            widths.append(beta[atom])
        elif atom in PAW_COMPENSATION_RADII:
            widths.append(PAW_COMPENSATION_RADII[atom] * BOHR_TO_ANGSTROM)
        else:
            widths.append(_FALLBACK_SMEARING_WIDTH * BOHR_TO_ANGSTROM)

    return np.array(widths)


def interpolate_potentials_at_atomic_sites(
    smoothed_potential: np.ndarray,
    volumetric_data: VolumetricData,
    frac_coords: np.ndarray | None = None,
):
    """
    Interpolate ``smoothed_potential`` (using the ``volumetric_data`` grid) at
    the atomic sites of its structure.

    Args:
        smoothed_potential (np.ndarray):
            Potential on the ``(nx, ny, nz)`` grid of ``volumetric_data``.
        volumetric_data (VolumetricData):
            Supplies the grid dimensions and the structure whose sites are
            sampled.
        frac_coords (np.ndarray):
            Fractional coordinates to sample at, if only a subset of the
            sites is wanted (e.g. those sharing one smearing width). Default
            is ``None``; i.e. all sites in ``volumetric_data.structure``.

    Returns:
        np.ndarray:
            The potential at each site, ordered as ``frac_coords`` if given
            and otherwise as ``volumetric_data.structure.sites``.
    """
    if frac_coords is None:
        frac_coords = volumetric_data.structure.frac_coords

    return map_coordinates(  # ``"grid-wrap"`` applies PBC
        smoothed_potential, (frac_coords * volumetric_data.dim).T, order=3, mode="grid-wrap"
    )  # ``map_coordinates`` takes coord in grid-index space (so multiply by dim and transpose)


def _multiple_files_warning(file_type, directory, chosen_filepath, action, dir_type="bulk"):
    """
    Warn that multiple files matching ``file_type`` were found in
    ``directory``, and that ``chosen_filepath`` is being used to ``action``.
    """
    filename = os.path.basename(chosen_filepath)
    warnings.warn(
        f"Multiple `{file_type}` files found in {dir_type} directory: {directory}. Using {filename} to "
        f"{action}"
    )


_MISMATCH_WARNING_CONTEXTS: dict[bool, dict[str, str]] = {
    False: {  # defect & bulk supercell calculations
        "calculations": "defect and bulk",
        "results": "energies",
        "name_1": "defect",
        "name_2": "bulk",
        "names": "Defects",
    },
    True: {  # competing phase calculations, compared to a reference (template) entry
        "calculations": "competing phases",
        "results": "energies & thus chemical potential limits",
        "name_1": "entry",
        "name_2": "reference",
        "names": "Entries",
    },
}


def _warn_calculation_mismatches(
    named_metadata: Iterable[tuple[str, dict]],
    mismatch_warning_specs: dict[str, dict],
    competing_phases: bool = False,
    reference_name: str | None = None,
) -> None:
    """
    Collectively warn about mismatching calculation settings, as stored under
    the ``mismatch_warning_specs`` keys in the ``(name, metadata)`` pairs of
    ``named_metadata``; ``DefectEntry.calculation_metadata`` for defect & bulk
    supercell calculations, or ``entry.data`` for competing phases (compared to
    the ``reference_name`` entry).

    ``mismatch_warning_specs`` is the calculator backend
    ``MISMATCH_WARNING_SPECS`` constant: for each metadata key, the
    human-readable setting name (``"object_name"``), the ``"format"`` and
    ``"closing"`` message lines, and optional value ``"transform"`` and
    message ``"body"`` functions (defaulting to the unchanged values and
    ``name: value`` lines respectively).
    """
    named_metadata = list(named_metadata)
    context = _MISMATCH_WARNING_CONTEXTS[competing_phases]
    reference_line = (
        f"Where {reference_name} was used as the reference entry calculation.\n"
        if competing_phases
        else ""
    )
    for mismatch_key, spec in mismatch_warning_specs.items():
        transform = spec.get("transform", lambda value: value)
        mismatches = [
            (name, transform(metadata[mismatch_key]))
            for name, metadata in named_metadata
            if metadata.get(mismatch_key, False)
        ]
        if not mismatches:
            continue

        mismatches.sort(key=lambda x: (len(x[1]), x[0]), reverse=True)  # by number of items then name
        body = spec.get("body", lambda lst: "\n".join(f"{name}: {value}" for name, value in lst))
        warnings.warn(
            f"There are mismatching {spec['object_name']} for (some of) your {context['calculations']} "
            f"calculations which are likely to cause errors in the parsed results ({context['results']}). "
            f"Found the following differences:\n(in the format: {spec['format'].format(**context)}\n"
            f"{body(mismatches)}\n{reference_line}{spec['closing']}"
        )
