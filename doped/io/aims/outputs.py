"""
Parsing of FHI-aims defect / bulk supercell calculation outputs.

These functions load and process FHI-aims output files (``aims.out``; ``Mulliken.out`` for
orbital-projected eigenvalues and (core-level-eigenvalue-based) atomic-site potentials for eFNV
charge corrections; and ``hartree_potential`` cube files for FNV charge corrections), and can
provide the parsed outputs in calculator-agnostic form
(:class:`~doped.io.outputs.CalculationOutputs`) via :func:`get_calculation_outputs`.
"""

import io
import re
import warnings
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from ase.io.cube import read_cube
from ase.units import Hartree
from monty.io import zopen
from pyfhiaims.geometry.geometry import AimsGeometry
from pyfhiaims.outputs.stdout import AimsStdout
from pymatgen.core.structure import Structure
from pymatgen.electronic_structure.core import Spin
from pymatgen.electronic_structure.dos import Dos, FermiDos
from pymatgen.util.typing import PathLike

from doped.io.aims.utils import (cube_header_angstrom_to_bohr,
                                 reshape_eigenvalues_and_occupations)
from doped.io.outputs import CalculationOutputs
from doped.io.utils import (_get_output_files_and_check_if_multiple,
                            _multiple_files_warning, find_archived_fname)

CALC_OUTPUT_MASK = ("aims.out", "aims.out.gz")
"""
Filename patterns identifying (FHI-aims) calculation output files, used for
calculation folder discovery.

Part of the ``doped.io`` backend protocol.
"""

SUBFOLDER_PRIORITY = ["aims_std", "aims_gam"]
"""
Priority order when auto-detecting (FHI-aims) calculation subfolders (see
``doped/io/aims/inputs.py``, which writes both an ``aims_std`` (non-Γ-only
`k`-point mesh) and ``aims_gam`` (Γ-point-only) subfolder per defect).

Part of the ``doped.io`` backend protocol.
"""

MULLIKEN_FILE = "Mulliken.out"
"""
Filename of the full per-(atom, spin, `k`-point, band) Mulliken-decomposed
eigenvalue output (written when ``output mulliken`` is set in
``control.in``), used to populate ``CalculationOutputs.projected_eigenvalues``.

Part of the ``doped.io`` backend protocol.
"""

DOS_FILE = "KS_DOS_total_raw.dat"
"""
Filename of the total density of states, referenced to the internal zero
(written when ``output dos`` is set in ``control.in``; see
``get_fermi_dos``).

Part of the ``doped.io`` backend protocol.
"""

FILE_PARSING_ACTIONS = {
    "aims.out": "parse the calculation energy, structure and metadata.",
    "hartree_potential": "compute planar-averaged electrostatic potentials for the FNV "
    "(Freysoldt) charge correction.",
    MULLIKEN_FILE: "parse orbital-projected eigenvalues.",
    DOS_FILE: "parse the total density of states for Fermi level / carrier concentration analyses.",
}
"""
The (FHI-aims) calculation output file types parsed by ``doped``, and what
they are used for (for informative warning messages).

Part of the ``doped.io`` backend protocol.
"""


def get_calculation_outputs(
    path: PathLike,
    label: str = "calculation",
    parse_projected_eigen: bool | None = None,
    load_site_potentials: bool = False,
    load_planar_averaged_potentials: bool = False,
    **kwargs,
) -> CalculationOutputs:
    """
    Parse the outputs of an FHI-aims supercell calculation in ``path`` to a
    (calculator-agnostic) :class:`~doped.io.outputs.CalculationOutputs`
    object.

    The ``aims.out(.gz)`` file in ``path`` is parsed for the final energy,
    structure and basic calculation metadata (see the ``get_X_from_aims_
    output`` functions in this module). FHI-aims output parsing (and charge
    corrections) is still in development, so several ``CalculationOutputs``
    fields are not yet populated here -- see the commented-out fields below.
    ``label`` is accepted (and currently ignored) to match the generic
    ``doped.io`` backend protocol (used for informative warnings with other
    calculators).

    Part of the ``doped.io`` backend protocol.

    Args:
        path (PathLike):
            Path to the FHI-aims calculation directory (containing the
            ``aims.out(.gz)`` file to parse).
        label (str):
            Label for the type of calculation being parsed (e.g. ``"bulk"``,
            ``"defect"``), for informative warnings. Default is
            ``"calculation"``.
        parse_projected_eigen (bool):
            Whether to parse orbital-projected eigenvalues (via
            :func:`get_projected_eigenvalues`, from the ``Mulliken.out`` file
            in ``path``), for eigenvalue / shallow defect analyses. This is a
            large, expensive file to parse, so is only done if ``True``
            (unlike other ``doped.io`` backends, where this defaults to
            being parsed if available). Default is ``None`` (not parsed).
        load_site_potentials (bool):
            Whether to also parse the atomic-site potentials (via
            :func:`get_site_potentials`, from the ``Mulliken.out`` file in
            ``path`` -- the same directory as the parsed ``aims.out``), for
            the Kumagai (eFNV) charge correction. Default is ``False``.
        load_planar_averaged_potentials (bool):
            Whether to also parse the planar-averaged electrostatic
            potentials (via :func:`get_hartree_potential_cube`, from the
            ``hartree_potential`` cube file in ``path``), for the FNV
            (Freysoldt) charge correction. Default is ``False``. If ``True``,
            the full parsed cube (atoms, 3D data grid, origin, spacing) is
            also retained (for possible future use) as
            ``CalculationOutputs.raw["hartree_potential_cube"]``.
        **kwargs:
            Additional keyword arguments passed to :func:`get_site_potentials`
            (e.g. ``core_level``, ``min_population``) if
            ``load_site_potentials`` is ``True``; otherwise unused.

    Returns:
        CalculationOutputs: The parsed calculation outputs.
    """
    aims_out_path, multiple = _get_output_files_and_check_if_multiple("aims.out", path)
    if multiple:
        _multiple_files_warning(
            "aims.out", path, aims_out_path, action=FILE_PARSING_ACTIONS["aims.out"], dir_type=label
        )
    aims_output = get_aims_output(aims_out_path)
    image = aims_output.get_image(-1)
    header_summary = aims_output.header_summary
    # "eigenvalues"/"occupations" are filtered out of `image.results` (`get_results(verbosity=
    # "converged")`), so need `verbosity="all"` here:
    all_results = image.get_results(verbosity="all")

    site_potentials = None
    if load_site_potentials:
        site_potentials = get_site_potentials(path, dir_type=label, **kwargs)

    planar_averaged_potentials = None
    hartree_potential_cube = None
    if load_planar_averaged_potentials:
        hartree_potential_cube = get_hartree_potential_cube(path, dir_type=label)
        planar_averaged_potentials = _planar_average_from_cube(hartree_potential_cube)

    vbm, cbm, band_gap = get_band_edge_eigenvalues_from_aims_output(aims_output)

    eigenvalues = None
    if all_results.get("eigenvalues") is not None:
        eigenvalues = reshape_eigenvalues_and_occupations(
            all_results["eigenvalues"],
            all_results["occupations"],
            n_spins=header_summary["n_spins"],
            n_kpoints=header_summary["n_k_points"],
        )

    projected_eigenvalues = get_projected_eigenvalues(
        path,
        n_spins=header_summary["n_spins"],
        n_kpoints=header_summary["n_k_points"],
        n_atoms=len(image.geometry.structure),
        dir_type=label,
        parse_projected_eigen=parse_projected_eigen,
    )

    return CalculationOutputs(
        structure=image.geometry.structure,
        energy=image.results["total_energy"],
        calculator="aims",
        directory=path,
        converged_electronic=image.converged,
        converged_ionic=aims_output.geometry_converged,  # None if not a relaxation
        efermi=image.results.get("fermi_energy"),
        eigenvalues=eigenvalues,
        projected_eigenvalues=projected_eigenvalues,
        # projected_magnetisation=None,
        kpoint_coords=_as_array_or_none(header_summary["k_points"]),
        kpoint_weights=_as_array_or_none(header_summary["k_point_weights"]),
        nelect=get_n_electrons_from_aims_output(aims_output),
        charge=total_charge_from_aims_output(aims_output),
        magnetization=get_magnetization_from_aims_output(aims_output),
        # noncollinear=None,
        vbm=vbm,
        cbm=cbm,
        band_gap=band_gap,
        planar_averaged_potentials=planar_averaged_potentials,
        site_potentials=site_potentials,
        run_metadata=dict(aims_output.metadata),
        raw={"aims_output": aims_output, "hartree_potential_cube": hartree_potential_cube},
    )


def _as_array_or_none(values: list | None) -> np.ndarray | None:
    """
    Convert ``values`` to a ``np.ndarray``, or return ``None`` if ``values``
    is ``None`` (as ``aims_output.header_summary["k_points"]``/
    ``["k_point_weights"]`` are, if ``output k_point_list`` was not set in
    ``control.in``).
    """
    return None if values is None else np.array(values)


def get_aims_output(aims_out_path: PathLike, **kwargs) -> AimsStdout:
    """
    Read the ``aims.out`` (stdout) file as a ``pyfhiaims`` ``AimsStdout`` object.

    Locates the file (handling ``.gz``/``.xz``/``.bz``/``.lzma`` compression,
    via ``doped.io.utils.find_archived_fname``) and wraps it in ``AimsStdout``.
    """
    aims_out_path = str(aims_out_path)
    try:
        return AimsStdout(find_archived_fname(aims_out_path), **kwargs)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"aims.out file not found at {aims_out_path}(.gz/.xz/.bz/.lzma)"
        ) from exc


def _parse_control_in_summary(control_in_text: str) -> tuple[dict[str, str], list[str], dict[str, str]]:
    """
    Lightweight parse of the scalar parameters and ``output`` lines from the
    text content of a ``control.in`` file, stopping at the first ``species``
    block (basis-set definitions are not needed for input/output consistency
    checking; see :func:`_check_control_in_vs_aims_output`).

    Mirrors the line-parsing logic of ``pyfhiaims``'s ``AimsControl.
    from_strings``, but (unlike that function) does not raise on ``output
    cube ...`` lines -- ``doped``-generated ``control.in`` files always
    request a ``hartree_potential`` cube output by default (see
    ``doped.io.aims.inputs._planar_potential_cube``), and only the
    requested cube *type*/``filename`` (not the full set of ``cube``
    sub-parameters) are needed here.

    Returns:
        tuple[dict[str, str], list[str], dict[str, str]]:
        ``(parameters, outputs, cube_filenames)``, where ``parameters`` maps
        each scalar ``control.in`` keyword to its (string) value, ``outputs``
        is the list of requested ``output`` line values (in file order,
        matching the format of ``AimsStdout.metadata["output"]``), and
        ``cube_filenames`` maps each requested ``cube`` type to its
        requested ``filename`` (if set via a ``cube filename ...`` sub-line).
    """
    parameters: dict[str, str] = {}
    outputs: list[str] = []
    cube_filenames: dict[str, str] = {}
    current_cube_type: str | None = None

    for raw_line in control_in_text.splitlines():
        comment_idx = raw_line.find("#")
        line = raw_line.strip() if comment_idx == -1 else raw_line[:comment_idx].strip()
        if not line:
            continue
        if line.startswith("species "):
            break  # basis-set definitions follow; not needed for this check

        try:
            key, value = line.split(maxsplit=1)
        except ValueError:
            key, value = line, ""

        if key == "cube":  # sub-line of the preceding `output cube <type>` block
            if value.startswith("filename") and current_cube_type is not None:
                cube_filenames[current_cube_type] = value.split(maxsplit=1)[1]
            continue

        if key == "output":
            outputs.append(value)
            current_cube_type = value.split(maxsplit=1)[1] if value.startswith("cube ") else None
            continue

        parameters[key] = value

    return parameters, outputs, cube_filenames


def _compare_control_in_vals(requested_val: str, actual_val: str | None) -> bool:
    """
    Compare a ``control.in`` value as written on disk (``requested_val``)
    against the corresponding value FHI-aims actually parsed and ran with
    (``actual_val``, from ``AimsStdout.metadata``), used by
    :func:`_check_control_in_vs_aims_output`.

    Both are compared as case-insensitive stripped strings, falling back to
    a numerically-tolerant comparison (``rtol=1e-4``) if both are parseable
    as a single float (to allow for equivalent but differently-formatted
    numbers, e.g. ``"1e-05"`` vs ``"1.0e-05"``).
    """
    if actual_val is None:
        return False
    requested_val, actual_val = str(requested_val).strip(), str(actual_val).strip()
    if requested_val.lower() == actual_val.lower():
        return True
    try:
        return np.isclose(float(requested_val), float(actual_val), rtol=1e-4)
    except ValueError:
        return False


def _check_control_in_vs_aims_output(
    path: PathLike,
    aims_output: AimsStdout,
    dir_type: str = "calculation",
    warn: bool = True,
) -> bool | list[tuple[str, Any, Any]]:
    r"""
    Check that the ``control.in`` file still present in the calculation
    directory ``path`` matches the settings FHI-aims actually parsed and ran
    with (as verbatim-echoed near the top of ``aims.out``, and already
    parsed into ``aims_output.metadata`` by ``pyfhiaims``).

    This guards against ``control.in`` having been edited (or swapped out
    entirely) after ``doped`` generated it but before the calculation was
    actually run -- e.g. a required ``output`` flag (like ``output
    mulliken``) being dropped, silently disabling downstream parsing (e.g.
    :func:`get_projected_eigenvalues`); or a setting which affects the total
    energy (e.g. ``xc``, ``charge``, ``k_grid``) being changed without
    ``doped``'s records of the calculation matching.

    For each ``output`` flag requested in the on-disk ``control.in`` (and
    confirmed to have actually been run, per ``aims_output.metadata
    ["output"]``), the existence of the corresponding output file is also
    checked: ``output mulliken`` -> :const:`MULLIKEN_FILE`; ``output
    atom_proj_dos ...`` -> ``atom_proj_dos_*.dat`` files; ``output cube
    <type>`` -> a matching ``<filename>*.cube`` file. ``output hirshfeld``
    has no dedicated output file (the Hirshfeld charges are printed directly
    in ``aims.out``), so the parsed ``aims_output`` results are checked for
    ``hirshfeld_charges`` instead.

    Part of the ``doped.io`` backend protocol.

    Args:
        path (PathLike):
            Path to the FHI-aims calculation directory (containing the
            ``control.in`` file to check).
        aims_output (AimsStdout):
            The parsed ``aims.out`` file for this calculation (see
            :func:`get_aims_output`).
        dir_type (str):
            Type of directory being checked (``"bulk"``, ``"defect"``, etc),
            for informative warnings. Default: ``"calculation"``.
        warn (bool):
            Whether to warn about any found mismatches. Default is ``True``.

    Returns:
        bool | list[tuple[str, Any, Any]]: ``True`` if no mismatches (or
        missing output files) are found; otherwise a list of ``(setting,
        requested value/status, actual value/status)`` tuples.
    """
    control_in_path = Path(path) / "control.in"
    if not control_in_path.is_file():
        return True  # nothing on disk to check against; not itself an error

    with open(control_in_path) as f:
        parameters, outputs, cube_filenames = _parse_control_in_summary(f.read())

    mismatch_list: list[tuple[str, Any, Any]] = []
    for key, requested_val in parameters.items():
        actual_val = aims_output.metadata.get(key)
        if not _compare_control_in_vals(requested_val, actual_val):
            mismatch_list.append((key, requested_val, actual_val))

    actual_outputs = aims_output.metadata.get("output") or []
    missing_run_outputs = [output for output in outputs if output not in actual_outputs]
    if missing_run_outputs:
        mismatch_list.append(("output", outputs, actual_outputs))

    for output in outputs:
        if output in missing_run_outputs:
            continue  # already flagged as not actually run; file existence check would be moot

        if output == "mulliken" and not (Path(path) / MULLIKEN_FILE).is_file():
            mismatch_list.append((f"output mulliken -> {MULLIKEN_FILE}", "present", "missing"))
        elif output == "hirshfeld" and aims_output.get_image(-1).results.get("hirshfeld_charges") is None:
            mismatch_list.append(("output hirshfeld -> Hirshfeld charges", "present", "missing"))
        elif output.startswith("atom_proj_dos") and not any(Path(path).glob("atom_proj_dos_*.dat")):
            mismatch_list.append(("output atom_proj_dos -> atom_proj_dos_*.dat files", "present", "missing"))
        elif output.startswith("cube "):
            cube_type = output.split(maxsplit=1)[1]
            cube_filename = cube_filenames.get(cube_type, cube_type)
            # FHI-aims cube output files aren't necessarily named `<filename>.cube` (e.g. plain
            # `hartree_potential`, `hartree_potential1`/`hartree_potential2` for multiple
            # spin/density channels), so a substring match is used here, mirroring
            # `get_hartree_potential_cube`'s file-discovery logic:
            if not any(
                cube_filename.lower() in f.name.lower() for f in Path(path).iterdir() if f.is_file()
            ):
                mismatch_list.append(
                    (f"output cube {cube_type} -> file matching '*{cube_filename}*'", "present", "missing")
                )

    if mismatch_list:
        if warn:
            warnings.warn(
                f"The `control.in` file in the {dir_type} directory {path} does not match "
                f"the settings FHI-aims actually used for this calculation (per `aims.out`), or a "
                f"required output file for a requested `output` flag is missing. This can happen if "
                f"`control.in` was edited (or a different file substituted) after `doped` generated it, "
                f"or if the calculation did not run to completion. Found the following (in the format "
                f"(setting, value/status requested on disk, value/status actually used)):"
                f"\n{mismatch_list}\n"
                f"Please check that the calculation in {path} was run with the intended settings."
            )
        return mismatch_list
    return True


def _check_geometry_in_vs_aims_output(
    path: PathLike,
    aims_output: AimsStdout,
    dir_type: str = "calculation",
    warn: bool = True,
    tol: float = 1e-4,
) -> bool | list[str]:
    r"""
    Check that the ``geometry.in`` file still present in the calculation
    directory ``path`` matches the initial structure FHI-aims actually ran
    with (as verbatim-echoed near the top of ``aims.out``, and already
    parsed into ``aims_output.header_summary["initial_geometry"]`` by
    ``pyfhiaims``).

    This guards against ``geometry.in`` having been edited (or swapped out
    entirely, e.g. accidentally overwritten with a relaxed structure from a
    different calculation) after ``doped`` generated it but before the
    calculation was actually run -- which could otherwise go unnoticed,
    since the parsed (relaxed) output structure can look reasonable on its
    own.

    Part of the ``doped.io`` backend protocol.

    Args:
        path (PathLike):
            Path to the FHI-aims calculation directory (containing the
            ``geometry.in`` file to check).
        aims_output (AimsStdout):
            The parsed ``aims.out`` file for this calculation (see
            :func:`get_aims_output`).
        dir_type (str):
            Type of directory being checked (``"bulk"``, ``"defect"``, etc),
            for informative warnings. Default: ``"calculation"``.
        warn (bool):
            Whether to warn about any found mismatch. Default is ``True``.
        tol (float):
            Tolerance (Angstrom) for comparing lattice vectors and atomic
            positions. Default: ``1e-4``.

    Returns:
        bool | list[str]: ``True`` if the on-disk ``geometry.in`` matches the
        structure FHI-aims actually started from; otherwise a list of
        strings describing the found mismatch(es).
    """
    geometry_in_path = Path(path) / "geometry.in"
    if not geometry_in_path.is_file():
        return True  # nothing on disk to check against; not itself an error

    written_structure = AimsGeometry.from_file(geometry_in_path).structure
    actual_structure = aims_output.header_summary["initial_geometry"].structure

    mismatch_list: list[str] = []
    if written_structure.composition != actual_structure.composition:
        mismatch_list.append(
            f"Composition differs: `geometry.in` on disk has {written_structure.composition}, but the "
            f"initial structure FHI-aims actually ran with (per `aims.out`) has "
            f"{actual_structure.composition}."
        )
    elif not np.allclose(written_structure.lattice.matrix, actual_structure.lattice.matrix, atol=tol):
        mismatch_list.append(
            f"Lattice vectors differ: `geometry.in` on disk has {written_structure.lattice.matrix.tolist()}, "
            f"but the initial structure FHI-aims actually ran with (per `aims.out`) has "
            f"{actual_structure.lattice.matrix.tolist()}."
        )
    else:
        written_symbols = [site.specie.symbol for site in written_structure]
        actual_symbols = [site.specie.symbol for site in actual_structure]
        if written_symbols != actual_symbols or not np.allclose(
            written_structure.cart_coords, actual_structure.cart_coords, atol=tol
        ):
            mismatch_list.append(
                "Atomic positions and/or species ordering differ between the `geometry.in` on disk and "
                "the initial structure FHI-aims actually ran with (per `aims.out`)."
            )

    if mismatch_list:
        if warn:
            warnings.warn(
                f"The `geometry.in` file in the {dir_type} directory {path} does not match "
                f"the initial structure FHI-aims actually ran with (per `aims.out`). This can happen if "
                f"`geometry.in` was edited (or a different file substituted, e.g. a relaxed structure "
                f"from another calculation) after `doped` generated it. Found:\n" + "\n".join(mismatch_list)
                + f"\nPlease check that the calculation in {path} was run with the intended structure."
            )
        return mismatch_list
    return True


_MULLIKEN_HEADER_RE = re.compile(
    r"^\s*State\s+eigenvalue\s+occ\.number\s+total((?:\s+l=\d+)+)\s*$", re.MULTILINE
)
_MULLIKEN_SPIN_RE = re.compile(r"^\s*Spin channel:\s*(up|down)\s*$", re.MULTILINE)
_MULLIKEN_ROW_RE = re.compile(
    r"^\s*\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+((?:\s+-?\d+\.\d+)+)\s*$", re.MULTILINE
)
_MULLIKEN_ATOM_HEADER_RE = re.compile(r"^Atom number\s*(\d+):\s*$", re.MULTILINE)
_MULLIKEN_KPOINT_WEIGHT_RE = re.compile(r"^\s*k point number:.*?weight:\s*(-?\d+\.\d+)\s*$", re.MULTILINE)
_MULLIKEN_EIGENVALUE_ROW_RE = re.compile(
    r"^\s*\d+\s+(-?\d+\.\d+)\s+-?\d+\.\d+\s+-?\d+\.\d+((?:\s+-?\d+\.\d+)+)\s*$", re.MULTILINE
)


def _parse_mulliken_projected_eigenvalues(
    text: str, n_spins: int, n_kpoints: int, n_atoms: int
) -> dict[Spin, np.ndarray]:
    """
    Parse the text content of a ``Mulliken.out`` file into ``pymatgen``-style
    ``{Spin: array}`` orbital-projected eigenvalues (array shape
    ``(nkpoints, nbands, natoms, norbitals)``, matching
    :attr:`~doped.io.outputs.CalculationOutputs.projected_eigenvalues`).

    ``Mulliken.out`` (written when ``output mulliken`` is set in
    ``control.in``) is nested ``Atom number`` > (``Spin channel``, if spin-
    polarised) > ``k point number`` > one row per band, with columns
    ``State eigenvalue occ.number total l=0 l=1 ...`` (the orbital-angular-
    momentum-resolved Mulliken populations, summed over `m`). Only the
    ``l=...`` columns are extracted here (the eigenvalues/occupations
    themselves are already available via
    :func:`~doped.io.aims.utils.reshape_eigenvalues_and_occupations`).

    Args:
        text (str):
            The full text content of the ``Mulliken.out`` file.
        n_spins (int):
            Expected number of spin channels (1 or 2), from
            ``AimsStdout.header_summary["n_spins"]``.
        n_kpoints (int):
            Expected number of `k`-points, from
            ``AimsStdout.header_summary["n_k_points"]``.
        n_atoms (int):
            Expected number of atoms, from the calculation structure.

    Returns:
        dict[Spin, np.ndarray]: Orbital-projected eigenvalues in
        ``pymatgen``-style ``{Spin: array}`` format.
    """
    header_match = _MULLIKEN_HEADER_RE.search(text)
    if header_match is None:
        raise ValueError(
            "Could not find the Mulliken-analysis column header (`State eigenvalue occ.number "
            "total l=0 ...`) in this `Mulliken.out` file."
        )
    n_orbitals = len(re.findall(r"l=\d+", header_match.group(1)))

    file_has_spin_channels = _MULLIKEN_SPIN_RE.search(text) is not None
    if file_has_spin_channels != (n_spins == 2):
        raise ValueError(
            f"Expected {n_spins} spin channel(s) (from the parsed `aims.out` "
            f"`header_summary['n_spins']`), but this `Mulliken.out` file "
            f"{'has' if file_has_spin_channels else 'does not have'} `Spin channel:` markers."
        )

    row_matches = _MULLIKEN_ROW_RE.findall(text)
    n_rows_per_band = n_atoms * n_spins * n_kpoints
    if n_rows_per_band == 0 or len(row_matches) % n_rows_per_band != 0:
        raise ValueError(
            f"Number of parsed Mulliken-analysis rows ({len(row_matches)}) in this `Mulliken.out` "
            f"file is not divisible by `n_atoms * n_spins * n_kpoints` ({n_atoms} * {n_spins} * "
            f"{n_kpoints} = {n_rows_per_band}); could not determine the number of bands."
        )
    n_bands = len(row_matches) // n_rows_per_band

    # rows appear in atom-major, spin-major, k-point-major, band-major order (matching the nested
    # `Atom number` > `Spin channel` > `k point number` > band-row block structure of the file):
    projections = np.array(
        [[float(value) for value in tail.split()] for tail in row_matches]
    ).reshape(n_atoms, n_spins, n_kpoints, n_bands, n_orbitals)
    projections = projections.transpose(1, 2, 3, 0, 4)  # -> (n_spins, nkpoints, nbands, natoms, norbitals)

    if n_spins == 1:
        return {Spin.up: projections[0]}

    spin_order = [Spin.up if label == "up" else Spin.down for label in _MULLIKEN_SPIN_RE.findall(text)[:2]]
    return {spin: projections[index] for index, spin in enumerate(spin_order)}


def get_projected_eigenvalues(
    path: PathLike,
    n_spins: int,
    n_kpoints: int,
    n_atoms: int,
    dir_type: str = "calculation",
    parse_projected_eigen: bool | None = None,
) -> dict[Spin, np.ndarray] | None:
    """
    Get the orbital-projected eigenvalues for the FHI-aims calculation in
    ``path``, from its ``Mulliken.out`` file (written when ``output
    mulliken`` is set in ``control.in``; see ``AIMS_DefectSet.yaml``).

    ``Mulliken.out`` can be very large (one row per (atom, spin, `k`-point,
    band)), so unlike other ``doped.io`` backends, this is only parsed if
    ``parse_projected_eigen`` is explicitly ``True``.

    Part of the ``doped.io`` backend protocol.

    Args:
        path (PathLike):
            Path to the FHI-aims calculation directory (containing the
            ``Mulliken.out`` file to parse).
        n_spins (int):
            Number of spin channels (1 or 2), from
            ``AimsStdout.header_summary["n_spins"]``.
        n_kpoints (int):
            Number of `k`-points, from
            ``AimsStdout.header_summary["n_k_points"]``.
        n_atoms (int):
            Number of atoms in the calculation structure.
        dir_type (str):
            Type of directory being parsed (``"bulk"``, ``"defect"``, etc),
            for informative warnings. Default: ``"calculation"``.
        parse_projected_eigen (bool):
            Whether to parse orbital-projected eigenvalues. If not ``True``,
            this function returns ``None`` without searching for
            ``Mulliken.out``. If ``True`` and ``Mulliken.out`` is not found,
            a warning is raised and ``None`` is returned. Default is ``None``
            (not parsed).

    Returns:
        dict[Spin, np.ndarray] | None: The parsed orbital-projected
        eigenvalues, or ``None`` if not requested/found.
    """
    if parse_projected_eigen is not True:
        return None

    mulliken_path = find_archived_fname(str(Path(path) / MULLIKEN_FILE), raise_error=False)
    if mulliken_path is None:
        warnings.warn(
            f"`parse_projected_eigen=True` but no `{MULLIKEN_FILE}` file found in {dir_type} "
            f"directory {path} (`output mulliken` must be set in `control.in`); "
            "`projected_eigenvalues` will not be parsed."
        )
        return None

    with zopen(mulliken_path, "rt") as f:
        text = f.read()
    return _parse_mulliken_projected_eigenvalues(text, n_spins=n_spins, n_kpoints=n_kpoints, n_atoms=n_atoms)


_ATOM_PROJ_DOS_RE = re.compile(r"^atom_proj_dos_[A-Za-z]+(\d+)(_raw)?\.dat$")
"""
Matches FHI-aims ``atom_proj_dos_<Species><index>(_raw).dat`` filenames,
capturing the (1-indexed) atom index and whether it is the ``_raw`` variant.

Assumes species symbols contain only letters (standard element symbols),
matching all observed FHI-aims output; species names with trailing digits
would be ambiguous with the atom index and are not supported.
"""


def _find_atom_proj_dos_file(atom_proj_dos_dir: PathLike, atom_index: int, raw: bool) -> Path:
    """
    Locate the ``atom_proj_dos_<Species><atom_index>(_raw).dat`` file for
    ``atom_index`` (1-indexed, matching FHI-aims' ``geometry.in`` atom
    ordering) in ``atom_proj_dos_dir``.
    """
    atom_proj_dos_dir = Path(atom_proj_dos_dir)
    matches = [
        f
        for f in atom_proj_dos_dir.iterdir()
        if (match := _ATOM_PROJ_DOS_RE.match(f.name))
        and int(match.group(1)) == atom_index
        and bool(match.group(2)) == raw
    ]
    if not matches:
        raise FileNotFoundError(
            f"No `atom_proj_dos_<Species>{atom_index}{'_raw' if raw else ''}.dat` file found in "
            f"{atom_proj_dos_dir} (`output atom_proj_dos` must be set in `control.in`)."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple `atom_proj_dos` files found for atom index {atom_index} (raw={raw}) in "
            f"{atom_proj_dos_dir}: {matches}"
        )
    return matches[0]


def get_atom_projected_dos(atom_proj_dos_dir: PathLike, atom_index: int, raw: bool = True, **kwargs) -> pd.DataFrame:
    """
    Parse the ``atom_proj_dos_<Species><index>(_raw).dat`` file for a given
    atom (output by FHI-aims when ``output atom_proj_dos`` is set in
    ``control.in``; see ``AIMS_DefectSet.yaml``).

    A general-purpose atom-projected DOS reader (e.g. for plotting). Note
    that core-level-eigenvalue-based potential alignment (``get_core_level_
    eigenvalue``/``get_site_potentials``) no longer uses this function --
    the (broadened, binned) DOS gives only an approximate core-level energy
    via peak-finding, whereas ``Mulliken.out`` gives the exact eigenvalue
    directly (see ``get_core_level_eigenvalue``).

    FHI-aims writes two energy references per atom: the plain file is
    referenced to the chemical potential (Fermi level/VBM), while the
    ``_raw`` file is referenced to the internal zero (vacuum level for
    non-periodic systems, or the G=0 component of the long-range Hartree
    potential for periodic systems). The ``_raw`` reference is shared by
    both bulk and defect supercell calculations, so is the one used for
    potential alignment (``raw=True``, the default).

    Args:
        atom_proj_dos_dir (PathLike):
            Directory containing the ``atom_proj_dos_*.dat`` files (e.g. the
            ``aims_std``/``aims_gam`` calculation subfolder).
        atom_index (int):
            1-indexed atom number, matching the atom ordering in
            ``geometry.in`` (and thus the ``<index>`` in the
            ``atom_proj_dos_<Species><index>.dat`` filename).
        raw (bool):
            Whether to parse the ``_raw`` (internal-zero-referenced) or
            plain (chemical-potential-referenced) file. Default: ``True``.
        **kwargs:
            Additional keyword arguments (currently unused).

    Returns:
        pd.DataFrame: Columns ``"energy"`` (eV) and ``"total"``, plus one
        column per angular-momentum channel present in the file (``"l0"``
        for l=0/s, ``"l1"`` for l=1/p, etc).
    """
    dos_file = _find_atom_proj_dos_file(atom_proj_dos_dir, atom_index, raw=raw)
    dos = pd.read_csv(dos_file, comment="#", sep=r"\s+", header=None)
    n_l_channels = dos.shape[1] - 2
    dos.columns = ["energy", "total", *(f"l{l_num}" for l_num in range(n_l_channels))]
    return dos


def _parse_total_dos(dos_file: PathLike, n_spins: int) -> tuple[np.ndarray, dict[Spin, np.ndarray]]:
    """
    Parse a ``KS_DOS_total_raw.dat`` file to energies and (spin-channel-
    resolved) densities, for building a ``pymatgen`` ``Dos``.

    FHI-aims writes one density column for spin-unpolarised calculations, or
    two (spin-up, then spin-down) for collinear spin-polarised calculations
    (see the FHI-aims manual, ``output dos``), matching ``n_spins`` (from
    ``AimsStdout.header_summary["n_spins"]``).
    """
    dos_df = pd.read_csv(dos_file, comment="#", sep=r"\s+", header=None)
    energies = dos_df[0].to_numpy()
    spins = [Spin.up, Spin.down][:n_spins]
    densities = {spin: dos_df[spin_index + 1].to_numpy() for spin_index, spin in enumerate(spins)}
    return energies, densities


def get_fermi_dos(dos_path: PathLike) -> tuple[FermiDos, float, float]:
    """
    Create a ``pymatgen`` ``FermiDos`` object from the outputs of a bulk DOS
    calculation (an FHI-aims calculation directory containing ``aims.out``
    and the ``KS_DOS_total_raw.dat`` file written when ``output dos`` is set
    in ``control.in``), for calculating Fermi level positions and
    defect/carrier concentrations.

    Part of the ``doped.io`` backend protocol.

    Usually this is a static calculation of the `primitive` bulk cell, with
    denser `k`-point sampling than the defect supercell calculations
    (especially for materials with disperse band edges), to ensure an
    accurately-converged DOS and thus Fermi level. Consistent functional
    settings should be used for the bulk DOS and defect supercell
    calculations. See the |DOS Calculations| tips section.

    The ``_raw`` (internal-zero-referenced) DOS file is used, rather than
    the Fermi-level/VBM-referenced ``KS_DOS_total.dat``, for consistency with
    the ``vbm``/``cbm``/``efermi`` values read from ``aims.out`` (see
    ``get_band_edge_eigenvalues_from_aims_output``) -- for insulators, the
    zero-point shift applied to the non-``_raw`` file is not well-defined
    (per the FHI-aims manual).

    Args:
        dos_path (PathLike):
            Path to the FHI-aims bulk DOS calculation directory (containing
            ``aims.out(.gz)`` and ``KS_DOS_total_raw.dat``).

    Returns:
        tuple[FermiDos, float, float]:
            The ``FermiDos`` object, along with the VBM eigenvalue and band
            gap (in eV) from the DOS calculation -- used by ``doped`` to check
            consistency with the bulk supercell calculation.
    """
    aims_out_path, multiple = _get_output_files_and_check_if_multiple("aims.out", dos_path)
    if multiple:
        _multiple_files_warning(
            "aims.out", dos_path, aims_out_path, action=FILE_PARSING_ACTIONS["aims.out"], dir_type="bulk DOS"
        )
    aims_output = get_aims_output(aims_out_path)

    dos_file, multiple = _get_output_files_and_check_if_multiple(DOS_FILE, dos_path)
    if multiple:
        _multiple_files_warning(
            DOS_FILE, dos_path, dos_file, action=FILE_PARSING_ACTIONS[DOS_FILE], dir_type="bulk DOS"
        )

    energies, densities = _parse_total_dos(dos_file, n_spins=aims_output.header_summary["n_spins"])
    vbm, _cbm, band_gap = get_band_edge_eigenvalues_from_aims_output(aims_output)
    image = aims_output.get_image(-1)
    efermi = image.results["fermi_energy"]
    nelect = get_n_electrons_from_aims_output(aims_output)

    return (
        FermiDos(Dos(efermi, energies, densities), structure=image.geometry.structure, nelecs=nelect),
        vbm,
        band_gap,
    )


def get_n_electrons_from_aims_output(aims_output: AimsStdout) -> int:
    """
    Get the number of electrons used in the calculation.

    FHI-aims directly prints "Formal number of electrons (from input
    files)", which ``pyfhiaims`` already parses into
    ``AimsStdout.header_summary["n_electrons"]``. However, this printed value
    is computed from the (neutral) input geometry/species alone, *before*
    the ``charge`` keyword (if set in ``control.in``) is applied to
    renormalise the electron count -- so any explicit ``charge`` must be
    subtracted here to get the actual number of electrons in the
    calculation.
    """
    charge = float(aims_output.metadata.get("charge", 0))
    return int(aims_output.header_summary["n_electrons"] - charge)


def get_neutral_n_electrons(structure: Structure) -> int:
    """
    Get the number of electrons corresponding to a neutral charge state for
    ``structure``.

    Since FHI-aims is all-electron, this is just the sum of atomic numbers
    over the composition. Can reuse
    ``doped.utils.symmetry._num_electrons_from_charge_state(structure, 0)``
    directly.
    """
    from doped.utils.symmetry import \
        _num_electrons_from_charge_state  # avoid circular import (symmetry imports doped.core)

    return _num_electrons_from_charge_state(structure, 0)


def total_charge_from_aims_output(aims_output: AimsStdout) -> int:
    """
    Determine the total charge state of a system from its ``AimsStdout``.

    ``charge = get_neutral_n_electrons(structure) -
    get_n_electrons_from_aims_output(aims_output)``. This is exact, with no
    approximation or fallback logic needed.
    """
    structure = aims_output.get_image(-1).geometry.structure
    return get_neutral_n_electrons(structure) - get_n_electrons_from_aims_output(aims_output)


def get_magnetization_from_aims_output(aims_output: AimsStdout) -> float:
    """
    Get the total magnetization (``N_up - N_down``) of the system.

    FHI-aims directly prints the total spin ('N_up - N_down'), already
    parsed by ``pyfhiaims`` and exposed as
    ``AimsStdout.get_image(-1).results["magmom"]``. Direct read, not a
    reconstruction.
    """
    magmom = aims_output.get_image(-1).results.get("magmom")
    return 0.0 if magmom is None else float(magmom)


def get_band_edge_eigenvalues_from_aims_output(
    aims_output: AimsStdout,
) -> tuple[float | None, float | None, float | None]:
    """
    Get the (VBM, CBM, band gap) eigenvalues from an ``AimsStdout``.

    FHI-aims directly prints the "Highest occupied state (VBM)", "Lowest
    unoccupied state (CBM)" and overall "HOMO-LUMO gap" (already summed over
    k-points and spin channels) at the end of each SCF cycle, already parsed
    by ``pyfhiaims`` and exposed as ``AimsStdout.get_image(-1).results
    ["vbm"]``/``["cbm"]``/``["gap"]``. Direct read, not a reconstruction.
    All three are referenced to the internal zero (see
    ``get_atom_projected_dos``), consistent with ``efermi``.
    """
    results = aims_output.get_image(-1).results
    return results.get("vbm"), results.get("cbm"), results.get("gap")


def get_atomic_magnetic_moments_from_aims_output(aims_output: AimsStdout) -> np.ndarray:
    """
    Get the per-atom Mulliken spin moments (requires ``output mulliken`` in
    ``control.in``).

    Exposed as ``AimsStdout.get_image(-1).results["mulliken_spins"]``.
    Useful for spin-density sanity-checking on defect supercells.
    """
    return np.array(aims_output.get_image(-1).results["mulliken_spins"])


def spin_degeneracy_from_aims_output(aims_output: AimsStdout, charge_state: int | None = None) -> int:
    """
    Get the spin degeneracy (multiplicity, ``2S + 1``) of the system.

    Uses ``get_magnetization_from_aims_output`` for the total magnetization.
    If ``charge_state`` is ``None``, the electron count for parity-checking
    comes from ``get_n_electrons_from_aims_output``, else from
    ``doped.utils.symmetry._num_electrons_from_charge_state``.
    """
    from doped.utils.symmetry import (  # avoid circular import (symmetry imports doped.core)
        _num_electrons_from_charge_state,
        _spin_degeneracy_from_num_electrons_and_magnetization)

    if charge_state is None:
        num_electrons = get_n_electrons_from_aims_output(aims_output)
    else:
        structure = aims_output.get_image(-1).geometry.structure
        num_electrons = _num_electrons_from_charge_state(structure, charge_state)

    magnetization = get_magnetization_from_aims_output(aims_output)
    return _spin_degeneracy_from_num_electrons_and_magnetization(int(num_electrons), magnetization)


def get_mulliken_charges_from_aims_output(aims_output: AimsStdout) -> np.ndarray:
    """
    Get the per-atom Mulliken charges (requires ``output mulliken``).

    Exposed as ``AimsStdout.get_image(-1).results["mulliken_charges"]``.
    """
    return np.array(aims_output.get_image(-1).results["mulliken_charges"])


def get_hirshfeld_charges_from_aims_output(aims_output: AimsStdout) -> np.ndarray:
    """
    Get the per-atom Hirshfeld charges (requires ``output hirshfeld``).

    Exposed as ``AimsStdout.get_image(-1).results["hirshfeld_charges"]``. A
    cheaper (but less rigorous) potential-alignment reference than
    core-level shifts (``get_core_level_shift``), and doesn't require a
    separate ``atom_proj_dos`` output file.
    """
    return np.array(aims_output.get_image(-1).results["hirshfeld_charges"])


_L_LETTER_TO_INT = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5}


def _l_from_core_level(core_level: str) -> int:
    """
    Get the angular momentum quantum number corresponding to ``core_level``
    (e.g. ``"s"``, ``"1s"``, ``"2p"`` -> 0, 0, 1 respectively).

    ``atom_proj_dos`` files only resolve the DOS by angular momentum, not by
    principal quantum number, so only the trailing letter of ``core_level``
    is used; any leading digit is ignored.
    """
    letter = core_level.strip()[-1].lower()
    try:
        return _L_LETTER_TO_INT[letter]
    except KeyError:
        raise ValueError(
            f"Unrecognised angular-momentum letter '{letter}' in `core_level='{core_level}'` -- "
            f"expected one of {sorted(_L_LETTER_TO_INT)}."
        ) from None


def _mulliken_n_orbitals(text: str) -> int:
    """
    Get the number of `l`-resolved orbital-angular-momentum columns in a
    ``Mulliken.out`` file, from its column header line (``State eigenvalue
    occ.number total l=0 l=1 ...``).
    """
    header_match = _MULLIKEN_HEADER_RE.search(text)
    if header_match is None:
        raise ValueError(
            "Could not find the Mulliken-analysis column header (`State eigenvalue occ.number "
            "total l=0 ...`) in this `Mulliken.out` file."
        )
    return len(re.findall(r"l=\d+", header_match.group(1)))


def _iter_mulliken_atom_blocks(text: str) -> Iterator[tuple[int, str]]:
    """
    Split the text content of a ``Mulliken.out`` file into per-atom blocks.

    Yields ``(atom_index, block_text)`` pairs (1-indexed, matching the
    ``geometry.in`` atom ordering), where ``block_text`` spans from just
    after each ``Atom number <N>:`` header to the start of the next (or the
    end of the file) -- i.e. covering all spin channels and `k`-points
    parsed for that atom.
    """
    matches = list(_MULLIKEN_ATOM_HEADER_RE.finditer(text))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        yield int(match.group(1)), text[match.end() : end]


def _core_level_eigenvalue_from_mulliken_block(
    block: str, l_num: int, min_population: float = 0.5, energy_tol: float = 1e-2
) -> float:
    r"""
    Get the core-level eigenvalue for a single atom from its ``Mulliken.out``
    block (see :func:`_iter_mulliken_atom_blocks`), in the angular-momentum
    channel ``l_num``.

    FHI-aims does not directly print core-state eigenvalues, but
    ``Mulliken.out`` gives the exact (unbroadened) Kohn-Sham eigenvalue of
    every single-particle state, decomposed by how much of that state's
    charge density is localised on each atom (per orbital angular
    momentum). A core state is (by definition) essentially perfectly
    localised on its own atom, so is identified here as the lowest-energy
    (most negative) `k`-point-weighted cluster of near-degenerate states
    whose summed Mulliken population (in the ``l_num`` channel, on this
    atom) reaches ``min_population`` -- i.e. this atom's own core orbital,
    however it happens to be numerically distributed across the (otherwise
    arbitrary) eigenvectors spanning the degenerate subspace shared with
    chemically-equivalent atoms elsewhere in the supercell (whose core
    levels are exactly degenerate with this atom's, as core states do not
    hybridise/disperse).

    Args:
        block (str):
            The text block for a single atom, as yielded by
            :func:`_iter_mulliken_atom_blocks`.
        l_num (int):
            Angular momentum quantum number to search (e.g. 0 for s; see
            :func:`_l_from_core_level`).
        min_population (float):
            Minimum `k`-point-weighted summed Mulliken population (in the
            ``l_num`` channel, on this atom) for a cluster of near-
            degenerate states to be identified as this atom's own core
            level. Default: ``0.5``.
        energy_tol (float):
            Energy tolerance (eV) for grouping states into a cluster of
            near-degenerate (dispersionless, core-like) states. Default:
            ``1e-2``.

    Returns:
        float: The core-level eigenvalue (eV), referenced to the internal
        zero (vacuum level / G=0 Hartree potential component) -- the same
        reference as the raw Kohn-Sham eigenvalues printed elsewhere in
        ``aims.out``.
    """
    kpoint_weights = [float(weight) for weight in _MULLIKEN_KPOINT_WEIGHT_RE.findall(block)]
    kpoint_starts = [match.end() for match in _MULLIKEN_KPOINT_WEIGHT_RE.finditer(block)]
    if not kpoint_starts:  # unexpected format; fall back to treating the whole block as weight = 1
        kpoint_weights, kpoint_starts = [1.0], [0]

    eigenvalues = []
    weighted_populations = []
    for i, (weight, start) in enumerate(zip(kpoint_weights, kpoint_starts)):
        end = kpoint_starts[i + 1] if i + 1 < len(kpoint_starts) else len(block)
        for eigenvalue_str, tail in _MULLIKEN_EIGENVALUE_ROW_RE.findall(block[start:end]):
            eigenvalues.append(float(eigenvalue_str))
            weighted_populations.append(weight * float(tail.split()[l_num]))

    if not eigenvalues:
        raise ValueError("No Mulliken-analysis rows found in this `Mulliken.out` atom block.")

    sort_order = np.argsort(eigenvalues)
    sorted_eigenvalues = np.array(eigenvalues)[sort_order]
    sorted_populations = np.array(weighted_populations)[sort_order]

    cluster_bounds = np.flatnonzero(np.diff(sorted_eigenvalues) > energy_tol) + 1
    for cluster_eigenvalues, cluster_populations in zip(
        np.split(sorted_eigenvalues, cluster_bounds), np.split(sorted_populations, cluster_bounds)
    ):
        if cluster_populations.sum() >= min_population:
            return float(np.mean(cluster_eigenvalues))

    raise ValueError(
        f"No resolvable core-level cluster found with summed (`k`-point-weighted) Mulliken "
        f"population >= `min_population` ({min_population}) in the l={l_num} channel; try lowering "
        f"`min_population`, or check that `core_level` is appropriate for this atom."
    )


def get_core_level_eigenvalue(
    path: PathLike,
    atom_index: int,
    core_level: str = "s",
    min_population: float = 0.5,
) -> float:
    r"""
    Get the core-level eigenvalue for a given atom in a single FHI-aims
    calculation (bulk or defect supercell), for use in potential alignment
    (the FHI-aims analog of VASP's atomic-site potentials from ``OUTCAR``;
    see ``get_site_potentials``).

    Per the FHI-aims manual (Section 4.11, "Formation energies of charged
    defects"), potential alignment for charged-defect formation energies
    should align on the shift in core-state eigenvalues of an atom far from
    the defect, between the defect and (equivalent) bulk calculations, since
    FHI-aims is all-electron and so has no averaged core potential to align
    on instead. As FHI-aims does not directly print core-state eigenvalues,
    this is obtained from ``Mulliken.out`` (written when ``output mulliken``
    is set in ``control.in``), by identifying the exact (unbroadened)
    eigenvalue of this atom's own localised core state in the requested
    ``core_level`` angular-momentum channel (see ``_l_from_core_level`` --
    ``Mulliken.out`` only resolves states by angular momentum, not
    principal quantum number) -- see
    :func:`_core_level_eigenvalue_from_mulliken_block` for the precise
    localisation criterion. This directly reads exact eigenvalues/Mulliken
    weights rather than locating a peak in the (broadened, binned)
    atom-projected density of states, avoiding any energy-window/
    broadening/binning artefacts or peak-detection heuristics.

    Note that no VBM referencing is applied here, unlike the naive
    alignment formula given in the FHI-aims manual (``core_level_shift =
    (defect_core_eigenvalue - defect_VBM) - (bulk_core_eigenvalue -
    bulk_VBM)``); the returned eigenvalue is on the internal-zero reference
    (shared by ``Mulliken.out`` and the raw Kohn-Sham eigenvalues printed
    elsewhere in ``aims.out``), which is common to bulk and defect
    supercell calculations (unlike the VBM, which shifts with charge
    state/supercell), so the defect-bulk difference computed generically in
    ``doped.corrections`` already gives the correct potential shift without
    it.

    Args:
        path (PathLike):
            Path to the FHI-aims calculation directory containing the
            ``Mulliken.out`` file for this calculation (e.g. the
            ``aims_std``/``aims_gam`` calculation subfolder).
        atom_index (int):
            1-indexed atom number, matching the atom ordering in
            ``geometry.in``.
        core_level (str):
            Angular-momentum channel to search, given by its trailing
            letter (e.g. ``"s"``, ``"1s"``, ``"2p"``). Default: ``"s"``.
        min_population (float):
            Minimum `k`-point-weighted summed Mulliken population (in the
            requested channel, on this atom) for a cluster of near-
            degenerate states to be identified as this atom's own core
            level (see :func:`_core_level_eigenvalue_from_mulliken_block`).
            Default: ``0.5``.

    Returns:
        float: The core-level eigenvalue (eV), referenced to the internal
        zero (vacuum level / G=0 Hartree potential component).
    """
    mulliken_path = find_archived_fname(str(Path(path) / MULLIKEN_FILE), raise_error=False)
    if mulliken_path is None:
        raise FileNotFoundError(
            f"No `{MULLIKEN_FILE}` file found in {path}; this is required to compute core-level "
            f"eigenvalues for potential alignment with FHI-aims (`output mulliken` must be set in "
            f"`control.in`)."
        )
    with zopen(mulliken_path, "rt") as f:
        text = f.read()

    l_num = _l_from_core_level(core_level)
    n_orbitals = _mulliken_n_orbitals(text)
    if l_num >= n_orbitals:
        raise ValueError(
            f"Angular momentum channel l={l_num} (from `core_level='{core_level}'`) not present in "
            f"this `Mulliken.out` file; only l=0..{n_orbitals - 1} available."
        )

    for index, block in _iter_mulliken_atom_blocks(text):
        if index == atom_index:
            return _core_level_eigenvalue_from_mulliken_block(block, l_num, min_population=min_population)

    raise ValueError(f"No `Atom number {atom_index}:` block found in {mulliken_path}.")


SITE_POTENTIALS_FILE = MULLIKEN_FILE
"""
Filename identifying the (FHI-aims) Mulliken-decomposed eigenvalue output,
used generically by ``doped.parsing`` to check for the presence of eFNV
charge-correction data, and in informative warning/error messages.

Part of the ``doped.io`` backend protocol.
"""


def get_site_potentials(
    path: PathLike,
    dir_type: str = "bulk",
    quiet: bool = False,
    outputs: CalculationOutputs | None = None,
    total_energy: list | float | None = None,
    core_level: str = "s",
    min_population: float = 0.5,
    **kwargs,
) -> np.ndarray:
    """
    Get the atomic-site electrostatic potentials for the FHI-aims
    calculation in ``path``, needed for Kumagai (eFNV) finite-size charge
    corrections.

    FHI-aims is an all-electron code with no averaged core potential to
    align on directly, so the site potentials are instead obtained from the
    atomic core-level eigenvalues, read directly from ``Mulliken.out`` (see
    ``get_core_level_eigenvalue`` and the FHI-aims manual, Section 4.11).
    The core eigenvalues are on the internal-zero reference, which is
    common to both the bulk and defect supercell calculations (unlike,
    e.g., the VBM, which shifts with charge state/supercell -- no VBM
    referencing is used here). As with the analogous VASP function (``-1 *``
    the ``OUTCAR`` core potentials), the returned potentials are the
    negative of the core eigenvalues, so that ``defect_site_potentials -
    bulk_site_potentials`` (computed generically in ``doped.corrections``)
    has the correct sign for the eFNV correction.

    ``path`` should be the exact calculation directory containing the
    ``Mulliken.out`` file (e.g. the ``aims_std``/``aims_gam`` subfolder),
    not (necessarily) its parent.

    Part of the ``doped.io`` backend protocol.

    Args:
        path (PathLike):
            Path to the FHI-aims calculation directory for which to compute
            the atomic-site potentials.
        dir_type (str):
            Type of directory being parsed (``"bulk"`` or ``"defect"``), for
            informative warnings/errors. Default: ``"bulk"``.
        quiet (bool):
            Currently unused for FHI-aims (accepted to match the generic
            ``doped.io`` backend protocol).
        outputs (CalculationOutputs):
            Parsed calculation outputs, if already available; used to get
            the number of atoms directly from ``outputs.structure`` rather
            than inferring it from the number of ``Atom number`` blocks
            found in ``Mulliken.out``.
        total_energy (list | float):
            Not currently used for FHI-aims (accepted to match the generic
            ``doped.io`` backend protocol).
        core_level (str):
            Angular-momentum channel to search for each atom's core level
            (see ``get_core_level_eigenvalue``). Default: ``"s"``.
        min_population (float):
            Minimum `k`-point-weighted summed Mulliken population for a
            cluster of near-degenerate states to be identified as an atom's
            own core level (see
            ``_core_level_eigenvalue_from_mulliken_block``). Default:
            ``0.5``.
        **kwargs:
            Additional keyword arguments (currently unused).

    Returns:
        np.ndarray: The atomic-site electrostatic potentials (in eV), one
        per site, ordered to match the sites of the corresponding structure.
    """
    path = Path(path)
    mulliken_path = find_archived_fname(str(path / MULLIKEN_FILE), raise_error=False)
    if mulliken_path is None:
        raise FileNotFoundError(
            f"No `{MULLIKEN_FILE}` file found in {dir_type} directory {path}; this is required to "
            f"compute atomic-site potentials for the eFNV charge correction with FHI-aims (`output "
            f"mulliken` must be set in `control.in`)."
        )
    with zopen(mulliken_path, "rt") as f:
        text = f.read()

    l_num = _l_from_core_level(core_level)
    n_orbitals = _mulliken_n_orbitals(text)
    if l_num >= n_orbitals:
        raise ValueError(
            f"Angular momentum channel l={l_num} (from `core_level='{core_level}'`) not present in "
            f"the `{MULLIKEN_FILE}` file in {dir_type} directory {path}; only l=0..{n_orbitals - 1} "
            f"available."
        )

    blocks = dict(_iter_mulliken_atom_blocks(text))
    n_atoms = len(outputs.structure) if outputs is not None and outputs.structure is not None else len(blocks)

    return np.array(
        [
            -1
            * _core_level_eigenvalue_from_mulliken_block(
                blocks[atom_index], l_num, min_population=min_population
            )
            for atom_index in range(1, n_atoms + 1)
        ]
    )


HARTREE_TO_EV = Hartree  # 1 Hartree in eV (``ase.units.Hartree``)

PLANAR_POTENTIAL_CUBE_FILE = "hartree_potential"
"""
Substring identifying the FHI-aims ``hartree_potential`` cube-file output, used generically by
``doped.parsing`` to check for the presence of FNV charge-correction data, and in informative
warning/error messages.

Part of the ``doped.io`` backend protocol.
"""


def get_hartree_potential_cube(path: PathLike, dir_type: str = "bulk") -> dict:
    r"""
    Parse the FHI-aims ``hartree_potential`` cube file for the calculation in
    ``path``, giving the full-electrostatic-potential grid, needed for the
    FNV (Freysoldt) finite-size charge correction (see
    ``get_planar_averaged_potentials``).

    Locates the ``hartree_potential*.cube`` file output by FHI-aims when
    ``output cube hartree_potential`` is set in ``control.in`` (requested by
    default in ``doped``-generated ``control.in`` files; see
    ``doped.io.aims.inputs._planar_potential_cube``).

    Unlike the standard Gaussian cube-file format (which FHI-aims' cube
    output otherwise follows), FHI-aims writes the header coordinates
    (origin, grid vectors, atom positions) in Angstrom rather than Bohr (see
    the FHI-aims manual, Section 4.5, "Visualizing charge densities and
    orbitals": "Although these files are written by default in Å, some
    programs (including jmol), read them in atomic units (bohr) by
    default."). Generic cube-file readers (e.g. ``ase.io.cube``) assume the
    standard Bohr convention and would silently mis-scale an FHI-aims cube
    file's header coordinates if used directly, so the header is first
    converted to the standard Bohr convention (see ``doped.io.aims.utils.
    cube_header_angstrom_to_bohr``), then parsed with ``ase.io.cube.
    read_cube`` -- giving the *full* parsed cube (atoms, 3D data grid,
    origin, spacing), for possible future use beyond the planar average
    computed in ``get_planar_averaged_potentials`` (e.g. visualisation, or
    alternative correction schemes).

    Note that the sign/absolute-reference convention of FHI-aims'
    ``hartree_potential`` cube output, relative to that of VASP's ``LOCPOT``
    (which the downstream ``pymatgen-analysis-defects`` Freysoldt correction
    code was written against), has not yet been empirically checked against
    a real defect/bulk calculation pair -- treat FNV corrections computed
    from this with some caution until verified.

    Part of the ``doped.io`` backend protocol.

    Args:
        path (PathLike):
            Path to the FHI-aims calculation directory containing the
            ``hartree_potential*.cube`` file.
        dir_type (str):
            Type of directory being parsed (``"bulk"`` or ``"defect"``), for
            informative warnings. Default: ``"bulk"``.

    Returns:
        dict: As returned by ``ase.io.cube.read_cube`` (keys ``"atoms"``,
        ``"data"``, ``"origin"``, ``"spacing"``, ``"labels"``, ``"datas"``),
        with ``"data"``/``"datas"`` converted from Hartree to eV.
        ``"origin"``/``"spacing"``/``"atoms"`` are in Angstrom, as returned
        by ``ase`` (the Bohr-to-Angstrom conversion cancels out the
        Angstrom-to-Bohr conversion applied beforehand).
    """
    cube_path, multiple = _get_output_files_and_check_if_multiple(
        f"{PLANAR_POTENTIAL_CUBE_FILE}.cube", path, search_patterns=[PLANAR_POTENTIAL_CUBE_FILE]
    )
    if multiple:
        _multiple_files_warning(
            PLANAR_POTENTIAL_CUBE_FILE,
            path,
            cube_path,
            action=FILE_PARSING_ACTIONS[PLANAR_POTENTIAL_CUBE_FILE],
            dir_type=dir_type,
        )
    if not Path(cube_path).exists():
        raise FileNotFoundError(
            f"No `{PLANAR_POTENTIAL_CUBE_FILE}*.cube` file found in {dir_type} directory {path}; "
            f"this is required to compute planar-averaged potentials for the FNV charge correction "
            f"with FHI-aims (`output cube hartree_potential` must be set in `control.in`)."
        )

    with open(cube_path) as f:
        cube_text = f.read()

    dct = read_cube(io.StringIO(cube_header_angstrom_to_bohr(cube_text)), read_data=True)
    dct["data"] = dct["data"] * HARTREE_TO_EV
    dct["datas"] = dct["datas"] * HARTREE_TO_EV
    return dct


def get_planar_averaged_potentials(path: PathLike, dir_type: str = "bulk") -> dict[int, np.ndarray]:
    r"""
    Get the planar-averaged electrostatic potential along each lattice
    vector for the FHI-aims calculation in ``path``, needed for the FNV
    (Freysoldt) finite-size charge correction.

    Averages the 3D grid from :func:`get_hartree_potential_cube` over the
    two dimensions perpendicular to each grid axis in turn. As that cube
    grid is generated with its edges set explicitly proportional to the
    structure's lattice vectors (rather than FHI-aims' internal default,
    which is Cartesian-axis-aligned), grid axis ``i`` corresponds directly
    to lattice vector ``i`` -- so this is the same "planar average along a
    lattice vector" quantity as ``pymatgen``'s ``Locpot.
    get_average_along_axis`` (used for the analogous VASP FNV correction),
    including for non-orthogonal cells.

    Part of the ``doped.io`` backend protocol.

    Args:
        path (PathLike):
            Path to the FHI-aims calculation directory containing the
            ``hartree_potential*.cube`` file.
        dir_type (str):
            Type of directory being parsed (``"bulk"`` or ``"defect"``), for
            informative warnings. Default: ``"bulk"``.

    Returns:
        dict[int, np.ndarray]: ``{axis index: 1D array}`` (in eV), for axis
        in ``[0, 1, 2]`` (matching the ``a``, ``b``, ``c`` lattice vectors).
    """
    return _planar_average_from_cube(get_hartree_potential_cube(path, dir_type=dir_type))


def _planar_average_from_cube(cube: dict) -> dict[int, np.ndarray]:
    """
    Average the 3D ``cube["data"]`` grid (as parsed by
    ``get_hartree_potential_cube``) over the two dimensions perpendicular to
    each grid axis in turn.
    """
    data = cube["data"]
    return {axis: data.mean(axis=tuple(i for i in range(3) if i != axis)) for axis in range(3)}

    data = _read_hartree_potential_cube(cube_path)
    return {axis: data.mean(axis=tuple(i for i in range(3) if i != axis)) for axis in range(3)}
