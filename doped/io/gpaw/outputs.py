"""
Parsing of GPAW defect / bulk supercell calculation outputs.
"""

import contextlib
import itertools
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core.entries import ComputedStructureEntry
from pymatgen.core.structure import Structure
from pymatgen.electronic_structure.core import Spin
from pymatgen.electronic_structure.dos import Dos, FermiDos
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.util.typing import PathLike

from doped.io import utils as _io_utils
from doped.io.gpaw.soc import SOC_FILENAME, _read_soc_outputs
from doped.io.outputs import CalculationOutputs

_GPAW_OUTPUT_PRIORITY = (
    SOC_FILENAME,
    "relaxed.gpw",
    "singlepoint.gpw",
    "final.gpw",
)

SUBFOLDER_PRIORITY = ["gpaw_soc", "singlepoint", "final", "relax", "gpaw_std", "gpaw_gam"]
"""
Priority order for staged GPAW relaxation outputs, using the full-k result
before its Gamma-only pre-relaxation.

Legacy calculations without stage subfolders retain their existing file
selection.
"""


def _find_gpaw_output(
    output_path: str | os.PathLike,
    subfolder: str | os.PathLike | None = None,
) -> str:
    """
    Find a GPAW restart file in a calculation directory.

    When ``subfolder`` is ``None``, recognised stage folders with restart
    files are searched first, in :data:`SUBFOLDER_PRIORITY` order. Set
    ``subfolder="."`` to restrict selection to files in the given directory.
    If multiple restart files are present, standard relaxation, single-point,
    and final-state filenames are preferred in that order.
    """
    calc_path = Path(output_path)
    if calc_path.is_file():
        if calc_path.name.lower().endswith(".gpw") or calc_path.name == SOC_FILENAME:
            return str(calc_path)
        raise ValueError(f"GPAW output must be a '.gpw' file: {calc_path}")

    if subfolder is not None and subfolder != ".":
        calc_path /= Path(subfolder)

    if not calc_path.is_dir():
        raise FileNotFoundError(f"GPAW calculation directory not found: {calc_path}")

    if subfolder is None:
        subfolders = {path.name.lower(): path for path in calc_path.iterdir() if path.is_dir()}
        for name in SUBFOLDER_PRIORITY:
            stage = subfolders.get(name)
            if stage is not None:
                with contextlib.suppress(FileNotFoundError):
                    return _find_gpaw_output(stage)

    gpw_files = [
        path
        for path in calc_path.iterdir()
        if path.is_file() and (path.name.lower().endswith(".gpw") or path.name == SOC_FILENAME)
    ]
    files_by_name = {path.name.lower(): path for path in gpw_files}
    for preferred_name in _GPAW_OUTPUT_PRIORITY:
        if preferred_name in files_by_name:
            return str(files_by_name[preferred_name])

    if len(gpw_files) == 1:
        return str(gpw_files[0])
    if not gpw_files:
        raise FileNotFoundError(f"No '.gpw' file found in: {calc_path}")

    filenames = ", ".join(sorted(path.name for path in gpw_files))
    raise ValueError(
        f"Multiple GPAW output files found in {calc_path}, with no preferred filename: {filenames}"
    )


@contextlib.contextmanager
def _open_gpaw_restart(gpw_file: PathLike, **kwargs):
    """
    Load a ``GPAW`` calculator from the ``gpw_file`` restart file, as a context
    manager which closes it and detaches it from its ``Atoms`` on exit.

    Raises a ``ValueError`` if the file holds no stored results (e.g. from an
    unconverged calculation), and a ``NotImplementedError`` for calculations
    with an explicit jellium ``background_charge``.

    Args:
        gpw_file (PathLike):
            Path to the ``GPAW`` ``.gpw`` restart file.
        **kwargs:
            Passed to ``GPAW()`` (e.g. ``txt=None``).

    Yields:
        GPAW:
            The ``GPAW`` calculator.
    """
    from ase.io.ulm import open as ulm_open
    from gpaw import GPAW

    # the electrons compensated by an explicit jellium are in neither the ``charge`` parameter nor GPAW's
    # electron count, so would be parsed as a neutral cell (if/when GPAW can re-read these restart files):
    with ulm_open(gpw_file) as reader:
        background_charge = reader.parameters.asdict().get("background_charge")
    if background_charge:
        raise NotImplementedError(
            f"{gpw_file} is from a calculation with an explicit jellium `background_charge` "
            f"({background_charge}), which is not supported by `doped` (it is not included in the GPAW "
            f"`charge` parameter, from which the charge state is determined). Use the `charge` parameter "
            f"instead (with the opposite sign), which is equivalent for a uniform jellium."
        )

    calc = GPAW(gpw_file, **kwargs)
    try:
        # (not ``calculation_required()``, which is always True for restarts with ``external`` potentials)
        if "energy" not in calc.results:
            raise ValueError(
                f"{gpw_file} holds no stored results (e.g. from an unconverged or unfinished calculation)"
            )
        yield calc
    finally:
        if hasattr(calc, "close"):  # (only the legacy GPAW calculator, e.g. with external potentials)
            calc.close()
        if getattr(calc, "atoms", None) is not None:  # break the ``Atoms`` <-> calculator reference
            calc.atoms.calc = None


def _check_non_collinear_occupations(gpw_file: PathLike, collinear: bool) -> None:
    """
    Raise a ``NotImplementedError`` for non-collinear calculations written by
    the legacy ``GPAW`` calculator (``.gpw`` format version < 4; e.g. with GPAW
    < 26.7, ``external`` potentials or ``legacy_gpaw=True``), for which
    incorrect (halved) band occupations are stored.
    """
    from ase.io.ulm import open as ulm_open

    if collinear:
        return
    with ulm_open(gpw_file) as reader:
        if reader.version >= 4:
            return
    raise NotImplementedError(
        f"{gpw_file} is a non-collinear calculation written by the legacy GPAW calculator (e.g. with GPAW "
        f"< 26.7, or `external` potentials), for which GPAW stores incorrect band occupations, so is not "
        f"supported. Re-run its final single point with GPAW >= 26.7 (without `external` potentials or "
        f"`legacy_gpaw=True`)."
    )


def _get_gpaw_parameters(calc) -> dict:
    """
    Get the parameters of a ``GPAW`` calculator as a ``dict``.

    These are only the explicitly-set values, except for the legacy ``GPAW``
    calculator (which ``GPAW`` uses e.g. for calculations with ``external``
    potentials), where they also include the defaults.
    """
    return calc.parameters.todict() if hasattr(calc.parameters, "todict") else dict(calc.parameters)


def _get_site_potentials_from_calc(calc, electrostatic_potential=None) -> np.ndarray:
    """
    Get the atom-centred electrostatic site potentials from a ``GPAW``
    calculator.

    ``GPAW``'s ``get_atomic_electrostatic_potentials()`` integrates the pseudo
    Hartree potential against each atom's L=0 compensation-charge shape
    function, which is the direct analogue of the average electrostatic
    potential at the core reported by ``VASP`` in the ``OUTCAR``. It is negated
    here to match the sign convention used by ``doped``/``pydefect`` for eFNV
    (Kumagai-Oba) corrections.

    Args:
        calc (GPAW): ``GPAW`` calculator object.
        electrostatic_potential (ElectrostaticPotential):
            The already-evaluated ``calc.dft.electrostatic_potential()``, to
            avoid ``GPAW`` re-evaluating it here. Default is ``None``.

    Returns:
        np.ndarray: Atomic site potentials (in eV), one per atom.
    """
    if calc.old:  # legacy ``GPAW`` calculator
        return -1.0 * np.array(calc.get_atomic_electrostatic_potentials())

    from ase.units import Ha

    if electrostatic_potential is None:
        electrostatic_potential = calc.dft.electrostatic_potential()

    # as in ``get_atomic_electrostatic_potentials()``, but with the L=0 coefficient of each atom:
    W_aL = electrostatic_potential.W_aL.gather(broadcast=True)
    return -1.0 * np.array([W_aL[atom][0] for atom in range(len(calc.atoms))]) * (Ha / (4 * np.pi) ** 0.5)


def _structure_from_calc(calc) -> Structure:
    """
    Get the calculation structure from a ``GPAW`` calculator, as a ``pymatgen``
    ``Structure``.

    The ``ase`` ``Atoms`` returned by ``GPAW`` still hold the live calculator,
    and a ``Structure`` converted from them keeps a reference to it -- making
    the ``Structure`` (and any ``DefectEntry`` built from it) unpicklable
    (breaking multiprocessed parsing and ``copy.deepcopy``). The calculator is
    therefore detached before converting, and the final magnetic moments
    re-attached as a site property.

    Args:
        calc (Calculator):
            ``GPAW`` calculator object, or ``ase`` single-point calculator with
            the results read from a ``.gpw`` file.

    Returns:
        Structure: The calculation structure.
    """
    atoms = calc.get_atoms().copy()  # ``copy()`` drops the attached calculator
    atoms.calc = None
    structure = AseAtomsAdaptor.get_structure(atoms)
    with contextlib.suppress(Exception):  # not available for non-spin-polarised calculations
        structure.add_site_property("final_magmom", list(calc.get_magnetic_moments()))

    return structure


def _get_band_edges(
    eigenvalues: dict[Spin, np.ndarray], kpoint_weights: np.ndarray, efermi: float
) -> tuple[float | None, float | None, float | None]:
    """
    Get ``(band_gap, cbm, vbm)`` (in eV) by filling the lowest bands of each
    spin channel, with the number of filled bands given by its `k`-point-
    weighted occupation sum, so that the band edges do not depend on the
    occupation smearing (which gives non-integer band-edge occupations in
    narrow-gap semiconductors).

    Fractional band filling, or overlapping (or near-degenerate, within 10 meV)
    band edges, i.e. metals, give a zero band gap with both band edges at
    ``efermi``, while ``None`` values are returned if a spin channel has no
    unoccupied bands (too few bands calculated to determine the conduction band
    minimum).

    Args:
        eigenvalues (dict[Spin, np.ndarray]):
            Band energies and raw occupations (in [0, 1], without spin
            degeneracy or `k`-point weights) as ``{spin: array}``, with array
            shape ``(nkpoints, nbands, 2)``.
        kpoint_weights (np.ndarray):
            Weights of the (irreducible) `k`-points.
        efermi (float):
            Fermi level in eV, used as both band edges for metals.

    Returns:
        tuple[float | None, float | None, float | None]:
            ``(band_gap, cbm, vbm)`` in eV.
    """
    weights = np.asarray(kpoint_weights) / np.sum(kpoint_weights)
    vbm, cbm = -np.inf, np.inf
    for eig_occs in eigenvalues.values():
        energies, occupations = eig_occs[..., 0], eig_occs[..., 1]
        n_filled = weights @ occupations.sum(axis=1)  # number of filled bands in this spin channel
        n_bands = int(np.rint(n_filled))
        if abs(n_filled - n_bands) > 0.1:  # fractional band filling: metal
            return 0.0, float(efermi), float(efermi)
        if n_bands == energies.shape[1]:  # no unoccupied bands calculated in this spin channel
            return None, None, None
        if n_bands:  # (a spin channel may hold no electrons)
            vbm = max(vbm, energies[:, n_bands - 1].max())
        cbm = min(cbm, energies[:, n_bands].min())

    if cbm - vbm < 1e-2:  # overlapping or (near-)degenerate band edges: metal
        return 0.0, float(efermi), float(efermi)
    return float(cbm - vbm), float(cbm), float(vbm)


def _get_eigenvalues(calc, **kwargs) -> dict[Spin, np.ndarray]:
    """
    Get the band energies and raw occupations (in [0, 1], without spin
    degeneracy or `k`-point weights) from a ``GPAW`` calculator (with
    ``raw=True`` in ``kwargs``) or an ``ase`` single-point calculator read from
    a ``.gpw`` file (which stores raw occupations), as ``{spin: array}`` with
    array shape ``(nkpoints, nbands, 2)``, as ``pymatgen`` expects.
    """
    return {
        spin: np.array(
            [
                np.stack(
                    [
                        calc.get_eigenvalues(kpt=kpt, spin=spin_index),
                        calc.get_occupation_numbers(kpt=kpt, spin=spin_index, **kwargs),
                    ],
                    axis=-1,
                )
                for kpt in range(len(calc.get_ibz_k_points()))
            ]
        )
        for spin_index, spin in enumerate((Spin.up, Spin.down)[: calc.get_number_of_spins()])
    }


def _get_projected_eigenvalues(
    gpw_file: PathLike, calc, eigenvalues: dict[Spin, np.ndarray]
) -> dict[Spin, np.ndarray]:
    """
    Map stored PAW projections to orbital weights per spin, k-point, band and
    atom.

    The weight of projector ``i`` is ``Re[conj(P_i) * sum_j N0_ij P_j]``, with
    ``N0`` (``setup.N0_p``) the overlaps of the all-electron partial waves
    within the PAW augmentation sphere, as used by ``GPAW`` for local magnetic
    moments. These are summed over the radial channels of each harmonic, which
    for each angular momentum are in the same order as ``pymatgen`` (e.g. py,
    pz, px). For non-collinear calculations (e.g. with spin-orbit coupling),
    the weights of the two spinor components of each band are summed.

    Atoms with non-PAW setups (e.g. ``HGH`` pseudopotentials) have no partial
    waves, so their weights are instead the squared projections onto their
    pseudopotential projector functions (as in ``GPAW``'s projected DOS), with
    a warning.
    """
    from ase.io.ulm import open as ulm_open
    from gpaw.utilities import unpack_hermitian

    with ulm_open(gpw_file) as reader:
        try:
            coefficients = reader.wave_functions.projections
        except AttributeError as exc:
            raise ValueError(
                f"{gpw_file} has no stored PAW projections, as required for eigenvalue analysis (was it "
                f"written with `include_projections=False`?)."
            ) from exc

    setups = [calc.setups[a] for a in range(len(calc.atoms))]
    nkpoints, nbands = next(iter(eigenvalues.values())).shape[:2]
    collinear_shape = (len(eigenvalues), nkpoints, nbands, sum(setup.ni for setup in setups))
    non_collinear_shape = (nkpoints, nbands, 2, collinear_shape[-1])  # (2 spinor components, no spin axis)
    if coefficients.shape == collinear_shape:  # -> (spin, k-point, band, spinor component, projector):
        coefficients = coefficients[:, :, :, None]
    elif coefficients.shape == non_collinear_shape:
        coefficients = coefficients[None]
    else:
        raise ValueError(
            f"Unexpected PAW projection shape in {gpw_file}: {coefficients.shape}, expected "
            f"{collinear_shape} (or {non_collinear_shape} for non-collinear calculations)."
        )

    weights = np.zeros((*coefficients.shape[:3], len(setups), 16))  # s, p, d and f harmonics
    offset = 0
    for atom_index, setup in enumerate(setups):
        projections = coefficients[..., offset : offset + setup.ni]
        # plain squared projections for non-PAW setups (all-zero ``N0_p``), as in GPAW's PDOS:
        metric = unpack_hermitian(setup.N0_p) if np.any(setup.N0_p) else np.eye(setup.ni)
        # (in-sphere) charge per projector, summed over spinor components for non-collinear calculations:
        charges = (projections.conj() * (projections @ metric)).real.sum(axis=-2)
        ells = [pt.get_angular_momentum_number() for pt in setup.pt_j]  # of each radial projector function
        harmonics = np.array([ell**2 + m for ell in ells for m in range(2 * ell + 1)], dtype=int)
        weights[..., atom_index, :] = charges @ (harmonics[:, None] == np.arange(16))  # sum over channels
        offset += setup.ni

    if not all(np.any(setup.N0_p) for setup in setups):
        warnings.warn(
            "This GPAW calculation has non-PAW setups, for which the orbital weights of the corresponding "
            "atoms are their squared projections onto the pseudopotential projector functions (as in "
            "GPAW's projected DOS), rather than the charges within PAW augmentation spheres. These are "
            "smaller (and zero for atoms or angular momenta with no projector functions), so eigenvalue "
            "analysis (orbital characters and localisation) for these calculations is only qualitative."
        )
    return {spin: weights[i] for i, spin in enumerate(eigenvalues)}


def load_eigenvalue_outputs(
    path: PathLike | None = None,
    outputs: PathLike | None = None,
    projections: PathLike | None = None,
    label: str = "calculation",
    run_metadata: dict | None = None,
) -> CalculationOutputs:
    """
    Load ``GPAW`` calculation outputs `with orbital projections` (from the PAW
    projections stored in the ``.gpw`` restart file) for eigenvalue / band-edge
    analysis, raising an informative error if they cannot be parsed.

    Args:
        path (PathLike):
            Path to the calculation directory or ``.gpw`` file (e.g.
            ``DefectEntry.calculation_metadata["bulk_path"]``), used if
            ``outputs`` is not provided. Files directly in this directory are
            used if present, rather than those in any stage subfolders.
        outputs (PathLike):
            Path to the calculation directory or ``.gpw`` file, which takes
            precedence over ``path``. Default is ``None``.
        projections (PathLike):
            Not supported; ``GPAW`` stores the projections in the ``.gpw``
            file, rather than in a separate projections file.
        label (str):
            Label for the type of calculation being parsed (e.g. ``"bulk"``,
            ``"defect"``), for informative errors. Default is
            ``"calculation"``.
        run_metadata (dict):
            Accepted for backend-protocol compatibility but unused.

    Returns:
        CalculationOutputs:
            The parsed calculation outputs, with ``projected_eigenvalues``.
    """
    if projections is not None:
        raise ValueError("GPAW reads projections from the .gpw output, not a separate projections file.")
    if (source := outputs if outputs is not None else path) is None:
        raise FileNotFoundError(f"No {label} '.gpw' file path supplied. Required for eigenvalue analysis!")
    if outputs is None:  # match the already-parsed calculation, rather than switching to another stage
        with contextlib.suppress(FileNotFoundError):
            source = find_calc_output(source)
    return _parse_gpaw_restart(source, label=label, eigenvalue_analysis_only=True)


def _get_planar_averaged_potential_from_calc(
    calc, electrostatic_potential=None, transformation: dict | None = None
) -> dict[str, np.ndarray]:
    """
    Helper to extract planar-averaged potentials from a GPAW calculator, using
    its already-evaluated ``calc.dft.electrostatic_potential()`` if given (to
    avoid ``GPAW`` re-evaluating it here).

    If ``transformation`` is given, the planar averages are instead taken along
    the lattice vectors of the re-oriented supercell (see
    :func:`get_planar_averaged_potentials`).
    """
    # note that the FNV correction requires the bulk and defect potentials to be on the same grid
    if electrostatic_potential is None:
        v_ext = calc.get_electrostatic_potential()  # dominates runtime
    else:  # its pseudo Hartree potential on the real-space grid, as in ``get_electrostatic_potential()``
        from ase.units import Ha
        from gpaw.core import UGArray

        v_ext = electrostatic_potential.vHt_x
        if isinstance(v_ext, UGArray):  # FD and LCAO modes
            v_ext = v_ext.gather(broadcast=True).to_pbc_grid().data * Ha
        else:  # PW mode
            v_ext = v_ext.ifft(grid=calc.dft.pot_calc.fine_grid).gather(broadcast=True).data * Ha

    return _io_utils.get_planar_averages(v_ext, transformation)


def get_gpaw_site_potentials(
    gpw_file: str | os.PathLike,
) -> np.ndarray:
    """
    Extracts atomic site potentials from a ``GPAW`` ``.gpw`` file.
    """
    gpw_file = _find_gpaw_output(gpw_file)
    if Path(gpw_file).name == SOC_FILENAME:
        return np.asarray(_read_soc_outputs(gpw_file).site_potentials)
    with _open_gpaw_restart(gpw_file) as calc:
        return _get_site_potentials_from_calc(calc)


def get_gpaw_planar_averaged_potential(
    gpw_file: str | os.PathLike, transformation: dict | None = None
) -> dict[str, np.ndarray]:
    """
    Extracts planar-averaged potential from a ``GPAW`` ``.gpw`` file (along the
    lattice vectors of the re-oriented supercell if ``transformation`` is
    given; see :func:`get_planar_averaged_potentials`).

    Non-SCF SOC results only store the planar averages of the (frozen) scalar
    potential, so if ``transformation`` is given, the scalar ``.gpw`` file they
    were calculated from is used.
    """
    gpw_file = _find_gpaw_output(gpw_file)
    if Path(gpw_file).name == SOC_FILENAME:
        outputs = _read_soc_outputs(gpw_file)
        if transformation is None:
            assert outputs.planar_averaged_potentials is not None  # typing
            return {str(k): v for k, v in outputs.planar_averaged_potentials.items()}
        source = outputs.run_metadata["non_scf_soc"]["source"]
        gpw_file = os.path.normpath(Path(gpw_file).parent / source)
        if not os.path.isfile(gpw_file):
            raise FileNotFoundError(
                f"The scalar restart file {gpw_file} is needed to get the planar-averaged potentials of "
                f"this SOC calculation along the lattice vectors of the re-oriented supercell."
            )
    with _open_gpaw_restart(gpw_file) as calc:
        return _get_planar_averaged_potential_from_calc(calc, transformation=transformation)


def get_potentials_from_input(
    potentials_input: str | os.PathLike | dict | list | np.ndarray,
    potential_type: str = "planar",
    dir_type: str = "",
    entry_energy: float | None = None,
    run_metadata: dict | None = None,
    transformation: dict | None = None,
):
    """
    Get planar-averaged (``potential_type="planar"``) or atomic-site
    (``"site"``) electrostatic potentials from calculator-native inputs, for
    finite-size charge corrections.

    Accepts a path to a ``.gpw`` file (or to a calculation directory containing
    one), or already-parsed potentials (dict/list/array), which are returned
    as-is. :func:`get_calculation_outputs` parses both potential types into
    ``DefectEntry.calculation_metadata``, so the already-parsed case is the
    usual one here.

    Args:
        potentials_input (PathLike | dict | list | np.ndarray):
            The calculator-native potentials input (see above).
        potential_type (str):
            ``"planar"`` for planar-averaged potentials (Freysoldt/FNV
            correction) or ``"site"`` for atomic-site potentials
            (Kumagai/eFNV correction). Default is ``"planar"``.
        dir_type (str):
            The type of directory being parsed (e.g. ``"bulk"`` or
            ``"defect"``), for informative errors.
        entry_energy (float):
            Accepted for backend-protocol compatibility but **unused**;
            ``GPAW`` writes the potentials and total energy to the same
            ``.gpw`` file, so there is no separate calculation to cross-check.
        run_metadata (dict):
            Accepted for backend-protocol compatibility but unused.
        transformation (dict):
            ``matrix``, ``translation`` and ``lengths`` keyword arguments for
            :func:`~doped.io.utils.get_transformed_planar_averages`, to
            instead get the planar averages (from a path) along the lattice
            vectors of a re-oriented supercell (see
            ``orient_defect_supercell_like_bulk``). Already-parsed potentials
            are returned as-is. Default is ``None`` (no transformation).

    Returns:
        The planar-averaged potentials (dict of ``{axis: potentials}``) or
        the atomic-site potentials (array), depending on ``potential_type``.
    """
    if isinstance(potentials_input, str | os.PathLike):
        if potential_type == "planar":
            return get_gpaw_planar_averaged_potential(potentials_input, transformation)
        return get_gpaw_site_potentials(potentials_input)

    if not isinstance(potentials_input, dict | list | np.ndarray):
        raise TypeError(
            f"{dir_type or 'GPAW'} potentials input must be either a path to a '.gpw' file (or a "
            f"directory containing one), or already-parsed potentials, but got "
            f"{type(potentials_input)} instead."
        )

    return potentials_input


def find_calc_output(path: PathLike) -> str:
    """
    Select a GPAW output directly inside an already chosen directory.

    Args:
        path (PathLike):
            Calculation file or directory selected by the shared parsers.

    Returns:
        str:
            Preferred output file, without searching other stage folders.
    """
    return _find_gpaw_output(path, subfolder=".")


CALC_OUTPUT_MASK = (".gpw", SOC_FILENAME)
"""
Filename patterns identifying ``GPAW`` calculation output files, used for
calculation folder discovery.
"""

FILE_PARSING_ACTIONS = {
    ".gpw": (
        "parse the calculation energy, metadata, orbital projections (for eigenvalue analysis) and "
        "electrostatic potentials (planar-averaged and atomic-site), and compute the charged-defect "
        "finite-size corrections."
    ),
}
"""
The ``GPAW`` calculation output file types parsed by ``doped``, and what they
are used for (for informative warning messages).
"""


def get_calculation_outputs(
    path: PathLike,
    label: str = "calculation",
    parse_projected_eigen: bool | None = None,
    subfolder: PathLike | None = None,
    **kwargs,
) -> CalculationOutputs:
    """
    Parse the outputs of a ``GPAW`` supercell calculation in ``path`` to a
    (calculator-agnostic) :class:`~doped.io.outputs.CalculationOutputs` object.

    Args:
        path (PathLike):
            Path to the calculation directory, or directly to a ``.gpw`` file.
        label (str):
            Label for the type of calculation being parsed (e.g. ``"bulk"``,
            ``"defect"``), for informative warnings. Default is
            ``"calculation"``.
        parse_projected_eigen (bool):
            Whether to parse the PAW projections stored in the ``.gpw`` file,
            for eigenvalue analysis. If ``None`` (default), tries to parse
            projections but with no warning if this fails; if ``True``, warns
            on failure; if ``False``, skips projection parsing.
        subfolder (PathLike):
            Optional subfolder within ``path`` containing the ``.gpw`` file.
            Default is ``None``.
        **kwargs:
            Ignored (accepted for compatibility with the generic backend
            calling convention).

    Returns:
        CalculationOutputs: The parsed calculation outputs.
    """
    return _parse_gpaw_restart(path, label, parse_projected_eigen, subfolder)


def _parse_gpaw_restart(
    path: PathLike,
    label: str = "calculation",
    parse_projected_eigen: bool | None = None,
    subfolder: PathLike | None = None,
    eigenvalue_analysis_only: bool = False,
) -> CalculationOutputs:
    """
    Parse a ``GPAW`` restart file to a ``CalculationOutputs`` object; see
    :func:`get_calculation_outputs` for the shared arguments.

    If ``eigenvalue_analysis_only`` is ``True`` (as used by
    :func:`load_eigenvalue_outputs`), any error in parsing the PAW projections
    is raised, and the electrostatic potentials (which take most of the parsing
    time, and are not needed for eigenvalue analysis) are skipped.
    """
    gpw_file = _find_gpaw_output(path, subfolder)
    if Path(gpw_file).name == SOC_FILENAME:
        outputs = _read_soc_outputs(gpw_file)
        if parse_projected_eigen is False:
            outputs.projected_eigenvalues = None
        if eigenvalue_analysis_only:
            outputs.site_potentials = outputs.planar_averaged_potentials = None
        return outputs
    with _open_gpaw_restart(gpw_file, txt=None) as calc:
        density = calc.density if calc.old else calc.dft.density  # (legacy or new ``GPAW`` calculator)
        _check_non_collinear_occupations(gpw_file, density.collinear)
        parameters = _get_gpaw_parameters(calc)
        charge = parameters.get("charge") or 0  # parameters only holds explicitly-set, non-default values
        try:
            efermi = calc.get_fermi_level()
        except (AssertionError, ValueError):  # fixed magnetic moment (``fixmagmom``): one per spin channel
            efermi = float(np.mean(calc.get_fermi_levels()))  # (as in ``ase.io.gpw.read_gpw``)
        kpoint_weights = calc.get_k_point_weights()
        eigenvalues = _get_eigenvalues(calc, raw=True)
        band_gap, cbm, vbm = _get_band_edges(eigenvalues, kpoint_weights, efermi)

        projected_eigenvalues = None
        if parse_projected_eigen is not False:
            try:
                projected_eigenvalues = _get_projected_eigenvalues(gpw_file, calc, eigenvalues)
            except Exception as exc:
                if eigenvalue_analysis_only:  # projections required; fail fast (before the potentials)
                    raise
                if parse_projected_eigen is True:  # only warn if set to True (not None)
                    warnings.warn(f"Could not parse PAW projections from the {label} .gpw file: {exc}")

        structure, magnetization = _structure_from_calc(calc), calc.get_magnetic_moment()
        if not density.collinear:
            # GPAW's ``magmom(s)`` results are only their z components, so get the full (x, y, z) vectors:
            magnetization, magmoms = density.calculate_magnetic_moments()
            structure.add_site_property("final_magmom", magmoms.tolist())

        # extract potential once for efficiency (don't re-evaluate); legacy calculator needs to re-compute
        potential = None if eigenvalue_analysis_only or calc.old else calc.dft.electrostatic_potential()

        return CalculationOutputs(
            structure=structure,
            energy=calc.get_potential_energy(),
            calculator="gpaw",
            directory=str(Path(gpw_file).parent),
            converged_electronic=True,  # (as results-less restarts are rejected by _open_gpaw_restart)
            # a ``.gpw`` restart file holds the final state only, with no ionic-step history to check:
            converged_ionic=None,
            efermi=efermi,
            eigenvalues=eigenvalues,
            projected_eigenvalues=projected_eigenvalues,
            kpoint_coords=calc.get_ibz_k_points(),
            kpoint_weights=kpoint_weights,
            nelect=calc.get_number_of_electrons(),
            charge=charge,
            magnetization=magnetization,
            vbm=vbm,
            cbm=cbm,
            band_gap=band_gap,
            planar_averaged_potentials=(
                None
                if eigenvalue_analysis_only
                else {
                    int(axis): v
                    for axis, v in _get_planar_averaged_potential_from_calc(calc, potential).items()
                }
            ),
            site_potentials=(
                None if eigenvalue_analysis_only else _get_site_potentials_from_calc(calc, potential)
            ),
            run_metadata={"gpaw_parameters": parameters},
        )


def _count_states(energies: np.ndarray, eigenvalues: np.ndarray, i_ktq: np.ndarray) -> np.ndarray:
    """
    Get the number of states below each energy, using linear tetrahedron
    integration over the Brillouin zone.

    Equivalent to calling ``gpaw.tetrahedron.count`` for each energy, but this
    evaluates all energies together, and so is ~100 times faster for DOS energy
    grids. See Eqs. A1-A5 in https://doi.org/10.1103/PhysRevB.49.16223.

    Args:
        energies (np.ndarray):
            Energies at which to count states, in ascending order.
        eigenvalues (np.ndarray):
            Eigenvalues for one spin channel, with shape
            ``(irreducible k-points, bands)``.
        i_ktq (np.ndarray):
            Irreducible `k`-point indices of the corners of each tetrahedron,
            with shape ``(k-points, 6, 4)``, from GPAW's ``TetrahedronMethod``.

    Returns:
        np.ndarray:
            The number of states below each energy, where each band holds one
            state (i.e. without spin degeneracy).
    """

    # fraction of a tetrahedron below energy x, for (sorted) corner energies e1 <= e2 <= e3 <= e4:
    def low(x, e1, e2, e3, e4):  # e1 < x <= e2
        return (x - e1) ** 3 / ((e2 - e1) * (e3 - e1) * (e4 - e1))

    def middle(x, e1, e2, e3, e4):  # e2 < x <= e3
        cubic = ((e3 - e1) + (e4 - e2)) / ((e3 - e2) * (e4 - e2)) * (x - e2) ** 3
        return ((e2 - e1) ** 2 + 3 * (x - e1) * (x - e2) - cubic) / ((e3 - e1) * (e4 - e1))

    def high(x, e1, e2, e3, e4):  # e3 < x <= e4
        return 1 - low(x, e4, e3, e2, e1)

    # merge symmetry-equivalent tetrahedra:
    corners, n_equiv = np.unique(np.sort(i_ktq.reshape(-1, 4), axis=1), axis=0, return_counts=True)
    weights = n_equiv / n_equiv.sum()
    partial, full = np.zeros((2, len(energies) + 1))
    for start, band in itertools.product(range(0, len(corners), 1000), eigenvalues.T):  # limits memory
        weight = weights[start : start + 1000]
        e = np.sort(band[corners[start : start + 1000]], axis=1)
        idxs = np.searchsorted(energies, e, side="right").T  # first energy above each corner
        full += np.bincount(idxs[3], weight, minlength=len(full))
        for first, last, fraction in zip(idxs[:-1], idxs[1:], (low, middle, high), strict=True):
            n = last - first  # number of energies in this range, for each tetrahedron
            t = np.repeat(np.arange(len(e)), n)  # tetrahedron and energy indices of each pair
            i = np.arange(len(t)) + np.repeat(last - np.cumsum(n), n)
            partial += np.bincount(i, weight[t] * fraction(energies[i], *e[t].T), minlength=len(partial))
    return (partial + np.cumsum(full))[:-1]


def get_fermi_dos(dos_path: PathLike, *, resolution: float = 0.002) -> tuple[FermiDos, float, float]:
    """
    Read a bulk GPAW DOS calculation for Fermi-level / carrier analysis.

    Uses differences of integrated linear-tetrahedron state counts over energy
    bins (no Gaussian broadening), in states/eV per calculation cell. This
    preserves narrow semicore bands which a point-sampled DOS (as from GPAW's
    ``DOSCalculator``) can miss, distorting ``FermiDos``'s electron-count
    normalisation. Energies retain the GPAW eigenvalue reference, and band
    edges are determined from occupations, as in the supercell parser. No SCF
    or electrostatic-potential calculation is run.

    Args:
        dos_path (PathLike):
            Bulk DOS ``.gpw`` restart file from an SCF calculation on the DOS
            mesh, a non-SCF SOC result (``soc.json.gz``) from such a
            calculation, or a directory containing one. ``fixed_density()``
            restarts without stored total energies are not supported.
            The calculation must have unoccupied bands and a regular k-point
            mesh containing at least two points in each direction. Metallic
            calculations with separate Fermi levels for each spin channel
            (``fixmagmom=True``) are not supported.
        resolution (float):
            Spacing of the DOS energy grid in eV. Default is 0.002 (2 meV),
            which converges carrier concentrations to within ~0.03% at 300 K
            (and ~0.2% at 100 K).

    Returns:
        tuple[FermiDos, float, float]:
            The ``FermiDos``, VBM eigenvalue and band gap (eV). For an
            insulator, ``FermiDos.efermi`` is placed at mid-gap so its
            carrier-integration bounds are independent of SCF smearing;
            the energy grid and returned band edges are not shifted.
    """
    from ase.cell import Cell
    from ase.dft.kpoints import get_monkhorst_pack_size_and_offset
    from gpaw.tetrahedron import TetrahedronMethod

    if not resolution > 0:
        raise ValueError("resolution must be a positive energy spacing (in eV).")

    gpw_file = _find_gpaw_output(dos_path)
    outputs = _parse_gpaw_restart(gpw_file, parse_projected_eigen=False, eigenvalue_analysis_only=True)
    band_gap, cbm, vbm, efermi = outputs.band_gap, outputs.cbm, outputs.vbm, outputs.efermi
    if band_gap is None or cbm is None or vbm is None:
        raise ValueError(
            "Cannot determine the GPAW DOS band edges. Calculate both occupied and unoccupied "
            "bands (increase nbands) before using the restart for carrier concentrations."
        )
    if Path(gpw_file).name == SOC_FILENAME:  # spinor bands, at all k-points in the Brillouin zone
        bz_kpoints, bz2ibz_map, collinear = np.asarray(outputs.kpoint_coords), None, False
    else:
        with _open_gpaw_restart(gpw_file, txt=None) as calc:
            bz_kpoints, bz2ibz_map = calc.get_bz_k_points(), calc.get_bz_to_ibz_map()
            collinear = (calc.density if calc.old else calc.dft.density).collinear
            if not band_gap:
                try:
                    calc.get_fermi_level()
                except (AssertionError, ValueError) as exc:
                    raise NotImplementedError(
                        "GPAW bulk DOS parsing requires a single Fermi level for metals; separate "
                        "spin-channel Fermi levels (fixmagmom=True) are not supported."
                    ) from exc
    try:
        mesh, _ = get_monkhorst_pack_size_and_offset(bz_kpoints)
    except ValueError as exc:
        raise ValueError("GPAW bulk DOS requires a regular Monkhorst-Pack k-point mesh.") from exc
    if np.any(mesh < 2):
        raise ValueError(
            "GPAW bulk DOS requires at least two k-points in each direction for tetrahedron "
            "integration. Run a separate bulk DOS calculation on a converged 3D k-point mesh; "
            "Gamma-only supercell calculations are insufficient."
        )

    assert outputs.eigenvalues is not None  # typing
    band_energies = {spin: values[..., 0] for spin, values in outputs.eigenvalues.items()}
    emin = min(values.min() for values in band_energies.values())
    emax = max(values.max() for values in band_energies.values())
    # Empty bins at both ends make trapezoidal integration of the bin-centred DOS conserve the total
    # state count, including arbitrarily narrow semicore bands. No Fermi-level shift.
    edges = np.arange(emin - 1.5 * resolution, emax + 2.5 * resolution, resolution)
    cell = Cell(outputs.structure.lattice.matrix)
    i_ktq = TetrahedronMethod(cell.reciprocal(), mesh, bz2ibzmap=bz2ibz_map).i_ktq
    # One collinear channel represents two degenerate spins; two channels, or spinor bands, count once.
    degeneracy = 2 / len(band_energies) if collinear else 1
    densities = {
        spin: degeneracy * np.maximum(np.diff(_count_states(edges, values, i_ktq)), 0) / resolution
        for spin, values in band_energies.items()
    }
    dos = Dos((vbm + cbm) / 2 if band_gap > 0 else efermi, (edges[:-1] + edges[1:]) / 2, densities)
    return FermiDos(dos, structure=outputs.structure, nelecs=outputs.nelect), vbm, band_gap


def get_competing_phase_entry(path: PathLike) -> ComputedStructureEntry:
    """
    Parse a competing-phase calculation for ``CompetingPhasesAnalyzer``,
    reading the stored structure, energy and calculation parameters, and
    creating a |ComputedStructureEntry|.

    Args:
        path (PathLike):
            Calculation directory or a GPAW ``.gpw`` restart file.

    Returns:
        ComputedStructureEntry:
            The uncorrected total energy and structure, with GPAW parameters
            (as set for the calculation), formula, volume, atom count, source
            folder, k-point mesh, calculation summary info (``"summary"``;
            band gap & total magnetization) and the final pressure
            (``"pressure"``, in GPa, positive for compressive stress; if the
            stress was calculated) in ``entry.data``. Ionic convergence is not
            reported: restart files have no ionic-step history.
    """
    from ase.dft.kpoints import get_monkhorst_pack_size_and_offset
    from ase.io.gpw import read_gpw
    from ase.io.ulm import open as ulm_open
    from ase.units import GPa

    gpw_file = _find_gpaw_output(path)
    if Path(gpw_file).name == SOC_FILENAME:
        outputs = _read_soc_outputs(gpw_file)
        entry = outputs.get_computed_entry()
        entry.data.update(
            calculator="gpaw",
            gpaw_parameters=outputs.run_metadata["gpaw_parameters"],
            non_scf_soc=outputs.run_metadata["non_scf_soc"],
            formula_pretty=entry.composition.reduced_formula,
            nsites=len(entry.structure),
            volume=entry.structure.volume,
            energy_per_atom=entry.energy_per_atom,
            elements=sorted(el.symbol for el in entry.composition.elements),
            nelements=len(entry.composition.elements),
            summary={"band_gap": outputs.band_gap, "total_magnetization": outputs.magnetization},
            folder=str(Path(gpw_file).parent),
            converged_electronic=True,
        )
        with contextlib.suppress(ValueError):
            entry.data["kpoints"] = [get_monkhorst_pack_size_and_offset(outputs.kpoint_coords)[0].tolist()]
        if "scalar_pressure" in outputs.run_metadata["non_scf_soc"]:
            entry.data["pressure"] = outputs.run_metadata["non_scf_soc"]["scalar_pressure"]
        return entry
    with ulm_open(gpw_file) as reader:  # first, so that non-ULM (e.g. empty) files give a clear error
        parameters, results = reader.parameters.asdict(), reader.results.asdict()
        if "energy" not in results:
            raise ValueError(
                f"{gpw_file} holds no stored results (e.g. from an unconverged or unfinished calculation)"
            )
        collinear = reader.wave_functions.eigenvalues.ndim == 3  # (no spin axis for non-collinear)
    _check_non_collinear_occupations(gpw_file, collinear)
    atoms = read_gpw(gpw_file)  # with a ``SinglePointDFTCalculator`` holding the stored results

    calc = atoms.calc
    structure, total_magnetization = _structure_from_calc(calc), calc.get_magnetic_moment()
    if not collinear:  # (x, y, z) moments (if stored), which ``ase`` does not read
        total_magnetization = results.get("non_collinear_magmom", total_magnetization)
        if (magmoms := results.get("non_collinear_magmoms")) is not None:
            structure.add_site_property("final_magmom", magmoms.tolist())
    entry = ComputedStructureEntry(structure, atoms.get_potential_energy())  # parameters in ``entry.data``
    band_gap, *_ = _get_band_edges(
        _get_eigenvalues(calc), calc.get_k_point_weights(), calc.get_fermi_level()
    )
    elements = sorted(el.symbol for el in entry.composition.elements)
    entry.data.update(
        {
            "calculator": "gpaw",
            "gpaw_parameters": parameters,
            "formula_pretty": entry.composition.reduced_formula,
            "nsites": len(structure),
            "volume": structure.volume,
            "energy_per_atom": entry.energy_per_atom,
            "elements": elements,
            "nelements": len(elements),
            "summary": {"band_gap": band_gap, "total_magnetization": total_magnetization},
            "folder": str(Path(gpw_file).parent),
            "converged_electronic": True,  # (as results-less restarts are rejected above)
        }
    )
    with contextlib.suppress(ValueError):  # non-Monkhorst-Pack sampling has no mesh dimensions
        entry.data["kpoints"] = [
            get_monkhorst_pack_size_and_offset(atoms.calc.get_bz_k_points())[0].tolist()
        ]
    if (stress := results.get("stress")) is not None:  # (xx, yy, zz, ...), positive = tensile
        entry.data["pressure"] = float(-np.mean(stress[:3]) / GPa)
    return entry


_COMPATIBILITY_PARAMETERS = (
    "doped_soc",  # non-SCF SOC method and orientation must match for all final energies
    "mode",  # PW/LCAO/FD and the plane-wave cutoff
    "xc",
    "kpts",
    "setups",  # PAW datasets
    "basis",  # LCAO basis set
    "h",  # real-space grid spacing...
    "gpts",  # ...or grid points
    "external",  # external potential (e.g. an electric field)
    "background_charge",  # explicit jellium (not standard uniform background for charged supercells)
)
"""
The ``GPAW`` calculation parameters which must match between calculations for
their energies to be comparable; functional, basis/grid, k-points, PAW datasets
and external fields (with k-point and real-space meshes only compared for
defect & bulk supercells, not competing phases).
"""


def _comparable(value: Any) -> Any:
    """
    Convert a ``GPAW`` parameter value to a form which compares by value.

    ``GPAW`` parameters can hold ``numpy`` arrays (e.g. an explicit k-point
    list), for which ``!=`` gives an array rather than a ``bool``, and
    equivalent lists/tuples; all are converted to (nested) lists.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _comparable(val) for key, val in value.items()}
    if isinstance(value, list | tuple):
        return [_comparable(val) for val in value]
    return value


MISMATCH_WARNING_SPECS = {
    "mismatching_gpaw_parameters": {
        "object_name": "GPAW parameters",
        "data_key": "gpaw_parameters",
        "per_defect_warning_prefix": "There are mismatching GPAW parameters",
        "format": "{{parameter: ({name_1} value, {name_2} value)}}):",
        "closing": (
            "In general, the same GPAW settings should be used for all final calculations for accurate "
            "results!"
        ),
    },
}
"""
Specifications for collectively warning about mismatching ``GPAW`` calculation
parameters (see :func:`compare_calculation_settings`), for defect & bulk
supercell calculations and competing phases.
"""


def compare_calculation_settings(
    settings: dict,
    reference_settings: dict,
    competing_phases: bool = False,
    warn: bool = False,
) -> dict[str, Any]:
    """
    Compare the energy-affecting ``GPAW`` parameters (``"gpaw_parameters"``) of
    a calculation to those of a reference calculation.

    The parameters in :data:`_COMPATIBILITY_PARAMETERS` are compared, except
    for the k-point and real-space meshes (``kpts``, ``h``, ``gpts``) of
    competing phases, which can differ between phases.

    Used for both defect & bulk supercell calculations (by
    :func:`check_run_compatibility`, with ``CalculationOutputs.run_metadata``
    settings) and competing phases (by |CompetingPhasesAnalyzer| when
    ``check_compatibility=True`` (default), with ``entry.data`` settings).

    Args:
        settings (dict):
            The calculation settings, with the ``"gpaw_parameters"`` dict.
        reference_settings (dict):
            The settings of the reference calculation (e.g. the bulk
            supercell).
        competing_phases (bool):
            Whether these are competing phase calculations (for which meshes
            are not compared). Default is ``False``.
        warn (bool):
            Whether to warn about any mismatches found. Default is ``False``.

    Returns:
        dict:
            ``"mismatching_gpaw_parameters"``: a
            ``{parameter: (value, reference value)}`` dict, or ``False`` if
            they match.
    """
    parameters, reference = (s.get("gpaw_parameters") or {} for s in [settings, reference_settings])
    mismatches = {
        parameter: (parameters.get(parameter), reference.get(parameter))
        for parameter in _COMPATIBILITY_PARAMETERS
        if not (competing_phases and parameter in {"kpts", "h", "gpts"})
        and _comparable(parameters.get(parameter)) != _comparable(reference.get(parameter))
    }
    if mismatches and warn:
        labels = _io_utils._MISMATCH_WARNING_CONTEXTS[competing_phases]  # e.g. "defect" & "bulk"
        mismatch_info = "\n".join(
            f"{parameter}: {value!r} ({labels['name_1']}) vs {reference_value!r} ({labels['name_2']})"
            for parameter, (value, reference_value) in mismatches.items()
        )
        warnings.warn(
            f"There are mismatching GPAW parameters between your {labels['name_2']} and "
            f"{labels['name_1']} calculations, which may mean your energies are not comparable:\n"
            f"{mismatch_info}"
        )

    return {"mismatching_gpaw_parameters": mismatches or False}


def check_run_compatibility(
    defect_outputs: CalculationOutputs,
    bulk_outputs: CalculationOutputs,
    warn: bool = True,
) -> dict:
    """
    Check that the defect and bulk ``GPAW`` calculations used compatible
    settings (with :func:`compare_calculation_settings`), and collect their
    parameters for ``DefectEntry.calculation_metadata``.

    ``GPAW``'s full parameter dictionaries are returned either way.

    Args:
        defect_outputs (CalculationOutputs):
            The parsed defect supercell outputs.
        bulk_outputs (CalculationOutputs):
            The parsed bulk supercell outputs.
        warn (bool):
            Whether to warn about mismatched parameters. Default is ``True``.

    Returns:
        dict:
            ``"run_metadata"`` (both parameter sets) and
            ``"mismatching_gpaw_parameters"`` (a
            ``{parameter: (defect, bulk)}`` dict, or ``False`` if they match).
    """
    run_metadata = {
        f"{label}_gpaw_parameters": (outputs.run_metadata or {}).get("gpaw_parameters", {})
        for label, outputs in (("defect", defect_outputs), ("bulk", bulk_outputs))
    }
    for label, outputs in (("defect", defect_outputs), ("bulk", bulk_outputs)):
        if "non_scf_soc" in outputs.run_metadata:
            run_metadata[f"{label}_non_scf_soc"] = outputs.run_metadata["non_scf_soc"]
    return {
        **compare_calculation_settings(
            defect_outputs.run_metadata or {}, bulk_outputs.run_metadata or {}, warn=warn
        ),
        "run_metadata": run_metadata,
    }


def get_planar_averaged_potentials(
    path: PathLike, dir_type: str = "bulk", quiet: bool = False, transformation: dict | None = None
) -> dict[str, np.ndarray]:
    """
    Get the planar-averaged electrostatic potentials from the ``GPAW``
    calculation in ``path``, for the Freysoldt (FNV) charge correction.

    Note that :func:`get_calculation_outputs` already parses these, so
    ``doped`` only calls this when they were not parsed up-front.

    Args:
        path (PathLike):
            Path to the calculation directory or ``.gpw`` file.
        dir_type (str):
            The type of directory being parsed (``"bulk"`` or ``"defect"``),
            for informative errors. Default is ``"bulk"``.
        quiet (bool):
            Accepted for backend-protocol compatibility and otherwise unused
            (nothing is printed here). Default is ``False``.
        transformation (dict):
            ``matrix``, ``translation`` and ``lengths`` keyword arguments for
            :func:`~doped.io.utils.get_transformed_planar_averages`, to
            instead get the planar averages along the lattice vectors of a
            re-oriented supercell (see ``orient_defect_supercell_like_bulk``).
            Default is ``None`` (no transformation).

    Returns:
        dict[str, np.ndarray]: The planar-averaged potentials, keyed by axis.
    """
    return get_gpaw_planar_averaged_potential(path, transformation)


def get_site_potentials(
    path: PathLike,
    dir_type: str = "bulk",
    quiet: bool = False,
    outputs: CalculationOutputs | None = None,
    total_energy: list | float | None = None,
) -> np.ndarray:
    """
    Get the atomic-site electrostatic potentials from the ``GPAW`` calculation
    in ``path``, for the Kumagai (eFNV) charge correction.

    Note that :func:`get_calculation_outputs` already parses these, so
    ``doped`` only calls this when they were not parsed up-front.

    Args:
        path (PathLike): Path to the calculation directory or ``.gpw`` file.
        dir_type (str):
            The type of directory being parsed (``"bulk"`` or ``"defect"``),
            for informative errors. Default is ``"bulk"``.
        quiet (bool):
            Accepted for backend-protocol compatibility but unused.
        outputs (CalculationOutputs):
            Already-parsed outputs, whose site potentials are used if present.
            Default is ``None``.
        total_energy (list | float):
            Accepted for backend-protocol compatibility but **unused**;
            ``GPAW`` writes the potentials and total energy to the same
            ``.gpw`` file, so there is no separate calculation to cross-check.

    Returns:
        np.ndarray: The atomic-site potentials (eV), one per site.
    """
    if outputs is not None and outputs.site_potentials is not None:
        return np.asarray(outputs.site_potentials)
    return get_gpaw_site_potentials(path)
