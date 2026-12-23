"""
Non-self-consistent GPAW spin-orbit post-processing.

The frozen-density force-theorem energy uses the change in band free energy,
including GPAW's zero-smearing extrapolation, relative to an otherwise
identical calculation with SOC scaled to zero. This is an approximation to a
self-consistent SOC total energy, not the sum of SOC eigenvalues alone.
"""

import copy
import os
from pathlib import Path

import numpy as np
from monty.serialization import dumpfn, loadfn
from pymatgen.electronic_structure.core import Spin
from pymatgen.util.typing import PathLike

from doped.io.outputs import CalculationOutputs

SOC_FILENAME = "soc.json.gz"


def _soc_settings(settings: dict | None = None) -> dict:
    """
    Validate the supported non-SCF SOC options before input files are written.
    """
    options = {"theta": 0.0, "phi": 0.0, "zora": True, **(settings or {})}
    unknown = options.keys() - {"theta", "phi", "zora"}
    if unknown:
        raise TypeError(f"Unknown GPAW SOC settings: {sorted(unknown)}")
    for angle in ("theta", "phi"):
        if isinstance(options[angle], bool) or not np.isfinite(options[angle]):
            raise ValueError(f"SOC {angle} must be a finite angle in degrees.")
        options[angle] = float(options[angle])
    if not isinstance(options["zora"], bool):
        raise TypeError("SOC zora must be a bool.")
    return options


def _read_soc_outputs(path: PathLike) -> CalculationOutputs:
    """
    Read and validate a completed non-SCF SOC result.
    """
    outputs = loadfn(path)
    if (
        not isinstance(outputs, CalculationOutputs)
        or outputs.calculator != "gpaw"
        or outputs.run_metadata.get("non_scf_soc", {}).get("version") != 1
        or outputs.eigenvalues is None
        or not np.isfinite(outputs.energy)
    ):
        raise ValueError(f"{path} is not a completed doped GPAW non-SCF SOC result.")
    outputs.directory = str(Path(path).parent)
    return outputs


def _band_energy(soc, calc) -> tuple[float, float, float]:
    """
    Re-evaluate native occupations to retain the entropy and extrapolation
    terms which GPAW's SOCResult.calculate_band_energy() does not return.
    """
    from ase.dft.kpoints import get_monkhorst_pack_size_and_offset
    from ase.units import Ha
    from gpaw.occupations import create_occ_calc

    options = calc.dft.params.occupations.params or (
        {"name": "fermi-dirac", "width": 0.1} if calc.atoms.pbc.any() else {"width": 0.0}
    )
    eigenvalues, weights = soc.eigenvalues(), np.asarray(soc.weights())
    mesh = (
        get_monkhorst_pack_size_and_offset(calc.get_bz_k_points())[0]
        if "tetrahedron" in options.get("name", "")
        else None
    )
    occupations = create_occ_calc(
        options,
        rcell=calc.atoms.cell.reciprocal(),
        monkhorst_pack_size=mesh,
        nspins=1,
        nelectrons=calc.get_number_of_electrons(),
        nkpts=len(weights),
        nbands=eigenvalues.shape[1],
    )
    occ_kn, fermi_levels, entropy = occupations.calculate(
        calc.get_number_of_electrons(),
        eigenvalues.tolist(),
        weights.tolist(),
        fermi_levels_guess=[soc.fermi_level],
    )
    band = float(np.einsum("k,kn,kn->", weights, occ_kn, eigenvalues))
    soc.e_band = band / Ha
    soc.fermi_level = float(fermi_levels[0])
    soc.bzwfs.fermi_levels = np.asarray(fermi_levels) / Ha
    for wfs in soc.bzwfs:
        wfs._occ_n = occ_kn[wfs.k].copy()
    return band, float(entropy), float(entropy * occupations.extrapolate_factor)


def _soc_projections(soc, calc, theta: float, phi: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute PAW charges and spin vectors with the restart parser's N0_p metric
    and harmonic ordering.
    """
    from gpaw.spinorbit import basis_change
    from gpaw.utilities import unpack_hermitian

    if not all(np.any(setup.N0_p) for setup in calc.setups):
        raise NotImplementedError(
            "Non-SCF SOC orbital analysis requires PAW setups with in-sphere overlaps."
        )
    weights = np.zeros((len(soc.weights()), soc.bzwfs.nbands, len(calc.atoms), 16))
    moments = np.zeros((len(calc.atoms), 3))
    _, pauli = basis_change(theta=theta, phi=phi)
    for wfs in soc.bzwfs:
        for atom, projections in wfs.P_ani.items():
            setup = calc.setups[atom]
            metric = unpack_hermitian(setup.N0_p)
            charges = (projections.conj() * (projections @ metric)).real.sum(axis=-2)
            ells = [pt.get_angular_momentum_number() for pt in setup.pt_j]
            harmonics = np.array([ell**2 + m for ell in ells for m in range(2 * ell + 1)])
            weights[wfs.k, :, atom] = charges @ (harmonics[:, None] == np.arange(16))
            spin = np.einsum("msi,ij,vst,mtj->mv", projections.conj(), metric, pauli, projections).real
            moments[atom] += wfs.weight * (wfs.occ_n @ spin)
    soc.bzwfs.comm.sum(weights)
    soc.bzwfs.comm.sum(moments)
    return weights, moments


def run_soc_calculation(
    source: PathLike,
    output_path: PathLike = ".",
    *,
    theta: float = 0.0,
    phi: float = 0.0,
    zora: bool = True,
) -> CalculationOutputs:
    """
    Run GPAW's non-SCF SOC diagonalisation on a converged scalar restart.

    Writes ``soc.json.gz`` containing the force-theorem energy, spinor
    eigenvalues, occupations, PAW orbital weights and magnetic moments. The
    electrostatic potentials remain those of the frozen scalar density.
    The result is read by the usual GPAW parsing backend; it is not a native
    self-consistent SOC ``.gpw`` restart.

    Supports the new GPAW implementation, collinear inputs and SCF BZ
    sampling. Legacy calculators, meta-GGAs, non-collinear sources and fixed-total-moment
    sources are rejected. All calculated bands enter the SOC subspace; converge the
    empty-band count and occupations for quantitative energy differences.

    Args:
        source (PathLike):
            Converged scalar ``.gpw`` restart or its calculation directory.
        output_path (PathLike):
            Result directory. Default is the current directory.
        theta (float):
            Polar angle of the spin quantisation axis, in degrees. Default 0.
        phi (float):
            Azimuthal angle in degrees. Default 0.
        zora (bool):
            Include GPAW's ZORA SOC correction. Default True.

    Returns:
        CalculationOutputs:
            Non-SCF SOC energies, spinor bands, PAW weights, moments and
            frozen scalar potentials, also saved to ``soc.json.gz``.
    """
    from ase.units import GPa
    from gpaw.mpi import world
    from gpaw.occupations import create_occ_calc
    from gpaw.spinorbit import soc_eigenstates

    from doped.io.gpaw.outputs import (
        _find_gpaw_output,
        _get_band_edges,
        _open_gpaw_restart,
        get_calculation_outputs,
    )

    settings = _soc_settings({"theta": theta, "phi": phi, "zora": zora})
    source = _find_gpaw_output(source)
    if Path(source).name == SOC_FILENAME:
        raise ValueError("Non-SCF SOC requires a scalar .gpw source, not another SOC result.")
    with _open_gpaw_restart(source, txt=None) as calc:
        if calc.old:
            raise NotImplementedError("Non-SCF SOC requires a restart from the new GPAW implementation.")
        if not calc.dft.density.collinear:
            raise NotImplementedError("The non-SCF SOC final stage requires a collinear scalar source.")
        if calc.dft.pot_calc.xc.type == "MGGA":
            raise NotImplementedError("GPAW non-SCF SOC does not support meta-GGA scalar sources.")
        try:
            calc.get_fermi_level()
        except (AssertionError, ValueError) as exc:
            raise NotImplementedError(
                "Non-SCF SOC does not support separate spin Fermi levels (fixmagmom)."
            ) from exc
        # GPAW's SOC tetrahedron setup omits the reciprocal cell. Diagonalise
        # at zero width, then restore source occupations in _band_energy().
        occupation_options = calc.dft.params.occupations.params or {}
        diagonalisation_occupations = (
            create_occ_calc({"name": "fermi-dirac", "width": 0.0})
            if "tetrahedron" in occupation_options.get("name", "")
            else None
        )
        # GPAW accepts occcalc=None (its default), but omits Optional in its annotation.
        reference = soc_eigenstates(calc, scale=0.0, occcalc=diagonalisation_occupations, **settings)  # type: ignore[arg-type]
        reference_energy = _band_energy(reference, calc)
        soc = soc_eigenstates(calc, occcalc=diagonalisation_occupations, **settings)  # type: ignore[arg-type]
        soc_energy = _band_energy(soc, calc)
        correction = sum(soc_energy) - sum(reference_energy)
        occupations = soc.bzwfs.get_all_occs(broadcast=True)[0]
        eigenvalues = {Spin.up: np.stack((soc.eigenvalues(), occupations), axis=-1)}
        weights = np.asarray(soc.weights())
        nelect = calc.get_number_of_electrons()
        scalar_nbands = calc.get_number_of_bands()
        stress = calc.results.get("stress")
        pressure = None if stress is None else float(-np.mean(stress[:3]) / GPa)
        if not np.isclose(weights @ occupations.sum(axis=1), nelect, atol=1e-5):
            raise ValueError("Non-SCF SOC occupations do not conserve the scalar electron count.")
        projections, moments = _soc_projections(soc, calc, theta, phi)
        magnetization = np.einsum("k,kn,knv->v", weights, occupations, soc.spin_projections())
        theta_r, phi_r = np.deg2rad([theta, phi])
        axis = np.array(
            [np.sin(theta_r) * np.cos(phi_r), np.sin(theta_r) * np.sin(phi_r), np.cos(theta_r)]
        )
        # Transverse spin components of a collinear source depend on the degenerate-state basis.
        magnetization = axis * (magnetization @ axis)
        band_gap, cbm, vbm = _get_band_edges(eigenvalues, weights, soc.fermi_level)

    # SOC leaves the scalar density and its electrostatic potentials frozen.
    outputs = get_calculation_outputs(source, parse_projected_eigen=False)
    outputs.energy += correction
    outputs.efermi = float(soc.fermi_level)
    outputs.eigenvalues = eigenvalues
    outputs.projected_eigenvalues = {Spin.up: projections}
    outputs.kpoint_coords = np.asarray(soc.bzwfs.ibz.bz.kpt_Kc)
    outputs.kpoint_weights = weights
    outputs.magnetization = magnetization
    outputs.structure.add_site_property("final_magmom", moments.tolist())
    outputs.band_gap, outputs.cbm, outputs.vbm = band_gap, cbm, vbm
    outputs.run_metadata = copy.deepcopy(outputs.run_metadata)
    outputs.run_metadata["gpaw_parameters"]["doped_soc"] = {"method": "force_theorem", **settings}
    outputs.run_metadata["non_scf_soc"] = {
        "version": 1,
        # relative path, so that calculations can be moved (resolved first, as paths may include symlinks):
        "source": os.path.relpath(os.path.realpath(source), os.path.realpath(output_path)),
        "scalar_energy": outputs.energy - correction,
        "energy_correction": correction,
        "reference_band_entropy_extrapolation": reference_energy,
        "soc_band_entropy_extrapolation": soc_energy,
        "scalar_nbands": scalar_nbands,
        "soc_nbands": occupations.shape[1],
        "nelect": nelect,
    }
    if pressure is not None:
        outputs.run_metadata["non_scf_soc"]["scalar_pressure"] = pressure
    output_dir = Path(output_path)
    outputs.directory = str(output_dir)
    if world.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        temporary = output_dir / "soc.tmp.json.gz"
        dumpfn(outputs, temporary)
        os.replace(temporary, output_dir / SOC_FILENAME)
    world.barrier()
    return outputs
