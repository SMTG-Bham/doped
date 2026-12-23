"""
Generate GPAW defect and competing-phase calculation inputs.
"""

import copy
import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from monty.serialization import loadfn
from pymatgen.core.structure import Structure
from pymatgen.io.cif import CifWriter
from pymatgen.io.vasp.inputs import Kpoints
from pymatgen.util.typing import PathLike

from doped.core import DefectEntry, _get_bulk_supercell, _get_defect_supercell
from doped.io.gpaw.soc import _soc_settings
from doped.io.inputs import DefectsSetBase, _get_bulk_folder_name, _get_competing_phase_magnetization

if TYPE_CHECKING:
    from doped.chemical_potentials import CompetingPhases

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
default_gpaw_settings = loadfn(os.path.join(_MODULE_DIR, "GPAW_sets/GPAW_DefectSet.yaml"))
"""
Default GPAW settings for defect and bulk supercell calculations, from
|GPAW_DefectSet.yaml|.
"""


def _gpaw_settings_to_dicts(gpaw_settings: dict[str, Any] | None) -> dict[str, Any]:
    """
    Convert GPAW parameter objects in ``gpaw_settings`` (e.g. ``PW(400)`` or
    ``Davidson(3)``) to their ``todict()`` forms (as ASE does when saving
    calculator parameters), and paths (e.g. for ``txt``) to strings, so that
    they can be written to the generated scripts and serialised to JSON.
    """
    return {
        key: (
            value.todict()
            if hasattr(value, "todict")
            else os.fspath(value)
            if isinstance(value, os.PathLike)
            else value
        )
        for key, value in (gpaw_settings or {}).items()
    }


class DefectDictSet:
    """
    Class for generating the input files (``structure.cif`` and a GPAW Python
    script) for a single defect supercell calculation with GPAW.
    """

    def __init__(
        self,
        structure: Structure,
        charge_state: int = 0,
        gpaw_settings: dict[str, Any] | None = None,
        calculation_type: Literal["relax", "singlepoint"] = "relax",
        relax_cell: bool = False,
        previous_stage: PathLike | None = None,
    ):
        """
        Args:
            structure (|Structure|):
                ``pymatgen`` |Structure| object of the defect supercell.
            charge_state (int):
                Charge state of the defect, which sets GPAW's ``charge``
                parameter. Default is 0.
            gpaw_settings (dict):
                Dictionary of GPAW settings, which override the defaults in
                |GPAW_DefectSet.yaml| (:data:`default_gpaw_settings`); e.g. set
                ``"occupations": None`` for GPAW's own default smearing
                (Fermi-Dirac smearing of 0.1 eV for periodic systems, intended
                for metals) rather than Gaussian smearing of 0.05 eV.
                Relaxations use the ``"fmax"`` and ``"optimizer"`` settings;
                any ``ase.optimize`` (or ``ase.optimize.precon``) optimizer, as
                a name or a dict of its name and keyword arguments, with the
                default ``PreconLBFGS`` settings tuned for defect relaxations
                in https://github.com/ddmms/ml-peg/pull/863. GPAW parameter
                objects (e.g. ``PW(400)``) are converted to their ``todict()``
                forms. Initial magnetic moments can be set with
                ``"initial_magnetic_moments"``, as one value per site in a list
                matching the structure order, or as a ``{element: moment}``
                dict (unlisted elements set to zero).
            calculation_type (str):
                Type of calculation script to generate. Supported values are
                "relax" (default) and "singlepoint". The relaxation script
                (``relax.py``) continues from the last frame of ``relax.traj``
                if present (e.g. when resubmitting a timed-out calculation),
                otherwise starting from ``structure.cif``.
            relax_cell (bool):
                Relax the cell as well as atomic positions, using ASE's
                ``FrechetCellFilter``. Default is ``False``, as required for
                defect supercells. Currently restricted to non-hybrid
                plane-wave calculations; converge the cutoff for stress.
            previous_stage (PathLike):
                Optional preceding relaxation directory, relative to this
                calculation folder. If no local trajectory frames exist,
                start from its ``relaxed.gpw`` geometry. A local trajectory
                always takes precedence. Used by :class:`DefectRelaxSet`;
                only supported for relaxations. Default is ``None``.
        """
        # (settings which would be repeated in the generated ``GPAW()`` & optimizer calls):
        if "charge" in (gpaw_settings or {}):
            raise ValueError("Set the charge with `charge_state`, not gpaw_settings['charge'].")
        optimizer = (gpaw_settings or {}).get("optimizer")
        if isinstance(optimizer, dict) and {"trajectory", "append_trajectory"} & optimizer.keys():
            raise ValueError(
                "The relaxation trajectory (relax.traj, which is continued if present) is set by doped, "
                "so cannot be set in gpaw_settings['optimizer']."
            )
        if calculation_type not in {"relax", "singlepoint"}:
            raise ValueError("calculation_type must be 'relax' or 'singlepoint'")
        if relax_cell and calculation_type != "relax":
            raise ValueError("relax_cell=True requires calculation_type='relax'.")
        if previous_stage is not None and calculation_type != "relax":
            raise ValueError("previous_stage requires calculation_type='relax'.")

        self.structure = structure
        self.charge_state = charge_state
        self.gpaw_settings = _gpaw_settings_to_dicts(gpaw_settings)
        self.calculation_type = calculation_type
        self.relax_cell = relax_cell
        self.previous_stage = os.fspath(previous_stage) if previous_stage is not None else None

    def write_input(
        self,
        output_path: str,
        filename: str | None = None,
        make_dir_if_not_present: bool = True,
        rattle: bool = False,
        stdev: float | None = None,
        d_min: float | None = None,
        positions: bool = True,
    ):
        """
        Writes the input files (structure and script) to a directory.

        Args:
            output_path (str):
                Directory to write the input files to.
            filename (str):
                Name of the GPAW script. Default (``None``) is
                ``"<calculation_type>.py"``; i.e. ``relax.py`` or
                ``singlepoint.py``.
            make_dir_if_not_present (bool):
                Whether to create the directory (and the whole path) if it is
                not present. Default is ``True``.
            rattle (bool):
                Apply random displacements to all atomic positions in the
                written structure (if ``positions=True``) using the
                |ShakeNBreak| rattling algorithm; i.e. with the displacement
                distances randomly drawn from a Gaussian distribution of
                standard deviation equal to 10% of the nearest neighbour
                distance and using a Monte Carlo algorithm to penalise
                displacements that bring atoms closer than 80% of the nearest
                neighbour distance. For relaxations, this is intended to
                partially aid location of lower-energy broken-symmetry
                structures, but is far less effective than |ShakeNBreak| or
                more comprehensive energy landscape exploration strategies.
                For single-points, this can be used to e.g. generate training
                data for machine-learned potentials. Default is ``False``.
            stdev (float):
                Standard deviation (in Å) of the Gaussian distribution for the
                ``rattle`` displacements. Default (``None``) is 10% of the
                nearest neighbour distance.
            d_min (float):
                Minimum interatomic distance (in Å) for the ``rattle``
                displacements. Default (``None``) is 80% of the nearest
                neighbour distance.
            positions (bool):
                Write ``structure.cif`` from the supplied structure. Default
                is ``True``. Set ``False`` to retain a previously copied
                relaxation geometry, or add one before running the script.
        """
        # Generate the Python script first, so that invalid settings raise before anything is written
        structure_filename = "structure.cif"
        script_content = self._generate_script(structure_filename)

        if make_dir_if_not_present:
            os.makedirs(output_path, exist_ok=True)
        elif not os.path.isdir(output_path):
            raise FileNotFoundError(f"Output directory does not exist: {output_path}")

        if filename is None:
            filename = f"{self.calculation_type}.py"

        trajectory = os.path.join(output_path, "relax.traj")
        if self.calculation_type == "relax" and os.path.exists(trajectory):
            warnings.warn(
                f"{trajectory} already exists, so the relaxation will continue from its last frame (if "
                f"any) rather than the newly-written {structure_filename}. Delete it to start from "
                f"{structure_filename}."
            )

        structure = self.structure
        if positions and rattle:
            try:
                from shakenbreak.distortions import rattle as SnB_rattle
            except ImportError as e:
                raise ImportError(
                    "ShakeNBreak must be installed (pip install shakenbreak) to use the rattle option!"
                ) from e
            structure = SnB_rattle(structure, stdev=stdev, d_min=d_min)

        if positions:
            writer = CifWriter(structure)  # no symprec arg -- reduces supercells to primitives
            writer.write_file(os.path.join(output_path, structure_filename))

        with open(os.path.join(output_path, filename), "w") as f:
            f.write(script_content)

    def _generate_script(self, structure_filename: str) -> str:
        """
        Generates the content of the GPAW script.
        """
        settings = default_gpaw_settings | self.gpaw_settings | {"charge": self.charge_state}
        # settings used by the script itself, with the rest passed directly to ``GPAW()``:
        optimizer, fmax = settings.pop("optimizer"), settings.pop("fmax")
        magmoms = settings.pop("initial_magnetic_moments", None)
        if isinstance(magmoms, dict):  # {element: moment}, expanded for this supercell
            magmoms = [magmoms.get(site.specie.symbol, 0.0) for site in self.structure]
        if magmoms is not None and len(magmoms) != len(self.structure):
            raise ValueError(
                f"initial_magnetic_moments must contain one value per atom ({len(self.structure)} values "
                f"required)"
            )
        magmoms_line = (
            "" if magmoms is None else f"atoms.set_initial_magnetic_moments({list(magmoms)!r})\n"
        )
        gpaw_kwargs = ",\n    ".join(f"{key}={value!r}" for key, value in settings.items())

        # GPAW only supports these hybrid functionals in plane-wave mode (failing at run time otherwise, or
        # silently omitting the exact exchange in FD mode, as of GPAW 26.11.0):
        xc, mode = (  # (names, or dicts of their names & parameters)
            value if isinstance(value, dict) else {"name": value}
            for value in (settings.get("xc"), settings.get("mode"))
        )
        # GPAW uses its PW-only hybrid implementation for these, or any with the ``"pw"`` xc backend:
        needs_pw_mode = xc.get("name") in {"HSE03", "HSE06", "YS-PBE0"} or xc.get("backend") == "pw"
        if needs_pw_mode and mode.get("name") != "pw":
            raise ValueError(
                f"GPAW only supports the {xc.get('name')} hybrid functional in plane-wave mode, so set "
                f"'mode' to 'pw', or 'xc' to a non-hybrid functional (e.g. 'PBE'; the default is HSE06), "
                f"in gpaw_settings."
            )

        if self.relax_cell and (
            mode.get("name") != "pw"
            or needs_pw_mode
            or xc.get("name") in {"EXX", "PBE0", "B3LYP"}
            or str(xc.get("name", "")).startswith("HYB_")
            or "fraction" in xc
        ):
            raise ValueError(
                "Cell relaxation is only supported for non-hybrid plane-wave GPAW calculations. "
                "Use e.g. xc='PBE' with a stress-converged cutoff, or relax_cell=False for fixed-cell "
                "atomic relaxation before a consistent final single-point calculation."
            )

        if self.calculation_type == "relax":
            optimizer = optimizer.copy() if isinstance(optimizer, dict) else {"name": optimizer}
            name = optimizer.pop("name")
            module = "ase.optimize.precon" if name.startswith("Precon") else "ase.optimize"
            extra_imports = f"from {module} import {name}\n"
            if self.relax_cell:
                extra_imports += "from ase.filters import FrechetCellFilter\n"
            optimizer_kwargs = "".join(f"{key}={value!r}, " for key, value in optimizer.items())
            target = "FrechetCellFilter(atoms)" if self.relax_cell else "atoms"
            dyn = (
                f"dyn = {name}({target}, {optimizer_kwargs}"
                "trajectory='relax.traj', append_trajectory=True)"
            )
            # Continue from the last frame of a previous (e.g. timed-out) relaxation if present:
            read_structure = (
                "frames = read('relax.traj', ':') if os.path.isfile('relax.traj') and "
                # runs interrupted before the first step may leave empty or header-only trajectories,
                # depending on the ASE version:
                "os.path.getsize('relax.traj') else []"
            )
            if self.previous_stage is not None:
                previous_output = f"{self.previous_stage}/relaxed.gpw"
                message = (
                    f"Missing preceding GPAW relaxation output {previous_output!r}. "
                    "Run the preceding stage, or use the generated run.py driver."
                )
                read_structure += (
                    "\nif frames:\n"
                    "    atoms = frames[-1]\n"
                    "else:\n"
                    f"    if not os.path.isfile({previous_output!r}):\n"
                    f"        raise FileNotFoundError({message!r})\n"
                    f"    atoms = read({previous_output!r}).copy()"
                )
            else:
                read_structure += f"\natoms = frames[-1] if frames else read('{structure_filename}')"
            calculation_block = f"""
# Relaxation
{dyn}
try:
    dyn.run(fmax={fmax})
except RuntimeError as exc:  # e.g. a failed line search (from SCF noise), so restart the optimizer
    print(f"{{exc}}; restarting the optimizer")
    {dyn}
    dyn.run(fmax={fmax})

# Save the final state
energy = atoms.get_potential_energy()
calc.write('relaxed.gpw')
"""
        else:
            extra_imports = ""
            read_structure = f"atoms = read('{structure_filename}')"
            calculation_block = """
# Static single-point calculation
energy = atoms.get_potential_energy()
calc.write('singlepoint.gpw')
"""

        return f"""
import os

from ase.io import read
from gpaw import GPAW
{extra_imports}

# Read structure
{read_structure}
{magmoms_line}

# Setup calculator
calc = GPAW(
    {gpaw_kwargs},
)

atoms.calc = calc

print("Starting calculation...")
{calculation_block}
print(f"Final Energy: {{energy}} eV")
"""


def _soc_scalar_settings(gpaw_settings: dict | None) -> dict:
    """
    Validate scalar SOC settings without modifying the supplied dictionary.
    """
    settings = copy.deepcopy(_gpaw_settings_to_dicts(gpaw_settings))
    mode = settings.get("mode", {})
    if isinstance(mode, dict) and mode.get("soc"):
        raise ValueError("Non-SCF SOC needs a scalar source; omit mode['soc'] and use soc=True.")
    if (settings.get("occupations") or {}).get("fixmagmom"):
        raise NotImplementedError("Non-SCF SOC requires a common Fermi level; fixmagmom is unsupported.")
    xc = settings.get("xc", default_gpaw_settings["xc"])
    name = xc.get("name", "") if isinstance(xc, dict) else xc
    meta_gga = str(name).upper() in {"SCAN", "RSCAN", "R2SCAN", "TPSS", "REVTPSS", "M06-L"}
    meta_gga |= "MGGA_" in str(name).upper()
    if not meta_gga:
        try:
            from gpaw.xc import XC
        except ImportError:  # input generation also works without GPAW installed
            pass
        else:
            meta_gga = XC(xc).type == "MGGA"
    if meta_gga:
        raise NotImplementedError("GPAW non-SCF SOC does not support meta-GGA scalar sources.")
    settings.setdefault("nbands", "200%")
    return settings


class SOCSet:
    """
    Generate a non-SCF SOC post-processing script for a scalar GPAW restart.
    """

    def __init__(self, source: PathLike, soc_settings: dict | None = None):
        """
        Args:
            source (PathLike):
                Scalar restart, relative to the SOC calculation directory.
            soc_settings (dict):
                Optional ``theta`` / ``phi`` angles (degrees), and ``zora``
                (bool). See :func:`doped.io.gpaw.soc.run_soc_calculation`.
        """
        self.source = os.fspath(source)
        self.soc_settings = _soc_settings(soc_settings)

    def _generate_script(self, structure_filename: str = "structure.cif") -> str:
        """
        Generate the SOC script; the geometry is read from the scalar source.
        """
        settings = _soc_settings(self.soc_settings)
        return (
            "from doped.io.gpaw.soc import run_soc_calculation\n\n"
            f"outputs = run_soc_calculation({self.source!r}, **{settings!r})\n"
            'print(f"Non-SCF SOC energy: {outputs.energy} eV")\n'
        )

    def write_input(
        self, output_path: PathLike, filename: str | None = None, make_dir_if_not_present: bool = True
    ) -> None:
        """
        Write ``soc.py``; run it inside the SOC calculation directory.

        Args:
            output_path (PathLike):
                SOC calculation directory.
            filename (str):
                Script name. Default ``"soc.py"``.
            make_dir_if_not_present (bool):
                Create the directory if needed. Default True.
        """
        script = self._generate_script()
        root = Path(output_path)
        if make_dir_if_not_present:
            root.mkdir(parents=True, exist_ok=True)
        (root / (filename or "soc.py")).write_text(script)


class SOCSinglePointSet(DefectDictSet):
    """
    A static scalar GPAW reference followed by non-SCF SOC post-processing.
    """

    def __init__(
        self,
        structure: Structure,
        charge_state: int = 0,
        gpaw_settings: dict | None = None,
        soc_settings: dict | None = None,
        relax_cell: bool = False,
    ):
        """
        Args:
            structure (Structure):
                Scalar reference structure, as for :class:`DefectDictSet`.
            charge_state (int):
                GPAW charge state. Default zero.
            gpaw_settings (dict):
                Scalar calculator settings. Empty bands default to ``"200%"``.
            soc_settings (dict):
                Optional ``theta``, ``phi`` and ``zora`` settings.
            relax_cell (bool):
                Must be False; this is a static calculation.
        """
        super().__init__(
            structure,
            charge_state,
            _soc_scalar_settings(gpaw_settings),
            calculation_type="singlepoint",
            relax_cell=relax_cell,
        )
        self.soc_set = SOCSet("../gpaw_std/singlepoint.gpw", soc_settings)

    def write_input(  # type: ignore[override]  # ``rattle`` options in ``kwargs``
        self,
        output_path: str,
        filename: str | None = None,
        make_dir_if_not_present: bool = True,
        *,
        positions: bool = True,
        **kwargs,
    ) -> None:
        """
        Write the scalar single point (in ``gpaw_std/``), ``gpaw_soc/soc.py``
        and a ``run.py`` driver (or ``filename``).

        Args:
            output_path (str):
                Directory to write the stage folders and driver to.
            filename (str):
                Name of the driver script. Default (``None``) is ``"run.py"``.
            make_dir_if_not_present (bool):
                Whether to create the directory (and the whole path) if it is
                not present. Default is ``True``.
            positions (bool):
                Write ``structure.cif`` in ``gpaw_std/`` from the supplied
                structure. Default is ``True``. Set ``False`` to retain a
                previously copied relaxation geometry, or add one before
                running the script.
            **kwargs:
                Additional keyword arguments for
                :meth:`DefectDictSet.write_input`; i.e. ``rattle``, ``stdev``
                and ``d_min``, to apply random displacements to the structure
                (not applied by default).
        """
        self.soc_set._generate_script()
        root = Path(output_path)
        if not make_dir_if_not_present and not root.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {output_path}")
        super().write_input(str(root / "gpaw_std"), positions=positions, **kwargs)
        self.soc_set.write_input(root / "gpaw_soc")
        (root / (filename or "run.py")).write_text("""from contextlib import chdir
from pathlib import Path
from runpy import run_path
from gpaw.mpi import world
from doped.io.gpaw.soc import SOC_FILENAME

root = Path(__file__).resolve().parent
if world.rank == 0:
    (root / "gpaw_soc" / SOC_FILENAME).unlink(missing_ok=True)
world.barrier()
with chdir(root / "gpaw_std"):
    result = run_path("singlepoint.py")
    result["atoms"].calc = None
    if hasattr(result["calc"], "close"):
        result["calc"].close()
world.barrier()
with chdir(root / "gpaw_soc"):
    run_path("soc.py")
world.barrier()
""")


class DefectRelaxSet:
    """
    GPAW Γ-only pre-relaxation followed by relaxation with the requested
    k-points, in ``gpaw_gam`` and ``gpaw_std`` subfolders.

    Each stage uses :class:`DefectDictSet`, including its interrupted-run
    trajectory handling. ``run.py`` executes the stages in order, without
    spawning new MPI processes. The full-k stage reads the preceding
    ``relaxed.gpw`` geometry only when it has no trajectory of its own.
    A Γ-only target calculation is written as a single ``gpaw_std`` stage.
    """

    def __init__(
        self,
        structure: Structure,
        charge_state: int = 0,
        gpaw_settings: dict[str, Any] | None = None,
        soc: bool = False,
        soc_settings: dict | None = None,
        gamma_pre_relax: bool = True,
    ):
        """
        Args:
            structure (Structure):
                Defect supercell, as for :class:`DefectDictSet`.
            charge_state (int):
                Charge state used for both stages. Default is zero.
            gpaw_settings (dict):
                Final-stage settings. The pre-relaxation uses the same
                settings with Gamma-only k-points. The structures retain
                their cell throughout. Default is ``None``.
            soc (bool):
                Append non-SCF SOC post-processing in ``gpaw_soc``. Default False.
            soc_settings (dict):
                Optional ``theta``, ``phi`` and ``zora`` SOC parameters.
                Requires ``soc=True``.
            gamma_pre_relax (bool):
                Include a Gamma pre-relaxation for a full-k target. Default True.
        """
        from ase.calculators.calculator import kpts2ndarray
        from pymatgen.io.ase import AseAtomsAdaptor

        self.structure = structure
        self.charge_state = charge_state
        self.gpaw_settings = (
            _soc_scalar_settings(gpaw_settings)
            if soc
            else copy.deepcopy(_gpaw_settings_to_dicts(gpaw_settings))
        )
        kpoints = kpts2ndarray(
            self.gpaw_settings.get("kpts", default_gpaw_settings["kpts"]),
            atoms=AseAtomsAdaptor.get_atoms(structure),
        )
        self.soc = soc
        self.soc_settings = _soc_settings(soc_settings) if soc else None
        if soc_settings is not None and not soc:
            raise ValueError("soc_settings requires soc=True.")
        self.stages: dict[str, DefectDictSet | SOCSet] = {}
        previous_stage = None
        if gamma_pre_relax and not (len(kpoints) == 1 and np.allclose(kpoints, 0)):
            gamma_settings = copy.deepcopy(_gpaw_settings_to_dicts(gpaw_settings))  # no SOC empty bands
            gamma_settings["kpts"] = {"size": (1, 1, 1), "gamma": True}
            self.stages["gpaw_gam"] = DefectDictSet(structure, charge_state, gamma_settings)
            previous_stage = "../gpaw_gam"
        self.stages["gpaw_std"] = DefectDictSet(
            structure, charge_state, self.gpaw_settings, previous_stage=previous_stage
        )
        if soc:
            self.stages["gpaw_soc"] = SOCSet("../gpaw_std/relaxed.gpw", self.soc_settings)

    def write_input(
        self,
        output_path: PathLike,
        filename: str | None = None,
        make_dir_if_not_present: bool = True,
        rattle: bool = False,
        stdev: float | None = None,
        d_min: float | None = None,
        positions: bool = True,
    ) -> None:
        """
        Write stage inputs and a ``run.py`` driver (or ``filename``).

        Later stages read the geometry output by the preceding stage. Rewriting
        inputs retains trajectories.

        Args:
            output_path (PathLike):
                Directory to write the stage folders and driver to.
            filename (str):
                Name of the driver script. Default (``None``) is ``"run.py"``.
            make_dir_if_not_present (bool):
                Whether to create the directory (and the whole path) if it is
                not present. Default is ``True``.
            rattle (bool):
                Apply random displacements to the atomic positions in the
                first-stage input structure (only), as described in
                :meth:`DefectDictSet.write_input`. Default is ``False``.
            stdev (float):
                Standard deviation (in Å) of the ``rattle`` displacements.
                Default (``None``) is 10% of the nearest neighbour distance.
            d_min (float):
                Minimum interatomic distance (in Å) for the ``rattle``
                displacements. Default (``None``) is 80% of the nearest
                neighbour distance.
            positions (bool):
                Write ``structure.cif`` in each relaxation stage folder.
                Default is ``True``.
        """
        for stage in self.stages.values():
            stage._generate_script("structure.cif")  # validate before creating any folders
        root = Path(output_path)
        if not make_dir_if_not_present and not root.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {output_path}")
        for index, (name, stage) in enumerate(self.stages.items()):
            if isinstance(stage, SOCSet):
                stage.write_input(root / name)
                continue
            stage.write_input(
                str(root / name),
                rattle=rattle and index == 0,
                stdev=stdev,
                d_min=d_min,
                positions=positions,
            )
        soc_import = "from doped.io.gpaw.soc import SOC_FILENAME\n" if self.soc else ""
        soc_cleanup = (
            """if world.rank == 0:
    (root / "gpaw_soc" / SOC_FILENAME).unlink(missing_ok=True)
world.barrier()
"""
            if self.soc
            else ""
        )
        driver = f'''"""Run GPAW relaxation stages in order, serially or within one MPI launch."""

from contextlib import chdir
from pathlib import Path
from runpy import run_path

from gpaw.mpi import world
{soc_import}
root = Path(__file__).resolve().parent
{soc_cleanup}for stage in {[name for name in self.stages if name != "gpaw_soc"]!r}:
    with chdir(root / stage):
        result = run_path("relax.py")
        try:
            if not result["dyn"].converged():
                raise RuntimeError(f"{{stage}} did not converge; later stages were not started.")
        finally:
            result["atoms"].calc = None
            if hasattr(result["calc"], "close"):
                result["calc"].close()
    world.barrier()
'''
        if self.soc:
            driver += """with chdir(root / "gpaw_soc"):
    run_path("soc.py")
world.barrier()
"""
        (root / (filename or "run.py")).write_text(driver)


class DefectsSet(DefectsSetBase):
    r"""
    Generate GPAW calculation input files for all defect supercells in a
    |DefectsGenerator| output (or any set of |DefectEntry|\ s), in the
    ``<defect name>/`` folder structure.

    The calculator-agnostic orchestration (naming, folder structure,
    multiprocessed writing and provenance serialisation) comes from
    :class:`~doped.io.inputs.DefectsSetBase`; this only builds and writes the
    per-defect :class:`DefectDictSet`\ s.
    """

    _input_set_name = "DefectDictSet"

    def __init__(
        self,
        defect_entries,
        gpaw_settings: dict[str, Any] | None = None,
        calculation_type: Literal["relax", "singlepoint"] = "relax",
        gamma_pre_relax: bool = False,
        soc: bool = False,
        soc_settings: dict | None = None,
    ):
        r"""
        Args:
            defect_entries (|DefectsGenerator|, dict/list of |DefectEntry|\ s, or |DefectEntry|):
                The defect entries for which to generate GPAW calculation
                inputs; see :class:`~doped.io.inputs.DefectsSetBase`.
            gpaw_settings (dict):
                ``GPAW`` settings for the generated calculation scripts; see
                :class:`DefectDictSet`. If using ``initial_magnetic_moments``,
                it must be given as a per-element dict (``{element: moment}``).
                Default is ``None``.
            calculation_type (str):
                Type of calculation script to generate, ``"relax"`` (default)
                or ``"singlepoint"``.
            gamma_pre_relax (bool):
                Use :class:`DefectRelaxSet` for Gamma-only pre-relaxation
                followed by full-k relaxation. Requires
                ``calculation_type="relax"``. Default is ``False`` (the
                existing single-calculation layout).
            soc (bool):
                Append non-SCF SOC to the defects and static bulk reference.
                Default False; independent of ``gamma_pre_relax``.
            soc_settings (dict):
                Optional ``theta``, ``phi`` and ``zora`` SOC parameters.
                Requires ``soc=True``.
        """
        initial_magnetic_moments = (gpaw_settings or {}).get("initial_magnetic_moments")
        if initial_magnetic_moments is not None and not isinstance(initial_magnetic_moments, dict):
            raise ValueError(
                "`initial_magnetic_moments` must be a {element: moment} dict with `DefectsSet`. Use "
                "`DefectDictSet` directly if you wish to use site-resolved initial magnetic moments."
            )
        if (gamma_pre_relax or soc) and calculation_type != "relax":
            raise ValueError("gamma_pre_relax=True or soc=True requires calculation_type='relax'.")
        if soc_settings is not None and not soc:
            raise ValueError("soc_settings requires soc=True.")

        self.gpaw_settings = _gpaw_settings_to_dicts(gpaw_settings)  # JSON-serialisable, for provenance
        self.calculation_type = calculation_type
        self.gamma_pre_relax = gamma_pre_relax
        self.soc = soc
        self.soc_settings = _soc_settings(soc_settings) if soc else None
        if gamma_pre_relax or soc:
            self._input_set_name = "DefectRelaxSet"
        super().__init__(defect_entries)

    def _defect_input_set(self, defect_entry: DefectEntry) -> DefectDictSet | DefectRelaxSet:
        """
        Build the :class:`DefectDictSet` for a single defect entry.
        """
        if self.gamma_pre_relax or self.soc:
            return DefectRelaxSet(
                _get_defect_supercell(defect_entry),
                charge_state=defect_entry.charge_state,
                gpaw_settings=self.gpaw_settings,
                soc=self.soc,
                soc_settings=self.soc_settings if self.soc else None,
                gamma_pre_relax=self.gamma_pre_relax,
            )
        return DefectDictSet(
            _get_defect_supercell(defect_entry),
            charge_state=defect_entry.charge_state,
            gpaw_settings=self.gpaw_settings,
            calculation_type=self.calculation_type,
        )

    @staticmethod
    def _write_defect(args: tuple) -> None:
        """
        Write the GPAW input files for a single defect.
        """
        defect_species, defect_input_set, output_path, _bulk, write_kwargs = args
        defect_input_set.write_input(os.path.join(output_path, defect_species), **dict(write_kwargs))

    def write_files(  # type: ignore[override]  # narrows the base signature's ``bulk`` (to a bool)
        self,
        output_path: PathLike = ".",
        rattle: bool | None = None,
        bulk: bool = True,
        processes: int | None = None,
        **kwargs,
    ):
        """
        Write GPAW input files (a calculation script and ``structure.cif``) to
        ``<output_path>/<defect name>/`` for every defect entry.

        Args:
            output_path (PathLike):
                Folder in which to create the defect calculation folders.
                Default is the current directory (".").
            rattle (bool):
                Whether to apply random displacements to all atomic positions
                in the written defect structures, using the |ShakeNBreak|
                rattling algorithm (see :meth:`DefectDictSet.write_input`).
                Default (``None``) is ``True`` for relaxations and ``False``
                for single-points. The reference bulk supercell is never
                rattled.
            bulk (bool):
                Whether to also write inputs for the (singlepoint) reference
                bulk supercell calculation, to ``{formula}_bulk``. Default is
                ``True``.
            processes (int):
                Number of processes to use for multiprocessed file writing.
                Default (``None``) sets this automatically.
            **kwargs:
                Additional keyword arguments for
                :meth:`DefectDictSet.write_input`, such as ``stdev`` and
                ``d_min`` to control the magnitude of the ``rattle``
                displacements.
        """
        if rattle is None:
            rattle = self.calculation_type == "relax"
        super().write_files(
            output_path=output_path, bulk=False, processes=processes, rattle=rattle, **kwargs
        )
        if bulk:  # write the neutral bulk reference once, with the same settings
            bulk_supercell = _get_bulk_supercell(next(iter(self.defect_entries.values())))
            bulk_class = SOCSinglePointSet if self.soc else DefectDictSet
            bulk_kwargs = (
                {"soc_settings": self.soc_settings} if self.soc else {"calculation_type": "singlepoint"}
            )
            bulk_class(
                bulk_supercell,
                gpaw_settings=self.gpaw_settings,
                **bulk_kwargs,
            ).write_input(os.path.join(output_path, _get_bulk_folder_name(bulk_supercell)), **kwargs)


def _competing_phase_set(
    entry,
    category: str,
    structure: Structure,
    density: float,
    gpaw_settings: dict | None,
    calculation_type: Literal["relax", "singlepoint"],
    tetrahedron: bool = False,
    relax_cell: bool = False,
    soc: bool = False,
    soc_settings: dict | None = None,
) -> DefectDictSet:
    """
    Build a neutral phase input set, preserving user calculator overrides.
    """
    from ase.calculators.calculator import kpts2ndarray
    from ase.dft.kpoints import get_monkhorst_pack_size_and_offset
    from pymatgen.io.ase import AseAtomsAdaptor

    if structure.properties.get("_is_nominal_structure"):
        raise ValueError(
            f"No crystal structure is available for {entry.name}; supply a real structure before "
            "generating runnable GPAW competing-phase inputs."
        )
    if not np.isfinite(density) or density <= 0:
        raise ValueError("k-point reciprocal densities must be positive finite numbers.")

    user_settings = copy.deepcopy(_gpaw_settings_to_dicts(gpaw_settings))
    settings = {"symmetry": {"point_group": True}, "spinpol": False, "optimizer": "BFGS"}
    if category == "molecules":
        kpts = {"size": (1, 1, 1), "gamma": True}
    else:
        # pymatgen accepts fractional densities, although its annotation currently says int:
        mesh = Kpoints.automatic_density_by_vol(
            structure,
            density,  # type: ignore[arg-type]
            force_gamma=True,
        ).kpts[0]
        kpts = user_settings.get("kpts", {"size": tuple(int(n) for n in mesh), "gamma": True})
    settings["kpts"] = kpts
    settings["occupations"] = (
        {"name": "methfessel-paxton", "order": 1, "width": 0.2}
        if category == "metals"
        else {"name": "methfessel-paxton", "order": 0, "width": 0.05}
    )
    if category == "metals":
        settings["nbands"] = "200%"
    if tetrahedron and category == "non-metals" and "occupations" not in user_settings:
        try:
            mesh, _ = get_monkhorst_pack_size_and_offset(
                kpts2ndarray(kpts, atoms=AseAtomsAdaptor.get_atoms(structure))
            )
        except ValueError:  # irregular lists cannot use the tetrahedron method
            mesh = np.ones(3, dtype=int)
        if np.all(mesh >= 2):
            settings["occupations"] = {"name": "tetrahedron-method"}

    # Use the magnetic order of the magnetism-aware primitive cell supplied by CompetingPhases.
    # If only a total moment was recorded, seed that moment uniformly; it is not constrained.
    magmoms = structure.site_properties.get("magmom", [])
    total = _get_competing_phase_magnetization(entry, structure)
    if not np.any(magmoms) and total is not None and abs(total) > 0.1:
        magmoms = [total / len(structure)] * len(structure)
    user_magmoms = user_settings.pop("initial_magnetic_moments", None)
    if isinstance(user_magmoms, dict):
        seeds = magmoms if len(magmoms) else [0.0] * len(structure)
        magmoms = [
            user_magmoms.get(site.specie.symbol, m) for site, m in zip(structure, seeds, strict=True)
        ]
    elif user_magmoms is not None:
        magmoms = user_magmoms
    settings["spinpol"] = bool(np.any(magmoms))
    if len(magmoms) and user_settings.get("spinpol", settings["spinpol"]):
        settings["initial_magnetic_moments"] = np.asarray(magmoms).tolist()
    settings.update(user_settings)
    if category == "molecules":  # isolated reference: always Gamma-only, with a fixed vacuum cell
        settings["kpts"] = kpts

    input_class = SOCSinglePointSet if soc else DefectDictSet
    extra_kwargs = {"soc_settings": soc_settings} if soc else {"calculation_type": calculation_type}
    return input_class(
        structure,
        gpaw_settings=settings,
        **extra_kwargs,
        relax_cell=relax_cell and category != "molecules",
    )


def get_relaxation_sets(
    competing_phases: "CompetingPhases",
    kpoints_metals: float = 200.0,
    kpoints_nonmetals: float = 64.0,
    gpaw_settings: dict | None = None,
    extrinsic_only: bool = False,
    output_path: PathLike = "CompetingPhases",
    subfolder: PathLike = "Relax",
    relax_cell: bool = False,
) -> dict[str, DefectDictSet]:
    """
    Generate neutral competing-phase relaxation inputs (HSE06 by default).

    Uses ``CompetingPhases``' magnetism-aware primitive structures and phase
    categories. K-point densities are in k-points/Å⁻³, as in the VASP backend;
    ``gpaw_settings['kpts']`` overrides them for crystals. Molecules always
    use Gamma-only sampling and a fixed vacuum cell.

    Metals use first-order Methfessel-Paxton smearing of 0.2 eV; other phases
    use Gaussian smearing of 0.05 eV. Initial moments follow the structure's
    site moments, or the recorded total moment when site moments are absent.
    User ``gpaw_settings`` override these defaults, including spin settings.

    Atomic positions are relaxed at fixed cell by default (``relax_cell=False``).
    For volume/shape relaxation set ``relax_cell=True`` and use a non-hybrid
    plane-wave functional (e.g. ``gpaw_settings={'xc': 'PBE'}``) with a cutoff
    converged for stress. Hybrid cell relaxation is not supported. Use energy-
    consistent settings with the defects for final single-point calculations.

    Args:
        competing_phases (CompetingPhases):
            Phases whose real structures are used; missing structures are skipped.
        kpoints_metals (float):
            Metal reciprocal density in k-points/Å⁻³. Default 200.
        kpoints_nonmetals (float):
            Non-metal reciprocal density in k-points/Å⁻³. Default 64.
        gpaw_settings (dict):
            Calculator and optimizer overrides. Default ``None``.
        extrinsic_only (bool):
            Select only ``competing_phases.extrinsic_entries``. Default False.
        output_path (PathLike):
            Top-level directory. Default ``"CompetingPhases"``.
        subfolder (PathLike):
            Stage directory within each phase folder. Default ``"Relax"``.
        relax_cell (bool):
            Relax crystal cells with a non-hybrid PW functional. Default False.

    Returns:
        dict[str, DefectDictSet]:
            Output paths mapped to input sets, without writing files.
    """
    return _get_phase_sets(
        competing_phases,
        "relax",
        kpoints_metals,
        kpoints_nonmetals,
        gpaw_settings,
        extrinsic_only,
        output_path,
        subfolder,
        relax_cell=relax_cell,
    )


def get_singlepoint_sets(
    competing_phases: "CompetingPhases",
    kpoints_metals: float = 200.0,
    kpoints_nonmetals: float = 64.0,
    gpaw_settings: dict | None = None,
    extrinsic_only: bool = False,
    output_path: PathLike = "CompetingPhases",
    subfolder: PathLike = "SinglePoint",
    soc: bool | None = False,
    soc_settings: dict | None = None,
) -> dict[str, DefectDictSet]:
    """
    Generate final neutral GPAW phase single points (HSE06 by default).

    Arguments, structures, k-point densities and magnetisation follow
    :func:`get_relaxation_sets`. Uses tetrahedron occupations for regular
    non-metal meshes with at least two points along every direction; metals,
    sparse meshes and molecules use the relaxation smearing defaults. Explicit
    ``gpaw_settings['occupations']`` take precedence. With ``soc=True``, append
    non-SCF SOC post-processing using :class:`SOCSinglePointSet`. Optional
    ``soc_settings`` contains ``theta``, ``phi`` and ``zora``; there is no
    automatic SOC selection by atomic number.

    Args:
        competing_phases (CompetingPhases):
            Phases to calculate; missing structures are skipped.
        kpoints_metals (float):
            Metal reciprocal density in k-points/Å⁻³. Default 200.
        kpoints_nonmetals (float):
            Non-metal reciprocal density in k-points/Å⁻³. Default 64.
        gpaw_settings (dict):
            Calculator overrides. Metal and SOC sources default to
            ``nbands="200%"`` unless overridden. Default ``None``.
        extrinsic_only (bool):
            Select only extrinsic phases. Default False.
        output_path (PathLike):
            Top-level directory. Default ``"CompetingPhases"``.
        subfolder (PathLike):
            Stage directory within each phase folder. Default ``"SinglePoint"``.
        soc (bool):
            Append non-SCF SOC post-processing. Default False.
        soc_settings (dict):
            Optional SOC angles and ZORA setting. Requires ``soc=True``.

    Returns:
        dict[str, DefectDictSet]:
            Output paths mapped to scalar or SOC input sets, without writing
            files. Use :func:`write_singlepoint_files` to write scripts while
            preserving previously copied relaxed structures.
    """
    if soc_settings is not None and not soc:
        raise ValueError("soc_settings requires soc=True.")
    return _get_phase_sets(
        competing_phases,
        "singlepoint",
        kpoints_metals,
        kpoints_nonmetals,
        gpaw_settings,
        extrinsic_only,
        output_path,
        subfolder,
        tetrahedron=True,
        soc=bool(soc),
        soc_settings=soc_settings,
    )


def _get_phase_sets(
    competing_phases,
    calculation_type,
    kpoints_metals,
    kpoints_nonmetals,
    gpaw_settings,
    extrinsic_only,
    output_path,
    subfolder,
    **kwargs,
) -> dict[str, DefectDictSet]:
    """
    Shared phase iteration for relaxations and final single points.
    """
    sets = {}
    extrinsic_entries = getattr(competing_phases, "extrinsic_entries", [])
    for entry, category, structure, folder in competing_phases._iter_entries_with_categories():
        if extrinsic_only and entry not in extrinsic_entries:
            continue
        if structure.properties.get("_is_nominal_structure"):
            warnings.warn(
                f"Skipping GPAW inputs for {entry.name}: no real crystal structure is available."
            )
            continue
        density = kpoints_metals if category == "metals" else kpoints_nonmetals
        sets[os.path.join(output_path, folder, subfolder)] = _competing_phase_set(
            entry,
            category,
            structure,
            density,
            gpaw_settings,
            calculation_type,
            **kwargs,
        )
    return sets


def get_kpoint_convergence_sets(
    competing_phases: "CompetingPhases",
    kpoints_metals: tuple[float, float, float] = (40.0, 1000.0, 5.0),
    kpoints_nonmetals: tuple[float, float, float] = (5.0, 120.0, 5.0),
    gpaw_settings: dict | None = None,
    extrinsic_only: bool = False,
    output_path: PathLike = "CompetingPhases",
) -> dict[str, DefectDictSet]:
    """
    Generate PBE single points for phase k-point convergence testing.

    ``kpoints_metals`` / ``kpoints_nonmetals`` are ``(min, max, step)`` tuples
    of reciprocal densities (k-points/Å⁻³), with an exclusive upper bound.
    Only unique Gamma-centred meshes are generated. Molecules are skipped.
    Uses the relaxation smearing defaults; ``gpaw_settings`` can override
    calculator settings (including XC and occupations), but must not contain
    ``kpts``, since this function varies the k-point mesh.

    Args:
        competing_phases (CompetingPhases):
            Phases to test; molecules and missing structures are skipped.
        kpoints_metals (tuple[float, float, float]):
            Metal ``(min, max, step)`` densities. Default ``(40, 1000, 5)``.
        kpoints_nonmetals (tuple[float, float, float]):
            Non-metal density range. Default ``(5, 120, 5)``.
        gpaw_settings (dict):
            Calculator overrides, excluding ``kpts``. Default ``None``.
        extrinsic_only (bool):
            Select only extrinsic phases. Default False.
        output_path (PathLike):
            Top-level directory. Default ``"CompetingPhases"``.

    Returns:
        dict[str, DefectDictSet]:
            Unique mesh-test paths mapped to input sets, without writing files.
    """
    if "kpts" in (gpaw_settings or {}):
        raise ValueError("Do not set gpaw_settings['kpts'] when generating k-point convergence tests.")
    settings = {"xc": "PBE", **(gpaw_settings or {})}
    ranges = {"metals": kpoints_metals, "non-metals": kpoints_nonmetals}
    for values in ranges.values():
        if (
            len(values) != 3
            or not np.isfinite(values).all()
            or not (0 < values[0] < values[1] and values[2] > 0)
        ):
            raise ValueError(
                "k-point ranges must be finite (min, max, step), with 0 < min < max and step > 0."
            )
    sets = {}
    extrinsic_entries = getattr(competing_phases, "extrinsic_entries", [])
    for entry, category, structure, folder in competing_phases._iter_entries_with_categories():
        if category == "molecules" or (extrinsic_only and entry not in extrinsic_entries):
            continue
        if structure.properties.get("_is_nominal_structure"):
            warnings.warn(
                f"Skipping GPAW inputs for {entry.name}: no real crystal structure is available."
            )
            continue
        seen = set()
        for density in np.arange(*ranges[category]):
            input_set = _competing_phase_set(entry, category, structure, density, settings, "singlepoint")
            mesh = tuple(input_set.gpaw_settings["kpts"]["size"])
            if mesh in seen:
                continue
            seen.add(mesh)
            name = "k" + ",".join(str(n) for n in mesh)
            sets[os.path.join(output_path, folder, "kpoint_converge", name)] = input_set
    return sets


def write_input_sets(input_sets: dict[str, DefectDictSet], **kwargs) -> dict[str, DefectDictSet]:
    """
    Write phase scripts and CIFs; keyword arguments go to ``write_input``.

    Args:
        input_sets (dict[str, DefectDictSet]):
            Output directories mapped to input sets.
        **kwargs:
            Passed to each set's ``write_input``; e.g. ``positions=False``
            preserves existing structures. Structures are written by default.

    Returns:
        dict[str, DefectDictSet]:
            The supplied input sets, after writing their files.
    """
    for input_set in input_sets.values():
        input_set._generate_script("structure.cif")  # validate all sets before any files are written
    for folder, input_set in input_sets.items():
        if os.path.exists(folder):
            warnings.warn(f"Output folder {folder} already exists. Overwriting files.")
        input_set.write_input(folder, **kwargs)
    return input_sets


def _write_phase_files(generator, competing_phases, kwargs):
    """
    Separate per-file writer options from calculation-generation options.
    """
    write_kwargs = {
        name: kwargs.pop(name)
        for name in ("filename", "make_dir_if_not_present", "rattle", "stdev", "d_min", "positions")
        if name in kwargs
    }
    return write_input_sets(generator(competing_phases, **kwargs), **write_kwargs)


def write_relaxation_files(competing_phases: "CompetingPhases", **kwargs) -> dict[str, DefectDictSet]:
    """
    Generate and write phase relaxations; see :func:`get_relaxation_sets`.

    Args:
        competing_phases (CompetingPhases):
            Phases to relax.
        **kwargs:
            Passed to :func:`get_relaxation_sets` or ``write_input``.

    Returns:
        dict[str, DefectDictSet]:
            Written output paths mapped to input sets.
    """
    return _write_phase_files(get_relaxation_sets, competing_phases, kwargs)


def write_singlepoint_files(competing_phases: "CompetingPhases", **kwargs) -> dict[str, DefectDictSet]:
    """
    Generate and write phase single points; see :func:`get_singlepoint_sets`.

    By default, only scripts are written. Add the relaxed ``structure.cif``
    to each calculation folder before running; rewriting scripts preserves
    any existing structures. Set ``positions=True`` to write the supplied
    phase structures as well.

    Args:
        competing_phases (CompetingPhases):
            Phases for final energy calculations.
        **kwargs:
            Passed to :func:`get_singlepoint_sets` or ``write_input``.
            ``positions`` defaults to ``False``.

    Returns:
        dict[str, DefectDictSet]:
            Written output paths mapped to scalar or SOC input sets.
    """
    kwargs.setdefault("positions", False)
    return _write_phase_files(get_singlepoint_sets, competing_phases, kwargs)


def write_kpoint_convergence_files(
    competing_phases: "CompetingPhases", **kwargs
) -> dict[str, DefectDictSet]:
    """
    Generate and write phase mesh tests; see
    :func:`get_kpoint_convergence_sets`.

    Args:
        competing_phases (CompetingPhases):
            Phases whose meshes are tested.
        **kwargs:
            Passed to :func:`get_kpoint_convergence_sets` or ``write_input``.

    Returns:
        dict[str, DefectDictSet]:
            Written mesh-test paths mapped to input sets.
    """
    return _write_phase_files(get_kpoint_convergence_sets, competing_phases, kwargs)
