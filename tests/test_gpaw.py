"""
Tests for the GPAW interface in ``doped.io.gpaw``.
"""

import contextlib
import copy
import os
import pickle
import runpy
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule
from ase.io import read
from ase.io.trajectory import Trajectory
from monty.json import MontyDecoder, MontyEncoder
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from pymatgen.electronic_structure.core import Spin
from pymatgen.electronic_structure.dos import FermiDos
from pymatgen.io.ase import AseAtomsAdaptor
from test_utils import (
    EXAMPLE_DIR,
    _run_func_and_capture_stdout_warnings,
    custom_mpl_image_compare,
    data_dir,
    gpaw_data_dir,
)

from doped.chemical_potentials import CompetingPhases, CompetingPhasesAnalyzer
from doped.core import _get_defect_supercell
from doped.generation import DefectsGenerator
from doped.io import get_calculation_outputs
from doped.io.gpaw.inputs import (
    DefectDictSet,
    DefectRelaxSet,
    DefectsSet,
    SOCSet,
    SOCSinglePointSet,
    default_gpaw_settings,
    write_input_sets,
)
from doped.io.gpaw.outputs import (
    _count_states,
    _find_gpaw_output,
    _get_band_edges,
    _get_eigenvalues,
    check_run_compatibility,
    get_competing_phase_entry,
    get_fermi_dos,
    get_gpaw_planar_averaged_potential,
    get_gpaw_site_potentials,
    get_planar_averaged_potentials,
    get_potentials_from_input,
    load_eigenvalue_outputs,
)
from doped.io.gpaw.soc import run_soc_calculation
from doped.io.inputs import _get_bulk_folder_name
from doped.io.outputs import nelect_from_eigenvalues
from doped.parsing import DefectParser, DefectsParser, _handle_charge_correction_errors
from doped.thermodynamics import DefectThermodynamics, FermiSolver
from doped.utils.eigenvalues import _is_noncollinear, get_band_edge_info


class GPAWTest(unittest.TestCase):
    def setUp(self):
        self.output_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.structure = Structure.from_file(os.path.join(data_dir, "Cu_prim_POSCAR"))

    def test_gpaw_defect_dict_set(self):
        relax_set = DefectDictSet(self.structure, charge_state=1)
        relax_set.write_input(self.output_dir)
        assert Structure.from_file(os.path.join(self.output_dir, "structure.cif")).matches(self.structure)
        content = Path(self.output_dir, "relax.py").read_text()
        assert "charge=1" in content
        assert "append_trajectory=True" in content  # continues an interrupted relaxation
        compile(content, "relax.py", "exec")  # valid Python

        # rewriting the inputs in a folder with a previous relaxation warns that it will be continued:
        Path(self.output_dir, "relax.traj").touch()
        with pytest.warns(UserWarning, match="relax.traj already exists"):
            relax_set.write_input(self.output_dir)

    def test_gpaw_default_settings(self):
        # the ``GPAW_DefectSet.yaml`` defaults are used unless overridden, and are not modified when
        # generating scripts:
        defaults = copy.deepcopy(default_gpaw_settings)
        content = DefectDictSet(self.structure)._generate_script("structure.cif")
        for expected in (
            "mode={'name': 'pw', 'ecut': 400},",
            "xc='HSE06',",
            "kpts={'size': [1, 1, 1], 'gamma': True},",
            "occupations={'name': 'methfessel-paxton', 'width': 0.05, 'order': 0},",
            "spinpol=True,",
            "symmetry={'point_group': False},",
            "from ase.optimize.precon import PreconLBFGS\n",
            "dyn = PreconLBFGS(atoms, precon='Exp', maxstep=0.2, trajectory=",
            "dyn.run(fmax=0.01)",
        ):
            assert expected in content
        for gpaw_settings in ({"mode": {"name": "lcao"}, "xc": "PBE"}, {"optimizer": "FIRE"}):
            DefectDictSet(self.structure, gpaw_settings=gpaw_settings)._generate_script("structure.cif")
        assert default_gpaw_settings == defaults

    def test_gpaw_defect_dict_set_custom(self):
        # including non-string ``xc`` (e.g. dict-form hybrid functional settings) and ``txt`` values:
        for gpaw_settings, *expected in (
            ({"kpts": {"size": (2, 2, 2), "gamma": True}}, "kpts={'size': (2, 2, 2), 'gamma': True},"),
            ({"xc": {"name": "HSE06", "backend": "pw"}}, "xc={'name': 'HSE06', 'backend': 'pw'},"),
            ({"txt": None}, "txt=None,"),
            ({"txt": Path("log.txt")}, "txt='log.txt',"),
            ({"occupations": None}, "occupations=None,"),  # GPAW's own default
            # optimizer names or {name & kwargs} dicts, from ``ase.optimize`` or ``ase.optimize.precon``:
            ({"optimizer": "FIRE"}, "from ase.optimize import FIRE\n", "dyn = FIRE(atoms, trajectory="),
            (
                {"optimizer": {"name": "PreconFIRE", "precon": "Exp"}},
                "from ase.optimize.precon import PreconFIRE\n",
                "dyn = PreconFIRE(atoms, precon='Exp', trajectory=",
            ),
        ):
            relax_set = DefectDictSet(self.structure, gpaw_settings=gpaw_settings)
            content = relax_set._generate_script("structure.cif")
            assert all(string in content for string in expected)

    def test_gpaw_defect_dict_set_lcao(self):
        gpaw_settings = {"mode": {"name": "lcao"}, "basis": "dzp", "xc": "PBE"}  # (no LCAO hybrids)
        content = DefectDictSet(self.structure, gpaw_settings=gpaw_settings)._generate_script(
            "structure.cif"
        )
        assert "mode={'name': 'lcao'}," in content
        assert "basis='dzp'," in content
        assert gpaw_settings == {"mode": {"name": "lcao"}, "basis": "dzp", "xc": "PBE"}  # not modified

    def test_gpaw_invalid_settings_write_nothing(self):
        # invalid settings raise before the output folder is created or any file is written:
        output_path = os.path.join(self.output_dir, "new_folder")
        for gpaw_settings, match in [
            ({"charge": 1}, r"gpaw_settings\['charge'\]"),  # set with ``charge_state`` instead
            ({"optimizer": {"name": "BFGS", "trajectory": "bfgs.traj"}}, "relaxation trajectory"),
            ({"initial_magnetic_moments": [1.0] * (len(self.structure) + 1)}, "one value per atom"),
            ({"mode": {"name": "lcao"}}, "the HSE06 hybrid functional in plane-wave mode"),  # default xc
        ]:
            with pytest.raises(ValueError, match=match):
                DefectDictSet(self.structure, gpaw_settings=gpaw_settings).write_input(output_path)
            assert not os.path.exists(output_path)

    def test_gpaw_singlepoint_set(self):
        singlepoint_set = DefectDictSet(self.structure, calculation_type="singlepoint")
        content = singlepoint_set._generate_script("structure.cif")
        assert "calc.write('singlepoint.gpw')" in content
        assert "dyn.run" not in content  # no relaxation
        compile(content, "singlepoint.py", "exec")  # valid Python

    def test_gpaw_initial_magnetic_moments(self):
        input_set = DefectDictSet(self.structure, gpaw_settings={"initial_magnetic_moments": [1.0]})
        content = input_set._generate_script("structure.cif")
        assert "atoms.set_initial_magnetic_moments([1.0])" in content  # (Cu_prim_POSCAR has one site)
        assert "initial_magnetic_moments=" not in content  # not passed to ``GPAW()``

        # per-element moments are expanded for the structure, with unlisted elements set to zero:
        structure = self.structure * (2, 1, 1)
        structure.replace(0, "Ni")
        input_set = DefectDictSet(structure, gpaw_settings={"initial_magnetic_moments": {"Ni": 2.0}})
        content = input_set._generate_script("structure.cif")
        assert "atoms.set_initial_magnetic_moments([2.0, 0.0])" in content

    def test_gpaw_defects_set(self):
        defect_gen = DefectsGenerator(self.structure)
        with pytest.raises(TypeError, match="unexpected_setting"):  # GPAW settings go in gpaw_settings
            DefectsSet(defect_gen, unexpected_setting=True)
        with pytest.raises(ValueError, match="dict with `DefectsSet`"):
            DefectsSet(defect_gen, gpaw_settings={"initial_magnetic_moments": [1.0]})

        DefectsSet(
            defect_gen,
            gpaw_settings={"mode": {"name": "pw", "ecut": 500}, "initial_magnetic_moments": {"Cu": 1.0}},
        ).write_files(output_path=self.output_dir, processes=1)
        bulk_structure = Structure.from_file(os.path.join(self.output_dir, "Cu_bulk", "structure.cif"))
        assert bulk_structure.matches(defect_gen.bulk_supercell)
        # defect structures rattled by default, but not the bulk (above):
        name, entry = next(iter(defect_gen.defect_entries.items()))
        unrattled = _get_defect_supercell(entry)
        rattled = Structure.from_file(os.path.join(self.output_dir, name, "structure.cif"))
        assert [site.specie.symbol for site in rattled] == [site.specie.symbol for site in unrattled]
        assert np.allclose(rattled.lattice.parameters, unrattled.lattice.parameters, atol=1e-5)
        assert 0 < np.mean([a.distance(b) for a, b in zip(rattled, unrattled, strict=True)]) < 0.5
        # ... unless ``rattle=False``, and only if ``rattle=True`` for single-points:
        for calculation_type, kwargs, expected in [
            ("relax", {"rattle": False}, False),
            ("singlepoint", {}, False),
            ("singlepoint", {"rattle": True}, True),
        ]:
            folder = os.path.join(self.output_dir, f"{calculation_type}_{expected}")
            DefectsSet({name: entry}, calculation_type=calculation_type).write_files(folder, **kwargs)
            for subfolder, structure, rattled in [
                (name, unrattled, expected),
                ("Cu_bulk", defect_gen.bulk_supercell, False),  # bulk never rattled
            ]:
                written = Structure.from_file(os.path.join(folder, subfolder, "structure.cif"))
                displacements = (written.frac_coords - structure.frac_coords + 0.5) % 1 - 0.5
                assert np.allclose(displacements, 0, atol=1e-6) != rattled

        # one (doped-named) folder per defect, plus the neutral bulk reference (static, regardless of the
        # defects' ``calculation_type``), with the settings forwarded and per-element moments expanded for
        # each supercell (which differ in size):
        scripts = {name: ("relax.py", e.charge_state) for name, e in defect_gen.defect_entries.items()}
        for folder, (script_name, charge) in (scripts | {"Cu_bulk": ("singlepoint.py", 0)}).items():
            folder_path = Path(self.output_dir, folder)
            assert sorted(os.listdir(folder_path)) == [script_name, "structure.cif"]
            script = (folder_path / script_name).read_text()
            n_atoms = len(Structure.from_file(folder_path / "structure.cif"))
            assert "mode={'name': 'pw', 'ecut': 500}," in script
            assert f"charge={charge}" in script
            assert f"atoms.set_initial_magnetic_moments({[1.0] * n_atoms!r})" in script

    def test_gpaw_parameter_objects(self):
        # GPAW parameter objects are converted to their ``todict()`` forms, giving runnable scripts (rather
        # than object reprs; see ``test_gpaw_end_to_end`` for ``DefectsSet``, and its JSON serialisation):
        gpaw = pytest.importorskip("gpaw")
        gpaw_settings = {"mode": gpaw.PW(400), "eigensolver": gpaw.Davidson(3)}
        DefectDictSet(self.structure, gpaw_settings=gpaw_settings).write_input(self.output_dir)
        content = Path(self.output_dir, "relax.py").read_text()
        assert "mode={'name': 'pw', 'ecut': 400" in content
        assert "eigensolver={'name': 'davidson', 'niter': 3}" in content
        _run_script_setup(Path(self.output_dir, "relax.py"))  # runs, with GPAW input validation

    def test_find_gpaw_output(self):
        calc_dir = os.path.join(self.output_dir, "calculation")
        os.makedirs(calc_dir)

        custom_output = os.path.join(calc_dir, "custom.gpw")
        Path(custom_output).touch()
        assert _find_gpaw_output(calc_dir) == custom_output

        relaxed_output = os.path.join(calc_dir, "relaxed.gpw")
        Path(relaxed_output).touch()
        assert _find_gpaw_output(calc_dir) == relaxed_output
        assert _find_gpaw_output(custom_output) == custom_output

    def test_gpaw_defects_parser(self):
        """
        Parse the MgO GPAW calculations with ``DefectsParser`` (structure-based
        naming, eFNV corrections and calculation metadata, with
        ``calculator="gpaw"`` so that later potential loading, e.g. for the FNV
        correction, dispatches to ``doped.io.gpaw.outputs``), cross-checked
        with the single-defect ``DefectParser``.
        """
        pytest.importorskip("gpaw")
        mgo_dir = os.path.join(gpaw_data_dir, "MgO")
        bulk_dir = os.path.join(mgo_dir, "bulk")
        dp = DefectsParser(  # default ``processes``, so this also covers the multiprocessing path
            output_path=mgo_dir,
            bulk_path=bulk_dir,
            dielectric=9.9934,
            calculator="gpaw",
            json_filename=False,  # don't write a parsed-dict JSON into the test data directory
        )
        expected_corrections = {  # names from structure analysis, so the unrelaxed folder doesn't collide
            "v_Mg_+1": -0.07238328,
            "v_Mg_-2": 1.13310384,
            "Mg_O_+1": 0.34266304,
            "Mg_O_unrelaxed_+1": 0.38129928,
        }
        corrections = {k: e.corrections["kumagai_charge_correction"] for k, e in dp.defect_dict.items()}
        assert corrections == pytest.approx(expected_corrections, abs=1e-3)
        for entry in dp.defect_dict.values():
            assert entry.calculation_metadata["calculator"] == "gpaw"
            run_metadata = entry.calculation_metadata["run_metadata"]
            assert run_metadata["defect_gpaw_parameters"]["mode"]["name"] == "pw"
            assert "charge" not in run_metadata["bulk_gpaw_parameters"]  # (defaults are omitted)
            # the bulk & defect calculations here differ only in charge, which is excluded:
            assert entry.calculation_metadata["mismatching_gpaw_parameters"] is False
            assert entry.calculation_metadata["relaxed point symmetry"]
            assert "eigenvalue_data" in entry.calculation_metadata  # parsed by default, for all entries

        # the single-defect parser (which parses the bulk itself) gives the same correction:
        entry = DefectParser.from_paths(
            os.path.join(mgo_dir, "Mg_O_unrelaxed"), bulk_dir, dielectric=9.9934, calculator="gpaw"
        ).defect_entry
        assert entry.corrections["kumagai_charge_correction"] == pytest.approx(0.38129928, abs=1e-3)
        assert "eigenvalue_data" in entry.calculation_metadata  # also parsed by default here

        # FNV (eFNV is used by default when parsing), with the planar-averaged potentials loaded from the
        # calculation folders (only physically valid for ``v_Mg_-2`` here, as ``v_Mg_+1`` and ``Mg_O_+1``
        # have delocalised carriers, but all tracked as regression values):
        expected_fnv = {"v_Mg_+1": -0.12709594, "v_Mg_-2": 1.20494505, "Mg_O_+1": 0.10265646}
        for name, expected in expected_fnv.items():
            entry = dp.defect_dict[name]
            entry.corrections.pop("kumagai_charge_correction")  # else warns of double-counting with eFNV
            entry.get_freysoldt_correction(
                defect_planar_averaged_potentials=entry.calculation_metadata["defect_path"],
                bulk_planar_averaged_potentials=bulk_dir,
            )
            assert entry.corrections["freysoldt_charge_correction"] == pytest.approx(expected, abs=1e-3)

        # the shallow state check for the charge-correction error warnings (here for all entries, with a
        # large stability tolerance) only uses already-parsed eigenvalue data, rather than loading it from
        # the calculation files (so that ``parse_projected_eigen=False`` is honoured throughout parsing):
        entries = copy.deepcopy(dp.defect_dict)
        for entry in entries.values():
            entry.calculation_metadata.pop("eigenvalue_data")
        _run_func_and_capture_stdout_warnings(
            _handle_charge_correction_errors, entries, 0.05, shallow_charge_stability_tolerance=1e3
        )
        assert all("eigenvalue_data" not in entry.calculation_metadata for entry in entries.values())

        # charge-correction errors (any, with ``error_tolerance=0``) and the mixed FNV/eFNV schemes are
        # still warned about without bulk band edges (with no charge-state stability filtering then):
        for entry in dp.defect_dict.values():
            for key in ("vbm", "cbm", "band_gap"):
                entry.calculation_metadata.pop(key)
        _, _, warnings = _run_func_and_capture_stdout_warnings(
            _handle_charge_correction_errors, dp.defect_dict, 0
        )
        _check_warnings(
            warnings,
            [
                ("Freysoldt (FNV) charge correction for certain defects", "v_Mg_-2", "Mg_O_+1"),
                ("Kumagai (eFNV) charge correction for certain defects", "Mg_O_unrelaxed_+1"),
                ("Freysoldt (FNV) charge correction scheme has been used for some defects",),
            ],
        )

    def test_gpaw_calculation_outputs(self):
        """
        Test ``get_calculation_outputs()``, the ``doped.io`` backend protocol
        entry point through which ``doped``'s generic machinery parses GPAW
        calculations, and the lazy loading of potentials from the calculation
        folder.
        """
        pytest.importorskip("gpaw")
        bulk_dir = os.path.join(gpaw_data_dir, "MgO", "bulk")
        bulk_outputs = get_calculation_outputs(bulk_dir, calculator="gpaw", label="bulk")
        assert bulk_outputs.calculator == "gpaw"
        assert bulk_outputs.projected_eigenvalues is not None  # parsed by default, if available
        assert bulk_outputs.charge == 0
        assert len(bulk_outputs.structure) == len(bulk_outputs.site_potentials)
        assert set(bulk_outputs.planar_averaged_potentials) == {0, 1, 2}
        assert bulk_outputs.converged_electronic
        assert bulk_outputs.nelect > 0
        assert (bulk_outputs.band_gap, bulk_outputs.vbm, bulk_outputs.cbm) == pytest.approx(
            (3.3648, 5.4150, 8.7798), abs=1e-3
        )
        assert bulk_outputs.vbm < bulk_outputs.efermi < bulk_outputs.cbm
        # the stored occupations are consistent with the electron count:
        assert nelect_from_eigenvalues(
            bulk_outputs.eigenvalues, bulk_outputs.kpoint_weights
        ) == pytest.approx(bulk_outputs.nelect)
        assert "gpaw_parameters" in bulk_outputs.run_metadata
        # eigenvalues are (n_kpoints, n_bands, 2), i.e. energy and occupancy, as pymatgen expects:
        assert all(eigs.ndim == 3 and eigs.shape[-1] == 2 for eigs in bulk_outputs.eigenvalues.values())
        assert len(bulk_outputs.kpoint_weights) == len(bulk_outputs.kpoint_coords)

        defect_outputs = get_calculation_outputs(
            os.path.join(gpaw_data_dir, "MgO", "v_Mg_-2"), calculator="gpaw", label="defect"
        )
        assert defect_outputs.charge == -2
        assert 0 < defect_outputs.band_gap < bulk_outputs.band_gap  # (occupied in-gap defect levels)
        assert len(defect_outputs.structure) == len(bulk_outputs.structure) - 1  # a vacancy

        # the potentials loaded lazily from the folder match (with string axis keys):
        np.testing.assert_allclose(
            get_potentials_from_input(bulk_dir, "site"), bulk_outputs.site_potentials
        )
        planar_potentials = get_potentials_from_input(bulk_dir)
        assert {int(axis) for axis in planar_potentials} == set(bulk_outputs.planar_averaged_potentials)
        for axis, potentials in planar_potentials.items():
            np.testing.assert_allclose(potentials, bulk_outputs.planar_averaged_potentials[int(axis)])
        # already-parsed potentials are returned as-is, and anything else is rejected:
        assert get_potentials_from_input(planar_potentials) is planar_potentials
        with pytest.raises(TypeError, match=r"bulk potentials input must be either a path"):
            get_potentials_from_input(12345, dir_type="bulk")

    def test_gpaw_graphene_2d_handling(self):
        """
        Test eFNV corrections for vacancy, interstitial and substitution
        defects in a highly anisotropic 2D supercell (graphene), with a
        metallic in- plane and vacuum-like out-of-plane dielectric response.
        """
        pytest.importorskip("gpaw")
        dp = DefectsParser(
            output_path=os.path.join(gpaw_data_dir, "Graphene"),
            dielectric=np.diag([1e6, 1e6, 1.0]),
            calculator="gpaw",
            json_filename=False,
        )
        corrections = {k: e.corrections["kumagai_charge_correction"] for k, e in dp.defect_dict.items()}
        # defect region radius reduced to sample the minimum number of inequivalent sites (4-7 sites here;
        # 2D slab), with Ewald sums evaluated in the eps^-1/2-scaled frame (converged w.r.t. ``accuracy``,
        # unlike in the original frame here):
        expected_corrections = {"v_C_+1": -0.98029169, "C_i_C3v_+4": -41.13482700, "N_C_-2": 5.56857059}
        assert corrections == pytest.approx(expected_corrections, abs=1e-3)


def _run_script_setup(script_path: Path) -> dict:
    """
    Run a generated GPAW script up to its calculation (reading the structure
    and setting up the calculator, with real GPAW input validation), in its
    folder, and return the script namespace.
    """
    namespace: dict = {}
    with contextlib.chdir(script_path.parent):
        exec(script_path.read_text().split("atoms.calc = calc")[0], namespace)
    return namespace


@pytest.mark.parametrize(
    "gpaw_settings",
    [
        {"mode": {"name": "lcao"}, "basis": "dzp", "xc": "PBE"},
        {"mode": {"name": "lcao"}, "basis": {"Cu": "dzp"}, "xc": "PBE"},
        {"mode": "lcao", "basis": "dzp", "xc": "PBE"},
    ],
)
def test_basis_script_initializes_gpaw(gpaw_settings, tmp_path):
    """
    Set up the GPAW calculator from the generated script, with real GPAW input
    validation.
    """
    pytest.importorskip("gpaw")
    structure = Structure.from_file(os.path.join(data_dir, "Cu_prim_POSCAR"))
    DefectDictSet(structure, gpaw_settings=gpaw_settings, calculation_type="singlepoint").write_input(
        tmp_path
    )
    basis = _run_script_setup(tmp_path / "singlepoint.py")["calc"].parameters.basis
    expected = gpaw_settings["basis"]
    assert basis == (expected if isinstance(expected, dict) else {"default": expected})  # (normalised)


def test_relax_script_continues_from_trajectory(tmp_path):
    """
    ``relax.py`` starts from the last frame of ``relax.traj`` if present (e.g.
    when resubmitting a timed-out relaxation), otherwise ``structure.cif``.
    """
    pytest.importorskip("gpaw")
    DefectDictSet(Structure.from_file(os.path.join(data_dir, "Cu_prim_POSCAR"))).write_input(tmp_path)
    atoms = read(tmp_path / "structure.cif")
    moved = atoms.copy()
    moved.positions += 0.1

    # no trajectory, an empty or header-only one (as left by a run interrupted before its first step, with
    # ASE < 3.27), then a previous relaxation:
    for frames, expected in ((None, atoms), (b"", atoms), ([], atoms), ([atoms, moved], moved)):
        if isinstance(frames, bytes):
            (tmp_path / "relax.traj").write_bytes(frames)
        elif frames is not None:
            with Trajectory(tmp_path / "relax.traj", "w") as trajectory:
                for frame in frames:
                    trajectory.write(frame)

        positions = _run_script_setup(tmp_path / "relax.py")["atoms"].positions
        np.testing.assert_allclose(positions, expected.positions)


def _gpaw_workflow_settings() -> dict:
    """
    GPAW settings for the end-to-end defect workflow tests (spin-paired, at
    Gamma, for speed), as GPAW parameter objects.
    """
    gpaw = pytest.importorskip("gpaw")
    return {"mode": gpaw.PW(300), "xc": "PBE", "eigensolver": gpaw.Davidson(3), "spinpol": False}


def _gpaw_defect_workflow(tmp_path: Path, supercell: Structure, names: tuple[str, ...], **kwargs):
    """
    Generate, write, run and parse GPAW calculations for the named defects in
    ``supercell``, with the ``_gpaw_workflow_settings()`` GPAW parameter
    objects (converted to their ``todict()`` forms for the generated scripts
    and the ``DefectsSet`` JSON). ``kwargs`` are passed to ``DefectsParser``.

    Returns the ``DefectsParser``, and the warnings from defect generation and
    parsing.
    """
    gpaw_settings = _gpaw_workflow_settings()
    defect_gen, _, generation_warnings = _run_func_and_capture_stdout_warnings(
        DefectsGenerator, supercell, generate_supercell=False
    )
    defects_set = DefectsSet([defect_gen[name] for name in names], gpaw_settings=gpaw_settings)
    defects_set.write_files(tmp_path, rattle=False)  # (unperturbed structures, for the expected results)
    stored = DefectsSet.from_json(tmp_path / defects_set.json_name).gpaw_settings
    assert stored == gpaw_settings | {k: gpaw_settings[k].todict() for k in ("mode", "eigensolver")}

    bulk_folder = _get_bulk_folder_name(defect_gen.bulk_supercell)
    for folder, script in [(name, "relax.py") for name in names] + [(bulk_folder, "singlepoint.py")]:
        with contextlib.chdir(tmp_path / folder):
            runpy.run_path(script)

    dp, _, parsing_warnings = _run_func_and_capture_stdout_warnings(  # finds the bulk folder itself
        DefectsParser, output_path=tmp_path, calculator="gpaw", **kwargs
    )
    assert set(dp.defect_dict) == set(names)
    for entry in dp.defect_dict.values():
        assert entry.calculation_metadata["mismatching_gpaw_parameters"] is False
    return dp, generation_warnings + parsing_warnings


def _check_warnings(warnings: list, expected: list[tuple[str, ...]]):
    """
    Check that the ``UserWarning`` messages in ``warnings`` comprise exactly
    one warning matching each tuple of substrings in ``expected``.
    """
    messages = [str(warning.message) for warning in warnings if issubclass(warning.category, UserWarning)]
    assert len(messages) == len(expected), messages
    for substrings in expected:
        assert sum(all(s in message for s in substrings) for message in messages) == 1, substrings


class GPAWCuEndToEndTest(unittest.TestCase):
    """
    End-to-end GPAW defect workflow (``_gpaw_defect_workflow``, run once for
    the class) for neutral defects in an 8-atom Cu supercell (metallic, so not
    charged).

    Includes an octahedral interstitial and a vacancy (which does not relax due
    to symmetry, with each other atom sitting midway between the vacancy and
    one of its periodic images).
    """

    @classmethod
    def setUpClass(cls):
        supercell = Structure.from_file(os.path.join(data_dir, "Cu_prim_POSCAR")) * 2
        tmp_path = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.names = ("v_Cu_0", "Cu_i_Oh_0")
        cls.dp, cls.warnings = _gpaw_defect_workflow(tmp_path, supercell, cls.names)
        cls.entries = [cls.dp.defect_dict[name] for name in cls.names]
        cls.chempots = {"Cu": cls.entries[0].bulk_entry.energy_per_atom}  # mu_Cu = bulk energy per atom

    def test_warnings(self):
        _check_warnings(  # (small supercell warnings)
            self.warnings,
            [
                ("minimum image distance = 5.06",),
                ("parsing v_Cu_0", "first coordination shell distance ~2.53"),
                ("parsing Cu_i_Oh_0", "first coordination shell distance ~2.01"),
                ("'v_Cu_0'", "'Cu_i_Oh_0'", "each encountered", "more than 10% of the 8 sites"),
            ],
        )

    def test_formation_energies(self):  # ~1 eV for the v_Cu, 6 eV for Cu_i, as expected for Cu
        formation_energies = [entry.formation_energy(chempots=self.chempots) for entry in self.entries]
        assert formation_energies == pytest.approx([0.914, 5.845], abs=0.01)

    def test_metallic_bulk_band_edges(self):
        # zero band gap from the degenerate, partially-filled levels at the Fermi level in this metallic
        # Gamma-only bulk supercell (where a Fermi-level partition gives a spurious 2.6 eV gap):
        metadata = self.entries[0].calculation_metadata
        assert metadata["band_gap"] == 0
        assert metadata["vbm"] == metadata["cbm"]

    def test_geometries(self):
        # unrelaxed vacancy (12 nearest neighbours at a/sqrt(2)), and symmetric outward relaxation of the
        # interstitial's 6 nearest neighbours (from a/2 = 1.79 Å):
        for entry, distances in zip(self.entries, ([2.53] * 12, [2.014] * 6), strict=True):
            neighbours = entry.defect_supercell.get_neighbors(entry.defect_supercell_site, 3)
            assert sorted(n.nn_distance for n in neighbours) == pytest.approx(distances, abs=0.01)
        assert self.entries[1].calculation_metadata["relaxed point symmetry"] == "Oh"


class GPAWMgOEndToEndTest(unittest.TestCase):
    """
    End-to-end GPAW defect workflow (``_gpaw_defect_workflow``, run once for
    the class) for charged defects (with eFNV corrections) in insulating MgO
    (3.65 eV band gap with these settings), in the 8-atom conventional cell.

    Includes neutral and charged vacancies (which, as in Cu, do not relax due
    to symmetry), and a charged interstitial (``v_O_+2`` is avoided, as its
    empty defect level is resonant with the valence band in this small cell).
    """

    dp: DefectsParser

    @classmethod
    def setUpClass(cls):
        supercell = Structure.from_spacegroup("Fm-3m", np.eye(3) * 4.21, ["Mg", "O"], [[0] * 3, [0.5] * 3])
        tmp_path = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.names = ("v_O_0", "v_Mg_0", "v_Mg_-2", "Mg_i_Td_+2")
        cls.dp, cls.warnings = _gpaw_defect_workflow(tmp_path, supercell, cls.names, dielectric=9.9934)
        cls.entries = [cls.dp.defect_dict[name] for name in cls.names]
        # mu_Mg + mu_O = E(MgO), at a moderately O-rich point within the MgO stability region for this
        # Gamma-only bulk energy (mu_O and mu_Mg 0.66 and 3.29 eV below the O2 and Mg metal energies from
        # separate GPAW calculations at these settings):
        mu = cls.entries[0].bulk_entry.energy_per_atom
        cls.chempots = {"Mg": mu - 3, "O": mu + 3}

    def test_bulk_settings_mismatch_warning(self):
        """
        Mismatching defect & bulk GPAW parameters (here with the bulk
        recalculated with LDA rather than PBE) are stored for each defect, and
        warned about once by ``DefectsParser``, naming the affected defects
        (with the per-defect warnings suppressed).
        """
        bulk_path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "MgO_bulk_LDA"
        bulk_structure = self.entries[0].bulk_entry.structure
        _run_phase_calculation(bulk_structure, bulk_path, {**_gpaw_workflow_settings(), "xc": "LDA"})
        dp, _, warnings = _run_func_and_capture_stdout_warnings(
            DefectsParser,
            output_path=self.dp.output_path,
            bulk_path=bulk_path,
            calculator="gpaw",
            dielectric=9.9934,
            json_filename=False,
        )
        assert set(dp.defect_dict) == set(self.names)
        for entry in dp.defect_dict.values():
            mismatches = entry.calculation_metadata["mismatching_gpaw_parameters"]
            assert mismatches == {"xc": ({"name": "PBE"}, {"name": "LDA"})}  # (defect, bulk)
        mismatch_warnings = [
            str(w.message) for w in warnings if "mismatching GPAW parameters" in str(w.message)
        ]
        assert len(mismatch_warnings) == 1, mismatch_warnings  # grouped, without the per-defect warnings
        assert mismatch_warnings[0].startswith(
            "There are mismatching GPAW parameters for (some of) your defect and bulk calculations"
        )
        assert all(
            f"{name}: {entry.calculation_metadata['mismatching_gpaw_parameters']}" in mismatch_warnings[0]
            for name, entry in dp.defect_dict.items()
        )

    def test_reoriented_supercells(self):
        """
        Defect supercells are re-oriented to match a bulk supercell with an
        equivalent but different cell definition (here with the origin shifted
        by half a lattice vector), with the eFNV and FNV charge corrections
        (the latter from the accordingly-transformed planar-averaged
        potentials) then matching those with the matching bulk supercell.
        """
        bulk_path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "MgO_bulk_shifted"
        bulk_structure = self.entries[0].bulk_entry.structure
        shifted_bulk = Structure(
            bulk_structure.lattice,
            bulk_structure.species,
            bulk_structure.frac_coords + np.array([0.5, 0, 0]),
        )
        _run_phase_calculation(shifted_bulk, bulk_path, _gpaw_workflow_settings())
        dp, _, warnings = _run_func_and_capture_stdout_warnings(
            DefectsParser,
            output_path=self.dp.output_path,
            bulk_path=bulk_path,
            calculator="gpaw",
            dielectric=9.9934,
            json_filename=False,
        )
        assert any("re-oriented to match the bulk supercell" in str(w.message) for w in warnings)

        def fnv_correction(entry):  # with the planar-averaged potentials loaded from the calculations
            correction, _, _ = _run_func_and_capture_stdout_warnings(  # (warns of large error estimates)
                copy.deepcopy(entry).get_freysoldt_correction,
                verbose=False,
                **{
                    f"{label}_planar_averaged_potentials": entry.calculation_metadata[f"{label}_path"]
                    for label in ("defect", "bulk")
                },
            )
            return correction.correction_energy

        for name in ("v_Mg_-2", "Mg_i_Td_+2"):
            entry, ref_entry = dp.defect_dict[name], self.dp.defect_dict[name]
            assert "defect_supercell_transformation" in entry.calculation_metadata
            assert "defect_supercell_transformation" not in ref_entry.calculation_metadata
            assert entry.defect_supercell.species == ref_entry.defect_supercell.species  # same site order
            assert entry.get_ediff() == pytest.approx(ref_entry.get_ediff(), abs=1e-3)  # with eFNV
            assert fnv_correction(entry) == pytest.approx(fnv_correction(ref_entry), abs=1e-3)

    def test_warnings(self):
        _check_warnings(  # (small supercell warnings)
            self.warnings,
            [
                ("minimum image distance = 4.21",),
                (
                    "parsing Mg_i_Td_+2",
                    "first coordination shell distance ~1.79",
                    "Fewer than 3 atomic sites lie outside the default eFNV defect region radius",
                ),
                ("'v_O_0'", "'v_Mg_0'", "'v_Mg_-2'", "each encountered", "shell distance ~2.10"),
                ("'v_O_0'", "'v_Mg_0'", "'v_Mg_-2'", "'Mg_i_Td_+2'", "each", "more than 10% of the 8"),
                ("Estimated error in the Kumagai (eFNV) charge correction", "v_Mg_-2: "),
            ],
        )

    def test_band_gap_corrections_formation_energies(self):
        assert self.entries[0].calculation_metadata["band_gap"] == pytest.approx(3.654, abs=0.01)
        corrections = [entry.corrections.get("kumagai_charge_correction", 0) for entry in self.entries]
        assert corrections == pytest.approx([0, 0, 7.192, 4.661], abs=0.01)
        formation_energies = [entry.formation_energy(chempots=self.chempots) for entry in self.entries]
        assert formation_energies == pytest.approx([0.459, 2.710, 7.558, 8.205], abs=0.01)  # at the VBM

    def test_geometries(self):
        # unrelaxed vacancies (6 nearest neighbours at a/2), and Td-symmetric relaxation around the
        # interstitial (4 O neighbours inwards and 4 Mg outwards, from sqrt(3)a/4 = 1.82 Å):
        expected_distances = [[2.105] * 6] * 3 + [[1.791] * 4 + [2.095] * 4]
        for entry, distances in zip(self.entries, expected_distances, strict=True):
            neighbours = entry.defect_supercell.get_neighbors(entry.defect_supercell_site, 2.5)
            assert sorted(n.nn_distance for n in neighbours) == pytest.approx(distances, abs=0.01)
        assert self.entries[-1].calculation_metadata["relaxed point symmetry"] == "Td"

    @custom_mpl_image_compare("GPAW_MgO_formation_energies.png")
    def test_formation_energy_plot(self):
        thermo = DefectThermodynamics(self.entries, chempots=self.chempots)
        ((transition_level, charges),) = thermo.transition_level_map["v_Mg"].items()
        assert (transition_level, charges) == (pytest.approx(2.424, abs=0.01), [0, -2])  # in the gap
        fig, _, warnings = _run_func_and_capture_stdout_warnings(thermo.plot)
        _check_warnings(warnings, [])
        return fig

    def _correction_plot(self, name: str, fnv: bool = False):
        """
        Plot the eFNV (default) or FNV correction for the named defect, using a
        copy of its entry (as the correction is stored in its ``corrections``),
        with the FNV planar-averaged potentials loaded from the calculation
        folders.

        Returns the figure and the warnings (here, estimated correction errors
        above ``error_tolerance``, or the eFNV sampling region being reduced,
        due to the small supercell).
        """
        entry = copy.deepcopy(self.dp.defect_dict[name])
        kwargs: dict = {}
        if fnv:
            entry.corrections.pop("kumagai_charge_correction")  # else warns of double-counting with eFNV
            kwargs = {
                f"{label}_planar_averaged_potentials": entry.calculation_metadata[f"{label}_path"]
                for label in ("defect", "bulk")
            }
        get_correction = entry.get_freysoldt_correction if fnv else entry.get_kumagai_correction
        (_corr, fig), _, w = _run_func_and_capture_stdout_warnings(get_correction, plot=True, **kwargs)
        return fig, w

    @custom_mpl_image_compare("GPAW_MgO_v_Mg_-2_eFNV_plot.png")
    def test_efnv_plot_vacancy(self):
        fig, warnings = self._correction_plot("v_Mg_-2")
        _check_warnings(warnings, [("(eFNV) charge correction for defect v_Mg_-2 is",)])
        return fig

    @custom_mpl_image_compare("GPAW_MgO_Mg_i_Td_+2_eFNV_plot.png")
    def test_efnv_plot_interstitial(self):
        fig, warnings = self._correction_plot("Mg_i_Td_+2")
        _check_warnings(
            warnings, [("Fewer than 3 atomic sites lie outside the default eFNV defect region",)]
        )
        return fig

    @custom_mpl_image_compare("GPAW_MgO_v_Mg_-2_FNV_plot.png")
    def test_fnv_plot_vacancy(self):
        fig, warnings = self._correction_plot("v_Mg_-2", fnv=True)
        _check_warnings(warnings, [("(FNV) charge correction for defect v_Mg_-2 is",)])
        return fig

    @custom_mpl_image_compare("GPAW_MgO_Mg_i_Td_+2_FNV_plot.png")
    def test_fnv_plot_interstitial(self):
        fig, warnings = self._correction_plot("Mg_i_Td_+2", fnv=True)
        _check_warnings(warnings, [("(FNV) charge correction for defect Mg_i_Td_+2 is",)])
        return fig


@pytest.fixture(scope="module")
def gpaw_supercell_correction_entries():
    """
    Parse the stored 96-atom MgO bulk/defect calculations, without applying
    corrections, so each plot test loads its potentials from the real GPAW
    restart files.

    The vacancy has no in-gap states; the off-centred antisite has an occupied
    localised state (see the eigenvalue analysis tests).
    """
    pytest.importorskip("gpaw")
    entries = {}
    for folder, name in [("MgO", "v_Mg_-2"), ("MgO_450", "Mg_O_+2")]:
        root = Path(gpaw_data_dir) / folder
        entries[name] = DefectParser.from_paths(
            root / name,
            root / "bulk",
            dielectric=9.9934,
            calculator="gpaw",
            skip_corrections=True,
            parse_projected_eigen=False,
        ).defect_entry
        assert len(entries[name].bulk_supercell) == 96
        assert not entries[name].corrections
    return entries


def _gpaw_supercell_correction_plot(entry, fnv, expected_energy, expected_error):
    """
    Check correction energies, sampling-error warnings and the plotted
    potentials before returning a figure for image comparison.

    Use independent entries so FNV and eFNV are never counted together.
    """
    entry = copy.deepcopy(entry)
    method, key, potential_type = (
        (entry.get_freysoldt_correction, "freysoldt", "planar_averaged")
        if fnv
        else (entry.get_kumagai_correction, "kumagai", "site")
    )
    kwargs = {
        f"{label}_{potential_type}_potentials": entry.calculation_metadata[f"{label}_path"]
        for label in ("defect", "bulk")
    }
    (correction, fig), _, warnings = _run_func_and_capture_stdout_warnings(method, plot=True, **kwargs)
    correction_key = f"{key}_charge_correction"
    assert entry.corrections == {correction_key: pytest.approx(expected_energy, abs=1e-6)}
    assert correction.correction_energy == pytest.approx(expected_energy, abs=1e-6)
    error = entry.corrections_metadata[f"{correction_key}_error"]
    if expected_error is None:
        assert 0 <= error < 0.025
    else:
        assert error == pytest.approx(expected_error, abs=1e-3)
    _check_warnings(
        warnings,
        [(f"({'FNV' if fnv else 'eFNV'}) charge correction for defect {entry.name} is",)]
        if expected_error is not None and expected_error > 0.025
        else [],
    )

    if fnv:
        assert len(fig.axes) == 3
        for axis, ax in enumerate(fig.axes):
            data = correction.metadata["plot_data"][axis]["pot_plot_data"]
            for line, field in zip(ax.lines[:3], ("Vr", "dft_diff", "short_range"), strict=True):
                np.testing.assert_allclose(line.get_xdata(), data["x"])
                np.testing.assert_allclose(line.get_ydata(), data[field])
            np.testing.assert_allclose(data["short_range"], data["dft_diff"] - data["Vr"], atol=1e-10)
            np.testing.assert_allclose(ax.lines[3].get_ydata(), data["shift"])
    else:
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        efnv = correction.metadata["pydefect_ExtendedFnvCorrection"]
        # The scatter must contain every Mg/O site, including the far-field sites
        # used for the PC model and potential-alignment residuals.
        sites = sorted(efnv.sites, key=lambda site: site.specie)
        for collection in ax.collections[:4]:
            label = collection.get_label()
            selected = (
                [s for s in sites if s.specie == label]
                if label in ("Mg", "O")
                else [s for s in sites if s.distance > efnv.defect_region_radius]
            )
            field = {"point charge": "pc_potential", "potential difference": "diff_pot"}.get(
                label, "potential"
            )
            np.testing.assert_allclose(
                collection.get_offsets(), [(s.distance, getattr(s, field)) for s in selected]
            )
        np.testing.assert_allclose(ax.lines[0].get_xdata(), efnv.defect_region_radius)
        np.testing.assert_allclose(ax.lines[1].get_ydata(), efnv.average_potential_diff)
        assert len(efnv.sites) == 95  # the vacancy or antisite site is excluded from site matching
    return fig


@custom_mpl_image_compare("GPAW_MgO_96_v_Mg_-2_eFNV_plot.png")
def test_gpaw_supercell_efnv_plot_vacancy(gpaw_supercell_correction_entries):
    """
    Plot site potentials and check the sampling error for the Mg vacancy.
    """
    return _gpaw_supercell_correction_plot(
        gpaw_supercell_correction_entries["v_Mg_-2"], False, 1.13310384, 0.051
    )


@custom_mpl_image_compare("GPAW_MgO_96_v_Mg_-2_FNV_plot.png")
def test_gpaw_supercell_fnv_plot_vacancy(gpaw_supercell_correction_entries):
    """
    Plot all three planar-averaged potentials for the Mg vacancy.
    """
    return _gpaw_supercell_correction_plot(
        gpaw_supercell_correction_entries["v_Mg_-2"], True, 1.20494505, 0.042
    )


@custom_mpl_image_compare("GPAW_MgO_96_Mg_O_+2_eFNV_plot.png")
def test_gpaw_supercell_efnv_plot_antisite(gpaw_supercell_correction_entries):
    """
    Plot site potentials for the off-centred, localised Mg antisite.
    """
    return _gpaw_supercell_correction_plot(
        gpaw_supercell_correction_entries["Mg_O_+2"], False, 0.97465165, None
    )


@custom_mpl_image_compare("GPAW_MgO_96_Mg_O_+2_FNV_plot.png")
def test_gpaw_supercell_fnv_plot_antisite(gpaw_supercell_correction_entries):
    """
    Retain the poorly converged FNV sampling and its error warning.
    """
    return _gpaw_supercell_correction_plot(
        gpaw_supercell_correction_entries["Mg_O_+2"], True, 0.73633018, 0.429
    )


@pytest.mark.parametrize("folder", ["MgO", "MgO_450"], ids=["legacy", "new"])
def test_gpaw_restart_interpreter_shutdown(folder):
    """
    Retain parsed outputs until a child interpreter exits, for both legacy and
    new GPAW restarts. Unraisable destructor exceptions only reach stderr, so a
    successful process exit alone does not rule out shutdown errors.

    Also exercise the restart context manager's exceptional exit, retaining the
    detached atoms and calculator until interpreter shutdown.
    """
    pytest.importorskip("gpaw")
    script = textwrap.dedent(
        """
        import sys
        from doped.io import get_calculation_outputs
        from doped.io.gpaw.outputs import _open_gpaw_restart

        path = sys.argv[1]
        outputs = get_calculation_outputs(path, calculator="gpaw", parse_projected_eigen=True)
        assert outputs.projected_eigenvalues is not None
        assert outputs.site_potentials is not None
        assert outputs.planar_averaged_potentials is not None
        try:
            with _open_gpaw_restart(path, txt=None) as calc:
                atoms = calc.atoms
                raise RuntimeError("exercise exceptional cleanup")
        except RuntimeError as exc:
            assert str(exc) == "exercise exceptional cleanup"
        assert atoms.calc is None
        print("parsed and closed")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(gpaw_data_dir) / folder / "bulk/relaxed.gpw")],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "parsed and closed" in result.stdout
    assert not result.stderr, result.stderr


def _run_phase_calculation(structure, folder, settings):
    """
    Generate, write and execute a small real GPAW single-point script.
    """
    DefectDictSet(structure, gpaw_settings=settings, calculation_type="singlepoint").write_input(folder)
    with contextlib.chdir(folder):
        namespace = runpy.run_path("singlepoint.py")
    energy = namespace["energy"]
    namespace["atoms"].calc = None
    return energy


@pytest.fixture(scope="module")
def gpaw_competing_phases(tmp_path_factory):
    """
    Compute real MgO, Mg and triplet O2 references in the example layout.
    """
    pytest.importorskip("gpaw")
    root = tmp_path_factory.mktemp("gpaw_phases") / "CompetingPhases_GPAW"
    oxygen = molecule("O2")
    oxygen.center(vacuum=3)
    oxygen.pbc = True
    atoms = {"MgO": bulk("MgO", "rocksalt", a=4.21), "Mg": bulk("Mg", "hcp", a=3.21, c=5.21), "O2": oxygen}
    names = {"MgO": "MgO_Fm-3m_EaH_0", "Mg": "Mg_P6_3mmc_EaH_0", "O2": "O2_mmm_EaH_0"}
    common = {"mode": {"name": "pw", "ecut": 300}, "xc": "PBE", "kpts": (1, 1, 1), "spinpol": False}
    structures, settings, energies = {}, {}, {}
    for phase, phase_atoms in atoms.items():
        structures[phase] = AseAtomsAdaptor.get_structure(phase_atoms)
        settings[phase] = copy.deepcopy(common)
        if phase == "MgO":
            settings[phase]["kpts"] = (2, 2, 2)
        elif phase == "Mg":
            settings[phase]["kpts"] = {"density": 1.0, "gamma": True}
        elif phase == "O2":
            settings[phase].update(spinpol=True, initial_magnetic_moments={"O": 1.0})
        energies[phase] = _run_phase_calculation(structures[phase], root / names[phase], settings[phase])
    return root, names, structures, settings, energies


@pytest.fixture(scope="module")
def gpaw_molecules(tmp_path_factory):
    """
    Compute small spin-polarised molecules, with different numbers of PAW
    projectors for their elements: sextet CrF, and triplet CH2 with two
    k-points (and so complex projections).
    """
    pytest.importorskip("gpaw")
    root = tmp_path_factory.mktemp("gpaw_molecules")
    settings = {"mode": {"name": "pw", "ecut": 250}, "xc": "PBE"}
    _run_phase_calculation(
        Structure(Lattice.cubic(6), ["F", "Cr"], [[0.5] * 3, [0.5, 0.5, 0.5 + 1.78 / 6]]),  # 1.78 Å bond
        root / "CrF",
        {**settings, "initial_magnetic_moments": {"Cr": 5.0}},
    )
    methylene = molecule("CH2_s3B1d")
    methylene.center(vacuum=2.5)
    methylene.pbc = True
    _run_phase_calculation(
        AseAtomsAdaptor.get_structure(methylene),
        root / "CH2",
        {**settings, "kpts": {"size": (2, 1, 1), "gamma": True}, "initial_magnetic_moments": {"C": 2.0}},
    )
    return root


@pytest.mark.parametrize("name", ["CrF", "CH2"])
def test_gpaw_projected_eigenvalues_magnetic_moments(gpaw_molecules, name):
    """
    Test that the projected eigenvalues are the orbital weights within the PAW
    augmentation spheres, as used by GPAW for its local magnetic moments.

    For each atom, the difference between the spin channels of their sum over
    orbitals and (occupied) states must then be the local magnetic moment given
    by GPAW.
    """
    gpaw = pytest.importorskip("gpaw")
    outputs = load_eigenvalue_outputs(gpaw_molecules / name)
    spin_up, spin_down = (  # summed weights of each atom
        np.einsum(
            "k,kn,kna->a",
            outputs.kpoint_weights,
            outputs.eigenvalues[spin][..., 1],
            outputs.projected_eigenvalues[spin].sum(axis=-1),
        )
        for spin in (Spin.up, Spin.down)
    )
    calc = gpaw.GPAW(gpaw_molecules / name / "singlepoint.gpw", txt=None)
    magnetic_moments = calc.get_magnetic_moments()
    calc.atoms.calc = None
    np.testing.assert_allclose(spin_up - spin_down, magnetic_moments, atol=1e-4)
    assert np.ptp(magnetic_moments) > 0.3  # (non-zero, and differing between the atoms)


def test_gpaw_projected_eigenvalues_non_paw_setups(tmp_path):
    """
    Test the orbital weights of atoms with non-PAW setups (here a ``HGH``
    pseudopotential for Mg, with PAW O), which have no partial waves to give
    the charge within an augmentation sphere, so are instead the squared
    projections onto their projector functions (as in GPAW's projected DOS),
    with a warning.
    """
    gpaw = pytest.importorskip("gpaw")
    from gpaw.dos import DOSCalculator

    atoms = bulk("MgO", "rocksalt", a=4.21)
    atoms.calc = gpaw.GPAW(mode=gpaw.PW(250), xc="LDA", kpts=(2, 2, 2), setups={"Mg": "hgh"}, txt=None)
    atoms.get_potential_energy()
    atoms.calc.write(tmp_path / "singlepoint.gpw")
    atoms.calc = None
    outputs, _, warnings = _run_func_and_capture_stdout_warnings(load_eigenvalue_outputs, tmp_path)
    assert len(warnings) == 1
    assert "non-PAW setups" in str(warnings[0].message)

    calc = gpaw.GPAW(tmp_path / "singlepoint.gpw", txt=None)
    pdos_weights = DOSCalculator.from_calculator(calc).wfs.pdos_weights  # sums of squared projections
    for atom, is_paw in enumerate([False, True]):  # Mg (HGH) and O (PAW; in-sphere weights instead)
        projector_ells = [ell for ell in calc.setups[atom].l_j for _ in range(2 * ell + 1)]
        for ell in range(2):  # s and p
            indices = [i for i, projector_ell in enumerate(projector_ells) if projector_ell == ell]
            for m in range(2 * ell + 1):  # (over all radial channels, for each real spherical harmonic)
                weights = outputs.projected_eigenvalues[Spin.up][:, :, atom, ell**2 + m]
                expected = pdos_weights(atom, indices[m :: 2 * ell + 1])[:, :, 0]
                assert np.allclose(weights, expected, atol=1e-12) is not is_paw
    calc.atoms.calc = None

    # the site potentials match those of the legacy ``GPAW`` calculator:
    outputs = get_calculation_outputs(tmp_path, calculator="gpaw", parse_projected_eigen=False)
    calc = gpaw.GPAW(tmp_path / "singlepoint.gpw", txt=None, legacy_gpaw=True)
    assert np.allclose(outputs.site_potentials, -calc.get_atomic_electrostatic_potentials())
    calc.atoms.calc = None


def test_gpaw_eigenvalue_analysis_requires_stored_projections(gpaw_competing_phases, tmp_path):
    """
    Report missing projections in a real restart written without them.
    """
    gpaw = pytest.importorskip("gpaw")
    root, names, _, _, _ = gpaw_competing_phases
    calc = gpaw.GPAW(root / names["MgO"] / "singlepoint.gpw", txt=None)
    path = tmp_path / "singlepoint.gpw"
    try:
        calc.write(path, include_projections=False)
    finally:
        calc.atoms.calc = None

    for parse_projected_eigen in (None, True, False):
        outputs, _, warnings = _run_func_and_capture_stdout_warnings(
            get_calculation_outputs, path, calculator="gpaw", parse_projected_eigen=parse_projected_eigen
        )
        assert outputs.projected_eigenvalues is None
        assert len(warnings) == (parse_projected_eigen is True)  # only warns if ``True`` (not ``None``)
        assert all("no stored PAW projections" in str(warning.message) for warning in warnings)
    with pytest.raises(ValueError, match="no stored PAW projections"):  # explicit loading fails instead
        load_eigenvalue_outputs(path)


def test_gpaw_load_eigenvalue_outputs_inputs(gpaw_competing_phases):
    """
    Test the handling of the ``load_eigenvalue_outputs()`` arguments.
    """
    root, names, _, _, _ = gpaw_competing_phases
    mgo, oxygen = (root / names[phase] / "singlepoint.gpw" for phase in ("MgO", "O2"))
    # an explicit ``outputs`` file takes precedence over the calculation ``path``:
    assert load_eigenvalue_outputs(path=oxygen.parent, outputs=mgo).structure.reduced_formula == "MgO"
    with pytest.raises(FileNotFoundError, match=r"No bulk '\.gpw' file path supplied"):  # neither given
        load_eigenvalue_outputs(label="bulk")
    with pytest.raises(ValueError, match="not a separate projections file"):
        load_eigenvalue_outputs(mgo.parent, projections=mgo)


def test_gpaw_eigenvalue_analysis_from_restart():
    """
    Load PAW projections on demand for the shipped Mg vacancy analysis, giving
    the band-edge states and in-sphere orbital characters of a fully-ionised
    vacancy with no states in the band gap.
    """
    pytest.importorskip("gpaw")
    root = Path(gpaw_data_dir) / "MgO"
    parser = DefectParser.from_paths(
        root / "v_Mg_-2",
        bulk_path=root / "bulk",
        calculator="gpaw",
        skip_corrections=True,
        parse_projected_eigen=False,
    )
    entry = parser.defect_entry
    assert "eigenvalue_data" not in entry.calculation_metadata
    bes = entry.get_eigenvalue_analysis(plot=False)
    assert not bes.is_shallow  # (no perturbed host states; localised states are checked per spin below)

    def check_edge(edge_info, band_index, energy, orbitals):
        assert edge_info.band_idx == band_index
        assert edge_info.orbital_info.energy == pytest.approx(energy, abs=1e-3)
        for element, expected in orbitals.items():  # [s, p, d, f] weights within the PAW spheres
            assert edge_info.orbital_info.orbitals[element] == pytest.approx(expected, abs=2e-3)

    # the stored bulk band edges (O p valence band maximum, and Mg & O s conduction band minimum):
    data = entry.calculation_metadata["eigenvalue_data"]
    check_edge(data["vbm_info"], 383, 5.4150, {"Mg": [0, 0.002, 0.020, 0], "O": [0, 0.433, 0, 0]})
    check_edge(data["cbm_info"], 384, 8.7798, {"Mg": [0.257, 0, 0, 0], "O": [0.209, 0, 0, 0]})
    # which match the defect supercell band edges (with four fewer occupied bands), where the valence band
    # edge is partly localised on the neighbours of the vacancy, with no in-gap states (in either spin):
    assert len(bes.states) == 2
    for state in bes.states:
        check_edge(state.vbm_info, 379, 5.3899, {"Mg": [0.002, 0.010, 0.016, 0], "O": [0, 0.439, 0, 0]})
        check_edge(state.cbm_info, 380, 8.6692, {"Mg": [0.253, 0.001, 0, 0], "O": [0.208, 0.001, 0, 0]})
        participation_ratios = [
            edge_info.orbital_info.participation_ratio for edge_info in (state.vbm_info, state.cbm_info)
        ]
        assert participation_ratios == pytest.approx([0.427, 0.045], abs=2e-3)
        assert (state.vbm_orbital_diff, state.cbm_orbital_diff) == pytest.approx((0.044, 0.015), abs=2e-3)
        assert state.localized_orbitals == []


@custom_mpl_image_compare("GPAW_MgO_Mg_O_+2_eigenvalue_plot.png")
def test_gpaw_eigenvalue_analysis_plot():
    """
    Test the eigenvalue analysis plot for the off-centred Mg_O^+2 antisite in
    MgO, for which we also have a VASP test (``examples/MgO``), which gives the
    same C3v geometry and classification: one fully-occupied localised state
    per spin, 1.7 eV above the VBM, with no perturbed host states.

    The GPAW restarts (``MgO_450``) are 96-atom PBE Γ-point calculations, with
    the 450 eV plane-wave cutoff of the 216-atom 2x2x2 k-points PBEsol VASP
    calculations and 0.05 eV Gaussian smearing. A 250 eV cutoff with GPAW here
    underestimates the MgO band gap by 1.3 eV. The defect is spin-polarised
    with a fixed zero magnetic moment (as ``ISPIN = 2``, ``NUPDOWN = 0`` in
    VASP), relaxed with the default ``PreconLBFGS`` settings from a relaxed
    off-centre Mg_O^+1 geometry (with the antisite displaced 1.2 Å along <111>,
    as in VASP), giving a structure 1.1 eV lower in energy than the on-site
    antisite.
    """
    pytest.importorskip("gpaw")
    root = Path(gpaw_data_dir) / "MgO_450"
    gpaw_entry = DefectParser.from_paths(
        root / "Mg_O_+2", bulk_path=root / "bulk", calculator="gpaw", skip_corrections=True
    ).defect_entry
    vasp_root = Path(EXAMPLE_DIR) / "MgO/Defects/Pre_Calculated_Results"
    vasp_entry = DefectParser.from_paths(
        vasp_root / "Mg_O_+2/vasp_std",
        vasp_root / "MgO_bulk/vasp_std",
        skip_corrections=True,
        parse_projected_eigen=True,
    ).defect_entry
    # legend outside the axes, to test custom ``legend_kwargs`` positions:
    gpaw_bes, fig = gpaw_entry.get_eigenvalue_analysis(
        legend_kwargs={"loc": "center left", "bbox_to_anchor": (1.02, 0.5)}
    )
    vasp_bes = vasp_entry.get_eigenvalue_analysis(plot=False)

    flags = [
        "is_shallow",
        "has_donor_phs",
        "has_acceptor_phs",
        "has_occupied_localized_state",
        "has_unoccupied_localized_state",
    ]
    for entry, bes in [(gpaw_entry, gpaw_bes), (vasp_entry, vasp_bes)]:
        assert entry.calculation_metadata["relaxed point symmetry"] == "C3v"
        assert [flag for flag in flags if getattr(bes, flag)] == ["has_occupied_localized_state"]
        assert len(bes.states) == 2  # spin up and down, each with one fully-occupied localised state:
        for state in bes.states:
            assert [orbital.occupation for orbital in state.localized_orbitals] == pytest.approx([1])

    # GPAW values, with in-sphere PAW orbital weights (VASP values from ``test_parsing.py`` in comments):
    data = gpaw_entry.calculation_metadata["eigenvalue_data"]
    band_edges = [data[f"{edge}_info"].orbital_info.energy for edge in ("vbm", "cbm")]
    assert band_edges == pytest.approx([4.9405, 9.6448], abs=1e-3)  # 4.70 eV gap; VASP: 3.129, 7.851 eV
    for state in gpaw_bes.states:
        (orbital,) = state.localized_orbitals
        assert orbital.band_idx == 384  # VASP: 428 (216 atoms, with no Mg 2s/2p semicore states)
        # VBM + 1.685 eV (VASP: 4.801 eV, VBM + 1.672 eV):
        assert orbital.ave_energy == pytest.approx(6.6259, abs=1e-3)
        assert orbital.participation_ratio == pytest.approx(0.431, abs=2e-3)  # VASP: 0.389
        assert orbital.orbitals == {
            "Mg": pytest.approx([0.086, 0.072, 0.017, 0], abs=2e-3),  # VASP: [0.065, 0.071, 0.019, 0]
            "O": pytest.approx([0.028, 0.149, 0, 0], abs=2e-3),  # VASP: [0.013, 0.261, 0, 0]
        }

    return fig


def test_competing_phase_entry_real_gpaw():
    """
    Read the shipped neutral restart without loading defect potentials.
    """
    pytest.importorskip("gpaw")
    path = Path(gpaw_data_dir) / "MgO" / "bulk"
    entry = get_competing_phase_entry(path)
    assert entry.composition.reduced_formula == "MgO"
    assert entry.energy == pytest.approx(73.25088079545509, abs=1e-6)
    assert entry.data["folder"] == str(path)
    assert entry.data["nsites"] == len(entry.structure)
    assert entry.data["gpaw_parameters"]["mode"]["name"] == "pw"
    assert entry.data["converged_electronic"] is True
    assert "converged_ionic" not in entry.data
    assert entry.parameters == {}  # GPAW settings are stored only in entry.data
    # JSON-serialisable, and picklable (as needed for multiprocessed parsing), which unlike the JSON round
    # trip also fails if any live calculator or file objects remain attached:
    json_roundtrip = MontyDecoder().decode(MontyEncoder().encode(entry))
    for roundtrip in (json_roundtrip, pickle.loads(pickle.dumps(entry))):
        assert roundtrip.energy == entry.energy
        assert roundtrip.structure == entry.structure


def test_competing_phase_entry_pressure(tmp_path):
    """
    The final pressure is stored if the stress was calculated, and is positive
    for a compressed cell.
    """
    gpaw = pytest.importorskip("gpaw")
    from ase.build import bulk

    atoms = bulk("Al", a=3.85)  # compressed; PBE lattice constant is ~4.04 Å
    atoms.calc = gpaw.GPAW(mode=gpaw.PW(250), xc="PBE", kpts=(4, 4, 4), txt=None)
    atoms.get_potential_energy()
    atoms.calc.write(tmp_path / "singlepoint.gpw")
    assert "pressure" not in get_competing_phase_entry(tmp_path).data  # stress not calculated
    stress = atoms.get_stress()
    atoms.calc.write(tmp_path / "singlepoint.gpw")
    pressure = get_competing_phase_entry(tmp_path).data["pressure"]
    assert pressure == pytest.approx(-stress[:3].mean() * 160.21766, rel=1e-5)
    assert pressure > 10


def test_competing_phase_analyzer_gpaw(gpaw_competing_phases):
    """
    Parse the documented directory layout and check limits against real DFT
    energies.
    """
    root, names, structures, _, energies = gpaw_competing_phases
    analyzer, _, warnings = _run_func_and_capture_stdout_warnings(
        CompetingPhasesAnalyzer, "MgO", entries=root, calculator="gpaw"
    )
    assert not warnings
    assert len(analyzer.entries) == 3
    mu_mg = energies["Mg"] / len(structures["Mg"])
    mu_o = energies["O2"] / 2
    assert analyzer.chempots["elemental_refs"] == pytest.approx({"Mg": mu_mg, "O": mu_o}, abs=1e-5)
    formation_energy = energies["MgO"] - mu_mg - mu_o
    assert formation_energy < 0
    limits = list(analyzer.chempots["limits_wrt_el_refs"].values())
    np.testing.assert_allclose(
        sorted((mu["Mg"], mu["O"]) for mu in limits),
        [(formation_energy, 0), (0, formation_energy)],
        atol=1e-5,  # the chemical-potential dictionary rounds to five decimal places
    )
    assert set(analyzer.parsed_folders) == {str(root / name) for name in names.values()}
    assert len(analyzer.get_formation_energy_df()) == 3
    assert all(e.data["mismatching_gpaw_parameters"] is False for e in analyzer.entries)
    # Density-based sampling must report a real mesh, rather than N/A.
    magnesium = next(e for e in analyzer.entries if e.composition.reduced_formula == "Mg")
    assert np.prod(magnesium.data["kpoints"][0]) > 1
    oxygen = next(e for e in analyzer.entries if e.composition.reduced_formula == "O2")
    assert oxygen.data["summary"]["total_magnetization"] == pytest.approx(2.0, abs=0.01)
    band_gaps = {e.composition.reduced_formula: e.data["summary"]["band_gap"] for e in analyzer.entries}
    assert band_gaps["Mg"] == 0
    assert band_gaps["MgO"] > 3
    assert band_gaps["O2"] > 0


def test_restart_without_results_raises(tmp_path):
    """
    Check that a restart file without stored results (here from an unconverged
    SCF) raises an informative error in each reader, rather than ``GPAW``
    silently re-running the calculation during parsing.
    """
    gpaw = pytest.importorskip("gpaw")
    atoms = bulk("Mg", "hcp", a=3.19, c=5.18)
    atoms.calc = gpaw.GPAW(mode=gpaw.PW(200), kpts=(2, 2, 2), maxiter=2, txt=None)
    with pytest.raises(gpaw.KohnShamConvergenceError):
        atoms.get_potential_energy()
    atoms.calc.write(tmp_path / "singlepoint.gpw")

    for parse in (
        lambda: get_calculation_outputs(tmp_path, calculator="gpaw"),
        lambda: get_gpaw_site_potentials(tmp_path),
        lambda: get_gpaw_planar_averaged_potential(tmp_path),
        lambda: get_competing_phase_entry(tmp_path),  # (``ase`` reader; skipped with a warning by the CPA)
    ):  # without the check, GPAW re-runs the SCF here (failing again, with ``maxiter=2``)
        with pytest.raises(ValueError, match="holds no stored results"):
            parse()


def test_external_potential_restart(tmp_path):
    """
    Check that restarts of calculations with ``external`` potentials (which
    ``GPAW`` re-reads with its legacy calculator, whose
    ``calculation_required()`` is then always ``True``) are parsed without re-
    running the SCF.
    """
    gpaw = pytest.importorskip("gpaw")
    from unittest import mock

    from gpaw.external import ConstantPotential

    atoms = bulk("MgO", "rocksalt", a=4.21)
    atoms.calc = gpaw.GPAW(mode=gpaw.PW(250), kpts=(2, 2, 2), external=ConstantPotential(-1.0), txt=None)
    energy = atoms.get_potential_energy()
    site_potentials = -atoms.calc.get_atomic_electrostatic_potentials()
    atoms.calc.write(tmp_path / "singlepoint.gpw")
    with mock.patch("gpaw.scf.SCFLoop.irun", side_effect=AssertionError("SCF re-run during parsing")):
        outputs = get_calculation_outputs(tmp_path, calculator="gpaw", parse_projected_eigen=True)
        assert np.allclose(get_gpaw_site_potentials(tmp_path), site_potentials)
        assert set(get_gpaw_planar_averaged_potential(tmp_path)) == {"0", "1", "2"}
    assert outputs.energy == energy
    assert np.allclose(outputs.site_potentials, site_potentials)
    assert outputs.run_metadata["gpaw_parameters"]["external"]["name"] == "ConstantPotential"
    assert outputs.projected_eigenvalues[Spin.up].shape == (*outputs.eigenvalues[Spin.up].shape[:2], 2, 16)


def test_gpaw_real_space_grid_potentials(tmp_path):
    """
    Check the planar-averaged and atomic site potentials parsed for a
    calculation with the electrostatic potential on a real-space grid (LCAO
    mode here, as for FD mode; with plane-wave mode used in the other tests),
    from one evaluation of the electrostatic potential, against those from the
    corresponding ``GPAW`` getters (which each evaluate it), and from the lazy
    loaders.
    """
    gpaw = pytest.importorskip("gpaw")
    atoms = bulk("MgO", "rocksalt", a=4.21)
    atoms.calc = gpaw.GPAW(mode="lcao", basis="dzp", kpts=(2, 2, 2), txt=None)
    atoms.get_potential_energy()
    atoms.calc.write(tmp_path / "singlepoint.gpw")
    atoms.calc = None
    outputs = get_calculation_outputs(tmp_path, calculator="gpaw")
    calc = gpaw.GPAW(tmp_path / "singlepoint.gpw", txt=None)
    np.testing.assert_array_equal(outputs.site_potentials, -calc.get_atomic_electrostatic_potentials())
    calc.atoms.calc = None
    np.testing.assert_array_equal(outputs.site_potentials, get_gpaw_site_potentials(tmp_path))
    for axis, potentials in get_gpaw_planar_averaged_potential(tmp_path).items():
        np.testing.assert_array_equal(outputs.planar_averaged_potentials[int(axis)], potentials)


def test_gpaw_transformed_planar_averaged_potentials(tmp_path):
    """
    Check the planar-averaged potentials of a ``GPAW`` calculation taken along
    the lattice vectors of a re-oriented cell (as used for defect supercells
    which are re-oriented to match the bulk supercell when parsing), against
    those of a real calculation of the re-oriented cell, for a rotation (which
    permutes and inverts axes) and translation, with a low-symmetry atomic
    basis so that the planar averages differ along each lattice vector.
    """
    pytest.importorskip("gpaw")
    matrix, translation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.array([0.25, 0, 0.5])
    frac_coords = np.array([[0.1, 0.2, 0.05], [0.55, 0.35, 0.7]])
    for label, coords in [("original", frac_coords), ("reoriented", frac_coords @ matrix + translation)]:
        structure = Structure(Lattice.cubic(4.0), ["Mg", "O"], coords % 1)
        _run_phase_calculation(structure, tmp_path / label, _gpaw_workflow_settings())

    reoriented = get_gpaw_planar_averaged_potential(tmp_path / "reoriented")
    transformation = {
        "matrix": matrix,
        "translation": translation,
        "lengths": [len(reoriented[axis]) for axis in "012"],
    }
    for potentials in [  # (lazy loader, and from charge correction inputs)
        get_planar_averaged_potentials(tmp_path / "original", transformation=transformation),
        get_potentials_from_input(tmp_path / "original", transformation=transformation),
    ]:
        for axis in "012":
            np.testing.assert_allclose(potentials[axis], reoriented[axis], rtol=0, atol=1e-6)

    original = get_gpaw_planar_averaged_potential(tmp_path / "original")
    assert all(np.abs(original[axis] - reoriented[axis]).max() > 1 for axis in "012")  # (> 1 V apart)

    # non-SCF SOC results use the potential of their scalar calculation, including after being moved:
    (tmp_path / "link").symlink_to(tmp_path)  # (paths may include symlinks)
    run_soc_calculation(tmp_path / "link/original", tmp_path / "soc")
    (tmp_path / "moved").mkdir()
    for folder in ("original", "soc"):
        shutil.move(tmp_path / folder, tmp_path / "moved" / folder)
    for transform, expected in [(None, original), (transformation, reoriented)]:
        potentials = get_planar_averaged_potentials(tmp_path / "moved/soc", transformation=transform)
        for axis in "012":
            np.testing.assert_allclose(potentials[axis], expected[axis], rtol=0, atol=1e-6)
    shutil.rmtree(tmp_path / "moved/original")
    with pytest.raises(FileNotFoundError, match="scalar restart file"):
        get_planar_averaged_potentials(tmp_path / "moved/soc", transformation=transformation)


def test_background_charge_restart(tmp_path):
    """
    Check that restarts of calculations with an explicit jellium
    ``background_charge`` (whose compensated electrons are in neither the
    ``charge`` parameter nor the electron count of ``GPAW``'s legacy
    calculator, and which ``GPAW`` cannot currently re-read) are rejected with
    an informative error, rather than parsed as neutral.
    """
    gpaw = pytest.importorskip("gpaw")
    from gpaw.jellium import Jellium

    atoms = bulk("MgO", "rocksalt", a=4.21)
    atoms.calc = gpaw.GPAW(mode=gpaw.PW(250), kpts=(2, 2, 2), background_charge=Jellium(1.0), txt=None)
    atoms.get_potential_energy()
    atoms.calc.write(tmp_path / "singlepoint.gpw")

    for parse in (
        lambda: get_calculation_outputs(tmp_path, calculator="gpaw"),
        lambda: get_gpaw_site_potentials(tmp_path),
        lambda: get_gpaw_planar_averaged_potential(tmp_path),
    ):
        with pytest.raises(NotImplementedError, match="explicit jellium `background_charge`"):
            parse()


def test_non_collinear_restart(tmp_path):
    """
    Check that the total and atomic magnetic moments parsed for a non-collinear
    calculation (here an OH radical, with its moment along x) are the full
    vectors, rather than just their z components (as given by ``GPAW``'s
    ``get_magnetic_moment(s)()``; here zero, which would give a singlet).

    Also checks the orbital weights from the PAW projections of non-collinear
    calculations, with and without spin-orbit coupling (SOC), with two
    different atoms and two k-points to check the layout of the projections.
    """
    gpaw = pytest.importorskip("gpaw")
    atoms = molecule("OH")  # doublet, with its bond along z
    atoms.center(vacuum=2.5)
    atoms.pbc = True
    outputs, entries = [], []
    for soc, magmoms in (
        (False, None),  # collinear (moment along z)
        (False, [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),  # non-collinear, with the (O) moment along x
        (True, [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),  # with SOC, and the moment along the bond (z)
    ):
        atoms.calc = gpaw.GPAW(
            mode={"name": "pw", "ecut": 200, "soc": soc},
            kpts={"size": (2, 1, 1), "gamma": True},  # (Γ and X)
            magmoms=magmoms,
            symmetry="off",
            txt=None,
        )
        atoms.get_potential_energy()
        atoms.calc.write(tmp_path / "singlepoint.gpw")
        atoms.calc = None
        outputs.append(get_calculation_outputs(tmp_path, calculator="gpaw"))
        entries.append(get_competing_phase_entry(tmp_path))  # (as a competing phase)

    collinear, non_collinear, with_soc = outputs
    assert isinstance(collinear.magnetization, float)
    assert collinear.magnetization == pytest.approx(1, abs=1e-3)
    np.testing.assert_allclose(non_collinear.magnetization, [1, 0, 0], atol=1e-3)
    assert collinear.spin_degeneracy() == non_collinear.spin_degeneracy() == 2
    magmoms = collinear.structure.site_properties["final_magmom"]  # (in-sphere, so less than 1)
    assert magmoms[0] > 0.3  # (mostly on O)
    np.testing.assert_allclose(
        non_collinear.structure.site_properties["final_magmom"], [[m, 0, 0] for m in magmoms], atol=1e-3
    )
    assert non_collinear.energy == pytest.approx(collinear.energy, abs=1e-3)
    # likewise as competing phases (read with ``ase``, which before v3.30.0 misread the band energies of
    # non-collinear calculations, as they are stored without a spin axis):
    for entry, calc_outputs in zip(entries, outputs, strict=True):
        summary = entry.data["summary"]
        assert summary["band_gap"] == pytest.approx(calc_outputs.band_gap, abs=1e-6)
        np.testing.assert_allclose(summary["total_magnetization"], calc_outputs.magnetization, atol=1e-6)
        np.testing.assert_allclose(
            entry.structure.site_properties["final_magmom"],
            calc_outputs.structure.site_properties["final_magmom"],
            atol=1e-6,
        )

    # orbital weights, with one (k-point, band, atom, orbital) array per spin channel; for non-collinear
    # calculations these are summed over the two spinor components of each band, so without SOC the spinor
    # bands are the collinear spin-up and spin-down bands (moment rotated):
    for calc_outputs in outputs:
        assert {s: w.shape for s, w in calc_outputs.projected_eigenvalues.items()} == {
            s: (*e.shape[:2], 2, 16) for s, e in calc_outputs.eigenvalues.items()
        }

    def lowest_bands(calc_outputs, k):  # energies & per-atom (s, p, d, f) weights of 8 lowest bands at k
        energies = np.concatenate([e[k, :, 0] for e in calc_outputs.eigenvalues.values()])
        weights = np.concatenate([w[k] for w in calc_outputs.projected_eigenvalues.values()])
        order = np.argsort(energies, kind="stable")[:8]  # (O 2s, sigma and pi bands, both spins)
        return energies[order], np.add.reduceat(weights[order], [0, 1, 4, 9], axis=-1)

    for k in range(2):
        energies, weights = lowest_bands(collinear, k)
        assert np.all(weights[:2, 0, 0] > 0.6)  # O 2s (~0.69)
        assert np.all(weights[2:4, 1, 0] > 0.1)  # H 1s in the sigma bands (~0.16)
        np.testing.assert_allclose(lowest_bands(non_collinear, k)[0], energies, atol=1e-4)
        np.testing.assert_allclose(lowest_bands(non_collinear, k)[1], weights, atol=1e-4)
        np.testing.assert_allclose(lowest_bands(with_soc, k)[0], energies, atol=1e-2)  # (small SOC shifts)
        np.testing.assert_allclose(lowest_bands(with_soc, k)[1], weights, atol=1e-3)
    assert with_soc.run_metadata["gpaw_parameters"]["mode"]["soc"]
    assert [_is_noncollinear(calc_outputs) for calc_outputs in outputs] == [False, True, True]

    eigenvalue_outputs = load_eigenvalue_outputs(tmp_path)  # (last-written, SOC calculation)
    np.testing.assert_array_equal(
        eigenvalue_outputs.projected_eigenvalues[Spin.up], with_soc.projected_eigenvalues[Spin.up]
    )


def test_gpaw_competing_phase_example_inputs(tmp_path):
    """
    The example writes the host and elemental references into one phase
    directory.
    """
    script = Path(__file__).resolve().parents[1] / "examples/MgO_with_GPAW/Run1st_create_gpaw_workflow.py"
    write_inputs = runpy.run_path(str(script))["write_competing_phase_inputs"]
    host = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5] * 3])
    with contextlib.chdir(tmp_path):
        write_inputs({"mode": {"name": "pw", "ecut": 300}, "xc": "PBE"}, host)
    folders = list((tmp_path / "CompetingPhases_GPAW").iterdir())
    assert len(folders) == 4
    assert {p.name.split("_")[0] for p in folders} == {"MgO", "Mg", "O2"}
    assert all((p / "singlepoint.py").exists() and (p / "structure.cif").exists() for p in folders)
    cells = {p.name: read(p / "structure.cif") for p in folders}
    assert len(cells["MgO_Fm-3m_EaH_0"]) == 2  # primitive cell of the host
    # no skewed cells (GPAW warns these may give wrong results; none of the example phases is skewed):
    assert all(45 < angle < 135 for atoms in cells.values() for angle in atoms.cell.angles())


def test_competing_phase_file_priority(gpaw_competing_phases, tmp_path):
    """
    Use the GPAW filename priority in real phase directories (ignoring backup
    files), and the generic file choice for ambiguous or backup-only folders.
    """
    root, names, _, _, energies = gpaw_competing_phases
    target = tmp_path / "CompetingPhases_GPAW"
    shutil.copytree(root, target)
    mg = target / names["Mg"]
    shutil.copyfile(mg / "singlepoint.gpw", mg / "relaxed.gpw")
    # A real output of another phase makes a wrong file selection detectable.
    shutil.copyfile(target / names["MgO"] / "singlepoint.gpw", mg / "singlepoint.gpw")
    (mg / "singlepoint.gpw.bak").write_text("stale backup")
    analyzer, _, warnings = _run_func_and_capture_stdout_warnings(
        CompetingPhasesAnalyzer, "MgO", entries=target, calculator="gpaw"
    )
    assert any("Multiple" in str(w.message) and "relaxed.gpw" in str(w.message) for w in warnings)
    assert all("electrostatic" not in str(w.message) for w in warnings)
    assert str(mg / "relaxed.gpw") in analyzer.calc_output_paths
    entry = next(e for e in analyzer.entries if e.composition.reduced_formula == "Mg")
    assert entry.energy == pytest.approx(energies["Mg"])

    # Folders with only non-priority names (ambiguous for ``_find_gpaw_output``) or only a backup (here a
    # valid copy) fall back to the generic file choice; the former is parsed with a warning, and the latter
    # reported as unparsable (rather than silently skipped):
    (target / "Mg_renamed").mkdir()
    for name in ("mg.gpw", "mg_relax.gpw"):
        shutil.copyfile(mg / "relaxed.gpw", target / "Mg_renamed" / name)
    backup = target / "Mg_backup" / "singlepoint.gpw.bak"
    backup.parent.mkdir()
    shutil.copyfile(mg / "relaxed.gpw", backup)
    analyzer, _, warnings = _run_func_and_capture_stdout_warnings(
        CompetingPhasesAnalyzer, "MgO", entries=target, calculator="gpaw"
    )
    messages = [str(w.message) for w in warnings]
    assert any("Multiple `.gpw` files" in m and "Using mg_relax.gpw" in m for m in messages)
    assert str(target / "Mg_renamed") in analyzer.parsed_folders
    assert any(
        "Failed to parse" in m and f"GPAW output must be a '.gpw' file: {backup}" in m for m in messages
    )
    assert str(backup.parent) not in analyzer.parsed_folders


@pytest.mark.parametrize("parameter", ["xc", "setups", "mode"])
def test_competing_phase_settings_mismatch(gpaw_competing_phases, tmp_path, parameter):
    """
    Warn about genuinely different XC, PAW datasets and modes in real
    calculations.
    """
    root, names, structures, original_settings, _ = gpaw_competing_phases
    target = tmp_path / "CompetingPhases_GPAW"
    shutil.copytree(root, target)
    phase = "O2" if parameter == "mode" else "Mg"
    settings = copy.deepcopy(original_settings[phase])
    if parameter == "xc":
        settings["xc"] = "LDA"
    elif parameter == "setups":
        settings["setups"] = {"Mg": "2"}
    else:
        settings.update(mode={"name": "fd"}, h=0.4)
    _run_phase_calculation(structures[phase], target / names[phase], settings)
    analyzer, _, warnings = _run_func_and_capture_stdout_warnings(
        CompetingPhasesAnalyzer, "MgO", entries=target, calculator="gpaw"
    )
    assert any("mismatching GPAW parameters" in str(w.message) for w in warnings)
    entry = next(e for e in analyzer.entries if e.composition.reduced_formula == phase)
    assert parameter in entry.data["mismatching_gpaw_parameters"]


@pytest.mark.parametrize(
    "kpts", [(2, 1, 1), {"size": (2, 1, 1), "gamma": True}, [[-0.25, 0, 0], [0.25, 0, 0]]]
)
def test_competing_phase_kpoint_mesh(gpaw_competing_phases, tmp_path, kpts):
    """
    Record actual regular meshes for tuple, size-dictionary and explicit
    k-points.
    """
    _, _, structures, original_settings, _ = gpaw_competing_phases
    settings = copy.deepcopy(original_settings["Mg"])
    settings["kpts"] = kpts
    _run_phase_calculation(structures["Mg"], tmp_path, settings)
    assert get_competing_phase_entry(tmp_path).data["kpoints"] == [[2, 1, 1]]


def _band_edge_calculation(system: str, folder: Path, **settings):
    """
    Run a small GPAW single-point calculation of ``system`` in ``folder`` for
    the band-edge tests (spin-paired, except for triplet O2, with a 300 eV
    plane-wave cutoff, unless otherwise set in ``settings``).
    """
    if system == "O2":  # triplet O2 in a box
        atoms = molecule("O2")
        atoms.center(vacuum=3)
        atoms.pbc = True
        settings = {"spinpol": True, "initial_magnetic_moments": {"O": 1.0}} | settings
    else:
        atoms = {
            "GaAs": bulk("GaAs", "zincblende", a=5.75),
            "Cu": bulk("Cu", "fcc", a=3.6),
        }[system]
    settings = {"mode": {"name": "pw", "ecut": 300}, "xc": "PBE", "spinpol": False} | settings
    _run_phase_calculation(AseAtomsAdaptor.get_structure(atoms), folder, settings)


@pytest.mark.parametrize(
    ("system", "settings", "metallic"),
    [
        # narrow-gap (0.14 eV) semiconductor with GPAW's (broad) default Fermi-Dirac smearing, which moves
        # the Fermi level into the conduction band at Gamma, so that both occupation thresholds and a
        # Fermi-level partition misplace the band edges:
        (
            "GaAs",
            {
                "kpts": {"size": (2, 2, 2), "gamma": True},
                "occupations": {"name": "fermi-dirac", "width": 0.1},
            },
            False,
        ),
        (  # spin-polarised (7 and 5 filled bands), with fixed magnetic moment (one Fermi level per spin):
            "O2",
            {"occupations": {"name": "methfessel-paxton", "width": 0.05, "order": 0, "fixmagmom": True}},
            False,
        ),
        ("Cu", {"kpts": (2, 2, 2)}, True),  # fractional band filling (11 valence electrons)
    ],
)
def test_gpaw_band_edges(system, settings, metallic, tmp_path):
    """
    Test the bulk band edges from band filling, which match GPAW's own
    (electron-counting) HOMO and LUMO for gapped systems regardless of the
    smearing, and give a zero band gap with both edges at the Fermi level for
    metals, with the stored occupations consistent with the electron count.
    """
    gpaw = pytest.importorskip("gpaw")
    _band_edge_calculation(system, tmp_path, **settings)
    outputs, _, warnings = _run_func_and_capture_stdout_warnings(
        get_calculation_outputs, tmp_path, calculator="gpaw", label="bulk"
    )
    _check_warnings(warnings, [])
    assert nelect_from_eigenvalues(outputs.eigenvalues, outputs.kpoint_weights) == pytest.approx(
        outputs.nelect
    )
    if system == "GaAs":  # Fermi level in the conduction band at Gamma, so a Fermi-level partition fails
        assert outputs.efermi > outputs.cbm
    if metallic:
        assert outputs.band_gap == 0
        assert outputs.vbm == outputs.cbm == outputs.efermi
    else:  # (``get_homo_lumo()`` gives spurious gaps for odd-electron metals, e.g. 5.9 eV for Cu here)
        calc = gpaw.GPAW(tmp_path / "singlepoint.gpw", txt=None)
        homo, lumo = calc.get_homo_lumo()
        calc.atoms.calc = None
        assert (outputs.vbm, outputs.cbm, outputs.band_gap) == pytest.approx(
            (homo, lumo, lumo - homo), abs=1e-6
        )


def test_gpaw_defects_parser_without_bulk_band_edges(tmp_path):
    """
    Test parsing defects when the bulk band edges cannot be determined (here
    with only the occupied bands calculated for the bulk supercell), which
    warns (once) rather than failing, with no band edges stored (so that they
    can be supplied to ``DefectThermodynamics``), or which uses the band edges
    from ``bulk_band_gap_outputs`` if given (with no warning, unless that
    calculation also has no unoccupied bands).
    """
    pytest.importorskip("gpaw")
    bulk_supercell = Structure.from_spacegroup(
        "Fm-3m", np.eye(3) * 4.21, ["Mg", "O"], [[0] * 3, [0.5] * 3]
    )
    vacancy_supercell = bulk_supercell.copy()
    vacancy_supercell.remove_sites([0])
    settings = {"mode": {"name": "pw", "ecut": 300}, "xc": "PBE", "spinpol": False}
    calcs = tmp_path / "calcs"
    _run_phase_calculation(bulk_supercell, calcs / "MgO_bulk", {**settings, "nbands": 0})  # occupied only
    _run_phase_calculation(vacancy_supercell, calcs / "v_Mg_0", settings)
    _run_phase_calculation(  # separate (primitive cell) band gap calculation
        bulk_supercell.get_primitive_structure(),
        tmp_path / "MgO_band_gap",
        {**settings, "kpts": {"size": (2, 2, 2), "gamma": True}},
    )

    def parse(bulk_band_gap_outputs=None):
        dp, _, warnings = _run_func_and_capture_stdout_warnings(
            DefectsParser,
            output_path=calcs,
            bulk_path=calcs / "MgO_bulk",
            bulk_band_gap_outputs=bulk_band_gap_outputs,
            calculator="gpaw",
            json_filename=False,
        )
        (entry,) = dp.defect_dict.values()
        return entry, warnings

    entry, warnings = parse()
    _check_warnings(warnings, [("band edges could not be determined",)])  # (and none from the backend)
    assert not {"vbm", "cbm", "band_gap"} & set(entry.calculation_metadata)  # not stored as None
    DefectThermodynamics([entry], vbm=5.4, band_gap=3.7)  # (supplying the band edges, as advised)

    entry, warnings = parse(tmp_path / "MgO_band_gap")  # band edges from ``bulk_band_gap_outputs``
    assert not any("band edges could not be determined" in str(w.message) for w in warnings)
    assert entry.calculation_metadata["band_gap"] == pytest.approx(3.71, abs=0.05)

    _, warnings = parse(calcs / "MgO_bulk")  # (no unoccupied bands in ``bulk_band_gap_outputs`` either)
    _check_warnings(warnings, [("band edges could not be determined",)])


def test_get_band_edges_synthetic():
    """
    Test band-edge branches which depend on numerical noise in real
    calculations (degenerate band edges split by rounding errors, and band
    fillings just below an integer) or unusual settings (spin channels without
    electrons or unoccupied bands).
    """

    def eigs(energies, occupations):  # (one k-point)
        return np.stack([energies, occupations], axis=-1)[None]

    # partially-filled degenerate level, split by rounding errors: metal (both edges at the Fermi level)
    edges = _get_band_edges({Spin.up: eigs([0, 1, 1 + 1e-8, 2], [1, 0.5, 0.5, 0])}, [1], 1.002)
    assert edges == (0, 1.002, 1.002)
    # integer band filling, but near-degenerate (within 10 meV) band edges: metal
    assert _get_band_edges({Spin.up: eigs([0, 1, 1.005, 2], [1, 1, 0, 0])}, [1], 1.002) == (
        0,
        1.002,
        1.002,
    )
    # band filling just below an integer, and a spin channel without electrons:
    edges = _get_band_edges(
        {Spin.up: eigs([0, 1, 3], [1, 1 - 1e-9, 0]), Spin.down: eigs([2, 4, 5], [0, 0, 0])}, [1], 1.5
    )
    assert edges == pytest.approx((1, 2, 1))
    # no unoccupied bands in one spin channel (e.g. too few bands for the majority spin): undetermined
    edges = _get_band_edges({Spin.up: eigs([0, 2], [1, 0]), Spin.down: eigs([0, 1], [1, 1])}, [1], 0.5)
    assert edges == (None, None, None)


def test_gpaw_tetrahedron_state_counts():
    """
    Compare vectorised state counts with GPAW, including degenerate corners and
    energies exactly on flat bands.
    """
    pytest.importorskip("gpaw")
    from gpaw.tetrahedron import TetrahedronMethod, count

    i_ktq = TetrahedronMethod(np.eye(3), (6, 6, 6)).i_ktq  # 1296 tetrahedra, so >1 batch...
    i_ktq = np.concatenate([i_ktq, i_ktq[-50:]])  # ...with unequal weights, as from symmetry
    n = 6**3
    eigenvalues = np.column_stack(
        (
            np.full(n, -2.0),
            np.linspace(-1, 1, n),
            np.round(np.linspace(1, 2, n)),
            np.full(n, 3.0),
            4 + 1e-8 * np.linspace(-1, 1, n),  # narrow band, sensitive to rounding errors
        )
    )
    energies = np.unique(np.r_[np.linspace(-3, 5, 101), eigenvalues.ravel()])
    expected = [count(energy, eigenvalues, i_ktq)[0] for energy in energies]
    actual = _count_states(energies, eigenvalues, i_ktq)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert np.isfinite(actual).all()
    assert np.all(np.diff(actual) >= -1e-12)
    assert actual[0] == 0
    assert actual[-1] == pytest.approx(eigenvalues.shape[1], abs=1e-12)


def test_gpaw_fermi_dos_explicit_mesh(tmp_path):
    """
    Round-off in an explicit mesh must preserve GPAW's BZ-to-IBZ mapping.
    """
    gpaw = pytest.importorskip("gpaw")
    from ase.dft.kpoints import monkhorst_pack
    from gpaw.tetrahedron import TetrahedronMethod, count

    mesh = (3, 3, 3)
    kpoints = monkhorst_pack(mesh)
    kpoints[:, 0] += np.linspace(1e-16, -1e-16, len(kpoints))
    assert not np.array_equal(np.lexsort(kpoints.T[::-1]), np.arange(len(kpoints)))
    _band_edge_calculation("GaAs", tmp_path, kpts=kpoints.tolist())
    resolution = 0.02
    fdos, _, _ = get_fermi_dos(tmp_path, resolution=resolution)
    assert np.allclose(np.diff(fdos.energies), resolution)
    calc = gpaw.GPAW(tmp_path / "singlepoint.gpw", txt=None)
    tetrahedra = TetrahedronMethod(calc.atoms.cell.reciprocal(), mesh, bz2ibzmap=calc.get_bz_to_ibz_map())
    values = _get_eigenvalues(calc, raw=True)[Spin.up][..., 0]
    edges = np.append(fdos.energies - resolution / 2, fdos.energies[-1] + resolution / 2)
    assert edges[1] < values.min() < values.max() < edges[-2]  # empty bins at both ends
    expected = np.diff([count(energy, values, tetrahedra.i_ktq)[0] for energy in edges])
    np.testing.assert_allclose(
        fdos.get_densities(), 2 * np.maximum(expected, 0) / np.diff(edges), atol=1e-8
    )
    calc.atoms.calc = None
    with pytest.raises(ValueError, match="resolution must be a positive"):
        get_fermi_dos(tmp_path, resolution=0)


def _point_dos_carriers(fdos, point_dos, temperature):
    """
    Integrate a DOS sampled at ``fdos.energies`` (in states/eV) for the
    electron and hole concentrations (in cm^-3) at ``fdos.efermi``.
    """
    from ase.units import kB
    from scipy.special import expit

    carriers = point_dos * expit(-np.abs(fdos.energies - fdos.efermi) / (kB * temperature))
    return [
        np.trapezoid(carriers[mask], fdos.energies[mask]) / (fdos.volume * 1e-24)
        for mask in (fdos.energies >= fdos.efermi, fdos.energies < fdos.efermi)
    ]


def test_gpaw_fermi_dos(gpaw_competing_phases):
    """Real primitive MgO: energy reference, spin degeneracy, electron count and gap."""
    from ase.io.gpw import read_gpw
    from gpaw.dos import DOSCalculator

    from doped.io.gpaw.outputs import _open_gpaw_restart

    root, names, _, _, _ = gpaw_competing_phases
    folder = root / names["MgO"]
    path = folder / "singlepoint.gpw"
    fdos, vbm, gap = get_fermi_dos(folder)
    file_dos, file_vbm, file_gap = get_fermi_dos(path)
    assert isinstance(fdos, FermiDos)
    np.testing.assert_array_equal(fdos.energies, file_dos.energies)
    np.testing.assert_array_equal(fdos.get_densities(), file_dos.get_densities())
    assert (vbm, gap) == (file_vbm, file_gap)
    stored = read_gpw(path).calc
    expected_gap, expected_cbm, expected_vbm = _get_band_edges(
        # ASE reads raw occupations from the restart, independent of GPAW's DOS implementation:
        _get_eigenvalues(stored),
        stored.get_k_point_weights(),
        stored.get_fermi_level(),
    )
    assert (vbm, gap) == pytest.approx((expected_vbm, expected_gap))
    assert fdos.efermi == pytest.approx((expected_cbm + vbm) / 2)
    assert fdos.nelecs == pytest.approx(16)  # Mg's default PAW dataset includes 2s/2p semicore
    assert fdos.volume == pytest.approx(stored.atoms.get_volume())
    assert set(fdos.densities) == {Spin.up}
    spacing = fdos.energies[1] - fdos.energies[0]
    in_gap = (fdos.energies > vbm + spacing) & (fdos.energies < vbm + gap - spacing)
    assert np.all(fdos.get_densities()[in_gap] == 0)
    assert fdos.get_gap() == pytest.approx(gap, abs=0.02)
    occupied = fdos.energies < fdos.efermi
    assert np.trapezoid(fdos.get_densities()[occupied], fdos.energies[occupied]) == pytest.approx(
        fdos.nelecs, rel=2e-3
    )
    # All calculated bands, including spin degeneracy (not normalised per volume):
    assert np.trapezoid(fdos.get_densities(), fdos.energies) == pytest.approx(
        2 * stored.get_number_of_bands(),
        rel=2e-3,
    )
    with _open_gpaw_restart(path, txt=None) as calc:
        native = DOSCalculator.from_calculator(calc, shift_fermi_level=False)
        point_dos = native.raw_dos(fdos.energies, width=0.0)
    for temperature in (300, 1000):
        electrons, holes = fdos.get_e_h_concs(fdos.efermi, temperature)
        assert np.isfinite([electrons, holes]).all()
        assert electrons >= 0
        assert holes >= 0
        # Direct integration of GPAW's point DOS is an independent check on carrier units and
        # normalisation: its missed deep semicore bands do not contribute to thermally excited carriers.
        np.testing.assert_allclose(
            [electrons, holes], _point_dos_carriers(fdos, point_dos, temperature), rtol=0.01, atol=0
        )
        # default energy resolution is converged:
        fine_dos, _, _ = get_fermi_dos(path, resolution=0.0005)
        np.testing.assert_allclose(
            [electrons, holes], fine_dos.get_e_h_concs(fdos.efermi, temperature), rtol=5e-4, atol=0
        )


def test_gpaw_fermi_dos_thermodynamics(gpaw_competing_phases):
    """
    Native restart dispatch through DefectThermodynamics, serialization and
    FermiSolver.
    """
    root, names, _, _, _ = gpaw_competing_phases
    dos_path = root / names["MgO"]
    fdos, vbm, gap = get_fermi_dos(dos_path)
    mgo = Path(gpaw_data_dir) / "MgO"
    entry = DefectParser.from_paths(
        defect_path=mgo / "v_Mg_-2",
        bulk_path=mgo / "bulk",
        dielectric=9.9934,
        calculator="gpaw",
        parse_projected_eigen=False,
    ).defect_entry
    thermo = DefectThermodynamics(
        [entry],
        calculator="gpaw",
        bulk_dos=dos_path,
        vbm=vbm,
        band_gap=gap,
        chempots={"Mg": -1.0, "O": -1.0},
        check_compatibility=False,
    )
    np.testing.assert_allclose(thermo.bulk_dos.tdos, fdos.tdos)
    restored = DefectThermodynamics.from_dict(thermo.as_dict())
    assert restored.calculator == "gpaw"
    restored.bulk_dos = dos_path  # dispatch after round-trip
    reference = thermo.get_equilibrium_fermi_level(temperature=1000, return_concs=True)
    assert np.isfinite(reference).all()
    solver = FermiSolver(restored, bulk_dos=dos_path)
    solved = solver.defect_thermodynamics.get_equilibrium_fermi_level(temperature=1000, return_concs=True)
    assert solved == pytest.approx(reference)
    result = solver.scan_temperature(temperature_range=[1000])
    assert result["Fermi Level (eV wrt VBM)"].iloc[0] == pytest.approx(reference[0])
    assert result["Electrons (cm^-3)"].iloc[0] == pytest.approx(reference[1])
    assert result["Holes (cm^-3)"].iloc[0] == pytest.approx(reference[2])


def test_gpaw_fermi_dos_spin_polarized(tmp_path):
    """
    A real ferromagnetic Fe mesh has two unequal DOS channels with unit spin
    degeneracy.
    """
    gpaw = pytest.importorskip("gpaw")
    atoms = bulk("Fe", "bcc", a=2.87)
    atoms.set_initial_magnetic_moments([2.2])
    calc = gpaw.GPAW(
        mode={"name": "pw", "ecut": 250}, xc="PBE", kpts=(3, 3, 3), spinpol=True, nbands=12, txt=None
    )
    atoms.calc = calc
    atoms.get_potential_energy()
    calc.write(tmp_path / "final.gpw")
    fdos, vbm, gap = get_fermi_dos(tmp_path)
    assert gap == 0
    assert vbm == pytest.approx(calc.get_fermi_level())
    assert set(fdos.densities) == {Spin.up, Spin.down}
    assert not np.allclose(fdos.densities[Spin.up], fdos.densities[Spin.down])
    assert fdos.nelecs == pytest.approx(calc.get_number_of_electrons())
    for values in fdos.densities.values():
        assert np.trapezoid(values, fdos.energies) == pytest.approx(12, rel=2e-3)
    atoms.calc = None


def test_gpaw_fermi_dos_smearing_reference(tmp_path):
    """
    SCF Ef above the CBM must not misplace FermiDos's carrier-integration
    bounds.
    """
    gpaw = pytest.importorskip("gpaw")
    _band_edge_calculation(
        "GaAs",
        tmp_path,
        kpts={"size": (2, 2, 2), "gamma": True},
        occupations={"name": "fermi-dirac", "width": 0.1},
    )
    fdos, vbm, gap = get_fermi_dos(tmp_path)
    calc = gpaw.GPAW(tmp_path / "singlepoint.gpw", txt=None)
    assert calc.get_fermi_level() > vbm + gap
    assert fdos.efermi == pytest.approx(vbm + gap / 2)
    assert fdos.energies[fdos.idx_vbm] == pytest.approx(vbm, abs=0.02)
    assert fdos.energies[fdos.idx_cbm] == pytest.approx(vbm + gap, abs=0.02)
    calc.atoms.calc = None


def test_gpaw_fermi_dos_requires_dos_mesh():
    """
    Existing Gamma-only restart data cannot supply a tetrahedron carrier DOS.
    """
    pytest.importorskip("gpaw")
    with pytest.raises(ValueError, match="at least two k-points"):
        get_fermi_dos(Path(gpaw_data_dir) / "MgO" / "bulk")


def test_gpaw_fermi_dos_non_collinear(tmp_path):
    """
    Spinor bands count once each, giving the same DOS as a spin-paired
    calculation for a non-magnetic system without spin-orbit coupling.
    """
    pytest.importorskip("gpaw")
    results = []
    for name, settings in [("paired", {}), ("spinor", {"magmoms": [[0, 0, 0], [0, 0, 0]]})]:
        kpts = {"size": (2, 2, 2), "gamma": True}
        _band_edge_calculation("GaAs", tmp_path / name, xc="LDA", kpts=kpts, symmetry="off", **settings)
        results.append(get_fermi_dos(tmp_path / name))
    (paired, vbm, gap), (spinor, spinor_vbm, spinor_gap) = results
    assert (spinor_vbm, spinor_gap) == pytest.approx((vbm, gap), abs=1e-3)
    assert spinor.nelecs == pytest.approx(paired.nelecs)
    np.testing.assert_allclose(
        spinor.get_e_h_concs(spinor.efermi, 300), paired.get_e_h_concs(paired.efermi, 300), rtol=0.02
    )


def test_gpaw_fermi_dos_fixed_magnetic_moment(tmp_path):
    """
    Separate spin-channel Fermi levels are only ambiguous for metals.
    """
    gpaw = pytest.importorskip("gpaw")
    for system, atoms, nbands in [
        ("insulator", Atoms("H", cell=[4, 4, 4], pbc=True), 6),
        ("metal", bulk("Fe", "bcc", a=2.87), 12),
    ]:
        atoms.set_initial_magnetic_moments([1.0 if system == "insulator" else 2.2])
        atoms.calc = gpaw.GPAW(
            mode={"name": "pw", "ecut": 250},
            xc="LDA",
            kpts=(2, 2, 2),
            nbands=nbands,
            occupations={"name": "fermi-dirac", "width": 0.05, "fixmagmom": True},
            txt=None,
        )
        atoms.get_potential_energy()
        atoms.calc.write(tmp_path / f"{system}.gpw")
        atoms.calc = None
    fdos, vbm, gap = get_fermi_dos(tmp_path / "insulator.gpw")
    assert gap > 1
    assert fdos.efermi == pytest.approx(vbm + gap / 2)
    assert fdos.nelecs == pytest.approx(1)
    for spin, n_filled in [(Spin.up, 1), (Spin.down, 0)]:
        occupied = fdos.energies < fdos.efermi
        states = np.trapezoid(fdos.densities[spin][occupied], fdos.energies[occupied])
        assert states == pytest.approx(n_filled, abs=1e-6)
    with pytest.raises(NotImplementedError, match="single Fermi level"):
        get_fermi_dos(tmp_path / "metal.gpw")


def test_gpaw_fermi_dos_invalid_sampling_and_bands(tmp_path):
    """
    Real restarts without a full DOS mesh or empty bands give actionable
    errors.
    """
    pytest.importorskip("gpaw")
    _band_edge_calculation("Cu", tmp_path / "irregular", kpts=[[0, 0, 0], [0.13, 0.2, 0.3]])
    with pytest.raises(ValueError, match="regular Monkhorst-Pack"):
        get_fermi_dos(tmp_path / "irregular")
    structure = AseAtomsAdaptor.get_structure(bulk("MgO", "rocksalt", a=4.21))
    _run_phase_calculation(
        structure,
        tmp_path / "occupied_only",
        {
            "mode": {"name": "pw", "ecut": 250},
            "xc": "PBE",
            "spinpol": False,
            "kpts": (2, 2, 2),
            "nbands": 0,
        },
    )
    with pytest.raises(ValueError, match="occupied and unoccupied"):
        get_fermi_dos(tmp_path / "occupied_only")


@pytest.fixture(scope="module")
def gpaw_phase_inputs(gpaw_competing_phases):
    """
    A serialised CompetingPhases workflow built from real MgO, Mg and O2
    calculations.
    """
    root, names, _, _, _ = gpaw_competing_phases
    entries = []
    for phase, name in names.items():
        entry = get_competing_phase_entry(root / name)
        entry.data["energy_above_hull"] = 0
        if phase == "O2":
            entry.data["molecule"] = True
        entries.append(entry)
    return CompetingPhases.from_dict(
        {
            "entries": entries,
            "extrinsic_entries": [],
            "intrinsic_elements": ["Mg", "O"],
            "calculator": "gpaw",
        }
    )


def test_gpaw_competing_phase_inputs(gpaw_phase_inputs, tmp_path):
    """
    Phase categories, mesh units, spin seeds and user overrides follow the
    shared workflow.
    """
    cp = gpaw_phase_inputs
    settings = {"xc": "PBE", "mode": {"name": "pw", "ecut": 300}}
    original = copy.deepcopy(settings)
    relax = cp.get_relaxation_sets(output_path=tmp_path / "relax", gpaw_settings=settings)
    static = cp.get_singlepoint_sets(output_path=tmp_path / "static", gpaw_settings=settings)
    assert len(relax) == 3
    assert len(static) == 3
    assert settings == original
    assert not (tmp_path / "relax").exists()  # generation has no side effects
    for phase_set in relax.values():
        phase = phase_set.structure.composition.reduced_formula
        pars = phase_set.gpaw_settings
        assert phase_set.charge_state == 0
        assert phase_set.relax_cell is False
        assert pars["symmetry"] == {"point_group": True}
        if phase == "Mg":
            assert pars["occupations"] == {"name": "methfessel-paxton", "order": 1, "width": 0.2}
        else:
            assert pars["occupations"] == {"name": "methfessel-paxton", "order": 0, "width": 0.05}
        if phase == "O2":
            assert pars["kpts"]["size"] == (1, 1, 1)
            assert pars["initial_magnetic_moments"] == pytest.approx([1, 1])
            assert pars["spinpol"]
        else:
            assert not pars["spinpol"]
            assert np.prod(pars["kpts"]["size"]) > 1
    for phase_set in static.values():
        name = phase_set.gpaw_settings["occupations"]["name"]
        phase = phase_set.structure.composition.reduced_formula
        if phase in {"Mg", "O2"}:
            assert name == "methfessel-paxton"
        else:
            assert name == "tetrahedron-method"
        if phase == "Mg":
            assert phase_set.gpaw_settings["nbands"] == "200%"
            assert tuple(phase_set.gpaw_settings["kpts"]["size"]) == (12, 12, 7)
        elif phase == "MgO":
            assert tuple(phase_set.gpaw_settings["kpts"]["size"]) == (9, 9, 9)

    explicit = cp.get_singlepoint_sets(
        gpaw_settings={
            **settings,
            "kpts": (2, 2, 2),
            "occupations": {"name": "fermi-dirac", "width": 0.03},
            "spinpol": False,
            "nbands": 24,
        }
    )
    for phase_set in explicit.values():
        assert phase_set.gpaw_settings["occupations"] == {"name": "fermi-dirac", "width": 0.03}
        assert not phase_set.gpaw_settings["spinpol"]
        assert phase_set.gpaw_settings["nbands"] == 24
        assert "initial_magnetic_moments" not in phase_set.gpaw_settings
    assert all(isinstance(s, SOCSinglePointSet) for s in cp.get_singlepoint_sets(soc=True).values())
    assert all(s.gpaw_settings["nbands"] == "200%" for s in cp.get_singlepoint_sets(soc=True).values())


@pytest.mark.parametrize(
    ("moments", "expected"),
    [({"Ni": 2}, [1, 1]), ({"O": 0}, [0, 0]), ([0, 0], [0, 0])],
)
def test_gpaw_phase_magnetic_overrides(gpaw_phase_inputs, moments, expected):
    """
    Element-specific overrides retain unlisted seeds; explicit zeros remove the
    O2 triplet.
    """
    settings = {"initial_magnetic_moments": moments}
    original = copy.deepcopy(settings)
    sets = gpaw_phase_inputs.get_singlepoint_sets(gpaw_settings=settings)
    oxygen = next(s for s in sets.values() if s.structure.composition.reduced_formula == "O2")
    assert oxygen.gpaw_settings["spinpol"] == bool(np.any(expected))
    if np.any(expected):
        assert oxygen.gpaw_settings["initial_magnetic_moments"] == expected
    else:
        assert "initial_magnetic_moments" not in oxygen.gpaw_settings
    if isinstance(moments, dict):
        assert all(
            not s.gpaw_settings["spinpol"]
            for s in sets.values()
            if s.structure.composition.reduced_formula != "O2"
        )
    assert settings == original


@pytest.mark.parametrize("input_class", [SOCSinglePointSet, DefectRelaxSet])
def test_gpaw_soc_band_defaults(input_class):
    """
    SOC sources include empty bands by default and preserve explicit counts,
    while Gamma pre-relaxations only use explicit counts.
    """
    structure = AseAtomsAdaptor.get_structure(bulk("GaAs", "zincblende", a=5.75))
    options = {"soc": True} if input_class is DefectRelaxSet else {}
    for settings, expected in [({}, "200%"), ({"nbands": 20}, 20), ({"nbands": "300%"}, "300%")]:
        original = copy.deepcopy(settings)
        input_set = input_class(structure, gpaw_settings=settings, **options)
        assert input_set.gpaw_settings["nbands"] == expected
        assert settings == original
        if input_class is DefectRelaxSet:
            stages = input_class(structure, gpaw_settings={**settings, "kpts": (2, 2, 2)}, soc=True).stages
            assert stages["gpaw_gam"].gpaw_settings.get("nbands") == settings.get("nbands")
            assert stages["gpaw_std"].gpaw_settings["nbands"] == expected
    assert "nbands" not in DefectDictSet(structure).gpaw_settings


def test_gpaw_competing_phase_convergence_inputs(gpaw_phase_inputs, tmp_path):
    """
    Distinct mesh tests skip molecules, filter extrinsic entries and round-trip
    calculator dispatch.
    """
    cp = CompetingPhases.from_dict(gpaw_phase_inputs.as_dict())
    assert cp.calculator == "gpaw"
    cp.extrinsic_entries = [entry for entry in cp.entries if entry.composition.reduced_formula == "Mg"]
    sets = cp.write_kpoint_convergence_files(
        kpoints_metals=(5, 25, 1),
        kpoints_nonmetals=(10, 11, 1),
        output_path=tmp_path,
        gpaw_settings={"mode": {"name": "pw", "ecut": 250}},
    )
    assert sets
    seen = set()
    for folder, phase_set in sets.items():
        phase = phase_set.structure.composition.reduced_formula
        assert phase != "O2"
        mesh = tuple(phase_set.gpaw_settings["kpts"]["size"])
        assert (phase, mesh) not in seen
        seen.add((phase, mesh))
        assert phase_set.gpaw_settings["xc"] == "PBE"
        assert (Path(folder) / "singlepoint.py").is_file()
    phases = [phase for phase, _mesh in seen]
    assert phases.count("MgO") == 1  # one non-metal density
    assert phases.count("Mg") > 1
    only = cp.get_kpoint_convergence_sets(
        extrinsic_only=True,
        kpoints_metals=(5, 25, 1),
        kpoints_nonmetals=(5, 25, 1),
    )
    assert only
    assert all(s.structure.composition.reduced_formula == "Mg" for s in only.values())
    with pytest.raises(ValueError, match="kpts"):
        cp.get_kpoint_convergence_sets(gpaw_settings={"kpts": (2, 2, 2)})
    with pytest.raises(ValueError, match="k-point ranges"):
        cp.get_kpoint_convergence_sets(kpoints_metals=(10, 1, 0))
    sparse = cp.get_singlepoint_sets(gpaw_settings={"kpts": (1, 1, 1)})
    assert all(s.gpaw_settings["occupations"]["name"] == "methfessel-paxton" for s in sparse.values())


def test_gpaw_competing_phase_generated_scripts(gpaw_phase_inputs, tmp_path):
    """
    Generate -> run real GPAW phase scripts -> parse chemical potentials.
    """
    settings = {
        "xc": "PBE",
        "mode": {"name": "pw", "ecut": 300},
        "kpts": (2, 2, 2),
        "initial_magnetic_moments": {"Ni": 2},
    }
    sets = gpaw_phase_inputs.write_singlepoint_files(
        gpaw_settings=settings,
        output_path=tmp_path,
        subfolder=".",
        positions=True,
    )
    energies = {}
    for folder, input_set in sets.items():
        with contextlib.chdir(folder):
            namespace = runpy.run_path("singlepoint.py")
        phase = input_set.structure.composition.reduced_formula
        energies[phase] = namespace["energy"]
        assert np.isfinite(energies[phase])
        entry = get_competing_phase_entry(folder)
        assert entry.energy == pytest.approx(energies[phase])
        if phase == "O2":
            assert entry.data["summary"]["total_magnetization"] == pytest.approx(2, abs=0.01)
        namespace["atoms"].calc = None
    analyzer = CompetingPhasesAnalyzer("MgO", entries=tmp_path, calculator="gpaw")
    assert len(analyzer.entries) == 3
    assert analyzer.chempots["elemental_refs"]["Mg"] == pytest.approx(energies["Mg"] / 2, abs=1e-5)
    assert analyzer.chempots["elemental_refs"]["O"] == pytest.approx(energies["O2"] / 2, abs=1e-5)


def test_gpaw_cell_relaxation_script(tmp_path):
    """
    A real PW Si cell changes volume, stores physical atoms and resumes from
    its trajectory.
    """
    pytest.importorskip("gpaw")
    structure = AseAtomsAdaptor.get_structure(bulk("Si", "diamond", a=5.8))
    phase_set = DefectDictSet(
        structure,
        relax_cell=True,
        gpaw_settings={
            "mode": {"name": "pw", "ecut": 300},
            "xc": "PBE",
            "kpts": (2, 2, 2),
            "symmetry": {"point_group": True},
            "spinpol": False,
            "optimizer": "BFGS",
            "fmax": 0.1,
        },
    )
    phase_set.write_input(tmp_path)
    with contextlib.chdir(tmp_path):
        namespace = runpy.run_path("relax.py")
    volume = namespace["atoms"].get_volume()
    assert abs(volume / structure.volume - 1) > 0.01
    assert namespace["dyn"].converged()
    frames = read(tmp_path / "relax.traj", ":")
    assert len(frames) > 1
    assert all(len(frame) == len(structure) for frame in frames)  # not filter pseudo-atoms
    assert frames[-1].get_volume() == pytest.approx(volume)
    namespace["atoms"].calc = None
    # A rewritten CIF with another volume must not replace the converged trajectory on resubmission:
    changed = structure.copy()
    changed.scale_lattice(structure.volume * 0.7)
    from pymatgen.io.cif import CifWriter

    CifWriter(changed).write_file(tmp_path / "structure.cif")
    with contextlib.chdir(tmp_path):
        resumed = runpy.run_path("relax.py")
    assert resumed["atoms"].get_volume() == pytest.approx(volume, rel=1e-3)
    resumed["atoms"].calc = None


def test_gpaw_phase_cell_validation(gpaw_phase_inputs, tmp_path):
    """
    Molecular vacuum cells stay fixed; unsupported crystal cell relaxations
    write nothing.
    """
    sets = gpaw_phase_inputs.get_relaxation_sets(
        output_path=tmp_path / "PBE",
        relax_cell=True,
        gpaw_settings={"xc": "PBE"},
    )
    assert all(s.relax_cell == (s.structure.composition.reduced_formula != "O2") for s in sets.values())
    with pytest.raises(ValueError, match="non-hybrid plane-wave"):
        gpaw_phase_inputs.write_relaxation_files(output_path=tmp_path / "HSE", relax_cell=True)
    assert not (tmp_path / "HSE").exists()
    with pytest.raises(ValueError, match="relax_cell=True"):
        DefectDictSet(next(iter(sets.values())).structure, calculation_type="singlepoint", relax_cell=True)


def test_gpaw_phase_magnetic_order(tmp_path):
    """
    A real AFM Fe cell retains both opposite site moments instead of collapsing
    to one atom.
    """
    gpaw = pytest.importorskip("gpaw")
    from pymatgen.core.entries import ComputedStructureEntry

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.2, -2.2])
    settings = {
        "mode": {"name": "pw", "ecut": 250},
        "xc": "PBE",
        "kpts": (2, 2, 2),
        "occupations": {"name": "fermi-dirac", "width": 0.1},
    }
    atoms.calc = gpaw.GPAW(**settings, spinpol=True, txt=None)
    energy = atoms.get_potential_energy()
    entry = ComputedStructureEntry(
        AseAtomsAdaptor.get_structure(atoms.copy()),
        energy,
        data={
            "energy_above_hull": 0,
            "summary": {"band_gap": 0, "total_magnetization": atoms.get_magnetic_moment()},
        },
    )
    cp = CompetingPhases.from_dict({"entries": [entry], "calculator": "gpaw"})
    sets = cp.write_singlepoint_files(gpaw_settings=settings, output_path=tmp_path, positions=True)
    folder, input_set = next(iter(sets.items()))
    assert len(input_set.structure) == 2
    assert input_set.gpaw_settings["spinpol"]
    assert sorted(input_set.gpaw_settings["initial_magnetic_moments"]) == pytest.approx([-2.2, 2.2])
    with contextlib.chdir(folder):
        namespace = runpy.run_path("singlepoint.py")
    assert namespace["energy"] == pytest.approx(energy, abs=1e-3)
    namespace["atoms"].calc = None
    atoms.calc = None


def test_gpaw_phase_requires_structure(gpaw_phase_inputs, tmp_path):
    """
    A phase without a structure is skipped without preventing other inputs.
    """
    from pymatgen.core.entries import ComputedEntry

    source = next(e for e in gpaw_phase_inputs.entries if e.composition.reduced_formula == "MgO")
    entry = ComputedEntry(source.composition, source.energy, data=copy.deepcopy(source.data))
    entries = [entry, *(e for e in gpaw_phase_inputs.entries if e is not source)]
    cp = CompetingPhases.from_dict({"entries": entries, "calculator": "gpaw"})
    for writer in (
        cp.write_singlepoint_files,
        cp.write_relaxation_files,
        cp.write_kpoint_convergence_files,
    ):
        sets, _, captured = _run_func_and_capture_stdout_warnings(
            writer, output_path=tmp_path / writer.__name__
        )
        _check_warnings(
            captured,
            [("No structure is available", "MgO"), ("Skipping GPAW inputs", "MgO")],
        )
        assert sets
        assert all(s.structure.composition.reduced_formula != "MgO" for s in sets.values())
        assert not list((tmp_path / writer.__name__).glob("MgO*"))


@pytest.mark.parametrize("soc", [False, True])
def test_gpaw_phase_singlepoint_positions(gpaw_phase_inputs, tmp_path, soc):
    """
    Single-point scripts require an explicit geometry and preserve it when
    settings are rewritten.
    """
    sets = gpaw_phase_inputs.write_singlepoint_files(output_path=tmp_path, soc=soc)
    geometries = []
    for folder, input_set in sets.items():
        scalar_folder = Path(folder) / "gpaw_std" if soc else Path(folder)
        path = scalar_folder / "structure.cif"
        assert not path.exists()
        with contextlib.chdir(scalar_folder), pytest.raises(FileNotFoundError, match=r"structure\.cif"):
            runpy.run_path("singlepoint.py")
        structure = input_set.structure.copy()
        structure.scale_lattice(structure.volume * 1.1)
        structure.to(filename=path)
        geometries.append(path)
    before = {path: path.read_bytes() for path in geometries}
    _, _, captured = _run_func_and_capture_stdout_warnings(
        gpaw_phase_inputs.write_singlepoint_files,
        output_path=tmp_path,
        soc=soc,
        gpaw_settings={"xc": "PBE"},
    )
    _check_warnings(captured, [(str(folder), "Overwriting") for folder in sets])
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.fixture(scope="module")
def gpaw_staged_workflow(tmp_path_factory):
    """
    Run a charged Mg vacancy through real Gamma and full-k relaxations, plus
    its full-k bulk reference, using an eight-site MgO host.
    """
    pytest.importorskip("gpaw")
    root = tmp_path_factory.mktemp("gpaw_stages")
    host = Structure.from_spacegroup("Fm-3m", np.eye(3) * 4.21, ["Mg", "O"], [[0] * 3, [0.5] * 3])
    generator, _, _ = _run_func_and_capture_stdout_warnings(
        DefectsGenerator, host, generate_supercell=False
    )
    entry = copy.deepcopy(generator["v_Mg_-2"])
    defect = _get_defect_supercell(entry)
    oxygen = next(i for i, site in enumerate(defect) if site.specie.symbol == "O")
    defect.translate_sites([oxygen], [0.15, 0, 0], frac_coords=False)
    settings = {
        "mode": {"name": "pw", "ecut": 250},
        "xc": "PBE",
        "kpts": (2, 1, 1),
        "spinpol": False,
        "optimizer": "BFGS",
        "fmax": 0.4,
    }
    inputs = DefectsSet({"v_Mg_-2": entry}, gpaw_settings=settings, gamma_pre_relax=True)
    inputs.write_files(root, rattle=False, processes=1)
    with contextlib.chdir(root / "v_Mg_-2"):
        runpy.run_path("run.py")
    with contextlib.chdir(root / "MgO_bulk"):
        namespace = runpy.run_path("singlepoint.py")
        namespace["atoms"].calc = None
    return root, inputs


def test_gpaw_staged_relaxation_handoff(gpaw_staged_workflow):
    """
    The final stage starts at the Gamma-relaxed geometry, with the same cell
    and charge but different k-point sampling.
    """
    from ase.io.gpw import read_gpw

    root, inputs = gpaw_staged_workflow
    folder = root / "v_Mg_-2"
    assert isinstance(inputs["v_Mg_-2"], DefectRelaxSet)
    gamma = read_gpw(folder / "gpaw_gam/relaxed.gpw")
    first_final_frame = read(folder / "gpaw_std/relax.traj", index=0)
    np.testing.assert_allclose(first_final_frame.positions, gamma.positions, atol=1e-8)
    np.testing.assert_allclose(first_final_frame.cell, gamma.cell, atol=1e-8)
    initial = read(folder / "gpaw_gam/structure.cif")
    assert not np.allclose(initial.positions, gamma.positions, atol=1e-3)
    pre = get_competing_phase_entry(folder / "gpaw_gam")
    final = get_competing_phase_entry(folder / "gpaw_std")
    assert pre.data["gpaw_parameters"]["charge"] == -2
    assert final.data["gpaw_parameters"]["charge"] == -2
    assert pre.data["kpoints"] == [[1, 1, 1]]
    assert final.data["kpoints"] == [[2, 1, 1]]
    assert _find_gpaw_output(folder) == str(folder / "gpaw_std/relaxed.gpw")
    assert _find_gpaw_output(folder, subfolder="gpaw_gam") == str(folder / "gpaw_gam/relaxed.gpw")
    restored = DefectsSet.from_json(root / inputs.json_name)
    assert restored.gamma_pre_relax
    assert list(restored["v_Mg_-2"].stages) == ["gpaw_gam", "gpaw_std"]
    unpickled = pickle.loads(pickle.dumps(inputs))
    assert list(unpickled["v_Mg_-2"].stages) == ["gpaw_gam", "gpaw_std"]


def test_gpaw_staged_parser(gpaw_staged_workflow):
    """
    Both direct and directory parsers use the final stage with a legacy-layout
    bulk reference, and retain matching final calculation settings.
    """
    root, _ = gpaw_staged_workflow
    direct = DefectParser.from_paths(
        defect_path=root / "v_Mg_-2",
        bulk_path=root / "MgO_bulk",
        calculator="gpaw",
        dielectric=9.9934,
        error_tolerance=10,
        parse_projected_eigen=False,
    ).defect_entry
    parser = DefectsParser(
        output_path=root,
        calculator="gpaw",
        dielectric=9.9934,
        error_tolerance=10,
        parse_projected_eigen=False,
        processes=1,
        json_filename=False,
    )
    assert set(parser.defect_dict) == {"v_Mg_-2"}
    parsed = parser.defect_dict["v_Mg_-2"]
    assert parsed.charge_state == -2
    assert parsed.sc_entry.energy == pytest.approx(direct.sc_entry.energy)
    assert parsed.corrections == pytest.approx(direct.corrections)
    assert parsed.calculation_metadata["mismatching_gpaw_parameters"] is False
    assert "gpaw_std" in parsed.calculation_metadata["defect_path"]


def test_gpaw_staged_resume(gpaw_staged_workflow, tmp_path):
    """
    A full-k trajectory takes precedence over the previous stage, even if its
    restart has gone; empty/header-only local trajectories use the predecessor.
    """
    root, _ = gpaw_staged_workflow
    source = root / "v_Mg_-2"
    shutil.copytree(source, tmp_path / "defect")
    folder = tmp_path / "defect"
    final_atoms = read(folder / "gpaw_std/relax.traj", index=-1)
    (folder / "gpaw_gam/relaxed.gpw").unlink()
    with contextlib.chdir(folder / "gpaw_std"):
        namespace = runpy.run_path("relax.py")
    assert namespace["dyn"].converged()
    np.testing.assert_allclose(namespace["atoms"].positions, final_atoms.positions, atol=1e-8)
    namespace["atoms"].calc = None

    for frames in (b"", []):
        trajectory = folder / "gpaw_std/relax.traj"
        if isinstance(frames, bytes):
            trajectory.write_bytes(frames)
        else:
            with Trajectory(trajectory, "w"):
                pass
        with pytest.raises(FileNotFoundError, match="preceding GPAW relaxation"):
            _run_script_setup(folder / "gpaw_std/relax.py")
        shutil.copyfile(source / "gpaw_gam/relaxed.gpw", folder / "gpaw_gam/relaxed.gpw")
        setup = _run_script_setup(folder / "gpaw_std/relax.py")
        expected = read(source / "gpaw_gam/relaxed.gpw")
        np.testing.assert_allclose(setup["atoms"].positions, expected.positions, atol=1e-8)
        (folder / "gpaw_gam/relaxed.gpw").unlink()


def test_gpaw_staged_input_layout(gpaw_staged_workflow, tmp_path):
    """
    Rattle only the first stage and keep the bulk static at the final mesh;
    Gamma-only targets avoid a duplicate pre-relaxation.
    """
    root, inputs = gpaw_staged_workflow
    staged = inputs["v_Mg_-2"]
    staged.write_input(tmp_path / "rattled", rattle=True)
    gamma = Structure.from_file(tmp_path / "rattled/gpaw_gam/structure.cif")
    full = Structure.from_file(tmp_path / "rattled/gpaw_std/structure.cif")
    assert gamma != full
    np.testing.assert_allclose(full.frac_coords, staged.structure.frac_coords, atol=1e-7)
    only_gamma = DefectRelaxSet(staged.structure, gpaw_settings={"xc": "PBE", "kpts": (1, 1, 1)})
    assert list(only_gamma.stages) == ["gpaw_std"]
    only_gamma.write_input(tmp_path / "gamma_only")
    assert (tmp_path / "gamma_only/gpaw_std/relax.py").is_file()
    assert not (tmp_path / "gamma_only/gpaw_gam").exists()
    assert "previous" not in (tmp_path / "gamma_only/gpaw_std/relax.py").read_text()
    with pytest.raises(ValueError, match="gamma_pre_relax"):
        DefectsSet(inputs.defect_entries, calculation_type="singlepoint", gamma_pre_relax=True)
    with pytest.raises(ValueError, match="previous_stage"):
        DefectDictSet(staged.structure, calculation_type="singlepoint", previous_stage="../gpaw_gam")
    invalid = DefectRelaxSet(staged.structure, gpaw_settings={"kpts": (2, 1, 1)})
    invalid.stages["gpaw_std"].gpaw_settings["mode"] = {"name": "lcao"}  # HSE requires PW
    with pytest.raises(ValueError, match="hybrid functional"):
        invalid.write_input(tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
    assert (root / "MgO_bulk/singlepoint.py").is_file()
    assert not (root / "MgO_bulk/run.py").exists()


@pytest.mark.parametrize("singlepoint", [False, True])
def test_gpaw_staged_failure_stops_handoff(gpaw_staged_workflow, tmp_path, singlepoint):
    """
    A real SCF convergence failure in the pre-relaxation must not start the
    full-k calculation or create its restart output.
    """
    gpaw = pytest.importorskip("gpaw")
    source, inputs = gpaw_staged_workflow
    original = inputs["v_Mg_-2"]
    if singlepoint:
        staged = SOCSinglePointSet(
            original.structure,
            charge_state=-2,
            gpaw_settings={**original.gpaw_settings, "maxiter": 1},
        )
    else:
        staged = DefectRelaxSet(
            original.structure, charge_state=-2, gpaw_settings=original.gpaw_settings, soc=True
        )
        staged.stages["gpaw_gam"].gpaw_settings["maxiter"] = 1
    staged.write_input(tmp_path)
    run_soc_calculation(source / "v_Mg_-2/gpaw_std/relaxed.gpw", tmp_path / "gpaw_soc")
    assert (tmp_path / "gpaw_soc/soc.json.gz").is_file()
    with contextlib.chdir(tmp_path), pytest.raises(gpaw.KohnShamConvergenceError):
        runpy.run_path("run.py")
    assert not (tmp_path / "gpaw_std/relaxed.gpw").exists()
    assert not (tmp_path / "gpaw_std/relax.traj").exists()
    assert not (tmp_path / "gpaw_soc/soc.json.gz").exists()


@pytest.fixture(scope="module")
def gpaw_soc_gaas(tmp_path_factory):
    """
    Run the generated scalar + non-SCF SOC driver on real GaAs.
    """
    pytest.importorskip("gpaw")
    root = tmp_path_factory.mktemp("gpaw_soc_gaas")
    structure = AseAtomsAdaptor.get_structure(bulk("GaAs", "zincblende", a=5.65))
    settings = {
        "mode": {"name": "pw", "ecut": 250},
        "xc": "PBE",
        "spinpol": False,
        "kpts": {"size": (2, 2, 2), "gamma": True},
        "nbands": 20,
        "occupations": {"name": "fermi-dirac", "width": 0.0},
        "convergence": {"bands": "all"},
    }
    inputs = SOCSinglePointSet(structure, gpaw_settings=settings)
    inputs.write_input(str(root))
    with contextlib.chdir(root):
        runpy.run_path("run.py")
    return root, get_calculation_outputs(root, calculator="gpaw")


def test_gpaw_soc_native_energy_and_projections(gpaw_soc_gaas):
    """
    Check the actual SOC band shifts, energy reference and PAW sum rule.
    """
    from gpaw.spinorbit import soc_eigenstates

    from doped.io.gpaw.outputs import _open_gpaw_restart

    root, outputs = gpaw_soc_gaas
    scalar = get_calculation_outputs(root / "gpaw_std/singlepoint.gpw", calculator="gpaw")
    with _open_gpaw_restart(root / "gpaw_std/singlepoint.gpw", txt=None) as calc:
        zero = soc_eigenstates(calc, scale=0, zora=True)
        soc = soc_eigenstates(calc, zora=True)
    correction = soc.calculate_band_energy() - zero.calculate_band_energy()
    assert abs(correction) > 1e-4
    assert outputs.energy == pytest.approx(scalar.energy + correction, abs=1e-8)
    assert np.max(np.abs(soc.eigenvalues() - zero.eigenvalues())) > 0.01
    np.testing.assert_allclose(outputs.eigenvalues[Spin.up][..., 0], soc.eigenvalues(), atol=1e-10)
    assert outputs.efermi == pytest.approx(soc.fermi_level, abs=1e-10)
    occupied = round(outputs.nelect)
    native_vbm = soc.eigenvalues()[:, occupied - 1].max()
    native_cbm = soc.eigenvalues()[:, occupied].min()
    assert native_cbm > native_vbm
    assert (outputs.vbm, outputs.cbm, outputs.band_gap) == pytest.approx(
        (native_vbm, native_cbm, native_cbm - native_vbm), abs=1e-8
    )
    provenance = outputs.run_metadata["non_scf_soc"]
    assert provenance["scalar_nbands"] == 20
    assert provenance["soc_nbands"] == 40
    assert provenance["nelect"] == pytest.approx(scalar.nelect)
    np.testing.assert_allclose(
        outputs.projected_eigenvalues[Spin.up].sum(axis=1),
        2 * scalar.projected_eigenvalues[Spin.up].sum(axis=1),
        atol=1e-8,
    )
    assert _is_noncollinear(outputs)
    assert nelect_from_eigenvalues(
        outputs.eigenvalues, outputs.kpoint_weights, noncollinear=True
    ) == pytest.approx(outputs.nelect)
    np.testing.assert_allclose(outputs.magnetization, 0, atol=1e-6)
    for key in ("site_potentials", "planar_averaged_potentials"):
        if key == "site_potentials":
            np.testing.assert_allclose(getattr(outputs, key), getattr(scalar, key))
        else:
            for axis in range(3):
                np.testing.assert_allclose(getattr(outputs, key)[axis], getattr(scalar, key)[axis])


def test_gpaw_soc_output_routes(gpaw_soc_gaas, tmp_path):
    """
    SOC discovery, lazy eigenvalues, relocation and potentials use the saved
    result.
    """
    root, outputs = gpaw_soc_gaas
    assert _find_gpaw_output(root).endswith("gpaw_soc/soc.json.gz")
    direct = get_calculation_outputs(root / "gpaw_soc/soc.json.gz", calculator="gpaw")
    assert direct.energy == outputs.energy
    assert get_competing_phase_entry(root).energy == outputs.energy
    assert (
        get_calculation_outputs(root, calculator="gpaw", parse_projected_eigen=False).projected_eigenvalues
        is None
    )
    lazy = load_eigenvalue_outputs(root)
    np.testing.assert_allclose(lazy.projected_eigenvalues[Spin.up], outputs.projected_eigenvalues[Spin.up])
    assert lazy.site_potentials is None
    shutil.copyfile(root / "gpaw_soc/soc.json.gz", tmp_path / "soc.json.gz")
    reloaded = get_calculation_outputs(tmp_path, calculator="gpaw")
    assert reloaded.energy == outputs.energy
    assert pickle.loads(pickle.dumps(reloaded)).energy == outputs.energy
    np.testing.assert_allclose(get_gpaw_site_potentials(tmp_path), outputs.site_potentials)
    for axis, potential in get_gpaw_planar_averaged_potential(tmp_path).items():
        np.testing.assert_allclose(potential, outputs.planar_averaged_potentials[int(axis)])


def test_gpaw_soc_fermi_dos(gpaw_soc_gaas):
    """
    Compare the SOC DOS with GPAW's own (point-sampled) SOC DOS.
    """
    from gpaw.dos import DOSCalculator

    from doped.io.gpaw.outputs import _open_gpaw_restart

    root, outputs = gpaw_soc_gaas
    fdos, vbm, gap = get_fermi_dos(root)  # (SOC results preferred by default)
    _, scalar_vbm, scalar_gap = get_fermi_dos(root / "gpaw_std")
    assert (vbm, gap) == (outputs.vbm, outputs.band_gap)
    assert vbm > scalar_vbm + 0.05  # split-off
    assert gap < scalar_gap - 0.05
    assert set(fdos.densities) == {Spin.up}
    assert fdos.nelecs == pytest.approx(outputs.nelect)
    assert np.trapezoid(fdos.get_densities(), fdos.energies) == pytest.approx(40)  # spinor bands
    with _open_gpaw_restart(root / "gpaw_std/singlepoint.gpw", txt=None) as calc:
        native = DOSCalculator.from_calculator(calc, soc=True, shift_fermi_level=False)
        point_dos = native.raw_dos(fdos.energies, width=0.0)
    np.testing.assert_allclose(
        fdos.get_e_h_concs(fdos.efermi, 300), _point_dos_carriers(fdos, point_dos, 300), rtol=0.01
    )


def test_gpaw_soc_staged_defects(gpaw_staged_workflow, tmp_path):
    """
    Run Gamma/full-k/SOC and the corresponding static bulk SOC reference.
    """
    source, original = gpaw_staged_workflow
    for name in ("v_Mg_-2", "MgO_bulk"):
        shutil.copytree(source / name, tmp_path / name)
    inputs = DefectsSet(
        original.defect_entries,
        gpaw_settings=original.gpaw_settings,
        gamma_pre_relax=True,
        soc=True,
        soc_settings={"theta": 30, "phi": 45},
    )
    _, _, captured = _run_func_and_capture_stdout_warnings(  # (``stdev`` is also passed for the bulk)
        inputs.write_files, tmp_path, rattle=False, stdev=0.1, filename="job.py", processes=1
    )
    _check_warnings(captured, [(stage, "relax.traj already exists") for stage in ("gpaw_gam", "gpaw_std")])
    restored = DefectsSet.from_json(tmp_path / inputs.json_name)
    assert restored.soc
    assert restored.soc_settings == inputs.soc_settings
    for name in ("v_Mg_-2", "MgO_bulk"):
        with contextlib.chdir(tmp_path / name):
            runpy.run_path("job.py")
    parser = DefectsParser(
        output_path=tmp_path,
        calculator="gpaw",
        dielectric=9.9934,
        processes=1,
        json_filename=False,
        error_tolerance=10,
    )
    assert set(parser.defect_dict) == {"v_Mg_-2"}
    entry = parser.defect_dict["v_Mg_-2"]
    assert entry.charge_state == -2
    assert entry.calculation_metadata["mismatching_gpaw_parameters"] is False
    assert "gpaw_soc" in entry.calculation_metadata["defect_path"]
    assert entry.sc_entry.energy == get_calculation_outputs(tmp_path / "v_Mg_-2", calculator="gpaw").energy
    assert (
        entry.bulk_entry.energy == get_calculation_outputs(tmp_path / "MgO_bulk", calculator="gpaw").energy
    )
    for name, filename in [("v_Mg_-2", "relaxed.gpw"), ("MgO_bulk", "singlepoint.gpw")]:
        shutil.copyfile(tmp_path / name / "gpaw_std" / filename, tmp_path / name / filename)
    scalar_defect = get_calculation_outputs(tmp_path / "v_Mg_-2/gpaw_std/relaxed.gpw", calculator="gpaw")
    scalar_bulk = get_calculation_outputs(
        tmp_path / "MgO_bulk/gpaw_std/singlepoint.gpw", calculator="gpaw"
    )
    for subfolder in ("gpaw_std", "."):
        scalar_parser, _, _ = _run_func_and_capture_stdout_warnings(
            DefectsParser,
            output_path=tmp_path,
            subfolder=subfolder,
            calculator="gpaw",
            skip_corrections=True,
            processes=1,
            json_filename=False,
            parse_projected_eigen=False,
        )
        selected = scalar_parser.defect_dict["v_Mg_-2"]
        assert selected.sc_entry.energy == scalar_defect.energy
        assert selected.bulk_entry.energy == scalar_bulk.energy
        assert selected.calculation_metadata["mismatching_gpaw_parameters"] is False
        selected._load_and_parse_eigenvalue_data()  # later loading uses the same files as the energies
        band_orb = get_band_edge_info(
            scalar_defect, scalar_bulk, defect_supercell_site=selected.defect_supercell_site
        )[0]
        assert selected.calculation_metadata["eigenvalue_data"]["band_orb"].as_dict() == band_orb.as_dict()
        if subfolder == "gpaw_std":
            assert Path(scalar_parser.bulk_path).name == "gpaw_std"


def test_gpaw_soc_competing_phases(gpaw_phase_inputs, tmp_path):
    """
    Recompute SOC for every phase and parse each final result only once.
    """
    sets = gpaw_phase_inputs.get_singlepoint_sets(
        output_path=tmp_path,
        subfolder=".",
        soc=True,
        gpaw_settings={"xc": "PBE", "mode": {"name": "pw", "ecut": 300}, "kpts": (2, 2, 2)},
    )
    write_input_sets(sets)
    for folder in sets:
        with contextlib.chdir(folder):
            runpy.run_path("run.py")
    analyser = CompetingPhasesAnalyzer("MgO", entries=tmp_path, calculator="gpaw", processes=1)
    assert len(analyser.entries) == 3
    assert all("doped_soc" in e.data["gpaw_parameters"] for e in analyser.entries)
    assert len(analyser.chempots["limits"]) == 2
    oxygen_folder = next(
        Path(folder) for folder, s in sets.items() if s.structure.composition.reduced_formula == "O2"
    )
    for theta, phi, axis in [(0, 0, [0, 0, 1]), (90, 0, [1, 0, 0]), (90, 90, [0, 1, 0])]:
        rotated = run_soc_calculation(
            oxygen_folder / "gpaw_std/singlepoint.gpw", tmp_path / "rotated_soc", theta=theta, phi=phi
        )
        np.testing.assert_allclose(rotated.magnetization, 2 * np.array(axis), atol=1e-3)
        np.testing.assert_allclose(np.cross(rotated.magnetization, axis), 0, atol=1e-10)
        assert np.dot(rotated.structure.site_properties["final_magmom"][0], axis) > 0.2


def test_gpaw_soc_input_validation(gpaw_soc_gaas, tmp_path):
    """
    Invalid SOC options fail before writing and scalar inputs remain
    selectable.
    """
    from gpaw import GPAW, PW
    from gpaw.external import ConstantPotential

    root, _ = gpaw_soc_gaas
    structure = Structure.from_file(root / "gpaw_std/structure.cif")
    for options, error in [
        ({"unknown": 1}, TypeError),
        ({"theta": np.nan}, ValueError),
        ({"zora": 1}, TypeError),
    ]:
        with pytest.raises(error):
            SOCSet("missing.gpw", options).write_input(tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
    with pytest.raises(NotImplementedError, match="fixmagmom"):
        SOCSinglePointSet(structure, gpaw_settings={"occupations": {"fixmagmom": True}})
    with pytest.raises(ValueError, match="soc_settings requires"):
        DefectRelaxSet(structure, soc_settings={"theta": 90})
    single = DefectRelaxSet(
        structure, gpaw_settings={"kpts": (2, 2, 2), "xc": "PBE"}, soc=True, gamma_pre_relax=False
    )
    assert list(single.stages) == ["gpaw_std", "gpaw_soc"]
    assert _find_gpaw_output(root, subfolder="gpaw_std").endswith("singlepoint.gpw")
    with pytest.raises(FileNotFoundError):
        _find_gpaw_output(root, subfolder=".")
    legacy_atoms = bulk("Si", "diamond", a=5.43)
    legacy_atoms.calc = GPAW(mode=PW(150), xc="PBE", external=ConstantPotential(0), txt=None)
    legacy_atoms.get_potential_energy()
    legacy_atoms.calc.write(tmp_path / "legacy.gpw")
    legacy_atoms.calc = None
    with pytest.raises(NotImplementedError, match="new GPAW"):
        run_soc_calculation(tmp_path / "legacy.gpw", tmp_path / "legacy_soc")
    with pytest.raises(ValueError, match=r"scalar \.gpw"):
        run_soc_calculation(root, tmp_path / "repeated")


def test_gpaw_soc_hybrid_singlepoint(tmp_path):
    """
    The default hybrid family can also supply the native non-SCF SOC subspace.
    """
    pytest.importorskip("gpaw")
    structure = AseAtomsAdaptor.get_structure(bulk("Si", "diamond", a=5.43))
    inputs = SOCSinglePointSet(structure, gpaw_settings={"mode": {"name": "pw", "ecut": 200}, "nbands": 8})
    inputs.write_input(str(tmp_path))
    with contextlib.chdir(tmp_path):
        runpy.run_path("run.py")
    outputs = get_calculation_outputs(tmp_path, calculator="gpaw")
    assert outputs.run_metadata["gpaw_parameters"]["xc"]["name"] == "HSE06"
    assert outputs.run_metadata["non_scf_soc"]["version"] == 1


def test_gpaw_soc_finite_smearing_energy(tmp_path):
    """
    A metallic Cu calculation with finite entropy verifies the force-theorem
    extrapolated energy independently from the Fermi-Dirac entropy formula.
    """
    pytest.importorskip("gpaw")
    from scipy.special import xlogy

    _band_edge_calculation(
        "Cu",
        tmp_path / "scalar",
        kpts={"size": (2, 2, 2), "gamma": True},
        occupations={"name": "fermi-dirac", "width": 0.2},
    )
    scalar = get_calculation_outputs(tmp_path / "scalar", calculator="gpaw")
    soc = run_soc_calculation(tmp_path / "scalar", tmp_path / "soc")

    def band_plus_half_entropy(outputs, degeneracy):
        energy, occupation = np.moveaxis(outputs.eigenvalues[Spin.up], -1, 0)
        entropy = 0.2 * (xlogy(occupation, occupation) + xlogy(1 - occupation, 1 - occupation))
        return degeneracy * (outputs.kpoint_weights @ (occupation * energy + entropy / 2).sum(axis=1))

    components = soc.run_metadata["non_scf_soc"]
    assert abs(components["reference_band_entropy_extrapolation"][1]) > 0.01
    expected = scalar.energy + band_plus_half_entropy(soc, 1) - band_plus_half_entropy(scalar, 2)
    assert soc.energy == pytest.approx(expected, abs=1e-6)


def test_gpaw_phase_output_selection(gpaw_competing_phases, tmp_path):
    """
    Default layouts select final stages; explicit folders select only their own
    files, including when a nested SOC result exists.
    """
    root, names, _, _, _ = gpaw_competing_phases
    scalar_paths, soc_paths, root_paths = set(), set(), set()
    for name in names.values():
        phase = tmp_path / name
        for stage, filename in [
            ("Relax", "relaxed.gpw"),
            ("SinglePoint", "singlepoint.gpw"),
            (".", "singlepoint.gpw"),
        ]:
            folder = phase / stage
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name / "singlepoint.gpw", folder / filename)
        scalar = phase / "SinglePoint/singlepoint.gpw"
        assert _find_gpaw_output(phase) == str(scalar)
        scalar_paths.add(str(scalar))
        root_paths.add(str(phase / "singlepoint.gpw"))

    def _check_selected_outputs(expected_paths):
        for subfolder, expected in expected_paths.items():
            selected = CompetingPhasesAnalyzer(
                "MgO", entries=tmp_path, calculator="gpaw", processes=1, subfolder=subfolder
            )
            assert set(selected.calc_output_paths) == expected
            assert len(selected.entries) == 3

    _check_selected_outputs({None: scalar_paths, "SinglePoint": scalar_paths, ".": root_paths})
    for path in list(scalar_paths):  # stage folders, as from ``write_singlepoint_files(soc=True)``
        scalar = Path(path).parent / "gpaw_std/singlepoint.gpw"
        scalar.parent.mkdir()
        shutil.move(path, scalar)
        scalar_paths.symmetric_difference_update({path, str(scalar)})
        target = Path(path).parent / "gpaw_soc"
        run_soc_calculation(scalar, target)
        soc_paths.add(str(target / "soc.json.gz"))
        assert _find_gpaw_output(target.parent.parent) == str(target / "soc.json.gz")
    _check_selected_outputs(
        {None: soc_paths, "gpaw_soc": soc_paths, "gpaw_std": scalar_paths, ".": root_paths}
    )


@pytest.mark.parametrize("xc", ["r2SCAN", {"name": "MGGA_X_R2SCAN+MGGA_C_R2SCAN"}])
def test_gpaw_soc_meta_gga_inputs(xc, tmp_path):
    """
    Unsupported meta-GGA sources fail before writing calculation files.
    """
    structure = AseAtomsAdaptor.get_structure(bulk("Si", "diamond", a=5.43))
    for input_class, options in [(SOCSinglePointSet, {}), (DefectRelaxSet, {"soc": True})]:
        with pytest.raises(NotImplementedError, match="meta-GGA"):
            input_class(structure, gpaw_settings={"xc": xc}, **options).write_input(tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_gpaw_soc_explicit_mesh_and_pressure(tmp_path):
    """
    An explicit Gamma point supports SOC and retains the frozen scalar pressure
    and k-point mesh in competing-phase entries.
    """
    gpaw = pytest.importorskip("gpaw")
    atoms = bulk("Si", "diamond", a=5.4)
    atoms.calc = gpaw.GPAW(
        mode={"name": "pw", "ecut": 200}, xc="PBE", kpts=[[0, 0, 0]], nbands=8, txt=None
    )
    atoms.get_potential_energy()
    stress = atoms.get_stress()
    atoms.calc.write(tmp_path / "scalar.gpw")
    atoms.calc = None
    outputs = run_soc_calculation(tmp_path / "scalar.gpw", tmp_path / "soc")
    entry = get_competing_phase_entry(tmp_path / "soc")
    assert np.isfinite(outputs.energy)
    assert entry.data["kpoints"] == [[1, 1, 1]]
    assert entry.data["pressure"] == pytest.approx(-stress[:3].mean() * 160.21766, rel=1e-5)
    calc = gpaw.GPAW(tmp_path / "scalar.gpw", txt=None)
    band_calc = calc.fixed_density(kpts={"path": "GX", "npoints": 3}, symmetry="off", txt=None)
    band_calc.write(tmp_path / "bands.gpw")
    with pytest.raises(ValueError, match="stored results"):
        run_soc_calculation(tmp_path / "bands.gpw", tmp_path / "band_soc")
    calc.atoms.calc = band_calc.atoms.calc = None


def test_gpaw_soc_meta_gga_restart(tmp_path):
    """
    A real meta-GGA restart receives an actionable rejection before SOC.
    """
    pytest.importorskip("gpaw")
    structure = AseAtomsAdaptor.get_structure(bulk("Si", "diamond", a=5.43))
    _run_phase_calculation(
        structure,
        tmp_path / "scalar",
        {"mode": {"name": "pw", "ecut": 200}, "xc": "TPSS", "kpts": (1, 1, 1), "spinpol": False},
    )
    with pytest.raises(NotImplementedError, match="meta-GGA"):
        run_soc_calculation(tmp_path / "scalar", tmp_path / "soc")
    assert not (tmp_path / "soc/soc.json.gz").exists()


def test_gpaw_soc_compatibility(gpaw_soc_gaas, tmp_path):
    """
    Scalar/SOC mixtures and differing SOC orientations are reported, while
    matching SOC prescriptions remain compatible.
    """
    root, outputs = gpaw_soc_gaas
    scalar = get_calculation_outputs(root / "gpaw_std/singlepoint.gpw", calculator="gpaw")
    matching = check_run_compatibility(outputs, outputs)
    assert matching["mismatching_gpaw_parameters"] is False
    for reference in (scalar, run_soc_calculation(root / "gpaw_std/singlepoint.gpw", tmp_path, theta=90)):
        mismatches, _, captured = _run_func_and_capture_stdout_warnings(
            check_run_compatibility, outputs, reference
        )
        assert set(mismatches["mismatching_gpaw_parameters"]) == {"doped_soc"}
        _check_warnings(captured, [("mismatching GPAW parameters", "doped_soc")])
