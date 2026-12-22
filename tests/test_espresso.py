"""
Tests for Quantum ESPRESSO (``pw.x``/``pp.x``) defect parsing and charge
corrections, using the MgO example data in ``examples/MgO_qe``.
"""

# TODO: This covers the correction values only, at present. The remaining espresso tests live in
#  ``tests/test_quantum_espresso.py`` and ``tests/test_quantum_espresso_anisotropic.py`` on the
#  ``atharva_doped_QE`` branch and still need porting. Note that file is stale (last updated
#  2026-04-17, while ``examples/MgO_qe`` was reorganised into ``Defects/``/``Unrelaxed/`` subfolders on
#  2026-06-10 in 3bc32eaf, so its paths no longer resolve) and has the anisotropic test file
#  concatenated into it from line 845 onwards, so porting is not a copy-paste job. Also note the API
#  drift: ``test_analysis`` -> ``test_parsing``, ``RunParser`` is gone (use
#  ``doped.io.espresso.outputs.get_potentials_from_input(cube_path, potential_type="site", beta=...)``,
#  which reads the cube and converts Ry to eV), ``code=`` -> ``calculator=``, ``beta`` is now in Å rather
#  than bohr (so ``beta=3`` -> ``beta=3 * BOHR_TO_ANGSTROM``), and ``pp_folder`` is no longer a
#  ``DefectsParser`` kwarg. Still to port, with the data each needs:
#  - ``Mg_O_Unrelaxed_+1``: its parsed correction (via ``DefectParser``). The comparison against VASP
#    at identical ionic positions (the tightest QE/VASP check) is now in
#    ``EspressoSitePotentialsTestCase``, using the reduced VASP single-point data in
#    ``tests/data/vasp/MgO_LOCPOT_vs_OUTCAR`` (so ``examples/MgO/ENCUT_400_Defects`` is not needed).
#    Note it sits in a sibling folder of ``Defects/``, so it needs its own parse -- the stored
#    ``MgO_defect_dict.json`` has it as a 5th entry, from the old flat layout.
#  - ``DefectsParser`` behaviour: the projected-magnetisation warning, ``check_DefectsParser``,
#    ``skip_corrections``, the no-dielectric warning, the band-gap error, serial (no multiprocessing)
#    parsing, and the JSON round-trip. Needs nothing new.
#  - Re-deriving corrections from a loaded entry with ``get_kumagai_correction``, and the
#    correction-error (``kumagai_charge_correction_error``) checks. Needs nothing new.
#  - ``sxdefectalign`` comparisons: doped vs ``sxdefectalign`` site potentials for q = +1 to +3 and for
#    the unrelaxed case, at the default and at ``beta = 3`` bohr, plus QE-vs-VASP of both. Needs
#    ``examples/MgO_qe/sxdefectalign`` (already added here).
#  - Correction plots: 10 ``mpl_image_compare`` tests (side-by-side QE vs VASP eFNV plots, and doped vs
#    ``sxdefectalign`` potential plots). Needs the 10 ``QE_*``/``SST_*`` baselines in
#    ``tests/data/remote_baseline_plots``, which will need regenerating anyway.
#  - The whole anisotropic Sb2Si2Te6 set (``v_Sb_-3``, with a tensor dielectric, and with/without SOC):
#    the same four groups again. Needs ``examples/Sb2Si2Te6_qe`` (194 MB raw, ~50 MB gzipped); note
#    three ``examples/Sb2Si2Te6/*.json`` files differ between that branch and this one.
#  - DOS: ``examples/MgO_qe/DOS`` parsing is tested in ``EspressoBulkDosTestCase`` below, but not yet
#    ``FermiSolver`` with espresso (see the tracking issue). ``examples/MgO_qe/Competing_phases`` is
#    parsed in ``EspressoCompetingPhasesTestCase`` below.

import glob
import os
import re
import shutil
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pytest
from monty.serialization import loadfn
from pymatgen.core import Composition, Element, Lattice, Structure
from pymatgen.core.units import Ry_to_eV, bohr_to_angstrom
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.io.vasp import VolumetricData

# the espresso backend needs the optional ``pymatgen-io-espresso`` dependency; skip (rather than fail
# collection of) this module without it:
pytest.importorskip("pymatgen.io.espresso")

from test_utils import (
    _assert_site_potentials_match,
    _outcar_site_potentials,
    _sampled_site_potentials,
    api_key,
    requires_api_key,
)

from doped.chemical_potentials import (
    CompetingPhases,
    CompetingPhasesAnalyzer,
    _nominal_structure_for_input_writing,
)
from doped.io import get_calculation_outputs
from doped.io.espresso.inputs import (
    DefectRelaxSet,
    DopedDictSet,
    _competing_phase_system_settings,
    _get_atomic_species,
    _kpoints_grid_from_reciprocal_density,
    _warn_if_hybrid_with_us_paw_pseudos,
)
from doped.io.espresso.outputs import (
    MISMATCH_WARNING_SPECS,
    _get_cube_site_potentials,
    check_run_compatibility,
    get_competing_phase_entry,
    get_cube,
    get_espresso_run,
    get_planar_averaged_potentials,
    get_potentials_from_input,
    get_site_potentials,
)
from doped.io.utils import (
    BOHR_TO_ANGSTROM,
    PAW_COMPENSATION_RADII,
    _warn_calculation_mismatches,
    get_atomic_site_potentials,
)
from doped.io.vasp.outputs import get_locpot
from doped.parsing import DefectParser, DefectsParser

MGO_DIELECTRIC = 9.9934

# Kumagai (eFNV) corrections for the same Mg_O defects from VASP, parsed from
# ``examples/MgO/Defects/Pre_Calculated_Results`` with the dielectric constant above:
VASP_CORRECTIONS = {"Mg_O_+1": 0.1862, "Mg_O_+2": 0.6728, "Mg_O_+3": 1.4581, "Mg_O_+4": 2.3834}


def _parse_mgo_qe(**kwargs) -> dict:
    """
    Parse the MgO espresso defect calculations, returning ``{name: kumagai
    correction (eV)}``.
    """
    defects_dir = os.path.join(os.path.dirname(__file__), "../examples/MgO_qe/Defects")
    with warnings.catch_warnings():  # projected-magnetisation warning is not under test here
        warnings.simplefilter("ignore")
        defect_dict = DefectsParser(
            output_path=defects_dir,
            bulk_path=os.path.join(defects_dir, "MgO_bulk"),
            calculator="espresso",
            dielectric=MGO_DIELECTRIC,
            json_filename=False,
            **kwargs,
        ).defect_dict

    return {name: entry.corrections["kumagai_charge_correction"] for name, entry in defect_dict.items()}


class EspressoMgOCorrectionsTestCase(unittest.TestCase):
    """
    Kumagai (eFNV) corrections for Mg_O in MgO, parsed from espresso outputs.
    """

    @classmethod
    def setUpClass(cls):
        cls.corrections = _parse_mgo_qe()  # default (per-element) smearing widths

    def test_parsed_defects(self):
        assert set(self.corrections) == set(VASP_CORRECTIONS)

    def test_kumagai_corrections(self):
        expected = {"Mg_O_+1": 0.1847, "Mg_O_+2": 0.6749, "Mg_O_+3": 1.4625, "Mg_O_+4": 2.3926}
        for name, value in expected.items():
            actual = self.corrections[name]
            assert np.isclose(actual, value, atol=2e-3), f"{name}: {actual}"

    def test_agreement_with_vasp(self):
        """
        The espresso and VASP corrections are for the same defects in the same
        material, so they should agree; this is the only check that the smeared
        site potentials are right which does not go through the code that
        produces them.
        """
        diffs = {name: abs(self.corrections[name] - ref) for name, ref in VASP_CORRECTIONS.items()}
        assert np.mean(list(diffs.values())) < 0.006, diffs
        assert max(diffs.values()) < 0.011, diffs

    def test_beta_dict_matches_the_default(self):
        """
        Setting the widths explicitly to the tabulated radii, as a dict, must
        reproduce the default parsing exactly.
        """
        widths = {el: PAW_COMPENSATION_RADII[el] * BOHR_TO_ANGSTROM for el in ("Mg", "O")}
        assert _parse_mgo_qe(beta=widths) == self.corrections


class EspressoBetaTestCase(unittest.TestCase):
    """
    The Gaussian smearing width, ``beta``, which defaults to each element's PAW
    compensation-charge radius.
    """

    def test_explicit_global_beta(self):
        """
        A single (too large) ``beta`` for every element, in Å, gives worse
        agreement with VASP than the per-element default.
        """
        corrections = _parse_mgo_qe(beta=1.2 * BOHR_TO_ANGSTROM)
        expected = {"Mg_O_+1": 0.1483, "Mg_O_+2": 0.6062, "Mg_O_+3": 1.3579, "Mg_O_+4": 2.2636}
        for name, value in expected.items():
            assert np.isclose(corrections[name], value, atol=2e-3), f"{name}: {corrections[name]}"

        diffs = [abs(corrections[name] - ref) for name, ref in VASP_CORRECTIONS.items()]
        assert np.mean(diffs) > 0.05, diffs  # cf. <0.006 eV for the per-element default


class EspressoCalculationOutputsTestCase(unittest.TestCase):
    """
    ``get_calculation_outputs(..., calculator="espresso")`` fields.
    """

    def test_charge_from_xml(self):
        """
        The supercell charge is read from the ``pw.x`` XML (``tot_charge``),
        including with ``pymatgen-io-espresso`` versions whose ``PWxml`` has no
        ``total_charge`` attribute, rather than being left to the folder-name
        guess -- so it is tested here in folders without a ``_±q`` suffix.
        """
        defects_dir = os.path.join(os.path.dirname(__file__), "../examples/MgO_qe/Defects")
        for name, charge in [("Mg_O_+1", 1), ("Mg_O_+4", 4), ("MgO_bulk", 0)]:
            with tempfile.TemporaryDirectory() as tmpdir:
                shutil.copy(os.path.join(defects_dir, name, "espresso_std", "espresso.xml"), tmpdir)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # pymatgen-io-espresso ``NotImplementedForQE`` etc.
                    outputs = get_calculation_outputs(tmpdir, calculator="espresso")
            assert outputs.charge == charge, f"{name}: {outputs.charge}"

    def test_load_potentials(self):
        """
        ``load_site_potentials``/``load_planar_averaged_potentials`` (read from
        one cube) give the same (eV) potentials as the standalone espresso
        parsing functions.
        """
        path = os.path.join(os.path.dirname(__file__), "../examples/MgO_qe/Defects/MgO_bulk/espresso_std")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pymatgen-io-espresso ``NotImplementedForQE`` etc.
            outputs = get_calculation_outputs(
                path,
                calculator="espresso",
                load_site_potentials=True,
                load_planar_averaged_potentials=True,
                parse_projected_eigen=False,
            )
        assert np.array_equal(outputs.site_potentials, get_site_potentials(path, quiet=True))
        planar = get_planar_averaged_potentials(path, quiet=True)
        assert set(outputs.planar_averaged_potentials) == {0, 1, 2}  # int axis keys
        for axis, average in planar.items():
            assert np.array_equal(outputs.planar_averaged_potentials[int(axis)], average)

    def test_smearing_not_compared_between_defect_and_bulk(self):
        """
        Smearing settings (``occupations``/``smearing``/``degauss``) can
        legitimately differ between defect and bulk supercell calculations, so
        are not flagged as mismatches -- e.g. the smeared ``Mg_O_+1`` vs fixed-
        occupation bulk MgO calculations.

        Also checks the run metadata serialises without warnings
        (``PWxml.as_dict()`` needs attributes that some
        ``pymatgen-io-espresso`` versions never set, which ``get_espresso_run``
        defaults).
        """
        defects_dir = os.path.join(os.path.dirname(__file__), "../examples/MgO_qe/Defects")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pymatgen-io-espresso ``NotImplementedForQE`` etc.
            defect_pwxml, bulk_pwxml = (
                get_espresso_run(
                    os.path.join(defects_dir, name, "espresso_std", "espresso.xml"),
                    parse_projected_eigen=False,
                )
                for name in ("Mg_O_+1", "MgO_bulk")
            )
        defect_occupations, bulk_occupations = (
            pwxml.parameters["bands"]["occupations"] for pwxml in (defect_pwxml, bulk_pwxml)
        )
        assert defect_occupations != bulk_occupations  # smeared vs fixed occupations
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            compatibility = check_run_compatibility(defect_pwxml, bulk_pwxml)
        assert compatibility["mismatching_espresso_parameters"] is False
        assert not [x for x in w if "mismatch" in str(x.message).lower()]
        assert not [x for x in w if "could not be serialised" in str(x.message)]
        assert "defect_vasprun_dict" in compatibility["run_metadata"]

    def test_mismatch_warning_specs(self):
        """
        The espresso ``MISMATCH_WARNING_SPECS`` render with the calculator-
        agnostic mismatch-warning machinery.
        """
        metadata = {
            "mismatching_espresso_parameters": [("ecutwfc", 60.0, 50.0)],
            "mismatching_pseudo_filenames": [("O.pbe-n-kjpaw_psl.0.1.UPF", "O.pbe-rrkjus.UPF")],
            "mismatching_kpoints": [((2, 2, 2), (3, 3, 3))],
        }
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _warn_calculation_mismatches([("Mg_O_+1", metadata)], MISMATCH_WARNING_SPECS)
        messages = [str(x.message) for x in w]
        assert len(messages) == 3
        assert "('ecutwfc', 60.0, 50.0)" in messages[0]
        assert "value in defect calculation, value in bulk calculation" in messages[0]
        assert (
            "(pseudopotential in defect calculation, pseudopotential in bulk calculation)" in messages[1]
        )
        assert "Mg_O_+1: " in messages[1]
        assert "O.pbe-rrkjus.UPF" in messages[1]
        assert "(defect k-points, bulk k-points)" in messages[2]


class EspressoReorientedSupercellTestCase(unittest.TestCase):
    """
    Parsing defect supercells which are re-oriented to match the bulk supercell
    (see ``orient_defect_supercell_like_bulk``), with espresso outputs.
    """

    def setUp(self):
        defects_dir = os.path.join(os.path.dirname(__file__), "../examples/MgO_qe/Defects")
        self.defect_path = os.path.join(defects_dir, "Mg_O_+1", "espresso_std")
        self.bulk_path = os.path.join(defects_dir, "MgO_bulk", "espresso_std")

    def test_transformed_planar_averaged_potentials(self):
        """
        Planar-averaged potentials along the lattice vectors of a re-oriented
        cell, from each espresso input type: an identity transformation gives
        the untransformed potentials (so the Ry -> eV conversion is applied
        once), and a grid-commensurate origin shift rolls them.
        """
        cube_path = os.path.join(self.defect_path, "Mg_O_+1.cube.gz")
        untransformed = get_planar_averaged_potentials(self.defect_path)
        lengths = [len(untransformed[axis]) for axis in "012"]
        grid_shift = (1, 2, 3)
        rolled = {axis: np.roll(untransformed[axis], grid_shift[int(axis)]) for axis in "012"}
        assert all(np.abs(rolled[axis] - untransformed[axis]).max() > 0.1 for axis in "012")  # (eV)

        frac_shift = np.divide(grid_shift, lengths)
        for translation, expected in [(np.zeros(3), untransformed), (frac_shift, rolled)]:
            transformation = {"matrix": np.eye(3), "translation": translation, "lengths": lengths}
            for potentials, scale in [
                (get_planar_averaged_potentials(self.defect_path, transformation=transformation), 1),
                (get_potentials_from_input(self.defect_path, transformation=transformation), 1),
                (get_potentials_from_input(cube_path, transformation=transformation), 1),
                # (already-parsed ``VolumetricData`` is taken to be in eV, so is not converted from Ry):
                (get_potentials_from_input(get_cube(cube_path), transformation=transformation), Ry_to_eV),
            ]:
                for axis in "012":
                    np.testing.assert_allclose(potentials[axis] * scale, expected[axis], rtol=0, atol=1e-8)

    def test_set_structure(self):
        """
        Setting the structure of espresso ``CalculationOutputs`` (as done for
        re-oriented defect supercells) also updates the raw ``PWxml``, without
        a cached computed entry (``PWxml.get_computed_entry`` is unusable).
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pymatgen-io-espresso ``NotImplementedForQE`` etc.
            outputs = get_calculation_outputs(self.defect_path, calculator="espresso")
        new_structure = outputs.structure.copy()
        new_structure.translate_sites(range(len(new_structure)), [0.1, 0.2, 0.3])

        outputs.set_structure(new_structure)
        assert outputs.structure == new_structure
        assert outputs.raw["pwxml"].final_structure == new_structure
        assert "computed_entry" not in outputs.raw
        entry = outputs.get_computed_entry()
        assert entry.structure == new_structure
        assert entry.energy == outputs.energy

    def test_reoriented_defect_supercell_parsing(self):
        """
        Defect parsing with re-orientation of the defect supercell (forced
        here, with an identity transformation, as the example supercells
        already match), which sets the structure of the espresso outputs and
        transforms the defect potentials for the FNV correction (both when
        parsing and from the calculation folders), giving the same results as
        without re-orientation.
        """

        def _identity_reorientation(defect_supercell, bulk_supercell):
            return defect_supercell.copy(), np.eye(3, dtype=int), np.zeros(3)

        kwargs = {"bulk_path": self.bulk_path, "dielectric": MGO_DIELECTRIC, "calculator": "espresso"}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ref_dp = DefectParser.from_paths(self.defect_path, **kwargs)
            with patch("doped.parsing.orient_defect_supercell_like_bulk", _identity_reorientation):
                dp = DefectParser.from_paths(self.defect_path, **kwargs)
            for parser in [ref_dp, dp]:
                parser.load_FNV_data()  # (eFNV is used by default)
                parser.defect_entry.get_freysoldt_correction(
                    defect_planar_averaged_potentials=self.defect_path,
                    bulk_planar_averaged_potentials=self.bulk_path,
                )
        assert sum("re-oriented to match the bulk supercell" in str(x.message) for x in w) == 1

        entry, ref_entry = dp.defect_entry, ref_dp.defect_entry
        assert entry.calculation_metadata["defect_supercell_transformation"] == {
            "matrix": np.eye(3).tolist(),
            "translation": [0, 0, 0],
        }
        assert "defect_supercell_transformation" not in ref_entry.calculation_metadata
        assert entry.sc_entry.structure == ref_entry.sc_entry.structure
        assert entry.sc_entry.energy == ref_entry.sc_entry.energy
        for key in ["bulk_planar_averaged_potentials", "defect_planar_averaged_potentials"]:
            for axis in "012":
                np.testing.assert_allclose(
                    entry.calculation_metadata[key][axis],
                    ref_entry.calculation_metadata[key][axis],
                    rtol=0,
                    atol=1e-8,
                )
        for correction in ["kumagai_charge_correction", "freysoldt_charge_correction"]:
            assert np.isclose(entry.corrections[correction], ref_entry.corrections[correction], atol=1e-6)


class EspressoSitePotentialsTestCase(unittest.TestCase):
    """
    Atomic-site potentials sampled from espresso ``pp.x`` cubes (with the
    shared ``doped.io.utils.get_atomic_site_potentials``, which is tested in
    ``tests/test_corrections.py``; ``AtomicSitePotentialsTestCase``).
    """

    @staticmethod
    def _cube_file(path, structure, data):
        """
        Write ``structure``/``data`` as a Gaussian ``.cube`` file (which uses
        bohr throughout), for testing the ``.cube`` parsing branch.
        """
        matrix = structure.lattice.matrix / bohr_to_angstrom
        lines = ["test cube", "written by doped's test suite", f"{len(structure)} 0.0 0.0 0.0"]
        lines += [
            f"{n} " + " ".join(f"{x:.12f}" for x in vector / n)
            for n, vector in zip(data.shape, matrix, strict=True)
        ]
        lines += [
            f"{site.specie.Z} 0.0 " + " ".join(f"{x:.12f}" for x in site.coords / bohr_to_angstrom)
            for site in structure
        ]
        flat = data.ravel()  # z fastest, as ``.cube`` requires; 6 values per line by convention
        lines += [" ".join(f"{v:.12e}" for v in flat[i : i + 6]) for i in range(0, flat.size, 6)]
        with open(path, "w", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")

    def test_cube_units(self):
        """
        ``beta`` is in Å for ``.cube`` inputs as for any other (``.cube``
        potentials are in Ry and their geometry in bohr, but ``beta`` is not),
        with the cube site potentials converted from Ry to eV.
        """
        a, n = 8.0, 8
        structure = Structure(
            Lattice.cubic(a), ["Cd", "Te", "Cd"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.5, 0.75]]
        )
        axis = np.arange(n) / n
        data = np.cos(2 * np.pi * (axis[:, None, None] + 2 * axis[None, :, None] - axis[None, None, :]))
        volumetric_data = VolumetricData(structure, {"total": data})

        with tempfile.TemporaryDirectory() as tmpdir:  # same beta must mean the same width for both
            cube_path = os.path.join(tmpdir, "potential.cube")
            self._cube_file(cube_path, structure, data)
            cube = _get_cube_site_potentials(get_cube(cube_path), beta=0.3)["site_potentials"]
            from_input = get_potentials_from_input(cube_path, potential_type="site", beta=0.3)
        locpot_like = get_atomic_site_potentials(volumetric_data, beta=0.3)["site_potentials"]
        assert np.allclose(cube, Ry_to_eV * locpot_like, rtol=1e-8)  # only the potential units differ
        assert np.array_equal(from_input, cube)
        # already-parsed ``VolumetricData`` is taken to be in eV (no Ry conversion):
        from_volumetric_data = get_potentials_from_input(volumetric_data, potential_type="site", beta=0.3)
        assert np.array_equal(from_volumetric_data, locpot_like)

    def test_site_potentials_match_vasp(self):
        r"""
        For the same (unrelaxed) MgO ``Mg_O_+1`` and bulk supercells, the
        espresso site potentials (sampled from its ``pp.x`` cubes) match
        VASP's, from both the ``OUTCAR``\s and the (equally-sampled)
        ``LOCPOT``\s (see ``test_utils._assert_site_potentials_match``): the
        closest espresso/VASP comparison, as only the code (and
        pseudopotentials) differ. The VASP data is the single-point data in
        ``tests/data/vasp/MgO_LOCPOT_vs_OUTCAR`` (see its ``README.md``), whose
        ionic positions match the espresso ``examples/MgO_qe/Unrelaxed``
        calculation.

        Currently the largest differences are 0.6 mV (O) and 0.2 meV against
        the ``OUTCAR``\s, and 1.2 mV (O) and 0.4 meV against the ``LOCPOT``\s.
        """
        examples_dir = os.path.join(os.path.dirname(__file__), "../examples")
        mgo_dir = os.path.join(os.path.dirname(__file__), "data/vasp/MgO_LOCPOT_vs_OUTCAR")
        with warnings.catch_warnings():  # parsing warnings are not under test here
            warnings.simplefilter("ignore")
            entry = loadfn(f"{examples_dir}/MgO/MgO_defects_generator.json.gz")["Mg_O_+1"]
        vasp_dirs = {"defect": f"{mgo_dir}/Mg_O_+1", "bulk": f"{mgo_dir}/MgO_bulk"}
        espresso_dirs = {
            "defect": f"{examples_dir}/MgO_qe/Unrelaxed/Mg_O_Unrelaxed_+1/espresso_std",
            "bulk": f"{examples_dir}/MgO_qe/Defects/MgO_bulk/espresso_std",
        }
        sampled = {}
        for key, path in espresso_dirs.items():
            (cube_path,) = glob.glob(f"{path}/*.cube*")
            sampled[key] = _get_cube_site_potentials(get_cube(cube_path))
        espresso = _sampled_site_potentials(sampled, entry)

        locpot_sampled = {
            key: get_atomic_site_potentials(get_locpot(f"{path}/LOCPOT.gz"))
            for key, path in vasp_dirs.items()
        }
        for reference_name, reference in (
            ("OUTCAR", _outcar_site_potentials(vasp_dirs)),
            ("LOCPOT", _sampled_site_potentials(locpot_sampled, entry)),
        ):
            with self.subTest(reference_name):
                _assert_site_potentials_match(
                    f"espresso vs {reference_name}", entry, MGO_DIELECTRIC, espresso, reference
                )


def _parse_pw_in(path: str) -> dict:
    """
    Parse the ``&SYSTEM`` settings, ``ATOMIC_SPECIES`` labels, site labels
    (``None`` if written without the ``ATOMIC_POSITIONS`` card) and
    ``K_POINTS`` card of a written ``pw.in``, asserting that it satisfies the
    ``pw.x`` input rules (from ``PW/src/input.f90``) for spin polarisation,
    k-points and atomic species.
    """
    with open(path) as f:
        text = f.read()

    def group(pattern: str, flags: int = 0) -> str:
        match = re.search(pattern, text, flags)
        assert match is not None, pattern
        return match.group(1)

    control, system = (
        dict(re.findall(r"^\s*(\S+)\s*=\s*(\S+)", group(rf"&{name}(.*?)\n\s*/", re.S | re.I), re.M))
        for name in ("CONTROL", "SYSTEM")
    )
    species = group(r"ATOMIC_SPECIES.*?\n((?:[ \t]*\S+[ \t]+[\d.]+[ \t]+\S+\n)+)")
    species_labels = [line.split()[0] for line in species.splitlines()]
    positions = re.search(r"^ATOMIC_POSITIONS.*?\n((?:[ \t]*\S+(?:[ \t]+-?[\d.]+){3}\n)+)", text, re.M)
    site_labels = [line.split()[0] for line in positions.group(1).splitlines()] if positions else None
    coords = (
        np.array([line.split()[1:4] for line in positions.group(1).splitlines()], dtype=float)
        if positions
        else None
    )
    cell = re.search(r"^CELL_PARAMETERS.*\n((?:.*\n){3})", text, re.M)
    k_points = group(r"(K_POINTS.*\n.*)")
    # the structure is written (or left to be added) as a whole:
    assert bool(re.search(r"^CELL_PARAMETERS", text, re.M)) == (site_labels is not None)

    assert int(system["ntyp"]) == len(species_labels) <= 10  # ``ntypx``
    assert all(len(label) <= 3 for label in species_labels)
    assert site_labels is None or set(site_labels) == set(species_labels)
    seeds = [float(v) for k, v in system.items() if k.startswith("starting_magnetization(")]
    if system.get("noncolin") == ".true.":  # "gamma_only and noncolin not allowed"
        assert "nspin" not in system
        assert "tot_magnetization" not in system
        assert "gamma" not in k_points
        if "exx_fraction" in system:  # hybrid DFT: "noncolinear stress not implemented"
            assert control.get("tstress") != ".true."
            assert "vc-" not in control["calculation"]
    if "tot_magnetization" in system:  # "tot_magnetization requires nspin=2"
        assert system.get("nspin") == "2"
        if site_labels:  # must match the electron-count parity (``pw.x`` only gives a 'BEWARE' message):
            electrons = sum(Element(re.sub(r"\d", "", label)).Z for label in site_labels)
            electrons -= float(system.get("tot_charge", 0))
            assert (electrons - float(system["tot_magnetization"])) % 2 == 0
    if system.get("nspin") == "2":
        if system.get("occupations", "'fixed'") == "'fixed'":  # "fixed occupations and lsda need..."
            assert float(system["tot_magnetization"]).is_integer()
        elif "tot_magnetization" not in system:  # some starting_magnetization must be set
            assert any(seeds)

    return {
        "control": control,
        "system": system,
        "species": species_labels,
        "sites": site_labels,
        "coords": coords,
        "cell": cell.group(1) if cell else None,
        "k_points": k_points,
    }


class EspressoInputsTestCase(unittest.TestCase):
    """
    Writing espresso ``pw.in`` files: spin polarisation (with atomic species
    split by magnetic moment), ``K_POINTS`` cards and defect calculation
    defaults.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir)
        self.afm = Structure(
            Lattice.cubic(4.3),
            ["Fe", "Fe", "O", "O"],
            [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0], [0, 0.5, 0]],
        )
        self.afm.add_site_property("magmom", [4.0, -4.0, 0.0, 0.0])
        self.fm = self.afm.copy(site_properties={"magmom": [4.0, 4.0, 0.0, 0.0]})

    def _write(self, dict_set: DopedDictSet, name: str = "pw") -> dict:
        with warnings.catch_warnings():  # missing pseudopotential files warning not under test here
            warnings.simplefilter("ignore")
            dict_set.write_input(os.path.join(self.tmpdir, name))
        return _parse_pw_in(os.path.join(self.tmpdir, name, "pw.in"))

    def _write_competing_phase(
        self, structure, magnetization, is_metal=False, soc=False, kpoints=(2, 2, 2), **user_settings
    ):
        entry = ComputedStructureEntry(
            structure, -1, data={"summary": {"total_magnetization": magnetization}}
        )
        system_settings = _competing_phase_system_settings(entry, user_settings, soc, structure, is_metal)
        return self._write(
            DopedDictSet(
                structure,
                kpoints=list(kpoints) if kpoints else None,
                is_metal=is_metal,
                soc=soc,
                user_system_settings=system_settings,
            )
        )

    def test_competing_phase_spin_settings(self):
        afm = self._write_competing_phase(self.afm, 0)  # insulator, so fixed occupations
        assert afm["system"]["tot_magnetization"] == "0"
        assert "nosym" not in afm["system"]  # (symmetry only turned off for defect/bulk supercells)
        assert float(afm["control"]["forc_conv_thr"]) == pytest.approx(
            0.01 * bohr_to_angstrom / Ry_to_eV, rel=1e-3
        )
        assert afm["species"] == ["O", "Fe", "Fe1"]  # Fe split into species by moment sign
        assert afm["sites"] == ["Fe", "Fe1", "O", "O"]
        assert [afm["system"][f"starting_magnetization({i})"] for i in (1, 2, 3)] == ["0.0", "4.0", "-4.0"]

        fm = self._write_competing_phase(self.fm, 8)
        assert fm["system"]["tot_magnetization"] == "8"
        assert fm["species"] == ["O", "Fe"]  # (seeded too, for the same species as a SOC calculation)
        assert [fm["system"][f"starting_magnetization({i})"] for i in (1, 2)] == ["0.0", "4.0"]

        # same atomic species for collinear and SOC calculations (e.g. a relaxation, and a SOC single-point
        # to which the relaxed structure is added), also with a fixed magnetization:
        ferri = self.afm.copy(site_properties={"magmom": [4.3, 3.7, 0.0, 0.0]})
        assert (
            self._write_competing_phase(ferri, 8)["species"]
            == self._write_competing_phase(ferri, 8, soc=True)["species"]
            == ["O", "Fe", "Fe1"]
        )

        for magnetization in (0, None):  # inconsistent with the site moments / unknown; so unconstrained
            free = self._write_competing_phase(self.fm, magnetization)["system"]
            assert "tot_magnetization" not in free
            assert free["occupations"] == "'smearing'"
            assert [free[f"starting_magnetization({i})"] for i in (1, 2)] == ["0.0", "4.0"]

        afm_metal = self._write_competing_phase(self.afm, 0, is_metal=True)
        assert "tot_magnetization" not in afm_metal["system"]  # free magnetization with smearing
        assert afm_metal["system"]["occupations"] == "'smearing'"
        assert afm_metal["species"] == ["O", "Fe", "Fe1"]

        fm_metal = self._write_competing_phase(
            self.afm.copy(site_properties={"magmom": [0] * 4}), 2.4, True
        )
        assert fm_metal["species"] == ["O", "Fe"]  # no site moments; default seed on all species
        assert fm_metal["system"]["starting_magnetization(1)"] == "0.1"

        afm_soc = self._write_competing_phase(self.afm, 0, soc=True, kpoints=None)
        assert afm_soc["system"]["noncolin"] == ".true."
        assert afm_soc["species"] == ["O", "Fe", "Fe1"]
        assert afm_soc["k_points"].split() == ["K_POINTS", "{automatic}", "1", "1", "1", "0", "0", "0"]

        no_magmoms = self.afm.copy(site_properties={"magmom": [0] * 4})
        non_magnetic = self._write_competing_phase(no_magmoms, 0)
        assert "nspin" not in non_magnetic["system"]
        assert non_magnetic["species"] == ["O", "Fe"]

        # user settings take precedence:
        user_tot = self._write_competing_phase(self.fm, 0, tot_magnetization=10)["system"]
        assert user_tot["tot_magnetization"] == "10"
        assert user_tot.get("occupations", "'fixed'") == "'fixed'"
        no_spin = self._write_competing_phase(self.afm, 0, is_metal=True, nspin=1)
        assert no_spin["system"]["nspin"] == "1"
        assert no_spin["species"] == ["O", "Fe"]
        assert not any(key.startswith(("starting_", "tot_magnetization")) for key in no_spin["system"])
        for is_metal in (False, True):  # ``nspin = 2`` for a non-magnetic phase; valid ``pw.in`` written
            assert self._write_competing_phase(no_magmoms, 0, is_metal, nspin=2)["system"]["nspin"] == "2"

    def test_species_split_by_moment(self):
        ligand = self.afm.copy(site_properties={"magmom": [4.0, -4.0, 0.3, -0.3]})
        written = self._write_competing_phase(ligand, 0)
        assert written["species"] == ["O", "O1", "Fe", "Fe1"]
        # moments written as-is (read as μB by ``pw.x`` >= 7.3, as some have magnitudes >= 1):
        assert [written["system"][f"starting_magnetization({i})"] for i in (1, 2, 3, 4)] == [
            "0.3",
            "-0.3",
            "4.0",
            "-4.0",
        ]

        # moments of the same sign within 0.5 μB are grouped:
        labels, species = _get_atomic_species(self.afm, magmoms=[4.0, 3.6, 0.0, 0.0])
        assert labels == ["Fe", "Fe", "O", "O"]
        assert species == [("O", "O", 0.0), ("Fe", "Fe", 4.0)]
        noisy = self.afm.copy(site_properties={"magmom": [4.0, -4.0, 0.05, -0.02]})
        assert self._write_competing_phase(noisy, 0)["species"] == ["O", "Fe", "Fe1"]  # < 0.1 μB zeroed
        chain = Structure(Lattice.cubic(30), ["Fe"] * 11, [[i / 11, 0, 0] for i in range(11)])
        with pytest.warns(UserWarning, match="only allows 10"):
            _get_atomic_species(chain, magmoms=list(range(1, 12)))  # 11 distinct moments

    def test_mixed_oxidation_states(self):
        """
        Sites of an element in different oxidation states (which are removed
        when writing) are written as one atomic species -- unless split by
        magnetic moment -- with ``ntyp`` matching the ``ATOMIC_SPECIES`` card.
        """
        mixed_valence = Structure(self.afm.lattice, ["Fe2+", "Fe3+", "O2-", "O2-"], self.afm.frac_coords)
        assert len(set(mixed_valence.species)) == 3  # Fe2+, Fe3+, O2-
        written = self._write(DopedDictSet(mixed_valence, kpoints=[2, 2, 2]))
        assert written["species"] == ["O", "Fe"]  # (``ntyp`` consistency checked in ``_parse_pw_in``)
        assert written["sites"] == ["Fe", "Fe", "O", "O"]

        mixed_valence.add_site_property("magmom", [4.0, 2.0, 0.0, 0.0])  # different moments
        written = self._write_competing_phase(mixed_valence, 6)
        assert written["species"] == ["O", "Fe", "Fe1"]
        assert written["sites"] == ["Fe", "Fe1", "O", "O"]

    def test_structure_withheld(self):
        """
        ``positions=False``: the structure (to be added, e.g. from a previous
        relaxation) is not written.
        """
        dict_set = DopedDictSet(self.fm, kpoints=[2, 2, 2], calculation="scf")
        for positions in (True, False):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dict_set.write_input(os.path.join(self.tmpdir, str(positions)), positions=positions)
            path = os.path.join(self.tmpdir, str(positions), "pw.in")
            with open(path) as f:
                cards = re.findall(r"^(CELL_PARAMETERS|ATOMIC_POSITIONS)", f.read(), re.M)
            assert cards == (["ATOMIC_POSITIONS", "CELL_PARAMETERS"] if positions else [])
            assert (_parse_pw_in(path)["sites"] is None) != positions

    def test_gamma_only_kpoints(self):
        o2 = Structure(Lattice.cubic(15), ["O", "O"], [[0, 0, 0], [0.08, 0, 0]])
        written = self._write_competing_phase(o2, 2, kpoints=None)  # triplet O2 molecule
        assert written["k_points"].split()[:2] == ["K_POINTS", "{gamma}"]
        assert written["system"]["tot_magnetization"] == "2"

    def test_placeholder_structure(self):
        """
        Only the structure-independent settings are written for placeholder
        structures (i.e. competing phases with no known crystal structure).
        """
        placeholder = _nominal_structure_for_input_writing(Composition("Cu2SiSe4"))
        with warnings.catch_warnings():  # missing pseudopotential files warning not under test here
            warnings.simplefilter("ignore")
            DopedDictSet(placeholder, kpoints=[2, 2, 2]).write_input(os.path.join(self.tmpdir, "unknown"))
        with open(os.path.join(self.tmpdir, "unknown", "pw.in"), encoding="utf-8") as f:
            pw_in = f.read()
        assert not re.search(r"^(K_POINTS|CELL_PARAMETERS|ATOMIC_POSITIONS)|^\s*nat\s*=", pw_in, re.M)
        assert re.search(r"^\s*ntyp = 3$", pw_in, re.M)  # (with the 3 ``ATOMIC_SPECIES`` pseudopotentials)
        assert pw_in.splitlines()[-1].startswith("! nat (in &SYSTEM), K_POINTS, CELL_PARAMETERS & ATOMIC_")

    def test_defect_relax_set_defaults(self):
        bulk = (
            Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.21), ["Mg", "O"], [[0] * 3, [0.5] * 3]) * 2
        )
        defect = bulk.copy()
        defect.remove_sites([len(defect) - 1])  # v_O; odd number of electrons in the +1 charge state
        for soc, use_hse in [(False, False), (False, True), (True, False), (True, True)]:
            relax_set = DefectRelaxSet(
                defect, charge_state=1, soc=soc, bulk_supercell=bulk, use_hse=use_hse
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                written = relax_set.write_all(
                    os.path.join(self.tmpdir, f"v_O_{soc}_{use_hse}"), gamma=True, bulk=True
                )
            parsed = {
                (stage, kind): _parse_pw_in(path)
                for stage, paths in written.items()
                for kind, path in paths.items()
            }
            assert ("espresso_ncl", "defect") in parsed if soc else ("espresso_std", "defect") in parsed
            for (stage, kind), pw_in in parsed.items():
                system = pw_in["system"]
                assert system["nosym"] == ".true."  # no symmetry for defect (& bulk) supercells
                # relaxed to forces below 0.01 eV/Å (as for VASP/GPAW):
                force_threshold = float(pw_in["control"]["forc_conv_thr"]) * Ry_to_eV / bohr_to_angstrom
                assert force_threshold == pytest.approx(0.01, rel=1e-3)
                assert (system.get("input_dft") == "'HSE'") == use_hse  # same functional for all stages
                # (costly, and restricted) exact-exchange stresses not calculated (all fixed cell here):
                assert pw_in["control"]["tstress"] == (".false." if use_hse else ".true.")
                assert system["occupations"] == "'smearing'"
                assert float(system["degauss"]) == pytest.approx(0.05 / Ry_to_eV, abs=1e-5)
                assert pw_in["species"] == ["O", "Mg"]  # same labels for all stages (for the positions)
                if stage == "espresso_ncl":  # single-point, on the relaxed structure (to be added):
                    assert system["noncolin"] == ".true."
                    assert pw_in["control"]["calculation"] == "'scf'"
                    assert (pw_in["sites"] is None) == (kind == "defect")
                else:  # only ``espresso_ncl`` is SOC; collinear, with the spin state set by the parity
                    assert "noncolin" not in system
                    assert system["tot_magnetization"] == ("0" if kind == "bulk" else "1")
                    assert pw_in["control"]["calculation"] == ("'scf'" if kind == "bulk" else "'relax'")
                    assert len(pw_in["sites"]) == int(system["nat"])
                # more ionic steps for relaxations (as ``NSW = 200`` for VASP), not set for single-points:
                assert pw_in["control"].get("nstep") == (
                    "200" if kind == "defect" and stage != "espresso_ncl" else None
                )
            assert parsed["espresso_gamma", "defect"]["k_points"].split()[:2] == ["K_POINTS", "{gamma}"]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            written = relax_set.write_all(os.path.join(self.tmpdir, "ncl"), positions=True)
        # unperturbed structure, as single-point calculations are never rattled (unlike relaxations):
        np.testing.assert_allclose(
            _parse_pw_in(written["espresso_ncl"]["defect"])["coords"], defect.cart_coords, atol=1e-8
        )
        assert not np.allclose(
            _parse_pw_in(written["espresso_std"]["defect"])["coords"], defect.cart_coords, atol=1e-3
        )
        # ...including relaxations limited to a single step (``nstep <= 1``):
        for nstep, singlepoint in [(1, True), (2, False)]:
            one_step = DefectRelaxSet(defect, charge_state=1, user_control_settings={"nstep": nstep})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                written = one_step.write_std(os.path.join(self.tmpdir, f"nstep_{nstep}"))
            coords = _parse_pw_in(written["defect"])["coords"]
            assert np.allclose(coords, defect.cart_coords, atol=1e-8) == singlepoint

        # not spin-polarised (``starting_magnetization=None``); no ``magmom`` seeds for the SOC stage
        # either, so the same species labels as for the relaxation (for adding its relaxed positions):
        afm_set = DefectRelaxSet(self.afm, charge_state=0, soc=True, starting_magnetization=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            written = afm_set.write_all(os.path.join(self.tmpdir, "afm"))
        std, ncl = (_parse_pw_in(written[stage]["defect"]) for stage in ("espresso_std", "espresso_ncl"))
        assert std["species"] == ncl["species"] == ["O", "Fe"]
        assert "nspin" not in std["system"]
        assert {v for k, v in ncl["system"].items() if k.startswith("starting_magnetization")} == {"0.0"}

        # defect structures rattled by default (as for VASP), but not the bulk; else identical inputs:
        relax_set = DefectRelaxSet(defect, charge_state=1, soc=True, bulk_supercell=bulk, use_hse=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rattled, unrattled = (
                {
                    (stage, kind): _parse_pw_in(path)
                    for stage, paths in relax_set.write_all(
                        os.path.join(self.tmpdir, f"rattle_{rattle}"), gamma=True, bulk="all", **kwargs
                    ).items()
                    for kind, path in paths.items()
                }
                for rattle, kwargs in ((True, {}), (False, {"rattle": False}))
            )
        assert rattled.keys() == unrattled.keys()
        for key, pw_in in rattled.items():
            reference = unrattled[key]
            assert all(
                pw_in[k] == reference[k]
                for k in ("control", "system", "species", "sites", "cell", "k_points")
            )
            if pw_in["coords"] is None:  # (``espresso_ncl``, written without the structure)
                assert key == ("espresso_ncl", "defect")
            elif key[1] == "bulk":
                assert np.allclose(pw_in["coords"], reference["coords"])
            else:  # same rattled structure for each stage
                displacements = np.linalg.norm(pw_in["coords"] - reference["coords"], axis=1)
                assert 0 < displacements.mean() < 0.5
                assert np.allclose(pw_in["coords"], rattled["espresso_std", "defect"]["coords"])
        np.testing.assert_allclose(
            unrattled["espresso_std", "defect"]["coords"], defect.cart_coords, atol=1e-8
        )

        semi_local = DefectRelaxSet(defect, charge_state=1).espresso_std  # the default
        assert "input_dft" not in self._write(semi_local, "semi_local")["system"]

        # ``pw.x`` doesn't support hybrid DFT relaxations with the default ultrasoft/PAW pseudopotentials:
        _warn_if_hybrid_with_us_paw_pseudos.cache_clear()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            relax_set.espresso_std.write_input(os.path.join(self.tmpdir, "warn"))  # (``use_hse=True``)
            semi_local.write_input(os.path.join(self.tmpdir, "no_warn"))  # (not hybrid, so no warning)
        assert sum("does not support relaxations" in str(warning.message) for warning in w) == 1

    @requires_api_key
    def test_competing_phase_functional_defaults(self):
        """
        The functional of the pseudopotentials by default for the competing
        phase calculations (as for defects), or HSE06 for the relaxations and
        single-points with ``use_hse=True``.
        """
        competing_phases = CompetingPhases("MgO", calculator="espresso", api_key=api_key)
        for func, kwargs in (
            ("get_kpoint_convergence_sets", {}),
            ("get_relaxation_sets", {}),
            ("get_singlepoint_sets", {}),
            ("get_kpoint_convergence_sets", {"use_hse": True}),
            ("get_kpoint_convergence_sets", {"user_system_settings": {"input_dft": "hse"}}),
            ("get_relaxation_sets", {"use_hse": True}),
            ("get_singlepoint_sets", {"use_hse": True}),
        ):
            for i, dict_set in enumerate(getattr(competing_phases, func)(**kwargs).values()):
                written = self._write(dict_set, f"{func}_{i}_{bool(kwargs)}")  # (validated on parsing)
                assert ("input_dft" in written["system"]) == bool(kwargs)
                assert ("nqx1" in written["system"]) == bool(kwargs)  # (HSE06 default settings used)

        # k-point convergence ranges are inclusive of ``max`` (so 2 distinct meshes here; ``min``/``max``):
        kpoint_sets = competing_phases.get_kpoint_convergence_sets(
            kpoints_metals=(40, 400, 360), kpoints_nonmetals=(5, 100, 95)
        )
        for _entry, category, structure, folder_name in competing_phases._iter_entries_with_categories():
            if category != "molecules":
                knames = [os.path.basename(key) for key in kpoint_sets if f"/{folder_name}/" in key]
                max_k = 400 if category == "metals" else 100
                max_kgrid = _kpoints_grid_from_reciprocal_density(structure, max_k)
                assert len(knames) == 2
                assert knames[-1] == "k" + "_".join(map(str, max_kgrid))

        # no structure for (Materials-Project-missing) Cu2SiSe4, so no k-point meshes; just a single set:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            unknown_host = CompetingPhases("Cu2SiSe4", calculator="espresso", api_key=api_key)
            kpoint_sets = unknown_host.get_kpoint_convergence_sets()
        assert [os.path.basename(key) for key in kpoint_sets if "/Cu2SiSe4_NA_EaH_0/" in key] == [
            "kpoint_converge"
        ]

        # single-points written without the structures by default (to be added from the relaxations):
        for positions in (False, True):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                written = competing_phases.write_singlepoint_files(
                    output_path=os.path.join(self.tmpdir, f"sp_{positions}"),
                    **({"positions": True} if positions else {}),
                )
            for folder in written:
                with open(os.path.join(folder, "pw.in")) as f:
                    cards = re.findall(r"^(CELL_PARAMETERS|ATOMIC_POSITIONS)", f.read(), re.M)
                assert len(cards) == 2 * positions


class EspressoOutputsLabelsTestCase(unittest.TestCase):
    """
    Numbered espresso species labels (e.g. ``Mg``/``Mg1``) are parsed as
    elements.
    """

    def test_numbered_species_labels(self):
        src = os.path.join(
            os.path.dirname(__file__),
            "../examples/MgO_qe/Competing_phases/MgO_Fm-3m_EaH_0/espresso_std/espresso.xml",
        )
        with open(src) as f:
            text = (
                f.read()
                .replace('<atom name="Mg"', '<atom name="Mg1"')
                .replace('<species name="Mg"', '<species name="Mg1"')
            )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "espresso.xml")
            with open(path, "w") as f:
                f.write(text)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                run = get_espresso_run(path)
                entry = get_competing_phase_entry(path)
        assert not any("Species labels contain numbers" in str(warning.message) for warning in w)
        assert run.atomic_symbols == ["Mg", "O"]
        for structure in [
            run.initial_structure,
            run.final_structure,
            *(s["structure"] for s in run.ionic_steps),
        ]:
            assert {str(species) for species in structure.species} == {"Mg", "O"}
        assert entry.data["elements"] == ["Mg", "O"]
        assert entry.composition.reduced_formula == "MgO"


class EspressoCompetingPhasesTestCase(unittest.TestCase):
    """
    Parsing the MgO espresso competing phase calculations.
    """

    def test_mgo_competing_phases(self):
        base = os.path.join(os.path.dirname(__file__), "../examples/MgO_qe/Competing_phases")
        cpa = CompetingPhasesAnalyzer("MgO", base, calculator="espresso")
        assert sorted(entry.name for entry in cpa.entries) == ["Mg", "Mg", "MgO", "O2"]  # hcp & dhcp Mg
        assert cpa.chempots == loadfn(os.path.join(base, "MgO_chempots_QE.json"))
        for entry in cpa.entries:  # settings checked vs the MgO (bulk) entry; k-points not compared
            assert entry.data["mismatching_espresso_parameters"] is False
            assert entry.data["mismatching_pseudo_filenames"] is False
            assert "mismatching_kpoints" not in entry.data

    def test_competing_phase_entry_pressure(self):
        """
        The final pressure is stored if the stress was calculated (Si test
        calculation from ``pymatgen-io-espresso``).
        """
        data_dir = os.path.join(os.path.dirname(__file__), "data/espresso")
        entry = get_competing_phase_entry(os.path.join(data_dir, "Si_scf.xml.gz"))
        assert entry.data["pressure"] == pytest.approx(0.203, abs=1e-3)  # GPa, positive = compressive

        cp_dir = os.path.join(os.path.dirname(__file__), "../examples/MgO_qe/Competing_phases")
        entry = get_competing_phase_entry(f"{cp_dir}/MgO_Fm-3m_EaH_0/espresso_std/espresso.xml")
        assert "pressure" not in entry.data  # ``tstress = .false.``

    def test_mgo_competing_phases_mismatch_warnings(self):
        """
        Mismatching espresso settings between competing phases (vs the MgO bulk
        entry) are warned about; smearing (metallic Mg vs MgO) and k-points are
        not compared.
        """
        base = os.path.join(os.path.dirname(__file__), "../examples/MgO_qe/Competing_phases")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            entries = CompetingPhasesAnalyzer("MgO", base, calculator="espresso").entries
        o2 = next(entry for entry in entries if entry.name == "O2")
        o2.data["espresso_parameters"]["basis"]["ecutwfc"] = 25.0  # Ha (50 Ry), vs 40 Ha (80 Ry) for MgO
        o2.data["pseudo_filenames"] = ["O.pbe-rrkjus.UPF"]
        mg = next(entry for entry in entries if entry.name == "Mg")
        mg.data["espresso_parameters"]["dft"]["functional"] = "PBESOL"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            CompetingPhasesAnalyzer("MgO", entries, calculator="espresso")
        messages = [str(x.message) for x in w if "There are mismatching" in str(x.message)]
        assert len(messages) == 2, messages
        assert "Entries ['O2_P4/mmm_EaH_0']: [('ecutwfc', 50.0, 80.0)]" in messages[0]
        assert "Entries ['Mg_P6_3/mmc_EaH_0']: [('functional', 'PBESOL', 'PBE')]" in messages[0]
        assert "O2_P4/mmm_EaH_0: [('O.pbe-rrkjus.UPF', 'O.pbe-n-kjpaw_psl.0.1.UPF')]" in messages[1]
        for message in messages:
            assert "Where MgO_Fm-3m_EaH_0 was used as the reference entry calculation" in message

        # pseudopotentials of elements absent from the reference (host) entry are compared across phases:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            CompetingPhasesAnalyzer("Mg", entries, calculator="espresso")  # O is then an extrinsic species
        messages = [str(x.message) for x in w if "mismatching pseudopotentials" in str(x.message)]
        assert len(messages) == 1, messages
        assert "MgO_Fm-3m_EaH_0: [('O.pbe-n-kjpaw_psl.0.1.UPF', 'O.pbe-rrkjus.UPF')]" in messages[0]
        assert "Where O2_P4/mmm_EaH_0 was used as the reference entry calculation" in messages[0]


class EspressoBulkDosTestCase(unittest.TestCase):
    """
    Parsing espresso bulk DOS (``dos.x`` ``fildos``) outputs for Fermi level
    and carrier concentration analyses.
    """

    def test_bulk_dos_from_path(self):
        """
        A ``fildos`` file (or its directory) given as ``bulk_dos`` is parsed
        with the espresso XML found alongside it, which gives the structure and
        valence electron count (``nelec``) for the ``FermiDos`` normalisation;
        matching the stored ``bulk_dos`` of ``MgO_thermo_QE.json``.

        Without the XML, an informative error is raised rather than (silently)
        normalising to the all-electron count, which here would inflate carrier
        concentrations by 2.5x (2160 vs 864 electrons).
        """
        examples_dir = os.path.join(os.path.dirname(__file__), "../examples/MgO_qe")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            thermo = loadfn(f"{examples_dir}/Competing_phases/MgO_thermo_QE.json")
        stored = thermo.bulk_dos
        assert thermo.calculator == "espresso"
        assert stored.nelecs == 864  # 108 x (2 + 6) valence electrons, not the all-electron 2160

        with tempfile.TemporaryDirectory() as tmpdir:
            shutil.copy(f"{examples_dir}/DOS/MgO_bulk_tetrahedra.dos", tmpdir)
            shutil.copy(f"{examples_dir}/Defects/MgO_bulk/espresso_std/espresso.xml", tmpdir)
            for path in (tmpdir, f"{tmpdir}/MgO_bulk_tetrahedra.dos"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # pymatgen-io-espresso ``NotImplementedForQE`` etc.
                    thermo.bulk_dos = path
                assert thermo.bulk_dos.nelecs == stored.nelecs
                assert np.isclose(thermo.bulk_dos.structure.volume, stored.structure.volume)
                assert np.allclose(thermo.bulk_dos.energies, stored.energies)
                assert np.allclose(thermo.bulk_dos.tdos, stored.tdos)

            os.remove(f"{tmpdir}/espresso.xml")
            with pytest.raises(ValueError, match="alongside the"):
                thermo.bulk_dos = tmpdir
