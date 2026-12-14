import os
import re
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib as mpl
import numpy as np
import pytest
from monty.serialization import loadfn
from pymatgen.core import SETTINGS, Lattice
from pymatgen.core.entries import ComputedStructureEntry
from pymatgen.electronic_structure.core import Spin
from pymatgen.electronic_structure.dos import FermiDos
from pymatgen.io.vasp.outputs import Vasprun
from test_utils import EXAMPLE_DIR, data_dir, module_path, vasp_data_dir

mpl.use("Agg")  # don't show interactive plots if testing from CLI locally

# Allow a local, untracked FHI-aims species-defaults directory to be picked up for the
# input-generation tests below, without committing a machine-specific path to the repo.
# Configure this either via the `AIMS_SPECIES_DIR` environment variable, or (preferred,
# as it's then picked up by pymatgen/doped generally, not just in tests) by setting
# `AIMS_SPECIES_DIR: /path/to/species_defaults` in pymatgen's own (untracked) settings
# file at `~/.config/.pmgrc.yaml`. If neither is set, tests requiring it are skipped.
if os.environ.get("AIMS_SPECIES_DIR"):
    SETTINGS["AIMS_SPECIES_DIR"] = os.environ["AIMS_SPECIES_DIR"]

# ``doped.io.aims`` requires ``pyfhiaims`` (``pip install doped[aims]``); skip this module without it:
pytest.importorskip("pyfhiaims")

from doped.chemical_potentials import get_doped_chempots_from_entries
from doped.generation import DefectsGenerator
from doped.io import get_calculation_outputs as get_generic_calculation_outputs
from doped.io.aims.inputs import DefectsSet
from doped.io.aims.outputs import (
    DOS_FILE, MULLIKEN_FILE, _check_control_in_vs_aims_output,
    _check_geometry_in_vs_aims_output, _parse_control_in_summary,
    _parse_total_dos, get_aims_output,
    get_atomic_magnetic_moments_from_aims_output,
    get_band_edge_eigenvalues_from_aims_output, get_calculation_outputs,
    get_fermi_dos, get_magnetization_from_aims_output,
    get_n_electrons_from_aims_output, get_neutral_n_electrons,
    get_site_potentials, spin_degeneracy_from_aims_output,
    total_charge_from_aims_output)
from doped.io.aims.utils import _resolve_species_defaults
from doped.io.outputs import CalculationOutputs
from doped.parsing import DefectParser
from doped.utils.efficiency import Structure


def _light_species_defaults_available() -> bool:
    """Whether the ``"light"`` species_defaults shorthand currently resolves to a real
    directory (see module-level ``AIMS_SPECIES_DIR`` configuration above)."""
    try:
        _resolve_species_defaults("light")
    except (ValueError, FileNotFoundError):
        return False
    return True


_SKIP_WITHOUT_SPECIES_DEFAULTS = unittest.skipUnless(
    _light_species_defaults_available(),
    "Requires a local FHI-aims species_defaults directory; set the AIMS_SPECIES_DIR "
    "environment variable, or AIMS_SPECIES_DIR in ~/.config/.pmgrc.yaml, to a directory "
    "containing defaults_2020/light etc.",
)

# Real FHI-aims calculation outputs used by the parsing/cross-code comparison tests below are kept
# locally in ``tests/data/aims`` (git-ignored, as too large to track), so skip those tests without it:
AIMS_TEST_DATA_DIR = Path(data_dir) / "aims"
_SKIP_WITHOUT_AIMS_TEST_DATA = unittest.skipUnless(
    AIMS_TEST_DATA_DIR.is_dir(),
    f"Requires the local (git-ignored) FHI-aims test data directory {AIMS_TEST_DATA_DIR}",
)


class AimsTest(unittest.TestCase):

    def setUp(self):
        self.prim_cdte = Structure.from_file(f"{EXAMPLE_DIR}/CdTe/relaxed_primitive_POSCAR")
        self.aims_output_path = Path(data_dir) / "aims"
        self.mgo_prim = Structure.from_file(f"{EXAMPLE_DIR}/MgO/Input_files/MgO_POSCAR_prim")
        # real (216-atom) VASP bulk supercell from the pre-calculated MgO defect study
        # (examples/MgO/Defects/Pre_Calculated_Results), for generating matching-supercell aims
        # input sets (see `test_MgO_defect_input_generation`):
        self.mgo_bulk_supercell = Structure.from_file(
            f"{EXAMPLE_DIR}/MgO/Defects/Pre_Calculated_Results/MgO_bulk/vasp_std/POSCAR"
        )
        self.cu2sise3_bulk = Structure.from_file(f"{EXAMPLE_DIR}/Cu2SiSe3/bulk/vasp_std/vasprun.xml.gz")
        self.sb2si2te6_bulk = Structure.from_file(f"{EXAMPLE_DIR}/Sb2Si2Te6/Bulk/vasprun.xml.gz")
        self.ytos_bulk = Structure.from_file(f"{EXAMPLE_DIR}/YTOS/Bulk/vasprun.xml.gz")

    def test_species_defaults_path_resolution(self):
        """Resolve the default light species_defaults shorthand."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            species_defaults = Path(tmp_dir) / "species_defaults"
            basis_path = species_defaults / "defaults_2020" / "light"
            basis_path.mkdir(parents=True)
            assert _resolve_species_defaults(basis_path) == str(basis_path.resolve())
            with patch("doped.io.aims.utils.SETTINGS", {"AIMS_SPECIES_DIR": str(species_defaults)}):
                assert _resolve_species_defaults("light") == str(basis_path.resolve())
                assert _resolve_species_defaults(Path("defaults_2020") / "light") == str(basis_path.resolve())

    def test_soc_auto_detection(self):
        """``DefectRelaxSet.soc`` is auto-set from the max atomic number in the
        defect supercell (>= 31, i.e. heavier than Zn), mirroring
        ``doped.io.vasp.inputs.DefectRelaxSet.soc``, and gates whether
        ``aims_ncl``/``bulk_aims_ncl`` are generated."""
        from doped.io.aims.inputs import DefectRelaxSet

        light_element_relax_set = DefectRelaxSet(self.mgo_prim, user_parameters={"xc": "pbesol"})
        assert light_element_relax_set.soc is False
        assert light_element_relax_set.aims_ncl is None

        heavy_element_relax_set = DefectRelaxSet(self.prim_cdte, user_parameters={"xc": "pbe"})
        assert heavy_element_relax_set.soc is True
        assert re.findall(
            r"^\s*include_spin_orbit\s+(\S+)\s*$",
            heavy_element_relax_set.aims_ncl.inputs["control.in"],
            re.MULTILINE,
        ) == ["pauli"]

        # explicit `soc` kwarg overrides the atomic-number auto-detection:
        overridden_relax_set = DefectRelaxSet(self.prim_cdte, user_parameters={"xc": "pbe"}, soc=False)
        assert overridden_relax_set.soc is False
        assert overridden_relax_set.aims_ncl is None

    @_SKIP_WITHOUT_SPECIES_DEFAULTS
    def test_CdTe_defect_input_generation(self):
        """Generate CdTe defects and write an FHI-aims input set for each.

        The real CdTe VASP calculations (``examples/CdTe/Int_Te_3_1``,
        ``Int_Te_3_2``, ``Te_Cd_+1``) used a non-standard tuned hybrid:
        ``LHFCALC = True``, ``AEXX = 0.345``, ``HFSCREEN = 0.2`` Å\\ :sup:`-1`
        (NOT literature HSE06's 25% exact exchange; would correspond to
        ``user_parameters={"xc": "hse06 0.2", "hse_unit": "A",
        "hybrid_xc_coeff": 0.345}`` here, see the ``hybrid_xc_coeff``/
        ``hse_unit`` entries in ``docs/FHI-aims_manual.txt``).

        However, the real aims CdTe defect dataset in this repo
        (``tests/data/aims/CdTe``) was switched from that tuned hybrid to
        plain PBEsol below, primarily to make the (many, large-supercell)
        defect calculations affordable enough to actually finish -- several
        kept hitting walltime/memory limits under the hybrid functional (see
        git history for the hybrid version, and ``CdTeCompetingPhasesTest``
        for why the ``CdTe/CompetingPhases`` functional must be kept matched
        to whichever of these is used for the defects).
        """
        self._generate_and_check_defect_inputs(
            self.prim_cdte,
            "CdTe",
            user_parameters={"xc": "pbesol"},
            expect_soc=True,  # Cd (Z=48), Te (Z=52) >= 31
        )

    @_SKIP_WITHOUT_SPECIES_DEFAULTS
    def test_MgO_defect_input_generation(self):
        """Generate MgO defects and write an FHI-aims input set for each,
        using the real (216-atom) VASP bulk supercell from the pre-
        calculated MgO defect study directly (``generate_supercell=False``),
        so the generated defect supercells match those of the real VASP
        calculations (``examples/MgO/Defects/Pre_Calculated_Results``),
        rather than the differently-sized (96-atom) supercell that would be
        auto-generated from the primitive cell.

        The real MgO VASP calculations used ``GGA = Ps`` (PBEsol) with
        ``LHFCALC = False`` (no hybridisation).
        """
        self._generate_and_check_defect_inputs(
            self.mgo_bulk_supercell,
            "MgO",
            user_parameters={"xc": "pbesol"},
            expect_soc=False,  # Mg/O < 31
            generate_supercell=False,
            rattle=True,
        )

    @_SKIP_WITHOUT_SPECIES_DEFAULTS
    def test_Cu2SiSe3_defect_input_generation(self):
        """Generate Cu2SiSe3 defects and write an FHI-aims input set for each.

        The real Cu2SiSe3 VASP calculations used literature HSE06
        (``LHFCALC = True``, ``AEXX = 0.25``, ``HFSCREEN = 0.2`` Å\\ :sup:`-1`).
        """
        self._generate_and_check_defect_inputs(
            self.cu2sise3_bulk,
            "Cu2SiSe3",
            user_parameters={"xc": "hse06 0.2", "hse_unit": "A", "hybrid_xc_coeff": 0.25},
            expect_soc=True,  # Se (Z=34) >= 31
        )

    @_SKIP_WITHOUT_SPECIES_DEFAULTS
    def test_Sb2Si2Te6_defect_input_generation(self):
        """Generate Sb2Si2Te6 defects and write an FHI-aims input set for each.

        The real Sb2Si2Te6 VASP calculations used literature HSE06
        (``LHFCALC = True``, ``AEXX = 0.25``, ``HFSCREEN = 0.208`` Å\\ :sup:`-1`).
        """
        self._generate_and_check_defect_inputs(
            self.sb2si2te6_bulk,
            "Sb2Si2Te6",
            user_parameters={"xc": "hse06 0.208", "hse_unit": "A", "hybrid_xc_coeff": 0.25},
            expect_soc=True,  # Sb (Z=51), Te (Z=52) >= 31
        )

    @_SKIP_WITHOUT_SPECIES_DEFAULTS
    def test_YTOS_defect_input_generation(self):
        """Generate YTOS defects and write an FHI-aims input set for each.

        The real YTOS VASP calculations used plain PBE (``LHFCALC = False``).
        """
        self._generate_and_check_defect_inputs(
            self.ytos_bulk, "YTOS", user_parameters={"xc": "pbe"}, expect_soc=True  # Y (Z=39) >= 31
        )

    def _generate_and_check_defect_inputs(
        self,
        structure,
        material_dir_name,
        user_parameters,
        expect_soc,
        generate_supercell=True,
        rattle=False,
    ):
        """Generate defects for ``structure`` and write/check an FHI-aims input set
        for each, in ``self.aims_output_path / material_dir_name``.

        ``expect_soc`` is the expected value of ``DefectsSet.soc`` (whether
        ``aims_ncl`` -- single-point, spin-orbit-coupled -- input sets should
        also be generated); set to ``True`` if the max atomic number across the
        material's elements is >= 31 (i.e. further down the periodic table than
        Zn), mirroring ``doped.io.vasp.inputs.DefectsSet``'s auto-detection.

        ``generate_supercell`` is passed to ``DefectsGenerator``; set to ``False``
        when ``structure`` is already the desired defect supercell (e.g. a real
        VASP calculation supercell, to match its defect supercells exactly),
        rather than a primitive/unit cell to auto-generate a supercell from.

        ``rattle`` is passed to ``DefectsSet.write_files``; set to ``True`` so
        defect geometries are ``ShakeNBreak``-rattled before writing, letting the
        relaxation escape the exact (unbroken) site symmetry of the unperturbed
        defect structure (otherwise gradient-based relaxation from an exactly
        symmetric starting geometry cannot spontaneously lower that symmetry,
        even when a lower-symmetry, lower-energy minimum exists).
        """
        defect_generator = DefectsGenerator(structure, generate_supercell=generate_supercell)
        output_path = self.aims_output_path / material_dir_name
        os.makedirs(output_path, exist_ok=True)

        defects_set = DefectsSet(
            defect_generator,
            user_parameters=user_parameters,
            species_defaults="light",
        )
        assert defects_set.soc is expect_soc
        defects_set.write_files(output_path=output_path, rattle=rattle, processes=1)

        assert len(defects_set) == len(defect_generator.defect_entries)
        formula = defect_generator.bulk_supercell.composition.get_reduced_formula_and_factor(
            iupac_ordering=True
        )[0]
        generator_json = os.path.join(output_path, f"{formula}_defects_generator.json.gz")
        assert os.path.isfile(generator_json)
        reloaded_generator = loadfn(generator_json)
        assert set(reloaded_generator.defect_entries) == set(defect_generator.defect_entries)
        assert reloaded_generator.bulk_supercell == defect_generator.bulk_supercell

        subfolders = ("aims_gam", "aims_std", "aims_ncl") if expect_soc else ("aims_gam", "aims_std")
        for defect_name, defect_entry in defect_generator.defect_entries.items():
            defect_dir = os.path.join(output_path, defect_name)
            for subfolder in subfolders:
                subfolder_dir = os.path.join(defect_dir, subfolder)
                assert os.path.isfile(os.path.join(subfolder_dir, "parameters.json"))
                assert os.path.isfile(os.path.join(subfolder_dir, f"{defect_name}.json.gz"))
                self._check_valid_control_and_geometry(
                    subfolder_dir, subfolder, expected_charge=defect_entry.charge_state
                )
            if not expect_soc:
                assert not os.path.isdir(os.path.join(defect_dir, "aims_ncl"))

        bulk_dir = os.path.join(output_path, f"{formula}_bulk")
        for subfolder in subfolders:
            self._check_valid_control_and_geometry(
                os.path.join(bulk_dir, subfolder), subfolder, expected_charge=0
            )

    def _check_valid_control_and_geometry(self, subfolder_dir, subfolder, expected_charge):
        """Check that ``control.in``/``geometry.in`` in ``subfolder_dir`` are valid,
        self-consistent FHI-aims inputs for a periodic calculation (i.e. a `k`-point
        grid is specified, matching ``aims_gam``/``aims_std``/``aims_ncl`` as
        appropriate, the total charge in ``control.in`` matches ``expected_charge``
        (the defect's ``charge_state``), ``geometry.in`` has no per-atom
        ``initial_charge`` lines (see ``_structure_for_aims`` -- concentrating any
        residual charge-state delta onto one atom can produce physically extreme
        formal ions that crash FHI-aims's free-atom initial-density guess), smearing/
        SCF convergence are set matching ``AIMS_DefectSet.yaml``, and
        ``aims_gam``/``aims_std`` request geometry relaxation while ``aims_ncl``
        is single-point with spin-orbit coupling included, per
        ``AIMS_NCLDefectSet.yaml``)."""
        control_path = os.path.join(subfolder_dir, "control.in")
        geometry_path = os.path.join(subfolder_dir, "geometry.in")
        assert os.path.isfile(control_path)
        assert os.path.isfile(geometry_path)

        with open(control_path, encoding="utf-8") as control_file:
            control = control_file.read()
        with open(geometry_path, encoding="utf-8") as geometry_file:
            geometry = geometry_file.read()

        # a periodic FHI-aims calculation requires a k-point grid to be specified:
        k_grid_matches = re.findall(r"^\s*k_grid\s+(\d+)\s+(\d+)\s+(\d+)\s*$", control, re.MULTILINE)
        k_grid_density_matches = re.findall(r"^\s*k_grid_density\s+([\d.]+)\s*$", control, re.MULTILINE)
        if subfolder == "aims_gam":
            assert k_grid_matches == [("1", "1", "1")]
            assert not k_grid_density_matches
        else:  # aims_std/aims_ncl
            assert not k_grid_matches
            assert k_grid_density_matches == ["5.0"]

        charge_matches = re.findall(r"^\s*charge\s+([+-]?[0-9]+(?:\.[0-9]*)?)", control, re.MULTILINE)
        assert len(charge_matches) == 1
        assert float(charge_matches[0]) == float(expected_charge)
        # no per-atom initial_charge lines (see check_occupation_dimensions crash rationale above):
        assert not re.findall(r"^\s*initial_charge\s+\S+\s*$", geometry, re.MULTILINE)

        # smearing and SCF iteration limit are always set, matching AIMS_DefectSet.yaml
        # (independent of relaxation/SOC stage). `spin`/`default_initial_moment` are
        # deliberately NOT set by doped's defaults (see AIMS_DefectSet.yaml for why: doped's
        # per-atom `initial_charge` can assign atoms formal charges beyond what their species'
        # default valence definition supports for a second spin channel, crashing FHI-aims's
        # `check_occupation_dimensions` for many higher-|charge| defects):
        assert not re.findall(r"^\s*spin\s+\S+\s*$", control, re.MULTILINE)
        assert not re.findall(r"^\s*default_initial_moment\s+\S+\s*$", control, re.MULTILINE)
        assert re.findall(r"^\s*occupation_type\s+(\S+\s+\S+)\s*$", control, re.MULTILINE) == [
            "gaussian 0.05"
        ]
        assert re.findall(r"^\s*sc_iter_limit\s+(\S+)\s*$", control, re.MULTILINE) == ["1000"]

        relax_matches = re.findall(r"^\s*relax_geometry\s+(.+)\s*$", control, re.MULTILINE)
        soc_matches = re.findall(r"^\s*include_spin_orbit\s+(\S+)\s*$", control, re.MULTILINE)
        sc_accuracy_matches = re.findall(r"^\s*sc_accuracy_etot\s+(\S+)\s*$", control, re.MULTILINE)
        if subfolder == "aims_ncl":
            # single-point (no relaxation tolerance needed), spin-orbit-coupled, tighter SCF
            # convergence:
            assert relax_matches == ["none"]
            assert soc_matches == ["pauli"]
            assert sc_accuracy_matches == ["1e-06"]
        else:  # aims_gam/aims_std: geometry relaxation, no SOC:
            assert relax_matches == ["bfgs 0.01"]
            assert not soc_matches
            assert sc_accuracy_matches == ["1e-05"]


@_SKIP_WITHOUT_AIMS_TEST_DATA
class MgOOutputsTest(unittest.TestCase):
    """
    Output-parsing tests using the real FHI-aims ``MgO`` test data.

    Unlike the ``CdTe`` test data (only used for input-generation testing
    above), the ``MgO`` ``Mg_O`` antisite defect (all charge states) has a
    matching set of *real* VASP calculation outputs checked into the repo
    (``examples/MgO/Defects/Pre_Calculated_Results``), generated from the
    *same* (216-atom) supercell as the aims data here, so aims-parsed values
    can be directly cross-checked against an independent code/parser,
    rather than only against hardcoded numbers copied from a single run of
    the parser under test (which isn't a meaningful correctness check -- so
    tests of that form, e.g. for ``energy``/``efermi``/``vbm``/``cbm``/raw
    eigenvalue values, are intentionally not included here).

    Not all VASP-tested properties of this data can currently be cross-
    checked: ``get_eigenvalue_analysis()`` (band-edge state/(un)occupied
    localised state character, tested for this exact VASP data in
    ``test_analysis.py``) requires ``projected_eigenvalues`` with a
    ``PROCAR``-style per-band/per-site/per-orbital-type breakdown, which the
    aims backend does not (yet) provide in that exact form (only orbital-
    angular-momentum-resolved Mulliken populations, from ``Mulliken.out`` --
    see ``test_get_calculation_outputs_projected_eigenvalues`` below); and
    ``degeneracy_factors["orientational degeneracy"]`` was found to not
    match between backends (see ``test_spin_degeneracy_matches_vasp``) --
    apparently a genuine gap/bug in the generic symmetry analysis for the
    aims backend, rather than a data issue, meriting separate investigation.
    """

    def setUp(self):
        vasp_pre_calculated_path = Path(EXAMPLE_DIR) / "MgO" / "Defects" / "Pre_Calculated_Results"
        # real (216-atom) VASP bulk supercell -- the aims test data below was (re)generated
        # directly from this structure (`generate_supercell=False`; see
        # `AimsTest.test_MgO_defect_input_generation`), so its lattice is used as the ground
        # truth for the aims-parsed structures' lattice below:
        self.mgo_bulk_supercell = Structure.from_file(str(vasp_pre_calculated_path / "MgO_bulk" / "vasp_std" / "POSCAR"))
        self.aims_output_path = Path(data_dir) / "aims" / "MgO"
        self.bulk_dir = self.aims_output_path / "MgO_bulk" / "aims_gam"
        self.charged_dirs = {
            charge: self.aims_output_path / f"Mg_O_{'+' if charge else ''}{charge}" / "aims_gam"
            for charge in (0, 1, 2, 3, 4)
        }
        self.vasp_bulk_dir = vasp_pre_calculated_path / "MgO_bulk" / "vasp_std"
        self.vasp_charged_dirs = {
            charge: vasp_pre_calculated_path / f"Mg_O_{'+' if charge else ''}{charge}" / "vasp_std"
            for charge in (0, 1, 2, 3, 4)
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # non-spin-polarised calcs -> no warnings expected anyway
            self.bulk_output = get_aims_output(self.bulk_dir / "aims.out")
            self.charged_outputs = {
                charge: get_aims_output(charged_dir / "aims.out")
                for charge, charged_dir in self.charged_dirs.items()
            }

    def test_get_aims_output(self):
        """``get_aims_output`` returns an ``AimsStdout`` wrapping the parsed file."""
        from pyfhiaims.outputs.stdout import AimsStdout

        assert isinstance(self.bulk_output, AimsStdout)

    def test_get_aims_output_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            get_aims_output(self.aims_output_path / "MgO_bulk" / "aims_gam" / "not_a_real_file.out")

    def test_get_n_electrons_from_aims_output(self):
        """216-atom Mg108O108 bulk cell: 108*12 + 108*8 = 2160 electrons."""
        assert get_n_electrons_from_aims_output(self.bulk_output) == 2160
        # Mg_O antisite (Mg on O site) with charge +1: one fewer O, one more Mg, plus +1 charge:
        assert get_n_electrons_from_aims_output(self.charged_outputs[1]) == 2160 + 4 - 1

    def test_get_neutral_n_electrons(self):
        structure = self.bulk_output.get_image(-1).geometry.structure
        assert get_neutral_n_electrons(structure) == 2160
        charged_structure = self.charged_outputs[1].get_image(-1).geometry.structure
        assert get_neutral_n_electrons(charged_structure) == 2160 + 4  # Mg109O107, neutral electron count

    def test_total_charge_from_aims_output(self):
        for charge, aims_output in self.charged_outputs.items():
            assert total_charge_from_aims_output(aims_output) == charge

    def test_get_magnetization_from_aims_output(self):
        """All MgO test outputs are non-spin-polarised, so magnetization is zero."""
        assert get_magnetization_from_aims_output(self.bulk_output) == 0.0
        for aims_output in self.charged_outputs.values():
            assert get_magnetization_from_aims_output(aims_output) == 0.0

    def test_spin_degeneracy_from_aims_output(self):
        # bulk: even (2160) electrons, zero magnetization -> singlet:
        assert spin_degeneracy_from_aims_output(self.bulk_output) == 1
        # Mg_O_+1: odd (2163) electrons -> doublet:
        assert spin_degeneracy_from_aims_output(self.charged_outputs[1]) == 2
        # explicit charge_state overrides the auto-determined electron count:
        assert spin_degeneracy_from_aims_output(self.bulk_output, charge_state=1) == 2
        assert spin_degeneracy_from_aims_output(self.bulk_output, charge_state=0) == 1

    def test_get_atomic_magnetic_moments_from_aims_output_requires_mulliken(self):
        """None of the MgO test outputs have ``output mulliken`` results parsed."""
        with self.assertRaises(KeyError):
            get_atomic_magnetic_moments_from_aims_output(self.bulk_output)

    def test_parse_total_dos(self):
        """
        ``_parse_total_dos`` splits a ``KS_DOS_total_raw.dat``-format file
        into energies and (spin-channel-resolved) densities.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            dos_file = Path(tmp_dir) / DOS_FILE
            dos_file.write_text("# comment line\n-10.0  0.0\n-5.0   2.5\n0.0    10.0\n")
            energies, densities = _parse_total_dos(dos_file, n_spins=1)
            np.testing.assert_allclose(energies, [-10.0, -5.0, 0.0])
            assert set(densities.keys()) == {Spin.up}
            np.testing.assert_allclose(densities[Spin.up], [0.0, 2.5, 10.0])

        with tempfile.TemporaryDirectory() as tmp_dir:  # collinear spin-polarised: up then down column
            dos_file = Path(tmp_dir) / DOS_FILE
            dos_file.write_text("-10.0  0.0  0.1\n-5.0   2.5  1.5\n0.0    10.0 9.0\n")
            energies, densities = _parse_total_dos(dos_file, n_spins=2)
            np.testing.assert_allclose(energies, [-10.0, -5.0, 0.0])
            assert set(densities.keys()) == {Spin.up, Spin.down}
            np.testing.assert_allclose(densities[Spin.up], [0.0, 2.5, 10.0])
            np.testing.assert_allclose(densities[Spin.down], [0.1, 1.5, 9.0])

    def test_get_fermi_dos(self):
        """
        ``get_fermi_dos`` parses a bulk DOS calculation directory
        (``aims.out`` plus ``KS_DOS_total_raw.dat``) to a ``FermiDos``,
        cross-checked against independently-tested quantities
        (``get_n_electrons_from_aims_output`` -- 2160, matching
        ``test_get_n_electrons_from_aims_output`` above -- and the real
        ``vbm``/``cbm``/``gap``/``fermi_energy`` parsed from the same
        ``aims.out``), rather than hardcoded numbers from a single parser
        run.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            (tmp_dir / "aims.out").symlink_to((self.bulk_dir / "aims.out").resolve())
            (tmp_dir / DOS_FILE).write_text("-10.0  0.0\n-5.0   2.5\n0.0    10.0\n")
            fdos, vbm, band_gap = get_fermi_dos(tmp_dir)

        assert isinstance(fdos, FermiDos)
        real_vbm, _real_cbm, real_gap = get_band_edge_eigenvalues_from_aims_output(self.bulk_output)
        assert vbm == real_vbm
        assert band_gap == real_gap
        assert fdos.nelecs == get_n_electrons_from_aims_output(self.bulk_output) == 2160
        assert fdos.efermi == self.bulk_output.get_image(-1).results["fermi_energy"]
        np.testing.assert_allclose(fdos.energies, [-10.0, -5.0, 0.0])
        np.testing.assert_allclose(fdos.densities[Spin.up], [0.0, 2.5, 10.0])

    def test_get_calculation_outputs(self):
        """
        Test parsing an FHI-aims bulk supercell calculation to
        ``CalculationOutputs``, checking the parsed fields against
        independently-derivable values (composition/formula-based electron
        counts, internal cross-field consistency between separately-parsed
        quantities, and the real VASP-relaxed MgO primitive cell) -- not
        hardcoded numbers merely copied from a single run of the parser
        under test.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outputs = get_calculation_outputs(self.bulk_dir, label="bulk")

        assert outputs.calculator == "aims"
        assert str(outputs.directory) == str(self.bulk_dir)
        assert len(outputs.structure) == 216  # Mg108O108 bulk supercell, matching the real VASP supercell
        assert outputs.structure.composition.reduced_formula == "MgO"
        assert outputs.converged_electronic is True
        assert outputs.converged_ionic is True
        assert outputs.nelect == 2160  # 108*12 + 108*8
        assert outputs.charge == 0
        assert outputs.magnetization == 0.0
        assert outputs.spin_degeneracy() == 1
        assert outputs.spin_degeneracy(charge_state=0) == 1
        assert int(outputs.run_metadata["charge"]) == 0
        assert outputs.run_metadata["num_electrons"] == 2160.0
        assert outputs.run_metadata["xc"] == "pbesol"  # matches the real VASP MgO calculations

        # `aims_gam` is Gamma-point-only with no `output k_point_list` set, so `pyfhiaims`
        # doesn't parse explicit k-point coordinates/weights here:
        assert outputs.kpoint_coords is None
        assert outputs.kpoint_weights is None

        # cross-field consistency: the occupied/unoccupied boundary of the parsed eigenvalue
        # array should match the separately-parsed `vbm`/`cbm` (both ultimately come from the
        # same `aims.out` file, but via different `pyfhiaims` parsing paths), and its band count
        # should match the independently-parsed `run_metadata["num_bands"]`:
        assert list(outputs.eigenvalues.keys()) == [Spin.up]  # non-spin-polarised
        eigenvalues = outputs.eigenvalues[Spin.up][0]  # Gamma-only -> single k-point
        assert eigenvalues.shape == (outputs.run_metadata["num_bands"], 2)
        occupied, unoccupied = eigenvalues[eigenvalues[:, 1] > 1.0], eigenvalues[eigenvalues[:, 1] < 1.0]
        assert np.isclose(occupied[:, 0].max(), outputs.vbm)
        assert np.isclose(unoccupied[:, 0].min(), outputs.cbm)

        # `aims`-generated defect supercells use a fixed unit cell (no `relax_unit_cell` in
        # `control.in`), and were generated directly from the real (216-atom) VASP bulk
        # supercell (`generate_supercell=False`), so the parsed structure's lattice should
        # exactly match it:
        assert np.allclose(outputs.structure.lattice.matrix, self.mgo_bulk_supercell.lattice.matrix)
        assert len(outputs.structure) == len(self.mgo_bulk_supercell)

    def test_get_calculation_outputs_projected_eigenvalues(self):
        """
        Test that ``parse_projected_eigen=True`` populates
        ``projected_eigenvalues`` from ``Mulliken.out``, with the correct
        shape and a physically-derivable cross-check: the Mulliken
        decomposition partitions each (normalised) Kohn-Sham state's density
        across atoms/orbital-angular-momentum channels, so summing the
        parsed projections over all atoms and orbitals for a single band
        should recover ~1 (not the band's occupation number, which is a
        separate, already-parsed quantity) -- not a number merely copied
        from a single run of the parser under test.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outputs = get_calculation_outputs(self.bulk_dir, label="bulk", parse_projected_eigen=True)

        assert list(outputs.projected_eigenvalues.keys()) == [Spin.up]  # non-spin-polarised
        projected_eigenvalues = outputs.projected_eigenvalues[Spin.up][0]  # Gamma-only -> single k-point
        assert projected_eigenvalues.shape == (outputs.run_metadata["num_bands"], 216, 3)  # l=0,1,2

        band_sums = projected_eigenvalues.sum(axis=(1, 2))
        assert np.allclose(band_sums, 1.0, atol=1e-2)

    def test_get_calculation_outputs_matches_vasp(self):
        """
        Test that the FHI-aims-parsed ``CalculationOutputs`` for the
        ``Mg_O`` antisite defect (all charge states) agree with the real
        VASP calculation outputs for the same defect/charge states
        (``examples/MgO/Defects/Pre_Calculated_Results``).

        Unlike the earlier ``CdTe``/``v_Cd_-2`` case, the aims and VASP
        ``MgO`` calculations use the *same* (216-atom) supercell (the aims
        inputs were generated directly from the real VASP bulk supercell,
        ``generate_supercell=False`` -- see
        ``AimsTest.test_MgO_defect_input_generation``), so their structures'
        atom counts and lattices should match exactly, in addition to the
        code-independent physical quantities (charge state, spin
        degeneracy, electronic convergence). Absolute energies/electron
        counts still aren't expected to match (pseudopotential vs.
        all-electron treatments, and differing XC functionals).
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            aims_bulk = get_calculation_outputs(self.bulk_dir, label="bulk")
            vasp_bulk = get_generic_calculation_outputs(self.vasp_bulk_dir, parse_projected_eigen=False)
        assert aims_bulk.charge == vasp_bulk.charge == 0
        assert aims_bulk.spin_degeneracy() == vasp_bulk.spin_degeneracy() == 1
        assert aims_bulk.converged_electronic is vasp_bulk.converged_electronic is True
        assert len(aims_bulk.structure) == len(vasp_bulk.structure) == 216
        assert np.allclose(aims_bulk.structure.lattice.matrix, vasp_bulk.structure.lattice.matrix)

        for charge, charged_dir in self.charged_dirs.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                aims_outputs = get_calculation_outputs(charged_dir, label="defect")
                vasp_outputs = get_generic_calculation_outputs(
                    self.vasp_charged_dirs[charge], parse_projected_eigen=False
                )

            assert aims_outputs.charge == vasp_outputs.charge == charge
            assert aims_outputs.converged_electronic is True
            assert vasp_outputs.converged_electronic is True
            assert aims_outputs.spin_degeneracy() == vasp_outputs.spin_degeneracy()
            assert int(aims_outputs.run_metadata["charge"]) == charge
            assert len(aims_outputs.structure) == len(vasp_outputs.structure) == 216
            assert np.allclose(aims_outputs.structure.lattice.matrix, vasp_outputs.structure.lattice.matrix)

    def test_spin_degeneracy_matches_vasp(self):
        """
        Test that the ``DefectEntry.degeneracy_factors["spin degeneracy"]``
        computed via the aims backend for the ``Mg_O`` antisite (all charge
        states) matches the same quantity computed via the VASP backend for
        the real ``examples/MgO/Defects/Pre_Calculated_Results`` data --
        mirroring the check already made of this VASP data in
        ``test_analysis.py::DopedParsingTestCase::test_eigenvalues_parsing_
        and_warnings`` (``degeneracy_factors["spin degeneracy"] == 2`` for
        ``Mg_O_+1``).

        ``degeneracy_factors["orientational degeneracy"]`` is *not* compared
        here, as it did not match between backends when checked manually
        (VASP: 24/24/8/8/12 for charges 0-4; aims: 1 for all) -- this
        appears to be a genuine gap/bug in the generic orientational-
        degeneracy symmetry analysis for the aims backend (`doped.utils.
        symmetry`), rather than a data issue, and needs separate
        investigation before it can be meaningfully tested.
        """
        for charge, charged_dir in self.charged_dirs.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                aims_defect_entry = DefectParser.from_paths(
                    defect_path=str(charged_dir),
                    bulk_path=str(self.bulk_dir),
                    calculator="aims",
                    skip_corrections=True,
                ).defect_entry
                vasp_defect_entry = DefectParser.from_paths(
                    defect_path=str(self.vasp_charged_dirs[charge]),
                    bulk_path=str(self.vasp_bulk_dir),
                    skip_corrections=True,
                ).defect_entry

            assert (
                aims_defect_entry.degeneracy_factors["spin degeneracy"]
                == vasp_defect_entry.degeneracy_factors["spin degeneracy"]
            )

    def test_get_calculation_outputs_site_potentials(self):
        """
        Test that ``load_site_potentials=True`` populates ``site_potentials``
        with one value per site (needed for the eFNV charge correction),
        matching ``get_site_potentials`` called directly on the same
        directory.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outputs = get_calculation_outputs(self.bulk_dir, label="bulk", load_site_potentials=True)

        assert len(outputs.site_potentials) == len(outputs.structure)

        direct_site_potentials = get_site_potentials(self.bulk_dir, dir_type="bulk", outputs=outputs)
        assert np.allclose(outputs.site_potentials, direct_site_potentials)

    def test_calculation_outputs_serialisation(self):
        """
        Test that ``energy``/``structure``/``site_potentials`` survive an
        ``as_dict()``/``from_dict()`` round trip with their parsed numerical
        values intact.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outputs = get_calculation_outputs(self.bulk_dir, label="bulk", load_site_potentials=True)

        reloaded = CalculationOutputs.from_dict(outputs.as_dict())
        assert np.isclose(reloaded.energy, outputs.energy)
        assert len(reloaded.structure) == len(outputs.structure)
        assert np.allclose(reloaded.site_potentials, outputs.site_potentials)
        assert np.isclose(reloaded.get_computed_entry().energy, outputs.energy)


def _fake_aims_output(metadata, hirshfeld_charges=None, initial_structure=None):
    """
    Build a minimal duck-typed stand-in for an ``AimsStdout`` object,
    exposing only the attributes used by ``_check_control_in_vs_aims_output``/
    ``_check_geometry_in_vs_aims_output`` (``metadata``, ``get_image(-1)
    .results`` and ``header_summary["initial_geometry"].structure``), so
    those checks can be tested with fully controlled inputs, independent of
    (and thus robust to future changes in) the real pasted-in ``aims.out``
    test data used elsewhere in this file.
    """
    image = SimpleNamespace(
        results={"hirshfeld_charges": hirshfeld_charges} if hirshfeld_charges is not None else {}
    )
    header_summary = (
        {"initial_geometry": SimpleNamespace(structure=initial_structure)}
        if initial_structure is not None
        else {}
    )
    return SimpleNamespace(metadata=metadata, get_image=lambda idx: image, header_summary=header_summary)


class AimsInputOutputConsistencyTest(unittest.TestCase):
    """
    Tests for ``_check_control_in_vs_aims_output``/
    ``_check_geometry_in_vs_aims_output`` (``doped.io.aims.outputs``), which
    check that the ``control.in``/``geometry.in`` files still present in a
    calculation directory match the settings/structure FHI-aims actually
    ran with (per the parsed ``aims.out``) -- catching cases where these
    input files were edited (or swapped out) after ``doped`` generated
    them, but before the calculation was actually run.
    """

    def setUp(self):
        self.control_in_text = (
            "xc                pbesol\n"
            "charge            0\n"
            "k_grid            1 1 1\n"
            "output            mulliken\n"
            "output            atom_proj_dos -20 5 2000 0.01\n"
            "output cube hartree_potential\n"
            "    cube filename hartree_potential\n"
            "species Cd\n"
            "  nucleus 48.0\n"
        )
        self.metadata = {
            "xc": "pbesol",
            "charge": "0",
            "k_grid": "1 1 1",
            "output": ["mulliken", "atom_proj_dos -20 5 2000 0.01", "cube hartree_potential"],
        }
        self.lattice = Lattice.cubic(5.0)
        self.structure = Structure(self.lattice, ["Cd", "Te"], [[0, 0, 0], [0.5, 0.5, 0.5]])

    def _write_calc_dir(
        self,
        tmp_dir,
        control_in_text=None,
        geometry_in_text=None,
        mulliken=True,
        atom_proj_dos=True,
        cube=True,
    ):
        tmp_dir = Path(tmp_dir)
        if control_in_text is not None:
            (tmp_dir / "control.in").write_text(control_in_text)
        if geometry_in_text is not None:
            (tmp_dir / "geometry.in").write_text(geometry_in_text)
        if mulliken:
            (tmp_dir / MULLIKEN_FILE).write_text("")
        if atom_proj_dos:
            (tmp_dir / "atom_proj_dos_Cd0001.dat").write_text("")
        if cube:
            (tmp_dir / "hartree_potential").write_text("")
        return tmp_dir

    def test_parse_control_in_summary(self):
        parameters, outputs, cube_filenames = _parse_control_in_summary(self.control_in_text)
        assert parameters == {"xc": "pbesol", "charge": "0", "k_grid": "1 1 1"}
        assert outputs == ["mulliken", "atom_proj_dos -20 5 2000 0.01", "cube hartree_potential"]
        assert cube_filenames == {"hartree_potential": "hartree_potential"}

    def test_check_control_in_vs_aims_output_match(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = self._write_calc_dir(tmp_dir, control_in_text=self.control_in_text)
            aims_output = _fake_aims_output(self.metadata)
            assert _check_control_in_vs_aims_output(tmp_dir, aims_output) is True

    def test_check_control_in_vs_aims_output_scalar_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = self._write_calc_dir(tmp_dir, control_in_text=self.control_in_text)
            mismatched_metadata = {**self.metadata, "xc": "hse06 0.2"}
            aims_output = _fake_aims_output(mismatched_metadata)
            with self.assertWarns(UserWarning):
                result = _check_control_in_vs_aims_output(tmp_dir, aims_output)
            assert result == [("xc", "pbesol", "hse06 0.2")]

    def test_check_control_in_vs_aims_output_missing_run_output(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = self._write_calc_dir(tmp_dir, control_in_text=self.control_in_text)
            mismatched_metadata = {**self.metadata, "output": ["atom_proj_dos -20 5 2000 0.01", "cube hartree_potential"]}
            aims_output = _fake_aims_output(mismatched_metadata)
            with self.assertWarns(UserWarning):
                result = _check_control_in_vs_aims_output(tmp_dir, aims_output)
            assert result == [
                (
                    "output",
                    ["mulliken", "atom_proj_dos -20 5 2000 0.01", "cube hartree_potential"],
                    mismatched_metadata["output"],
                )
            ]

    def test_check_control_in_vs_aims_output_missing_mulliken_file(self):
        """Mirrors the motivating example: if ``output mulliken`` was actually run (per
        ``aims.out``), ``Mulliken.out`` should exist in the calculation directory."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = self._write_calc_dir(tmp_dir, control_in_text=self.control_in_text, mulliken=False)
            aims_output = _fake_aims_output(self.metadata)
            with self.assertWarns(UserWarning):
                result = _check_control_in_vs_aims_output(tmp_dir, aims_output)
            assert result == [(f"output mulliken -> {MULLIKEN_FILE}", "present", "missing")]

    def test_check_control_in_vs_aims_output_missing_atom_proj_dos_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = self._write_calc_dir(tmp_dir, control_in_text=self.control_in_text, atom_proj_dos=False)
            aims_output = _fake_aims_output(self.metadata)
            with self.assertWarns(UserWarning):
                result = _check_control_in_vs_aims_output(tmp_dir, aims_output)
            assert result == [
                ("output atom_proj_dos -> atom_proj_dos_*.dat files", "present", "missing")
            ]

    def test_check_control_in_vs_aims_output_missing_cube_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = self._write_calc_dir(tmp_dir, control_in_text=self.control_in_text, cube=False)
            aims_output = _fake_aims_output(self.metadata)
            with self.assertWarns(UserWarning):
                result = _check_control_in_vs_aims_output(tmp_dir, aims_output)
            assert result == [
                (
                    "output cube hartree_potential -> file matching '*hartree_potential*'",
                    "present",
                    "missing",
                )
            ]

    def test_check_control_in_vs_aims_output_no_control_in_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            aims_output = _fake_aims_output({})  # would mismatch everything, if checked
            assert _check_control_in_vs_aims_output(tmp_dir, aims_output) is True

    def test_check_geometry_in_vs_aims_output_match(self):
        geometry_in_text = (
            f"lattice_vector {self.lattice.matrix[0][0]} {self.lattice.matrix[0][1]} {self.lattice.matrix[0][2]}\n"
            f"lattice_vector {self.lattice.matrix[1][0]} {self.lattice.matrix[1][1]} {self.lattice.matrix[1][2]}\n"
            f"lattice_vector {self.lattice.matrix[2][0]} {self.lattice.matrix[2][1]} {self.lattice.matrix[2][2]}\n"
            "atom 0.0 0.0 0.0 Cd\n"
            "atom 2.5 2.5 2.5 Te\n"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = self._write_calc_dir(tmp_dir, geometry_in_text=geometry_in_text)
            aims_output = _fake_aims_output({}, initial_structure=self.structure)
            assert _check_geometry_in_vs_aims_output(tmp_dir, aims_output) is True

    def test_check_geometry_in_vs_aims_output_composition_mismatch(self):
        geometry_in_text = (
            f"lattice_vector {self.lattice.matrix[0][0]} {self.lattice.matrix[0][1]} {self.lattice.matrix[0][2]}\n"
            f"lattice_vector {self.lattice.matrix[1][0]} {self.lattice.matrix[1][1]} {self.lattice.matrix[1][2]}\n"
            f"lattice_vector {self.lattice.matrix[2][0]} {self.lattice.matrix[2][1]} {self.lattice.matrix[2][2]}\n"
            "atom 0.0 0.0 0.0 Cd\n"
            "atom 2.5 2.5 2.5 Cd\n"  # Cd, not Te -> composition mismatch
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = self._write_calc_dir(tmp_dir, geometry_in_text=geometry_in_text)
            aims_output = _fake_aims_output({}, initial_structure=self.structure)
            with self.assertWarns(UserWarning):
                result = _check_geometry_in_vs_aims_output(tmp_dir, aims_output)
            assert len(result) == 1
            assert "Composition differs" in result[0]

    def test_check_geometry_in_vs_aims_output_position_mismatch(self):
        geometry_in_text = (
            f"lattice_vector {self.lattice.matrix[0][0]} {self.lattice.matrix[0][1]} {self.lattice.matrix[0][2]}\n"
            f"lattice_vector {self.lattice.matrix[1][0]} {self.lattice.matrix[1][1]} {self.lattice.matrix[1][2]}\n"
            f"lattice_vector {self.lattice.matrix[2][0]} {self.lattice.matrix[2][1]} {self.lattice.matrix[2][2]}\n"
            "atom 0.5 0.0 0.0 Cd\n"  # shifted from (0, 0, 0)
            "atom 2.5 2.5 2.5 Te\n"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = self._write_calc_dir(tmp_dir, geometry_in_text=geometry_in_text)
            aims_output = _fake_aims_output({}, initial_structure=self.structure)
            with self.assertWarns(UserWarning):
                result = _check_geometry_in_vs_aims_output(tmp_dir, aims_output)
            assert len(result) == 1
            assert "Atomic positions" in result[0]

    def test_check_geometry_in_vs_aims_output_no_geometry_in_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            aims_output = _fake_aims_output({}, initial_structure=self.structure)
            assert _check_geometry_in_vs_aims_output(tmp_dir, aims_output) is True


class CdTeSpinPolarisedOutputsTest(unittest.TestCase):
    """
    Test parsing of spin-polarised (``spin collinear``) FHI-aims outputs,
    intended to use the real ``CdTe``/``v_Cd_+1`` (Cd vacancy, charge +1)
    data at ``tests/data/aims/CdTe/v_Cd_+1/aims_gam``.

    Currently skipped: the real ``v_Cd_+1`` calculation pasted into that
    directory was run `without` ``spin`` set (``aims.out``: "Spin handling
    was not defined in control.in. Defaulting to unpolarized case.";
    ``Mulliken.out`` has no ``Spin channel: up``/``down`` blocks, all states
    doubly-occupied), matching ``doped``'s deliberate choice to not set
    ``spin``/``default_initial_moment`` by default for aims defect
    calculations (see ``AIMS_DefectSet.yaml``) -- so this odd-electron defect
    came out non-spin-polarised rather than the intended spin-polarised
    ``N_up - N_down = 3`` reference case. No spin-polarised aims calculation
    currently exists anywhere in ``tests/data/aims``. Re-enable once a
    defect has been (re-)run with ``user_parameters={"spin": "collinear",
    ...}`` explicitly set, and that real output pasted in here.
    """

    def setUp(self):
        self.defect_dir = Path(data_dir) / "aims" / "CdTe" / "v_Cd_+1" / "aims_gam"

    @unittest.skip(
        "No spin-polarised aims calculation currently exists in tests/data/aims -- the real "
        "v_Cd_+1 data was run without `spin` set, so is not actually spin-polarised (see class "
        "docstring). Re-enable once real spin-polarised aims output is available."
    )
    def test_get_calculation_outputs_projected_eigenvalues_spin_polarised(self):
        """
        As with ``MgOOutputsTest.test_get_calculation_outputs_projected_
        eigenvalues`` (non-spin-polarised), but checking both spin channels
        of a genuinely spin-polarised calculation are parsed from
        ``Mulliken.out`` (``Spin channel: up``/``down`` blocks) into separate
        ``{Spin.up: array, Spin.down: array}`` entries, each independently
        satisfying the same per-band sum-to-~1 physical cross-check.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outputs = get_calculation_outputs(
                self.defect_dir, label="defect", parse_projected_eigen=True
            )

        assert outputs.magnetization == 3.0  # N_up - N_down, from `aims.out`
        assert set(outputs.projected_eigenvalues.keys()) == {Spin.up, Spin.down}

        for spin in (Spin.up, Spin.down):
            projected_eigenvalues = outputs.projected_eigenvalues[spin][0]  # Gamma-only
            assert projected_eigenvalues.shape == (
                outputs.run_metadata["num_bands"],
                len(outputs.structure),
                4,  # l=0,1,2,3
            )
            band_sums = projected_eigenvalues.sum(axis=(1, 2))
            assert np.allclose(band_sums, 1.0, atol=1e-2)


@_SKIP_WITHOUT_AIMS_TEST_DATA
class CdTeChargeCorrectionTest(unittest.TestCase):
    """
    Test the Kumagai (eFNV) charge correction computed via the aims backend
    against the VASP-computed correction for the same physical defect,
    ``v_Cd_-2`` (Cd vacancy, charge -2) in CdTe -- using the real aims
    output at ``tests/data/aims/CdTe/v_Cd_-2`` and the real VASP output at
    ``tests/data/vasp/CdTe_charge_correction_tests/v_Cd_-2_vasp_gam``.

    The two calculations use different supercells (54 aims atoms vs. 63
    VASP atoms) and XC functionals (aims: tuned HSE06, per
    ``AimsTest.test_CdTe_defect_input_generation``; VASP: standard GGA), so
    their correction values are not expected to match exactly -- but the
    eFNV correction is primarily an electrostatic quantity (set by the
    dielectric constant, charge state and long-range potential screening),
    so should be relatively insensitive to these differences, unlike e.g.
    total energies.
    """

    def test_kumagai_correction_matches_vasp(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            aims_defect_entry = DefectParser.from_paths(
                defect_path=str(Path(data_dir) / "aims" / "CdTe" / "v_Cd_-2" / "aims_gam"),
                bulk_path=str(Path(data_dir) / "aims" / "CdTe" / "CdTe_bulk" / "aims_gam"),
                dielectric=9.13,
                calculator="aims",
                load_site_potentials=True,
            ).defect_entry
            vasp_defect_entry = DefectParser.from_paths(
                defect_path=str(Path(vasp_data_dir) / "CdTe_charge_correction_tests" / "v_Cd_-2_vasp_gam"),
                bulk_path=str(Path(vasp_data_dir) / "CdTe_charge_correction_tests" / "bulk_vasp_gam"),
                dielectric=9.13,
                parse_projected_eigen=False,
            ).defect_entry

        assert aims_defect_entry.charge_state == vasp_defect_entry.charge_state == -2
        aims_correction = aims_defect_entry.corrections["kumagai_charge_correction"]
        vasp_correction = vasp_defect_entry.corrections["kumagai_charge_correction"]
        assert np.sign(aims_correction) == np.sign(vasp_correction)
        # ~10.7% difference in practice (0.6708 eV aims vs. 0.7509 eV VASP) -- expected, given the
        # differing supercells/functionals, and that the aims eFNV reference (exact core-state
        # eigenvalues from `Mulliken.out`) is a fundamentally different quantity to the VASP eFNV
        # reference (averaged core electrostatic potential from `OUTCAR`), so close agreement isn't
        # itself expected; allow some margin beyond that:
        assert np.isclose(aims_correction, vasp_correction, rtol=0.15)

    def test_kumagai_correction_plots(self):
        """
        Generate and save Kumagai (eFNV) site-potential correction plots,
        computed with both the aims and VASP backends, for every defect
        currently having real (directly-comparable) calculation output data
        for both calculators -- currently just ``v_Cd_-2`` (see the class
        docstring) -- for visual side-by-side comparison of the site-
        potential sampling/alignment behaviour between the two backends.

        Plots are saved to ``local_doped_testing/kumagai_correction_plots/``
        (a git-ignored local directory; see ``.gitignore``) for manual
        inspection -- this is not a pixel-comparison regression test (c.f.
        ``test_corrections.py``'s ``custom_mpl_image_compare``-decorated
        tests).
        """
        # (name, aims_defect_path, aims_bulk_path, vasp_defect_path, vasp_bulk_path, dielectric):
        common_defects = [
            (
                "v_Cd_-2",
                str(Path(data_dir) / "aims" / "CdTe" / "v_Cd_-2" / "aims_gam"),
                str(Path(data_dir) / "aims" / "CdTe" / "CdTe_bulk" / "aims_gam"),
                str(Path(vasp_data_dir) / "CdTe_charge_correction_tests" / "v_Cd_-2_vasp_gam"),
                str(Path(vasp_data_dir) / "CdTe_charge_correction_tests" / "bulk_vasp_gam"),
                9.13,
            ),
        ]
        plot_dir = Path(module_path).parent / "local_doped_testing" / "kumagai_correction_plots"
        plot_dir.mkdir(parents=True, exist_ok=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, aims_defect_path, aims_bulk_path, vasp_defect_path, vasp_bulk_path, dielectric in (
                common_defects
            ):
                defect_entries_by_calculator = {
                    "aims": DefectParser.from_paths(
                        defect_path=aims_defect_path,
                        bulk_path=aims_bulk_path,
                        dielectric=dielectric,
                        calculator="aims",
                        load_site_potentials=True,
                    ).defect_entry,
                    "vasp": DefectParser.from_paths(
                        defect_path=vasp_defect_path,
                        bulk_path=vasp_bulk_path,
                        dielectric=dielectric,
                        parse_projected_eigen=False,
                    ).defect_entry,
                }
                for calculator, defect_entry in defect_entries_by_calculator.items():
                    plot_file = plot_dir / f"{name}_{calculator}_eFNV_plot.png"
                    defect_entry.get_kumagai_correction(plot=True, filename=str(plot_file))
                    mpl.pyplot.close("all")
                    assert plot_file.is_file()
                    assert plot_file.stat().st_size > 0


def _aims_out_finished(aims_out_path: Path) -> bool:
    """
    Whether an ``aims.out`` file ran to actual completion (``Have a nice
    day.``), as opposed to hitting a hard SCF failure (``*** scf_solver: SCF
    cycle not converged.``, which does not print the completion banner
    either) or being killed/truncated mid-run (e.g. a walltime or memory
    limit) -- the latter case is `not` reliably caught by checking for a
    usable parsed total energy alone (``entry.sc_entry._energy is not
    None``), since ``get_calculation_outputs`` will happily return the energy
    of the last-completed ionic/SCF step in a truncated file, without any
    indication that this is not the final, `relaxed` energy (``run_metadata
    ["converged"]`` is not currently populated by the aims backend, for
    either truncated or genuinely-converged calculations, so can't be used to
    distinguish these either).
    """
    with open(aims_out_path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 4096))
        tail = f.read().decode("utf-8", errors="ignore")
    return "Have a nice day" in tail


def _parse_aims_defects(
    aims_root: Path, bulk_dir_name: str, dielectric: float | np.ndarray
) -> tuple[dict, list[str]]:
    """
    Re-parse all real aims ``aims_gam`` defect calculations directly under
    ``aims_root`` (skipping ``bulk_dir_name``, ``CompetingPhases`` and
    ``logs``), returning ``(parsed_defect_dict, skipped_unconverged_names)``.

    Calculations whose ``aims.out`` didn't run to completion (see
    ``_aims_out_finished``) are skipped entirely (not even parsed) rather
    than included, as attempting to build a ``DefectThermodynamics`` with an
    entry that has no usable total energy raises ``TypeError: unsupported
    format string passed to NoneType.__format__`` (from ``DefectEntry.
    sc_entry_energy`` hashing ``None``) -- and, worse, a `truncated` (rather
    than cleanly SCF-non-converged) calculation can silently yield a usable
    but `non-final` energy (from whichever ionic/SCF step it happened to
    reach before being cut off), which would otherwise be included with no
    obvious sign that anything's wrong. So there may be scope for parsing to
    more robustly detect/warn on both cases, rather than requiring this kind
    of external completion check.
    """
    bulk_path = aims_root / bulk_dir_name / "aims_gam"
    defect_dirs = sorted(
        d
        for d in aims_root.iterdir()
        if d.is_dir()
        and d.name not in (bulk_dir_name, "CompetingPhases", "logs")
        and (d / "aims_gam" / "aims.out").exists()
    )

    parsed_defect_dict = {}
    skipped = []
    for d in defect_dirs:
        if not _aims_out_finished(d / "aims_gam" / "aims.out"):
            skipped.append(d.name)
            continue
        defect_entry = DefectParser.from_paths(
            defect_path=str(d / "aims_gam"),
            bulk_path=str(bulk_path),
            dielectric=dielectric,
            calculator="aims",
            load_site_potentials=True,
        ).defect_entry
        if defect_entry.sc_entry._energy is None:  # extra safety net; shouldn't trigger in practice
            skipped.append(d.name)  # given the `_aims_out_finished` check above
            continue
        parsed_defect_dict[d.name] = defect_entry

    return parsed_defect_dict, skipped


def _get_aims_chempots(competing_phases_dir: Path, formula: str) -> dict | None:
    """
    Compute the aims-derived chemical potential limits for ``formula`` from
    the real aims ``aims_std`` calculations under ``competing_phases_dir``
    (one subfolder per competing phase; see ``CdTeCompetingPhasesTest``/
    ``MgOCompetingPhasesTest`` for how this data is generated/parsed), or
    return ``None`` if those calculations haven't been run yet (no
    ``aims.out`` files present).
    """
    if not competing_phases_dir.is_dir():
        return None

    phase_dirs = sorted(
        d for d in competing_phases_dir.iterdir() if d.is_dir() and d.name != "logs"
    )
    if not phase_dirs or not all((d / "aims_std" / "aims.out").exists() for d in phase_dirs):
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        entries = []
        for d in phase_dirs:
            aims_output = get_aims_output(d / "aims_std" / "aims.out")
            image = aims_output.get_image(-1)
            entries.append(
                ComputedStructureEntry(image.geometry.structure, image.results["total_energy"])
            )
        return get_doped_chempots_from_entries(entries, formula)


def _generate_transition_level_diagrams(
    formula: str,
    vasp_thermo_path: Path,
    aims_root: Path,
    aims_bulk_dir_name: str,
    dielectric: float | np.ndarray,
    competing_phases_error_hint: str,
    output_dir: Path | str | None,
):
    """
    Shared implementation for ``generate_CdTe_transition_level_diagrams`` and
    ``generate_MgO_transition_level_diagrams`` (see those for details) --
    builds ``DefectThermodynamics`` for ``formula`` from both real VASP (pre-
    parsed, loaded from ``vasp_thermo_path``) and real FHI-aims (re-parsed
    from ``aims_root``) data, and plots both the vertical transition level
    diagram (``plot_transition_levels()``) and the formation energy vs. Fermi
    level plot (``plot()``, a.k.a. `the` transition level diagram, per its
    own docstring) for a by-eye cross-code comparison.

    Raises:
        RuntimeError: If the aims competing-phase calculations for
            ``formula`` haven't been run yet, as the aims formation energy
            plot requires real elemental references (unlike
            ``plot_transition_levels``, which doesn't need chemical
            potentials at all) -- zero elemental references are off by
            ~100,000s of eV (all-electron aims total energies) and render
            the plot illegible.
    """
    from doped.thermodynamics import DefectThermodynamics

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vasp_thermo = loadfn(vasp_thermo_path)
        aims_defect_dict, skipped_aims_defects = _parse_aims_defects(
            aims_root, aims_bulk_dir_name, dielectric
        )
        aims_thermo = DefectThermodynamics(aims_defect_dict)

    print(f"VASP: {len(vasp_thermo.defect_entries)} defect entries parsed")
    print(
        f"AIMS: {len(aims_thermo.defect_entries)} defect entries parsed, "
        f"skipped {len(skipped_aims_defects)} unconverged: {skipped_aims_defects}"
    )

    vasp_tl_filename = Path(output_dir) / f"{formula}_vasp_transition_levels.png" if output_dir else None
    aims_tl_filename = Path(output_dir) / f"{formula}_aims_transition_levels.png" if output_dir else None
    vasp_thermo.plot_transition_levels(filename=vasp_tl_filename)
    aims_thermo.plot_transition_levels(filename=aims_tl_filename)

    vasp_fe_filename = (
        str(Path(output_dir) / f"{formula}_vasp_formation_energies.png") if output_dir else None
    )
    vasp_thermo.plot(filename=vasp_fe_filename)  # `vasp_thermo.chempots` already set (pre-parsed)

    aims_chempots = _get_aims_chempots(aims_root / "CompetingPhases", formula)
    if aims_chempots is None:
        raise RuntimeError(
            f"AIMS {formula} competing-phase calculations have not been run yet -- "
            f"{competing_phases_error_hint}"
        )
    aims_thermo.chempots = aims_chempots

    aims_fe_filename = (
        str(Path(output_dir) / f"{formula}_aims_formation_energies.png") if output_dir else None
    )
    aims_thermo.plot(filename=aims_fe_filename)

    return vasp_thermo, aims_thermo, skipped_aims_defects


def generate_CdTe_transition_level_diagrams(output_dir: Path | str | None = None):
    """
    Ad hoc helper (not itself a test -- see ``CdTeTransitionLevelDiagramTest``
    below) to build ``DefectThermodynamics`` for CdTe from both the real VASP
    and real FHI-aims data in this repo, and plot the corresponding defect
    transition level diagrams for a by-eye cross-code comparison. Can also be
    called manually, e.g. via:
    ``python -c "from test_aims import generate_CdTe_transition_level_diagrams as f; f('.')"``

    VASP data: loaded directly from the pre-parsed, fully-converged reference
    dataset at ``examples/CdTe/CdTe_thermo_wout_meta.json.gz`` (the same one
    used in the quickstart tutorial and ``test_thermodynamics.py``). The VASP
    data under ``tests/data/vasp/CdTe`` is `not` used here, as those
    per-defect ``<defect>.json.gz`` files are placeholder ``DefectEntry``\\s
    (all with ``sc_entry_energy = 0.0``) generated for input-file-writing
    tests, not real calculation outputs.

    AIMS data: re-parsed from the real ``aims.out`` files under
    ``tests/data/aims/CdTe/*/aims_gam`` (the only subfolder with actual
    calculation output for these defects -- ``aims_std``/``aims_ncl`` only
    contain unrun input files and the same kind of placeholder
    ``<defect>.json.gz`` as the VASP test data). All 50 defect entries in
    this dataset are SCF-converged, so none are skipped (see
    ``_parse_aims_defects``) and the aims transition level diagram is
    complete, matching the VASP diagram defect-for-defect.

    Args:
        output_dir (Path | str | None):
            If provided, directory in which to save the four
            ``CdTe_{vasp,aims}_{transition_levels,formation_energies}.png``
            plots. If ``None`` (default), the plots are not saved to disk
            (but the built ``DefectThermodynamics`` are still returned).

    Returns:
        tuple[DefectThermodynamics, DefectThermodynamics, list[str]]:
            ``(vasp_thermo, aims_thermo, skipped_aims_defects)``.

    Raises:
        RuntimeError: See ``_generate_transition_level_diagrams``; here, this
            shouldn't happen, as the aims ``CdTe/CompetingPhases`` data
            already exists (real & converged) in this repo -- check
            ``tests/data/aims/CdTe/CompetingPhases``.
    """
    return _generate_transition_level_diagrams(
        formula="CdTe",
        vasp_thermo_path=Path(EXAMPLE_DIR) / "CdTe" / "CdTe_thermo_wout_meta.json.gz",
        aims_root=Path(data_dir) / "aims" / "CdTe",
        aims_bulk_dir_name="CdTe_bulk",
        dielectric=9.13,  # CdTe, from CdTeChargeCorrectionTest
        competing_phases_error_hint=(
            "this shouldn't happen, as this data already exists in this repo -- check "
            "tests/data/aims/CdTe/CompetingPhases."
        ),
        output_dir=output_dir,
    )


def generate_MgO_transition_level_diagrams(output_dir: Path | str | None = None):
    """
    As ``generate_CdTe_transition_level_diagrams``, but for MgO -- can also
    be called manually, e.g. via:
    ``python -c "from test_aims import generate_MgO_transition_level_diagrams as f; f('.')"``

    VASP data: loaded directly from the pre-parsed reference dataset at
    ``examples/MgO/MgO_thermo.json.gz``. Unlike CdTe, this only contains the
    ``Mg_O`` antisite (5 charge states) -- the illustrative single-defect
    example used in the docs/tutorials -- `not` the full complement of MgO
    point defects, so the VASP diagram here is much sparser than the aims one
    (which has all 5 defect types: ``v_Mg``, ``v_O``, ``Mg_O``, ``O_Mg``,
    ``Mg_i``).

    AIMS data: re-parsed from the real ``aims.out`` files under
    ``tests/data/aims/MgO/*/aims_gam``, as for CdTe. Convergence is much
    better here than for CdTe (only 4 of 24 unconverged: ``O_i_Td_0/-1/-2``,
    ``O_Mg_-3``).

    Unlike CdTe, the aims ``CompetingPhases`` data already exists in this
    repo (``tests/data/aims/MgO/CompetingPhases``, real & converged; see
    ``MgOCompetingPhasesTest``), so this should run end-to-end without
    hitting the ``RuntimeError`` case.

    Args:
        output_dir (Path | str | None):
            As ``generate_CdTe_transition_level_diagrams``, for
            ``MgO_{vasp,aims}_{transition_levels,formation_energies}.png``.

    Returns:
        tuple[DefectThermodynamics, DefectThermodynamics, list[str]]:
            ``(vasp_thermo, aims_thermo, skipped_aims_defects)``.
    """
    return _generate_transition_level_diagrams(
        formula="MgO",
        vasp_thermo_path=Path(EXAMPLE_DIR) / "MgO" / "MgO_thermo.json.gz",
        aims_root=Path(data_dir) / "aims" / "MgO",
        aims_bulk_dir_name="MgO_bulk",
        dielectric=8.8963,  # MgO, from MgO_thermo.json.gz's defect_entries' calculation_metadata
        competing_phases_error_hint=(
            "this shouldn't happen, as this data already exists in this repo -- check "
            "tests/data/aims/MgO/CompetingPhases."
        ),
        output_dir=output_dir,
    )


def _aims_bulk_hartree_potential_is_usable(aims_root: Path, bulk_dir_name: str) -> bool:
    """
    Whether the ``hartree_potential`` cube file for the ``bulk_dir_name``
    reference calculation under ``aims_root`` actually contains usable (non-
    ``NaN``) data.

    Every aims defect's FNV (Freysoldt) correction is computed relative to
    this same shared bulk reference, so if its cube file is bad, `no` aims
    FNV correction can be computed for `any` defect of that material -- not
    a doped parsing issue, but a bad raw output file (confirmed by reading it
    directly with ``ase.io.cube.read_cube``, bypassing doped's parsing
    entirely: as of writing, both ``CdTe_bulk`` and ``MgO_bulk``'s
    ``hartree_potential`` cube files are ``NaN`` throughout).
    """
    from doped.io.aims.outputs import get_planar_averaged_potentials

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            pots = get_planar_averaged_potentials(
                aims_root / bulk_dir_name / "aims_gam", dir_type="bulk"
            )
        except Exception:
            return False
    return all(not np.isnan(arr).any() for arr in pots.values())


def generate_FNV_plots(
    formula: str,
    vasp_thermo_path: Path,
    aims_root: Path,
    aims_bulk_dir_name: str,
    dielectric: float | np.ndarray,
    output_dir: Path | str | None,
):
    """
    Generate FNV (Freysoldt, planar-averaged-potential) charge-correction
    plots, but `only` for charged defects present in `both` the real VASP
    dataset at ``vasp_thermo_path`` and the real aims dataset under
    ``aims_root`` (by name -- e.g. MgO's aims dataset has ``v_Mg``/``v_O``/
    ``O_Mg``/``Mg_i`` in addition to ``Mg_O``, but VASP only has ``Mg_O``, so
    only ``Mg_O`` charge states are plotted for either code), so that the two
    sets of plots are directly comparable defect-for-defect. Aims plots are
    additionally skipped entirely if the bulk reference's ``hartree_
    potential`` cube data isn't usable -- see
    ``_aims_bulk_hartree_potential_is_usable``.

    Unlike the eFNV (Kumagai) correction used elsewhere in this file (which
    reads site potentials/core-level shifts and is unaffected by this), the
    FNV correction needs the full planar-averaged electrostatic potential
    (VASP: ``LOCPOT``; aims: the ``hartree_potential`` cube file).

    For VASP, the pre-parsed ``DefectThermodynamics`` already has
    ``bulk_locpot_dict``/``defect_locpot_dict`` cached per entry (despite the
    ``_wout_meta`` filename -- some ``calculation_metadata`` survived), so
    ``DefectEntry.get_freysoldt_correction()`` can be called directly with no
    further parsing.

    For aims, planar-averaged potentials aren't cached on the entries (they
    were parsed with ``load_site_potentials=True`` for eFNV, not FNV), so
    they're computed here via ``get_calculation_outputs(...,
    load_planar_averaged_potentials=True)`` and passed in explicitly as
    ``CalculationOutputs`` objects (`not` as plain dicts -- ``doped.
    corrections._get_potentials`` only special-cases ``CalculationOutputs``;
    anything else is treated as a calculator-native raw input and routed to
    ``<backend>.get_potentials_from_input()``, which the aims backend doesn't
    define, raising ``AttributeError``).

    Args:
        formula (str): ``"CdTe"`` or ``"MgO"``.
        vasp_thermo_path (Path): Path to the pre-parsed VASP
            ``DefectThermodynamics`` (e.g. ``CdTe_thermo_wout_meta.json.gz``).
        aims_root (Path): Root directory of the real aims dataset (e.g.
            ``tests/data/aims/CdTe``).
        aims_bulk_dir_name (str): Name of the aims bulk reference folder
            (e.g. ``"CdTe_bulk"``).
        dielectric (float | np.ndarray): Dielectric constant to use for the
            aims corrections (the VASP entries already have this cached).
        output_dir (Path | str | None): If provided, directory in which to
            save ``{formula}_{vasp,aims}_FNV_{defect_name}.png`` for every
            common charged defect. If ``None``, plots aren't saved (but
            corrections are still computed/returned).

    Returns:
        dict: ``{"vasp": {name: correction_eV}, "aims": {name: correction_eV},
        "common_charged_defects": list[str], "aims_skipped_reason": str | None}``.
    """
    from doped.io.aims.outputs import get_calculation_outputs

    results: dict = {
        "vasp": {},
        "aims": {},
        "common_charged_defects": [],
        "aims_skipped_reason": None,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vasp_thermo = loadfn(vasp_thermo_path)

        # aims defect folder names (cheap directory listing, no full parsing needed just for this):
        aims_defect_names = {
            d.name
            for d in aims_root.iterdir()
            if d.is_dir()
            and d.name not in (aims_bulk_dir_name, "CompetingPhases", "logs")
            and (d / "aims_gam" / "aims.out").exists()
        }
        common_charged_defects = sorted(
            name
            for name, entry in vasp_thermo.defect_entries.items()
            if entry.charge_state != 0 and name in aims_defect_names
        )
        results["common_charged_defects"] = common_charged_defects

        for name in common_charged_defects:
            entry = vasp_thermo.defect_entries[name]
            filename = str(Path(output_dir) / f"{formula}_vasp_FNV_{name}.png") if output_dir else None
            try:
                entry.get_freysoldt_correction(plot=True, filename=filename)
                results["vasp"][name] = entry.corrections["freysoldt_charge_correction"]
            except Exception as e:
                results["vasp"][name] = f"FAILED: {e!r}"

        if not _aims_bulk_hartree_potential_is_usable(aims_root, aims_bulk_dir_name):
            results["aims_skipped_reason"] = (
                f"{aims_bulk_dir_name}/aims_gam's hartree_potential cube file is NaN throughout "
                f"(a bad raw aims output file, not a doped parsing issue) -- every aims defect's FNV "
                f"correction needs this shared bulk reference, so no aims FNV corrections can be "
                f"computed for {formula} until this is fixed (i.e. that bulk calculation re-run)."
            )
        else:
            aims_defect_dict, _ = _parse_aims_defects(aims_root, aims_bulk_dir_name, dielectric)
            bulk_outputs = get_calculation_outputs(
                aims_root / aims_bulk_dir_name / "aims_gam",
                label="bulk",
                load_planar_averaged_potentials=True,
            )
            for name in common_charged_defects:
                entry = aims_defect_dict.get(name)
                if entry is None:  # unconverged (excluded by `_parse_aims_defects`)
                    results["aims"][name] = "FAILED: unconverged (excluded by _parse_aims_defects)"
                    continue
                defect_outputs = get_calculation_outputs(
                    aims_root / name / "aims_gam",
                    label="defect",
                    load_planar_averaged_potentials=True,
                )
                filename = (
                    str(Path(output_dir) / f"{formula}_aims_FNV_{name}.png") if output_dir else None
                )
                try:
                    entry.get_freysoldt_correction(
                        dielectric=dielectric,
                        defect_planar_averaged_potentials=defect_outputs,
                        bulk_planar_averaged_potentials=bulk_outputs,
                        plot=True,
                        filename=filename,
                    )
                    results["aims"][name] = entry.corrections["freysoldt_charge_correction"]
                except Exception as e:
                    results["aims"][name] = f"FAILED: {e!r}"

    return results


def generate_CdTe_FNV_plots(output_dir: Path | str | None = None):
    """See ``generate_FNV_plots``."""
    return generate_FNV_plots(
        formula="CdTe",
        vasp_thermo_path=Path(EXAMPLE_DIR) / "CdTe" / "CdTe_thermo_wout_meta.json.gz",
        aims_root=Path(data_dir) / "aims" / "CdTe",
        aims_bulk_dir_name="CdTe_bulk",
        dielectric=9.13,
        output_dir=output_dir,
    )


def generate_MgO_FNV_plots(output_dir: Path | str | None = None):
    """See ``generate_FNV_plots``."""
    return generate_FNV_plots(
        formula="MgO",
        vasp_thermo_path=Path(EXAMPLE_DIR) / "MgO" / "MgO_thermo.json.gz",
        aims_root=Path(data_dir) / "aims" / "MgO",
        aims_bulk_dir_name="MgO_bulk",
        dielectric=8.8963,
        output_dir=output_dir,
    )


@_SKIP_WITHOUT_AIMS_TEST_DATA
class CdTeTransitionLevelDiagramTest(unittest.TestCase):
    """
    Generates the CdTe VASP/aims transition level diagrams (via
    ``generate_CdTe_transition_level_diagrams``) and saves them to
    ``tests/data/aims``, for visual cross-code comparison -- not a
    correctness check, so this always passes (any failure is just warned).
    """

    def test_generate_CdTe_transition_level_diagrams(self):
        try:
            generate_CdTe_transition_level_diagrams(output_dir=Path(data_dir) / "aims")
        except Exception as e:
            warnings.warn(f"Failed to generate CdTe transition level diagrams: {e!r}")


@_SKIP_WITHOUT_AIMS_TEST_DATA
class MgOTransitionLevelDiagramTest(unittest.TestCase):
    """
    As ``CdTeTransitionLevelDiagramTest``, but for MgO (via
    ``generate_MgO_transition_level_diagrams``) -- also always passes, though
    (unlike CdTe) this is expected to run end-to-end without hitting the
    warned-and-skipped case, as the aims ``MgO/CompetingPhases`` data already
    exists in this repo.
    """

    def test_generate_MgO_transition_level_diagrams(self):
        try:
            generate_MgO_transition_level_diagrams(output_dir=Path(data_dir) / "aims")
        except Exception as e:
            warnings.warn(f"Failed to generate MgO transition level diagrams: {e!r}")


@_SKIP_WITHOUT_AIMS_TEST_DATA
class CdTeFNVPlotsTest(unittest.TestCase):
    """
    Generates the CdTe VASP (and, if usable, aims) FNV charge-correction
    plots (via ``generate_CdTe_FNV_plots``) and saves them to
    ``tests/data/aims``, for visual inspection -- not a correctness check, so
    this always passes.
    """

    def test_generate_CdTe_FNV_plots(self):
        try:
            results = generate_CdTe_FNV_plots(output_dir=Path(data_dir) / "aims")
            print(f"VASP FNV corrections: {results['vasp']}")
            print(f"AIMS FNV corrections: {results['aims']}")
            if results["aims_skipped_reason"]:
                warnings.warn(f"AIMS FNV plots skipped: {results['aims_skipped_reason']}")
        except Exception as e:
            warnings.warn(f"Failed to generate CdTe FNV plots: {e!r}")


@_SKIP_WITHOUT_AIMS_TEST_DATA
class MgOFNVPlotsTest(unittest.TestCase):
    """As ``CdTeFNVPlotsTest``, but for MgO (via ``generate_MgO_FNV_plots``)."""

    def test_generate_MgO_FNV_plots(self):
        try:
            results = generate_MgO_FNV_plots(output_dir=Path(data_dir) / "aims")
            print(f"VASP FNV corrections: {results['vasp']}")
            print(f"AIMS FNV corrections: {results['aims']}")
            if results["aims_skipped_reason"]:
                warnings.warn(f"AIMS FNV plots skipped: {results['aims_skipped_reason']}")
        except Exception as e:
            warnings.warn(f"Failed to generate MgO FNV plots: {e!r}")


@_SKIP_WITHOUT_AIMS_TEST_DATA
class CdTeCompetingPhasesTest(unittest.TestCase):
    """
    Numerical comparison of FHI-aims vs. VASP competing-phase (elemental
    reference energy) results for CdTe, mirroring ``MgOCompetingPhasesTest``.

    Unlike MgO, there are no real VASP competing-phase calculations stored in
    this repo for CdTe (only the final derived
    ``examples/CdTe/CdTe_chempots.json``), so the comparison here is against
    that stored reference rather than re-deriving the VASP side from raw
    ``vasprun.xml`` files.

    The aims relaxation input files for the CdTe competing phases (at
    ``tests/data/aims/CdTe/CompetingPhases``, one folder per phase from
    ``CompetingPhases("CdTe", api_key=...).entries``) were generated with::

        CompetingPhases("CdTe", api_key=..., calculator="aims").write_relaxation_files(
            user_parameters={"xc": "pbesol"}, species_defaults="light",
            output_path="tests/data/aims/CdTe/CompetingPhases", subfolder="aims_std",
        )

    using PBEsol -- ``doped``'s own documented default level for competing-
    phase calculations (see the ``CompetingPhases`` docstring), and (as of the
    latest regeneration) matching the CdTe defect supercells themselves (see
    ``AimsTest.test_CdTe_defect_input_generation``), which were switched from
    a tuned hybrid to plain PBEsol (dropping hybrid DFT, primarily to make the
    defect calculations affordable enough to actually finish -- several kept
    hitting walltime/memory limits under the hybrid functional). With defects
    and competing phases now at the same (PBEsol) level, this is a like-for-
    like comparison against the VASP-derived elemental references in
    ``CdTe_chempots.json`` below, mirroring the MgO precedent.

    NOTE: an earlier version of the CdTe defects used a tuned hybrid
    (``hse06 0.2``, ``hybrid_xc_coeff 0.345``, matching the real VASP
    calculations -- see git history), which required these competing phases
    to also use that same hybrid (rather than PBEsol) -- getting this wrong
    (i.e. mismatching the defect and competing-phase functionals) gave a
    `much` better-behaved-looking but still wrong formation-energy plot
    (off by 10s of eV, rather than the ~100,000s of eV from a totally
    unset chemical potential) -- i.e. this failure mode isn't always
    obviously broken from the plot alone, so take care to keep the defect
    and competing-phase functionals matched if either is changed again.

    These calculations have not yet been run (no ``aims.out`` files exist
    under ``tests/data/aims/CdTe/CompetingPhases`` yet), so this test is
    skipped until they are -- run
    ``tests/data/aims/CdTe/CompetingPhases/run.slurm`` (edit ``AIMS_EXE``
    first) to generate them.
    """

    def setUp(self):
        self.aims_dir = Path(data_dir) / "aims" / "CdTe" / "CompetingPhases"
        self.phases = sorted(
            d.name for d in self.aims_dir.iterdir() if d.is_dir() and d.name != "logs"
        )
        if not self.phases or not all(
            (self.aims_dir / phase / "aims_std" / "aims.out").exists() for phase in self.phases
        ):
            self.skipTest(
                f"aims.out not yet present for all CdTe competing phases -- run "
                f"{self.aims_dir / 'run.slurm'} first."
            )

    def _aims_entries(self):
        entries = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for phase in self.phases:
                aims_output = get_aims_output(self.aims_dir / phase / "aims_std" / "aims.out")
                image = aims_output.get_image(-1)
                entries.append(
                    ComputedStructureEntry(image.geometry.structure, image.results["total_energy"])
                )
        return entries

    def test_aims_chempots_match_vasp(self):
        """
        Compare the aims- and VASP-derived ΔµTe (at the ``CdTe-Cd`` Cd-rich
        limit) -- `not` the raw ``elemental_refs``, which are on fundamentally
        different absolute energy scales between the two codes (aims:
        all-electron; VASP: pseudopotential, valence-only) and are never
        expected to numerically agree -- only the relative (formal) chemical
        potentials, referenced to each code's own elemental phases, are
        physically comparable (mirroring
        ``MgOCompetingPhasesTest.test_aims_chempots_match_vasp``).
        """
        aims_chempots = get_doped_chempots_from_entries(self._aims_entries(), "CdTe")
        vasp_chempots = loadfn(Path(EXAMPLE_DIR) / "CdTe" / "CdTe_chempots.json")

        vasp_delta_mu_Te = vasp_chempots["limits_wrt_el_refs"]["Cd-CdTe"]["Te"]
        aims_delta_mu_Te = aims_chempots["limits_wrt_el_refs"]["CdTe-Cd"]["Te"]

        # the "CdTe-Te"/"CdTe-Te" limit's ΔµCd should be the negative of the "Cd-CdTe"/
        # "CdTe-Cd" limit's ΔµTe, for both codes (binary 1:1 compound):
        assert np.isclose(vasp_chempots["limits_wrt_el_refs"]["CdTe-Te"]["Cd"], vasp_delta_mu_Te)
        assert np.isclose(aims_chempots["limits_wrt_el_refs"]["CdTe-Te"]["Cd"], aims_delta_mu_Te)

        # like MgOCompetingPhasesTest, allow a fairly loose tolerance given the differing
        # numerics (all-electron LCAO vs. pseudopotential plane-wave; light vs. converged
        # basis set) -- may need adjusting once this has more real data points to compare
        # against (currently: -1.25 eV VASP vs. -1.23 eV aims, ~1.8% difference in practice):
        assert np.isclose(aims_delta_mu_Te, vasp_delta_mu_Te, rtol=0.2)


@_SKIP_WITHOUT_AIMS_TEST_DATA
@unittest.skipUnless(  # these two Mg polymorph VASP calculations are also only kept locally
    all(
        (Path(EXAMPLE_DIR) / "MgO" / "CompetingPhases" / phase).is_dir()
        for phase in ("Mg_Fm-3m_EaH_0", "Mg_R-3m_EaH_0.003")
    ),
    "Requires the local Mg_Fm-3m_EaH_0 & Mg_R-3m_EaH_0.003 VASP calculations in "
    "examples/MgO/CompetingPhases",
)
class MgOCompetingPhasesTest(unittest.TestCase):
    """
    Numerical comparison of FHI-aims vs. VASP competing-phase (chemical
    potential limit) results for MgO.

    The real VASP competing-phase calculations at
    ``examples/MgO/CompetingPhases`` (``Mg`` in three polymorphs, ``O2``,
    and ``MgO`` itself) use ``GGA = Ps`` (PBEsol) with no hybridisation. The
    ``tests/data/aims/MgO/CompetingPhases`` aims data was generated with
    ``CompetingPhases(..., calculator="aims").write_relaxation_files(
    user_parameters={"xc": "pbesol"}, ...)`` (geometries seeded from the VASP-relaxed structures)
    and run with the ``light`` species-defaults tier, for a like-for-like
    (same XC functional) but not identical (all-electron LCAO vs.
    pseudopotential plane-wave; ``light`` vs. converged basis set) cross-
    code comparison.

    Note that VASP and aims independently select *different* elemental Mg
    ground-state polymorphs here (VASP-PBEsol: ``P6_3/mmc``; aims-PBEsol/
    light: ``R-3m``) -- expected/correct behaviour, as each code's own
    lowest-energy competing phase should be used as its elemental
    reference, but a further (minor) source of divergence between the two
    ``ΔµO`` values compared below, alongside the basis-set/pseudopotential
    differences.
    """

    def setUp(self):
        self.vasp_dir = Path(EXAMPLE_DIR) / "MgO" / "CompetingPhases"
        self.aims_dir = Path(data_dir) / "aims" / "MgO" / "CompetingPhases"
        self.phases = [
            "MgO_Fm-3m_EaH_0",
            "Mg_Fm-3m_EaH_0",
            "Mg_P6_3mmc_EaH_0.009",
            "Mg_R-3m_EaH_0.003",
            "O2_mmm_EaH_0",
        ]

    def _vasp_entries(self):
        entries = []
        for phase in self.phases:
            vr = Vasprun(
                str(self.vasp_dir / phase / "vasp_std" / "vasprun.xml.gz"), parse_potcar_file=False
            )
            entries.append(ComputedStructureEntry(vr.final_structure, vr.final_energy))
        return entries

    def _aims_entries(self):
        entries = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for phase in self.phases:
                aims_output = get_aims_output(self.aims_dir / phase / "aims_std" / "aims.out")
                image = aims_output.get_image(-1)
                entries.append(
                    ComputedStructureEntry(image.geometry.structure, image.results["total_energy"])
                )
        return entries

    def test_vasp_chempots_match_stored_reference(self):
        """
        Sanity check that re-deriving the chemical potential limits here
        (from the raw ``vasprun.xml.gz`` files, via
        ``get_doped_chempots_from_entries``) exactly reproduces the stored
        ``examples/MgO/CompetingPhases/MgO_chempots.json`` -- confirming
        the comparison methodology below matches ``doped``'s own analysis
        pipeline, before comparing against the (independently-generated)
        aims results.
        """
        chempots = get_doped_chempots_from_entries(self._vasp_entries(), "MgO")
        stored_chempots = loadfn(self.vasp_dir / "MgO_chempots.json")
        assert chempots["limits_wrt_el_refs"] == stored_chempots["limits_wrt_el_refs"]

    def test_aims_chempots_match_vasp(self):
        """
        Compare the aims- and VASP-derived ``ΔµO`` (at the ``MgO-Mg``
        Mg-rich limit) for MgO -- the deviation of the O chemical potential
        from its elemental O2 reference, i.e. (the negative of) the MgO
        formation energy per formula unit.
        """
        vasp_chempots = get_doped_chempots_from_entries(self._vasp_entries(), "MgO")
        aims_chempots = get_doped_chempots_from_entries(self._aims_entries(), "MgO")

        vasp_delta_mu_O = vasp_chempots["limits_wrt_el_refs"]["MgO-Mg"]["O"]
        aims_delta_mu_O = aims_chempots["limits_wrt_el_refs"]["MgO-Mg"]["O"]
        assert np.isclose(vasp_delta_mu_O, -5.64572, atol=1e-4)  # from the stored MgO_chempots.json
        assert np.isclose(aims_delta_mu_O, -6.1058, atol=1e-4)  # from the real aims.out data above

        # the "MgO-O2" limit's ΔµMg should be the negative of the "MgO-Mg" limit's ΔµO, for
        # both codes (binary 1:1 compound):
        assert np.isclose(vasp_chempots["limits_wrt_el_refs"]["MgO-O2"]["Mg"], vasp_delta_mu_O)
        assert np.isclose(aims_chempots["limits_wrt_el_refs"]["MgO-O2"]["Mg"], aims_delta_mu_O)

        # ~8.1% difference in practice (-6.1058 eV aims vs. -5.64572 eV VASP), despite the
        # differing basis sets/pseudopotential treatments (and elemental Mg reference
        # polymorphs, see class docstring) -- allow some margin beyond that:
        assert np.isclose(aims_delta_mu_O, vasp_delta_mu_O, rtol=0.2)
