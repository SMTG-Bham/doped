"""
Tests for the ``doped.analysis`` module, which also implicitly tests most of
the ``doped.utils.parsing`` module, and some ``doped.thermodynamics``
functions.
"""

import gzip
import os
import shutil
import tempfile
import unittest
import warnings
from copy import deepcopy
from functools import partial
from unittest.mock import patch
from xml.etree import ElementTree as ET

import matplotlib as mpl
import numpy as np
import pytest
from monty.serialization import dumpfn, loadfn
from pymatgen.analysis.defects.core import DefectType
from pymatgen.electronic_structure.dos import FermiDos
from pymatgen.io.vasp.inputs import Kpoints, Poscar
from pymatgen.io.vasp.outputs import Locpot
from test_utils import (
    EXAMPLE_DIR,
    _print_warning_info,
    _run_func_and_capture_stdout_warnings,
    api_key,
    assert_df_rows_equal,
    custom_mpl_image_compare,
    data_dir,
    if_present_rm,
    requires_api_key,
)

from doped.analysis import (
    DefectParser,
    DefectsParser,
    _handle_charge_correction_errors,
    check_and_set_defect_entry_name,
    defect_from_structures,
    defect_site_from_structures,
    guess_defect_position,
    parse_symmetry_and_degeneracy_metadata,
    shallow_dopant_binding_energy,
)
from doped.core import DefectComplex, template_defect_entry_from_structures
from doped.generation import DefectsGenerator, get_defect_name_from_entry
from doped.utils.efficiency import Composition, Structure
from doped.utils.eigenvalues import get_eigenvalue_analysis
from doped.utils.parsing import (
    Vasprun,
    _create_unrelaxed_defect_structure,
    _get_site_mapping_from_coords_and_indices,
    _num_electrons_from_charge_state,
    _simple_spin_degeneracy_from_num_electrons,
    _update_defect_entry_structure_metadata,
    compare_incar_tags,
    compare_kpoints,
    compare_potcar_symbols,
    get_composition_diff,
    get_defect_site_indices,
    get_magnetization_from_vasprun,
    get_outcar,
    get_procar,
    get_transformed_planar_averages,
    get_vasprun,
    guess_defect_type_from_composition_diff,
    spin_degeneracy_from_vasprun,
)
from doped.utils.supercells import get_min_image_distance
from doped.utils.symmetry import (
    get_orientational_degeneracy,
    get_primitive_structure,
    get_sga,
    group_order_from_schoenflies,
    local_point_symmetry,
    point_symmetry_from_defect_entry,
    point_symmetry_from_structure,
    schoenflies_from_hermann,
)

mpl.use("Agg")  # don't show interactive plots if testing from CLI locally


def _create_dp_and_capture_warnings(*args, **kwargs):
    with warnings.catch_warnings(record=True) as w:
        try:
            dp = DefectsParser(*args, **kwargs)
        except Exception:
            _print_warning_info(w)
            raise

    _print_warning_info(w)
    return dp, w


def _remove_metadata_keys_from_dict(d: dict) -> dict:
    # recursively pop all keys with "@" in them (i.e. remove version/class metadata which might change)
    for key in list(d.keys()):
        if "@" in key:
            d.pop(key)
        elif isinstance(d[key], list):
            for i, item in enumerate(d[key]):
                if isinstance(item, dict):
                    d[key][i] = _remove_metadata_keys_from_dict(item)
        elif isinstance(d[key], dict):
            d[key] = _remove_metadata_keys_from_dict(d[key])

    return d


def check_DefectsParser(dp, skip_corrections=False, **thermo_kwargs):
    """
    General ``DefectsParser`` checks, for use across many tests.
    """
    # check generating thermo and plot:
    thermo = dp.get_defect_thermodynamics(**thermo_kwargs)
    with warnings.catch_warnings(record=True) as w:
        thermo.plot()
    assert any("You have not specified chemical potentials" in str(warn.message) for warn in w)

    # test attributes:
    print("Testing attributes")
    assert isinstance(dp.processes, int)
    assert isinstance(dp.output_path, str)
    assert dp.skip_corrections == skip_corrections
    assert len(dp.defect_folders) >= len(dp.defect_dict)

    bulk_symprec = dp.kwargs.get("bulk_symprec", 0.01)

    for name, defect_entry in dp.defect_dict.items():
        print(f"Checking {name}")
        assert name == defect_entry.name
        if defect_entry.charge_state != 0 and not skip_corrections:
            assert sum(defect_entry.corrections.values()) != 0
        assert defect_entry.get_ediff()  # can get ediff fine
        assert defect_entry.calculation_metadata  # has metadata

        # spin degeneracy is simple for our normal test cases: (others tested separately)
        if not any(x in defect_entry.name for x in ["Bipolaron", "v_Ca_+1", "v_Ca_0"]):
            assert defect_entry.degeneracy_factors[
                "spin degeneracy"
            ] == _simple_spin_degeneracy_from_num_electrons(
                _num_electrons_from_charge_state(defect_entry.defect_supercell, defect_entry.charge_state)
            )

        is_complex = isinstance(defect_entry.defect, DefectComplex)  # equivalent configurations:
        equiv_configs = (
            defect_entry.defect.equivalent_complexes
            if is_complex
            else defect_entry.defect.equivalent_sites
        )
        print(
            "Should be the same:",
            len(equiv_configs),
            defect_entry.defect.multiplicity,
            defect_entry.defect.get_multiplicity(symprec=bulk_symprec),
        )  # debugging
        assert len(equiv_configs) == defect_entry.defect.multiplicity
        assert defect_entry.defect.multiplicity == defect_entry.defect.get_multiplicity(
            symprec=bulk_symprec
        )
        if not is_complex:
            assert defect_entry.defect.site in defect_entry.defect.equivalent_sites

        bulk_site_symmetry = defect_entry.calculation_metadata.get("bulk site symmetry")
        # site multiplicities must satisfy the orbit-stabiliser relation against the determined bulk site
        # symmetry: multiplicity x |site point group| == number of spacegroup operations of the host cell
        # (= n_primitive_cells x |host point group|:
        if bulk_site_symmetry is not None:  # orbit-stabiliser check (see above)
            site_pg_order = group_order_from_schoenflies(bulk_site_symmetry)
            sga = get_sga(defect_entry.defect.structure, symprec=bulk_symprec)
            n_ops = len(sga.get_symmetry_dataset().rotations)
            assert defect_entry.defect.multiplicity * site_pg_order == n_ops, (
                f"{name}: multiplicity {defect_entry.defect.multiplicity} x |{bulk_site_symmetry}| "
                f"({site_pg_order}) != {n_ops}"
            )

        from pymatgen.analysis.defects.core import Substitution as pmg_Substitution
        from pymatgen.analysis.defects.core import Vacancy as pmg_Vacancy

        defect_type_dict = {
            DefectType.Vacancy: pmg_Vacancy,
            DefectType.Substitution: pmg_Substitution,
        }
        # test that custom doped multiplicity function matches pymatgen function (which is only
        # defined for Vacancies/Substitutions, and fails with periodicity-breaking cells (but
        # don't have them here with defects now defined in primitive cells, but periodicity breaking
        # supercells tested in test_generation.py)
        if defect_entry.defect.defect_type in defect_type_dict:
            assert (
                defect_type_dict[defect_entry.defect.defect_type].get_multiplicity(defect_entry.defect)
                == defect_entry.defect.get_multiplicity()
            )

    # check __repr__ info:
    assert all(
        i in dp.__repr__()
        for i in [
            "doped DefectsParser for bulk composition",
            f"with {len(dp.defect_dict)} parsed defect entries in self.defect_dict. Available attributes",
            "bulk_path",
            "error_tolerance",
            "Available methods",
            "get_defect_thermodynamics",
        ]
    )


class DefectsParsingTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.CdTe_EXAMPLE_DIR = os.path.abspath(os.path.join(EXAMPLE_DIR, "CdTe"))
        cls.v_Cd_example_dir = os.path.join(cls.CdTe_EXAMPLE_DIR, "v_Cd_example_data")
        cls.moved_v_Cd_example_dirs = []
        # remove parsing cache left by other tests (e.g. ``test_corrections.py``)
        if_present_rm(os.path.join(cls.v_Cd_example_dir, "CdTe_defect_dict.json.gz"))

        try:
            for i in os.listdir(cls.v_Cd_example_dir):
                # first clear these directories from higher level CdTe example folder, in case a previous
                # test failed without clearing the directories:
                if_present_rm(os.path.join(cls.CdTe_EXAMPLE_DIR, i))
                shutil.move(os.path.join(cls.v_Cd_example_dir, i), os.path.join(cls.CdTe_EXAMPLE_DIR, i))
                cls.moved_v_Cd_example_dirs.append(i)
        except Exception:
            cls.tearDownClass()
            raise  # tearDownClass skipped if setUpClass fails; but we still want to (attempt) clean up

    def setUp(self):
        self.CdTe_BULK_DATA_DIR = os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_bulk", "vasp_ncl")
        self.CdTe_dielectric = np.array([[9.13, 0, 0], [0.0, 9.13, 0], [0, 0, 9.13]])  # CdTe
        self.CdTe_chempots = loadfn(os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_chempots.json"))

        self.YTOS_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "YTOS")
        self.ytos_dielectric = [  # from legacy Materials Project
            [40.72, 0, 0],
            [0, 40.72, 0],
            [0, 0, 25.24],
        ]

        self.Sb2Se3_DATA_DIR = os.path.join(data_dir, "Sb2Se3")
        self.Sb2Se3_dielectric = np.array([[85.64, 0, 0], [0.0, 128.18, 0], [0, 0, 15.00]])

        self.Sb2Si2Te6_dielectric = [44.12, 44.12, 17.82]
        self.Sb2Si2Te6_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "Sb2Si2Te6")

        self.V2O5_DATA_DIR = os.path.join(data_dir, "V2O5")
        self.SrTiO3_DATA_DIR = os.path.join(data_dir, "SrTiO3")
        self.ZnS_DATA_DIR = os.path.join(data_dir, "ZnS")
        self.SOLID_SOLUTION_DATA_DIR = os.path.join(data_dir, "Solid_Solution")
        self.CaO_DATA_DIR = os.path.join(data_dir, "CaO")
        self.BiOI_DATA_DIR = os.path.join(data_dir, "BiOI")
        self.shallow_O_Se_DATA_DIR = os.path.join(data_dir, "Shallow_O_Se_+1")
        self.Se_dielectric = np.array([0.627551, 0.627551, 0.943432]) + np.array(
            [6.714217, 6.714317, 10.276149]
        )

        self.prim_cdte = Structure.from_file(f"{self.CdTe_EXAMPLE_DIR}/relaxed_primitive_POSCAR")
        self.ytos_bulk_supercell = Structure.from_file(f"{EXAMPLE_DIR}/YTOS/Bulk/POSCAR")
        self.lmno_primitive = Structure.from_file(f"{data_dir}/Li2Mn3NiO8_POSCAR")
        self.non_diagonal_ZnS = Structure.from_file(f"{data_dir}/non_diagonal_ZnS_supercell_POSCAR")
        self.Cu2SiSe3_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "Cu2SiSe3")
        self.MgO_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "MgO")

    @classmethod
    def tearDownClass(cls):
        # Use moved list when available (partial setUpClass failure); else hardcoded fallback:
        for i in getattr(cls, "moved_v_Cd_example_dirs", None) or [
            "CdTe_bulk",
            "v_Cd_0",
            "v_Cd_-1",
            "v_Cd_-2",
        ]:
            src = os.path.join(cls.CdTe_EXAMPLE_DIR, i)
            if os.path.exists(src):
                shutil.move(src, os.path.join(cls.v_Cd_example_dir, i))
            if_present_rm(src)

    def tearDown(self):
        if_present_rm(os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_defect_dict.json.gz"))
        if_present_rm(os.path.join(data_dir, "Magnetization_Tests/CdTe/CdTe_defect_dict.json.gz"))
        if_present_rm(os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_test_defect_dict.json"))
        if_present_rm(os.path.join(self.CdTe_EXAMPLE_DIR, "test_pop.json"))
        if_present_rm(os.path.join(self.YTOS_EXAMPLE_DIR, "Y2Ti2S2O5_defect_dict.json.gz"))
        if_present_rm(os.path.join(self.Sb2Si2Te6_EXAMPLE_DIR, "SiSbTe3_defect_dict.json.gz"))
        if_present_rm(os.path.join(self.Sb2Se3_DATA_DIR, "defect/Sb2Se3_defect_dict.json.gz"))
        if_present_rm("V2O5_test")
        if_present_rm(os.path.join(self.SrTiO3_DATA_DIR, "SrTiO3_defect_dict.json.gz"))
        if_present_rm(os.path.join(self.ZnS_DATA_DIR, "ZnS_defect_dict.json.gz"))
        if_present_rm(os.path.join(self.CaO_DATA_DIR, "CaO_defect_dict.json.gz"))
        if_present_rm(os.path.join(self.BiOI_DATA_DIR, "BiOI_defect_dict.json.gz"))
        if_present_rm(os.path.join(self.shallow_O_Se_DATA_DIR, "Se_defect_dict.json.gz"))

        for backup_file in ["OUTCAR.gz", "vasprun.xml.gz"]:
            if os.path.exists(f"{self.shallow_O_Se_DATA_DIR}/sub_1_O_on_Se_1/vasp_std/{backup_file}.bak"):
                shutil.move(
                    f"{self.shallow_O_Se_DATA_DIR}/sub_1_O_on_Se_1/vasp_std/{backup_file}.bak",
                    f"{self.shallow_O_Se_DATA_DIR}/sub_1_O_on_Se_1/vasp_std/{backup_file}",
                )
        if_present_rm(f"{self.shallow_O_Se_DATA_DIR}/sub_1_O_on_Se_1/vasp_std/OUTCAR")
        if_present_rm(f"{self.shallow_O_Se_DATA_DIR}/sub_1_O_on_Se_1/vasp_std/vasprun.xml")

        for i in os.listdir(self.SOLID_SOLUTION_DATA_DIR):
            if "json" in i:
                if_present_rm(os.path.join(self.SOLID_SOLUTION_DATA_DIR, i))

        for i in os.listdir(f"{self.YTOS_EXAMPLE_DIR}/Bulk"):
            if i.startswith("."):
                if_present_rm(f"{self.YTOS_EXAMPLE_DIR}/Bulk/{i}")

        for i in os.listdir(f"{self.YTOS_EXAMPLE_DIR}/F_O_1"):
            if i.startswith("."):
                if_present_rm(f"{self.YTOS_EXAMPLE_DIR}/F_O_1/{i}")

        for i in os.listdir(f"{self.Sb2Se3_DATA_DIR}/defect"):
            if i.startswith(("O_a_", "O_b_")):
                if_present_rm(f"{self.Sb2Se3_DATA_DIR}/defect/{i}")

        if_present_rm("./vasprun.xml")

        for dir in ["bulk", "v_Cu_0", "Si_i_-1"]:
            if os.path.exists(f"{self.Cu2SiSe3_EXAMPLE_DIR}/{dir}/vasp_std/hidden_vr.gz"):
                shutil.move(
                    f"{self.Cu2SiSe3_EXAMPLE_DIR}/{dir}/vasp_std/hidden_vr.gz",
                    f"{self.Cu2SiSe3_EXAMPLE_DIR}/{dir}/vasp_std/vasprun.xml.gz",
                )

        if_present_rm(os.path.join(self.Cu2SiSe3_EXAMPLE_DIR, "Cu2SiSe3_defect_dict.json.gz"))
        if_present_rm(os.path.join(self.ZnS_DATA_DIR, "ZnS_defect_dict.json.gz"))

        if os.path.exists(f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl/hidden_otcr.gz"):
            shutil.move(
                f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl/hidden_otcr.gz",
                f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl/OUTCAR.gz",
            )
        if_present_rm(f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl/LOCPOT.gz")  # fake LOCPOT from v_Cd_-2

        if os.path.exists(f"{self.YTOS_EXAMPLE_DIR}/F_O_1/hidden_otcr.gz"):
            shutil.move(
                f"{self.YTOS_EXAMPLE_DIR}/F_O_1/hidden_otcr.gz",
                f"{self.YTOS_EXAMPLE_DIR}/F_O_1/OUTCAR.gz",
            )

        if_present_rm(f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl/another_LOCPOT.gz")
        if_present_rm(f"{self.CdTe_BULK_DATA_DIR}/another_LOCPOT.gz")
        if_present_rm(f"{self.CdTe_BULK_DATA_DIR}/another_OUTCAR.gz")
        if_present_rm(f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl/another_vasprun.xml.gz")
        if_present_rm(f"{self.CdTe_BULK_DATA_DIR}/another_vasprun.xml.gz")

        if os.path.exists(f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl/hidden_lcpt.gz"):
            shutil.move(
                f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl/hidden_lcpt.gz",
                f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl/LOCPOT.gz",
            )

        mpl.pyplot.close("all")  # close any open plots

    def _check_parsed_CdTe_defect_energies(self, dp):
        """
        Explicitly check some formation energies for CdTe defects.
        """
        assert np.isclose(
            dp.defect_dict["v_Cd_0"].get_ediff() - sum(dp.defect_dict["v_Cd_0"].corrections.values()),
            4.166,
            atol=3e-3,
        )  # uncorrected energy
        assert np.isclose(dp.defect_dict["v_Cd_0"].get_ediff(), 4.166, atol=1e-3)
        assert np.isclose(dp.defect_dict["v_Cd_-1"].get_ediff(), 6.355, atol=1e-3)
        assert np.isclose(
            dp.defect_dict["v_Cd_-2"].get_ediff() - sum(dp.defect_dict["v_Cd_-2"].corrections.values()),
            7.661,
            atol=3e-3,
        )  # uncorrected energy
        # slightly higher atol here, due to LOCPOT sub-sampling for file compression on repo:
        assert np.isclose(dp.defect_dict["v_Cd_-2"].get_ediff(), 8.398, atol=2e-3)
        # Int_Te_3_2 parsed as a Te_i + v_Cd + Cd_i complex (``site_tol = 0.4``), with the eFNV correction
        # charge split over the constituents (v_Cd 0, Cd_i +2, Te_i 0; -6.2046 eV with a single point
        # charge at its centroid, and -6.2009 eV as a Te_i point defect, with ``site_tol=None``):
        assert np.isclose(dp.defect_dict["Int_Te_3_2"].get_ediff(), -6.2084, atol=1e-3)

    def _check_default_CdTe_DefectsParser_outputs(
        self, CdTe_dp, recorded_warnings, multiple_outcars_warning=True, dist_tol=1.5, test_attributes=True
    ):
        assert all("KPOINTS" not in str(warn.message) for warn in recorded_warnings)
        assert any(
            all(
                i in str(warn.message)
                for i in [
                    "There are mismatching INCAR tags for (some of)",
                    "in the format: 'Defects: (INCAR tag, value in defect calculation, value in bulk",
                    "['Int_Te_3_Unperturbed_1']:\n[('ADDGRID', False, True)]",
                    "In general, the same INCAR settings should be used",
                ]
            )
            for warn in recorded_warnings
        )  # INCAR warning
        if multiple_outcars_warning:
            assert any(
                all(
                    i in str(warn.message)
                    for i in [
                        "Multiple `OUTCAR` files",
                        "(directory: chosen file for parsing):",
                        f"{os.path.join(self.CdTe_EXAMPLE_DIR, 'Int_Te_3_2', 'vasp_ncl')}: OUTCAR.gz",
                        "OUTCAR files are used to",
                        "parse core levels and compute the Kumagai (eFNV) image charge correction.",
                    ]
                )
                for warn in recorded_warnings
            )
        assert any(
            "Beware: The Freysoldt (FNV) charge correction scheme has been used for some "
            "defects, while the Kumagai (eFNV) scheme has been used for others." in str(warn.message)
            for warn in recorded_warnings
        )  # multiple corrections warning
        assert all(
            any(i in str(warn.message) for warn in recorded_warnings)
            for i in [
                "Warning(s) encountered when parsing Te_Cd_+1 at ",
                (
                    "The total energies of the provided (bulk) `OUTCAR` (-218.565 eV), used to obtain the "
                    "atomic core potentials for the eFNV correction, and the `vasprun.xml` (-218.518 eV), "
                    "used for energies and structures, do not match. Please make sure the "
                    "correct file combination is being used!"
                ),
            ]
        )  # mismatched OUTCAR and vasprun energies warning

        CdTe_thermo = CdTe_dp.get_defect_thermodynamics(dist_tol=dist_tol)
        with warnings.catch_warnings(record=True) as w:
            CdTe_thermo.plot()
        _print_warning_info(w)
        print([defect_entry.name for defect_entry in CdTe_dp.defect_dict.values()])  # for debugging
        assert any("You have not specified chemical potentials" in str(warn.message) for warn in w)
        assert any(
            "All formation energies for Int_Te_3" in str(warn.message) for warn in w
        )  # renamed to Int_Te_3_a with lowered dist_tol
        # Int_Te_3_Unperturbed_1 merged w/Int_Te_3_1 (~1.24 Å apart) w/default dist_tol = 1.5 Å
        # Int_Te_3_Unperturbed_1 is 0.7 Å from Int_Te_3_2, which is 1.73 Å from Int_Te_3_1
        # Int_Te_3_Unperturbed_1 not merged with other interstitials for dist_tol < 0.7 Å:
        if dist_tol < 0.65:
            assert any(
                "All formation energies for Int_Te_3_Unperturbed" in str(warn.message) for warn in w
            )
        else:
            assert all(
                "All formation energies for Int_Te_3_Unperturbed" not in str(warn.message) for warn in w
            )

        # test attributes:
        if test_attributes:
            assert CdTe_dp.output_path == self.CdTe_EXAMPLE_DIR
            assert CdTe_dp.dielectric == 9.13
            assert CdTe_dp.error_tolerance == 0.025
            assert CdTe_dp.bulk_path == self.CdTe_BULK_DATA_DIR  # automatically determined
            assert CdTe_dp.subfolder == "vasp_ncl"  # automatically determined
            assert CdTe_dp.bulk_band_gap_vr is None

        check_DefectsParser(CdTe_dp)
        assert (
            os.path.exists(os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_defect_dict.json.gz"))
            or os.path.exists(os.path.join(self.CdTe_EXAMPLE_DIR, "test_pop.json"))  # custom json name
            or os.path.exists(
                os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_test_defect_dict.json")  # custom json name
            )
        )

        self._check_parsed_CdTe_defect_energies(CdTe_dp)

        assert len(CdTe_dp.defect_folders) == 7
        for name in CdTe_dp.defect_dict:
            assert name in CdTe_dp.defect_folders  # all folder names recognised for CdTe examples

        # both OUTCARs and LOCPOTs in CdTe folders
        assert len(CdTe_dp.bulk_corrections_data) == 2
        for _k, v in CdTe_dp.bulk_corrections_data.items():
            assert v is not None

        # spot check some entries:
        assert CdTe_dp.defect_dict["v_Cd_0"].calculation_metadata["defect_site_index"] is None
        assert np.allclose(
            CdTe_dp.defect_dict["v_Cd_0"].calculation_metadata["guessed_initial_defect_site"].frac_coords,
            [0.5, 0.5, 0.5],
        )
        assert CdTe_dp.defect_dict["v_Cd_0"].calculation_metadata["bulk_site_index"] == 7
        assert CdTe_dp.defect_dict["v_Cd_-2"].calculation_metadata["guessed_defect_displacement"] is None
        assert np.allclose(
            CdTe_dp.defect_dict["v_Cd_-2"].calculation_metadata["guessed_initial_defect_site"].frac_coords,
            [0, 0, 0],
        )
        assert CdTe_dp.defect_dict["v_Cd_-2"].calculation_metadata["bulk_site_index"] == 0
        # Te_i entries parsed as defect complexes (with ``site_tol = 0.4``; Int_Te_3_1 a Te_i split
        # interstitial, Int_Te_3_2 a Te_i with a displaced Cd neighbour), with per-constituent metadata,
        # where the Te_i constituent info matches that for the point defect description:
        for name, displacement, guessed_site in [
            ("Int_Te_3_1", 1.45, [0.75, 0.25, 0.75]),
            ("Int_Te_3_2", 1.36, [0.9375, 0.9375, 0.6875]),
        ]:
            metadata = CdTe_dp.defect_dict[name].calculation_metadata
            assert metadata["defect_site_index"] is None  # point-defect-only key
            te_i_idx = metadata["defect_site_indices"].index(64)
            assert metadata["bulk_site_indices"][te_i_idx] is None
            assert np.isclose(metadata["guessed_defect_displacements"][te_i_idx], displacement, atol=1e-2)
            assert np.allclose(
                metadata["guessed_initial_defect_sites"][te_i_idx].frac_coords, guessed_site
            )
        assert np.isclose(
            CdTe_dp.defect_dict["Int_Te_3_Unperturbed_1"].calculation_metadata[
                "guessed_defect_displacement"
            ],
            0.93,
            atol=1e-2,
        )
        assert np.allclose(
            CdTe_dp.defect_dict["Int_Te_3_Unperturbed_1"]
            .calculation_metadata["guessed_initial_defect_site"]
            .frac_coords,
            [0.6875, 0.3125, 0.8125],
        )
        assert (
            CdTe_dp.defect_dict["Int_Te_3_Unperturbed_1"].calculation_metadata["bulk_site_index"] is None
        )
        assert CdTe_dp.defect_dict["Te_Cd_+1"].calculation_metadata["defect_site_index"] == 31
        assert np.isclose(
            CdTe_dp.defect_dict["Te_Cd_+1"].calculation_metadata["guessed_defect_displacement"],
            0.56,
            atol=1e-2,
        )
        assert np.allclose(
            CdTe_dp.defect_dict["Te_Cd_+1"]
            .calculation_metadata["guessed_initial_defect_site"]
            .frac_coords,
            [0.5, 0.5, 0.5],
        )
        assert CdTe_dp.defect_dict["Te_Cd_+1"].calculation_metadata["bulk_site_index"] == 7

        for defect_entry in CdTe_dp.defect_dict.values():
            print(defect_entry.name, defect_entry.defect.multiplicity)
            Te_i_relaxed_site_unrelaxed_struct_multiplicities = {
                "Int_Te_3_2": 24,  # C1 unrelaxed site
                "Int_Te_3_1": 12,  # Cs unrelaxed site
                "Int_Te_3_Unperturbed_1": 24,  # C1 unrelaxed site
            }
            if not any(i in defect_entry.name for i in Te_i_relaxed_site_unrelaxed_struct_multiplicities):
                assert defect_entry.defect.multiplicity == 1
            else:
                assert (
                    defect_entry.defect.multiplicity
                    == Te_i_relaxed_site_unrelaxed_struct_multiplicities[defect_entry.name]
                )

    @custom_mpl_image_compare(filename="CdTe_example_defects_plot.png")
    def test_DefectsParser_CdTe(self):
        default_dp, w = _create_dp_and_capture_warnings(
            output_path=self.CdTe_EXAMPLE_DIR,
            dielectric=9.13,
            json_filename="CdTe_test_defect_dict.json",
        )
        self._check_default_CdTe_DefectsParser_outputs(default_dp, w)
        assert any(
            "Defects v_Cd_0, Int_Te_3_2, Int_Te_3_1, Int_Te_3_Unperturbed_1 have been detected to have "
            "dimer bonds" in str(warning.message)
            for warning in w
        )

        # test with reduced dist_tol:
        # Int_Te_3_Unperturbed merged w/Int_Te_3 (~1.24 Å apart) w/default dist_tol = 1.5 Å, not with 0.1 Å
        self._check_default_CdTe_DefectsParser_outputs(default_dp, w, dist_tol=0.1)

        # test reloading |DefectsParser|
        reloaded_defect_dict = loadfn(os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_test_defect_dict.json"))

        for defect_name, defect_entry in reloaded_defect_dict.items():
            assert defect_entry.name == default_dp.defect_dict[defect_name].name
            assert np.isclose(defect_entry.get_ediff(), default_dp.defect_dict[defect_name].get_ediff())
            assert np.allclose(
                defect_entry.sc_defect_frac_coords,
                default_dp.defect_dict[defect_name].sc_defect_frac_coords,
            )

        # integration test using parsed CdTe thermo and chempots for plotting:
        default_thermo = default_dp.get_defect_thermodynamics(
            bulk_dos=os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_prim_k181818_NKRED_2_vasprun.xml.gz"),
        )  # test providing bulk DOS
        assert isinstance(default_thermo.bulk_dos, FermiDos)
        assert np.isclose(default_thermo.bulk_dos.get_cbm_vbm()[1], 1.65, atol=1e-2)

        return default_thermo.plot(chempots=self.CdTe_chempots, limit="CdTe-Te")

    @custom_mpl_image_compare(filename="CdTe_example_defects_plot.png")
    def test_DefectsParser_CdTe_without_multiprocessing(self):
        # test same behaviour without multiprocessing:
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.CdTe_EXAMPLE_DIR,
            dielectric=9.13,
            processes=1,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            rtol=2,  # avoid dimer warning
        )
        self._check_default_CdTe_DefectsParser_outputs(dp, w)
        assert not any(
            "Defect v_Cd_0 has been detected to have dimer bonds" in str(warning.message) for warning in w
        )

        # integration test using parsed CdTe thermo and chempots for plotting:
        default_thermo = dp.get_defect_thermodynamics(chempots=self.CdTe_chempots)
        return default_thermo.plot(limit="CdTe-Te")

    @custom_mpl_image_compare(filename="CdTe_example_defects_plot.png")
    def test_DefectsParser_CdTe_filterwarnings(self):
        # check using filterwarnings works as expected:
        warnings.filterwarnings("ignore", "Multiple")
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.CdTe_EXAMPLE_DIR,
            dielectric=9.13,
        )
        self._check_default_CdTe_DefectsParser_outputs(dp, w, multiple_outcars_warning=False)
        warnings.filterwarnings("default", "Multiple")

        # integration test using parsed CdTe thermo and chempots for plotting:
        default_thermo = dp.get_defect_thermodynamics(chempots=self.CdTe_chempots)
        return default_thermo.plot(limit="CdTe-Te")

    @custom_mpl_image_compare(filename="CdTe_Te_Cd_+1_eigenvalue_plot.png")
    def test_DefectsParser_CdTe_no_dielectric_json(self):
        # test no dielectric and no JSON:
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.CdTe_EXAMPLE_DIR,
            json_filename=False,
        )
        assert any(
            "The dielectric constant (`dielectric`) is needed to compute finite-size charge "
            "corrections, but none was provided" in str(warn.message)
            for warn in w
        )
        check_DefectsParser(dp, skip_corrections=True)
        assert not os.path.exists(os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_defect_dict.json.gz"))

        bes, fig = dp.defect_dict["Te_Cd_+1"].get_eigenvalue_analysis(plot=True)
        assert bes.has_unoccupied_localized_state  # has in-gap hole polaron state
        assert not any(
            [bes.has_acceptor_phs, bes.has_donor_phs, bes.has_occupied_localized_state, bes.is_shallow]
        )

        return fig

    def test_DefectsParser_CdTe_custom_settings(self):
        # test custom settings:
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.CdTe_EXAMPLE_DIR,
            dielectric=[9.13, 9.13, 9.13],
            error_tolerance=0.01,
            skip_corrections=False,
            bulk_band_gap_vr=f"{self.CdTe_BULK_DATA_DIR}/vasprun.xml",
            processes=4,
            json_filename="test_pop.json",
        )
        assert any(
            all(
                i in str(warn.message)
                for i in [
                    "Estimated error in the Kumagai (eFNV) charge correction for certain defects",
                    "greater than the `error_tolerance` (= 0.010 eV):",
                    "Int_Te_3_2: 0.028 eV",
                    "You may want to check the accuracy",
                ]
            )
            for warn in w
        )  # correction warning
        assert os.path.exists(os.path.join(self.CdTe_EXAMPLE_DIR, "test_pop.json"))
        self._check_default_CdTe_DefectsParser_outputs(dp, w, test_attributes=False)  # same energies as
        # above

        # test changed attributes:
        assert dp.output_path == self.CdTe_EXAMPLE_DIR
        assert dp.dielectric == [9.13, 9.13, 9.13]
        assert dp.error_tolerance == 0.01
        assert isinstance(dp.bulk_band_gap_vr, Vasprun)
        assert dp.processes == 4
        assert dp.json_filename == "test_pop.json"

    @requires_api_key
    def test_bulk_gap_data_from_MP(self):
        """
        Test obtaining the bulk band gap & band edges from the Materials
        Project (MP) with ``use_MP`` / ``mpid`` (live MP queries).
        """
        parse_kwargs = {
            "defect_path": f"{self.CdTe_EXAMPLE_DIR}/v_Cd_0/vasp_ncl",  # neutral, no LOCPOT/OUTCAR; fast
            "bulk_path": self.CdTe_BULK_DATA_DIR,
            "parse_projected_eigen": False,  # just for fast testing, not recommended in general!
            "api_key": api_key,
        }
        metadata = DefectParser.from_paths(**parse_kwargs, use_MP=True).defect_entry.calculation_metadata
        assert metadata["mpid"] == "mp-406"  # zinc blende CdTe, structure-matched to the bulk supercell
        assert metadata["MP_gga_BScalc_data"]["direct"]  # ``get_band_gap()`` dict of MP band structure
        assert np.isclose(metadata["MP_gga_BScalc_data"]["energy"], metadata["band_gap"])
        assert np.isclose(metadata["cbm"] - metadata["vbm"], metadata["band_gap"])
        # MP GGA values (0.585 & 1.752 eV with MP database v2026.09.28), vs 1.499 & 1.647 eV for the
        # (HSE+SOC) bulk supercell:
        assert np.isclose(metadata["band_gap"], 0.585, atol=0.05)
        assert np.isclose(metadata["vbm"], 1.752, atol=0.05)

        # MP ID with no MP band structure -> reverts to bulk supercell values, with a warning:
        with warnings.catch_warnings(record=True) as w:
            dp = DefectParser.from_paths(**parse_kwargs, mpid="mp-0")
        metadata = dp.defect_entry.calculation_metadata
        assert any(
            "No Materials Project band structure could be obtained for MPID mp-0" in str(warn.message)
            for warn in w
        )
        assert metadata["mpid"] == "mp-0"
        assert metadata["MP_gga_BScalc_data"] is None
        assert np.isclose(metadata["band_gap"], 1.499, atol=1e-3)
        assert np.isclose(metadata["vbm"], 1.647, atol=1e-3)

    def test_DefectsParser_CdTe_unrecognised_subfolder(self):
        # test setting subfolder to unrecognised one:
        with pytest.raises(FileNotFoundError) as exc:
            DefectsParser(
                output_path=self.CdTe_EXAMPLE_DIR,
                subfolder="vasp_std",
            )
        assert (
            f"No files with any of ('vasprun.xml', 'vasprun.xml.gz') in names found under "
            f"{os.path.join(self.CdTe_EXAMPLE_DIR, 'CdTe_bulk')} (subfolder vasp_std). Please ensure "
            f"bulk supercell calculation files are present and/or specify `bulk_path` manually."
        ) in str(exc.value)

    def test_DefectsParser_CdTe_skip_corrections(self):
        # skip_corrections:
        dp, _w = _create_dp_and_capture_warnings(
            output_path=self.CdTe_EXAMPLE_DIR, skip_corrections=True, parse_projected_eigen=False
        )
        check_DefectsParser(dp, skip_corrections=True)

    def test_DefectsParser_CdTe_aniso_dielectric(self):
        # anisotropic dielectric
        fake_aniso_dielectric = [1, 2, 3]
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.CdTe_EXAMPLE_DIR,
            bulk_path="CdTe_bulk",
            dielectric=fake_aniso_dielectric,
        )
        assert not any(  # no correction warning now for Int_Te_3_2, as it's unstable here
            all(
                i in str(warn.message)
                for i in [
                    "Estimated error in the Kumagai (eFNV) charge correction for certain defects",
                    "greater than the `error_tolerance` (= 0.025 eV):",
                    "Int_Te_3_2: 0.205 eV",
                    "You may want to check the accuracy",
                ]
            )
            for warn in w
        )  # correction warning

        # no warning for the FNV-corrected (LOCPOT-only) v_Cd defects (anymore), as the full anisotropic
        # dielectric tensor is used:
        assert not any("anisotropic" in str(warn.message) for warn in w)
        for name in ["v_Cd_-2", "v_Cd_-1"]:
            assert list(dp.defect_dict[name].corrections) == ["freysoldt_charge_correction"]
            assert np.allclose(dp.defect_dict[name].calculation_metadata["dielectric"], np.diag([1, 2, 3]))

        check_DefectsParser(dp)

    def test_DefectsParser_CdTe_kpoints_mismatch(self):
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.CdTe_EXAMPLE_DIR,
            bulk_path=f"{data_dir}/CdTe",  # vasp_gam bulk vr here
            dielectric=9.13,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        )

        for i in [
            "Defects: ",  # multiple warnings here so best to do this way:
            "'Int_Te_3_1'",
            "'v_Cd_-2'",
            "'v_Cd_-1'",
            "'Te_Cd_+1'",
            "'Int_Te_3_2'",
            "'Int_Te_3_Unperturbed_1'",
            "each encountered the same warning:",
            "`LOCPOT` or `OUTCAR` files are missing from the defect or bulk folder. These are needed to",
            "and vasp_ncl defect subfolders)",
            "There are mismatching INCAR tags for (some of) your defect and bulk calculations",
            "There are mismatching KPOINTS for (some of) your defect and bulk calculations ",
            "Found the following differences:",
            "(in the format: (defect kpoints, bulk kpoints)):",
            (
                "Int_Te_3_1: [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, "
                "0.0, 0.0], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0], [0.5, 0.5, 0.5]], [[0.0, 0.0, 0.0]]]"
            ),
            "v_Cd_0: [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5],",
            "Int_Te_3_Unperturbed_1: [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5],",
            "In general, the same KPOINTS settings should be used",
        ]:
            print(i)
            assert any(i in str(warn.message) for warn in w)
        dp.get_defect_thermodynamics()  # test thermo generation works fine

    def test_DefectsParser_corrections_errors_warning(self):
        _dp, w = _create_dp_and_capture_warnings(
            output_path=self.CdTe_EXAMPLE_DIR,
            dielectric=9.13,
            error_tolerance=0.001,
        )  # low error tolerance to force warnings

        for i in [
            "Estimated error in the Freysoldt (FNV) ",
            "Estimated error in the Kumagai (eFNV) ",
            "charge correction for certain defects is greater than the `error_tolerance` (= 1.00e-03 eV):",
            "v_Cd_-2: 1.08e-02 eV",
            # "v_Cd_-1: 8.46e-03 eV",  # now not printed because not stable charge states
            "Int_Te_3_1: 3.79e-03 eV",
            "Te_Cd_+1: 4.24e-03 eV",
            # "Int_Te_3_Unperturbed_1: 4.91e-03 eV",  # now not printed because not stable charge states
            "Int_Te_3_2: 2.75e-02 eV",
            "You may want to check the accuracy of the corrections by",
            "(using `defect_entry.get_freysoldt_correction()` with `plot=True`)",
            "(using `defect_entry.get_kumagai_correction()` with `plot=True`)",
        ]:
            assert any(i in str(warn.message) for warn in w)  # correction errors warnings

    @custom_mpl_image_compare(filename="YTOS_example_defects_plot.png")
    def test_DefectsParser_YTOS_default_bulk(self):
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.YTOS_EXAMPLE_DIR,
            dielectric=self.ytos_dielectric,
            json_filename="YTOS_example_defect_dict.json",
        )  # for testing in test_thermodynamics.py
        assert not w
        check_DefectsParser(dp)

        # spot check some multiplicities:
        assert dp.defect_dict["F_O_1"].defect.multiplicity == 1  # O_D4h site
        assert np.allclose(dp.defect_dict["F_O_1"].defect.site.frac_coords, [0, 0, 0])
        assert dp.defect_dict["Int_F_-1"].defect.multiplicity == 2  # old C4v site (see comments below)

        thermo = dp.get_defect_thermodynamics()
        dumpfn(
            thermo, os.path.join(self.YTOS_EXAMPLE_DIR, "YTOS_example_thermo.json")
        )  # for test_plotting
        return thermo.plot()  # no chempots for YTOS formation energy plot test

    @custom_mpl_image_compare(filename="YTOS_example_defects_plot.png")
    def test_DefectsParser_YTOS_macOS_duplicated_OUTCAR(self):
        with open(f"{self.YTOS_EXAMPLE_DIR}/F_O_1/._OUTCAR", "w") as f:
            f.write("test pop")
        with open(f"{self.YTOS_EXAMPLE_DIR}/F_O_1/._vasprun.xml", "w") as f:
            f.write("test pop")
        with open(f"{self.YTOS_EXAMPLE_DIR}/F_O_1/._LOCPOT", "w") as f:
            f.write("test pop")
        with open(f"{self.YTOS_EXAMPLE_DIR}/F_O_1/.DS_Store", "w") as f:
            f.write("test pop")

        dp, w = _create_dp_and_capture_warnings(
            output_path=self.YTOS_EXAMPLE_DIR,
            dielectric=self.ytos_dielectric,
            json_filename="YTOS_example_defect_dict.json",
        )  # for testing in test_thermodynamics.py
        assert not w  # hidden files ignored
        check_DefectsParser(dp)
        thermo = dp.get_defect_thermodynamics()
        return thermo.plot()  # no chempots for YTOS formation energy plot test

    @custom_mpl_image_compare(filename="YTOS_example_defects_plot.png")
    def test_DefectsParser_YTOS_macOS_duplicated_bulk_OUTCAR(self):
        with open(f"{self.YTOS_EXAMPLE_DIR}/Bulk/._OUTCAR", "w") as f:
            f.write("test pop")
        with open(f"{self.YTOS_EXAMPLE_DIR}/Bulk/._vasprun.xml", "w") as f:
            f.write("test pop")
        with open(f"{self.YTOS_EXAMPLE_DIR}/Bulk/._LOCPOT", "w") as f:
            f.write("test pop")
        with open(f"{self.YTOS_EXAMPLE_DIR}/F_O_1/.DS_Store", "w") as f:
            f.write("test pop")
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.YTOS_EXAMPLE_DIR,
            dielectric=self.ytos_dielectric,
            json_filename="YTOS_example_defect_dict.json",
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        )  # for testing in test_thermodynamics.py
        assert not w  # hidden files ignored
        check_DefectsParser(dp)
        thermo = dp.get_defect_thermodynamics()
        return thermo.plot()  # no chempots for YTOS formation energy plot test

    @custom_mpl_image_compare(filename="YTOS_example_defects_plot.png")
    def test_DefectsParser_YTOS_explicit_bulk(self):
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.YTOS_EXAMPLE_DIR,
            bulk_path=os.path.join(self.YTOS_EXAMPLE_DIR, "Bulk"),
            dielectric=self.ytos_dielectric,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        )
        assert not w
        check_DefectsParser(dp)
        thermo = dp.get_defect_thermodynamics()
        return thermo.plot()  # no chempots for YTOS formation energy plot test

    def test_DefectsParser_no_defects_parsed_error(self):
        with pytest.raises(ValueError) as exc:
            DefectsParser(
                output_path=self.YTOS_EXAMPLE_DIR,
                subfolder="vasp_gam",
            )
        ytos_example_dir_path = os.path.abspath(self.YTOS_EXAMPLE_DIR)  # remove "tests/../" from path
        assert (
            f"No defect calculations in `output_path` '{ytos_example_dir_path}' were successfully parsed, "
            f"using `bulk_path`: {os.path.join(ytos_example_dir_path, 'Bulk')} and `subfolder`: "
            f"'vasp_gam'. Please check the correct defect/bulk paths and subfolder are being set, and "
            f"that the folder structure is as expected (see `DefectsParser` docstring)." in str(exc.value)
        )

    @custom_mpl_image_compare(filename="O_Se_example_defects_plot.png")
    def test_extrinsic_Sb2Se3(self):
        with pytest.raises(ValueError) as exc:
            DefectsParser(
                output_path=f"{self.Sb2Se3_DATA_DIR}/defect",
                dielectric=self.Sb2Se3_dielectric,
            )
        assert (  # bulk in separate folder so fails
            f"Could not determine bulk supercell calculation folder in "
            f"{os.path.join(self.Sb2Se3_DATA_DIR, 'defect')}, found 0 folders containing any of "
            f"('vasprun.xml', 'vasprun.xml.gz') in filenames (in subfolders) and 'bulk' in the "
            f"folder name. Please specify `bulk_path` manually." in str(exc.value)
        )

        Sb2Se3_O_dp, w = _create_dp_and_capture_warnings(
            output_path=f"{self.Sb2Se3_DATA_DIR}/defect",
            bulk_path=f"{self.Sb2Se3_DATA_DIR}/bulk",
            dielectric=self.Sb2Se3_dielectric,
            json_filename="Sb2Se3_O_example_defect_dict.json",
        )  # for testing in test_thermodynamics.py
        assert not w  # no warnings
        check_DefectsParser(Sb2Se3_O_dp)
        Sb2Se3_O_thermo = Sb2Se3_O_dp.get_defect_thermodynamics()
        dumpfn(
            Sb2Se3_O_thermo, os.path.join(self.Sb2Se3_DATA_DIR, "Sb2Se3_O_example_thermo.json")
        )  # for test_plotting

        # spot check:
        assert np.isclose(Sb2Se3_O_thermo.get_formation_energy("O_Se_Cs_Sb2.65_-2"), -1.81760, atol=1e-3)
        return Sb2Se3_O_thermo.plot(chempots={"O": -8.9052, "Se": -5})  # example chempots

    def test_extrinsic_Sb2Se3_parsing_with_single_defect_dir(self):
        Sb2Se3_O_dp, w = _create_dp_and_capture_warnings(
            output_path=f"{self.Sb2Se3_DATA_DIR}/defect/O_-2",
            bulk_path=f"{self.Sb2Se3_DATA_DIR}/bulk",
            dielectric=self.Sb2Se3_dielectric,
        )
        assert len(w) == 1  # only the charge correction error warning (29 meV, above 25 meV tolerance), as
        # O_Se_-2 is the only parsed charge state here (so taken to be stable in the gap):
        assert "O_Se_Cs_Sb2.65_-2: 0.029 eV" in str(w[0].message)
        check_DefectsParser(Sb2Se3_O_dp)
        Sb2Se3_O_thermo = Sb2Se3_O_dp.get_defect_thermodynamics()
        assert np.isclose(Sb2Se3_O_thermo.get_formation_energy("O_Se_Cs_Sb2.65_-2"), -1.81760, atol=1e-3)

        assert len(Sb2Se3_O_thermo.defect_entries) == 1  # only the one specified defect parsed

    def test_duplicate_folders_Sb2Se3(self):
        shutil.copytree(f"{self.Sb2Se3_DATA_DIR}/defect/O_2", f"{self.Sb2Se3_DATA_DIR}/defect/O_a_2")
        shutil.copytree(f"{self.Sb2Se3_DATA_DIR}/defect/O_2", f"{self.Sb2Se3_DATA_DIR}/defect/O_b_2")
        shutil.copytree(f"{self.Sb2Se3_DATA_DIR}/defect/O_2", f"{self.Sb2Se3_DATA_DIR}/defect/O_a_1")
        shutil.copytree(f"{self.Sb2Se3_DATA_DIR}/defect/O_1", f"{self.Sb2Se3_DATA_DIR}/defect/O_b_1")
        Sb2Se3_O_dp, w = _create_dp_and_capture_warnings(
            output_path=f"{self.Sb2Se3_DATA_DIR}/defect",
            bulk_path=f"{self.Sb2Se3_DATA_DIR}/bulk",
            dielectric=self.Sb2Se3_dielectric,
        )  # for testing in test_thermodynamics.py
        assert any(
            "The following parsed defect entries were found to be duplicates (matching defect "
            "supercell energies, to within 0.01 meV)" in str(warn.message)
            for warn in w
        )
        assert any(
            "[O_Se_Cs_Sb2.65_+2 (O_2), O_Se_Cs_Sb2.65_+2 (O_a_1), O_Se_Cs_Sb2.65_+2 (O_a_2), "
            "O_Se_Cs_Sb2.65_+2 (O_b_2)]\n[O_Se_Cs_Sb2.65_+1 (O_1), O_Se_Cs_Sb2.65_+1 (O_b_1)]"
            in str(warn.message)
            for warn in w
        )
        check_DefectsParser(Sb2Se3_O_dp)

    @custom_mpl_image_compare(filename="Sb2Si2Te6_v_Sb_-3_eFNV_plot_no_intralayer.png")
    def test_sb2si2te6_eFNV_and_periodicity_breaking_handling(self):
        """
        Test parsing Sb2Si2Te6 calculations.

        Periodicity-breaking supercell, but symmetry (and degeneracy etc)
        handled without issue due to local point symmetry functions.
        """
        dp, w = _create_dp_and_capture_warnings(
            self.Sb2Si2Te6_EXAMPLE_DIR,
            dielectric=self.Sb2Si2Te6_dielectric,
            json_filename="Sb2Si2Te6_example_defect_dict.json",  # testing in test_thermodynamics.py
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        )
        assert any(
            "Estimated error in the Kumagai (eFNV) charge correction for certain defects"
            in str(warning.message)
            for warning in w
        )  # collated warning
        assert all(
            "Estimated error in the Kumagai (eFNV) charge correction for defect"
            not in str(warning.message)
            for warning in w
        )  # no individual-level warning

        check_DefectsParser(dp)
        sb2si2te6_thermo = dp.get_defect_thermodynamics()
        with warnings.catch_warnings(record=True) as w:
            sb2si2te6_thermo.get_symmetries_and_degeneracies()
        _print_warning_info(w)
        dumpfn(sb2si2te6_thermo, os.path.join(self.Sb2Si2Te6_EXAMPLE_DIR, "Sb2Si2Te6_example_thermo.json"))
        assert not w  # Sb2Si2Te6 supercell breaks the host periodicity, but relaxed point symmetries
        # are determined fine (via local isometry analyses in ``point_symmetry_from_defect_entry``)
        assert sb2si2te6_thermo["v_Sb_-3"].calculation_metadata["relaxed point symmetry"] == "C3"
        assert "periodicity_breaking_supercell" not in sb2si2te6_thermo["v_Sb_-3"].calculation_metadata

        v_Sb_minus_3_ent = dp.defect_dict["v_Sb_-3"]
        with warnings.catch_warnings(record=True) as w:
            correction, fig = v_Sb_minus_3_ent.get_kumagai_correction(plot=True)
        assert any(
            "Estimated error in the Kumagai (eFNV) charge correction for defect v_Sb_-3 is 0.069 eV (i.e. "
            "which is greater than the `error_tolerance`: 0.025 eV)." in str(warn.message)
            for warn in w
        )
        assert np.isclose(correction.correction_energy, 1.0785, atol=1e-3)
        assert np.isclose(
            v_Sb_minus_3_ent.corrections_metadata.get("kumagai_charge_correction_error", 0),
            0.069,
            atol=1e-3,
        )

        with warnings.catch_warnings(record=True) as w:
            correction, fig = v_Sb_minus_3_ent.get_kumagai_correction(plot=True, defect_region_radius=8.75)
        assert not any("Estimated error" in str(warn.message) for warn in w)
        assert np.isclose(correction.correction_energy, 1.207, atol=1e-3)
        assert np.isclose(
            v_Sb_minus_3_ent.corrections_metadata.get("kumagai_charge_correction_error", 0),
            0.023,
            atol=1e-3,
        )

        # get indices of sites within 3 Å of the defect site when projected along the _a_ lattice vector
        # (inter-layer direction in our supercell)
        sites_within_3A = [
            i
            for i, site in enumerate(v_Sb_minus_3_ent.defect_supercell)
            if abs(site.frac_coords[0] - v_Sb_minus_3_ent.defect_supercell_site.frac_coords[0]) < 0.2
        ]
        with warnings.catch_warnings(record=True) as w:
            correction, fig = v_Sb_minus_3_ent.get_kumagai_correction(
                plot=True, excluded_indices=sites_within_3A
            )
        assert not any("Estimated error" in str(warn.message) for warn in w)
        assert np.isclose(correction.correction_energy, 1.236, atol=1e-3)
        assert np.isclose(
            v_Sb_minus_3_ent.corrections_metadata.get("kumagai_charge_correction_error", 0),
            0.017,
            atol=1e-3,
        )

        return fig

    @custom_mpl_image_compare(filename="neutral_v_O_plot.png")
    def test_V2O5_FNV(self):
        # only three inequivalent neutral V_O present
        dp, w = _create_dp_and_capture_warnings(
            self.V2O5_DATA_DIR,
            dielectric=[4.186, 19.33, 17.49],
            json_filename="V2O5_example_defect_dict.json",  # testing in test_thermodynamics.py
        )
        assert not w  # no warnings
        assert len(dp.defect_dict) == 3  # only three inequivalent neutral V_O present

        check_DefectsParser(dp)

        v2o5_chempots = loadfn(os.path.join(self.V2O5_DATA_DIR, "chempots.json"))
        v2o5_thermo = dp.get_defect_thermodynamics(chempots=v2o5_chempots)
        dumpfn(v2o5_thermo, os.path.join(self.V2O5_DATA_DIR, "V2O5_example_thermo.json"))

        with warnings.catch_warnings(record=True) as w:
            v2o5_thermo.get_symmetries_and_degeneracies()
        _print_warning_info(w)
        assert not w  # no warnings

        return v2o5_thermo.plot(limit="V2O5-O2")

    @custom_mpl_image_compare(filename="merged_renamed_v_O_plot.png")
    def test_V2O5_same_named_defects(self):
        shutil.copytree(self.V2O5_DATA_DIR, "V2O5_test")
        shutil.copytree("V2O5_test/v_O_1", "V2O5_test/unrecognised_4")
        shutil.copytree("V2O5_test/v_O_1", "V2O5_test/unrecognised_5")
        for i in os.listdir("V2O5_test"):
            if os.path.isdir(f"V2O5_test/{i}") and i.startswith("v_O"):
                shutil.move(f"V2O5_test/{i}", f"V2O5_test/unrecognised_{i[-1]}")
        # folders with only nested calculation outputs alongside (e.g. competing phases) are skipped:
        shutil.copytree("V2O5_test/V2O5_bulk", "V2O5_test/CompetingPhases/V2O5")

        dp, w = _create_dp_and_capture_warnings("V2O5_test", dielectric=[4.186, 19.33, 17.49])
        assert not any("Parsing failed" in str(warning.message) for warning in w)
        assert any(
            "The following parsed defect entries were found to be duplicates" in str(warning.message)
            for warning in w
        )
        assert any(
            "V_i-0.99-v_V-1.60-v_O-Cs_0 (unrecognised_1), V_i-0.99-v_V-1.60-v_O-Cs_0 (unrecognised_4), "
            "V_i-0.99-v_V-1.60-v_O-Cs_0 (unrecognised_5)" in str(warning.message)  # v_O w/displaced V
            for warning in w
        )
        assert len(dp.defect_dict) == 3  # only 3 defects, 2 duplicates warned and omitted
        check_DefectsParser(dp)
        thermo = dp.get_defect_thermodynamics()
        v2o5_chempots = loadfn(os.path.join(self.V2O5_DATA_DIR, "chempots.json"))
        thermo.chempots = v2o5_chempots

        print(thermo.get_symmetries_and_degeneracies())

        return thermo.plot(limit="V2O5-O2")

    @custom_mpl_image_compare(filename="SrTiO3_v_O.png")
    def test_SrTiO3_diff_ISYM_bulk_defect_and_concentration_funcs(self):
        """
        Test parsing SrTiO3 defect calculations, where a different ISYM was
        used for the bulk (= 3) compared to the defect (= 0) calculations, as
        well as the |DefectThermodynamics| concentration functions with various
        options.

        Previously this failed because the bulk/defect kpoints could not be
        properly compared.
        """
        # test previous parsing approach first:
        with warnings.catch_warnings(record=True) as w:
            _single_dp = DefectParser.from_paths(
                defect_path=f"{self.SrTiO3_DATA_DIR}/vac_O_2/vasp_std",
                bulk_path=f"{self.SrTiO3_DATA_DIR}/bulk_sp333",
                dielectric=6.33,
            )
        _print_warning_info(w)
        assert len(w) == 1
        assert all(
            i in str(w[0].message)
            for i in [
                "There are mismatching INCAR tags",
                "[('LASPH', True, False)]",
            ]
        )

        dp, w = _create_dp_and_capture_warnings(
            self.SrTiO3_DATA_DIR, dielectric=6.33, parse_projected_eigen=False
        )  # wrong dielectric from Kanta
        print(dp.defect_dict.keys())
        assert len(w) == 1
        assert all(
            i in str(w[0].message)
            for i in [
                "There are mismatching INCAR tags",
                "['vac_O_0', 'vac_O_1', 'vac_O_2']:\n[('LASPH', True, False)]",
            ]
        )

        assert len(dp.defect_dict) == 3
        check_DefectsParser(dp)

        # some hardcoded symmetry tests with default `symprec = 0.1` for relaxed structures; residual
        # structural noise here is ~0.1 Å so these sit near certification boundaries (e.g. ``spglib`` on
        # the vac_O_2 supercell gives Cs/C2v/D4h at symprec = 0.05/0.1/0.15):
        assert dp.defect_dict["vac_O_2"].calculation_metadata["relaxed point symmetry"] == "Cs"
        assert dp.defect_dict["vac_O_1"].calculation_metadata["relaxed point symmetry"] == "Cs"
        assert dp.defect_dict["vac_O_0"].calculation_metadata["relaxed point symmetry"] == "D4h"

        # cross-check the local isometry analysis against global spglib analysis (fine here as this
        # supercell is not periodicity-breaking) at a range of symprec values; the two agree at all symprec
        # values except the knife-edge symprec = 0.1 Å for vac_O_0/vac_O_2, where the residual distortions
        # sit right at tolerance and the methods' differing residual metrics land on different (sub)groups:
        expected_symms = {  # (local, global) for symprec = 0.05, 0.1, 0.15
            "vac_O_0": [("C2v", "C2v"), ("D4h", "C2v"), ("D4h", "D4h")],
            "vac_O_1": [("Cs", "Cs"), ("Cs", "Cs"), ("C2v", "C2v")],
            "vac_O_2": [("Cs", "Cs"), ("Cs", "C2v"), ("D4h", "D4h")],
        }
        for name, per_symprec_symms in expected_symms.items():
            entry = dp.defect_dict[name]
            for symprec, (local_symm, global_symm) in zip(
                [0.05, 0.1, 0.15], per_symprec_symms, strict=True
            ):
                print(
                    f"Checking local ({local_symm}) and global ({global_symm}) symmetries for {name} "
                    f"with {symprec=}"  # for debugging
                )
                assert point_symmetry_from_defect_entry(entry, symprec=symprec) == local_symm
                assert (
                    schoenflies_from_hermann(
                        get_sga(entry.defect_supercell, symprec=symprec).get_point_group_symbol()
                    )
                    == global_symm
                )

        thermo = dp.get_defect_thermodynamics()

        # hardcoded check of bulk_site_concentration property:
        sto_O_site_conc = 5.067520709900586e22
        for defect_entry in dp.defect_dict.values():  # oxygen site concentration
            assert np.isclose(defect_entry.bulk_site_concentration, sto_O_site_conc, rtol=1e-4)

        print(thermo.get_symmetries_and_degeneracies())  # for debugging

        conc_df = thermo.get_equilibrium_concentrations()  # no chempots or Fermi level
        print("conc_df", conc_df)  # for debugging
        srtio3_V_O_conc_lists = [  # with no chempots or Fermi level (so using Eg/2)
            ["5.068e-128", 9.742, "N/A", "33.33%"],  # +2  # "N/A" is placeholder here for per-site concs
            ["5.068e-128", 11.043, "N/A", "33.33%"],  # +1
            ["5.068e-128", 12.635, "N/A", "33.33%"],  # 0
        ]  # (in order of positive to negative, left to right on formation energy diagram)
        for i, (index, row) in enumerate(conc_df.iterrows()):
            print(i, index, row)
            assert list(row) == [srtio3_V_O_conc_lists[i][j] for j in [0, 1, 3]]  # skip "N/A" for per-site

        for kwargs in [{"per_site": True}, {"per_site": True, "skip_formatting": True}]:
            per_site_conc_df = thermo.get_equilibrium_concentrations(**kwargs)
            print("per_site_conc_df", per_site_conc_df)  # for debugging
            for i, (index, row) in enumerate(per_site_conc_df.iterrows()):
                print(i, index, row)
                assert isinstance(index[-1], int if kwargs.get("skip_formatting") else str)  # charge type?
                for j, (col_name, val) in enumerate(row.items()):
                    if col_name != "Concentration (per site)":  # per-site concentration
                        if isinstance(val, str):
                            assert val == srtio3_V_O_conc_lists[i][j]
                        else:
                            assert np.isclose(val, float(srtio3_V_O_conc_lists[i][j]))
                    elif kwargs.get("skip_formatting"):
                        assert np.isclose(val, float(srtio3_V_O_conc_lists[i][0]) / sto_O_site_conc)
                    else:
                        assert np.isclose(
                            float(val[:-2]), 100 * float(srtio3_V_O_conc_lists[i][0]) / sto_O_site_conc
                        )

        assert thermo.get_equilibrium_concentrations(per_charge=False).to_numpy().tolist() == [
            ["1.520e-127"]
        ]
        print(  # for debugging
            "per_charge_F conc_df:", thermo.get_equilibrium_concentrations(per_charge=False, per_site=True)
        )
        for skip_formatting in [True, False]:
            per_site_conc = (
                thermo.get_equilibrium_concentrations(
                    per_charge=False, per_site=True, skip_formatting=skip_formatting
                )["Concentration (per site)"]
                .to_numpy()
                .tolist()[0]
            )
            assert np.isclose(
                per_site_conc if skip_formatting else float(per_site_conc[:-2]),
                1.520e-27 / sto_O_site_conc * (1 if skip_formatting else 100),
                rtol=1e-3,
            )

        assert next(
            iter(
                thermo.get_equilibrium_concentrations(per_charge=False, fermi_level=1.710795)
                .to_numpy()
                .tolist()
            )
        ) == ["1.520e-127"]

        per_site_conc_df = thermo.get_equilibrium_concentrations(per_site=True, fermi_level=1.710795)
        print("per_site_conc_df", per_site_conc_df)  # for debugging
        custom_fermi_concs = ["1.000e-148 %", "1.000e-148 %", "1.000e-148 %"]
        for i, (index, row) in enumerate(per_site_conc_df.iterrows()):
            print(i, index, row)
            assert row["Concentration (per site)"] == custom_fermi_concs[i]

        # test get_fermi_level_and_concentrations
        fermi_level, e_conc, h_conc, conc_df = thermo.get_fermi_level_and_concentrations(
            bulk_dos=f"{self.SrTiO3_DATA_DIR}/bulk_sp333/vasprun.xml",
            annealing_temperature=300,
            per_charge=False,
        )
        print("conc_df", conc_df)  # for debugging
        assert np.isclose(fermi_level, 1.710795, rtol=1e-4)
        assert np.isclose(e_conc, h_conc, rtol=1e-4)  # same because defect concentration negligible
        # without chempots
        assert np.isclose(e_conc, 6.129e-7, rtol=1e-3)
        assert conc_df.to_numpy().tolist() == [["1.520e-127"]]
        assert conc_df.index[0] == "vac_O"
        assert conc_df.index.name == "Defect"

        fermi_level, e_conc, h_conc, conc_df = thermo.get_fermi_level_and_concentrations(
            bulk_dos=f"{self.SrTiO3_DATA_DIR}/bulk_sp333/vasprun.xml",
            annealing_temperature=300,
            skip_formatting=True,
        )
        print("quenched conc_df", conc_df)  # for debugging
        assert np.isclose(fermi_level, 1.710795, rtol=1e-4)
        assert np.isclose(e_conc, h_conc, rtol=1e-4)  # same because defect concentration negligible
        # without chempots
        assert np.isclose(e_conc, 6.129e-7, rtol=1e-3)
        quenched_conc_df_lists = [
            [5.067520711200816e-128, 9.822, "33.33%", 1.5202562133602447e-127],  # +2
            [5.067520711200816e-128, 11.083, "33.33%", 1.5202562133602447e-127],  # +1
            [5.067520711200816e-128, 12.635, "33.33%", 1.5202562133602447e-127],  # 0
        ]
        assert_df_rows_equal(conc_df, quenched_conc_df_lists)

        fermi_level, e_conc, h_conc, conc_df = thermo.get_fermi_level_and_concentrations(
            bulk_dos=f"{self.SrTiO3_DATA_DIR}/bulk_sp333/vasprun.xml",
            annealing_temperature=300,
            per_site=True,
        )
        print("per_site quenched conc_df", conc_df)  # for debugging
        assert np.isclose(fermi_level, 1.710795, rtol=1e-4)
        assert np.isclose(e_conc, h_conc, rtol=1e-4)  # same because defect concentration negligible
        # without chempots
        assert np.isclose(e_conc, 6.129e-7, rtol=1e-3)
        quenched_per_site_conc_df_lists = [
            ["5.068e-128", 9.822, "1.000e-148 %", "33.33%", "1.520e-127"],  # +2
            ["5.068e-128", 11.083, "1.000e-148 %", "33.33%", "1.520e-127"],  # +1
            ["5.068e-128", 12.635, "1.000e-148 %", "33.33%", "1.520e-127"],  # 0
        ]
        assert_df_rows_equal(conc_df, quenched_per_site_conc_df_lists)

        fermi_level, e_conc, h_conc, conc_df = thermo.get_fermi_level_and_concentrations(
            bulk_dos=f"{self.SrTiO3_DATA_DIR}/bulk_sp333/vasprun.xml",
            annealing_temperature=300,
            per_site=True,
            per_charge=False,
            skip_formatting=True,
        )
        print("per_site not per_charge quenched conc_df", conc_df)  # for debugging
        assert np.isclose(fermi_level, 1.710795, rtol=1e-4)
        assert np.isclose(e_conc, h_conc, rtol=1e-4)  # same because defect concentration negligible
        # without chempots
        assert np.isclose(e_conc, 6.129e-7, rtol=1e-3)
        assert conc_df.to_numpy().tolist()[0][-1] == 3e-150
        assert conc_df.index.to_numpy()[0] == "vac_O"
        assert conc_df.index.name == "Defect"

        return thermo.plot()

    @custom_mpl_image_compare(filename="ZnS_defects.png")
    def test_ZnS_non_diagonal_NKRED_mismatch(self):
        """
        Test parsing ZnS defect calculations, which were performed with a non-
        diagonal periodicity-breaking supercell, and with NKRED mismatch from
        defect and bulk supercells.
        """
        dp, w = _create_dp_and_capture_warnings(self.ZnS_DATA_DIR, dielectric=8.9)
        assert len(w) == 3
        assert all(
            any(i in str(warning.message) for warning in w)
            for i in [
                "Estimated error in the Kumagai (eFNV) charge correction for certain defects",
                "inter_26_Al_3: 0.033 eV",  # above the default 25 meV tolerance
                "There are mismatching INCAR tags",
                ":\n[('NKRED', 1, 2)]\nIn",
                "Defects vac_1_Zn_0 have been detected to have dimer bonds",
            ]
        )
        assert all(
            str(warning.message).count(":\n[('NKRED', 1, 2)]\nIn") in [0, 1] for warning in w
        )  # only warned once

        assert len(dp.defect_dict) == 17
        check_DefectsParser(dp)
        with warnings.catch_warnings(record=True) as w:
            thermo = dp.get_defect_thermodynamics()
        assert not w  # no warnings (e.g. for grouping defects by distance etc)

        # save thermo to JSON (used in ``test_thermodynamics`` etc.) before ``symprec`` mutation below
        thermo.dist_tol = 2.5  # merges Al interstitials together
        for defect_entry in thermo.defect_entries.values():  # remove eigenvalue_data/run_metadata for JSON
            defect_entry.calculation_metadata["eigenvalue_data"] = None
            defect_entry.calculation_metadata["run_metadata"] = None
        thermo.to_json(os.path.join(self.ZnS_DATA_DIR, "ZnS_thermo.json"))

        # the ZnS non-diagonal supercell breaks the host periodicity (and stenciling to a
        # periodicity-restored supercell is not possible either, as it is a different lattice definition
        # / supercell tiling), but relaxed point symmetries are determined fine via local isometry analyses
        # in ``point_symmetry_from_defect_entry`` (previously all gave C1, with global ``spglib``
        # analysis).
        # v_Zn is noisy/difficult to classify due to the very small supercell (~7.5 Å min-image distance),
        # so highly symprec-dependent.
        expected_symms = {  # symprec: (v_Zn Defect_Symms, vac/sub Defect_Symms, inter Defect_Symms)
            None: (  # ``None`` (cached parse-time symmetries) first -- later ``symprec`` calls mutate
                {"0": "C1", "-1": "C2v", "-2": "C2v"},
                {"C1", "C2v", "Cs", "Td"},
                {"C1", "C2v", "Cs", "Td"},
            ),
            0.15: (
                {"0": "Cs", "-1": "C2v", "-2": "Td"},
                {"C2v", "Cs", "Td"},
                {"C1", "Cs", "Td"},
            ),
            0.25: (
                {"0": "C2v", "-1": "C2v", "-2": "Td"},
                {"C2v", "C3v", "Td"},
                {"C1", "Cs", "Td"},
            ),
            0.5: (
                {"0": "C2v", "-1": "Td", "-2": "Td"},
                {"C2v", "C3v", "Td"},
                {"Cs", "Td"},
            ),
            1.0: (  # mush regime; only certifiable alongside "supercell too small" warnings (below)
                {"0": "D2d", "-1": "Td", "-2": "Td"},
                {"C1", "Cs", "D2d", "Td"},
                {"Cs", "Td"},
            ),
        }
        for symprec, (v_Zn, vac_sub_defect, inter_defect) in expected_symms.items():
            kwargs = {} if symprec is None else {"symprec": symprec}
            with warnings.catch_warnings(record=True) as w:
                symm_df = thermo.get_symmetries_and_degeneracies(**kwargs)
            print(symm_df)  # for debugging
            _print_warning_info(w)
            if symprec is None:  # no warnings with the default symprec (0.1)
                assert not w
            else:  # at symprec >= 0.15, (some) ZnS defects trigger the too-small-supercell warning (the
                # local cluster (radius 3.84 Å) cannot cover the first coordination shell while allowing
                # operation translations at the anchor-noise scale (2*symprec)):
                assert all("The supercell is too small" in str(warning.message) for warning in w)
            assert set(symm_df["Site_Symm"]) == {"Td", "C3v", "Cs", "C1"}

            vacancy_and_sub_rows = symm_df[
                np.array(["vac" in i for i in symm_df.index.get_level_values("Defect")])
                | np.array(["sub" in i for i in symm_df.index.get_level_values("Defect")])
            ]
            assert list(vacancy_and_sub_rows["Site_Symm"].unique()) == ["Td"]
            assert set(vacancy_and_sub_rows["Defect_Symm"]) == vac_sub_defect
            # all subgroups of the (Td) bulk site symmetry, with integer orientational degeneracies:
            assert all(
                float(g_orient).is_integer() and float(g_orient) >= 1.0  # >=1 for vacancy degeneracies
                for g_orient in vacancy_and_sub_rows["g_Orient"]
            )
            for q, defect_symm in v_Zn.items():
                assert symm_df.loc[("vac_1_Zn", q), "Defect_Symm"] == defect_symm

            interstitial_rows = symm_df[["inter" in i for i in symm_df.index.get_level_values("Defect")]]
            assert list(interstitial_rows["Site_Symm"].unique()) == ["C3v", "Cs", "C1"]
            assert set(interstitial_rows["Defect_Symm"]) == inter_defect
            # several Al interstitials migrate to (higher-symmetry) sites during relaxation
            # (-> orientational degeneracies mostly < 1; see ``get_orientational_degeneracy`` docstring):
            assert any(float(g) < 1.0 for g in interstitial_rows["g_Orient"])
            if symprec is None:  # inter_26_Al_+3: C3v -> C2v (symmetry lowering, g_Orient = 1.5)
                assert any(float(g) > 1.0 for g in interstitial_rows["g_Orient"])
            else:  # inter_26_Al_+1 is C1 -> C1 (g_Orient = 1.0 exactly), while others give C3v -> Td
                assert all(float(g) <= 1.0 for g in interstitial_rows["g_Orient"])

        return thermo.plot()  # saved (``dist_tol = 2.5``) state, as previously plotted here

    def test_solid_solution_oxi_state_handling(self):
        """
        Test parsing a defect in a large, complex solid solution supercell,
        which hangs with using ``pymatgen``'s oxi state methods (so is set as
        'undetermined' by ``doped``, as this property isn't necessary when
        parsing).
        """
        # no warning with no dielectric/OUTCARs, as is neutral
        dp, w = _create_dp_and_capture_warnings(self.SOLID_SOLUTION_DATA_DIR, parse_projected_eigen=False)
        assert not w
        assert len(dp.defect_dict) == 1
        check_DefectsParser(dp, skip_corrections=True)
        thermo = dp.get_defect_thermodynamics()

        with warnings.catch_warnings(record=True) as w:
            symm_df = thermo.get_symmetries_and_degeneracies()
        _print_warning_info(w)
        assert not w

        assert list(symm_df["Site_Symm"].unique()) == ["C1"]
        assert list(symm_df["Defect_Symm"].unique()) == ["C1"]
        assert list(symm_df["g_Orient"].unique()) == [1.0]
        assert list(symm_df["g_Spin"].unique()) == [2]

    @custom_mpl_image_compare(filename="CaO_v_Ca.png")
    def test_CaO_symmetry_determination(self):
        """
        Test parsing CaO defect calculations, and confirming the correct point
        group symmetries are being determined (previously failed with old
        relaxed symmetry determination scheme with old default of
        ``symprec=0.2``).
        """
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.CaO_DATA_DIR,
            skip_corrections=True,
        )
        assert not w
        assert len(dp.defect_dict) == 4
        check_DefectsParser(dp, skip_corrections=True)

        # v_Ca_+1 is an odd quartet state (S = 3/2, multiplicity = 4), and v_Ca_0 is a triplet states,
        # ISPIN = 2 calculations, manually checked. Looks like they could be band occupancies
        assert dp.defect_dict["v_Ca_+1"].degeneracy_factors["spin degeneracy"] == 4
        assert dp.defect_dict["v_Ca_0"].degeneracy_factors["spin degeneracy"] == 3

        # some hardcoded symmetry tests with default `symprec = 0.1` for relaxed structures:
        for name, vacancy_defect_entry in dp.defect_dict.items():
            print(
                name,
                vacancy_defect_entry.calculation_metadata["relaxed point symmetry"],
                vacancy_defect_entry.calculation_metadata["bulk site symmetry"],
            )
            assert vacancy_defect_entry.calculation_metadata["bulk site symmetry"] == "Oh"
        assert dp.defect_dict["v_Ca_+1"].calculation_metadata["relaxed point symmetry"] == "C2v"
        assert dp.defect_dict["v_Ca_0"].calculation_metadata["relaxed point symmetry"] == "C2v"
        assert dp.defect_dict["v_Ca_-1"].calculation_metadata["relaxed point symmetry"] == "C4v"
        assert dp.defect_dict["v_Ca_-2"].calculation_metadata["relaxed point symmetry"] == "Oh"

        thermo = dp.get_defect_thermodynamics()

        return thermo.plot()

    def test_BiOI_v_Bi_symmetry_determination(self):
        """
        Test parsing v_Bi_+1 from BiOI defect calculations, and confirming the
        correct point group symmetry of Cs is determined.
        """
        from doped.utils.symmetry import get_orientational_degeneracy

        # with default ``site_tol = 0.4``, v_Bi_+1 is parsed as a I_Bi + v_I complex (an I neighbour having
        # moved into the vacated Bi site; net v_Bi), with the same configurational degeneracy
        # (multiplicity x orientational degeneracy) as the v_Bi point defect (``site_tol=None``, below):
        dp, w = _create_dp_and_capture_warnings(output_path=self.BiOI_DATA_DIR, skip_corrections=True)
        assert not w
        check_DefectsParser(dp, skip_corrections=True)
        v_Bi_complex = dp.defect_dict["v_Bi_+1"]
        assert isinstance(v_Bi_complex.defect, DefectComplex)
        assert v_Bi_complex.defect.name == "I_Bi-v_I"
        assert v_Bi_complex.defect.net_name == "v_Bi"
        assert v_Bi_complex.calculation_metadata["bulk site symmetry"] == "Cs"
        assert v_Bi_complex.calculation_metadata["relaxed point symmetry"] == "Cs"
        assert v_Bi_complex.defect.multiplicity * get_orientational_degeneracy(v_Bi_complex) == 8

        dp, w = _create_dp_and_capture_warnings(
            output_path=self.BiOI_DATA_DIR, skip_corrections=True, site_tol=None
        )
        assert not w
        assert len(dp.defect_dict) == 1
        check_DefectsParser(dp, skip_corrections=True)

        # some hardcoded symmetry tests with default `symprec = 0.1` for relaxed structures:
        assert dp.defect_dict["v_Bi_+1"].calculation_metadata["bulk site symmetry"] == "C4v"
        assert dp.defect_dict["v_Bi_+1"].calculation_metadata["relaxed point symmetry"] == "Cs"
        assert (
            dp.defect_dict["v_Bi_+1"].defect.multiplicity
            * get_orientational_degeneracy(dp.defect_dict["v_Bi_+1"])
            == 8
        )  # same configurational degeneracy as for the complex description above

        # ``site_tol`` is passed through to defect site determination in the structure-based functions:
        v_Bi_point = dp.defect_dict["v_Bi_+1"]
        defect_sc, bulk_sc = v_Bi_point.defect_supercell, v_Bi_point.bulk_supercell
        assert point_symmetry_from_structure(defect_sc, bulk_sc, relaxed=False) == "Cs"  # I_Bi-v_I
        assert point_symmetry_from_structure(defect_sc, bulk_sc, relaxed=False, site_tol=None) == "C4v"
        cluster_centres = [
            local_point_symmetry(defect_sc, bulk_sc, site_tol=site_tol)[2]["cluster_centre_cart"]
            for site_tol in [0.4, None]
        ]
        assert not np.allclose(*cluster_centres)  # complex vs v_Bi site

        # and stored in ``calculation_metadata``, to be reused when re-parsing defect site info (rather
        # than defaulting to 0.4 for complexes, which would give I_Bi-v_I here):
        assert v_Bi_complex.calculation_metadata["site_tol"] == 0.4
        assert v_Bi_point.calculation_metadata["site_tol"] is None
        entry = template_defect_entry_from_structures(
            defect_sc, bulk_sc, site_tol=0.2, oxi_state="Undetermined", multiplicity=1
        )
        assert entry.defect.name == "I_i-v_Bi-v_I"
        assert entry.calculation_metadata["site_tol"] == 0.2
        _update_defect_entry_structure_metadata(
            entry, overwrite=True, oxi_state="Undetermined", multiplicity=1
        )
        assert entry.defect.name == "I_i-v_Bi-v_I"

        # test setting symprec during parsing
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.BiOI_DATA_DIR,
            skip_corrections=True,
            symprec=0.01,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            site_tol=None,
        )
        assert not w
        assert len(dp.defect_dict) == 1
        check_DefectsParser(dp, skip_corrections=True)

        # some hardcoded symmetry tests, with symprec = 0.01 Å set in parsing above:
        # (the local isometry analysis certifies the Cs mirror even at symprec = 0.01 here; the mirror
        # mapping residual is ~0.008 Å, well-separated from the next-best candidate ops at ~0.28 Å)
        assert dp.defect_dict["v_Bi_+1"].calculation_metadata["bulk site symmetry"] == "C4v"
        assert dp.defect_dict["v_Bi_+1"].calculation_metadata["relaxed point symmetry"] == "Cs"

        assert get_orientational_degeneracy(dp.defect_dict["v_Bi_+1"]) == 4.0
        assert get_orientational_degeneracy(dp.defect_dict["v_Bi_+1"], symprec=0.005) == 8.0

    def test_shallow_defect_correction_warning_skipping(self):
        """
        Warnings about charge correction errors are skipped if the defects are
        not stable for any Fermi level in the gap (tested above in
        ``test_DefectsParser_corrections_errors_warning``) or if the defect is
        detected to be shallow (via ``pydefect`` eigenvalue analysis) and have
        a Fermi level stability region smaller than a given tolerance (given by
        the ``"shallow_charge_stability_tolerance"`` kwarg if set, otherwise
        the minimum of ``error_tolerance`` or 10% of the band gap value).

        This function tests the latter case.
        """

        def _check_shallow_O_Se_dp_w(dp, w, correction_warning=False, outcar_vr_mismatch=True):
            assert any("There are mismatching INCAR tags" in str(warn.message) for warn in w)
            assert any("('NKRED', 2, 1)" in str(warn.message) for warn in w)
            if outcar_vr_mismatch:  # warning about our artificially shifted vasprun energy:
                assert any(
                    f"{os.path.join('sub_1_O_on_Se_1', 'vasp_std')}:\nThe total energies of the "
                    "provided (bulk) `OUTCAR` "
                    "(-381.559 eV), used to obtain the atomic core potentials for the eFNV correction, "
                    "and the `vasprun.xml` (-381.729eV, -363.622 eV; final energy & last electronic step "
                    "energy), used for" in str(warn.message)
                    for warn in w
                )
            # no charge correction warning by default, as charge correction error is only 6.72 meV here:
            assert any("Estimated error" in str(warn.message) for warn in w) == correction_warning
            assert (
                any("sub_1_O_on_Se_1: 6.72e-03 eV" in str(warn.message) for warn in w)
                == correction_warning
            )
            assert len(dp.defect_dict) == 2
            check_DefectsParser(dp)

        # Note that we have artificially modified the energy of ``sub_1_O_on_Se_1`` to be 0.17 eV lower,
        # so that it is found to be (just about) stable in the band gap for the purposes of this test
        dp, w = _create_dp_and_capture_warnings(
            output_path=self.shallow_O_Se_DATA_DIR, dielectric=self.Se_dielectric
        )

        _check_shallow_O_Se_dp_w(dp, w, correction_warning=False)
        thermo = dp.get_defect_thermodynamics()
        assert np.isclose(
            next(iter(thermo.transition_level_map["sub_1_O_on_Se"].keys())),
            0.00367,
            atol=1e-4,
        )
        assert np.isclose(
            thermo._get_in_gap_fermi_level_stability_window("sub_1_O_on_Se_1"),
            0.00367,
            atol=1e-4,
        )
        assert np.isclose(
            dp.defect_dict["sub_1_O_on_Se_1"].corrections_metadata["kumagai_charge_correction_error"],
            0.00672,
            atol=1e-4,
        )

        dp, w = _create_dp_and_capture_warnings(
            # error above tol but shallow with smaller stability window, no warning
            output_path=self.shallow_O_Se_DATA_DIR,
            dielectric=self.Se_dielectric,
            error_tolerance=0.005,
        )
        _check_shallow_O_Se_dp_w(dp, w, correction_warning=False)

        # an explicit ``shallow_charge_stability_tolerance=None`` uses the default tolerance:
        _result, _stdout, w = _run_func_and_capture_stdout_warnings(
            _handle_charge_correction_errors,
            dp.defect_dict,
            0.005,
            shallow_charge_stability_tolerance=None,
        )
        assert not any("Estimated error" in str(warn.message) for warn in w)

        dp, w = _create_dp_and_capture_warnings(
            # error above tol, shallow but with larger stability window, warning
            output_path=self.shallow_O_Se_DATA_DIR,
            dielectric=self.Se_dielectric,
            error_tolerance=0.003,
        )
        _check_shallow_O_Se_dp_w(dp, w, correction_warning=True)

        dp, w = _create_dp_and_capture_warnings(
            # error > tol, shallow w/larger stability window, but `shallow_charge_stability_tolerance` set
            output_path=self.shallow_O_Se_DATA_DIR,
            dielectric=self.Se_dielectric,
            error_tolerance=0.003,
            shallow_charge_stability_tolerance=0.01,
        )
        _check_shallow_O_Se_dp_w(dp, w, correction_warning=False)

        # test parsing an incomplete vasprun and OUTCAR:
        vr_path = f"{self.shallow_O_Se_DATA_DIR}/sub_1_O_on_Se_1/vasp_std/vasprun.xml.gz"
        outcar_path = f"{self.shallow_O_Se_DATA_DIR}/sub_1_O_on_Se_1/vasp_std/OUTCAR.gz"
        with gzip.open(vr_path, "rt") as f:
            vr_lines = f.readlines()
        with gzip.open(outcar_path, "rt") as f:
            outcar_lines = f.readlines()

        shutil.move(vr_path, f"{vr_path}.bak")
        shutil.move(outcar_path, f"{outcar_path}.bak")
        with open(vr_path.strip(".gz"), "w") as out_file:
            out_file.writelines(vr_lines[:-2000])  # remove last 2000 lines
        with open(outcar_path.strip(".gz"), "w") as out_file:
            out_file.writelines(outcar_lines[:-500])

        dp, w = _create_dp_and_capture_warnings(
            output_path=self.shallow_O_Se_DATA_DIR,
            dielectric=self.Se_dielectric,
        )  # here the deletion of the last ionic step energy (which was artificially modified) means we
        # no longer have OUTCAR/vasprun.xml energy mismatch:
        _check_shallow_O_Se_dp_w(dp, w, correction_warning=False, outcar_vr_mismatch=False)

    def test_auto_charge_determination(self):
        """
        Test that the defect charge is correctly auto-determined.
        """
        defect_path = f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl"
        # test warning when specifying the wrong charge:
        with warnings.catch_warnings(record=True) as w:
            parsed_v_cd_m1 = DefectParser.from_paths(
                defect_path=defect_path,
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=self.CdTe_dielectric,
                charge_state=-1,
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            ).defect_entry
            assert len(w) == 1
            assert issubclass(w[-1].category, UserWarning)
            assert (
                "Auto-determined system charge q=-2 does not match specified charge q=-1. Will continue "
                "with specified charge_state, but beware!" in str(w[-1].message)
            )
            assert np.isclose(
                parsed_v_cd_m1.corrections["freysoldt_charge_correction"], 0.261, atol=1e-3
            )  # slightly higher atol, due to LOCPOT sub-sampling for file compression on repo

        # test YTOS, has trickier POTCAR symbols with  Y_sv, Ti, S, O
        ytos_F_O_1 = DefectParser.from_paths(  # with corrections this time
            f"{self.YTOS_EXAMPLE_DIR}/F_O_1",
            f"{self.YTOS_EXAMPLE_DIR}/Bulk",
            dielectric=self.ytos_dielectric,
        ).defect_entry
        ytos_F_O_1_explicit = DefectParser.from_paths(  # with corrections this time
            f"{self.YTOS_EXAMPLE_DIR}/F_O_1",
            f"{self.YTOS_EXAMPLE_DIR}/Bulk",
            dielectric=self.ytos_dielectric,
            charge_state=1,
        ).defect_entry
        assert ytos_F_O_1.charge_state == ytos_F_O_1_explicit.charge_state == 1
        assert ytos_F_O_1.get_ediff() == ytos_F_O_1_explicit.get_ediff()
        assert np.isclose(ytos_F_O_1.get_ediff(), 0.03898741707598674, atol=1e-3)  # corrected energy
        correction_dict = {
            "kumagai_charge_correction": 0.12422159707606019,
        }
        for correction_name, correction_energy in correction_dict.items():
            assert np.isclose(ytos_F_O_1.corrections[correction_name], correction_energy, atol=1e-3)
        # assert auto-determined interstitial site is correct
        assert np.isclose(
            ytos_F_O_1.defect_supercell_site.distance_and_image_from_frac_coords([0, 0, 0])[0],
            0.0,
            atol=1e-2,
        )

    def test_auto_charge_correction_behaviour(self):
        """
        Test skipping of charge corrections and warnings.

        Here we have mixed and matched `DefectParser.from_paths` and
        `DefectParser.from_paths()` as the results should be the same.

        Note that we have manually edited the LOCPOTs in the examples
        folders to reduce space, using the following code:

        .. code-block:: python

            from pymatgen.io.vasp.outputs import Locpot
            import numpy as np

            filename = "..."
            locpot = Locpot.from_file(filename)
            locpot.is_spin_polarized = False

            def blockwise_average_ND(a, factors):
                # from https://stackoverflow.com/questions/37532184/
                # downsize-3d-matrix-by-averaging-in-numpy-or-alike/73078468#73078468
                # `a` is the N-dim input array
                # `factors` is the blocksize on which averaging is to be performed

                factors = np.asanyarray(factors)
                sh = np.column_stack([a.shape//factors, factors]).ravel()
                b = a.reshape(sh).mean(tuple(range(1, 2*a.ndim, 2)))

                return b

            locpot.data["total"] = blockwise_average_ND(locpot.data["total"], [2, 2, 2])
            locpot.dim = [locpot.dim[0] // 2, locpot.dim[1] // 2, locpot.dim[2] // 2]
            locpot.write_file(filename)
        """
        defect_path = f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl"
        fake_aniso_dielectric = [1, 2, 3]

        with warnings.catch_warnings(record=True) as w:
            parsed_v_cd_m2_fake_aniso_dp = DefectParser.from_paths(
                defect_path=defect_path,
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=fake_aniso_dielectric,
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            )
        _print_warning_info(w)  # for debugging
        assert not w  # no warning for FNV with anisotropic dielectric, as now treated with full tensor
        assert all(
            i in parsed_v_cd_m2_fake_aniso_dp.__repr__()
            for i in [
                "doped DefectParser for bulk composition CdTe. ",
                "Available attributes",
                "defect_entry",
                "error_tolerance",
                "Available methods",
                "load_eFNV_data",
            ]
        )
        parsed_v_cd_m2_fake_aniso = parsed_v_cd_m2_fake_aniso_dp.defect_entry

        assert np.isclose(
            parsed_v_cd_m2_fake_aniso.get_ediff() - sum(parsed_v_cd_m2_fake_aniso.corrections.values()),
            7.661,
            atol=3e-3,
        )  # uncorrected energy
        assert np.isclose(parsed_v_cd_m2_fake_aniso.get_ediff(), 9.715065068737744, atol=1e-3)

        # test no warnings when skip_corrections is True
        with warnings.catch_warnings(record=True) as w:
            parsed_v_cd_m2_fake_aniso = DefectParser.from_paths(
                defect_path=defect_path,
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=fake_aniso_dielectric,
                skip_corrections=True,
                charge_state=-2,
            ).defect_entry
            assert len(w) == 0

        assert np.isclose(
            parsed_v_cd_m2_fake_aniso.get_ediff() - sum(parsed_v_cd_m2_fake_aniso.corrections.values()),
            7.661,
            atol=3e-3,
        )  # uncorrected energy
        assert np.isclose(parsed_v_cd_m2_fake_aniso.get_ediff(), 7.661, atol=1e-3)
        assert parsed_v_cd_m2_fake_aniso.corrections == {}

        # test fake anisotropic dielectric with Int_Te_3_2, which has multiple OUTCARs:
        with warnings.catch_warnings(record=True) as w:
            parsed_int_Te_2_fake_aniso = DefectParser.from_paths(
                defect_path=f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=fake_aniso_dielectric,
                charge_state=2,  # test manually specifying charge state
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            ).defect_entry
            assert (
                f"Multiple `OUTCAR` files found in defect directory: "
                f"{os.path.join(self.CdTe_EXAMPLE_DIR, 'Int_Te_3_2', 'vasp_ncl')}. Using OUTCAR.gz to "
                f"parse core levels and compute the Kumagai (eFNV) image charge correction."
                in str(w[0].message)
            )
            assert (
                f"Estimated error in the Kumagai (eFNV) charge correction for defect "
                f"{parsed_int_Te_2_fake_aniso.name} is 0.246 eV (i.e. which is greater than the "
                f"`error_tolerance`: 0.025 eV). You may want to check the accuracy of the correction "
                f"by plotting the site potential differences (using "
                f"`defect_entry.get_kumagai_correction()` with `plot=True`). Large errors are often due "
                f"to unstable or shallow defect charge states (which can't be accurately modelled with "
                f"the supercell approach; see "
                f"https://doped.readthedocs.io/en/latest/Tips.html#perturbed-host-states-shallow-defects"
                f"). Note that this estimated error is a lower bound, from the sampling noise in the "
                f"potential alignment. If this error is not acceptable, you may need to use a larger "
                f"supercell for more accurate energies." in str(w[1].message)
            )

        assert np.isclose(
            parsed_int_Te_2_fake_aniso.get_ediff() - sum(parsed_int_Te_2_fake_aniso.corrections.values()),
            -7.105,
            atol=3e-3,
        )  # uncorrected energy
        # Int_Te_3_2 is parsed as a Cd_i-Te_i-v_Cd complex with the default ``site_tol``, so the eFNV
        # model charge is split over the constituents (v_Cd 0, Cd_i +2, Te_i 0) by default (-5.0034 eV
        # with a single point charge at the complex centroid, and -4.9912 eV with an error of 0.157 eV for
        # the Te_i point defect, with ``site_tol=None``); differences greatly exaggerated by this weak
        # screening (ε):
        assert np.isclose(parsed_int_Te_2_fake_aniso.get_ediff(), -4.9079, atol=1e-3)

        # test isotropic dielectric but only OUTCAR present:
        with warnings.catch_warnings(record=True) as w:
            parsed_int_Te_2 = DefectParser.from_paths(
                defect_path=f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=self.CdTe_dielectric,
                charge_state=2,
            ).defect_entry
        # multiple OUTCARs present -> warning, and the estimated eFNV error with the charge split over the
        # complex constituents (default) is just above the default tolerance (0.014 eV with a single point
        # charge at the complex centroid):
        assert len(w) == 2
        assert "Multiple `OUTCAR` files found in defect directory" in str(w[0].message)
        assert "charge correction for defect Int_Te_3_2 is 0.028 eV" in str(w[1].message)
        assert np.isclose(parsed_int_Te_2.get_ediff(), -6.2084, atol=1e-3)  # complex; see above

        # test warning when only OUTCAR present but no core level info (ICORELEVEL != 0)
        shutil.move(
            f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl/OUTCAR.gz",
            f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl/hidden_otcr.gz",
        )

        with warnings.catch_warnings(record=True) as w:
            parsed_int_Te_2_fake_aniso = self._check_no_icorelevel_warning_int_te(
                fake_aniso_dielectric,
                w,
                1,
                "-> Only the point charge term of the charge correction will be applied for this defect.",
            )
        assert np.isclose(
            parsed_int_Te_2_fake_aniso.get_ediff() - sum(parsed_int_Te_2_fake_aniso.corrections.values()),
            -7.105,
            atol=3e-3,
        )  # uncorrected energy
        # with the point charge term of the correction only:
        assert np.isclose(parsed_int_Te_2_fake_aniso.get_ediff(), -3.963, atol=1e-3)
        metadata = parsed_int_Te_2_fake_aniso.corrections_metadata["kumagai_charge_correction"]
        assert metadata["point_charge_only"]

        # test FNV fallback (with no warning about the OUTCAR, as for an isotropic dielectric) when no core
        # level info in OUTCAR (ICORELEVEL != 0), but LOCPOT files present, with anisotropic dielectric:
        shutil.copyfile(
            f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl/LOCPOT.gz",
            f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl/LOCPOT.gz",
        )

        with warnings.catch_warnings(record=True) as w:
            parsed_int_Te_2_fake_aniso = DefectParser.from_paths(
                defect_path=f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=fake_aniso_dielectric,
                charge_state=2,
                site_tol=None,  # Te_i point defect; as a Cd_i-Te_i-v_Cd complex (default ``site_tol``) the
                # complex centroid is used, giving -5.5285 eV with an FNV error (0.041 eV) below tolerance
            ).defect_entry
        _print_warning_info(w)
        assert len(w) == 1
        assert "Estimated error in the Freysoldt (FNV) charge correction" in str(w[0].message)
        assert list(parsed_int_Te_2_fake_aniso.corrections) == ["freysoldt_charge_correction"]

        assert np.isclose(
            parsed_int_Te_2_fake_aniso.get_ediff() - sum(parsed_int_Te_2_fake_aniso.corrections.values()),
            -7.105,
            atol=3e-3,
        )  # uncorrected energy
        assert np.isclose(parsed_int_Te_2_fake_aniso.get_ediff(), -5.4409, atol=2e-2)

        if_present_rm(f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl/LOCPOT.gz")

        # rename files back to original:
        shutil.move(
            f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl/hidden_otcr.gz",
            f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl/OUTCAR.gz",
        )

        # test warning when no OUTCAR or LOCPOT file found:
        defect_path = f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl"
        shutil.move(
            f"{defect_path}/LOCPOT.gz",
            f"{defect_path}/hidden_lcpt.gz",
        )
        with warnings.catch_warnings(record=True) as w:
            parsed_v_cd_m2 = DefectParser.from_paths(
                defect_path=defect_path,
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=self.CdTe_dielectric,
            ).defect_entry
            assert len(w) == 1
            assert all(issubclass(warning.category, UserWarning) for warning in w)
            assert (
                "`LOCPOT` or `OUTCAR` files are missing from the defect or bulk folder. These are needed "
                "to compute the potential alignment term of the finite-size charge corrections, so only "
                "the point charge term will be applied for this defect" in str(w[0].message)
            )

        assert parsed_v_cd_m2.charge_state == -2
        assert np.isclose(
            parsed_v_cd_m2.get_ediff() - sum(parsed_v_cd_m2.corrections.values()), 7.661, atol=3e-3
        )  # uncorrected energy
        assert np.isclose(parsed_v_cd_m2.get_ediff(), 8.345, atol=1e-3)  # with point charge term only:
        assert np.isclose(parsed_v_cd_m2.corrections["kumagai_charge_correction"], 0.684, atol=1e-3)
        assert parsed_v_cd_m2.corrections_metadata["kumagai_charge_correction"]["point_charge_only"]

        # move LOCPOT back to original:
        shutil.move(f"{defect_path}/hidden_lcpt.gz", f"{defect_path}/LOCPOT.gz")

        # test no warning when no OUTCAR or LOCPOT file found, but charge is zero:
        defect_path = f"{self.CdTe_EXAMPLE_DIR}/v_Cd_0/vasp_ncl"  # no LOCPOT/OUTCAR

        with warnings.catch_warnings(record=True) as w:
            parsed_v_cd_0 = DefectParser.from_paths(
                defect_path=defect_path,
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=self.CdTe_dielectric,
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            ).defect_entry
            assert len(w) == 0

        assert np.isclose(
            parsed_v_cd_0.get_ediff() - sum(parsed_v_cd_0.corrections.values()), 4.166, atol=3e-3
        )  # uncorrected energy
        assert np.isclose(parsed_v_cd_0.get_ediff(), 4.166, atol=1e-3)

    def _check_no_icorelevel_warning_int_te(self, dielectric, warnings, num_warnings, action):
        print(
            f"Running _check_no_icorelevel_warning_int_te with dielectric {dielectric}, expecting "
            f"{num_warnings} warnings and action: {action}"
        )  # for debugging
        result = DefectParser.from_paths(
            defect_path=f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl",
            bulk_path=self.CdTe_BULK_DATA_DIR,
            dielectric=dielectric,
            charge_state=2,
        ).defect_entry
        _print_warning_info(warnings)
        assert len(warnings) == num_warnings
        assert all(issubclass(warning.category, UserWarning) for warning in warnings)
        assert (
            f"in the defect or bulk folder were unable to be parsed, giving the following error message:\n"
            f"Unable to parse atomic core potentials from defect `OUTCAR` at "
            f"{os.path.join(self.CdTe_EXAMPLE_DIR, 'Int_Te_3_2', 'vasp_ncl', 'OUTCAR_no_core_levels.gz')}"
            f". This can happen if `ICORELEVEL` was not set to 0 (= default) in the `INCAR`, the "
            f"calculation was finished prematurely with a `STOPCAR`, or the calculation crashed. The "
            f"Kumagai (eFNV) charge correction cannot be computed without this data!\n{action}"
            in str(warnings[0].message)
        )

        return result

    def _parse_Int_Te_3_2_and_count_warnings(self, fake_aniso_dielectric, w, num_warnings):
        print(
            f"Running _parse_Int_Te_3_2_and_count_warnings with dielectric {fake_aniso_dielectric}, "
            f"expecting {num_warnings} warnings"
        )  # for debugging
        DefectParser.from_paths(
            defect_path=f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl",
            bulk_path=self.CdTe_BULK_DATA_DIR,
            dielectric=fake_aniso_dielectric,
            charge_state=2,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        )
        _print_warning_info(w)
        assert len(w) == num_warnings
        assert all(issubclass(warning.category, UserWarning) for warning in w)

    def test_multiple_outcars(self):
        shutil.copyfile(
            f"{self.CdTe_BULK_DATA_DIR}/OUTCAR.gz",
            f"{self.CdTe_BULK_DATA_DIR}/another_OUTCAR.gz",
        )
        fake_aniso_dielectric = [1, 2, 3]
        with warnings.catch_warnings(record=True) as w:
            self._parse_Int_Te_3_2_and_count_warnings(fake_aniso_dielectric, w, 3)
            assert (
                f"Multiple `OUTCAR` files found in bulk directory: {self.CdTe_BULK_DATA_DIR}. Using "
                f"OUTCAR.gz to parse core levels and compute the Kumagai (eFNV) image charge "
                f"correction." in str(w[0].message)
            )
            assert (
                f"Multiple `OUTCAR` files found in defect directory: "
                f"{os.path.join(self.CdTe_EXAMPLE_DIR, 'Int_Te_3_2', 'vasp_ncl')}. Using "
                f"OUTCAR.gz to parse core levels and compute the Kumagai (eFNV) image charge "
                f"correction." in str(w[1].message)
            )
            # other warnings is charge correction error warning, already tested

        with warnings.catch_warnings(record=True) as w:
            self._parse_Int_Te_3_2_and_count_warnings(fake_aniso_dielectric, w, 3)

    def test_multiple_locpots(self):
        defect_path = os.path.join(self.CdTe_EXAMPLE_DIR, "v_Cd_-2", "vasp_ncl")

        shutil.copyfile(f"{defect_path}/LOCPOT.gz", f"{defect_path}/another_LOCPOT.gz")
        shutil.copyfile(
            f"{self.CdTe_BULK_DATA_DIR}/LOCPOT.gz",
            f"{self.CdTe_BULK_DATA_DIR}/another_LOCPOT.gz",
        )

        with warnings.catch_warnings(record=True) as w:
            DefectParser.from_paths(
                defect_path=defect_path,
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=self.CdTe_dielectric,
                charge_state=-2,
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            )
            assert len(w) == 2  # multiple LOCPOTs (both defect and bulk)
            assert all(issubclass(warning.category, UserWarning) for warning in w)
            assert (
                f"Multiple `LOCPOT` files found in bulk directory: {self.CdTe_BULK_DATA_DIR}. Using "
                f"LOCPOT.gz to parse the electrostatic potential and compute the Freysoldt (FNV) charge "
                f"correction." in str(w[0].message)
            )
            assert (
                f"Multiple `LOCPOT` files found in defect directory: {defect_path}. Using LOCPOT.gz to "
                f"parse the electrostatic potential and compute the Freysoldt (FNV) charge correction."
                in str(w[1].message)
            )

    def test_multiple_vaspruns(self):
        defect_path = os.path.join(self.CdTe_EXAMPLE_DIR, "v_Cd_-2", "vasp_ncl")

        shutil.copyfile(f"{defect_path}/vasprun.xml.gz", f"{defect_path}/another_vasprun.xml.gz")
        shutil.copyfile(
            f"{self.CdTe_BULK_DATA_DIR}/vasprun.xml.gz",
            f"{self.CdTe_BULK_DATA_DIR}/another_vasprun.xml.gz",
        )

        with warnings.catch_warnings(record=True) as w:
            DefectParser.from_paths(
                defect_path=defect_path,
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=self.CdTe_dielectric,
                charge_state=-2,  # test manually specifying charge state
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            )
            assert len(w) == 2  # multiple `vasprun.xml`s (both defect and bulk)
            assert all(issubclass(warning.category, UserWarning) for warning in w)
            assert (
                f"Multiple `vasprun.xml` files found in bulk directory: {self.CdTe_BULK_DATA_DIR}. Using "
                f"vasprun.xml.gz to parse the calculation energy and metadata." in str(w[0].message)
            )
            assert (
                f"Multiple `vasprun.xml` files found in defect directory: {defect_path}. Using "
                f"vasprun.xml.gz to parse the calculation energy and metadata." in str(w[1].message)
            )

    def test_dielectric_initialisation(self):
        """
        Test that dielectric can be supplied as float or int or 3x1 array/list
        or 3x3 array/list.

        This test currently takes about 5 minutes, which is mainly due to slow-
        ish parsing of LOCPOT correction files. If we wanted to speed up, could
        refactor these tests to use an eFNV-corrected defect!
        """
        defect_path = f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl"
        # get correct Freysoldt correction energy:
        parsed_v_cd_m2 = DefectParser.from_paths(  # defect charge determined automatically
            defect_path=defect_path,
            bulk_path=self.CdTe_BULK_DATA_DIR,
            dielectric=self.CdTe_dielectric,
            charge_state=-2,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        ).defect_entry

        # Check that the correct Freysoldt correction is applied
        correct_correction_dict = {
            "freysoldt_charge_correction": 0.7376460317828045,
        }
        for correction_name, correction_energy in correct_correction_dict.items():
            assert np.isclose(
                parsed_v_cd_m2.corrections[correction_name],
                correction_energy,
                atol=2e-3,  # slightly higher atol due to LOCPOT sub-sampling for file compression
            )

        # test float
        new_parsed_v_cd_m2 = DefectParser.from_paths(
            defect_path=defect_path,
            bulk_path=self.CdTe_BULK_DATA_DIR,
            dielectric=9.13,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        ).defect_entry
        for correction_name, correction_energy in correct_correction_dict.items():
            assert np.isclose(
                new_parsed_v_cd_m2.corrections[correction_name],
                correction_energy,
                atol=2e-3,  # slightly higher atol due to LOCPOT sub-sampling for file compression
            )

        # test int
        new_parsed_v_cd_m2 = DefectParser.from_paths(
            defect_path=defect_path,
            bulk_path=self.CdTe_BULK_DATA_DIR,
            dielectric=9,
            charge_state=-2,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        ).defect_entry
        for correction_name, correction_energy in correct_correction_dict.items():
            assert np.isclose(
                new_parsed_v_cd_m2.corrections[correction_name],
                correction_energy,
                atol=0.1,  # now slightly off because using int()
            )

        # test 3x1 array
        new_parsed_v_cd_m2 = DefectParser.from_paths(
            defect_path=defect_path,
            bulk_path=self.CdTe_BULK_DATA_DIR,
            dielectric=np.array([9.13, 9.13, 9.13]),
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        ).defect_entry
        for correction_name, correction_energy in correct_correction_dict.items():
            assert np.isclose(
                new_parsed_v_cd_m2.corrections[correction_name],
                correction_energy,
                atol=2e-3,  # slightly higher atol due to LOCPOT sub-sampling for file compression
            )

        # test 3x1 list
        new_parsed_v_cd_m2 = DefectParser.from_paths(
            defect_path=defect_path,
            bulk_path=self.CdTe_BULK_DATA_DIR,
            dielectric=[9.13, 9.13, 9.13],
            charge_state=-2,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        ).defect_entry
        for correction_name, correction_energy in correct_correction_dict.items():
            assert np.isclose(
                new_parsed_v_cd_m2.corrections[correction_name],
                correction_energy,
                atol=2e-3,  # slightly higher atol due to LOCPOT sub-sampling for file compression
            )

        # test 3x3 array
        new_parsed_v_cd_m2 = DefectParser.from_paths(
            defect_path=defect_path,
            bulk_path=self.CdTe_BULK_DATA_DIR,
            dielectric=self.CdTe_dielectric,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        ).defect_entry
        for correction_name, correction_energy in correct_correction_dict.items():
            assert np.isclose(
                new_parsed_v_cd_m2.corrections[correction_name],
                correction_energy,
                atol=2e-3,  # slightly higher atol due to LOCPOT sub-sampling for file compression
            )

        # test 3x3 list
        new_parsed_v_cd_m2 = DefectParser.from_paths(
            defect_path=defect_path,
            bulk_path=self.CdTe_BULK_DATA_DIR,
            dielectric=self.CdTe_dielectric.tolist(),
            charge_state=-2,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        ).defect_entry
        for correction_name, correction_energy in correct_correction_dict.items():
            assert np.isclose(
                new_parsed_v_cd_m2.corrections[correction_name],
                correction_energy,
                atol=2e-3,  # slightly higher atol due to LOCPOT sub-sampling for file compression
            )

    def test_vacancy_parsing_and_freysoldt(self):
        """
        Test parsing of Cd vacancy calculations and correct Freysoldt
        correction calculated.
        """
        parsed_vac_Cd_dict = {}

        for i in os.listdir(self.CdTe_EXAMPLE_DIR):
            # loop folders and parse those with "v_Cd" in name:
            if os.path.isdir(f"{self.CdTe_EXAMPLE_DIR}/{i}") and "v_Cd" in i and "example" not in i:
                defect_path = f"{self.CdTe_EXAMPLE_DIR}/{i}/vasp_ncl"
                int(i[-2:].replace("_", ""))
                parsed_vac_Cd_dict[i] = DefectParser.from_paths(
                    defect_path=defect_path,
                    bulk_path=self.CdTe_BULK_DATA_DIR,
                    dielectric=self.CdTe_dielectric,
                ).defect_entry  # Keep dictionary of parsed defect entries

        assert len(parsed_vac_Cd_dict) == 3
        assert all(f"v_Cd_{i}" in parsed_vac_Cd_dict for i in [0, -1, -2])
        # Check that the correct Freysoldt correction is applied
        for name, energy, correction_dict in [
            (
                "v_Cd_0",
                4.166,
                {},
            ),
            (
                "v_Cd_-1",
                6.355,
                {
                    "freysoldt_charge_correction": 0.22517150393292082,
                },
            ),
            (
                "v_Cd_-2",
                8.398,
                {
                    "freysoldt_charge_correction": 0.7376460317828045,
                },
            ),
        ]:
            assert np.isclose(parsed_vac_Cd_dict[name].get_ediff(), energy, atol=2e-3)
            for correction_name, correction_energy in correction_dict.items():
                assert np.isclose(
                    parsed_vac_Cd_dict[name].corrections[correction_name],
                    correction_energy,
                    atol=2e-3,  # slightly higher atol due to LOCPOT sub-sampling for file compression
                )

            # assert auto-determined vacancy site is correct
            # should be: PeriodicSite: Cd (6.5434, 6.5434, 6.5434) [0.5000, 0.5000, 0.5000]
            assert np.allclose(
                parsed_vac_Cd_dict[name].defect_supercell_site.frac_coords,
                [0.5, 0.5, 0.5] if name == "v_Cd_0" else [0, 0, 0],
            )

    def test_interstitial_parsing_and_kumagai(self):
        """
        Test parsing of Te (split-)interstitial and Kumagai-Oba (eFNV)
        correction.
        """
        with patch("builtins.print") as mock_print:
            te_i_2_ent = DefectParser.from_paths(
                defect_path=f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=self.CdTe_dielectric,
                charge_state=+2,  # test manually specifying charge state
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
                site_tol=None,  # Te_i point defect (else a Te_i + v_Cd + Cd_i complex with 0.4)
            ).defect_entry

        self._check_defect_entry_corrections(te_i_2_ent, -6.2009, 0.9038318161163628)
        # assert auto-determined interstitial site is correct
        # initial position is: PeriodicSite: Te (12.2688, 12.2688, 8.9972) [0.9375, 0.9375, 0.6875]
        assert np.allclose(te_i_2_ent.defect_supercell_site.frac_coords, [0.834511, 0.943944, 0.69776])

        # run again to check parsing of previous Voronoi sites
        with patch("builtins.print") as mock_print:
            te_i_2_ent = DefectParser.from_paths(
                defect_path=f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=self.CdTe_dielectric,
                charge_state=+2,  # test manually specifying charge state
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
                site_tol=None,  # Te_i point defect (else a Te_i + v_Cd + Cd_i complex with 0.4)
            ).defect_entry

        mock_print.assert_not_called()

    def test_substitution_parsing_and_kumagai(self):
        """
        Test parsing of Te_Cd_1 and Kumagai-Oba (eFNV) correction.
        """
        for i in os.listdir(self.CdTe_EXAMPLE_DIR):
            if "Te_Cd" in i:  # loop folders and parse those with "Te_Cd" in name
                defect_path = f"{self.CdTe_EXAMPLE_DIR}/{i}/vasp_ncl"
                defect_charge = int(i[-2:].replace("_", ""))
                te_cd_1_ent = DefectParser.from_paths(
                    defect_path=defect_path,
                    bulk_path=self.CdTe_BULK_DATA_DIR,
                    dielectric=self.CdTe_dielectric,
                    charge_state=defect_charge,
                    parse_projected_eigen=False,  # just for fast testing, not recommended in general!
                ).defect_entry

        self._check_defect_entry_corrections(te_cd_1_ent, -2.6676, 0.23840982963691623)
        # assert auto-determined substitution site is correct
        # should be: PeriodicSite: Te (6.5434, 6.5434, 6.5434) [0.5000, 0.5000, 0.5000]
        assert np.allclose(te_cd_1_ent.defect_supercell_site.frac_coords, [0.475139, 0.475137, 0.524856])

    def test_extrinsic_interstitial_defect_ID(self):
        """
        Test parsing of extrinsic F in YTOS interstitial.
        """
        bulk_sc_structure = Structure.from_file(f"{self.YTOS_EXAMPLE_DIR}/Bulk/POSCAR")
        initial_defect_structure = Structure.from_file(f"{self.YTOS_EXAMPLE_DIR}/Int_F_-1/Relaxed_CONTCAR")
        def_type = guess_defect_type_from_composition_diff(
            initial_defect_structure, bulk_sc_structure, _parameter_order_warn=False
        )
        assert def_type == "interstitial"
        assert get_composition_diff(initial_defect_structure, bulk_sc_structure) == {"F": 1}
        missing_bulk_site_indices, additional_defect_site_indices = get_defect_site_indices(
            initial_defect_structure, bulk_sc_structure
        )
        bulk_site_idx = next(iter(missing_bulk_site_indices), None)
        defect_site_idx = next(iter(additional_defect_site_indices), None)
        assert bulk_site_idx is None
        assert def_type == "interstitial"
        unrelaxed_defect_structure = _create_unrelaxed_defect_structure(
            initial_defect_structure,
            bulk_sc_structure,
            defect_site_idx=defect_site_idx,
            bulk_site_idx=bulk_site_idx,
            defect_coords=def_type == "interstitial",
        )
        assert defect_site_idx == len(unrelaxed_defect_structure) - 1

        # assert auto-determined interstitial site is correct
        assert np.isclose(
            unrelaxed_defect_structure[defect_site_idx].distance_and_image_from_frac_coords(
                [-0.0005726049122470, -0.0001544430438804, 0.47800736578014720]
            )[0],
            0.0,
            atol=1e-2,
        )  # approx match, not exact because relaxed bulk supercell

    def test_extrinsic_substitution_defect_ID(self):
        """
        Test parsing of extrinsic U_on_Cd in CdTe.
        """
        bulk_sc_structure = Structure.from_file(
            f"{self.CdTe_EXAMPLE_DIR}/CdTe_bulk/CdTe_bulk_supercell_POSCAR"
        )
        initial_defect_structure = Structure.from_file(f"{self.CdTe_EXAMPLE_DIR}/U_on_Cd_POSCAR")
        def_type = guess_defect_type_from_composition_diff(
            initial_defect_structure, bulk_sc_structure, _parameter_order_warn=False
        )
        assert def_type == "substitution"
        assert get_composition_diff(initial_defect_structure, bulk_sc_structure) == {"Cd": -1, "U": 1}
        # elements only present in the bulk are included (e.g. a vacancy in a primitive cell):
        assert get_composition_diff(Composition("Te"), Composition("CdTe")) == {"Cd": -1}
        assert (
            guess_defect_type_from_composition_diff(
                Composition("Te"), Composition("CdTe"), _parameter_order_warn=False
            )
            == "vacancy"
        )
        missing_bulk_site_indices, additional_defect_site_indices = get_defect_site_indices(
            initial_defect_structure, bulk_sc_structure
        )
        bulk_site_idx = next(iter(missing_bulk_site_indices), None)
        defect_site_idx = next(iter(additional_defect_site_indices), None)
        assert bulk_site_idx == 0
        assert defect_site_idx == 63  # last site in structure
        unrelaxed_defect_structure = _create_unrelaxed_defect_structure(
            initial_defect_structure,
            bulk_sc_structure,
            defect_site_idx=defect_site_idx,
            bulk_site_idx=bulk_site_idx,
            defect_coords=def_type == "interstitial",
        )

        # assert auto-determined substitution site is correct (exact match because perfect supercell):
        assert np.array_equal(unrelaxed_defect_structure[defect_site_idx].frac_coords, [0.00, 0.00, 0.00])

    def test_defect_site_indices_warnings(self):
        """
        Test the warnings thrown by ``get_defect_site_indices`` when no sites,
        or an implausibly large number of sites, are identified as defect sites
        (currently only with an explicitly-set ``site_tol``).
        """
        bulk_sc_structure = Structure.from_file(
            f"{self.CdTe_EXAMPLE_DIR}/CdTe_bulk/CdTe_bulk_supercell_POSCAR"
        )
        # same structure but with a different basis/origin definition (uniform shift), which should be
        # flagged as a supercell mismatch by the ``check_atom_mapping_far_from_defect`` diagnostic:
        shifted_bulk_sc_structure = bulk_sc_structure.copy()
        shifted_bulk_sc_structure.translate_sites(range(len(shifted_bulk_sc_structure)), [0.1, 0, 0])

        for defect_structure, site_tol, kwargs, expected_warnings in [
            (bulk_sc_structure, 0.5, {}, ["No defect sites could be identified"]),  # bulk input; no defect
            (  # shifted bulk, many defect sites and bulk mismatch
                shifted_bulk_sc_structure,
                0.2,
                {"abs_tol": True},
                ["sites were identified as defect sites", "Detected atoms far from the defect site"],
            ),
        ]:
            _result, _output, w = _run_func_and_capture_stdout_warnings(
                get_defect_site_indices,
                defect_structure,
                bulk_sc_structure,
                site_tol=site_tol,
                **kwargs,
            )
            for expected_warning in expected_warnings:
                assert any(expected_warning in str(warning.message) for warning in w)

        # no warnings for a normal point defect, with or without ``site_tol``:
        vacancy_structure = bulk_sc_structure.copy()
        vacancy_structure.remove_sites([0])
        for site_tol in [None, 0.5]:
            _result, _output, w = _run_func_and_capture_stdout_warnings(
                get_defect_site_indices, vacancy_structure, bulk_sc_structure, site_tol=site_tol
            )
            assert not w

    def test_defect_site_indices_per_site_tolerance(self):
        """
        Test that the ``site_tol`` distance threshold in
        ``get_defect_site_indices`` is set by the shortest bond length of each
        bulk site, and that bond-centre split vacancies are robustly identified
        with ``site_tol = 0.4`` (as a validation test).
        """
        # Ag2Se has Ag sites with different shortest bond lengths (2.63 -- 2.85 Å), so the same 1.1 Å
        # displacement (> 0.4 x 2.63, < 0.4 x 2.85 Å) is a defect site only for the shortest-bond Ag site:
        ag2se = Structure.from_file(f"{data_dir}/Ag2Se_POSCAR") * 2
        dists = ag2se.distance_matrix
        np.fill_diagonal(dists, np.inf)
        ag_idxs = sorted(ag2se.indices_from_symbol("Ag"), key=lambda i: dists[i].min())
        short_idx, long_idx = ag_idxs[0], ag_idxs[-1]
        defect_structure = ag2se.copy()
        defect_structure.translate_sites([short_idx, long_idx], [1.1, 0, 0], frac_coords=False)
        assert get_defect_site_indices(defect_structure, ag2se, site_tol=0.4) == ([short_idx], [short_idx])
        for structure in [ag2se, defect_structure]:  # works equally well with oxidation states assigned:
            structure.add_oxidation_state_by_element({"Ag": 1, "Se": -2})
        assert get_defect_site_indices(defect_structure, ag2se, site_tol=0.4, use_oxi_states=True) == (
            [short_idx],
            [short_idx],
        )

        # split vacancy in Si (2 V_Si + Si_i) with the interstitial exactly at the bond centre (0.5 x the
        # bond length from both vacant sites):
        si = Structure.from_spacegroup("Fd-3m", np.eye(3) * 5.431, ["Si"], [[0, 0, 0]]) * 2
        neighbour = si.get_neighbors(si[0], 2.4)[0]  # nearest neighbour of site 0 (Si-Si bond: 2.35 Å)
        split_vac_structure = si.copy()
        split_vac_structure.remove_sites([0, neighbour.index])
        split_vac_structure.append("Si", (si[0].frac_coords + neighbour.frac_coords) / 2)
        missing_idxs, additional_idxs = get_defect_site_indices(split_vac_structure, si, site_tol=0.4)
        assert (sorted(missing_idxs), additional_idxs) == (sorted([0, neighbour.index]), [len(si) - 2])

    def test_site_mapping_collinear_tie_break(self):
        """
        Test that exactly-degenerate (collinear) site mappings are resolved in
        favour of fewer displaced sites, rather than by floating point noise
        (which was previously platform-dependent).
        """
        # I -> V (5 Å) and I -> k -> V (2 + 3 Å) have equal summed distances, with k displaced 1e-9 Å
        # toward V (i.e. noise) making the chain marginally cheaper, but the direct I -> V mapping should
        # be chosen:
        mapping = _get_site_mapping_from_coords_and_indices(  # (I, k) defect sites, (k, V) bulk sites:
            [[-2, 0, 0], [1e-9, 0, 0]], [[0, 0, 0], [3, 0, 0]]
        )
        assert sorted((i, j) for _dist, i, j in mapping) == [(0, 1), (1, 0)]  # (defect, bulk) indices

    def test_defect_site_indices_split_interstitials(self):
        """
        Test identification of split interstitials (two atoms sharing a bulk
        site; 2 X_i + V_X) by ``get_defect_site_indices``.
        """
        si = Structure.from_spacegroup("Fd-3m", np.eye(3) * 5.431, ["Si"], [[0, 0, 0]]) * 2
        si_si_bond = np.sort(si.distance_matrix[0])[1]
        direction = np.array([1, 1, 0]) / np.sqrt(2)
        # <110> dumbbells at site 0, with the (host, extra) atom distances to the site (in units of the
        # bond length), for a ``site_tol`` (distance tolerance sphere radius) of 0.4:
        for host_dist, extra_dist, split in [
            (0.35, 0.35, True),  # both atoms inside the tolerance sphere
            (0.45, 0.45, True),  # both outside (so host atom off-site anyway)
            (0.39, 0.45, True),  # similar displacements (within 15%); host atom inside the sphere
            (0.30, 0.38, False),  # dissimilar displacements; displaced host atom + interstitial
        ]:
            defect_structure = si.copy()
            defect_structure.translate_sites([0], host_dist * si_si_bond * direction, frac_coords=False)
            defect_structure.append(
                "Si", si[0].coords - extra_dist * si_si_bond * direction, coords_are_cartesian=True
            )
            missing_bulk_site_indices, additional_defect_site_indices = get_defect_site_indices(
                defect_structure, si, site_tol=0.4
            )
            assert missing_bulk_site_indices == ([0] if split else [])
            assert sorted(additional_defect_site_indices) == ([0, len(si)] if split else [len(si)])

        # split interstitial in a Frenkel pair (with a separate vacancy, so no unmatched defect sites):
        far_idx = int(np.argmax(si.distance_matrix[0]))
        frenkel_structure = si.copy()
        frenkel_structure.translate_sites([0], 0.35 * si_si_bond * direction, frac_coords=False)
        frenkel_structure.append(
            "Si", si[0].coords - 0.35 * si_si_bond * direction, coords_are_cartesian=True
        )
        frenkel_structure.remove_sites([far_idx])
        missing_bulk_site_indices, additional_defect_site_indices = get_defect_site_indices(
            frenkel_structure, si, site_tol=0.4
        )
        assert sorted(missing_bulk_site_indices) == [0, far_idx]
        assert sorted(additional_defect_site_indices) == [0, len(si) - 1]

        # ``site_tol`` is passed through ``defect_from_structures``, where multiple identified defect sites
        # give a ``DefectComplex`` (or a single point defect with ``site_tol=None``):
        split_structure = si.copy()
        split_structure.translate_sites([0], 0.35 * si_si_bond * direction, frac_coords=False)
        split_structure.append(
            "Si", si[0].coords - 0.35 * si_si_bond * direction, coords_are_cartesian=True
        )
        defect, _stdout, w = _run_func_and_capture_stdout_warnings(
            defect_from_structures, split_structure, si, site_tol=0.4, _parameter_order_warn=False
        )
        assert not w
        assert isinstance(defect, DefectComplex)
        assert defect.name == "Si_i-Si_i-v_Si"
        assert defect.net_name == "Si_i"
        defect = defect_from_structures(split_structure, si, site_tol=None, _parameter_order_warn=False)
        assert not isinstance(defect, DefectComplex)
        assert defect.name == "Si_i"

        with warnings.catch_warnings():  # complex spans more than half the (small) supercell here
            warnings.simplefilter("ignore")
            defect = defect_from_structures(
                frenkel_structure, si, site_tol=0.4, _parameter_order_warn=False
            )
        assert isinstance(defect, DefectComplex)
        assert defect.name == "Si_i-Si_i-v_Si-v_Si"
        with pytest.raises(ValueError) as exc:  # no net point defect, so not parseable as one
            defect_from_structures(frenkel_structure, si, site_tol=None, _parameter_order_warn=False)
        assert "the defect is a complex defect, but ``site_tol`` is set to ``None``" in str(exc.value)

        # similar displacements, but not split across the site (bent at 90°), so not a split interstitial:
        bent_structure = si.copy()
        bent_structure.translate_sites([0], 0.36 * si_si_bond * direction, frac_coords=False)
        bent_structure.append(
            "Si",
            si[0].coords + 0.38 * si_si_bond * np.array([1, -1, 0]) / np.sqrt(2),
            coords_are_cartesian=True,
        )
        assert get_defect_site_indices(bent_structure, si, site_tol=0.4) == ([], [len(si)])

        # bond-centre interstitial is not a split interstitial:
        nn_idx = int(np.argsort(si.distance_matrix[0])[1])
        _dist, image = si[0].distance_and_image(si[nn_idx])
        bond_centre_structure = si.copy()
        bond_centre_structure.append("Si", (si[0].frac_coords + si[nn_idx].frac_coords + image) / 2)
        assert get_defect_site_indices(bond_centre_structure, si, site_tol=0.4) == ([], [len(si)])

        # no defect sites identified (e.g. bulk supercell given as defect supercell) gives a clear error:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError) as exc:
                defect_from_structures(si, si, _parameter_order_warn=False)
        assert "No defect sites could be identified from the defect and bulk supercells" in str(exc.value)
        # ...or a warning with ``local_point_symmetry``, where the position is then guessed (as for other
        # cases with no composition difference to the bulk supercell; e.g. polarons):
        _output, _stdout, w = _run_func_and_capture_stdout_warnings(local_point_symmetry, si, si)
        assert any("No defect sites could be identified" in str(warning.message) for warning in w)

    def test_local_point_symmetry_radius_periodic_images(self):
        """
        Test that ``local_point_symmetry`` includes all periodic images of
        atoms within ``radius`` of the defect, so that radii above half the
        minimum image distance do not give asymmetrically truncated clusters
        (and thus lower symmetries).
        """
        defect_dict = loadfn(os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_example_defect_dict.json"))
        for name, point_group in [("v_Cd_-2", "Td"), ("v_Cd_0", "C2v"), ("Te_Cd_+1", "C3v")]:
            defect_entry = defect_dict[name]
            min_image_distance = get_min_image_distance(defect_entry.defect_supercell)
            for radius in [
                None,
                0.45 * min_image_distance,
                0.55 * min_image_distance,
                0.7 * min_image_distance,
            ]:
                print(f"Testing {name} with radius = {radius}")
                assert (
                    local_point_symmetry(
                        defect_entry.defect_supercell,
                        defect_entry.bulk_supercell,
                        site_tol=None,
                        radius=radius,
                    )[0]
                    == point_group
                )

    def test_hyphenated_folder_names_kept(self):
        """
        Test that (user-defined) point defect folder names with hyphens in
        their suffixes are recognised and kept as the ``DefectEntry`` names
        (rather than being taken as unrecognised defect complex names).
        """
        defect_entry = loadfn(os.path.join(data_dir, "v_Cd_defect_entry.json.gz"))
        for folder_name in ["v_Cd-HSE06_0", "v_Cd_C2v-meta_0", "v_Cd_2x2x2-cell_0", "v_Cd_HSE06_0"]:
            check_and_set_defect_entry_name(defect_entry, folder_name)
            assert defect_entry.name == folder_name

    def test_bond_centre_H_interstitial_initial_site(self):
        """
        Test that the guessed initial (unrelaxed) site of a hydrogen
        interstitial which has relaxed near a bond-centre site is that bond-
        centre site (included by default for hydrogen interstitials).
        """
        si = Structure.from_spacegroup("Fd-3m", np.eye(3) * 5.431, ["Si"], [[0, 0, 0]]) * 2
        nn_idx = int(np.argsort(si.distance_matrix[0])[1])
        _dist, image = si[0].distance_and_image(si[nn_idx])
        bond_centre = (si[0].frac_coords + si[nn_idx].frac_coords + image) / 2
        defect_structure = si.copy()
        defect_structure.append("H", bond_centre)
        defect_structure.translate_sites([-1], [0.2, -0.2, 0], frac_coords=False)  # relaxed off-centre
        _defect_site, defect_type, defect_site_in_bulk, *_ = defect_site_from_structures(
            defect_structure,
            si,
            return_all_info=True,
            _parameter_order_warn=False,  # TODO: Remove in v4.1
        )
        assert defect_type == "interstitial"
        assert np.isclose(
            si.lattice.get_distance_and_image(defect_site_in_bulk.frac_coords, bond_centre)[0], 0
        )

    @custom_mpl_image_compare("YTOS_Int_F_-1_eigenvalue_plot_ISPIN_1.png")
    def test_extrinsic_interstitial_parsing_and_kumagai(self):
        """
        Test parsing of extrinsic F in YTOS interstitial and Kumagai-Oba (eFNV)
        correction.

        Also tests output of eigenvalue analysis for a defect & bulk calculated
        with ``ISPIN = 1`` (all previous cases are either ``ISPIN = 2`` or with
        SOC).
        """
        defect_path = f"{self.YTOS_EXAMPLE_DIR}/Int_F_-1/"

        # parse with no explicitly-set-charge:
        with warnings.catch_warnings(record=True) as w:
            int_F_minus1_ent = DefectParser.from_paths(
                defect_path=defect_path,
                bulk_path=f"{self.YTOS_EXAMPLE_DIR}/Bulk/",
                dielectric=self.ytos_dielectric,
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            ).defect_entry
        assert not [warning for warning in w if issubclass(warning.category, UserWarning)]
        bes, eig_fig = int_F_minus1_ent.get_eigenvalue_analysis()
        assert not any(
            [
                bes.has_acceptor_phs,
                bes.has_donor_phs,
                bes.has_occupied_localized_state,
                bes.has_unoccupied_localized_state,
                bes.is_shallow,
            ]
        )

        correction_dict = self._check_defect_entry_corrections(
            int_F_minus1_ent, 0.750104631237491, -0.0014103387624441
        )
        # assert auto-determined interstitial site is correct
        assert np.isclose(
            int_F_minus1_ent.defect_supercell_site.distance_and_image_from_frac_coords(
                [-0.0005726049122470, -0.0001544430438804, 0.4780073657801472]
            )[0],  # relaxed site
            0.0,
            atol=1e-2,
        )  # approx match, not exact because relaxed bulk supercell

        # test error_tolerance setting:
        with warnings.catch_warnings(record=True) as w:
            int_F_minus1_ent = DefectParser.from_paths(
                defect_path=defect_path,
                bulk_path=f"{self.YTOS_EXAMPLE_DIR}/Bulk/",
                dielectric=self.ytos_dielectric,
                error_tolerance=0.001,
            ).defect_entry
        assert (
            f"Estimated error in the Kumagai (eFNV) charge correction for defect "
            f"{int_F_minus1_ent.name} is 5.84e-03 eV (i.e. which is greater than the `error_tolerance`: "
            f"1.00e-03 eV). You may want to check the accuracy of the correction by plotting the site "
            f"potential differences (using `defect_entry.get_kumagai_correction()` with "
            f"`plot=True`). Large errors are often due to unstable or shallow defect charge states ("
            f"which can't be accurately modelled with the supercell approach; see "
            f"https://doped.readthedocs.io/en/latest/Tips.html#perturbed-host-states-shallow-defects). "
            f"Note that this estimated error is a lower bound, from the sampling noise in the potential "
            f"alignment. If this error is not acceptable, you may need to use a larger supercell for more "
            f"accurate energies." in str(w[0].message)
        )

        with warnings.catch_warnings(record=True) as w:
            int_F_minus1_ent.get_kumagai_correction()  # default error tolerance, no warning
        assert not [warning for warning in w if issubclass(warning.category, UserWarning)]

        with warnings.catch_warnings(record=True) as w:
            int_F_minus1_ent.get_kumagai_correction(error_tolerance=0.001)
        assert "Estimated error in the Kumagai (eFNV)" in str(w[0].message)

        # test returning correction error:
        corr, corr_error = int_F_minus1_ent.get_kumagai_correction(return_correction_error=True)
        assert np.isclose(corr.correction_energy, correction_dict["kumagai_charge_correction"], atol=1e-3)
        assert np.isclose(corr_error, 0.006, atol=1e-3)
        assert np.isclose(
            int_F_minus1_ent.corrections_metadata["kumagai_charge_correction_error"], 0.006, atol=1e-3
        )

        # test returning correction error with plot:
        corr, _fig, corr_error = int_F_minus1_ent.get_kumagai_correction(
            return_correction_error=True, plot=True
        )
        assert np.isclose(corr.correction_energy, correction_dict["kumagai_charge_correction"], atol=1e-3)
        assert np.isclose(corr_error, 0.006, atol=1e-3)
        assert np.isclose(
            int_F_minus1_ent.corrections_metadata["kumagai_charge_correction_error"], 0.006, atol=1e-3
        )

        # test just correction returned with plot = False and return_correction_error = False:
        corr = int_F_minus1_ent.get_kumagai_correction()
        assert np.isclose(corr.correction_energy, correction_dict["kumagai_charge_correction"], atol=1e-3)

        # test symmetry determination (periodicity breaking does not affect F_i):
        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            relaxed_defect_name = get_defect_name_from_entry(int_F_minus1_ent)
            _print_warning_info(w)
            assert not w  # this supercell is not periodicity breaking
        # F_i conventional structure interstitial coords here: [0, 0, 0.48467759]
        assert relaxed_defect_name == "F_i_C4v_O2.57"
        assert get_defect_name_from_entry(int_F_minus1_ent, relaxed=False) == "F_i_C4v_O2.57"

        return eig_fig  # test eigenvalue plot for ISPIN = 1 case

    def _check_defect_entry_corrections(self, defect_entry, ediff, correction):
        assert np.isclose(defect_entry.get_ediff(), ediff, atol=0.001)
        assert np.isclose(
            defect_entry.get_ediff() - sum(defect_entry.corrections.values()),
            ediff - correction,
            atol=0.003,
        )
        correction_dict = {"kumagai_charge_correction": correction}
        for correction_name, correction_energy in correction_dict.items():
            assert np.isclose(defect_entry.corrections[correction_name], correction_energy, atol=0.001)
        return correction_dict

    def test_extrinsic_substitution_parsing_and_freysoldt_and_kumagai(self):
        """
        Test parsing of extrinsic F-on-O substitution in YTOS, w/Kumagai-Oba
        (eFNV) and Freysoldt (FNV) corrections.
        """
        defect_path = f"{self.YTOS_EXAMPLE_DIR}/F_O_1/"
        parse_F_O_1 = partial(
            DefectParser.from_paths,
            defect_path=defect_path,
            bulk_path=f"{self.YTOS_EXAMPLE_DIR}/Bulk/",
            dielectric=self.ytos_dielectric,
            parse_projected_eigen=False,  # just for fast testing, not recommended in general!
        )
        fnv_corr = 0.10378828906120033

        # first using Freysoldt (FNV) correction; hide OUTCAR file (restored in tearDown if test fails):
        shutil.move(f"{defect_path}/OUTCAR.gz", f"{defect_path}/hidden_otcr.gz")
        # parse with no explicitly-set charge, and test error_tolerance setting:
        with warnings.catch_warnings(record=True) as w:
            fnv_ent = parse_F_O_1(error_tolerance=1e-5).defect_entry
        _print_warning_info(w)
        # only the correction error warning; no anisotropic dielectric warning for FNV (now using the full
        # dielectric tensor):
        (msg,) = [str(warning.message) for warning in w if issubclass(warning.category, UserWarning)]
        assert msg.startswith(  # 3.XXe-04 eV, allowing slight numerical differences
            f"Estimated error in the Freysoldt (FNV) charge correction for defect {fnv_ent.name} is 3"
        )  # rest of (shared) message tested in full in test_extrinsic_interstitial_parsing_and_kumagai
        assert "e-04 eV (i.e. which is greater than the `error_tolerance`: 1.00e-05 eV)" in msg
        assert "`defect_entry.get_freysoldt_correction()` with `plot=True`" in msg

        with warnings.catch_warnings(record=True) as w:
            corr = fnv_ent.get_freysoldt_correction()  # default error tolerance, no warning
        assert not [warning for warning in w if issubclass(warning.category, UserWarning)]

        with warnings.catch_warnings(record=True) as w:
            fnv_ent.get_freysoldt_correction(error_tolerance=1e-5)
        assert "Estimated error in the Freysoldt (FNV)" in str(w[0].message)

        # test returning correction error, with and without plot:
        corr_w_err, corr_error = fnv_ent.get_freysoldt_correction(return_correction_error=True)
        corr_w_plot, _fig, corr_error_w_plot = fnv_ent.get_freysoldt_correction(
            return_correction_error=True, plot=True
        )
        for correction in (corr, corr_w_err, corr_w_plot):
            assert np.isclose(correction.correction_energy, fnv_corr, atol=1e-3)
        for error in (
            corr_error,
            corr_error_w_plot,
            fnv_ent.corrections_metadata["freysoldt_charge_correction_error"],
        ):
            assert np.isclose(error, 0, atol=1e-3)

        shutil.move(f"{defect_path}/hidden_otcr.gz", f"{defect_path}/OUTCAR.gz")  # move OUTCAR back

        # now using Kumagai-Oba (eFNV) correction, with explicitly-set charge:
        efnv_ent = parse_F_O_1(charge_state=1).defect_entry
        for entry, ediff, correction_name, correction_energy in [
            (fnv_ent, 0.01855410906115721, "freysoldt_charge_correction", fnv_corr),
            (efnv_ent, 0.03899, "kumagai_charge_correction", 0.12422),
        ]:
            assert np.isclose(entry.get_ediff(), ediff, atol=1e-3)
            assert np.isclose(entry.corrections[correction_name], correction_energy, atol=1e-3)
            # assert auto-determined substitution site is correct:
            assert np.isclose(
                entry.defect_supercell_site.distance_and_image_from_frac_coords([0, 0, 0])[0], 0, atol=1e-2
            )

        # test symmetry determination (no warning here because periodicity breaking doesn't affect F_O):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert get_defect_name_from_entry(efnv_ent) == "F_O_D4h_Ti1.79"
        _print_warning_info(w)
        assert not w
        assert get_defect_name_from_entry(efnv_ent, relaxed=False) == "F_O_D4h_Ti1.79"

    def test_tricky_relaxed_interstitial_corrections_kumagai(self):
        """
        Test the eFNV correction performance with tricky-to-locate relaxed
        interstitial sites.

        In this test case, we look at Te_i^+1 ground-state and metastable
        structures from Kavanagh et al. 2022 doi.org/10.1039/D2FD00043A.
        """
        with warnings.catch_warnings():
            try:
                from pydefect.analyzer.calc_results import CalcResults
                from pydefect.cli.vasp.make_efnv_correction import make_efnv_correction
            except ImportError as exc:
                raise ImportError(
                    "To use the Kumagai (eFNV) charge correction, you need to install pydefect. "
                    "You can do this by running `pip install pydefect`."
                ) from exc

        def _make_calc_results(directory) -> CalcResults:
            vasprun = get_vasprun(f"{directory}/vasprun.xml.gz")
            outcar = get_outcar(f"{directory}/OUTCAR.gz")
            return CalcResults(
                structure=vasprun.final_structure,
                energy=outcar.final_energy,
                magnetization=outcar.total_mag or 0.0,
                potentials=[-p for p in outcar.electrostatic_potential],
                electronic_conv=vasprun.converged_electronic,
                ionic_conv=vasprun.converged_ionic,
            )

        bulk_calc_results = _make_calc_results(f"{self.CdTe_BULK_DATA_DIR}")

        for name, correction_energy in [
            ("Int_Te_3_Unperturbed_1", 0.2974374231312522),
            ("Int_Te_3_1", 0.3001740745077274),
        ]:
            print("Testing", name)
            defect_calc_results = _make_calc_results(f"{self.CdTe_EXAMPLE_DIR}/{name}/vasp_ncl")
            raw_efnv = make_efnv_correction(
                +1, defect_calc_results, bulk_calc_results, self.CdTe_dielectric
            )

            Te_i_ent = DefectParser.from_paths(
                defect_path=f"{self.CdTe_EXAMPLE_DIR}/{name}/vasp_ncl",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=9.13,
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            ).defect_entry

            efnv_w_doped_site = make_efnv_correction(
                +1,
                defect_calc_results,
                bulk_calc_results,
                self.CdTe_dielectric,
                defect_coords=Te_i_ent.sc_defect_frac_coords,
            )

            assert np.isclose(raw_efnv.correction_energy, efnv_w_doped_site.correction_energy, atol=1e-3)
            # Int_Te_3_1 is parsed as a Te_i-Te_i-v_Te complex (Te dimer on a Te site), for which the
            # charge is split over the constituents by default (v_Te +1), so compare a single point charge
            # at the doped defect site:
            single_site_corr = Te_i_ent.get_kumagai_correction(
                defect_coords=Te_i_ent.sc_defect_frac_coords, verbose=False
            )
            assert np.isclose(raw_efnv.correction_energy, single_site_corr.correction_energy, atol=1e-3)
            assert np.isclose(raw_efnv.correction_energy, correction_energy, atol=1e-3)

            efnv_w_fcked_site = make_efnv_correction(
                +1,
                defect_calc_results,
                bulk_calc_results,
                self.CdTe_dielectric,
                defect_coords=Te_i_ent.sc_defect_frac_coords + 0.1,  # shifting to wrong defect site
                # affects correction as expected (~0.02 eV = 7% in this case)
            )
            assert not np.isclose(efnv_w_fcked_site.correction_energy, correction_energy, atol=1e-3)
            assert np.isclose(efnv_w_fcked_site.correction_energy, correction_energy, atol=1e-1)

    def test_no_dielectric_warning(self):
        """
        Test the warning about charge corrections not being possible when no
        dielectric is provided.
        """
        defect_path = f"{self.YTOS_EXAMPLE_DIR}/Int_F_-1/"

        # parse with no explicitly-set-charge:
        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            DefectParser.from_paths(
                defect_path=defect_path,
                bulk_path=f"{self.YTOS_EXAMPLE_DIR}/Bulk/",
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            )
        assert len([warning for warning in w if issubclass(warning.category, UserWarning)]) == 1
        assert all(
            i in str(w[-1].message)
            for i in [
                "The dielectric constant (`dielectric`) is needed to compute finite-size charge correct",
                "Formation energies and transition levels of charged defects will likely be inacc",
            ]
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            DefectParser.from_paths(
                defect_path=f"{self.CdTe_EXAMPLE_DIR}/v_Cd_0/vasp_ncl",
                bulk_path=f"{self.CdTe_BULK_DATA_DIR}",
            )
        assert not [warning for warning in w if issubclass(warning.category, UserWarning)]

    def test_defect_from_structures(self):
        # by proxy also tests defect_from_structures;
        for defect_gen_name in [
            "CdTe_defect_gen",
            "ytos_defect_gen",
            "lmno_defect_gen",
            "zns_defect_gen",
        ]:
            print(f"Testing defect names for: {defect_gen_name}")
            if defect_gen_name == "zns_defect_gen":
                defect_gen = DefectsGenerator(self.non_diagonal_ZnS)
            else:
                defect_gen = DefectsGenerator.from_json(f"{data_dir}/{defect_gen_name}.json")

            for defect_entry in [entry for entry in defect_gen.values() if entry.charge_state == 0]:
                print(defect_entry.defect, defect_entry.defect_supercell_site)
                # set oxi_state and multiplicity to avoid wasting time auto-determining when not needed:
                defect = defect_from_structures(
                    defect_entry.defect_supercell,
                    defect_entry.bulk_supercell,
                    return_all_info=False,
                    _parameter_order_warn=False,  # TODO: Remove in v4.1
                    oxi_state="Undetermined",
                    multiplicity=1,
                )
                assert defect == defect_entry.defect  # symmetry-equivalent site, same host & name

    def test_defect_from_structures_rattled(self):
        """
        Test the robustness of the defect_from_structures function using
        rattled structures (note that this function is already extensively
        tested indirectly through the defect parsing tests).
        """
        from shakenbreak.distortions import rattle

        zns_defect_thermo = loadfn(f"{self.ZnS_DATA_DIR}/ZnS_thermo.json")
        v_Zn_0 = zns_defect_thermo.defect_entries["vac_1_Zn_0"]
        Al_Zn_m1 = zns_defect_thermo.defect_entries["sub_1_Al_on_Zn_-1"]
        Al_i_2 = zns_defect_thermo.defect_entries["inter_26_Al_2"]
        print(Al_i_2.defect_supercell_site.frac_coords)

        # test increasing stdev still gets correct site IDs:
        for defect_entry, type in [
            (v_Zn_0, "vacancy"),
            (Al_Zn_m1, "substitution"),
            (Al_i_2, "interstitial"),
        ]:
            for stdev in np.linspace(0.1, 1, 10):
                print(f"{defect_entry.name}, stdev: {stdev}, rattling defect supercell")
                rattled_defect_supercell = rattle(defect_entry.defect_supercell, stdev=stdev).copy()
                with warnings.catch_warnings(record=True) as w:
                    (
                        defect,
                        defect_site,  # _relaxed_ defect site in supercell (if substitution/interstitial)
                        defect_site_in_bulk,  # bulk site for vacancies/substitutions, relaxed defect site
                        # w/interstitials
                        defect_site_index,
                        bulk_site_index,
                        guessed_initial_defect_structure,
                        unrelaxed_defect_structure,
                    ) = defect_from_structures(
                        rattled_defect_supercell,
                        defect_entry.bulk_supercell,
                        return_all_info=True,
                        site_tol=None,  # single point defect (else rattled atoms can give complexes)
                        _parameter_order_warn=False,
                        oxi_state="Undetermined",  # doesn't matter here so skip
                    )
                _print_warning_info(w)  # for debugging
                if stdev >= 0.4:  # average displacement is roughly 1.6 * stdev
                    assert (
                        "Detected atoms far from the defect site (>6.62 Å) with major displacements ("
                        ">0.5 Å) in the defect supercell. This likely indicates a mismatch"
                    ) in str(w[-1].message)
                rattled_relaxed_defect_coords = (
                    rattled_defect_supercell[
                        defect_entry.calculation_metadata["defect_site_index"]
                    ].frac_coords
                    if type != "vacancy"
                    else None
                )
                if type != "interstitial":
                    assert np.allclose(
                        defect_site_in_bulk.frac_coords,
                        defect_entry.calculation_metadata["bulk_site"].frac_coords,
                        atol=1e-2,
                    )
                    assert np.allclose(defect.site.frac_coords, [0, 0, 0], atol=1e-2)
                    assert (
                        unrelaxed_defect_structure
                        == defect_entry.calculation_metadata[
                            "unrelaxed_defect_structure"
                        ].remove_oxidation_states()
                    )
                else:  # interstitial
                    assert np.allclose(  # guessed initial site (closest Voronoi node)
                        guessed_initial_defect_structure[defect_site_index].frac_coords,
                        [0.53125, 0.65625, 0.125],
                        atol=stdev / 4,
                    )
                    assert np.allclose(
                        defect_site.frac_coords,
                        rattled_relaxed_defect_coords,
                        atol=1e-2,
                    )

                if type == "vacancy":
                    assert np.allclose(
                        defect_site_in_bulk.frac_coords,
                        defect_entry.defect_supercell_site.frac_coords,
                        atol=1e-2,
                    )
                    assert np.allclose(
                        defect_site.frac_coords, defect_entry.defect_supercell_site.frac_coords, atol=1e-2
                    )
                else:  # substitution/interstitial
                    assert np.allclose(
                        defect_site.frac_coords,
                        rattled_relaxed_defect_coords,
                        atol=1e-2,
                    )

                assert defect_site_index == defect_entry.calculation_metadata["defect_site_index"]
                assert bulk_site_index == defect_entry.calculation_metadata["bulk_site_index"]
                if stdev < 0.31 or type != "interstitial":  # otherwise nearest Voronoi node can differ!
                    assert (
                        guessed_initial_defect_structure
                        == defect_entry.calculation_metadata[
                            "guessed_initial_defect_structure"
                        ].remove_oxidation_states()
                    )

                print(f"{defect_entry.name}, stdev: {stdev}, rattling bulk supercell")  # now rattle bulk:
                with warnings.catch_warnings(record=True) as w:
                    (
                        defect,
                        defect_site,  # _relaxed_ defect site in supercell (if substitution/interstitial)
                        defect_site_in_bulk,  # bulk site for vacancies/substitutions, relaxed defect site
                        # w/interstitials
                        defect_site_index,
                        bulk_site_index,
                        guessed_initial_defect_structure,
                        unrelaxed_defect_structure,
                    ) = defect_from_structures(
                        defect_entry.defect_supercell,
                        rattle(defect_entry.bulk_supercell, stdev=stdev).copy(),
                        return_all_info=True,
                        site_tol=None,  # single point defect (else rattled atoms can give complexes)
                        _parameter_order_warn=False,
                        oxi_state="Undetermined",  # doesn't matter here so skip
                    )
                _print_warning_info(w)  # for debugging
                if stdev >= 0.4:  # average displacement is roughly 1.6 * stdev
                    assert (
                        "Detected atoms far from the defect site (>6.62 Å) with major displacements ("
                        ">0.5 Å) in the defect supercell. This likely indicates a mismatch"
                    ) in str(w[-1].message)
                assert np.allclose(
                    defect_site_in_bulk.frac_coords,
                    defect_entry.defect_supercell_site.frac_coords,
                    atol=stdev * 3,
                )
                assert np.allclose(
                    defect_site.frac_coords, defect_entry.defect_supercell_site.frac_coords, atol=stdev * 3
                )
                assert np.allclose(
                    defect.site.frac_coords, defect_entry.defect_supercell_site.frac_coords, atol=stdev * 3
                )
                assert defect_site_index == defect_entry.calculation_metadata["defect_site_index"]
                assert bulk_site_index == defect_entry.calculation_metadata["bulk_site_index"]

    def test_point_symmetry_periodicity_breaking(self):
        """
        Test point symmetry determination in periodicity-breaking supercells,
        with the ``point_symmetry_from_structure`` function from
        ``doped.utils.symmetry``.

        The ZnS non-diagonal supercell here breaks the translational symmetry
        of the host crystal, which prevents defect point symmetry determination
        with global space-group analyses (``spglib`` gives ``C1`` for all
        defects here, even for the unrelaxed defect structures), and stenciling
        to a periodicity-restoring supercell is also not possible (different
        lattice definition / supercell tiling) -- but the local isometry
        analysis in ``point_symmetry_from_defect_entry`` /
        ``point_symmetry_from_structure`` handles it fine.

        Note that this symmetry handling is mostly tested through the
        ``DefectThermodynamics.get_symmetries_and_degeneracies()`` tests in
        ``test_thermodynamics.py``.
        """
        dp, _warnings = _create_dp_and_capture_warnings(self.ZnS_DATA_DIR, dielectric=8.9)
        assert len(dp.defect_dict) == 17

        # site multiplicities must satisfy the orbit-stabilizer relation against the determined bulk site
        # symmetry: multiplicity x |site point group| == |host point group| (24, Td, for this F-43m host):
        from doped.utils.symmetry import group_order_from_schoenflies, schoenflies_from_structure

        host_pg_order = group_order_from_schoenflies(
            schoenflies_from_structure(next(iter(dp.defect_dict.values())).bulk_supercell)
        )
        assert host_pg_order == 24  # Td
        for name, defect_entry in dp.defect_dict.items():
            bulk_site_symmetry = defect_entry.calculation_metadata.get("bulk site symmetry")
            if bulk_site_symmetry is None:
                continue
            multiplicity = defect_entry.defect.multiplicity
            assert multiplicity * group_order_from_schoenflies(bulk_site_symmetry) == host_pg_order, (
                f"{name}: multiplicity {multiplicity} x |{bulk_site_symmetry}| != {host_pg_order}"
            )

        for name, defect_entry in dp.defect_dict.items():
            print(f"Checking symmetry for {name}")
            bulk_site_symmetry = defect_entry.calculation_metadata["bulk site symmetry"]
            assert bulk_site_symmetry in ["Td", "C3v", "Cs", "C1"]
            unrelaxed_defect_structure = defect_entry.calculation_metadata["unrelaxed_defect_structure"]

            with warnings.catch_warnings(record=True) as w:
                # unrelaxed defect structure symmetries are determined _exactly_ in this
                # periodicity-breaking supercell (global spglib analysis gives C1 for all!):
                assert (
                    point_symmetry_from_structure(
                        unrelaxed_defect_structure, defect_entry.bulk_supercell, symprec=0.01
                    )
                    == bulk_site_symmetry
                )
                # and also fully reference-free (no bulk structure!), given an approximate defect position
                # (only needs to be accurate to ~1 Å):
                assert (
                    point_symmetry_from_structure(
                        unrelaxed_defect_structure,
                        defect_position=defect_entry.sc_defect_frac_coords,
                        symprec=0.01,
                    )
                    == bulk_site_symmetry
                )
                assert (
                    point_symmetry_from_structure(
                        defect_entry.defect_supercell, defect_entry.bulk_supercell, relaxed=False
                    )
                    == bulk_site_symmetry
                )
            _print_warning_info(w)
            assert not w

        # relaxed defect point symmetries; proper subgroups of the bulk site symmetry for vacancies and
        # substitutions (also tested via ``get_symmetries_and_degeneracies`` in
        # ``test_ZnS_non_diagonal_NKRED_mismatch``):
        assert (
            point_symmetry_from_structure(
                dp.defect_dict["vac_1_Zn_0"].defect_supercell,
                bulk_structure=dp.defect_dict["vac_1_Zn_0"].bulk_supercell,
                symprec=0.15,  # noisy structure, in very small supercell
            )
            == "Cs"
        )
        assert (
            point_symmetry_from_structure(
                dp.defect_dict["sub_1_Al_on_Zn_1"].defect_supercell,
                bulk_structure=dp.defect_dict["sub_1_Al_on_Zn_1"].bulk_supercell,
            )
            == "Td"
        )

        # the bulk site symmetry (`relaxed=False`) requires a bulk reference structure:
        with pytest.raises(RuntimeError) as excinfo:
            point_symmetry_from_structure(dp.defect_dict["vac_1_Zn_0"].defect_supercell, relaxed=False)
        assert "Please also supply the unrelaxed bulk structure" in str(excinfo.value)

    def test_point_symmetry_periodicity_breaking_ytos(self):
        """
        Test relaxed symmetry determination for defects in a periodicity-
        breaking YTOS supercell, which is handled directly by the local
        isometry analysis in ``point_symmetry_from_defect_entry``.

        Previously this was handled by attempting to stencil the relaxed defect
        geometry into a periodicity-restoring supercell (giving e.g. ``C2h``
        for ``O_i_D4h_0`` here if not attempted), which was slower and not
        guaranteed to succeed (e.g. for the ZnS supercell above, with mis-
        matching lattice definitions).
        """
        bulk = Structure.from_file(f"{self.YTOS_EXAMPLE_DIR}/Bulk/POSCAR")
        primitive = get_primitive_structure(bulk)
        YTOS_defect_gen = DefectsGenerator(
            primitive * [3, 3, 1],
            generate_supercell=False,
        )

        with warnings.catch_warnings(record=True) as w:
            parse_symmetry_and_degeneracy_metadata(YTOS_defect_gen["O_i_D4h_0"])
        _print_warning_info(w)
        assert not w

        assert YTOS_defect_gen["O_i_D4h_0"].calculation_metadata["relaxed point symmetry"] == "D4h"
        assert YTOS_defect_gen["O_i_D4h_0"].calculation_metadata["bulk site symmetry"] == "D4h"
        assert "periodicity_breaking_supercell" not in YTOS_defect_gen["O_i_D4h_0"].calculation_metadata
        assert YTOS_defect_gen["O_i_D4h_0"].degeneracy_factors["orientational degeneracy"] == 1.0

    def test_local_point_symmetry_determination(self):
        """
        Directly test the local isometry analysis machinery underlying
        ``point_symmetry_from_structure``/``point_symmetry_from_defect_entry``:
        synthetic distortions with known ground-truth symmetries (in the
        periodicity-breaking ZnS supercell, where global space-group analysis
        gives C1 for everything), robustness to approximate defect positions,
        point group identification from symmetry operation sets, and position-
        error sweeps on the real relaxed ZnS defect supercells (with bulk
        reference, reference-free, and fully-auto position guessing).

        Note that, as mentioned in ``test_ZnS_non_diagonal_NKRED_mismatch``,
        these ZnS non-diagonal supercells are a particularly difficult test
        case, due to the very small supercell (~7.5 Å min-image distance) and
        noisy structures, so highly symprec-dependent.
        """
        from shakenbreak.distortions import rattle

        from doped.utils.symmetry import (
            _bulk_cartesian_rotations,
            _pointgroup_profile_table,
            _schoenflies_from_cartesian_ops,
            get_sga,
            local_point_symmetry,
        )

        # point groups are identified from the (determinant, trace) profiles of the operation sets, which
        # are unique across all 32 crystallographic point groups:
        assert len(_pointgroup_profile_table()) == 32

        thermo = loadfn(os.path.join(self.ZnS_DATA_DIR, "ZnS_thermo.json"))
        entry = thermo.defect_entries["vac_1_Zn_0"]
        unrelaxed_defect_structure = entry.calculation_metadata["unrelaxed_defect_structure"]
        center_frac = entry.sc_defect_frac_coords
        center_cart = unrelaxed_defect_structure.lattice.get_cartesian_coords(center_frac)

        # candidate rotations from the bulk supercell = the host crystal point group (Td for zinc-blende
        # ZnS), in the Cartesian frame -- independent of the supercell shape:
        zns_rotations = _bulk_cartesian_rotations(entry.bulk_supercell)
        assert len(zns_rotations) == 24
        assert _schoenflies_from_cartesian_ops(zns_rotations) == "Td"

        # i) symmetric breathing distortion (+0.2 Å radial on the neighbours) plus SnB rattle (0.01 Å
        # stdev) -> retains the Td site symmetry (at default symprec=0.1 > noise level):
        breathing = unrelaxed_defect_structure.copy()
        nn_sites = [(site.index, site.coords) for site in breathing.get_sites_in_sphere(center_cart, 3.0)]
        for idx, image_coords in nn_sites:  # breathing distortion
            vec = image_coords - center_cart
            breathing.translate_sites([idx], vec / np.linalg.norm(vec) * 0.2, frac_coords=False)  # +0.2 Å
        breathing = rattle(breathing, stdev=0.01, seed=42)  # random noise (rattle)
        assert point_symmetry_from_structure(breathing, entry.bulk_supercell) == "Td"
        # and fully reference-free (no bulk), with an approximate defect position:
        assert point_symmetry_from_structure(breathing, defect_position=center_frac) == "Td"
        # A spglib failure in the optional global cross-check must not discard the local result:
        from pymatgen.symmetry.analyzer import SymmetryUndeterminedError

        with patch("doped.utils.symmetry.get_sga", side_effect=SymmetryUndeterminedError("test")):
            assert point_symmetry_from_structure(breathing, defect_position=center_frac) == "Td"

        # ii) symmetry-lowering distortion: pull _one_ neighbour towards the vacancy by 0.4 Å -> C3v:
        c3v_distorted = unrelaxed_defect_structure.copy()
        idx, image_coords = nn_sites[0]
        vec = center_cart - image_coords  # towards vacancy
        c3v_distorted.translate_sites([idx], vec / np.linalg.norm(vec) * 0.4, frac_coords=False)
        assert point_symmetry_from_structure(c3v_distorted, entry.bulk_supercell) == "C3v"
        assert point_symmetry_from_structure(c3v_distorted, defect_position=center_frac) == "C3v"

        # iii) robustness to approximate defect positions: the defect position input is only used to place
        # the local analysis region (with the symmetry centre itself derived from the determined
        # operations, and the analysis re-run recentred on the derived and/or displaced-motif evidence
        # centres when they differ significantly from the initial centre guess). An explicitly provided
        # ``defect_frac_coords`` is otherwise respected (it may deliberately target a specific site, e.g.
        # in a defect complex or multi-defect cell), so the guess must lie within ~``centre_error_range``
        # (1.5 Å default) of the true centre. Track the current tolerance ceiling and crossover point:
        # recovered up to 1.4 Å off the true site here, while beyond ~``centre_error_range`` the stranded
        # subgroup's ops-derived centre is self-consistently wrong (the C3v fixed-point set is a line
        # through the offset position), so the recentring re-runs cannot recover the true site and a
        # spuriously lowered symmetry (currently C3v) is returned -- pinned to track tolerance changes:
        offset_direction = np.array([0.5, 0.5, 0.3]) / np.linalg.norm([0.5, 0.5, 0.3])
        for offset_magnitude in [0.3, 0.77, 1.4, 1.5, 2.0]:
            offset_frac = unrelaxed_defect_structure.lattice.get_fractional_coords(
                center_cart + offset_magnitude * offset_direction
            )
            symbol, ops, info = local_point_symmetry(
                breathing, entry.bulk_supercell, defect_frac_coords=offset_frac
            )
            if offset_magnitude <= 1.4:  # recovers the true site and symmetry
                assert symbol == "Td", f"{offset_magnitude} Å: expected Td, got {symbol}"
                assert len(ops) == 24
                assert np.linalg.norm(info["centre_cart"] - center_cart) < 0.1  # derived = true site
            else:  # beyond ~``centre_error_range`` -- spuriously lowered (currently C3v):
                assert len(ops) < 24, f"{offset_magnitude} Å: expected lowered symmetry, got {symbol}"
                assert symbol == "C3v"
                assert len(ops) == 6

        symbol, ops, _info = local_point_symmetry(  # and an offset (0.3 Å) guess, C3v-distorted cell:
            c3v_distorted,
            entry.bulk_supercell,
            defect_frac_coords=unrelaxed_defect_structure.lattice.get_fractional_coords(
                center_cart + 0.3 * offset_direction
            ),
        )
        assert symbol == "C3v"
        assert len(ops) == 6

        # for unknown or poor position guesses with a bulk reference available, ``defect_frac_coords``
        # should instead be omitted -- the cluster centre is then auto-determined from bulk vs defect
        # structure comparison (``defect_site_from_structures``), giving exact recovery independent of any
        # position input:
        symbol, ops, info = local_point_symmetry(breathing, entry.bulk_supercell)
        assert symbol == "Td"
        assert len(ops) == 24
        assert np.linalg.norm(info["centre_cart"] - center_cart) < 0.1

        # iv) fully reference-free path (``bulk_supercell=None``), calling ``local_point_symmetry``
        # directly (rather than via the ``point_symmetry_from_structure`` wrapper used in (i)/(ii) above)
        # so the returned operations can also be checked; candidate rotations are then generated purely
        # from the local atomic geometry (``_candidate_rotations_from_cluster``), with no bulk crystal
        # reference used at all. Covers the Td and C3v cases from (i)/(ii) above, plus a third,
        # lower-symmetry case:
        symbol, ops, _info = local_point_symmetry(breathing, defect_frac_coords=center_frac)
        assert symbol == "Td"
        assert len(ops) == 24
        symbol, ops, _info = local_point_symmetry(c3v_distorted, defect_frac_coords=center_frac)
        assert symbol == "C3v"
        assert len(ops) == 6

        # a third, lower-symmetry case: pulling _two_ (of the four, symmetry-equivalent under Td)
        # tetrahedral neighbours in towards the vacancy by 0.4 Å (rather than just one as in (ii) above) is
        # the next step in the standard tetrahedral descent-of-symmetry series (Td -> C3v -> C2v -> Cs ->
        # C1), giving C2v:
        c2v_distorted = unrelaxed_defect_structure.copy()
        for idx, image_coords in nn_sites[:2]:
            vec = center_cart - image_coords
            c2v_distorted.translate_sites([idx], vec / np.linalg.norm(vec) * 0.4, frac_coords=False)
        assert point_symmetry_from_structure(c2v_distorted, entry.bulk_supercell) == "C2v"  # sanity check
        symbol, ops, _info = local_point_symmetry(c2v_distorted, defect_frac_coords=center_frac)
        assert symbol == "C2v"
        assert len(ops) == 4

        # Note: an explicitly provided (approximate) input position is corrected only by the recentring
        # re-run on the ops-derived centre -- the auto-determined defect site is deliberately not retried
        # (respecting explicit centre choices; see (iii) above), and the reference-free path has no
        # structure-comparison site anyway. In a single pass, a centre error ``d`` requires a fixing
        # translation of up to ~``2*d`` per operation (``(R - I)`` applied to the offset), which must
        # satisfy the candidate translation bound ``|t| <= t_max = 2*centre_error_range + 2*symprec``; the
        # guess must therefore lie within ~``centre_error_range`` of the true symmetry centre. The
        # recentring re-runs typically extend this somewhat (recovering the 1.62 Å-off guess below), but
        # beyond ~2 Å the reference-free analysis returns a spuriously `lowered` symmetry -- a
        # certified-but-off-centre subgroup can have a self-consistent fixed point near the wrong input
        # position, leaving the residual offset unobservable from the operations alone. This is mitigated
        # in the ``point_symmetry_from_structure`` wrapper by cross-checking the reference-free local
        # result against global spglib analysis of the defect supercell, taking the higher-symmetry result
        # (each approach can only spuriously `lower` the true symmetry, `in the noise free limit`). Global
        # analysis gives C1 in this periodicity-breaking ZnS supercell, so demonstrate with a
        # (non-periodicity-breaking) cubic conventional supercell and low noise (0.01 Å stdev; global
        # spglib analysis requires `max` deviations within ``symprec`` so is much less noise-tolerant than
        # the local isometry analysis), with a position guess beyond the single-pass
        # ~``centre_error_range`` tolerance (1.62 Å off), recovered by the ops-derived recentring re-run:
        conv_structure = get_sga(
            get_primitive_structure(entry.bulk_supercell)
        ).get_conventional_standard_structure()
        cubic = conv_structure * 2  # 64-atom cubic supercell
        vac_index = cubic.indices_from_symbol("Zn")[0]
        cubic_center_cart = cubic[vac_index].coords.copy()
        cubic.remove_sites([vac_index])
        for site in cubic.get_sites_in_sphere(cubic_center_cart, 3.0):  # breathing mode, as in (i)
            vec = site.coords - cubic_center_cart
            cubic.translate_sites([site.index], vec / np.linalg.norm(vec) * 0.2, frac_coords=False)
        cubic = rattle(cubic, stdev=0.01, seed=42)
        symbol, ops, info = local_point_symmetry(
            cubic,
            defect_frac_coords=cubic.lattice.get_fractional_coords(
                cubic_center_cart + np.array([1.2, 0.9, 0.6])  # 1.62 Å off
            ),
        )
        assert symbol == "Td"  # recovered by the ops-derived recentring re-run
        assert len(ops) == 24
        assert np.linalg.norm(info["centre_cart"] - cubic_center_cart) < 0.1
        assert (
            point_symmetry_from_structure(
                cubic,
                defect_position=cubic_center_cart + np.array([1.2, 0.9, 0.6]),  # 1.62 Å off
                coords_are_cartesian=True,
            )
            == "Td"
        )

        # track the current reference-free tolerance ceiling: the ops-derived re-run recovers the true
        # centre up to ~2.2 Å; beyond that the first-pass subgroup's fixed point carries no information
        # along its free directions (e.g. along its rotation axis), and there is no bulk reference to
        # recentre with, so local analysis alone returns a spuriously lowered symmetry -- pinned here to
        # track future tolerance changes -- while the wrapper's global cross-check still recovers Td in
        # this (non-periodicity-breaking) cell:
        offset_direction = np.array([1.2, 0.9, 0.6]) / np.linalg.norm([1.2, 0.9, 0.6])
        for offset_magnitude in [2.0, 2.2, 2.5, 3.0]:
            offset = offset_magnitude * offset_direction
            symbol, ops, _info = local_point_symmetry(
                cubic, defect_frac_coords=cubic.lattice.get_fractional_coords(cubic_center_cart + offset)
            )
            if offset_magnitude <= 2.2:  # still recovers
                assert symbol == "Td", f"{offset_magnitude} Å: expected Td, got {symbol}"
                assert len(ops) == 24
            else:  # beyond ceiling -- spuriously lowered (currently C3v)
                assert len(ops) < 24, f"{offset_magnitude} Å: expected lowered symmetry, got {symbol}"
            assert (
                point_symmetry_from_structure(
                    cubic, defect_position=cubic_center_cart + offset, coords_are_cartesian=True
                )
                == "Td"
            )

        # v) the symmetry-analysis cluster centre and derived defect symmetry centre are stored in the
        # calculation metadata (as fractional coordinates) when determined from a DefectEntry:
        point_symmetry_from_defect_entry(entry, relaxed=True)
        for key in ["symmetry cluster centre", "defect symmetry centre"]:  # within 1 Å of defect site:
            frac_sep = (np.asarray(entry.calculation_metadata[key]) - center_frac + 0.5) % 1 - 0.5
            assert np.linalg.norm(entry.bulk_supercell.lattice.get_cartesian_coords(frac_sep)) < 1.0

        # vi) centre-position-error sweeps on the _real_ relaxed ZnS defect supercells: unlike the
        # synthetic cases above these carry real DFT relaxation noise, and the periodicity-breaking
        # supercell means global spglib analysis gives C1 -- so the wrapper's global cross-check cannot
        # rescue local misassignments here and the local analysis must stand on its own. With a bulk
        # reference, omitting ``defect_frac_coords`` (recommended when the position is not precisely
        # known) auto-determines the centre by structure comparison, reproducing the exact-position labels
        # for all entries; explicitly provided positions are respected (no auto-site retry; see (iii)),
        # with labels stable under input position errors up to ~0.5 Å for all entries, except two
        # documented knife-edge flips at 0.77 Å: ``vac_1_Zn_-2`` and ``vac_2_S_2`` have borderline
        # distortions (second-shell site spreads ~``symprec``), where sub-``symprec`` centre shifts
        # legitimately flip between neighbouring groups in the tetrahedral descent-of-symmetry series.
        # Note that this knife-edge sensitivity is mostly a
        # consequence of the extremely-small ZnS test supercells (min-image ~7.7 Å, so local cluster radius
        # ~3.8 Å -- barely spanning two coordination shells, leaving few atoms to certify against) rather
        # than an inaccuracy of the local isometry approach: the other (larger-supercell) test systems here
        # and in ``test_thermodynamics`` (cluster radii >= ~5.4 Å) show far less sensitivity, with labels
        # fully stable under centre-offset and parameter sweeps -- as expected for production-scale
        # supercells (min-image >= 10 Å). Reference-free, labels are stable to ~0.5 Å for all entries,
        # degrading beyond ~1 Å (tracked below) -- a tighter practical ceiling than the ~2.2 Å synthetic
        # one in (iv), due to the real relaxation noise. Labels with fully-auto positions
        # (``guess_defect_position``; ~0.7-3.4 Å off the true site for these intrinsic vacancies, exact for
        # the extrinsic Al defects) also match the exact-position reference-free labels, except the
        # knife-edge ``vac_1_Zn_-2`` and ``vac_2_S_1`` cases (guess errors of ~0.7 Å and ~2.5 Å here,
        # near/beyond the ~1 Å real-data ceiling tracked below):
        offset_direction = np.array([1.2, 0.9, 0.6]) / np.linalg.norm([1.2, 0.9, 0.6])
        with_bulk_flips = set()
        auto_guess_flips = set()
        for name, defect_entry in thermo.defect_entries.items():
            defect_sc = defect_entry.defect_supercell
            site_frac = defect_entry.defect_supercell_site.frac_coords
            site_cart = defect_sc.lattice.get_cartesian_coords(site_frac)

            ref_symbol, _ops, _info = local_point_symmetry(
                defect_sc, defect_entry.bulk_supercell, defect_frac_coords=site_frac
            )
            symbol, _ops, _info = local_point_symmetry(defect_sc, defect_entry.bulk_supercell)
            assert symbol == ref_symbol, f"{name}: auto-centre flip {ref_symbol}->{symbol}"
            for offset_magnitude in [0.3, 0.5, 0.77]:
                offset_frac = defect_sc.lattice.get_fractional_coords(
                    site_cart + offset_magnitude * offset_direction
                )
                symbol, _ops, _info = local_point_symmetry(
                    defect_sc, defect_entry.bulk_supercell, defect_frac_coords=offset_frac
                )
                if symbol != ref_symbol:
                    with_bulk_flips.add((name, offset_magnitude))

            ref_free_symbol, _ops, _info = local_point_symmetry(defect_sc, defect_frac_coords=site_frac)
            offset_frac = defect_sc.lattice.get_fractional_coords(site_cart + 0.5 * offset_direction)
            symbol, _ops, _info = local_point_symmetry(defect_sc, defect_frac_coords=offset_frac)
            assert symbol == ref_free_symbol, f"{name}: 0.5 Å ref-free flip {ref_free_symbol}->{symbol}"

            symbol, _ops, _info = local_point_symmetry(defect_sc)  # position auto-guessed (SOAP)
            if symbol != ref_free_symbol:
                auto_guess_flips.add(name)

        assert with_bulk_flips == {("vac_1_Zn_-2", 0.77)}
        assert auto_guess_flips == {"vac_2_S_1"}  # ~2.5 Å guess error

        # track the current reference-free tolerance ceiling on real relaxed data (cf. the ~2.2 Å synthetic
        # ceiling in (iv)): stable to ~1.5 Å (extended from ~1.0 Å by the beyond-coverage centre-evidence
        # recentring), spuriously lowered at ~2 Å (again a ceiling set mostly by the small ZnS supercells
        # -- see the small-cell note above -- rather than the approach itself):
        sub_entry = thermo.defect_entries["sub_1_Al_on_Zn_0"]
        sub_sc = sub_entry.defect_supercell
        sub_cart = sub_sc.lattice.get_cartesian_coords(sub_entry.defect_supercell_site.frac_coords)
        for offset_magnitude, expected_n_ops in [(1.0, 24), (1.5, 24), (2.0, "<24")]:
            symbol, ops, _info = local_point_symmetry(
                sub_sc,
                defect_frac_coords=sub_sc.lattice.get_fractional_coords(
                    sub_cart + offset_magnitude * offset_direction
                ),
            )
            if expected_n_ops == 24:
                assert symbol == "Td", f"{offset_magnitude} Å: expected Td, got {symbol}"
                assert len(ops) == 24
            else:  # beyond ceiling -- spuriously lowered (currently C3v)
                assert len(ops) < 24, f"{offset_magnitude} Å: expected lowered symmetry, got {symbol}"
                assert symbol == "C3v"
                assert len(ops) == 6

    def test_point_symmetry_from_structure_complex_positions(self):
        """
        Test bulk-reference-free point symmetry analysis of defect complexes,
        with the positions of each constituent point defect given as
        ``defect_position`` (and so analysed together).

        Uses (unrelaxed) ``v_Cd`` + ``Zn_Te`` / ``v_Te`` pairs in a 64-atom
        CdTe supercell, with known complex point groups: C3v for pairs along
        <111>, Cs otherwise.
        """
        from doped.utils.symmetry import schoenflies_from_structure

        bulk = self.prim_cdte * [[-2, 2, 2], [2, -2, 2], [2, 2, -2]]  # 64-atom cubic supercell
        cd_idx = next(i for i, site in enumerate(bulk) if site.specie.symbol == "Cd")
        offsets = np.array([[0.3, -0.3, 0.2], [-0.2, 0.3, 0.3]])  # ~0.5 Å each
        for distance, expected in [(2.83, "C3v"), (5.42, "Cs"), (7.13, "Cs"), (8.50, "C3v")]:
            te_idx = next(
                i
                for i, site in enumerate(bulk)
                if site.specie.symbol == "Te" and abs(bulk.get_distance(cd_idx, i) - distance) < 0.05
            )
            positions = bulk.frac_coords[[cd_idx, te_idx]]
            rough_positions = bulk.cart_coords[[cd_idx, te_idx]] + offsets  # approximate, and Cartesian
            for partner in ["Zn_Te", "v_Te"]:
                structure = bulk.copy()
                if partner == "Zn_Te":
                    structure.replace(te_idx, "Zn")
                structure.remove_sites([cd_idx] if partner == "Zn_Te" else [cd_idx, te_idx])

                assert point_symmetry_from_structure(structure, bulk) == expected  # with bulk reference
                assert point_symmetry_from_structure(structure, defect_position=positions) == expected
                assert (
                    point_symmetry_from_structure(
                        structure, defect_position=rough_positions, coords_are_cartesian=True
                    )
                    == expected
                )

        # for complexes spanning half the supercell or more, periodic images can add symmetry which the
        # complex itself lacks (here D2d for the periodic array vs C2v), so no global cross-check is
        # applied:
        zn_idx = next(
            i
            for i, site in enumerate(bulk)
            if site.specie.symbol == "Cd" and abs(bulk.get_distance(cd_idx, i) - 6.54) < 0.05
        )
        structure = bulk.copy()
        structure.replace(zn_idx, "Zn")
        structure.remove_sites([cd_idx])
        assert schoenflies_from_structure(structure) == "D2d"
        assert (
            point_symmetry_from_structure(structure, defect_position=bulk.frac_coords[[cd_idx, zn_idx]])
            == "C2v"
        )

        # with a bulk reference, a pair with several equidistant periodic images (here two vacancies half a
        # face diagonal apart) needs the cluster centre and constituent sites to be taken from the same
        # image:
        cd2_idx = next(
            i
            for i, site in enumerate(bulk)
            if site.specie.symbol == "Cd" and abs(bulk.get_distance(cd_idx, i) - 9.25) < 0.05
        )
        structure = bulk.copy()
        structure.remove_sites([cd_idx, cd2_idx])
        assert point_symmetry_from_structure(structure, bulk) == "C2v"

    def test_local_point_symmetry_rigidly_offset_vacancy(self):
        """
        Test that the point symmetry of a (symmetric) vacancy is correctly
        determined when the defect supercell is rigidly offset from the bulk
        supercell (e.g. from a small drift during relaxation), including for
        tight ``symprec`` values.
        """
        bulk = (
            Structure.from_spacegroup(
                "F-43m", np.eye(3) * 6.55, ["Cd", "Te"], [[0, 0, 0], [0.25, 0.25, 0.25]]
            )
            * 2
        )
        direction = np.array([0.6, 0.3, 0.74]) / np.linalg.norm([0.6, 0.3, 0.74])
        for offset in [0, 0.01, 0.03, 0.06]:
            defect = bulk.copy()
            defect.remove_sites([0])
            defect.translate_sites(range(len(defect)), offset * direction, frac_coords=False)
            for symprec in [0.01, 0.03, 0.1]:
                print(f"Testing offset = {offset} Å, symprec = {symprec}")
                assert local_point_symmetry(defect, bulk, symprec=symprec)[0] == "Td"

    def test_local_point_symmetry_no_composition_difference(self):
        """
        Test ``local_point_symmetry`` for a local distortion with no
        composition difference to the bulk supercell (e.g. a polaron), where
        the position is estimated using the bulk reference (as
        ``defect_site_from_structures`` cannot be used).
        """
        from doped.utils.symmetry import local_point_symmetry

        bulk = Structure.from_file(f"{self.YTOS_EXAMPLE_DIR}/Bulk/POSCAR")
        # polaron-like structure; Ti-O bonds contracted around one Ti site, with some noise on all sites:
        ti_idx = next(i for i, site in enumerate(bulk) if site.specie.symbol == "Ti")
        cart_coords = bulk.cart_coords + np.random.default_rng(0).normal(0, 0.01, (len(bulk), 3))
        for neighbour in bulk.get_neighbors(bulk[ti_idx], 2.3):
            cart_coords[neighbour.index] -= 0.08 * (neighbour.coords - bulk[ti_idx].coords)
        polaron_supercell = Structure(bulk.lattice, bulk.species, cart_coords, coords_are_cartesian=True)

        symbol, _ops, info = local_point_symmetry(polaron_supercell, bulk)
        assert symbol == "C4v"  # Ti site symmetry in YTOS
        centre_frac_coords = bulk.lattice.get_fractional_coords(info["centre_cart"])
        assert bulk.lattice.get_distance_and_image(centre_frac_coords, bulk[ti_idx].frac_coords)[0] < 0.2
        explicit_symbol, *_ = local_point_symmetry(
            polaron_supercell, bulk, defect_frac_coords=bulk[ti_idx].frac_coords
        )
        assert explicit_symbol == symbol

    def test_local_symmetry_symprec_monotonicity(self):
        """
        Determined local point symmetries should be non-decreasing with
        ``symprec``, outside the warned too-small-supercell regime (see the
        ``local_point_symmetry`` docstring).

        Swept here for the historically regression-prone `displaced-motif` edge
        cases -- split/displaced interstitials whose recorded sites sit ~1 Å+
        from their symmetry centres, recovered only via the beyond-coverage
        certified ops recentring re-runs.
        """
        from doped.utils.symmetry import local_point_symmetry

        ZGO_thermo = loadfn(os.path.join(EXAMPLE_DIR, "ZGO/ZGO_thermo.json.gz"))
        STO_thermo = loadfn(os.path.join(self.SrTiO3_DATA_DIR, "STO_wo_Al_thermo.json.gz"))
        edge_cases = {  # (thermo, entry name): expected symbols per symprec swept below
            (ZGO_thermo, "Zn_i_Td_+2"): ["Cs", "C2v", "C2v", "C2v", "C2v", "C2v"],  # split interstitial,
            # with recorded site ~1.2 Å off the motif symmetry centre
            (STO_thermo, "Int_Sr_1_2"): ["C4v", "C4v", "C4v", "D4h", "D4h", "D4h"],
            (STO_thermo, "Int_Sr_1_1"): ["C4v", "C4v", "D4h", "D4h", "D4h", "D4h"],
        }
        symprecs = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]  # symprec = 1.0 excluded; too-small warned regime
        for (thermo, entry_name), expected_symbols in edge_cases.items():
            entry = thermo.defect_entries[entry_name]
            orders = []
            for symprec, expected_symbol in zip(symprecs, expected_symbols, strict=True):
                with warnings.catch_warnings(record=True) as w:
                    symbol, ops, _info = local_point_symmetry(
                        entry.defect_supercell,
                        entry.bulk_supercell,
                        defect_frac_coords=entry.sc_defect_frac_coords,
                        symprec=symprec,
                    )
                assert not w, f"{entry_name} @ {symprec}: {[str(warning.message) for warning in w]}"
                assert symbol == expected_symbol, f"{entry_name} @ {symprec}: {symbol}"
                orders.append(len(ops))
            assert orders == sorted(orders), f"{entry_name}: non-monotonic group orders {orders}"

    def test_bulk_defect_compatibility_checks(self):
        """
        Test our bulk/defect INCAR/POSCAR/KPOINTS/POTCAR compatibility checks.

        Note that _compatible_ cases are indirectly tested above, by checking
        the number of warnings is as expected (i.e. no compatibility warnings
        when matching defect/bulk settings used).
        """
        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            DefectParser.from_paths(
                defect_path=f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_Unperturbed_1/vasp_ncl",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=9.13,
                skip_corrections=True,
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            )
            _print_warning_info(w)
            assert len(w) == 1
            assert all(
                i in str(w[-1].message)
                for i in [
                    "There are mismatching INCAR tags for your defect and bulk calculations",
                    "[('ADDGRID', False, True)]",
                ]
            )

        # edit vasprun.xml.gz to have different INCAR tags:
        with (
            gzip.open(
                f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_Unperturbed_1/vasp_ncl/vasprun.xml.gz", "rb"
            ) as f_in,
            open("./vasprun.xml", "wb") as f_out,
        ):
            shutil.copyfileobj(f_in, f_out)

        # open vasprun.xml, edit ENCUT and add LDAU to INCAR but with default value:
        with open("./vasprun.xml") as f:  # line 11 (10 in python indexing) is start of INCAR
            lines = f.readlines()
            for i, line in enumerate(lines):
                if '<i name="ENCUT">' in line:
                    lines[i] = lines[i].replace("450", "500")
                    break

            new_vr_lines = [*lines[:11], '  <i type="logical" name="LDAU"> F  </i>\n', *lines[11:]]

        with open("./vasprun.xml", "w") as f_out:
            f_out.writelines(new_vr_lines)

        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            DefectParser.from_paths(
                defect_path=".",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=9.13,
                skip_corrections=True,
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            )
            _print_warning_info(w)
            assert len(w) == 1
            assert all(
                i in str(w[-1].message)
                for i in [
                    "There are mismatching INCAR tags for your defect and bulk calculations",
                    "[('ENCUT', 500.0, 450.0), ('ADDGRID', False, True)]",
                ]
            )

        # edit KPOINTS:
        for i, line in enumerate(lines):  # vasprun lines already loaded above
            if "   <v>       0.50000000       0.50000000       0.50000000 </v>" in line:
                lines[i] = lines[i].replace("0.500000", "0.125")
                break

        with open("./vasprun.xml", "w") as f_out:
            f_out.writelines(lines)

        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            DefectParser.from_paths(
                defect_path=".",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=9.13,
                skip_corrections=True,
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            )
            _print_warning_info(w)
            assert len(w) == 2  # now INCAR and KPOINTS warnings!
            assert any(
                all(
                    i in str(warning.message)
                    for i in [
                        "The KPOINTS for your defect and bulk calculations do not match",
                        "[0.125, 0.125, 0.125]",
                    ]
                )
                for warning in w
            )

        # edit POTCAR symbols:
        for i, line in enumerate(lines):  # vasprun lines already loaded above
            if "PAW_PBE Cd 06Sep2000" in line:
                lines[i] = lines[i].replace("Cd", "Cd_GW")
                break

        with open("./vasprun.xml", "w") as f_out:
            f_out.writelines(lines)

        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            DefectParser.from_paths(
                defect_path=".",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=9.13,
                skip_corrections=True,
                charge_state=+1,  # manually specify charge state here, as our edited POTCAR doesn't exist
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            )
            _print_warning_info(w)
            assert len(w) == 3  # now INCAR and KPOINTS and POTCAR warnings!
            assert any(
                all(
                    i in str(warning.message)
                    for i in [
                        "The POTCAR symbols for your defect and bulk calculations do not match",
                        "PAW_PBE Cd 06Sep2000",
                        "PAW_PBE Cd_GW 06Sep2000",
                    ]
                )
                for warning in w
            )

        # edit POSCAR volume:
        for i, line in enumerate(lines[-1000:]):  # vasprun lines already loaded above
            if "13.08676800" in line:
                lines[i + len(lines) - 1000] = line.replace("13.08676800", "3000")  # went to the year 3000
                break

        with open("./vasprun.xml", "w") as f_out:
            f_out.writelines(lines)

        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            DefectParser.from_paths(
                defect_path=".",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                dielectric=9.13,
                skip_corrections=True,
                charge_state=+1,  # manually specify charge state here, as our edited POTCAR doesn't exist
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
            )
            _print_warning_info(w)
            assert any(
                "The defect and bulk supercells are not the same size, having volumes of 513790.5 and "
                "2241.3 Å^3 respectively." in str(warning.message)
                for warning in w
            )

    def test_calculation_comparison_functions(self):
        """
        Test the public ``compare_incar_tags``, ``compare_kpoints`` and
        ``compare_potcar_symbols`` functions in ``doped.utils.parsing``.
        """
        # ``compare_incar_tags`` compares in both directions, taking the VASP default for missing tags:
        assert compare_incar_tags({"ENCUT": 500, "LHFCALC": True}, {"ENCUT": 500}, warn=False) == [
            ("LHFCALC", True, False)
        ]
        assert compare_incar_tags({"ENCUT": 500}, {"ENCUT": 500, "LHFCALC": True}, warn=False) == [
            ("LHFCALC", False, True)
        ]
        # and is order-independent for mixed string/numeric values:
        assert compare_incar_tags({"ENCUT": "500"}, {"ENCUT": 500}) == []
        assert compare_incar_tags({"ENCUT": 500}, {"ENCUT": "500"}) == []
        # trailing ``INCAR`` comments (which ``VASP`` writes into the ``vasprun.xml`` value) are ignored:
        assert compare_incar_tags({"PREC": "Accurate  ! precision level"}, {"PREC": "Accurate"}) == []
        # ``VASP`` leading-character abbreviations are resolved where unambiguous:
        assert compare_incar_tags({"PREC": "A"}, {"PREC": "Accurate"}) == []
        assert compare_incar_tags({"LREAL": "A"}, {"LREAL": "Auto"}) == []
        assert compare_incar_tags({"PRECFOCK": "N"}, {"PRECFOCK": "Normal"}) == []
        # but not for tags where this would be ambiguous (e.g. ``GGA``: ``LI``/``LIBXC``):
        assert compare_incar_tags({"GGA": "LI"}, {"GGA": "LIBXC"}, warn=False) == [("GGA", "LI", "LIBXC")]

        # ``compare_kpoints`` is insensitive to k-point ordering within each list, and to arg order:
        kpts = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
        diff_kpts = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
        assert compare_kpoints(kpts, kpts[::-1]) == []
        assert compare_kpoints(kpts, diff_kpts, warn=False)
        assert compare_kpoints(diff_kpts, kpts, warn=False)
        # matching input ``KPOINTS`` objects are taken to match, even if the k-point lists differ
        # (e.g. due to different ``ISYM``):
        gamma_2x2x2 = Kpoints.gamma_automatic((2, 2, 2))
        assert compare_kpoints(kpts, diff_kpts, kpoints_1=gamma_2x2x2, kpoints_2=gamma_2x2x2) == []

        # ``compare_potcar_symbols`` is one-way; extra elements in the superset are not flagged...
        # (e.g. extrinsic species in defect supercells):
        bulk_symbols = [{"titel": "PAW_PBE Zn 06Sep2000"}, {"titel": "PAW_PBE S 08Apr2002"}]
        defect_symbols = [*bulk_symbols, {"titel": "PAW_PBE Al 08Apr2002"}]
        assert compare_potcar_symbols(defect_symbols, bulk_symbols) == []
        assert compare_potcar_symbols(bulk_symbols, defect_symbols, warn=False) == [
            bulk_symbols,
            defect_symbols,
        ]
        # ...unless ``symbols_1_is_superset = False``, when the check is performed in both directions:
        assert compare_potcar_symbols(
            defect_symbols, bulk_symbols, warn=False, symbols_1_is_superset=False
        ) == [defect_symbols, bulk_symbols]  # returned lists still in (1, 2) order
        # which makes no difference with ``only_matching_elements`` (unshared elements skipped anyway):
        for symbols_1_is_superset in [True, False]:
            assert (
                compare_potcar_symbols(
                    defect_symbols,
                    bulk_symbols,
                    only_matching_elements=True,
                    symbols_1_is_superset=symbols_1_is_superset,
                )
                == []
            )

    def test_checking_defect_bulk_cell_definitions(self):
        with warnings.catch_warnings(record=True) as w:
            dp = DefectParser.from_paths(
                defect_path=f"{data_dir}/Doped_CdTe",
                bulk_path=self.CdTe_BULK_DATA_DIR,
                skip_corrections=True,
                parse_projected_eigen=False,  # just for fast testing, not recommended in general!
                site_tol=None,  # K_Te; K and two Cd displaced by > 0.4 x bond length, so complex otherwise
            )
        # (real) defect supercell which is rotated by 90° relative to the bulk supercell here (and with
        # slightly different lattice parameters; 13.081 vs 13.087 Å), so is re-oriented to match:
        assert any("re-oriented to match the bulk supercell" in str(warning.message) for warning in w)
        assert not any("Detected atoms far from the defect site" in str(warning.message) for warning in w)
        transformation = dp.defect_entry.calculation_metadata["defect_supercell_transformation"]
        assert transformation["matrix"] == [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        assert np.allclose(transformation["translation"], 0, atol=0.01)
        assert dp.defect_entry.name == "K_Te_Td_Cd2.83_+1"
        assert dp.defect_entry.defect_supercell.lattice == dp.defect_entry.bulk_supercell.lattice

    @custom_mpl_image_compare(filename="Cu2SiSe3_v_Cu_0_eigenvalue_plot.png")
    def test_eigenvalues_parsing_and_warnings(self):
        """
        Test eigenvalues functions.

        Print statements added because dict comparison doesn't give verbose
        output on exact location of failure.
        """

        def _compare_band_edge_states_dicts(d1, d2, orb_diff_tol: float = 0.1):
            """
            Compare two dictionaries of band edge states, removing metadata
            keys and allowing a slight difference in the
            ``vbm/cbm_orbital_diff`` values to account for rounding errors with
            ``PROCAR``s.
            """
            if isinstance(d1, str):
                d1 = loadfn(d1)
            if isinstance(d2, str):
                d2 = loadfn(d2)

            d1 = d1.as_dict()
            d2 = d2.as_dict()

            cbm_orbital_diffs1 = [subdict.pop("cbm_orbital_diff") for subdict in d1["states"]]
            cbm_orbital_diffs2 = [subdict.pop("cbm_orbital_diff") for subdict in d2["states"]]
            for i, j in zip(cbm_orbital_diffs1, cbm_orbital_diffs2, strict=False):
                print(f"cbm_orbital_diffs: {i:.3f} vs {j:.3f}")
                assert np.isclose(i, j, atol=orb_diff_tol)
            vbm_orbital_diffs1 = [subdict.pop("vbm_orbital_diff") for subdict in d1["states"]]
            vbm_orbital_diffs2 = [subdict.pop("vbm_orbital_diff") for subdict in d2["states"]]
            for i, j in zip(vbm_orbital_diffs1, vbm_orbital_diffs2, strict=False):
                print(f"vbm_orbital_diffs: {i:.3f} vs {j:.3f}")
                assert np.isclose(i, j, atol=orb_diff_tol)

            orb_infos_orbitals1 = [
                subdict["vbm_info"]["orbital_info"].pop("orbitals") for subdict in d1["states"]
            ] + [subdict["cbm_info"]["orbital_info"].pop("orbitals") for subdict in d1["states"]]
            orb_infos_orbitals2 = [
                subdict["vbm_info"]["orbital_info"].pop("orbitals") for subdict in d2["states"]
            ] + [subdict["cbm_info"]["orbital_info"].pop("orbitals") for subdict in d2["states"]]
            for i, j in zip(orb_infos_orbitals1, orb_infos_orbitals2, strict=False):
                print(f"orbital_info_orbitals: {i} vs {j}")
                for k, v in i.items():
                    assert np.allclose(v, j[k], atol=orb_diff_tol)

            participation_ratio1 = (
                [
                    subdict["vbm_info"]["orbital_info"].pop("participation_ratio")
                    for subdict in d1["states"]
                ]
                + [
                    subdict["cbm_info"]["orbital_info"].pop("participation_ratio")
                    for subdict in d1["states"]
                ]
                + [
                    subsubdict.pop("participation_ratio")
                    for subdict in d1["states"]
                    for subsubdict in subdict["localized_orbitals"]
                ]
            )

            participation_ratio2 = (
                [
                    subdict["vbm_info"]["orbital_info"].pop("participation_ratio")
                    for subdict in d2["states"]
                ]
                + [
                    subdict["cbm_info"]["orbital_info"].pop("participation_ratio")
                    for subdict in d2["states"]
                ]
                + [
                    subsubdict.pop("participation_ratio")
                    for subdict in d2["states"]
                    for subsubdict in subdict["localized_orbitals"]
                ]
            )
            print(f"participation_ratio: {participation_ratio1} vs {participation_ratio2}")
            assert np.allclose(participation_ratio1, participation_ratio2, atol=orb_diff_tol)

            assert _remove_metadata_keys_from_dict(d1) == _remove_metadata_keys_from_dict(d2)

        # Test loading of MgO using vasprun.xml
        defect_entry = DefectParser.from_paths(
            f"{self.MgO_EXAMPLE_DIR}/Defects/Pre_Calculated_Results/Mg_O_+1/vasp_std",
            f"{self.MgO_EXAMPLE_DIR}/Defects/Pre_Calculated_Results/MgO_bulk/vasp_std",
            skip_corrections=True,
            parse_projected_eigen=True,
            site_tol=None,  # Mg_O point defect (else a v_O + Mg_i complex with 0.4; off-site Mg)
        ).defect_entry
        assert defect_entry.degeneracy_factors["spin degeneracy"] == 2

        print("Testing MgO eigenvalue analysis")
        bes, fig = defect_entry.get_eigenvalue_analysis()  # Test plotting KS
        Mg_O_1_bes_path = (
            f"{self.MgO_EXAMPLE_DIR}/Defects/Pre_Calculated_Results/Mg_O_1_band_edge_states.json"
        )
        # dumpfn(bes, Mg_O_1_bes_path)  # for saving test data
        _compare_band_edge_states_dicts(bes, Mg_O_1_bes_path, orb_diff_tol=0.01)
        assert bes.has_occupied_localized_state
        assert not any(
            [bes.has_acceptor_phs, bes.has_donor_phs, bes.has_unoccupied_localized_state, bes.is_shallow]
        )

        # Test loading using |DefectsParser|
        print("Testing Cu2SiSe3 eigenvalue analysis default, with vaspruns (& PROCARs)")
        # (point defects, with ``site_tol=None``, as eigenvalue analysis of defect complexes uses the
        # complex centroid as the defect position; Si_i_-1 is a Si_i + Cu_i + v_Cu complex with 0.4):
        dp = DefectsParser(f"{self.Cu2SiSe3_EXAMPLE_DIR}", skip_corrections=True, site_tol=None)

        print("Testing v_Cu_0 with plot = True")
        bes, fig = dp.defect_dict["v_Cu_0"].get_eigenvalue_analysis()  # Test plotting KS
        v_Cu_0_bes_path = f"{self.Cu2SiSe3_EXAMPLE_DIR}/Cu2SiSe3_vac_band_edge_states.json"
        # dumpfn(bes, v_Cu_0_bes_path)  # for saving test data
        _compare_band_edge_states_dicts(bes, v_Cu_0_bes_path, orb_diff_tol=0.001)
        assert bes.has_acceptor_phs
        assert bes.is_shallow
        assert not any(
            [bes.has_donor_phs, bes.has_occupied_localized_state, bes.has_unoccupied_localized_state]
        )
        assert dp.defect_dict["v_Cu_0"].is_shallow

        print("Testing v_Cu_0 with plot = False")
        bes2 = dp.defect_dict["v_Cu_0"].get_eigenvalue_analysis(
            plot=False,
        )  # Test getting BES and not plot
        _compare_band_edge_states_dicts(bes, bes2, orb_diff_tol=0.001)
        assert bes.has_acceptor_phs
        assert bes.is_shallow
        assert not any(
            [bes.has_donor_phs, bes.has_occupied_localized_state, bes.has_unoccupied_localized_state]
        )

        print("Testing Si_i_-1 with plot = True")
        bes = dp.defect_dict["Si_i_-1"].get_eigenvalue_analysis(plot=False)
        Si_i_m1_bes_path = f"{self.Cu2SiSe3_EXAMPLE_DIR}/Cu2SiSe3_int_band_edge_states.json"
        # dumpfn(bes, Si_i_m1_bes_path)  # for saving test data
        _compare_band_edge_states_dicts(bes, Si_i_m1_bes_path, orb_diff_tol=0.01)
        assert bes.has_occupied_localized_state
        assert not any(
            [bes.has_acceptor_phs, bes.has_donor_phs, bes.has_unoccupied_localized_state, bes.is_shallow]
        )

        # test parses fine without projected eigenvalues from vaspruns:
        print("Testing Cu2SiSe3 parsing and eigenvalue analysis with bulk vr, no projected eigenvalues")
        # first without bulk:
        shutil.move(
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/bulk/vasp_std/vasprun.xml.gz",
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/bulk/vasp_std/hidden_vr.gz",
        )
        shutil.copy(
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/bulk/vasp_std/no_eig_vr.xml.gz",
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/bulk/vasp_std/vasprun.xml.gz",
        )
        dp = DefectsParser(
            f"{self.Cu2SiSe3_EXAMPLE_DIR}", skip_corrections=True, site_tol=None
        )  # see above

        print("Testing v_Cu_0 with plot = True")
        bes, fig = dp.defect_dict["v_Cu_0"].get_eigenvalue_analysis()  # Test plotting KS
        _compare_band_edge_states_dicts(bes, v_Cu_0_bes_path, orb_diff_tol=0.1)

        print("Testing Si_i_-1 with plot = True")
        bes = dp.defect_dict["Si_i_-1"].get_eigenvalue_analysis(plot=False)
        _compare_band_edge_states_dicts(bes, Si_i_m1_bes_path, orb_diff_tol=0.1)

        # then without defect vasprun (in one case):
        print(
            "Testing Cu2SiSe3 parsing and eigenvalue analysis without v_Cu_0 vasprun with projected "
            "eigenvalues, or bulk vasprun with projected eigenvalues (but with PROCARs)"
        )
        shutil.move(
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/v_Cu_0/vasp_std/vasprun.xml.gz",
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/v_Cu_0/vasp_std/hidden_vr.gz",
        )
        shutil.copy(
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/v_Cu_0/vasp_std/no_eig_vr.xml.gz",
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/v_Cu_0/vasp_std/vasprun.xml.gz",
        )
        dp = DefectsParser(
            f"{self.Cu2SiSe3_EXAMPLE_DIR}", skip_corrections=True, site_tol=None
        )  # see above

        print("Testing v_Cu_0 with plot = True")
        bes, fig = dp.defect_dict["v_Cu_0"].get_eigenvalue_analysis()  # Test plotting KS
        _compare_band_edge_states_dicts(bes, v_Cu_0_bes_path, orb_diff_tol=0.1)

        print("Testing Si_i_-1 with plot = True")
        bes = dp.defect_dict["Si_i_-1"].get_eigenvalue_analysis(plot=False)
        _compare_band_edge_states_dicts(bes, Si_i_m1_bes_path, orb_diff_tol=0.1)

        # then without defect vasprun w/eig but with bulk vasprun w/eig:
        print(
            "Testing Cu2SiSe3 parsing and eigenvalue analysis without v_Cu_0 vasprun with projected "
            "eigenvalues, but with bulk vasprun with eigenvalues"
        )
        shutil.move(
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/bulk/vasp_std/hidden_vr.gz",
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/bulk/vasp_std/vasprun.xml.gz",
        )
        dp = DefectsParser(
            f"{self.Cu2SiSe3_EXAMPLE_DIR}", skip_corrections=True, site_tol=None
        )  # see above

        print("Testing v_Cu_0 with plot = True")
        bes, fig = dp.defect_dict["v_Cu_0"].get_eigenvalue_analysis()  # Test plotting KS
        _compare_band_edge_states_dicts(bes, v_Cu_0_bes_path, orb_diff_tol=0.1)

        print("Testing Si_i_-1 with plot = True")
        bes = dp.defect_dict["Si_i_-1"].get_eigenvalue_analysis(plot=False)
        _compare_band_edge_states_dicts(bes, Si_i_m1_bes_path, orb_diff_tol=0.1)

        # Test non-collinear calculation
        print("Testing CdTe parsing and eigenvalue analysis; SOC example case")
        defect_entry = DefectParser.from_paths(
            f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_1/vasp_ncl",
            f"{self.CdTe_EXAMPLE_DIR}/CdTe_bulk/vasp_ncl",
            skip_corrections=True,
            parse_projected_eigen=True,
        ).defect_entry

        print("Testing Int_Te_3_1 with plot = True")
        bes = defect_entry.get_eigenvalue_analysis(plot=False)
        Te_i_1_SOC_bes_path = f"{self.CdTe_EXAMPLE_DIR}/CdTe_test_soc_band_edge_states.json"
        # dumpfn(bes, Te_i_1_SOC_bes_path)  # for saving test data
        _compare_band_edge_states_dicts(bes, Te_i_1_SOC_bes_path, orb_diff_tol=0.02)
        assert bes.has_unoccupied_localized_state
        assert not any(
            [bes.has_acceptor_phs, bes.has_donor_phs, bes.has_occupied_localized_state, bes.is_shallow]
        )

        # Test warning for no projected orbitals: Sb2Se3 data
        print("Testing Sb2Se3 parsing and warning; no projected orbital data")
        with warnings.catch_warnings(record=True) as w:
            DefectParser.from_paths(
                f"{self.Sb2Se3_DATA_DIR}/defect/O_1",
                f"{self.Sb2Se3_DATA_DIR}/bulk",
                skip_corrections=True,
                parse_projected_eigen=True,
            )

        _print_warning_info(w)
        assert any("Could not parse eigenvalue data" in str(warning.message) for warning in w)

        # Test no warning for no projected orbitals with default ``parse_projected_eigen=None`` (attempt
        # but don't warn): Sb2Se3 data
        print("Testing Sb2Se3 parsing and warning; no warning with default settings")
        with warnings.catch_warnings(record=True) as w:
            DefectParser.from_paths(
                f"{self.Sb2Se3_DATA_DIR}/defect/O_1",
                f"{self.Sb2Se3_DATA_DIR}/bulk",
                skip_corrections=True,
            )

        _print_warning_info(w)
        assert not w

        # test parsing fine when eigenvalue data not originally parsed, but then
        # ``DefectEntry.get_eigenvalue_analysis()`` later called:
        # Test loading using ``PROCAR`` and |DefectsParser|
        print("Testing Cu2SiSe3 eigenvalue analysis, without parsing eigenvalue data originally")
        shutil.move(
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/v_Cu_0/vasp_std/hidden_vr.gz",
            f"{self.Cu2SiSe3_EXAMPLE_DIR}/v_Cu_0/vasp_std/vasprun.xml.gz",
        )
        dp = DefectsParser(
            f"{self.Cu2SiSe3_EXAMPLE_DIR}",
            skip_corrections=True,
            parse_projected_eigen=False,
            site_tol=None,  # see above
        )

        # now should still all work fine:
        print("Testing v_Cu_0 with plot = True")
        bes, fig = dp.defect_dict["v_Cu_0"].get_eigenvalue_analysis()  # Test plotting KS
        _compare_band_edge_states_dicts(bes, v_Cu_0_bes_path, orb_diff_tol=0.001)

        print("Testing Si_i_-1 with plot = True")
        bes = dp.defect_dict["Si_i_-1"].get_eigenvalue_analysis(plot=False)
        _compare_band_edge_states_dicts(bes, Si_i_m1_bes_path, orb_diff_tol=0.001)

        # test directly using ``get_eigenvalue_analysis`` with VASP outputs:
        # now should still all work fine:
        print("Testing v_Cu_0 with plot = True, direct VASP outputs; vaspruns")
        bes, fig = get_eigenvalue_analysis(
            bulk_vr=get_vasprun(
                f"{self.Cu2SiSe3_EXAMPLE_DIR}/bulk/vasp_std/vasprun.xml.gz", parse_projected_eigen=True
            ),
            defect_vr=get_vasprun(
                f"{self.Cu2SiSe3_EXAMPLE_DIR}/v_Cu_0/vasp_std/vasprun.xml.gz", parse_projected_eigen=True
            ),
        )
        _compare_band_edge_states_dicts(bes, v_Cu_0_bes_path, orb_diff_tol=0.001)

        print("Testing Si_i_-1 with site_tol = None, direct VASP outputs; vaspruns")
        bes = get_eigenvalue_analysis(
            bulk_vr=get_vasprun(
                f"{self.Cu2SiSe3_EXAMPLE_DIR}/bulk/vasp_std/vasprun.xml.gz", parse_projected_eigen=True
            ),
            defect_vr=get_vasprun(
                f"{self.Cu2SiSe3_EXAMPLE_DIR}/Si_i_-1/vasp_std/vasprun.xml.gz", parse_projected_eigen=True
            ),
            plot=False,
            site_tol=None,  # Si_i point defect, as above (else a Cu_i + Si_i + v_Cu complex)
        )
        _compare_band_edge_states_dicts(bes, Si_i_m1_bes_path, orb_diff_tol=0.001)

        print("Testing v_Cu_0 with plot = True, direct VASP outputs; vaspruns and procars")
        self.tearDown()  # ensure PROCARs returned to original state
        bes, fig = get_eigenvalue_analysis(
            bulk_vr=get_vasprun(
                f"{self.Cu2SiSe3_EXAMPLE_DIR}/bulk/vasp_std/vasprun.xml.gz", parse_projected_eigen=True
            ),
            defect_vr=get_vasprun(
                f"{self.Cu2SiSe3_EXAMPLE_DIR}/v_Cu_0/vasp_std/vasprun.xml.gz", parse_projected_eigen=True
            ),
            bulk_procar=get_procar(f"{self.Cu2SiSe3_EXAMPLE_DIR}/bulk/vasp_std/PROCAR.gz"),
            defect_procar=get_procar(f"{self.Cu2SiSe3_EXAMPLE_DIR}/v_Cu_0/vasp_std/PROCAR.gz"),
        )
        _compare_band_edge_states_dicts(bes, v_Cu_0_bes_path, orb_diff_tol=0.1)

        # test error when not providing defect_entry or bulk_vr:
        with pytest.raises(ValueError) as exc:
            get_eigenvalue_analysis()
        assert (
            "If `defect_entry` is not provided, then both `bulk_vr` and `defect_vr` at a minimum must be "
            "provided!" in str(exc.value)
        )

        # test all fine when saving and reloading from JSON (previously didn't, but fixed)
        dumpfn(dp.defect_dict, "test.json")
        reloaded_defect_dict = loadfn("test.json")
        bes, fig = reloaded_defect_dict["v_Cu_0"].get_eigenvalue_analysis()
        _compare_band_edge_states_dicts(bes, v_Cu_0_bes_path, orb_diff_tol=0.001)
        os.remove("test.json")

        return fig

    @custom_mpl_image_compare("YTOS_Int_F_-1_eigenvalue_plot_ylim.png")
    def test_eigenvalue_ylim_customisation(self):
        """
        Test parsing of extrinsic F in YTOS interstitial and Kumagai-Oba (eFNV)
        correction, then outputting the eigenvalue plot with a custom ylim
        setting.
        """
        with warnings.catch_warnings(record=True) as w:
            int_F_minus1_ent = DefectParser.from_paths(
                defect_path=f"{self.YTOS_EXAMPLE_DIR}/Int_F_-1",
                bulk_path=f"{self.YTOS_EXAMPLE_DIR}/Bulk",
                dielectric=self.ytos_dielectric,
            ).defect_entry
        assert not [warning for warning in w if issubclass(warning.category, UserWarning)]
        bes, eig_fig = int_F_minus1_ent.get_eigenvalue_analysis(ylims=(-5, 5))
        assert not any(
            [
                bes.has_acceptor_phs,
                bes.has_donor_phs,
                bes.has_occupied_localized_state,
                bes.has_unoccupied_localized_state,
                bes.is_shallow,
            ]
        )

        return eig_fig

    @custom_mpl_image_compare("YTOS_Int_F_-1_eigenvalue_plot_legend.png")
    def test_eigenvalue_legend_customisation(self):
        """
        Test parsing of extrinsic F in YTOS interstitial and Kumagai-Oba (eFNV)
        correction, then outputting the eigenvalue plot with a custom ylim
        setting.
        """
        with warnings.catch_warnings(record=True) as w:
            int_F_minus1_ent = DefectParser.from_paths(
                defect_path=f"{self.YTOS_EXAMPLE_DIR}/Int_F_-1",
                bulk_path=f"{self.YTOS_EXAMPLE_DIR}/Bulk",
                dielectric=self.ytos_dielectric,
            ).defect_entry
        assert not [warning for warning in w if issubclass(warning.category, UserWarning)]
        bes, eig_fig = int_F_minus1_ent.get_eigenvalue_analysis(
            legend_kwargs={"loc": "lower left", "ncol": 2, "fontsize": 12}
        )
        assert not any(
            [
                bes.has_acceptor_phs,
                bes.has_donor_phs,
                bes.has_occupied_localized_state,
                bes.has_unoccupied_localized_state,
                bes.is_shallow,
            ]
        )

        return eig_fig

    @custom_mpl_image_compare("YTOS_Int_F_-1_eigenvalue_plot_no_legend.png")
    def test_eigenvalue_no_legend(self):
        """
        Test parsing of extrinsic F in YTOS interstitial and Kumagai-Oba (eFNV)
        correction, then outputting the eigenvalue plot with a custom ylim
        setting.
        """
        with warnings.catch_warnings(record=True) as w:
            int_F_minus1_ent = DefectParser.from_paths(
                defect_path=f"{self.YTOS_EXAMPLE_DIR}/Int_F_-1",
                bulk_path=f"{self.YTOS_EXAMPLE_DIR}/Bulk",
                dielectric=self.ytos_dielectric,
            ).defect_entry
        assert not [warning for warning in w if issubclass(warning.category, UserWarning)]
        bes, eig_fig = int_F_minus1_ent.get_eigenvalue_analysis(legend_kwargs=False)
        assert not any(
            [
                bes.has_acceptor_phs,
                bes.has_donor_phs,
                bes.has_occupied_localized_state,
                bes.has_unoccupied_localized_state,
                bes.is_shallow,
            ]
        )

        return eig_fig

    @custom_mpl_image_compare("CdTe_v_Cd_-1_eigenvalue_plot.png")
    def test_eigenvalue_criteria(self):
        """
        Test eigenvalue plotting for v_Cd_-1 in CdTe, and customising the
        orbital and energy similarity criteria.
        """
        CdTe_defect_thermo = loadfn(os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_thermo_wout_meta.json.gz"))
        v_Cd_minus1 = CdTe_defect_thermo.defect_entries["v_Cd_-1"]
        with warnings.catch_warnings(record=True) as w:
            bes, fig = v_Cd_minus1.get_eigenvalue_analysis()
        _print_warning_info(w)
        assert not w
        assert bes.has_unoccupied_localized_state  # with pydefect defaults this hole polaron state isn't
        # identified as the orbital similarity to the VBM is relatively high, but updated doped defaults
        # work

        with warnings.catch_warnings(record=True) as w:
            bes, fig = v_Cd_minus1.get_eigenvalue_analysis(
                similar_orb_criterion=0.2, similar_energy_criterion=0.5
            )
            # pydefect default
        _print_warning_info(w)
        assert not w
        assert not bes.has_unoccupied_localized_state  # no longer identified

        with warnings.catch_warnings(record=True) as w:
            bes, fig = v_Cd_minus1.get_eigenvalue_analysis(
                similar_orb_criterion=0.01, similar_energy_criterion=0.01
            )
            # fails so is dynamically updated with a warning
        _print_warning_info(w)
        assert len(w) == 1
        assert (
            "Band-edge state identification failed with the current criteria: "
            "similar_orb_criterion=0.01, similar_energy_criterion=0.01 eV, but succeeded with "
            "similar_orb_criterion=0.35, similar_energy_criterion=0.5 eV." in str(w[0].message)
        )
        assert not bes.has_unoccupied_localized_state  # no longer identified

        # fallback criteria never tighten a wider first-pass criterion (here 0.8 eV, kept over 0.5 eV):
        _bes, _stdout, w = _run_func_and_capture_stdout_warnings(
            v_Cd_minus1.get_eigenvalue_analysis,
            similar_orb_criterion=0.01,
            similar_energy_criterion=0.8,
            plot=False,
        )
        assert any(
            "but succeeded with similar_orb_criterion=0.35, similar_energy_criterion=0.8 eV."
            in str(warning.message)
            for warning in w
        )

        return fig

    # no longer warned because actually can have orientational degeneracy < 1 for non-trivial defects
    # like split-vacancies, antisite swaps, split-interstitials etc
    # def test_orientational_degeneracy_error(self):
    #     # note most usages of get_orientational_degeneracy are tested (indirectly) via the
    #     # |DefectsParser|/|DefectThermodynamics| tests
    #     for defect_type in ["vacancy", "substitution", DefectType.Vacancy, DefectType.Substitution]:
    #         print(defect_type)  # for debugging
    #         with pytest.raises(ValueError) as exc:
    #             get_orientational_degeneracy(
    #                 relaxed_point_group="Td", bulk_site_point_group="C3v", defect_type=defect_type
    #             )
    #         assert (
    #             "From the input/determined point symmetries, an orientational degeneracy factor of 0.25 "
    #             "is predicted, which is less than 1, which is not reasonable for "
    #             "vacancies/substitutions, indicating an error in the symmetry determination!"
    #         ) in str(exc.value)
    #
    #     for defect_type in ["interstitial", DefectType.Interstitial]:
    #         print(defect_type)  # for debugging
    #         orientational_degeneracy = get_orientational_degeneracy(
    #             relaxed_point_group="Td", bulk_site_point_group="C3v", defect_type=defect_type
    #         )
    #         assert np.isclose(orientational_degeneracy, 0.25, atol=1e-2)

    def test_magnetization_parsing(self):
        # individual checks first:
        # bulk NCL:
        vr = get_vasprun(f"{self.CdTe_BULK_DATA_DIR}/vasprun.xml.gz", parse_projected_eigen=True)
        assert np.allclose(get_magnetization_from_vasprun(vr), 0, atol=0.02)  # allclose for NCL
        assert spin_degeneracy_from_vasprun(vr) == 1

        # -1 ncl:
        vr = get_vasprun(
            f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-1/vasp_ncl/vasprun.xml.gz", parse_projected_eigen=True
        )
        assert np.isclose(np.linalg.norm(get_magnetization_from_vasprun(vr)), 1, atol=0.05)
        assert spin_degeneracy_from_vasprun(vr) == 2

        # S = 0 bipolaron ncl:
        vr = get_vasprun(
            f"{data_dir}/Magnetization_Tests/CdTe/v_Cd_C2v_Bipolaron_S0_0/vasp_ncl/vasprun.xml.gz",
            parse_projected_eigen=True,
        )
        assert np.isclose(np.linalg.norm(get_magnetization_from_vasprun(vr)), 0.903, atol=0.05)
        assert spin_degeneracy_from_vasprun(vr) == 1

        # S = 1 bipolaron ncl:
        vr = get_vasprun(
            f"{data_dir}/Magnetization_Tests/CdTe/v_Cd_C2v_Bipolaron_S1_0/vasp_ncl/vasprun.xml.gz",
            parse_projected_eigen=True,
        )
        assert np.isclose(np.linalg.norm(get_magnetization_from_vasprun(vr)), 1.6, atol=0.05)
        assert spin_degeneracy_from_vasprun(vr) == 3

        # O2 triplet calculation, vasp_std, ISPIN = 2
        vr = get_vasprun(
            f"{data_dir}/Magnetization_Tests/O2_mmm_EaH_0/vasp_std/vasprun.xml.gz",
            parse_projected_eigen=True,
        )
        print(get_magnetization_from_vasprun(vr))
        assert get_magnetization_from_vasprun(vr) == 2
        assert spin_degeneracy_from_vasprun(vr) == 3

        # O2 triplet calculation, vasp_ncl (near-perfect triplet)
        vr = get_vasprun(
            f"{data_dir}/Magnetization_Tests/O2_mmm_EaH_0/vasp_ncl/vasprun.xml.gz",
            parse_projected_eigen=True,
        )
        assert np.isclose(np.linalg.norm(get_magnetization_from_vasprun(vr)), 2, atol=0.001)
        assert spin_degeneracy_from_vasprun(vr) == 3

        # F_i_-1, vasp_std, ISPIN = 1 (non spin polarised)
        int_F_minus1_ent = DefectParser.from_paths(
            defect_path=f"{self.YTOS_EXAMPLE_DIR}/Int_F_-1/",
            bulk_path=f"{self.YTOS_EXAMPLE_DIR}/Bulk/",
            dielectric=self.ytos_dielectric,
        ).defect_entry
        assert int_F_minus1_ent.degeneracy_factors["spin degeneracy"] == 1
        vr = get_vasprun(f"{self.YTOS_EXAMPLE_DIR}/Int_F_-1/vasprun.xml.gz", parse_projected_eigen=True)
        assert get_magnetization_from_vasprun(vr) == 0

        # test |DefectsParser| handling:
        dp, _w = _create_dp_and_capture_warnings(
            output_path=f"{data_dir}/Magnetization_Tests/CdTe",
            bulk_path=f"{self.CdTe_BULK_DATA_DIR}",
            dielectric=9.13,
        )
        assert dp.defect_dict["v_Cd_C2v_Bipolaron_S0_0"].degeneracy_factors["spin degeneracy"] == 1
        assert dp.defect_dict["v_Cd_C2v_Bipolaron_S1_0"].degeneracy_factors["spin degeneracy"] == 3
        check_DefectsParser(dp)

        # previously caused an error, with magnetization being parsed as negative value due to
        # N_spin_down > N_spin_up, now spin degeneracy correctly determined from absolute magnetization
        vr = get_vasprun(f"{data_dir}/Magnetization_Tests/Co_Zn_0/vasprun.xml.gz")
        assert np.isclose(get_magnetization_from_vasprun(vr), -3, atol=0.02)
        assert spin_degeneracy_from_vasprun(vr) == 4

    def test_bulk_symprec_and_periodicity_breaking_checks(self):
        """
        ``Int_F_-1`` in YTOS is a good test case here.

        The determined bulk site symmetry of this defect is sensitive to the
        choice of ``symprec``, and ``spglib`` sometimes gives both ``C1`` and
        ``Cs`` site symmetries for the generated equivalent sites with default
        bulk ``symprec=0.01`` (which previously caused false periodicity
        breaking warnings).
        """
        # the site sits ~0.013 Å off its ideal C4v position, with the stabilising operations' images
        # spread continuously over 0-0.013 Å; ~0.0065 Å symprec tolerance:
        symprec_settings_and_expected_syms = [
            ({"bulk_symprec": 0.01}, "C4v", "C4v"),
            ({"bulk_symprec": 0.008}, "C4v", "C4v"),
            ({"bulk_symprec": 0.005}, "Cs", "C4v"),
            ({"bulk_symprec": 0.0025}, "C1", "C4v"),
            ({"symprec": 0.01}, "C4v", "Cs"),
            ({"symprec": 0.1}, "C4v", "C4v"),
            ({}, "C4v", "C4v"),
        ]
        for symprec_settings, expected_site_sym, expected_relax_sym in [
            ({}, "C4v", "C4v"),
            *symprec_settings_and_expected_syms,
        ]:
            print(f"Testing with {symprec_settings} and expected site symmetry {expected_site_sym}")
            dp, w = _create_dp_and_capture_warnings(
                output_path=self.YTOS_EXAMPLE_DIR, dielectric=self.ytos_dielectric, **symprec_settings
            )
            assert not w
            check_DefectsParser(dp)
            with warnings.catch_warnings(record=True) as w:
                sym_degen_df = dp.get_defect_thermodynamics().get_symmetries_and_degeneracies()
            _print_warning_info(w)
            assert not w

            expected_site_multiplicity = {"C4v": 2.0, "Cs": 8.0, "C1": 16.0}[expected_site_sym]
            with warnings.catch_warnings(record=True) as w:
                assert (
                    point_symmetry_from_defect_entry(
                        dp.defect_dict["Int_F_-1"], relaxed=True, symprec=symprec_settings.get("symprec")
                    )
                    == expected_relax_sym
                )
                assert (
                    point_symmetry_from_defect_entry(
                        dp.defect_dict["Int_F_-1"],
                        relaxed=False,
                        symprec=symprec_settings.get("bulk_symprec"),
                    )
                    == expected_site_sym
                )
                assert (
                    dp.defect_dict["Int_F_-1"].defect.get_multiplicity(
                        symprec=symprec_settings.get("bulk_symprec")
                    )
                    == expected_site_multiplicity
                )

            # for bulk_symprec = 0.01, we have a borderline situation where this fixed symprec value
            # gives both C1 and Cs symmetries for the returned equivalent sites, but with a multiplicity
            # only matching C4v; slight adjustments to symprec (as done automatically when bulk_symprec is
            # not set) or dist_tol avoid this
            expected_orientational_degeneracy = get_orientational_degeneracy(
                relaxed_point_group=expected_relax_sym,
                bulk_site_point_group=expected_site_sym,
                **symprec_settings,
            )
            print(sym_degen_df.loc[("Int_F", "-1")])
            assert list(sym_degen_df.loc[("Int_F", "-1")]) == [
                expected_site_sym,
                expected_relax_sym,
                expected_orientational_degeneracy,
                1,
                expected_orientational_degeneracy,
                expected_site_multiplicity,
            ]

            for regen_symprec_settings, regen_expected_site_sym, regen_expected_relax_sym in [
                ({}, expected_site_sym, expected_relax_sym),  # test stays the same if settings not changed
                *symprec_settings_and_expected_syms,
            ]:
                print(
                    f"Testing sym_degen_df re-generation with {regen_symprec_settings} and expected site "
                    f"symmetry {expected_site_sym}"
                )
                with warnings.catch_warnings(record=True) as w:
                    sym_degen_df = dp.get_defect_thermodynamics().get_symmetries_and_degeneracies(
                        **regen_symprec_settings
                    )
                _print_warning_info(w)
                assert not w
                expected_site_multiplicity = {"C4v": 2.0, "Cs": 8.0, "C1": 16.0}[regen_expected_site_sym]
                expected_orientational_degeneracy = get_orientational_degeneracy(
                    relaxed_point_group=regen_expected_relax_sym,
                    bulk_site_point_group=regen_expected_site_sym,
                    **regen_symprec_settings,
                )
                print(sym_degen_df)
                assert list(sym_degen_df.loc[("Int_F", "-1")]) == [
                    regen_expected_site_sym,
                    regen_expected_relax_sym,
                    expected_orientational_degeneracy,
                    1,
                    expected_orientational_degeneracy,
                    expected_site_multiplicity,
                ]


def _transform_grid_data(data: np.ndarray, matrix: np.ndarray, grid_shift: tuple) -> np.ndarray:
    """
    Transform volumetric ``data`` to the grid of a cell with fractional
    coordinates ``frac_coords @ matrix + grid_shift / new_grid_shape``, for a
    signed permutation ``matrix`` and integer ``grid_shift``.
    """
    shape = np.array(data.shape)
    old_axes = [int(np.nonzero(matrix[:, i])[0][0]) for i in range(3)]  # old axis for each new axis
    new_data = np.empty(tuple(shape[old_axes]), dtype=data.dtype)
    old_idxs = np.indices(data.shape)
    new_data[
        tuple(
            (matrix[old_axes[i], i] * old_idxs[old_axes[i]] + grid_shift[i]) % shape[old_axes[i]]
            for i in range(3)
        )
    ] = data
    return new_data


def _write_transformed_bulk_calc(
    bulk_path: str, new_path: str, matrix: np.ndarray, grid_shift: tuple, cart_rotation=None
) -> Structure:
    """
    Write the bulk calculation outputs in ``bulk_path`` to ``new_path``, for an
    equivalent but differently-defined supercell.

    The outputs (``vasprun.xml.gz``, ``OUTCAR.gz``, ``LOCPOT.gz``) are written
    with fractional coordinates of
    ``frac_coords @ matrix + grid_shift / LOCPOT_grid_shape`` (i.e. an origin
    shift and/or rotation of the crystal within the cell), and optionally a
    rotation of the Cartesian frame (``cart_rotation``).

    Returns the transformed bulk supercell.
    """
    os.makedirs(new_path)
    shutil.copyfile(f"{bulk_path}/OUTCAR.gz", f"{new_path}/OUTCAR.gz")  # per-atom potentials; unchanged

    locpot = Locpot.from_file(f"{bulk_path}/LOCPOT.gz")
    new_data = {k: _transform_grid_data(v, matrix, grid_shift) for k, v in locpot.data.items()}
    frac_shift = np.array(grid_shift) / np.array(new_data["total"].shape)
    structure = locpot.structure
    new_structure = Structure(
        structure.lattice.matrix if cart_rotation is None else structure.lattice.matrix @ cart_rotation.T,
        structure.species,
        (structure.frac_coords @ matrix + frac_shift) % 1,
    )
    Locpot(Poscar(new_structure), new_data).write_file(f"{new_path}/LOCPOT")
    with open(f"{new_path}/LOCPOT", "rb") as f_in, gzip.open(f"{new_path}/LOCPOT.gz", "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    os.remove(f"{new_path}/LOCPOT")

    with gzip.open(f"{bulk_path}/vasprun.xml.gz", "rb") as f:
        vasprun_xml = ET.parse(f)
    for varray in vasprun_xml.iter("varray"):
        for v in varray:
            if varray.get("name") == "positions":
                new_vector = (np.array((v.text or "").split(), dtype=float) @ matrix + frac_shift) % 1
            elif varray.get("name") == "basis" and cart_rotation is not None:
                new_vector = np.array((v.text or "").split(), dtype=float) @ cart_rotation.T
            else:
                continue
            v.text = " " + " ".join(f"{x:.8f}" for x in new_vector) + " "
    with gzip.open(f"{new_path}/vasprun.xml.gz", "wb") as f:
        vasprun_xml.write(f, encoding="ISO-8859-1", xml_declaration=True)

    return new_structure


class ReorderedParsingTestCase(unittest.TestCase):
    """
    Test cases where the atoms bulk and defect supercells have been reordered
    with respect to each other, but that site-matching and charge corrections
    are still correctly performed.
    """

    def setUp(self):
        self.CdTe_corrections_dir = os.path.join(data_dir, "CdTe_charge_correction_tests")
        self.v_Cd_m2_path = f"{self.CdTe_corrections_dir}/v_Cd_-2_vasp_gam"
        self.CdTe_dielectric = np.array([[9.13, 0, 0], [0.0, 9.13, 0], [0, 0, 9.13]])  # CdTe

    @custom_mpl_image_compare(filename="CdTe_v_cd_m2_eigenvalue_plot.png")
    def test_parsing_cdte(self):
        """
        Test parsing CdTe bulk vasp_gam example.
        """
        parsed_v_cd_m2 = DefectParser.from_paths(
            defect_path=self.v_Cd_m2_path,
            bulk_path=f"{self.CdTe_corrections_dir}/bulk_vasp_gam",
            dielectric=self.CdTe_dielectric,
            charge_state=-2,
        ).defect_entry
        uncorrected_energy = 7.4475896
        assert np.isclose(
            parsed_v_cd_m2.get_ediff() - sum(parsed_v_cd_m2.corrections.values()),
            uncorrected_energy,
            atol=1e-3,
        )

        bes, fig = parsed_v_cd_m2.get_eigenvalue_analysis()
        assert not any(
            [
                bes.has_acceptor_phs,
                bes.has_donor_phs,
                bes.has_occupied_localized_state,
                bes.has_unoccupied_localized_state,
                bes.is_shallow,
            ]
        )

        return fig

    def test_kumagai_order(self):
        """
        Test Kumagai defect correction parser can handle mismatched atomic
        orders.
        """
        parsed_v_cd_m2_orig = DefectParser.from_paths(
            defect_path=self.v_Cd_m2_path,
            bulk_path=f"{self.CdTe_corrections_dir}/bulk_vasp_gam",
            dielectric=self.CdTe_dielectric,
            charge_state=-2,
        ).defect_entry
        parsed_v_cd_m2_alt = DefectParser.from_paths(
            defect_path=self.v_Cd_m2_path,
            bulk_path=f"{self.CdTe_corrections_dir}/bulk_vasp_gam_alt",
            dielectric=self.CdTe_dielectric,
            charge_state=-2,
        ).defect_entry
        # should use Kumagai correction by default when OUTCARs available
        assert np.isclose(parsed_v_cd_m2_orig.get_ediff(), parsed_v_cd_m2_alt.get_ediff())
        assert np.isclose(
            sum(parsed_v_cd_m2_orig.corrections.values()), sum(parsed_v_cd_m2_alt.corrections.values())
        )

        # test where the ordering is all over the shop; v_Cd_-2 POSCAR with a Te atom, then 31 randomly
        # ordered Cd atoms, then 31 randomly ordered Te atoms:
        parsed_v_cd_m2_alt2 = DefectParser.from_paths(
            defect_path=f"{self.CdTe_corrections_dir}/v_Cd_-2_choppy_changy_vasp_gam",
            bulk_path=f"{self.CdTe_corrections_dir}/bulk_vasp_gam_alt",
            dielectric=self.CdTe_dielectric,
            charge_state=-2,
        ).defect_entry
        # should use Kumagai correction by default when OUTCARs available
        assert np.isclose(parsed_v_cd_m2_orig.get_ediff(), parsed_v_cd_m2_alt2.get_ediff())
        assert np.isclose(
            sum(parsed_v_cd_m2_orig.corrections.values()), sum(parsed_v_cd_m2_alt2.corrections.values())
        )

    def test_freysoldt_order(self):
        """
        Test Freysoldt defect correction parser can handle mismatched atomic
        orders.
        """
        shutil.move(f"{self.v_Cd_m2_path}/OUTCAR.gz", f"{self.v_Cd_m2_path}/hidden_otcr.gz")  # use FNV
        parsed_v_cd_m2_orig = DefectParser.from_paths(
            defect_path=self.v_Cd_m2_path,
            bulk_path=f"{self.CdTe_corrections_dir}/bulk_vasp_gam",
            dielectric=self.CdTe_dielectric,
            charge_state=-2,
        ).defect_entry
        parsed_v_cd_m2_alt = DefectParser.from_paths(
            defect_path=self.v_Cd_m2_path,
            bulk_path=f"{self.CdTe_corrections_dir}/bulk_vasp_gam_alt",
            dielectric=self.CdTe_dielectric,
            charge_state=-2,
        ).defect_entry
        shutil.move(f"{self.v_Cd_m2_path}/hidden_otcr.gz", f"{self.v_Cd_m2_path}/OUTCAR.gz")  # move back

        # should use Freysoldt correction by default when OUTCARs not available
        assert np.isclose(parsed_v_cd_m2_orig.get_ediff(), parsed_v_cd_m2_alt.get_ediff())
        assert np.isclose(
            sum(parsed_v_cd_m2_orig.corrections.values()), sum(parsed_v_cd_m2_alt.corrections.values())
        )

        # test where the ordering is all over the shop; v_Cd_-2 POSCAR with a Te atom, then 31 randomly
        # ordered Cd atoms, then 31 randomly ordered Te atoms:
        shutil.move(
            f"{self.CdTe_corrections_dir}/v_Cd_-2_choppy_changy_vasp_gam/OUTCAR.gz",
            f"{self.CdTe_corrections_dir}/v_Cd_-2_choppy_changy_vasp_gam/hidden_otcr.gz",
        )  # use FNV
        parsed_v_cd_m2_alt2 = DefectParser.from_paths(
            defect_path=f"{self.CdTe_corrections_dir}/v_Cd_-2_choppy_changy_vasp_gam",
            bulk_path=f"{self.CdTe_corrections_dir}/bulk_vasp_gam",
            dielectric=self.CdTe_dielectric,
            charge_state=-2,
        ).defect_entry
        shutil.move(
            f"{self.CdTe_corrections_dir}/v_Cd_-2_choppy_changy_vasp_gam/hidden_otcr.gz",
            f"{self.CdTe_corrections_dir}/v_Cd_-2_choppy_changy_vasp_gam/OUTCAR.gz",
        )  # move back

        # should use Freysoldt correction by default when OUTCARs not available
        assert np.isclose(parsed_v_cd_m2_orig.get_ediff(), parsed_v_cd_m2_alt2.get_ediff())
        assert np.isclose(
            sum(parsed_v_cd_m2_orig.corrections.values()), sum(parsed_v_cd_m2_alt2.corrections.values())
        )

    def test_reoriented_supercells(self):
        """
        Test that defect supercells are re-oriented to match the bulk supercell
        when it has an equivalent but different cell definition (different
        origin and/or orientation), with the charge corrections (eFNV and FNV)
        then matching those from parsing with the matching bulk supercell.
        """
        bulk_path = f"{self.CdTe_corrections_dir}/bulk_vasp_gam"
        kwargs = {"dielectric": self.CdTe_dielectric, "charge_state": -2, "parse_projected_eigen": False}
        rot_matrix = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])  # 90° rotation; not a CdTe symmetry op
        cart_rotation = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])

        with tempfile.TemporaryDirectory() as tmp_dir:
            fnv_defect_path = f"{tmp_dir}/v_Cd_-2_no_OUTCAR"  # FNV is used when no OUTCARs are available
            shutil.copytree(self.v_Cd_m2_path, fnv_defect_path, ignore=shutil.ignore_patterns("OUTCAR*"))
            ref_efnv_entry = DefectParser.from_paths(self.v_Cd_m2_path, bulk_path, **kwargs).defect_entry
            ref_fnv_entry = DefectParser.from_paths(fnv_defect_path, bulk_path, **kwargs).defect_entry
            for ref_entry in [ref_efnv_entry, ref_fnv_entry]:
                assert "defect_supercell_transformation" not in ref_entry.calculation_metadata

            for label, matrix, grid_shift, rotation in [
                ("shifted", np.eye(3, dtype=int), (5, 3, 7), None),
                ("rotated_and_shifted", rot_matrix, (4, 9, 2), cart_rotation),
            ]:
                print(f"Testing parsing with {label} bulk supercell")
                new_bulk_path = f"{tmp_dir}/bulk_{label}"
                new_bulk_supercell = _write_transformed_bulk_calc(
                    bulk_path, new_bulk_path, matrix, grid_shift, rotation
                )
                for defect_path, ref_entry in [
                    (self.v_Cd_m2_path, ref_efnv_entry),
                    (fnv_defect_path, ref_fnv_entry),
                ]:
                    dp, _output, w = _run_func_and_capture_stdout_warnings(
                        DefectParser.from_paths, defect_path, new_bulk_path, **kwargs
                    )
                    entry = dp.defect_entry
                    assert any("re-oriented to match the bulk supercell" in str(x.message) for x in w)
                    assert not any("Detected atoms far from the defect site" in str(x.message) for x in w)

                    transformation = entry.calculation_metadata["defect_supercell_transformation"]
                    assert np.isclose(abs(np.linalg.det(transformation["matrix"])), 1)
                    assert entry.defect_supercell.lattice == new_bulk_supercell.lattice
                    assert entry.sc_entry.structure == entry.defect_supercell
                    # same site order, and same structure (just re-oriented):
                    assert entry.defect_supercell.species == ref_entry.defect_supercell.species
                    assert np.allclose(
                        entry.defect_supercell.distance_matrix,
                        ref_entry.defect_supercell.distance_matrix,
                        atol=1e-5,
                    )
                    assert entry.name == ref_entry.name
                    assert entry.defect.multiplicity == ref_entry.defect.multiplicity
                    for key in ["relaxed point symmetry", "bulk site symmetry"]:
                        assert entry.calculation_metadata[key] == ref_entry.calculation_metadata[key]

                    assert entry.corrections.keys() == ref_entry.corrections.keys()
                    assert np.isclose(  # same uncorrected energy
                        entry.get_ediff() - sum(entry.corrections.values()),
                        ref_entry.get_ediff() - sum(ref_entry.corrections.values()),
                    )
                    if "kumagai_charge_correction" in entry.corrections:  # eFNV
                        assert np.allclose(
                            entry.calculation_metadata["defect_site_potentials"],
                            ref_entry.calculation_metadata["defect_site_potentials"],
                        )
                        # 3 sites are exactly at the default eFNV sampling radius here, so are each sampled
                        # or not depending on numerical noise (~2 meV difference for each), hence ``atol``:
                        assert np.isclose(entry.get_ediff(), ref_entry.get_ediff(), atol=0.01)

                        # eigenvalue data re-parsed from the (original-frame) outputs on disk, so P-ratios
                        # must use the defect neighbours in the re-oriented (bulk) frame:
                        p_ratios = []
                        for e in (entry, ref_entry):
                            e.get_eigenvalue_analysis(plot=False)
                            band_orb = e.calculation_metadata["eigenvalue_data"]["band_orb"]
                            p_ratios.append([o.participation_ratio for o in band_orb.orbital_infos[0][0]])
                        assert np.allclose(*p_ratios)

                        # and for the standalone function (outputs supplied, no ``DefectEntry``):
                        p_ratios = []
                        for b_path in (new_bulk_path, bulk_path):
                            bulk_vr, defect_vr = (  # parsed for each call, as projections are then cleared
                                Vasprun(f"{path}/vasprun.xml.gz", parse_projected_eigen=True)
                                for path in (b_path, defect_path)
                            )
                            bes = get_eigenvalue_analysis(bulk_vr=bulk_vr, defect_vr=defect_vr, plot=False)
                            p_ratios.append(
                                [
                                    o.participation_ratio
                                    for s in bes.states
                                    for o in (
                                        s.vbm_info.orbital_info,
                                        s.cbm_info.orbital_info,
                                        *s.localized_orbitals,
                                    )
                                ]
                            )
                        assert np.allclose(*p_ratios)
                    else:  # FNV
                        assert np.isclose(entry.get_ediff(), ref_entry.get_ediff(), atol=1e-4)
                        assert np.isclose(  # from LOCPOT file, with planar averages again re-oriented
                            deepcopy(entry)
                            .get_freysoldt_correction(defect_locpot=f"{defect_path}/LOCPOT.gz")
                            .correction_energy,
                            ref_entry.corrections["freysoldt_charge_correction"],
                            atol=1e-4,
                        )


def test_get_transformed_planar_averages():
    """
    Test ``get_transformed_planar_averages`` for a transformation which is not
    just a permutation of the lattice vectors (a 120° rotation in a hexagonal
    cell, with an origin shift), against direct re-indexing of the (randomly-
    generated) grid data.

    Axis permutations are tested (with ``LOCPOT`` data) in
    ``test_reoriented_supercells``.
    """
    data = np.random.default_rng(0).random((8, 8, 10))  # even grids, with Nyquist frequency terms
    shape = np.array(data.shape)
    matrix = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]])  # (x, y, z) -> (y, -x - y, z)
    grid_shift = np.array([2, 5, 3])
    new_grid_idxs = (np.indices(data.shape).reshape(3, -1).T @ matrix + grid_shift) % shape
    new_data = np.empty_like(data)
    new_data[tuple(new_grid_idxs.T)] = data.ravel()

    planar_averages = get_transformed_planar_averages(data, matrix, grid_shift / shape, shape)
    for axis in range(3):
        assert np.allclose(
            planar_averages[str(axis)], new_data.mean(axis=tuple(i for i in range(3) if i != axis))
        )


def test_shallow_dopant_binding_energy():
    """
    Test the shallow dopant binding energy convenience function in
    ``doped.analysis``.

    Using examples from the advanced analysis tutorial.
    """
    cu2sise3_conductivity_eff_mass = 1 / np.mean([1 / 0.92, 1 / 1.87, 1 / 0.18])
    # (If we knew the degeneracy of these different crystal directions we should account for that here)

    cu2sise3_shallow_acceptor_binding_energy = shallow_dopant_binding_energy(
        eff_mass=cu2sise3_conductivity_eff_mass,
        dielectric=[[8.73, 0, -0.48], [0.0, 7.78, 0], [-0.48, 0, 10.11]],
    )
    assert np.isclose(cu2sise3_shallow_acceptor_binding_energy, 0.0730, atol=1e-4)

    # another quick example; Cs₂TiBr₆ using values from https://doi.org/10.1021/acs.jpclett.2c02436
    assert np.isclose(shallow_dopant_binding_energy((2.7 * 0.9) / (2.7 + 0.9), 3.84), 0.62, atol=0.01)

    cdte_m_h_eff = 1 / np.mean(
        [1 / 0.88, 1 / 0.11]
    )  # harmonic mean of light and heavy hole masses in CdTe
    cdte_m_e_eff = 0.095
    # taken from https://scholar.google.com/citations?view_op=view_citation&citation_for_view=P-7ICrQAAAAJ:O3NaXMp0MMsC

    cdte_shallow_acceptor_binding_energy = shallow_dopant_binding_energy(
        eff_mass=cdte_m_h_eff, dielectric=9.13
    )
    cdte_exciton_binding_energy = shallow_dopant_binding_energy(
        eff_mass=(cdte_m_h_eff * cdte_m_e_eff)
        / (cdte_m_h_eff + cdte_m_e_eff),  # reduced e-h mass for exciton binding
        dielectric=9.13,
    )
    assert np.isclose(cdte_shallow_acceptor_binding_energy, 0.0319, atol=0.001)
    assert np.isclose(cdte_exciton_binding_energy, 0.0104, atol=0.001)


def test_guess_defect_position_with_bulk_supercell():
    """
    Test ``guess_defect_position`` with and without the optional
    ``bulk_supercell`` argument, using stenciled trigonal Se example supercells
    (intrinsic vacancy, intrinsic split-interstitial, and extrinsic
    interstitial).
    """
    Se_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "Se")
    bulk = Structure.from_file(os.path.join(Se_EXAMPLE_DIR, "Se_20Å_Supercell_POSCAR"))

    # (1) Intrinsic vacancy v_Se_0: both approaches should get within ~1.25 Å of the true vacancy
    # position (slightly off due to surrounding relaxation):
    v_Se = Structure.from_file(os.path.join(Se_EXAMPLE_DIR, "v_Se_0_20Å_Stenciled_POSCAR"))
    vac_frac_coords = bulk[  # true missing (vacancy) site: bulk site farthest from any defect site
        int(np.argmax([min(s.distance(ds) for ds in v_Se.sites) for s in bulk.sites]))
    ].frac_coords

    guesses = {}
    for label, kwargs in [("no_bulk", {}), ("with_bulk", {"bulk_supercell": bulk})]:
        guess = guess_defect_position(v_Se, **kwargs)
        guesses[label] = guess
        assert (
            v_Se.lattice.get_distance_and_image(
                vac_frac_coords,
                v_Se.lattice.get_fractional_coords(guess),
            )[0]
            < 1.3
        )
    # both approaches give similar answers for this case (<0.1 Å apart):
    assert np.linalg.norm(guesses["no_bulk"] - guesses["with_bulk"]) < 0.1

    # (2) Intrinsic split-interstitial Se_i_C2_0: weighted-COM estimator cannot resolve the two
    # interstitial sites exactly, but both approaches should give finite coordinates and agree closely
    # with each other:
    Se_i = Structure.from_file(os.path.join(Se_EXAMPLE_DIR, "Se_i_C2_0_20Å_Stenciled_POSCAR"))
    guess_no_bulk = guess_defect_position(Se_i)
    guess_with_bulk = guess_defect_position(Se_i, bulk_supercell=bulk)
    assert np.linalg.norm(guess_no_bulk - guess_with_bulk) < 0.5  # with 0.5 Å of each other

    # (3) Extrinsic interstitial F_i_C2_1: single F site, so the short-circuit should return its exact
    # coordinates in both cases:
    F_i = Structure.from_file(os.path.join(Se_EXAMPLE_DIR, "F_i_C2_1_20Å_Stenciled_POSCAR"))
    f_site = next(s for s in F_i.sites if s.specie.symbol == "F")
    for kwargs in ({}, {"bulk_supercell": bulk}):
        np.testing.assert_allclose(guess_defect_position(F_i, **kwargs), f_site.coords)
