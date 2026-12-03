"""
Tests for the ``doped.thermodynamics`` module, primarily focusing on the
|DefectThermodynamics| class.

Note that tests for the ``FermiSolver`` classes are in the separate
``test_fermisolver.py`` file, which also indirectly tests much of this core
``doped.thermodynamics`` / |DefectThermodynamics| functionality.

Tests for ``DefectThermodynamics.plot()`` are in the separate
``test_plotting.py`` file.
"""

import os
import random
import typing
import unittest
import warnings
from copy import deepcopy

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from monty.serialization import dumpfn, loadfn
from pymatgen.core.composition import Composition
from pymatgen.core.sites import PeriodicSite
from pymatgen.core.structure import Structure
from pymatgen.electronic_structure.core import Spin
from pymatgen.electronic_structure.dos import Dos, FermiDos
from test_utils import (
    EXAMPLE_DIR,
    STYLE,
    _compare_attributes,
    _print_warning_info,
    _run_func_and_capture_stdout_warnings,
    api_key,
    custom_mpl_image_compare,
    data_dir,
    if_present_rm,
    module_path,
    plot_chempot_heatmap_and_test_no_warnings,
    requires_api_key,
)

from doped.analysis import DefectsParser, guess_defect_position
from doped.chemical_potentials import (
    CompetingPhases,
    CompetingPhasesAnalyzer,
    get_doped_chempots_from_entries,
)
from doped.generation import sort_defect_entries
from doped.thermodynamics import (
    DefectThermodynamics,
    _add_effective_dopant_concentration,
    _format_per_site_concentration,
    _group_defects_by_distance,
    get_fermi_dos,
    get_interpolated_chempots,
    group_defects_by_distance,
    scissor_dos,
)
from doped.utils.parsing import (
    _get_defect_supercell_frac_coords,
    get_point_defect_types_and_site_indices,
    get_vasprun,
)
from doped.utils.plotting import format_defect_name
from doped.utils.symmetry import (
    get_min_dist_between_equiv_sites,
    group_order_from_schoenflies,
    point_symmetry_from_site,
    point_symmetry_from_structure,
    schoenflies_from_structure,
)


@pytest.fixture(autouse=True)
def _inject_capsys(request, capsys):
    """
    Automatically attach the ``pytest`` capsys fixture to every test class
    instance as ``self.capsys``; allowing ``self.capsys.readouterr()`` to be
    called to clear the previous output.
    """
    if request.instance is not None:
        request.instance.capsys = capsys


class DefectThermodynamicsSetupMixin(unittest.TestCase):
    # ``DefectThermodynamics`` / dicts of ``DefectEntry`` objects are lazily deepcopied from their
    # ``orig_*`` class-level counterparts on first access per test (via ``__getattr__``), to avoid
    # expensive deepcopies of unused attributes in ``setUp``:
    _lazy_deepcopy_attrs: typing.ClassVar[set] = {
        "CdTe_defect_thermo",
        "CdTe_defect_dict",
        "YTOS_defect_thermo",
        "YTOS_defect_dict",
        "Sb2Se3_defect_thermo",
        "Sb2Se3_defect_dict",
        "Sb2Si2Te6_defect_thermo",
        "Sb2Si2Te6_defect_dict",
        "V2O5_defect_thermo",
        "V2O5_defect_dict",
        "MgO_defect_thermo",
        "MgO_defect_dict",
        "Sb2O5_defect_thermo",
        "ZnS_defect_thermo",
        "Se_ext_no_pnict_thermo",
        "Se_pnict_thermo",
    }

    def __getattr__(self, name):
        """
        Lazily deep-copy the specified attribute from its ``orig_*`` class-
        level counterpart on first access per test.
        """
        if name in DefectThermodynamicsSetupMixin._lazy_deepcopy_attrs:
            val = deepcopy(getattr(self, f"orig_{name}"))
            setattr(self, name, val)
            return val
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def setUp(self):
        # Clear any lazily-deepcopied instance attributes from the previous test:
        for attr in self._lazy_deepcopy_attrs:
            self.__dict__.pop(attr, None)

        self.cdte_chempot_warning_message = (
            "Note that the raw (DFT) energy of the bulk supercell calculation (-3.37 eV/atom) differs "
            "from that expected from the supplied chemical potentials (-3.50 eV/atom) by >0.025 eV. In "
            "some rare cases this might be expected (if intentionally using different defect / chemical "
            "potential settings for well-founded reasons), but otherwise will give inaccuracies of "
            "similar magnitude in the predicted formation energies!"
            "\nYou can suppress this warning by setting ``DefectThermodynamics.check_compatibility = "
            "False``."
        )

    @classmethod
    def setUpClass(cls):
        cls.CdTe_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "CdTe")
        cls.CdTe_dielectric = np.array([[9.13, 0, 0], [0.0, 9.13, 0], [0, 0, 9.13]])  # CdTe
        cls.CdTe_chempots = loadfn(os.path.join(cls.CdTe_EXAMPLE_DIR, "CdTe_chempots.json"))

        cls.YTOS_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "YTOS")
        cls.ytos_dielectric = [  # from legacy Materials Project
            [40.71948719643814, -9.282128210266565e-14, 1.26076160303219e-14],
            [-9.301652644020242e-14, 40.71948719776858, 4.149879443489052e-14],
            [5.311743673463141e-15, 2.041077680836527e-14, 25.237620491130023],
        ]

        cls.Sb2Se3_DATA_DIR = os.path.join(data_dir, "Sb2Se3")
        cls.Sb2Se3_dielectric = np.array([[85.64, 0, 0], [0.0, 128.18, 0], [0, 0, 15.00]])

        cls.Sb2Si2Te6_dielectric = [44.12, 44.12, 17.82]
        cls.Sb2Si2Te6_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "Sb2Si2Te6")

        cls.V2O5_DATA_DIR = os.path.join(data_dir, "V2O5")

        cls.MgO_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "MgO")

        cls.orig_CdTe_defect_dict = loadfn(
            os.path.join(cls.CdTe_EXAMPLE_DIR, "CdTe_example_defect_dict.json")
        )
        cls.orig_CdTe_defect_thermo = loadfn(
            os.path.join(cls.CdTe_EXAMPLE_DIR, "CdTe_example_thermo.json")
        )
        cls.orig_YTOS_defect_dict = loadfn(
            os.path.join(cls.YTOS_EXAMPLE_DIR, "YTOS_example_defect_dict.json")
        )
        cls.orig_YTOS_defect_thermo = loadfn(
            os.path.join(cls.YTOS_EXAMPLE_DIR, "YTOS_example_thermo.json")
        )

        if api_key:  # live MP query, only needed for the YTOS heatmap tests (``requires_api_key``)
            cls.YTOS_cp = CompetingPhases("Y2Ti2S2O5", api_key=api_key)
            cls.MP_YTOS_doped_chempots = get_doped_chempots_from_entries(cls.YTOS_cp.entries, "Y2Ti2S2O5")

        cls.orig_Sb2Se3_defect_dict = loadfn(
            os.path.join(cls.Sb2Se3_DATA_DIR, "defect/Sb2Se3_O_example_defect_dict.json")
        )
        cls.orig_Sb2Se3_defect_thermo = loadfn(
            os.path.join(cls.Sb2Se3_DATA_DIR, "Sb2Se3_O_example_thermo.json")
        )
        cls.orig_Sb2Si2Te6_defect_dict = loadfn(
            os.path.join(cls.Sb2Si2Te6_EXAMPLE_DIR, "Sb2Si2Te6_example_defect_dict.json")
        )
        cls.orig_Sb2Si2Te6_defect_thermo = loadfn(
            os.path.join(cls.Sb2Si2Te6_EXAMPLE_DIR, "Sb2Si2Te6_example_thermo.json")
        )

        cls.orig_V2O5_defect_dict = loadfn(
            os.path.join(cls.V2O5_DATA_DIR, "V2O5_example_defect_dict.json")
        )
        cls.orig_V2O5_defect_thermo = loadfn(os.path.join(cls.V2O5_DATA_DIR, "V2O5_example_thermo.json"))
        cls.V2O5_chempots = loadfn(os.path.join(cls.V2O5_DATA_DIR, "chempots.json"))

        cls.orig_MgO_defect_thermo = loadfn(os.path.join(cls.MgO_EXAMPLE_DIR, "MgO_thermo.json.gz"))
        cls.orig_MgO_defect_dict = loadfn(os.path.join(cls.MgO_EXAMPLE_DIR, "MgO_defect_dict.json.gz"))
        cls.MgO_chempots = loadfn(os.path.join(EXAMPLE_DIR, "MgO/CompetingPhases/MgO_chempots.json"))

        cls.Sb2O5_chempots = loadfn(os.path.join(data_dir, "Sb2O5/Sb2O5_chempots.json"))
        cls.orig_Sb2O5_defect_thermo = loadfn(os.path.join(data_dir, "Sb2O5/Sb2O5_thermo.json.gz"))

        cls.orig_ZnS_defect_thermo = loadfn(os.path.join(data_dir, "ZnS/ZnS_thermo.json"))

        cls.orig_Se_ext_no_pnict_thermo = loadfn(os.path.join(data_dir, "Se_Ext_No_Pnict_Thermo.json.gz"))
        cls.orig_Se_pnict_thermo = loadfn(os.path.join(data_dir, "Se_Pnict_Thermo.json.gz"))

        # cls.CdTe_fermi_dos = get_fermi_dos(
        #     os.path.join(cls.CdTe_EXAMPLE_DIR, "CdTe_prim_k181818_NKRED_2_vasprun.xml.gz")
        # )  # not used twice yet


def _compare_sym_degen_df_to_expected_lists(sym_degen_df, sym_degen_lists, format_int=False):
    for i, row in enumerate(sym_degen_lists):
        print(i, row)
        if format_int:
            row[1] = int(row[1])
        assert list(sym_degen_df.iloc[i]) == row[2:]
        assert list(sym_degen_df.index.to_numpy()[i]) == row[:2]


def _compare_form_en_df_to_expected_lists(
    form_en_df, form_en_lists, format_int=False, defect_thermo=None, fermi_level=None
):
    for i, row in enumerate(form_en_lists):
        if format_int:
            row[1] = int(row[1])
        print("Comparing form_en_df row to expected list row, all except path, ΔE_corr, index")
        assert list(form_en_df.iloc[i])[:-2] == row[2:-2]  # compare everything except path, ΔE_corr
        print("Comparing form_en_df row to expected list row, ΔE_corr")
        assert list(form_en_df.iloc[i])[-1] == row[-1]  # compare ΔE_corr
        print("Comparing form_en_df row to expected list row, index")
        assert list(form_en_df.index.to_numpy()[i]) == row[:2]
        if defect_thermo is not None:
            _check_formation_energy_methods(row, defect_thermo, fermi_level)


def _check_formation_energy_methods(form_en_df_row, thermo_obj, fermi_level):
    defect_name_w_charge_state = f"{form_en_df_row[0]}_{int(form_en_df_row[1])}"
    print(defect_name_w_charge_state)  # for debugging
    defect_entry = next(
        entry
        for entry in thermo_obj.defect_entries.values()
        if entry.name.rsplit("_", 1)[0] == defect_name_w_charge_state.rsplit("_", 1)[0]
        and entry.charge_state == int(defect_name_w_charge_state.rsplit("_", 1)[1])
    )

    for name, entry in [
        ("string", defect_name_w_charge_state),
        ("DefectEntry", defect_entry),
    ]:
        print(f"Testing formation energy methods with {name} input")  # for debugging
        if thermo_obj.chempots is None:
            limits = [
                None,
            ]
            with warnings.catch_warnings(record=True) as w:
                _form_en = thermo_obj.get_formation_energy(entry, limit="test pop b...")
            print([str(warn.message) for warn in w])  # for debugging
            assert len(w) == 2
            assert "No chemical potentials supplied" in str(w[0].message)
            assert (
                "You have specified a chemical potential limit but no chemical potentials "
                "(`chempots`) were supplied, so `limit` will be ignored." in str(w[-1].message)
            )

        elif len(thermo_obj.chempots["limits_wrt_el_refs"]) == 2:  # CdTe full chempots
            with warnings.catch_warnings(record=True) as w:
                assert not np.isclose(  # if chempots present, uses the first limit which is Cd-rich
                    thermo_obj.get_formation_energy(entry),
                    form_en_df_row[8],
                    atol=1e-3,
                )
            assert len(w) == 1
            assert (
                "No chemical potential limit specified! Using Cd-CdTe for computing "
                "the formation energy" in str(w[0].message)
            )
            limits = ["CdTe-Te", "Te-rich"]
        else:
            limits = list(thermo_obj.chempots["limits_wrt_el_refs"].keys())  # user supplied

        for limit in limits:
            if np.isclose(fermi_level, 0.75):  # default CdTe:
                assert np.isclose(  # test get_formation_energy method
                    thermo_obj.get_formation_energy(entry, limit=limit),
                    form_en_df_row[8],
                    atol=1e-3,
                )
            assert np.isclose(  # test get_formation_energy method
                thermo_obj.get_formation_energy(entry, limit=limit, fermi_level=fermi_level),
                form_en_df_row[8],
                atol=1e-3,
            )
            # Test usage of ``DefectThermodynamics.get_formation_energy()`` where charge state
            # isn't specified:
            lowest_e_form = thermo_obj.get_formation_energy(
                form_en_df_row[0], limit=limit, fermi_level=fermi_level
            )
            assert np.isclose(
                lowest_e_form,
                min(
                    thermo_obj.get_formation_energy(entry, limit=limit, fermi_level=fermi_level)
                    for entry in thermo_obj.defect_entries.values()
                    if form_en_df_row[0] in entry.name
                ),
            )

            assert np.isclose(  # test get_formation_energy() method
                thermo_obj.get_formation_energy(
                    entry, fermi_level=fermi_level, limit=limit, chempots=thermo_obj.chempots
                ),
                form_en_df_row[8],
                atol=1e-3,
            )
            lowest_e_form = thermo_obj.get_formation_energy(
                form_en_df_row[0],
                limit=limit,
                fermi_level=fermi_level,
                chempots=thermo_obj.chempots,
            )
            assert np.isclose(  # test get_formation_energy method
                lowest_e_form,
                min(
                    [
                        thermo_obj.get_formation_energy(
                            entry,
                            limit=limit,
                            fermi_level=fermi_level,
                            chempots=thermo_obj.chempots,
                        )
                        for entry in thermo_obj.defect_entries.values()
                        if form_en_df_row[0] in entry.name
                    ]
                ),
            )

            # test DefectEntry.formation_energy() method:
            assert np.isclose(
                defect_entry.formation_energy(
                    fermi_level=fermi_level, limit=limit, chempots=thermo_obj.chempots
                ),
                form_en_df_row[8],
                atol=1e-3,
            )
            assert np.isclose(  # test DefectEntry.formation_energy() method
                defect_entry.formation_energy(
                    fermi_level=fermi_level,
                    vbm=thermo_obj.vbm,
                    limit=limit,
                    chempots=thermo_obj.chempots,
                ),
                form_en_df_row[8],
                atol=1e-3,
            )
            assert np.isclose(  # test DefectEntry.formation_energy() method
                defect_entry.formation_energy(
                    fermi_level=fermi_level + 0.1,
                    vbm=thermo_obj.vbm - 0.1,
                    limit=limit,
                    chempots=thermo_obj.chempots,
                ),
                form_en_df_row[8],
                atol=1e-3,
            )
            if thermo_obj.chempots and "rich" not in limit:  # needs to be 'CdTe-Te' etc for
                # sub-selecting like this
                assert np.isclose(  # test DefectEntry.formation_energy() method
                    defect_entry.formation_energy(
                        fermi_level=fermi_level,
                        chempots=thermo_obj.chempots["limits_wrt_el_refs"][limit],
                        el_refs=thermo_obj.chempots["elemental_refs"],
                    ),
                    form_en_df_row[8],
                    atol=1e-3,
                )
                assert np.isclose(  # test DefectThermodynamics.get_formation_energy() method
                    thermo_obj.get_formation_energy(
                        entry,
                        fermi_level=fermi_level,
                        chempots=thermo_obj.chempots["limits_wrt_el_refs"][limit],
                        el_refs=thermo_obj.chempots["elemental_refs"],
                    ),
                    form_en_df_row[8],
                    atol=1e-3,
                )


class DefectThermodynamicsTestCase(DefectThermodynamicsSetupMixin):
    def tearDown(self):
        super().tearDown()
        if_present_rm(f"{self.CdTe_EXAMPLE_DIR}/v_Cd_example_data/CdTe_defect_dict.json.gz")
        if_present_rm("test.png")

    def _compare_defect_thermo_and_dict(self, defect_thermo, defect_dict):
        assert len(defect_thermo.defect_entries) == len(defect_dict)
        assert set(defect_thermo.defect_entries.keys()) == set(defect_dict.keys())
        assert {round(entry.get_ediff(), 3) for entry in defect_thermo.defect_entries.values()} == {
            round(entry.get_ediff(), 3) for entry in defect_dict.values()
        }
        assert {  # check coords are the same by getting their products
            round(np.prod(entry.sc_defect_frac_coords), 3)
            for entry in defect_thermo.defect_entries.values()
        } == {round(np.prod(entry.sc_defect_frac_coords), 3) for entry in defect_dict.values()}

    def _compare_defect_thermos(self, defect_thermo1, defect_thermo2):
        assert len(defect_thermo1.defect_entries) == len(defect_thermo2.defect_entries)
        assert {entry.name for entry in defect_thermo1.defect_entries.values()} == {
            entry.name for entry in defect_thermo2.defect_entries.values()
        }
        assert {round(entry.get_ediff(), 3) for entry in defect_thermo1.defect_entries.values()} == {
            round(entry.get_ediff(), 3) for entry in defect_thermo2.defect_entries.values()
        }
        assert {  # check coords are the same by getting their products
            round(np.prod(entry.sc_defect_frac_coords), 3)
            for entry in defect_thermo1.defect_entries.values()
        } == {
            round(np.prod(entry.sc_defect_frac_coords), 3)
            for entry in defect_thermo2.defect_entries.values()
        }

        _compare_attributes(defect_thermo1, defect_thermo2)

        print("Comparing default DataFrame function outputs")
        for kwargs in [
            {},  # straight up defaults
            {"skip_formatting": True},
            {"skip_formatting": True, "symprec": 0.1},
            {"skip_formatting": True, "symprec": 1},
        ]:
            if defect_thermo1.bulk_formula in ["CdTe", "MgO", "Sb2O5"] and kwargs.get("symprec", False):
                continue  # slow cases due to large supercells / many defects, skip for tests (CdTe
                # explicitly tested later anyway)
            symm_df1, output1, symm_w1 = _run_func_and_capture_stdout_warnings(
                defect_thermo1.get_symmetries_and_degeneracies, **kwargs
            )
            symm_df2, output2, symm_w2 = _run_func_and_capture_stdout_warnings(
                defect_thermo2.get_symmetries_and_degeneracies, **kwargs
            )
            assert symm_df1.equals(symm_df2)
            assert output1 == output2
            assert {str(warning.message for warning in symm_w1)} == {
                str(warning.message for warning in symm_w2)
            }

        for kwargs in [
            {},  # straight up defaults
            {"fermi_level": 0.5},
            {"skip_formatting": True},
            {"skip_formatting": True, "fermi_level": 0.5},
        ]:
            df_or_list1, form_e_output1, form_e_w1 = _run_func_and_capture_stdout_warnings(
                defect_thermo1.get_formation_energies, **kwargs
            )
            df_or_list2, form_e_output2, form_e_w2 = _run_func_and_capture_stdout_warnings(
                defect_thermo2.get_formation_energies, **kwargs
            )
            if isinstance(df_or_list1, pd.DataFrame):
                assert df_or_list1.equals(df_or_list2)
            else:
                assert all(i.equals(j) for i, j in zip(df_or_list1, df_or_list2, strict=False))
            assert form_e_output1 == form_e_output2
            assert {str(warning.message for warning in form_e_w1)} == {
                str(warning.message for warning in form_e_w2)
            }

        for kwargs in [
            {},  # straight up defaults
            {"temperature": 550},
            {"temperature": 150, "fermi_level": 0.5},
            {"skip_formatting": True},
            {"lean": True},
            {"per_charge": False},
            {"per_charge": False, "per_site": True},
            {"skip_formatting": True, "per_charge": False, "per_site": True},
            {"lean": True, "skip_formatting": True, "per_charge": False, "per_site": True},
        ]:
            df1, conc_output1, conc_w1 = _run_func_and_capture_stdout_warnings(
                defect_thermo1.get_equilibrium_concentrations, **kwargs
            )
            df2, conc_output2, conc_w2 = _run_func_and_capture_stdout_warnings(
                defect_thermo2.get_equilibrium_concentrations, **kwargs
            )
            assert df1.equals(df2)
            assert conc_output1 == conc_output2
            assert {str(warning.message for warning in conc_w1)} == {
                str(warning.message for warning in conc_w2)
            }

        random_defect_entry_names = random.sample(
            list(defect_thermo1.defect_entries.keys()), min(7, len(defect_thermo1.defect_entries))
        )
        print(
            f"Comparing get_formation_energy() outputs for some random defect entries: "
            f"{random_defect_entry_names}"
        )
        for name in random_defect_entry_names:
            assert defect_thermo1.get_formation_energy(name) == defect_thermo2.get_formation_energy(name)
            assert defect_thermo1.get_formation_energy(
                name, fermi_level=0.25
            ) == defect_thermo2.get_formation_energy(name, fermi_level=0.25)

    def _check_defect_thermo(
        self,
        defect_thermo,
        defect_dict=None,
        dist_tol=1.5,
        chempots=None,
        el_refs=None,
        check_compatibility=True,
        check_dists=True,
        check_guessing=True,
    ):
        print(f"Checking defect_thermo: {defect_thermo}")
        defect_thermo = deepcopy(defect_thermo)  # don't edit! (e.g. saved symmetry info)
        if defect_dict is not None:
            self._compare_defect_thermo_and_dict(deepcopy(defect_thermo), defect_dict)

        assert set(defect_thermo.defect_entries.keys()) == {
            defect_entry.name for defect_entry in defect_thermo.defect_entries.values()
        }
        assert defect_thermo.dist_tol == dist_tol
        assert defect_thermo.chempots == chempots
        assert defect_thermo.el_refs == el_refs

        # CdTe, YTOS, Sb2Se3, Sb2Si2Te6, V2O5, MgO, Sb2O5, ZnS values:
        assert any(
            np.isclose(defect_thermo.vbm, i, atol=1e-2)
            for i in [1.65, 3.26, 4.19, 6.60, 0.90, 3.1293, 4.0002, 1.2707]
        )
        assert any(
            np.isclose(defect_thermo.band_gap, i, atol=1e-2)
            for i in [1.5, 0.7, 1.47, 0.44, 2.22, 4.7218, 3.1259, 3.3084]
        )  # note YTOS is GGA calcs so band gap underestimated

        assert defect_thermo.check_compatibility == check_compatibility

        if check_dists:
            print("Checking distances...")
            self._check_dist_tol_equiv_dists(defect_thermo)  # test dist_tol clustering

        # check methods run ok without errors:
        if defect_thermo.bulk_formula not in [
            "Sb2O5",
        ]:  # large thermo, takes time to save/load so skip
            defect_thermo.to_json("test_thermo.json")
            reloaded_thermo = DefectThermodynamics.from_json("test_thermo.json")
            self._compare_defect_thermos(deepcopy(defect_thermo), reloaded_thermo)
            if_present_rm("test_thermo.json")

            defect_thermo.to_json()  # test default naming
            compositions = ["CdTe", "Y2Ti2S2O5", "Sb2Se3", "SiSbTe3", "V2O5", "MgO", "Sb2O5", "ZnS"]
            assert defect_thermo.bulk_formula in compositions
            assert any(os.path.exists(f"{i}_defect_thermodynamics.json.gz") for i in compositions)
            for i in compositions:
                if_present_rm(f"{i}_defect_thermodynamics.json.gz")

            thermo_dict = defect_thermo.as_dict()
            dumpfn(thermo_dict, "test_thermo.json")
            reloaded_thermo = loadfn("test_thermo.json")
            self._compare_defect_thermos(deepcopy(defect_thermo), reloaded_thermo)
            if_present_rm("test_thermo.json")

            reloaded_thermo = DefectThermodynamics.from_dict(thermo_dict)
            self._compare_defect_thermos(deepcopy(defect_thermo), deepcopy(reloaded_thermo))

        print("Checking attributes...")
        assert all(
            i in defect_thermo.__repr__()
            for i in [
                "doped DefectThermodynamics for bulk composition",
                "Available attributes",
                "dist_tol",
                "vbm",
                "Available methods",
                "get_equilibrium_concentrations",
                "get_symmetries_and_degeneracies",
            ]
        )
        assert isinstance(defect_thermo.defect_names, list)
        assert isinstance(defect_thermo.all_stable_entries, list)
        assert isinstance(defect_thermo.all_unstable_entries, list)

        print("Checking DefectThermodynamics analysis methods...")
        print("Checking get_formation_energies()...")
        # test runs fine with different options for ``get_formation_energies``:
        prev_df = None
        for kwargs in [
            {},  # straight up defaults
            {"fermi_level": 0.5},
            {"skip_formatting": True},
            {"skip_formatting": True, "fermi_level": 0.5},
        ]:
            df_or_list, form_e_output, form_e_w = _run_func_and_capture_stdout_warnings(
                defect_thermo.get_formation_energies, **kwargs
            )
            assert isinstance(df_or_list, pd.DataFrame | list), "Expected a DataFrame or list"
            if not kwargs.get("fermi_level"):
                print("Checking output for fermi_level not set")
                assert "Fermi level was not set, so using mid-gap Fermi level" in form_e_output

            chempots_warning = any(
                "No chemical potentials supplied, so using 0 for all chemical potentials"
                in str(warn.message)
                for warn in form_e_w
            )
            print("Checking chempots_warning")
            assert chempots_warning == (chempots is None)

            form_e_df = df_or_list if isinstance(df_or_list, pd.DataFrame) else pd.concat(df_or_list)
            print("Checking column and index names")
            assert set(form_e_df.columns) == {
                "ΔEʳᵃʷ",
                "qE_VBM",
                "qE_F",
                "Σμ_ref",
                "Σμ_formal",
                "E_corr",
                "Eᶠᵒʳᵐ",
                "Path",
                "Δ[E_corr]",
            }
            assert set(form_e_df.index.names) == {"Defect", "q"}

            if kwargs.get("skip_formatting", False):
                print("Checking `q` format")
                assert all(isinstance(i, int) for i in form_e_df.index.get_level_values("q").unique())

            if prev_df is not None:
                # format q (charge) index as int for comparison to account for skip_formatting usage:
                for df_to_compare in [form_e_df, prev_df]:
                    df_to_compare.index = df_to_compare.index.set_levels(
                        df_to_compare.index.levels[1].astype(int), level=1
                    )
                for col in form_e_df.columns:
                    if col not in [
                        "qE_F",
                        "Eᶠᵒʳᵐ",
                    ]:  # only ones which change with fermi level
                        print(f"Comparing {col} to previous form_e_df")
                        assert form_e_df[col].equals(prev_df[col])

                print("Comparing qE_F and Eᶠᵒʳᵐ to previous form_e_df")
                assert form_e_df["qE_F"].equals(prev_df["qE_F"]) == (
                    not kwargs.get("fermi_level", False)
                    or all(i.charge_state == 0 for i in defect_thermo.defect_entries.values())
                )
                assert form_e_df["Eᶠᵒʳᵐ"].equals(prev_df["Eᶠᵒʳᵐ"]) == (
                    not kwargs.get("fermi_level", False)
                    or all(i.charge_state == 0 for i in defect_thermo.defect_entries.values())
                )

            if not kwargs.get("fermi_level"):
                prev_df = form_e_df

        self.capsys.readouterr()  # clear previous stdout
        print("Checking get_symmetries_and_degeneracies()...")
        host_pg_order = group_order_from_schoenflies(
            schoenflies_from_structure(next(iter(defect_thermo.defect_entries.values())).defect.structure)
        )
        # test runs fine with different options for ``get_symmetries_and_degeneracies``:
        prev_df = None
        for kwargs in [
            {},  # straight up defaults
            {"skip_formatting": True},
            {"skip_formatting": True, "symprec": 0.1},
            {"skip_formatting": True, "symprec": 1},
        ]:
            if defect_thermo.bulk_formula in ["CdTe", "MgO", "Sb2O5"] and kwargs.get("symprec", False):
                continue  # slow cases due to large supercells / many defects, skip for tests (CdTe
                # explicitly tested later anyway)
            symm_df, output, symm_w = _run_func_and_capture_stdout_warnings(
                defect_thermo.get_symmetries_and_degeneracies, **kwargs
            )
            if kwargs.get("symprec") == 1:  # too-small-supercell warnings expected at this large symprec
                # (local cluster cannot cover the first coordination shell while allowing operation
                # translations at the 2*symprec anchor-noise scale, for typical supercell sizes):
                assert all("The supercell is too small" in str(warning.message) for warning in symm_w)
            else:
                assert not symm_w, "No warnings expected for get_symmetries_and_degeneracies"
            assert not output, "No output expected for get_symmetries_and_degeneracies"
            assert isinstance(symm_df, pd.DataFrame), "Expected a DataFrame"
            if kwargs.get("skip_formatting", False):
                print("Checking `q` format")
                assert all(isinstance(i, int) for i in symm_df.index.get_level_values("q").unique())

            print("Checking column and index names")
            assert set(symm_df.columns) == {
                "Site_Symm",
                "Defect_Symm",
                "g_Orient",
                "g_Spin",
                "g_Total",
                "Mult",
            }
            assert set(symm_df.index.names) == {"Defect", "q"}

            print("Checking orbit-stabiliser relation for site multiplicities & symmetries")
            # per-primitive-cell site multiplicities must satisfy the orbit-stabiliser relation against the
            # determined bulk site symmetries: Mult x |site point group| == |host point group|:
            for (defect_name, q), row in symm_df.iterrows():
                if "N/A" in (row["Site_Symm"], str(row["Mult"])):
                    continue  # symmetry/multiplicity determination failed; warned separately
                site_pg_order = group_order_from_schoenflies(row["Site_Symm"])
                assert np.isclose(row["Mult"] * site_pg_order, host_pg_order), (
                    f"{defect_name}_{q}: Mult {row['Mult']} x |{row['Site_Symm']}| ({site_pg_order}) "
                    f"!= {host_pg_order}"
                )

            if prev_df is not None:
                print("Comparing to previous symm_df")
                # format q (charge) index as int for comparison to account for skip_formatting usage:
                prev_df.index = prev_df.index.set_levels(prev_df.index.levels[1].astype(int), level=1)
                if kwargs.get("symprec") != 1 and (
                    defect_thermo.bulk_formula != "CdTe" or not kwargs.get("symprec")
                ):
                    assert symm_df.equals(prev_df)

            prev_df = symm_df

        # test runs fine with different options for ``get_equilibrium_concentrations``:
        print("Checking get_equilibrium_concentrations()...")
        prev_df = None
        for kwargs in [
            {},  # straight up defaults
            {"temperature": 550},
            {"temperature": 150, "fermi_level": 0.5},
            {"skip_formatting": True},
            {"lean": True},
            {"per_charge": False},
            {"per_charge": False, "per_site": True},
            {"skip_formatting": True, "per_charge": False, "per_site": True},
            {"lean": True, "skip_formatting": True, "per_charge": False, "per_site": True},
        ]:
            df, conc_output, conc_w = _run_func_and_capture_stdout_warnings(
                defect_thermo.get_equilibrium_concentrations, **kwargs
            )
            assert isinstance(df, pd.DataFrame)
            assert "Raw Concentration" not in df.columns
            if chempots is not None:
                print("Checking output for chempots set")
                assert any(
                    "No chemical potential limit specified! Using" in str(warn.message) for warn in conc_w
                )
                warn_message = next(
                    warn.message
                    for warn in conc_w
                    if "No chemical potential limit specified!" in str(warn.message)
                )
                default_limit = str(warn_message).split("Using ")[1].split(" for computing")[0]
                new_df, _new_conc_output, new_conc_w = _run_func_and_capture_stdout_warnings(
                    defect_thermo.get_equilibrium_concentrations, limit=default_limit, **kwargs
                )
                assert not new_conc_w
                assert new_df.equals(df)

            if not kwargs.get("fermi_level"):
                print("Checking output for fermi_level not set")
                assert "Fermi level was not set, so using mid-gap Fermi level" in conc_output

            chempots_warning = any(
                "No chemical potentials supplied, so using 0 for all chemical potentials"
                in str(warn.message)
                for warn in conc_w
            )
            print("Checking chempots_warning")
            assert chempots_warning == (chempots is None)
            assert len(conc_w) == 1  # either no limit specified or no chempots supplied warning

            if kwargs.get("skip_formatting", False):
                print("Checking `Charge` and `Concentration...` formats")
                if kwargs.get("per_charge", True):
                    assert all(isinstance(i, int) for i in df.index.get_level_values("Charge").unique())
                assert all(
                    isinstance(i, float) for col in df.columns if "Concentration" in col for i in df[col]
                )

            # assert formation energies unchanged vs prev_df:
            if (
                prev_df is not None
                and prev_df.index.names == df.index.names
                and not any(kwargs.get(i) for i in ["lean", "fermi_level"])
                and all(kwargs.get(i, True) for i in ["per_charge"])
            ):
                print("Comparing to previous conc_df")
                for df_to_compare in [df, prev_df]:
                    df_to_compare.index = df_to_compare.index.set_levels(
                        df_to_compare.index.levels[1].astype(int), level=1
                    )
                assert df["Formation Energy (eV)"].equals(prev_df["Formation Energy (eV)"])

            if not any(kwargs.get(i) for i in ["lean", "fermi_level"]) and all(
                kwargs.get(i, True) for i in ["per_charge"]
            ):
                prev_df = df

            if kwargs.get("lean", False):
                print("Checking lean columns and index names")
                if kwargs.get("per_charge", True):
                    assert set(df.columns) == {"Defect", "Charge", "Concentration (cm^-3)"}
                    assert set(df.index.names) == {None}
                else:
                    assert set(df.columns) == {"Concentration (cm^-3)"}
                    assert set(df.index.names) == {"Defect"}

            print("Checking column and index names for different kwargs")
            if kwargs.get("per_charge", True) and not kwargs.get("lean"):
                assert set(df.index.names) == {"Defect", "Charge"}
                assert "Charge State Population" in df.columns
            elif not kwargs.get("lean"):
                assert set(df.index.names) == {"Defect"}
                assert "Charge State Population" not in df.columns

            if kwargs.get("per_site", False) and not kwargs.get("lean"):
                assert "Concentration (per site)" in df.columns
                assert "Concentration (cm^-3)" in df.columns  # both now given

        self.capsys.readouterr()  # clear previous stdout
        print("Checking plot()...")
        figure_or_list, output, w = _run_func_and_capture_stdout_warnings(defect_thermo.plot)
        assert isinstance(figure_or_list, mpl.figure.Figure | list)
        assert not output
        if chempots is None:
            assert any(
                "You have not specified chemical potentials (`chempots`), so chemical potentials are set "
                "to zero for each species." in str(warn.message)
                for warn in w
            )

        print("Checking get_transition_levels()...")
        with warnings.catch_warnings(record=True) as w:
            tl_df = defect_thermo.get_transition_levels()
            assert set(tl_df.columns) == {"In Band Gap?", "eV from VBM"}
            assert set(tl_df.index.names) == {"Charges", "Defect"}
            all_tl_df = defect_thermo.get_transition_levels(all=True)
            assert set(all_tl_df.columns) == {
                "In Band Gap?",
                "eV from VBM",
                "N(Metastable)",
            }
            assert set(all_tl_df.index.names) == {"Charges", "Defect"}
            defect_thermo.print_transition_levels()
            defect_thermo.print_transition_levels(all=True)
        _print_warning_info(w)
        assert not w

        print(
            "Checking warnings/errors/outputs for get_equilibrium_fermi_level, "
            "get_fermi_level_and_concentrations, get_doping_windows, get_dopability_limits"
        )
        with pytest.raises(ValueError) as exc:
            defect_thermo.get_equilibrium_fermi_level()
        assert "No bulk DOS calculation (`bulk_dos`) provided" in str(exc.value)

        with pytest.raises(ValueError) as exc:
            defect_thermo.get_fermi_level_and_concentrations()
        assert "No bulk DOS calculation (`bulk_dos`) provided" in str(exc.value)

        if defect_thermo.chempots is None:
            with pytest.raises(ValueError) as exc:
                defect_thermo.get_doping_windows()
            assert "No chemical potentials supplied or present" in str(exc.value)
            assert "so doping windows cannot be calculated." in str(exc.value)

            with pytest.raises(ValueError) as exc:
                defect_thermo.get_dopability_limits()
            assert "No chemical potentials supplied or present" in str(exc.value)
            assert "so dopability limits cannot be calculated." in str(exc.value)

        else:
            doping_windows, windows_output, windows_w = _run_func_and_capture_stdout_warnings(
                defect_thermo.get_doping_windows
            )
            dopability_limits, limits_output, limits_w = _run_func_and_capture_stdout_warnings(
                defect_thermo.get_dopability_limits
            )
            for i in [windows_output, limits_output, windows_w, limits_w]:
                assert not i
            for doping_df in [doping_windows, dopability_limits]:
                _check_doping_windows_dopability_limits_df(doping_df)
                if "V2O5" in defect_thermo.bulk_formula:
                    assert set(doping_df.loc["n-type"]).issubset({"N/A", -np.inf, np.inf})
                    assert set(doping_df.loc["p-type"]).issubset({"N/A", -np.inf, np.inf})

            # some quick hard tests:
            # CdTe explicitly tested later in ``self.test_CdTe_dop...()`` in
            # ``DefectThermodynamicsCdTePlotsTestCase`` as we have different CdTe thermos here
            if "Sb2O5" in defect_thermo.bulk_formula:
                assert set(doping_windows.loc["n-type"]).issubset(
                    {"Sb-rich (Sb2O5-SbO2)", "inter_11_O_-1", 4.538}
                )
                assert set(doping_windows.loc["p-type"]).issubset(
                    {"O-rich (Sb2O5-O2)", "inter_2_Sb_5", -6.212}
                )
                Sb_rich_doping_windows = defect_thermo.get_doping_windows(limit="Sb-rich")
                assert set(Sb_rich_doping_windows.loc["n-type"]).issubset(
                    {"Sb-rich (Sb2O5-SbO2)", "inter_11_O_-1", 4.538}
                )
                assert set(Sb_rich_doping_windows.loc["p-type"]).issubset(
                    {"Sb-rich (Sb2O5-SbO2)", "inter_2_Sb_5", -8.107}
                )

                assert set(dopability_limits.loc["n-type"]).issubset(
                    {"Sb-rich (Sb2O5-SbO2)", "vac_1_Sb_-5", 4.241}
                )
                assert set(dopability_limits.loc["p-type"]).issubset(
                    {"O-rich (Sb2O5-O2)", "inter_2_Sb_5", 1.242}
                )
                Sb_rich_dopability_limits = defect_thermo.get_dopability_limits(limit="Sb-rich")
                assert set(Sb_rich_dopability_limits.loc["n-type"]).issubset(
                    {"Sb-rich (Sb2O5-SbO2)", "vac_1_Sb_-5", 4.241}
                )
                assert set(Sb_rich_dopability_limits.loc["p-type"]).issubset(
                    {"Sb-rich (Sb2O5-SbO2)", "inter_2_Sb_5", 1.621}
                )

            if "MgO" in defect_thermo.bulk_formula:
                # only (donor) Mg_O antisites, so only finite p-type doping window/limit
                assert set(doping_windows.loc["n-type"]).issubset({"N/A", -np.inf, np.inf})
                assert set(doping_windows.loc["p-type"]).issubset({"O-rich (MgO-O2)", "Mg_O_+4", 11.636})
                assert set(dopability_limits.loc["n-type"]).issubset({"N/A", -np.inf, np.inf})
                assert set(dopability_limits.loc["p-type"]).issubset(
                    {"O-rich (MgO-O2)", "Mg_O_+4", -2.909}
                )

        self.capsys.readouterr()  # clear previous stdout
        print("Checking dist_tol settings...")
        # test setting dist_tol:
        if (
            defect_thermo.bulk_formula == "CdTe"
            and defect_thermo.dist_tol == 1.5
            and len(defect_thermo.defect_entries) < 20
            and len(defect_thermo.defect_entries) > 3
        ):  # CdTe example defects
            # Int_Te_3_Unperturbed_1 is 1.23 Å from Int_Te_3_1 and 0.6 Å from Int_Te_3_2 (0.7 Å if parsed
            # as a point defect), the latter of which are 1.04 Å apart from each other when parsed as
            # defect complexes (using their constituent point defect sites), or 1.73 Å as point defects.
            # So, all Int_Te_3 merged with default dist_tol = 1.5 Å (or higher):
            self._check_CdTe_example_dist_tol(defect_thermo, 3)  # 1.5 Å default
            self._set_and_check_dist_tol(2.0, defect_thermo, 3)
            # for dist_tol < 1.04 Å (but greater than 0.7 Å), Int_Te_3_Unperturbed_1 and Int_Te_3_2 are
            # merged but Int_Te_3_1 is on its own:
            self._set_and_check_dist_tol(1.0, defect_thermo, 4)
            # no Int_Te_3 interstitials merged for dist_tol < 0.6 Å:
            self._set_and_check_dist_tol(0.5, defect_thermo, 5)

        # test mismatching chempot warnings:
        print("Checking mismatching chempots")
        mismatch_chempots = dict.fromkeys(Composition(defect_thermo.bulk_formula).as_dict(), -3)
        with warnings.catch_warnings(record=True) as w:
            defect_thermo.chempots = mismatch_chempots
        _print_warning_info(w)
        assert any(
            "Note that the raw (DFT) energy of the bulk supercell calculation" in str(warning.message)
            for warning in w
        )

        if check_guessing:  # test defect position guessing:
            print("Checking defect position guessing")
            guessed_def_pos_deviations = [
                entry.defect_supercell_site.distance_and_image_from_frac_coords(
                    entry.bulk_supercell.lattice.get_fractional_coords(
                        guess_defect_position(entry.defect_supercell)
                    )
                )[0]
                for entry in defect_thermo.defect_entries.values()
            ]
            print(np.mean(guessed_def_pos_deviations))
            first_entry = next(iter(defect_thermo.defect_entries.values()))
            # Note: V2O5 gives largest mismatch of test cases; average ~0.116*max(bulk_lattice.abc)
            # mismatch:
            assert (
                np.mean(guessed_def_pos_deviations) < np.max(first_entry.bulk_supercell.lattice.abc) * 0.13
            )

            print("Checking defect position guessing with bulk supercell reference")
            guessed_def_pos_deviations_w_bulk = [
                entry.defect_supercell_site.distance_and_image_from_frac_coords(
                    entry.bulk_supercell.lattice.get_fractional_coords(
                        guess_defect_position(entry.defect_supercell, bulk_supercell=entry.bulk_supercell)
                    )
                )[0]
                for entry in defect_thermo.defect_entries.values()
            ]
            print(np.mean(guessed_def_pos_deviations_w_bulk))
            # with-bulk guessing should do at least as well as without, within minor (0.1 Å) noise
            # tolerance (e.g. MgO / ZnS / SiSbTe3 / CdTe borderline cases where guessing without the bulk
            # reference does very slightly (or negligibly) better):
            assert np.mean(guessed_def_pos_deviations_w_bulk) <= np.mean(guessed_def_pos_deviations) + 0.1

        print("Checking dict attributes passed to defect_entries successfully")
        assert len(defect_thermo) == len(defect_thermo.defect_entries)  # __len__()
        assert dict(defect_thermo.items()) == defect_thermo.defect_entries  # __iter__()
        assert all(
            defect_entry_name in defect_thermo
            for defect_entry_name in defect_thermo.defect_entries  # __contains__()
        )

        _random_name, random_defect_entry = random.choice(list(defect_thermo.defect_entries.items()))
        print(f"Checking editing DefectThermodynamics entries dict, using {random_defect_entry.name}")
        assert (
            defect_thermo[random_defect_entry.name]
            == defect_thermo.defect_entries[random_defect_entry.name]
        )  # __getitem__()
        assert (
            defect_thermo.get(random_defect_entry.name)
            == defect_thermo.defect_entries[random_defect_entry.name]
        )  # get()
        random_defect_entry = defect_thermo.defect_entries[random_defect_entry.name]
        del defect_thermo[random_defect_entry.name]  # __delitem__()
        assert random_defect_entry.name not in defect_thermo
        defect_thermo[random_defect_entry.name] = random_defect_entry  # __setitem__()

    def _check_CdTe_example_dist_tol(self, defect_thermo, num_grouped_defects):
        print(f"Testing CdTe updated dist_tol: {defect_thermo.dist_tol}")
        # number of entries in Figure label (i.e. grouped defects)
        assert len(defect_thermo.plot().get_axes()[0].get_legend().get_texts()) == num_grouped_defects

    def _set_and_check_dist_tol(self, dist_tol, defect_thermo, num_grouped_defects=0, check_dists=True):
        defect_thermo.dist_tol = dist_tol
        assert defect_thermo.dist_tol == dist_tol
        if defect_thermo.bulk_formula == "CdTe" and len(defect_thermo.defect_entries) < 20:
            self._check_CdTe_example_dist_tol(defect_thermo, num_grouped_defects)
        defect_thermo.print_transition_levels()
        defect_thermo.print_transition_levels(all=True)

        if check_dists:
            self._check_dist_tol_equiv_dists(defect_thermo)
            print("Finished checking dists")

    def _check_dist_tol_equiv_dists(self, defect_thermo):
        # Note: This can be slow at times due to many repeated ``get_min_dist_between_equiv_sites`` calls;
        # we exploit the symmetry of ``get_min_dist_between_equiv_sites`` (i.e. ``d(a, b) == d(b, a)``) to
        # halve the number of intra-cluster calls (upper-triangular iteration)
        flattened_clustered_defect_entries_by_type = {
            f"{defect_type}_{cn}": cluster
            for defect_type, cluster_subdict in (defect_thermo.clustered_defect_entries_by_type.items())
            for cn, cluster in cluster_subdict.items()
        }
        for method, cluster_dict in [
            ("centroid", defect_thermo.clustered_defect_entries),
            ("single", flattened_clustered_defect_entries_by_type),
        ]:
            print(f"Checking dist_tol for {method} clustering")
            for cluster in cluster_dict.values():
                cluster_list = list(cluster)
                if len(cluster_list) == 1:  # no other entries to get min dist to
                    continue

                # compute each intra-cluster pair distance only once, updating per-entry minima on both
                # sides (since ``get_min_dist_between_equiv_sites`` is symmetric):
                min_dists = [float("inf")] * len(cluster_list)
                for i, entry in enumerate(cluster_list):
                    for j in range(i + 1, len(cluster_list)):
                        pair_dist = get_min_dist_between_equiv_sites(entry, cluster_list[j])
                        min_dists[i] = min(min_dists[i], pair_dist)
                        min_dists[j] = min(min_dists[j], pair_dist)

                for entry, min_dist in zip(cluster_list, min_dists, strict=True):
                    print(f"Checking dist_tol for {entry.name}")
                    # get_min_dist_between_equiv_sites checks min dists `in the primitive cells` by
                    # default, so this works even for periodicity-breaking supercells:
                    assert min_dist < defect_thermo.dist_tol  # min dist less than dist_tol

                    # pick some random entries from other clusters and check distances:
                    other_cluster_dict = (
                        defect_thermo.clustered_defect_entries
                        if method == "centroid"
                        else defect_thermo.clustered_defect_entries_by_type[entry.defect.net_name]
                    )
                    for other_cluster in other_cluster_dict.values():
                        if other_cluster == cluster:
                            continue
                        entry_from_other_cluster = next(iter(other_cluster))
                        print(f"Checking dist_tol for {entry.name}, vs {entry_from_other_cluster.name}")
                        assert get_min_dist_between_equiv_sites(entry, entry_from_other_cluster) > (
                            min_dist / 3 if method == "centroid" else min_dist
                        )
                        # with method = "centroid", the z distances (used for clustering based on
                        # ``dist_tol``) are the distances between cluster centroids (and so it is possible
                        # for the minimum distance between points in two different clusters to be less than
                        # ``dist_tol``), while for method = "single", the z distances are the minimum
                        # distances between all points in different clusters (so min distance between equiv
                        # sites should always be greater than ``dist_tol``).

    def _clear_symmetry_degeneracy_info(self, defect_thermo):
        for defect_entry in defect_thermo.defect_entries.values():
            for key in list(defect_entry.calculation_metadata.keys()):
                if "symmetry" in key:
                    del defect_entry.calculation_metadata[key]
            for key in list(defect_entry.degeneracy_factors.keys()):
                del defect_entry.degeneracy_factors[key]

    def test_initialisation_and_attributes(self):
        """
        Test initialisation and attributes of DefectsThermodynamics.
        """
        for defect_dict, name in [
            (self.CdTe_defect_dict, "CdTe_defect_dict"),
            (self.YTOS_defect_dict, "YTOS_defect_dict"),
            (self.Sb2Se3_defect_dict, "Sb2Se3_defect_dict"),
            (self.Sb2Si2Te6_defect_dict, "Sb2Si2Te6_defect_dict"),
            (self.V2O5_defect_dict, "V2O5_defect_dict"),
            (self.MgO_defect_dict, "MgO_defect_dict"),
        ]:
            print(f"Checking {name}; initialisation from list")
            with warnings.catch_warnings(record=True) as w:
                defect_thermo = DefectThermodynamics(list(defect_dict.values()))  # test init with list
            _print_warning_info(w)
            assert not w
            self._check_defect_thermo(defect_thermo, defect_dict)  # default values
            self.capsys.readouterr()  # clear previous stdout, if passed

            print(f"Checking {name}; initialisation from dict")
            defect_thermo = DefectThermodynamics(defect_dict)  # test init with dict
            self._check_defect_thermo(defect_thermo, defect_dict, check_dists=False)  # default values
            self.capsys.readouterr()  # clear previous stdout, if passed

            if "V2O5" in name:
                print(f"Checking {name}; initialisation from dict with chempots and el_refs")
                defect_thermo = DefectThermodynamics(
                    defect_dict,
                    chempots=self.V2O5_chempots,
                    el_refs=self.V2O5_chempots["elemental_refs"],
                )
                self._check_defect_thermo(
                    defect_thermo,
                    defect_dict,
                    chempots=self.V2O5_chempots,
                    el_refs=self.V2O5_chempots["elemental_refs"],
                    check_dists=False,  # for test efficiency
                )
                self.capsys.readouterr()  # clear previous stdout, if passed

                print(f"Checking {name}; initialisation from list with chempots and el_refs")
                defect_thermo = DefectThermodynamics(
                    list(defect_dict.values()), chempots=self.V2O5_chempots
                )
                self._check_defect_thermo(
                    defect_thermo,
                    defect_dict,
                    chempots=self.V2O5_chempots,
                    el_refs=self.V2O5_chempots["elemental_refs"],
                    check_dists=False,  # for test efficiency
                )
                self.capsys.readouterr()  # clear previous stdout, if passed

        print("Checking CdTe with mismatching chempots")
        with warnings.catch_warnings(record=True) as w:
            defect_thermo = DefectThermodynamics(self.CdTe_defect_dict, chempots={"Cd": -1.0, "Te": -6})
        _print_warning_info(w)
        assert len(w) == 1  # only chempot incompatibility warning
        assert str(w[0].message) == self.cdte_chempot_warning_message

        assert defect_thermo.bulk_dos is None
        defect_thermo.bulk_dos = os.path.join(
            self.CdTe_EXAMPLE_DIR, "CdTe_prim_k181818_NKRED_2_vasprun.xml.gz"
        )
        assert isinstance(defect_thermo.bulk_dos, FermiDos)
        assert np.isclose(defect_thermo.bulk_dos.get_cbm_vbm()[1], 1.65, atol=1e-2)

        defect_thermo.bulk_dos = defect_thermo.bulk_dos  # test setting with FermiDos input
        assert np.isclose(defect_thermo.bulk_dos.get_cbm_vbm()[1], 1.65, atol=1e-2)

        print("Checking CdTe with fermi dos")
        with warnings.catch_warnings(record=True) as w:
            defect_thermo = DefectThermodynamics(
                self.CdTe_defect_dict,
                bulk_dos=os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_prim_k181818_NKRED_2_vasprun.xml.gz"),
            )
        _print_warning_info(w)
        assert len(w) == 0  # no warning (e.g. VBM mismatch)
        assert isinstance(defect_thermo.bulk_dos, FermiDos)
        assert np.isclose(defect_thermo.bulk_dos.get_cbm_vbm()[1], 1.65, atol=1e-2)

    def test_DefectsParser_CdTe_defect_thermo_obj(self):
        """
        Test the |DefectThermodynamics| objects created from the
        ``DefectsParser.get_defect_thermodynamics()`` method.
        """
        self._check_defect_thermo(self.CdTe_defect_thermo)  # default values

    def test_DefectsParser_YTOS_defect_thermo_obj(self):
        self._check_defect_thermo(self.YTOS_defect_thermo)  # default values

    def test_DefectsParser_Sb2Se3_defect_thermo_obj(self):
        self._check_defect_thermo(self.Sb2Se3_defect_thermo)  # default values

    def test_DefectsParser_Sb2Si2Te6_defect_thermo_obj(self):
        self._check_defect_thermo(self.Sb2Si2Te6_defect_thermo)  # default values

    def test_DefectsParser_V2O5_defect_thermo_obj(self):
        self._check_defect_thermo(
            self.V2O5_defect_thermo,
            chempots=self.V2O5_chempots,
            el_refs=self.V2O5_chempots["elemental_refs"],
        )

    def test_DefectsParser_MgO_defect_thermo_obj(self):
        self._check_defect_thermo(
            self.MgO_defect_thermo,
            chempots=self.MgO_chempots,
            el_refs=self.MgO_chempots["elemental_refs"],
        )

    def test_DefectsParser_Sb2O5_defect_thermo_obj(self):
        self._check_defect_thermo(
            self.Sb2O5_defect_thermo,
            chempots=self.Sb2O5_chempots,
            el_refs=self.Sb2O5_chempots["elemental_refs"],
        )

    def test_DefectsParser_ZnS_defect_thermo_obj(self):
        self._check_defect_thermo(self.ZnS_defect_thermo, dist_tol=2.5)

    def _check_defect_thermo_no_metadata(self, defect_thermo, check_dists=True):
        # get set of random 7 entries from defect_entries_wout_metadata (7 because need full CdTe example
        # set for its semi-hard.. tests)
        defect_entries_wout_metadata = random.sample(
            list(defect_thermo.defect_entries.values()), min(7, len(defect_thermo.defect_entries))
        )
        for entry in defect_entries_wout_metadata:
            print(f"Setting metadata to empty for {entry.name}")
            entry.calculation_metadata = {}

        with pytest.raises(ValueError) as exc:
            DefectThermodynamics(defect_entries_wout_metadata)
        assert (
            "No VBM eigenvalue was supplied or able to be parsed from the defect entries ("
            "calculation_metadata attributes). Please specify the VBM eigenvalue in the function "
            "input."
        ) in str(exc.value)
        with pytest.raises(ValueError) as exc:
            DefectThermodynamics(defect_entries_wout_metadata, vbm=1.65)
        assert (
            "No band gap value was supplied or able to be parsed from the defect entries ("
            "calculation_metadata attributes). Please specify the band gap value in the function "
            "input."
        ) in str(exc.value)

        thermo_wout_metadata, output, w = _run_func_and_capture_stdout_warnings(
            DefectThermodynamics, defect_entries_wout_metadata, vbm=1.65, band_gap=1.499
        )
        assert not output
        _print_warning_info(w)
        assert not w
        # defect position guessing (independent of metadata) is checked on the full entry sets instead, as
        # its mean error threshold is set for these, which random subsets of the hardest cases can exceed:
        self._check_defect_thermo(thermo_wout_metadata, check_dists=check_dists, check_guessing=False)

        defect_entries_wout_metadata_or_degeneracy = random.sample(
            list(defect_thermo.defect_entries.values()), min(7, len(defect_thermo.defect_entries))
        )  # get set of random 7 entries from defect_entries_wout_metadata (7 needed for CdTe tests)
        for entry in defect_entries_wout_metadata_or_degeneracy:
            print(f"Setting metadata and degeneracy factors to empty for {entry.name}")
            entry.calculation_metadata = {}
            entry.degeneracy_factors = {}

        thermo_wout_metadata_or_degeneracy = DefectThermodynamics(
            defect_entries_wout_metadata_or_degeneracy, vbm=1.65, band_gap=1.499
        )
        self._check_defect_thermo(
            thermo_wout_metadata_or_degeneracy, check_dists=check_dists, check_guessing=False
        )
        symm_df = thermo_wout_metadata_or_degeneracy.get_symmetries_and_degeneracies()
        assert symm_df["g_Spin"].apply(lambda x: isinstance(x, int)).all()

        for defect_entry in defect_entries_wout_metadata_or_degeneracy:
            assert defect_entry.degeneracy_factors["spin degeneracy"] in {1, 2}
            assert isinstance(defect_entry.degeneracy_factors["orientational degeneracy"], int | float)

            defect_entry.degeneracy_factors = {}
            defect_entry.calculation_metadata = {}

            _conc = defect_entry.equilibrium_concentration()
            assert defect_entry.degeneracy_factors["spin degeneracy"] in {1, 2}
            assert isinstance(defect_entry.degeneracy_factors["orientational degeneracy"], int | float)

    def test_DefectsParser_CdTe_defect_thermo_obj_no_metadata(self):
        """
        Test the |DefectThermodynamics| objects created from the
        ``DefectsParser.get_defect_thermodynamics()`` method, with no prev
        parsed metadata.
        """
        self._check_defect_thermo_no_metadata(self.CdTe_defect_thermo)

    def test_DefectsParser_YTOS_defect_thermo_obj_no_metadata(self):
        self._check_defect_thermo_no_metadata(self.YTOS_defect_thermo)

    def test_DefectsParser_Sb2Se3_defect_thermo_obj_no_metadata(self):
        self._check_defect_thermo_no_metadata(self.Sb2Se3_defect_thermo)

    def test_DefectsParser_Sb2Si2Te6_defect_thermo_obj_no_metadata(self):
        self._check_defect_thermo_no_metadata(self.Sb2Si2Te6_defect_thermo)

    def test_DefectsParser_V2O5_defect_thermo_obj_no_metadata(self):
        self._check_defect_thermo_no_metadata(self.V2O5_defect_thermo)

    def test_DefectsParser_MgO_defect_thermo_obj_no_metadata(self):
        self._check_defect_thermo_no_metadata(self.MgO_defect_thermo, check_dists=False)

    def test_DefectsParser_Sb2O5_defect_thermo_obj_no_metadata(self):
        self._check_defect_thermo_no_metadata(self.Sb2O5_defect_thermo)

    def test_DefectsParser_ZnS_defect_thermo_obj_no_metadata(self):
        self._check_defect_thermo_no_metadata(self.ZnS_defect_thermo)

    def test_transition_levels_CdTe(self):
        """
        Test outputs of transition level functions for CdTe.
        """
        assert self.CdTe_defect_thermo.transition_level_map == {
            "Int_Te_3": {0.03783508887105158: [2, 1]},
            "Te_Cd": {},
            "v_Cd": {0.4706619368194853: [0, -2]},
        }

        tl_info = ["Defect: v_Cd", "Defect: Te_Cd"]
        tl_info_not_all = ["Transition level ε(0/-2) at 0.471 eV above the VBM"]
        tl_info_all = [
            "Transition level ε(-1*/-2) at 0.399 eV above the VBM",
            "Transition level ε(0/-1*) at 0.542 eV above the VBM",
        ]

        result, tl_output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.print_transition_levels
        )
        assert not result
        assert not w
        for i in (
            tl_info
            + tl_info_not_all
            + [
                "Defect: Int_Te_3\x1b",
                "Transition level ε(+2/+1) at 0.038 eV above the VBM",
            ]
        ):
            assert i in tl_output
        for i in [*tl_info_all, "Int_Te_3_a", "*", "Int_Te_3_b", "Int_Te_3_Unperturbed"]:
            assert i not in tl_output

        result, tl_output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.print_transition_levels, all=True
        )
        assert not result
        assert not w
        for i in (
            tl_info
            + tl_info_all
            + [
                "Defect: Int_Te_3\x1b",
                "Transition level ε(+2/+1) at 0.038 eV above the VBM",
                "Transition level ε(+2/+1*) at 0.097 eV above the VBM",
            ]
        ):
            assert i in tl_output

        for i in tl_info_not_all:
            assert i not in tl_output

        def _test_default_all_Int_Te_3_merged_print_TLs():
            result, tl_output, w = _run_func_and_capture_stdout_warnings(
                self.CdTe_defect_thermo.print_transition_levels
            )
            assert not result
            assert not w
            for i in (
                tl_info
                + tl_info_not_all
                + [
                    "Defect: Int_Te_3\x1b",
                    "Transition level ε(+2/+1) at 0.038 eV above the VBM",
                ]
            ):
                assert i in tl_output
            for i in [
                *tl_info_all,
                "Defect: Int_Te_3_a",
                "Defect: Int_Te_3_b",
                "Transition level ε(+2/+1) at 0.097 eV above the VBM",
            ]:
                assert i not in tl_output

            result, tl_output, w = _run_func_and_capture_stdout_warnings(
                self.CdTe_defect_thermo.print_transition_levels, all=True
            )
            assert not result
            assert not w
            for i in (
                tl_info
                + tl_info_all
                + [
                    "Defect: Int_Te_3\x1b",
                    "Transition level ε(+2/+1) at 0.038 eV above the VBM",
                ]
            ):
                assert i in tl_output

            for i in [
                *tl_info_not_all,
                "Defect: Int_Te_3_a",
                "Defect: Int_Te_3_b",
                "Transition level ε(+2/+1) at 0.097 eV above the VBM",
            ]:
                assert i not in tl_output

        _test_default_all_Int_Te_3_merged_print_TLs()  # test default
        self.CdTe_defect_thermo.dist_tol = 2.0
        _test_default_all_Int_Te_3_merged_print_TLs()  # same merging as default

        self.CdTe_defect_thermo.dist_tol = 1.0
        result, tl_output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.print_transition_levels
        )
        assert not result
        assert not w
        for i in (
            tl_info
            + tl_info_not_all
            + [
                "Defect: Int_Te_3_a",
                "Defect: Int_Te_3_b",
                "Transition level ε(+2/+1) at 0.097 eV above the VBM",
            ]
        ):
            assert i in tl_output
        for i in [
            *tl_info_all,
            "Defect: Int_Te_3\x1b",
            "Transition level ε(+2/+1) at 0.038 eV above the VBM",
        ]:
            assert i not in tl_output

        result, tl_output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.print_transition_levels, all=True
        )
        assert not result
        assert not w
        for i in (
            tl_info
            + tl_info_all
            + [
                "Defect: Int_Te_3_a",
                "Defect: Int_Te_3_b",
                "Transition level ε(+2/+1) at 0.097 eV above the VBM",
            ]
        ):
            assert i in tl_output

        for i in [
            *tl_info_not_all,
            "Defect: Int_Te_3\x1b",
            "Transition level ε(+2/+1) at 0.038 eV above the VBM",
        ]:
            assert i not in tl_output

        self.CdTe_defect_thermo.dist_tol = 0.5
        result, tl_output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.print_transition_levels
        )
        assert not result
        assert not w
        for i in (
            tl_info
            + tl_info_not_all
            + [
                "Defect: Int_Te_3_a",
                "Defect: Int_Te_3_b",
                "Defect: Int_Te_3_Unperturbed",
            ]
        ):
            assert i in tl_output
        for i in [
            *tl_info_all,
            "Defect: Int_Te_3\x1b",
            "Transition level ε(+2/+1) at 0.097 eV above the VBM",
            "Transition level ε(+2/+1) at 0.038 eV above the VBM",
        ]:
            assert i not in tl_output

        result, tl_output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.print_transition_levels, all=True
        )
        assert not result
        assert not w
        for i in (
            tl_info
            + tl_info_all
            + [
                "Defect: Int_Te_3_a",
                "Defect: Int_Te_3_b",
                "Defect: Int_Te_3_Unperturbed",
            ]
        ):
            assert i in tl_output

        for i in [
            *tl_info_not_all,
            "Defect: Int_Te_3\x1b",
            "Transition level ε(+2/+1) at 0.038 eV above the VBM",
            "Transition level ε(+2/+1) at 0.097 eV above the VBM",
        ]:
            assert i not in tl_output

    def test_get_transition_levels_CdTe(self):
        def _test_default_all_Int_Te_3_merged_tl_df(tl_df):
            assert tl_df.shape == (3, 2)
            assert list(tl_df.index.to_numpy()[0]) == ["v_Cd", "ε(0/-2)"]
            assert list(tl_df.iloc[0]) == [0.471, True]
            assert list(tl_df.index.to_numpy()[1]) == ["Te_Cd", "None"]
            assert list(tl_df.iloc[1]) == [np.inf, False]
            assert list(tl_df.index.to_numpy()[2]) == ["Int_Te_3", "ε(+2/+1)"]
            assert list(tl_df.iloc[2]) == [0.038, True]

        _test_default_all_Int_Te_3_merged_tl_df(self.CdTe_defect_thermo.get_transition_levels())
        self.CdTe_defect_thermo.dist_tol = 2.0
        _test_default_all_Int_Te_3_merged_tl_df(self.CdTe_defect_thermo.get_transition_levels())

        self.CdTe_defect_thermo.dist_tol = 1.0
        tl_df = self.CdTe_defect_thermo.get_transition_levels()
        assert tl_df.shape == (4, 2)
        assert list(tl_df.index.to_numpy()[2]) == ["Int_Te_3_a", "ε(+2/+1)"]
        assert list(tl_df.iloc[2]) == [0.097, True]
        assert list(tl_df.index.to_numpy()[3]) == ["Int_Te_3_b", "None"]
        assert list(tl_df.iloc[3]) == [np.inf, False]

        tl_df = self.CdTe_defect_thermo.get_transition_levels(all=True)
        assert tl_df.shape == (5, 3)
        assert list(tl_df.index.to_numpy()[3]) == ["Int_Te_3_a", "ε(+2/+1)"]
        assert list(tl_df.iloc[3]) == [0.097, True, 0]
        assert list(tl_df.index.to_numpy()[4]) == ["Int_Te_3_b", "None"]
        assert list(tl_df.iloc[4]) == [np.inf, False, 0]

        tl_df = self.CdTe_defect_thermo.get_transition_levels(all=True)
        assert tl_df.shape == (5, 3)
        assert list(tl_df.index.to_numpy()[0]) == ["v_Cd", "ε(0/-1*)"]
        assert list(tl_df.iloc[0]) == [0.542, True, 1]
        assert list(tl_df.index.to_numpy()[1]) == ["v_Cd", "ε(-1*/-2)"]
        assert list(tl_df.iloc[1]) == [0.399, True, 1]
        assert list(tl_df.index.to_numpy()[2]) == ["Te_Cd", "None"]
        assert list(tl_df.iloc[2]) == [np.inf, False, 0]
        assert list(tl_df.index.to_numpy()[3]) == ["Int_Te_3_a", "ε(+2/+1)"]
        assert list(tl_df.iloc[3]) == [0.097, True, 0]
        assert list(tl_df.index.to_numpy()[4]) == ["Int_Te_3_b", "None"]
        assert list(tl_df.iloc[4]) == [np.inf, False, 0]

        self.CdTe_defect_thermo.dist_tol = 0.5
        tl_df = self.CdTe_defect_thermo.get_transition_levels()
        assert tl_df.shape == (5, 2)
        assert list(tl_df.index.to_numpy()[2]) == ["Int_Te_3_a", "None"]
        assert list(tl_df.iloc[2]) == [np.inf, False]
        assert list(tl_df.index.to_numpy()[3]) == ["Int_Te_3_b", "None"]
        assert list(tl_df.iloc[3]) == [np.inf, False]
        assert list(tl_df.index.to_numpy()[4]) == ["Int_Te_3_Unperturbed", "None"]
        assert list(tl_df.iloc[4]) == [np.inf, False]

        tl_df = self.CdTe_defect_thermo.get_transition_levels(all=True)
        assert tl_df.shape == (6, 3)
        assert list(tl_df.index.to_numpy()[3]) == ["Int_Te_3_a", "None"]
        assert list(tl_df.iloc[3]) == [np.inf, False, 0]
        assert list(tl_df.index.to_numpy()[4]) == ["Int_Te_3_b", "None"]
        assert list(tl_df.iloc[4]) == [np.inf, False, 0]
        assert list(tl_df.index.to_numpy()[5]) == ["Int_Te_3_Unperturbed", "None"]
        assert list(tl_df.iloc[5]) == [np.inf, False, 0]

    def test_transition_levels_unstable_entries(self):
        """
        Test the ``unstable_entries`` keyword argument for
        ``get_transition_levels`` and ``print_transition_levels``.
        """
        for func in (
            self.CdTe_defect_thermo.get_transition_levels,
            self.CdTe_defect_thermo.print_transition_levels,
        ):
            with pytest.raises(ValueError) as exc:
                func(unstable_entries="banana")
            assert "`unstable_entries` option must be either True, False or 'not shallow'" in str(
                exc.value
            )

        # CdTe has no shallow states, so default ("not shallow") is a no-op == unstable_entries=True:
        default_tl_df = self.CdTe_defect_thermo.get_transition_levels()
        assert default_tl_df.equals(self.CdTe_defect_thermo.get_transition_levels(unstable_entries=True))
        for all in [False, True]:
            assert (
                self.CdTe_defect_thermo.get_transition_levels(all=all)
                .reset_index()
                .equals(
                    self.CdTe_defect_thermo.get_transition_levels(
                        all=all, unstable_entries=True
                    ).reset_index()
                )
            )

        # CdTe with unstable_entries=False prunes v_Cd_-1 & Int_Te_3_Unperturbed_1 (only stable outside the
        # gap). The remaining Int_Te_3_1 & Int_Te_3_2 are within ``dist_tol`` of each other (1.04 Å apart),
        # so they stay clustered and keep their ε(+2/+1) TL:
        false_tl_df = self.CdTe_defect_thermo.get_transition_levels(unstable_entries=False)
        assert ("Int_Te_3", "ε(+2/+1)") in default_tl_df.index
        assert ("Int_Te_3", "ε(+2/+1)") in false_tl_df.index
        assert ("v_Cd", "ε(0/-2)") in false_tl_df.index  # ground-state TL unaffected by removing v_Cd_-1

        # Se thermo has shallow & unstable states; pruning is monotonic (True ⊇ "not shallow" ⊇ False):
        func = self.Se_ext_no_pnict_thermo.get_transition_levels
        for all, (n_true, n_notshallow, n_false) in [(False, (39, 31, 27)), (True, (98, 83, 22))]:
            assert len(func(all=all, unstable_entries=True)) == n_true
            assert len(func(all=all)) == n_notshallow  # default is "not shallow"
            assert len(func(all=all, unstable_entries=False)) == n_false

        # pruning unstable entries can also split a defect cluster, when its remaining (stable) entries
        # were only clustered together (within ``dist_tol``) through the pruned entries; e.g. inter_6_S_0
        # and inter_6_S_-2 here, the only stable entries of the 10 in the inter_5_S cluster, which are then
        # separate defects (inter_6_S_a & inter_6_S_b) with no ε(0/-2) TL between them:
        true_tl_df, false_tl_df = func(unstable_entries=True), func(unstable_entries=False)
        assert ("inter_5_S", "ε(0/-2)") in true_tl_df.index
        assert not any("inter_6_S" in name for name in true_tl_df.index.get_level_values("Defect"))
        assert not any("inter_5_S" in name for name in false_tl_df.index.get_level_values("Defect"))
        assert ("inter_6_S_a", "None") in false_tl_df.index
        assert ("inter_6_S_b", "None") in false_tl_df.index
        # ...or inter_7_Cl_-1, split from the inter_8_Cl cluster, removing its ε(0/-1) TL:
        assert {("inter_8_Cl", "ε(+1/0)"), ("inter_8_Cl", "ε(0/-1)")}.issubset(true_tl_df.index)
        assert ("inter_8_Cl", "ε(+1/0)") in false_tl_df.index
        assert ("inter_8_Cl", "ε(0/-1)") not in false_tl_df.index
        assert ("inter_7_Cl", "None") in false_tl_df.index

        # shallow sub_1_Te_on_Se_1/+2 states pruned by default, no single-electron TLs when ``False`` (
        # only 0/-2 TL remains):
        def _sub_Te_TLs(unstable_entries):
            TL_df = self.Se_ext_no_pnict_thermo.get_transition_levels(
                all=True, unstable_entries=unstable_entries
            )
            return TL_df[TL_df.index.get_level_values("Defect").str.contains("sub_1_Te_on_Se")]

        assert len(_sub_Te_TLs(True)) == 4  # ε(+2/+1), ε(+1/0), ε(0/-1*), ε(-1*/-2)
        assert list(_sub_Te_TLs("not shallow").index.get_level_values("Charges")) == [
            "ε(0/-1*)",
            "ε(-1*/-2)",
        ]
        assert _sub_Te_TLs(False).empty

        # kwargs are passed through to prune_to_stable_entries (stricter tolerance prunes more):
        assert len(
            self.Se_ext_no_pnict_thermo.get_transition_levels(
                all=True, unstable_entries=False, charge_stability_tolerance=0.1
            )
        ) < len(self.Se_ext_no_pnict_thermo.get_transition_levels(all=True, unstable_entries=False))

        # print_transition_levels delegates correctly: a shallow TL shown with unstable_entries=True is
        # omitted by default ("not shallow"), and no spurious warnings are emitted:
        _, true_output, true_w = _run_func_and_capture_stdout_warnings(
            self.Se_ext_no_pnict_thermo.print_transition_levels, unstable_entries=True
        )
        _, default_output, default_w = _run_func_and_capture_stdout_warnings(
            self.Se_ext_no_pnict_thermo.print_transition_levels
        )
        assert not true_w
        assert not default_w
        assert "Transition level ε(+1/0)" in true_output  # sub_1_Te_on_Se +1/0 shallow state
        assert len(default_output) < len(true_output)  # default prunes shallow states

        # print_transition_levels and get_transition_levels apply pruning consistently (i.e. pruning is
        # not applied twice when print delegates with all=True), for each unstable_entries option:
        for unstable_entries in [True, "not shallow", False]:
            tl_df = self.Se_ext_no_pnict_thermo.get_transition_levels(
                all=True, unstable_entries=unstable_entries
            )
            n_real_tls = int((tl_df.index.get_level_values("Charges") != "None").sum())
            _, output, _ = _run_func_and_capture_stdout_warnings(
                self.Se_ext_no_pnict_thermo.print_transition_levels,
                all=True,
                unstable_entries=unstable_entries,
            )
            assert output.count("Transition level ") == n_real_tls

    def test_get_symmetries_degeneracies(self):
        """
        Test symmetry and degeneracy functions.

        Also tests that the symmetry and degeneracy functions still work if the
        symmetry and degeneracy metadata wasn't parsed earlier for any reason
        (e.g. transferring from old doped versions, from pymatgen-analysis-
        defects objects etc), with ``reset_thermo=True``.
        """
        for reset_thermo in [False, True]:
            for check_func, thermo in [
                (self._check_CdTe_symmetries_degeneracies, self.CdTe_defect_thermo),
                (
                    self._check_MgO_symmetries_degeneracies,
                    loadfn(f"{module_path}/../examples/MgO/MgO_thermo.json.gz"),
                ),
                (self._check_YTOS_symmetries_degeneracies, self.YTOS_defect_thermo),
                (self._check_Sb2O5_symmetries_degeneracies, self.Sb2O5_defect_thermo),
            ]:
                print(
                    f"Checking symmetries & degeneracies for {thermo.bulk_formula}, reset_thermo"
                    f"={reset_thermo}"
                )
                if reset_thermo:
                    self._clear_symmetry_degeneracy_info(thermo)
                check_func(thermo)

            self.setUp()  # reset thermo objects on 2nd run (with ``reset_thermo=True``)

    def _check_CdTe_symmetries_degeneracies(self, CdTe_defect_thermo: DefectThermodynamics):
        sym_degen_df = CdTe_defect_thermo.get_symmetries_and_degeneracies()
        print(sym_degen_df)
        assert sym_degen_df.shape == (7, 6)
        assert list(sym_degen_df.columns) == [
            "Site_Symm",
            "Defect_Symm",
            "g_Orient",
            "g_Spin",
            "g_Total",
            "Mult",
        ]
        assert list(sym_degen_df.index.names) == ["Defect", "q"]
        # hardcoded tests to ensure ordering is consistent (by defect type according to
        # sort_defect_entries, then by charge state from left (most positive) to right (most negative),
        # as would appear on a TL diagram)
        cdte_sym_degen_lists = [
            ["v_Cd", "0", "Td", "C2v", 6.0, 1, 6.0, 1.0],
            ["v_Cd", "-1", "Td", "C3v", 4.0, 2, 8.0, 1.0],
            ["v_Cd", "-2", "Td", "Td", 1.0, 1, 1.0, 1.0],
            ["Te_Cd", "+1", "Td", "C3v", 4.0, 2, 8.0, 1.0],
            ["Int_Te_3", "+2", "C1", "Cs", 0.5, 1, 0.5, 24.0],
            ["Int_Te_3", "+1", "Cs", "C2v", 0.5, 2, 1.0, 12.0],
            ["Int_Te_3_Unperturbed", "+1", "C1", "Cs", 0.5, 2, 1.0, 24.0],
        ]
        _compare_sym_degen_df_to_expected_lists(sym_degen_df, cdte_sym_degen_lists)

        non_formatted_sym_degen_df = self.CdTe_defect_thermo.get_symmetries_and_degeneracies(
            skip_formatting=True
        )
        print(non_formatted_sym_degen_df)  # for debugging
        _compare_sym_degen_df_to_expected_lists(
            non_formatted_sym_degen_df, cdte_sym_degen_lists, format_int=True
        )

    def _check_MgO_symmetries_degeneracies(self, MgO_defect_thermo: DefectThermodynamics):
        sym_degen_df = MgO_defect_thermo.get_symmetries_and_degeneracies()
        # print(sym_degen_df)
        assert sym_degen_df.shape == (5, 6)
        assert list(sym_degen_df.columns) == [
            "Site_Symm",
            "Defect_Symm",
            "g_Orient",
            "g_Spin",
            "g_Total",
            "Mult",
        ]
        assert list(sym_degen_df.index.names) == ["Defect", "q"]
        # hardcoded tests to ensure ordering is consistent (by defect type according to
        # sort_defect_entries, then by charge state from left (most positive) to right (most negative),
        # as would appear on a TL diagram)
        mgo_sym_degen_lists = [
            ["Mg_O", "+4", "Oh", "C2v", 12.0, 1, 12.0, 1.0],
            ["Mg_O", "+3", "Oh", "C3v", 8.0, 2, 16.0, 1.0],
            ["Mg_O", "+2", "Oh", "C3v", 8.0, 1, 8.0, 1.0],
            ["Mg_O", "+1", "Oh", "Cs", 24.0, 2, 48.0, 1.0],
            ["Mg_O", "0", "Oh", "Cs", 24.0, 1, 24.0, 1.0],
        ]
        _compare_sym_degen_df_to_expected_lists(sym_degen_df, mgo_sym_degen_lists)

        non_formatted_sym_degen_df = MgO_defect_thermo.get_symmetries_and_degeneracies(
            skip_formatting=True
        )
        print(non_formatted_sym_degen_df)  # for debugging
        _compare_sym_degen_df_to_expected_lists(
            non_formatted_sym_degen_df, mgo_sym_degen_lists, format_int=True
        )

    def _check_YTOS_symmetries_degeneracies(self, YTOS_defect_thermo: DefectThermodynamics):
        # this behaviour is also tested extensively in ``test_analysis.py``;
        # ``test_bulk_symprec_and_periodicity_breaking_checks``
        sym_degen_df, _, _ = _run_func_and_capture_stdout_warnings(
            YTOS_defect_thermo.get_symmetries_and_degeneracies
        )
        # hardcoded tests to ensure symmetry determination working as expected:
        assert list(sym_degen_df.loc[("Int_F", "-1")]) == ["C4v", "C4v", 1.0, 1, 1.0, 2.0]

        sym_degen_df, _, _ = _run_func_and_capture_stdout_warnings(
            YTOS_defect_thermo.get_symmetries_and_degeneracies, symprec=0.1
        )
        assert list(sym_degen_df.loc[("Int_F", "-1")]) == ["C4v", "C4v", 1.0, 1, 1.0, 2.0]

        sym_degen_df, _, _ = _run_func_and_capture_stdout_warnings(
            YTOS_defect_thermo.get_symmetries_and_degeneracies, symprec=0.01
        )
        assert list(sym_degen_df.loc[("Int_F", "-1")]) == ["C4v", "Cs", 4.0, 1, 4.0, 2.0]

        sym_degen_df, _, _ = _run_func_and_capture_stdout_warnings(
            YTOS_defect_thermo.get_symmetries_and_degeneracies, bulk_symprec=0.005
        )
        assert list(sym_degen_df.loc[("Int_F", "-1")]) == ["Cs", "C4v", 0.25, 1, 0.25, 8.0]

    def _check_Sb2O5_symmetries_degeneracies(self, Sb2O5_defect_thermo: DefectThermodynamics):
        sym_degen_df = Sb2O5_defect_thermo.get_symmetries_and_degeneracies()
        # hardcoded tests to ensure symmetry determination working as expected:
        assert any(
            list(sym_degen_df.iloc[i]) == ["C1", "C1", 1.0, 2, 2.0, 4.0]
            for i in range(sym_degen_df.shape[0])
        )
        assert any(
            list(sym_degen_df.index.to_numpy()[i]) == ["inter_2_Sb", "0"]
            for i in range(sym_degen_df.shape[0])
        )

        sym_degen_df = Sb2O5_defect_thermo.get_symmetries_and_degeneracies(symprec=0.1)
        assert any(
            list(sym_degen_df.iloc[i]) == ["C1", "C1", 1.0, 2, 2.0, 4.0]
            for i in range(sym_degen_df.shape[0])
        )

        sym_degen_df = Sb2O5_defect_thermo.get_symmetries_and_degeneracies(symprec=0.2)
        assert any(
            list(sym_degen_df.iloc[i]) == ["C1", "Ci", 0.5, 2, 1.0, 4.0]
            for i in range(sym_degen_df.shape[0])
        )

    def _check_form_en_df(self, form_en_df, fermi_level=None, defect_thermo=None):
        """
        Check the sum of formation energy terms equals the total formation
        energy in the `get_formation_energies` DataFrame.
        """
        if defect_thermo is not None:  # check defect sorting
            sorted_defect_entries = sort_defect_entries(
                {defect_entry.name: defect_entry for defect_entry in defect_thermo.defect_entries.values()}
            )
            assert list(form_en_df.index.get_level_values("Defect").values) == [
                defect_entry.name.rsplit("_", 1)[0] for defect_entry in sorted_defect_entries.values()
            ]

        columns_to_sum = form_en_df.iloc[:, :-3]  # last 3 cols are form E, path, corr error, so omit
        # ignore strings if chempots is "N/A":
        numeric_columns = columns_to_sum.apply(pd.to_numeric, errors="coerce")
        print(f"Numeric columns: {numeric_columns}")  # for debugging

        # assert the sum of formation energy terms equals the total formation energy:
        for i, _row in enumerate(form_en_df.iterrows()):
            assert np.isclose(numeric_columns.iloc[i].sum(), form_en_df.iloc[i]["Eᶠᵒʳᵐ"], atol=1e-3)

        if fermi_level is not None:  # check q*E_F term
            print(
                form_en_df.index.get_level_values("q").to_numpy().astype(int) * fermi_level,
                form_en_df.iloc[:, 2],
            )
            assert np.allclose(
                form_en_df.index.get_level_values("q").to_numpy().astype(int) * fermi_level,
                form_en_df.iloc[:, 2],
                atol=2e-3,
            )

    def test_formation_energies_CdTe(self):
        """
        Here we test the ``DefectThermodynamics.get_formation_energies``,
        ``DefectThermodynamics.get_formation_energy``, and
        ``DefectEntry.formation_energy`` methods.
        """
        form_en_df_cols = [
            "ΔEʳᵃʷ",
            "qE_VBM",
            "qE_F",
            "Σμ_ref",
            "Σμ_formal",
            "E_corr",
            "Eᶠᵒʳᵐ",
            "Path",
            "Δ[E_corr]",
        ]
        form_en_df_indices = ["Defect", "q"]

        form_en_df, output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.get_formation_energies
        )

        self._check_chempot_w_and_fermi_message(w, output)
        assert form_en_df.shape == (7, 9)
        assert list(form_en_df.columns) == form_en_df_cols
        assert list(form_en_df.index.names) == form_en_df_indices
        # hardcoded tests to ensure ordering is consistent:
        cdte_form_en_lists = [
            [
                "v_Cd",
                "0",
                4.166,
                0.0,
                0.0,
                "N/A",
                0,
                0.0,
                4.166,
                f"{self.CdTe_EXAMPLE_DIR}/v_Cd_0/vasp_ncl",
                0.0,
            ],
            [
                "v_Cd",
                "-1",
                6.13,
                -1.646,
                -0.749,
                "N/A",
                0,
                0.225,
                3.959,
                f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-1/vasp_ncl",
                0.008,
            ],
            [
                "v_Cd",
                "-2",
                7.661,
                -3.293,
                -1.499,
                "N/A",
                0,
                0.739,
                3.608,
                f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl",
                0.011,
            ],
            [
                "Te_Cd",
                "+1",
                -2.906,
                1.646,
                0.749,
                "N/A",
                0,
                0.238,
                -0.272,
                f"{self.CdTe_EXAMPLE_DIR}/Te_Cd_+1/vasp_ncl",
                0.004,
            ],
            [
                "Int_Te_3",
                "+2",
                -7.105,
                3.293,
                1.499,
                "N/A",
                0,
                0.896,
                -1.417,
                f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl",
                0.028,
            ],
            [
                "Int_Te_3",
                "+1",
                -4.819,
                1.646,
                0.749,
                "N/A",
                0,
                0.295,
                -2.128,
                f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_1/vasp_ncl",
                0.004,
            ],
            [
                "Int_Te_3_Unperturbed",
                "+1",
                -4.762,
                1.646,
                0.749,
                "N/A",
                0,
                0.297,
                -2.069,
                f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_Unperturbed_1/vasp_ncl",
                0.006,
            ],
        ]
        # test sum of formation energy terms equals total and other formation energy df properties:
        self._check_form_en_df(form_en_df, fermi_level=0.749, defect_thermo=self.CdTe_defect_thermo)

        _compare_form_en_df_to_expected_lists(
            form_en_df,
            cdte_form_en_lists,
            defect_thermo=self.CdTe_defect_thermo,
            fermi_level=0.7493,
        )

        with pytest.raises(ValueError) as exc:
            self.CdTe_defect_thermo.get_formation_energy("v_Cd_3")
        assert "No matching DefectEntry with v_Cd_3 in name found in " in str(exc.value)
        assert "DefectThermodynamics.defect_entries, which have names:" in str(exc.value)
        assert (
            "['v_Cd_0', 'v_Cd_-1', 'v_Cd_-2', 'Te_Cd_+1', 'Int_Te_3_2', 'Int_Te_3_1', "
            "'Int_Te_3_Unperturbed_1']" in str(exc.value)
        )

        for i, defect_entry in enumerate(self.CdTe_defect_thermo.defect_entries.values()):
            new_entry = deepcopy(defect_entry)
            _vbm = new_entry.calculation_metadata.pop("vbm")
            assert np.isclose(
                new_entry.formation_energy(fermi_level=0.7493, vbm=self.CdTe_defect_thermo.vbm),
                form_en_df.iloc[i, 6],
                atol=1e-3,
            )
            with warnings.catch_warnings(record=True) as w:
                _form_en = new_entry.formation_energy(fermi_level=0.7493)
            print([str(i.message) for i in w])  # for debugging
            if new_entry.charge_state != 0:
                assert "No chemical potentials supplied" in str(w[0].message)
                assert (
                    "VBM eigenvalue was not set, and is not present in "
                    "DefectEntry.calculation_metadata. Formation energy will be inaccurate!"
                ) in str(w[-1].message)
            else:
                print(f"No VBM warnings for {new_entry.name}")  # v_Cd_0
                assert "No chemical potentials supplied" in str(w[0].message)
                assert all("VBM eigenvalue was not set" not in str(i.message) for i in w)

        non_formatted_form_en_df, output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.get_formation_energies, skip_formatting=True
        )

        self._check_chempot_w_and_fermi_message(w, output)
        _compare_form_en_df_to_expected_lists(
            non_formatted_form_en_df,
            cdte_form_en_lists,
            format_int=True,
            defect_thermo=self.CdTe_defect_thermo,
            fermi_level=0.7493,
        )

        # with chempots:
        list_of_dfs, output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.get_formation_energies, self.CdTe_chempots
        )
        assert isinstance(list_of_dfs, list)
        assert len(list_of_dfs) == 2
        assert not w
        assert "Fermi level was not set" in output

        te_rich_df = list_of_dfs[1]  # Te-rich
        for limit in ["Te-rich", "CdTe-Te"]:
            df, output, w = _run_func_and_capture_stdout_warnings(
                self.CdTe_defect_thermo.get_formation_energies, self.CdTe_chempots, limit=limit
            )
            self._check_no_w_fermi_message_and_new_matches_ref_df(output, w, df, te_rich_df)
            assert df.shape == (7, 9)
            assert list(df.columns) == form_en_df_cols
            assert list(df.index.names) == form_en_df_indices

        list_of_dfs, output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.get_formation_energies,
            chempots=self.CdTe_chempots,
            el_refs=self.CdTe_chempots["elemental_refs"],
        )
        assert "Fermi level was not set" in output
        assert not w
        assert list_of_dfs[1].equals(te_rich_df)

        manual_te_rich_df, output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.get_formation_energies,
            chempots=self.CdTe_chempots["limits_wrt_el_refs"]["CdTe-Te"],
            el_refs=self.CdTe_chempots["elemental_refs"],
        )
        self._check_no_w_fermi_message_and_new_matches_ref_df(output, w, manual_te_rich_df, te_rich_df)
        manual_te_rich_df_w_fermi, output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.get_formation_energies,
            chempots=self.CdTe_chempots["limits_wrt_el_refs"]["CdTe-Te"],
            el_refs=self.CdTe_chempots["elemental_refs"],
            fermi_level=0.7493,  # default mid-gap value
        )
        assert "Fermi level was not set" not in output
        assert not w
        assert manual_te_rich_df_w_fermi.equals(te_rich_df)

        self.CdTe_defect_thermo.chempots = self.CdTe_chempots
        preset_te_rich_dfs, output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.get_formation_energies
        )
        assert "Fermi level was not set" in output
        assert not w
        assert preset_te_rich_dfs[1].equals(te_rich_df)

        cdte_te_rich_form_en_lists = [
            [
                "v_Cd",
                "0",
                4.166,
                0.0,
                0.0,
                -1.016,
                -1.251,
                0.0,
                1.899,
                f"{self.CdTe_EXAMPLE_DIR}/v_Cd_0/vasp_ncl",
                0.0,
            ],
            [
                "v_Cd",
                "-1",
                6.13,
                -1.646,
                -0.749,
                -1.016,
                -1.251,
                0.225,
                1.692,
                f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-1/vasp_ncl",
                0.008,
            ],
            [
                "v_Cd",
                "-2",
                7.661,
                -3.293,
                -1.499,
                -1.016,
                -1.251,
                0.739,
                1.341,
                f"{self.CdTe_EXAMPLE_DIR}/v_Cd_-2/vasp_ncl",
                0.011,
            ],
            [
                "Te_Cd",
                "+1",
                -2.906,
                1.646,
                0.749,
                3.455,
                -1.251,
                0.238,
                1.932,
                f"{self.CdTe_EXAMPLE_DIR}/Te_Cd_+1/vasp_ncl",
                0.004,
            ],
            [
                "Int_Te_3",
                "+2",
                -7.105,
                3.293,
                1.499,
                4.471,
                0.0,
                0.896,
                3.054,
                f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_2/vasp_ncl",
                0.028,
            ],
            [
                "Int_Te_3",
                "+1",
                -4.819,
                1.646,
                0.749,
                4.471,
                0.0,
                0.295,
                2.342,
                f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_1/vasp_ncl",
                0.004,
            ],
            [
                "Int_Te_3_Unperturbed",
                "+1",
                -4.762,
                1.646,
                0.749,
                4.471,
                0.0,
                0.297,
                2.402,
                f"{self.CdTe_EXAMPLE_DIR}/Int_Te_3_Unperturbed_1/vasp_ncl",
                0.006,
            ],
        ]

        # test sum of formation energy terms equals total and other formation energy df properties:
        self._check_form_en_df(te_rich_df, fermi_level=0.7493, defect_thermo=self.CdTe_defect_thermo)
        _compare_form_en_df_to_expected_lists(
            te_rich_df,
            cdte_te_rich_form_en_lists,
            defect_thermo=self.CdTe_defect_thermo,
            fermi_level=0.7493,
        )

        # test same non-formatted output with chempots:
        list_of_dfs, output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.get_formation_energies, self.CdTe_chempots, skip_formatting=True
        )
        assert not w
        assert "Fermi level was not set" in output
        non_formatted_te_rich_df = list_of_dfs[1]  # Te-rich
        for limit in ["Te-rich", "CdTe-Te"]:
            df, output, w = _run_func_and_capture_stdout_warnings(
                self.CdTe_defect_thermo.get_formation_energies,
                self.CdTe_chempots,
                limit=limit,
                skip_formatting=True,
            )
            self._check_no_w_fermi_message_and_new_matches_ref_df(output, w, df, non_formatted_te_rich_df)
        _compare_form_en_df_to_expected_lists(
            non_formatted_te_rich_df,
            cdte_te_rich_form_en_lists,
            format_int=True,
            defect_thermo=self.CdTe_defect_thermo,
            fermi_level=0.7493,
        )

        # hard test random case with random chempots, el_refs and fermi level
        manual_form_en_df, output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.get_formation_energies,
            chempots={"Te": 3, "Cd": -1},
            fermi_level=3,
            el_refs={"Cd": -12, "Te": -1},
        )
        assert "Fermi level was not set" not in output
        assert len(w) == 1  # only mis-matching chempot warning
        assert manual_form_en_df.shape == (7, 9)
        # test sum of formation energy terms equals total and other formation energy df properties:
        self._check_form_en_df(manual_form_en_df, fermi_level=3, defect_thermo=self.CdTe_defect_thermo)

        # first 4 columns the same, then 3 diff, one the same (E_corr), E_form diff, path the same:
        manual_thermo = deepcopy(self.CdTe_defect_thermo)
        manual_thermo.chempots = {"Te": 3, "Cd": -1}
        manual_thermo.el_refs = {"Cd": -12, "Te": -1}
        for i, row in manual_form_en_df.iterrows():
            assert list(row)[:2] == list(te_rich_df.loc[i])[:2]
            assert list(row)[2:5] != list(te_rich_df.loc[i])[2:5]
            assert list(row)[5] == list(te_rich_df.loc[i])[5]
            assert list(row)[6] != list(te_rich_df.loc[i])[6]
            assert list(row)[7] == list(te_rich_df.loc[i])[7]
            assert list(row)[8] == list(te_rich_df.loc[i])[8]
            _check_formation_energy_methods(list(i) + list(row), manual_thermo, 3)

        assert list(manual_form_en_df.iloc[2])[:-2] == [  # "v_Cd", "-2",
            7.661,
            -3.293,
            -6,
            -12,
            -1,
            0.739,
            -13.893,
        ]
        assert list(manual_form_en_df.index.to_numpy()[2]) == ["v_Cd", "-2"]
        assert list(manual_form_en_df.iloc[4])[:-2] == [  # "Int_Te_3", "+2",
            -7.105,
            3.293,
            6,
            1,
            -3,
            0.896,
            1.085,
        ]
        assert list(manual_form_en_df.index.to_numpy()[4]) == ["Int_Te_3", "+2"]

    def _check_no_w_fermi_message_and_new_matches_ref_df(self, output, w, new_df, ref_df):
        assert "Fermi level was not set" in output
        assert not w
        assert new_df.equals(ref_df)

    def _check_chempot_w_and_fermi_message(self, w, output):
        assert len(w) == 1
        assert (
            "No chemical potentials supplied, so using 0 for all chemical potentials. Formation "
            "energies (and concentrations) will likely be highly inaccurate!"
        ) in str(w[0].message)

        assert (
            "Fermi level was not set, so using mid-gap Fermi level (E_g/2 = 0.75 eV relative to the VBM)."
        ) in output

    def _check_chempots_dict(self, chempots_dict):
        # in the chempots dict, for each subdict in chempots["limits"], it should match the sum of
        # the chempots["limits_wrt_el_refs"] and chempots["elemental_refs"]:
        for limit, subdict in chempots_dict["limits"].items():
            for el, mu in subdict.items():
                assert np.isclose(
                    mu,
                    chempots_dict["limits_wrt_el_refs"][limit][el] + chempots_dict["elemental_refs"][el],
                )

    def test_parse_chempots_CdTe(self):
        """
        Testing different combos of setting `chempots` and `el_refs`.
        """
        # Note that `_parse_chempots()` has also been indirectly tested via the plotting tests
        orig_cdte_defect_thermo = deepcopy(self.CdTe_defect_thermo)
        assert not self.CdTe_defect_thermo.chempots
        self.CdTe_defect_thermo.chempots = self.CdTe_chempots
        self._check_chempots_dict(self.CdTe_defect_thermo.chempots)
        assert self.CdTe_defect_thermo.chempots == self.CdTe_chempots
        assert self.CdTe_defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]
        self._check_chempots_dict(self.CdTe_defect_thermo.chempots)
        assert self.CdTe_defect_thermo.chempots == self.CdTe_chempots  # the same
        assert self.CdTe_defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]  # the same

        self.CdTe_defect_thermo.chempots = {"Cd": -1.25, "Te": 0}  # Te-rich
        self._check_chempots_dict(self.CdTe_defect_thermo.chempots)
        semi_manual_chempots_dict = {
            "limits_wrt_el_refs": {"User Chemical Potentials": {"Cd": -1.25, "Te": 0}},
            "elemental_refs": {"Te": -4.47069234, "Cd": -1.01586484},
            "limits": {"User Chemical Potentials": {"Cd": -2.26586484, "Te": -4.47069234}},
        }
        assert self.CdTe_defect_thermo.chempots == semi_manual_chempots_dict
        assert self.CdTe_defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]

        self._check_chempots_dict(self.CdTe_defect_thermo.chempots)
        assert self.CdTe_defect_thermo.chempots == semi_manual_chempots_dict  # the same
        assert self.CdTe_defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]  # the same
        self.CdTe_defect_thermo.chempots = None
        self._check_chempots_dict(self.CdTe_defect_thermo.chempots)
        manual_zeroed_rel_chempots_dict = deepcopy(semi_manual_chempots_dict)
        manual_zeroed_rel_chempots_dict["limits_wrt_el_refs"]["User Chemical Potentials"] = {
            "Cd": 0,
            "Te": 0,
        }
        manual_zeroed_rel_chempots_dict["limits"]["User Chemical Potentials"] = self.CdTe_chempots[
            "elemental_refs"
        ]
        assert self.CdTe_defect_thermo.chempots == manual_zeroed_rel_chempots_dict
        assert self.CdTe_defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]  # unchanged
        self._check_chempots_dict(self.CdTe_defect_thermo.chempots)
        assert self.CdTe_defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]  # the same
        assert self.CdTe_defect_thermo.chempots == manual_zeroed_rel_chempots_dict  # the same
        self.CdTe_defect_thermo.chempots = {"Cd": -1.25, "Te": 0}  # Te-rich
        self._check_chempots_dict(self.CdTe_defect_thermo.chempots)
        assert self.CdTe_defect_thermo.chempots == semi_manual_chempots_dict
        defect_thermo = deepcopy(orig_cdte_defect_thermo)
        defect_thermo.chempots = {"Cd": -1.25, "Te": 0}  # Te-rich
        self._check_chempots_dict(defect_thermo.chempots)
        zero_el_refs_te_rich_chempots_dict = {
            "limits_wrt_el_refs": {"User Chemical Potentials": {"Cd": -1.25, "Te": 0}},
            "elemental_refs": {"Te": 0, "Cd": 0},
            "limits": {"User Chemical Potentials": {"Cd": -1.25, "Te": 0}},
        }
        assert defect_thermo.chempots == zero_el_refs_te_rich_chempots_dict
        assert defect_thermo.el_refs == {"Te": 0, "Cd": 0}
        defect_thermo.el_refs = self.CdTe_chempots["elemental_refs"]
        self._check_chempots_dict(defect_thermo.chempots)
        assert defect_thermo.chempots == semi_manual_chempots_dict
        assert defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]

        defect_thermo = deepcopy(orig_cdte_defect_thermo)
        defect_thermo.el_refs = self.CdTe_chempots["elemental_refs"]
        self._check_chempots_dict(defect_thermo.chempots)
        assert defect_thermo.chempots == manual_zeroed_rel_chempots_dict
        assert defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]

        defect_thermo.chempots = {"Cd": -1.25, "Te": 0}  # Te-rich
        self._check_chempots_dict(defect_thermo.chempots)
        assert defect_thermo.chempots == semi_manual_chempots_dict
        assert defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]

        # test including chempots/el_refs when initialised:
        defect_thermo = DefectThermodynamics(
            list(self.CdTe_defect_dict.values()),
            chempots={"Cd": -1.25, "Te": 0},
            el_refs=self.CdTe_chempots["elemental_refs"],
        )
        self._check_chempots_dict(defect_thermo.chempots)
        assert defect_thermo.chempots == semi_manual_chempots_dict
        assert defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]

        defect_thermo = DefectThermodynamics(
            list(self.CdTe_defect_dict.values()), chempots=self.CdTe_chempots
        )
        self._check_chempots_dict(defect_thermo.chempots)
        assert defect_thermo.chempots == self.CdTe_chempots
        assert defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]

        defect_thermo = DefectThermodynamics(
            list(self.CdTe_defect_dict.values()),
            chempots={"Cd": -1.25, "Te": 0},
        )
        self._check_chempots_dict(defect_thermo.chempots)
        assert defect_thermo.chempots == zero_el_refs_te_rich_chempots_dict
        assert defect_thermo.el_refs == {"Te": 0, "Cd": 0}
        defect_thermo.el_refs = self.CdTe_chempots["elemental_refs"]
        self._check_chempots_dict(defect_thermo.chempots)
        assert defect_thermo.chempots == semi_manual_chempots_dict

        defect_thermo = DefectThermodynamics(
            list(self.CdTe_defect_dict.values()),
            el_refs=self.CdTe_chempots["elemental_refs"],
        )
        self._check_chempots_dict(defect_thermo.chempots)
        assert defect_thermo.chempots == manual_zeroed_rel_chempots_dict
        assert defect_thermo.el_refs == self.CdTe_chempots["elemental_refs"]

        # test updating chempots with a set of elements greater than original:
        manual_chempots_dict = deepcopy(manual_zeroed_rel_chempots_dict)
        manual_chempots_dict["limits_wrt_el_refs"]["User Chemical Potentials"]["H"] = -2
        manual_chempots_dict["elemental_refs"]["H"] = -5.4
        defect_thermo.chempots = manual_chempots_dict
        self._check_chempots_dict(defect_thermo.chempots)
        assert defect_thermo.chempots["elemental_refs"].get("H") == -5.4
        assert defect_thermo.chempots["limits"]["User Chemical Potentials"].get("H") == -7.4

        # test error catch when someone tries to input a DataFrame for the chempots...
        import pandas as pd

        chempots_df = pd.DataFrame(self.CdTe_chempots["limits"]).T  # swap the columns and rows
        with pytest.raises(ValueError) as exc:
            self.CdTe_defect_thermo.chempots = chempots_df
        for i in [
            "Invalid chempots/el_refs format:",
            "chempots: <class",
            "DataFrame'>",  # pandas DataFrame type str changed with v3 (not supported for python 3.10)
            "Must be a dict (e.g. from `CompetingPhasesAnalyzer.chempots`) or `None`!",
        ]:
            print(i)
            assert i in str(exc.value)

    @pytest.mark.parametrize("using_dict", [False, True])
    def test_add_entries(self, using_dict=False):
        """
        If ``using_dict``, test this through the ``__setitem__`` method.
        """
        partial_defect_thermo = DefectThermodynamics(list(self.CdTe_defect_dict.values())[:4])
        assert not partial_defect_thermo.get_formation_energies().equals(
            self.CdTe_defect_thermo.get_formation_energies()
        )
        assert not partial_defect_thermo.get_symmetries_and_degeneracies().equals(
            self.CdTe_defect_thermo.get_symmetries_and_degeneracies()
        )

        if using_dict:
            for name, entry in list(self.CdTe_defect_dict.items())[4:]:
                partial_defect_thermo[name] = entry
        else:
            partial_defect_thermo.add_entries(list(self.CdTe_defect_dict.values())[4:])
        assert partial_defect_thermo.get_formation_energies().equals(
            self.CdTe_defect_thermo.get_formation_energies()
        )
        assert partial_defect_thermo.get_symmetries_and_degeneracies().equals(
            self.CdTe_defect_thermo.get_symmetries_and_degeneracies()
        )

    def test_CdTe_all_intrinsic_defects(self):
        for i, name in enumerate(
            [
                "CdTe_defect_dict_v2.3",
                "CdTe_LZ_defect_dict_v2.3_wout_meta",
                "CdTe_defect_dict_old_names",
            ]
        ):
            cdte_defect_dict = loadfn(os.path.join(module_path, f"data/{name}.json.gz"))
            cdte_defect_thermo = DefectThermodynamics(deepcopy(cdte_defect_dict))  # don't overwrite symm
            # only run min-dists check with first set of defects (can be expensive)
            self._check_defect_thermo(cdte_defect_thermo, cdte_defect_dict, check_dists=(i == 0))

        # test "CdTe_defect_dict_old_names", regenerate thermo as calling symmetry methods above with
        # different symprec changes the saved symmetries:
        cdte_defect_thermo = DefectThermodynamics(cdte_defect_dict)
        cdte_defect_dict_wout_parsed_site_info = deepcopy(cdte_defect_dict)
        for entry in cdte_defect_dict_wout_parsed_site_info.values():
            del entry.defect_supercell_site
            entry.calculation_metadata = {}
            entry.degeneracy_factors = {}

        cdte_thermo_wout_parsed_site_info = DefectThermodynamics(
            cdte_defect_dict_wout_parsed_site_info,
            vbm=cdte_defect_thermo.vbm,
            band_gap=cdte_defect_thermo.band_gap,
        )

        for cdte_thermo_for_symm_analysis in [cdte_defect_thermo, cdte_thermo_wout_parsed_site_info]:
            sym_degen_df = cdte_thermo_for_symm_analysis.get_symmetries_and_degeneracies()
            print(sym_degen_df)
            assert sym_degen_df.shape == (50, 6)
            assert list(sym_degen_df.columns) == [
                "Site_Symm",
                "Defect_Symm",
                "g_Orient",
                "g_Spin",
                "g_Total",
                "Mult",
            ]
            assert list(sym_degen_df.index.names) == ["Defect", "q"]

            # hardcoded tests to ensure ordering is consistent (by defect type according to
            # sort_defect_entries, then by charge state from left (most positive) to right (most negative),
            cdte_sym_degen_lists = [  # manually checked by SK (see thesis pg. 146/7)
                ["vac_1_Cd", "0", "Td", "C2v", 6.0, 1, 6.0, 1.0],
                ["vac_1_Cd", "-1", "Td", "C3v", 4.0, 2, 8.0, 1.0],
                ["vac_1_Cd", "-2", "Td", "Td", 1.0, 1, 1.0, 1.0],
                ["vac_1_Cd_1_not_in_gap", "+1", "Td", "Td", 1.0, 2, 2.0, 1.0],
                ["vac_1_Cd_C2v_Bipolaron_S0", "0", "Td", "C2v", 6.0, 1, 6.0, 1.0],
                ["vac_1_Cd_C2v_Bipolaron_S1", "0", "Td", "C2v", 6.0, 1, 6.0, 1.0],
                ["vac_1_Cd_Td", "0", "Td", "Td", 1.0, 1, 1.0, 1.0],
                ["vac_2_Te", "+2", "Td", "Td", 1.0, 1, 1.0, 1.0],
                ["vac_2_Te", "+1", "Td", "Td", 1.0, 2, 2.0, 1.0],
                ["vac_2_Te", "0", "Td", "C2v", 6.0, 1, 6.0, 1.0],
                ["vac_2_Te", "-1", "Td", "Cs", 12.0, 2, 24.0, 1.0],
                ["vac_2_Te", "-2", "Td", "Cs", 12.0, 1, 12.0, 1.0],
                ["vac_2_Te_C3v_low_energy_metastable", "0", "Td", "C3v", 4.0, 1, 4.0, 1.0],
                ["vac_2_Te_orig_metastable", "-1", "Td", "Cs", 12.0, 2, 24.0, 1.0],
                ["vac_2_Te_orig_non_JT_distorted", "0", "Td", "Td", 1.0, 1, 1.0, 1.0],
                ["vac_2_Te_shaken", "-2", "Td", "C2v", 6.0, 1, 6.0, 1.0],
                ["vac_2_Te_unperturbed", "-2", "Td", "C2", 12.0, 1, 12.0, 1.0],
                ["as_1_Cd_on_Te", "+2", "Td", "Td", 1.0, 1, 1.0, 1.0],
                ["as_1_Cd_on_Te", "+1", "Td", "C2v", 6.0, 2, 12.0, 1.0],
                ["as_1_Cd_on_Te", "0", "Td", "Cs", 12.0, 1, 12.0, 1.0],
                ["as_1_Cd_on_Te", "-1", "Td", "Td", 1.0, 2, 2.0, 1.0],
                ["as_1_Cd_on_Te", "-2", "Td", "C1", 24.0, 1, 24.0, 1.0],
                ["as_2_Cd_on_Te_metastable", "0", "Td", "C2v", 6.0, 1, 6.0, 1.0],
                ["as_2_Cd_on_Te_orig_C2v", "0", "Td", "D2d", 3.0, 1, 3.0, 1.0],
                ["as_1_Te_on_Cd", "+2", "Td", "Td", 1.0, 1, 1.0, 1.0],
                ["as_1_Te_on_Cd", "+1", "Td", "C3v", 4.0, 2, 8.0, 1.0],
                ["as_1_Te_on_Cd", "0", "Td", "C3v", 4.0, 1, 4.0, 1.0],
                ["as_1_Te_on_Cd", "-1", "Td", "Cs", 12.0, 2, 24.0, 1.0],
                ["as_1_Te_on_Cd", "-2", "Td", "Cs", 12.0, 1, 12.0, 1.0],
                ["as_2_Te_on_Cd_C1_meta", "-2", "Td", "C1", 24.0, 1, 24.0, 1.0],
                ["as_2_Te_on_Cd_C2v_meta", "+1", "Td", "C2v", 6.0, 2, 12.0, 1.0],
                ["as_2_Te_on_Cd_C3v_metastable", "+1", "Td", "C3v", 4.0, 2, 8.0, 1.0],
                ["as_2_Te_on_Cd_Cs_meta", "-2", "Td", "Cs", 12.0, 1, 12.0, 1.0],
                ["as_2_Te_on_Cd_metastable1", "-1", "Td", "C1", 24.0, 2, 48.0, 1.0],
                ["as_2_Te_on_Cd_metastable2", "-1", "Td", "C1", 24.0, 2, 48.0, 1.0],
                ["Int_Cd_1", "+2", "Td", "Td", 1.0, 1, 1.0, 1.0],
                ["Int_Cd_1", "+1", "Td", "Td", 1.0, 2, 2.0, 1.0],
                ["Int_Cd_1", "0", "Td", "Td", 1.0, 1, 1.0, 1.0],
                ["Int_Cd_3", "+2", "Td", "Td", 1.0, 1, 1.0, 1.0],
                ["Int_Cd_3", "+1", "Td", "Td", 1.0, 2, 2.0, 1.0],
                ["Int_Cd_3", "0", "Td", "Td", 1.0, 1, 1.0, 1.0],
                ["Int_Te_3", "+2", "C1", "Cs", 0.5, 1, 0.5, 24.0],
                ["Int_Te_3", "+1", "Cs", "C2v", 0.5, 2, 1.0, 12.0],
                ["Int_Te_3", "0", "C1", "C2", 0.5, 1, 0.5, 24.0],
                ["Int_Te_3", "-1", "C1", "C2", 0.5, 2, 1.0, 24.0],
                ["Int_Te_3", "-2", "C1", "C2", 0.5, 1, 0.5, 24.0],
                # with previous parsing (-> symprec = 0.2); gives C3v (also with symprec=0.15), but C3 with
                # symprec=0.1 (new default):
                ["Int_Te_3_C3v_meta", "+2", "C1", "C3", 0.3333333333333333, 1, 0.3333333333333333, 24.0],
                ["Int_Te_3_orig_dimer_meta", "+2", "C1", "C2", 0.5, 1, 0.5, 24.0],
                ["Int_Te_3_unperturbed", "+1", "C1", "Cs", 0.5, 2, 1.0, 24.0],
                ["Int_Te_3_unperturbed", "0", "Cs", "Cs", 1.0, 1, 1.0, 12.0],
            ]
            _compare_sym_degen_df_to_expected_lists(sym_degen_df, cdte_sym_degen_lists)

        # test with direct use of point_symmetry_from_structure function:
        sym_degen_dict = {
            f"{row[0]}_{int(row[1])}": {"bulk site symmetry": row[2], "relaxed point symmetry": row[3]}
            for row in cdte_sym_degen_lists
        }
        skipped = 0
        for name, defect_entry in cdte_defect_thermo.defect_entries.items():
            print(f"Testing point_symmetry for {defect_entry.name}")
            if name == "Int_Te_3_C3v_meta_2":  # C3v with symprec = 0.2, 0.15, C3 with 0.1
                assert point_symmetry_from_structure(defect_entry.defect_supercell) == "C3"
                assert point_symmetry_from_structure(defect_entry.defect_supercell, symprec=0.15) == "C3v"
                assert (
                    point_symmetry_from_site(
                        defect_entry.sc_defect_frac_coords, defect_entry.defect_supercell, symprec=0.1
                    )
                    == "C3"
                )
                continue

            if name == "Int_Te_3_unperturbed_0":  # C2v with symprec = 0.2, Cs with 0.1
                assert point_symmetry_from_structure(defect_entry.defect_supercell) == "Cs"
                assert point_symmetry_from_structure(defect_entry.defect_supercell, symprec=0.2) == "C2v"
                assert (
                    point_symmetry_from_site(
                        defect_entry.sc_defect_frac_coords, defect_entry.defect_supercell, symprec=0.2
                    )
                    == "C2v"
                )
                continue

            if name not in sym_degen_dict:  # only v_Cd_1_not_in_gap_+1
                skipped += 1
                continue

            # structures parsed as defect complexes (e.g. split interstitials, with ``site_tol = 0.4``)
            # have unrelaxed symmetries of the complex configuration (rather than the point defect bulk
            # site), from ``point_symmetry_from_structure(relaxed=False)`` -- tested in ``test_complexes``:
            parsed_as_complex = (
                len(
                    get_point_defect_types_and_site_indices(
                        defect_entry.defect_supercell, defect_entry.bulk_supercell
                    )
                )
                > 1
            )

            assert (
                point_symmetry_from_structure(defect_entry.defect_supercell)
                == sym_degen_dict[defect_entry.name]["relaxed point symmetry"]
            )  # no bulk reference: defect position guessed (SOAP analysis) and candidate symmetry
            # operations generated directly from the local atomic geometry
            # vac_2_Te_shaken_-2 is parsed as a v_Te + v_Cd + Cd_i complex with the default ``site_tol``
            # (0.4) here, as only one of the two dimerised Cd neighbours (displaced by 1.19 and 1.10 Å) is
            # beyond the 1.13 Å site-matching distance, giving Cs; C2v with ``symprec`` >= 0.12, if parsed
            # as a point defect (``site_tol=None``), or with both Cd off-site (``site_tol`` <= 0.38):
            assert point_symmetry_from_structure(
                defect_entry.defect_supercell, bulk_structure=defect_entry.bulk_supercell
            ) == (
                "Cs"
                if defect_entry.name == "vac_2_Te_shaken_-2"
                else sym_degen_dict[defect_entry.name]["relaxed point symmetry"]
            )

            if not parsed_as_complex:
                assert (
                    point_symmetry_from_structure(
                        defect_entry.defect_supercell,
                        bulk_structure=defect_entry.bulk_supercell,
                        relaxed=False,
                    )
                    == sym_degen_dict[defect_entry.name]["bulk site symmetry"]
                )
            assert (
                point_symmetry_from_site(
                    _get_defect_supercell_frac_coords(defect_entry, relaxed=False),
                    defect_entry.bulk_supercell,
                )
                == sym_degen_dict[defect_entry.name]["bulk site symmetry"]
            )

            if not parsed_as_complex:
                assert (
                    point_symmetry_from_structure(
                        defect_entry.defect_supercell,
                        bulk_structure=defect_entry.bulk_supercell,
                        relaxed=False,
                    )
                    == sym_degen_dict[defect_entry.name]["bulk site symmetry"]
                )
            assert (
                point_symmetry_from_site(
                    _get_defect_supercell_frac_coords(defect_entry, relaxed=False),
                    defect_entry.bulk_supercell,
                )
                == sym_degen_dict[defect_entry.name]["bulk site symmetry"]
            )
            assert (
                point_symmetry_from_site(
                    defect_entry.bulk_supercell.lattice.get_cartesian_coords(
                        _get_defect_supercell_frac_coords(defect_entry, relaxed=False)
                    ),
                    defect_entry.bulk_supercell,
                    coords_are_cartesian=True,
                )
                == sym_degen_dict[defect_entry.name]["bulk site symmetry"]
            )

            # test adjusting symprec:
            if name in [
                "vac_1_Cd_0",
                "Int_Te_3_unperturbed_0",
                "as_2_Te_on_Cd_C3v_metastable_1",
            ]:
                assert point_symmetry_from_structure(defect_entry.defect_supercell, symprec=0.01) == "Cs"
                if name == "as_2_Te_on_Cd_C3v_metastable_1":
                    assert (
                        point_symmetry_from_site(
                            defect_entry.sc_defect_frac_coords,
                            defect_entry.defect_supercell,
                            symprec=0.005,
                        )  # default symprec for point_symmetry_from_site is 0.01
                        == "C1"
                    )
            elif name == "vac_1_Cd_Td_0":
                assert point_symmetry_from_structure(defect_entry.defect_supercell, symprec=0.01) == "D2d"
            elif name in [
                "as_1_Te_on_Cd_0",
                "as_1_Cd_on_Te_2",
                "vac_2_Te_orig_non_JT_distorted_0",
            ]:
                # here the local isometry analysis (with refined operations) gives higher symmetries
                # (matching the default symprec=0.1 results) even at symprec=0.01, where global ``spglib``
                # analysis previously gave reduced symmetries (Cs/D2d/C3v), being more sensitive to
                # far-field / coherent structural noise:
                assert (
                    point_symmetry_from_structure(defect_entry.defect_supercell, symprec=0.01)
                    == sym_degen_dict[name]["relaxed point symmetry"]
                )
            elif name in [
                "as_1_Te_on_Cd_-1",
                "as_1_Cd_on_Te_1",
                "as_2_Cd_on_Te_metastable_0",
                "vac_2_Te_orig_metastable_-1",
                "vac_2_Te_shaken_-2",
                "Int_Te_3_C3v_meta_2",
                "Int_Te_3_unperturbed_1",
            ]:
                assert point_symmetry_from_structure(defect_entry.defect_supercell, symprec=0.01) == "C1"
            else:
                assert (
                    point_symmetry_from_structure(defect_entry.defect_supercell, symprec=0.01)
                    == sym_degen_dict[name]["relaxed point symmetry"]
                )
                if not any(i in name for i in ["vac", "Int_Te_3"]):
                    # for vacancies, the centre of mass may be different to the V site, and Int_Te_3 are
                    # split-interstitials which again has CoM away from interstitial site
                    assert (
                        point_symmetry_from_site(
                            defect_entry.sc_defect_frac_coords,
                            defect_entry.defect_supercell,
                            # default symprec for point_symmetry_from_site is 0.01
                        )
                        == sym_degen_dict[name]["relaxed point symmetry"]
                    )

        assert skipped == 1  # only v_Cd_1_not_in_gap_+1, because different format ("_+1" vs "_1")

        cdte_defect_dict = loadfn(os.path.join(module_path, "data/CdTe_defect_dict_old_names.json.gz"))
        cdte_defect_thermo = DefectThermodynamics(cdte_defect_dict)
        cdte_defect_thermo.chempots = self.CdTe_chempots
        self._check_defect_thermo(
            deepcopy(cdte_defect_thermo),
            cdte_defect_dict,
            chempots=self.CdTe_chempots,
            el_refs=self.CdTe_chempots["elemental_refs"],
            check_dists=False,
        )

        sym_degen_df = cdte_defect_thermo.get_symmetries_and_degeneracies()
        _compare_sym_degen_df_to_expected_lists(sym_degen_df, cdte_sym_degen_lists)

        # delete symmetry info to force re-parsing, to test symmetry/degeneracy functions
        self._clear_symmetry_degeneracy_info(cdte_defect_thermo)
        sym_degen_df = cdte_defect_thermo.get_symmetries_and_degeneracies()
        for i, row in enumerate(cdte_sym_degen_lists):
            print(i, row)
            assert list(sym_degen_df.index.to_numpy()[i]) == row[:2]
            if sym_degen_df.index.to_numpy()[i][0] == "Int_Te_3_C3v_meta":
                assert list(sym_degen_df.iloc[i])[1] == "C3"
            elif sym_degen_df.index.to_numpy()[i][0] == "Int_Te_3_unperturbed" and row[1] == "0":
                assert list(sym_degen_df.iloc[i])[1] == "Cs"
            else:
                assert list(sym_degen_df.iloc[i]) == row[2:]

    def test_defect_thermo_direct_from_parsing(self):
        """
        Test |DefectThermodynamics| directly from |DefectsParser| parsing (i.e.
        before any saving/loading to/from ``json``).
        """
        dp = DefectsParser(f"{self.CdTe_EXAMPLE_DIR}/v_Cd_example_data", dielectric=9.13)
        thermo_from_dp = dp.get_defect_thermodynamics()
        self._check_defect_thermo(thermo_from_dp, dp.defect_dict)  # checks and compares attributes

    def test_efnv_json_saving(self):
        """
        Test that the `pydefect_ExtendedFnvCorrection` objects are correctly
        serialized/deserialized when saving/loading to/from json.
        """
        # previously this ``dataclass`` subclass object was not being serialized correctly (being
        # reloaded just as a dict) due to ``asdict()`` usage:
        entry = next(
            i
            for i in self.CdTe_defect_thermo.defect_entries.values()
            if "kumagai_charge_correction" in i.corrections_metadata
        )
        assert (
            str(
                type(
                    entry.corrections_metadata["kumagai_charge_correction"][
                        "pydefect_ExtendedFnvCorrection"
                    ]
                )
            )
            == "<class 'pydefect.corrections.efnv_correction.ExtendedFnvCorrection'>"
        )

    def test_formation_energy_mult_degen(self):
        cdte_defect_thermo = DefectThermodynamics.from_json(
            os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_thermo_wout_meta.json.gz")
        )
        # random defect_entry:
        for _ in range(10):
            random_defect_entry = random.choice(list(cdte_defect_thermo.defect_entries.values()))
            print(f"Randomly testing concentration method for {random_defect_entry.name}")

            for temperature in [300, 1000]:
                for fermi_level in [0.25, 0.9, 3]:
                    atol = 1e-4
                    rtol = 1e-6
                    orig_conc = random_defect_entry.equilibrium_concentration(
                        chempots=self.CdTe_chempots,
                        limit="Cd-rich",
                        fermi_level=fermi_level,
                        temperature=temperature,
                        site_competition=False,  # this linear dependence can change w/site competition
                    )
                    new_entry = deepcopy(random_defect_entry)
                    new_entry.defect.multiplicity *= 2
                    assert np.isclose(
                        new_entry.bulk_site_concentration, random_defect_entry.bulk_site_concentration * 2
                    )

                    new_conc = new_entry.equilibrium_concentration(
                        chempots=self.CdTe_chempots,
                        limit="Cd-rich",
                        fermi_level=fermi_level,
                        temperature=temperature,
                        site_competition=False,  # this linear dependence can change w/site competition
                    )
                    assert np.isclose(new_conc, orig_conc * 2)

                    new_entry.degeneracy_factors["spin degeneracy"] *= 0.5
                    new_conc = new_entry.equilibrium_concentration(
                        chempots=self.CdTe_chempots,
                        limit="Cd-rich",
                        fermi_level=fermi_level,
                        temperature=temperature,
                        site_competition=False,  # this linear dependence can change w/site competition
                    )
                    # new concentration is either equal to orig_conc times changes in multiplicity and
                    # degeneracy factors, or at the concentration upper limit (100%), or in between (if
                    # orig_conc was at the concentration upper limit (100%), which has since changed)
                    assert new_conc >= (orig_conc * 2 * 0.5) * (1 - rtol) - atol
                    assert new_conc <= new_entry.bulk_site_concentration * (1 + rtol) + atol

                    new_entry.degeneracy_factors["orientational degeneracy"] *= 3
                    new_conc = new_entry.equilibrium_concentration(
                        chempots=self.CdTe_chempots,
                        limit="Cd-rich",
                        fermi_level=fermi_level,
                        temperature=temperature,
                        site_competition=False,  # this linear dependence can change w/site competition
                    )
                    assert new_conc <= new_entry.bulk_site_concentration * (1 + rtol) + atol
                    expected_conc = (orig_conc * 2 * 0.5 * 3) * (1 - rtol) - atol
                    if expected_conc < new_entry.bulk_site_concentration * (1 - rtol) - atol:
                        assert new_conc >= expected_conc

                    new_entry.degeneracy_factors["fake degeneracy"] = 7
                    new_conc = new_entry.equilibrium_concentration(
                        chempots=self.CdTe_chempots,
                        limit="Cd-rich",
                        fermi_level=fermi_level,
                        temperature=temperature,
                        site_competition=False,  # this linear dependence can change w/site competition
                    )
                    assert new_conc <= new_entry.bulk_site_concentration * (1 + rtol) + atol
                    expected_conc = (orig_conc * 2 * 0.5 * 3 * 7) * (1 - rtol) - atol
                    if expected_conc < new_entry.bulk_site_concentration * (1 - rtol) - atol:
                        assert new_conc >= expected_conc

                    # test per_site and bulk_site_concentration attributes:
                    new_conc = random_defect_entry.equilibrium_concentration(
                        chempots=self.CdTe_chempots,
                        limit="Cd-rich",
                        fermi_level=fermi_level,
                        temperature=temperature,
                        per_site=True,
                        site_competition=False,  # this linear dependence can change w/site competition
                    )
                    assert np.isclose(orig_conc, new_conc * random_defect_entry.bulk_site_concentration)

    def test_Sb2O5_formation_energies(self):
        formation_energy_table_df = self.Sb2O5_defect_thermo.get_formation_energies(
            self.Sb2O5_chempots, limit="Sb2O5-SbO2", fermi_level=3
        )
        self._check_form_en_df(
            formation_energy_table_df, fermi_level=3, defect_thermo=self.Sb2O5_defect_thermo
        )

        formation_energy_table_df = self.Sb2O5_defect_thermo.get_formation_energies(
            # test default w/ E_F = mid-gap (1.563 eV for Sb2O5)
            self.Sb2O5_chempots,
            limit="Sb2O5-O2",
        )
        self._check_form_en_df(
            formation_energy_table_df, fermi_level=1.563, defect_thermo=self.Sb2O5_defect_thermo
        )

        formation_energy_table_df_manual_chempots = (
            self.Sb2O5_defect_thermo.get_formation_energies(  # test default with E_F = E_g/2
                chempots=self.Sb2O5_chempots["limits_wrt_el_refs"]["Sb2O5-O2"],
                el_refs=self.Sb2O5_chempots["elemental_refs"],
            )
        )
        self._check_form_en_df(
            formation_energy_table_df_manual_chempots,
            fermi_level=1.563,
            defect_thermo=self.Sb2O5_defect_thermo,
        )

        # check manual and auto chempots the same:
        assert formation_energy_table_df_manual_chempots.equals(formation_energy_table_df)

        # assert runs fine without chempots:
        self.Sb2O5_defect_thermo.chempots = None
        formation_energy_table_df = self.Sb2O5_defect_thermo.get_formation_energies(fermi_level=0)
        self._check_form_en_df(
            formation_energy_table_df, fermi_level=0, defect_thermo=self.Sb2O5_defect_thermo
        )

        # assert runs fine with only raw chempots:
        formation_energy_table_df = self.Sb2O5_defect_thermo.get_formation_energies(
            chempots=self.Sb2O5_chempots["limits_wrt_el_refs"]["Sb2O5-O2"],
        )
        self._check_form_en_df(
            formation_energy_table_df, fermi_level=1.563, defect_thermo=self.Sb2O5_defect_thermo
        )
        # check same formation energies as with manual chempots plus el_refs:
        assert formation_energy_table_df.iloc[:, 8].equals(
            formation_energy_table_df_manual_chempots.iloc[:, 8]
        )

        # check saving to csv and reloading all works fine:
        formation_energy_table_df.to_csv("test.csv", index=False)
        formation_energy_table_df_reloaded = pd.read_csv("test.csv")
        formation_energy_table_df_wout_charge_formatting = formation_energy_table_df_reloaded.copy()
        formation_energy_table_df_wout_charge_formatting.iloc[:, 1] = (
            formation_energy_table_df_wout_charge_formatting.iloc[:, 1].apply(int)
        )
        for i in range(len(formation_energy_table_df)):  # more robust comparison method than df.equals()
            df_row = formation_energy_table_df.iloc[i]
            reloaded_df_row = formation_energy_table_df_wout_charge_formatting.iloc[i]
            for j, val in enumerate(df_row):
                print(val, reloaded_df_row.iloc[j])
            assert val == reloaded_df_row.iloc[j]

        os.remove("test.csv")

    def test_incompatible_chempots_warning(self):
        """
        Test that we get the expected warnings when we provide incompatible
        chemical potentials for our |DefectThermodynamics| object.
        """
        slightly_off_chempots = {"Cd": -1.0, "Te": -6}
        new_thermo = deepcopy(self.CdTe_defect_thermo)
        new_thermo.check_compatibility = False
        for func_name in [
            "get_equilibrium_concentrations",
            "get_dopability_limits",
            "get_doping_windows",
            "get_formation_energies",
            "plot",
        ]:
            _result, _tl_output, w = _run_func_and_capture_stdout_warnings(
                getattr(self.CdTe_defect_thermo, func_name), chempots=slightly_off_chempots
            )
            assert any(str(warning.message) == self.cdte_chempot_warning_message for warning in w)
            _result, _tl_output, w = _run_func_and_capture_stdout_warnings(
                getattr(new_thermo, func_name), chempots=slightly_off_chempots
            )
            assert all(str(warning.message) != self.cdte_chempot_warning_message for warning in w)

        with warnings.catch_warnings(record=True) as w:
            self.CdTe_defect_thermo.chempots = slightly_off_chempots
        _print_warning_info(w)
        assert len(w) == 1  # only chempot incompatibility warning
        assert str(w[0].message) == self.cdte_chempot_warning_message

        for func in [
            self.CdTe_defect_thermo.get_equilibrium_concentrations,
            self.CdTe_defect_thermo.get_dopability_limits,
            self.CdTe_defect_thermo.get_doping_windows,
            self.CdTe_defect_thermo.get_formation_energies,
            self.CdTe_defect_thermo.plot,
        ]:
            _result, _tl_output, w = _run_func_and_capture_stdout_warnings(
                func, chempots=slightly_off_chempots
            )
            assert any(str(warning.message) == self.cdte_chempot_warning_message for warning in w)

    def test_check_compatibility(self):
        """
        Test the behaviour of ``check_compatibility`` on/off (i.e.
        ``DefectThermodynamics_check_bulk_compatibility``).
        """
        entry_to_alter = next(iter(self.CdTe_defect_thermo.defect_entries.values()))
        entry_to_alter.bulk_entry._energy = 0.1

        _defect_thermo, _output, w = _run_func_and_capture_stdout_warnings(
            DefectThermodynamics,
            defect_entries=[entry_to_alter, *list(self.CdTe_defect_thermo.defect_entries.values())[1:]],
            check_compatibility=False,
        )
        assert not w

        _defect_thermo, _output, w = _run_func_and_capture_stdout_warnings(
            DefectThermodynamics,
            defect_entries=[entry_to_alter, *list(self.CdTe_defect_thermo.defect_entries.values())[1:]],
        )

        def _check_compatibility_warnings(w):
            assert any(
                "Note that not all defects in `defect_entries` have the same reference bulk energy"
                in str(warning.message)
                for warning in w
            )
            assert any(
                "You can suppress this warning by setting ``DefectThermodynamics.check_compatibility = "
                "False``." in str(warning.message)
                for warning in w
            )
            assert any(
                "[('v_Cd_0', 0.0015625), ('v_Cd_-1', -3.36893728140625)," in str(warning.message)
                for warning in w
            )

        _check_compatibility_warnings(w)

        # remove the altered entry (for consistent warning message in _check_compatibility_warnings):
        self.CdTe_defect_thermo.defect_entries.pop("v_Cd_0")
        _defect_thermo, _output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.add_entries,
            [
                entry_to_alter,
            ],
            check_compatibility=False,
        )
        assert not w

        # remove the altered entry (for consistent warning message in _check_compatibility_warnings):
        self.CdTe_defect_thermo.defect_entries.pop("v_Cd_0")
        _defect_thermo, _output, w = _run_func_and_capture_stdout_warnings(
            self.CdTe_defect_thermo.add_entries,
            [
                entry_to_alter,
            ],
        )
        _check_compatibility_warnings(w)

    def test_get_in_gap_fermi_level_stability_window(self):
        for defect_entry, stability_window in [
            ("v_Cd_0", 0.47),
            (self.CdTe_defect_thermo.defect_entries["v_Cd_0"], 0.47),
            ("v_Cd_-1", -np.inf),
            ("v_Cd_-2", 1.028),
            ("Te_Cd_+1", np.inf),
            ("Int_Te_3_Unperturbed_1", -np.inf),
            ("Int_Te_3_1", 1.4608),
            ("Int_Te_3_2", 0.03784),
        ]:
            print(f"Testing {defect_entry}...")
            assert np.isclose(
                self.CdTe_defect_thermo._get_in_gap_fermi_level_stability_window(defect_entry),
                stability_window,
                atol=1e-2,
            )

        assert np.isclose(
            self.Se_ext_no_pnict_thermo._get_in_gap_fermi_level_stability_window("inter_3_Te_1"),
            -0.0989,
            atol=1e-3,
        )

    def test_is_shallow(self):
        from doped.core import is_shallow

        assert not self.Se_ext_no_pnict_thermo.defect_entries["sub_1_F_on_Se_-2"].is_shallow
        assert not is_shallow(self.Se_ext_no_pnict_thermo.defect_entries["sub_1_F_on_Se_-2"])  # not cut
        # by default in plots (see Se ``unstable_entries`` test plots from ``test_plotting.py``)
        assert is_shallow(self.Se_ext_no_pnict_thermo.defect_entries["sub_1_Te_on_Se_1"])  # cut
        assert self.Se_ext_no_pnict_thermo.defect_entries["sub_1_Te_on_Se_1"].is_shallow

    def test_prune_to_stable_entries(self):
        # test default; "not shallow":
        assert len(self.Se_ext_no_pnict_thermo) == 86
        assert len(self.Se_ext_no_pnict_thermo.transition_level_map) == 17
        print(self.Se_ext_no_pnict_thermo.transition_level_map)
        assert (
            len(
                [
                    k
                    for k in self.Se_ext_no_pnict_thermo.transition_level_map
                    if k.startswith("inter_") and "_H" in k
                ]
            )
            == 2
        )
        for i in ["sub_1_Te_on_Se_1", "sub_1_S_on_Se_1", "sub_1_O_on_Se_1", "inter_5_S_1"]:
            assert i in self.Se_ext_no_pnict_thermo.defect_entries, f"Checking {i}"

        pruned_Se_ext_no_pnict_thermo = self.Se_ext_no_pnict_thermo.prune_to_stable_entries()
        assert len(pruned_Se_ext_no_pnict_thermo) == 76
        assert len(pruned_Se_ext_no_pnict_thermo.transition_level_map) == 17
        for i in ["sub_1_Te_on_Se_1", "sub_1_S_on_Se_1", "sub_1_O_on_Se_1", "inter_5_S_1"]:
            assert i not in pruned_Se_ext_no_pnict_thermo.defect_entries, f"Checking {i}"
        assert (
            len(
                [
                    k
                    for k in pruned_Se_ext_no_pnict_thermo.transition_level_map
                    if k.startswith("inter_") and "_H" in k
                ]
            )
            == 2
        )

        # test kwargs:
        pruned_Se_ext_no_pnict_thermo_dt10 = self.Se_ext_no_pnict_thermo.prune_to_stable_entries(
            dist_tol=10
        )
        assert len(pruned_Se_ext_no_pnict_thermo_dt10.transition_level_map) == 16
        assert (
            len(
                [
                    k
                    for k in pruned_Se_ext_no_pnict_thermo_dt10.transition_level_map
                    if k.startswith("inter_") and "_H" in k
                ]
            )
            == 1
        )  # now merged
        # other options covered by ``unstable_entries`` plotting tests where this function is used

    @custom_mpl_image_compare(filename="STO_V_O_Site_Competition.png")
    def test_site_competition_via_DefectEntry(self):
        """
        Test ``site_competition`` flag, which implements the defect
        concentration formula which accounts for defect site occupancies in the
        configurational entropy, as described in ``10.1016/j.ssi.2010.11.022``.

        Concentration plot shows expected asymptotic behaviour under different
        approximations.
        """
        STO_wo_Al_thermo = loadfn(os.path.join(data_dir, "SrTiO3", "STO_wo_Al_thermo.json.gz"))
        v_O = STO_wo_Al_thermo.defect_entries["vac_O_2"]  # very low energy defect here
        assert np.isclose(
            v_O.formation_energy(
                limit="O-poor",
                chempots=STO_wo_Al_thermo.chempots,
                fermi_level=v_O.calculation_metadata["gap"] - 0.4,
            ),
            0.0338,
            atol=1e-4,
        )
        site_comp_conc_2000K = v_O.equilibrium_concentration(
            temperature=2000,
            limit="O-poor",
            chempots=STO_wo_Al_thermo.chempots,
            fermi_level=v_O.calculation_metadata["gap"] - 0.4,
        )
        site_comp_conc_2000K_exp = v_O.equilibrium_concentration(
            temperature=2000,
            limit="O-poor",
            chempots=STO_wo_Al_thermo.chempots,
            fermi_level=v_O.calculation_metadata["gap"] - 0.4,
            site_competition=True,
        )
        assert site_comp_conc_2000K == site_comp_conc_2000K_exp
        # asymptotic limit when including site competition is N_sites * g/(1+g):
        degeneracy_factor = np.prod(list(v_O.degeneracy_factors.values()))
        assert site_comp_conc_2000K < v_O.bulk_site_concentration * (
            degeneracy_factor / (1 + degeneracy_factor)
        )
        assert np.isclose(site_comp_conc_2000K, 4.3987e22, rtol=1e-3)

        dilute_lim_conc_2000K = v_O.equilibrium_concentration(
            temperature=2000,
            limit="O-poor",
            chempots=STO_wo_Al_thermo.chempots,
            site_competition=False,
            fermi_level=v_O.calculation_metadata["gap"] - 0.4,
        )
        assert dilute_lim_conc_2000K > site_comp_conc_2000K
        # asymptotic limit when including site competition is N_sites * g/(1+g), for dilute limit here
        # we exceed this:
        assert dilute_lim_conc_2000K > v_O.bulk_site_concentration * (
            degeneracy_factor / (1 + degeneracy_factor)
        )
        # asymptotic limit for per-site defect concentration with a positive formation energy,
        # with respect to temperature, is the degeneracy factor g (when excluding site competition):
        assert (
            v_O.formation_energy(
                limit="O-poor",
                chempots=STO_wo_Al_thermo.chempots,
                fermi_level=v_O.calculation_metadata["gap"] - 0.4,
            )
            > 0
        )
        assert dilute_lim_conc_2000K < v_O.bulk_site_concentration * degeneracy_factor
        assert np.isclose(dilute_lim_conc_2000K, 5.06752e22, rtol=1e-3)

        x = np.linspace(100, 4000, 100)
        fig, ax = plt.subplots()
        ax.plot(
            x,
            v_O.equilibrium_concentration(
                temperature=x,
                limit="O-poor",
                chempots=STO_wo_Al_thermo.chempots,
                site_competition=False,
                fermi_level=v_O.calculation_metadata["gap"] - 0.4,
            ),
            label="Dilute Approx",
        )
        ax.plot(
            x,
            v_O.equilibrium_concentration(
                temperature=x,
                limit="O-poor",
                chempots=STO_wo_Al_thermo.chempots,
                site_competition=True,
                fermi_level=v_O.calculation_metadata["gap"] - 0.4,
            ),
            label="w/Site Competition",
        )
        ax.axhline(v_O.bulk_site_concentration, color="black", linestyle="--", label="Oxygen Sites")
        plt.axhline(
            v_O.bulk_site_concentration * degeneracy_factor,
            color="C0",
            linestyle="--",
            alpha=0.5,
            label="Oxygen Sites * g",
        )
        ax.axhline(
            v_O.bulk_site_concentration * (degeneracy_factor / (1 + degeneracy_factor)),
            color="C1",
            alpha=0.5,
            linestyle="--",
            label="Oxygen Sites * (g/1+g)",
        )
        ax.set_xlabel("T (K)")
        ax.set_ylabel("Concentration (cm$^{-3}$)")
        ax.semilogy()
        ax.set_ylim(1e21, 1e23)
        ax.legend()

        return fig

    @custom_mpl_image_compare(filename="STO_V_O_+1_+2_Site_Competition.png")
    def test_site_competition_via_DefectThermodynamics(self):
        """
        Test ``site_competition`` flag, which implements the defect
        concentration formula which accounts for defect site occupancies in the
        configurational entropy, as described in ``10.1016/j.ssi.2010.11.022``,
        via its use in |DefectThermodynamics| methods.

        Concentration plot shows expected asymptotic behaviour under different
        approximations.
        """
        STO_wo_Al_thermo = loadfn(os.path.join(data_dir, "SrTiO3", "STO_wo_Al_thermo.json.gz"))
        v_O_1 = STO_wo_Al_thermo.defect_entries["vac_O_1"]  # very low energy defect here
        v_O_2 = STO_wo_Al_thermo.defect_entries["vac_O_2"]  # very low energy defect here

        dilute_conc_df = STO_wo_Al_thermo.get_equilibrium_concentrations(
            temperature=2000,
            limit="O-poor",
            fermi_level=v_O_1.calculation_metadata["gap"] - 0.4,
            skip_formatting=True,
            site_competition=False,
        )
        site_comp_conc_df = STO_wo_Al_thermo.get_equilibrium_concentrations(
            temperature=2000,
            limit="O-poor",
            fermi_level=v_O_1.calculation_metadata["gap"] - 0.4,
            skip_formatting=True,
            site_competition=True,
        )

        # asymptotic limit when including site competition and multiple defects is N_sites * g/(1+∑g),
        # but this can be exceeded at lower temps (up to g/(1+g)) when the exp factor for other defects is
        # lower (which is actually the case for V_O^+2 here)
        v_O_1_degeneracy_factor = np.prod(list(v_O_1.degeneracy_factors.values()))
        v_O_2_degeneracy_factor = np.prod(list(v_O_2.degeneracy_factors.values()))
        summed_degeneracy_factors = v_O_1_degeneracy_factor + v_O_2_degeneracy_factor
        with warnings.catch_warnings():  # ignore pandas lexsort performance warnings (these are small dfs,
            # so it is best not to sort indices (as suggested by the warning, to allow fast multi-indexing)
            warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
            assert (
                site_comp_conc_df.loc[("vac_O", 1)]["Concentration (cm^-3)"]
                < v_O_1.bulk_site_concentration
                * (v_O_1_degeneracy_factor / (1 + summed_degeneracy_factors))
            ).all()
            assert (  # actually exceeds the final asymptotic limit here, due to higher v_O_1 E_F
                site_comp_conc_df.loc[("vac_O", 2)]["Concentration (cm^-3)"]
                > v_O_2.bulk_site_concentration
                * (v_O_2_degeneracy_factor / (1 + summed_degeneracy_factors))
            ).all()  # though v_O_1 has larger degeneracy factor (16 vs 8), so it dominates at higher temps
            assert (  # but still less than absolute max limit of g/(1+g)
                site_comp_conc_df.loc[("vac_O", 2)]["Concentration (cm^-3)"]
                < v_O_2.bulk_site_concentration * (v_O_2_degeneracy_factor / (1 + v_O_2_degeneracy_factor))
            ).all()
            assert np.allclose(
                site_comp_conc_df.loc[("vac_O", 1)]["Concentration (cm^-3)"], 2.9881e22, rtol=1e-3
            )
            assert np.allclose(
                site_comp_conc_df.loc[("vac_O", 2)]["Concentration (cm^-3)"], 1.7799e22, rtol=1e-3
            )

            assert (
                dilute_conc_df.loc[("vac_O", 1)]["Concentration (cm^-3)"]
                > site_comp_conc_df.loc[("vac_O", 1)]["Concentration (cm^-3)"]
            ).all()
            assert (
                dilute_conc_df.loc[("vac_O", 2)]["Concentration (cm^-3)"]
                > site_comp_conc_df.loc[("vac_O", 2)]["Concentration (cm^-3)"]
            ).all()

            # asymptotic limit when including site competition is N_sites * g/(1+g), for dilute limit here
            # we exceed this:
            assert (
                dilute_conc_df.loc[("vac_O", 1)]["Concentration (cm^-3)"]
                > v_O_1.bulk_site_concentration
                * (v_O_1_degeneracy_factor / (1 + summed_degeneracy_factors))
            ).all()
            assert (
                dilute_conc_df.loc[("vac_O", 2)]["Concentration (cm^-3)"]
                > v_O_2.bulk_site_concentration
                * (v_O_2_degeneracy_factor / (1 + summed_degeneracy_factors))
            ).all()

            # asymptotic limit for per-site defect concentration with a positive formation energy,
            # with respect to temperature, is the degeneracy factor g (when excluding site competition):
            assert (
                dilute_conc_df.loc[("vac_O", 1)]["Concentration (cm^-3)"]
                < v_O_1.bulk_site_concentration * v_O_1_degeneracy_factor
            ).all()
            assert (
                dilute_conc_df.loc[("vac_O", 2)]["Concentration (cm^-3)"]
                < v_O_2.bulk_site_concentration * v_O_2_degeneracy_factor
            ).all()

            fig, ax = plt.subplots()
            x = np.concatenate((np.linspace(10, 400, 100), np.linspace(400, 4000, 500)))

            for i, T in enumerate(x):
                conc_df = STO_wo_Al_thermo.get_equilibrium_concentrations(
                    temperature=T,
                    limit="O-poor",
                    fermi_level=v_O_2.calculation_metadata["gap"] - 0.4,
                    skip_formatting=True,
                    site_competition=False,
                )
                ax.plot(
                    T,
                    conc_df.loc[("vac_O", 1)]["Concentration (cm^-3)"],
                    marker="o",
                    c="C0",
                    alpha=0.4,
                    label="q=+1, Dilute Approx" if i == len(x) - 1 else None,
                )
                ax.plot(
                    T,
                    conc_df.loc[("vac_O", 2)]["Concentration (cm^-3)"],
                    marker="o",
                    c="C1",
                    alpha=0.4,
                    label="q=+2, Dilute Approx" if i == len(x) - 1 else None,
                )

                conc_df = STO_wo_Al_thermo.get_equilibrium_concentrations(
                    temperature=T,
                    limit="O-poor",
                    fermi_level=v_O_2.calculation_metadata["gap"] - 0.4,
                    skip_formatting=True,
                    site_competition=True,
                )
                ax.plot(
                    T,
                    conc_df.loc[("vac_O", 1)]["Concentration (cm^-3)"],
                    marker="o",
                    c="C2",
                    alpha=0.4,
                    label="q=+1, w/Site Comp" if i == len(x) - 1 else None,
                )
                ax.plot(
                    T,
                    conc_df.loc[("vac_O", 2)]["Concentration (cm^-3)"],
                    marker="o",
                    c="C3",
                    alpha=0.4,
                    label="q=+2, w/Site Comp" if i == len(x) - 1 else None,
                )

        ax.axhline(v_O_2.bulk_site_concentration, color="black", linestyle="--", label="Oxygen Sites")
        ax.axhline(
            v_O_2.bulk_site_concentration * v_O_1_degeneracy_factor,
            color="C0",
            linestyle="--",
            label="O$_{Sites}$ * g$_1$",
        )
        ax.axhline(
            v_O_2.bulk_site_concentration * v_O_2_degeneracy_factor,
            color="C1",
            linestyle="--",
            label="O$_{Sites}$ * g$_2$",
        )
        ax.axhline(
            v_O_1.bulk_site_concentration * (v_O_1_degeneracy_factor / (1 + summed_degeneracy_factors)),
            color="C2",
            linestyle="--",
            label="O$_{Sites}$ * (g$_1$/1+∑g)",
        )
        ax.axhline(  # plot max limit
            v_O_2.bulk_site_concentration * (v_O_2_degeneracy_factor / (1 + v_O_2_degeneracy_factor)),
            color="C3",
            linestyle="--",
            label="O$_{Sites}$ * (g$_2$/1+g$_2$)",
        )
        ax.axhline(  # plot asymptotic limit
            v_O_2.bulk_site_concentration * (v_O_2_degeneracy_factor / (1 + summed_degeneracy_factors)),
            color="C3",
            alpha=0.5,
            linestyle="--",
            label="O$_{Sites}$ * (g$_2$/1+∑g)",
        )
        ax.set_xlabel("T (K)")
        ax.set_ylabel("Concentration (cm$^{-3}$)")
        ax.semilogy()
        ax.set_ylim(1e21, 1e24)
        fig.legend(ncol=2, fontsize=5, framealpha=0.5)

        return fig

    @custom_mpl_image_compare(filename="STO_V_Sr_Ti_Sr_Site_Competition.png")
    def test_site_competition_via_DefectThermodynamics_diff_defect_types(self):
        """
        Test ``site_competition`` with |DefectThermodynamics| methods, with
        different defect types (``V_Sr`` and ``Ti_Sr`` here) competing for the
        same site.
        """
        STO_wo_Al_thermo = loadfn(os.path.join(data_dir, "SrTiO3", "STO_wo_Al_thermo.json.gz"))
        fig, ax = plt.subplots()
        x = np.linspace(1000, 10000, 100)
        for i, T in enumerate(x):
            conc_df = STO_wo_Al_thermo.get_equilibrium_concentrations(
                temperature=T, limit="O-rich", fermi_level=0.6, per_charge=False, skip_formatting=True
            )  # fermi level = 0.6 -> roughly where Ti_Sr and V_Sr have similar formation energies
            ax.plot(
                T,
                conc_df.loc["vac_Sr"]["Concentration (cm^-3)"],
                marker="o",
                c="C0",
                alpha=0.4,
                label="V$_{Sr}$" if i == len(x) - 1 else None,
            )
            ax.plot(
                T,
                conc_df.loc["as_1_Ti_on_Sr"]["Concentration (cm^-3)"],
                marker="o",
                c="C1",
                alpha=0.4,
                label="Ti$_{Sr}$" if i == len(x) - 1 else None,
            )

        v_Sr = STO_wo_Al_thermo["vac_Sr_-1"]
        v_Sr_degeneracy_factor = np.prod(list(v_Sr.degeneracy_factors.values()))

        Ti_Sr = STO_wo_Al_thermo["as_1_Ti_on_Sr_1"]
        Ti_Sr_degeneracy_factor = np.prod(list(Ti_Sr.degeneracy_factors.values()))
        summed_degeneracy_factor = v_Sr_degeneracy_factor + Ti_Sr_degeneracy_factor

        ax.axhline(v_Sr.bulk_site_concentration, color="black", linestyle="--", label="Strontium Sites")
        ax.axhline(
            v_Sr.bulk_site_concentration * (v_Sr_degeneracy_factor / (1 + summed_degeneracy_factor)),
            color="C0",
            alpha=0.5,
            linestyle="--",
            label="Sr$_{Sites}$ * (g$_{V_{Sr}}$/1+∑g)",
        )
        ax.axhline(
            v_Sr.bulk_site_concentration * (v_Sr_degeneracy_factor / (1 + v_Sr_degeneracy_factor)),
            color="C2",
            alpha=0.5,
            linestyle="--",
            label="Sr$_{Sites}$ * (g$_{V_{Sr}}$/1+g$_{V_{Sr}}$)",
        )  # should exceed this line
        ax.axhline(
            Ti_Sr.bulk_site_concentration * (Ti_Sr_degeneracy_factor / (1 + summed_degeneracy_factor)),
            color="C1",
            alpha=0.5,
            linestyle="--",
            label="Sr$_{Sites}$ * (g$_{Ti_{Sr}}$/1+∑g)",
        )

        ax.set_xlabel("T (K)")
        ax.set_ylabel("Concentration (cm$^{-3}$)")
        ax.semilogy()
        ax.set_ylim(1e21, 2e22)
        ax.legend(fontsize=6, framealpha=0.5)

        return fig

    @custom_mpl_image_compare(filename="YTOS_chempot_heatmap_default.png", tolerance=4)
    @requires_api_key
    def test_YTOS_chempot_heatmap_default(self):
        """
        Test chemical potential heatmap plotting via |DefectThermodynamics|.
        """
        with warnings.catch_warnings(record=True) as w:
            self.YTOS_defect_thermo.chempots = self.MP_YTOS_doped_chempots
        _print_warning_info(w)
        assert any(
            "Note that the raw (DFT) energy of the bulk supercell calculation (-8.49 eV/atom) differs "
            "from that expected from the supplied chemical potentials (-8.91 eV/atom) by >0.025 eV."
            in str(warn.message)
            for warn in w
        )
        assert len(w) == 1
        plot, output, w = _run_func_and_capture_stdout_warnings(
            self.YTOS_defect_thermo.plot_chempot_heatmap
        )
        for info_substring in [
            "Chemical potential heatmap plotting requires 3-D data",
            (
                "number of elements in the chemical system (4) minus the number of fixed chemical "
                "potentials (0) must be equal to 3. The following chemical potentials will additionally "
                "be constrained to their mean (centroid) values in the chemical stability region: {'Y': "
                "np.float64(-4.7229"
            ),
        ]:
            assert info_substring in output
        assert not w
        return plot

    @custom_mpl_image_compare(filename="YTOS_chempot_heatmap_default.png")
    @requires_api_key
    def test_YTOS_chempot_heatmap_default_from_cpa(self):
        """
        Test chemical potential heatmap plotting via |CompetingPhasesAnalyzer|
        object returns same result as with |DefectThermodynamics| object.
        """
        ytos_cpa = CompetingPhasesAnalyzer("Y2Ti2S2O5", entries=self.YTOS_cp.entries)
        plot, output, w = _run_func_and_capture_stdout_warnings(ytos_cpa.plot_chempot_heatmap)
        for info_substring in [
            "Chemical potential heatmap plotting requires 3-D data",
            (
                "number of elements in the chemical system (4) minus the number of fixed chemical "
                "potentials (0) must be equal to 3. The following chemical potentials will additionally "
                "be constrained to their mean (centroid) values in the chemical stability region: {'Y': "
                "np.float64(-4.7229"
            ),
        ]:
            assert info_substring in output
        assert not w
        return plot

    @custom_mpl_image_compare(
        filename="YTOS_chempot_heatmap_custom.png",
        style=f"{module_path}/../doped/utils/displacement.mplstyle",
    )
    @requires_api_key
    def test_YTOS_chempot_heatmap_custom(self):
        self.YTOS_defect_thermo.chempots = self.MP_YTOS_doped_chempots
        plot = plot_chempot_heatmap_and_test_no_warnings(
            self.YTOS_defect_thermo,
            dependent_element="Ti",
            xlim=(-4, 0.0),
            ylim=(-4, 0.0),
            colormap="viridis",
            padding=0.05,
            title=True,
            label_positions=False,
            filename="test.png",
            style_file=f"{module_path}/../doped/utils/displacement.mplstyle",
        )
        assert os.path.exists("test.png")
        return plot

    def test_error_with_no_chempots(self):
        with pytest.raises(ValueError) as exc:
            self.YTOS_defect_thermo.plot_chempot_heatmap()
        assert "No chemical potentials in DefectThermodynamics.chempots to plot!" in str(exc.value)


def belas_linear_fit(T):  #
    """
    Linear fit of CdTe gap dependence with temperature.
    """
    return 1.6395 - 0.000438 * T


def _check_doping_windows_dopability_limits_df(doping_df):
    assert isinstance(doping_df, pd.DataFrame)
    assert set(doping_df.columns).issubset(
        {
            "Compensating Defect",
            "Dopability Limit (eV from VBM/CBM)",
            "Limit",
            "Doping Window (eV at VBM/CBM)",
        }
    )
    assert set(doping_df.index) == {"n-type", "p-type"}
    assert doping_df.shape == (2, 3)


def test_group_defects_by_distance_mismatching_bulk_structures():
    """
    Test ``group_defects_by_distance`` with defect entries which have
    equivalent but differently-defined (rotated and shifted) bulk structures,
    which should be clustered as for matching definitions.
    """
    defect_entries = [
        entry
        for name, entry in loadfn(os.path.join(EXAMPLE_DIR, "CdTe/CdTe_example_defect_dict.json")).items()
        if name.startswith(("v_Cd", "Te_Cd", "Int_Te"))
    ]

    def get_clustered_names(entries):
        clusters = group_defects_by_distance(entries, dist_tol=1.5).values()
        return sorted(sorted(entry.name for entry in cluster) for cluster in clusters)

    expected_clustered_names = get_clustered_names(defect_entries)
    assert len(expected_clustered_names) == 3  # (v_Cd, Te_Cd), and two sets of Te_i

    matrix, shift = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]), np.array([0.1, 0.05, 0.2])

    def transform(site):
        new_frac_coords = site.frac_coords @ matrix + shift
        return PeriodicSite(site.species, new_frac_coords, site.lattice, to_unit_cell=True)

    defect_entries = deepcopy(defect_entries)
    for entry in defect_entries[::2]:  # (and constituent point defects, for complexes):
        for defect in [entry.defect, *getattr(entry.defect, "defects", [])]:
            defect.structure = Structure.from_sites([transform(site) for site in defect.structure])
            defect.site = transform(defect.site)
            defect.equivalent_sites = [transform(site) for site in defect.equivalent_sites or []]

    _group_defects_by_distance.cache_clear()  # cached, with (equivalent) entries comparing as equal
    with warnings.catch_warnings(record=True) as w:
        assert get_clustered_names(defect_entries) == expected_clustered_names
    assert not w


def test_Sb2S3_doping_interior_grid_scan():
    """
    Verify that ``get_doping_windows`` / ``get_dopability_limits`` scan over
    interior chemical potential grid points (in addition to the vertex limits)
    and return an interior optimum when it beats every vertex.

    Sb2S3 has an interior-point (non-vertex/limit chemical potential) optimum
    for the p-type doping window and dopability limit; at ~(μ_Sb=-0.35,
    μ_S=-0.18) the p-type doping window is ~0.18 eV larger (i.e. more p-type
    dopable) than at any vertex of the Sb-S chemical potential stability
    region, and at ~(μ_Sb=-0.55, μ_S=-0.05) the p-type dopability limit is
    slightly (0.012 eV) lower (more p-type dopable) than at any vertex, which
    is a good check that we correctly sample and return interior points.

    Here the doping windows are negative anyway (no doping window persay), but
    still less negative at the interior chemical potential point.
    """
    sb2s3_thermo = loadfn(os.path.join(EXAMPLE_DIR, "Sb2S3/Sb2S3_thermo.json.gz"))

    # with ``n_points=0`` (vertex-only), p-type is at the ``S-rich`` vertex:
    dw_vertex = sb2s3_thermo.get_doping_windows(n_points=0)
    dl_vertex = sb2s3_thermo.get_dopability_limits(n_points=0)
    _check_doping_windows_dopability_limits_df(dw_vertex)
    _check_doping_windows_dopability_limits_df(dl_vertex)
    assert set(dw_vertex.loc["p-type"]).issubset({"S-rich (Sb2S3-S)", "Int_S_1_4", -1.097})
    assert set(dl_vertex.loc["p-type"]).issubset({"S-rich (Sb2S3-S)", "Int_S_1_4", 0.274})

    # with default interior grid scan, p-type switches to an interior point:
    dw_grid = sb2s3_thermo.get_doping_windows()
    dl_grid = sb2s3_thermo.get_dopability_limits()
    _check_doping_windows_dopability_limits_df(dw_grid)
    _check_doping_windows_dopability_limits_df(dl_grid)
    assert dw_grid.loc["p-type", "Limit"].startswith("Interior (")
    assert dl_grid.loc["p-type", "Limit"].startswith("Interior (")
    # interior optima are strictly better than every vertex; for the p-type doping window this means a
    # larger (less negative) value (more room before donor compensation at the VBM), and for the p-type
    # dopability limit this means a smaller (more VBM-ward) Fermi-level position (further p-type doping
    # is possible before compensating donors form):
    assert (
        dw_grid.loc["p-type", "Doping Window (eV at VBM/CBM)"]
        > dw_vertex.loc["p-type", "Doping Window (eV at VBM/CBM)"]
    )
    assert (
        dl_grid.loc["p-type", "Dopability Limit (eV from VBM/CBM)"]
        < dl_vertex.loc["p-type", "Dopability Limit (eV from VBM/CBM)"]
    )
    # the n-type limit is at a vertex for both, and should be identical (no ties -> vertex retained):
    assert dw_grid.loc["n-type", "Limit"] == dw_vertex.loc["n-type", "Limit"]
    assert dl_grid.loc["n-type", "Limit"] == dl_vertex.loc["n-type", "Limit"]


def test_Cu2SiSe3_dopability_interior_grid_scan():
    """
    As for ``test_Sb2S3_doping_interior_grid_scan``, but for the ternary system
    Cu2SiSe3, which covers the multi-dimensional barycentric
    |ChemicalPotentialGrid| path in ``_get_doping_scan_points`` (whereas Sb2S3
    is binary and hits the 1D line-segment branch of ``get_grid``).

    The p-type dopability limit is ~0.04 eV lower (more VBM-ward) at an
    interior chemical potential point than at any vertex of the Cu-Si-Se
    stability region.
    """
    cu2sise3_thermo = loadfn(os.path.join(EXAMPLE_DIR, "Cu2SiSe3/Cu2SiSe3_thermo.json"))

    dl_vertex = cu2sise3_thermo.get_dopability_limits(n_points=0)
    _check_doping_windows_dopability_limits_df(dl_vertex)
    assert set(dl_vertex.loc["p-type"]).issubset({"Se-rich (Cu2SiSe3-Se-CuSe)", "Int_Se_2", -0.729})

    dl_grid = cu2sise3_thermo.get_dopability_limits()
    _check_doping_windows_dopability_limits_df(dl_grid)
    assert dl_grid.loc["p-type", "Limit"].startswith("Interior (")
    # same compensating defect, but a more VBM-ward intercept than the best vertex:
    assert dl_grid.loc["p-type", "Compensating Defect"] == "Int_Se_2"
    assert dl_grid.loc["p-type", "Dopability Limit (eV from VBM/CBM)"] == pytest.approx(-0.770, abs=5e-3)
    assert (
        dl_grid.loc["p-type", "Dopability Limit (eV from VBM/CBM)"]
        < dl_vertex.loc["p-type", "Dopability Limit (eV from VBM/CBM)"]
    )
    # n-type optimum is at a vertex, unchanged by the grid scan:
    assert dl_grid.loc["n-type", "Limit"] == dl_vertex.loc["n-type", "Limit"]


def _check_CdTe_mismatch_fermi_dos_warning(output, w):
    print([str(warn.message) for warn in w])  # for debugging
    assert not output
    assert any(
        "The VBM eigenvalue of the bulk DOS calculation (VBM = 1.55 eV, band gap = 1.53 eV) differs by "
        ">0.05 eV from `DefectThermodynamics.vbm/gap` (VBM = 1.65 eV, band gap = 1.50 eV;"
        in str(warn.message)
        for warn in w
    )


anneal_temperatures = np.arange(200, 1401, 50)
reduced_anneal_temperatures = np.arange(200, 1401, 100)  # for quicker testing


def _plot_ZGO_3panel(results, n_exp_low, n_exp_high):
    """
    Build the 3-panel defect / carrier concentration figure for the ZnGa2O4
    (ZGO) asymmetric band-edge renormalisation example (Claes et al. Fig. S6;
    https://pubs.acs.org/doi/10.1021/acsami.5c19146).

    ``results`` input should be a dict with keys ``"none"``, ``"asymmetric"``,
    ``"symmetric"``, each mapping annealing temperature -> tuple returned by
    ``get_fermi_level_and_concentrations`` (with ``per_charge=True``,
    ``return_annealing_values=True``, ``skip_formatting=True``), while
    ``n_exp_low`` and ``n_exp_high`` are used to plot the lower and upper
    bounds of the experimental carrier concentration range as shaded bands.
    """
    plt.style.use(STYLE)
    anneal_temperatures = np.array(sorted(results["none"].keys()))

    def total_conc(res_dict, defect_name):
        out = []
        for T in anneal_temperatures:
            anneal_df = res_dict[T][7]
            if defect_name in anneal_df.index.get_level_values("Defect"):
                # per_charge=True -> Series (use iloc[0]); per_charge=False -> scalar
                val = anneal_df.loc[defect_name]["Total Concentration (cm^-3)"]
                out.append(val.iloc[0] if hasattr(val, "iloc") else val)
            else:
                out.append(np.nan)
        return np.array(out)

    defect_styles = {
        "Ga_Zn": ("tab:purple", r"Ga$_{\mathrm{Zn}}$"),
        "Zn_Ga": ("tab:red", r"Zn$_{\mathrm{Ga}}$"),
        "v_Zn": ("tab:blue", r"v$_{\mathrm{Zn}}$"),
        "v_O": ("tab:green", r"v$_{\mathrm{O}}$"),
        "v_Ga": ("tab:orange", r"v$_{\mathrm{Ga}}$"),
    }
    panels = [
        ("none", "No renormalization"),
        ("asymmetric", "Asymmetric renormalization"),
        ("symmetric", "Symmetric renormalization"),
    ]

    f, axes = plt.subplots(1, 3, figsize=(7, 2.25), sharey=True, constrained_layout=True)
    for ax, (key, title) in zip(axes, panels, strict=True):
        ax.axhspan(n_exp_low, n_exp_high, color="teal", alpha=0.25, label="Expt. $[n]$")
        n_quench = np.array([results[key][T][1] for T in anneal_temperatures])
        n_anneal = np.array([results[key][T][5] for T in anneal_temperatures])
        ax.semilogy(anneal_temperatures, n_quench, ls="--", lw=2, color="teal", label="n")
        ax.semilogy(
            anneal_temperatures,
            n_anneal,
            ls="--",
            lw=1.2,
            color="teal",
            alpha=0.5,
            label=r"n (T$_{\mathrm{anneal}}$)",
        )
        for d_name, (color, label) in defect_styles.items():
            ax.semilogy(
                anneal_temperatures,
                total_conc(results[key], d_name),
                marker="o",
                markersize=4,
                ls="--",
                lw=0.8,
                color=color,
                label=label,
            )
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Processing Temperature (K)", fontsize=8)
        ax.set_xlim(300, 2100)
    axes[0].set_ylabel("Concentration (cm$^{-3}$)", fontsize=8)
    axes[0].set_ylim(1e12, 1e22)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[-1].legend(handles, labels, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, frameon=False)
    return f


class DefectThermodynamicsCdTePlotsTestCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.CdTe_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "CdTe")
        cls.CdTe_chempots = loadfn(os.path.join(cls.CdTe_EXAMPLE_DIR, "CdTe_chempots.json"))
        cls.defect_dict = loadfn(
            os.path.join(module_path, "data/CdTe_LZ_defect_dict_v2.3_wout_meta.json.gz")
        )
        cls.orig_defect_thermo = DefectThermodynamics(cls.defect_dict)
        cls.orig_defect_thermo.chempots = cls.CdTe_chempots

        cls.fermi_dos = get_fermi_dos(
            os.path.join(cls.CdTe_EXAMPLE_DIR, "CdTe_prim_k181818_NKRED_2_vasprun.xml.gz")
        )

        cls.annealing_dict = {}

        for anneal_temp in anneal_temperatures:
            gap_shift = belas_linear_fit(anneal_temp) - 1.5
            scissored_dos = scissor_dos(
                cls.fermi_dos,
                delta_VBM=-gap_shift / 2,
                delta_CBM=gap_shift / 2,
                verbose=True,
            )

            (
                fermi_level,
                e_conc,
                h_conc,
                conc_df,
            ) = cls.orig_defect_thermo.get_fermi_level_and_concentrations(
                # quenching to 300K (default)
                cls.fermi_dos,
                limit="Te-rich",
                annealing_temperature=anneal_temp,
                delta_VBM=-gap_shift / 2,
                delta_CBM=gap_shift / 2,
                skip_formatting=True,
            )
            (
                annealing_fermi_level,
                annealing_e_conc,
                annealing_h_conc,
            ) = cls.orig_defect_thermo.get_equilibrium_fermi_level(
                scissored_dos,
                limit="Te-rich",
                temperature=anneal_temp,
                return_concs=True,
            )
            cls.annealing_dict[anneal_temp] = {
                "annealing_fermi_level": annealing_fermi_level,
                "annealing_e_conc": annealing_e_conc,
                "annealing_h_conc": annealing_h_conc,
                "fermi_level": fermi_level,
                "e_conc": e_conc,
                "h_conc": h_conc,
                "conc_df": conc_df,
            }

        cls.orig_defect_thermo.bulk_dos = cls.fermi_dos  # reset FermiDos

    def setUp(self):
        # avoid any overwriting (e.g. when using k10 DOS):
        self.defect_thermo = deepcopy(self.orig_defect_thermo)

    def belas_linear_fit(self, T):  # linear fit of CdTe gap dependence with temperature
        return 1.6395 - 0.000438 * T

    def test_vectorised_conc_fn_matches_dataframe_path(self):
        """
        Test that the vectorised concentration function used inside the charge-
        neutrality ``brentq`` objectives (``_vectorised_conc_fn``) matches the
        ``get_equilibrium_concentrations`` ``DataFrame`` path to floating point
        precision, across Fermi levels, temperatures and site competition
        settings (with matching row order and charges).
        """
        defect_thermo = self.defect_thermo
        chempots, el_refs = defect_thermo._get_chempots(None, None)
        chempots, limit = defect_thermo._sanitise_chempots_for_concentrations(chempots, el_refs, "Te-rich")
        for site_competition in (True, False):
            v = defect_thermo._vectorised_conc_fn(chempots, limit, el_refs, site_competition)
            for temperature in (300, 875):
                for fermi_level in (-0.4, 0.0, 0.35, 0.8, 1.25, 1.9):
                    lean_df = defect_thermo.get_equilibrium_concentrations(
                        chempots=chempots,
                        limit=limit,
                        el_refs=el_refs,
                        temperature=temperature,
                        fermi_level=fermi_level,
                        site_competition=site_competition,
                        lean=True,
                    )
                    assert list(lean_df["Defect"]) == list(v.names)
                    assert np.allclose(lean_df["Charge"], v.charges)
                    assert np.allclose(
                        v.conc_fn(fermi_level, temperature),
                        lean_df["Concentration (cm^-3)"],
                        rtol=1e-12,
                    )

    def test_get_equilibrium_fermi_level(self):
        """
        Test the ``get_equilibrium_fermi_level`` method and its various
        options.
        """
        defect_thermo = self.defect_thermo

        for kwargs in [
            {},  # straight up defaults
            {"bulk_dos": self.fermi_dos},
            {"bulk_dos": os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_prim_k181818_NKRED_2_vasprun.xml.gz")},
            {
                "bulk_dos": get_vasprun(
                    os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_prim_k181818_NKRED_2_vasprun.xml.gz"),
                    parse_dos=True,
                )
            },
            {"temperature": 550},
            {"skip_dos_check": True},
            {"return_concs": True},
            {"return_concs": True, "skip_dos_check": True, "temperature": 550},
            {"effective_dopant_concentration": -1e18},
            {"effective_dopant_concentration": -1e18, "return_concs": True},
        ]:
            fl_or_fl_e_h, output, w = _run_func_and_capture_stdout_warnings(
                defect_thermo.get_equilibrium_fermi_level, limit="Te-rich", **kwargs
            )
            assert not output
            assert not w

            assert isinstance(fl_or_fl_e_h, float | tuple)
            if isinstance(fl_or_fl_e_h, tuple):
                assert kwargs.get("return_concs", False)
                fl = fl_or_fl_e_h[0]
                assert tuple(fl_or_fl_e_h[1:]) == defect_thermo.bulk_dos.get_e_h_concs(
                    fl + defect_thermo.vbm, kwargs.get("temperature", 300)
                )  # hard-code tested below
            else:
                assert not kwargs.get("return_concs", False)
                fl = fl_or_fl_e_h

            if not any(kwargs.get(i) for i in ["temperature", "effective_dopant_concentration"]):
                assert np.isclose(fl, 0.7951, atol=1e-3)
            elif kwargs.get("temperature") == 550:
                assert np.isclose(fl, 0.7594, atol=1e-3)
            elif kwargs.get("effective_dopant_concentration") == -1e18:
                assert np.isclose(fl, 0.0592, atol=1e-3)

        # test carrier concentrations:
        fl_e_h, output, w = _run_func_and_capture_stdout_warnings(
            defect_thermo.get_equilibrium_fermi_level,
            limit="Te-rich",
            temperature=875,
            return_concs=True,
        )
        assert not output
        assert not w
        assert np.isclose(fl_e_h[0], 0.7187, atol=1e-3)
        assert np.isclose(fl_e_h[1], 5.8e13, rtol=0.05)
        assert np.isclose(fl_e_h[2], 5.9e15, rtol=0.05)
        # Note these values are close to those in CdTe_LZ_Te_rich_concentrations.png, but slightly
        # smaller due to the use of scissored DOS in that example (and not here)

        e_h, output, w = _run_func_and_capture_stdout_warnings(
            defect_thermo.bulk_dos.get_e_h_concs, 0.318674 + defect_thermo.vbm, 300
        )
        assert not output
        assert not w
        assert np.isclose(e_h[0], 1.2e-3, rtol=0.05)
        assert np.isclose(e_h[1], 4.5e13, rtol=0.05)  # CdTe_LZ_Te_rich_concentrations.png

        # test chempots behaviour:
        fl, output, w = _run_func_and_capture_stdout_warnings(
            defect_thermo.get_equilibrium_fermi_level,
        )
        assert not output
        limit = next(iter(defect_thermo.chempots["limits"].keys()))
        assert any(
            f"No chemical potential limit specified! Using {limit}" in str(warn.message) for warn in w
        )
        assert limit == "Cd-CdTe"
        assert np.isclose(fl, 0.8639, atol=1e-3)
        kwargs_list = [
            {"limit": "Cd-rich"},
            {"limit": "Cd-CdTe"},
            {"chempots": defect_thermo.chempots, "limit": "Cd-CdTe"},
            {"chempots": defect_thermo.chempots["limits_wrt_el_refs"]["Cd-CdTe"]},
            {
                "chempots": defect_thermo.chempots["limits_wrt_el_refs"]["Cd-CdTe"],
                "el_refs": defect_thermo.chempots["elemental_refs"],
            },
            {
                "chempots": defect_thermo.chempots["limits"]["Cd-CdTe"],
                "el_refs": dict.fromkeys(defect_thermo.chempots["elemental_refs"], 0),
            },
        ]

        for kwargs in kwargs_list:
            print(f"Computing eq Fermi level with: {kwargs}")
            assert np.isclose(fl, defect_thermo.get_equilibrium_fermi_level(**kwargs))

        kwargs_list = [
            {"chempots": {k: (v - 0.25) for k, v in defect_thermo.chempots["limits"]["Cd-CdTe"].items()}},
            {
                "chempots": defect_thermo.chempots["limits"]["Cd-CdTe"],
                "el_refs": {k: (v - 0.25) for k, v in defect_thermo.chempots["elemental_refs"].items()},
            },
        ]

        for kwargs in kwargs_list:  # note that these are somewhat extreme, sensitive conditions (non-eq
            # chempots with low eq temperature (room temp))
            print(f"Computing eq Fermi level with: {kwargs}")
            assert np.isclose(defect_thermo.get_equilibrium_fermi_level(**kwargs), 1.2298, atol=1e-3)

        defect_thermo._chempots = None
        defect_thermo._el_refs = None
        _fl, output, w = _run_func_and_capture_stdout_warnings(
            defect_thermo.get_equilibrium_fermi_level,
        )
        assert not output
        assert any(
            "No chemical potentials supplied, so using 0 for all chemical potentials" in str(warn.message)
            for warn in w
        )

        defect_thermo = self.defect_thermo
        defect_thermo.chempots = None
        _fl, output, w = _run_func_and_capture_stdout_warnings(
            defect_thermo.get_equilibrium_fermi_level,
        )
        assert not output
        assert any(
            "Note that the raw (DFT) energy of the bulk supercell calculation" in str(warn.message)
            for warn in w
        )

    def test_skip_dos_check(self):
        """
        Test the ``FermiDos`` vs |DefectThermodynamics| VBM check, and how it
        is skipped with ``skip_dos_check``.
        """
        fd_up_fdos = deepcopy(self.fermi_dos)
        fd_up_fdos.energies -= 0.1
        defect_thermo = self.defect_thermo

        for func, kwargs in [
            (DefectThermodynamics, {"defect_entries": defect_thermo.defect_entries}),
            (defect_thermo.get_equilibrium_fermi_level, {"limit": "Te-rich"}),
            (defect_thermo.get_fermi_level_and_concentrations, {"limit": "Te-rich"}),
        ]:
            _fl, output, w = _run_func_and_capture_stdout_warnings(func, bulk_dos=fd_up_fdos, **kwargs)
            _check_CdTe_mismatch_fermi_dos_warning(output, w)
            _fl, output, w = _run_func_and_capture_stdout_warnings(
                func, bulk_dos=fd_up_fdos, skip_dos_check=True, **kwargs
            )
            assert not output
            assert not w

        with warnings.catch_warnings(record=True) as w:
            defect_thermo.bulk_dos = fd_up_fdos
        _check_CdTe_mismatch_fermi_dos_warning(None, w)

        # no warning when already set:
        _fl, output, w = _run_func_and_capture_stdout_warnings(
            defect_thermo.get_equilibrium_fermi_level, limit="Te-rich"
        )
        assert not w

        # test with a fd-up band gap (but VBM fine):
        fd_up_fdos = deepcopy(self.fermi_dos)
        fd_up_fdos = scissor_dos(fd_up_fdos, delta_VBM=-0.1, delta_CBM=0.1)
        fd_up_fdos.energies -= 0.1  # so VBM in same place

        defect_thermo = self.defect_thermo
        for func, kwargs in [
            (DefectThermodynamics, {"defect_entries": defect_thermo.defect_entries}),
            (defect_thermo.get_equilibrium_fermi_level, {"limit": "Te-rich"}),
            (defect_thermo.get_fermi_level_and_concentrations, {"limit": "Te-rich"}),
        ]:
            _fl, output, w = _run_func_and_capture_stdout_warnings(func, bulk_dos=fd_up_fdos, **kwargs)
            assert any(
                "The band gap of the bulk DOS calculation (VBM = 1.45 eV, band gap = 1.73 eV) differs by "
                ">0.05 eV from `DefectThermodynamics.vbm/gap` (VBM = 1.65 eV, band gap = 1.50 eV; "
                in str(warn.message)
                for warn in w
            )

    @pytest.mark.filterwarnings("always::DeprecationWarning")  # deliberate (deprecated) delta_gap tests
    def test_get_fermi_level_and_concentrations(self):
        """
        Test the ``get_fermi_level_and_concentrations`` method and its various
        options.
        """
        defect_thermo = self.defect_thermo

        prev_df = None
        for kwargs in [
            {},  # straight up defaults
            {"bulk_dos": self.fermi_dos},
            {"bulk_dos": os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_prim_k181818_NKRED_2_vasprun.xml.gz")},
            {
                "bulk_dos": get_vasprun(
                    os.path.join(self.CdTe_EXAMPLE_DIR, "CdTe_prim_k181818_NKRED_2_vasprun.xml.gz"),
                    parse_dos=True,
                )
            },
            {"delta_gap": -0.3},
            {"delta_gap": 0.3},
            {"annealing_temperature": 550},
            {"annealing_temperature": 550, "quenched_temperature": 200},
            {"skip_dos_check": True},
            {"skip_dos_check": True, "annealing_temperature": 550},
            {"effective_dopant_concentration": -1e18},
            {"skip_formatting": True},
            {"per_charge": False},
            {"per_charge": False, "per_site": True},
            {"skip_formatting": True, "per_charge": False, "per_site": True},
            {"return_annealing_values": True},
            {
                "return_annealing_values": True,
                "effective_dopant_concentration": -1e18,
                "per_charge": False,
                "per_site": True,
                "skip_formatting": True,
            },
            {
                "return_annealing_values": True,
                "effective_dopant_concentration": -1e18,
                "per_site": True,
                "skip_formatting": True,
            },
            {
                "return_annealing_values": True,
                "effective_dopant_concentration": -1e18,
                "skip_formatting": True,
            },
            {"delta_gap": 0.3, "verbose": True},  # scissor_dos kwargs
            {"delta_gap": 0.3, "tol": 1e-1, "verbose": True},  # scissor_dos kwargs
        ]:
            results, output, w = _run_func_and_capture_stdout_warnings(
                defect_thermo.get_fermi_level_and_concentrations, limit="Te-rich", **kwargs
            )
            if not kwargs.get("return_annealing_values", False):
                fermi_level, e_conc, h_conc, conc_df = results
                expected_floats = [fermi_level, e_conc, h_conc]
                expected_conc_dfs = [conc_df]
            else:  # tests return_annealing_values
                (
                    fermi_level,
                    e_conc,
                    h_conc,
                    conc_df,
                    annealing_fermi_level,
                    annealing_e_conc,
                    annealing_h_conc,
                    annealing_conc_df,
                ) = results
                expected_floats = [
                    fermi_level,
                    e_conc,
                    h_conc,
                    annealing_fermi_level,
                    annealing_e_conc,
                    annealing_h_conc,
                ]
                expected_conc_dfs = [conc_df, annealing_conc_df]

            assert bool(output) == kwargs.get("verbose", False)
            assert ("Orig gap:" in output) == kwargs.get("verbose", False)
            if kwargs.get("delta_gap") == 0.3 and kwargs.get("verbose", False):
                if kwargs.get("tol") == 1e-1:
                    assert "Orig gap: 2.7555, new gap: 3.0555" in output
                else:
                    assert "Orig gap: 1.5126, new gap: 1.8126" in output
                    assert np.isclose(fermi_level, 0.35124, atol=1e-3)  # different

            assert not [
                warning
                for warning in w
                if not (  # only the deliberate (deprecated) ``delta_gap`` DeprecationWarning expected:
                    kwargs.get("delta_gap") and issubclass(warning.category, DeprecationWarning)
                )
            ]

            for expected_float in expected_floats:
                assert isinstance(expected_float, float)
            for expected_conc_df in expected_conc_dfs:
                assert isinstance(expected_conc_df, pd.DataFrame)
                assert "Raw Concentrations" not in expected_conc_df.columns

            assert (e_conc, h_conc) == defect_thermo.bulk_dos.get_e_h_concs(
                fermi_level + defect_thermo.vbm,
                kwargs.get("quenched_temperature", 300),
            )

            anneal_at_1000K_quench_at_RT_no_dopants_scissoring = not any(
                kwargs.get(i)
                for i in [
                    "annealing_temperature",
                    "quenched_temperature",
                    "effective_dopant_concentration",
                    "delta_gap",
                ]
            )
            # Similar values to CdTe_LZ_Te_rich_concentrations.png, slightly different due to no scissoring
            assert (
                np.isclose(fermi_level, 0.3374, atol=1e-3)
                == anneal_at_1000K_quench_at_RT_no_dopants_scissoring
            )
            assert (
                np.isclose(e_conc, 2.5e-3, rtol=0.05) == anneal_at_1000K_quench_at_RT_no_dopants_scissoring
            )
            assert (
                np.isclose(h_conc, 2.2e13, rtol=0.05) == anneal_at_1000K_quench_at_RT_no_dopants_scissoring
            )

            for conc_df, annealing in zip(expected_conc_dfs, [False, True], strict=False):
                if kwargs.get("skip_formatting", False):
                    print("Checking `Charge` and `Concentration...` formats")
                    if kwargs.get("per_charge", True):
                        assert all(
                            isinstance(i, int) for i in conc_df.index.get_level_values("Charge").unique()
                        )
                    assert all(
                        isinstance(i, float)
                        for col in conc_df.columns
                        if "Concentration" in col
                        for i in conc_df[col]
                    )

                print("Checking column and index names for different kwargs")
                if kwargs.get("per_charge", True):
                    assert set(conc_df.index.names) == {"Defect", "Charge"}
                    assert "Charge State Population" in conc_df.columns
                else:
                    assert set(conc_df.index.names) == {"Defect"}
                    assert "Charge State Population" not in conc_df.columns

                if kwargs.get("per_site", False):
                    assert "Concentration (per site)" in conc_df.columns
                    assert "Concentration (cm^-3)" in conc_df.columns  # both now given

                if kwargs.get("effective_dopant_concentration"):
                    assert "Dopant" in conc_df.index.get_level_values("Defect")
                    if not kwargs.get("per_site") and kwargs.get("per_charge", True):
                        assert (
                            conc_df.loc["Dopant"]["Concentration (cm^-3)"].sum() == 1e18
                            if kwargs.get("skip_formatting")
                            else "1.000e+18"
                        )
                    elif (
                        kwargs.get("per_site")
                        and not kwargs.get("per_charge", True)
                        and kwargs.get("skip_formatting")
                    ):
                        assert np.isnan(conc_df.loc["Dopant"]["Concentration (per site)"])
                    elif (
                        kwargs.get("per_site")
                        and kwargs.get("per_charge", True)
                        and kwargs.get("skip_formatting")
                    ):
                        assert np.isnan(conc_df.loc["Dopant"]["Concentration (per site)"].to_numpy()[0])

                    if kwargs.get("per_charge", True):
                        assert (
                            conc_df.loc["Dopant"].index.to_numpy()[0] == -1
                            if kwargs.get("skip_formatting")
                            else "-1"
                        )

                    assert np.isclose(fermi_level, 0.0592, atol=1e-3)
                    if kwargs.get("return_annealing_values", False):
                        assert np.isclose(annealing_fermi_level, 0.4018, atol=1e-3)

                if annealing:  # compare against total equilibrium methods, and then skip the
                    # comparisons to previous conc_df (only for quenched case)
                    assert np.isclose(
                        annealing_fermi_level,
                        defect_thermo.get_equilibrium_fermi_level(
                            limit="Te-rich",
                            temperature=kwargs.get("annealing_temperature", 1000),
                            **{
                                k: v
                                for k, v in kwargs.items()
                                if k
                                not in [
                                    "return_annealing_values",
                                    "per_charge",
                                    "per_site",
                                    "skip_formatting",
                                ]
                            },
                        ),
                        atol=1e-3,
                    )
                    # Note that this check requires ``skip_formatting`` to be True as we don't format the
                    # dopant values here:
                    expected_df = defect_thermo.get_equilibrium_concentrations(
                        fermi_level=annealing_fermi_level,
                        limit="Te-rich",
                        temperature=kwargs.get("annealing_temperature", 1000),
                        **{
                            k: v
                            for k, v in kwargs.items()
                            if k not in ["return_annealing_values", "effective_dopant_concentration"]
                        },
                    )
                    expected_df = _add_effective_dopant_concentration(
                        expected_df,
                        kwargs.get("effective_dopant_concentration"),
                    )
                    if kwargs.get("per_charge", True):
                        conc_df_to_compare = conc_df.drop(columns=["Total Concentration (cm^-3)"])
                    else:
                        conc_df_to_compare = conc_df
                    print(conc_df_to_compare, expected_df)  # for debugging
                    print(conc_df_to_compare.columns, expected_df.columns)  # for debugging
                    pd.testing.assert_frame_equal(conc_df_to_compare, expected_df)
                    continue

                # assert formation energies unchanged vs prev_df, for same Fermi level (-> conditions)
                if prev_df is not None and prev_df.index.names == conc_df.index.names:
                    print("Comparing to previous conc_df")
                    if all(kwargs.get(i, True) for i in ["per_charge"]):
                        for df_to_compare in [conc_df, prev_df]:
                            df_to_compare.index = df_to_compare.index.set_levels(
                                df_to_compare.index.levels[1].astype(int), level=1
                            )  # in case skip_formatting
                    for column in [
                        "Formation Energy (eV)Charge State Population",
                        "Concentration (per site)",
                        "Concentration (cm^-3)",
                        "Total Concentration (cm^-3)",
                    ]:
                        if column not in conc_df.columns:
                            continue

                        print(f"Checking column {column}")
                        if "Concentration" in column and kwargs.get("skip_formatting", False):
                            assert all(isinstance(i, float) for i in conc_df[column])
                            # format for comparisons:
                            if "cm^-3" in column:
                                conc_df[column] = conc_df[column].apply(lambda x: f"{x:.3e}")
                            elif "per site" in column:
                                conc_df[column] = conc_df[column].apply(_format_per_site_concentration)

                        if column in prev_df.columns:
                            assert (
                                conc_df[column].equals(prev_df[column])
                                == anneal_at_1000K_quench_at_RT_no_dopants_scissoring
                            )

                if anneal_at_1000K_quench_at_RT_no_dopants_scissoring:
                    prev_df = conc_df

        # hard test with/without per_site, per_charge conc df values (concentration and population):
        assert np.isclose(
            self.defect_thermo.get_fermi_level_and_concentrations(
                limit="Te-rich", per_charge=False, skip_formatting=True
            )[-1].loc["v_Cd"]["Concentration (cm^-3)"],
            1.485e16,
            rtol=1e-2,
        )
        assert (
            self.defect_thermo.get_fermi_level_and_concentrations(
                limit="Te-rich",
            )[-1].loc[("v_Cd", "0")]["Total Concentration (cm^-3)"]
            == "1.485e+16"
        )
        assert np.isclose(
            self.defect_thermo.get_fermi_level_and_concentrations(limit="Te-rich", skip_formatting=True)[
                -1
            ].loc[("v_Cd", 0)]["Concentration (cm^-3)"],
            1.393e16,
            rtol=1e-2,
        )
        assert (
            self.defect_thermo.get_fermi_level_and_concentrations(
                limit="Te-rich",
            )[-1].loc[("v_Cd", "0")]["Charge State Population"]
            == "93.80%"
        )
        assert np.isclose(
            self.defect_thermo.get_fermi_level_and_concentrations(
                limit="Te-rich", per_site=True, skip_formatting=True
            )[-1].loc[("v_Cd", 0)]["Total Concentration (cm^-3)"],
            1.485e16,
            rtol=1e-2,
        )
        assert (
            self.defect_thermo.get_fermi_level_and_concentrations(limit="Te-rich", per_site=True)[-1].loc[
                ("v_Cd", "0")
            ]["Concentration (per site)"]
            == "9.753e-05 %"
        )
        assert (
            self.defect_thermo.get_fermi_level_and_concentrations(limit="Te-rich", per_site=True)[-1].loc[
                ("v_Cd", "0")
            ]["Charge State Population"]
            == "93.80%"
        )
        assert (
            self.defect_thermo.get_fermi_level_and_concentrations(
                limit="Te-rich", per_site=True, per_charge=False
            )[-1].loc["v_Cd"]["Concentration (per site)"]
            == "1.040e-04 %"
        )

        # test chempots behaviour:
        results, output, w = _run_func_and_capture_stdout_warnings(
            defect_thermo.get_fermi_level_and_concentrations,
        )
        assert not output
        limit = next(iter(defect_thermo.chempots["limits"].keys()))
        assert any(
            f"No chemical potential limit specified! Using {limit}" in str(warn.message) for warn in w
        )
        assert limit == "Cd-CdTe"
        new_results, _new_output, new_w = _run_func_and_capture_stdout_warnings(
            defect_thermo.get_fermi_level_and_concentrations, limit=limit
        )
        assert not new_w
        assert new_results[-1].equals(results[-1])

        assert np.isclose(results[0], 1.44127, atol=1e-3)
        kwargs_list = [
            {"limit": "Cd-rich"},
            {"limit": "Cd-CdTe"},
            {"chempots": defect_thermo.chempots, "limit": "Cd-CdTe"},
            {"chempots": defect_thermo.chempots["limits_wrt_el_refs"]["Cd-CdTe"]},
            {
                "chempots": defect_thermo.chempots["limits_wrt_el_refs"]["Cd-CdTe"],
                "el_refs": defect_thermo.chempots["elemental_refs"],
            },
            {
                "chempots": defect_thermo.chempots["limits"]["Cd-CdTe"],
                "el_refs": dict.fromkeys(defect_thermo.chempots["elemental_refs"], 0),
            },
        ]

        for kwargs in kwargs_list:
            results = defect_thermo.get_fermi_level_and_concentrations(
                return_annealing_values=True, **kwargs
            )
            assert np.isclose(
                results[4],  # annealing fermi level
                defect_thermo.get_equilibrium_fermi_level(temperature=1000, **kwargs),
                atol=1e-3,
            )
            assert np.isclose(results[0], 1.44127, atol=1e-3)
            assert np.isclose(results[4], 1.0269, atol=1e-3)

        kwargs_list = [
            {
                "chempots": {
                    k: (v + 0.25)
                    for k, v in defect_thermo.chempots["limits_wrt_el_refs"]["Cd-CdTe"].items()
                }
            },
            {
                "chempots": defect_thermo.chempots["limits_wrt_el_refs"]["Cd-CdTe"],
                "el_refs": {k: (v + 0.25) for k, v in defect_thermo.chempots["elemental_refs"].items()},
            },
        ]

        for kwargs in kwargs_list:
            print(f"Testing Fermi level and concentrations with kwargs: {kwargs}")
            results = defect_thermo.get_fermi_level_and_concentrations(
                return_annealing_values=True, **kwargs
            )
            assert np.isclose(results[0], 1.46939, atol=1e-3)
            assert np.isclose(results[4], 1.1052029, atol=1e-3)
            assert np.isclose(
                results[4],  # annealing fermi level
                defect_thermo.get_equilibrium_fermi_level(temperature=1000, **kwargs),
                atol=1e-3,
            )

        defect_thermo._chempots = None
        defect_thermo._el_refs = None
        results, output, w = _run_func_and_capture_stdout_warnings(
            defect_thermo.get_fermi_level_and_concentrations,
        )
        assert not output
        assert any(
            "No chemical potentials supplied, so using 0 for all chemical potentials" in str(warn.message)
            for warn in w
        )

        defect_thermo = self.defect_thermo
        defect_thermo.chempots = None
        _fl, output, w = _run_func_and_capture_stdout_warnings(
            defect_thermo.get_fermi_level_and_concentrations,
        )
        assert not output
        assert any(
            "Note that the raw (DFT) energy of the bulk supercell calculation" in str(warn.message)
            for warn in w
        )

    def test_get_in_gap_fermi_level_stability_window(self):
        print(self.defect_thermo.transition_level_map)
        for defect_entry, stability_window in [  # LZ TLs
            ("v_Cd_0", 0.35),
            (self.defect_thermo.defect_entries["v_Cd_0"], 0.35),
            ("v_Cd_-2", 1.15),
            ("Te_Cd_0", 1.162),  # this case, of being bounded by other charges on both sides,
            # wasn't tested with CdTe_example_thermo in DefectThermodynamicsTestCase
        ]:
            assert np.isclose(
                self.defect_thermo._get_in_gap_fermi_level_stability_window(defect_entry),
                stability_window,
                atol=1e-2,
            )

    @custom_mpl_image_compare(filename="CdTe_LZ_Te_rich_Fermi_levels.png")
    def test_calculated_fermi_levels(self):
        plt.style.use(STYLE)
        f, ax = plt.subplots()

        anneal_fermi_levels = np.array(
            [v["annealing_fermi_level"] for k, v in self.annealing_dict.items()]
        )
        quenched_fermi_levels = np.array([v["fermi_level"] for k, v in self.annealing_dict.items()])
        assert np.isclose(np.mean(anneal_temperatures[12:16]), 875)
        # remember this is LZ thermo, not FNV thermo shown in thermodynamics tutorial
        assert np.isclose(np.mean(quenched_fermi_levels[12:16]), 0.318674, atol=1e-3)
        assert np.isclose(np.mean(anneal_fermi_levels[12:16]), 0.75, atol=1e-2)

        # ax.plot(  # cut for consistency with ``test_delta_gap_scan_temperature`` in ``test_fermisolver``
        #     anneal_temperatures,
        #     anneal_fermi_levels,
        #     marker="o",
        #     label="$E_F$ during annealing (@ $T_{anneal}$)",
        #     color="k",
        #     alpha=0.25,
        # )
        ax.plot(
            anneal_temperatures,
            quenched_fermi_levels,
            marker="o",
            label="$E_F$ upon cooling (@ $T$ = 300K)",
            color="k",
            alpha=0.9,
        )
        ax.set_xlabel("Anneal Temperature (K)")
        ax.set_ylabel("Fermi Level wrt VBM (eV)")
        ax.set_xlim(300, 1400)
        ax.axvspan(500 + 273.15, 700 + 273.15, alpha=0.2, color="#33A7CC", label="Typical Anneal Range")
        ax.fill_between(
            anneal_temperatures,
            (1.5 - belas_linear_fit(anneal_temperatures)) / 2,
            0,
            alpha=0.2,
            color="C0",
            label="VBM (T @ $T_{anneal}$)",
            linewidth=0.25,
        )
        ax.fill_between(
            anneal_temperatures,
            1.5 - (1.5 - belas_linear_fit(anneal_temperatures)) / 2,
            1.5,
            alpha=0.2,
            color="C1",
            label="CBM (T @ $T_{anneal}$)",
            linewidth=0.25,
        )

        ax.legend(fontsize=8)

        ax.imshow(  # show VB in blue from -0.3 to 0 eV:
            [(1, 1), (0, 0)],
            cmap=plt.cm.Blues,
            extent=(ax.get_xlim()[0], ax.get_xlim()[1], -0.3, 0),
            vmin=0,
            vmax=3,
            interpolation="bicubic",
            rasterized=True,
            aspect="auto",
        )

        ax.imshow(
            [
                (
                    0,
                    0,
                ),
                (1, 1),
            ],
            cmap=plt.cm.Oranges,
            extent=(ax.get_xlim()[0], ax.get_xlim()[1], 1.5, 1.8),
            vmin=0,
            vmax=3,
            interpolation="bicubic",
            rasterized=True,
            aspect="auto",
        )
        ax.set_ylim(-0.2, 1.7)

        return f

    @pytest.mark.filterwarnings("always::DeprecationWarning")  # deliberate (deprecated) delta_gap tests
    def test_delta_VBM_delta_CBM(self):
        """
        Test the asymmetric ``delta_VBM`` / ``delta_CBM`` API for
        ``scissor_dos`` and ``get_fermi_level_and_concentrations``, including
        backwards-compatibility with the (deprecated) ``delta_gap`` parameter
        and the ``DeprecationWarning`` emitted when both are specified.
        """
        # symmetric delta_VBM/delta_CBM should match (legacy) delta_gap exactly:
        legacy = scissor_dos(self.fermi_dos, delta_gap=0.3, verbose=False)
        new = scissor_dos(self.fermi_dos, delta_VBM=-0.15, delta_CBM=0.15, verbose=False)
        assert np.allclose(legacy.energies, new.energies)
        assert np.isclose(legacy.efermi, new.efermi)
        assert np.isclose(legacy.get_gap(tol=1e-8), self.fermi_dos.get_gap(tol=1e-8) + 0.3, atol=1e-2)

        # asymmetric shift (CBM moves down by 0.1, VBM moves up by 0.2 -> gap shrinks by 0.3):
        asym = scissor_dos(self.fermi_dos, delta_VBM=0.2, delta_CBM=-0.1, verbose=False)
        assert np.isclose(asym.get_gap(tol=1e-8), self.fermi_dos.get_gap(tol=1e-8) - 0.3, atol=1e-2)

        # ``delta_gap`` alone (legacy) should emit a ``DeprecationWarning``:
        with warnings.catch_warnings(record=True) as dep_w:
            scissor_dos(self.fermi_dos, delta_gap=0.3, verbose=False)
        assert any(
            issubclass(warn.category, DeprecationWarning) and "delta_gap" in str(warn.message)
            for warn in dep_w
        )

        # ``delta_gap`` + ``delta_VBM``/``delta_CBM`` should emit a ``DeprecationWarning``,
        # and let ``delta_VBM``/``delta_CBM`` take priority over ``delta_gap``:
        with warnings.catch_warnings(record=True) as dep_w:
            both = scissor_dos(
                self.fermi_dos, delta_VBM=-0.15, delta_CBM=0.15, delta_gap=0.5, verbose=False
            )
        assert any(
            issubclass(warn.category, DeprecationWarning) and "delta_gap" in str(warn.message)
            for warn in dep_w
        )
        # ``delta_VBM``/``delta_CBM`` took priority -> matches symmetric ``delta_gap=0.3``:
        assert np.allclose(both.energies, new.energies)

        # equivalence with get_fermi_level_and_concentrations:
        defect_thermo = self.defect_thermo
        sym_fermi, sym_e, sym_h, _ = defect_thermo.get_fermi_level_and_concentrations(
            self.fermi_dos, limit="Te-rich", delta_gap=0.3
        )
        new_fermi, new_e, new_h, _ = defect_thermo.get_fermi_level_and_concentrations(
            self.fermi_dos, limit="Te-rich", delta_VBM=-0.15, delta_CBM=0.15
        )
        assert np.isclose(sym_fermi, new_fermi, atol=1e-4)
        assert np.isclose(sym_e, new_e, rtol=1e-3)
        assert np.isclose(sym_h, new_h, rtol=1e-3)

        # asymmetric (delta_CBM-delta_VBM = 0.3, same gap change but different VBM/CBM placement):
        asym_fermi, _asym_e, _asym_h, _ = defect_thermo.get_fermi_level_and_concentrations(
            self.fermi_dos, limit="Te-rich", delta_VBM=-0.05, delta_CBM=0.25
        )
        # Fermi level (wrt VBM) should differ from symmetric case since defects stay fixed but VBM shifts
        assert not np.isclose(asym_fermi, sym_fermi, atol=1e-3)

        # callable delta_VBM/delta_CBM:
        cf_fermi, _cf_e, _cf_h, _ = defect_thermo.get_fermi_level_and_concentrations(
            self.fermi_dos,
            limit="Te-rich",
            annealing_temperature=1000,
            delta_VBM=lambda T: 1e-4 * T,
            delta_CBM=lambda T: -1e-4 * T,
        )
        const_fermi, _const_e, _const_h, _ = defect_thermo.get_fermi_level_and_concentrations(
            self.fermi_dos,
            limit="Te-rich",
            annealing_temperature=1000,
            delta_VBM=0.1,
            delta_CBM=-0.1,
        )
        assert np.isclose(cf_fermi, const_fermi, atol=1e-4)

    @custom_mpl_image_compare(filename="ZGO_3panel_renormalisation_comparison.png")
    def test_ZGO_temperature_dependent_band_edges(self):
        """
        End-to-end test with the ZGO (ZnGa2O4) example case.

        Uses electron-phonon-derived linear fits for VBM(T) and CBM(T) shifts.
        This test produces the 3-panel defect/carrier concentration figure
        shown in the thermodynamics tutorial (and Fig. S6 of Claes et al.).

        Original paper: https://pubs.acs.org/doi/10.1021/acsami.5c19146

        Thanks to Romain Claes for sharing the example data!
        """
        zgo_dir = os.path.join(EXAMPLE_DIR, "ZGO")
        zgo_thermo: DefectThermodynamics = loadfn(os.path.join(zgo_dir, "ZGO_thermo.json.gz"))
        zgo_thermo.bulk_dos = os.path.join(zgo_dir, "ZGO_bulk_DOS_vasprun.xml.gz")

        # Linear fits from Claes et al. e-ph data for ZnGa2O4 (in eV)
        def VBM_shift(T):
            return 0.1662 + 3.01e-4 * T

        def CBM_shift(T):
            return -0.0756 - 2.04e-4 * T

        def delta_gap(T):  # equivalent symmetric gap change, for comparison
            return CBM_shift(T) - VBM_shift(T)

        # Reproduce the key result of Claes et al. (Fig. 1 TOC and Fig. S6): at typical processing
        # temperatures, the asymmetric band-edge renormalisation gives a quenched electron concentration
        # lower than symmetric renormalisation (because VBM shifts more than CBM, so CBM downshift (and
        # thus annealing and quenched electron concentrations) is over-estimated in symmetric case) but
        # higher than no renormalisation (as expected)
        anneal_temperatures = np.arange(300, 2101, 50)
        results = {"none": {}, "asymmetric": {}, "symmetric": {}}
        common = {
            "limit": "Ga-rich",
            "quenched_temperature": 300,
            "return_annealing_values": True,
            "skip_formatting": True,
        }
        for T in anneal_temperatures:
            results["none"][T] = zgo_thermo.get_fermi_level_and_concentrations(
                annealing_temperature=T, **common
            )
            results["asymmetric"][T] = zgo_thermo.get_fermi_level_and_concentrations(
                annealing_temperature=T, delta_VBM=VBM_shift(T), delta_CBM=CBM_shift(T), **common
            )
            results["symmetric"][T] = zgo_thermo.get_fermi_level_and_concentrations(
                annealing_temperature=T,
                delta_VBM=-delta_gap(T) / 2,
                delta_CBM=+delta_gap(T) / 2,
                **common,
            )

        # Numerical assertions at T_anneal = 1500 K:
        T_anneal = 1500  # K -- typical ZGO processing temperature
        f_no, e_no, _h_no, df_no = results["none"][T_anneal][:4]
        f_asym, e_asym, _, _ = results["asymmetric"][T_anneal][:4]
        f_sym, e_sym, _, _ = results["symmetric"][T_anneal][:4]

        # The total gap change is identical for asymmetric & symmetric, but VBM placement differs ->
        # Fermi level (wrt VBM) and quenched n differ:
        assert not np.isclose(f_asym, f_sym, atol=1e-3)
        assert not np.isclose(f_asym, f_no, atol=1e-3)  # same logic vs. no renormalisation

        # Ordering of electron concentrations: no-renorm < asymmetric < symmetric
        # (asymmetric VBM shifts up much more than CBM shifts down -> smaller effective shift of CBM
        # relative to defects than the symmetric case):
        assert e_no < e_asym < e_sym, f"Expected n ordering no<asym<sym, got {e_no=}, {e_asym=}, {e_sym=}"

        # Only the asymmetric treatment lands within the experimental range (for T = 1500K synthesis
        # temperature); no renormalisation under-estimates and symmetric over-estimates:
        n_exp_low, n_exp_high = 5e18, 5e19  # cm^-3; experimental range (Claes et al.)
        assert n_exp_low < e_asym < n_exp_high, (
            f"Asymmetric n={e_asym:.2e} not within experimental band [{n_exp_low:.2e}, {n_exp_high:.2e}]"
        )
        assert e_no < n_exp_low, (
            f"No renormalisation n={e_no:.2e} not below the experimental band ({n_exp_low:.2e}); the "
            f"un-renormalised band edges should under-estimate the carrier concentration"
        )
        assert e_sym > e_asym, (  # over-estimates relative to the (correct) asymmetric treatment
            f"Symmetric n={e_sym:.2e} does not over-estimate vs asymmetric n={e_asym:.2e}"
        )

        # 3-panel figure (mirrors the thermodynamics tutorial / Claes et al. Fig. S6):
        for d in ("Ga_Zn", "Zn_Ga", "v_Zn", "v_O", "v_Ga"):
            assert d in df_no.index.get_level_values("Defect"), f"Expected defect {d} in conc df"
        return _plot_ZGO_3panel(results, n_exp_low, n_exp_high)

    @pytest.mark.filterwarnings("always::DeprecationWarning")  # deliberate (deprecated) delta_gap test
    def test_calculated_fermi_level_k10(self):
        """
        Test calculating the Fermi level using a 10x10x10 k-point mesh DOS
        calculation for primitive CdTe; specifying just the path to the DOS
        vasprun.xml.
        """
        k10_dos_vr_path = os.path.join(data_dir, "CdTe/CdTe_prim_k101010_dos_vr.xml.gz")

        for i, bulk_dos in enumerate([k10_dos_vr_path, get_vasprun(k10_dos_vr_path, parse_dos=True)]):
            print(f"Testing k10 DOS with thermo for {'str input' if i == 0 else 'DOS object input'}")
            quenched_fermi_levels = []
            for anneal_temp in reduced_anneal_temperatures:
                gap_shift = belas_linear_fit(anneal_temp) - 1.5
                (
                    fermi_level,
                    _e_conc,
                    _h_conc,
                    _conc_df,
                ) = self.defect_thermo.get_fermi_level_and_concentrations(
                    # quenching to 300K (default)
                    bulk_dos=bulk_dos,
                    limit="Te-rich",
                    annealing_temperature=anneal_temp,
                    delta_gap=gap_shift,
                )
                quenched_fermi_levels += [fermi_level]

            # (approx) same result as with k181818 NKRED=2 (0.31825 eV with this DOS)
            # remember this is LZ thermo, not FNV thermo shown in thermodynamics tutorial
            assert np.isclose(np.mean(quenched_fermi_levels[6:8]), 0.31825, atol=1e-3)

    def test_CdTe_doping_windows(self):
        doping_windows, output, w = _run_func_and_capture_stdout_warnings(
            self.defect_thermo.get_doping_windows
        )
        assert not w
        assert not output
        _check_doping_windows_dopability_limits_df(doping_windows)
        assert set(doping_windows.loc["n-type"]).issubset({"Cd-rich (Cd-CdTe)", "v_Cd_-2", 0.853})
        assert set(doping_windows.loc["p-type"]).issubset({"Te-rich (CdTe-Te)", "Cd_i_Td_Te2.83_2", 0.489})

    def test_CdTe_dopability_limits(self):
        dopability_limits, output, w = _run_func_and_capture_stdout_warnings(
            self.defect_thermo.get_dopability_limits
        )
        assert not w
        assert not output
        _check_doping_windows_dopability_limits_df(dopability_limits)
        assert set(dopability_limits.loc["n-type"]).issubset({"Cd-rich (Cd-CdTe)", "v_Cd_-2", 1.925})
        assert set(dopability_limits.loc["p-type"]).issubset(
            # positive charge strings not formatted in this older thermo
            {"Te-rich (CdTe-Te)", "Cd_i_Td_Te2.83_2", -0.244}
        )

    @custom_mpl_image_compare(filename="CdTe_LZ_Te_rich_concentrations.png")
    def test_calculated_concentrations(self):
        annealing_n = np.array([self.annealing_dict[k]["annealing_e_conc"] for k in anneal_temperatures])
        annealing_p = np.array([self.annealing_dict[k]["annealing_h_conc"] for k in anneal_temperatures])
        quenched_n = np.array([self.annealing_dict[k]["e_conc"] for k in anneal_temperatures])
        quenched_p = np.array([self.annealing_dict[k]["h_conc"] for k in anneal_temperatures])

        def array_from_conc_df(name):
            return np.array(
                [
                    self.annealing_dict[temp]["conc_df"].loc[(name, 0), "Total Concentration (cm^-3)"]
                    for temp in anneal_temperatures
                ]
            )

        plt.style.use(STYLE)
        f, ax = plt.subplots()

        wienecke_data = np.array(
            [
                [675.644735186816, 15.19509584755584],
                [774.64775443452, 15.983458618047331],
                [773.2859479179771, 15.780402388747808],
                [876.594540193735, 16.456749859094277],
                [866.7316643602969, 16.470175483037483],
                [931.3592904767895, 16.68944378653258],
                [972.2040508240029, 16.939464368267398],
                [1043.955214492389, 17.234473455894925],
                [1030.0320795068562, 17.11399747952909],
                [1077.6449867907913, 17.335494943226077],
                [1082.4820732167568, 17.165318826904443],
            ]
        )
        emanuelsson_data = np.array([[750 + 273.15, np.log10(1.2e17)]])
        expt_data = np.append(wienecke_data, emanuelsson_data, axis=0)

        ax.plot(anneal_temperatures, quenched_p, label="p", alpha=0.85, linestyle="--")
        ax.plot(anneal_temperatures, quenched_n, label="n", alpha=0.85, linestyle="--")

        ax.plot(
            anneal_temperatures,
            annealing_p,
            label="p ($T_{anneal}$)",
            alpha=0.5,
            c="C0",
            linestyle="--",
        )
        ax.plot(
            anneal_temperatures,
            annealing_n,
            label="n ($T_{anneal}$)",
            alpha=0.5,
            c="C1",
            linestyle="--",
        )

        ax.scatter(expt_data[:, 0], 10 ** (expt_data[:, 1]), marker="x", label="Expt", c="C0", alpha=0.5)

        ax.plot(
            anneal_temperatures,
            array_from_conc_df("v_Cd"),
            marker="o",
            label=r"$V_{Cd}$",
            linestyle="--",
            c="#0D7035",
            alpha=0.7,
        )
        ax.plot(
            anneal_temperatures,
            array_from_conc_df("Te_Cd"),
            marker="o",
            label=r"$Te_{Cd}$",
            c="#F08613",
            alpha=0.7,
        )
        ax.plot(
            anneal_temperatures,
            array_from_conc_df("Te_i_Td_Te2.83_a"),
            marker="o",
            label="$Te_i$",
            linestyle=":",
            c="#F0B713",
            alpha=0.7,
        )
        ax.plot(
            anneal_temperatures,
            array_from_conc_df("Cd_i_Td_Te2.83"),
            marker="o",
            label="$Cd_i(Te)$",
            linestyle=":",
            c="#35AD88",
            alpha=0.7,
        )
        ax.plot(
            anneal_temperatures,
            array_from_conc_df("v_Te"),
            marker="o",
            label=r"$V_{Te}$",
            linestyle="--",
            c="#D95F02",
            alpha=0.7,
        )
        ax.plot(
            anneal_temperatures,
            array_from_conc_df("Cd_i_Td_Cd2.83"),
            marker="o",
            label="$Cd_i(Cd)$",
            linestyle=":",
            c="#35AD88",
            alpha=0.3,
        )

        ax.axvspan(500 + 273.15, 700 + 273.15, alpha=0.2, color="#33A7CC")

        ax.set_xlabel("Anneal Temperature (K)")
        ax.set_ylabel(r"Concentration (cm$^{-3}$)")
        ax.set_yscale("log")
        ax.set_xlim(300, 1400)
        ax.set_ylim(1e12, 1e18)
        # typical anneal range is 500 - 700, so shade in this region:
        ax.axvspan(500 + 273.15, 700 + 273.15, alpha=0.2, color="#33A7CC")
        ax.legend(fontsize=8)

        return f

    @custom_mpl_image_compare(filename="CdTe_LZ_Te_rich_concentrations_vs_μ_Te.png")
    @pytest.mark.filterwarnings("always::DeprecationWarning")  # deliberate (deprecated) delta_gap test
    def test_CdTe_concentrations_vs_chempots(self):
        f, ax = plt.subplots()
        chempot_list = get_interpolated_chempots(
            self.defect_thermo.chempots["limits_wrt_el_refs"]["Cd-CdTe"],
            self.defect_thermo.chempots["limits_wrt_el_refs"]["CdTe-Te"],
            n_points=10,
        )
        output_dfs = []

        for relative_chempots in chempot_list:
            _fl, e_conc, h_conc, conc_df = self.defect_thermo.get_fermi_level_and_concentrations(
                annealing_temperature=875,  # typical for CdTe
                delta_gap=belas_linear_fit(875) - 1.5,
                chempots=relative_chempots,
                skip_formatting=True,
                per_charge=False,
            )
            conc_df["μ_Te"] = relative_chempots["Te"]
            conc_df["Electron Concentration (cm^-3)"] = e_conc
            conc_df["Hole Concentration (cm^-3)"] = h_conc
            output_dfs.append(conc_df)

        output_df = pd.concat(output_dfs)

        for defect_index in output_df.index.unique():
            matching_rows = output_df[output_df.index == defect_index]
            ax.plot(
                matching_rows["μ_Te"],
                matching_rows["Concentration (cm^-3)"],
                label=format_defect_name(defect_index, include_charge=False, include_site_info=True),
            )

        ax.plot(output_df["μ_Te"], output_df["Electron Concentration (cm^-3)"], label="Electrons", ls="--")
        ax.plot(output_df["μ_Te"], output_df["Hole Concentration (cm^-3)"], label="Holes", ls="--")
        ax.set_yscale("log")
        ax.set_ylim(1e7, 1e19)
        ax.set_ylabel("Concentration (cm$^{-3}$)")
        ax.set_xlabel("Te Chemical Potential (eV)")
        ax.legend()

        return f


class ScissorDosMgOTestCase(unittest.TestCase):
    """
    Tests for the ``scissor_dos`` function using the (VASP) MgO bulk DOS,
    focusing on rigid shifts (``delta_VBM == delta_CBM``) and gap changes below
    half the (coarse, 0.14 eV) DOS grid spacing, which previously caused
    issues.
    """

    @classmethod
    def setUpClass(cls):
        cls.MgO_EXAMPLE_DIR = os.path.join(EXAMPLE_DIR, "MgO")
        cls.mgo_fermi_dos = get_fermi_dos(os.path.join(cls.MgO_EXAMPLE_DIR, "MgO_DOS_vasprun.xml.gz"))

        cls.grid_spacing = float(np.median(np.diff(np.asarray(cls.mgo_fermi_dos.energies))))

    def test_scissor_dos_rigid_shift_preserves_gap(self):
        """
        With ``delta_VBM == delta_CBM`` (here both 0.5 eV), the gap change
        (``delta_CBM - delta_VBM``) is zero, so ``scissor_dos`` rigidly shifts
        the whole DOS: the band gap is unchanged while both band edges move by
        the requested shift (previously raised a ``KeyError``), with no
        warnings.
        """
        orig_gap = self.mgo_fermi_dos.get_gap(tol=1e-8)
        orig_cbm, orig_vbm = self.mgo_fermi_dos.get_cbm_vbm()

        shift = 0.5
        scissored_dos, _output, w = _run_func_and_capture_stdout_warnings(
            scissor_dos, self.mgo_fermi_dos, delta_VBM=shift, delta_CBM=shift, verbose=False
        )
        assert not w  # no (spurious) gap-mismatch warning, despite the coarse MgO DOS grid

        # ensuring that the band gap is unchanged after a rigid shift:
        assert np.isclose(scissored_dos.get_gap(tol=1e-8), orig_gap, atol=1e-4)

        new_cbm, new_vbm = scissored_dos.get_cbm_vbm()
        assert np.isclose(new_vbm - orig_vbm, shift, atol=1e-4)
        assert np.isclose(new_cbm - orig_cbm, shift, atol=1e-4)

        assert isinstance(scissored_dos, FermiDos)

    def test_scissor_dos_coarse_grid_gap_change(self):
        """
        The ``scissor_dos`` band gap consistency checks should allow for the
        DOS grid spacing (0.14 eV here), so a standard gap opening on a coarse
        DOS grid does not give a spurious ``scissor_dos`` error warning.
        """
        scissored_dos, _output, w = _run_func_and_capture_stdout_warnings(
            scissor_dos, self.mgo_fermi_dos, delta_CBM=0.5, verbose=False
        )
        assert not w
        gap_change = scissored_dos.get_gap(tol=1e-8) - self.mgo_fermi_dos.get_gap(tol=1e-8)
        assert np.isclose(gap_change, 0.5, atol=self.grid_spacing)  # inserted points: grid resolution

    def test_scissor_dos_sub_grid_gap_change(self):
        """
        A band gap change below half the DOS grid spacing adds/removes no grid
        points (previously raised a ``KeyError``), but the conduction band
        states should still be shifted by exactly the requested amount, with
        the valence band unchanged and no warnings.
        """
        sub_grid_gap_change = self.grid_spacing / 3
        scissored_dos, _output, w = _run_func_and_capture_stdout_warnings(
            scissor_dos, self.mgo_fermi_dos, delta_CBM=sub_grid_gap_change, verbose=False
        )
        assert not w

        orig_dos = self.mgo_fermi_dos
        assert len(scissored_dos.energies) == len(orig_dos.energies)  # no grid points added/removed
        energy_shifts = scissored_dos.energies - orig_dos.energies
        has_states = orig_dos.get_densities() > 1e-8  # non-zero DOS
        conduction_band = orig_dos.energies - orig_dos.efermi > orig_dos.get_gap(tol=1e-8) / 2
        assert np.allclose(energy_shifts[has_states & conduction_band], sub_grid_gap_change)
        assert np.allclose(energy_shifts[has_states & ~conduction_band], 0)  # valence band unchanged

    def test_scissor_dos_plain_dos(self):
        """
        ``scissor_dos`` should also accept (and return) a plain ``Dos`` object
        (previously raised an ``AttributeError``, as ``Dos`` has no
        ``structure``), giving the same result as for a ``FermiDos``.
        """
        fermi_dos = self.mgo_fermi_dos
        dos = Dos(fermi_dos.efermi, fermi_dos.energies, fermi_dos.densities)
        for kwargs in [{"delta_VBM": 0.2, "delta_CBM": 0.2}, {"delta_VBM": -0.1, "delta_CBM": 0.5}]:
            scissored_dos = scissor_dos(dos, verbose=False, **kwargs)
            scissored_fermi_dos = scissor_dos(fermi_dos, verbose=False, **kwargs)
            assert type(scissored_dos) is Dos
            assert np.isclose(scissored_dos.efermi, scissored_fermi_dos.efermi)
            assert np.allclose(scissored_dos.energies, scissored_fermi_dos.energies)
            assert np.allclose(scissored_dos.get_densities(), scissored_fermi_dos.get_densities())

    def test_scissor_dos_spin_channels(self):
        """
        ``scissor_dos`` should return the same spin channels as the input
        (previously a ``Spin.down`` copy was always added, doubling
        ``get_densities()`` for non-spin-polarised input).
        """
        fermi_dos = self.mgo_fermi_dos  # non-spin-polarised, so ``Spin.up`` only
        up_densities = fermi_dos.densities[Spin.up]
        spin_polarised_dos = Dos(
            fermi_dos.efermi, fermi_dos.energies, {Spin.up: up_densities, Spin.down: up_densities}
        )
        for dos in [fermi_dos, spin_polarised_dos]:
            scissored_dos = scissor_dos(dos, delta_CBM=0.5, verbose=False)
            assert list(scissored_dos.densities) == list(dos.densities)
            assert scissored_dos.get_densities().max() == dos.get_densities().max()  # not doubled
