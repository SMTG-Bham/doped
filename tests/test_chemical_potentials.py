"""
Tests for the ``doped.chemical_potentials`` module.
"""

import glob
import inspect
import os
import shutil
import tempfile
import unittest
import warnings
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from monty.serialization import dumpfn, loadfn
from mp_api.client.core.exceptions import MPRestWarning
from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.core.composition import Composition
from pymatgen.core.entries import ComputedEntry, ComputedStructureEntry, ManualEnergyAdjustment
from pymatgen.core.lattice import Lattice
from pymatgen.core.periodic_table import Element
from pymatgen.core.structure import Structure
from pymatgen.io.vasp.inputs import Potcar
from pymatgen.io.vasp.outputs import Vasprun
from test_utils import (
    EXAMPLE_DIR,
    _potcars_available,
    _print_warning_info,
    _run_func_and_capture_stdout_warnings,
    _run_heavy_tests,
    api_key,
    custom_mpl_image_compare,
    data_dir,
    if_present_rm,
    module_path,
    plot_chempot_heatmap_and_test_no_warnings,
    requires_api_key,
    vasp_data_dir,
)

from doped import chemical_potentials
from doped.io.vasp.inputs import DopedDictSet, _set_spin_polarisation
from doped.io.vasp.outputs import _find_calc_outputs, _get_calc_files_df, get_competing_phase_entry
from doped.utils import warn_once
from doped.utils.symmetry import get_primitive_structure


def _compare_chempot_dicts(dict1, dict2):
    for key, val in dict1.items():
        if isinstance(val, dict):
            _compare_chempot_dicts(val, dict2[key])
        else:
            assert np.isclose(val, dict2[key], atol=1e-5)


def _canonicalise_chempot_dict(chempots):
    """
    Return a copy of a chempot dict (e.g. ``cpa.intrinsic_chempots``) with
    limit keys canonicalised (bordering phases sorted alphabetically), so that
    two dicts from different parses can be compared even when the underlying
    ``PhaseDiagram`` enumerates phases at each facet in a different order.
    """
    out = {}
    for outer_k, outer_v in chempots.items():
        if isinstance(outer_v, dict):
            out[outer_k] = {
                ("-".join(sorted(k.split("-"))) if isinstance(k, str) and "-" in k else k): v
                for k, v in outer_v.items()
            }
        else:
            out[outer_k] = outer_v
    return out


def _check_entries_dict_behaviour(obj):
    first_key = obj.entries[0].data["doped_name"]
    second_key = obj.entries[1].data["doped_name"]
    assert obj[first_key] is obj.entries[0]
    assert obj[1] is obj.entries[1]
    assert obj[:1] == [obj.entries[0]]
    assert len(obj) == len(obj.entries)
    assert first_key in obj
    assert obj.entries[1] in obj
    assert list(obj) == [entry.data["doped_name"] for entry in obj.entries]
    assert obj.get(second_key) is obj.entries[1]
    assert obj.get("Missing_Key") is None
    assert obj.get("Missing_Key", obj.entries[0]) is obj.entries[0]
    assert list(obj.keys()) == [entry.data["doped_name"] for entry in obj.entries]
    assert list(obj.values()) == obj.entries
    assert list(obj.items()) == [(entry.data["doped_name"], entry) for entry in obj.entries]

    with pytest.raises(KeyError):
        _ = obj["Missing_Key"]
    with pytest.raises(AttributeError):  # would only mutate a temporary ``entries_dict``, so blocked
        obj.pop(first_key)


@requires_api_key
class CompetingPhasesTestCase(unittest.TestCase):
    def setUp(self):
        self.cdte = Structure.from_file(os.path.join(EXAMPLE_DIR, "CdTe/relaxed_primitive_POSCAR"))
        self.na2fepo4f = Structure.from_file(os.path.join(data_dir, "Na2FePO4F_MP_POSCAR"))
        self.cu2sise3 = Structure.from_file(os.path.join(data_dir, "Cu2SiSe3_MP_POSCAR"))
        self.cu2sise4 = self.cu2sise3.get_primitive_structure().copy()
        self.cu2sise4.append("Se", [0.5, 0.5, 0.5])
        self.cu2sise4.append("Se", [0.5, 0.75, 0.5])

        self.ZrO2_entry_list = [  # without full_phase_diagram
            "ZrO2",
            "Zr",
            "O2",
            "Zr3O",
            "Zr3O",
            "Zr3O",
            "Zr2O",
            "Zr",
            "ZrO2",
            "ZrO2",
            "ZrO2",
            "ZrO2",
            "ZrO2",
            "ZrO2",
        ]

    def tearDown(self) -> None:
        if_present_rm("CompetingPhases")
        if_present_rm("CustomOutputDir")
        if_present_rm("cp.json")

    def _check_ZrO2_cp_init(self, cp, num_stable_entries=4):
        for i, entry in enumerate(cp.entries):
            print(entry.name, entry.energy)
            eah = entry.data.get("energy_above_hull")
            assert eah == 0 if i < num_stable_entries else eah > 0  # Zr4O is on hull

            mag = entry.data["summary"]["total_magnetization"]
            is_molecule = entry.data["molecule"]

            assert is_molecule if entry.name == "O2" else not is_molecule
            assert np.isclose(
                mag, 2 if entry.name == "O2" else 0, atol=1e-3
            )  # only O2 is magnetic (triplet) here
            if entry.name == "O2":  # elemental O2 reference energy on the (served) Zr-O mixed hull:
                assert np.isclose(entry.data["energy_per_atom"], -4.947961005)
                assert np.isclose(entry.energy, -4.947961005 * 2)

        _check_entries_dict_behaviour(cp)  # test dict behaviour

    def _compare_cps(self, cp_a, cp_b):
        def cleanse_entries(entries):
            for entry in entries:
                entry.entry_id = None
            return entries

        for attr in cp_a.__dict__:
            if attr == "api_key":  # not serialised (private MP API keys not saved to JSON)
                continue
            val_a = getattr(cp_a, attr)
            val_b = getattr(cp_b, attr)

            if attr in {"entries", "intrinsic_entries", "extrinsic_entries", "MP_full_pd_entries"}:
                assert cleanse_entries(val_a) == cleanse_entries(val_b)
            elif hasattr(val_a, "as_dict") and hasattr(val_b, "as_dict"):
                assert val_a.as_dict() == val_b.as_dict()
            else:
                assert val_a == val_b

    def _check_cp_json_roundtrip(self, cp):
        cp_dict = cp.as_dict()
        assert cp_dict["api_key"] is None  # private MP API keys not saved to (shareable) JSONs
        cp_from_dict = chemical_potentials.CompetingPhases.from_dict(cp_dict)
        assert cp_from_dict.api_key is None
        self._compare_cps(cp, cp_from_dict)

        dumpfn(cp_dict, "cp.json")
        reloaded_cp = loadfn("cp.json")
        self._compare_cps(cp, reloaded_cp)

    def test_make_molecule_in_a_box(self):
        allowed_gaseous_elements = ["O2", "N2", "H2", "F2", "Cl2"]
        for element in allowed_gaseous_elements:
            structure = chemical_potentials.make_molecule_in_a_box(element)
            assert structure.composition.reduced_formula == element
            assert structure.num_sites == 2
            assert np.isclose(structure.volume, 30**3)

        # Triplet O2 vs closed-shell X2 magnetization is stored on the molecular
        # ``ComputedStructureEntry`` (used by ``_set_spin_polarisation``), not on
        # the bare ``Structure`` from ``make_molecule_in_a_box``:
        o2_mol = chemical_potentials.make_molecular_entry(
            ComputedEntry(
                "O",
                -1.0,
                data={"energy_per_atom": -1.0, "formula_pretty": "O2"},
            )
        )
        assert o2_mol.data["summary"]["total_magnetization"] == 2
        h2_mol = chemical_potentials.make_molecular_entry(
            ComputedEntry(
                "H",
                -0.5,
                data={"energy_per_atom": -0.5, "formula_pretty": "H2"},
            )
        )
        assert h2_mol.data["summary"]["total_magnetization"] == 0

        # Elements not in ``elemental_diatomic_bond_lengths`` (e.g. S, Te) now fall back to
        # ``shakenbreak.distortions.get_dimer_bond_length`` rather than raising:
        for element in ("S", "Te"):
            structure = chemical_potentials.make_molecule_in_a_box(element)
            assert structure.composition.reduced_formula == element
            assert structure.num_sites == 2
            assert np.isclose(structure.volume, 30**3)
            assert 2.0 < structure.get_distance(0, 1) < 3.2  # bond length from ``shakenbreak``

    def test_init(self):
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)

        assert len(cp.entries) == 14
        assert [entry.name for entry in cp.entries] == self.ZrO2_entry_list
        self._check_ZrO2_cp_init(cp)
        assert "Zr4O" not in [e.name for e in cp.entries]  # not bordering or potentially with EaH
        assert not cp.MP_doc_dicts
        self._check_cp_json_roundtrip(cp)

    def test_init_full_phase_diagram(self):
        cp = chemical_potentials.CompetingPhases(
            "ZrO2", energy_above_hull=0.03, api_key=api_key, full_phase_diagram=True
        )

        assert len(cp.entries) == 15  # Zr4O now present
        ZrO2_full_pd_entry_list = [*self.ZrO2_entry_list[:4], "Zr4O", *self.ZrO2_entry_list[4:]]
        assert [entry.name for entry in cp.entries] == ZrO2_full_pd_entry_list
        self._check_ZrO2_cp_init(cp, num_stable_entries=5)  # Zr4O is on hull
        self._check_cp_json_roundtrip(cp)

    def test_init_ZnSe(self):
        """
        As noted by Savya Aggarwal, the legacy MP API code didn't return ZnSe2
        as a competing phase despite being on the hull and bordering ZnSe,
        because the legacy MP API database wrongly had the
        ``data['energy_above_hull']`` value as 0.147 eV/atom (when it should be
        0 eV/atom).

        https://legacy.materialsproject.org/materials/mp-1102515/
        https://next-gen.materialsproject.org/materials/mp-1102515?formula=ZnSe2

        Updated code which re-calculates the energy above hull avoids this
        issue, though ``pymatgen`` has now updated to no longer support the
        legacy MP database now anyway.
        """
        cp = chemical_potentials.CompetingPhases("ZnSe", api_key=api_key)
        assert any(e.name == "ZnSe2" for e in cp.entries)
        assert len(cp.entries) == 12  # ZnSe2 present; 2 new Zn entries (mp-264...) with new MP API
        znse2_entry = next(e for e in cp.entries if e.name == "ZnSe2")
        assert znse2_entry.data.get("energy_above_hull") == 0
        assert not znse2_entry.data["molecule"]
        assert np.isclose(znse2_entry.energy_per_atom, -3.394683861)
        assert np.isclose(znse2_entry.energy, -3.394683861 * 12)
        self._check_cp_json_roundtrip(cp)

    def test_init_YTOS(self):
        # 151 phases on Y-Ti-O-S MP (mixed) phase diagram
        cp = chemical_potentials.CompetingPhases("Y2Ti2S2O5", energy_above_hull=0.1, api_key=api_key)
        assert len(cp.entries) == 113
        self.check_O2_entry(cp, energy_per_atom=-4.947961005)  # consistent across served MP hulls

        cp = chemical_potentials.CompetingPhases(
            "Y2Ti2S2O5", energy_above_hull=0.1, full_phase_diagram=True, api_key=api_key
        )
        # 151 phases on Y-Ti-O-S MP full phase diagram, 6 extra O2 phases removed
        assert len(cp.entries) == 145
        self.check_O2_entry(cp, energy_per_atom=-4.947961005)  # consistent across served MP hulls
        self._check_cp_json_roundtrip(cp)

    def check_O2_entry(self, cp, energy_per_atom=None):
        # assert only one O2 phase present (molecular entry):
        result = [e for e in cp.entries if e.name == "O2"]
        assert len(result) == 1
        assert result[0].name == "O2"
        assert result[0].data["summary"]["total_magnetization"] == 2
        assert result[0].data["energy_above_hull"] == 0
        assert result[0].data["molecule"]
        # absolute O2 reference energy is chemsys-dependent with the (default) mixed thermo type -- the
        # MP mixing scheme anchors each queried chemical system to a GGA(+U) or r2SCAN energy frame
        # depending on its mixing state -- so only assert an exact value where one is supplied:
        assert np.isclose(result[0].data["energy_per_atom"], result[0].energy_per_atom)
        if energy_per_atom is not None:
            assert np.isclose(result[0].data["energy_per_atom"], energy_per_atom)

    def test_init_Cs2TiI6_expected_polymorphs(self):
        """
        Live ``CompetingPhases`` test for ``Cs2TiI6`` - chemsys (Cs, Ti, I)
        where every elemental composition appears in
        ``known_MP_ground_states.yaml`` - exercising the
        ``expected_polymorphs`` option end-to-end.
        """
        # This was also a previous failure case for the mixed MP phase diagram handling
        cp_default = chemical_potentials.CompetingPhases("Cs2TiI6", api_key=api_key)
        cp_pruned = chemical_potentials.CompetingPhases(
            "Cs2TiI6", api_key=api_key, expected_polymorphs=True
        )

        known = chemical_potentials._known_MP_ground_states()
        for formula in ("Cs", "Ti", "I"):
            allowed_mpids = known[Composition(formula).reduced_composition]
            default_entries = [e for e in cp_default.entries if e.composition.reduced_formula == formula]
            pruned_entries = [e for e in cp_pruned.entries if e.composition.reduced_formula == formula]
            assert default_entries, formula  # MP returns at least one elemental entry
            lowest_default = min(
                default_entries, key=lambda e: e.data.get("energy_above_hull", float("inf"))
            )
            allowed_kept = allowed_mpids | {lowest_default.data["material_id"]}
            pruned_mpids = {e.data["material_id"] for e in pruned_entries}
            assert pruned_mpids.issubset(allowed_kept), formula
            # lowest-EaH entry for this composition is always retained:
            assert lowest_default.data["material_id"] in pruned_mpids, formula
            # any default entry whose mpid is in the yaml list is retained:
            for e in default_entries:
                if e.data["material_id"] in allowed_mpids:
                    assert e.data["material_id"] in pruned_mpids, (formula, e.data["material_id"])
            # for compositions where MP has multiple polymorphs in default, expect strict shrink:
            if len(default_entries) > len(allowed_kept):
                assert len(pruned_entries) < len(default_entries), formula

        # compositions absent from the yaml (e.g. host ``Cs2TiI6`` and other multi-element competing phases
        # here) are untouched:
        for entry in cp_default.entries:
            comp = entry.composition.reduced_composition
            if comp in known:
                continue
            default_count = sum(1 for e in cp_default.entries if e.composition.reduced_composition == comp)
            pruned_count = sum(1 for e in cp_pruned.entries if e.composition.reduced_composition == comp)
            assert default_count == pruned_count, entry.composition.reduced_formula

        # overall: pruned entry count is strictly smaller for this system:
        assert len(cp_pruned.entries) < len(cp_default.entries)
        self._check_cp_json_roundtrip(cp_pruned)

    def test_init_CdTe_expected_polymorphs(self):
        """
        Verify ``expected_polymorphs=True`` prunes Te polymorphs to only the
        one listed in ``known_MP_ground_states.yaml`` (``mp-19``, the
        ``P3_121`` ground state), while leaving compositions absent from the
        data file (``CdTe``, ``Cd``) untouched.
        """
        cp_default = chemical_potentials.CompetingPhases("CdTe", api_key=api_key)
        cp_pruned = chemical_potentials.CompetingPhases("CdTe", api_key=api_key, expected_polymorphs=True)

        te_default = [e for e in cp_default.entries if e.composition.reduced_formula == "Te"]
        te_pruned = [e for e in cp_pruned.entries if e.composition.reduced_formula == "Te"]
        assert len(te_default) > 1  # MP has multiple Te polymorphs
        assert len(te_pruned) == 1  # pruned to single yaml-listed phase
        assert te_pruned[0].data["material_id"] == "mp-19"

        # compositions absent from the yaml are untouched:
        for formula in ("CdTe", "Cd"):
            default_count = sum(1 for e in cp_default.entries if e.composition.reduced_formula == formula)
            pruned_count = sum(1 for e in cp_pruned.entries if e.composition.reduced_formula == formula)
            assert default_count == pruned_count, formula

        # total count matches default minus the dropped Te entries:
        assert len(cp_pruned.entries) == len(cp_default.entries) - (len(te_default) - 1)
        self._check_cp_json_roundtrip(cp_pruned)

    def test_many_polymorphs_warning_Sb2S3(self):
        """
        Verify that ``CompetingPhases`` emits a warning when any composition
        has more than 5 entries after pruning, pointing the user to the
        ``chemical_potentials_tutorial`` discussion of polymorph pruning.

        ``Sb2S3`` has ~20 elemental-S polymorphs on MP within the default
        ``energy_above_hull``, so this triggers the warning; setting
        ``expected_polymorphs=True`` prunes S to its ground state and
        suppresses the warning.
        """
        _result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.CompetingPhases, "Sb2S3", api_key=api_key
        )
        many_polymorph_w = [ww for ww in w if "have more than 5 entries to consider" in str(ww.message)]
        assert len(many_polymorph_w) == 1
        msg = str(many_polymorph_w[0].message)
        assert issubclass(many_polymorph_w[0].category, UserWarning)
        # elemental S has many polymorphs on MP and must appear in the listing:
        assert "S (" in msg
        assert (
            "https://doped.readthedocs.io/en/latest/chemical_potentials_tutorial.html"
            "#chemical-systems-with-many-polymorphs"
        ) in msg

        # ``expected_polymorphs=True`` prunes S to its ground state, suppressing the warning:
        _result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.CompetingPhases,
            "Sb2S3",
            api_key=api_key,
            expected_polymorphs=True,
        )
        assert not any("have more than 5 entries to consider" in str(ww.message) for ww in w)

    def test_make_molecular_entry_Sb2S3_S2(self):
        """
        Verify that a gas-phase S2 'molecule-in-a-box' entry can be generated
        from the elemental sulfur ground-state entry of an ``Sb2S3``
        ``CompetingPhases`` object.

        S is not in ``elemental_diatomic_bond_lengths`` so this exercises the
        ``shakenbreak.distortions.get_dimer_bond_length`` fallback in
        ``make_molecule_in_a_box`` (previously raised ``ValueError``).
        """
        cp = chemical_potentials.CompetingPhases("Sb2S3", api_key=api_key, expected_polymorphs=True)
        s_ground_state = cp.entries_dict["S_Fddd_EaH_0"]
        assert s_ground_state.data["material_id"] == "mp-77"
        assert not s_ground_state.data["molecule"]

        gas_phase_S2 = chemical_potentials.make_molecular_entry(s_ground_state)
        assert gas_phase_S2.structure.composition.reduced_formula == "S"
        assert gas_phase_S2.structure.num_sites == 2
        assert np.isclose(gas_phase_S2.structure.volume, 30**3)
        # bond length from ``shakenbreak`` fallback (S-S ≈ 2.06 Å):
        s_s_dist = gas_phase_S2.structure.get_distance(0, 1)
        assert np.isclose(s_s_dist, 2.06, atol=0.05)
        assert gas_phase_S2.data["summary"]["total_magnetization"] == 0
        assert gas_phase_S2.data["molecule"]
        assert gas_phase_S2.data["energy_above_hull"] == 0.0
        # ``data["energy_per_atom"]`` matches the input elemental S ground state
        # (set to the hull energy in ``make_molecular_entry``):
        assert np.isclose(gas_phase_S2.data["energy_per_atom"], s_ground_state.data["energy_per_atom"])

        # append back to ``cp.entries`` and confirm it is accessible via ``entries_dict`` under the
        # molecule-in-a-box key:
        n_before = len(cp.entries)
        cp.entries.append(gas_phase_S2)
        assert len(cp.entries) == n_before + 1
        s2_key = next((k for k, e in cp.entries_dict.items() if e is gas_phase_S2), None)
        assert s2_key == "S_mmm_EaH_0"

        # exercise input-file writing for the gas-phase S2 entry:
        out_dir = "Sb2S3_CompetingPhases"
        if_present_rm(out_dir)
        try:
            # k-point convergence: molecular phases are skipped (Γ-only, no convergence test needed):
            kpt_sets = cp.write_kpoint_convergence_files(output_path=out_dir, potcar_spec=True)
            assert kpt_sets
            assert not any(s2_key in key for key in kpt_sets)
            assert not os.path.exists(os.path.join(out_dir, s2_key))

            # relaxation: molecular S2 folder is written with INCAR/KPOINTS/POSCAR:
            relax_sets = cp.write_relaxation_files(output_path=out_dir, potcar_spec=True)
            relax_key = f"{out_dir}/{s2_key}/Relax"
            assert relax_key in relax_sets
            for fname in ("INCAR", "KPOINTS", "POSCAR"):
                assert os.path.isfile(os.path.join(relax_key, fname))
            # Γ-only k-point sampling for the molecule-in-a-box:
            assert relax_sets[relax_key].kpoints.kpts[0] == (1, 1, 1)
            # POSCAR matches the molecule-in-a-box structure:
            relax_struct = Structure.from_file(os.path.join(relax_key, "POSCAR"))
            assert relax_struct.composition.reduced_formula == "S"
            assert relax_struct.num_sites == 2
            assert np.isclose(relax_struct.get_distance(0, 1), 2.06, atol=0.05)

            # single-point: molecular S2 folder is written with INCAR/KPOINTS (no POSCAR by default):
            sp_sets = cp.write_singlepoint_files(output_path=out_dir, potcar_spec=True, soc=False)
            sp_key = f"{out_dir}/{s2_key}/SinglePoint"
            assert sp_key in sp_sets
            for fname in ("INCAR", "KPOINTS"):
                assert os.path.isfile(os.path.join(sp_key, fname))
            assert not os.path.isfile(os.path.join(sp_key, "POSCAR"))
        finally:
            if_present_rm(out_dir)

    def test_entry_naming(self):
        """
        Test the naming functions for competing phase entries in ``doped``,
        including rounding to "_0" and increasing the number of digits if
        duplicates are encountered.
        """
        cdte_cp = chemical_potentials.CompetingPhases("CdTe", api_key=api_key)
        assert [entry.data["doped_name"] for entry in cdte_cp.entries] == [
            "CdTe_F-43m_EaH_0",
            "Cd_P6_3/mmc_EaH_0",
            "Te_P3_121_EaH_0",
            "Te_P3_221_EaH_0.001",
            "CdTe_P6_3mc_EaH_0.003",
            "CdTe_Cmc2_1_EaH_0.009",
            "Cd_P6_3/mmc_EaH_0.022",
            "Cd_R-3m_EaH_0.024",
            "Cd_Fm-3m_EaH_0.037",
            "Te_Pmc2_1_EaH_0.049",
        ]

        # test case when the EaH rounding needs to be dynamically updated:
        # (this will be quite a rare case, as it requires two phases with the same formula, space group
        # and energy above hull to 1 meV/atom
        cds_cp = chemical_potentials.CompetingPhases("CdS", api_key=api_key)
        s_pnnm_entry = next(
            entry for entry in cds_cp.entries if entry.data["doped_name"].startswith("S_Pnnm")
        )
        eah = s_pnnm_entry.data["energy_above_hull"]
        new_entry = deepcopy(s_pnnm_entry)  # duplicate entry to force renaming
        new_entry.data["energy_above_hull"] += 2e-4
        chemical_potentials._name_entries_and_handle_duplicates([*cds_cp.entries, new_entry])
        entry_names = [entry.data["doped_name"] for entry in [*cds_cp.entries, new_entry]]
        assert len(set(entry_names)) == len(entry_names)  # all unique after renaming
        assert f"S_Pnnm_EaH_{round(eah, 4)}" in entry_names  # both duplicates renamed with 4 digits
        assert f"S_Pnnm_EaH_{round(eah + 2e-4, 4)}" in entry_names

        # near-degenerate duplicates (EaH equal to >5 decimal places): names disambiguated by appending the
        # MP material IDs instead:
        dup_a, dup_b = deepcopy(s_pnnm_entry), deepcopy(s_pnnm_entry)
        for entry, mpid in ((dup_a, "mp-1"), (dup_b, "mp-2")):
            entry.data["material_id"] = mpid
            entry.data["doped_name"] = None  # force name regeneration
        dup_b.data["energy_above_hull"] += 2e-7  # not separable by EaH rounding (3 -> 4 -> 5 digits)
        chemical_potentials._name_entries_and_handle_duplicates([dup_a, dup_b])
        assert dup_a.data["doped_name"] != dup_b.data["doped_name"]
        assert dup_a.data["doped_name"].endswith("_mp-1")
        assert dup_b.data["doped_name"].endswith("_mp-2")

    def test_unstable_host(self):
        """
        Test generating CompetingPhases with a composition that's unstable on
        the Materials Project database.
        """
        for cp_settings in [
            {"composition": "Na2FePO4F", "energy_above_hull": 0.02, "api_key": api_key},
            {
                "composition": "Na2FePO4F",
                "energy_above_hull": 0.02,
                "api_key": api_key,
                "full_phase_diagram": True,
            },
        ]:
            print(f"Testing with settings: {cp_settings}")
            with warnings.catch_warnings(record=True) as w:
                cp = chemical_potentials.CompetingPhases(**cp_settings)
                cp.write_kpoint_convergence_files(potcar_spec=True)
                cp.write_relaxation_files(potcar_spec=True)
                cp.write_singlepoint_files(soc=False, potcar_spec=True)
            _print_warning_info(w)  # for debugging
            if cp_settings.get("full_phase_diagram"):
                assert len(cp.entries) == 141
            else:
                assert len(cp.entries) == 69
            self.check_O2_entry(cp, energy_per_atom=-4.947961005)  # consistent across served MP hulls
            self._check_cp_json_roundtrip(cp)

    def test_unknown_host(self):
        """
        Test generating CompetingPhases with a composition that's not on the
        Materials Project database.
        """
        unknown_host_cp_kwargs = {"composition": "Cu2SiSe4", "api_key": api_key}
        for cp_settings in [
            {},
            {"energy_above_hull": 0.0},
            {"full_phase_diagram": True},
        ]:
            kwargs = {**unknown_host_cp_kwargs, **cp_settings}
            print(f"Testing with settings: {kwargs}")
            potcar_spec = not _potcars_available()
            with warnings.catch_warnings(record=True) as w:
                cp = chemical_potentials.CompetingPhases(**kwargs)
                cp.write_kpoint_convergence_files(potcar_spec=potcar_spec)
                cp.write_relaxation_files(potcar_spec=potcar_spec)
                cp.write_singlepoint_files(soc=False, potcar_spec=potcar_spec)
            _print_warning_info(w)  # for debugging
            user_warnings = [x for x in w if x.category is UserWarning]
            assert any(
                "Note that no Materials Project (MP) database entry exists for Cu2SiSe4. Here"
                in str(uw.message)
                for uw in user_warnings
            )
            no_structure_warnings = [
                uw for uw in user_warnings if "no structure is available" in str(uw.message).lower()
            ]
            assert len(no_structure_warnings) == 3  # one per write method
            for uw in no_structure_warnings:
                msg = str(uw.message)
                assert "placeholder" in msg.lower()
                assert "incar" in msg.lower()
                assert "potcar" in msg.lower()
                assert "non-metallic" in msg.lower()
                assert "non-magnetic" in msg.lower()
            bulk_ph = [e for e in cp.entries if e.name == "Cu2SiSe4" and not hasattr(e, "structure")]
            assert len(bulk_ph) == 1
            assert os.path.isdir("CompetingPhases")
            cu2sise4_folder = os.path.join("CompetingPhases", "Cu2SiSe4_NA_EaH_0")
            assert os.path.isdir(cu2sise4_folder)

            def _check_potcar(directory, potcar_spec=potcar_spec):
                """
                Check POTCAR/POTCAR.spec in ``directory`` for Cu, Si, Se.
                """
                if potcar_spec:
                    with open(os.path.join(directory, "POTCAR.spec"), encoding="utf-8") as f:
                        pot_lines = [ln.strip() for ln in f.readlines() if ln.strip()]
                    assert pot_lines == ["Cu", "Si", "Se"]
                else:
                    written_potcar = Potcar.from_file(os.path.join(directory, "POTCAR"))
                    for sym in ("Cu", "Si", "Se"):
                        assert any(
                            potcar_symbol.startswith(sym) for potcar_symbol in written_potcar.symbols
                        )

            # check Relax inputs
            relax_dir = f"{cu2sise4_folder}/Relax"
            assert os.path.isfile(f"{relax_dir}/INCAR")
            if potcar_spec:
                assert not os.path.isfile(f"{relax_dir}/POTCAR")
            with open(f"{relax_dir}/INCAR", encoding="utf-8") as f:
                incar_std_lines = f.readlines()
            assert any(line == "GGA = Pe\n" for line in incar_std_lines)
            assert any(line == "ISIF = 3\n" for line in incar_std_lines)
            assert any(line.strip().startswith("AEXX = 0.25") for line in incar_std_lines)
            _check_potcar(relax_dir)
            assert not os.path.exists(f"{relax_dir}/POSCAR")  # no structure available
            assert not os.path.exists(f"{relax_dir}/KPOINTS")  # no structure available

            # check kpoint_converge inputs; no structure so no k-point meshes (``k*`` subfolders):
            kpt_dir = f"{cu2sise4_folder}/kpoint_converge"
            assert sorted(os.listdir(kpt_dir)) == ["INCAR", "POTCAR.spec" if potcar_spec else "POTCAR"]
            with open(f"{kpt_dir}/INCAR", encoding="utf-8") as f:
                incar_k_lines = f.readlines()
            assert not any(line.startswith("GGA") for line in incar_k_lines)  # VASP default (PBE)
            assert any(line == "NSW = 0\n" for line in incar_k_lines)
            assert any(line == "ISMEAR = 0\n" for line in incar_k_lines)
            _check_potcar(kpt_dir)

            # check SinglePoint inputs for unknown-host placeholder
            sp_dir = f"{cu2sise4_folder}/SinglePoint"
            assert os.path.isfile(f"{sp_dir}/INCAR")
            with open(f"{sp_dir}/INCAR", encoding="utf-8") as f:
                incar_sp_lines = f.readlines()
            assert any(line == "NSW = 0\n" for line in incar_sp_lines)
            assert any(line.strip().startswith("AEXX = 0.25") for line in incar_sp_lines)
            assert not any("ISIF" in line for line in incar_sp_lines)
            # placeholder structure has no (known) k-point mesh, so the default tetrahedron smearing is
            # retained (not reverted as for sparse meshes) and ``KPAR`` is not set:
            assert any(line == "ISMEAR = -5\n" for line in incar_sp_lines)
            for incar_lines in (incar_std_lines, incar_k_lines, incar_sp_lines):
                assert not any(line.startswith("KPAR") for line in incar_lines)
            _check_potcar(sp_dir)
            assert not os.path.exists(f"{sp_dir}/POSCAR")  # no structure
            assert not os.path.exists(f"{sp_dir}/KPOINTS")  # no structure

            assert len(os.listdir("CompetingPhases")) > 0  # other phases still get inputs

            # check all other written phase folders (excluding unknown-host placeholder) have full inputs
            other_phase_folders = [
                os.path.join("CompetingPhases", folder)
                for folder in os.listdir("CompetingPhases")
                if os.path.join("CompetingPhases", folder) != cu2sise4_folder
                and os.path.isdir(os.path.join("CompetingPhases", folder))
            ]
            assert other_phase_folders
            for phase_folder in other_phase_folders:
                # Relax inputs
                phase_relax = os.path.join(phase_folder, "Relax")
                assert os.path.isdir(phase_relax)
                assert os.path.isfile(os.path.join(phase_relax, "INCAR"))
                assert os.path.isfile(os.path.join(phase_relax, "KPOINTS"))
                assert os.path.isfile(os.path.join(phase_relax, "POSCAR"))

                # SinglePoint inputs: POSCARs are not written by default:
                phase_sp = os.path.join(phase_folder, "SinglePoint")
                assert os.path.isdir(phase_sp)
                assert os.path.isfile(os.path.join(phase_sp, "INCAR"))
                assert os.path.isfile(os.path.join(phase_sp, "KPOINTS"))
                assert not os.path.isfile(os.path.join(phase_sp, "POSCAR"))

                # kpoint_converge inputs
                phase_k_dirs = sorted(glob.glob(f"{phase_folder}/kpoint_converge/k*"))
                assert phase_k_dirs
                for k_dir in phase_k_dirs:
                    assert os.path.isfile(os.path.join(k_dir, "INCAR"))
                    assert os.path.isfile(os.path.join(k_dir, "KPOINTS"))
                    assert os.path.isfile(os.path.join(k_dir, "POSCAR"))

            # counts with GNoMe data access (as for the CI API key; see ``test_utils``), which includes the
            # GNoMe Cu3SiSe4 phase on the Cu-Se-Si hull (MP database v2026.09.28; 29/8/26 without access):
            assert "Cu3SiSe4" in [entry.name for entry in cp.entries]
            if kwargs.get("full_phase_diagram"):
                assert len(cp.entries) == 30
            elif kwargs.get("energy_above_hull") == 0.0:
                assert len(cp.entries) == 6
            else:
                assert len(cp.entries) == 23

            # check naming of fake entry
            assert "Cu2SiSe4_NA_EaH_0" in [entry.data["doped_name"] for entry in cp.entries]
            shutil.rmtree("CompetingPhases")  # clean up for next iteration of test

    def test_write_kpoint_convergence_files(self):
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        # potcar spec doesn't need potcars set up for pmg and it still works
        if_present_rm("CompetingPhases")
        dict_sets_no_write = cp.get_kpoint_convergence_sets()
        assert dict_sets_no_write
        assert not os.path.exists("CompetingPhases")
        no_write_key = "CompetingPhases/ZrO2_Pbca_EaH_0.009/kpoint_converge/k2,2,1"
        assert no_write_key in dict_sets_no_write
        no_write_dict_set = dict_sets_no_write[no_write_key]
        assert no_write_dict_set.kpoints.kpts[0] == (2, 2, 1)
        assert no_write_dict_set.potcar_symbols[0] == "Zr_sv"
        assert "GGA" not in no_write_dict_set.incar  # VASP default (PBE) used
        assert no_write_dict_set.incar["NSW"] == 0

        dict_sets = cp.write_kpoint_convergence_files(potcar_spec=True)
        assert dict_sets
        assert all(isinstance(v, DopedDictSet) for v in dict_sets.values())
        assert len(cp.metallic_entries) == 6
        assert cp.metallic_entries[0].data["summary"]["band_gap"] == 0
        assert not cp.nonmetallic_entries[0].data["molecule"]
        # this shouldn't exist - don't need to convergence test for molecules
        assert not os.path.exists("CompetingPhases/O2_Pmmm_EaH_0")

        # test if it writes out the files correctly
        Zro2_EaH_0pt009_folder = "CompetingPhases/ZrO2_Pbca_EaH_0.009/kpoint_converge/k2,2,1/"
        assert os.path.exists(Zro2_EaH_0pt009_folder)
        assert "CompetingPhases/ZrO2_Pbca_EaH_0.009/kpoint_converge/k2,2,1" in dict_sets
        dict_set = dict_sets["CompetingPhases/ZrO2_Pbca_EaH_0.009/kpoint_converge/k2,2,1"]
        assert dict_set.kpoints.kpts[0] == (2, 2, 1)
        assert dict_set.potcar_symbols[0] == "Zr_sv"
        assert "GGA" not in dict_set.incar  # VASP default (PBE) used
        assert dict_set.incar["NSW"] == 0
        with open(f"{Zro2_EaH_0pt009_folder}/KPOINTS", encoding="utf-8") as file:
            contents = file.readlines()
            assert contents[3] == "2 2 1\n"

        with open(f"{Zro2_EaH_0pt009_folder}/POTCAR.spec", encoding="utf-8") as file:
            contents = file.readlines()
            assert contents[0] == "Zr_sv\n"

        with open(f"{Zro2_EaH_0pt009_folder}/INCAR", encoding="utf-8") as file:
            contents = file.readlines()
            assert not any(line.startswith("GGA") for line in contents)  # VASP default (PBE)
            assert any(line == "NSW = 0\n" for line in contents)

        # existing folders should warn and be overwritten with new settings (one ``UserWarning`` per
        # existing folder, plus possible KPAR ``UserWarning``s for Γ-only molecular phases)
        _result, _stdout, w = _run_func_and_capture_stdout_warnings(
            cp.write_kpoint_convergence_files,
            potcar_spec=True,
            user_incar_settings={"NSW": 7, "GGA": "Ps"},
        )
        overwrite_w = [ww for ww in w if "already exists. Overwriting files." in str(ww.message)]
        other_w = [ww for ww in w if ww not in overwrite_w]
        assert len(overwrite_w) > 0
        assert all(issubclass(ww.category, UserWarning) for ww in overwrite_w)
        assert all(
            issubclass(ww.category, UserWarning) and "KPOINTS are Γ-only" in str(ww.message)
            for ww in other_w
        )
        with open(f"{Zro2_EaH_0pt009_folder}/INCAR", encoding="utf-8") as file:
            contents = file.readlines()
            assert any(line == "NSW = 7\n" for line in contents)
            assert not any(line == "NSW = 0\n" for line in contents)

    def test_write_relaxation_files(self):
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        if_present_rm("CompetingPhases")
        dict_sets_no_write = cp.get_relaxation_sets()
        assert len(dict_sets_no_write) == len(cp)  # one per entry
        assert not os.path.exists("CompetingPhases")
        no_write_key = "CompetingPhases/ZrO2_P2_1c_EaH_0/Relax"
        assert no_write_key in dict_sets_no_write
        no_write_dict_set = dict_sets_no_write[no_write_key]
        assert no_write_dict_set.kpoints.kpts[0] == (4, 4, 4)
        assert no_write_dict_set.potcar_symbols == ["Zr_sv", "O"]
        assert no_write_dict_set.incar["AEXX"] == 0.25
        assert no_write_dict_set.incar["ISIF"] == 3
        assert no_write_dict_set.incar["GGA"] == "Pe"

        dict_sets = cp.write_relaxation_files(potcar_spec=True)
        assert len(dict_sets) == len(cp)  # one per entry
        assert all(isinstance(v, DopedDictSet) for v in dict_sets.values())
        assert len(cp.nonmetallic_entries) == 7
        assert len(cp.metallic_entries) == 6
        # metals use Methfessel-Paxton smearing for relaxations (ISMEAR = 2), non-metals Gaussian (0):
        assert sum(ds.incar["ISMEAR"] == 2 for ds in dict_sets.values()) == len(cp.metallic_entries)
        assert len(cp.molecular_entries) == 1
        assert cp.molecular_entries[0].name == "O2"
        assert cp.molecular_entries[0].data["summary"]["total_magnetization"] == 2
        assert cp.molecular_entries[0].data["molecule"]
        assert not cp.nonmetallic_entries[0].data["molecule"]

        ZrO2_EaH_0_std_folder = "CompetingPhases/ZrO2_P2_1c_EaH_0/Relax/"
        assert os.path.exists(ZrO2_EaH_0_std_folder)
        assert "CompetingPhases/ZrO2_P2_1c_EaH_0/Relax" in dict_sets
        dict_set = dict_sets["CompetingPhases/ZrO2_P2_1c_EaH_0/Relax"]
        assert dict_set.kpoints.kpts[0] == (4, 4, 4)
        assert dict_set.potcar_symbols == ["Zr_sv", "O"]
        assert dict_set.incar["AEXX"] == 0.25
        assert dict_set.incar["ISIF"] == 3
        assert dict_set.incar["GGA"] == "Pe"
        with open(f"{ZrO2_EaH_0_std_folder}/KPOINTS", encoding="utf-8") as file:
            contents = file.readlines()
            assert "KPOINTS from doped, with reciprocal_density = 64.0/Å" in contents[0]
            assert contents[3] == "4 4 4\n"

        with open(f"{ZrO2_EaH_0_std_folder}/POTCAR.spec", encoding="utf-8") as file:
            contents = file.readlines()
            assert contents == ["Zr_sv\n", "O"]

        with open(f"{ZrO2_EaH_0_std_folder}/INCAR", encoding="utf-8") as file:
            contents = file.readlines()
            assert all(x in contents for x in ["AEXX = 0.25\n", "ISIF = 3\n", "GGA = Pe\n"])

        O2_EaH_0_std_folder = "CompetingPhases/O2_mmm_EaH_0/Relax"
        assert os.path.exists(O2_EaH_0_std_folder)
        o2_dict_set = dict_sets["CompetingPhases/O2_mmm_EaH_0/Relax"]
        assert o2_dict_set.kpoints.kpts[0] == (1, 1, 1)
        with open(f"{O2_EaH_0_std_folder}/KPOINTS", encoding="utf-8") as file:
            contents = file.readlines()
            assert contents[3] == "1 1 1\n"

        struct = Structure.from_file(f"{O2_EaH_0_std_folder}/POSCAR")
        assert np.isclose(struct.sites[0].frac_coords, [0.49983339, 0.5, 0.50016672]).all()
        assert np.isclose(struct.sites[1].frac_coords, [0.49983339, 0.5, 0.5405135]).all()
        assert struct == o2_dict_set.poscar.structure

        # existing folders should warn and be overwritten with new settings (one ``UserWarning`` per
        # existing folder, plus possible KPAR ``UserWarning``s for Γ-only molecular phases)
        _result, _stdout, w = _run_func_and_capture_stdout_warnings(
            cp.write_relaxation_files, potcar_spec=True, user_incar_settings={"ISIF": 2}
        )
        overwrite_w = [ww for ww in w if "already exists. Overwriting files." in str(ww.message)]
        other_w = [ww for ww in w if ww not in overwrite_w]
        assert len(overwrite_w) > 0
        assert all(issubclass(ww.category, UserWarning) for ww in overwrite_w)
        assert all(
            issubclass(ww.category, UserWarning) and "KPOINTS are Γ-only" in str(ww.message)
            for ww in other_w
        )
        with open(f"{ZrO2_EaH_0_std_folder}/INCAR", encoding="utf-8") as file:
            contents = file.readlines()
            assert "ISIF = 2\n" in contents
            assert "ISIF = 3\n" not in contents

    def test_custom_output_path(self):
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        custom_dir = "CustomOutputDir"

        conv_sets = cp.write_kpoint_convergence_files(potcar_spec=True, output_path=custom_dir)
        assert conv_sets
        assert not os.path.exists("CompetingPhases")
        assert all(key.startswith(f"{custom_dir}/") for key in conv_sets)
        sample_key = next(iter(conv_sets))
        assert os.path.exists(sample_key)
        assert os.path.isfile(os.path.join(sample_key, "INCAR"))
        if_present_rm(custom_dir)

        std_sets = cp.write_relaxation_files(potcar_spec=True, output_path=custom_dir)
        assert std_sets
        assert not os.path.exists("CompetingPhases")
        assert all(key.startswith(f"{custom_dir}/") for key in std_sets)
        sample_key = next(iter(std_sets))
        assert os.path.exists(sample_key)
        assert os.path.isfile(os.path.join(sample_key, "INCAR"))
        if_present_rm(custom_dir)

        sp_sets = cp.write_singlepoint_files(soc=False, potcar_spec=True, output_path=custom_dir)
        assert sp_sets
        assert not os.path.exists("CompetingPhases")
        assert all(key.startswith(f"{custom_dir}/") for key in sp_sets)
        sample_key = next(iter(sp_sets))
        assert os.path.exists(sample_key)
        assert os.path.isfile(os.path.join(sample_key, "INCAR"))

    @pytest.mark.filterwarnings("always::DeprecationWarning")  # deliberate deprecated-API test
    def test_deprecated_convergence_setup(self):
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        if_present_rm("CompetingPhases")
        dict_sets, _stdout, w = _run_func_and_capture_stdout_warnings(
            cp.convergence_setup, potcar_spec=True
        )
        assert len(w) == 1
        assert issubclass(w[0].category, DeprecationWarning)
        assert "convergence_setup" in str(w[0].message)
        assert "deprecated" in str(w[0].message)
        assert dict_sets
        assert os.path.exists("CompetingPhases")

    @pytest.mark.filterwarnings("always::DeprecationWarning")  # deliberate deprecated-API test
    def test_deprecated_vasp_std_setup(self):
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        if_present_rm("CompetingPhases")
        dict_sets, _stdout, w = _run_func_and_capture_stdout_warnings(cp.vasp_std_setup, potcar_spec=True)
        deprecation_w = [ww for ww in w if issubclass(ww.category, DeprecationWarning)]
        other_w = [ww for ww in w if ww not in deprecation_w]
        assert len(deprecation_w) == 1
        assert "vasp_std_setup" in str(deprecation_w[0].message)
        assert "deprecated" in str(deprecation_w[0].message)
        # only other possible warning is the Γ-only KPAR warning for the O2 molecule
        assert all(
            issubclass(ww.category, UserWarning) and "KPOINTS are Γ-only" in str(ww.message)
            for ww in other_w
        )
        assert dict_sets
        assert os.path.exists("CompetingPhases")

    def test_get_kpoint_convergence_sets(self):
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        dict_sets = cp.get_kpoint_convergence_sets()
        assert dict_sets
        assert all(isinstance(v, DopedDictSet) for v in dict_sets.values())
        assert not os.path.exists("CompetingPhases")

    def test_get_relaxation_sets(self):
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        dict_sets = cp.get_relaxation_sets()
        assert dict_sets
        assert len(dict_sets) == len(cp)
        assert all(isinstance(v, DopedDictSet) for v in dict_sets.values())
        assert not os.path.exists("CompetingPhases")

    def test_magnetic_competing_phases(self):
        # magnetism-aware primitive cells and spin settings, with real (noisy) Materials Project magmoms;
        # FeO has antiferromagnetic polymorphs with magnetic cells larger than their structural primitives
        cp = chemical_potentials.CompetingPhases("FeO", api_key=api_key)
        dict_sets = cp.get_relaxation_sets()
        afm_supercells = {}  # name: structure
        for entry in cp.entries:
            folder = chemical_potentials._get_competing_phase_folder_name(entry)
            dict_set = dict_sets[f"CompetingPhases/{folder}/Relax"]
            structure, incar = dict_set.structure, dict_set.incar
            if entry.data.get("molecule"):  # O2 molecule-in-a-box unchanged
                assert structure == entry.structure
                assert incar["ISPIN"] == 2
                assert incar["NUPDOWN"] == 2
                continue

            assert all(40 < angle < 140 for angle in structure.lattice.angles)  # (Niggli-reduced if not)
            if not any(magmoms := structure.site_properties.get("magmom", [])):
                continue
            assert incar["ISPIN"] == 2
            assert incar["MAGMOM"] == magmoms  # (cleaned) site moments
            mag_per_fu = entry.data["summary"]["total_magnetization_normalized_formula_units"]
            if entry.data["summary"]["band_gap"] > 0 and mag_per_fu > 0.5:  # magnetic non-metal
                # NUPDOWN from MP magnetization (consistent with site moments), for the calculation cell:
                n_fu = structure.composition.get_reduced_composition_and_factor()[1]
                assert incar["NUPDOWN"] == round(mag_per_fu * n_fu)
            if len(structure) > len(get_primitive_structure(entry.structure)):
                assert min(magmoms) < 0 < max(magmoms)  # antiferromagnetic ordering retained
                afm_supercells.setdefault(entry.name, structure)

        assert "FeO" in afm_supercells
        fe_dict_set = dict_sets["CompetingPhases/Fe_Im-3m_EaH_0/Relax"]  # bcc Fe, 2-atom cell on MP
        assert len(fe_dict_set.structure) == 1
        assert "NUPDOWN" not in fe_dict_set.incar  # metal

        # host Structure input; magnetic ordering retained if ``magmom``s are given, otherwise a warning:
        afm_feo = afm_supercells["FeO"]
        for host in [afm_feo, Structure(afm_feo.lattice, afm_feo.species, afm_feo.frac_coords)]:
            host_cp, _stdout, w = _run_func_and_capture_stdout_warnings(
                chemical_potentials.CompetingPhases, host, api_key=api_key
            )
            magmom_warnings = [warning for warning in w if "has no ``magmom``" in str(warning.message)]
            assert len(magmom_warnings) == ("magmom" not in host.site_properties)
            if "magmom" in host.site_properties:
                host_entry = next(entry for entry in host_cp.entries if entry.name == "FeO")
                folder = chemical_potentials._get_competing_phase_folder_name(host_entry)
                host_dict_set = host_cp.get_relaxation_sets()[f"CompetingPhases/{folder}/Relax"]
                assert len(host_dict_set.structure) == len(afm_feo)
                assert host_dict_set.incar["ISPIN"] == 2
                assert sorted(host_dict_set.incar["MAGMOM"]) == sorted(afm_feo.site_properties["magmom"])

    def test_r2SCAN_magnetic_competing_phases(self):
        # (older) Materials Project r2SCAN structures lack ``magmom``s, which are then taken from their
        # calculation task docs; e.g. AFM CoO (r2SCAN in the mixed thermo data):
        cp = chemical_potentials.CompetingPhases("CoO", api_key=api_key)
        r2SCAN_entries = [
            entry
            for entry in cp.entries
            if entry.parameters.get("run_type") == "r2SCAN" and not entry.data.get("molecule")
        ]
        assert r2SCAN_entries
        assert all("magmom" in entry.structure.site_properties for entry in r2SCAN_entries)
        host_entry = next(entry for entry in cp.entries if entry.name == "CoO")  # lowest energy
        assert host_entry.parameters["run_type"] == "r2SCAN"
        assert host_entry.data["magnetic_orderings"] == {"r2SCAN": "AFM/FiM", "GGA+U": "AFM/FiM"}
        folder = chemical_potentials._get_competing_phase_folder_name(host_entry)
        host_incar = cp.get_relaxation_sets()[f"CompetingPhases/{folder}/Relax"].incar
        assert host_incar["ISPIN"] == 2
        assert min(host_incar["MAGMOM"]) < -2 < 2 < max(host_incar["MAGMOM"])  # AFM ordering retained

        # warning when the MP r2SCAN and GGA(+U) orderings differ, e.g. NiO (FM r2SCAN, AFM GGA+U):
        nio_cp, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.CompetingPhases, "NiO", api_key=api_key
        )
        nio_ordering_info = "NiO_Fm-3m_EaH_0 (mp-19009; r2SCAN: FM, GGA+U: AFM/FiM)"
        assert any(nio_ordering_info in str(warning.message) for warning in w)

        # and likewise for a host Structure without ``magmom``s (for which the MP spin settings are then
        # used), along with the host ``magmom`` warning:
        nio = next(entry.structure for entry in nio_cp.entries if entry.name == "NiO")
        _cp, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.CompetingPhases,
            Structure(nio.lattice, nio.species, nio.frac_coords),
            api_key=api_key,
        )
        assert any(nio_ordering_info in str(warning.message) for warning in w)
        assert any("has no ``magmom``" in str(warning.message) for warning in w)

        # the r2SCAN ordering is recorded on its own for materials with no MP GGA(+U) calculation:
        vo2_entry = chemical_potentials.get_entries("mp-2739064", api_key=api_key)[0]
        assert vo2_entry.data["magnetic_orderings"]["r2SCAN"] == "FM"

    def test_get_singlepoint_sets(self):
        r"""
        Test ``get_singlepoint_sets`` returns correct ``DopedDictSet``\s
        without writing files.
        """
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        # ZrO2 has Zr (Z=40), so SOC defaults to True
        dict_sets = cp.get_singlepoint_sets()
        assert dict_sets
        assert len(dict_sets) == len(cp)
        assert all(isinstance(v, DopedDictSet) for v in dict_sets.values())
        assert not os.path.exists("CompetingPhases")

        # check SOC defaults on for ZrO2 (Zr Z=40 >= 31):
        assert all("SinglePoint" in key for key in dict_sets)
        sample_key = "CompetingPhases/ZrO2_P2_1c_EaH_0/SinglePoint"
        assert sample_key in dict_sets
        ds = dict_sets[sample_key]
        assert ds.incar["LSORBIT"] is True
        assert ds.incar["NSW"] == 0
        assert "IBRION" not in ds.incar  # removed by pymatgen when NSW=0
        assert "EDIFFG" not in ds.incar  # removed (None value)
        assert "POTIM" not in ds.incar  # removed (None value)
        assert "ISIF" not in ds.incar  # not a relaxation
        assert ds.incar["AEXX"] == 0.25  # HSE06 by default

        # explicitly disable SOC -> no LSORBIT
        dict_sets_no_soc = cp.get_singlepoint_sets(soc=False)
        assert all("SinglePoint" in key for key in dict_sets_no_soc)
        sample_ds = dict_sets_no_soc["CompetingPhases/ZrO2_P2_1c_EaH_0/SinglePoint"]
        assert "LSORBIT" not in sample_ds.incar
        assert sample_ds.incar["NSW"] == 0

        # explicitly enable SOC
        dict_sets_soc = cp.get_singlepoint_sets(soc=True)
        assert all("SinglePoint" in key for key in dict_sets_soc)
        for ds in dict_sets_soc.values():
            assert ds.incar["LSORBIT"] is True

    def test_user_ediff_settings(self):
        """
        A user ``EDIFF`` or ``EDIFF_PER_ATOM`` setting should replace the
        default ``EDIFF``/``EDIFF_PER_ATOM`` for the convergence, relaxation
        and singlepoint sets (previously a user ``EDIFF`` was ignored for the
        convergence sets, and a user ``EDIFF_PER_ATOM`` gave spurious warnings
        for singlepoints), with ``EDIFF`` used if both are set (as in
        ``pymatgen``), with a warning (once).
        """
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        for get_sets in [cp.get_kpoint_convergence_sets, cp.get_relaxation_sets, cp.get_singlepoint_sets]:
            for user_incar_settings in [{"EDIFF": 1e-7}, {"EDIFF_PER_ATOM": 1e-7}]:
                with warnings.catch_warnings(record=True) as w:
                    dict_sets = get_sets(user_incar_settings=user_incar_settings)
                    for dict_set in dict_sets.values():
                        expected_ediff = (  # scaled EDIFF_PER_ATOM rounded to 1 significant figure
                            user_incar_settings.get("EDIFF")
                            or float(f"{1e-7 * len(dict_set.structure):.1g}")
                        )
                        assert dict_set.incar["EDIFF"] == expected_ediff
                assert not any("EDIFF" in str(warning.message) for warning in w)

            warn_once.cache_clear()  # warned once per process
            with warnings.catch_warnings(record=True) as w:
                dict_sets = get_sets(user_incar_settings={"EDIFF": 1e-7, "EDIFF_PER_ATOM": 1e-6})
                assert all(dict_set.incar["EDIFF"] == 1e-7 for dict_set in dict_sets.values())
            assert sum("EDIFF_PER_ATOM and EDIFF both" in str(warning.message) for warning in w) == 1

    def test_user_kspacing_ismear_lhfcalc_sets(self):
        """
        A user ``KSPACING`` setting should be used in place of
        ``kpoints_(non)metals`` for the relaxation and singlepoint sets (except
        for the Γ-only molecules; previously ignored), and be ignored with a
        warning for the k-point convergence sets.

        Tetrahedron smearing should
        be reverted to 2 (metals) or 0 (otherwise) for k-point meshes too
        sparse for it (< 4 k-points), including for the convergence sets
        (previously reverted to 0 for all by ``pymatgen``), and string
        ``LHFCALC`` values should be parsed as in ``VASP`` (e.g. ``.FALSE.``).
        """
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        for get_sets in [cp.get_relaxation_sets, cp.get_singlepoint_sets]:
            for name, dict_set in get_sets(user_incar_settings={"KSPACING": 0.3}).items():
                if "O2_mmm" in name:  # molecule-in-a-box, Γ-only
                    assert dict_set.kpoints.kpts == [(1, 1, 1)]
                    assert "KSPACING" not in dict_set.incar
                else:
                    assert dict_set.kpoints is None  # mesh generated by ``VASP`` from ``KSPACING``
                    assert dict_set.incar["KSPACING"] == 0.3

        get_folder_name = chemical_potentials._get_competing_phase_folder_name
        metal_folders = [f"/{get_folder_name(entry)}/" for entry in cp.metallic_entries]
        with warnings.catch_warnings(record=True) as w:
            dict_sets = cp.get_kpoint_convergence_sets(  # sparse to dense meshes, for all ISMEAR cases
                kpoints_metals=(0.1, 100.0, 5.0),
                kpoints_nonmetals=(0.1, 50.0, 5.0),
                user_incar_settings={"KSPACING": 0.3, "ISMEAR": "-5"},
            )
            ismears = {}
            for name, dict_set in dict_sets.items():
                assert "KSPACING" not in dict_set.incar
                is_metal = any(folder in name for folder in metal_folders)
                ismears[name] = dict_set.incar["ISMEAR"]
                if np.prod(dict_set.kpoints.kpts[0]) < 4:
                    assert ismears[name] == (2 if is_metal else 0)
                else:
                    assert ismears[name] == -5
        assert set(ismears.values()) == {-5, 0, 2}  # all cases tested
        assert any("KSPACING in user_incar_settings is ignored for k-point" in str(i.message) for i in w)
        assert not any("tetrahedron" in str(i.message) for i in w)  # no ``pymatgen`` ISMEAR = 0 revert

        for dict_set in cp.get_relaxation_sets(user_incar_settings={"LHFCALC": ".FALSE."}).values():
            assert dict_set.incar["LHFCALC"] is False
            assert "HFSCREEN" not in dict_set.incar

        # convergence sets are GGA by default, with the hybrid DFT (HSE06) defaults added if ``LHFCALC``
        # is set, user settings taking precedence:
        for user_incar_settings, hfscreen in [
            ({}, None),
            ({"LHFCALC": True}, 0.2),
            ({"LHFCALC": ".TRUE.", "HFSCREEN": 0.3}, 0.3),
        ]:
            dict_sets = cp.get_kpoint_convergence_sets(user_incar_settings=user_incar_settings)
            for dict_set in dict_sets.values():
                assert dict_set.incar.get("HFSCREEN") == hfscreen
                assert dict_set.incar.get("LHFCALC") == (True if hfscreen else None)
                assert dict_set.incar.get("AEXX") == (0.25 if hfscreen else None)

    def test_kspacing_rewrite_removes_stale_kpoints(self):
        """
        Re-writing input files with ``KSPACING`` into existing folders should
        remove stale ``KPOINTS`` files, which ``VASP`` would otherwise use in
        place of ``KSPACING``.
        """
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0, api_key=api_key)
        cp.write_relaxation_files(potcar_spec=True)
        assert len(glob.glob("CompetingPhases/*/Relax/KPOINTS")) == len(cp)
        with warnings.catch_warnings(record=True) as w:
            cp.write_relaxation_files(potcar_spec=True, user_incar_settings={"KSPACING": 0.3})
        assert any("already exists. Overwriting files." in str(warning.message) for warning in w)
        remaining_kpoints = glob.glob("CompetingPhases/*/Relax/KPOINTS")
        assert len(remaining_kpoints) == 1  # only the Γ-only molecule KPOINTS remains
        assert "O2_mmm_EaH_0" in remaining_kpoints[0]

    def test_write_singlepoint_files(self):
        """
        Test ``write_singlepoint_files`` generates correct input files.
        """
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        if_present_rm("CompetingPhases")

        # ZrO2 defaults to SOC (Zr Z=40)
        dict_sets = cp.write_singlepoint_files(potcar_spec=True)
        assert len(dict_sets) == len(cp)
        assert all(isinstance(v, DopedDictSet) for v in dict_sets.values())

        ZrO2_soc_folder = "CompetingPhases/ZrO2_P2_1c_EaH_0/SinglePoint/"
        assert os.path.exists(ZrO2_soc_folder)
        dict_set = dict_sets["CompetingPhases/ZrO2_P2_1c_EaH_0/SinglePoint"]
        assert dict_set.incar["LSORBIT"] is True
        assert dict_set.incar["NSW"] == 0
        assert dict_set.incar["ISMEAR"] == -5  # tetrahedron smearing for single-point energies
        # all solid phases use tetrahedron smearing; molecules are Γ-only so revert to ISMEAR = 0:
        assert sum(ds.incar["ISMEAR"] == -5 for ds in dict_sets.values()) == len(cp) - len(
            cp.molecular_entries
        )
        assert dict_sets["CompetingPhases/O2_mmm_EaH_0/SinglePoint"].incar["ISMEAR"] == 0

        # k-mesh too sparse for tetrahedron smearing -> Methfessel-Paxton for metals, Gaussian otherwise
        # (handled before ``pymatgen``'s blanket ISMEAR = 0 revert, so no warning):
        sparse_sets, _stdout, w = _run_func_and_capture_stdout_warnings(
            cp.get_singlepoint_sets, kpoints_metals=0.1, kpoints_nonmetals=0.1
        )
        assert sum(ds.incar["ISMEAR"] == 2 for ds in sparse_sets.values()) == len(cp.metallic_entries)
        assert not any(ds.incar["ISMEAR"] == -5 for ds in sparse_sets.values())
        assert not any("tetrahedron" in str(ww.message) for ww in w)

        with open(f"{ZrO2_soc_folder}/INCAR", encoding="utf-8") as file:
            contents = file.readlines()
            assert any("NSW = 0" in line for line in contents)
            assert any("LSORBIT = True" in line for line in contents)
            assert any("AEXX = 0.25" in line for line in contents)
            assert not any("ISIF" in line for line in contents)  # not a relaxation
            assert not any("EDIFFG" in line for line in contents)  # removed
            assert not any("POTIM" in line for line in contents)  # removed

        with open(f"{ZrO2_soc_folder}/POTCAR.spec", encoding="utf-8") as file:
            contents = file.readlines()
            assert contents == ["Zr_sv\n", "O"]

        # POSCAR is not written by default (single-point calcs use user-supplied relaxed structures)
        assert not os.path.exists(f"{ZrO2_soc_folder}/POSCAR")
        # KPOINTS is still written by default
        assert os.path.exists(f"{ZrO2_soc_folder}/KPOINTS")

        # molecule entry should have KPAR=1 and gamma-only kpoints
        O2_soc_folder = "CompetingPhases/O2_mmm_EaH_0/SinglePoint"
        assert os.path.exists(O2_soc_folder)
        o2_dict_set = dict_sets["CompetingPhases/O2_mmm_EaH_0/SinglePoint"]
        assert o2_dict_set.kpoints.kpts[0] == (1, 1, 1)
        assert o2_dict_set.incar["KPAR"] == 1
        assert not os.path.exists(f"{O2_soc_folder}/POSCAR")

        # test without SOC
        if_present_rm("CompetingPhases")
        _dict_sets_no_soc = cp.write_singlepoint_files(soc=False, potcar_spec=True)
        ZrO2_sp_folder = "CompetingPhases/ZrO2_P2_1c_EaH_0/SinglePoint/"
        assert os.path.exists(ZrO2_sp_folder)
        with open(f"{ZrO2_sp_folder}/INCAR", encoding="utf-8") as file:
            contents = file.readlines()
            assert any("NSW = 0" in line for line in contents)
            assert not any("LSORBIT" in line for line in contents)
        assert not os.path.exists(f"{ZrO2_sp_folder}/POSCAR")  # no POSCAR by default

        # overwrite warning (one ``UserWarning`` per existing folder, plus possible KPAR
        # ``UserWarning``s for Γ-only molecular phases)
        _result, _stdout, w = _run_func_and_capture_stdout_warnings(
            cp.write_singlepoint_files, soc=False, potcar_spec=True
        )
        overwrite_w = [ww for ww in w if "already exists. Overwriting files." in str(ww.message)]
        other_w = [ww for ww in w if ww not in overwrite_w]
        assert len(overwrite_w) > 0
        assert all(issubclass(ww.category, UserWarning) for ww in overwrite_w)
        assert all(
            issubclass(ww.category, UserWarning) and "KPOINTS are Γ-only" in str(ww.message)
            for ww in other_w
        )

        # user_incar_settings override
        if_present_rm("CompetingPhases")
        dict_sets_custom = cp.write_singlepoint_files(
            soc=False, potcar_spec=True, user_incar_settings={"ALGO": "Normal"}
        )
        ds_custom = dict_sets_custom["CompetingPhases/ZrO2_P2_1c_EaH_0/SinglePoint"]
        assert ds_custom.incar["ALGO"] == "Normal"
        assert ds_custom.incar["NSW"] == 0  # singlepoint settings still applied

        # ``positions=True`` explicitly writes POSCAR files
        if_present_rm("CompetingPhases")
        cp.write_singlepoint_files(soc=False, potcar_spec=True, positions=True)
        assert os.path.isfile(f"{ZrO2_sp_folder}/POSCAR")
        assert os.path.isfile(f"{ZrO2_sp_folder}/INCAR")
        assert os.path.isfile(f"{ZrO2_sp_folder}/KPOINTS")

    def test_singlepoint_custom_output_path(self):
        """
        Test ``write_singlepoint_files`` with custom ``output_path``.
        """
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        custom_dir = "CustomOutputDir"
        if_present_rm(custom_dir)

        sp_sets = cp.write_singlepoint_files(soc=False, potcar_spec=True, output_path=custom_dir)
        assert sp_sets
        assert not os.path.exists("CompetingPhases")
        assert all(key.startswith(f"{custom_dir}/") for key in sp_sets)
        sample_key = next(iter(sp_sets))
        assert os.path.exists(sample_key)
        assert os.path.isfile(os.path.join(sample_key, "INCAR"))

    def test_subfolder_parameter(self):
        """
        Test subfolder parameter for relaxation and singlepoint methods.
        """
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)

        # relaxation: default subfolder is Relax
        relax_sets = cp.get_relaxation_sets()
        assert all("Relax" in key for key in relax_sets)

        # relaxation: custom subfolder
        relax_sets_custom = cp.get_relaxation_sets(subfolder="my_relax")
        assert all("my_relax" in key for key in relax_sets_custom)
        assert all("Relax" not in key for key in relax_sets_custom)

        # write_relaxation_files: custom subfolder
        if_present_rm("CompetingPhases")
        cp.write_relaxation_files(potcar_spec=True, subfolder="relax_v2")
        assert os.path.isdir("CompetingPhases/ZrO2_P2_1c_EaH_0/relax_v2")
        assert os.path.isfile("CompetingPhases/ZrO2_P2_1c_EaH_0/relax_v2/INCAR")

        # singlepoint: custom subfolder overrides default (SinglePoint)
        sp_sets = cp.get_singlepoint_sets(subfolder="my_sp")
        assert all("my_sp" in key for key in sp_sets)
        assert all("SinglePoint" not in key for key in sp_sets)

        # write_singlepoint_files: custom subfolder
        if_present_rm("CompetingPhases")
        cp.write_singlepoint_files(soc=False, potcar_spec=True, subfolder="sp_custom")
        assert os.path.isdir("CompetingPhases/ZrO2_P2_1c_EaH_0/sp_custom")
        assert os.path.isfile("CompetingPhases/ZrO2_P2_1c_EaH_0/sp_custom/INCAR")
        if_present_rm("CompetingPhases")

    def test_warnings_output(self):
        """
        Test warning/print outputs from ``CompetingPhases`` generation and
        input-file methods.
        """
        if_present_rm("CompetingPhases")
        cp, stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.CompetingPhases, "ZrO2", energy_above_hull=0.03, api_key=api_key
        )
        assert not stdout
        # only ``mp-api`` notices and the ``doped`` many-polymorphs info warning (7 ZrO2 entries on the
        # mixed hull within EaH = 0.03 eV/atom) are emitted:
        assert all(
            issubclass(warning.category, MPRestWarning)
            or "have more than 5 entries to consider" in str(warning.message)
            for warning in w
        )

        # SOC auto-detection prints info message (ZrO2 has Zr Z=40 >= 31)
        _result, stdout, w = _run_func_and_capture_stdout_warnings(cp.get_singlepoint_sets)
        assert "Spin-orbit coupling (SOC) is being used by default" in stdout
        assert "Z >= 31" in stdout
        assert not w

        # no SOC message when soc is explicitly set
        _result, stdout, w = _run_func_and_capture_stdout_warnings(cp.get_singlepoint_sets, soc=True)
        assert "Spin-orbit coupling (SOC) is being used by default" not in stdout
        assert not w
        _result, stdout, w = _run_func_and_capture_stdout_warnings(cp.get_singlepoint_sets, soc=False)
        assert "Spin-orbit coupling (SOC) is being used by default" not in stdout
        assert not w

        # overwrite warning from write_relaxation_files
        _result, stdout, w = _run_func_and_capture_stdout_warnings(
            cp.write_relaxation_files, potcar_spec=True
        )
        assert not w
        _result, stdout, w = _run_func_and_capture_stdout_warnings(
            cp.write_relaxation_files, potcar_spec=True
        )
        assert len(w) == len(cp)  # warning for each overwritten folder
        assert any(
            "already exists. Overwriting files." in str(warning.message)
            for warning in w
            if warning.category is UserWarning
        )

        # overwrite warning from write_singlepoint_files
        if_present_rm("CompetingPhases")
        _result, stdout, w = _run_func_and_capture_stdout_warnings(
            cp.write_singlepoint_files, potcar_spec=True
        )
        assert not w
        _result, stdout, w = _run_func_and_capture_stdout_warnings(
            cp.write_singlepoint_files, potcar_spec=True
        )
        assert len(w) == len(cp)  # warning for each overwritten folder
        assert any(
            "already exists. Overwriting files." in str(warning.message)
            for warning in w
            if warning.category is UserWarning
        )
        if_present_rm("CompetingPhases")

    def test_default_soc(self):
        """
        Test SOC default logic based on atomic numbers.
        """
        # ZrO2: Zr Z=40 >= 31, SOC should default True
        cp_heavy = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        dict_sets = cp_heavy.get_singlepoint_sets()
        assert all(ds.incar["LSORBIT"] is True for ds in dict_sets.values())

        # MgO: Mg Z=12, O Z=8, both < 31, SOC should default False
        cp_light = chemical_potentials.CompetingPhases("MgO", energy_above_hull=0, api_key=api_key)
        dict_sets = cp_light.get_singlepoint_sets()
        assert all("SinglePoint" in key for key in dict_sets)
        for ds in dict_sets.values():
            assert "LSORBIT" not in ds.incar

    def test_api_keys_errors(self):
        expected_error_substr = "is not a valid Materials Project API key"
        with pytest.raises(ValueError) as e:
            chemical_potentials.CompetingPhases(
                "ZrO2",
                api_key="test",
            )
        assert expected_error_substr in str(e.value)

        with pytest.raises(ValueError) as e:
            chemical_potentials.CompetingPhases(
                "ZrO2",
                api_key="legacy_key_16_ch",  # legacy API key (16 chars, not 32)
            )
        assert expected_error_substr in str(e.value)
        assert "``api_key='lega...'``" in str(e.value)  # (private) API key not printed in full

    def test_structure_input(self):
        for struct, name in [
            (self.cdte, "CdTe_F-43m_EaH_0"),
            (self.cdte * 2, "CdTe_F-43m_EaH_0"),  # supercell
            (self.na2fepo4f, "Na2FePO4F_Pbcn_EaH_0.17"),
            (self.cu2sise4, "Cu2SiSe4_P1_EaH_0"),
        ]:
            with warnings.catch_warnings(record=True) as w:
                cp = chemical_potentials.CompetingPhases(
                    struct.composition.reduced_formula, api_key=api_key
                )
            with warnings.catch_warnings(record=True) as w2:  # ensure duplicate warnings not ignored
                cp_struct_input = chemical_potentials.CompetingPhases(struct, api_key=api_key)

            _check_structure_input(cp, cp_struct_input, struct, name, w + w2, api_key)

        # host structure matching an MP polymorph outside the ``energy_above_hull`` window (0.05 eV/atom by
        # default) is matched to that entry, rather than taking the data of the lowest energy host entry:
        zro2_entries = [
            entry
            for entry in chemical_potentials.get_entries_in_chemsys(["Zr", "O"], api_key=api_key)
            if entry.name == "ZrO2" and entry.data["energy_above_hull"] > 0.05
        ]
        target = min(zro2_entries, key=lambda entry: entry.data["energy_above_hull"])
        cp = chemical_potentials.CompetingPhases(target.structure.copy(), api_key=api_key)
        host_entries = [entry for entry in cp.entries if entry.name == "ZrO2"]
        assert len(host_entries) == 1
        assert host_entries[0].data["material_id"] == target.data["material_id"]
        assert host_entries[0].data["energy_above_hull"] == target.data["energy_above_hull"] > 0.05
        assert "_EaH_0." in host_entries[0].data["doped_name"]

        # non-collinear ``magmom``s (ignored, as the magnetic ordering is unknown), for a host not on MP:
        vector_magmoms = [[0, 0, 1.0]] * len(self.cu2sise4)
        cp = chemical_potentials.CompetingPhases(
            self.cu2sise4.copy(site_properties={"magmom": vector_magmoms}), api_key=api_key
        )
        host_entry = next(entry for entry in cp.entries if entry.name == "Cu2SiSe4")
        folder = chemical_potentials._get_competing_phase_folder_name(host_entry)
        assert "MAGMOM" not in cp.get_relaxation_sets()[f"CompetingPhases/{folder}/Relax"].incar

        # oxidation-state-decorated host structure not on MP (previously failed in ``get_hull_energy``):
        cu2sise4_oxi = self.cu2sise4.copy()
        cu2sise4_oxi.add_oxidation_state_by_element({"Cu": 1, "Si": 4, "Se": -1.5})
        cp = chemical_potentials.CompetingPhases(cu2sise4_oxi, api_key=api_key)
        assert cp.composition == self.cu2sise4.composition  # oxidation states removed
        assert "Cu2SiSe4_P1_EaH_0" in [entry.data["doped_name"] for entry in cp.entries]

    def test_init_get_entries_kwargs_passthrough(self):
        """
        Extra ``**kwargs`` to ``CompetingPhases`` should be forwarded to the
        ``get_entries_in_chemsys`` / ``get_entries`` helpers (and onto the
        underlying ``MPRester`` query).

        Here we use ``additional_criteria={"thermo_types": ["GGA_GGA+U"]}`` to
        restrict the MP query to GGA/GGA+U thermo entries, and verify that the
        resulting entries differ from the default (GGA/GGA+U/R2SCAN) query.
        """
        cp_default = chemical_potentials.CompetingPhases(  # GGA/GGA+U/R2SCAN
            "ZrO2", energy_above_hull=0.03, api_key=api_key
        )
        cp_gga = chemical_potentials.CompetingPhases(
            "ZrO2",
            energy_above_hull=0.03,
            api_key=api_key,
            additional_criteria={"thermo_types": ["GGA_GGA+U"]},  # GGA/GGA+U only
        )
        assert cp_gga._get_entries_kwargs == {"additional_criteria": {"thermo_types": ["GGA_GGA+U"]}}
        assert len(cp_default) == 14
        assert len(cp_gga) == 13  # different set of ZrO2 polymorphs within 0.03 eV/atom of the GGA hull

        def _stable_ids(cp, name):
            return [
                str(e.entry_id) for e in cp.entries if e.name == name and e.data["energy_above_hull"] == 0
            ]

        for cp in (cp_default, cp_gga):  # same stable phases on both hulls (Zr4O doesn't border ZrO2):
            stable = [entry.name for entry in cp.entries if entry.data["energy_above_hull"] == 0]
            assert sorted(stable) == ["O2", "Zr", "Zr3O", "ZrO2"]
        # but different stable Zr3O polymorphs (and GGA vs r2SCAN entries) on the two hulls:
        assert _stable_ids(cp_default, "Zr3O") == ["mp-14024-r2SCAN"]
        assert _stable_ids(cp_gga, "Zr3O") == ["mp-561418-GGA"]

        # all GGA-query entries come from GGA/GGA+U thermo docs, while the (fully r2SCAN-covered) Zr-O
        # mixed hull is served with r2SCAN-anchored entries -- so the entry sources clearly differ,
        # confirming the criteria passthrough:
        assert all(
            str(entry.entry_id).lower().endswith(("gga", "gga+u"))
            for entry in cp_gga.entries
            if not entry.data.get("molecule")
        )
        assert all(
            str(entry.entry_id).lower().endswith("r2scan")
            for entry in cp_default.entries
            if not entry.data.get("molecule")
        )

    def test_init_additional_criteria_filtering(self):
        """
        Under the (default) mixed thermo type, ``additional_criteria`` beyond
        ``thermo_types`` are applied by ``mp-api`` (>= 0.47) as a post-hoc (MP-
        side) filter on the common-energy-scale chemical system entries.
        """
        with warnings.catch_warnings(record=True) as w:
            entries = chemical_potentials.get_entries_in_chemsys(
                "Zr-O", api_key=api_key, additional_criteria={"is_stable": True}
            )
        assert not [warning for warning in w if not issubclass(warning.category, MPRestWarning)]
        assert sorted(entry.name for entry in entries) == ["O2", "Zr", "Zr3O", "Zr4O", "ZrO2"]
        assert all(entry.data["energy_above_hull"] == 0 for entry in entries)  # on the served Zr-O hull

        cp = chemical_potentials.CompetingPhases(
            "ZrO2", api_key=api_key, additional_criteria={"is_stable": True}
        )
        assert cp._get_entries_kwargs == {
            "additional_criteria": {"thermo_types": ["GGA_GGA+U_R2SCAN"], "is_stable": True}
        }
        assert {entry.name for entry in cp.entries} == {"O2", "Zr", "Zr3O", "Zr4O", "ZrO2"}  # hull only

    def test_single_extrinsic_phase_limits_default(self):
        """
        Check the default for ``single_extrinsic_phase_limits`` is ``False``
        (with ``calculate_chempots`` defaulting to the initialisation choice).
        """
        for fn, default in (
            (chemical_potentials.CompetingPhases.__init__, False),
            (chemical_potentials.CompetingPhasesAnalyzer.__init__, False),
            (chemical_potentials.CompetingPhasesAnalyzer.calculate_chempots, None),
        ):
            assert inspect.signature(fn).parameters["single_extrinsic_phase_limits"].default is default

    # TODO: remove with the ``full_sub_approach`` shim in v4.1
    def test_full_sub_approach_kwarg_raises(self):
        """
        ``full_sub_approach`` was renamed to ``single_extrinsic_phase_limits``
        (with inverted polarity) in doped v4.0; passing the old name to
        ``CompetingPhases`` should raise ``ValueError``.
        """
        with pytest.raises(ValueError, match=r"full_sub_approach.*single_extrinsic_phase_limits"):
            chemical_potentials.CompetingPhases("ZrO2", full_sub_approach=True)

    # TODO: remove with the ``full_sub_approach`` shim in v4.1
    @pytest.mark.filterwarnings("always::DeprecationWarning")  # deliberate deprecated-API test
    def test_from_dict_full_sub_approach_translates(self):
        """
        Loading a ``CompetingPhases`` saved under the old ``full_sub_approach``
        API translates to ``single_extrinsic_phase_limits`` (with inverted
        polarity), with a ``DeprecationWarning``.
        """
        cp = chemical_potentials.CompetingPhases("ZrO2", energy_above_hull=0.03, api_key=api_key)
        cp_dict = cp.as_dict()
        # simulate a save under the legacy API: ``full_sub_approach`` was the inverse polarity:
        legacy_dict = {**cp_dict, "full_sub_approach": not cp_dict.pop("single_extrinsic_phase_limits")}

        for legacy_value in (True, False):
            legacy_dict["full_sub_approach"] = legacy_value
            cp_loaded, _stdout, w = _run_func_and_capture_stdout_warnings(
                chemical_potentials.CompetingPhases.from_dict, legacy_dict
            )
            assert any(
                issubclass(warning.category, DeprecationWarning)
                and "full_sub_approach" in str(warning.message)
                for warning in w
            )
            assert len(w) == 1
            assert cp_loaded.single_extrinsic_phase_limits is (not legacy_value)
            assert "full_sub_approach" not in cp_loaded.__dict__  # avoid __getattr__ delegation

    def test_MP_doc_dicts(self):
        cp = chemical_potentials.CompetingPhases(
            "ZrO2", MP_doc_dicts=True, energy_above_hull=0.03, api_key=api_key
        )
        assert cp.MP_doc_dicts
        assert len(cp.MP_doc_dicts) == 13  # just missing O2
        assert len(cp.entries) == 14
        assert set(cp.MP_doc_dicts.keys()) == {
            entry.data["material_id"] for entry in cp.entries if not entry.data["molecule"]
        }
        assert [entry.name for entry in cp.entries] == self.ZrO2_entry_list
        self._check_ZrO2_cp_init(cp)
        assert "Zr4O" not in [e.name for e in cp.entries]  # not bordering or potentially with EaH


def _check_structure_input(cp, cp_struct_input, struct, name, w, api_key, extrinsic=False):
    _print_warning_info(w)  # for debugging
    user_warnings = [
        warning
        for warning in w
        if warning.category is UserWarning
        # expected informational warnings for polymorph-rich systems (e.g. Na2FePO4F: many Na / FePO4 /
        # Fe3O4 polymorphs) and differing MP r2SCAN/GGA(+U) magnetic orderings (e.g. Fe2O3); tested
        # separately in ``test_many_polymorphs_warning_Sb2S3`` & ``test_r2SCAN_magnetic_competing_phases``:
        and "have more than 5 entries to consider" not in str(warning.message)
        and "magnetic orderings of the Materials Project" not in str(warning.message)
    ]
    if "Cu2SiSe4" in name:
        assert len(user_warnings) == 2
        assert "Note that no Materials Project (MP) database entry exists for Cu2SiSe4" in str(
            user_warnings[0].message
        )
    elif "Na2FePO4F" in name:  # magnetic host, with input structure lacking ``magmom``s
        assert len(user_warnings) == 1
        assert "input host structure has no ``magmom`` site properties" in str(user_warnings[0].message)
    else:
        assert not user_warnings

    struct_entries = cp_struct_input.entries if not extrinsic else cp_struct_input.intrinsic_entries
    cp_entries = cp.entries if not extrinsic else cp.intrinsic_entries
    for entry in struct_entries:
        if entry.name != "Cu2SiSe4":  # differs in this case due to doubled formula in unit cell
            assert entry in cp_entries  # structure not compared with ``__eq__`` for entries
        if entry.name == struct.composition.reduced_formula:
            if "Na2FePO4F" not in name:
                assert entry.data["doped_name"] == name
            else:
                assert entry.data["doped_name"] == "Na2FePO4F_Pbcn_EaH_0"  # stable in new MP
            if entry.name != "CdTe" or len(struct) != 16:
                assert entry.structure == struct
            else:  # with supercell input, structure reduced to the primitive cell
                assert entry.structure == get_primitive_structure(struct)

    for entry in cp_entries:
        if entry.name != struct.composition.reduced_formula:
            assert entry in struct_entries

    assert len(struct_entries) <= len(cp_entries)
    assert (
        len([entry for entry in struct_entries if entry.name == struct.composition.reduced_formula]) == 1
    )


class PruneToExpectedPolymorphsTestCase(unittest.TestCase):
    """
    Offline test for ``prune_to_expected_polymorphs`` (live
    ``expected_polymorphs=True`` behaviour is covered in
    ``CompetingPhasesTestCase``).
    """

    def test_prune_to_expected_polymorphs(self):
        def entry(formula, mpid, eah=None):
            data = {"material_id": mpid} | ({} if eah is None else {"energy_above_hull": eah})
            return ComputedEntry(Composition(formula), 0.0, data=data)

        entries = [
            entry("Ti2O4", "mp-390", 0.0),  # listed (yaml "TiO2" matched via reduced composition) + lowest
            entry("Ti2O4", "mp-2657", 0.04),  # listed
            entry("TiO2", "mp-1840", 0.003),  # listed
            entry("TiO2", "mp-99999", 0.02),  # unlisted -> dropped
            entry("S", "mp-not-listed", 0.001),  # unlisted but lowest -> kept
            entry("S", "mp-77", 0.05),  # listed
            entry("S", "mp-no-eah"),  # missing EaH treated as inf -> dropped
            entry("ZrO2", "mp-2858", 0.0),  # composition not in yaml -> all kept
            entry("ZrO2", "mp-1565", 0.05),
        ]
        pruned = chemical_potentials.prune_to_expected_polymorphs(entries)
        assert sorted(e.data["material_id"] for e in pruned) == sorted(  # list (not set): no duplicates
            ["mp-390", "mp-2657", "mp-1840", "mp-not-listed", "mp-77", "mp-2858", "mp-1565"]
        )


class CompetingPhaseStructureTestCase(unittest.TestCase):
    """
    Offline tests for the magnetism-aware primitive cells
    (``_get_competing_phase_structure``) and corresponding spin polarisation
    settings (``doped.io.vasp.inputs._set_spin_polarisation``) used for
    competing phase calculation inputs (live behaviour is tested in
    ``CompetingPhasesTestCase.test_magnetic_competing_phases``).
    """

    def setUp(self):
        # conventional (8-atom) rocksalt FeO cell, with AFM-I ordering (alternating (001) Fe planes) or
        # ferromagnetic ordering, with numerical noise in the moments (as in Materials Project structures):
        self.feo = Structure.from_spacegroup(
            "Fm-3m", Lattice.cubic(4.3), ["Fe", "O"], [[0, 0, 0], [0.5] * 3]
        )
        self.afm_feo = self.feo.copy(
            site_properties={
                "magmom": [
                    (3.73 if np.isclose(site.frac_coords[2], 0) else -3.731)
                    if site.specie.symbol == "Fe"
                    # noise on O, not matching the AFM ordering:
                    else 0.01 * (-1) ** i
                    for i, site in enumerate(self.feo)
                ]
            }
        )
        self.fm_feo = self.feo.copy(
            site_properties={"magmom": [3.73, 3.731, 3.729, 3.73, 0.02, -0.01, 0.0, 0.01]}
        )

    def test_competing_phase_structure(self):
        afm_cell = chemical_potentials._get_competing_phase_structure(self.afm_feo)
        assert len(afm_cell) == 4  # AFM-I cell retained (structural primitive = 2 atoms)
        assert sorted(afm_cell.site_properties["magmom"]) == [-3.73, 0.0, 0.0, 3.73]  # cleaned
        assert np.allclose(afm_cell.lattice.abc, [4.3 / np.sqrt(2), 4.3 / np.sqrt(2), 4.3])

        fm_cell = chemical_potentials._get_competing_phase_structure(self.fm_feo)
        assert len(fm_cell) == 2  # magnetic primitive = structural primitive
        assert fm_cell.site_properties["magmom"] == [3.73, 0.0]  # Fe, O
        assert all(type(magmom) is float for magmom in fm_cell.site_properties["magmom"])
        # moments are flipped (equivalent state) if their sum is negative, matching the (absolute) MP total
        # magnetizations:
        negative_fm_feo = self.fm_feo.copy(site_properties={"magmom": [-3.73] * 4 + [0.0] * 4})
        negative_fm_cell = chemical_potentials._get_competing_phase_structure(negative_fm_feo)
        assert negative_fm_cell.site_properties["magmom"] == [3.73, 0.0]

        # without (collinear) magmoms, magnetic ordering is unknown, so the cell is kept (without magmoms)
        # for d/f-block compositions or non-collinear (vector) magmoms:
        assert len(chemical_potentials._get_competing_phase_structure(self.feo)) == 8
        vector_magmoms = [[0, 0, magmom] for magmom in self.afm_feo.site_properties["magmom"]]
        vector_cell = chemical_potentials._get_competing_phase_structure(
            self.afm_feo.copy(site_properties={"magmom": vector_magmoms})
        )
        assert len(vector_cell) == 8
        assert "magmom" not in vector_cell.site_properties
        mgo = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5] * 3])
        assert len(chemical_potentials._get_competing_phase_structure(mgo)) == 2

        # Niggli reduction for very skewed cells: Sm-type (9R) Mg (as for MP mp-1094122), for which the
        # standardised (a = b = c) rhombohedral primitive cell is very acute:
        mg = Structure.from_spacegroup(
            "R-3m", Lattice.hexagonal(3.185, 23.75), ["Mg", "Mg"], [[0, 0, 0], [0, 0, 0.2222]]
        )
        assert np.allclose(get_primitive_structure(mg).lattice.angles, 22.6, atol=0.1)
        for structure in [mg, mg.copy(site_properties={"magmom": [0.001 * i for i in range(len(mg))]})]:
            mg_cell = chemical_potentials._get_competing_phase_structure(structure)
            assert len(mg_cell) == 3
            assert np.allclose(sorted(mg_cell.lattice.abc), [3.185, 3.185, 8.127], atol=1e-3)

        # but not for moderately skewed cells, e.g. A7 Bi, where the symmetric (a = b = c) rhombohedral
        # setting (not Niggli-reduced) keeps the k-point mesh symmetric:
        bi = Structure.from_spacegroup("R-3m", Lattice.hexagonal(4.546, 11.862), ["Bi"], [[0, 0, 0.2339]])
        bi_cell = chemical_potentials._get_competing_phase_structure(bi)
        assert len(bi_cell) == 2
        assert np.allclose(bi_cell.lattice.abc, 4.746, atol=1e-3)
        assert np.allclose(bi_cell.lattice.angles, 57.23, atol=1e-2)

    def test_nominal_structure_for_input_writing(self):
        # placeholder cells for structure-less (MP-missing host) entries, including non-integer formulas
        # (for which elements were previously dropped by ``int()`` truncation):
        for formula, expected in [("Cu2SiSe4", "Cu2SiSe4"), ("Li0.5CoO2", "LiCo2O4")]:
            structure = chemical_potentials._nominal_structure_for_input_writing(Composition(formula))
            assert structure.composition == Composition(expected)
            assert structure.properties["_is_nominal_structure"]

    def test_get_magnetic_ordering(self):
        # coarse orderings from the signs of moments > 0.5 μB (smaller, e.g. induced, moments ignored):
        get_ordering = chemical_potentials._get_magnetic_ordering
        assert get_ordering([0.4, -0.3, 0, None]) == "NM"
        assert get_ordering([1.7, 1.7, -0.3, 0]) == "FM"
        assert get_ordering([-4.2, -4.2]) == "FM"
        assert get_ordering(self.afm_feo.site_properties["magmom"]) == "AFM/FiM"
        assert get_ordering([-4.2, 3.7, 4.0]) == "AFM/FiM"  # ferrimagnetic

    def test_set_spin_polarisation(self):
        def spin_settings(structure, total_mag, band_gap=1.0, per_fu=True, **user_incar_settings):
            # spin settings for an entry of ``structure`` with total magnetization ``total_mag``:
            summary = {"band_gap": band_gap, "total_magnetization": total_mag}
            if per_fu:  # as in Materials Project summary docs
                n_fu = structure.composition.get_reduced_composition_and_factor()[1]
                summary["total_magnetization_normalized_formula_units"] = total_mag / n_fu
            entry = ComputedStructureEntry(structure, -1, data={"summary": summary})
            incar_settings = user_incar_settings.copy()
            _set_spin_polarisation(
                incar_settings,
                user_incar_settings,
                entry,
                chemical_potentials._get_competing_phase_structure(structure),
            )
            return incar_settings

        # AFM: no net magnetization, but spin polarisation & MAGMOMs needed for the magnetic ordering
        assert spin_settings(self.afm_feo, 0) == {"ISPIN": 2, "MAGMOM": {}}
        dict_set = DopedDictSet(  # MAGMOMs are taken from the (cleaned) site magmoms
            chemical_potentials._get_competing_phase_structure(self.afm_feo),
            user_incar_settings={"ISPIN": 2, "MAGMOM": {}},
            user_kpoints_settings={"reciprocal_density": 64},
        )
        assert dict_set.incar["MAGMOM"] == dict_set.structure.site_properties["magmom"]
        assert sorted(dict_set.incar["MAGMOM"]) == [-3.73, 0, 0, 3.73]
        assert spin_settings(self.afm_feo, 0, ISPIN=1) == {"ISPIN": 1}  # no MAGMOM if ISPIN = 1 set

        # non-collinear (SOC) calculations: collinear moments along z:
        assert spin_settings(self.afm_feo, 0, LSORBIT=True) == {"ISPIN": 2, "LSORBIT": True, "MAGMOM": {}}
        soc_dict_set = DopedDictSet(
            dict_set.structure,
            user_incar_settings={"ISPIN": 2, "MAGMOM": {}, "LSORBIT": True},
            user_kpoints_settings={"reciprocal_density": 64},
        )
        magmoms = dict_set.structure.site_properties["magmom"]
        assert soc_dict_set.incar["MAGMOM"] == [[0, 0, magmom] for magmom in magmoms]

        # NUPDOWN = rounded (not truncated) total magnetization, scaled to the (2-atom) calculation cell,
        # using the per formula unit magnetization if present, else the number of atoms:
        assert spin_settings(self.fm_feo, 15.996) == {"ISPIN": 2, "MAGMOM": {}, "NUPDOWN": 4}
        assert spin_settings(self.fm_feo, 15.996, per_fu=False) == {"ISPIN": 2, "MAGMOM": {}, "NUPDOWN": 4}
        assert spin_settings(self.fm_feo, 15.996, band_gap=0) == {"ISPIN": 2, "MAGMOM": {}}  # metal
        user_settings = {"NUPDOWN": 2, "MAGMOM": {"Fe": 5}}
        assert spin_settings(self.fm_feo, 15.996, **user_settings) == {"ISPIN": 2, **user_settings}
        assert spin_settings(self.fm_feo, 15.996, ISPIN=1) == {"ISPIN": 1}  # no NUPDOWN if ISPIN = 1 set

        # NUPDOWN not set if inconsistent with the site moments (e.g. AFM user host matched to an FM MP
        # entry):
        assert spin_settings(self.afm_feo, 15.996) == {"ISPIN": 2, "MAGMOM": {}}
        # but set for ferrimagnets with negative summed site moments (flipped, so consistent with the MP
        # total magnetization, which is the absolute value):
        fim_magmoms = [m - 1 if m < -1 else m for m in self.afm_feo.site_properties["magmom"]]  # (Fe down)
        fim_feo = self.afm_feo.copy(site_properties={"magmom": fim_magmoms})
        fim_cell = chemical_potentials._get_competing_phase_structure(fim_feo)
        assert sorted(fim_cell.site_properties["magmom"]) == [-3.73, 0.0, 0.0, 4.73]
        assert spin_settings(fim_feo, 2.0) == {"ISPIN": 2, "MAGMOM": {}, "NUPDOWN": 1}  # (4-atom cell)

        # no spin polarisation for non-magnetic phases, but set from the magnetization if no magmoms (e.g.
        # MP r2SCAN structures):
        assert spin_settings(self.feo.copy(site_properties={"magmom": [0.01] * 8}), 0.05) == {}
        assert spin_settings(self.feo, 0.05) == {}
        assert spin_settings(self.feo, 15.996) == {"ISPIN": 2, "NUPDOWN": 16}  # (MP cell kept)


@requires_api_key
class ExtrinsicCompetingPhasesTestCase(unittest.TestCase):  # same setUp and tearDown as above
    def setUp(self):
        CompetingPhasesTestCase.setUp(self)
        self.La_ZrO2_cp = chemical_potentials.CompetingPhases(
            "ZrO2", extrinsic="La", api_key=api_key
        )  # default energy_above_hull=0.05

    def tearDown(self):
        CompetingPhasesTestCase.tearDown(self)

    def test_init(self):
        assert len(self.La_ZrO2_cp.extrinsic_entries) == 3
        assert len(self.La_ZrO2_cp.entries) == 20
        assert self.La_ZrO2_cp.extrinsic_entries[2].name == "La"  # definite ordering, same 1,2 as before
        assert all(entry.data["energy_above_hull"] == 0 for entry in self.La_ZrO2_cp.extrinsic_entries[:2])
        assert all(entry.data["energy_above_hull"] != 0 for entry in self.La_ZrO2_cp.extrinsic_entries[2:])
        assert len(self.La_ZrO2_cp.intrinsic_entries) == 17

        ex_cp = chemical_potentials.CompetingPhases(
            "ZrO2", extrinsic="La", energy_above_hull=0, api_key=api_key
        )
        assert len(ex_cp.extrinsic_entries) == 2
        assert len(ex_cp.entries) == 6
        assert ex_cp.extrinsic_entries[0].name == "La"  # definite ordering
        assert ex_cp.extrinsic_entries[1].name == "La2Zr2O7"  # definite ordering
        assert all(entry.data["energy_above_hull"] == 0 for entry in ex_cp.entries)

        # names of intrinsic entries: ['Zr', 'O2', 'Zr3O', 'ZrO2']
        assert len(ex_cp.intrinsic_entries) == 4
        assert [entry.name for entry in ex_cp.intrinsic_entries] == self.ZrO2_entry_list[:4]

    def test_structure_input(self):
        for struct, name in [
            (self.cdte, "CdTe_F-43m_EaH_0"),
            (self.cdte * 2, "CdTe_F-43m_EaH_0"),  # supercell
            (self.na2fepo4f, "Na2FePO4F_Pbcn_EaH_0.17"),
            (self.cu2sise4, "Cu2SiSe4_P1_EaH_0"),
        ]:
            with warnings.catch_warnings(record=True) as w:
                cp = chemical_potentials.CompetingPhases(
                    struct.composition.reduced_formula, api_key=api_key, extrinsic={"K"}
                )
            with warnings.catch_warnings(record=True) as w2:  # ensure duplicate warnings not ignored
                cp_struct_input = chemical_potentials.CompetingPhases(
                    struct, api_key=api_key, extrinsic={"K"}
                )

            _check_structure_input(cp, cp_struct_input, struct, name, w + w2, api_key, extrinsic=True)

            for entries_list in [cp_struct_input.extrinsic_entries, cp.extrinsic_entries]:
                assert len(entries_list) >= 1
                for extrinsic_entry in entries_list:
                    assert "K" in extrinsic_entry.data["doped_name"]
                    assert "K" in extrinsic_entry.name

    def test_ZnSe_Cu_single_extrinsic_phase_limits_distinctions(self):
        """
        Verify the ``single_extrinsic_phase_limits`` behaviour distinctions at
        both the ``CompetingPhases`` generation and ``CompetingPhasesAnalyzer``
        parsing stages, for a host with many extrinsic-compound bordering
        phases -- ZnSe + Cu: ``CuSe``, ``CuSe2``, ``Cu3Se2`` and several Zn-Cu
        intermetallics all border ZnSe on the mixed GGA/GGA+U/r2SCAN hull.

        (Complements the ``test_CuSe2_Ge_extrinsic_chempot_heatmap...`` tests,
        with a richer extrinsic bordering-phase set.)
        """
        cp = chemical_potentials.CompetingPhases(
            "ZnSe", energy_above_hull=0.03, extrinsic="Cu", api_key=api_key
        )
        cp_single = chemical_potentials.CompetingPhases(
            "ZnSe",
            energy_above_hull=0.03,
            extrinsic="Cu",
            api_key=api_key,
            single_extrinsic_phase_limits=True,
        )
        assert len(cp_single.entries) < len(cp.entries)  # extrinsic candidate phases pruned

        # default entries, default parsing: full set of extrinsic limits (including limits with two
        # extrinsic-containing bordering phases, e.g. ZnSe-CuSe-Cu3Se2):
        cpa = chemical_potentials.CompetingPhasesAnalyzer("ZnSe", cp.entries)
        assert len(cpa.chempots_df) == 9
        assert "ZnSe-CuSe-Cu3Se2" in cpa.chempots_df.index

        # ``single_extrinsic_phase_limits=True`` at parsing (with either entry set): only limits where the
        # host borders at most one extrinsic-containing phase:
        for entries in (cp.entries, cp_single.entries):
            cpa_single = chemical_potentials.CompetingPhasesAnalyzer(
                "ZnSe", entries, single_extrinsic_phase_limits=True
            )
            assert len(cpa_single.chempots_df) == 2
            assert set(cpa_single.chempots_df.index) == {"ZnSe-Zn-Zn3Cu", "ZnSe2-ZnSe-CuSe2"}

        # pruned (single-extrinsic-limit candidate) entries but default parsing: intermediate case, with
        # limits at the `intersections` of the retained extrinsic phases (e.g. ZnSe-CuSe2-Cu, not a limit
        # of the full phase diagram above):
        cpa_single_cp = chemical_potentials.CompetingPhasesAnalyzer("ZnSe", cp_single.entries)
        assert len(cpa_single_cp.chempots_df) == 4
        assert "ZnSe-CuSe2-Cu" in cpa_single_cp.chempots_df.index

    def test_codoping_unknown_host(self):
        """
        ``codoping=True`` with a host composition not on the MP database: the
        (placeholder) host entry must still be included in the entries and the
        intrinsic/extrinsic classification (previously crashed on the final
        classification consistency check).
        """
        cp = chemical_potentials.CompetingPhases(
            "Cu2SiSe4", energy_above_hull=0.03, extrinsic=["K", "Na"], codoping=True, api_key=api_key
        )
        assert any(entry.name == "Cu2SiSe4" for entry in cp.entries)
        assert len(cp.intrinsic_entries) + len(cp.extrinsic_entries) == len(cp.entries)

    def test_extrinsic_only_setup(self):
        extrinsic_folder_names = [
            chemical_potentials._get_competing_phase_folder_name(entry)
            for entry in self.La_ZrO2_cp.extrinsic_entries
        ]
        intrinsic_folder_names = [
            chemical_potentials._get_competing_phase_folder_name(entry)
            for entry in self.La_ZrO2_cp.intrinsic_entries
        ]

        if_present_rm("CompetingPhases")
        conv_dict_sets = self.La_ZrO2_cp.write_kpoint_convergence_files(
            kpoints_metals=(5, 10, 5),
            kpoints_nonmetals=(5, 10, 5),
            potcar_spec=True,
            extrinsic_only=True,
        )
        assert conv_dict_sets
        assert all(isinstance(v, DopedDictSet) for v in conv_dict_sets.values())
        assert all(
            any(f"/{name}/" in f"/{key}/" for name in extrinsic_folder_names) for key in conv_dict_sets
        )
        assert all(
            not any(f"/{name}/" in f"/{key}/" for name in intrinsic_folder_names) for key in conv_dict_sets
        )
        for name in extrinsic_folder_names:
            assert os.path.isdir(f"CompetingPhases/{name}/kpoint_converge")
        for name in intrinsic_folder_names:
            assert not os.path.exists(f"CompetingPhases/{name}")

        if_present_rm("CompetingPhases")
        std_dict_sets = self.La_ZrO2_cp.write_relaxation_files(
            potcar_spec=True,
            extrinsic_only=True,
        )
        assert std_dict_sets
        assert all(isinstance(v, DopedDictSet) for v in std_dict_sets.values())
        assert all(
            any(f"/{name}/" in f"/{key}/" for name in extrinsic_folder_names) for key in std_dict_sets
        )
        assert all(
            not any(f"/{name}/" in f"/{key}/" for name in intrinsic_folder_names) for key in std_dict_sets
        )
        for name in extrinsic_folder_names:
            assert os.path.isdir(f"CompetingPhases/{name}/Relax")
        for name in intrinsic_folder_names:
            assert not os.path.exists(f"CompetingPhases/{name}")

        # test extrinsic_only with singlepoint files
        if_present_rm("CompetingPhases")
        sp_dict_sets = self.La_ZrO2_cp.write_singlepoint_files(
            potcar_spec=True,
            extrinsic_only=True,
        )
        assert sp_dict_sets
        assert all(isinstance(v, DopedDictSet) for v in sp_dict_sets.values())
        assert all(
            any(f"/{name}/" in f"/{key}/" for name in extrinsic_folder_names) for key in sp_dict_sets
        )
        assert all(
            not any(f"/{name}/" in f"/{key}/" for name in intrinsic_folder_names) for key in sp_dict_sets
        )
        # La_ZrO2 has Zr (Z=40), so SOC defaults on
        for name in extrinsic_folder_names:
            assert os.path.isdir(f"CompetingPhases/{name}/SinglePoint")
        for name in intrinsic_folder_names:
            assert not os.path.exists(f"CompetingPhases/{name}")
        for ds in sp_dict_sets.values():
            assert ds.incar["NSW"] == 0
            assert ds.incar["LSORBIT"] is True

    def test_extrinsic_soc_default(self):
        """
        Test SOC default considers extrinsic species atomic numbers.
        """
        # MgO (Mg Z=12, O Z=8) with Cd dopant (Z=48): max Z across all
        # species is 48 >= 31, so SOC should default to True
        cp = chemical_potentials.CompetingPhases(
            "MgO", extrinsic="Cd", energy_above_hull=0, api_key=api_key
        )
        # SOC auto-enabled prints an info message
        result = _run_func_and_capture_stdout_warnings(cp.get_singlepoint_sets)
        dict_sets = result[0]
        stdout = result[1]
        assert "Spin-orbit coupling (SOC) is being used by default" in stdout
        for ds in dict_sets.values():
            assert ds.incar["LSORBIT"] is True

        # no info message when soc is explicitly set
        result = _run_func_and_capture_stdout_warnings(cp.get_singlepoint_sets, soc=True)
        assert "Spin-orbit coupling (SOC) is being used by default" not in result[1]
        result = _run_func_and_capture_stdout_warnings(cp.get_singlepoint_sets, soc=False)
        assert "Spin-orbit coupling (SOC) is being used by default" not in result[1]

        # MgO without extrinsic: all light elements, SOC defaults False
        cp_light = chemical_potentials.CompetingPhases("MgO", energy_above_hull=0, api_key=api_key)
        dict_sets_light = cp_light.get_singlepoint_sets()
        assert all("SinglePoint" in key for key in dict_sets_light)

    def _check_extrinsic_cp_entries(self, cp, host_elements, extrinsic_elements, codoping=False):
        """
        Generic invariants for the entries in a ``CompetingPhases`` object
        with extrinsic species: intrinsic entries are pure host phases,
        extrinsic entries each contain at least one extrinsic species, all
        elemental references are present, and multi-extrinsic ("codoping")
        phases appear iff ``codoping=True``.
        """
        host_set = {Element(e) for e in host_elements}
        extrinsic_set = {Element(e) for e in extrinsic_elements}

        assert all(set(e.composition.elements).issubset(host_set) for e in cp.intrinsic_entries)
        assert {e.composition.reduced_formula for e in cp.intrinsic_entries}.issuperset(
            {
                cp.composition.reduced_formula,
                *(
                    el.symbol
                    for el in host_set
                    if el.symbol not in chemical_potentials.elemental_diatomic_bond_lengths
                ),
            }
        )

        # extrinsic entries each contain at least one extrinsic species:
        assert all(extrinsic_set & set(e.composition.elements) for e in cp.extrinsic_entries)
        # all extrinsic elemental references are present:
        assert {e.composition.reduced_formula for e in cp.extrinsic_entries}.issuperset(
            {el.symbol for el in extrinsic_set}
        )

        # entries == intrinsic + extrinsic, each entry has an EaH and a doped_name:
        assert len(cp.entries) == len(cp.intrinsic_entries) + len(cp.extrinsic_entries)
        assert all(isinstance(e.data["energy_above_hull"], float) for e in cp.entries)
        assert all(isinstance(e.data["doped_name"], str) for e in cp.entries)

        # multi-extrinsic ("codoping") phases only appear when codoping=True:
        codoping_entries = [
            e for e in cp.entries if sum(1 for ext in extrinsic_set if ext in e.composition.elements) >= 2
        ]
        if codoping:
            assert len(codoping_entries) >= 1
        else:
            assert codoping_entries == []

    def _check_cpa_from_cp_entries(self, cp, host_elements, extrinsic_elements):
        """
        Build ``CompetingPhasesAnalyzer`` from ``cp.entries`` with both
        ``single_extrinsic_phase_limits=False`` (default, recommended) and
        ``True``, and verify parsing/chempot invariants.

        Returns ``(cpa_default, cpa_single_extrinsic_phase_limits)``.
        """
        composition = cp.composition.reduced_formula
        extrinsic_set = {Element(e) for e in extrinsic_elements}

        cpa_default = chemical_potentials.CompetingPhasesAnalyzer(
            composition,
            list(cp.entries),
        )
        cpa_single_extrinsic_phase_limits = chemical_potentials.CompetingPhasesAnalyzer(
            composition,
            list(cp.entries),
            single_extrinsic_phase_limits=True,
        )

        for cpa in (cpa_default, cpa_single_extrinsic_phase_limits):
            assert set(cpa.intrinsic_elements) == set(host_elements)
            assert set(cpa.extrinsic_elements) == set(extrinsic_elements)
            # column ordering: host first, then extrinsic, matching ``cpa.elements``:
            assert list(cpa.chempots_df.columns) == [
                el for el in cpa.elements if el in cpa.chempots_df.columns
            ]
            assert set(cpa.chempots_df.columns) == set(host_elements) | set(extrinsic_elements)
            assert list(cpa.chempots_df.columns[: len(cpa.intrinsic_elements)]) == cpa.intrinsic_elements
            assert cpa.chempots_df.notna().all().all()
            assert len(cpa.chempots_df) >= 1

            for limit in cpa.chempots_df.index:
                phases = limit.split("-")
                for ext_el in extrinsic_set:
                    n_ext = sum(1 for p in phases if ext_el in Composition(p).elements)
                    if cpa.single_extrinsic_phase_limits:
                        assert n_ext == 1, (
                            f"Single-extrinsic-phase limit {limit!r} should have (only) 1 phase w/{ext_el}"
                        )
                    else:
                        assert n_ext >= 1, (
                            f"Should have at least one extrinsic phase for element {ext_el} in {limit!r}"
                        )

        assert len(cpa_default.chempots_df) >= len(cpa_single_extrinsic_phase_limits.chempots_df)

        return cpa_default, cpa_single_extrinsic_phase_limits

    def _check_cp_to_cpa_combinations(self, composition, host_elements, extrinsic, cases):
        """
        Run a parametrised ``CompetingPhases`` -> ``CompetingPhasesAnalyzer``
        roundtrip over ``cases``, where each case is ``(kwargs,
        expected_counts)`` and ``expected_counts`` is either ``(n_entries,
        n_intrinsic, n_extrinsic)`` or ``None`` (skip count assertions).

        For every case: builds ``CompetingPhases`` with ``kwargs``, asserts
        that the init flags match, asserts entry counts (if given), runs
        ``_check_extrinsic_cp_entries`` and ``_check_cpa_from_cp_entries``, and
        verifies the CPA's intrinsic chempots are stable across all cases (the
        intrinsic phase diagram is independent of any extrinsic flags).
        """
        intrinsic_chempots_ref = None
        for kwargs, expected_counts in cases:
            cp = chemical_potentials.CompetingPhases(
                composition,
                energy_above_hull=0.03,
                extrinsic=extrinsic,
                api_key=api_key,
                **kwargs,
            )
            codoping = kwargs.get("codoping", False)
            assert cp.single_extrinsic_phase_limits is (
                kwargs.get("single_extrinsic_phase_limits", False) and not codoping
            )
            assert cp.codoping is codoping
            assert cp.full_phase_diagram is kwargs.get("full_phase_diagram", False)
            if expected_counts is not None:
                n_entries, n_intrinsic, n_extrinsic = expected_counts
                assert len(cp.entries) == n_entries
                assert len(cp.intrinsic_entries) == n_intrinsic
                assert len(cp.extrinsic_entries) == n_extrinsic
            self._check_extrinsic_cp_entries(cp, host_elements, extrinsic, codoping=codoping)

            cpa_default, cpa_single_extrinsic_phase_limits = self._check_cpa_from_cp_entries(
                cp, host_elements, extrinsic
            )

            for cpa in [cpa_default, cpa_single_extrinsic_phase_limits]:
                if intrinsic_chempots_ref is None:
                    intrinsic_chempots_ref = cpa.intrinsic_chempots
                else:
                    _compare_chempot_dicts(
                        _canonicalise_chempot_dict(cpa.intrinsic_chempots),
                        _canonicalise_chempot_dict(intrinsic_chempots_ref),
                    )

    def test_BaSnO3_K_In_single_extrinsic_phase_limits_codoping_full_phase_diagram(self):
        """
        Test ``CompetingPhases`` generation and ``CompetingPhasesAnalyzer``
        parsing roundtrip for BaSnO3 with K and In as extrinsic species,
        covering the default approach, ``single_extrinsic_phase_limits=True``,
        ``codoping=True`` and ``full_phase_diagram=True`` cases (and
        combinations thereof).

        Co-doping competing phases (entries containing more than one extrinsic
        species, e.g. ``KInO2``) should only be generated when
        ``codoping=True`` (which also forces
        ``single_extrinsic_phase_limits=False``). ``full_phase_diagram=True``
        includes all phases on the MP phase diagram (within
        ``energy_above_hull``) rather than only those potentially bordering the
        host, so increases both the intrinsic and extrinsic entry counts.
        """
        cases = [
            # (kwargs, (n_entries, n_intrinsic, n_extrinsic))
            # default (full phase diagram) approach: no codoping entries:
            ({}, (51, 18, 33)),
            # single_extrinsic_phase_limits=True (PyCDT-style restriction): fewer extrinsic phases:
            ({"single_extrinsic_phase_limits": True}, (48, 18, 30)),
            # codoping=True: forces single_extrinsic_phase_limits=False and includes KInO2 codoping phase:
            ({"codoping": True}, (52, 18, 34)),
            # full_phase_diagram=True + single_extrinsic_phase_limits=True: all MP phases included
            # for intrinsic chemical system; single-phase restriction keeps the extrinsic system small:
            ({"full_phase_diagram": True, "single_extrinsic_phase_limits": True}, (62, 32, 30)),
            # full_phase_diagram=True (default extrinsic): extended extrinsic phase set, still
            # no codoping entries (codoping=False prunes joint K-In phases):
            ({"full_phase_diagram": True}, (84, 32, 52)),
            # full_phase_diagram=True + codoping=True: largest case, with codoping entries
            # (e.g. ``KInO2``, ``K17In41``) and full intrinsic phase diagram:
            ({"full_phase_diagram": True, "codoping": True}, (90, 32, 58)),
        ]
        self._check_cp_to_cpa_combinations("BaSnO3", ["Ba", "Sn", "O"], ["K", "In"], cases)

    def test_BaSnO3_K_only_cp_to_cpa_combinations(self):
        """
        Test ``CompetingPhases`` -> ``CompetingPhasesAnalyzer`` roundtrip for
        BaSnO3 with a single extrinsic species (K), covering the
        ``single_extrinsic_phase_limits`` and ``full_phase_diagram``
        combinations (``codoping`` is meaningless with one extrinsic species).
        """
        cases = [
            ({}, (40, 18, 22)),
            ({"single_extrinsic_phase_limits": True}, (37, 18, 19)),
            ({"full_phase_diagram": True, "single_extrinsic_phase_limits": True}, (51, 32, 19)),
            ({"full_phase_diagram": True}, (62, 32, 30)),
        ]
        self._check_cp_to_cpa_combinations("BaSnO3", ["Ba", "Sn", "O"], ["K"], cases)

    @pytest.mark.skipif(not _run_heavy_tests(), reason="Skipping heavy test")
    def test_BaSnO3_4_extrinsic_cp_to_cpa_combinations(self):
        """
        Test ``CompetingPhases`` -> ``CompetingPhasesAnalyzer`` roundtrip for
        BaSnO3 with four extrinsic species, covering the
        ``single_extrinsic_phase_limits``, ``codoping`` and
        ``full_phase_diagram`` combinations.
        """
        cases = [
            # (kwargs, (n_entries, n_intrinsic, n_extrinsic))
            ({}, (77, 18, 59)),
            ({"single_extrinsic_phase_limits": True}, (70, 18, 52)),
            ({"codoping": True}, (82, 18, 64)),
            ({"full_phase_diagram": True, "single_extrinsic_phase_limits": True}, (84, 32, 52)),
            ({"full_phase_diagram": True}, (147, 32, 115)),
            ({"full_phase_diagram": True, "codoping": True}, (199, 32, 167)),
        ]
        self._check_cp_to_cpa_combinations("BaSnO3", ["Ba", "Sn", "O"], ["K", "In", "Na", "Mg"], cases)

    @pytest.mark.skipif(not _run_heavy_tests(), reason="Skipping heavy test")
    def test_Na2FePO4F_extrinsic_cp_to_cpa_combinations_heavy(self):
        """
        Heavy local-only test: ``CompetingPhases`` ->
        ``CompetingPhasesAnalyzer`` roundtrip for Na2FePO4F with two extrinsic
        species, covering ``single_extrinsic_phase_limits``, ``codoping`` and
        ``full_phase_diagram`` combinations.

        Marked heavy because Na2FePO4F has a 5-element host chemsys, so
        intrinsic + extrinsic queries pull hundreds of MP entries.
        """
        cases = [
            # (kwargs, (n_entries, n_intrinsic, n_extrinsic))
            ({}, (139, 87, 52)),
            ({"single_extrinsic_phase_limits": True}, (127, 87, 40)),
            ({"full_phase_diagram": True, "single_extrinsic_phase_limits": True}, (229, 189, 40)),
            ({"full_phase_diagram": True}, (312, 189, 123)),
            ({"codoping": True}, (147, 87, 60)),
            ({"full_phase_diagram": True, "codoping": True}, (336, 189, 147)),
        ]
        self._check_cp_to_cpa_combinations("Na2FePO4F", ["Na", "Fe", "P", "O", "F"], ["K", "In"], cases)

    def test_single_letter_extrinsic_element_single_phase_limits(self):
        """
        Extrinsic elements matched by composition rather than formula substring
        (e.g. "S" in "SnO2", which would cause issues).

        Also tests ``Element`` input for ``extrinsic``.
        """
        cp = chemical_potentials.CompetingPhases(
            "SnO2",
            extrinsic=Element("S"),
            single_extrinsic_phase_limits=True,
            energy_above_hull=0,
            api_key=api_key,
        )
        assert cp.extrinsic_elements == ["S"]
        assert any(entry.is_element for entry in cp.extrinsic_entries)
        assert any(not entry.is_element for entry in cp.extrinsic_entries)  # e.g. SnS
        assert len({entry.data["doped_name"] for entry in cp.entries}) == len(cp.entries)

    def test_unstable_host_codoping(self):
        """
        ``codoping=True`` with a host which is unstable on the Materials
        Project, beyond the ``energy_above_hull`` window; the host is
        downshifted to the hull to determine the extrinsic competing phases.
        """
        with warnings.catch_warnings(record=True) as w:
            cp = chemical_potentials.CompetingPhases(
                "Zr2O", extrinsic=["La", "Y"], codoping=True, energy_above_hull=0, api_key=api_key
            )
        _print_warning_info(w)  # for debugging
        assert any("is not stable with respect to competing phases" in str(wn.message) for wn in w)
        assert cp.MP_bulk_computed_entry.data["energy_above_hull"] > 0  # not downshifted itself
        assert cp.MP_bulk_computed_entry in cp.intrinsic_entries
        assert {"La", "Y"} <= {entry.name for entry in cp.extrinsic_entries}
        assert any(not entry.is_element for entry in cp.extrinsic_entries)

    def test_codoping_host_structure_input(self):
        """
        ``codoping=True`` should retain the host structure handling (only the
        input host structure, no other host polymorphs).
        """
        struct = Structure.from_file(os.path.join(EXAMPLE_DIR, "CdTe/relaxed_primitive_POSCAR"))
        cp = chemical_potentials.CompetingPhases(
            struct, extrinsic=["Cu", "Cl"], codoping=True, api_key=api_key
        )
        host_entries = [entry for entry in cp.entries if entry.name == "CdTe"]
        assert len(host_entries) == 1
        assert host_entries[0].structure == struct
        assert not any(
            set(entry.composition.elements) <= set(struct.elements) for entry in cp.extrinsic_entries
        )
        assert {"Cu", "Cl"} <= {el.symbol for entry in cp.extrinsic_entries for el in entry.composition}


class ChemPotAnalyzerTestCase(unittest.TestCase):
    def setUp(self):
        self.ZrO2_path = os.path.join(EXAMPLE_DIR, "ZrO2_CompetingPhases")
        self.La_ZrO2_path = os.path.join(EXAMPLE_DIR, "La_ZrO2_CompetingPhases")
        self.MgO_path = os.path.join(EXAMPLE_DIR, "MgO/CompetingPhases")

        self.ZrO2_cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.ZrO2_path)
        self.La_ZrO2_cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.La_ZrO2_path)

        self.ZrO2_parsed_chempots = loadfn(f"{self.ZrO2_path}/ZrO2_chempots.json")
        self.La_ZrO2_parsed_chempots = loadfn(f"{self.La_ZrO2_path}/ZrO2_La_chempots.json")
        self.y_ZrO2_parsed_chempots = loadfn(f"{self.La_ZrO2_path}/ZrO2_Y_chempots.json")

        self.ZrO2_entry_list = [  # for testing ordering
            "ZrO2",
            "Zr",
            "O2",
            "Zr3O",
            "ZrO2",
            "Zr3O",
            "Zr2O",
            "Zr",
        ]

        self.ZrO2_chempots_df_dict = {
            "Zr": {"ZrO2-O2": -10.97543, "Zr3O-ZrO2": -0.19954},
            "O": {"ZrO2-O2": 0.0, "Zr3O-ZrO2": -5.38794},
        }
        self.La_ZrO2_chempots_df_dict = {
            "Zr": {"ZrO2-O2-La2Zr2O7": -10.97543, "Zr3O-ZrO2-La2Zr2O7": -0.19954},
            "O": {"ZrO2-O2-La2Zr2O7": 0.0, "Zr3O-ZrO2-La2Zr2O7": -5.38794},
            "La": {"ZrO2-O2-La2Zr2O7": -9.463, "Zr3O-ZrO2-La2Zr2O7": -1.38107},
        }

    def tearDown(self):
        for i in ["cpa.json", "ZrO2_competing_phases_analyzer.json.gz"]:
            if_present_rm(i)

        if_present_rm(os.path.join(data_dir, "ZrO2_LaTeX_Tables/test.tex"))

        if os.path.exists(f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/orig_vr.xml.gz"):
            if not os.path.exists(f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/mismatching_incar_vr.xml.gz"):
                shutil.move(
                    f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",
                    f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/mismatching_incar_vr.xml.gz",
                )
            if not os.path.exists(f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/mismatching_potcar_vr.xml.gz"):
                shutil.move(
                    f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",
                    f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/mismatching_potcar_vr.xml.gz",
                )
            shutil.move(
                f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/orig_vr.xml.gz",
                f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",
            )

        shutil.copyfile(
            f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",
            f"{self.La_ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",
        )

        if_present_rm(
            os.path.join(
                vasp_data_dir,
                "Sn_in_Cs2AgBiBr6_CompetingPhases/Br_EaH=0/duplicate_for_testing_vasprun.xml.gz",
            )
        )

    def test_cpa_chempots(self):
        for chempots_df in [self.ZrO2_cpa.chempots_df, self.ZrO2_cpa.calculate_chempots()]:
            assert next(iter(chempots_df["O"])) == 0
            assert list(chempots_df.columns) == self.ZrO2_cpa.elements == ["Zr", "O"]

        for chempots_df in [
            self.La_ZrO2_cpa.chempots_df,
            self.La_ZrO2_cpa.calculate_chempots(extrinsic="La"),
        ]:
            assert all(limit.endswith("-La2Zr2O7") for limit in chempots_df.index)
            assert np.isclose(chempots_df["La"].loc["ZrO2-O2-La2Zr2O7"], -9.46298748)
            # columns and chempot dicts ordered host-first then extrinsic, matching ``self.elements``:
            assert list(chempots_df.columns) == self.La_ZrO2_cpa.elements == ["Zr", "O", "La"]
            for limit_key in ["limits", "limits_wrt_el_refs"]:
                for chempot_dict in self.La_ZrO2_cpa.chempots[limit_key].values():
                    assert list(chempot_dict.keys()) == self.La_ZrO2_cpa.elements

    def test_extrinsic_chempots_match_pycdt_single_extrinsic_phase_limits(self):
        """
        Confirm that doped's algebraic single-extrinsic-phase μ_extrinsic
        calculation gives the same result as the geometric PyCDT workflow
        (``full_sub_approach=False``, equivalent to
        ``single_extrinsic_phase_limits=True``): build a phase diagram from
        intrinsic + extrinsic entries, enumerate facets, keep only facets
        bordered by exactly one extrinsic phase (i.e. equilibria where the host
        phases still pin μ_host as in an intrinsic facet), and read
        ``μ_extrinsic`` off those facets.
        """
        cpa = self.La_ZrO2_cpa
        la = Element("La")

        intrinsic_entries = [e for e in cpa.entries if la not in e.composition.elements]
        extrinsic_entries = [e for e in cpa.entries if la in e.composition.elements]
        sub_pd = PhaseDiagram(intrinsic_entries + extrinsic_entries)
        mu_la_ref = sub_pd.el_refs[la].energy_per_atom

        # PyCDT ``full_sub_approach=False`` (``single_extrinsic_phase_limits=True``): enumerate
        # extrinsic-PD facets, keep those with exactly one La-bearing phase, and compare μ_La (relative to
        # elemental La) to doped. Limit keys are phase names joined with "-" (e.g.
        # ``ZrO2-O2-La2Zr2O7``); the same vertex is ``frozenset(facet_name.split("-"))``:
        pycdt_mu_la: dict[frozenset, float] = {}
        for facet_name, mu_dict in sub_pd.get_all_chempots(cpa.composition).items():
            phases = facet_name.split("-")
            if sum(la in Composition(p).elements for p in phases) != 1:
                continue  # codoping/multiple extrinsic phases at limit, excluded by the
                # single-extrinsic-phase-limits approximation
            pycdt_mu_la[frozenset(phases)] = mu_dict[la] - mu_la_ref

        doped_by_phases = {
            frozenset(limit.split("-")): float(row["La"]) for limit, row in cpa.chempots_df.iterrows()
        }
        assert set(pycdt_mu_la) == set(doped_by_phases)
        for k, mu in pycdt_mu_la.items():
            assert np.isclose(mu, doped_by_phases[k], atol=1e-3)

    def test_joint_extrinsic_chempots(self):
        """
        ``single_extrinsic_phase_limits=False`` (default, recommended) builds
        the joint (intrinsic + extrinsic) phase diagram and reads ``μ_host``
        and ``μ_extrinsic`` together at every facet (limit).

        Cross-check the result against a direct
        :meth:`~pymatgen.analysis.PhaseDiagram.get_all_chempots` call on the
        same entries, and against the single-extrinsic-phase-limit approach
        (whose ``μ_X`` values must agree at any shared facet — true for La-ZrO2
        since La2Zr2O7 binds ``μ_La`` at both intrinsic facets).
        """
        cpa = self.La_ZrO2_cpa
        full_df = cpa.chempots_df.copy()
        la = Element("La")
        single_extrinsic_phase_limits_df = cpa.calculate_chempots(single_extrinsic_phase_limits=True)
        # restore default-mode chempots on cpa (calculate_chempots mutates self.chempots):
        cpa.calculate_chempots(verbose=False)

        # output should be a μ column for every host + extrinsic element, with no `-Limiting Phase` cols:
        assert set(full_df.columns) == {"Zr", "O", "La"}
        assert all("La" in chempot_dict for chempot_dict in cpa.chempots["limits_wrt_el_refs"].values())
        assert "La" in cpa.chempots["elemental_refs"]

        # cross-check against a direct ``PhaseDiagram.get_all_chempots()`` call on the same entries:
        full_pd = PhaseDiagram(
            cpa.phase_diagram.entries,
            [*map(Element, cpa.composition.elements), la],
        )
        direct_chempots = full_pd.get_all_chempots(cpa.composition.reduced_composition)
        elemental_refs = {str(el): ent.energy_per_atom for el, ent in full_pd.el_refs.items()}
        direct_by_phases = {  # match by frozenset of phases at the vertex (facet-name ordering may differ)
            frozenset(facet.split("-")): {
                el.symbol: round(mu - elemental_refs[el.symbol], 4) for el, mu in mu_dict.items()
            }
            for facet, mu_dict in direct_chempots.items()
        }
        assert {frozenset(lim.split("-")) for lim in full_df.index} == set(direct_by_phases)
        for limit, row in full_df.iterrows():
            direct_row = direct_by_phases[frozenset(limit.split("-"))]
            for el in ("Zr", "O", "La"):
                assert np.isclose(direct_row[el], row[el], atol=1e-3)

        # for La-ZrO2, La2Zr2O7 binds μ_La at both intrinsic facets, so each single-extrinsic-phase facet
        # should appear in the full-approach output (lifted with the limiting phase added) with matching μ:
        for limit, row in single_extrinsic_phase_limits_df.iterrows():
            phases = frozenset(limit.split("-"))
            full_limit = next(lim for lim in full_df.index if frozenset(lim.split("-")) == phases)
            for el in ("Zr", "O", "La"):
                assert np.isclose(row[el], full_df.loc[full_limit, el], atol=1e-3)

        cpa_parsed_default = chemical_potentials.CompetingPhasesAnalyzer(
            "ZrO2",
            self.La_ZrO2_path,
            single_extrinsic_phase_limits=False,  # default
        )
        pd.testing.assert_frame_equal(
            cpa_parsed_default.chempots_df,
            full_df,
            check_like=True,
            rtol=1e-5,
            atol=1e-5,
        )
        _compare_chempot_dicts(cpa_parsed_default.chempots, cpa.chempots)

    def _fabricate_Y_analogue_entries(self):
        """
        Build Y analogues of the La-bearing phases in ``self.La_ZrO2_cpa`` to
        get a 2-extrinsic dataset for testing multi-extrinsic behaviour.
        """
        extra_entries = []
        for entry in self.La_ZrO2_cpa.entries:
            if "La" in entry.composition:
                comp = Composition(
                    {"Y" if str(el) == "La" else str(el): n for el, n in entry.composition.items()}
                )
                # offset so Y phases differ slightly
                energy = entry.energy + 0.5 if len(entry.composition) > 1 else entry.energy
                ce = ComputedEntry(comp, energy)
                ce.parameters = dict(entry.parameters or {})
                ce.data = dict(entry.data or {})
                extra_entries.append(ce)
        return extra_entries

    def test_no_extrinsic_falls_through(self):
        """
        ``single_extrinsic_phase_limits`` with no extrinsic species should be a
        no-op equivalent to the intrinsic-only calculation, in either mode.
        """
        intrinsic_only = self.ZrO2_cpa.calculate_chempots(verbose=False)
        full = self.ZrO2_cpa.calculate_chempots(single_extrinsic_phase_limits=False, verbose=False)
        single = self.ZrO2_cpa.calculate_chempots(single_extrinsic_phase_limits=True, verbose=False)
        pd.testing.assert_frame_equal(intrinsic_only, full)
        pd.testing.assert_frame_equal(intrinsic_only, single)

    def test_single_extrinsic_phase_limits_with_multiple_extrinsic_species(self):
        """
        With >=2 extrinsic species and only single-extrinsic competing phases,
        the ``single_extrinsic_phase_limits=True`` approach should compute
        ``μ_X`` per species independently and produce limit keys with each
        species' limiting phase appearing exactly once, and matching the result
        for the extrinsic species parsed separately.
        """
        La_limiting_phase = "La2Zr2O7"
        Y_limiting_phase = "Y2Zr2O7"
        cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "ZrO2",
            list(self.La_ZrO2_cpa.entries) + self._fabricate_Y_analogue_entries(),
            single_extrinsic_phase_limits=True,
        )
        assert set(cpa.extrinsic_elements) == {"La", "Y"}
        assert {"La", "Y"} <= set(cpa.chempots_df.columns)
        # columns and chempot dicts ordered host-first then extrinsic, matching ``self.elements``:
        assert list(cpa.chempots_df.columns) == cpa.elements
        assert cpa.elements == ["Zr", "O", "Y", "La"]
        assert cpa.elements[: len(cpa.intrinsic_elements)] == cpa.intrinsic_elements
        for limit_key in ["limits", "limits_wrt_el_refs"]:
            for chempot_dict in cpa.chempots[limit_key].values():
                assert list(chempot_dict.keys()) == cpa.elements

        # each extrinsic element's limiting phase must appear at most once in every limit key
        for limit_key in cpa.chempots["limits_wrt_el_refs"]:
            for limiting_phase in (La_limiting_phase, Y_limiting_phase):
                assert limit_key.count(limiting_phase) <= 1, (
                    f"Limit key {limit_key!r} contains {limiting_phase!r} more than once"
                )
            assert La_limiting_phase in limit_key
            assert Y_limiting_phase in limit_key

        # μ_La must match the single-extrinsic La-only result:
        for multi_limit, multi_row in cpa.chempots_df.iterrows():
            multi_phases = set(multi_limit.split("-"))
            assert any(
                set(limit.split("-")) <= multi_phases
                and np.isclose(row[elt], multi_row[elt], atol=1e-3)
                and not np.isclose(multi_row["Y"], multi_row["La"], atol=1e-2)
                for limit, row in self.La_ZrO2_cpa.chempots_df.iterrows()
                for elt in ["Zr", "O", "La"]
            )

        # ``sort_by`` should work for any element (host or extrinsic), with chempots_df rows and
        # ``self.chempots["limits"]`` / ``["limits_wrt_el_refs"]`` keys all sharing the same order:
        for sort_el in ["Zr", "O", "La", "Y"]:
            sorted_df = cpa.calculate_chempots(sort_by=sort_el, verbose=False)
            assert sorted_df[sort_el].tolist() == sorted(sorted_df[sort_el].tolist(), reverse=True)
            assert (
                sorted_df.index.tolist()
                == list(cpa.chempots["limits"].keys())
                == list(cpa.chempots["limits_wrt_el_refs"].keys())
            )
            # column ordering preserved (host first, then extrinsic) regardless of sort_by:
            assert list(sorted_df.columns) == cpa.elements

        with pytest.raises(ValueError, match="must be one of the elements considered"):
            cpa.calculate_chempots(sort_by="Cu", verbose=False)

    def test_calculate_chempots_does_not_corrupt_intrinsic_chempots(self):
        """
        Repeated ``calculate_chempots`` calls (with extrinsic / subset /
        ``single_extrinsic_phase_limits`` / ``sort_by`` variations) must always
        leave ``self.intrinsic_chempots`` and ``self.intrinsic_chempots_df``
        consistent with the host-only intrinsic result -- only the row/key
        ordering may change with ``sort_by``.
        """
        cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "ZrO2",
            list(self.La_ZrO2_cpa.entries) + self._fabricate_Y_analogue_entries(),
        )
        # reference intrinsic values (host-only CPA, parsed independently):
        ref_chempots = deepcopy(self.ZrO2_cpa.chempots)
        ref_chempots_df = self.ZrO2_cpa.chempots_df.copy()

        def _check_intrinsic_unchanged():
            _compare_chempot_dicts(
                _canonicalise_chempot_dict(cpa.intrinsic_chempots),
                _canonicalise_chempot_dict(ref_chempots),
            )
            assert set(cpa.intrinsic_chempots_df.columns) == set(ref_chempots_df.columns)
            assert {"-".join(sorted(k.split("-"))) for k in cpa.intrinsic_chempots_df.index} == {
                "-".join(sorted(k.split("-"))) for k in ref_chempots_df.index
            }
            for limit, row in cpa.intrinsic_chempots_df.iterrows():
                ref_row = ref_chempots_df.loc[
                    next(
                        ref_lim
                        for ref_lim in ref_chempots_df.index
                        if set(ref_lim.split("-")) == set(limit.split("-"))
                    )
                ]
                for el in cpa.intrinsic_elements:
                    assert np.isclose(row[el], ref_row[el], atol=1e-5)

        for kwargs in [
            {},
            {"extrinsic": "La"},
            {"extrinsic": ["La", "Y"]},
            {"single_extrinsic_phase_limits": True},
            {"sort_by": "Zr"},
            {"sort_by": "O"},
            {"sort_by": "La"},  # extrinsic sort: must still leave intrinsic_chempots intact
            {"extrinsic": "Y", "sort_by": "Y"},
            {"extrinsic": "La", "single_extrinsic_phase_limits": True, "sort_by": "O"},
        ]:
            cpa.calculate_chempots(verbose=False, **kwargs)
            _check_intrinsic_unchanged()

    def test_calculate_chempots_extrinsic_subset(self):
        """
        With ``single_extrinsic_phase_limits=False`` (default) and
        ``extrinsic`` set to a subset of the parsed extrinsic species, only
        that subset's competing phases should enter the joint phase diagram,
        and the result should match the equivalent single-extrinsic CPA.
        """
        # construct a multi-extrinsic CPA (La + fabricated Y analogues), then check that requesting
        # ``extrinsic="La"`` (and ``extrinsic=["La"]``, ``extrinsic=Element("La")``) reproduces the
        # La-only result, while requesting ``extrinsic="Y"`` reproduces the Y-only result and excludes
        # La phases:
        cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "ZrO2",
            list(self.La_ZrO2_cpa.entries) + self._fabricate_Y_analogue_entries(),
        )
        assert set(cpa.extrinsic_elements) == {"La", "Y"}

        # La-only Y-only references for comparison: build a separate CPA from each subset of entries
        Y_only_cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "ZrO2",
            [e for e in cpa.entries if "La" not in e.composition],
        )
        assert set(Y_only_cpa.extrinsic_elements) == {"Y"}

        for extrinsic_arg in ["La", ["La"], Element("La")]:
            subset_df = cpa.calculate_chempots(extrinsic=extrinsic_arg, verbose=False)
            # columns restricted to intrinsic + La (no Y), ordered host-first then extrinsic:
            assert list(subset_df.columns) == ["Zr", "O", "La"]
            # μ values must match the La-only CPA's chempots_df:
            pd.testing.assert_frame_equal(
                subset_df,
                self.La_ZrO2_cpa.chempots_df,
                check_like=True,
                rtol=1e-5,
                atol=1e-5,
            )
            # ``self.chempots`` keys/columns mirror the requested subset (no Y):
            for limit_key in ["limits", "limits_wrt_el_refs"]:
                for chempot_dict in cpa.chempots[limit_key].values():
                    assert "Y" not in chempot_dict
                    assert set(chempot_dict.keys()) == {"Zr", "O", "La"}
            # no Y-bearing phases should appear in any limit key:
            assert all("Y" not in limit for limit in cpa.chempots["limits_wrt_el_refs"])

        # symmetric check with the Y subset:
        Y_subset_df = cpa.calculate_chempots(extrinsic="Y", verbose=False)
        assert list(Y_subset_df.columns) == ["Zr", "O", "Y"]
        pd.testing.assert_frame_equal(
            Y_subset_df,
            Y_only_cpa.chempots_df,
            check_like=True,
            rtol=1e-5,
            atol=1e-5,
        )
        assert all("La" not in limit for limit in cpa.chempots["limits_wrt_el_refs"])

        # ``intrinsic_chempots`` must be unaffected by the subset request:
        _compare_chempot_dicts(cpa.intrinsic_chempots, self.La_ZrO2_cpa.intrinsic_chempots)

    def test_calculate_chempots_missing_extrinsic_elemental_reference(self):
        """
        Extrinsic μ limits require a parsed elemental reference for that
        species.
        """
        with pytest.raises(ValueError, match="Elemental reference phase for the specified extrinsic"):
            self.ZrO2_cpa.calculate_chempots(extrinsic="La", verbose=False)

    def test_from_entries_warns_and_prunes_phases_without_elemental_reference(self):
        """
        Compounds containing an element without a parsed unary reference are
        dropped, with a warning, so intrinsic chemical potentials still build.
        """
        entries_no_la_metal = [
            e for e in self.La_ZrO2_cpa.entries if e.composition.reduced_formula != "La"
        ]
        with warnings.catch_warnings(record=True) as w:
            cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", entries_no_la_metal)

        assert any(
            "No elemental reference phase (required for chemical potential analysis) was parsed for "
            "element(s): ['La']" in str(warning.message)
            for warning in w
        )
        assert not any("La" in e.composition for e in cpa.entries)
        assert "La" not in cpa.extrinsic_elements
        assert len(cpa.elements) == 2
        pd.testing.assert_frame_equal(cpa.chempots_df, self.ZrO2_cpa.chempots_df)

    def test_from_entries_raises_when_host_element_lacks_elemental_reference(self):
        entries_no_o2 = [e for e in self.ZrO2_cpa.entries if e.composition.reduced_formula != "O2"]
        with pytest.raises(
            ValueError,
            match="No elemental reference phase was parsed for host element",
        ):
            chemical_potentials.CompetingPhasesAnalyzer("ZrO2", entries_no_o2)

    def test_from_entries_combined_duplicates(self):
        """
        Combining entries from multiple analyzers with overlapping phases drops
        the duplicate calculations, without modifying the input entries.
        """
        source_names = list(self.ZrO2_cpa.entries_dict), list(self.La_ZrO2_cpa.entries_dict)
        source_entries = self.ZrO2_cpa.entries + self.La_ZrO2_cpa.entries
        cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", source_entries)
        assert list(cpa.entries_dict) == list(self.La_ZrO2_cpa.entries_dict)  # unique names, no KeyError
        assert cpa.chempots == self.La_ZrO2_cpa.chempots
        assert (list(self.ZrO2_cpa.entries_dict), list(self.La_ZrO2_cpa.entries_dict)) == source_names
        assert not any(entry is orig for entry in cpa.entries for orig in source_entries)  # copied
        assert all(  # plain floats (not ``np.float64``) for clean ``repr``s
            type(mu) is float for limit in cpa.chempots["limits"].values() for mu in limit.values()
        )

    def test_unstable_host_chempots(self):
        """
        Test the chemical potentials parsing when the host phase is unstable.
        """
        with warnings.catch_warnings(record=True) as w:
            unstable_cpa = chemical_potentials.CompetingPhasesAnalyzer("Zr2O", self.ZrO2_path)

        _print_warning_info(w)  # for debugging
        assert (
            "Zr2O is not stable with respect to competing phases, having an energy "
            "above hull of 0.0194 eV/atom.\nFormally, this means that"
        ) in str(w[0].message)
        assert (
            "just a metastable phase.\nHere we will determine a single chemical potential 'limit' "
            "corresponding to the least unstable (i.e. closest) point on the convex hull for the host "
            "material, as an approximation for the true chemical potentials."
        ) in str(w[0].message)
        assert unstable_cpa.chempots_df.index.tolist() == ["Zr2O-ZrO2"]
        assert np.isclose(next(iter(unstable_cpa.chempots_df["Zr"])), -0.1997, atol=1e-3)
        assert np.isclose(next(iter(unstable_cpa.chempots_df["O"])), -5.3878, atol=1e-3)

        assert unstable_cpa.chempots["elemental_refs"] == self.ZrO2_parsed_chempots["elemental_refs"]
        assert len(unstable_cpa.chempots["limits"]) == 1
        assert len(unstable_cpa.chempots["limits_wrt_el_refs"]) == 1
        assert np.isclose(unstable_cpa.chempots["limits"]["Zr2O-ZrO2"]["Zr"], -10.0434, atol=1e-3)
        assert np.isclose(unstable_cpa.chempots["limits"]["Zr2O-ZrO2"]["O"], -12.3944, atol=1e-3)
        assert np.isclose(
            unstable_cpa.chempots["limits_wrt_el_refs"]["Zr2O-ZrO2"]["Zr"], -0.1997, atol=1e-3
        )
        assert np.isclose(
            unstable_cpa.chempots["limits_wrt_el_refs"]["Zr2O-ZrO2"]["O"], -5.3878, atol=1e-3
        )

        # test adjusting entry energies (e.g. calculated temperature effects) and re-initialising, as in
        # the docs example linked in the warning:
        assert (
            "https://doped.readthedocs.io/en/latest/Tips.html#formation-energy-corrections-"
            "temperature-theory"
        ) in str(w[0].message)
        entries = deepcopy(unstable_cpa.entries)
        for entry in entries:
            if entry.reduced_formula == "Zr2O":  # stabilise by more than the energy above hull
                correction = -0.03 * entry.composition.num_atoms  # adjustments are total energies (eV)
                entry.energy_adjustments.append(ManualEnergyAdjustment(correction))

        stable_cpa, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.CompetingPhasesAnalyzer, "Zr2O", entries
        )
        assert not any("not stable with respect to" in str(warning.message) for warning in w)
        assert not stable_cpa.unstable_host
        assert unstable_cpa.unstable_host  # original object unchanged
        assert stable_cpa.chempots_df.index.tolist() == ["Zr2O-ZrO2", "Zr2O-Zr3O"]
        assert np.isclose(stable_cpa.chempots_df.loc["Zr2O-ZrO2", "Zr"], -0.2208, atol=1e-3)
        assert np.isclose(stable_cpa.chempots_df.loc["Zr2O-Zr3O", "O"], -5.4837, atol=1e-3)

    def test_ext_cpa_chempots(self):
        # test accessing cpa.chempots without previously calling cpa.calculate_chempots()
        _compare_chempot_dicts(self.ZrO2_cpa.chempots, self.ZrO2_parsed_chempots)

        assert (
            self.La_ZrO2_cpa.chempots["elemental_refs"] == self.La_ZrO2_parsed_chempots["elemental_refs"]
        )

    def test_sort_by(self):
        limits_order_zr_rich = ["Zr3O-ZrO2", "ZrO2-O2"]
        chempot_df = self.ZrO2_cpa.calculate_chempots(sort_by="Zr")
        assert np.isclose(next(iter(chempot_df["Zr"])), -0.199544, atol=1e-4)
        assert np.isclose(list(chempot_df["Zr"])[1], -10.975428439999998, atol=1e-4)
        assert chempot_df.index.tolist() == limits_order_zr_rich
        assert list(self.ZrO2_cpa.chempots["limits"].keys()) == limits_order_zr_rich

        limits_order_o_rich = ["ZrO2-O2", "Zr3O-ZrO2"]
        chempot_df_o = self.ZrO2_cpa.calculate_chempots(sort_by="O")
        assert np.isclose(next(iter(chempot_df_o["O"])), 0.0, atol=1e-4)
        assert np.isclose(list(chempot_df_o["O"])[1], -5.38794, atol=1e-4)
        assert chempot_df_o.index.tolist() == limits_order_o_rich
        assert list(self.ZrO2_cpa.chempots["limits"].keys()) == limits_order_o_rich

        with pytest.raises(ValueError, match="must be one of the elements considered"):
            self.ZrO2_cpa.calculate_chempots(sort_by="M")

    def test_vaspruns(self):
        cpa = self.ZrO2_cpa
        assert len(cpa.elements) == 2

        self._general_cpa_check(cpa)
        assert cpa.chempots_df.to_dict() == self.ZrO2_chempots_df_dict

        cpa_w_subfolder = chemical_potentials.CompetingPhasesAnalyzer(
            "ZrO2", self.ZrO2_path, subfolder="vasp_std"
        )
        self._general_cpa_check(cpa_w_subfolder)
        self._compare_cpas(cpa, cpa_w_subfolder)

        with pytest.raises(FileNotFoundError) as e:
            chemical_potentials.CompetingPhasesAnalyzer("ZrO2", entries="path", subfolder="vasp_std")
        assert "No such file or directory" in str(e.value)

        with pytest.raises(TypeError) as e:
            chemical_potentials.CompetingPhasesAnalyzer("ZrO2", entries=0, subfolder="vasp_std")
        assert "`entries` must be either a path to a directory" in str(e.value)
        assert "got type <class 'int'>" in str(e.value)

        ext_cpa = self.La_ZrO2_cpa
        assert len(ext_cpa.elements) == 3
        assert len(ext_cpa.extrinsic_elements) == 1
        # sorted by num_species, then alphabetically, then by num_atoms_in_fu, then by
        # formation_energy
        assert [entry.reduced_formula for entry in ext_cpa.entries] == [
            "ZrO2",
            "La",
            "Zr",
            "O2",
            "La2O3",
            "Zr3O",
            "La2Zr2O7",
            "ZrO2",
            "Zr3O",
            "Zr2O",
            "Zr",
        ]
        assert ext_cpa.chempots_df.to_dict() == self.La_ZrO2_chempots_df_dict

        # check if it works from a list
        all_paths = []
        for entry_folder in os.listdir(self.ZrO2_path):
            if os.path.isdir(os.path.join(self.ZrO2_path, entry_folder)) and "vasp_std" in os.listdir(
                os.path.join(self.ZrO2_path, entry_folder)
            ):
                all_paths.extend(
                    os.path.join(self.ZrO2_path, entry_folder, "vasp_std", vr_file)
                    for vr_file in os.listdir(os.path.join(self.ZrO2_path, entry_folder, "vasp_std"))
                    if vr_file.startswith("vasprun.xml")
                )
        lst_cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", entries=all_paths)
        assert len(lst_cpa.elements) == 2
        assert len(lst_cpa.calc_output_paths) == 8
        self._compare_cpas(lst_cpa, cpa)
        self._general_cpa_check(lst_cpa)

        all_folders = [os.path.dirname(path) for path in all_paths]
        lst_fols_cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", entries=all_folders)
        assert len(lst_fols_cpa.elements) == 2
        self._compare_cpas(lst_fols_cpa, cpa)
        self._general_cpa_check(lst_fols_cpa)

        # list entries are not searched recursively, so a phase folder (rather than its ``vasp_std``
        # subfolder) is skipped, with a warning:
        skipped_folder = next(os.path.dirname(folder) for folder in all_folders if "Zr2O_EaH" in folder)
        entries = [skipped_folder if "Zr2O_EaH" in folder else folder for folder in all_folders]
        skip_cpa, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.CompetingPhasesAnalyzer, "ZrO2", entries=entries
        )
        assert len(skip_cpa.calc_output_paths) == 7
        assert any(
            "vasprun.xml files could not be found in the following directories, and so they will be "
            f"skipped for parsing:\n{skipped_folder}" in str(warning.message)
            for warning in w
        )

    def test_vaspruns_hidden_files(self):
        with open(f"{self.ZrO2_path}/._OUTCAR", "w") as f:
            f.write("test pop")
        with open(f"{self.ZrO2_path}/._vasprun.xml", "w") as f:
            f.write("test pop")
        with open(f"{self.ZrO2_path}/._LOCPOT", "w") as f:
            f.write("test pop")
        with open(f"{self.ZrO2_path}/.DS_Store", "w") as f:
            f.write("test pop")

        with warnings.catch_warnings(record=True) as w:
            chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.ZrO2_path)
        _print_warning_info(w)  # for debugging
        assert not w

        for i in ["._OUTCAR", "._vasprun.xml", "._LOCPOT", ".DS_Store"]:
            if_present_rm(f"{self.ZrO2_path}/{i}")

    def test_vaspruns_none_parsed(self):
        with (
            tempfile.TemporaryDirectory() as empty_dir,
            pytest.raises(FileNotFoundError, match=r"No vasprun\.xml"),
        ):
            chemical_potentials.CompetingPhasesAnalyzer("ZrO2", empty_dir)

    def test_recursive_vasprun_discovery(self):
        """
        Test that vaspruns are found recursively and subfolder auto-detection
        (subfolder=None) picks vasp_std when present.
        """
        cpa_default = chemical_potentials.CompetingPhasesAnalyzer(
            "ZrO2", self.ZrO2_path, subfolder="vasp_std"
        )
        cpa_auto = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.ZrO2_path, subfolder=None)
        self._compare_cpas(cpa_default, cpa_auto)

    def _build_mixed_subfolder_tree(self, tmp_path):
        """
        Build a directory tree with vaspruns in different subfolders.

        Layout under ``tmp_path``::

            ZrO2_EaH_0.0/vasp_ncl/vasprun.xml.gz  (from ZrO2_EaH_0.0)
            Zr_EaH_0.0/vasp_ncl/vasprun.xml.gz    (from Zr_EaH_0.0)
            O2_EaH_0.0/vasp_ncl/vasprun.xml.gz     (from O2_EaH_0.0)
            Zr3O_EaH_0.0/vasp_std/vasprun.xml.gz  (should be IGNORED by vasp_ncl)

        Returns the set of vasp_ncl vasprun paths (as resolved strings).
        """
        src = self.ZrO2_path
        ncl_phases = ["ZrO2_EaH_0.0", "Zr_EaH_0.0", "O2_EaH_0.0"]
        std_decoy = "Zr3O_EaH_0.0"

        ncl_paths = []
        for phase in ncl_phases:
            dest_dir = os.path.join(tmp_path, phase, "vasp_ncl")
            os.makedirs(dest_dir)
            dest = os.path.join(dest_dir, "vasprun.xml.gz")
            shutil.copy2(os.path.join(src, phase, "vasp_std", "vasprun.xml.gz"), dest)
            ncl_paths.append(os.path.realpath(dest))

        decoy_dir = os.path.join(tmp_path, std_decoy, "vasp_std")
        os.makedirs(decoy_dir)
        shutil.copy2(
            os.path.join(src, std_decoy, "vasp_std", "vasprun.xml.gz"),
            os.path.join(decoy_dir, "vasprun.xml.gz"),
        )
        return set(ncl_paths)

    def test_explicit_subfolder_ignores_others(self):
        """
        When ``subfolder="vasp_ncl"`` is given, vaspruns under ``vasp_std``
        must not be parsed.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            ncl_paths = self._build_mixed_subfolder_tree(tmp_dir)
            cpa, _stdout, w = _run_func_and_capture_stdout_warnings(
                chemical_potentials.CompetingPhasesAnalyzer, "ZrO2", tmp_dir, subfolder="vasp_ncl"
            )
            assert set(map(os.path.realpath, cpa.calc_output_paths)) == ncl_paths
            assert len(cpa.calc_output_paths) == 3
            # the ignored phase folder (no ``vasp_ncl`` subfolder) is warned about:
            assert any(
                f"vasprun.xml files could not be found in the following directories (in {tmp_dir}), and "
                "so they will be skipped for parsing:\nZr3O_EaH_0.0/vasp_ncl" in str(warning.message)
                for warning in w
            )

    def test_subfolder_auto_detect_picks_highest_priority(self):
        """
        With both ``vasp_ncl`` and ``vasp_std`` subfolders present,
        ``subfolder=None`` must auto-pick ``vasp_ncl`` (highest priority).
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            ncl_paths = self._build_mixed_subfolder_tree(tmp_dir)
            cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", tmp_dir)  # subfolder=None by default
            assert set(map(os.path.realpath, cpa.calc_output_paths)) == ncl_paths
            assert len(cpa.calc_output_paths) == 3

        with tempfile.TemporaryDirectory() as tmp_dir:
            ncl_paths = self._build_mixed_subfolder_tree(tmp_dir)
            cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", tmp_dir, subfolder=None)
            assert set(map(os.path.realpath, cpa.calc_output_paths)) == ncl_paths
            assert len(cpa.calc_output_paths) == 3

    def test_subfolder_not_found_warning_and_fallback(self):
        """
        If the requested subfolder doesn't exist, a warning is emitted and all
        discovered vaspruns are used as a fallback.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            src = self.ZrO2_path
            for phase in ["ZrO2_EaH_0.0", "Zr_EaH_0.0", "O2_EaH_0.0"]:
                dest_dir = os.path.join(tmp_dir, phase, "vasp_std")
                os.makedirs(dest_dir)
                shutil.copy2(
                    os.path.join(src, phase, "vasp_std", "vasprun.xml.gz"),
                    os.path.join(dest_dir, "vasprun.xml.gz"),
                )

            with warnings.catch_warnings(record=True) as w:
                cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", tmp_dir, subfolder="vasp_ncl")
            _print_warning_info(w)
            assert any("No vasprun.xml files found in 'vasp_ncl'" in str(wn.message) for wn in w)
            assert len(cpa.calc_output_paths) == 3

    def test_no_subfolder_flat_layout(self):
        """
        When vaspruns live directly in phase folders (no subfolder),
        ``subfolder=None`` should detect ``"."`` and parse all of them.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            src = self.ZrO2_path
            for phase in ["ZrO2_EaH_0.0", "Zr_EaH_0.0", "O2_EaH_0.0"]:
                dest_dir = os.path.join(tmp_dir, phase)
                os.makedirs(dest_dir)
                shutil.copy2(
                    os.path.join(src, phase, "vasp_std", "vasprun.xml.gz"),
                    os.path.join(dest_dir, "vasprun.xml.gz"),
                )

            cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", tmp_dir)
            assert len(cpa.calc_output_paths) == 3

    def test_subfolder_dot_ignores_nested_outputs(self):
        """
        ``subfolder="."`` should only parse outputs directly in the phase
        folders, not nested ones, and ``kpoint_converge`` calculations should
        always be ignored (also when auto-detecting the subfolder).
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            phases = ["ZrO2_EaH_0.0", "Zr_EaH_0.0", "O2_EaH_0.0"]
            other_phases = ["ZrO2_EaH_0.009", "Zr_EaH_0.016", "Zr3O_EaH_0.0"]  # as convergence tests
            for phase, other_phase in zip(phases, other_phases, strict=True):
                for source, dest_dir in [(phase, phase), (other_phase, f"{phase}/kpoint_converge/k1,1,1")]:
                    os.makedirs(os.path.join(tmp_dir, dest_dir), exist_ok=True)
                    shutil.copy2(
                        os.path.join(self.ZrO2_path, source, "vasp_std", "vasprun.xml.gz"),
                        os.path.join(tmp_dir, dest_dir, "vasprun.xml.gz"),
                    )

            for subfolder in [".", None]:
                cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", tmp_dir, subfolder=subfolder)
                assert len(cpa.calc_output_paths) == len(cpa.entries) == 3
                assert not any("kpoint_converge" in path for path in cpa.calc_output_paths)

    def test_vasprun_list_without_gz_suffix(self):
        """
        Listed ``vasprun.xml`` paths for which only the ``.gz`` file exists
        should be parsed, with the default (automatic) ``processes`` choice.
        """
        vasprun_paths = [path.removesuffix(".gz") for path in self.ZrO2_cpa.calc_output_paths]
        cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", vasprun_paths)
        assert len(cpa.entries) == len(self.ZrO2_cpa.entries)

    def test_vasprun_list_file_paths_and_empty_entries(self):
        """
        Listed ``vasprun.xml(.gz)`` files with non-standard names should be
        parsed, and an empty ``entries`` list should give an informative error.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            vasprun_paths = list(self.ZrO2_cpa.calc_output_paths)
            renamed_path = os.path.join(tmpdir, "renamed_vr.xml.gz")
            shutil.copyfile(vasprun_paths[0], renamed_path)
            cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", [renamed_path, *vasprun_paths[1:]])
        assert len(cpa.entries) == len(self.ZrO2_cpa.entries)

        with pytest.raises(ValueError) as exc:
            chemical_potentials.CompetingPhasesAnalyzer("ZrO2", [])
        assert "`entries` is empty!" in str(exc.value)

    def test_entries_input_not_reordered_and_plain_entries(self):
        r"""
        The input ``entries`` list should not be re-ordered, and plain
        ``ComputedEntry``\s (no structures) with mismatching ``ISIF`` should be
        parsed fine.
        """
        entries = deepcopy(self.ZrO2_cpa.entries)[::-1]
        entry_ids = [id(entry) for entry in entries]
        chemical_potentials.CompetingPhasesAnalyzer("ZrO2", entries)
        assert entry_ids == [id(entry) for entry in entries]

        plain_entries = [
            ComputedEntry(entry.composition, entry.energy, data=deepcopy(entry.data)) for entry in entries
        ]
        plain_entries[1].data["incar"]["ISIF"] = 7  # mismatching ``ISIF``, with unknown cell volumes
        cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", plain_entries)
        assert cpa.chempots == self.ZrO2_cpa.chempots

    def test_single_extrinsic_phase_limits_stored_and_serialised(self):
        """
        ``single_extrinsic_phase_limits`` should be retained upon reloading,
        ``chempots_df`` should match ``chempots`` after re-calculating, and
        only the considered elements should be in ``elemental_refs``.
        """
        cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "ZrO2", self.La_ZrO2_path, single_extrinsic_phase_limits=True
        )
        single_limits = ["ZrO2-O2-La2Zr2O7", "Zr3O-ZrO2-La2Zr2O7"]
        assert list(cpa.chempots["limits"]) == list(cpa.chempots_df.index) == single_limits
        assert set(cpa.chempots["elemental_refs"]) == {"Zr", "O", "La"}

        cpa.to_json("cpa.json")
        reloaded_cpa = chemical_potentials.CompetingPhasesAnalyzer.from_json("cpa.json")
        assert reloaded_cpa.single_extrinsic_phase_limits
        assert reloaded_cpa.chempots == cpa.chempots

        cpa.calculate_chempots(sort_by="Zr", verbose=False)  # defaults to the initialisation choice
        assert list(cpa.chempots["limits"]) == list(cpa.chempots_df.index) == single_limits[::-1]

        cpa.calculate_chempots(single_extrinsic_phase_limits=False, sort_by="Zr", verbose=False)  # joint
        assert list(cpa.chempots_df.index) == list(cpa.chempots["limits"])
        assert list(cpa.chempots["limits"]) == ["Zr3O-ZrO2-La2Zr2O7", "ZrO2-O2-La2Zr2O7"]  # Zr-rich first
        assert cpa.chempots_df["Zr"].is_monotonic_decreasing

    def test_single_extrinsic_phase_limits_co_doping_warning(self):
        """
        Co-doping phases (with multiple extrinsic species) are not considered
        with ``single_extrinsic_phase_limits=True``, which should be warned.
        """
        entries = deepcopy(self.La_ZrO2_cpa.entries)
        for entry in self.La_ZrO2_cpa.entries:  # add (fake) Y analogues of La phases, and a La-Y phase
            if "La" in entry.composition:
                y_comp = Composition(entry.composition.formula.replace("La", "Y"))
                entries.append(ComputedEntry(y_comp, entry.energy + 0.5 * (len(entry.composition) > 1)))
        la2o3 = next(entry for entry in self.La_ZrO2_cpa.entries if entry.reduced_formula == "La2O3")
        entries.append(ComputedEntry("LaYO3", 5 * la2o3.energy_per_atom))

        with warnings.catch_warnings(record=True) as w:
            cpa = chemical_potentials.CompetingPhasesAnalyzer(
                "ZrO2", entries, single_extrinsic_phase_limits=True
            )
        _print_warning_info(w)  # for debugging
        assert len(w) == 1
        assert (
            "Competing phases containing both La and other extrinsic species (['LaYO3_NA_EaH_0']) are not "
            "considered with `single_extrinsic_phase_limits=True`"
        ) in str(w[0].message)

        with warnings.catch_warnings(record=True) as w:  # not with joint approach, or if Y not included
            cpa.calculate_chempots(single_extrinsic_phase_limits=False, verbose=False)
            cpa.calculate_chempots(extrinsic="La", single_extrinsic_phase_limits=True, verbose=False)
        _print_warning_info(w)  # for debugging
        assert not w

    def test_calculate_chempots_input_handling(self):
        """
        Host elements given as ``extrinsic`` are ignored (they are always
        included).
        """
        for single_extrinsic_phase_limits in [True, False]:
            chempots_df = self.La_ZrO2_cpa.calculate_chempots(
                extrinsic="O", single_extrinsic_phase_limits=single_extrinsic_phase_limits, verbose=False
            )
            assert list(chempots_df.columns) == ["Zr", "O"]
            assert self.La_ZrO2_cpa.chempots == self.La_ZrO2_cpa.intrinsic_chempots

    def test_entry_names_regenerated_with_updated_energies(self):
        """
        Entries reused after energy adjustments should be re-named according to
        their updated energies above hull.
        """
        entries = deepcopy(self.ZrO2_cpa.entries)
        adjusted_entry = next(
            e for e in entries if e.name == "ZrO2" and e.data["energy_above_hull"] > 5e-3
        )
        old_name, old_eah = adjusted_entry.data["doped_name"], adjusted_entry.data["energy_above_hull"]
        adjusted_entry.energy_adjustments.append(
            ManualEnergyAdjustment(-0.004 * adjusted_entry.composition.num_atoms)  # 4 meV/atom lower
        )
        cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", entries)
        new_entry = next(entry for entry in cpa.entries if entry.entry_id == adjusted_entry.entry_id)
        assert np.isclose(new_entry.data["energy_above_hull"], old_eah - 0.004, atol=1e-6)
        new_name = f"{old_name.split('_EaH_')[0]}_EaH_{round(old_eah - 0.004, 3)}"
        assert new_entry.data["doped_name"] == new_name
        assert new_entry.data["doped_name"] != old_name
        other_names = {entry.data["doped_name"] for entry in entries} - {old_name}
        assert other_names < set(cpa.entries_dict)  # other entry names unchanged

    def test_find_calc_outputs_shared_helper(self):
        """
        Direct tests for the shared ``_find_calc_outputs`` and
        ``_get_calc_files_df`` helpers in ``doped.io.vasp.outputs``.
        """
        from pathlib import Path

        calc_df = _get_calc_files_df(Path(self.ZrO2_path))
        assert not calc_df.empty
        assert set(calc_df["filename"].unique()) == {"vasprun.xml.gz"}
        assert len(calc_df["folder_in_root"].unique()) == 8

        calc_df, folders, subfolder = _find_calc_outputs(self.ZrO2_path)
        assert not calc_df.empty
        assert len(folders) == 8
        assert subfolder == "vasp_std"

        calc_df, folders, subfolder = _find_calc_outputs(self.ZrO2_path, subfolder="vasp_gam")
        assert not calc_df.empty
        assert subfolder == "vasp_gam"

        with tempfile.TemporaryDirectory() as empty_dir:
            calc_df, folders, subfolder = _find_calc_outputs(empty_dir)
            assert calc_df.empty
            assert folders == []
            assert subfolder == "."

        with tempfile.TemporaryDirectory() as tmp_dir:
            self._build_mixed_subfolder_tree(tmp_dir)
            calc_df, folders, subfolder = _find_calc_outputs(tmp_dir)  # auto subfolder detection
            assert subfolder == "vasp_ncl"

    def test_capitalised_relax_singlepoint_subfolders(self):
        """
        ``CompetingPhases`` writes ``Relax``/``SinglePoint`` subfolders by
        default; auto-detection should return the on-disk (capitalised) name
        and parse only the ``SinglePoint`` outputs, rather than falling back to
        parsing both outputs for each phase.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            for phase in ["ZrO2_EaH_0.0", "Zr_EaH_0.0", "O2_EaH_0.0"]:
                for sub in ["Relax", "SinglePoint"]:
                    os.makedirs(os.path.join(tmp_dir, phase, sub))
                    vasprun_path = os.path.join(self.ZrO2_path, phase, "vasp_std", "vasprun.xml.gz")
                    shutil.copy2(vasprun_path, os.path.join(tmp_dir, phase, sub))

            assert _find_calc_outputs(tmp_dir)[2] == "SinglePoint"  # on-disk name, not lower-cased
            for subfolder in [None, "singlepoint"]:  # auto-detected and explicit (case-insensitive)
                cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", tmp_dir, subfolder=subfolder)
                assert len(cpa.calc_output_paths) == 3  # 6 if falling back to all outputs
                assert all("SinglePoint" in path for path in cpa.calc_output_paths)

    def test_latex_table(self):
        cpa = self.ZrO2_cpa

        def _test_latex_table(cpa=cpa, ref_filename="default.tex", **kwargs):
            return_str, stdout, w = _run_func_and_capture_stdout_warnings(cpa.to_LaTeX_table, **kwargs)
            assert not stdout
            assert not w

            with open(f"{data_dir}/ZrO2_LaTeX_Tables/test.tex", "w+") as f:
                f.write(return_str)

            with (
                open(f"{data_dir}/ZrO2_LaTeX_Tables/{ref_filename}") as reference_f,
                open(f"{data_dir}/ZrO2_LaTeX_Tables/test.tex") as test_f,
            ):
                assert reference_f.read() == test_f.read()

        for kwargs, ref_filename in [
            ({}, "default.tex"),
            ({"splits": 2}, "splits_2.tex"),
            ({"prune_polymorphs": False}, "no_prune.tex"),
        ]:
            _test_latex_table(ref_filename=ref_filename, **kwargs)

        _test_latex_table(self.La_ZrO2_cpa, "La_default.tex")

        with pytest.raises(ValueError):
            cpa.to_LaTeX_table(splits=3)

    def test_get_formation_energy_df(self):
        cpa = self.ZrO2_cpa

        def _check_ZrO2_form_e_df(
            form_e_df, skip_rounding=False, include_raw_energies=False, prune_polymorphs=False
        ):
            if prune_polymorphs:
                assert (
                    len(form_e_df) == 5
                )  # only ground states of each phase (including Zr2O with EaH > 0)

            assert form_e_df.index.to_numpy().tolist() == (
                self.ZrO2_entry_list if not prune_polymorphs else [*self.ZrO2_entry_list[:4], "Zr2O"]
            )
            space_groups = ["P2_1/c", "P6_3/mmc", "P4/mmm", "R-3c", "Pbca", "P6_322", "P312", "Ibam"]
            assert form_e_df["Space Group"].to_numpy().tolist() == (
                space_groups if not prune_polymorphs else [*space_groups[:4], "P312"]
            )
            assert np.allclose(form_e_df["Energy above Hull (eV/atom)"].to_numpy()[:4], 0)  # stable phases

            _check_form_e_df(cpa, form_e_df, skip_rounding, include_raw_energies, prune_polymorphs)

        for kwargs in [
            {},
            {"skip_rounding": True},
            {"include_raw_energies": True},
            {"skip_rounding": True, "include_raw_energies": True},
            {"prune_polymorphs": True},
            {"prune_polymorphs": True, "skip_rounding": True, "include_raw_energies": True},
        ]:
            _check_ZrO2_form_e_df(cpa.get_formation_energy_df(**kwargs), **kwargs)

        la_cpa = chemical_potentials.CompetingPhasesAnalyzer(
            composition="ZrO2",
            entries=self.La_ZrO2_path,
        )
        la_form_e_df = la_cpa.get_formation_energy_df()
        assert len(la_form_e_df) == len(la_cpa.entries)
        assert la_form_e_df.index.to_numpy()[1] == "La"
        assert la_form_e_df.loc["La"].tolist() == ["P6_3/mmc", 0.0, 0.0, 0.0, "10x10x3"]
        assert la_form_e_df.iloc[4].tolist() == ["Ia-3", 0.0, -18.017, -3.603, "3x3x3"]  # La2O3
        assert la_form_e_df.iloc[6].tolist() == ["Fd-3m", 0.0, -40.877, -3.716, "3x3x3"]  # La2Zr2O7

    def test_repr(self):
        cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.ZrO2_path)
        assert (
            "doped CompetingPhasesAnalyzer for bulk composition ZrO2 with 8 entries (in self.entries):"
            in repr(cpa)
        )
        for entry in cpa.entries:
            assert entry.data.get("doped_name", "N/A") in repr(cpa)
        assert "Available attributes:" in repr(cpa)
        assert "Available methods:" in repr(cpa)

        la_cpa = chemical_potentials.CompetingPhasesAnalyzer(
            composition="ZrO2",
            entries=self.La_ZrO2_path,
        )
        assert (
            "doped CompetingPhasesAnalyzer for bulk composition ZrO2 with 11 entries (in self.entries):"
            in repr(la_cpa)
        )
        for entry in la_cpa.entries:
            assert entry.data.get("doped_name", "N/A") in repr(la_cpa)
        assert "Available attributes:" in repr(la_cpa)
        assert "Available methods:" in repr(la_cpa)

    def _compare_cpas(self, cpa_a, cpa_b):
        def cleanse_entries(entries):
            """
            ``Vasprun.get_computed_entry`` sets the ``entry_id`` to
            f"vasprun-{datetime.now(tz=timezone.utc)}", so remove to allow
            comparison.
            """
            for entry in entries:
                entry.entry_id = None
            return entries

        for attr in [
            "entries",
            "chempots",
            "extrinsic_elements",
            "elements",
            "calc_output_paths",
            "parsed_folders",
            "unstable_host",
            "bulk_entry",
            "composition",
            "phase_diagram",
            "chempots_df",
        ]:
            print(f"Checking {attr}")
            if attr == "chempots_df":
                assert cpa_a.chempots_df.equals(cpa_b.chempots_df)
            elif attr == "phase_diagram":
                assert cleanse_entries(cpa_a.phase_diagram.entries) == cleanse_entries(
                    cpa_b.phase_diagram.entries
                )
            elif attr == "entries":
                assert cleanse_entries(cpa_a.entries) == cleanse_entries(cpa_b.entries)
            elif attr in ("calc_output_paths", "parsed_folders"):  # path separators can mix on Windows
                assert sorted(map(os.path.normpath, getattr(cpa_a, attr))) == sorted(
                    map(os.path.normpath, getattr(cpa_b, attr))
                )
            else:
                assert getattr(cpa_a, attr) == getattr(cpa_b, attr)

    def _general_cpa_check(self, cpa):
        intrinsic_el_refs = cpa.intrinsic_chempots["elemental_refs"]
        assert isinstance(next(iter(intrinsic_el_refs.keys())), str)
        for chempots_df in [cpa.chempots_df, cpa.calculate_chempots()]:
            for el_ref in intrinsic_el_refs:
                assert el_ref in chempots_df.columns

        _check_entries_dict_behaviour(cpa)  # test dict behaviour

        # test formation energy df:
        for kwargs in [
            {},
            {"skip_rounding": True},
            {"include_raw_energies": True},
            {"skip_rounding": True, "include_raw_energies": True},
            {"prune_polymorphs": True},
            {"prune_polymorphs": True, "skip_rounding": True, "include_raw_energies": True},
        ]:
            _check_form_e_df(cpa, cpa.get_formation_energy_df(**kwargs), **kwargs)

        # test chempots dict:
        assert isinstance(cpa.chempots, dict)
        # limits is equal to limits_wrt_el_refs + elemental_refs:
        for limit_name, limit_dict in cpa.chempots["limits"].items():
            for elt_name, elt_value in limit_dict.items():
                assert np.isclose(
                    elt_value,
                    cpa.chempots["limits_wrt_el_refs"][limit_name][elt_name]
                    + cpa.chempots["elemental_refs"][elt_name],
                )

        # test to/from dict:
        cpa_dict = cpa.as_dict()
        cpa_from_dict = chemical_potentials.CompetingPhasesAnalyzer.from_dict(cpa_dict)
        self._compare_cpas(cpa, cpa_from_dict)

        dumpfn(cpa_dict, "cpa.json")
        reloaded_cpa = loadfn("cpa.json")
        self._compare_cpas(cpa, reloaded_cpa)

        cpa.to_json("cpa.json")
        self._compare_cpas(cpa, chemical_potentials.CompetingPhasesAnalyzer.from_json("cpa.json"))

    def test_general_cpa_reloading(self):
        with warnings.catch_warnings(record=True) as w:
            cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.ZrO2_path)
        _print_warning_info(w)  # for debugging
        assert not w
        self._general_cpa_check(cpa)
        cpa.to_json()  # default filename (compressed)
        json_cpa = chemical_potentials.CompetingPhasesAnalyzer.from_json(
            "ZrO2_competing_phases_analyzer.json.gz"
        )
        self._compare_cpas(cpa, json_cpa)

        with warnings.catch_warnings(record=True) as w:
            la_cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.La_ZrO2_path)
        _print_warning_info(w)  # for debugging
        assert not w
        self._general_cpa_check(la_cpa)

    def test_mismatching_incar_warnings(self):
        """
        Test warnings for mismatching INCAR settings.

        No warnings for ZrO2 / La_ZrO2 already checked in
        ``self.test_general_cpa_reloading()`` above.
        """
        # convert to mismatching O2 calc:
        shutil.move(
            f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",
            f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/orig_vr.xml.gz",
        )
        shutil.move(
            f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/mismatching_incar_vr.xml.gz",
            f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",
        )

        with warnings.catch_warnings(record=True) as w:
            cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.ZrO2_path)
        _print_warning_info(w)  # for debugging
        expected_mismatching_info = [
            "There are mismatching INCAR tags",
            "['O2_P4/mmm_EaH_0']:",
            "Where ZrO2_P2_1/c_EaH_0 was used as the reference entry calculation.",
            "[('LREAL', 'Auto      ! projection operators: autom', False), ('HFSCREEN', 0.20786986, 0.2)]",
        ]
        assert all(any(i in str(warning.message) for warning in w) for i in expected_mismatching_info)
        self._general_cpa_check(cpa)

        # test no warning with check_compatibility=False:
        with warnings.catch_warnings(record=True) as w:
            cpa = chemical_potentials.CompetingPhasesAnalyzer(
                "ZrO2", self.ZrO2_path, check_compatibility=False
            )
        _print_warning_info(w)  # for debugging
        assert not w
        self._general_cpa_check(cpa)

        # test with extrinsic case:
        shutil.copyfile(
            f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",  # this is mismatching vr
            f"{self.La_ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",
        )

        with warnings.catch_warnings(record=True) as w:
            la_cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.La_ZrO2_path)
        _print_warning_info(w)  # for debugging
        assert all(any(i in str(warning.message) for warning in w) for i in expected_mismatching_info)
        self._general_cpa_check(la_cpa)

        with warnings.catch_warnings(record=True) as w:
            MgO_cpa = chemical_potentials.CompetingPhasesAnalyzer("MgO", self.MgO_path)
        _print_warning_info(w)  # for debugging
        assert all(
            any(i in str(warning.message) for warning in w)
            for i in [
                "There are mismatching INCAR tags",
                "['Mg_P6_3/mmc_EaH_0']:",
                "[('ENCUT', 585.0, 450.0)]",
                "Where MgO_Fm-3m_EaH_0 was used as the reference entry calculation.",
            ]
        )
        self._general_cpa_check(MgO_cpa)

    def test_competing_phase_pressures(self):
        """
        Test that the final pressures of VASP competing phase calculations are
        parsed (when the stress was calculated), that large residual pressures
        are warned about (outside asymmetric bounds, sorted by magnitude, and
        only with ``check_compatibility=True``).
        """

        def first_ionic_step_entry(path, **data):  # real phase at its unrelaxed (MP) lattice
            first_step = Vasprun(path, parse_dos=False, parse_eigen=False).ionic_steps[0]
            return ComputedStructureEntry(
                first_step["structure"],
                first_step["electronic_steps"][-1]["e_0_energy"],  # (ionic-step value can be 0)
                data={"pressure": float(np.trace(first_step["stress"]) / 30), **data},  # GPa
            )

        zro2_path = f"{self.ZrO2_path}/ZrO2_EaH_0.0/vasp_std/vasprun.xml.gz"
        ytos_path = f"{EXAMPLE_DIR}/YTOS/Bulk/vasprun.xml.gz"  # (ENCUT = 0.75 x ENMAX; large Pulay stress)
        zro2, ytos = (get_competing_phase_entry(path) for path in [zro2_path, ytos_path])
        for entry, path in [(zro2, zro2_path), (ytos, ytos_path)]:
            vasprun = Vasprun(path, parse_dos=False, parse_eigen=False)
            assert entry.data["pressure"] == pytest.approx(
                np.trace(vasprun.ionic_steps[-1]["stress"]) / 30
            )
        assert abs(zro2.data["pressure"]) < 0.1  # relaxed (ISIF = 3)
        assert ytos.data["pressure"] == pytest.approx(-17.37, abs=0.01)

        # no stress calculated (hybrid DFT calculation with ISIF unset, i.e. ISIF = 0), so no pressure:
        cdte = get_competing_phase_entry(f"{vasp_data_dir}/CdTe/CdTe_prim_k101010_dos_vr.xml.gz")
        assert "pressure" not in cdte.data

        # first ionic steps of real relaxations, at their unrelaxed lattices; ZrO2 without a folder:
        la_path = f"{EXAMPLE_DIR}/La_ZrO2_CompetingPhases/La_EaH_0.0/vasp_std/vasprun.xml.gz"
        la = first_ionic_step_entry(la_path, folder="La_EaH_0.0")
        mgo = first_ionic_step_entry(
            f"{EXAMPLE_DIR}/MgO/CompetingPhases/MgO_Fm-3m_EaH_0/vasp_std/vasprun.xml.gz", folder="MgO"
        )
        polymorph = first_ionic_step_entry(f"{self.ZrO2_path}/ZrO2_EaH_0.009/vasp_std/vasprun.xml.gz")
        assert polymorph.data["pressure"] < -5
        assert mgo.data["pressure"] == pytest.approx(-0.99, abs=0.01)  # within the bounds
        # and just inside (MgO after a lower-cutoff relaxation, La2O3) and outside (Zr3O) the bounds:
        mgo_tight = first_ionic_step_entry(
            f"{EXAMPLE_DIR}/MgO/Dielectric/Ionic/Relax_tight/vasprun.xml.gz"
        )
        la2o3_path = f"{EXAMPLE_DIR}/La_ZrO2_CompetingPhases/La2O3_EaH_0.0/vasp_std/vasprun.xml.gz"
        la2o3 = first_ionic_step_entry(la2o3_path)
        zr3o_path = f"{self.ZrO2_path}/Zr3O_EaH_0.004/vasp_std/vasprun.xml.gz"
        zr3o = first_ionic_step_entry(zr3o_path, folder="Zr3O_EaH_0.004")
        assert mgo_tight.data["pressure"] == pytest.approx(0.97, abs=0.01)
        assert la2o3.data["pressure"] == pytest.approx(-2.10, abs=0.01)
        assert zr3o.data["pressure"] == pytest.approx(-3.46, abs=0.01)

        _, _, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials._check_entry_pressures,
            [mgo, mgo_tight, la, la2o3, zro2, cdte, polymorph, zr3o, ytos],
        )
        assert len(w) == 1
        message = str(w[0].message)
        min_pressure, max_pressure = chemical_potentials._PRESSURE_RANGE_GPA
        assert message.startswith(
            f"There are large final pressures (P < {min_pressure} GPa or P > {max_pressure} GPa) for"
        )
        assert message.split("(positive = compressive stress):\n")[1].splitlines() == [  # sorted by |P|
            f"{ytos.name} ({ytos.data['folder']}): -17.37 GPa",
            f"ZrO2: {polymorph.data['pressure']:+.2f} GPa",
            "Zr3O (Zr3O_EaH_0.004): -3.46 GPa",
            "La (La_EaH_0.0): +1.21 GPa",
        ]

        # pressures parsed for all phases in a real analysis, with no warnings for these relaxed phases:
        cpa, _, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.CompetingPhasesAnalyzer, "ZrO2", self.ZrO2_path
        )
        assert not w
        assert all(abs(entry.data["pressure"]) < 0.1 for entry in cpa.entries)

        # but warned about in the analysis for the polymorph at its unrelaxed lattice (with checks on):
        entries = [e for e in cpa.entries if "ZrO2_EaH_0.009" not in e.data["folder"]] + [polymorph]
        for check_compatibility in [True, False]:
            _, _, w = _run_func_and_capture_stdout_warnings(
                chemical_potentials.CompetingPhasesAnalyzer,
                "ZrO2",
                entries=entries,
                check_compatibility=check_compatibility,
            )
            expected = [f"ZrO2: {polymorph.data['pressure']:+.2f} GPa"] if check_compatibility else []
            assert [str(x.message).split("(positive = compressive stress):\n")[1] for x in w] == expected

    def test_mismatching_potcar_warnings(self):
        """
        Test warnings for mismatching POTCAR settings.

        No warnings for ZrO2 / La_ZrO2 already checked in
        ``self.test_general_cpa_reloading()`` above.
        """
        # convert to mismatching O2 calc, with fake "O_h" POTCAR:
        shutil.move(
            f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",
            f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/orig_vr.xml.gz",
        )
        shutil.move(
            f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/mismatching_potcar_vr.xml.gz",
            f"{self.ZrO2_path}/O2_EaH_0.0/vasp_std/vasprun.xml.gz",
        )

        with warnings.catch_warnings(record=True) as w:
            cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.ZrO2_path)
        _print_warning_info(w)  # for debugging
        assert all(
            any(i in str(warning.message) for warning in w)
            for i in [
                "There are mismatching POTCAR symbols",
                (
                    "Where ZrO2_P2_1/c_EaH_0 (or, for elements absent from it, the lowest energy above "
                    "hull entry containing that element) was used as the reference entry calculation."
                ),
                (
                    "O2_P4/mmm_EaH_0: [[{'titel': 'PAW_PBE O_h 08Apr2002_Fake', 'hash': None, "
                    "'summary_stats': {}}], [{'titel': 'PAW_PBE O 08Apr2002', 'hash': None, "
                    "'summary_stats': {}}]]"
                ),
            ]
        )
        self._general_cpa_check(cpa)

        # test no warning with check_compatibility=False:
        with warnings.catch_warnings(record=True) as w:
            cpa = chemical_potentials.CompetingPhasesAnalyzer(
                "ZrO2", self.ZrO2_path, check_compatibility=False
            )
        _print_warning_info(w)  # for debugging
        assert not w
        self._general_cpa_check(cpa)

    def test_compatibility_warnings_names_extrinsic_potcars_and_reloading(self):
        r"""
        Compatibility warnings should identify entries by their ``doped`` names
        (distinguishing polymorphs), flag ``METAGGA`` mismatches, compare the
        ``POTCAR``\s of extrinsic species (absent from the host) across phases,
        and not be re-emitted upon reloading.
        """
        entries = deepcopy(self.La_ZrO2_cpa.entries)
        for entry in entries:
            if entry.data["doped_name"] == "ZrO2_Pbca_EaH_0.008":  # metastable polymorph
                entry.data["incar"]["METAGGA"] = "R2scan"
            elif entry.data["doped_name"] == "La2O3_Ia-3_EaH_0":  # extrinsic species POTCAR mismatch
                entry.data["potcar_symbols"][0]["titel"] = "PAW_PBE La_s 06Sep2000"

        with warnings.catch_warnings(record=True) as w:
            cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", entries)
        _print_warning_info(w)  # for debugging
        assert len(w) == 2
        assert "['ZrO2_Pbca_EaH_0.008']:\n[('METAGGA', 'R2scan', 'None')]" in str(w[0].message)
        assert (
            "La2O3_Ia-3_EaH_0: [[{'titel': 'PAW_PBE La_s 06Sep2000', 'hash': None, 'summary_stats': {}}], "
            "[{'titel': 'PAW_PBE La 06Sep2000', 'hash': None, 'summary_stats': {}}]]"
        ) in str(w[1].message)

        with warnings.catch_warnings(record=True) as w:  # not re-checked (& re-warned) upon reloading
            reloaded_cpa = chemical_potentials.CompetingPhasesAnalyzer.from_dict(cpa.as_dict())
        _print_warning_info(w)  # for debugging
        assert not w
        assert any(entry is reloaded_cpa.bulk_entry for entry in reloaded_cpa.entries)

    def test_bulk_not_found(self):
        """
        Test case where bulk composition is not found in the supplied data.
        """
        with pytest.raises(ValueError) as exc:
            _cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", self.MgO_path)

        assert (
            "Could not find bulk phase for ZrO2 in the supplied data. Found intrinsic phase diagram "
            "entries for: {'O2'}"
        ) in str(exc.value)

    def test_Sn_in_Cs2AgBiBr6(self):
        r"""
        Test parsing competing phases calculations for Sn:Cs2AgBiBr6, where we
        have mismatching ``INCAR`` settings, mismatching ``POTCAR``\s, an
        incomplete ``vasprun.xml.gz`` and an unstable host (so a good test case
        for many warnings/issues to be handled).
        """
        shutil.copyfile(
            f"{vasp_data_dir}/Sn_in_Cs2AgBiBr6_CompetingPhases/Br_EaH=0/vasprun.xml.gz",
            f"{vasp_data_dir}/Sn_in_Cs2AgBiBr6_CompetingPhases/Br_EaH=0/duplicate_for_testing_vasprun.xml.gz",
        )
        with warnings.catch_warnings(record=True) as w:
            cpa = chemical_potentials.CompetingPhasesAnalyzer(
                "Cs2AgBiBr6", f"{vasp_data_dir}/Sn_in_Cs2AgBiBr6_CompetingPhases"
            )
        _print_warning_info(w)  # for debugging
        cp_dir = os.path.join(vasp_data_dir, "Sn_in_Cs2AgBiBr6_CompetingPhases")
        for expected_warning in [
            (
                f"Multiple `vasprun.xml` files found in competing phase directory: "
                f"{os.path.join(cp_dir, 'Br_EaH=0')}"
            ),
            (
                f"vasprun.xml file at {os.path.join(cp_dir, 'Bi_EaH=0', 'vasprun.xml.gz')}"
                f" is corrupted/incomplete. Attempting to continue parsing but may fail!"
            ),
            (
                "There are mismatching INCAR tags for (some of) your competing phases calculations which "
                "are likely to cause errors in the parsed results (energies & thus chemical potential "
                "limits). Found the following differences:\n"
                "(in the format: 'Entries: (INCAR tag, value in entry calculation, value in reference "
                "calculation))':\n"
            ),
            (
                "['AgBr_F-43m_EaH_0', 'Ag_R-3m_EaH_0', 'Bi_R-3m_EaH_0', 'Br_Cmce_EaH_0', "
                "'Cs2AgBr3_Pnma_EaH_0', 'Cs3Bi2Br9_P-3m1_EaH_0', 'CsAgBr3_P4/mmm_EaH_0.027', "
                "'Cs_I-43m_EaH_0', 'Sn_Fd-3m_EaH_0']:\n"
                "[('HFSCREEN', 0.2, 0.207), ('ADDGRID', True, False), ('LASPH', True, False)]"
            ),
            "Where Cs2AgBiBr6_P2_1/c_EaH_0.017 was used as the reference entry calculation.",
            (
                "In general, the same INCAR settings should be used in all final calculations for these "
                "tags which can affect energies!"
            ),
            (
                "There are mismatching POTCAR symbols for (some of) your competing phases calculations "
                "which are likely to cause errors in the parsed results (energies & thus chemical "
                "potential limits). Found the following differences:"
            ),
            "(in the format: (entry POTCARs, reference POTCARs)):",
            (
                "Bi_R-3m_EaH_0: [[{'titel': 'PAW_PBE Bi_d 06Sep2000', 'hash': None, 'summary_stats': "
                "{}}], [{'titel': 'PAW_PBE Bi 08Apr2002', 'hash': None, 'summary_stats': {}}]]"
            ),
            (
                "Cs3Bi2Br9_P-3m1_EaH_0: [[{'titel': 'PAW_PBE Bi_d 06Sep2000', 'hash': None, "
                "'summary_stats': {}}], [{'titel': 'PAW_PBE Bi 08Apr2002', 'hash': None, "
                "'summary_stats': {}}]]"
            ),
            (
                "Where Cs2AgBiBr6_P2_1/c_EaH_0.017 (or, for elements absent from it, the lowest energy "
                "above hull entry containing that element) was used as the reference entry calculation."
            ),
            (
                "In general, the same POTCAR settings should be used for all calculations for accurate "
                "results!"
            ),
            (
                "Cs2AgBiBr6 is not stable with respect to competing phases, having an energy above hull "
                "of 0.0171 eV/atom."
            ),
            (
                "Formally, this means that (based on the supplied athermal calculation data) the host "
                "material is unstable and so has no chemical potential limits; though in reality the "
                "host may be stabilised by temperature effects etc, or just a metastable phase."
            ),
            (
                "Here we will determine a single chemical potential 'limit' corresponding to the least "
                "unstable (i.e. closest) point on the convex hull for the host material, "
                "as an approximation for the true chemical potentials."
            ),
        ]:
            print(expected_warning)
            assert any(expected_warning in str(warning.message) for warning in w)
        self._general_cpa_check(cpa)

        assert cpa.chempots["elemental_refs"] == {
            "Cs": -0.9413,
            "Ag": -2.84693,
            "Sn": -4.54148,
            "Bi": -4.5954,
            "Br": -2.28653,
        }


def _check_form_e_df(
    cpa, form_e_df, skip_rounding=False, include_raw_energies=False, prune_polymorphs=False
):
    if not prune_polymorphs:
        assert len(form_e_df) == len(cpa.entries)  # all entries
    else:
        assert len(set(form_e_df.index.to_numpy())) == len(form_e_df)  # no duplicates

    assert set(form_e_df.index.to_numpy()) == {entry.name for entry in cpa.entries}
    assert np.allclose(form_e_df["Energy above Hull (eV/atom)"].to_numpy()[0], 0)  # at least one stable

    for formula, series in form_e_df.iterrows():
        comp = Composition(formula)
        assert np.isclose(
            series["Formation Energy (eV/fu)"],
            series["Formation Energy (eV/atom)"] * comp.num_atoms,
            atol=2e-3,
            rtol=1e-3,
        )
        if include_raw_energies:
            assert np.isclose(
                series["Raw Energy (eV/fu)"],
                series["Raw Energy (eV/atom)"] * comp.num_atoms,
                atol=2e-3,
                rtol=1e-3,
            )

    assert ("Raw Energy (eV/fu)" in form_e_df.columns) == include_raw_energies
    assert ("Raw Energy (eV/atom)" in form_e_df.columns) == include_raw_energies

    # assert values are all rounded to 3 dp:
    assert form_e_df.round(3).equals(form_e_df) == (not skip_rounding)


class TestChemicalPotentialGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chempots = loadfn(os.path.join(EXAMPLE_DIR, "Cu2SiSe3/Cu2SiSe3_chempots.json"))
        cls.grid = chemical_potentials.ChemicalPotentialGrid(cls.chempots)
        cls.cpa_folder = os.path.join(data_dir, "ChemPotAnalyzers")
        cls.AgSbTe2_cpa = loadfn(os.path.join(cls.cpa_folder, "AgSbTe2_partial_cpa.json"))
        cls.LiPS4_cpa = loadfn(os.path.join(cls.cpa_folder, "LiPS4_cpa.json"))
        cls.Sn_in_Cs2AgBiBr6_ncl_cpa = loadfn(
            os.path.join(cls.cpa_folder, "Sn_in_Cs2AgBiBr6_ncl_cpa.json")
        )
        cls.Sn_in_Cs2AgBiBr6_std_cpa = loadfn(
            os.path.join(cls.cpa_folder, "Sn_in_Cs2AgBiBr6_std_cpa.json")
        )
        cls.ZrO2_path = os.path.join(EXAMPLE_DIR, "ZrO2_CompetingPhases")
        cls.ZrO2_cpa = chemical_potentials.CompetingPhasesAnalyzer("ZrO2", cls.ZrO2_path)
        # Note we also have Cs2SnBr6 competing phase energies csv in JOSS data folder if needed for tests

        if not api_key:  # live MP queries below, only used by tests marked with ``requires_api_key``
            return

        cls.na2fepo4f_cp = chemical_potentials.CompetingPhases("Na2FePO4F", api_key=api_key)
        na2fepo4f_doped_chempots = chemical_potentials.get_doped_chempots_from_entries(
            cls.na2fepo4f_cp.entries, "Na2FePO4F"
        )
        cls.na2fepo4f_grid = chemical_potentials.ChemicalPotentialGrid(
            na2fepo4f_doped_chempots,
        )

        # CuSe2 + Ge: the four `single_extrinsic_phase_limits` modes give visibly different chempots and
        # heatmaps; cache the two ``CompetingPhases`` queries so the four tests below share them rather
        # than re-querying MP each time:
        cls.CuSe2_Ge_cp = chemical_potentials.CompetingPhases(
            "CuSe2", energy_above_hull=0, extrinsic="Ge", api_key=api_key
        )
        cls.CuSe2_Ge_cp_single = chemical_potentials.CompetingPhases(
            "CuSe2",
            energy_above_hull=0,
            extrinsic="Ge",
            single_extrinsic_phase_limits=True,
            api_key=api_key,
        )

        # BaSnO3 + K, In: cache the two ``CompetingPhases`` queries (default and ``codoping=True``)
        # shared by the 2x2 codoping/``single_extrinsic_phase_limits`` heatmap tests below:
        cls.BaSnO3_K_In_cp = chemical_potentials.CompetingPhases(
            "BaSnO3", energy_above_hull=0, extrinsic=["K", "In"], api_key=api_key
        )
        cls.BaSnO3_K_In_codoping_cp = chemical_potentials.CompetingPhases(
            "BaSnO3", energy_above_hull=0, extrinsic=["K", "In"], codoping=True, api_key=api_key
        )

    def tearDown(self):
        if_present_rm("test.png")
        if_present_rm("cpg.json")

    def test_init(self):
        assert isinstance(self.grid.vertices, pd.DataFrame)
        assert len(self.grid.vertices) == 7
        assert np.isclose(max(self.grid.vertices["μ_Cu (eV)"]), 0.0)
        assert np.isclose(max(self.grid.vertices["μ_Si (eV)"]), -0.077858, rtol=1e-5)
        assert np.isclose(max(self.grid.vertices["μ_Se (eV)"]), 0.0)
        assert np.isclose(min(self.grid.vertices["μ_Cu (eV)"]), -0.463558, rtol=1e-5)
        assert np.isclose(min(self.grid.vertices["μ_Si (eV)"]), -1.708951, rtol=1e-5)
        assert np.isclose(min(self.grid.vertices["μ_Se (eV)"]), -0.758105, rtol=1e-5)
        assert np.isclose(np.mean(self.grid.vertices["μ_Cu (eV)"]), -0.1917, rtol=1e-2)
        assert np.isclose(np.mean(self.grid.vertices["μ_Si (eV)"]), -1.0277, rtol=1e-2)
        assert np.isclose(np.mean(self.grid.vertices["μ_Se (eV)"]), -0.37004, rtol=1e-2)

    def test_get_grid(self):
        for cart in [True, False]:
            print(f"Testing grid with cartesian={cart}")
            grid_df = self.grid.get_grid(3800, cartesian=cart)
            assert isinstance(grid_df, pd.DataFrame)
            assert np.isclose(max(grid_df["μ_Cu (eV)"]), 0.0)
            assert np.isclose(max(grid_df["μ_Si (eV)"]), -0.0759, atol=1e-2)
            assert np.isclose(max(grid_df["μ_Se (eV)"]), 0.0)
            assert np.isclose(min(grid_df["μ_Cu (eV)"]), -0.463558, atol=1e-2)
            assert np.isclose(min(grid_df["μ_Si (eV)"]), -1.708951, atol=1e-2)
            assert np.isclose(min(grid_df["μ_Se (eV)"]), -0.758105, atol=1e-2)
            assert np.isclose(np.mean(grid_df["μ_Cu (eV)"]), -0.19605, atol=1e-3 if cart else 2e-2)
            assert np.isclose(np.mean(grid_df["μ_Si (eV)"]), -0.9473, atol=1e-3 if cart else 2e-1)
            assert np.isclose(np.mean(grid_df["μ_Se (eV)"]), -0.39393, atol=1e-3 if cart else 7e-2)

            assert len(grid_df) == (3886 if cart else 3751)  # incl. the 7 exact (unrounded) vertices

    def test_vertices_included_exactly(self):
        ternary_chempots = {  # check exact (unrounded) vertex inclusion for a 2D grid
            "A": {"Cu": 0.0, "Si": -0.7212345678901234, "Se": -0.5999876543210987},
            "B": {"Cu": -1.1234567890123456, "Si": 0.0, "Se": -0.3210987654321098},
            "C": {"Cu": -0.4321098765432109, "Si": -0.8765432109876543, "Se": 0.0},
        }  # same behaviour tested for 1D grids in ``TestChemicalPotentialGrid1D``
        grid = chemical_potentials.ChemicalPotentialGrid(ternary_chempots)
        grid_df = grid.get_grid(n_points=50)
        vertices = grid.vertices.to_numpy()
        grid_points = grid_df.to_numpy()
        for vertex in vertices:
            assert any(np.array_equal(row, vertex) for row in grid_points)

    def test_identical_vertices_raise(self):
        with pytest.raises(ValueError, match="identical"):
            chemical_potentials.ChemicalPotentialGrid(
                {"A": {"Cd": -1.0, "Te": -0.25}, "B": {"Cd": -1.0, "Te": -0.25}}
            ).get_grid()

    def test_elemental_system_raises(self):
        with pytest.raises(ValueError, match="at least one independent variable"):
            chemical_potentials.ChemicalPotentialGrid({"X-rich": {"Cd": 0.0}}).get_grid()

    def test_chempot_heatmap_3D_w_fixed_elements_error(self):
        with pytest.raises(ValueError) as exc:
            self.LiPS4_cpa.plot_chempot_heatmap(fixed_elements={"Li": -0.5})
        assert (
            "Chemical potential heatmap plotting requires 3-D data, requiring fixed chemical potential "
            "constraints for >ternary systems; such that the number of elements in the chemical system "
            "(3) minus the number of fixed chemical potentials (1) must be equal to 3." in str(exc.value)
        )

    def test_chempot_heatmap_3D_w_fixed_elements_error_wrong_element(self):
        with pytest.raises(ValueError) as exc:
            self.LiPS4_cpa.plot_chempot_heatmap(fixed_elements={"Cd": -0.5})
        assert (
            "Element(s) ['Cd'] in `fixed_elements` / `dependent_element` are not in the chemical system "
            "of the input chemical potentials (['Li', 'P', 'S'])!" in str(exc.value)
        )

    def test_chempot_heatmap_5D_w_fixed_elements_error_wrong_element(self):
        with pytest.raises(ValueError) as exc:
            self.Sn_in_Cs2AgBiBr6_ncl_cpa.plot_chempot_heatmap(fixed_elements={"Cd": -0.5})
        assert (
            "Element(s) ['Cd'] in `fixed_elements` / `dependent_element` are not in the chemical system"
            in str(exc.value)
        )

    def test_chempot_heatmap_extrinsic_dependent_element_error(self):
        with pytest.raises(ValueError) as exc:
            self.Sn_in_Cs2AgBiBr6_ncl_cpa.plot_chempot_heatmap(dependent_element="Sn")
        assert "`dependent_element` (Sn) must be an element of the host composition" in str(exc.value)

    def test_chempot_heatmap_dependent_element_also_fixed_error(self):
        with pytest.raises(ValueError) as exc:
            self.Sn_in_Cs2AgBiBr6_ncl_cpa.plot_chempot_heatmap(
                dependent_element="Cs", fixed_elements={"Cs": -0.5, "Sn": -1}
            )
        assert "`dependent_element` (Cs) cannot also be fixed in `fixed_elements`!" in str(exc.value)

        with pytest.raises(ValueError) as exc:  # no host element left for the default dependent element
            self.Sn_in_Cs2AgBiBr6_ncl_cpa.plot_chempot_heatmap(
                fixed_elements={"Cs": -0.5, "Ag": -0.5, "Bi": -0.5, "Br": -0.5}
            )
        assert "All host elements are in `fixed_elements`" in str(exc.value)

    def test_chempot_heatmap_partial_limits_warning(self):
        # a single limit cannot enclose the (2-D) stability region of the ternary host Cu2SiSe3:
        limit = "Cu2SiSe3-Cu3Se2-Cu2Se"
        partial_chempots = {
            key: {limit: value[limit]} if key in {"limits", "limits_wrt_el_refs"} else value
            for key, value in self.chempots.items()
        }
        fig, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.plot_chempot_heatmap, partial_chempots, "Cu2SiSe3"
        )
        plt.close(fig)
        assert len(w) == 1
        assert (
            "Only 1 chemical potential limit(s) are present in `chempots`, fewer than the 3 needed to "
            "enclose the stability region of the 3-element host Cu2SiSe3" in str(w[0].message)
        )

    def test_chempot_heatmap_low_fixed_extrinsic_chempot_and_zero_padding(self):
        # extrinsic chempots are unbounded at the poor limit, so can be fixed below all chempot limits:
        heatmap_kwargs = {"fixed_elements": {"Sn": -12, "Ag": -0.2}, "dependent_element": "Br"}
        fig = self.Sn_in_Cs2AgBiBr6_std_cpa.plot_chempot_heatmap(**heatmap_kwargs)
        zero_padding_fig = self.Sn_in_Cs2AgBiBr6_std_cpa.plot_chempot_heatmap(**heatmap_kwargs, padding=0)
        for get_lim in ("get_xlim", "get_ylim"):  # ``padding = 0`` should not be treated as unset
            lim, zero_padding_lim = (getattr(f.axes[0], get_lim)() for f in (fig, zero_padding_fig))
            assert lim[0] < zero_padding_lim[0] < zero_padding_lim[1] < lim[1]
        plt.close(fig)
        plt.close(zero_padding_fig)

    def test_chempot_heatmap_5D_w_fixed_elements_error(self):
        # ``Sn_in_Cs2AgBiBr6_ncl_cpa`` is 5-D (Cs, Ag, Bi, Br, Sn); fixing 3 elements leaves only
        # 2-D and so should trigger the dimensionality error:
        with pytest.raises(ValueError) as exc:
            self.Sn_in_Cs2AgBiBr6_ncl_cpa.plot_chempot_heatmap(
                fixed_elements={"Cs": -0.5, "Ag": -0.5, "Sn": 0.0}
            )
        assert "Chemical potential heatmap plotting requires 3-D data" in str(exc.value)
        assert "(5) minus the number of fixed chemical potentials (3)" in str(exc.value)

    def test_chempot_heatmap_5D_w_fixed_elements_outside_range(self):
        with pytest.raises(ValueError) as exc:
            self.Sn_in_Cs2AgBiBr6_ncl_cpa.plot_chempot_heatmap(fixed_elements={"Ag": -25, "Sn": 0.0})
        assert (
            "The input set of fixed chemical potentials does not intersect with the convex hull (i.e. "
            "stable chemical potential range) of the host material." in str(exc.value)
        )

    def test_chempot_heatmap_2D_error(self):
        with pytest.raises(ValueError) as exc:  # this will likely change with updated code
            self.ZrO2_cpa.plot_chempot_heatmap()
        assert (
            "Chemical potential heatmap (i.e. 2D) plotting is not possible for a binary system! You "
            "can use ``cpd = ChemicalPotentialDiagram(cpa.entries / "
            "entries_from_chempot_limits(chempots)); cpd.get_plot()`` to generate a line plot of the "
            "chemical potentials as shown in the doped competing phases tutorial." in str(exc.value)
        )

    @custom_mpl_image_compare(filename="AgSbTe2_chempot_heatmap_default.png")
    def test_AgSbTe2_chempot_heatmap_default(self):
        return plot_chempot_heatmap_and_test_no_warnings(self.AgSbTe2_cpa)

    @custom_mpl_image_compare(
        filename="AgSbTe2_chempot_heatmap_custom.png",
        style=f"{module_path}/../doped/utils/displacement.mplstyle",
    )
    def test_AgSbTe2_chempot_heatmap_custom(self):
        plot = plot_chempot_heatmap_and_test_no_warnings(
            self.AgSbTe2_cpa,
            dependent_element="Ag",
            xlim=(-0.5, 0.0),
            ylim=(-0.4, 0.0),
            cbar_range=(-0.4, 0.0),
            colormap="viridis",
            padding=0.05,
            title=True,
            label_positions=False,
            filename="test.png",
            style_file=f"{module_path}/../doped/utils/displacement.mplstyle",
        )
        assert os.path.exists("test.png")
        return plot

    @custom_mpl_image_compare(filename="AgSbTe2_chempot_heatmap_onto_axes.png")
    def test_AgSbTe2_chempot_heatmap_onto_axes(self):
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
        fig.subplots_adjust(wspace=0.4)  # room for the heatmap y-axis labels
        panel_label = axes[1].text(
            -0.15, 1.05, "(b)", transform=axes[1].transAxes
        )  # pre-existing user text
        num_figs = len(plt.get_fignums())
        returned_fig = self.AgSbTe2_cpa.plot_chempot_heatmap(ax=axes[1], filename="test.png")
        assert panel_label.get_position() == (-0.15, 1.05)  # user text not moved by label nudging
        assert returned_fig is fig
        assert len(plt.get_fignums()) == num_figs  # no new figures opened
        assert len(fig.axes) == 3  # colorbar Axes added to the user's figure
        assert axes[1].collections  # heatmap (``tripcolor``) drawn on the given Axes
        assert not axes[0].collections
        assert os.path.exists("test.png")  # parent figure saved

        root_fig = (
            plt.figure()
        )  # ``Axes`` within a ``SubFigure``; root ``Figure`` should be returned & saved
        sub_ax = root_fig.subfigures(1, 2)[1].subplots()
        with tempfile.TemporaryDirectory() as tmp_dir:
            returned_fig = self.AgSbTe2_cpa.plot_chempot_heatmap(ax=sub_ax, filename=f"{tmp_dir}/hm.png")
            assert os.listdir(tmp_dir) == ["hm.png"]
        assert returned_fig is root_fig
        plt.close(root_fig)
        return fig

    @custom_mpl_image_compare(
        filename="AgSbTe2_chempot_heatmap_custom.png",
        style=f"{module_path}/../doped/utils/displacement.mplstyle",
    )
    def test_AgSbTe2_chempot_heatmap_custom_w_direct_function(self):
        plot, output, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.plot_chempot_heatmap,
            self.AgSbTe2_cpa.chempots,
            composition="AgSbTe2",
            dependent_element="Ag",
            xlim=(-0.5, 0.0),
            ylim=(-0.4, 0.0),
            cbar_range=(-0.4, 0.0),
            colormap="viridis",
            padding=0.05,
            title=True,
            label_positions=False,
            filename="test.png",
            style_file=f"{module_path}/../doped/utils/displacement.mplstyle",
        )
        assert not w
        assert not output
        assert os.path.exists("test.png")
        return plot

    @custom_mpl_image_compare(filename="LiPS4_chempot_heatmap_default.png")
    def test_LiPS4_chempot_heatmap_default(self):
        return plot_chempot_heatmap_and_test_no_warnings(self.LiPS4_cpa)

    @custom_mpl_image_compare(filename="LiPS4_chempot_heatmap_custom.png")
    def test_LiPS4_chempot_heatmap_custom(self):
        return plot_chempot_heatmap_and_test_no_warnings(
            self.LiPS4_cpa,
            dependent_element="Li",
            padding=0.1,
            title=False,
            label_positions=True,
        )

    @custom_mpl_image_compare(filename="Sn_in_Cs2AgBiBr6_ncl_chempot_heatmap_default.png")
    def test_Sn_in_Cs2AgBiBr6_ncl_chempot_heatmap_default(self):
        # Sn is fixed at its elemental ref (= 0) so the plot reduces to the intrinsic 4-D system,
        # for which this baseline was generated:
        return plot_chempot_heatmap_and_test_no_warnings(
            self.Sn_in_Cs2AgBiBr6_ncl_cpa, fixed_elements={"Cs": -3.3815, "Sn": 0.0}
        )

    @custom_mpl_image_compare(
        filename="Sn_in_Cs2AgBiBr6_ncl_chempot_heatmap_custom.png",
        style=f"{module_path}/../doped/utils/displacement.mplstyle",
    )
    def test_Sn_in_Cs2AgBiBr6_ncl_chempot_heatmap_custom(self):
        """
        Test customising the heatmap for an extrinsic system (with the
        extrinsic chempot fixed at its elemental ref so the plot reduces to the
        intrinsic 4-D host stability region), with custom label positions.

        Same example used in the plotting customisation tutorial.
        """
        return plot_chempot_heatmap_and_test_no_warnings(
            self.Sn_in_Cs2AgBiBr6_ncl_cpa,
            fixed_elements={"Cs": -3.3815, "Sn": 0.0},
            dependent_element="Bi",  # change dependent (colourbar) element
            xlim=(-0.4, 0.0),
            ylim=(-0.6, -0.2),
            cbar_range=(-2, -1),
            colormap="navia",
            padding=0.05,
            title=True,
            label_positions={
                "CsAgBr3": (-0.3, 0.025),
                "AgBr": (-0.16, 0.0),
                "Cs3Bi2Br9": (-0.1, -0.05),
            },  # custom label positions
            style_file=f"{module_path}/../doped/utils/displacement.mplstyle",
        )

    @custom_mpl_image_compare(
        filename="Sn_in_Cs2AgBiBr6_ncl_chempot_heatmap_auto_centroid.png",
        style=f"{module_path}/../doped/utils/displacement.mplstyle",
    )
    def test_Sn_in_Cs2AgBiBr6_ncl_chempot_heatmap_auto_centroid(self):
        """
        Test the auto-centroid path with a non-default ``dependent_element``;
        Sn fixed at its elemental ref reduces this to the intrinsic 4-D system,
        with one host element auto-fixed to its centroid value.
        """
        return plot_chempot_heatmap_and_test_no_warnings(
            self.Sn_in_Cs2AgBiBr6_ncl_cpa,
            dependent_element="Cs",
            fixed_elements={"Sn": 0.0},
        )

    @custom_mpl_image_compare(filename="Sn_in_Cs2AgBiBr6_std_chempot_heatmap_custom.png")
    def test_Sn_in_Cs2AgBiBr6_std_chempot_heatmap_custom(self):
        return plot_chempot_heatmap_and_test_no_warnings(
            self.Sn_in_Cs2AgBiBr6_std_cpa,
            fixed_elements={"Cs": -3.3815, "Sn": 0.0},
            xlim=(-0.45, 0),
            ylim=(-2.35, -0.9),
            cbar_range=(-0.57, -0.3),
            label_positions=False,
        )

    @custom_mpl_image_compare(filename="CdTe_Cs_extrinsic_chempot_heatmap.png")
    @requires_api_key
    def test_CdTe_Cs_extrinsic_chempot_heatmap(self):
        """
        Test heatmap plotting for a binary host with an extrinsic species (CdTe
        + Cs).
        """
        cp = chemical_potentials.CompetingPhases(
            "CdTe ",
            energy_above_hull=0,
            extrinsic=["Cs"],
            api_key=api_key,
        )
        cpa = chemical_potentials.CompetingPhasesAnalyzer("CdTe", cp.entries)
        return plot_chempot_heatmap_and_test_no_warnings(cpa)

    @custom_mpl_image_compare(filename="BaSnO3_K_In_extrinsic_chempot_heatmap_K_fixed.png")
    @requires_api_key
    def test_BaSnO3_K_In_extrinsic_chempot_heatmap(self):
        """
        Test heatmap plotting for a ternary host with two extrinsic species
        (BaSnO3 + K + In; 5-D system). The default ``dependent_element`` falls
        back to the most electronegative host element (O), and the remaining
        two dimensions are auto-fixed at the centroid of the chemical stability
        region.

        ``KInO2`` is a co-doping competing phase that is present but is skipped
        under the single-extrinsic-phase-limits approximation.
        """
        cp = chemical_potentials.CompetingPhases(
            "BaSnO3", energy_above_hull=0.03, extrinsic=["K", "In"], api_key=api_key, codoping=True
        )
        with warnings.catch_warnings(record=True) as w:
            cpa = chemical_potentials.CompetingPhasesAnalyzer("BaSnO3", cp.entries)
        _print_warning_info(w)
        assert not w
        return plot_chempot_heatmap_and_test_no_warnings(cpa, fixed_elements={"K": -2.0})

    @custom_mpl_image_compare(filename="CuSe2_Ge_extrinsic_chempot_heatmap.png")
    @requires_api_key
    def test_CuSe2_Ge_extrinsic_chempot_heatmap(self):
        """
        CuSe2 + Ge with the default (``single_extrinsic_phase_limits=False``
        everywhere): gives 4 chempot limits (``Cu2GeSe3`` and ``Ge4Se9`` border
        ``CuSe2`` on the served MP mixed hull).
        """
        cpa = chemical_potentials.CompetingPhasesAnalyzer("CuSe2", self.CuSe2_Ge_cp.entries)
        assert set(cpa.chempots_df.columns) == {"Cu", "Se", "Ge"}
        assert len(cpa.chempots_df) == 4
        return plot_chempot_heatmap_and_test_no_warnings(cpa)

    @custom_mpl_image_compare(filename="CuSe2_Ge_extrinsic_chempot_heatmap_cpa_single_extrinsic.png")
    @requires_api_key
    def test_CuSe2_Ge_extrinsic_chempot_heatmap_cpa_single_extrinsic(self):
        """
        CuSe2 + Ge with default ``CompetingPhases``, then parsing with
        ``CompetingPhasesAnalyzer(single_extrinsic_phase_limits=True)``, gives
        2 chempot limits.
        """
        cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "CuSe2", self.CuSe2_Ge_cp.entries, single_extrinsic_phase_limits=True
        )
        assert set(cpa.chempots_df.columns) == {"Cu", "Se", "Ge"}
        assert len(cpa.chempots_df) == 2
        return plot_chempot_heatmap_and_test_no_warnings(cpa)

    @custom_mpl_image_compare(filename="CuSe2_Ge_extrinsic_chempot_heatmap_cpa_single_extrinsic.png")
    @requires_api_key
    def test_CuSe2_Ge_extrinsic_chempot_heatmap_cp_single(self):
        """
        CuSe2 + Ge with ``single_extrinsic_phase_limits=True`` at both
        ``CompetingPhases`` and ``CompetingPhasesAnalyzer`` init: 2 chempot
        limits, matching
        ``test_CuSe2_Ge_extrinsic_chempot_heatmap_cpa_single_extrinsic`` (the
        entry pruning at CP construction is consistent with the single-phase-
        limit filter at CPA).
        """
        cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "CuSe2", self.CuSe2_Ge_cp_single.entries, single_extrinsic_phase_limits=True
        )
        assert set(cpa.chempots_df.columns) == {"Cu", "Se", "Ge"}
        assert len(cpa.chempots_df) == 2
        return plot_chempot_heatmap_and_test_no_warnings(cpa)

    @custom_mpl_image_compare(filename="CuSe2_Ge_extrinsic_chempot_heatmap_cpa_single_extrinsic.png")
    @requires_api_key
    def test_CuSe2_Ge_extrinsic_chempot_heatmap_cp_single_cpa_default(self):
        """
        CuSe2 + Ge with ``single_extrinsic_phase_limits=True`` at
        ``CompetingPhases`` initialisation (entries pruned to single-extrinsic-
        phase candidates), but not at parsing with ``CompetingPhasesAnalyzer``,
        so we still get the limit at the `intersection` of ``Cu2GeSe3`` and
        ``Ge4Se9`` (``"CuSe2-Cu2GeSe3-Ge4Se9"``), giving 3 chempot limits.
        """
        cpa = chemical_potentials.CompetingPhasesAnalyzer("CuSe2", self.CuSe2_Ge_cp_single.entries)
        assert set(cpa.chempots_df.columns) == {"Cu", "Se", "Ge"}
        assert len(cpa.chempots_df) == 3
        return plot_chempot_heatmap_and_test_no_warnings(cpa)

    @custom_mpl_image_compare(filename="BaSnO3_K_In_extrinsic_chempot_heatmap_default.png")
    @requires_api_key
    def test_BaSnO3_K_In_extrinsic_chempot_heatmap_default(self):
        """
        BaSnO3 + K, In with default ``CompetingPhases`` (no codoping) and
        default ``CompetingPhasesAnalyzer``: 18 chempot limits.
        """
        cpa = chemical_potentials.CompetingPhasesAnalyzer("BaSnO3", self.BaSnO3_K_In_cp.entries)
        assert set(cpa.chempots_df.columns) == {"Ba", "Sn", "O", "K", "In"}
        assert len(cpa.chempots_df) == 18
        return plot_chempot_heatmap_and_test_no_warnings(cpa, fixed_elements={"In": -1})

    @custom_mpl_image_compare(filename="BaSnO3_K_In_extrinsic_chempot_heatmap_cpa_single.png")
    @requires_api_key
    def test_BaSnO3_K_In_extrinsic_chempot_heatmap_cpa_single(self):
        """
        BaSnO3 + K, In with default ``CompetingPhases`` (no codoping) and
        ``single_extrinsic_phase_limits=True`` at ``CompetingPhasesAnalyzer``.

        ``μ_host`` pinned at intrinsic limits, with only single-extrinsic-phase
        facets retained — gives fewer limits than the default-mode case (and,
        on the mixed-hull data, a slightly different plotted region to the
        default-mode case, so a separate baseline is used).
        """
        cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "BaSnO3", self.BaSnO3_K_In_cp.entries, single_extrinsic_phase_limits=True
        )
        assert set(cpa.chempots_df.columns) == {"Ba", "Sn", "O", "K", "In"}
        # single-phase parsing prunes joint-extrinsic facets, so fewer than the 18 default-mode limits:
        assert 1 <= len(cpa.chempots_df) < 18
        assert len(cpa.chempots_df) == 7
        return plot_chempot_heatmap_and_test_no_warnings(cpa, fixed_elements={"In": -1})

    @custom_mpl_image_compare(filename="BaSnO3_K_In_extrinsic_chempot_heatmap_codoping.png")
    @requires_api_key
    def test_BaSnO3_K_In_extrinsic_chempot_heatmap_codoping(self):
        """
        BaSnO3 + K, In with ``codoping=True`` at ``CompetingPhases`` (adds
        joint K-In phases like ``KInO2``) and default
        ``CompetingPhasesAnalyzer``: 25 chempot limits, including codoping-
        specific facets.
        """
        cpa = chemical_potentials.CompetingPhasesAnalyzer("BaSnO3", self.BaSnO3_K_In_codoping_cp.entries)
        assert set(cpa.chempots_df.columns) == {"Ba", "Sn", "O", "K", "In"}
        assert len(cpa.chempots_df) == 25
        # codoping-specific limits (those including ``KInO2``) only appear with codoping=True:
        assert any("KInO2" in limit for limit in cpa.chempots_df.index)
        return plot_chempot_heatmap_and_test_no_warnings(cpa, fixed_elements={"In": -1})

    @custom_mpl_image_compare(filename="BaSnO3_K_In_extrinsic_chempot_heatmap_cpa_single.png")
    @requires_api_key
    def test_BaSnO3_K_In_extrinsic_chempot_heatmap_codoping_cpa_single(self):
        """
        BaSnO3 + K, In with ``codoping=True`` at ``CompetingPhases`` and
        ``single_extrinsic_phase_limits=True`` at ``CompetingPhasesAnalyzer``.

        The single-phase parser prunes the joint K-In phases that codoping
        added, so this gives the same results (and plot/baseline) as
        ``single_extrinsic_phase_limits=True`` with no co-doping.
        """
        cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "BaSnO3",
            self.BaSnO3_K_In_codoping_cp.entries,
            single_extrinsic_phase_limits=True,
        )
        assert set(cpa.chempots_df.columns) == {"Ba", "Sn", "O", "K", "In"}
        # codoping-only facets should be pruned by single-phase parsing:
        assert not any("KInO2" in limit for limit in cpa.chempots_df.index)
        assert len(cpa.chempots_df) == 7
        return plot_chempot_heatmap_and_test_no_warnings(cpa, fixed_elements={"In": -1})

    @custom_mpl_image_compare(filename="Na2FePO4F_chempot_heatmap.png")
    @requires_api_key
    def test_5D_fixed_elements_heatmap(self):
        na2fepo4f_cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "Na2FePO4F", entries=self.na2fepo4f_cp.entries
        )
        return plot_chempot_heatmap_and_test_no_warnings(
            na2fepo4f_cpa, fixed_elements={"Na": -1.9, "P": -1.3}
        )

    @custom_mpl_image_compare(filename="Na2FePO4F_chempot_heatmap_no_bordering.png")
    @requires_api_key
    def test_no_bordering_heatmap(self):
        na2fepo4f_cpa = chemical_potentials.CompetingPhasesAnalyzer(
            "Na2FePO4F", entries=self.na2fepo4f_cp.entries
        )
        return plot_chempot_heatmap_and_test_no_warnings(
            na2fepo4f_cpa, fixed_elements={"Na": -1.9, "P": -1.3}, bordering_phases=False
        )

    @custom_mpl_image_compare(filename="Na2FePO4F_chempot_grid.png")
    @requires_api_key
    def test_Na2FePO4F_chempot_grid(self):
        """
        Test |ChemicalPotentialGrid| generation and plotting for a complex
        quinary system (Na2FePO4F).
        """
        grid_df = self.na2fepo4f_grid.get_grid(  # skip the post-processing steps at this size;
            1e8,
            drop_duplicates=False,
            sort=False,  # ~10 s of the ~15 s call, for no gain here
        )
        return _plot_Na2FePO4F_chempot_grid(grid_df, atol=0.01)

    @custom_mpl_image_compare(filename="Na2FePO4F_chempot_grid_cartesian.png")
    @requires_api_key
    def test_Na2FePO4F_chempot_grid_cartesian(self):
        """
        Test |ChemicalPotentialGrid| generation and plotting for a complex
        quinary system (Na2FePO4F).
        """
        grid_df = self.na2fepo4f_grid.get_grid(2e5, cartesian=True)
        return _plot_Na2FePO4F_chempot_grid(grid_df)

    def test_to_from_dict(self):
        chempots = loadfn(os.path.join(EXAMPLE_DIR, "Cu2SiSe3/Cu2SiSe3_chempots.json"))
        grid = chemical_potentials.ChemicalPotentialGrid(chempots)

        grid_dict = grid.as_dict()
        grid_from_dict = chemical_potentials.ChemicalPotentialGrid.from_dict(grid_dict)
        assert grid.vertices.equals(grid_from_dict.vertices)

        dumpfn(grid_dict, "cpg.json")
        reloaded_grid = loadfn("cpg.json")
        assert isinstance(reloaded_grid, chemical_potentials.ChemicalPotentialGrid)
        assert grid.vertices.equals(reloaded_grid.vertices)


def _plot_Na2FePO4F_chempot_grid(grid_df, atol=0.05):
    # get the average Fe and P chempots, then plot a heatmap plot of the others at these fixed values:
    middle_mu_Fe = (
        grid_df["μ_Fe (eV)"].min() + (grid_df["μ_Fe (eV)"].max() - grid_df["μ_Fe (eV)"].min()) / 2
    )
    middle_mu_P = grid_df["μ_P (eV)"].min() + (grid_df["μ_P (eV)"].max() - grid_df["μ_P (eV)"].min()) / 2

    fixed_chempot_df = grid_df[
        (np.isclose(grid_df["μ_Fe (eV)"], middle_mu_Fe, atol=atol))
        & (np.isclose(grid_df["μ_P (eV)"], middle_mu_P, atol=atol))
    ]

    fig, ax = plt.subplots()
    sc = ax.scatter(
        fixed_chempot_df["μ_Na (eV)"],
        fixed_chempot_df["μ_O (eV)"],
        c=fixed_chempot_df["μ_F (eV)"],
        cmap="viridis",
    )
    fig.colorbar(sc, ax=ax, label="μ$_F$ (eV)")
    ax.set_xlabel("μ$_{Na}$ (eV)")
    ax.set_ylabel("μ$_{O}$ (eV)")
    return fig


class TestGetXRichPoorLimit(unittest.TestCase):
    """
    Test ``get_X_rich_poor_limit``, particularly behaviour when several facets
    share the same μ_X extremum.
    """

    def test_rich_tie_first_refinement_max_mu_other(self):
        chempots = {
            "limits": {
                "A": {"Cu": -1.0, "O": -5.0},
                "B": {"Cu": -1.0, "O": -4.0},
            },  # Cu-rich tie: falls back to max μ_O -> B (more O-rich)
            "elemental_refs": {},
            "limits_wrt_el_refs": {},
        }  # typical chempots dict structure
        assert (
            chemical_potentials.get_X_rich_poor_limit(
                "Cu", chempots, bulk_composition="Cu2O", warn_if_multiple=False
            )
            == "B"
        )

    def test_rich_tie_first_refinement_max_mu_other_w_slight_diff(self):
        chempots = {
            "limits": {
                "A": {"Cu": -1.002, "O": -5.0},
                "B": {"Cu": -1.0, "O": -4.0},
            }
        }  # Cu-rich tie (slightly different but within default `tol`): falls back to max μ_O -> B
        result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.get_X_rich_poor_limit,
            "Cu",
            chempots,
            bulk_composition="Cu2O",
            warn_if_multiple=True,
        )
        assert result == "B"
        assert len(w) == 1
        assert "Multiple chemical potential limits are degenerate" in str(w[0].message)

    def test_poor_tie_first_refinement_min_mu_other(self):
        chempots = {
            "limits": {
                "A": {"Cu": -5.0, "O": -2.0},
                "B": {"Cu": -5.0, "O": -3.0},
            },
        }
        result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.get_X_rich_poor_limit,
            "Cu",
            chempots,
            rich=False,
            bulk_composition="Cu2O",  # warn by default
        )
        assert result == "B"
        assert len(w) == 1
        assert "Multiple chemical potential limits are degenerate" in str(w[0].message)

    def test_no_tie_same_as_simple_extremum(self):
        chempots = {
            "limits": {
                "Cd-CdTe": {"Cd": -0.5, "Te": -1.5},
                "CdTe-Te": {"Cd": -2.0, "Te": -1.0},
            },
        }
        with warnings.catch_warnings(record=True) as w:
            assert chemical_potentials.get_X_rich_poor_limit("Te", chempots) == "CdTe-Te"
            assert chemical_potentials.get_X_rich_poor_limit("Te", chempots, rich=False) == "Cd-CdTe"

        _print_warning_info(w)  # for debugging
        assert not w

    def test_tie_w_manual_tol(self):
        chempots = {  # same chempots dict as test above, but now with tol > 0.5 eV
            "limits": {
                "Cd-CdTe": {"Cd": -0.5, "Te": -1.5},
                "CdTe-Te": {"Cd": -2.0, "Te": -1.0},
            },
        }
        result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.get_X_rich_poor_limit, "Te", chempots, tol=0.6
        )
        assert result == "Cd-CdTe"
        assert len(w) == 1
        assert "Multiple chemical potential limits are degenerate" in str(w[0].message)

        result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.get_X_rich_poor_limit, "Te-poor", chempots, tol=0.6
        )
        assert result == "CdTe-Te"
        assert len(w) == 1
        assert "Multiple chemical potential limits are degenerate" in str(w[0].message)

    def test_rich_poor_string_input_overrides_rich(self):
        chempots = {
            "limits": {
                "Cd-CdTe": {"Cd": -0.5, "Te": -3.0},
                "CdTe-Te": {"Cd": -2.0, "Te": -1.0},
            },
        }
        with warnings.catch_warnings(record=True) as w:
            # "X-rich"/"X-poor" string should override the ``rich`` kwarg:
            assert chemical_potentials.get_X_rich_poor_limit("Te-rich", chempots, rich=False) == "CdTe-Te"
            assert chemical_potentials.get_X_rich_poor_limit("Te-poor", chempots, rich=True) == "Cd-CdTe"

        _print_warning_info(w)  # for debugging
        assert not w

    def test_invalid_X_raises(self):
        chempots = {"limits": {"A": {"Cu": -1.0}}, "elemental_refs": {}, "limits_wrt_el_refs": {}}
        with pytest.raises(ValueError, match="Invalid input for X"):
            chemical_potentials.get_X_rich_poor_limit("NotAnElement", chempots)

    def test_bulk_first_in_tiebreak_order(self):
        # Same μ_Cu; bulk Cu2O -> intrinsic O before Mn (despite Mn being more electronegatively-similar);
        # first refinement uses max μ_O -> Cu2O-MnO3 here
        chempots = {
            "limits": {  # hypothetical examples
                "Cu2O-MnO2": {"Cu": -1.0, "O": -5.0, "Mn": -1.0},
                "Cu2O-MnO3": {"Cu": -1.0, "O": -4.0, "Mn": -10.0},
            },
        }
        with warnings.catch_warnings(record=True) as w:
            lim = chemical_potentials.get_X_rich_poor_limit(
                "Cu", chempots, bulk_composition="Cu2O", warn_if_multiple=False
            )
        _print_warning_info(w)  # for debugging
        assert not w
        assert lim == "Cu2O-MnO3"

    def test_element_ordering_CuZnMn(self):
        """
        In ``get_X_rich_poor_limit`` we auto-detect the bulk composition as the
        phase appearing in every limit name.

        Here "Cu" is in both (elemental host composition), "Mn"/"Zn" are not
        (extrinsic). In the tie on μ_Cu with no other intrinsic element, the
        ordering then falls to extrinsic elements sorted by electronegativity
        similarity to Cu. Cu(1.90), Mn(1.55), Zn(1.65) -> Zn is more
        electronegatively-similar to Cu than Mn, so Zn is considered first; the
        max μ_Zn among tied limits lives in "Cu-Zn" here.
        """
        chempots = {
            "limits": {
                "Cu-Mn": {"Cu": -1.0, "Mn": -0.5, "Zn": -5.0},
                "Cu-Zn": {"Cu": -1.0, "Mn": -5.0, "Zn": -0.5},
            },
        }
        assert chemical_potentials.get_X_rich_poor_limit("Cu", chempots) == "Cu-Zn"

    def test_element_ordering_AgBiS2(self):
        """
        Test that in a tie-break with a multi-cation composition, A-rich (Ag-
        rich) falls back to the most B-rich (where A and B are the cations; Bi-
        rich here) option of the A-rich options.
        """
        chempots = {
            "limits": {
                "AgBiS2-Ag2S-Bi2S3": {"Ag": -1.0, "Bi": -0.5, "S": -5.0},
                "AgBiS2-AgS2-Bi5S7": {"Ag": -1.005, "Bi": -5.0, "S": -0.5},
            },
        }
        assert chemical_potentials.get_X_rich_poor_limit("Ag", chempots) == "AgBiS2-Ag2S-Bi2S3"

    def test_lexicographic_fallback_tiny_range(self):
        # All μ values tied to within tol for every element -> must fall through to the
        # lexicographic ``max``/``min`` fallback at the end of the function.
        chempots = {
            "limits": {
                "A": {"Cu": -1.0, "O": -1.0},
                "B": {"Cu": -1.0, "O": -1.0},
            },
        }
        result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.get_X_rich_poor_limit,
            "Cu",
            chempots,
            bulk_composition="Cu2O",
        )
        assert result == "B"  # max between A and B
        assert len(w) == 1
        assert "Multiple chemical potential limits are degenerate" in str(w[0].message)

        result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.get_X_rich_poor_limit,
            "Cu",
            chempots,
            rich=False,
            bulk_composition="Cu2O",
        )
        assert result == "A"  # min between A and B
        assert len(w) == 1
        assert "Multiple chemical potential limits are degenerate" in str(w[0].message)

    def test_get_bulk_comp_from_chempots(self):
        from doped.chemical_potentials import _get_bulk_comp_from_chempots

        def _fake_chempots(*limit_names):
            return {"limits": {name: {} for name in limit_names}}

        # unique composition common to all limit names:
        assert _get_bulk_comp_from_chempots(_fake_chempots("Cd-CdTe", "CdTe-Te")) == "CdTe"

        # multiple common compositions (extrinsic La2Zr2O7 borders the host stability region at every
        # limit; real La-doped ZrO2 example); earliest-listed composition (host ZrO2) preferred:
        assert (
            _get_bulk_comp_from_chempots(_fake_chempots("ZrO2-O2-La2Zr2O7", "Zr3O-ZrO2-La2Zr2O7"))
            == "ZrO2"
        )

        # equal earliest positions -> fewest-element composition preferred (host MgO over MgAl2O4):
        assert _get_bulk_comp_from_chempots(_fake_chempots("MgO-MgAl2O4-O2", "MgAl2O4-MgO-Mg")) == "MgO"

        # single-limit system (e.g. extrinsically-doped elemental Se); earliest-listed preferred:
        assert _get_bulk_comp_from_chempots(_fake_chempots("Se-SeO2-As2Se3-SeCl4")) == "Se"

        # undeterminable -> None; no common composition, or non-composition limit names:
        assert _get_bulk_comp_from_chempots(_fake_chempots("Cd-CdTe", "ZrO2-O2")) is None
        assert _get_bulk_comp_from_chempots(_fake_chempots("A-B", "A-C")) is None

    def test_get_bulk_comp_from_chempots_extrinsic_phase_listed_first(self):
        from doped.chemical_potentials import _get_bulk_comp_from_chempots

        # La is absent from the other phases, so host ZrO2 is chosen:
        chempots = {"limits": {"La2Zr2O7-Zr3O-ZrO2": {}, "La2Zr2O7-ZrO2-O2": {}}}
        assert _get_bulk_comp_from_chempots(chempots) == "ZrO2"

    def test_parse_limit_without_limits_key(self):
        from doped.thermodynamics import _parse_limit

        # no ``"limits"`` key (e.g. only ``"limits_wrt_el_refs"``), so informative error, not ``KeyError``:
        with pytest.raises(ValueError, match="the supplied chempots are not in the doped format"):
            _parse_limit({"limits_wrt_el_refs": {"Cd-CdTe": {"Cd": 0.0, "Te": -1.0}}}, "Cd-rich")

    def test_raises_missing_element(self):
        chempots = {"limits": {"A": {"O": -1.0}}, "elemental_refs": {}, "limits_wrt_el_refs": {}}
        with pytest.raises(ValueError, match="Could not find Cu"):
            chemical_potentials.get_X_rich_poor_limit("Cu", chempots)

    @pytest.mark.filterwarnings("always::DeprecationWarning")  # deliberate deprecated-API test
    def test_deprecated_aliases_warn_and_forward(self):
        chempots = {
            "limits": {
                "Cd-CdTe": {"Cd": -0.5, "Te": -3.0},
                "CdTe-Te": {"Cd": -2.0, "Te": -1.0},
            },
        }
        result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.get_X_rich_limit, "Te", chempots
        )
        assert result == "CdTe-Te"
        assert len(w) == 1
        assert issubclass(w[0].category, DeprecationWarning)
        assert "get_X_rich_limit" in str(w[0].message)
        assert "deprecated" in str(w[0].message)

        result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.get_X_poor_limit, "Te", chempots
        )
        assert result == "Cd-CdTe"
        assert len(w) == 1
        assert issubclass(w[0].category, DeprecationWarning)
        assert "get_X_poor_limit" in str(w[0].message)
        assert "deprecated" in str(w[0].message)


@requires_api_key
class TestSb2Si2Te6Chempots(unittest.TestCase):
    """
    Build a hypothetical ``Sb2Si2Te6`` chempots dict (via the MP Sb-Si-Te
    entries and a below-hull bulk entry) and exercise the downstream
    ``plot_chempot_heatmap`` and ``get_X_rich_poor_limit`` code paths.

    The heatmap plots previously failed for this system because the stability
    region is a simple simplex (a single triangular domain with only three
    vertices, which causes Delaunay triangulation to fail) that the old
    grid/labelling code did not handle natively.
    """

    @classmethod
    def setUpClass(cls):
        Sb_Si_Te_entries = chemical_potentials.get_entries_in_chemsys("Sb-Si-Te", api_key=api_key)
        phase_diagram = chemical_potentials.PhaseDiagram(Sb_Si_Te_entries)
        # fake bulk entry 50 meV below the convex hull so SbSiTe3 becomes
        # stable and we can extract its chempot limits:
        bulk_entry = ComputedEntry(
            Composition("Sb2Si2Te6"),
            phase_diagram.get_hull_energy(Composition("Sb2Si2Te6")) - 0.05,
            data={
                "energy_above_hull": 0.0,
                "material_id": "mp-0",
                "molecule": False,
                "summary": {
                    "band_gap": None,
                    "total_magnetization": None,
                    "database_IDs": {},
                },
            },
        )
        cls.chempots = chemical_potentials.get_doped_chempots_from_entries(
            [bulk_entry, *Sb_Si_Te_entries], Composition("Sb2Si2Te6")
        )

    def _plot_heatmap_no_warnings(self, **kwargs):
        # simple-simplex stability region: previously failed due to the grid/
        # labelling code not handling single-triangle domains natively.
        with warnings.catch_warnings(record=True) as w:
            fig = chemical_potentials.plot_chempot_heatmap(
                self.chempots, composition="Sb2Si2Te6", **kwargs
            )
        _print_warning_info(w)
        assert not w
        return fig

    @custom_mpl_image_compare(filename="Sb2Si2Te6_chempot_heatmap_default.png")
    def test_Sb2Si2Te6_chempot_heatmap_default(self):
        return self._plot_heatmap_no_warnings()

    @custom_mpl_image_compare(filename="Sb2Si2Te6_chempot_heatmap_default.png")
    def test_Sb2Si2Te6_chempot_heatmap_cartesian(self):
        """
        Should give same plot, just testing Cartesian grid generation.
        """
        return self._plot_heatmap_no_warnings(cartesian=True)

    def test_Si_rich_limit_degeneracy(self):
        """
        Si-rich is degenerate between ``SiSbTe3-Sb2Te3-Si`` and ``SiSbTe3-Si-
        SiTe2`` (both at μ_Si = 0).

        The tie-break sorts the remaining bulk elements by electronegativity
        similarity to Si (χ=1.90): Sb (χ=2.05, Δ=0.15) is closer than Te
        (χ=2.10, Δ=0.20), so Sb is considered first, and the most Sb-rich tied
        limit (``SiSbTe3-Sb2Te3-Si``, μ_Sb ≈ -0.398) wins over
        ``SiSbTe3-Si-SiTe2`` (μ_Sb ≈ -0.448).
        """
        # chempots_df = pd.DataFrame.from_dict(self.chempots["limits_wrt_el_refs"], orient="index")
        # print("\nSb2Si2Te6 chempots (wrt elemental refs):")
        # print(chempots_df)  # for debugging/checking
        limits_wrt_el_refs = self.chempots["limits_wrt_el_refs"]
        for limit in ("SiSbTe3-Sb2Te3-Si", "SiSbTe3-Si-SiTe2"):  # both at μ_Si = 0; degenerate
            assert np.isclose(limits_wrt_el_refs[limit]["Si"], 0, atol=1e-4)
        assert np.isclose(limits_wrt_el_refs["SiSbTe3-Sb2Te3-Si"]["Sb"], -0.3982, atol=1e-3)
        assert np.isclose(limits_wrt_el_refs["SiSbTe3-Si-SiTe2"]["Sb"], -0.4482, atol=1e-3)
        result, _stdout, w = _run_func_and_capture_stdout_warnings(
            chemical_potentials.get_X_rich_poor_limit, "Si-rich", self.chempots
        )
        assert result == "SiSbTe3-Sb2Te3-Si"
        assert len(w) == 1
        assert "Multiple chemical potential limits are degenerate" in str(w[0].message)


class TestChemicalPotentialGridGeometry(unittest.TestCase):
    """
    Synthetic higher-dimensional geometry tests without API/fixture
    requirements.
    """

    def test_cartesian_max_points_uses_exact_mesh_size(self):
        vertices = pd.DataFrame(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            columns=["x", "y", "z"],
        )
        with warnings.catch_warnings(record=True) as caught:
            grid_df = chemical_potentials.ChemicalPotentialGrid.from_dataframe(vertices).get_grid(
                resolution=1 / 3.1,
                max_points=10,
                cartesian=True,
                include_vertices=False,
            )
        assert 0 < len(grid_df) <= 10
        assert sum("max_points" in str(warning.message) for warning in caught) == 1

    def test_grid_size_vertices_and_bounds(self):
        """
        ``n_points`` sets the grid density (so is an estimate of the output
        grid size; grid points are shared between the simplices of barycentric
        grids), with ``include_vertices=False`` excluding the vertices from
        barycentric grids, and Cartesian grids spanning the full chemical
        potential ranges.
        """
        vertices = pd.DataFrame(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            columns=["x", "y", "z"],
        )
        grid = chemical_potentials.ChemicalPotentialGrid.from_dataframe(vertices)
        for n_points in [10, 50, 200]:
            for cartesian in [False, True]:
                for include_vertices in [True, False]:
                    grid_df = grid.get_grid(
                        n_points=n_points, cartesian=cartesian, include_vertices=include_vertices
                    )
                    assert n_points / 2 <= len(grid_df) <= 3 * n_points
                    assert not grid_df.duplicated().any()
                    if cartesian:  # full ranges spanned, for each coordinate
                        assert all(set(grid_df[col]) >= {0, 1} for col in ["x", "y"])
                    else:
                        at_vertices = grid_df[["x", "y"]].isin([0, 1]).all(axis=1)
                        assert at_vertices.sum() == (4 if include_vertices else 0)

        for kwargs, error_message in [
            ({"resolution": 0}, "`resolution` must be positive"),
            ({"resolution": -0.1}, "`resolution` must be positive"),
            ({"n_points": None}, "Either `n_points` or a (finite) `resolution` must be set"),
        ]:
            with pytest.raises(ValueError) as exc:
                grid.get_grid(**kwargs)
            assert error_message in str(exc.value)

        with pytest.raises(ValueError) as exc:
            chemical_potentials.ChemicalPotentialGrid({"limits": {"A-B": {"A": -1, "B": 0}}})
        assert "has 'limits' but no 'limits_wrt_el_refs'" in str(exc.value)

    def test_grid_uses_complete_affine_basis(self):
        # rank-3 region in 5 columns: ``2u`` and ``-3u-v`` are dependent (not last), ``w`` is an
        # independent extrinsic coordinate (last column, so must not be assumed dependent):
        uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        vertices = pd.DataFrame(
            [[u, v, 2 * u, -3 * u - v, w] for u, v in uv for w in (0.0, 1.0)],
            columns=["u", "v", "2u", "-3u-v", "w"],
        )
        grid = chemical_potentials.ChemicalPotentialGrid.from_dataframe(vertices)
        for cartesian in (False, True):
            grid_df = grid.get_grid(n_points=20, cartesian=cartesian, decimal_places=6)
            assert grid_df.columns.tolist() == vertices.columns.tolist()
            assert np.ptp(grid_df["w"]) == 1
            np.testing.assert_allclose(grid_df["2u"], 2 * grid_df["u"], atol=2e-6)
            np.testing.assert_allclose(grid_df["-3u-v"], -3 * grid_df["u"] - grid_df["v"], atol=2e-6)
            assert np.linalg.matrix_rank(grid_df.to_numpy(), tol=1e-4) == 3  # rank 3

        # fixing a `dependent` column makes a formerly-independent one (``v``) dependent in the
        # sub-polytope:
        constrained = grid.get_grid(n_points=20, fixed_elements={"-3u-v": -1.5}, decimal_places=6)
        assert np.ptp(constrained["w"]) == 1
        centred = constrained.to_numpy() - constrained.to_numpy().mean(axis=0)
        assert np.linalg.matrix_rank(centred, tol=1e-4) == 2  # tol above the 6-d.p. rounding noise
        np.testing.assert_allclose(constrained["2u"], 2 * constrained["u"], atol=2e-6)
        np.testing.assert_allclose(constrained["v"], 1.5 - 3 * constrained["u"], atol=2e-6)

    def test_plane_intersection_hull_vertices(self):
        """
        ``_intersect_hull_with_plane`` returns only the vertices of the
        (convex) cross-section: a unit cube cut at ``x = 0.5`` gives its 4
        corners, not every pairwise vertex crossing (16), which otherwise
        compound under repeated ``fixed_elements`` cuts (e.g. 67 limits ->
        ~48,000 "vertices" for Na2FePO4F with two fixed elements, crashing the
        heatmap triangulation).
        """
        cube = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
        square = chemical_potentials._intersect_hull_with_plane(cube, 0, 0.5)
        assert square.shape == (4, 3)
        assert np.allclose(square[:, 0], 0.5)
        assert set(map(tuple, square[:, 1:])) == {(0, 0), (0, 1), (1, 0), (1, 1)}
        segment = chemical_potentials._intersect_hull_with_plane(square, 1, 0.5)  # second cut -> edge
        assert set(map(tuple, segment)) == {(0.5, 0.5, 0.0), (0.5, 0.5, 1.0)}  # midpoints
        face = chemical_potentials._intersect_hull_with_plane(cube, 0, 1 - 1e-8)  # on-plane (within tol)
        assert set(map(tuple, face)) == {(1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)}  # vertices, once each
        # near-coincident/collinear crossings (e.g. from rounded limits) merge to within ``tol``:
        noisy_cube = cube + np.random.default_rng(0).uniform(-1e-6, 1e-6, cube.shape)
        assert len(chemical_potentials._intersect_hull_with_plane(noisy_cube, 0, 0.5, tol=1e-4)) == 4
        assert len(chemical_potentials._intersect_hull_with_plane(noisy_cube, 0, 0.5, tol=1e-9)) > 4
        with pytest.raises(ValueError, match="does not meet the hull"):
            chemical_potentials._intersect_hull_with_plane(cube, 0, 1.5)

    def test_griddata_in_hull_absolute_tolerance(self):
        """
        ``_griddata_linear_in_hull`` keeps query points within ``tol``
        (absolute) of the hull, rather than only ``find_simplex``'s barycentric
        tolerance (which scales with simplex size, admitting points ~``tol`` x
        simplex extent outside; vertex-order-dependently).
        """
        X = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
        xi = np.array([[5.0, 5.0], [10.0 + 5e-5, 5.0], [10.0 + 5e-4, 5.0]])  # inside, within tol, outside
        out = chemical_potentials._griddata_linear_in_hull(X, X.sum(axis=1), xi, tol=1e-4)
        np.testing.assert_allclose(out[:, :2], xi[:2])  # (10.0005, 5) dropped; previously admitted
        np.testing.assert_allclose(out[:, 2], out[:, :2].sum(axis=1), atol=1e-3)


class TestChemicalPotentialGrid1D(unittest.TestCase):
    """
    Tests for 1D (binary system) |ChemicalPotentialGrid| support: the stable
    chemical potential range is a line segment, gridded by uniform (linear)
    interpolation between the two limits.

    Uses synthetic vertices (no API/fixture requirements). Higher-dimensional
    grid behaviour is tested in ``TestChemicalPotentialGrid`` (and
    ``test_optimise.py`` / ``test_fermisolver.py``).
    """

    @classmethod
    def setUpClass(cls):
        cls.chempots = {  # CdTe-style binary limits, with >6 d.p. precision values:
            "Cd-rich": {"Cd": 0.0, "Te": -1.2513173828125002},
            "Cd-poor": {"Cd": -1.2513173828125002, "Te": 0.0},
        }
        cls.grid = chemical_potentials.ChemicalPotentialGrid(cls.chempots)

    def test_1d_grid_generation(self):
        grid_df = self.grid.get_grid(n_points=30)
        assert list(grid_df.columns) == ["μ_Cd (eV)", "μ_Te (eV)"]
        assert len(grid_df) >= 30
        # all points on the stability line (μ_X + μ_Y = ΔHf):
        assert np.allclose(grid_df.sum(axis=1), -1.2513173828125002, atol=1e-4)
        # uniformly spaced along the line (rounding collapses exact-vertex/rounded-copy near-dupes):
        interior = np.unique(np.round(grid_df["μ_Cd (eV)"].to_numpy(), 4))
        assert np.ptp(np.diff(interior)) <= 1.01e-4  # uniform spacing (diff range; ``ptp``) <= rounding
        for limit_dict in self.chempots.values():  # limits themselves included exactly (unrounded):
            assert any(
                (row["μ_Cd (eV)"] == limit_dict["Cd"]) and (row["μ_Te (eV)"] == limit_dict["Te"])
                for _idx, row in grid_df.iterrows()
            )
        # cartesian equivalent to barycentric for a line:
        assert grid_df.equals(self.grid.get_grid(n_points=30, cartesian=True))

    def test_1d_grid_resolution_and_max_points(self):
        grid_df = self.grid.get_grid(resolution=0.1)
        interior = np.unique(np.round(grid_df["μ_Cd (eV)"].to_numpy(), 4))  # collapse vertex near-dupes
        mu_spacings = np.diff(interior)  # ``resolution`` sets the grid spacing in the independent
        # (gridded) chempot axes -- at most the requested resolution (to the 4-d.p. rounding), no more than
        # 2x finer (``n = ceil(length / resolution)`` -> ``spacing > resolution / 2``), and uniform:
        assert mu_spacings.max() <= 0.1 + 1.5e-4
        assert mu_spacings.min() > 0.05
        assert np.ptp(mu_spacings) <= 1.01e-4  # uniform spacing, to within rounding quantum

        with warnings.catch_warnings(record=True) as w:
            clamped = self.grid.get_grid(resolution=1e-6, max_points=100)
        assert len(clamped) <= 105  # max_points cap (+ exact vertices)
        assert any("max_points" in str(warning.message) for warning in w)

    def test_1d_grid_sort_option(self):
        """
        ``sort=False`` should give the same rows, just in generation order --
        vertices first, so the exact chemical potential limits still precede
        their rounded lattice copies.
        """
        sorted_df = self.grid.get_grid(n_points=100)
        unsorted_df = self.grid.get_grid(n_points=100, sort=False)
        assert len(sorted_df) == len(unsorted_df)
        assert sorted_df["μ_Cd (eV)"].round(4).is_monotonic_increasing
        assert not unsorted_df["μ_Cd (eV)"].round(4).is_monotonic_increasing  # generation order
        np.testing.assert_allclose(  # same points, different order:
            np.sort(sorted_df.to_numpy(), axis=0), np.sort(unsorted_df.to_numpy(), axis=0)
        )
        vertices = self.grid.vertices.to_numpy()
        assert np.array_equal(unsorted_df.iloc[: len(vertices)].to_numpy(), vertices)

    def test_1d_grid_fixed_elements_error(self):
        """
        ``fixed_elements`` needs a ternary or higher system (>= 2 free chemical
        potentials must remain); on a binary it must fail with a message.
        """
        for fixed_elements in [{"Cd": -0.5}, {"Cd": -0.5, "Te": -0.75}]:  # one, then all, fixed
            with pytest.raises(ValueError) as exc:
                self.grid.get_grid(n_points=30, fixed_elements=fixed_elements)
            assert f"Fixing {len(fixed_elements)} of the 2 chemical potentials" in str(exc.value)
            assert "requires a ternary or higher-dimensional system" in str(exc.value)

    def test_1d_grid_unordered_collinear_vertices(self):
        """
        >2 collinear vertices supplied out of order, as arises for
        ``fixed_elements`` sub-polytopes (e.g. Cu2SiSe3 with ``{"Si": -0.3}``
        giving 6 collinear sub-vertices); the segment endpoints must be found
        by value, not input order.
        """
        mu_A = [-0.0868, -0.0553, -0.0253, -0.1150, -0.1400]  # true endpoints at positions 2 and 4
        vertices = pd.DataFrame({"μ_Cu (eV)": mu_A, "μ_Se (eV)": [-1.0 - x for x in mu_A]})
        grid_df = chemical_potentials.ChemicalPotentialGrid.from_dataframe(vertices).get_grid(
            n_points=20, decimal_places=6
        )
        assert np.isclose(grid_df["μ_Cu (eV)"].min(), -0.1400, atol=1e-8)
        assert np.isclose(grid_df["μ_Cu (eV)"].max(), -0.0253, atol=1e-8)
        assert np.allclose(grid_df["μ_Cu (eV)"] + grid_df["μ_Se (eV)"], -1.0, atol=1e-5)
        assert len(grid_df["μ_Cu (eV)"].round(4).unique()) >= 20  # full segment gridded, not a sub-span

    def test_constrained_1d_grid(self):
        """
        ``fixed_elements`` on a ternary system gives a 1D constrained sub-
        space; check the generated line grid against hand-computed segment
        endpoints (the ``μ_Si = -0.3`` plane cuts the triangle below along the.

        segment from ``μ_Cu = -0.7`` to ``μ_Cu = 0``, with
        ``μ_Se = -0.7 - 0.5 μ_Cu``).
        """
        chempots = {
            "A": {"Cu": 0.0, "Si": 0.0, "Se": -1.0},
            "B": {"Cu": -1.0, "Si": 0.0, "Se": -0.5},
            "C": {"Cu": 0.0, "Si": -1.0, "Se": 0.0},
        }
        grid_df = chemical_potentials.ChemicalPotentialGrid(chempots).get_grid(
            n_points=30, fixed_elements={"Si": -0.3}, decimal_places=6
        )
        assert np.allclose(grid_df["μ_Si (eV)"], -0.3, atol=1e-8)
        assert np.isclose(grid_df["μ_Cu (eV)"].min(), -0.7, atol=1e-6)
        assert np.isclose(grid_df["μ_Cu (eV)"].max(), 0.0, atol=1e-6)
        assert np.allclose(grid_df["μ_Se (eV)"], -0.7 - 0.5 * grid_df["μ_Cu (eV)"], atol=1e-5)
        assert len(grid_df["μ_Cu (eV)"].round(4).unique()) >= 30

    def test_multinary_two_limit_line(self):
        """
        Two chemical potential limits of a multinary system (a collinear vertex
        pair varying in `all` columns) are detected as a 1D space via the
        affine rank of the vertex set, and gridded as a line segment.
        """
        chempots = {
            "A": {"Cu": -0.1234567890123456, "Si": -0.7, "Se": -0.25},
            "B": {"Cu": -0.5, "Si": -0.1, "Se": -0.9876543210987654},
        }
        grid = chemical_potentials.ChemicalPotentialGrid(chempots)
        grid_df = grid.get_grid(n_points=20, decimal_places=6)
        assert list(grid_df.columns) == ["μ_Cu (eV)", "μ_Si (eV)", "μ_Se (eV)"]
        assert len(grid_df) >= 20
        vertices = grid.vertices.to_numpy()
        grid_points = grid_df.to_numpy()
        for vertex in vertices:  # limits themselves included exactly (unrounded)
            assert any(np.array_equal(row, vertex) for row in grid_points)

        # all points on the segment between the two limits (uniformly spaced):
        direction = vertices[1] - vertices[0]
        t = (grid_points - vertices[0]) @ direction / (direction @ direction)
        assert np.abs(grid_points - (vertices[0] + np.outer(t, direction))).max() < 1e-5
        assert t.min() >= -1e-8
        assert t.max() <= 1 + 1e-8
        interior = np.unique(np.round(t, 4))
        assert np.diff(interior).max() < 2 * np.diff(interior).min()
        # cartesian equivalent to barycentric for a line:
        assert grid_df.equals(grid.get_grid(n_points=20, cartesian=True, decimal_places=6))
