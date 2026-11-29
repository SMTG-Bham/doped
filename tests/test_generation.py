"""
Tests for the `doped.generation` module.

Implicitly tests the `doped.utils.symmetry` module as well.
"""

import copy
import filecmp
import gzip
import os
import random
import sys
import tempfile
import unittest
import warnings
from io import StringIO
from queue import SimpleQueue
from unittest.mock import patch

import numpy as np
import pytest
from ase.build import bulk, make_supercell
from monty.json import MontyDecoder
from monty.serialization import dumpfn, loadfn
from pymatgen.analysis.defects.core import DefectType
from pymatgen.core.entries import ComputedStructureEntry
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import DummySpecies, Species
from pymatgen.core.surface import SlabGenerator
from pymatgen.io.vasp import Poscar
from test_utils import (
    EXAMPLE_DIR,
    _compare_attributes,
    _compare_prim_interstitial_coords,
    _print_warning_info,
    _run_func_and_capture_stdout_warnings,
    _run_heavy_tests,
    data_dir,
    if_present_rm,
    vasp_data_dir,
)

from doped.core import (
    Defect,
    DefectEntry,
    Interstitial,
    Substitution,
    Vacancy,
    _falling_back_to_common_oxi_states_warning,
    _guess_and_set_struct_oxi_states,
    _guess_and_set_struct_oxi_states_icsd_prob,
    _guess_and_set_struct_oxi_states_icsd_prob_process,
)
from doped.generation import (
    DefectsGenerator,
    _element_sort_func,
    get_bond_centre_sites,
    get_defect_name_from_defect,
    get_defect_name_from_entry,
    get_interstitial_sites,
)
from doped.io.vasp.inputs import DefectsSet
from doped.utils.efficiency import PeriodicSite, SpacegroupAnalyzer, Structure, StructureMatcher_scan_stol
from doped.utils.supercells import get_min_image_distance, min_dist
from doped.utils.symmetry import (
    get_BCS_conventional_structure,
    get_min_dist_between_equiv_sites,
    get_spglib_conv_structure,
    group_order_from_schoenflies,
    summed_dist,
    swap_axes,
    translate_structure,
)

default_supercell_gen_kwargs = {
    "min_image_distance": 10.0,  # same as current pymatgen-analysis-defects `min_length` ( = 10)
    "min_atoms": 50,  # different from current pymatgen-analysis-defects `min_atoms` ( = 80)
    "ideal_threshold": 0.1,
    "force_cubic": False,
    "force_diagonal": False,
}


def _check_defect_entry(
    defect_entry,
    defect_name,
    defect_gen,
    oriented_conv_structure,
    charge_states_removed=False,
):
    print(f"Checking DefectEntry {defect_name} attributes")
    assert defect_entry.name == defect_name
    assert defect_entry.charge_state == int(defect_name.split("_")[-1])
    assert defect_entry.wyckoff
    assert defect_entry.defect
    assert defect_entry.defect.wyckoff == defect_entry.wyckoff
    assert np.array_equal(defect_entry.defect.conv_cell_frac_coords, defect_entry.conv_cell_frac_coords)
    assert np.allclose(
        defect_entry.sc_entry.structure.lattice.matrix,
        defect_gen.bulk_supercell.lattice.matrix,
    )

    # only run more intensive checks on neutral entries, as charged entries are just copies of this
    if defect_entry.charge_state == 0:
        # test defect name re-determination, with relaxed & unrelaxed symmetry determination (fine even in
        # periodicity-breaking supercells, via local isometry analyses in
        # ``point_symmetry_from_defect_entry``); for defective host supercells, ``doped`` detects when the
        # local analysis is unreliable, warning and falling back to the global configuration symmetry of
        # the defect supercell (which can exceed the site symmetry) -- see its docstring:
        with warnings.catch_warnings(record=True) as w:
            relaxed_defect_name = get_defect_name_from_entry(defect_entry)
            unrelaxed_defect_name = get_defect_name_from_entry(defect_entry, relaxed=False)
            assert unrelaxed_defect_name == get_defect_name_from_defect(defect_entry.defect)
        _print_warning_info(w)
        allowed_warning_substrings = ["cannot be determined from the local environment"]
        if get_min_image_distance(defect_gen.bulk_supercell) < 8:  # the supercell-too-small warning
            # legitimately fires for deliberately-tiny test cells (e.g. the 5.11 Å min-image AgCu cell)
            allowed_warning_substrings.append(
                "The supercell is too small for the defect local environment"
            )
        host_symmetry_breaking = defect_entry.calculation_metadata.get(
            "host symmetry breaking beyond local radius"
        )
        assert bool(host_symmetry_breaking) == any(
            "beyond the local symmetry analysis radius" in str(warning.message) for warning in w
        )  # flag & warning in tandem, only for defective host supercells
        if host_symmetry_breaking:
            allowed_warning_substrings.append("beyond the local symmetry analysis radius")
        if relaxed_defect_name != unrelaxed_defect_name:  # only w/flagged defective-host entries where...
            assert host_symmetry_breaking  # ...the configuration symmetry strictly exceeds site symmetry:
            assert group_order_from_schoenflies(
                relaxed_defect_name.split("_")[-2]
            ) > group_order_from_schoenflies(unrelaxed_defect_name.split("_")[-2])
        assert not [
            warning
            for warning in w
            if not any(substring in str(warning.message) for substring in allowed_warning_substrings)
        ]

        assert np.allclose(
            defect_entry.conventional_structure.lattice.matrix,
            defect_entry.defect.conventional_structure.lattice.matrix,
            atol=1e-3,
        )
        assert np.allclose(
            np.abs(defect_entry.conventional_structure.lattice.matrix),
            np.abs(oriented_conv_structure.lattice.matrix),
            atol=1e-3,
        )  # may also have multiplied axes by -1 to get a positive determinant
        # test no unwanted structure reordering
        for structure in [
            *(
                [
                    defect_entry.defect_supercell,
                    defect_entry.bulk_supercell,
                    defect_entry.sc_entry.structure,
                ]
                if defect_gen.generate_supercell
                else []  # input structure used directly as supercell (``generate_supercell=False``)
                # can be unordered (e.g. interleaved species), which is preserved by design
            ),
            defect_entry.conventional_structure,
        ]:
            assert len(Poscar(structure).site_symbols) == len(
                set(Poscar(structure).site_symbols)
            )  # no duplicates

        # get minimum distance of defect_entry.conv_cell_frac_coords to any site in
        # defect_entry.conventional_structure
        distance_matrix = defect_entry.conventional_structure.lattice.get_all_distances(
            defect_entry.conventional_structure.frac_coords, defect_entry.conv_cell_frac_coords
        )[:, 0]
        if len(distance_matrix[distance_matrix > 0.01]) > 0:
            min_distance = distance_matrix[distance_matrix > 0.01].min()
        else:  # only one site in conventional cell
            min_distance = min_dist(defect_entry.conventional_structure)

        if defect_gen.interstitial_gen_kwargs is not False:
            assert min_distance > defect_gen.interstitial_gen_kwargs.get(
                "min_dist", 0.9
            )  # default min_dist = 0.9
        for conv_cell_frac_coords in defect_entry.equiv_conv_cell_frac_coords:
            distance_matrix = defect_entry.conventional_structure.lattice.get_all_distances(
                defect_entry.conventional_structure.frac_coords, conv_cell_frac_coords
            )[:, 0]
            if len(distance_matrix[distance_matrix > 0.01]) > 0:
                equiv_min_distance = distance_matrix[distance_matrix > 0.01].min()
            else:  # only one site in conventional cell
                equiv_min_distance = min_dist(defect_entry.conventional_structure)

            assert np.isclose(min_distance, equiv_min_distance, atol=0.01)

        # test equivalent_sites for defects:
        if (
            all(hasattr(sp, "oxi_state") for sp in defect_entry.defect.structure.composition.elements)
            and len({sp.symbol: sp.oxi_state for sp in defect_entry.defect.structure.composition.elements})
            == len(defect_entry.defect.structure.composition.elements)
        ) or all(
            not hasattr(sp, "oxi_state") for sp in defect_entry.defect.structure.composition.elements
        ):
            # single-valence, otherwise skip equiv sites / multiplicity checks (due to pymatgen
            # defects issues in determining equiv sites / multiplicities in these cases)
            # test multiplicity functions:
            print(len(defect_entry.defect.equivalent_sites), defect_entry.defect.multiplicity)
            assert len(defect_entry.defect.equivalent_sites) == defect_entry.defect.multiplicity
            assert defect_entry.defect.multiplicity == defect_entry.defect.get_multiplicity()
            from pymatgen.analysis.defects.core import Substitution as pmg_Substitution
            from pymatgen.analysis.defects.core import Vacancy as pmg_Vacancy

            defect_type_dict = {
                DefectType.Vacancy: pmg_Vacancy,
                DefectType.Substitution: pmg_Substitution,
            }
            # test that custom doped multiplicity function matches pymatgen function (which is only defined
            # for Vacancies/Substitutions, and fails with periodicity-breaking cells (but don't have them
            # here with _generated_ defects, where we use the primitive cell for Defect.structure):
            if defect_entry.defect.defect_type in defect_type_dict:
                assert (
                    defect_type_dict[defect_entry.defect.defect_type].get_multiplicity(defect_entry.defect)
                    == defect_entry.defect.get_multiplicity()
                )

            # now we fold down to primitive to calculate the multiplicity, which avoids issues with
            # periodicity breaking etc. -- test here:
            supercell_defect = MontyDecoder().process_decoded(
                {
                    "@module": "doped.core",
                    "@class": str(type(defect_entry.defect)).split(".")[-1].strip("'>"),
                    "structure": defect_entry.bulk_supercell,
                    "site": defect_entry.defect_supercell_site,
                }
            )
            print(supercell_defect.multiplicity, defect_entry.defect.multiplicity)
            assert supercell_defect.multiplicity == defect_entry.defect.multiplicity * round(
                len(defect_entry.bulk_supercell) / len(defect_entry.defect.structure)
            )
            assert supercell_defect.multiplicity == supercell_defect.get_multiplicity()
            assert defect_entry.defect.site in defect_entry.defect.equivalent_sites

            if (
                supercell_defect.defect_type in defect_type_dict
                and defect_gen.primitive_structure.composition.get_reduced_formula_and_factor(
                    iupac_ordering=True
                )[0]
                not in [  # skip periodicity-breaking cases with pymatgen methods (which don't account for
                    "SiSbTe3",  # this, while doped does)
                    "Ag2Se",
                    "Ga2O3",  # used in test_complexes.py
                ]
            ):
                assert (
                    defect_type_dict[supercell_defect.defect_type].get_multiplicity(supercell_defect)
                    == supercell_defect.get_multiplicity()
                )

            assert np.allclose(
                defect_entry.bulk_supercell.lattice.matrix, defect_gen.bulk_supercell.lattice.matrix
            )
            num_prim_cells_in_conv_cell = len(defect_entry.conventional_structure) / len(
                defect_entry.defect.structure
            )
            print(defect_entry.defect.multiplicity, num_prim_cells_in_conv_cell, defect_entry.wyckoff)
            assert defect_entry.defect.multiplicity * num_prim_cells_in_conv_cell == int(
                defect_entry.wyckoff[:-1]
            )
            assert len(defect_entry.equiv_conv_cell_frac_coords) == int(defect_entry.wyckoff[:-1])
            assert len(defect_entry.defect.equiv_conv_cell_frac_coords) == int(defect_entry.wyckoff[:-1])
            assert any(
                np.array_equal(conv_coords_array, defect_entry.conv_cell_frac_coords)
                for conv_coords_array in defect_entry.equiv_conv_cell_frac_coords
            )
            for equiv_conv_cell_frac_coords in defect_entry.equiv_conv_cell_frac_coords:
                assert any(
                    np.array_equal(equiv_conv_cell_frac_coords, x)
                    for x in defect_entry.defect.equiv_conv_cell_frac_coords
                )
            assert len(defect_entry.equivalent_supercell_sites) == int(defect_entry.wyckoff[:-1]) * (
                len(defect_entry.bulk_supercell) / len(defect_entry.conventional_structure)
            )
        assert defect_entry.defect_supercell_site in defect_entry.equivalent_supercell_sites
        assert np.isclose(
            defect_entry.defect_supercell_site.frac_coords,
            defect_entry.sc_defect_frac_coords,
            atol=1e-5,
        ).all()

        for equiv_site in defect_entry.defect.equivalent_sites:
            nearest_atoms = defect_entry.defect.structure.get_sites_in_sphere(
                equiv_site.coords,
                5,
            )
            nn_distances = np.array([nn.distance_from_point(equiv_site.coords) for nn in nearest_atoms])
            if len(nn_distances[nn_distances > 0.01]) == 0:
                # no NNs within 5 Å, expand search to max lattice vector to ensure at least one NN:
                nearest_atoms = defect_entry.defect.structure.get_sites_in_sphere(
                    equiv_site.coords,
                    max(defect_entry.defect.structure.lattice.abc) + 0.1,
                )
                nn_distances = np.array(
                    [nn.distance_from_point(equiv_site.coords) for nn in nearest_atoms]
                )

            nn_distance = min(nn_distances[nn_distances > 0.01])  # minimum nonzero distance
            print(defect_entry.name, equiv_site.coords, nn_distance, min_distance)
            assert np.isclose(min_distance, nn_distance, atol=0.01)  # same min_distance as from
            # conv_cell_frac_coords testing above

    assert defect_entry.bulk_entry is None

    # Sb2Se3, Ag2Se and Sn5O6 are the 3 test cases included so far where the lattice vectors swap,
    # first 2 with [1, 0, 2] mapping, Sn5O6 with [2, 1, 0]
    assert defect_entry._BilbaoCS_conv_cell_vector_mapping in [[0, 1, 2], [1, 0, 2], [2, 1, 0]]

    assert (
        defect_entry._BilbaoCS_conv_cell_vector_mapping
        == defect_entry.defect._BilbaoCS_conv_cell_vector_mapping
    )
    assert defect_entry.defect_supercell == defect_entry.sc_entry.structure
    assert not defect_entry.corrections
    assert defect_entry.corrected_energy == 0  # check doesn't raise error (with bugfix from SK)

    # test charge state guessing:
    if not charge_states_removed:
        for charge_state_dict in defect_entry.charge_state_guessing_log:
            charge_state = charge_state_dict["input_parameters"]["charge_state"]
            try:
                assert np.isclose(
                    np.prod(list(charge_state_dict["probability_factors"].values())),
                    charge_state_dict["probability"],
                )
            except AssertionError as e:
                if charge_state not in [-1, 0, 1]:
                    raise e

            if charge_state_dict["probability"] > charge_state_dict["probability_threshold"]:
                assert any(
                    defect_name in defect_gen.defect_entries
                    for defect_name in defect_gen.defect_entries
                    if int(defect_name.split("_")[-1]) == charge_state
                    and defect_name.startswith(defect_entry.name.rsplit("_", 1)[0])
                )
            else:
                try:
                    assert all(
                        defect_name not in defect_gen.defect_entries
                        for defect_name in defect_gen.defect_entries
                        if int(defect_name.split("_")[-1]) == charge_state
                        and defect_name.startswith(defect_entry.name.rsplit("_", 1)[0])
                    )
                except AssertionError as e:
                    # check if intermediate charge state:
                    if all(
                        defect_name not in defect_gen.defect_entries
                        for defect_name in defect_gen.defect_entries
                        if abs(int(defect_name.split("_")[-1])) > abs(charge_state)
                        and defect_name.startswith(defect_entry.name.rsplit("_", 1)[0])
                    ):
                        raise e

    # check __repr__ info:
    assert all(
        i in defect_entry.__repr__()
        for i in [
            f"doped DefectEntry: {defect_entry.name}, with bulk composition:",
            f"and defect: {defect_entry.defect.name}. Available attributes:\n",
            "corrected_energy",
            "Available methods",
            "equilibrium_concentration",
        ]
    )


class DefectsGeneratorTest(unittest.TestCase):
    def setUp(self):
        self.CdTe_data_dir = os.path.join(vasp_data_dir, "CdTe")
        self.prim_cdte = Structure.from_file(f"{EXAMPLE_DIR}/CdTe/relaxed_primitive_POSCAR")
        sga = SpacegroupAnalyzer(self.prim_cdte)
        self.conv_cdte = sga.get_conventional_standard_structure()
        self.fd_up_sc_entry = ComputedStructureEntry(self.conv_cdte, 420, correction=0.0)  # for testing
        # in _check_editing_defect_gen() later
        self.CdTe_bulk_supercell = self.conv_cdte * 2 * np.eye(3)
        self.CdTe_defect_gen_string = (
            "DefectsGenerator for input composition CdTe, space group F-43m with 50 defect entries "
            "created."
        )
        self.CdTe_defect_gen_info = (
            """Vacancies    Guessed Charges    Conv. Cell Coords    Wyckoff
-----------  -----------------  -------------------  ---------
v_Cd         [+1,0,-1,-2]       [0.000,0.000,0.000]  4a
v_Te         [+2,+1,0,-1]       [0.250,0.250,0.250]  4c

Substitutions    Guessed Charges        Conv. Cell Coords    Wyckoff
---------------  ---------------------  -------------------  ---------
Cd_Te            [+4,+3,+2,+1,0]        [0.250,0.250,0.250]  4c
Te_Cd            [+2,+1,0,-1,-2,-3,-4]  [0.000,0.000,0.000]  4a

Interstitials    Guessed Charges        Conv. Cell Coords    Wyckoff
---------------  ---------------------  -------------------  ---------
Cd_i_C3v         [+2,+1,0]              [0.625,0.625,0.625]  16e
Cd_i_Td_Cd2.83   [+2,+1,0]              [0.750,0.750,0.750]  4d
Cd_i_Td_Te2.83   [+2,+1,0]              [0.500,0.500,0.500]  4b
Te_i_C3v         [+4,+3,+2,+1,0,-1,-2]  [0.625,0.625,0.625]  16e
Te_i_Td_Cd2.83   [+4,+3,+2,+1,0,-1,-2]  [0.750,0.750,0.750]  4d
Te_i_Td_Te2.83   [+4,+3,+2,+1,0,-1,-2]  [0.500,0.500,0.500]  4b
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect in the "
            "conventional ('conv.') unit cell, which comprises 4 formula unit(s) of CdTe.\n"
        )

        self.ytos_bulk_supercell = Structure.from_file(f"{EXAMPLE_DIR}/YTOS/Bulk/POSCAR")
        self.ytos_defect_gen_string = (
            "DefectsGenerator for input composition Y2Ti2S2O5, space group I4/mmm with 221 defect "
            "entries created."
        )
        self.ytos_defect_gen_info = (
            """Vacancies    Guessed Charges     Conv. Cell Coords    Wyckoff
-----------  ------------------  -------------------  ---------
v_Y          [+1,0,-1,-2,-3]     [0.000,0.000,0.334]  4e
v_Ti         [+1,0,-1,-2,-3,-4]  [0.000,0.000,0.079]  4e
v_S          [+2,+1,0,-1]        [0.000,0.000,0.205]  4e
v_O_C2v      [+2,+1,0,-1]        [0.000,0.500,0.099]  8g
v_O_D4h      [+2,+1,0,-1]        [0.000,0.000,0.000]  2a

Substitutions    Guessed Charges              Conv. Cell Coords    Wyckoff
---------------  ---------------------------  -------------------  ---------
Y_Ti             [0,-1]                       [0.000,0.000,0.079]  4e
Y_S              [+5,+4,+3,+2,+1,0]           [0.000,0.000,0.205]  4e
Y_O_C2v          [+5,+4,+3,+2,+1,0]           [0.000,0.500,0.099]  8g
Y_O_D4h          [+5,+4,+3,+2,+1,0]           [0.000,0.000,0.000]  2a
Ti_Y             [+1,0,-1]                    [0.000,0.000,0.334]  4e
Ti_S             [+6,+5,+4,+3,+2,+1,0]        [0.000,0.000,0.205]  4e
Ti_O_C2v         [+6,+5,+4,+3,+2,+1,0]        [0.000,0.500,0.099]  8g
Ti_O_D4h         [+6,+5,+4,+3,+2,+1,0]        [0.000,0.000,0.000]  2a
S_Y              [+3,+2,+1,0,-1,-2,-3,-4,-5]  [0.000,0.000,0.334]  4e
S_Ti             [+2,+1,0,-1,-2,-3,-4,-5,-6]  [0.000,0.000,0.079]  4e
S_O_C2v          [+1,0,-1]                    [0.000,0.500,0.099]  8g
S_O_D4h          [+1,0,-1]                    [0.000,0.000,0.000]  2a
O_Y              [0,-1,-2,-3,-4,-5]           [0.000,0.000,0.334]  4e
O_Ti             [0,-1,-2,-3,-4,-5,-6]        [0.000,0.000,0.079]  4e
O_S              [+1,0,-1]                    [0.000,0.000,0.205]  4e

Interstitials    Guessed Charges        Conv. Cell Coords    Wyckoff
---------------  ---------------------  -------------------  ---------
Y_i_C2v          [+3,+2,+1,0]           [0.000,0.500,0.185]  8g
Y_i_C4v          [+3,+2,+1,0]           [0.000,0.000,0.418]  4e
Y_i_Cs_Ti1.95    [+3,+2,+1,0]           [0.325,0.325,0.039]  16m
Y_i_Cs_Y1.71     [+3,+2,+1,0]           [0.191,0.191,0.144]  16m
Y_i_D2d          [+3,+2,+1,0]           [0.000,0.500,0.250]  4d
Y_i_D4h          [+3,+2,+1,0]           [0.000,0.000,0.500]  2b
Ti_i_C2v         [+4,+3,+2,+1,0]        [0.000,0.500,0.185]  8g
Ti_i_C4v         [+4,+3,+2,+1,0]        [0.000,0.000,0.418]  4e
Ti_i_Cs_Ti1.95   [+4,+3,+2,+1,0]        [0.325,0.325,0.039]  16m
Ti_i_Cs_Y1.71    [+4,+3,+2,+1,0]        [0.191,0.191,0.144]  16m
Ti_i_D2d         [+4,+3,+2,+1,0]        [0.000,0.500,0.250]  4d
Ti_i_D4h         [+4,+3,+2,+1,0]        [0.000,0.000,0.500]  2b
S_i_C2v          [+4,+3,+2,+1,0,-1,-2]  [0.000,0.500,0.185]  8g
S_i_C4v          [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.418]  4e
S_i_Cs_Ti1.95    [+4,+3,+2,+1,0,-1,-2]  [0.325,0.325,0.039]  16m
S_i_Cs_Y1.71     [+4,+3,+2,+1,0,-1,-2]  [0.191,0.191,0.144]  16m
S_i_D2d          [+4,+3,+2,+1,0,-1,-2]  [0.000,0.500,0.250]  4d
S_i_D4h          [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.500]  2b
O_i_C2v          [0,-1,-2]              [0.000,0.500,0.185]  8g
O_i_C4v          [0,-1,-2]              [0.000,0.000,0.418]  4e
O_i_Cs_Ti1.95    [0,-1,-2]              [0.325,0.325,0.039]  16m
O_i_Cs_Y1.71     [0,-1,-2]              [0.191,0.191,0.144]  16m
O_i_D2d          [0,-1,-2]              [0.000,0.500,0.250]  4d
O_i_D4h          [0,-1,-2]              [0.000,0.000,0.500]  2b
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect in the "
            "conventional ('conv.') unit cell, which comprises 2 formula unit(s) of Y2Ti2S2O5.\n"
        )

        self.lmno_primitive = Structure.from_file(f"{data_dir}/Li2Mn3NiO8_POSCAR")
        self.lmno_defect_gen_string = (
            "DefectsGenerator for input composition Li2Mn3NiO8, space group P4_332 with 182 defect "
            "entries created."
        )
        self.lmno_defect_gen_info = (
            """Vacancies    Guessed Charges     Conv. Cell Coords    Wyckoff
-----------  ------------------  -------------------  ---------
v_Li         [+1,0,-1]           [0.004,0.004,0.004]  8c
v_Mn         [+1,0,-1,-2,-3,-4]  [0.121,0.129,0.625]  12d
v_Ni         [+1,0,-1,-2]        [0.625,0.625,0.625]  4b
v_O_C1       [+2,+1,0,-1]        [0.101,0.124,0.392]  24e
v_O_C3       [+2,+1,0,-1]        [0.385,0.385,0.385]  8c

Substitutions    Guessed Charges        Conv. Cell Coords    Wyckoff
---------------  ---------------------  -------------------  ---------
Li_Mn            [0,-1,-2,-3]           [0.121,0.129,0.625]  12d
Li_Ni            [0,-1]                 [0.625,0.625,0.625]  4b
Li_O_C1          [+3,+2,+1,0]           [0.101,0.124,0.392]  24e
Li_O_C3          [+3,+2,+1,0]           [0.385,0.385,0.385]  8c
Mn_Li            [+3,+2,+1,0]           [0.004,0.004,0.004]  8c
Mn_Ni            [+2,+1,0]              [0.625,0.625,0.625]  4b
Mn_O_C1          [+6,+5,+4,+3,+2,+1,0]  [0.101,0.124,0.392]  24e
Mn_O_C3          [+6,+5,+4,+3,+2,+1,0]  [0.385,0.385,0.385]  8c
Ni_Li            [+3,+2,+1,0]           [0.004,0.004,0.004]  8c
Ni_Mn            [0,-1,-2,-3]           [0.121,0.129,0.625]  12d
Ni_O_C1          [+5,+4,+3,+2,+1,0]     [0.101,0.124,0.392]  24e
Ni_O_C3          [+5,+4,+3,+2,+1,0]     [0.385,0.385,0.385]  8c
O_Li             [0,-1,-2,-3]           [0.004,0.004,0.004]  8c
O_Mn             [0,-1,-2,-3,-4,-5,-6]  [0.121,0.129,0.625]  12d
O_Ni             [0,-1,-2,-3,-4]        [0.625,0.625,0.625]  4b

Interstitials    Guessed Charges    Conv. Cell Coords    Wyckoff
---------------  -----------------  -------------------  ---------
Li_i_C1_Ni1.82   [+1,0]             [0.021,0.278,0.258]  24e
Li_i_C1_O1.78    [+1,0]             [0.233,0.492,0.492]  24e
Li_i_C2_Li1.84   [+1,0]             [0.073,0.177,0.125]  12d
Li_i_C2_Li1.87   [+1,0]             [0.375,0.410,0.161]  12d
Li_i_C2_Li1.89   [+1,0]             [0.074,0.375,0.324]  12d
Li_i_C3          [+1,0]             [0.497,0.497,0.497]  8c
Mn_i_C1_Ni1.82   [+4,+3,+2,+1,0]    [0.021,0.278,0.258]  24e
Mn_i_C1_O1.78    [+4,+3,+2,+1,0]    [0.233,0.492,0.492]  24e
Mn_i_C2_Li1.84   [+4,+3,+2,+1,0]    [0.073,0.177,0.125]  12d
Mn_i_C2_Li1.87   [+4,+3,+2,+1,0]    [0.375,0.410,0.161]  12d
Mn_i_C2_Li1.89   [+4,+3,+2,+1,0]    [0.074,0.375,0.324]  12d
Mn_i_C3          [+4,+3,+2,+1,0]    [0.497,0.497,0.497]  8c
Ni_i_C1_Ni1.82   [+4,+3,+2,+1,0]    [0.021,0.278,0.258]  24e
Ni_i_C1_O1.78    [+4,+3,+2,+1,0]    [0.233,0.492,0.492]  24e
Ni_i_C2_Li1.84   [+4,+3,+2,+1,0]    [0.073,0.177,0.125]  12d
Ni_i_C2_Li1.87   [+4,+3,+2,+1,0]    [0.375,0.410,0.161]  12d
Ni_i_C2_Li1.89   [+4,+3,+2,+1,0]    [0.074,0.375,0.324]  12d
Ni_i_C3          [+4,+3,+2,+1,0]    [0.497,0.497,0.497]  8c
O_i_C1_Ni1.82    [0,-1,-2]          [0.021,0.278,0.258]  24e
O_i_C1_O1.78     [0,-1,-2]          [0.233,0.492,0.492]  24e
O_i_C2_Li1.84    [0,-1,-2]          [0.073,0.177,0.125]  12d
O_i_C2_Li1.87    [0,-1,-2]          [0.375,0.410,0.161]  12d
O_i_C2_Li1.89    [0,-1,-2]          [0.074,0.375,0.324]  12d
O_i_C3           [0,-1,-2]          [0.497,0.497,0.497]  8c
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect in the "
            "conventional ('conv.') unit cell, which comprises 4 formula unit(s) of Li2Mn3NiO8.\n"
        )

        self.non_diagonal_ZnS = Structure.from_file(f"{data_dir}/non_diagonal_ZnS_supercell_POSCAR")
        self.zns_defect_gen_string = (
            "DefectsGenerator for input composition ZnS, space group F-43m with 44 defect entries created."
        )
        self.zns_defect_gen_info = (
            """Vacancies    Guessed Charges    Conv. Cell Coords    Wyckoff
-----------  -----------------  -------------------  ---------
v_Zn         [+1,0,-1,-2]       [0.000,0.000,0.000]  4a
v_S          [+2,+1,0,-1]       [0.250,0.250,0.250]  4c

Substitutions    Guessed Charges        Conv. Cell Coords    Wyckoff
---------------  ---------------------  -------------------  ---------
Zn_S             [+4,+3,+2,+1,0]        [0.250,0.250,0.250]  4c
S_Zn             [+2,+1,0,-1,-2,-3,-4]  [0.000,0.000,0.000]  4a

Interstitials    Guessed Charges    Conv. Cell Coords    Wyckoff
---------------  -----------------  -------------------  ---------
Zn_i_C3v         [+2,+1,0]          [0.625,0.625,0.625]  16e
Zn_i_Td_S2.35    [+2,+1,0]          [0.500,0.500,0.500]  4b
Zn_i_Td_Zn2.35   [+2,+1,0]          [0.750,0.750,0.750]  4d
S_i_C3v          [+2,+1,0,-1,-2]    [0.625,0.625,0.625]  16e
S_i_Td_S2.35     [+2,+1,0,-1,-2]    [0.500,0.500,0.500]  4b
S_i_Td_Zn2.35    [+2,+1,0,-1,-2]    [0.750,0.750,0.750]  4d
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect in the "
            "conventional ('conv.') unit cell, which comprises 4 formula unit(s) of ZnS.\n"
        )

        self.prim_cu = Structure.from_file(f"{data_dir}/Cu_prim_POSCAR")
        self.cu_defect_gen_string = (
            "DefectsGenerator for input composition Cu, space group Fm-3m with 9 defect entries created."
        )
        self.cu_defect_gen_info = (
            """Vacancies    Guessed Charges    Conv. Cell Coords    Wyckoff
-----------  -----------------  -------------------  ---------
v_Cu         [+1,0,-1]          [0.000,0.000,0.000]  4a

Interstitials    Guessed Charges    Conv. Cell Coords    Wyckoff
---------------  -----------------  -------------------  ---------
Cu_i_Oh          [+2,+1,0]          [0.500,0.500,0.500]  4b
Cu_i_Td          [+2,+1,0]          [0.250,0.250,0.250]  8c
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect in the "
            "conventional ('conv.') unit cell, which comprises 4 formula unit(s) of Cu.\n"
        )

        # AgCu:
        atoms = bulk("Cu")
        atoms = make_supercell(atoms, [[2, 0, 0], [0, 2, 0], [0, 0, 2]])
        atoms.set_chemical_symbols(["Cu", "Ag"] * 4)
        self.agcu = Structure.from_ase_atoms(atoms)
        self.agcu_defect_gen_string = (
            "DefectsGenerator for input composition AgCu, space group R-3m with 28 defect entries created."
        )
        self.agcu_defect_gen_info = (
            """Vacancies    Guessed Charges    Conv. Cell Coords    Wyckoff
-----------  -----------------  -------------------  ---------
v_Cu         [+1,0,-1]          [0.000,0.000,0.000]  3a
v_Ag         [+1,0,-1]          [0.000,0.000,0.500]  3b

Substitutions    Guessed Charges    Conv. Cell Coords    Wyckoff
---------------  -----------------  -------------------  ---------
Cu_Ag            [+2,+1,0,-1]       [0.000,0.000,0.500]  3b
Ag_Cu            [+1,0,-1]          [0.000,0.000,0.000]  3a

Interstitials                 Guessed Charges    Conv. Cell Coords    Wyckoff
----------------------------  -----------------  -------------------  ---------
Cu_i_C3v_Cu1.56Ag1.56Cu2.99a  [+2,+1,0]          [0.000,0.000,0.125]  6c
Cu_i_C3v_Cu1.56Ag1.56Cu2.99b  [+2,+1,0]          [0.000,0.000,0.375]  6c
Cu_i_C3v_Cu1.80               [+2,+1,0]          [0.000,0.000,0.250]  6c
Ag_i_C3v_Cu1.56Ag1.56Cu2.99a  [+1,0]             [0.000,0.000,0.125]  6c
Ag_i_C3v_Cu1.56Ag1.56Cu2.99b  [+1,0]             [0.000,0.000,0.375]  6c
Ag_i_C3v_Cu1.80               [+1,0]             [0.000,0.000,0.250]  6c
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect in the "
            "conventional ('conv.') unit cell, which comprises 3 formula unit(s) of AgCu.\n"
        )

        self.cd_i_CdTe_supercell_defect_gen_info = (
            """Vacancies                     Guessed Charges    Conv. Cell Coords    Wyckoff
----------------------------  -----------------  -------------------  ---------
v_Cd_C1                       [+1,0,-1]          [0.333,0.333,0.333]  18c
v_Cd_C3v_Cd2.71               [+1,0,-1]          [0.000,0.000,0.458]  3a
v_Cd_C3v_Te2.83Cd4.25         [+1,0,-1]          [0.000,0.000,0.333]  3a
v_Cd_C3v_Te2.83Cd4.62Te5.42a  [+1,0,-1]          [0.000,0.000,0.000]  3a
v_Cd_C3v_Te2.83Cd4.62Te5.42b  [+1,0,-1]          [0.000,0.000,0.667]  3a
v_Cd_Cs_Cd2.71                [+1,0,-1]          [0.222,0.445,0.111]  9b
v_Cd_Cs_Te2.83Cd4.25          [+1,0,-1]          [0.111,0.555,0.222]  9b
v_Cd_Cs_Te2.83Cd4.62Cd5.36    [+1,0,-1]          [0.555,0.111,0.111]  9b
v_Cd_Cs_Te2.83Cd4.62Te5.42a   [+1,0,-1]          [0.222,0.111,0.111]  9b
v_Cd_Cs_Te2.83Cd4.62Te5.42b   [+1,0,-1]          [0.111,0.222,0.222]  9b
v_Cd_Cs_Te2.83Cd4.62Te5.42c   [+1,0,-1]          [0.444,0.222,0.222]  9b
v_Te_C1                       [+1,0,-1]          [0.333,0.333,0.250]  18c
v_Te_C3v_Cd2.83Cd4.25         [+1,0,-1]          [0.000,0.000,0.583]  3a
v_Te_C3v_Cd2.83Te4.62Cd5.42a  [+1,0,-1]          [0.000,0.000,0.250]  3a
v_Te_C3v_Cd2.83Te4.62Cd5.42b  [+1,0,-1]          [0.000,0.000,0.917]  3a
v_Te_Cs_Cd2.71                [+1,0,-1]          [0.111,0.222,0.472]  9b
v_Te_Cs_Cd2.83Cd4.25          [+1,0,-1]          [0.222,0.111,0.361]  9b
v_Te_Cs_Cd2.83Te4.62Cd5.36    [+1,0,-1]          [0.111,0.222,0.139]  9b
v_Te_Cs_Cd2.83Te4.62Cd5.42a   [+1,0,-1]          [0.222,0.111,0.028]  9b
v_Te_Cs_Cd2.83Te4.62Cd5.42b   [+1,0,-1]          [0.445,0.222,0.139]  9b
v_Te_Cs_Cd2.83Te4.62Cd5.42c   [+1,0,-1]          [0.555,0.111,0.028]  9b

Substitutions                  Guessed Charges        Conv. Cell Coords    Wyckoff
-----------------------------  ---------------------  -------------------  ---------
Cd_Te_C1                       [+2,+1,0,-1]           [0.333,0.333,0.250]  18c
Cd_Te_C3v_Cd2.83Cd4.25         [+2,+1,0,-1]           [0.000,0.000,0.583]  3a
Cd_Te_C3v_Cd2.83Te4.62Cd5.42a  [+2,+1,0,-1]           [0.000,0.000,0.250]  3a
Cd_Te_C3v_Cd2.83Te4.62Cd5.42b  [+2,+1,0,-1]           [0.000,0.000,0.917]  3a
Cd_Te_Cs_Cd2.71                [+2,+1,0,-1]           [0.111,0.222,0.472]  9b
Cd_Te_Cs_Cd2.83Cd4.25          [+2,+1,0,-1]           [0.222,0.111,0.361]  9b
Cd_Te_Cs_Cd2.83Te4.62Cd5.36    [+2,+1,0,-1]           [0.111,0.222,0.139]  9b
Cd_Te_Cs_Cd2.83Te4.62Cd5.42a   [+2,+1,0,-1]           [0.222,0.111,0.028]  9b
Cd_Te_Cs_Cd2.83Te4.62Cd5.42b   [+2,+1,0,-1]           [0.445,0.222,0.139]  9b
Cd_Te_Cs_Cd2.83Te4.62Cd5.42c   [+2,+1,0,-1]           [0.555,0.111,0.028]  9b
Te_Cd_C1                       [+4,+3,+2,+1,0,-1,-2]  [0.333,0.333,0.333]  18c
Te_Cd_C3v_Cd2.71               [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.458]  3a
Te_Cd_C3v_Te2.83Cd4.25         [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.333]  3a
Te_Cd_C3v_Te2.83Cd4.62Te5.42a  [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.000]  3a
Te_Cd_C3v_Te2.83Cd4.62Te5.42b  [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.667]  3a
Te_Cd_Cs_Cd2.71                [+4,+3,+2,+1,0,-1,-2]  [0.222,0.445,0.111]  9b
Te_Cd_Cs_Te2.83Cd4.25          [+4,+3,+2,+1,0,-1,-2]  [0.111,0.555,0.222]  9b
Te_Cd_Cs_Te2.83Cd4.62Cd5.36    [+4,+3,+2,+1,0,-1,-2]  [0.555,0.111,0.111]  9b
Te_Cd_Cs_Te2.83Cd4.62Te5.42a   [+4,+3,+2,+1,0,-1,-2]  [0.222,0.111,0.111]  9b
Te_Cd_Cs_Te2.83Cd4.62Te5.42b   [+4,+3,+2,+1,0,-1,-2]  [0.111,0.222,0.222]  9b
Te_Cd_Cs_Te2.83Cd4.62Te5.42c   [+4,+3,+2,+1,0,-1,-2]  [0.444,0.222,0.222]  9b

Interstitials                 Guessed Charges        Conv. Cell Coords    Wyckoff
----------------------------  ---------------------  -------------------  ---------
Cd_i_C1_Cd2.71Te2.71Cd4.01a   [+2,+1,0]              [0.111,0.389,0.181]  18c
Cd_i_C1_Cd2.71Te2.71Cd4.01b   [+2,+1,0]              [0.056,0.445,0.070]  18c
Cd_i_C1_Cd2.71Te2.71Cd4.25a   [+2,+1,0]              [0.167,0.167,0.292]  18c
Cd_i_C1_Cd2.71Te2.71Cd4.25b   [+2,+1,0]              [0.333,0.333,0.125]  18c
Cd_i_C1_Cd2.71Te2.71Cd4.25c   [+2,+1,0]              [0.167,0.167,0.625]  18c
Cd_i_C1_Cd2.71Te2.71Cd4.25d   [+2,+1,0]              [0.167,0.167,0.958]  18c
Cd_i_C1_Cd2.71Te2.71Cd4.25e   [+2,+1,0]              [0.056,0.278,0.070]  18c
Cd_i_C1_Cd2.71Te2.71Cd4.25f   [+2,+1,0]              [0.278,0.056,0.181]  18c
Cd_i_C1_Cd2.71Te2.71Cd4.25g   [+2,+1,0]              [0.389,0.111,0.069]  18c
Cd_i_C1_Cd2.71Te2.71Cd4.25h   [+2,+1,0]              [0.445,0.056,0.181]  18c
Cd_i_C1_Cd2.83                [+2,+1,0]              [0.333,0.333,0.083]  18c
Cd_i_C1_Te2.83                [+2,+1,0]              [0.333,0.333,0.167]  18c
Cd_i_C3v_Cd2.71Te2.71Cd4.25a  [+2,+1,0]              [0.000,0.000,0.125]  3a
Cd_i_C3v_Cd2.71Te2.71Cd4.25b  [+2,+1,0]              [0.000,0.000,0.792]  3a
Cd_i_C3v_Cd2.83Te3.27Cd5.42a  [+2,+1,0]              [0.000,0.000,0.083]  3a
Cd_i_C3v_Cd2.83Te3.27Cd5.42b  [+2,+1,0]              [0.000,0.000,0.750]  3a
Cd_i_C3v_Te2.83Cd3.27Te5.42a  [+2,+1,0]              [0.000,0.000,0.167]  3a
Cd_i_C3v_Te2.83Cd3.27Te5.42b  [+2,+1,0]              [0.000,0.000,0.833]  3a
Cd_i_Cs_Cd2.71Te2.71Cd4.25a   [+2,+1,0]              [0.500,0.500,0.292]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25b   [+2,+1,0]              [0.500,0.500,0.625]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25c   [+2,+1,0]              [0.500,0.500,0.958]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25d   [+2,+1,0]              [0.056,0.111,0.070]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25e   [+2,+1,0]              [0.111,0.055,0.181]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25f   [+2,+1,0]              [0.111,0.222,0.014]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25g   [+2,+1,0]              [0.222,0.111,0.236]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25h   [+2,+1,0]              [0.111,0.222,0.347]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25i   [+2,+1,0]              [0.445,0.222,0.014]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25j   [+2,+1,0]              [0.222,0.445,0.236]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25k   [+2,+1,0]              [0.555,0.111,0.236]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25l   [+2,+1,0]              [0.556,0.278,0.069]  9b
Cd_i_Cs_Cd2.71Te2.71Cd4.25m   [+2,+1,0]              [0.611,0.222,0.180]  9b
Cd_i_Cs_Cd2.83Te3.27Cd3.56    [+2,+1,0]              [0.222,0.445,0.195]  9b
Cd_i_Cs_Cd2.83Te3.27Cd5.42a   [+2,+1,0]              [0.222,0.111,0.194]  9b
Cd_i_Cs_Cd2.83Te3.27Cd5.42b   [+2,+1,0]              [0.111,0.222,0.306]  9b
Cd_i_Cs_Cd2.83Te3.27Cd5.42c   [+2,+1,0]              [0.444,0.222,0.306]  9b
Cd_i_Cs_Cd2.83Te3.27Cd5.42d   [+2,+1,0]              [0.555,0.111,0.195]  9b
Cd_i_Cs_Cd2.83Te3.27Cd5.42e   [+2,+1,0]              [0.111,0.555,0.306]  9b
Cd_i_Cs_Te2.83Cd3.27Cd3.56    [+2,+1,0]              [0.111,0.222,0.389]  9b
Cd_i_Cs_Te2.83Cd3.27Te5.42a   [+2,+1,0]              [0.111,0.222,0.056]  9b
Cd_i_Cs_Te2.83Cd3.27Te5.42b   [+2,+1,0]              [0.222,0.111,0.278]  9b
Cd_i_Cs_Te2.83Cd3.27Te5.42c   [+2,+1,0]              [0.445,0.222,0.056]  9b
Cd_i_Cs_Te2.83Cd3.27Te5.42d   [+2,+1,0]              [0.222,0.445,0.278]  9b
Cd_i_Cs_Te2.83Cd3.27Te5.42e   [+2,+1,0]              [0.555,0.111,0.278]  9b
Te_i_C1_Cd2.71Te2.71Cd4.01a   [+4,+3,+2,+1,0,-1,-2]  [0.111,0.389,0.181]  18c
Te_i_C1_Cd2.71Te2.71Cd4.01b   [+4,+3,+2,+1,0,-1,-2]  [0.056,0.445,0.070]  18c
Te_i_C1_Cd2.71Te2.71Cd4.25a   [+4,+3,+2,+1,0,-1,-2]  [0.167,0.167,0.292]  18c
Te_i_C1_Cd2.71Te2.71Cd4.25b   [+4,+3,+2,+1,0,-1,-2]  [0.333,0.333,0.125]  18c
Te_i_C1_Cd2.71Te2.71Cd4.25c   [+4,+3,+2,+1,0,-1,-2]  [0.167,0.167,0.625]  18c
Te_i_C1_Cd2.71Te2.71Cd4.25d   [+4,+3,+2,+1,0,-1,-2]  [0.167,0.167,0.958]  18c
Te_i_C1_Cd2.71Te2.71Cd4.25e   [+4,+3,+2,+1,0,-1,-2]  [0.056,0.278,0.070]  18c
Te_i_C1_Cd2.71Te2.71Cd4.25f   [+4,+3,+2,+1,0,-1,-2]  [0.278,0.056,0.181]  18c
Te_i_C1_Cd2.71Te2.71Cd4.25g   [+4,+3,+2,+1,0,-1,-2]  [0.389,0.111,0.069]  18c
Te_i_C1_Cd2.71Te2.71Cd4.25h   [+4,+3,+2,+1,0,-1,-2]  [0.445,0.056,0.181]  18c
Te_i_C1_Cd2.83                [+4,+3,+2,+1,0,-1,-2]  [0.333,0.333,0.083]  18c
Te_i_C1_Te2.83                [+4,+3,+2,+1,0,-1,-2]  [0.333,0.333,0.167]  18c
Te_i_C3v_Cd2.71Te2.71Cd4.25a  [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.125]  3a
Te_i_C3v_Cd2.71Te2.71Cd4.25b  [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.792]  3a
Te_i_C3v_Cd2.83Te3.27Cd5.42a  [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.083]  3a
Te_i_C3v_Cd2.83Te3.27Cd5.42b  [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.750]  3a
Te_i_C3v_Te2.83Cd3.27Te5.42a  [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.167]  3a
Te_i_C3v_Te2.83Cd3.27Te5.42b  [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.833]  3a
Te_i_Cs_Cd2.71Te2.71Cd4.25a   [+4,+3,+2,+1,0,-1,-2]  [0.500,0.500,0.292]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25b   [+4,+3,+2,+1,0,-1,-2]  [0.500,0.500,0.625]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25c   [+4,+3,+2,+1,0,-1,-2]  [0.500,0.500,0.958]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25d   [+4,+3,+2,+1,0,-1,-2]  [0.056,0.111,0.070]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25e   [+4,+3,+2,+1,0,-1,-2]  [0.111,0.055,0.181]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25f   [+4,+3,+2,+1,0,-1,-2]  [0.111,0.222,0.014]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25g   [+4,+3,+2,+1,0,-1,-2]  [0.222,0.111,0.236]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25h   [+4,+3,+2,+1,0,-1,-2]  [0.111,0.222,0.347]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25i   [+4,+3,+2,+1,0,-1,-2]  [0.445,0.222,0.014]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25j   [+4,+3,+2,+1,0,-1,-2]  [0.222,0.445,0.236]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25k   [+4,+3,+2,+1,0,-1,-2]  [0.555,0.111,0.236]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25l   [+4,+3,+2,+1,0,-1,-2]  [0.556,0.278,0.069]  9b
Te_i_Cs_Cd2.71Te2.71Cd4.25m   [+4,+3,+2,+1,0,-1,-2]  [0.611,0.222,0.180]  9b
Te_i_Cs_Cd2.83Te3.27Cd3.56    [+4,+3,+2,+1,0,-1,-2]  [0.222,0.445,0.195]  9b
Te_i_Cs_Cd2.83Te3.27Cd5.42a   [+4,+3,+2,+1,0,-1,-2]  [0.222,0.111,0.194]  9b
Te_i_Cs_Cd2.83Te3.27Cd5.42b   [+4,+3,+2,+1,0,-1,-2]  [0.111,0.222,0.306]  9b
Te_i_Cs_Cd2.83Te3.27Cd5.42c   [+4,+3,+2,+1,0,-1,-2]  [0.444,0.222,0.306]  9b
Te_i_Cs_Cd2.83Te3.27Cd5.42d   [+4,+3,+2,+1,0,-1,-2]  [0.555,0.111,0.195]  9b
Te_i_Cs_Cd2.83Te3.27Cd5.42e   [+4,+3,+2,+1,0,-1,-2]  [0.111,0.555,0.306]  9b
Te_i_Cs_Te2.83Cd3.27Cd3.56    [+4,+3,+2,+1,0,-1,-2]  [0.111,0.222,0.389]  9b
Te_i_Cs_Te2.83Cd3.27Te5.42a   [+4,+3,+2,+1,0,-1,-2]  [0.111,0.222,0.056]  9b
Te_i_Cs_Te2.83Cd3.27Te5.42b   [+4,+3,+2,+1,0,-1,-2]  [0.222,0.111,0.278]  9b
Te_i_Cs_Te2.83Cd3.27Te5.42c   [+4,+3,+2,+1,0,-1,-2]  [0.445,0.222,0.056]  9b
Te_i_Cs_Te2.83Cd3.27Te5.42d   [+4,+3,+2,+1,0,-1,-2]  [0.222,0.445,0.278]  9b
Te_i_Cs_Te2.83Cd3.27Te5.42e   [+4,+3,+2,+1,0,-1,-2]  [0.555,0.111,0.278]  9b
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect in the "
            "conventional ('conv.') unit cell, which comprises 3 formula unit(s) of Cd28Te27.\n"
        )

        self.N_doped_diamond_supercell = Structure.from_file(f"{data_dir}/N_C_diamond_POSCAR")

        self.N_diamond_defect_gen_info = (
            """Vacancies                 Guessed Charges     Conv. Cell Coords    Wyckoff
------------------------  ------------------  -------------------  ---------
v_C_C1_C1.54C2.52C2.95a   [+1,0,-1,-2,-3,-4]  [0.167,0.167,0.028]  18c
v_C_C1_C1.54C2.52C2.95b   [+1,0,-1,-2,-3,-4]  [0.167,0.167,0.111]  18c
v_C_C1_C1.54C2.52C2.95c   [+1,0,-1,-2,-3,-4]  [0.278,0.222,0.222]  18c
v_C_C1_C1.54C2.52C2.95d   [+1,0,-1,-2,-3,-4]  [0.333,0.333,0.028]  18c
v_C_C1_C1.54C2.52C2.95e   [+1,0,-1,-2,-3,-4]  [0.333,0.333,0.111]  18c
v_C_C1_C1.54C2.52C2.95f   [+1,0,-1,-2,-3,-4]  [0.167,0.167,0.444]  18c
v_C_C1_C1.54C2.52C2.95g   [+1,0,-1,-2,-3,-4]  [0.167,0.167,0.694]  18c
v_C_C1_C1.54C2.52C2.95h   [+1,0,-1,-2,-3,-4]  [0.167,0.167,0.778]  18c
v_C_C1_C1.54C2.52C2.95i   [+1,0,-1,-2,-3,-4]  [0.055,0.278,0.000]  18c
v_C_C1_C1.54C2.52C2.95j   [+1,0,-1,-2,-3,-4]  [0.278,0.056,0.139]  18c
v_C_C1_C1.54C2.52C2.95k   [+1,0,-1,-2,-3,-4]  [0.055,0.278,0.250]  18c
v_C_C1_C1.54C2.52C2.95l   [+1,0,-1,-2,-3,-4]  [0.389,0.111,0.000]  18c
v_C_C1_C1.54C2.52C2.95m   [+1,0,-1,-2,-3,-4]  [0.111,0.389,0.139]  18c
v_C_C1_C1.54C2.52C2.95n   [+1,0,-1,-2,-3,-4]  [0.056,0.278,0.333]  18c
v_C_C1_C1.54C2.52C2.95o   [+1,0,-1,-2,-3,-4]  [0.111,0.389,0.222]  18c
v_C_C1_C1.54C2.52C2.95p   [+1,0,-1,-2,-3,-4]  [0.444,0.056,0.139]  18c
v_C_C1_C1.54C2.52C2.95q   [+1,0,-1,-2,-3,-4]  [0.389,0.111,0.250]  18c
v_C_C1_C1.54C2.52C2.95r   [+1,0,-1,-2,-3,-4]  [0.444,0.056,0.222]  18c
v_C_C1_C1.54C2.52C2.95s   [+1,0,-1,-2,-3,-4]  [0.056,0.445,0.250]  18c
v_C_C1_C1.54C2.52N2.52    [+1,0,-1,-2,-3,-4]  [0.167,0.167,0.361]  18c
v_C_C3v_C1.54C2.52C2.95a  [+1,0,-1,-2,-3,-4]  [0.000,0.000,0.028]  3a
v_C_C3v_C1.54C2.52C2.95b  [+1,0,-1,-2,-3,-4]  [0.000,0.000,0.111]  3a
v_C_C3v_C1.54C2.52C2.95c  [+1,0,-1,-2,-3,-4]  [0.000,0.000,0.694]  3a
v_C_C3v_C1.54C2.52C2.95d  [+1,0,-1,-2,-3,-4]  [0.000,0.000,0.778]  3a
v_C_C3v_C1.54N1.54        [+1,0,-1,-2,-3,-4]  [0.000,0.000,0.444]  3a
v_C_Cs_C1.54C2.52C2.95a   [+1,0,-1,-2,-3,-4]  [0.111,0.222,0.222]  9b
v_C_Cs_C1.54C2.52C2.95aa  [+1,0,-1,-2,-3,-4]  [0.555,0.278,0.250]  9b
v_C_Cs_C1.54C2.52C2.95b   [+1,0,-1,-2,-3,-4]  [0.445,0.222,0.222]  9b
v_C_Cs_C1.54C2.52C2.95c   [+1,0,-1,-2,-3,-4]  [0.611,0.222,0.222]  9b
v_C_Cs_C1.54C2.52C2.95d   [+1,0,-1,-2,-3,-4]  [0.500,0.500,0.028]  9b
v_C_Cs_C1.54C2.52C2.95e   [+1,0,-1,-2,-3,-4]  [0.500,0.500,0.111]  9b
v_C_Cs_C1.54C2.52C2.95f   [+1,0,-1,-2,-3,-4]  [0.500,0.500,0.361]  9b
v_C_Cs_C1.54C2.52C2.95g   [+1,0,-1,-2,-3,-4]  [0.500,0.500,0.445]  9b
v_C_Cs_C1.54C2.52C2.95h   [+1,0,-1,-2,-3,-4]  [0.500,0.500,0.694]  9b
v_C_Cs_C1.54C2.52C2.95i   [+1,0,-1,-2,-3,-4]  [0.500,0.500,0.778]  9b
v_C_Cs_C1.54C2.52C2.95j   [+1,0,-1,-2,-3,-4]  [0.056,0.111,0.000]  9b
v_C_Cs_C1.54C2.52C2.95k   [+1,0,-1,-2,-3,-4]  [0.111,0.056,0.139]  9b
v_C_Cs_C1.54C2.52C2.95l   [+1,0,-1,-2,-3,-4]  [0.222,0.111,0.000]  9b
v_C_Cs_C1.54C2.52C2.95m   [+1,0,-1,-2,-3,-4]  [0.111,0.056,0.222]  9b
v_C_Cs_C1.54C2.52C2.95n   [+1,0,-1,-2,-3,-4]  [0.111,0.222,0.139]  9b
v_C_Cs_C1.54C2.52C2.95o   [+1,0,-1,-2,-3,-4]  [0.222,0.111,0.250]  9b
v_C_Cs_C1.54C2.52C2.95p   [+1,0,-1,-2,-3,-4]  [0.222,0.111,0.333]  9b
v_C_Cs_C1.54C2.52C2.95q   [+1,0,-1,-2,-3,-4]  [0.445,0.222,0.139]  9b
v_C_Cs_C1.54C2.52C2.95r   [+1,0,-1,-2,-3,-4]  [0.111,0.222,0.472]  9b
v_C_Cs_C1.54C2.52C2.95s   [+1,0,-1,-2,-3,-4]  [0.222,0.445,0.250]  9b
v_C_Cs_C1.54C2.52C2.95t   [+1,0,-1,-2,-3,-4]  [0.556,0.111,0.000]  9b
v_C_Cs_C1.54C2.52C2.95u   [+1,0,-1,-2,-3,-4]  [0.111,0.056,0.556]  9b
v_C_Cs_C1.54C2.52C2.95v   [+1,0,-1,-2,-3,-4]  [0.056,0.111,0.583]  9b
v_C_Cs_C1.54C2.52C2.95w   [+1,0,-1,-2,-3,-4]  [0.111,0.222,0.556]  9b
v_C_Cs_C1.54C2.52C2.95x   [+1,0,-1,-2,-3,-4]  [0.555,0.111,0.250]  9b
v_C_Cs_C1.54C2.52C2.95y   [+1,0,-1,-2,-3,-4]  [0.555,0.278,0.000]  9b
v_C_Cs_C1.54C2.52C2.95z   [+1,0,-1,-2,-3,-4]  [0.611,0.222,0.139]  9b
v_C_Cs_C1.54C2.52N2.52a   [+1,0,-1,-2,-3,-4]  [0.056,0.111,0.250]  9b
v_C_Cs_C1.54C2.52N2.52b   [+1,0,-1,-2,-3,-4]  [0.111,0.055,0.472]  9b
v_C_Cs_C1.54N1.54         [+1,0,-1,-2,-3,-4]  [0.056,0.111,0.333]  9b
v_N                       [+3,+2,+1,0,-1]     [0.000,0.000,0.361]  3a

Substitutions             Guessed Charges              Conv. Cell Coords    Wyckoff
------------------------  ---------------------------  -------------------  ---------
C_N                       [+7,+6,+5,+4,+3,+2,+1,0,-1]  [0.000,0.000,0.361]  3a
N_C_C1_C1.54C2.52C2.95a   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.167,0.167,0.028]  18c
N_C_C1_C1.54C2.52C2.95b   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.167,0.167,0.111]  18c
N_C_C1_C1.54C2.52C2.95c   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.278,0.222,0.222]  18c
N_C_C1_C1.54C2.52C2.95d   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.333,0.333,0.028]  18c
N_C_C1_C1.54C2.52C2.95e   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.333,0.333,0.111]  18c
N_C_C1_C1.54C2.52C2.95f   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.167,0.167,0.444]  18c
N_C_C1_C1.54C2.52C2.95g   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.167,0.167,0.694]  18c
N_C_C1_C1.54C2.52C2.95h   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.167,0.167,0.778]  18c
N_C_C1_C1.54C2.52C2.95i   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.055,0.278,0.000]  18c
N_C_C1_C1.54C2.52C2.95j   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.278,0.056,0.139]  18c
N_C_C1_C1.54C2.52C2.95k   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.055,0.278,0.250]  18c
N_C_C1_C1.54C2.52C2.95l   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.389,0.111,0.000]  18c
N_C_C1_C1.54C2.52C2.95m   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.111,0.389,0.139]  18c
N_C_C1_C1.54C2.52C2.95n   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.056,0.278,0.333]  18c
N_C_C1_C1.54C2.52C2.95o   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.111,0.389,0.222]  18c
N_C_C1_C1.54C2.52C2.95p   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.444,0.056,0.139]  18c
N_C_C1_C1.54C2.52C2.95q   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.389,0.111,0.250]  18c
N_C_C1_C1.54C2.52C2.95r   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.444,0.056,0.222]  18c
N_C_C1_C1.54C2.52C2.95s   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.056,0.445,0.250]  18c
N_C_C1_C1.54C2.52N2.52    [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.167,0.167,0.361]  18c
N_C_C3v_C1.54C2.52C2.95a  [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.000,0.000,0.028]  3a
N_C_C3v_C1.54C2.52C2.95b  [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.000,0.000,0.111]  3a
N_C_C3v_C1.54C2.52C2.95c  [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.000,0.000,0.694]  3a
N_C_C3v_C1.54C2.52C2.95d  [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.000,0.000,0.778]  3a
N_C_C3v_C1.54N1.54        [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.000,0.000,0.444]  3a
N_C_Cs_C1.54C2.52C2.95a   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.111,0.222,0.222]  9b
N_C_Cs_C1.54C2.52C2.95aa  [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.555,0.278,0.250]  9b
N_C_Cs_C1.54C2.52C2.95b   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.445,0.222,0.222]  9b
N_C_Cs_C1.54C2.52C2.95c   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.611,0.222,0.222]  9b
N_C_Cs_C1.54C2.52C2.95d   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.500,0.500,0.028]  9b
N_C_Cs_C1.54C2.52C2.95e   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.500,0.500,0.111]  9b
N_C_Cs_C1.54C2.52C2.95f   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.500,0.500,0.361]  9b
N_C_Cs_C1.54C2.52C2.95g   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.500,0.500,0.445]  9b
N_C_Cs_C1.54C2.52C2.95h   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.500,0.500,0.694]  9b
N_C_Cs_C1.54C2.52C2.95i   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.500,0.500,0.778]  9b
N_C_Cs_C1.54C2.52C2.95j   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.056,0.111,0.000]  9b
N_C_Cs_C1.54C2.52C2.95k   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.111,0.056,0.139]  9b
N_C_Cs_C1.54C2.52C2.95l   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.222,0.111,0.000]  9b
N_C_Cs_C1.54C2.52C2.95m   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.111,0.056,0.222]  9b
N_C_Cs_C1.54C2.52C2.95n   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.111,0.222,0.139]  9b
N_C_Cs_C1.54C2.52C2.95o   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.222,0.111,0.250]  9b
N_C_Cs_C1.54C2.52C2.95p   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.222,0.111,0.333]  9b
N_C_Cs_C1.54C2.52C2.95q   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.445,0.222,0.139]  9b
N_C_Cs_C1.54C2.52C2.95r   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.111,0.222,0.472]  9b
N_C_Cs_C1.54C2.52C2.95s   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.222,0.445,0.250]  9b
N_C_Cs_C1.54C2.52C2.95t   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.556,0.111,0.000]  9b
N_C_Cs_C1.54C2.52C2.95u   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.111,0.056,0.556]  9b
N_C_Cs_C1.54C2.52C2.95v   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.056,0.111,0.583]  9b
N_C_Cs_C1.54C2.52C2.95w   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.111,0.222,0.556]  9b
N_C_Cs_C1.54C2.52C2.95x   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.555,0.111,0.250]  9b
N_C_Cs_C1.54C2.52C2.95y   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.555,0.278,0.000]  9b
N_C_Cs_C1.54C2.52C2.95z   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.611,0.222,0.139]  9b
N_C_Cs_C1.54C2.52N2.52a   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.056,0.111,0.250]  9b
N_C_Cs_C1.54C2.52N2.52b   [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.111,0.055,0.472]  9b
N_C_Cs_C1.54N1.54         [+1,0,-1,-2,-3,-4,-5,-6,-7]  [0.056,0.111,0.333]  9b
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect in the "
            "conventional ('conv.') unit cell, which comprises 3 formula unit(s) of C215N.\n"
        )
        self.Ga2O3_R3c_v_Ga_defect_supercell = Structure.from_file(
            f"{data_dir}/Ga2O3_R3c_v_Ga_defect_supercell_POSCAR"
        )

        self.zn3p2 = Structure.from_file(f"{data_dir}/Zn3P2_POSCAR")
        self.sb2se3 = Structure.from_file(f"{data_dir}/Sb2Se3_bulk_supercell_POSCAR")
        self.sb2se3_defect_gen_info = (
            """Vacancies       Guessed Charges    Conv. Cell Coords    Wyckoff
--------------  -----------------  -------------------  ---------
v_Sb_Cs_Se2.57  [+1,0,-1,-2,-3]    [0.537,0.250,0.355]  4c
v_Sb_Cs_Se2.63  [+1,0,-1,-2,-3]    [0.328,0.250,0.032]  4c
v_Se_Cs_Sb2.57  [+2,+1,0,-1]       [0.628,0.250,0.553]  4c
v_Se_Cs_Sb2.63  [+2,+1,0,-1]       [0.192,0.250,0.210]  4c
v_Se_Cs_Sb2.65  [+2,+1,0,-1]       [0.445,0.750,0.128]  4c

Substitutions    Guessed Charges              Conv. Cell Coords    Wyckoff
---------------  ---------------------------  -------------------  ---------
Sb_Se_Cs_Sb2.57  [+7,+6,+5,+4,+3,+2,+1,0,-1]  [0.628,0.250,0.553]  4c
Sb_Se_Cs_Sb2.63  [+7,+6,+5,+4,+3,+2,+1,0,-1]  [0.192,0.250,0.210]  4c
Sb_Se_Cs_Sb2.65  [+7,+6,+5,+4,+3,+2,+1,0,-1]  [0.445,0.750,0.128]  4c
Se_Sb_Cs_Se2.57  [+1,0,-1,-2,-3,-4,-5]        [0.537,0.250,0.355]  4c
Se_Sb_Cs_Se2.63  [+1,0,-1,-2,-3,-4,-5]        [0.328,0.250,0.032]  4c

Interstitials    Guessed Charges              Conv. Cell Coords    Wyckoff
---------------  ---------------------------  -------------------  ---------
Sb_i_C1          [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.367,0.043,0.279]  8d
Sb_i_Cs_Sb2.15   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.514,0.250,0.696]  4c
Sb_i_Cs_Sb2.31   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.525,0.250,0.064]  4c
Sb_i_Cs_Sb2.33   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.394,0.250,0.218]  4c
Sb_i_Cs_Sb2.34   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.335,0.250,0.349]  4c
Sb_i_Cs_Sb2.36   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.076,0.250,0.043]  4c
Sb_i_Cs_Sb2.84   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.624,0.250,0.132]  4c
Sb_i_Cs_Se2.36   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.241,0.750,0.112]  4c
Sb_i_Cs_Se2.38   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.293,0.750,0.263]  4c
Se_i_C1          [+4,+3,+2,+1,0,-1,-2]        [0.367,0.043,0.279]  8d
Se_i_Cs_Sb2.15   [+4,+3,+2,+1,0,-1,-2]        [0.514,0.250,0.696]  4c
Se_i_Cs_Sb2.31   [+4,+3,+2,+1,0,-1,-2]        [0.525,0.250,0.064]  4c
Se_i_Cs_Sb2.33   [+4,+3,+2,+1,0,-1,-2]        [0.394,0.250,0.218]  4c
Se_i_Cs_Sb2.34   [+4,+3,+2,+1,0,-1,-2]        [0.335,0.250,0.349]  4c
Se_i_Cs_Sb2.36   [+4,+3,+2,+1,0,-1,-2]        [0.076,0.250,0.043]  4c
Se_i_Cs_Sb2.84   [+4,+3,+2,+1,0,-1,-2]        [0.624,0.250,0.132]  4c
Se_i_Cs_Se2.36   [+4,+3,+2,+1,0,-1,-2]        [0.241,0.750,0.112]  4c
Se_i_Cs_Se2.38   [+4,+3,+2,+1,0,-1,-2]        [0.293,0.750,0.263]  4c
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect in "
            "the conventional ('conv.') unit cell, which comprises 4 formula unit(s) of Sb2Se3.\n"
        )
        self.ag2se = Structure.from_file(f"{data_dir}/Ag2Se_POSCAR")
        self.ag2se_defect_gen_info = (
            """Vacancies       Guessed Charges    Conv. Cell Coords    Wyckoff
--------------  -----------------  -------------------  ---------
v_Ag_C1         [+1,0,-1]          [0.103,0.005,0.244]  4e
v_Ag_C2_Ag2.80  [+1,0,-1]          [0.391,0.000,0.000]  2a
v_Ag_C2_Ag2.85  [+1,0,-1]          [0.615,0.500,0.500]  2b
v_Se            [+2,+1,0,-1]       [0.294,0.520,0.251]  4e

Substitutions    Guessed Charges        Conv. Cell Coords    Wyckoff
---------------  ---------------------  -------------------  ---------
Ag_Se            [+3,+2,+1,0]           [0.294,0.520,0.251]  4e
Se_Ag_C1         [+3,+2,+1,0,-1,-2,-3]  [0.103,0.005,0.244]  4e
Se_Ag_C2_Ag2.80  [+3,+2,+1,0,-1,-2,-3]  [0.391,0.000,0.000]  2a
Se_Ag_C2_Ag2.85  [+3,+2,+1,0,-1,-2,-3]  [0.615,0.500,0.500]  2b

Interstitials                Guessed Charges    Conv. Cell Coords    Wyckoff
---------------------------  -----------------  -------------------  ---------
Ag_i_C1_Ag2.05               [+2,+1,0]          [0.570,0.589,0.250]  4e
Ag_i_C1_Ag2.09               [+2,+1,0]          [0.435,0.123,0.251]  4e
Ag_i_C2_Ag1.95Se1.95Ag2.98a  [+2,+1,0]          [0.500,0.250,0.668]  2d
Ag_i_C2_Ag1.95Se1.95Ag2.98b  [+2,+1,0]          [0.500,0.750,0.171]  2d
Ag_i_C2_Ag2.01Se2.01Ag2.31   [+2,+1,0]          [0.341,0.500,0.500]  2b
Ag_i_C2_Ag2.01Se2.01Ag2.33   [+2,+1,0]          [0.665,0.000,0.000]  2a
Ag_i_C2_Ag2.02               [+2,+1,0]          [0.500,0.250,0.184]  2d
Ag_i_C2_Ag2.03               [+2,+1,0]          [0.500,0.250,0.319]  2d
Ag_i_C2_Ag2.37               [+2,+1,0]          [0.000,0.750,0.002]  2c
Ag_i_C2_Ag2.45Ag3.05         [+2,+1,0]          [0.000,0.250,0.502]  2c
Ag_i_C2_Ag2.45Se2.45         [+2,+1,0]          [0.899,0.000,0.000]  2a
Ag_i_C2_Ag2.48               [+2,+1,0]          [0.091,0.500,0.500]  2b
Se_i_C1_Ag2.05               [0,-1,-2]          [0.570,0.589,0.250]  4e
Se_i_C1_Ag2.09               [0,-1,-2]          [0.435,0.123,0.251]  4e
Se_i_C2_Ag1.95Se1.95Ag2.98a  [0,-1,-2]          [0.500,0.250,0.668]  2d
Se_i_C2_Ag1.95Se1.95Ag2.98b  [0,-1,-2]          [0.500,0.750,0.171]  2d
Se_i_C2_Ag2.01Se2.01Ag2.31   [0,-1,-2]          [0.341,0.500,0.500]  2b
Se_i_C2_Ag2.01Se2.01Ag2.33   [0,-1,-2]          [0.665,0.000,0.000]  2a
Se_i_C2_Ag2.02               [0,-1,-2]          [0.500,0.250,0.184]  2d
Se_i_C2_Ag2.03               [0,-1,-2]          [0.500,0.250,0.319]  2d
Se_i_C2_Ag2.37               [0,-1,-2]          [0.000,0.750,0.002]  2c
Se_i_C2_Ag2.45Ag3.05         [0,-1,-2]          [0.000,0.250,0.502]  2c
Se_i_C2_Ag2.45Se2.45         [0,-1,-2]          [0.899,0.000,0.000]  2a
Se_i_C2_Ag2.48               [0,-1,-2]          [0.091,0.500,0.500]  2b
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect in "
            "the conventional ('conv.') unit cell, which comprises 4 formula unit(s) of Ag2Se.\n"
        )
        self.sb2si2te6 = Structure.from_file(f"{data_dir}/Sb2Si2Te6_POSCAR")

        self.sb2si2te6_defect_gen_info = (
            """Vacancies    Guessed Charges    Conv. Cell Coords    Wyckoff
-----------  -----------------  -------------------  ---------
v_Si         [+1,0,-1,-2,-3]    [0.000,0.000,0.445]  6c
v_Sb         [+1,0,-1,-2,-3]    [0.000,0.000,0.166]  6c
v_Te         [+2,+1,0,-1]       [0.335,0.003,0.073]  18f

Substitutions    Guessed Charges              Conv. Cell Coords    Wyckoff
---------------  ---------------------------  -------------------  ---------
Si_Sb            [+1,0,-1]                    [0.000,0.000,0.166]  6c
Si_Te            [+6,+5,+4,+3,+2,+1,0,-1,-2]  [0.335,0.003,0.073]  18f
Sb_Si            [+2,+1,0,-1,-2,-3,-4,-5,-6]  [0.000,0.000,0.445]  6c
Sb_Te            [+7,+6,+5,+4,+3,+2,+1,0,-1]  [0.335,0.003,0.073]  18f
Te_Si            [+3,+2,+1,0,-1,-2,-3,-4,-5]  [0.000,0.000,0.445]  6c
Te_Sb            [+3,+2,+1,0,-1,-2,-3,-4,-5]  [0.000,0.000,0.166]  6c

Interstitials    Guessed Charges              Conv. Cell Coords    Wyckoff
---------------  ---------------------------  -------------------  ---------
Si_i_C1_Si2.21   [+4,+3,+2,+1,0]              [0.158,0.359,0.167]  18f
Si_i_C1_Si2.48   [+4,+3,+2,+1,0]              [0.347,0.348,0.457]  18f
Si_i_C1_Te2.44   [+4,+3,+2,+1,0]              [0.001,0.336,0.289]  18f
Si_i_C3_Sb2.41   [+4,+3,+2,+1,0]              [0.000,0.000,0.050]  6c
Si_i_C3_Si2.64   [+4,+3,+2,+1,0]              [0.000,0.000,0.318]  6c
Si_i_C3i         [+4,+3,+2,+1,0]              [0.000,0.000,0.000]  3a
Sb_i_C1_Si2.21   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.158,0.359,0.167]  18f
Sb_i_C1_Si2.48   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.347,0.348,0.457]  18f
Sb_i_C1_Te2.44   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.001,0.336,0.289]  18f
Sb_i_C3_Sb2.41   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.000,0.000,0.050]  6c
Sb_i_C3_Si2.64   [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.000,0.000,0.318]  6c
Sb_i_C3i         [+5,+4,+3,+2,+1,0,-1,-2,-3]  [0.000,0.000,0.000]  3a
Te_i_C1_Si2.21   [+4,+3,+2,+1,0,-1,-2]        [0.158,0.359,0.167]  18f
Te_i_C1_Si2.48   [+4,+3,+2,+1,0,-1,-2]        [0.347,0.348,0.457]  18f
Te_i_C1_Te2.44   [+4,+3,+2,+1,0,-1,-2]        [0.001,0.336,0.289]  18f
Te_i_C3_Sb2.41   [+4,+3,+2,+1,0,-1,-2]        [0.000,0.000,0.050]  6c
Te_i_C3_Si2.64   [+4,+3,+2,+1,0,-1,-2]        [0.000,0.000,0.318]  6c
Te_i_C3i         [+4,+3,+2,+1,0,-1,-2]        [0.000,0.000,0.000]  3a
\n"""
            "The number in the Wyckoff label is the site multiplicity/degeneracy of that defect "
            "in the conventional ('conv.') unit cell, which comprises 6 formula unit(s) of "
            "SiSbTe3.\n"
        )

        self.sqs_agsbte2 = Structure.from_file(f"{data_dir}/AgSbTe2_SQS_POSCAR")
        self.liga5o8 = Structure.from_file(f"{data_dir}/LiGa5O8_CONTCAR")
        self.conv_si = Structure.from_file(f"{data_dir}/Si_MP_conv_POSCAR")
        self.cspbcl3_supercell = Structure.from_file(f"{data_dir}/CsPbCl3_supercell_POSCAR")
        self.se_supercell = Structure.from_file(f"{data_dir}/Se_supercell_POSCAR")
        self.sn5o6 = Structure.from_file(f"{data_dir}/Sn5O6_POSCAR")
        self.navcdo4_supercell = Structure.from_file(f"{data_dir}/NaVCdO4_supercell_POSCAR")
        # load CoH12(BrO3)2-mp-510271 from JSON to keep the MAGMOM info, which is what makes spglib
        # symmetry determination tricky:
        self.coh12_bro3_2 = loadfn(f"{data_dir}/CoH12(BrO3)2-mp-510271_Structure.json")

    def _save_defect_gen_jsons(self, defect_gen, heavy=False):
        defect_gen.to_json()  # test default
        formula, _fu = defect_gen.primitive_structure.composition.get_reduced_formula_and_factor(
            iupac_ordering=True
        )
        default_json_filename = f"{formula}_defects_generator.json.gz"
        assert os.path.exists(default_json_filename)

        if not heavy:
            defect_gen.to_json("test.json")
            dumpfn(defect_gen, "test_defect_gen.json")

            # assert these saved files are the exact same:
            assert filecmp.cmp("test.json", "test_defect_gen.json")
            with (
                gzip.open(default_json_filename, "rt") as f,
                open(default_json_filename.rstrip(".gz"), "w") as f_out,
            ):
                f_out.write(f.read())
            assert filecmp.cmp("test.json", default_json_filename.rstrip(".gz"))
            if_present_rm("test.json")
            if_present_rm(default_json_filename.rstrip(".gz"))
            if_present_rm("test_defect_gen.json")

    def _load_and_test_defect_gen_jsons(self, defect_gen, heavy=False):
        # test that the jsons are identical (except for ordering)
        formula, _fu = defect_gen.primitive_structure.composition.get_reduced_formula_and_factor(
            iupac_ordering=True
        )
        default_json_filename = f"{formula}_defects_generator.json.gz"
        defect_gen_from_json = DefectsGenerator.from_json(default_json_filename)
        # test it's the same as the original:
        _compare_attributes(defect_gen, defect_gen_from_json)

        if not heavy:
            defect_gen_from_json_loadfn = loadfn(default_json_filename)
            _compare_attributes(defect_gen_from_json, defect_gen_from_json_loadfn)

            # test saving to json again gives same object:
            defect_gen_from_json.to_json("test.json")
            defect_gen_from_json_loadfn.to_json("test_loadfn.json")
            assert filecmp.cmp("test.json", "test_loadfn.json")

            if_present_rm("test.json")
            if_present_rm("test_loadfn.json")

        if_present_rm(default_json_filename)

    def _general_defect_gen_check(self, defect_gen, charge_states_removed=False):
        print("Checking general DefectsGenerator attributes")
        assert StructureMatcher_scan_stol(
            defect_gen.primitive_structure * defect_gen.supercell_matrix,
            defect_gen.bulk_supercell,
            "fit",
        )
        # if generate_supercell is False, check input structure exactly matches generated bulk supercell:
        if not defect_gen.generate_supercell:  # summed RMS checks same atomic coordinate definitions too
            print("Checking input structure exactly matches generated bulk supercell")
            assert np.allclose(  # test that bulk supercell and input structure lattices match
                defect_gen.structure.lattice.matrix,
                defect_gen.bulk_supercell.lattice.matrix,  # better than Struct == Struct as allows
                atol=1e-3,  # noise in input structure
            )  # Defect supercell also tested later with random_defect_entry
            assert summed_dist(defect_gen.structure, defect_gen.bulk_supercell) < 0.15

        assert len(defect_gen) == len(defect_gen.defect_entries)  # __len__()
        assert dict(defect_gen.items()) == defect_gen.defect_entries  # __iter__()
        assert all(
            defect_entry_name in defect_gen
            for defect_entry_name in defect_gen.defect_entries  # __contains__()
        )

        print("Checking structure (re)ordering")  # test no unwanted structure reordering
        if defect_gen.generate_supercell and not np.isclose(
            abs(np.linalg.det(defect_gen.supercell_matrix)), 1
        ):  # if the input structure is unordered/defective and used directly as the supercell (i.e.
            # ``generate_supercell=False``, or a unity supercell matrix), then primitive_structure and
            # bulk_supercell attributes can be unordered, fine as not directly used for POSCAR generation
            for structure in [
                # defect_gen.structure,  # input structure can be unordered, fine as not directly used for
                # POSCAR file generation
                defect_gen.primitive_structure,
                defect_gen.conventional_structure,
                defect_gen.bulk_supercell,
            ]:
                assert len(Poscar(structure).site_symbols) == len(
                    set(Poscar(structure).site_symbols)
                )  # no duplicates

        assert np.isclose(
            defect_gen.min_image_distance, get_min_image_distance(defect_gen.bulk_supercell), atol=1e-2
        )

        print("Checking Defect/DefectEntry types")
        assert all(defect.defect_type == DefectType.Vacancy for defect in defect_gen.defects["vacancies"])
        if "substitutions" in defect_gen.defects:
            assert all(
                defect.defect_type == DefectType.Substitution
                for defect in defect_gen.defects["substitutions"]
            )
        assert all(
            defect.defect_type == DefectType.Interstitial
            for defect in defect_gen.defects.get("interstitials", [])
        )
        assert all(
            isinstance(defect_entry, DefectEntry) for defect_entry in defect_gen.defect_entries.values()
        )
        print("Checking vacancy multiplicity")
        assert sum(vacancy.multiplicity for vacancy in defect_gen.defects["vacancies"]) == len(
            defect_gen.primitive_structure
        )

        for defect_list in defect_gen.defects.values():
            for defect in defect_list:
                print(f"Checking {defect.defect_type} {defect.name} attributes")
                assert isinstance(defect, Defect)
                assert defect.conv_cell_frac_coords in defect.equiv_conv_cell_frac_coords
                assert defect.structure == defect_gen.primitive_structure
                assert np.allclose(  # test that defect structure uses primitive structure
                    defect.defect_structure.lattice.matrix,
                    defect_gen.primitive_structure.lattice.matrix,
                )
                # test no unwanted structure reordering
                if not np.isclose(abs(np.linalg.det(defect_gen.supercell_matrix)), 1):
                    for structure in [
                        defect.structure,
                        # defect.defect_structure,  # defect structure can have reordered structure,
                        # fine as not used for POSCAR file generation
                        defect.conventional_structure,
                    ]:
                        assert len(Poscar(structure).site_symbols) == len(
                            set(Poscar(structure).site_symbols)
                        )  # no duplicates

        prim_struct = defect_gen.primitive_structure.copy().remove_oxidation_states()
        sga = SpacegroupAnalyzer(prim_struct)
        conventional_structure, _conv_sga = get_spglib_conv_structure(sga)
        reoriented_conv_structure = swap_axes(
            conventional_structure, defect_gen._BilbaoCS_conv_cell_vector_mapping
        )

        for defect_name, defect_entry in defect_gen.defect_entries.items():
            _check_defect_entry(
                defect_entry,
                defect_name,
                defect_gen,
                reoriented_conv_structure,
                charge_states_removed,
            )

        random_name, random_defect_entry = random.choice(list(defect_gen.defect_entries.items()))
        self._random_equiv_supercell_sites_check(random_defect_entry)
        self._check_editing_defect_gen(random_name, defect_gen)
        if not defect_gen.generate_supercell:
            assert np.allclose(  # test that defect supercell and input structure lattices match
                random_defect_entry.defect_supercell.lattice.matrix,
                defect_gen.structure.lattice.matrix,
                atol=1e-3,
            )

        self._check_interstitial_equiv_site_distances(defect_gen)
        print("Finished general DefectsGenerator check")

    def _check_interstitial_equiv_site_distances(self, defect_gen, tol=0.55, max_other_entries=15):
        """
        Check that minimum distances between equivalent sites of all generated
        (neutral -- to avoid redundant computation) interstitial entries of the
        same species are above ``tol`` (0.55 Å by default, matching the default
        ``tol`` used in ``doped_cluster_frac_coords``).

        Different interstitial species share the same candidate sites (by
        default), so the check is performed once for a given species (the first
        appearing in the primitive structure composition).

        For large, low-symmetry defect supercells (used as the ``primitive``
        structure for symmetry analysis), each
        ``get_min_dist_between_equiv_sites`` call is expensive, so at most
        ``max_other_entries`` entries are randomly sub-sampled (giving at most
        ``max_other_entries * (max_other_entries - 1) / 2`` pair equivalent
        distance calculations).
        """
        neutral_interstitial_entries = []
        species_to_test = next(iter(defect_gen.primitive_structure.composition.elements)).symbol
        for entry in defect_gen.defect_entries.values():
            if (
                isinstance(entry.defect, Interstitial)
                and entry.charge_state == 0
                and entry.defect.site.specie.symbol
            ) == species_to_test:
                neutral_interstitial_entries.append(entry)

        if len(neutral_interstitial_entries) > 1:
            if len(neutral_interstitial_entries) > max_other_entries:
                print(
                    f"Sub-sampling {max_other_entries} of {len(neutral_interstitial_entries)} neutral "
                    f"{species_to_test} interstitial entries for min equiv distance check (for efficiency)"
                )
                neutral_interstitial_entries = random.sample(
                    neutral_interstitial_entries, max_other_entries
                )
            print(
                f"Checking min equiv distances between {len(neutral_interstitial_entries)} generated "
                f"neutral {species_to_test} interstitial sites (should all be > {tol} Å)"
            )
            for i, entry in enumerate(neutral_interstitial_entries):
                for other_entry in neutral_interstitial_entries[i + 1 :]:
                    min_dist = get_min_dist_between_equiv_sites(entry, other_entry)
                    print(
                        f"Min equiv distance between {entry.name} and {other_entry.name}: {min_dist:.3f} Å"
                    )
                    assert min_dist > tol, (
                        f"Min equiv distance between {entry.name} and {other_entry.name} is "
                        f"{min_dist:.3f} Å, which is not above tol ({tol} Å)."
                    )

    def _random_equiv_supercell_sites_check(self, defect_entry):
        print(f"Randomly testing the equivalent supercell sites for {defect_entry.name}...")
        # get minimum distance of defect_entry.defect_supercell_site to any site in
        # defect_entry.bulk_supercell:
        distance_matrix = defect_entry.defect_supercell.distance_matrix
        min_dist = min(distance_matrix[distance_matrix > 0.01])
        print(min_dist)

        min_dist_in_bulk = min(  # account for rare case where defect introduction _increases_ the
            # minimum atomic distance (e.g. vacancy in defect supercell that had an interstitial)
            defect_entry.bulk_supercell.distance_matrix[defect_entry.bulk_supercell.distance_matrix > 0.01]
        )

        for equiv_defect_supercell_site in defect_entry.equivalent_supercell_sites:
            new_defect_structure = defect_entry.bulk_supercell.copy()
            new_defect_structure.append(
                equiv_defect_supercell_site.specie, equiv_defect_supercell_site.frac_coords
            )
            distance_matrix = new_defect_structure.distance_matrix
            equiv_min_dist = min(distance_matrix[distance_matrix > 0.01])
            print(equiv_min_dist)
            assert np.isclose(min_dist, equiv_min_dist, atol=0.01) or np.isclose(
                min_dist_in_bulk, equiv_min_dist, atol=0.01
            )

    def _check_editing_defect_gen(self, random_defect_entry_name, defect_gen):
        print(f"Checking editing DefectsGenerator, using {random_defect_entry_name}")
        assert (
            defect_gen[random_defect_entry_name] == defect_gen.defect_entries[random_defect_entry_name]
        )  # __getitem__()
        assert (
            defect_gen.get(random_defect_entry_name) == defect_gen.defect_entries[random_defect_entry_name]
        )  # get()
        random_defect_entry = defect_gen.defect_entries[random_defect_entry_name]
        del defect_gen[random_defect_entry_name]  # __delitem__()
        assert random_defect_entry_name not in defect_gen
        defect_gen[random_defect_entry_name] = random_defect_entry  # __setitem__()
        # assert setting something else throws an error
        with pytest.raises(TypeError) as e:
            defect_gen[random_defect_entry_name] = random_defect_entry.defect
        assert "Value must be a DefectEntry object, not" in str(e.value)

        fd_up_random_defect_entry = copy.deepcopy(defect_gen.defect_entries[random_defect_entry_name])
        fd_up_random_defect_entry.defect.structure = self.CdTe_bulk_supercell  # any structure that
        # isn't used as a primitive structure for any defect gen will do here
        with pytest.raises(ValueError) as e:
            defect_gen[random_defect_entry_name] = fd_up_random_defect_entry
        assert "Value must have the same primitive structure as the DefectsGenerator object, " in str(
            e.value
        )

        fd_up_random_defect_entry = copy.deepcopy(defect_gen.defect_entries[random_defect_entry_name])
        fd_up_random_defect_entry.sc_entry = copy.deepcopy(self.fd_up_sc_entry)
        with pytest.raises(ValueError) as e:
            defect_gen[random_defect_entry_name] = fd_up_random_defect_entry
        assert "Value must have the same supercell as the DefectsGenerator object," in str(e.value)

    def _generate_and_test_no_warnings(
        self, structure, min_image_distance=None, return_warnings=False, **kwargs
    ):
        original_stdout = sys.stdout  # Save a reference to the original standard output
        sys.stdout = StringIO()  # Redirect standard output to a stringIO object.
        w = None
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.resetwarnings()
                defect_gen = DefectsGenerator(structure, **kwargs)
            output = sys.stdout.getvalue()  # Return a str containing the printed output
        finally:
            sys.stdout = original_stdout  # Reset standard output to its original value.

        if w:
            _print_warning_info(w)
        print(output)  # for debugging

        if return_warnings:
            return defect_gen, output, w

        if min_image_distance is None:
            assert not w
        else:
            assert len(w) == 1
            assert issubclass(w[-1].category, UserWarning)
            assert (
                f"Input structure is <10 Å in at least one direction (minimum image distance ="
                f" {min_image_distance:.2f} Å, which is usually too small for accurate defect "
                f"calculations, but generate_supercell = False, so using input structure as "
                f"defect & bulk supercells. Caution advised!" in str(w[-1].message)
            )

        return defect_gen, output

    def test_extrinsic(self):
        def _split_and_check_orig_CdTe_output(output):
            # split self.CdTe_defect_gen_info into lines and check each line is in the output:
            for line in self.CdTe_defect_gen_info.splitlines():
                if "Cd" in line or "Te" in line:
                    assert line in output

        def _test_CdTe_interstitials_and_Te_sub(output, extrinsic_CdTe_defect_gen, element="Se"):
            spacing = " " * (2 - len(element))
            charges = "[+2,+1,0,-1,-2]" if element == "S" else "[0,-1,-2]      "
            for info in [
                output,
                extrinsic_CdTe_defect_gen._defect_generator_info(),
                repr(extrinsic_CdTe_defect_gen),
            ]:
                assert (
                    f"{element}_i_C3v         {spacing}{charges}        [0.625,0.625,0.625]  16e" in info
                )
                assert f"{element}_i_Td_Cd2.83   {spacing}{charges}        [0.750,0.750,0.750]  4d" in info
                assert f"{element}_i_Td_Te2.83   {spacing}{charges}        [0.500,0.500,0.500]  4b" in info

                assert (
                    f"{element}_Te            {spacing}[+1,0]                 [0.250,0.250,0.250]  4c"
                    in info
                )

        def _check_Se_Te(extrinsic_CdTe_defect_gen, element="Se", idx=-1):
            assert extrinsic_CdTe_defect_gen.defects["substitutions"][idx].name == f"{element}_Te"
            assert extrinsic_CdTe_defect_gen.defects["substitutions"][idx].oxi_state == 0
            assert extrinsic_CdTe_defect_gen.defects["substitutions"][idx].multiplicity == 1
            assert extrinsic_CdTe_defect_gen.defects["substitutions"][idx].defect_site == PeriodicSite(
                "Te2-", [0.25, 0.25, 0.25], extrinsic_CdTe_defect_gen.primitive_structure.lattice
            )
            assert str(extrinsic_CdTe_defect_gen.defects["substitutions"][idx].site.specie) == f"{element}"
            assert np.isclose(
                extrinsic_CdTe_defect_gen.defects["substitutions"][idx].site.frac_coords,
                np.array([0.25, 0.25, 0.25]),
            ).all()
            assert (
                len(extrinsic_CdTe_defect_gen.defects["substitutions"][idx].equiv_conv_cell_frac_coords)
                == 4
            )  # 4x conv cell

        extrinsic_input = "Se"
        CdTe_se_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, extrinsic=extrinsic_input
        )
        _split_and_check_orig_CdTe_output(output)
        _test_CdTe_interstitials_and_Te_sub(output, CdTe_se_defect_gen)
        assert "Se_Cd            [+2,+1,0,-1,-2,-3,-4]  [0.000,0.000,0.000]  4a" in output

        self._general_defect_gen_check(CdTe_se_defect_gen)
        assert CdTe_se_defect_gen.extrinsic == extrinsic_input  # explicitly test extrinsic attribute set

        # explicitly test defects
        assert len(CdTe_se_defect_gen.defects) == 3  # vacancies, substitutions, interstitials
        assert len(CdTe_se_defect_gen.defects["vacancies"]) == 2
        assert len(CdTe_se_defect_gen.defects["substitutions"]) == 4  # 2 extra
        assert len(CdTe_se_defect_gen.defects["interstitials"]) == 9  # 3 extra

        # explicitly test some relevant defect attributes
        _check_Se_Te(CdTe_se_defect_gen)
        # test defect entries
        assert len(CdTe_se_defect_gen.defect_entries) == 68  # 18 more

        # explicitly test defect entry charge state log:
        assert CdTe_se_defect_gen.defect_entries["Se_Cd_-1"].charge_state_guessing_log == [
            {
                "input_parameters": {
                    "charge_state": 0,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.009,
                    "oxi_state": 2,
                },
                "probability": 1,
                "probability_factors": {
                    "charge_state_magnitude": 1,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 0.009,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": -4,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.767,
                    "oxi_state": -2,
                },
                "probability": 0.12079493065867099,
                "probability_factors": {
                    "charge_state_magnitude": 0.3968502629920499,
                    "charge_state_vs_max_host_charge": 0.3968502629920499,
                    "oxi_probability": 0.767,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 2,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.111,
                    "oxi_state": 4,
                },
                "probability": 0.027750000000000004,
                "probability_factors": {
                    "charge_state_magnitude": 0.6299605249474366,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 0.111,
                    "oxi_state_vs_max_host_charge": 0.3968502629920499,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": -3,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.079,
                    "oxi_state": -1,
                },
                "probability": 0.023925421138956505,
                "probability_factors": {
                    "charge_state_magnitude": 0.4807498567691361,
                    "charge_state_vs_max_host_charge": 0.6299605249474366,
                    "oxi_probability": 0.079,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": -1,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.007,
                    "oxi_state": 1,
                },
                "probability": 0.007,
                "probability_factors": {
                    "charge_state_magnitude": 1.0,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 0.007,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 1,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.003,
                    "oxi_state": 3,
                },
                "probability": 0.0018898815748423098,
                "probability_factors": {
                    "charge_state_magnitude": 1.0,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 0.003,
                    "oxi_state_vs_max_host_charge": 0.6299605249474366,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 4,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.024,
                    "oxi_state": 6,
                },
                "probability": 0.000944940787421155,
                "probability_factors": {
                    "charge_state_magnitude": 0.3968502629920499,
                    "charge_state_vs_max_host_charge": 0.3968502629920499,
                    "oxi_probability": 0.024,
                    "oxi_state_vs_max_host_charge": 0.25,
                },
                "probability_threshold": 0.0075,
            },
        ]

        # test extrinsic with a dict:
        extrinsic_input = {"Te": "Se"}
        CdTe_se_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, extrinsic=extrinsic_input
        )
        _split_and_check_orig_CdTe_output(output)
        _test_CdTe_interstitials_and_Te_sub(output, CdTe_se_defect_gen)
        assert "Se_Cd" not in output  # no Se_Cd substitution now

        self._general_defect_gen_check(CdTe_se_defect_gen)
        assert CdTe_se_defect_gen.extrinsic == extrinsic_input  # explicitly test extrinsic attribute set

        # explicitly test defects
        assert len(CdTe_se_defect_gen.defects) == 3  # vacancies, substitutions, interstitials
        assert len(CdTe_se_defect_gen.defects["vacancies"]) == 2
        assert len(CdTe_se_defect_gen.defects["substitutions"]) == 3  # only 1 extra
        assert len(CdTe_se_defect_gen.defects["interstitials"]) == 9  # 3 extra

        # explicitly test some relevant defect attributes
        _check_Se_Te(CdTe_se_defect_gen)
        # test defect entries
        assert len(CdTe_se_defect_gen.defect_entries) == 61  # 11 more

        # explicitly test defect entry charge state log:
        assert CdTe_se_defect_gen.defect_entries["Se_Te_0"].charge_state_guessing_log == [
            {
                "input_parameters": {
                    "charge_state": 0,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.767,
                    "oxi_state": -2,
                },
                "probability": 1,
                "probability_factors": {
                    "charge_state_magnitude": 1,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 0.767,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 1,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.079,
                    "oxi_state": -1,
                },
                "probability": 0.079,
                "probability_factors": {
                    "charge_state_magnitude": 1.0,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 0.079,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 6,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.111,
                    "oxi_state": 4,
                },
                "probability": 0.0033352021313358825,
                "probability_factors": {
                    "charge_state_magnitude": 0.3028534321386899,
                    "charge_state_vs_max_host_charge": 0.25,
                    "oxi_probability": 0.111,
                    "oxi_state_vs_max_host_charge": 0.3968502629920499,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 3,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.007,
                    "oxi_state": 1,
                },
                "probability": 0.0021199740249708294,
                "probability_factors": {
                    "charge_state_magnitude": 0.4807498567691361,
                    "charge_state_vs_max_host_charge": 0.6299605249474366,
                    "oxi_probability": 0.007,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 4,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.009,
                    "oxi_state": 2,
                },
                "probability": 0.0014174111811317324,
                "probability_factors": {
                    "charge_state_magnitude": 0.3968502629920499,
                    "charge_state_vs_max_host_charge": 0.3968502629920499,
                    "oxi_probability": 0.009,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
        ]  # entries with probability ≤ 10% of threshold (charges +8, +5 here) are pruned from the log

        # test extrinsic with a dict, with a list as value:
        extrinsic_input = {"Te": ["Se", "S"]}
        CdTe_se_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, extrinsic=extrinsic_input
        )
        _split_and_check_orig_CdTe_output(output)
        _test_CdTe_interstitials_and_Te_sub(output, CdTe_se_defect_gen)
        _test_CdTe_interstitials_and_Te_sub(output, CdTe_se_defect_gen, element="S")
        assert "Se_Cd" not in output  # no Se_Cd substitution now
        assert "S_Cd" not in output  # no S_Cd substitution

        self._general_defect_gen_check(CdTe_se_defect_gen)
        assert CdTe_se_defect_gen.extrinsic == extrinsic_input  # explicitly test extrinsic attribute set

        # explicitly test defects
        assert len(CdTe_se_defect_gen.defects) == 3  # vacancies, substitutions, interstitials
        assert len(CdTe_se_defect_gen.defects["vacancies"]) == 2
        assert len(CdTe_se_defect_gen.defects["substitutions"]) == 4  # now 2 extra
        assert len(CdTe_se_defect_gen.defects["interstitials"]) == 12  # 3 extra

        # explicitly test some relevant defect attributes
        _check_Se_Te(CdTe_se_defect_gen, element="S", idx=-2)
        _check_Se_Te(CdTe_se_defect_gen, element="Se")
        # test defect entries
        assert len(CdTe_se_defect_gen.defect_entries) == 78  # 28 more

        # test warning when specifying an intrinsic element as extrinsic:
        for extrinsic_arg in [
            "Cd",
            {"Te": "Cd"},
            {
                "Te": [
                    "Cd",
                ]
            },
            ["Cd"],
        ]:
            with warnings.catch_warnings(record=True) as w:
                warnings.resetwarnings()
                CdTe_defect_gen = DefectsGenerator(self.prim_cdte, extrinsic=extrinsic_arg)
                if not isinstance(extrinsic_arg, dict):
                    assert len(w) == 1
                    assert (
                        "Specified 'extrinsic' elements ['Cd'] are present in the host structure, "
                        "so should not need to be specified as 'extrinsic' in DefectsGenerator(). These "
                        "will be ignored. You can input `extrinsic` as a dictionary" in str(w[-1].message)
                    )
                else:
                    assert not w  # no warning if dict input
                assert CdTe_defect_gen.extrinsic == extrinsic_arg  # explicitly test extrinsic attribute

        self.CdTe_defect_gen_check(CdTe_defect_gen)

    def test_processes(self):
        # first test setting processes with a small primitive cell (so it makes no difference):
        CdTe_defect_gen, output = self._generate_and_test_no_warnings(self.prim_cdte, processes=4)
        assert self.CdTe_defect_gen_info in output
        self.CdTe_defect_gen_check(CdTe_defect_gen)

        # check with larger unit cell, where processes makes a difference:
        ytos_defect_gen, output = self._generate_and_test_no_warnings(
            self.ytos_bulk_supercell, processes=4
        )
        assert self.ytos_defect_gen_info in output
        self.ytos_defect_gen_check(ytos_defect_gen)

    def test_interstitial_coords(self):
        # first test that specifying the default interstitial coords for CdTe gives the same result as
        # default:
        CdTe_interstitial_coords = [
            [0.625, 0.625, 0.625],  # C3v
            [0.750, 0.750, 0.750],  # Cd2.83
            [0.500, 0.500, 0.500],  # Te2.83
        ]
        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, interstitial_coords=CdTe_interstitial_coords
        )

        assert self.CdTe_defect_gen_info in output
        assert CdTe_defect_gen.interstitial_coords == CdTe_interstitial_coords  # check attribute set

        expected = [
            (
                np.array([0.625, 0.625, 0.625]),
                4,
                [
                    np.array([0.625, 0.625, 0.625]),
                    np.array([0.125, 0.625, 0.625]),
                    np.array([0.625, 0.125, 0.625]),
                    np.array([0.625, 0.625, 0.125]),
                ],
            ),
            (np.array([0.75, 0.75, 0.75]), 1, [np.array([0.75, 0.75, 0.75])]),
            (np.array([0.5, 0.5, 0.5]), 1, [np.array([0.5, 0.5, 0.5])]),
        ]
        print(CdTe_defect_gen.prim_interstitial_coords_mult_and_equiv_coords)  # for debugging
        _compare_prim_interstitial_coords(
            CdTe_defect_gen.prim_interstitial_coords_mult_and_equiv_coords, expected
        )

        # defect_gen_check changes defect_entries ordering, so save to json first:
        self._save_defect_gen_jsons(CdTe_defect_gen)
        self.CdTe_defect_gen_check(CdTe_defect_gen)
        self._load_and_test_defect_gen_jsons(CdTe_defect_gen)

        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, interstitial_coords=[[0.5, 0.5, 0.5]], extrinsic={"Te": ["Se", "S"]}
        )
        assert CdTe_defect_gen.interstitial_coords == [[0.5, 0.5, 0.5]]  # check attribute set
        _compare_prim_interstitial_coords(
            CdTe_defect_gen.prim_interstitial_coords_mult_and_equiv_coords,
            [(np.array([0.5, 0.5, 0.5]), 1, [np.array([0.5, 0.5, 0.5])])],  # check attribute set
        )

        assert self.CdTe_defect_gen_info not in output

        assert (
            """Interstitials    Guessed Charges        Conv. Cell Coords    Wyckoff
---------------  ---------------------  -------------------  ---------
Cd_i_Td          [+2,+1,0]              [0.500,0.500,0.500]  4b
Te_i_Td          [+4,+3,+2,+1,0,-1,-2]  [0.500,0.500,0.500]  4b
S_i_Td           [+2,+1,0,-1,-2]        [0.500,0.500,0.500]  4b
Se_i_Td          [0,-1,-2]              [0.500,0.500,0.500]  4b"""
            in output
        )  # now only Td
        self._general_defect_gen_check(CdTe_defect_gen)

        # test with YTOS conventional cell input
        ytos_interstitial_coords = [  # in conventional structure! subset of Voronoi vertices
            [0, 0.5, 0.18377232],  # C2v
            # [0, 0, 0.48467759],  # C4v (O2.68) -- no longer generated by default (replaced by D4h)
            [0, 0, 0.41783323],  # C4v_Y1.92
            [0, 0.5, 0.25],  # D2d
            [0, 0, 0.5],  # D4h
        ]
        ytos_conv_struc, _swap_array = get_BCS_conventional_structure(self.ytos_bulk_supercell)
        ytos_defect_gen, output = self._generate_and_test_no_warnings(
            ytos_conv_struc, interstitial_coords=ytos_interstitial_coords
        )
        assert ytos_conv_struc == ytos_defect_gen.conventional_structure

        for line in output.splitlines():
            assert (
                line in self.ytos_defect_gen_info.splitlines()
                or line.replace("0.184", "0.185") in self.ytos_defect_gen_info.splitlines()
            )

        self._general_defect_gen_check(ytos_defect_gen)

        assert ytos_defect_gen.interstitial_coords == ytos_interstitial_coords  # check attribute set
        print(ytos_defect_gen.prim_interstitial_coords_mult_and_equiv_coords)  # for debugging
        _compare_prim_interstitial_coords(
            ytos_defect_gen.prim_interstitial_coords_mult_and_equiv_coords,
            [
                (
                    np.array([0.3162, 0.8162, 0.3675]),
                    4,
                    [
                        np.array([0.3162, 0.8162, 0.3675]),
                        np.array([0.8162, 0.3162, 0.3675]),
                        np.array([0.1838, 0.6838, 0.6325]),
                        np.array([0.6838, 0.1838, 0.6325]),
                    ],
                ),
                (
                    np.array([0.4178, 0.4178, 0.1643]),
                    2,
                    [np.array([0.4178, 0.4178, 0.1643]), np.array([0.5822, 0.5822, 0.8357])],
                ),
                (
                    np.array([0.25, 0.75, 0.5]),
                    2,
                    [np.array([0.25, 0.75, 0.5]), np.array([0.75, 0.25, 0.5])],
                ),
                (
                    np.array([0.5, 0.5, 0.0]),
                    1,
                    [np.array([0.5, 0.5, 0.0])],
                ),
            ],
        )

        # test with CdTe supercell input:
        CdTe_supercell_interstitial_coords = [
            [0.6875, 0.4375, 0.4375],  # C3v
            [0.625, 0.375, 0.375],  # Cd2.83
            [0.75, 0.5, 0.5],  # Te2.83
        ]  # note that CdTe_bulk_supercell has the slightly different orientation to
        # defect_gen.bulk_supercell

        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.CdTe_bulk_supercell, interstitial_coords=CdTe_supercell_interstitial_coords
        )

        assert self.CdTe_defect_gen_info in output
        assert (
            CdTe_defect_gen.interstitial_coords == CdTe_supercell_interstitial_coords
        )  # check attribute set
        print(CdTe_defect_gen.prim_interstitial_coords_mult_and_equiv_coords)  # for debugging
        _compare_prim_interstitial_coords(
            CdTe_defect_gen.prim_interstitial_coords_mult_and_equiv_coords,
            [
                (
                    np.array([0.375, 0.375, 0.375]),
                    4,
                    [
                        np.array([0.375, 0.375, 0.375]),
                        np.array([0.375, 0.375, 0.875]),
                        np.array([0.375, 0.875, 0.375]),
                        np.array([0.875, 0.375, 0.375]),
                    ],
                ),
                (np.array([0.25, 0.25, 0.25]), 1, [np.array([0.25, 0.25, 0.25])]),
                (np.array([0.5, 0.5, 0.5]), 1, [np.array([0.5, 0.5, 0.5])]),
            ],
        )

        self.CdTe_defect_gen_check(CdTe_defect_gen)

        # with supercell input, single interstitial coord, within min_dist of host atom:
        te_cd_1_metastable_c2v_antisite_supercell_frac_coords = [0.9999, 0.9999, 0.0313]

        with warnings.catch_warnings(record=True) as w:
            _CdTe_defect_gen = DefectsGenerator(
                self.CdTe_bulk_supercell,
                interstitial_coords=te_cd_1_metastable_c2v_antisite_supercell_frac_coords,
            )
            non_ignored_warnings = [
                warning for warning in w if "get_magnetic_symmetry" not in str(warning.message)
            ]  # pymatgen/spglib warning, ignored by default in doped but not here from setting
            assert len(non_ignored_warnings) == 1
            assert (
                "Note that some manually-specified interstitial sites were skipped due to being too "
                "close to host lattice sites (minimum distance = `min_dist` = 0.90 Å). If for some "
                "reason you still want to include these sites, you can adjust `min_dist` (default = 0.9 "
                "Å), or just use the default Voronoi tessellation algorithm for generating interstitials ("
                "by not setting the `interstitial_coords` argument)."
                in str(non_ignored_warnings[-1].message)
            )
            assert _CdTe_defect_gen.interstitial_coords == [
                te_cd_1_metastable_c2v_antisite_supercell_frac_coords
            ]

        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.CdTe_bulk_supercell,
            interstitial_coords=te_cd_1_metastable_c2v_antisite_supercell_frac_coords,
            interstitial_gen_kwargs={"min_dist": 0.01},
        )
        assert "Cd_i_C2v         [+2,+1,0]              [0.000,0.000,0.063]  24f" in output
        assert "Te_i_C2v         [+4,+3,+2,+1,0,-1,-2]  [0.000,0.000,0.063]  24f" in output

        self._general_defect_gen_check(CdTe_defect_gen)
        assert CdTe_defect_gen.interstitial_coords == [
            te_cd_1_metastable_c2v_antisite_supercell_frac_coords
        ]
        assert CdTe_defect_gen.interstitial_gen_kwargs == {"min_dist": 0.01, "symprec": 0.01}

    def test_target_frac_coords(self):
        defect_gen = DefectsGenerator(self.prim_cdte)
        target_frac_coords1 = [0, 0, 0]
        target_frac_coords2 = [0.15, 0.8, 0.777]
        target_frac1_defect_gen = DefectsGenerator(self.prim_cdte, target_frac_coords=target_frac_coords1)
        target_frac2_defect_gen = DefectsGenerator(self.prim_cdte, target_frac_coords=target_frac_coords2)

        for i in [target_frac1_defect_gen, target_frac2_defect_gen]:
            self._general_defect_gen_check(i)

            for name, defect_entry in defect_gen.items():
                # test equivalent supercell sites the same:
                assert defect_entry.equivalent_supercell_sites == i[name].equivalent_supercell_sites

                assert defect_entry.defect_supercell_site != i[name].defect_supercell_site

                # test that the defect supercell site chosen is indeed the closest site to the target
                # frac coords:
                assert i[name].defect_supercell_site == min(
                    i[name].equivalent_supercell_sites,
                    key=lambda x: x.distance_and_image_from_frac_coords(
                        i[name].defect_supercell_site.frac_coords
                    )[0],
                )

        assert target_frac1_defect_gen.target_frac_coords == target_frac_coords1  # check attribute set
        assert target_frac2_defect_gen.target_frac_coords == target_frac_coords2  # check attribute set

    def test_supercell_gen_kwargs(self):
        # test setting supercell_gen_kwargs
        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, supercell_gen_kwargs={"min_image_distance": 15}
        )
        assert self.CdTe_defect_gen_info in output
        self._general_defect_gen_check(CdTe_defect_gen)
        assert CdTe_defect_gen.supercell_gen_kwargs["min_image_distance"] == 15  # check attribute set

        assert len(CdTe_defect_gen.bulk_supercell) == 78  # check now with 78-atom supercell

        assert np.allclose(
            CdTe_defect_gen["Cd_i_C3v_0"].defect_supercell_site.coords,
            [10.62855949, 5.72307049, 5.72307051],
            atol=1e-2,
        )

        # test min_atoms settings:
        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, supercell_gen_kwargs={"min_atoms": 60}
        )  # gives typical 64-atom CdTe supercell
        assert self.CdTe_defect_gen_info in output
        self._general_defect_gen_check(CdTe_defect_gen)
        self.CdTe_defect_gen_check(CdTe_defect_gen, generate_supercell=False)  # same 64-atom cell
        assert len(CdTe_defect_gen.bulk_supercell) == 64
        assert CdTe_defect_gen.supercell_gen_kwargs["min_atoms"] == 60  # check attribute set

        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, supercell_gen_kwargs={"min_atoms": 0}
        )  # now gives 26-atom CdTe supercell
        assert self.CdTe_defect_gen_info in output
        self._general_defect_gen_check(CdTe_defect_gen)
        assert len(CdTe_defect_gen.bulk_supercell) == 26
        assert get_min_image_distance(CdTe_defect_gen.bulk_supercell) > 10
        assert CdTe_defect_gen.supercell_gen_kwargs["min_atoms"] == 0  # check attribute set

        # test ideal_threshold:
        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, supercell_gen_kwargs={"min_atoms": 55, "ideal_threshold": 0.15}
        )  # gives typical 64-atom CdTe supercell
        assert self.CdTe_defect_gen_info in output
        self._general_defect_gen_check(CdTe_defect_gen)
        self.CdTe_defect_gen_check(CdTe_defect_gen, generate_supercell=False)  # same 64-atom cell
        assert len(CdTe_defect_gen.bulk_supercell) == 64
        assert CdTe_defect_gen.supercell_gen_kwargs["min_atoms"] == 55
        assert CdTe_defect_gen.supercell_gen_kwargs["ideal_threshold"] == 0.15

        # test force_cubic:
        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, supercell_gen_kwargs={"force_cubic": True}
        )  # gives typical 64-atom CdTe supercell
        assert self.CdTe_defect_gen_info in output
        self._general_defect_gen_check(CdTe_defect_gen)
        self.CdTe_defect_gen_check(CdTe_defect_gen, generate_supercell=False)  # same 64-atom cell
        assert len(CdTe_defect_gen.bulk_supercell) == 64
        assert CdTe_defect_gen.supercell_gen_kwargs["force_cubic"] is True

        # test force_diagonal:
        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, supercell_gen_kwargs={"force_diagonal": True}
        )  # gives 3x3x3 54-atom FCC cell
        assert self.CdTe_defect_gen_info in output
        self._general_defect_gen_check(CdTe_defect_gen)
        self.CdTe_defect_gen_check(CdTe_defect_gen)  # same 54-atom cell
        assert len(CdTe_defect_gen.bulk_supercell) == 54
        assert CdTe_defect_gen.supercell_gen_kwargs["force_diagonal"] is True

        # test combo settings; force_cubic and min_image_distance
        CdTe_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cdte, supercell_gen_kwargs={"min_image_distance": 20, "force_cubic": True}
        )  # gives 4x conventional cell
        assert self.CdTe_defect_gen_info in output
        self._general_defect_gen_check(CdTe_defect_gen)
        assert np.isclose(CdTe_defect_gen.min_image_distance, 26.1626, atol=1e-2)
        assert len(CdTe_defect_gen.bulk_supercell) == 512
        assert CdTe_defect_gen.supercell_gen_kwargs["min_image_distance"] == 20
        assert CdTe_defect_gen.supercell_gen_kwargs["force_cubic"] is True

    def CdTe_defect_gen_check(self, CdTe_defect_gen, generate_supercell=True):
        self._general_defect_gen_check(CdTe_defect_gen)
        prim_cdte_input = np.allclose(
            CdTe_defect_gen.structure.lattice.matrix, self.prim_cdte.lattice.matrix
        )

        # test attributes:
        assert self.CdTe_defect_gen_info in CdTe_defect_gen._defect_generator_info()
        assert CdTe_defect_gen._BilbaoCS_conv_cell_vector_mapping == [0, 1, 2]
        assert StructureMatcher_scan_stol(
            CdTe_defect_gen.primitive_structure,
            self.prim_cdte,
            "fit",
        )
        assert np.allclose(
            CdTe_defect_gen.primitive_structure.lattice.matrix, self.prim_cdte.lattice.matrix
        )  # same lattice

        if generate_supercell:
            supercell_matrix = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3]])
        else:
            supercell_matrix = np.array([[-2, 2, 2], [2, -2, 2], [2, 2, -2]])
        assert np.allclose(CdTe_defect_gen.supercell_matrix, supercell_matrix)

        if not generate_supercell:
            assert np.allclose(
                (CdTe_defect_gen.primitive_structure * CdTe_defect_gen.supercell_matrix).lattice.matrix,
                self.CdTe_bulk_supercell.lattice.matrix,
            )
            assert np.isclose(CdTe_defect_gen.min_image_distance, 13.08, atol=0.01)

        else:
            assert np.isclose(CdTe_defect_gen.min_image_distance, 13.88, atol=0.01)
        assert StructureMatcher_scan_stol(CdTe_defect_gen.conventional_structure, self.prim_cdte, "fit")
        assert np.allclose(
            CdTe_defect_gen.conventional_structure.lattice.matrix,
            self.conv_cdte.lattice.matrix,
        )

        # explicitly test defects
        assert len(CdTe_defect_gen.defects) == 3  # vacancies, substitutions, interstitials
        assert len(CdTe_defect_gen.defects["vacancies"]) == 2
        assert len(CdTe_defect_gen.defects["substitutions"]) == 2
        assert len(CdTe_defect_gen.defects["interstitials"]) == 6

        # explicitly test some relevant defect attributes
        assert CdTe_defect_gen.defects["vacancies"][0].name == "v_Cd"
        assert CdTe_defect_gen.defects["vacancies"][0].oxi_state == -2
        assert CdTe_defect_gen.defects["vacancies"][0].multiplicity == 1
        assert CdTe_defect_gen.defects["vacancies"][0].defect_site == PeriodicSite(
            "Cd2+", [0, 0, 0], CdTe_defect_gen.primitive_structure.lattice
        )
        assert CdTe_defect_gen.defects["vacancies"][0].site == PeriodicSite(
            "Cd2+", [0, 0, 0], CdTe_defect_gen.primitive_structure.lattice
        )
        assert (
            len(CdTe_defect_gen.defects["vacancies"][0].equiv_conv_cell_frac_coords) == 4
        )  # 4x conv cell

        # test defect entries
        assert len(CdTe_defect_gen.defect_entries) == 50
        assert str(CdTe_defect_gen) == self.CdTe_defect_gen_string  # __str__()
        assert (  # __repr__()
            repr(CdTe_defect_gen)
            == self.CdTe_defect_gen_string
            + "\n---------------------------------------------------------\n"
            + self.CdTe_defect_gen_info
        )
        for defect_entry in CdTe_defect_gen.defect_entries.values():
            if defect_entry.defect.defect_type != DefectType.Interstitial:
                assert np.isclose(defect_entry.bulk_site_concentration, 1e24 / self.prim_cdte.volume)
            else:
                assert np.isclose(
                    defect_entry.bulk_site_concentration, 1e24 / self.prim_cdte.volume
                ) or np.isclose(defect_entry.bulk_site_concentration, 4e24 / self.prim_cdte.volume)

        # explicitly test defect entry charge state log:
        assert CdTe_defect_gen.defect_entries["v_Cd_-1"].charge_state_guessing_log == [
            {  # sorted by probability; vacant-site effective 'oxidation states' probability scheme
                "input_parameters": {
                    "charge_state": -1,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 1.0,
                    "oxi_state": 1,
                },
                "probability": 1.0,
                "probability_factors": {
                    "charge_state_magnitude": 1.0,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 1.0,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 0,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 1.0,
                    "oxi_state": 2,
                },
                "probability": 1,
                "probability_factors": {
                    "charge_state_magnitude": 1,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 1.0,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": -2,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 1.0,
                    "oxi_state": 0,
                },
                "probability": 0.6299605249474366,
                "probability_factors": {
                    "charge_state_magnitude": 0.6299605249474366,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 1.0,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 1,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.25,
                    "oxi_state": 3,
                },
                "probability": 0.15749013123685915,
                "probability_factors": {
                    "charge_state_magnitude": 1.0,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 0.25,
                    "oxi_state_vs_max_host_charge": 0.6299605249474366,
                },
                "probability_threshold": 0.0075,
            },
            {  # near-miss entries (probability > 10% of threshold) retained in the log:
                "input_parameters": {
                    "charge_state": -3,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.00390625,
                    "oxi_state": -1,
                },
                "probability": 0.0011830212192917575,
                "probability_factors": {
                    "charge_state_magnitude": 0.4807498567691361,
                    "charge_state_vs_max_host_charge": 0.6299605249474366,
                    "oxi_probability": 0.00390625,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 2,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.00390625,
                    "oxi_state": 4,
                },
                "probability": 0.0009765625,
                "probability_factors": {
                    "charge_state_magnitude": 0.6299605249474366,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 0.00390625,
                    "oxi_state_vs_max_host_charge": 0.3968502629920499,
                },
                "probability_threshold": 0.0075,
            },
        ]
        assert CdTe_defect_gen.defect_entries["Cd_Te_0"].charge_state_guessing_log == [
            {
                "input_parameters": {
                    "charge_state": 4,
                    "oxi_state": 2,
                    "oxi_probability": 1.0,
                    "max_host_oxi_magnitude": 2,
                },
                "probability_factors": {
                    "oxi_probability": 1.0,
                    "charge_state_magnitude": 0.3968502629920499,
                    "charge_state_vs_max_host_charge": 0.3968502629920499,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability": 0.15749013123685918,
                "probability_threshold": 0.0075,
            }
        ]
        assert CdTe_defect_gen.defect_entries["Te_i_C3v_-1"].charge_state_guessing_log == [
            {
                "input_parameters": {
                    "charge_state": -2,
                    "oxi_state": -2,
                    "oxi_probability": 0.446,
                    "max_host_oxi_magnitude": 2,
                },
                "probability_factors": {
                    "oxi_probability": 0.446,
                    "charge_state_magnitude": 0.6299605249474366,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability": 0.2809623941265567,
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": -1,
                    "oxi_state": -1,
                    "oxi_probability": 0.082,
                    "max_host_oxi_magnitude": 2,
                },
                "probability_factors": {
                    "oxi_probability": 0.082,
                    "charge_state_magnitude": 1.0,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability": 0.082,
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 4,
                    "oxi_state": 4,
                    "oxi_probability": 0.347,
                    "max_host_oxi_magnitude": 2,
                },
                "probability_factors": {
                    "oxi_probability": 0.347,
                    "charge_state_magnitude": 0.3968502629920499,
                    "charge_state_vs_max_host_charge": 0.3968502629920499,
                    "oxi_state_vs_max_host_charge": 0.3968502629920499,
                },
                "probability": 0.021687500000000002,
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 2,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.008,
                    "oxi_state": 2,
                },
                "probability": 0.005039684199579493,
                "probability_factors": {
                    "charge_state_magnitude": 0.6299605249474366,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 0.008,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 1,
                    "max_host_oxi_magnitude": 2,
                    "oxi_probability": 0.005,
                    "oxi_state": 1,
                },
                "probability": 0.005,
                "probability_factors": {
                    "charge_state_magnitude": 1.0,
                    "charge_state_vs_max_host_charge": 1.0,
                    "oxi_probability": 0.005,
                    "oxi_state_vs_max_host_charge": 1.0,
                },
                "probability_threshold": 0.0075,
            },
            {
                "input_parameters": {
                    "charge_state": 6,
                    "oxi_state": 6,
                    "oxi_probability": 0.111,
                    "max_host_oxi_magnitude": 2,
                },
                "probability_factors": {
                    "oxi_probability": 0.111,
                    "charge_state_magnitude": 0.3028534321386899,
                    "charge_state_vs_max_host_charge": 0.25,
                    "oxi_state_vs_max_host_charge": 0.25,
                },
                "probability": 0.0021010456854621616,
                "probability_threshold": 0.0075,
            },
        ]

        # explicitly test defect entry attributes
        assert CdTe_defect_gen.defect_entries["Cd_i_C3v_0"].defect.defect_type == DefectType.Interstitial
        assert CdTe_defect_gen.defect_entries["Cd_i_C3v_0"].wyckoff == "16e"
        assert np.allclose(
            CdTe_defect_gen.defect_entries["Cd_i_C3v_0"].conv_cell_frac_coords,
            np.array([0.625, 0.625, 0.625]),
        )
        if generate_supercell:
            if prim_cdte_input:
                Cd_i_C3v_frac_coords = np.array([0.541667, 0.541667, 0.541667])
            else:
                Cd_i_C3v_frac_coords = np.array([0.458333, 0.458333, 0.458333])
        elif CdTe_defect_gen.supercell_gen_kwargs != default_supercell_gen_kwargs:
            Cd_i_C3v_frac_coords = np.array([0.3125, 0.4375, 0.4375])
        else:
            Cd_i_C3v_frac_coords = np.array([0.3125, 0.4375, 0.5625])
        assert np.allclose(
            CdTe_defect_gen.defect_entries["Cd_i_C3v_0"].sc_defect_frac_coords,
            Cd_i_C3v_frac_coords,
            atol=1e-3,
        )
        assert CdTe_defect_gen.defect_entries["Cd_i_C3v_0"].defect_supercell_site.specie.symbol == "Cd"
        assert CdTe_defect_gen.defect_entries["Cd_i_C3v_0"].defect.multiplicity == 4
        if prim_cdte_input:
            assert np.allclose(
                CdTe_defect_gen.defect_entries["Cd_i_C3v_0"].defect.site.frac_coords,
                np.array([0.625, 0.625, 0.625]),
            )
        else:
            assert np.allclose(
                CdTe_defect_gen.defect_entries["Cd_i_C3v_0"].defect.site.frac_coords,
                np.array([0.375, 0.375, 0.375]),
            )  # different defined primitive cell (Te at [0.75, 0.75, 0.75])

        assert CdTe_defect_gen.defect_entries["v_Cd_0"].defect.name == "v_Cd"
        assert CdTe_defect_gen.defect_entries["v_Cd_0"].defect.oxi_state == -2
        assert CdTe_defect_gen.defect_entries["v_Cd_0"].defect.multiplicity == 1
        assert CdTe_defect_gen.defect_entries["v_Cd_0"].wyckoff == "4a"
        assert CdTe_defect_gen.defect_entries["v_Cd_0"].defect.defect_type == DefectType.Vacancy
        assert CdTe_defect_gen.defect_entries["v_Cd_0"].defect.defect_site == PeriodicSite(
            "Cd2+", [0, 0, 0], CdTe_defect_gen.primitive_structure.lattice
        )
        assert CdTe_defect_gen.defect_entries["v_Cd_0"].defect.site == PeriodicSite(
            "Cd2+", [0, 0, 0], CdTe_defect_gen.primitive_structure.lattice
        )
        assert np.allclose(
            CdTe_defect_gen.defect_entries["v_Cd_0"].conv_cell_frac_coords,
            np.array([0, 0, 0]),
        )
        if generate_supercell:
            assert np.allclose(
                CdTe_defect_gen.defect_entries["v_Cd_0"].sc_defect_frac_coords,
                np.array([0.333333, 0.333333, 0.333333]),
                atol=1e-3,
            )
        else:
            assert np.allclose(
                CdTe_defect_gen.defect_entries["v_Cd_0"].sc_defect_frac_coords,
                np.array([0.5, 0.5, 0.5]),
                atol=1e-3,
            )

    def test_defects_generator_CdTe(self):
        CdTe_defect_gen, output = self._generate_and_test_no_warnings(self.prim_cdte)

        assert self.CdTe_defect_gen_info in output  # matches expected 4b & 4d Wyckoff letters for Td
        # interstitials (https://doi.org/10.1016/j.solener.2013.12.017)

        assert CdTe_defect_gen.structure == self.prim_cdte

        # defect_gen_check changes defect_entries ordering, so save to json first:
        self._save_defect_gen_jsons(CdTe_defect_gen)
        self.CdTe_defect_gen_check(CdTe_defect_gen)
        self._load_and_test_defect_gen_jsons(CdTe_defect_gen)

        CdTe_defect_gen.to_json(f"{data_dir}/CdTe_defect_gen.json")  # for testing in test_vasp.py

    def test_defects_generator_CdTe_supercell_input(self):
        CdTe_defect_gen, output = self._generate_and_test_no_warnings(self.CdTe_bulk_supercell)

        assert self.CdTe_defect_gen_info in output
        assert CdTe_defect_gen.structure == self.CdTe_bulk_supercell

        self.CdTe_defect_gen_check(CdTe_defect_gen)

    def test_adding_charge_states(self):
        CdTe_defect_gen, _output = self._generate_and_test_no_warnings(self.prim_cdte)

        CdTe_defect_gen.add_charge_states("Cd_i_C3v_0", [-7, -6])
        self._general_defect_gen_check(CdTe_defect_gen)

        assert "Cd_i_C3v_-6" in CdTe_defect_gen.defect_entries
        assert CdTe_defect_gen["Cd_i_C3v_-7"].charge_state == -7
        info_lines = [
            "Cd_i_C3v         [+2,+1,0,-6,-7]        [0.625,0.625,0.625]  16e",
            "Cd_i_Td_Cd2.83   [+2,+1,0]              [0.750,0.750,0.750]  4d",
            "Cd_i_Td_Te2.83   [+2,+1,0]              [0.500,0.500,0.500]  4b",
        ]
        for info_line in info_lines:
            print(info_line)
            assert info_line in repr(CdTe_defect_gen)

        CdTe_defect_gen.add_charge_states("Cd_i", np.int64(-6))  # numpy scalar, to test input flexibility
        self._general_defect_gen_check(CdTe_defect_gen)
        for info_line in [line.replace("[+2,+1,0]      ", "[+2,+1,0,-6]   ") for line in info_lines]:
            print(info_line)
            assert info_line in repr(CdTe_defect_gen)

    def test_removing_charge_states(self):
        CdTe_defect_gen, _output = self._generate_and_test_no_warnings(self.prim_cdte)
        CdTe_defect_gen.remove_charge_states("Cd_i", [+1, +2])
        self._general_defect_gen_check(CdTe_defect_gen, charge_states_removed=True)

        assert "Cd_i_C3v_+1" not in CdTe_defect_gen.defect_entries
        assert "Cd_i_Td_Cd2.83_+2" not in CdTe_defect_gen.defect_entries
        assert "Cd_i_Td_Te2.83_+1" not in CdTe_defect_gen.defect_entries
        assert "Cd_i_C3v_0" in CdTe_defect_gen.defect_entries
        assert "Cd_i_Td_Cd2.83_0" in CdTe_defect_gen.defect_entries
        assert "Cd_i_Td_Te2.83_0" in CdTe_defect_gen.defect_entries
        #            Cd_i_C3v         [0,+1,+2]              [0.625,0.625,0.625]  16e
        info_line = "Cd_i_C3v         [0]                    [0.625,0.625,0.625]  16e"
        assert info_line in repr(CdTe_defect_gen)

        # check removing neutral charge state still fine:
        CdTe_defect_gen, _output = self._generate_and_test_no_warnings(self.prim_cdte)
        CdTe_defect_gen.remove_charge_states("Cd_i", [0, +1])
        self._general_defect_gen_check(CdTe_defect_gen, charge_states_removed=True)

        assert "Cd_i_C3v_+1" not in CdTe_defect_gen.defect_entries
        assert "Cd_i_Td_Cd2.83_+2" in CdTe_defect_gen.defect_entries
        assert "Cd_i_Td_Te2.83_+1" not in CdTe_defect_gen.defect_entries
        assert "Cd_i_C3v_0" not in CdTe_defect_gen.defect_entries
        assert "Cd_i_Td_Cd2.83_0" not in CdTe_defect_gen.defect_entries
        assert "Cd_i_Td_Te2.83_0" not in CdTe_defect_gen.defect_entries
        #            Cd_i_C3v         [0,+1,+2]              [0.625,0.625,0.625]  16e
        info_line = "Cd_i_C3v         [+2]                   [0.625,0.625,0.625]  16e"
        assert info_line in repr(CdTe_defect_gen)

    def test_add_remove_charge_states_full_names(self):
        """
        Test that a full defect name without a charge state only matches that
        defect in ``add_charge_states`` / ``remove_charge_states``, and not
        other sites sharing a name prefix (``Cd_i_Td_Cd2.83`` vs
        ``Cd_i_Td_Te2.83``; previously the final digits were taken as a charge
        state).
        """
        CdTe_defect_gen, _output = self._generate_and_test_no_warnings(self.prim_cdte)
        CdTe_defect_gen.add_charge_states("Cd_i_Td_Cd2.83", 5)
        assert "Cd_i_Td_Cd2.83_+5" in CdTe_defect_gen.defect_entries
        assert "Cd_i_Td_Te2.83_+5" not in CdTe_defect_gen.defect_entries

        CdTe_defect_gen.remove_charge_states("Cd_i_Td_Te2.83", 0)
        assert "Cd_i_Td_Te2.83_0" not in CdTe_defect_gen.defect_entries
        assert "Cd_i_Td_Cd2.83_0" in CdTe_defect_gen.defect_entries
        self._general_defect_gen_check(CdTe_defect_gen, charge_states_removed=True)

    def test_CdTe_no_generate_supercell_supercell_input(self):
        CdTe_defect_gen, _output = self._generate_and_test_no_warnings(
            self.CdTe_bulk_supercell, generate_supercell=False
        )

        self._save_defect_gen_jsons(CdTe_defect_gen)
        self.CdTe_defect_gen_check(CdTe_defect_gen, generate_supercell=False)
        self._load_and_test_defect_gen_jsons(CdTe_defect_gen)

    @patch("sys.stdout", new_callable=StringIO)
    def test_generator_tqdm(self, mock_stdout):
        with patch("doped.generation.tqdm") as mocked_tqdm:
            mocked_instance = mocked_tqdm.return_value
            DefectsGenerator(self.prim_cdte)
            mocked_tqdm.assert_called_once()
            mocked_tqdm.assert_called_with(
                total=100, bar_format="{desc}{percentage:.1f}%|{bar}| [{elapsed},  {rate_fmt}{postfix}]"
            )
            mocked_instance.set_description.assert_any_call(
                "Best min distance: 12.24 Å, trialling size = 26 unit cells..."
            )
            mocked_instance.set_description.assert_any_call(
                "Best min distance: 12.24 Å, trialling size = 27 unit cells..."
            )
            mocked_instance.set_description.assert_any_call(
                "Best min distance: 13.88 Å, trialling size = 28 unit cells..."
            )
            mocked_instance.set_description.assert_any_call(
                "Best min distance: 13.88 Å, with size = 27 unit cells"
            )
            mocked_instance.set_description.assert_any_call("Getting primitive structure")
            mocked_instance.set_description.assert_any_call("Generating vacancies")
            mocked_instance.set_description.assert_any_call("Generating substitutions")
            mocked_instance.set_description.assert_any_call("Generating interstitials")
            mocked_instance.set_description.assert_any_call("Generating simulation supercell")
            mocked_instance.set_description.assert_any_call(
                "Determining conventional structure and Wyckoff labels"
            )
            mocked_instance.set_description.assert_any_call(
                "Generating DefectEntry objects and symmetry information"
            )
            mocked_instance.set_description.assert_any_call("Guessing charge states")

    def ytos_defect_gen_check(self, ytos_defect_gen, generate_supercell=True):
        self._general_defect_gen_check(ytos_defect_gen)

        assert ytos_defect_gen.generate_supercell == generate_supercell

        assert self.ytos_defect_gen_info in ytos_defect_gen._defect_generator_info()
        assert ytos_defect_gen._BilbaoCS_conv_cell_vector_mapping == [0, 1, 2]

        # test attributes:
        assert StructureMatcher_scan_stol(  # reduces to primitive, but StructureMatcher still matches
            ytos_defect_gen.primitive_structure, self.ytos_bulk_supercell, "fit"
        )
        assert StructureMatcher_scan_stol(
            ytos_defect_gen.primitive_structure,
            self.ytos_bulk_supercell.get_primitive_structure(),
            "fit",
        )  # reduces to primitive, but StructureMatcher still matches
        assert not np.allclose(
            ytos_defect_gen.primitive_structure.lattice.matrix, self.ytos_bulk_supercell.lattice.matrix
        )
        assert np.allclose(
            ytos_defect_gen.primitive_structure.volume,
            self.ytos_bulk_supercell.get_primitive_structure().volume,
        )
        assert StructureMatcher_scan_stol(
            ytos_defect_gen.bulk_supercell,
            self.ytos_bulk_supercell.get_primitive_structure(),
            "fit",
        )  # reduces to primitive, but StructureMatcher still matches

        if generate_supercell:
            assert np.allclose(
                ytos_defect_gen.supercell_matrix, np.array([[3, 0, 0], [0, 3, 0], [0, 0, 1]])
            )
            assert not np.allclose(
                ytos_defect_gen.bulk_supercell.lattice.matrix, self.ytos_bulk_supercell.lattice.matrix
            )  # different supercell because Kat YTOS one has 198 atoms but unnecessary, >10Å is 88 atoms,
            # or 3x3x1 supercell with 99 atoms (favoured because gives diagonal expansion with only
            # slight extra expansion)
        else:
            assert np.allclose(
                ytos_defect_gen.supercell_matrix, np.array([[3, 0, 0], [0, 3, 0], [-1, -1, 2]])
            )
            assert np.allclose(
                ytos_defect_gen.bulk_supercell.lattice.matrix, self.ytos_bulk_supercell.lattice.matrix
            )

        assert np.isclose(ytos_defect_gen.min_image_distance, 11.2707, atol=0.01)

        assert StructureMatcher_scan_stol(
            ytos_defect_gen.conventional_structure, self.ytos_bulk_supercell, "fit"
        )

        # explicitly test defects
        assert len(ytos_defect_gen.defects) == 3  # vacancies, substitutions, interstitials
        assert len(ytos_defect_gen.defects["vacancies"]) == 5
        assert len(ytos_defect_gen.defects["substitutions"]) == 15
        assert len(ytos_defect_gen.defects["interstitials"]) == 24

        # test some relevant defect attributes
        assert ytos_defect_gen.defects["vacancies"][0].name == "v_Y"
        assert ytos_defect_gen.defects["vacancies"][0].oxi_state == -3
        assert ytos_defect_gen.defects["vacancies"][0].multiplicity == 2
        v_Y_frac_coords = np.array([0.333885, 0.333885, 0.332231])
        assert np.allclose(
            ytos_defect_gen.defects["vacancies"][0].site.frac_coords,
            v_Y_frac_coords,
            atol=1e-3,
        )
        assert (
            len(ytos_defect_gen.defects["vacancies"][0].equiv_conv_cell_frac_coords) == 4
        )  # 2x conv cell

        # explicitly test defect entries
        assert len(ytos_defect_gen.defect_entries) == 221
        assert str(ytos_defect_gen) == self.ytos_defect_gen_string  # __str__()
        assert (  # __repr__()
            repr(ytos_defect_gen)
            == self.ytos_defect_gen_string
            + "\n---------------------------------------------------------\n"
            + self.ytos_defect_gen_info
        )

        # explicitly test defect entry attributes
        assert ytos_defect_gen.defect_entries["O_i_D2d_-1"].defect.defect_type == DefectType.Interstitial
        assert ytos_defect_gen.defect_entries["O_i_D2d_-1"].wyckoff == "4d"
        assert ytos_defect_gen.defect_entries["O_i_D2d_-1"].defect.multiplicity == 2
        sc_frac_coords = np.array([0.416667, 0.583333, 0.5] if generate_supercell else [0.3333, 0.5, 0.25])
        assert np.allclose(
            ytos_defect_gen.defect_entries["O_i_D2d_0"].sc_defect_frac_coords,
            sc_frac_coords,
            rtol=1e-3,
        )
        assert ytos_defect_gen.defect_entries["O_i_D2d_0"].defect_supercell_site.specie.symbol == "O"

        assert np.allclose(
            ytos_defect_gen.defect_entries["O_i_D2d_-1"].conv_cell_frac_coords,
            np.array([0.000, 0.500, 0.25]),
            atol=1e-3,
        )
        assert np.allclose(
            ytos_defect_gen.defect_entries["O_i_D2d_-1"].defect.site.frac_coords,
            np.array([0.25, 0.75, 0.5]),
            atol=1e-3,
        )

        assert ytos_defect_gen.defect_entries["v_Y_0"].defect.name == "v_Y"
        assert ytos_defect_gen.defect_entries["v_Y_0"].defect.oxi_state == -3
        assert ytos_defect_gen.defect_entries["v_Y_-2"].defect.multiplicity == 2
        assert ytos_defect_gen.defect_entries["v_Y_-2"].wyckoff == "4e"
        assert ytos_defect_gen.defect_entries["v_Y_-2"].defect.defect_type == DefectType.Vacancy

        assert np.allclose(
            ytos_defect_gen.defect_entries["v_Y_0"].conv_cell_frac_coords,
            np.array([0, 0, 0.334]),
            atol=1e-3,
        )

        frac_coords = np.array(
            [0.444628, 0.444628, 0.33223] if generate_supercell else [0.3333, 0.3333, 0.3339]
        )
        try:
            assert np.allclose(
                ytos_defect_gen.defect_entries["v_Y_0"].sc_defect_frac_coords,
                frac_coords,
                atol=1e-4,
            )
        except AssertionError:
            assert np.allclose(
                ytos_defect_gen.defect_entries["v_Y_0"].sc_defect_frac_coords,
                np.array([frac_coords[1], frac_coords[0], frac_coords[2]]),  # swap x and y coordinates
                atol=1e-4,
            )

        assert np.allclose(
            ytos_defect_gen["v_Y_0"].defect.site.frac_coords,
            np.array([0.333885, 0.333885, 0.332231]),
            atol=1e-3,
        )

    def _reduce_to_one_defect_each(self, defect_gen):
        """
        Reduce the ``defect_gen`` to just having one of each defect type, for
        testing purposes.
        """
        defect_entries = {}
        types_collected = []
        for defect_entry in defect_gen.defect_entries.values():
            if defect_entry.defect.defect_type not in types_collected:
                defect_entries[defect_entry.name] = defect_entry
                types_collected.append(defect_entry.defect.defect_type)

        defect_gen.defect_entries = defect_entries
        for key, type in [
            ("interstitials", Interstitial),
            ("vacancies", Vacancy),
            ("substitutions", Substitution),
        ]:
            defect_gen.defects[key] = [
                defect_entry.defect
                for defect_entry in defect_gen.defect_entries.values()
                if isinstance(defect_entry.defect, type)
            ]

        return defect_gen

    def test_ytos_supercell_input(self):
        # note that this tests the case of an input structure which is >10 Å in each direction and has
        # more atoms (198) than the pmg supercell (99), so the pmg supercell is used
        ytos_defect_gen, output = self._generate_and_test_no_warnings(self.ytos_bulk_supercell)

        assert self.ytos_defect_gen_info in output

        self._save_defect_gen_jsons(ytos_defect_gen)
        self.ytos_defect_gen_check(ytos_defect_gen)
        self._load_and_test_defect_gen_jsons(ytos_defect_gen)

        # save reduced defect gen to json
        reduced_ytos_defect_gen = self._reduce_to_one_defect_each(ytos_defect_gen)
        reduced_ytos_defect_gen.to_json(f"{data_dir}/ytos_defect_gen.json")  # for testing in test_vasp.py

    @pytest.mark.skipif(not _run_heavy_tests(), reason="Skipping heavy test")  # Skip one YTOS test on GH
    def test_ytos_no_generate_supercell(self):
        # tests the case of an input structure which is >10 Å in each direction, has
        # more atoms (198) than the pmg supercell (99), but generate_supercell = False,
        # so the _input_ supercell is used
        ytos_defect_gen, output = self._generate_and_test_no_warnings(
            self.ytos_bulk_supercell, generate_supercell=False
        )

        assert self.ytos_defect_gen_info in output

        self.ytos_defect_gen_check(ytos_defect_gen, generate_supercell=False)

        # save reduced defect gen to json
        reduced_ytos_defect_gen = self._reduce_to_one_defect_each(ytos_defect_gen)

        reduced_ytos_defect_gen.to_json(
            f"{data_dir}/ytos_defect_gen_supercell.json"
        )  # for testing in test_vasp.py

    def lmno_defect_gen_check(self, lmno_defect_gen, generate_supercell=True):
        self._general_defect_gen_check(lmno_defect_gen)
        assert lmno_defect_gen.generate_supercell == generate_supercell
        assert self.lmno_defect_gen_info in lmno_defect_gen._defect_generator_info()
        assert lmno_defect_gen._BilbaoCS_conv_cell_vector_mapping == [0, 1, 2]
        # test attributes:
        assert StructureMatcher_scan_stol(  # reduces to primitive, but StructureMatcher still matches
            lmno_defect_gen.primitive_structure, self.lmno_primitive, "fit"
        )
        assert np.allclose(
            lmno_defect_gen.primitive_structure.lattice.matrix, self.lmno_primitive.lattice.matrix
        )
        supercell_matrix = np.array(
            [[0, 1, 1], [1, 0, 1], [1, 1, 0]] if generate_supercell else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        )
        assert any(np.isclose(lmno_defect_gen.min_image_distance, i, atol=0.01) for i in [11.71, 8.28])
        assert np.allclose(lmno_defect_gen.supercell_matrix, supercell_matrix)

        assert StructureMatcher_scan_stol(
            lmno_defect_gen.conventional_structure, self.lmno_primitive, "fit"
        )

        # explicitly test defects
        assert len(lmno_defect_gen.defects) == 3  # vacancies, substitutions, interstitials
        assert len(lmno_defect_gen.defects["vacancies"]) == 5
        assert len(lmno_defect_gen.defects["substitutions"]) == 15
        assert len(lmno_defect_gen.defects["interstitials"]) == 24

        # explicitly test some relevant defect attributes
        assert lmno_defect_gen.defects["vacancies"][0].name == "v_Li"
        assert lmno_defect_gen.defects["vacancies"][0].oxi_state == -1
        assert lmno_defect_gen.defects["vacancies"][0].multiplicity == 8  # prim = conv structure in LMNO
        assert np.allclose(
            lmno_defect_gen.defects["vacancies"][0].site.frac_coords,
            np.array([0.0037, 0.0037, 0.0037]),
            atol=1e-4,
        )
        assert (
            len(lmno_defect_gen.defects["vacancies"][0].equiv_conv_cell_frac_coords) == 8
        )  # prim = conv cell in LMNO

        # explicitly test defect entries
        assert len(lmno_defect_gen.defect_entries) == 182
        assert str(lmno_defect_gen) == self.lmno_defect_gen_string  # __str__()
        # __repr__() tested in other tests, skipped here due to slight difference in rounding behaviour
        # between local and GH Actions

        # explicitly test defect entry attributes
        assert (
            lmno_defect_gen.defect_entries["Ni_i_C2_Li1.89_+2"].defect.defect_type
            == DefectType.Interstitial
        )
        assert lmno_defect_gen.defect_entries["Ni_i_C2_Li1.89_+2"].wyckoff == "12d"
        assert (
            lmno_defect_gen.defect_entries["Ni_i_C2_Li1.89_+2"].defect.multiplicity == 12
        )  # prim = conv structure in LMNO
        sc_frac_coords = np.array(
            [0.3125, 0.5625, 0.61366] if generate_supercell else [0.42616, 0.625, 0.82384]
        )
        assert np.allclose(
            lmno_defect_gen.defect_entries["Ni_i_C2_Li1.89_+2"].sc_defect_frac_coords,
            sc_frac_coords,  # closest to [0.5, 0.5, 0.5]
            rtol=1e-2,
        )
        assert (
            lmno_defect_gen.defect_entries["Ni_i_C2_Li1.89_+2"].defect_supercell_site.specie.symbol == "Ni"
        )
        conv_cell_frac_coords = [0.074, 0.375, 0.324]
        assert np.allclose(
            lmno_defect_gen.defect_entries["Ni_i_C2_Li1.89_+2"].conv_cell_frac_coords,
            np.array(conv_cell_frac_coords),
            atol=1e-3,
        )
        assert np.allclose(
            lmno_defect_gen.defect_entries["Ni_i_C2_Li1.89_+2"].defect.site.frac_coords,
            np.array(conv_cell_frac_coords),
            atol=1e-3,
        )

        assert lmno_defect_gen.defect_entries["Li_O_C3_+3"].defect.name == "Li_O"
        assert lmno_defect_gen.defect_entries["Li_O_C3_+3"].defect.oxi_state == +3
        assert lmno_defect_gen.defect_entries["Li_O_C3_+3"].defect.multiplicity == 8
        assert lmno_defect_gen.defect_entries["Li_O_C3_+3"].wyckoff == "8c"
        assert lmno_defect_gen.defect_entries["Li_O_C3_+3"].defect.defect_type == DefectType.Substitution

        assert np.allclose(
            lmno_defect_gen.defect_entries["Li_O_C3_+3"].conv_cell_frac_coords,
            np.array([0.385, 0.385, 0.385]),
            atol=1e-3,
        )
        frac_coords = np.array(
            [0.432765, 0.432765, 0.432765] if generate_supercell else [0.38447, 0.38447, 0.38447]
        )
        assert np.allclose(
            lmno_defect_gen.defect_entries["Li_O_C3_+3"].sc_defect_frac_coords,
            frac_coords,  # closest to middle of supercell
            atol=1e-4,
        )
        assert np.allclose(
            lmno_defect_gen.defect_entries["Li_O_C3_+3"].defect.site.frac_coords,
            np.array([0.11553, 0.61553, 0.88447]) if generate_supercell else frac_coords,
            atol=1e-3,
        )

    @pytest.mark.skipif(not _run_heavy_tests(), reason="Skipping heavy test")  # Skip one LMNO test on GH
    def test_lmno(self):
        # battery material with a variety of important Wyckoff sites (and the terminology mainly
        # used in this field). Tough to find suitable supercell, goes to 448-atom supercell.
        lmno_defect_gen, output = self._generate_and_test_no_warnings(self.lmno_primitive)

        assert self.lmno_defect_gen_info in output

        self.lmno_defect_gen_check(lmno_defect_gen)

        # save reduced defect gen to json
        reduced_lmno_defect_gen = self._reduce_to_one_defect_each(lmno_defect_gen)

        reduced_lmno_defect_gen.to_json(f"{data_dir}/lmno_defect_gen.json")  # for testing in test_vasp.py

    def test_lmno_no_generate_supercell(self):
        # test inputting a non-diagonal supercell structure with a lattice vector <10 Å with
        # generate_supercell = False
        lmno_defect_gen, output = self._generate_and_test_no_warnings(
            self.lmno_primitive, min_image_distance=8.28, generate_supercell=False
        )

        assert self.lmno_defect_gen_info in output

        self.lmno_defect_gen_check(lmno_defect_gen, generate_supercell=False)

    def zns_defect_gen_check(self, zns_defect_gen, generate_supercell=True, check_info=True):
        self._general_defect_gen_check(zns_defect_gen)
        assert zns_defect_gen.generate_supercell == generate_supercell
        if check_info:
            assert self.zns_defect_gen_info in zns_defect_gen._defect_generator_info()
        assert zns_defect_gen._BilbaoCS_conv_cell_vector_mapping == [0, 1, 2]
        # test attributes:
        assert StructureMatcher_scan_stol(zns_defect_gen.primitive_structure, self.non_diagonal_ZnS, "fit")
        assert StructureMatcher_scan_stol(
            zns_defect_gen.primitive_structure, zns_defect_gen.bulk_supercell, "fit"
        )  # reduces to primitive, but StructureMatcher still matches (but below lattice doesn't match)
        assert not np.allclose(
            zns_defect_gen.primitive_structure.lattice.matrix, self.non_diagonal_ZnS.lattice.matrix
        )

        supercell_matrix = np.array(
            [[3, 0, 0], [0, 3, 0], [0, 0, 3]]
            if generate_supercell
            else [[-2.0, 0.0, 2.0], [2.0, -4.0, 2.0], [2.0, 1.0, 1]]
        )
        assert any(np.isclose(zns_defect_gen.min_image_distance, i, atol=0.01) for i in [11.51, 7.67])
        assert np.allclose(zns_defect_gen.supercell_matrix, supercell_matrix)
        assert StructureMatcher_scan_stol(
            zns_defect_gen.conventional_structure, self.non_diagonal_ZnS, "fit"
        )

        # explicitly test defects
        assert len(zns_defect_gen.defects) == 3  # vacancies, substitutions, interstitials
        assert len(zns_defect_gen.defects["vacancies"]) == 2
        assert len(zns_defect_gen.defects["substitutions"]) == 2
        assert len(zns_defect_gen.defects["interstitials"]) == 6

        # explicitly test some relevant defect attributes
        assert zns_defect_gen.defects["vacancies"][1].name == "v_S"
        assert zns_defect_gen.defects["vacancies"][1].oxi_state == +2
        assert zns_defect_gen.defects["vacancies"][1].multiplicity == 1
        v_S_coords = [0.25, 0.25, 0.25]
        assert np.allclose(zns_defect_gen.defects["vacancies"][1].site.frac_coords, v_S_coords, atol=1e-3)
        assert len(zns_defect_gen.defects["vacancies"][0].equiv_conv_cell_frac_coords) == 4  # 4x conv cell

        # explicitly test defect entries
        if check_info:
            assert len(zns_defect_gen.defect_entries) == 44
            assert str(zns_defect_gen) == self.zns_defect_gen_string  # __str__()
            assert (  # __repr__()
                repr(zns_defect_gen)
                == self.zns_defect_gen_string
                + "\n---------------------------------------------------------\n"
                + self.zns_defect_gen_info
            )

        # explicitly test defect entry attributes
        assert (
            zns_defect_gen.defect_entries["S_i_Td_S2.35_-2"].defect.defect_type == DefectType.Interstitial
        )
        assert zns_defect_gen.defect_entries["S_i_Td_S2.35_-2"].wyckoff == "4b"
        assert zns_defect_gen.defect_entries["S_i_Td_S2.35_-2"].defect.multiplicity == 1
        sc_frac_coords = np.array([0.5, 0.5, 0.5] if generate_supercell else [0.59375, 0.46875, 0.375])
        assert np.allclose(
            zns_defect_gen.defect_entries["S_i_Td_S2.35_-2"].sc_defect_frac_coords,
            sc_frac_coords,  # closest to [0.5, 0.5, 0.5]
            rtol=1e-2,
        )
        assert zns_defect_gen.defect_entries["S_i_Td_S2.35_-2"].defect_supercell_site.specie.symbol == "S"
        assert np.allclose(
            zns_defect_gen.defect_entries["S_i_Td_S2.35_-2"].conv_cell_frac_coords,
            np.array([0.5, 0.5, 0.5]),
            rtol=1e-2,
        )
        assert np.allclose(
            zns_defect_gen.defect_entries["S_i_Td_S2.35_-2"].defect.site.frac_coords,
            np.array([0.5, 0.5, 0.5]),
            rtol=1e-2,
        )

        assert zns_defect_gen.defect_entries["Zn_S_+2"].defect.name == "Zn_S"
        assert zns_defect_gen.defect_entries["Zn_S_+2"].defect.oxi_state == +4
        assert zns_defect_gen.defect_entries["Zn_S_+2"].defect.multiplicity == 1
        assert zns_defect_gen.defect_entries["Zn_S_+2"].wyckoff == "4c"
        assert zns_defect_gen.defect_entries["Zn_S_+2"].defect.defect_type == DefectType.Substitution

        assert np.allclose(
            zns_defect_gen.defect_entries["Zn_S_+2"].conv_cell_frac_coords,
            np.array([0.25, 0.25, 0.25]),
            atol=1e-3,
        )
        sc_frac_coords = np.array(
            [0.4167, 0.4167, 0.4167] if generate_supercell else [0.359375, 0.546875, 0.4375]
        )
        assert np.allclose(
            zns_defect_gen.defect_entries["Zn_S_+2"].sc_defect_frac_coords,
            sc_frac_coords,  # closest to middle of supercell
            atol=1e-4,
        )
        assert np.allclose(
            zns_defect_gen.defect_entries["Zn_S_+2"].defect.site.frac_coords,
            v_S_coords,
            atol=1e-3,
        )

    def test_zns_non_diagonal_supercell(self):
        # test inputting a non-diagonal supercell structure -> correct primitive structure
        # determined and reasonable supercell generated
        zns_defect_gen, output = self._generate_and_test_no_warnings(
            self.non_diagonal_ZnS,
        )

        assert self.zns_defect_gen_info in output

        self._save_defect_gen_jsons(zns_defect_gen)
        self.zns_defect_gen_check(zns_defect_gen)
        self._load_and_test_defect_gen_jsons(zns_defect_gen)

    def test_zns_no_generate_supercell(self):
        # test inputting a non-diagonal supercell structure with a lattice vector <10 Å with
        # generate_supercell = False
        zns_defect_gen, output = self._generate_and_test_no_warnings(
            self.non_diagonal_ZnS, min_image_distance=7.67, generate_supercell=False
        )

        assert self.zns_defect_gen_info in output

        self.zns_defect_gen_check(zns_defect_gen, generate_supercell=False)

    def cu_defect_gen_check(self, cu_defect_gen):
        self._general_defect_gen_check(cu_defect_gen)
        assert self.cu_defect_gen_info in cu_defect_gen._defect_generator_info()
        assert cu_defect_gen._BilbaoCS_conv_cell_vector_mapping == [0, 1, 2]
        # test attributes:
        assert StructureMatcher_scan_stol(cu_defect_gen.primitive_structure, self.prim_cu, "fit")
        print(np.linalg.det(cu_defect_gen.supercell_matrix))
        print(np.linalg.det(np.eye(3) * 4))
        assert np.isclose(cu_defect_gen.min_image_distance, 10.12, atol=0.01)
        assert np.allclose(cu_defect_gen.supercell_matrix, np.eye(3) * 4)
        assert StructureMatcher_scan_stol(cu_defect_gen.conventional_structure, self.prim_cu, "fit")

        # explicitly test defects
        assert len(cu_defect_gen.defects) == 2  # vacancies, NO substitutions, interstitials
        assert len(cu_defect_gen.defects["vacancies"]) == 1
        assert cu_defect_gen.defects.get("substitutions") is None
        assert len(cu_defect_gen.defects["interstitials"]) == 2

        # explicitly test some relevant defect attributes
        assert cu_defect_gen.defects["vacancies"][0].name == "v_Cu"
        assert cu_defect_gen.defects["vacancies"][0].oxi_state == 0
        assert cu_defect_gen.defects["vacancies"][0].multiplicity == 1
        assert np.allclose(
            cu_defect_gen.defects["vacancies"][0].site.frac_coords, np.array([0.0, 0.0, 0.0])
        )
        assert len(cu_defect_gen.defects["vacancies"][0].equiv_conv_cell_frac_coords) == 4  # 4x conv cell

        # explicitly test defect entries
        assert len(cu_defect_gen.defect_entries) == 9
        assert str(cu_defect_gen) == self.cu_defect_gen_string  # __str__()
        assert (  # __repr__()
            repr(cu_defect_gen)
            == self.cu_defect_gen_string
            + "\n---------------------------------------------------------\n"
            + self.cu_defect_gen_info
        )

        # explicitly test defect entry attributes
        assert cu_defect_gen.defect_entries["Cu_i_Oh_+1"].defect.defect_type == DefectType.Interstitial
        assert cu_defect_gen.defect_entries["Cu_i_Oh_+1"].wyckoff == "4b"
        assert cu_defect_gen.defect_entries["Cu_i_Oh_+1"].defect.multiplicity == 1
        assert np.allclose(
            cu_defect_gen.defect_entries["Cu_i_Oh_+1"].sc_defect_frac_coords,
            np.array([0.375, 0.375, 0.375]),  # closest to [0.5, 0.5, 0.5]
            rtol=1e-2,
        )
        assert cu_defect_gen.defect_entries["Cu_i_Oh_+1"].defect_supercell_site.specie.symbol == "Cu"
        assert np.allclose(
            cu_defect_gen.defect_entries["Cu_i_Oh_+1"].conv_cell_frac_coords,
            np.array([0.5, 0.5, 0.5]),
            rtol=1e-2,
        )
        assert np.allclose(
            cu_defect_gen.defect_entries["Cu_i_Oh_+1"].defect.site.frac_coords,
            np.array([0.5, 0.5, 0.5]),
            rtol=1e-2,
        )

        assert cu_defect_gen.defect_entries["v_Cu_0"].defect.name == "v_Cu"
        assert cu_defect_gen.defect_entries["v_Cu_0"].defect.oxi_state == 0
        assert cu_defect_gen.defect_entries["v_Cu_0"].defect.multiplicity == 1
        assert cu_defect_gen.defect_entries["v_Cu_0"].wyckoff == "4a"
        assert cu_defect_gen.defect_entries["v_Cu_0"].defect.defect_type == DefectType.Vacancy

        assert np.allclose(
            cu_defect_gen.defect_entries["v_Cu_0"].conv_cell_frac_coords,
            np.array([0.0, 0.0, 0.0]),
            atol=1e-3,
        )
        assert np.allclose(
            cu_defect_gen.defect_entries["v_Cu_0"].sc_defect_frac_coords,
            np.array([0.5, 0.5, 0.5]),  # closest to middle of supercell
            atol=1e-4,
        )
        assert np.allclose(
            cu_defect_gen.defect_entries["v_Cu_0"].defect.site.frac_coords,
            np.array([0.0, 0.0, 0.0]),
            atol=1e-3,
        )

    def test_cu(self):
        # test inputting a single-element single-atom primitive cell -> zero oxidation states
        cu_defect_gen, output = self._generate_and_test_no_warnings(
            self.prim_cu,
        )

        assert self.cu_defect_gen_info in output
        assert cu_defect_gen.structure == self.prim_cu

        self.cu_defect_gen_check(cu_defect_gen)

        cu_defect_gen.to_json(f"{data_dir}/cu_defect_gen.json")  # for testing in test_vasp.py

    def test_cu_no_generate_supercell(self):
        # test inputting a single-element single-atom primitive cell -> zero oxidation states
        single_site_no_supercell_error = ValueError(
            "Input structure has only one site, so cannot generate defects without supercell (i.e. "
            "with generate_supercell=False)! Vacancy defect will give empty cell!"
        )
        with pytest.raises(ValueError) as e:
            DefectsGenerator(self.prim_cu, generate_supercell=False)
        assert str(single_site_no_supercell_error) in str(e.value)

    def agcu_defect_gen_check(self, agcu_defect_gen, generate_supercell=True):
        self._general_defect_gen_check(agcu_defect_gen)
        assert agcu_defect_gen.generate_supercell == generate_supercell
        assert self.agcu_defect_gen_info in agcu_defect_gen._defect_generator_info()
        assert agcu_defect_gen._BilbaoCS_conv_cell_vector_mapping == [0, 1, 2]
        # test attributes:
        assert StructureMatcher_scan_stol(agcu_defect_gen.primitive_structure, self.agcu, "fit")
        supercell_matrix = np.array(
            [[-2, -2, 2], [-2, 2, 2], [-2, 2, -2]]
            if generate_supercell
            else [[0, -2, 2], [2, -2, 0], [1, -1, 1]]
        )
        assert any(np.isclose(agcu_defect_gen.min_image_distance, i, atol=0.01) for i in [10.21, 5.11])
        assert np.allclose(agcu_defect_gen.supercell_matrix, supercell_matrix)
        assert StructureMatcher_scan_stol(agcu_defect_gen.conventional_structure, self.agcu, "fit")

        # explicitly test defects
        assert len(agcu_defect_gen.defects) == 3  # vacancies, substitutions, interstitials
        assert len(agcu_defect_gen.defects["vacancies"]) == 2
        assert len(agcu_defect_gen.defects["substitutions"]) == 2
        assert len(agcu_defect_gen.defects["interstitials"]) == 6

        # explicitly test some relevant defect attributes
        assert agcu_defect_gen.defects["vacancies"][1].name == "v_Ag"
        assert agcu_defect_gen.defects["vacancies"][1].oxi_state == 0
        assert agcu_defect_gen.defects["vacancies"][1].multiplicity == 1
        assert agcu_defect_gen.defects["vacancies"][1].defect_type == DefectType.Vacancy
        assert np.allclose(
            agcu_defect_gen.defects["vacancies"][1].site.frac_coords, np.array([0.5, 0.5, 0.5])
        )
        assert (
            len(agcu_defect_gen.defects["vacancies"][0].equiv_conv_cell_frac_coords) == 3
        )  # 3x conv cell

        # explicitly test defect entries
        assert len(agcu_defect_gen.defect_entries) == 28
        assert str(agcu_defect_gen) == self.agcu_defect_gen_string  # __str__()
        assert (  # __repr__()
            repr(agcu_defect_gen)
            == self.agcu_defect_gen_string
            + "\n---------------------------------------------------------\n"
            + self.agcu_defect_gen_info
        )

        # explicitly test defect entry attributes
        assert (
            agcu_defect_gen.defect_entries["Cu_i_C3v_Cu1.56Ag1.56Cu2.99b_+1"].defect.defect_type
            == DefectType.Interstitial
        )
        assert agcu_defect_gen.defect_entries["Cu_i_C3v_Cu1.56Ag1.56Cu2.99b_+1"].wyckoff == "6c"
        assert agcu_defect_gen.defect_entries["Cu_i_C3v_Cu1.56Ag1.56Cu2.99b_+1"].defect.multiplicity == 2
        sc_frac_coords = np.array(
            [0.4375, 0.3125, 0.4375] if generate_supercell else [0.625, 0.625, 0.125]
        )
        assert np.allclose(
            agcu_defect_gen.defect_entries["Cu_i_C3v_Cu1.56Ag1.56Cu2.99b_+1"].sc_defect_frac_coords,
            sc_frac_coords,  # closest to [0.5, 0.5, 0.5]
            rtol=1e-2,
        )
        assert (
            agcu_defect_gen.defect_entries[
                "Cu_i_C3v_Cu1.56Ag1.56Cu2.99b_+1"
            ].defect_supercell_site.specie.symbol
            == "Cu"
        )
        assert np.allclose(
            agcu_defect_gen.defect_entries["Cu_i_C3v_Cu1.56Ag1.56Cu2.99b_+1"].conv_cell_frac_coords,
            np.array([0.0, 0.0, 0.375]),
            rtol=1e-2,
        )
        assert np.allclose(
            agcu_defect_gen.defect_entries["Cu_i_C3v_Cu1.56Ag1.56Cu2.99b_+1"].defect.site.frac_coords,
            np.array([0.375, 0.375, 0.375]),
            rtol=1e-2,
        )

        assert agcu_defect_gen.defect_entries["Ag_Cu_-1"].defect.name == "Ag_Cu"
        assert agcu_defect_gen.defect_entries["Ag_Cu_-1"].defect.oxi_state == 0
        assert agcu_defect_gen.defect_entries["Ag_Cu_-1"].defect.multiplicity == 1
        assert agcu_defect_gen.defect_entries["Ag_Cu_-1"].wyckoff == "3a"
        assert agcu_defect_gen.defect_entries["Ag_Cu_-1"].defect.defect_type == DefectType.Substitution

        assert np.allclose(
            agcu_defect_gen.defect_entries["Ag_Cu_-1"].conv_cell_frac_coords,
            np.array([0.0, 0.0, 0.0]),
            atol=1e-3,
        )
        sc_frac_coords = np.array([0.5, 0.5, 0.5] if generate_supercell else [0.5, 0.5, 0.0])
        assert np.allclose(
            agcu_defect_gen.defect_entries["Ag_Cu_-1"].sc_defect_frac_coords,
            sc_frac_coords,  # closest to middle of supercell
            atol=1e-4,
        )
        assert np.allclose(
            agcu_defect_gen.defect_entries["Ag_Cu_-1"].defect.site.frac_coords,
            np.array([0.0, 0.0, 0.0]),
            atol=1e-3,
        )

    def test_agcu(self):
        # test initialising with an intermetallic (where pymatgen oxidation state guessing fails)
        agcu_defect_gen, output = self._generate_and_test_no_warnings(self.agcu)

        assert self.agcu_defect_gen_info in output

        self.agcu_defect_gen_check(agcu_defect_gen)

        agcu_defect_gen.to_json(f"{data_dir}/agcu_defect_gen.json")  # for testing in test_vasp.py

    def test_agcu_no_generate_supercell(self):
        # test high-symmetry intermetallic with generate_supercell = False
        agcu_defect_gen, output = self._generate_and_test_no_warnings(
            self.agcu, min_image_distance=5.11, generate_supercell=False
        )

        assert self.agcu_defect_gen_info in output

        self._save_defect_gen_jsons(agcu_defect_gen)
        self.agcu_defect_gen_check(agcu_defect_gen, generate_supercell=False)
        self._load_and_test_defect_gen_jsons(agcu_defect_gen)

    def cd_i_CdTe_supercell_defect_gen_check(self, cd_i_defect_gen):
        self._general_defect_gen_check(cd_i_defect_gen)
        assert any(  # host symmetry-breaking beyond the local analysis radius (pre-existing Cd_i) detected
            entry.calculation_metadata.get("host symmetry breaking beyond local radius")
            for entry in cd_i_defect_gen.defect_entries.values()
        )
        assert self.cd_i_CdTe_supercell_defect_gen_info in cd_i_defect_gen._defect_generator_info()
        assert cd_i_defect_gen._BilbaoCS_conv_cell_vector_mapping == [0, 1, 2]
        # test attributes:
        assert not StructureMatcher_scan_stol(cd_i_defect_gen.primitive_structure, self.prim_cdte, "fit")
        assert not StructureMatcher_scan_stol(
            cd_i_defect_gen.primitive_structure,
            self.CdTe_bulk_supercell,
            "fit",
        )
        assert np.allclose(cd_i_defect_gen.supercell_matrix, np.eye(3), atol=1e-3)
        assert np.isclose(cd_i_defect_gen.min_image_distance, 13.88, atol=0.01)

        # explicitly test defects
        assert len(cd_i_defect_gen.defects) == 3  # vacancies, substitutions, interstitials
        assert len(cd_i_defect_gen.defects["vacancies"]) == 21
        assert len(cd_i_defect_gen.defects["substitutions"]) == 21
        assert len(cd_i_defect_gen.defects["interstitials"]) == 86

        # explicitly test some relevant defect attributes
        assert cd_i_defect_gen.defects["vacancies"][1].name == "v_Cd"
        assert cd_i_defect_gen.defects["vacancies"][1].oxi_state == 0  # pmg fails oxi guessing with
        # defective supercell
        assert cd_i_defect_gen.defects["vacancies"][1].multiplicity == 6
        assert np.allclose(
            cd_i_defect_gen.defects["vacancies"][1].site.frac_coords,
            np.array([0.66667, 0.33333, 0.0]),
            atol=1e-3,
        )
        assert (
            len(cd_i_defect_gen.defects["vacancies"][1].equiv_conv_cell_frac_coords) == 18
        )  # 3x conv cell

        # explicitly test defect entries
        assert len(cd_i_defect_gen.defect_entries) == 610

        # explicitly test defect entry attributes
        assert (
            cd_i_defect_gen.defect_entries["Te_i_Cs_Cd2.83Te3.27Cd5.42e_0"].defect.defect_type
            == DefectType.Interstitial
        )
        assert cd_i_defect_gen.defect_entries["Te_i_Cs_Cd2.83Te3.27Cd5.42e_0"].wyckoff == "9b"
        assert cd_i_defect_gen.defect_entries["Te_i_Cs_Cd2.83Te3.27Cd5.42e_0"].defect.multiplicity == 3
        for frac_coords in [
            cd_i_defect_gen.defect_entries["Te_i_Cs_Cd2.83Te3.27Cd5.42e_0"].sc_defect_frac_coords,
            cd_i_defect_gen.defect_entries["Te_i_Cs_Cd2.83Te3.27Cd5.42e_0"].defect.site.frac_coords,
        ]:  # closest to [0.5, 0.5, 0.5]
            assert np.allclose(frac_coords, np.array([0.25, 0.25, 0.583333]), rtol=1e-2)
        assert (
            cd_i_defect_gen.defect_entries[
                "Te_i_Cs_Cd2.83Te3.27Cd5.42e_0"
            ].defect_supercell_site.specie.symbol
            == "Te"
        )
        assert np.allclose(
            cd_i_defect_gen.defect_entries["Te_i_Cs_Cd2.83Te3.27Cd5.42e_0"].conv_cell_frac_coords,
            np.array([0.111, 0.5555, 0.3055]),
            rtol=1e-2,
        )

        assert cd_i_defect_gen.defect_entries["Cd_Te_Cs_Cd2.71_-1"].defect.name == "Cd_Te"
        assert cd_i_defect_gen.defect_entries["Cd_Te_Cs_Cd2.71_-1"].defect.oxi_state == 0
        assert cd_i_defect_gen.defect_entries["Cd_Te_Cs_Cd2.71_-1"].defect.multiplicity == 3
        assert cd_i_defect_gen.defect_entries["Cd_Te_Cs_Cd2.71_-1"].wyckoff == "9b"
        assert (
            cd_i_defect_gen.defect_entries["Cd_Te_Cs_Cd2.71_-1"].defect.defect_type
            == DefectType.Substitution
        )

        assert np.allclose(
            cd_i_defect_gen.defect_entries["Cd_Te_Cs_Cd2.71_-1"].conv_cell_frac_coords,
            np.array([0.111, 0.2223, 0.4723]),
            atol=1e-3,
        )
        for frac_coords in [
            cd_i_defect_gen.defect_entries["Cd_Te_Cs_Cd2.71_-1"].sc_defect_frac_coords,
            cd_i_defect_gen.defect_entries["Cd_Te_Cs_Cd2.71_-1"].defect.site.frac_coords,
        ]:  # closest to [0.5, 0.5, 0.5]
            assert np.allclose(
                frac_coords, np.array([0.416667, 0.416667, 0.75]), atol=1e-3
            ) or np.allclose(frac_coords, np.array([0.75, 0.416667, 0.416667]), atol=1e-3)

    @pytest.mark.skipif(not _run_heavy_tests(), reason="Skipping heavy test")
    def test_supercell_w_defect_cd_i_CdTe(self):
        # test inputting a defective supercell
        CdTe_defect_gen = DefectsGenerator(self.prim_cdte)

        cd_i_defect_gen, output = self._generate_and_test_no_warnings(
            CdTe_defect_gen["Cd_i_C3v_0"].sc_entry.structure,
        )

        assert self.cd_i_CdTe_supercell_defect_gen_info in output
        self.cd_i_CdTe_supercell_defect_gen_check(cd_i_defect_gen)
        assert np.allclose(  # primitive cell of defect supercell here is same as previous bulk supercell
            cd_i_defect_gen.primitive_structure.lattice.matrix,
            (CdTe_defect_gen.primitive_structure * 3).lattice.matrix,
        )

        self._save_defect_gen_jsons(cd_i_defect_gen, heavy=True)
        self._load_and_test_defect_gen_jsons(cd_i_defect_gen, heavy=True)

        # save reduced defect gen to json
        reduced_cd_i_defect_gen = self._reduce_to_one_defect_each(cd_i_defect_gen)

        reduced_cd_i_defect_gen.to_json(
            f"{data_dir}/cd_i_supercell_defect_gen.json"
        )  # for testing in test_vasp.py

        # don't need to test generate_supercell = False with this one. Already takes long enough as is,
        # and we've tested the handling of input >10 Å supercells in CdTe tests above

    @pytest.mark.skipif(not _run_heavy_tests(), reason="Skipping heavy test")
    def test_supercell_w_substitution_N_doped_diamond(self):
        # test inputting a large (216-atom) N_C diamond supercell as input, to check oxi_state handling
        # and skipping of interstitial generation:
        N_diamond_defect_gen, output, w = self._generate_and_test_no_warnings(
            self.N_doped_diamond_supercell, interstitial_gen_kwargs=False, return_warnings=True
        )
        assert len(w) == 1
        assert _falling_back_to_common_oxi_states_warning in str(w[-1].message)
        assert N_diamond_defect_gen.interstitial_gen_kwargs is False  # check attribute set
        assert self.N_diamond_defect_gen_info in output
        assert "_i_" not in output  # no interstitials generated

        self._general_defect_gen_check(N_diamond_defect_gen)
        assert any(  # host symmetry-breaking beyond the local analysis radius (pre-existing N_C) detected
            entry.calculation_metadata.get("host symmetry breaking beyond local radius")
            for entry in N_diamond_defect_gen.defect_entries.values()
        )

        # save reduced defect gen to json
        reduced_N_diamond_defect_gen = self._reduce_to_one_defect_each(N_diamond_defect_gen)

        reduced_N_diamond_defect_gen.to_json(
            f"{data_dir}/N_diamond_defect_gen.json"
        )  # test in test_vasp.py

    @pytest.mark.skipif(not _run_heavy_tests(), reason="Skipping heavy test")
    def test_v_Ga_complex_supercell_mixed_oxi_states(self):
        # test generating (complex) defects in a defect supercell
        # notably, due to (guessed) mixed oxidation / valence states, this previously duplicated O_i
        # defects, but fixed now -- tested here
        complex_defect_gen, _output = self._generate_and_test_no_warnings(
            self.Ga2O3_R3c_v_Ga_defect_supercell
        )
        assert complex_defect_gen._element_list == ["Ga", "O"]  # only one O
        assert complex_defect_gen.bulk_supercell.composition.as_dict() == {
            "Ga3+": 47.0,
            "O-": 3.0,
            "O2-": 69.0,
        }
        assert len([i for i in complex_defect_gen if "Ga_i" in i and i.endswith("_0")]) == len(
            [i for i in complex_defect_gen if "O_i" in i and i.endswith("_0")]
        )
        self._general_defect_gen_check(complex_defect_gen)

    def compare_doped_charges(self, tld_stable_charges, defect_gen):
        """
        Compare the charges of the generated defects to the expected charges.
        """
        false_positives = {}
        false_negatives = {}
        hits = {}
        for defect, charge_list in tld_stable_charges.items():
            generated_defect_charges = {
                defect_gen.defect_entries[defect_entry_name].charge_state
                for defect_entry_name in defect_gen.defect_entries
                if defect_entry_name.startswith(defect)
            }

            false_negatives[defect] = set(charge_list) - generated_defect_charges
            false_positives[defect] = generated_defect_charges - set(charge_list)
            hits[defect] = set(charge_list) & generated_defect_charges

        return (false_positives, false_negatives, hits)

    def test_charge_state_guessing(self):
        # Charge state guessing obvs already explicitly tested above,
        # but here we test for two representative tricky cases with
        # amphoteric species:

        zn3p2_tld_stable_charges = {  # from Yihuang and Geoffroy's: https://arxiv.org/abs/2306.13583
            "v_Zn": list(range(-2, 0 + 1)),
            "v_P": list(range(-1, +1 + 1)),
            "Zn_i": list(range(+2 + 1)),
            "P_i": list(range(-1, +3 + 1)),
            "Zn_P": list(range(-2, +3 + 1)),  # -2 just below CBM...
            "P_Zn": list(range(-1, +3 + 1)),
        }

        zn3p2_defect_gen, output = self._generate_and_test_no_warnings(self.zn3p2)
        self._general_defect_gen_check(zn3p2_defect_gen)

        false_positives, false_negatives, hits = self.compare_doped_charges(
            zn3p2_tld_stable_charges, zn3p2_defect_gen
        )
        assert sum(len(val) for val in false_positives.values()) == 13
        assert sum(len(val) for val in false_negatives.values()) == 2
        assert sum(len(val) for val in hits.values()) == 23

        sb2se3_tld_stable_charges = {  # from Xinwei's work
            "v_Se": list(range(-2, +2 + 1)),
            "v_Sb": list(range(-3, +1 + 1)),
            "Sb_Se": list(range(-1, +3 + 1)),
            "Se_Sb": list(range(-1, +1 + 1)),
            "Sb_i": list(range(-1, +3 + 1)),
            "Se_i": list(range(+4 + 1)),
        }

        # note Sb2Se3 is a case where the lattice vectors are swapped to match the BCS conv cell definition
        sb2se3_defect_gen, output = self._generate_and_test_no_warnings(self.sb2se3)
        self._general_defect_gen_check(sb2se3_defect_gen)

        false_positives, false_negatives, hits = self.compare_doped_charges(
            sb2se3_tld_stable_charges, sb2se3_defect_gen
        )
        assert sum(len(val) for val in false_positives.values()) == 14
        assert sum(len(val) for val in false_negatives.values()) == 1
        assert sum(len(val) for val in hits.values()) == 27

        # all Sb2Se3 atoms occupy the 4c Wyckoff positions (10.1002/pssb.202000063,
        # 10.1107/S0365110X57000298, https://next-gen.materialsproject.org/materials/mp-2160/), which is
        # incorrectly determined if the pymatgen/spglib lattice vectors aren't swapped to match the BCS
        # convention, so this is a good check:

        assert self.sb2se3_defect_gen_info in output

        # test get_defect_name_from_entry relaxed/unrelaxed warnings:
        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            # suggested check function in `get_defect_name_from_entry`:
            for defect_name, defect_entry in sb2se3_defect_gen.items():
                unrelaxed_name = get_defect_name_from_entry(defect_entry, relaxed=False)
                relaxed_name = get_defect_name_from_entry(defect_entry)
                print(defect_name, unrelaxed_name, relaxed_name)
                assert unrelaxed_name == relaxed_name

        non_ignored_warnings = [  # warning about calculation_metadata with relaxed=True,
            # but no other warnings
            warning
            for warning in w
            if ("`calculation_metadata` attribute is not set") not in str(warning.message)
        ]
        assert not non_ignored_warnings  # diagonal (but non-scalar) expansion matrix, works fine here

    def test_lattice_vector_swapping(self):
        # Already tested above with Sb2Se3, but Ag2Se is also another tricky case so quick test with it too
        # note that this Ag2Se structure is not the groundstate, but just a case where the lattice vectors
        # are not in the standard orientation (spacegroup 17)
        # https://next-gen.materialsproject.org/materials/mp-568889
        ag2se_defect_gen, output = self._generate_and_test_no_warnings(self.ag2se)
        self._general_defect_gen_check(ag2se_defect_gen)

        assert self.ag2se_defect_gen_info in output
        assert ag2se_defect_gen._BilbaoCS_conv_cell_vector_mapping == [1, 0, 2]

    def test_sb2si2te6(self):
        # weird case where the oxidation state guessing with max_sites = -1 gives a different (bad) guess
        # still a tricky case as we have rare Si+3 due to dumbbell formation

        sb2si2te6_defect_gen, output = self._generate_and_test_no_warnings(self.sb2si2te6)

        # different charge states than when max_sites = -1 is used:
        assert (
            self.sb2si2te6_defect_gen_info in output
            or self.sb2si2te6_defect_gen_info.replace("0.347", "0.348") in output
        )

        assert sb2si2te6_defect_gen.structure == self.sb2si2te6
        self._general_defect_gen_check(sb2si2te6_defect_gen)

    def test_charge_state_gen_kwargs(self):
        # test adjusting probability_threshold with ZnS:
        zns_defect_gen, output = self._generate_and_test_no_warnings(
            self.non_diagonal_ZnS, charge_state_gen_kwargs={"probability_threshold": 0.1}
        )
        assert zns_defect_gen.charge_state_gen_kwargs == {"probability_threshold": 0.1}  # check attr

        assert self.zns_defect_gen_info not in output
        for prev_string, new_string in [
            (
                "S_i_C3v          [+2,+1,0,-1,-2]",
                "S_i_C3v          [0,-1,-2]      ",
            ),
            (
                "S_i_Td_S2.35     [+2,+1,0,-1,-2]",
                "S_i_Td_S2.35     [0,-1,-2]      ",
            ),
            (
                "S_i_Td_Zn2.35    [+2,+1,0,-1,-2]",
                "S_i_Td_Zn2.35    [0,-1,-2]      ",
            ),
            (
                "S_Zn             [+2,+1,0,-1,-2,-3,-4]",
                "S_Zn             [0,-1,-2,-3,-4]    ",  # reduced column width with less charge states
            ),
        ]:
            assert prev_string not in output
            assert new_string in output

        self.zns_defect_gen_check(zns_defect_gen, check_info=False)

        # test deprecated `padding` kwarg with Sb2Si2Te6; now ignored with a deprecation warning:
        sb2si2te6_defect_gen, output, w = self._generate_and_test_no_warnings(
            self.sb2si2te6, charge_state_gen_kwargs={"padding": 2}, return_warnings=True
        )
        assert len(w) == 1
        assert issubclass(w[-1].category, DeprecationWarning)
        assert "The `padding` option (for vacancy charge state guessing) was removed in doped v4.0" in str(
            w[-1].message
        )  # TODO: Remove (all this) in v4.1
        self._general_defect_gen_check(sb2si2te6_defect_gen)
        assert sb2si2te6_defect_gen.structure == self.sb2si2te6
        assert (  # output unchanged from default, as `padding` is ignored:
            self.sb2si2te6_defect_gen_info in output
            or self.sb2si2te6_defect_gen_info.replace("0.347", "0.348") in output
        )
        assert sb2si2te6_defect_gen.charge_state_gen_kwargs == {}  # `padding` popped from kwargs

    def test_unknown_oxi_states(self):
        """
        Test initialising |DefectsGenerator| with elements that don't have
        tabulated ICSD oxidation states.
        """
        CdTe_defect_gen, _output = self._generate_and_test_no_warnings(self.prim_cdte, extrinsic="Pt")
        # Pt has no tabulated ICSD oxidation states via pymatgen
        self._general_defect_gen_check(CdTe_defect_gen)

        CdTe_defect_gen, _output = self._generate_and_test_no_warnings(self.prim_cdte, extrinsic="Cf")
        self._general_defect_gen_check(CdTe_defect_gen)

        # errors in the oxi state guessing subprocess (here from a dummy species) must still put a result
        # on the queue, otherwise ``queue.get()`` in the parent process hangs forever:
        queue = SimpleQueue()
        na_X = Structure(Lattice.cubic(4), ["Na", DummySpecies("X")], [[0, 0, 0], [0.5, 0.5, 0.5]])
        _guess_and_set_struct_oxi_states_icsd_prob_process(na_X, queue)
        assert queue.get() is False

    def test_agsbte2(self):
        """
        Test generating defects in a disordered supercell of AgSbTe2.

        In particular, test that defect generation doesn't yield unsorted
        structures.
        """
        agsbte2_defect_gen_a, _output = self._generate_and_test_no_warnings(
            self.sqs_agsbte2,
            supercell_gen_kwargs={"min_atoms": 40},  # 48 atoms in input cell
        )
        agsbte2_defect_gen_b, _output = self._generate_and_test_no_warnings(
            self.sqs_agsbte2, generate_supercell=False
        )
        # same output regardless of `generate_supercell` because input supercell satisfies constraints
        with pytest.raises(AssertionError):
            _compare_attributes(agsbte2_defect_gen_a, agsbte2_defect_gen_b)
        # adjust only differences to make equal:
        agsbte2_defect_gen_a.generate_supercell = False
        agsbte2_defect_gen_b.supercell_gen_kwargs["min_atoms"] = 40
        _compare_attributes(agsbte2_defect_gen_a, agsbte2_defect_gen_b)
        assert np.allclose(
            agsbte2_defect_gen_a.supercell_matrix,
            np.array([[3.0, 0.0, 0.0], [0.0, -1, 0.0], [0.0, 0.0, -1.0]]),
        )
        self._general_defect_gen_check(agsbte2_defect_gen_a)

    def test_mixed_valence_Sn5O6(self):
        """
        Test generating defects in a mixed-valence system.

        ``BVAnalyzer()`` still actually gets the oxidation states wrong here
        (should be ``{"Sn4+":1, "Sn2+":4, "O2-":6}``), but it gets Sn3+ and
        Sn2+, but at least it's closer, and the point of this test is to check
        the ``doped`` functions at least behave as expected with mixed valence
        systems). Note that for determining inequivalent sites for defect
        generation, oxidation states are not considered (as implemented in
        ``pymatgen-analysis-defects``), but the charge states will reflect the
        assigned oxidation states for the corresponding sites.
        """
        # it's a low-symmetry system so don't bother auto-generating supercell, this functionality is
        # sufficiently tested:
        sn5o6_defect_gen, _output = self._generate_and_test_no_warnings(
            self.sn5o6 * 2, generate_supercell=False, min_image_distance=9.70
        )
        self._general_defect_gen_check(sn5o6_defect_gen)

        supercell_with_oxi = self.sn5o6 * 2
        supercell_with_oxi.add_oxidation_state_by_element({"Sn": 4, "O": -2})
        sn5o6_w_oxi_defect_gen, _output = self._generate_and_test_no_warnings(
            supercell_with_oxi, generate_supercell=False, min_image_distance=9.70
        )
        for defect_gen, w_oxi in zip(
            [sn5o6_defect_gen, sn5o6_w_oxi_defect_gen], [False, True], strict=False
        ):
            print(f"Testing Sn5O6 defect_gen with oxi states: {w_oxi}")
            self.Sn5O6_defect_gen_check(defect_gen, manual_oxi=w_oxi)

        # ICSD-probability guessing gives non-integer (mixed-valence average) oxidation states for every
        # guess here, which previously looped forever; now returns ``False`` (-> fallbacks):
        for try_without_max_sites in [False, True]:
            assert _guess_and_set_struct_oxi_states_icsd_prob(self.sn5o6, try_without_max_sites) is False

        # mixed-valence ``bulk_oxi_states`` structure which is equivalent to, but not ``==``, the defect
        # host -> oxidation states transferred by site mapping (previously always raised an error):
        from pymatgen.analysis.defects.core import Vacancy as pmg_Vacancy

        shifted_sn5o6 = self.sn5o6.copy()
        shifted_sn5o6.translate_sites(list(range(len(shifted_sn5o6))), [0.01, 0, 0])
        v_O = Vacancy._from_pmg_defect(
            pmg_Vacancy(shifted_sn5o6, shifted_sn5o6[0]),
            bulk_oxi_states=_guess_and_set_struct_oxi_states(self.sn5o6),  # BVAnalyzer: Sn2+ & Sn3+
        )
        assert {str(species) for species in v_O.structure.species} == {"O2-", "Sn2+", "Sn3+"}
        assert v_O.oxi_state == 2

    def Sn5O6_defect_gen_check(self, defect_gen, manual_oxi=False):
        self._general_defect_gen_check(defect_gen)
        if not manual_oxi:
            test_lines = [
                "v_Sn_C1_O2.08              [+1,0,-1,-2]       [0.101,0.497,0.319]  4e",
                "v_Sn_C1_O2.09              [+1,0,-1,-2,-3]    [0.699,0.498,0.150]  4e",
                "v_Sn_Ci                    [+1,0,-1,-2,-3]    [0.500,0.500,0.500]  2b",
                "v_O_C1_Sn2.08Sn2.11O2.62   [+2,+1,0,-1]       [0.559,0.302,0.208]  4e",
                "v_O_C1_Sn2.08Sn2.11Sn2.14  [+2,+1,0,-1]       [0.045,0.822,0.130]  4e",
                "v_O_C1_Sn2.09              [+2,+1,0,-1]       [0.358,0.177,0.039]  4e",
                "Sn_i_C1_Sn2.33O2.33O2.39b   [+4,+3,+2,+1,0]    [0.273,0.540,0.248]  4e",
                "O_i_C1_O1.83Sn1.99Sn2.09a   [0,-1,-2]          [0.433,0.180,0.295]  4e",
            ]
            assert set(defect_gen._bulk_oxi_states.composition.elements) == {
                Species("Sn3+"),
                Species("Sn2+"),
                Species("O2-"),
            }

        else:
            test_lines = [
                "v_Sn_C1_O2.08              [+1,0,-1,-2,-3,-4]  [0.101,0.497,0.319]  4e",
                "v_Sn_C1_O2.09              [+1,0,-1,-2,-3,-4]  [0.699,0.498,0.150]  4e",
                "v_Sn_Ci                    [+1,0,-1,-2,-3,-4]  [0.500,0.500,0.500]  2b",
                "v_O_C1_Sn2.08Sn2.11O2.62   [+2,+1,0,-1]        [0.559,0.302,0.208]  4e",
                "v_O_C1_Sn2.08Sn2.11Sn2.14  [+2,+1,0,-1]        [0.045,0.822,0.130]  4e",
                "v_O_C1_Sn2.09              [+2,+1,0,-1]        [0.358,0.177,0.039]  4e",
            ]
            assert set(defect_gen._bulk_oxi_states.composition.elements) == {
                Species("Sn4+"),
                Species("O2-"),
            }

        for test_line in test_lines:
            assert test_line in defect_gen._defect_generator_info()

        # no Sn_Sn defects, with SK pymatgen-analysis-defects PR #210:
        assert "Sn_Sn" not in defect_gen._defect_generator_info()

    def test_liga5o8(self):
        """
        Test generating defects in LiGa5O8 (original material which inspired
        re-examination of supercell generation algorithms).

        LiGa5O8 is P4_332 which has a cubic unit cell (both primitive and
        conventional, with side lengths of 8.21 Å). Previous approaches yield a
        defect supercell size of 448 atoms, but actually a root 2 supercell
        expansion with only 112 atoms and a min periodic image distance > 10 Å
        is possible.
        """
        liga5o8_defect_gen, _output = self._generate_and_test_no_warnings(self.liga5o8)
        self._general_defect_gen_check(liga5o8_defect_gen)

        assert len(liga5o8_defect_gen.bulk_supercell) == 112
        assert np.isclose(liga5o8_defect_gen.min_image_distance, 11.6165, atol=0.01)

    def test_liga5o8_supercell_input(self):
        """
        Test generating defects in LiGa5O8 with an input supercell.

        With previous code, using this input supercell with
        ``generate_supercell = False`` would yield an equivalent but different
        supercell definition (different origin point of atomic coordinates),
        which is undesirable. Updated code gives exact same supercell for
        bulk/defect supercells.
        """
        liga5o8_defect_gen, _output = self._generate_and_test_no_warnings(
            self.liga5o8 * 3, generate_supercell=False, interstitial_gen_kwargs=False
        )
        self._general_defect_gen_check(liga5o8_defect_gen)  # tests generate_supercell=False behaviour

    def test_Se_supercell_input(self):
        """
        Test generating defects in t-Se with an input supercell.

        With previous code, using this input supercell with
        ``generate_supercell = False`` would yield an equivalent but different
        supercell definition (different origin point of atomic coordinates),
        which is undesirable. Updated code gives exact same supercell for
        bulk/defect supercells.
        """
        se_defect_gen, _output = self._generate_and_test_no_warnings(
            self.se_supercell, generate_supercell=False
        )
        self._general_defect_gen_check(se_defect_gen)  # tests generate_supercell=False behaviour

    def test_translated_supercell_input(self):
        """
        Test inputting a randomly translated structure, which doesn't match any
        simple T*P = S transformation (T = supercell matrix, S = supercell, P =
        typical primitive cell definition), with ``generate_supercell =
        False``.
        """
        for initial_structure, vector in [
            (self.se_supercell, [0.1, 0.2, 0.3]),
            (self.CdTe_bulk_supercell, [-0.7, 0.231, 0.119]),
        ]:
            print(f"Testing translated supercell input for {initial_structure.formula}")
            translated_supercell = initial_structure.copy()
            translated_supercell = translate_structure(translated_supercell, vector)
            defect_gen, _output = self._generate_and_test_no_warnings(
                translated_supercell, generate_supercell=False
            )
            self._general_defect_gen_check(defect_gen)  # tests generate_supercell=False behaviour

    def test_transformed_supercell_input(self):
        """
        Test inputting a randomly transformed structure (``SymmOp``, with &
        without a translation), which doesn't match any simple T*P = S
        transformation (T = supercell matrix, S = supercell, P = typical
        primitive cell definition), with ``generate_supercell = False``.
        """
        from doped.utils.symmetry import apply_symm_op_to_struct

        for initial_structure, vector in [
            (self.se_supercell, [0.1, 0.2, 0.3]),
            (self.CdTe_bulk_supercell, [-0.7, 0.231, 0.119]),
        ]:
            for translation in [True, False]:
                sga = SpacegroupAnalyzer(initial_structure)
                print(f"Initial space group info: {initial_structure.get_space_group_info()}")
                symm_ops = sga.get_symmetry_operations(cartesian=False)  # default option
                for symm_op in random.sample(symm_ops, 5):
                    print(
                        f"Testing transformed supercell input for {initial_structure.formula}, "
                        f"with SymmOp: {symm_op}\nWith translation: {translation}"
                    )
                    symm_opped_struct = apply_symm_op_to_struct(
                        symm_op, initial_structure, fractional=True
                    )
                    print(f"Space group info after SymmOp: {symm_opped_struct.get_space_group_info()}")
                    if translation:
                        symm_opped_struct = translate_structure(symm_opped_struct, vector)
                        print(
                            f"Space group info after translation: "
                            f"{symm_opped_struct.get_space_group_info()}"
                        )

                    defect_gen, _output = self._generate_and_test_no_warnings(
                        symm_opped_struct, generate_supercell=False
                    )
                    self._general_defect_gen_check(defect_gen)  # tests generate_supercell=False behaviour

    def test_Si_D_extrinsic(self):
        """
        Test initialising |DefectsGenerator| with "D" (deuterium) as an
        extrinsic species.

        Previously failed as "D" gets renamed to "H" by `pymatgen` under the
        hood, and so wasn't present in `element_list`.
        """
        Si_defect_gen, _output = self._generate_and_test_no_warnings(self.conv_si, extrinsic="D")
        self._general_defect_gen_check(Si_defect_gen)
        assert {name.rsplit("_", 1)[0] for name in Si_defect_gen.defect_entries} == {
            "v_Si",
            "Si_i_D3d",
            "Si_i_Td",
            "D_Si",
            "D_i_D3d_Si1.18",
            "D_i_D3d_Si2.26",
            "D_i_Td",
        }  # including the bond-centre D_i site, as for H
        assert all(
            name.startswith(entry.defect.name) for name, entry in Si_defect_gen.defect_entries.items()
        )
        # D uses its own chemical potential if given, else that of H:
        D_Si = Si_defect_gen["D_Si_0"]
        assert np.isclose(D_Si._get_chempot_term({"Si": -5, "H": -3}), -2)  # μ_Si - μ_D
        assert np.isclose(D_Si._get_chempot_term({"Si": -5, "H": -3, "D": -3.2}), -1.8)
        assert sorted(["T", "D", "H"], key=_element_sort_func) == ["H", "D", "T"]  # deterministic order
        self._save_defect_gen_jsons(Si_defect_gen)
        self._load_and_test_defect_gen_jsons(Si_defect_gen)

        # test DefectsSet initialisation also fine:
        DefectsSet(Si_defect_gen)

        # substitution_elements matches elements exactly, not as name prefixes (T vs Te):
        CdTe_defect_gen, _output = self._generate_and_test_no_warnings(
            self.prim_cdte,
            extrinsic="T",
            substitution_elements=["T"],
            vacancy_elements=[],
            interstitial_gen_kwargs=False,
        )
        assert {name.rsplit("_", 1)[0] for name in CdTe_defect_gen.defect_entries} == {"T_Cd", "T_Te"}

        # host named isotopes are treated as their parent element, with a warning (as pymatgen only
        # partially keeps them, which would otherwise give a mix of D and H defects, e.g. v_D & H_Li):
        lid = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.07), ["Li", "D"], [[0, 0, 0], [0.5] * 3])
        LiD_defect_gen, _stdout, w = _run_func_and_capture_stdout_warnings(DefectsGenerator, lid)
        assert any("Named isotopes ['D'] in the host structure" in str(warning.message) for warning in w)
        assert {name.rsplit("_", 1)[0] for name in LiD_defect_gen.defect_entries} == {
            "v_Li",
            "v_H",
            "Li_H",
            "H_Li",
            "Li_i_Td",
            "H_i_Td",
        }

    def test_input_structure_site_properties(self):
        r"""
        Test |DefectsGenerator| with input structures with site properties,
        such as ``ASE`` ``Atoms`` read from a ``VASP`` ``CONTCAR`` (which has a
        velocities block, so ``ASE`` sets ``momenta``, which ``pymatgen``
        converts to ``momenta`` / ``velocities`` site properties), or with
        ``tags`` or ``selective_dynamics``.

        Site properties other than ``magmom`` are removed, as previously they
        were carried through to all generated structures, with ``None`` values
        for new defect sites, giving malformed ``POSCAR``\s and errors when
        rattling substitution & interstitial supercells (``to_ase_atoms``).
        """
        from ase.io import read

        atoms = read(f"{EXAMPLE_DIR}/MgO/Bulk_relax/CONTCAR")
        assert atoms.has("momenta")  # from CONTCAR velocities block
        atoms.set_tags([1, 2])
        structure = Structure.from_ase_atoms(atoms)  # with ``tags`` & ``velocities``/``momenta``
        sd_magmom_structure = Structure.from_file(f"{EXAMPLE_DIR}/MgO/Bulk_relax/CONTCAR")
        sd_magmom_structure.add_site_property("selective_dynamics", [[True, True, False], [True] * 3])
        sd_magmom_structure.add_site_property("magmom", [1.0, 0.0])
        defect_names = ["Mg_O_0", "Mg_i_Td_0", "v_Mg_0"]  # new-site substitution/interstitial, & vacancy

        for structure_input in [atoms, structure, sd_magmom_structure]:
            input_site_props = set(getattr(structure_input, "site_properties", {}))
            mgo_defect_gen, _output = self._generate_and_test_no_warnings(structure_input)
            for struct in [
                mgo_defect_gen.structure,
                mgo_defect_gen.primitive_structure,
                mgo_defect_gen.bulk_supercell,
                *(entry.defect_supercell for entry in mgo_defect_gen.values()),
            ]:
                assert not set(struct.site_properties) - {"magmom"}
            assert set(getattr(structure_input, "site_properties", {})) == input_site_props  # unchanged
            if structure_input is sd_magmom_structure:
                assert "magmom" in mgo_defect_gen.bulk_supercell.site_properties  # retained

            with tempfile.TemporaryDirectory() as tmp_dir:  # write rattled POSCARs:
                DefectsSet({name: mgo_defect_gen[name] for name in defect_names}).write_files(
                    output_path=tmp_dir, positions=True
                )
                poscar_paths = [
                    os.path.join(dirpath, "POSCAR")
                    for dirpath, _dirnames, filenames in os.walk(tmp_dir)
                    if "POSCAR" in filenames
                ]
                assert all(
                    any(f"{os.sep}{name}{os.sep}" in path for path in poscar_paths)
                    for name in defect_names
                )
                assert any("_bulk" in path for path in poscar_paths)
                for path in poscar_paths:
                    with open(path, encoding="utf-8") as f:
                        poscar_lines = f.read().splitlines()
                    num_sites = sum(int(i) for i in poscar_lines[6].split())
                    assert len(poscar_lines) == 8 + num_sites  # no selective dynamics or velocities

    def test_P1_sanity_check(self):
        """
        Test sanity check print message if detected symmetry is P1.
        """
        from shakenbreak.distortions import rattle

        rattled_struc = rattle(self.prim_cdte, 0.25)
        _defect_gen, output = self._generate_and_test_no_warnings(rattled_struc)
        assert "Note that the detected symmetry of the input structure is P1" in output

    def test_cspbcl3_no_generate_supercell(self):
        """
        Test the created supercell, primitive structure and rotation matrix for
        a CsPbCl3 supercell input with ``generate_supercell=False``.

        Previously gave a rotated supercell (but same lattice definition, just
        rotated octahedra) due to falsely mis-matched integer transformation
        matrices (and using ``find_mapping`` rather than
        ``find_all_mappings``), but now fixed.
        """
        defect_gen, _output = self._generate_and_test_no_warnings(
            self.cspbcl3_supercell, generate_supercell=False
        )
        self._general_defect_gen_check(defect_gen)

        assert np.allclose(defect_gen.supercell_matrix, np.eye(3) * 3)
        assert np.allclose(
            defect_gen.bulk_supercell.lattice.matrix, self.cspbcl3_supercell.lattice.matrix, atol=1e-4
        )
        assert {tuple(i) for i in np.round(defect_gen.bulk_supercell.frac_coords, 4)} == {
            tuple(i) for i in np.round(self.cspbcl3_supercell.frac_coords, 4)
        }
        assert np.allclose(defect_gen._T, np.eye(3))
        assert np.allclose(defect_gen.primitive_structure.lattice.matrix, np.eye(3) * 5.69313, atol=1e-4)

    def test_unrecognised_gen_kwargs(self):
        """
        Test using unrecognised kwargs (previously wouldn't be caught for
        ``supercell_gen_kwargs``).
        """
        with pytest.raises(TypeError) as exc:
            DefectsGenerator(self.prim_cdte, supercell_gen_kwargs={"unrecognised_kwarg": 1})

        assert (
            "get_ideal_supercell_matrix() got an unexpected keyword argument 'unrecognised_kwarg'"
            in str(exc.value)
        )

        with pytest.raises(TypeError) as exc:
            DefectsGenerator(self.prim_cdte, interstitial_gen_kwargs={"unrecognised_kwarg": 1})

        assert "get_interstitial_sites() got an unexpected keyword argument 'unrecognised_kwarg'" in str(
            exc.value
        )

        with pytest.raises(TypeError) as exc:
            DefectsGenerator(self.prim_cdte, charge_state_gen_kwargs={"unrecognised_kwarg": 1})

        assert (
            "guess_defect_charge_states() got an unexpected keyword argument 'unrecognised_kwarg'"
            in str(exc.value)
        )

    def test_no_gen_supercell_reorientation_Cmcm(self):
        """
        Test inputting a Cmcm supercell with ``generate_supercell=False``.

        Previously had a minor issue where this could give an output
        bulk supercell with overlapping sites (due to a reordering of the
        transformation matrices). Now fixed, and also safeguarded in
        ``get_site_mappings`` to prevent duplicate site matches.
        """
        defect_gen, _output = self._generate_and_test_no_warnings(
            self.navcdo4_supercell, interstitial_gen_kwargs=False, generate_supercell=False
        )
        self._general_defect_gen_check(defect_gen)
        assert min_dist(defect_gen.bulk_supercell) > 1
        assert np.isclose(min_dist(defect_gen.bulk_supercell), min_dist(self.navcdo4_supercell), atol=1e-3)

    def test_auto_symprec_adjust(self):
        """
        Test automatic adjustment of default ``symprec`` and accompanying
        warning for rare cases where ``spglib`` symmetry determination fails
        with default ``symprec`` settings.

        e.g. odd case is CoH12(BrO3)2 where ``SpacegroupAnalyzer``
        initialisation and symmetry dataset output proceeds without error, but
        then ``sga._get_symmetry()`` (used in various methods such as
        ``sga.get_primitive_standard_structure()``) fails with the same
        ``symprec``. Code in ``doped.utils.symmetry.get_sga`` now catches and
        handles this.
        """
        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            os.environ["USE_MAGNETIC_SYMMETRY"] = "1"  # use magnetic symmetry
            defect_gen = DefectsGenerator(self.coh12_bro3_2)

        _print_warning_info(w)
        self._general_defect_gen_check(defect_gen)
        assert (
            "Symmetry determination failed for the input symprec value of 0.01, but succeeded with "
            "symprec = 0.1, which will be used for symmetry determination functions here."
        ) in str(w[-1].message)

        del os.environ["USE_MAGNETIC_SYMMETRY"]  # use default, no magnetic symmetry
        with warnings.catch_warnings(record=True) as w:
            warnings.resetwarnings()
            defect_gen = DefectsGenerator(self.coh12_bro3_2)

        self._general_defect_gen_check(defect_gen)
        _print_warning_info(w)
        assert not w  # no warnings with default (ignoring magnetic symmetry)

    def test_gen_spaced_structure(self):
        """
        Test defect generation in an odd structure where the minimum
        interatomic distance is very large (15 Å here).

        Originally this failed due to code in
        ``get_neighbour_distances_and_symbols`` assuming interatomic distances
        < 5 Å. Fixed when this issue was flagged when generating defects for
        all structures in the Materials Project in
        https://arxiv.org/abs/2412.19330; then accidentally reverted... Now
        fixed again and tested.
        """
        spaced_struct = Structure(lattice=np.eye(3) * 15, species=["Sb"], coords=[[0, 0, 0]])

        defect_gen, _output = self._generate_and_test_no_warnings(spaced_struct)
        self._general_defect_gen_check(defect_gen)

    def test_adsorbate_interstitial_generation_in_low_dimensional_structures(self):
        """
        Test that the default interstitial generation algorithm now also
        generates adsorbate interstitials in low-dimensional structures (e.g.
        2D or 1D materials).
        """
        Te_layer_struct = Structure.from_file(f"{data_dir}/Te_Layer_POSCAR")
        defect_gen, output = self._generate_and_test_no_warnings(
            Te_layer_struct * [4, 4, 1], generate_supercell=False, interstitial_elements=["Na"]
        )
        self._general_defect_gen_check(defect_gen)

        for i in [  # includes adsorbate sites now
            "Na_i_C2h         [+1,0]             [0.000,0.500,0.500]  1f",  # normal int site
            "Na_i_Cs_Te14.22  [+1,0]             [0.345,0.500,0.004]  2n",  # normal int site
            "Na_i_Cs_Te2.00   [+1,0]             [0.155,0.000,0.603]  2m",  # adsorbate site
            "Na_i_Cs_Te2.89   [+1,0]             [0.155,0.500,0.603]  2n",  # int/adsorbate site
            "Na_i_Cs_Te3.20   [+1,0]             [0.345,0.500,0.397]  2n",  # adsorbate site
            "Na_i_Cs_Te3.40   [+1,0]             [0.345,0.000,0.397]  2m",  # adsorbate site
            "Na_i_Cs_Te5.75   [+1,0]             [0.345,0.500,0.310]  2n",  # normal int site
        ]:
            print(i)
            assert i in output

        cdte_slab = SlabGenerator(
            self.prim_cdte,
            (1, 0, 0),
            min_slab_size=10,
            min_vacuum_size=10,
            max_normal_search=5,
            center_slab=True,
        ).get_slab()
        defect_gen, output = self._generate_and_test_no_warnings(cdte_slab, interstitial_elements=["Na"])
        self._general_defect_gen_check(defect_gen)

        for i in [  # includes adsorbate sites now -- these have been manually checked
            # the Wyckoff letters distinguish the three distinct C3v axes of this P3m1 slab cell:
            # 1a = (0,0,z), 1b = (1/3,2/3,z), 1c = (2/3,1/3,z)
            "Na_i_C3v_Cd2.71Te2.71Cd4.25a  [+1,0]             [0.000,0.000,0.501]  1a",
            "Na_i_C3v_Cd2.71Te2.71Cd4.25b  [+1,0]             [0.667,0.333,0.335]  1c",
            "Na_i_C3v_Cd2.71Te2.71Cd4.25c  [+1,0]             [0.333,0.667,0.668]  1b",
            "Na_i_C3v_Cd2.83Te3.27Cd5.42a  [+1,0]             [0.000,0.000,0.564]  1a",
            "Na_i_C3v_Cd2.83Te3.27Cd5.42b  [+1,0]             [0.667,0.333,0.397]  1c",
            "Na_i_C3v_Cd4.25Te4.25Cd6.28a  [+1,0]             [0.333,0.667,0.168]  1b",
            "Na_i_C3v_Cd4.25Te4.25Cd6.28b  [+1,0]             [0.667,0.333,0.835]  1c",
            "Na_i_C3v_Cd7.57Te7.57Cd8.02   [+1,0]             [0.333,0.667,0.001]  1b",
            "Na_i_C3v_Cd7.57Te7.57Te8.02   [+1,0]             [0.667,0.333,0.001]  1c",
            "Na_i_C3v_Te2.00               [+1,0]             [0.000,0.000,0.226]  1a",
            "Na_i_C3v_Te2.83Cd3.27Te5.42a  [+1,0]             [0.000,0.000,0.439]  1a",
            "Na_i_C3v_Te2.83Cd3.27Te5.42b  [+1,0]             [0.333,0.667,0.606]  1b",
            "Na_i_C3v_Te3.34               [+1,0]             [0.667,0.333,0.226]  1c",
            "Na_i_Cs_Cd2.71Te2.71Cd4.25a   [+1,0]             [0.333,0.167,0.418]  3d",
            "Na_i_Cs_Cd2.71Te2.71Cd4.25b   [+1,0]             [0.167,0.333,0.585]  3d",
            "Na_i_Cs_Te3.06                [+1,0]             [0.500,0.500,0.226]  3d",
        ]:
            print(i)
            assert i in output

    def test_include_unique_wyckoffs_interstitial_generation(self):
        """
        Test the inclusion of unique Wyckoff positions in the set of candidate
        interstitial sites, when ``include_unique_wyckoffs`` is set to
        ``True``.
        """
        bcc_fe = Structure(
            lattice=Lattice.cubic(2.86),
            species=["Fe", "Fe"],
            coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
            coords_are_cartesian=False,
        )
        defect_gen, output = self._generate_and_test_no_warnings(
            bcc_fe,
            generate_supercell=False,
            interstitial_elements=["H"],
            substitution_elements=[],
            vacancy_elements=[],
            neutral_only=True,
            min_image_distance=2.86,
        )

        bcc_default_voronoi_site = "H_i_D2d          [0]                [0.000,0.250,0.500]  12d"
        bcc_distorted_oct_site = "H_i_D4h          [0]                [0.000,0.000,0.500]  6b"
        bcc_D3d_site = "H_i_D3d          [0]                [0.250,0.250,0.250]  8c"

        # by default, D2d site generated (which relaxes to the stable octahedral site anyway; point of
        # support for our default settings; https://github.com/SMTG-Bham/doped/issues/140), along with the
        # D3d site, which is the nearest-neighbour bond centre (included by default for hydrogen), and the
        # (distorted) octahedral D4h site, which is the bond centre of the second-nearest-neighbour Fe-Fe
        # bonds (2.87 Å, 1.15 x the nearest-neighbour bond length; within the default ``bond_tol`` of 0.2):
        assert len(defect_gen.defect_entries) == 3
        assert bcc_default_voronoi_site in output
        assert bcc_D3d_site in output
        assert bcc_distorted_oct_site in output

        # only the D2d site without bond-centre sites:
        defect_gen, output = self._generate_and_test_no_warnings(
            bcc_fe,
            generate_supercell=False,
            interstitial_elements=["H"],
            substitution_elements=[],
            vacancy_elements=[],
            neutral_only=True,
            interstitial_gen_kwargs={"include_bond_centres": False},
            min_image_distance=2.86,
        )
        assert len(defect_gen.defect_entries) == 1
        assert bcc_default_voronoi_site in output

        # test enforcing inclusion of unique Wyckoff positions; canonical distorted octahedral site now
        # included, along with D3d site (not duplicated by the equivalent bond-centre site):
        defect_gen, output = self._generate_and_test_no_warnings(
            bcc_fe,
            generate_supercell=False,
            interstitial_elements=["H"],
            substitution_elements=[],
            vacancy_elements=[],
            neutral_only=True,
            interstitial_gen_kwargs={"include_unique_wyckoffs": True},
            min_image_distance=2.86,
        )

        assert len(defect_gen.defect_entries) == 2
        assert bcc_default_voronoi_site not in output
        assert bcc_distorted_oct_site in output
        assert bcc_D3d_site in output

        # test including unique Wyckoff positions and a tighter symmetry preference distance factor;
        # now D2d site preferred over distorted-octahedral (D4h) site ;
        # distorted-octahedral D4h site has max coordination/symmetry; 1.43 Å distance to host, and is
        # 0.72 Å from the Voronoi site which has max distance-to-host of 1.6 Å (0.17 Å more), and so they
        # are within the clustering range with the default ``clustering_tol`` of 0.8 Å (indeed they relax
        # to the same site as expected), so D2d site only preferred when symm_pref_dist_factor is >= 90%.
        # Bond-centre sites are excluded here, as otherwise the D4h site is re-added as the bond centre of
        # the second-nearest-neighbour Fe-Fe bonds (bond-centre sites being added after site grouping, and
        # so unaffected by ``symm_pref_dist_factor``; giving the same 3 sites as the default case above):
        defect_gen, output = self._generate_and_test_no_warnings(
            bcc_fe,
            generate_supercell=False,
            interstitial_elements=["H"],
            substitution_elements=[],
            vacancy_elements=[],
            neutral_only=True,
            interstitial_gen_kwargs={
                "include_unique_wyckoffs": True,
                "symm_pref_dist_factor": 0.9,
                "include_bond_centres": False,
            },
            min_image_distance=2.86,
        )

        assert len(defect_gen.defect_entries) == 2
        assert bcc_default_voronoi_site in output
        assert bcc_D3d_site in output
        assert bcc_distorted_oct_site not in output

    def test_bond_centre_interstitial_sites(self):
        """
        Test generation of bond-centre interstitial sites, which are included
        by default for hydrogen interstitials.
        """
        prim_si = self.conv_si.get_primitive_structure()
        bond_centre_sites = get_bond_centre_sites(prim_si)
        assert len(bond_centre_sites) == 1  # single Si-Si bond-centre site
        bond_centre_fpos, multiplicity, equiv_fpos = bond_centre_sites[0]
        assert multiplicity == len(equiv_fpos) == 4  # 4 bonds per 2-atom primitive cell
        assert np.allclose(  # midpoint of Si-Si bond:
            prim_si.lattice.get_all_distances(bond_centre_fpos, prim_si.frac_coords), min_dist(prim_si) / 2
        )
        n_voronoi_sites = len(get_interstitial_sites(prim_si, min_dist=0.5))
        assert len(get_interstitial_sites(prim_si, min_dist=0.5, include_bond_centres=True)) == (
            n_voronoi_sites + 1
        )

        # ``bond_tol`` is passed through to ``get_bond_centre_sites``; in Sb2Se3, the default (0.2) also
        # includes the (intra-ribbon) 2.96 Å Sb-Se bond, which is excluded with ``bond_tol=0.1``:
        prim_sb2se3 = Structure.from_file(
            f"{data_dir}/Sb2Se3_bulk_supercell_POSCAR"
        ).get_primitive_structure()
        assert len(get_bond_centre_sites(prim_sb2se3)) == 5
        assert len(get_bond_centre_sites(prim_sb2se3, bond_tol=0.1)) == 4
        assert len(get_interstitial_sites(prim_sb2se3, min_dist=0.5, include_bond_centres=True)) == (
            len(get_interstitial_sites(prim_sb2se3, min_dist=0.5, include_bond_centres=True, bond_tol=0.1))
            + 1
        )

        # included by default for hydrogen in ``DefectsGenerator``, but not for other elements (here Li):
        defect_gen, output = self._generate_and_test_no_warnings(
            self.conv_si,
            extrinsic=["H", "Li"],
            substitution_elements=[],
            vacancy_elements=[],
            neutral_only=True,
        )
        assert "H_i_D3d_Si1.18_0" in defect_gen.defect_entries
        assert output.count("[0.125,0.125,0.125]  16c") == 1  # bond-centre site for H_i only
        assert len(defect_gen.defect_entries) == 3 * n_voronoi_sites + 1  # Si_i, Li_i & H_i (+bond centre)
