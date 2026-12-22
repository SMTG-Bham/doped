"""
Tests for the ``doped.complexes`` module and associated complex
generation/analysis functionality.
"""

import os
import random
import shutil
import unittest
import warnings
from collections import Counter
from itertools import permutations
from typing import ClassVar

import numpy as np
import pytest
from monty.serialization import loadfn
from pymatgen.analysis.molecule_matcher import KabschMatcher
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Molecule, PeriodicSite, Structure
from test_generation import _check_defect_entry
from test_utils import EXAMPLE_DIR

from doped.analysis import defect_from_structures
from doped.complexes import (
    are_equivalent_molecules,
    classify_vacancy_geometry,
    get_all_equiv_complexes,
    get_complex_defect_multiplicity,
    get_split_vacancies,
    get_split_vacancies_by_geometry,
    is_periodic_image,
)
from doped.core import (
    DefectComplex,
    Interstitial,
    Substitution,
    Vacancy,
    _get_oxi_state_modes,
    defect_structure_from_sites,
)
from doped.generation import DefectsGenerator, _get_constituent_charge_states, guess_defect_charge_states
from doped.utils.parsing import get_matching_site
from doped.utils.supercells import _get_unwrapped_complex_frac_coords
from doped.utils.symmetry import (
    get_all_equiv_sites,
    get_primitive_structure,
    get_sga,
    get_spglib_conv_structure,
    group_order_from_schoenflies,
    point_symmetry_from_site,
    point_symmetry_from_structure,
    swap_axes,
)

data_dir = os.path.join(os.path.dirname(__file__), "data")


def if_present_rm(path):
    """
    Remove the file/folder if it exists.
    """
    if os.path.exists(path):
        if os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)


class ComplexDefectGenerationTest(unittest.TestCase):
    def setUp(self):
        self.R3c_Ga2O3 = Structure.from_file(os.path.join(data_dir, "Ga2O3_R3c_POSCAR"))
        self.Ga2O3_defect_gen = DefectsGenerator(self.R3c_Ga2O3, extrinsic="Si")
        self.Ga2O3_candidate_split_vacs = get_split_vacancies(
            self.Ga2O3_defect_gen,
            [
                "Ga",
            ],
        )
        # self.Ga2O3_C3i_split_vac_dict = next(iter(  # TODO
        #     [vac_dict for vac_dict in self.Ga2O3_candidate_split_vacs.values() if
        #      vac_dict["VIV_dist_key"] == '4.63_3.60' and vac_dict["VIV_bond_angle_degrees"] == 73.627]))

    def test_Ga2O3_periodicity_breaking_supercell_multiplicities(self):
        """
        Test that the correct multiplicities of interstitials, vacancies and
        substitutions are returned, despite the periodicity-breaking supercell
        here for R-3c Ga2O3.
        """
        # incorrect symmetrized structure with periodicity-breaking cell:
        bulk_supercell_symm_struct = get_sga(
            self.Ga2O3_defect_gen.bulk_supercell
        ).get_symmetrized_structure()
        assert len(bulk_supercell_symm_struct.equivalent_sites) == 5
        # correct symmetrized structure with primitive cell:
        assert (
            len(
                get_sga(self.Ga2O3_defect_gen.primitive_structure)
                .get_symmetrized_structure()
                .equivalent_sites
            )
            == 2
        )

        # this tests that defect multiplicities are as expected
        conventional_structure, _conv_sga = get_spglib_conv_structure(
            get_sga(self.Ga2O3_defect_gen.primitive_structure.copy().remove_oxidation_states())
        )
        reoriented_conv_structure = swap_axes(
            conventional_structure, self.Ga2O3_defect_gen._BilbaoCS_conv_cell_vector_mapping
        )
        for name, defect_entry in self.Ga2O3_defect_gen.defect_entries.items():
            _check_defect_entry(defect_entry, name, self.Ga2O3_defect_gen, reoriented_conv_structure)

        # check that the wrong result is obtained with the standard pymatgen-analysis-defects approach
        # (using the symmetry of the (periodicity-breaking) supercell), while ``doped`` gives the expected
        # number of equivalent sites in the supercell (primitive cell multiplicity x number of cells):
        bulk_supercell = self.Ga2O3_defect_gen.bulk_supercell
        supercell_over_prim_factor = len(bulk_supercell) / len(self.Ga2O3_defect_gen.primitive_structure)
        for defect_entry_name, multiplicity in [("v_Ga_0", 4), ("Ga_O_0", 6)]:
            defect_entry = self.Ga2O3_defect_gen[defect_entry_name]
            assert defect_entry.defect.multiplicity == multiplicity
            num_equiv_supercell_sites = multiplicity * supercell_over_prim_factor
            assert (
                len(
                    bulk_supercell_symm_struct.find_equivalent_sites(
                        get_matching_site(
                            defect_entry.defect_supercell_site, bulk_supercell, anonymous=True
                        )  # pymatgen-analysis-defects result, incorrect due to periodicity-breaking
                    )
                )
                != num_equiv_supercell_sites
            )
            assert len(defect_entry.equivalent_supercell_sites) == num_equiv_supercell_sites

        for defect_entry_name, multiplicity in [("Ga_i_C1_0", 12), ("Ga_i_C3i_0", 2), ("Ga_i_D3_0", 2)]:
            defect_entry = self.Ga2O3_defect_gen[defect_entry_name]
            assert defect_entry.defect.multiplicity == multiplicity
            assert (
                len(get_all_equiv_sites(defect_entry.defect_supercell_site.frac_coords, bulk_supercell))
                == multiplicity * supercell_over_prim_factor
            )

    def test_Ga2O3_candidate_split_vac_generation(self):
        """
        Test the generation of candidate split vacancies in Ga2O3.
        """
        # candidate (low electrostatic energy) split vacancies, from electrostatic analysis:
        assert list(self.Ga2O3_candidate_split_vacs) == ["Ga"]
        split_vacs_info = self.Ga2O3_candidate_split_vacs["Ga"]
        assert len(split_vacs_info["split_vacancies_electrostatic_energy_dict"]) == 4
        assert split_vacs_info["num_split_vacancies_within_tol"] == 4
        assert split_vacs_info["num_lower_energy_split_vacancies"] == 2
        for key, energy in [
            ("min_split_vac_electrostatic_formation_energy", 67.63),
            ("min_point_vacancy_electrostatic_formation_energy", 89.12),
            ("min_isolated_viv_electrostatic_formation_energy", 156.44),
            ("min_interstitial_electrostatic_formation_energy", -21.80),
        ]:
            assert np.isclose(split_vacs_info[key], energy, atol=0.02)

        # all (inequivalent) candidate split vacancies, from geometry:
        bulk_supercell = self.Ga2O3_defect_gen.bulk_supercell
        candidate_split_vacs = get_split_vacancies_by_geometry(
            bulk_supercell,
            {
                defect_entry.defect_supercell_site
                for defect_entry in self.Ga2O3_defect_gen.defect_entries.values()
                if defect_entry.name.startswith("Ga_i")
            },
        )
        assert len(candidate_split_vacs) == 303
        # number of candidates for each interstitial site; for the general position (C1) site, all 253
        # (= 23C2) pairs of the 23 Ga sites within 5 Å of it are inequivalent:
        assert Counter(
            point_symmetry_from_site(vac_dict["interstitial_site"], bulk_supercell)
            for vac_dict in candidate_split_vacs.values()
        ) == {"C1": 253, "C3i": 22, "D3": 28}
        unique_VIV_distances = {  # unique (unordered) pairs of vacancy-interstitial distances
            tuple(sorted(vac_dict["VIV_distances"].split("_")))
            for vac_dict in candidate_split_vacs.values()
        }
        assert len(unique_VIV_distances) == 232

        unique_VIV_angle_split_vacs = {
            frozenset(
                (
                    round(vac_dict["vacancy_1_interstitial_distance"], 2),
                    round(vac_dict["vacancy_2_interstitial_distance"], 2),
                    round(vac_dict["VIV_bond_angle_degrees"], 1),
                )
            ): vac_dict
            for vac_dict in candidate_split_vacs.values()
        }
        # this is the current de-duplication strategy so should be same length:
        assert len(unique_VIV_angle_split_vacs) == len(candidate_split_vacs)

        # check they are all classified as split vacancies as expected:
        for split_vac_dict in candidate_split_vacs.values():
            structure = defect_structure_from_sites(
                bulk_supercell,
                vacancy_sites=[split_vac_dict["vacancy_1_site"], split_vac_dict["vacancy_2_site"]],
                interstitial_sites=split_vac_dict["interstitial_site"],
            )
            assert classify_vacancy_geometry(structure, bulk_supercell) == "Split Vacancy"

        # and point vacancies as simple vacancies:
        v_Ga_supercell = self.Ga2O3_defect_gen["v_Ga_0"].defect_supercell
        assert classify_vacancy_geometry(v_Ga_supercell, bulk_supercell) == "Simple Vacancy"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # not-a-vacancy warning
            with pytest.raises(ValueError, match="No species is missing from the defect supercell"):
                classify_vacancy_geometry(bulk_supercell, v_Ga_supercell)

    # def test_Ga2O3_defect_structure_from_sites(self):
    #     """
    #     Test the ``defect_structure_from_sites`` function, using R-3c
    #     Ga2O3 as an example case.
    #     """
    #     # TODO
    #     self.Ga2O3_defect_gen

    def test_complex_defect_same_site_warning(self):
        with warnings.catch_warnings(record=True) as w, pytest.raises(ValueError):
            defect_structure_from_sites(
                self.Ga2O3_defect_gen.bulk_supercell,
                vacancy_sites=[self.Ga2O3_defect_gen["v_Ga_-3"].defect_supercell_site],
                substitution_sites=[self.Ga2O3_defect_gen["Si_Ga_+1"].defect_supercell_site],
            )

        assert any(
            "Some input defect sites are less than 0.1" in str(warning.message)  # no Å codepoint issues
            for warning in w
        )

        with warnings.catch_warnings(record=True) as w:
            defect_structure_from_sites(
                self.Ga2O3_defect_gen.bulk_supercell,
                vacancy_sites=[self.Ga2O3_defect_gen["v_Ga_-3"].defect_supercell_site],
                # using one of the equivalent sites here, to avoid placing V_Ga and Si_Ga at same site:
                substitution_sites=[self.Ga2O3_defect_gen["Si_Ga_+1"].equivalent_supercell_sites[0]],
            )

        assert not any(
            "Some input defect sites are less than 0.1" in str(warning.message)  # no Å codepoint issues
            for warning in w
        )

    def test_generate_complex_clusters_Ga2O3(self):
        """
        Test ``DefectsGenerator.generate_complex_clusters``, for nearest-
        neighbour V_Ga + Si_Ga pairs in R-3c Ga2O3.

        Each Ga site (C3 site symmetry, 4 per primitive cell) has one Ga
        neighbour along its C3 axis (2.84 Å) and three off-axis Ga neighbours
        (2.95 Å), giving one C3 complex with multiplicity 4 (= 4 x 1) and one
        C1 complex with multiplicity 12 (= 4 x 3).
        """
        bulk_supercell = self.Ga2O3_defect_gen.bulk_supercell
        self.Ga2O3_defect_gen.generate_complex_clusters(
            ["v_Ga", "Si_Ga"], allow_repeats=False, max_diameter=3.25
        )
        complexes = {  # complex names without charge states
            entry.name.rsplit("_", 1)[0]: entry
            for entry in self.Ga2O3_defect_gen.defect_entries.values()
            if isinstance(entry.defect, DefectComplex)
        }
        expected = {"v_Ga-2.84-Si_Ga-C3": ("C3", 4), "v_Ga-2.95-Si_Ga-C1": ("C1", 12)}
        assert set(complexes) == set(expected)

        host_order = group_order_from_schoenflies("D3d")  # R-3c point group
        for name, (point_group, multiplicity) in expected.items():
            print(f"Checking {name}")
            defect_complex = complexes[name].defect
            assert defect_complex.point_group == point_group
            assert defect_complex.multiplicity == multiplicity
            assert multiplicity * group_order_from_schoenflies(point_group) == host_order  # orbit-stab.

            # parsing the generated complex supercell back gives the same complex:
            parsed_complex = defect_from_structures(
                complexes[name].defect_supercell, bulk_supercell, _parameter_order_warn=False
            )
            assert isinstance(parsed_complex, DefectComplex)
            assert parsed_complex.point_group == point_group
            assert parsed_complex.multiplicity == multiplicity
            # (unrelaxed) point symmetry with a bulk reference; previously gave C1 for the C3 complex, as
            # its Si_Ga site is in a different periodic image to the bulk site, giving the wrong centroid:
            assert (
                point_symmetry_from_structure(complexes[name].defect_supercell, bulk_supercell)
                == point_group
            )

        # an off-axis (2.95 Å) V_Ga + Si_Ga pair, built from the generated point defect sites, gives the
        # same multiplicity with ``get_complex_defect_multiplicity``:
        vacancy_site = self.Ga2O3_defect_gen["v_Ga_-3"].defect_supercell_site
        substitution_site = next(  # selected by distance, so independent of the equivalent site ordering
            site
            for site in self.Ga2O3_defect_gen["Si_Ga_+1"].equivalent_supercell_sites
            if np.isclose(vacancy_site.distance(site), 2.947, atol=1e-2)
        )
        assert (
            get_complex_defect_multiplicity(
                bulk_supercell, vacancy_sites=[vacancy_site], substitution_sites=[substitution_site]
            )
            == 12
        )


class DefectComplexSerialisationTest(unittest.TestCase):
    def test_generated_complexes_json_round_trip(self):
        """
        Test that generated ``DefectComplex`` objects are unchanged by
        (de)serialisation (e.g. unwrapped constituent sites not mapped back to
        the unit cell upon reloading), such that complex generation with a
        reloaded ``DefectsGenerator`` (including one saved with the since-
        removed ``padding`` charge state option) does not fail or duplicate
        previously-generated complexes.
        """
        CdTe_prim = Structure.from_file(os.path.join(EXAMPLE_DIR, "CdTe/relaxed_primitive_POSCAR"))
        defect_gen = DefectsGenerator(CdTe_prim)
        defect_gen.generate_complex_chains(["v_Cd", "Cd_i"], chain_length=3, max_separation=3.0)
        defect_gen.generate_complex_chains(["v_Cd", "v_Te"], chain_length=2, max_separation=3.0)
        complex_entries = {
            name: defect_entry
            for name, defect_entry in defect_gen.defect_entries.items()
            if isinstance(defect_entry.defect, DefectComplex)
        }
        assert len({name.rsplit("_", 1)[0] for name in complex_entries}) == 31  # without charge states

        defect_gen.to_json("test_CdTe_complexes_defect_gen.json.gz")
        try:
            reloaded_defect_gen = DefectsGenerator.from_json("test_CdTe_complexes_defect_gen.json.gz")
        finally:
            if_present_rm("test_CdTe_complexes_defect_gen.json.gz")

        for name, defect_entry in complex_entries.items():
            defect_complex = defect_entry.defect
            reloaded_defect_complex = reloaded_defect_gen.defect_entries[name].defect
            assert reloaded_defect_complex == defect_complex
            for defect, reloaded_defect in zip(
                defect_complex.defects, reloaded_defect_complex.defects, strict=True
            ):
                assert not reloaded_defect.map_to_unit_cell
                assert np.allclose(defect.site.frac_coords, reloaded_defect.site.frac_coords)  # unwrapped

        # re-generating complexes with the reloaded generator does not add duplicates:
        reloaded_defect_gen.generate_complex_chains(["v_Cd", "v_Te"], chain_length=2, max_separation=3.0)
        assert set(reloaded_defect_gen.defect_entries) == set(defect_gen.defect_entries)

        # generators saved with the since-removed ``padding`` charge state generation option:
        defect_gen_dict = defect_gen.as_dict()
        defect_gen_dict["charge_state_gen_kwargs"] = {"padding": 2}
        old_defect_gen = DefectsGenerator.from_dict(defect_gen_dict)
        assert old_defect_gen.charge_state_gen_kwargs == {}
        old_defect_gen.generate_complex_chains(["v_Te", "Te_i"], chain_length=2, max_separation=3.0)
        assert len(old_defect_gen.defect_entries) > len(defect_gen.defect_entries)


class MoleculeMatcherTest(unittest.TestCase):
    def setUp(self):
        self.mol = Molecule(["X", "Ga", "X"], [[0.1, 0.1, 0.1], [0.1, 0.4, 0.1], [0.2, 0.2, 0.2]])
        self.primitive_structure = Structure.from_file(os.path.join(data_dir, "Ga2O3_R3c_POSCAR"))

    def test_translation_invariance(self):
        """
        Test molecule matching with translation invariance.

        Standard KabschMatcher works fine here.
        """
        translated_mol = Molecule(
            self.mol.species,
            _get_molecule_coords(self.mol) + np.array([0.15, -0.5, 10]),
        )
        assert are_equivalent_molecules(self.mol, translated_mol)
        assert np.isclose(KabschMatcher(self.mol).fit(translated_mol)[-1], 0)

    def test_rotation_invariance(self):
        """
        Test molecule matching with rotation invariance.

        Standard KabschMatcher works fine here.
        """
        rotated_mol = Molecule(
            self.mol.species, [rotate_45_degrees_x(coords) for coords in _get_molecule_coords(self.mol)]
        )
        assert are_equivalent_molecules(self.mol, rotated_mol)
        assert np.isclose(KabschMatcher(self.mol).fit(rotated_mol)[-1], 0)

    def test_permutation_invariance(self):
        """
        Test molecule matching with permutation invariance.

        Standard ``KabschMatcher`` does not work here.
        """
        permuted_mol = Molecule(
            [self.mol.species[i] for i in [1, 2, 0]], [self.mol.sites[i].coords for i in [1, 2, 0]]
        )
        assert are_equivalent_molecules(self.mol, permuted_mol)
        with pytest.raises(ValueError) as e:
            KabschMatcher(self.mol).fit(permuted_mol)
        assert "The order of the species aren't matching!" in str(e.value)

        # check it doesn't match if the species are mismatching:
        permuted_mol = Molecule(self.mol.species, [self.mol.sites[i].coords for i in [1, 2, 0]])
        assert not are_equivalent_molecules(self.mol, permuted_mol)

    def test_is_periodic_image(self):
        """
        Test the ``is_periodic_image`` function; whether two complexes are
        equal up to a `rigid` lattice vector translation, in any site order.
        """
        lattice = self.primitive_structure.lattice
        sites = [
            PeriodicSite(site.species, site.coords, lattice, coords_are_cartesian=True)
            for site in self.mol.sites
        ]

        def _shifted_sites(sites, frac_shifts):
            return [
                PeriodicSite(site.species, site.frac_coords + np.array(frac_shift), lattice)
                for site, frac_shift in zip(sites, frac_shifts, strict=True)
            ]

        # all sites shifted by the _same_ lattice vector:
        periodically_shifted_sites = _shifted_sites(sites, [[1, 0, -1]] * 3)
        assert is_periodic_image(sites, periodically_shifted_sites)

        # sites shifted by _different_ lattice vectors (so not a rigid translation of the complex):
        assert not is_periodic_image(sites, _shifted_sites(sites, [[4, -2, 0], [1, 0, -1], [1, 0, -1]]))

        # permutation invariance:
        assert is_periodic_image(sites, [periodically_shifted_sites[i] for i in [1, 2, 0]])

        # each site must be uniquely matched (no duplicate matches) with a site of the other complex, so
        # not a periodic image if a site is repeated (here the first site twice, in place of the second):
        assert not is_periodic_image(sites, [periodically_shifted_sites[i] for i in [0, 0, 2]])
        # nor if the species differ (here all Ga), or if a site is displaced (here by 0.1 in frac coords):
        assert not is_periodic_image(
            sites, [PeriodicSite("Ga", site.frac_coords, lattice) for site in sites]
        )
        assert not is_periodic_image(sites, _shifted_sites(sites, [[0.1, 0, 0], [0, 0, 0], [0, 0, 0]]))

        # complex with two same-species sites which are lattice translations of each other (e.g. the two
        # vacancies of a split vacancy, on the same primitive cell site in neighbouring cells), compared
        # to the same complex translated by a lattice vector, with these two sites listed in the other
        # order. Each of these sites is then a periodic image of `both` such sites in the other complex,
        # so matching sites _individually_ by their closest periodic images is ambiguous, and can pair them
        # such that no single lattice vector relates all pairs (as in a previous implementation, which
        # then double-counted such complexes). They are periodic images, as one lattice vector maps all
        # sites of one complex onto those of the other (now handled in the updated periodic-image function)
        vac_1, vac_2, interstitial = (
            PeriodicSite("Ga", frac_coords, lattice)
            for frac_coords in ([0.2, 0.3, 0.4], [1.2, 0.3, 0.4], [0.75, 0.3, 0.6])
        )
        assert is_periodic_image(
            [vac_1, vac_2, interstitial], _shifted_sites([vac_2, vac_1, interstitial], [[-1, 1, 0]] * 3)
        )
        assert not is_periodic_image(  # ...but not if the interstitial is translated by a different one
            [vac_1, vac_2, interstitial],
            _shifted_sites([vac_2, vac_1, interstitial], [[-1, 1, 0], [-1, 1, 0], [0, 1, 0]]),
        )


def _get_molecule_coords(mol):
    return np.array([site.coords for site in mol.sites])


def rotate_45_degrees_x(coords):
    """
    Rotate the input coords by 45 degrees around the x-axis.
    """
    theta = np.pi / 4  # 45 degrees in radians
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    rotation_matrix_x = np.array([[1, 0, 0], [0, cos_theta, -sin_theta], [0, sin_theta, cos_theta]])

    return np.dot(np.array(coords), rotation_matrix_x.T)


class SymmetryMultiplicityTest(unittest.TestCase):
    def setUp(self):
        self.energy_key = "small_f32_GOQN"
        # reference symmetries & multiplicities (of the complexes in the host crystal; i.e. independent of
        # any periodicity breaking in the supercell), generated with ``doped`` and cross-checked in
        # ``_check_split_vacancies`` below. ``relaxed_symm`` is ``None`` for relaxed structures where the
        # determined symmetry is sensitive to ``symprec`` (differs for 0.08 - 0.12):
        self.reference_values = loadfn(
            os.path.join(data_dir, "Split_Vacancies/doped_reference_values.json")
        )

    def _check_split_vacancies(self, formula_mpid, max_entries=None):
        """
        Check the symmetry and multiplicity analysis of the split vacancies in
        the ``formula_mpid`` test file (or a random subset of ``max_entries``
        of them, if set) against the reference values.

        Also checks that the complex point group from the orbit analysis
        (``get_all_equiv_complexes``) matches that from the local symmetry
        analysis of the structure (``point_symmetry_from_structure``), and the
        orbit-stabiliser relation (multiplicity x point group order = number of
        symmetry operations of the primitive cell).

        Returns a list of dicts with the symmetries, multiplicities (per
        primitive cell) and ``Molecule`` of each split vacancy, for further
        (host-specific) checks.
        """
        info_dict = loadfn(os.path.join(data_dir, f"Split_Vacancies/{formula_mpid}.json.gz"))
        reference_values = self.reference_values[formula_mpid]
        bulk_supercell = info_dict["bulk_supercell"]
        bulk_prim = get_primitive_structure(bulk_supercell)
        num_symm_ops = len(get_sga(bulk_prim).get_symmetry_operations())
        supercell_over_prim_factor = len(bulk_supercell) / len(bulk_prim)

        split_vacancies = [
            (cation, energy, subdict)
            for cation, cation_dict in info_dict.items()
            if isinstance(cation_dict, dict) and "split_vacancies_energy_dict" in cation_dict
            for energy, subdict in cation_dict["split_vacancies_energy_dict"].items()
            if self.energy_key in subdict
        ]
        if max_entries is not None:
            split_vacancies = random.sample(split_vacancies, min(max_entries, len(split_vacancies)))

        results = []
        for cation, energy, subdict in split_vacancies:
            reference = reference_values[f"{cation}|{energy}"]
            vacancy_sites = [subdict["vac_defect_1_site"], subdict["vac_defect_2_site"]]
            interstitial_site = subdict["interstitial_site"]
            sites = [*vacancy_sites, interstitial_site]
            sites_kwargs = {"vacancy_sites": vacancy_sites, "interstitial_sites": [interstitial_site]}

            # point symmetries of the constituent sites, and the unrelaxed and relaxed split vacancy:
            vac_symms = [point_symmetry_from_site(site, bulk_supercell) for site in vacancy_sites]
            int_symm = point_symmetry_from_site(interstitial_site, bulk_supercell)
            symm = point_symmetry_from_structure(
                defect_structure_from_sites(bulk_supercell, **sites_kwargs),
                bulk_supercell,
                relaxed=True,
                verbose=False,
            )
            relaxed_symm = point_symmetry_from_structure(
                Structure.from_ase_atoms(subdict[self.energy_key]["struct_atoms"]),
                bulk_supercell,
                verbose=False,
            )
            assert vac_symms == reference["vac_symms"]
            assert int_symm == reference["int_symm"]
            assert symm == reference["unrelaxed_symm"]
            if reference["relaxed_symm"] is not None:  # ``None`` if sensitive to ``symprec``
                assert relaxed_symm == reference["relaxed_symm"]

            # multiplicities (per primitive cell) of the constituent point defects and the split vacancy:
            vac_multiplicities = [
                Vacancy(bulk_supercell, site).multiplicity / supercell_over_prim_factor
                for site in vacancy_sites
            ]
            int_multiplicity = (
                Interstitial(bulk_supercell, interstitial_site).multiplicity / supercell_over_prim_factor
            )
            assert vac_multiplicities == [subdict["vac_1_multiplicity"], subdict["vac_2_multiplicity"]]
            assert int_multiplicity == subdict["int_multiplicity"]

            multiplicity = get_complex_defect_multiplicity(bulk_supercell=bulk_supercell, **sites_kwargs)
            assert multiplicity == reference["multiplicity"]
            assert multiplicity == get_complex_defect_multiplicity(  # same with primitive structure input
                bulk_supercell=bulk_supercell, primitive_structure=bulk_prim, **sites_kwargs
            )
            supercell_multiplicity = get_complex_defect_multiplicity(
                bulk_supercell=bulk_supercell,
                primitive_structure=bulk_prim,
                primitive_cell_multiplicity=False,
                **sites_kwargs,
            )
            assert supercell_multiplicity == multiplicity * supercell_over_prim_factor
            # the split vacancy multiplicity is at least that of its interstitial site, as any symmetry
            # operation of the complex must also be a symmetry operation of its (only) interstitial:
            assert multiplicity >= int_multiplicity

            # orbit of the complex under the host symmetry operations (``get_all_equiv_complexes``; which
            # takes the `unwrapped` complex sites as input:
            equiv_complexes, point_group = get_all_equiv_complexes(
                [
                    PeriodicSite(site.species, frac_coords, bulk_supercell.lattice)
                    for site, frac_coords in zip(
                        sites, _get_unwrapped_complex_frac_coords(bulk_supercell, sites), strict=True
                    )
                ],
                bulk_supercell,
                return_point_group=True,
            )
            assert len(equiv_complexes) == supercell_multiplicity
            assert point_group == symm
            assert multiplicity * group_order_from_schoenflies(point_group) == num_symm_ops

            results.append(
                {
                    "energy": round(float(energy), 2),
                    "symm": symm,
                    "vac_symms": vac_symms,
                    "int_symm": int_symm,
                    "multiplicity": multiplicity,
                    "vac_multiplicities": vac_multiplicities,
                    "int_multiplicity": int_multiplicity,
                    "molecule": Molecule(
                        [site.species for site in sites],
                        bulk_supercell.lattice.get_cartesian_coords(
                            [site.frac_coords + sites[0].distance_and_image(site)[1] for site in sites]
                        ),
                    ),
                }
            )

        return results

    def test_symmetry_multiplicity_R3c_Ga2O3(self):
        """
        Test symmetry and multiplicity analysis for split vacancies in R-3c
        Ga2O3.

        For R-3c Ga2O3, we have periodicity breaking in the generated supercell
        which breaks the rotational (but not inversion) symmetries of the
        `supercell` (C3i -> Ci, C2 -> C1). The point symmetries determined here
        are those of the defects in the host crystal (e.g. C3i, C2, D3), and so
        are unaffected by this. Useful test case for future stenciling to avoid
        periodicity breaking.
        """
        results = self._check_split_vacancies("Ga2O3-mp-1243")
        for result in results:
            assert result["vac_symms"] == ["C3", "C3"]  # only C3 Ga sites in R-3c Ga2O3
            assert result["int_symm"] in ["C2", "C3i", "D3"]  # unrelaxed interstitial sites in R-3c Ga2O3

        # in this case, two of the molecules are actually equivalent, with slightly different ES energies
        # because of the periodicity breaking in the generated supercell:
        molecule_dict = {result["energy"]: result["molecule"] for result in results}
        for energy, mol in molecule_dict.items():
            assert bool(are_equivalent_molecules(molecule_dict[-4245.99], mol)) == (
                energy in [-4245.99, -4246.28]
            )

    def test_symmetry_multiplicity_C2m_Ga2O3(self):
        """
        Test symmetry and multiplicity analysis for split vacancies in C2/m
        Ga2O3.

        For C2/m Ga2O3, we have no periodicity breaking. Ga site symmetries are
        all Cs, while we have Cs, C2h, C2 and C1 interstitial site symmetries.
        """
        results = self._check_split_vacancies("Ga2O3-mp-886")
        point_symm_mult_dict = {"Cs": 2, "C2h": 1, "C2": 2, "C1": 4}  # site multiplicities in C2/m Ga2O3
        for result in results:
            assert result["vac_symms"] == ["Cs", "Cs"]  # only Cs Ga sites in C2/m Ga2O3
            assert result["int_symm"] in point_symm_mult_dict  # unrelaxed interstitial site symmetries
            assert result["vac_multiplicities"] == [point_symm_mult_dict["Cs"]] * 2
            assert result["int_multiplicity"] == point_symm_mult_dict[result["int_symm"]]
            # in C2/m Ga2O3, each split vacancy has the same multiplicity as the interstitial site, unless
            # its symmetry is lower than that of the interstitial site (-> greater multiplicity):
            assert result["multiplicity"] == (
                result["int_multiplicity"]
                * group_order_from_schoenflies(result["int_symm"])
                / group_order_from_schoenflies(result["symm"])
            )

        # Here the `relaxed` -3538.32 structure goes to the -3540.98 structure, so can use this in future
        # tests of relaxed complex defect site determinations! (TODO)
        molecule_dict = {result["energy"]: result["molecule"] for result in results}
        for mol, other_mol in permutations(molecule_dict.values(), 2):
            assert not are_equivalent_molecules(mol, other_mol)

    def test_symmetry_multiplicity_tricky_structures(self):
        """
        Test symmetry and multiplicity analysis for split vacancies in some
        complex structures.

        Some of these had issues with initial symmetry/multiplicity analysis
        prior to robustness updates. Here we test that the analysis proceeds
        fine and matches expected values.
        """
        for formula_mpid in sorted(
            filename.split(".json")[0]
            for filename in os.listdir(f"{data_dir}/Split_Vacancies")
            if filename.endswith(".json.gz") and "Ga2O3" not in filename
        ):
            results = self._check_split_vacancies(  # random subset of max 10, except for GeI2 & Li3Ti4O8
                formula_mpid,
                max_entries=None if any(i in formula_mpid for i in ["GeI2", "Li3Ti4O8"]) else 10,
            )
            molecule_dict = {result["energy"]: result["molecule"] for result in results}
            # (ordered) pairs of split vacancies with the same cations and equivalent (V-I-V) geometries:
            eq_mol_count = sum(
                bool(are_equivalent_molecules(mol, other_mol))
                for mol, other_mol in permutations(molecule_dict.values(), 2)
                if sorted(mol.atomic_numbers) == sorted(other_mol.atomic_numbers)
            )
            if "GeI2" in formula_mpid:
                assert eq_mol_count == 8
            elif "Li3Ti4O8" in formula_mpid:
                assert eq_mol_count == 62
            elif "Na2Mg(NiO2)2" in formula_mpid:
                assert eq_mol_count <= 22  # 22 for the full set; random subset of 10 here
            else:
                assert eq_mol_count == 0
            # Note that a lot of these have matching equivalent relaxed complexes, so would make good test
            # cases for future functionality for this (TODO)


class GetOxiStateModesTest(unittest.TestCase):
    """
    Tests for the ``_get_oxi_state_modes`` helper, which returns the mode (most
    common, weighted by amount) oxidation state per element.
    """

    def _mixed_valence_structure(self):
        # 3x Fe3+, 1x Fe2+, 4x O2-:
        return Structure(
            Lattice.cubic(5.0),
            ["Fe3+", "Fe3+", "Fe3+", "Fe2+", "O2-", "O2-", "O2-", "O2-"],
            [[i * 0.1, i * 0.1, i * 0.1] for i in range(8)],
        )

    def test_mixed_valence_structure_returns_mode(self):
        # Fe3+ is more common than Fe2+, so the mode (not the last-encountered value) is returned:
        assert _get_oxi_state_modes(self._mixed_valence_structure()) == {"Fe": 3.0, "O": -2.0}

    def test_mixed_valence_composition_returns_mode(self):
        comp = self._mixed_valence_structure().composition
        assert _get_oxi_state_modes(comp) == {"Fe": 3.0, "O": -2.0}

    def test_single_valence_structure(self):
        struct = Structure(
            Lattice.cubic(5.0),
            ["Ga3+", "Ga3+", "O2-", "O2-", "O2-"],
            [[i * 0.1, i * 0.1, i * 0.1] for i in range(5)],
        )
        assert _get_oxi_state_modes(struct) == {"Ga": 3.0, "O": -2.0}

    def test_mode_differs_from_rounded_mean(self):
        # 2x Mn2+, 1x Mn4+: mode is +2, but the rounded mean would be
        # ``round((2 + 2 + 4) / 3) = round(2.67) = +3``, so this confirms the mode (not the rounded mean)
        # is correctly used:
        struct = Structure(
            Lattice.cubic(5.0),
            ["Mn2+", "Mn2+", "Mn4+", "O2-", "O2-", "O2-"],
            [[i * 0.1, i * 0.1, i * 0.1] for i in range(6)],
        )
        assert _get_oxi_state_modes(struct) == {"Mn": 2.0, "O": -2.0}

    def test_dict_passthrough(self):
        oxi_dict = {"Fe": 3, "O": -2}
        assert _get_oxi_state_modes(oxi_dict) == oxi_dict

    def test_undecorated_structure_defaults_to_zero(self):
        struct = Structure(
            Lattice.cubic(5.0),
            ["Ga", "O"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        )
        assert _get_oxi_state_modes(struct) == {"Ga": 0, "O": 0}

    def test_invalid_input_raises(self):
        with pytest.raises(TypeError, match="must be a pymatgen Structure, Composition or dict"):
            _get_oxi_state_modes("not a valid input")


class DefectGeometryClassificationTest(unittest.TestCase):
    def test_classify_vacancy_geometry(self):
        """
        Test ``classify_vacancy_geometry``, including vacancies at the first /
        last index of each species in the bulk supercell, oxidation-state
        decorated structures, and a bond-centre split vacancy in an elemental
        host (exactly 0.5 of the bond length from each vacant site).
        """
        ga2o3 = Structure.from_file(os.path.join(data_dir, "Ga2O3_R3c_POSCAR")) * 2
        for element in ["Ga", "O"]:
            indices = [i for i, site in enumerate(ga2o3) if site.specie.symbol == element]
            for idx in [indices[0], indices[-1]]:
                vacancy_supercell = ga2o3.copy()
                vacancy_supercell.remove_sites([idx])
                assert classify_vacancy_geometry(vacancy_supercell, ga2o3) == "Simple Vacancy"

        # with oxidation states (previously always "Non-Trivial", as no matching species sites were found):
        oxi_ga2o3 = ga2o3.copy()
        oxi_ga2o3.add_oxidation_state_by_element({"Ga": 3, "O": -2})
        oxi_vacancy_supercell = oxi_ga2o3.copy()
        oxi_vacancy_supercell.remove_sites([0])
        for use_oxi_states in [True, False]:
            assert (
                classify_vacancy_geometry(oxi_vacancy_supercell, oxi_ga2o3, use_oxi_states=use_oxi_states)
                == "Simple Vacancy"
            )

        si = Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.431), ["Si"], [[0, 0, 0]]) * 2
        nn_idx = int(np.argsort(si.distance_matrix[0])[1])
        _dist, image = si[0].distance_and_image(si[nn_idx])
        split_vacancy_supercell = si.copy()
        split_vacancy_supercell.remove_sites([0, nn_idx])
        split_vacancy_supercell.append("Si", (si[0].frac_coords + si[nn_idx].frac_coords + image) / 2)
        assert classify_vacancy_geometry(split_vacancy_supercell, si) == "Split Vacancy"


class ConstituentChargeStatesTest(unittest.TestCase):
    """
    Tests for the split of defect complex charge states over their constituent
    point defects (``_get_constituent_charge_states``, used for the default
    multi-site charge corrections of defect complexes), against the constituent
    charges assigned in the literature for known complexes (Kröger-Vink
    effective charges, from EPR, spectroscopy and DFT studies).
    """

    prototypes: ClassVar[dict] = {  # spacegroup, lattice, species, coords, oxidation states
        "Si": (227, Lattice.cubic(5.431), ["Si"], [[0, 0, 0]], {"Si": 0}),
        "SiC": (216, Lattice.cubic(4.36), ["Si", "C"], [[0, 0, 0], [0.25] * 3], {"Si": 4, "C": -4}),
        "CdTe": (216, Lattice.cubic(6.48), ["Cd", "Te"], [[0, 0, 0], [0.25] * 3], {"Cd": 2, "Te": -2}),
        "GaAs": (216, Lattice.cubic(5.653), ["Ga", "As"], [[0, 0, 0], [0.25] * 3], {"Ga": 3, "As": -3}),
        "NaCl": (225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5] * 3], {"Na": 1, "Cl": -1}),
        "LaN": (225, Lattice.cubic(5.30), ["La", "N"], [[0, 0, 0], [0.5] * 3], {"La": 3, "N": -3}),
        "AgCl": (225, Lattice.cubic(5.55), ["Ag", "Cl"], [[0, 0, 0], [0.5] * 3], {"Ag": 1, "Cl": -1}),
        "MgO": (225, Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5] * 3], {"Mg": 2, "O": -2}),
        "CaF2": (225, Lattice.cubic(5.46), ["Ca", "F"], [[0, 0, 0], [0.25] * 3], {"Ca": 2, "F": -1}),
        "ZrO2": (225, Lattice.cubic(5.07), ["Zr", "O"], [[0, 0, 0], [0.25] * 3], {"Zr": 4, "O": -2}),
        "CeO2": (225, Lattice.cubic(5.41), ["Ce", "O"], [[0, 0, 0], [0.25] * 3], {"Ce": 4, "O": -2}),
        "SrTiO3": (
            221, Lattice.cubic(3.905), ["Sr", "Ti", "O"], [[0, 0, 0], [0.5] * 3, [0.5, 0.5, 0]],
            {"Sr": 2, "Ti": 4, "O": -2},
        ),
        "PbTiO3": (
            221, Lattice.cubic(3.97), ["Pb", "Ti", "O"], [[0, 0, 0], [0.5] * 3, [0.5, 0.5, 0]],
            {"Pb": 2, "Ti": 4, "O": -2},
        ),
        "GaN": (
            186, Lattice.hexagonal(3.189, 5.185), ["Ga", "N"], [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.377]],
            {"Ga": 3, "N": -3},
        ),
        "ZnO": (
            186, Lattice.hexagonal(3.25, 5.207), ["Zn", "O"], [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.382]],
            {"Zn": 2, "O": -2},
        ),
        "SnO2": (
            136, Lattice.tetragonal(4.737, 3.186), ["Sn", "O"], [[0, 0, 0], [0.307, 0.307, 0]],
            {"Sn": 4, "O": -2},
        ),
        "PbO2": (
            136, Lattice.tetragonal(4.958, 3.388), ["Pb", "O"], [[0, 0, 0], [0.307, 0.307, 0]],
            {"Pb": 4, "O": -2},
        ),
        "CuInSe2": (
            122, Lattice.tetragonal(5.78, 11.62), ["Cu", "In", "Se"],
            [[0, 0, 0], [0, 0, 0.5], [0.2257, 0.25, 0.125]], {"Cu": 1, "In": 3, "Se": -2},
        ),
        "Cu2ZnSnS4": (
            82, Lattice.tetragonal(5.434, 10.856), ["Cu", "Cu", "Zn", "Sn", "S"],
            [[0, 0, 0], [0, 0.5, 0.25], [0, 0.5, 0.75], [0, 0, 0.5], [0.756, 0.757, 0.872]],
            {"Cu": 1, "Zn": 2, "Sn": 4, "S": -2},
        ),
    }  # fmt: skip

    @classmethod
    def _complex(cls, prototype: str, constituents: list[tuple[str, str, list]]) -> DefectComplex:
        """
        Build a |DefectComplex| in the (oxidation state decorated) ideal
        ``prototype`` bulk structure, from ``(defect type, species,
        frac_coords)`` constituents (vacancies and substitutions on host sites,
        interstitials at the given fractional coordinates).
        """
        spacegroup, lattice, species, coords, oxi_states = cls.prototypes[prototype]
        bulk = Structure.from_spacegroup(spacegroup, lattice, species, coords)
        bulk.add_oxidation_state_by_element(oxi_states)
        defect_classes = {"v": Vacancy, "sub": Substitution, "i": Interstitial}
        defects = [
            defect_classes[defect_type](
                bulk, PeriodicSite(element, frac_coords, bulk.lattice), multiplicity=1
            )
            for defect_type, element, frac_coords in constituents
        ]
        return DefectComplex(defects, multiplicity=1, map_to_unit_cell=False)

    def _check_charges(self, prototype, constituents, expected_charges):
        """
        Check the split of each total charge state in ``expected_charges``
        (``{charge state: {constituent name: charge}}``, or ``None`` if there
        is no candidate split) for the complex.
        """
        defect_complex = self._complex(prototype, constituents)
        for charge_state, charges in expected_charges.items():
            assert _get_constituent_charge_states(defect_complex, charge_state) == (
                charges and [charges[defect.name] for defect in defect_complex.defects]
            ), (prototype, [defect.name for defect in defect_complex.defects], charge_state)

    def test_dopant_vacancy_complexes_in_oxides(self):
        """
        Test acceptor dopant - oxygen vacancy (defect dipole) complexes in
        perovskite and fluorite oxides, with Kröger-Vink assignments; e.g.
        (Al_Ti'-V_O^..)^. (= (Al_Ti^-1 - V_O^+2)^+1) and (Al_Ti'-V_O^.)^x in
        SrTiO3 (e.g. Ogawa et al. JACS 2025), (Fe_Ti'-V_O^..)^. and
        (Mn_Ti''-V_O^..)^x in SrTiO3 (Merkle & Maier, PCCP 5, 2297 (2003)),
        (Cu_Ti''-V_O^..)^x in PbTiO3 (Eichel et al., PRL 100, 095504 (2008)),
        and dopant-vacancy pairs/triplets in YSZ and CeO2.
        """
        ti_site, o_site = [0.5, 0.5, 0.5], [0.5, 0.5, 0]  # nearest neighbours in the cubic perovskite cell
        for prototype, dopant, expected_charges in [
            ("SrTiO3", "Al", {1: {"Al_Ti": -1, "v_O": 2}, 0: {"Al_Ti": -1, "v_O": 1}}),
            ("SrTiO3", "Fe", {1: {"Fe_Ti": -1, "v_O": 2}}),
            ("SrTiO3", "Mn", {0: {"Mn_Ti": -2, "v_O": 2}}),
            ("PbTiO3", "Cu", {0: {"Cu_Ti": -2, "v_O": 2}}),
        ]:
            self._check_charges(
                prototype, [("sub", dopant, ti_site), ("v", "O", o_site)], expected_charges
            )

        # (Y_Zr'-V_O^..)^. and (Y_Zr'-V_O^..-Y_Zr')^x in cubic ZrO2 (YSZ), and Gd-doped CeO2:
        for prototype, dopant in [("ZrO2", "Y"), ("CeO2", "Gd")]:
            host = "Zr" if prototype == "ZrO2" else "Ce"
            o_and_dopant = [("v", "O", [0.25] * 3), ("sub", dopant, [0, 0, 0])]
            self._check_charges(prototype, o_and_dopant, {1: {f"{dopant}_{host}": -1, "v_O": 2}})
            self._check_charges(
                prototype,
                [*o_and_dopant, ("sub", dopant, [0.5, 0.5, 0])],
                {0: {f"{dopant}_{host}": -1, "v_O": 2}},
            )

        # (V_Zn''-Al_Zn^.)' and (V_Zn''-H_i^.)' in ZnO (Frodason et al., PRB 97, 104109 (2018)):
        zn_site, o_site = [1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.382]
        self._check_charges(
            "ZnO", [("v", "Zn", zn_site), ("sub", "Al", [4 / 3, 2 / 3, 0])], {-1: {"v_Zn": -2, "Al_Zn": 1}}
        )
        h_site = [1 / 3, 2 / 3, o_site[2] - 1.0 / 5.207]  # H 1 Å from the O neighbour, inside V_Zn
        self._check_charges(
            "ZnO", [("v", "Zn", zn_site), ("i", "H", h_site)], {-1: {"v_Zn": -2, "H_i": 1}}
        )

    def test_semiconductor_complexes(self):
        """
        Test defect complexes in semiconductors with established constituent
        charges.

        These are the CdTe A-centres (V_Cd-Cl_Te and V_Cd-In_Cd; acceptor
        complexes with (0/-) levels, e.g. Krasikov & Sankin, JMCA 5, 3503
        (2017)), V_Ga-O_N, Mg_Ga-H_i and C_N-O_N in GaN (Van de Walle &
        Neugebauer, JAP 95, 3851 (2004); Neugebauer & Van de Walle, PRL 75,
        4452 (1995); Demchenko et al., PRL 110, 087404 (2013)), Si_Ga-V_Ga in
        GaAs (Northrup & Zhang, PRB 47, 6791 (1993)), and the charge-neutral
        defect clusters in CuInSe2 (Zhang et al., PRB 57, 9642 (1998)) and
        Cu2ZnSnS4 (Chen et al., PRB 81, 245204 (2010) and Adv. Mater. 25, 1522
        (2013)).
        """
        for donor, donor_site in [("Cl", [0.25] * 3), ("In", [0.5, 0.5, 0])]:  # CdTe A-centres
            name = f"{donor}_{'Te' if donor == 'Cl' else 'Cd'}"
            self._check_charges(
                "CdTe",
                [("v", "Cd", [0, 0, 0]), ("sub", donor, donor_site)],
                {-1: {"v_Cd": -2, name: 1}, 0: {"v_Cd": -1, name: 1}, 1: {"v_Cd": 0, name: 1}},
            )

        ga_site, n_site = [1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.377]
        self._check_charges(
            "GaN", [("v", "Ga", ga_site), ("sub", "O", n_site)], {-2: {"v_Ga": -3, "O_N": 1}}
        )
        h_site = [1 / 3, 2 / 3, n_site[2] + 1.0 / 5.185]  # H 1 Å from N (antibonding site)
        self._check_charges(
            "GaN", [("sub", "Mg", ga_site), ("i", "H", h_site)], {0: {"Mg_Ga": -1, "H_i": 1}}
        )
        self._check_charges(
            "GaN", [("sub", "C", n_site), ("sub", "O", [4 / 3, 2 / 3, 0.377])], {0: {"C_N": -1, "O_N": 1}}
        )
        self._check_charges(
            "GaAs", [("v", "Ga", [0, 0, 0]), ("sub", "Si", [0.5, 0.5, 0])], {-2: {"v_Ga": -3, "Si_Ga": 1}}
        )
        self._check_charges(  # (2V_Cu'-In_Cu^..)^x in CuInSe2
            "CuInSe2",
            [("sub", "In", [0, 0, 0]), ("v", "Cu", [0, 0.5, 0.25]), ("v", "Cu", [0.5, 0, -0.25])],
            {0: {"In_Cu": 2, "v_Cu": -1}},
        )
        for constituents, expected_charges in [  # Cu2ZnSnS4 clusters
            ([("sub", "Cu", [0, 0.5, 0.75]), ("sub", "Zn", [0, 0, 1])], {0: {"Cu_Zn": -1, "Zn_Cu": 1}}),
            (
                [
                    ("sub", "Sn", [0, 0.5, 0.75]),
                    ("sub", "Cu", [1, 0.5, 0.75]),
                    ("sub", "Cu", [-1, 0.5, 0.75]),
                ],
                {0: {"Sn_Zn": 2, "Cu_Zn": -1}},
            ),
            ([("v", "Cu", [0, 0, 0]), ("sub", "Zn", [0, 0.5, 0.25])], {0: {"v_Cu": -1, "Zn_Cu": 1}}),
            (
                [("sub", "Zn", [0, 0, 0.5]), ("sub", "Zn", [0, 0, 0]), ("sub", "Zn", [0, 0, 1])],
                {0: {"Zn_Sn": -2, "Zn_Cu": 1}},
            ),
        ]:
            self._check_charges("Cu2ZnSnS4", constituents, expected_charges)

    def test_ionic_dopant_vacancy_and_frenkel_pairs(self):
        """
        Test classic impurity-vacancy, interstitial and Frenkel pairs in ionic
        halides (Kröger-Vink); (Ca_Na^.-V_Na')^x in NaCl, (Y_Ca^.-F_i')^x in
        CaF2 and (Ag_i^.-V_Ag')^x in AgCl.
        """
        self._check_charges(
            "NaCl", [("sub", "Ca", [0, 0, 0]), ("v", "Na", [0.5, 0.5, 0])], {0: {"Ca_Na": 1, "v_Na": -1}}
        )
        self._check_charges(
            "CaF2", [("i", "F", [0.5, 0.5, 0.5]), ("sub", "Y", [0.5, 0.5, 0])], {0: {"Y_Ca": 1, "F_i": -1}}
        )
        self._check_charges(
            "AgCl", [("i", "Ag", [0.25, 0.25, 0.25]), ("v", "Ag", [0, 0, 0])], {0: {"Ag_i": 1, "v_Ag": -1}}
        )

    def test_schottky_defects_and_vacancy_charge_limits(self):
        """
        Test the weighting of the vacancy charge states in the split: fully-
        ionised vacancies are most probable (so Schottky defects are
        compensated vacancy pairs / trios), vacancy charges beyond neutral or
        fully-ionised are much less probable (2.5% for one unit beyond
        neutral), and charge states with no candidate split give ``None`` (so
        that a single point charge is used in the charge corrections).
        """
        # (V_Mg''-V_O^..)^x in MgO (with the electron / hole of the -1 / +1 pairs on V_O / V_Mg; i.e. the
        # F+ / V- centres), (V_Na'-V_Cl^.)^x in NaCl, (V_Cd''-V_Te^..)^x in CdTe and (V_Ca''-2V_F^.)^x in
        # CaF2:
        for prototype, constituents, expected_charges in [
            (
                "MgO",
                [("v", "Mg", [0, 0, 0]), ("v", "O", [0.5, 0, 0])],
                {0: {"v_Mg": -2, "v_O": 2}, -1: {"v_Mg": -2, "v_O": 1}, 1: {"v_Mg": -1, "v_O": 2}},
            ),
            ("NaCl", [("v", "Na", [0, 0, 0]), ("v", "Cl", [0.5, 0, 0])], {0: {"v_Na": -1, "v_Cl": 1}}),
            ("CdTe", [("v", "Cd", [0, 0, 0]), ("v", "Te", [0.25] * 3)], {0: {"v_Cd": -2, "v_Te": 2}}),
            (
                "CaF2",
                [("v", "Ca", [0, 0, 0]), ("v", "F", [0.25] * 3), ("v", "F", [-0.25] * 3)],
                {0: {"v_Ca": -2, "v_F": 1}},
            ),
        ]:
            self._check_charges(prototype, constituents, expected_charges)

        # the two electrons of a +2 oxygen divacancy in MgO are one on each vacancy (2 F+ centres; V_O^. +
        # V_O^.), which is more probable (0.75 x 0.75) than both on one (V_O^.. + V_O^x; 1 x 0.5):
        divacancy = [("v", "O", [0.5, 0, 0]), ("v", "O", [0, 0.5, 0])]
        assert _get_constituent_charge_states(self._complex("MgO", divacancy), 2) == [1, 1]

        # Mg_i-V_O complexes in MgO; Mg2+ (the oxidation state of Mg in the host, so with a probability of
        # 1) for charges of +2 and above, with the remaining charge on V_O, up to one unit beyond
        # fully-ionised (V_O^+3; 0.00004%), and neutral Mg (12% of Mg in the ICSD) for lower charges (e.g.
        # Mg_i^x + V_O^. (0.12 x 0.75) rather than Mg_i^.. + V_O' (1 x 0.025) for +1), down to two units
        # beyond neutral (V_O^-2; 0.00004%), with no candidate split beyond these:
        self._check_charges(
            "MgO",
            [("i", "Mg", [0.25] * 3), ("v", "O", [0.5] * 3)],
            {q: {"Mg_i": 2, "v_O": q - 2} if q >= 2 else {"Mg_i": 0, "v_O": q} for q in range(-2, 6)}
            | {-3: None, 6: None},
        )
        # likewise for V_Cd + Cd_i in CdTe (neutral Cd is 3.5% of Cd in the ICSD); V_Cd^-3 to V_Cd^..:
        self._check_charges(
            "CdTe",
            [("v", "Cd", [0, 0, 0]), ("i", "Cd", [0.5] * 3)],
            {q: {"v_Cd": q - 2, "Cd_i": 2} if q >= 0 else {"v_Cd": q, "Cd_i": 0} for q in range(-3, 5)}
            | {-4: None, 5: None},
        )
        # with the least such charge on each vacancy; 2V_O' + V_O^x rather than V_O^-2 + 2V_O^x for the -2
        # 3V_O + Mg_i complex in MgO (and all neutral for the neutral complex):
        trivacancy = self._complex(
            "MgO",
            [
                ("v", "O", [0.5, 0, 0]),
                ("v", "O", [0, 0.5, 0]),
                ("v", "O", [0, 0, 0.5]),
                ("i", "Mg", [0.25] * 3),
            ],
        )
        assert sorted(_get_constituent_charge_states(trivacancy, -2)) == [-1, -1, 0, 0]
        assert _get_constituent_charge_states(trivacancy, 0) == [0, 0, 0, 0]

        # ...and such vacancy charges are less probable than the less common (including zero) oxidation
        # states of the other constituents; e.g. V_O^. + O_i^x (neutral O is 0.9% of O in the ICSD; 0.75 x
        # 0.009) rather than V_O^.. + O_i' (0.2%) or V_O^+3 + O_i^-2 for the +1 anion Frenkel pair in MgO,
        # and V_Cd^x + Cd_i^.. + Te_i^x (19% of Te; 0.5 x 1 x 0.187) rather than V_Cd^. + Cd_i^.. + Te_i'
        # (0.025 x 1 x 0.066) for the +2 complex in CdTe (the parsed Te_i^+2). They can still be favoured
        # over rarer oxidation states of the other constituents though (V_Mg^. + O_i^-2 (0.025 x 1) rather
        # than V_Mg' + O_i^x (0.75 x 0.009) for the -1 V_Mg + O_i complex in MgO):
        for prototype, constituents, expected_charges in [
            ("MgO", [("v", "O", [0.5] * 3), ("i", "O", [0.25] * 3)], {1: {"v_O": 1, "O_i": 0}}),
            (
                "CdTe",
                [("v", "Cd", [0, 0, 0]), ("i", "Cd", [0.5] * 3), ("i", "Te", [0.75] * 3)],
                {2: {"v_Cd": 0, "Cd_i": 2, "Te_i": 0}},
            ),
            ("MgO", [("v", "Mg", [0, 0, 0]), ("i", "O", [0.25] * 3)], {-1: {"v_Mg": 1, "O_i": -2}}),
        ]:
            self._check_charges(prototype, constituents, expected_charges)

        # the oxidation state of an element in the host has a probability of 1, whatever its prevalence in
        # the ICSD (Pb4+ is less common than Pb2+); V_Pb^-4 + Pb_i^+4 + V_Pb^-4 for the fully-ionised split
        # vacancy in PbO2, rather than V_Pb^-3 + Pb_i^+2 + V_Pb^-3:
        self._check_charges(
            "PbO2",
            [("v", "Pb", [0, 0, 0]), ("i", "Pb", [0.5, 0, 0.25]), ("v", "Pb", [0.5, 0.5, 0.5])],
            {-4: {"v_Pb": -4, "Pb_i": 4}},
        )

        # antisites take the (formal) oxidation state difference; Cd_Te^+4 (Cd is only +2) in CdTe:
        self._check_charges(
            "CdTe",
            [("v", "Cd", [0, 0, 0]), ("sub", "Cd", [0.25] * 3), ("i", "Cd", [0.5] * 3)],
            {6: {"v_Cd": 0, "Cd_Te": 4, "Cd_i": 2}, 4: {"v_Cd": -2, "Cd_Te": 4, "Cd_i": 2}},
        )

    def test_equally_probable_splits(self):
        """
        Test that equally probable splits are ranked by the sum of their
        squared constituent charges (least charge separation), and if still
        tied, that the first is taken, unless they just permute opposite
        oxidation states of an element (then both taken as neutral).
        """
        # same-element constituents on different sites with permuted oxidation states (Cu+/Cu2+) are
        # equally probable; (Cu_i-Cu_Cd)^. in CdTe is then Cu_i^. + Cu_Cd^x rather than Cu_i^.. + Cu_Cd'
        # (as assigned by Krasikov & Sankin, J. Mater. Chem. A 5, 3503 (2017)):
        cu_pair = [("i", "Cu", [0.5, 0.5, 0.5]), ("sub", "Cu", [0.5, 0.5, 0])]
        for constituents in [cu_pair, cu_pair[::-1]]:  # (independent of the constituent order)
            self._check_charges(
                "CdTe", constituents, {1: {"Cu_i": 1, "Cu_Cd": 0}, 0: {"Cu_i": 1, "Cu_Cd": -1}}
            )
        # likewise for same-sign charges (Sn2+/Sn4+); Sn_Zn^.. + Sn_Cu^. rather than Sn_Zn^x + Sn_Cu^+3
        # (equal sums of absolute charges, but not of squared charges) for the +3 pair in Cu2ZnSnS4:
        sn_pair = [("sub", "Sn", [0, 0.5, 0.75]), ("sub", "Sn", [0, 0, 0])]
        for constituents in [sn_pair, sn_pair[::-1]]:
            self._check_charges("Cu2ZnSnS4", constituents, {3: {"Sn_Zn": 2, "Sn_Cu": 1}})

        # the electron of a +3 oxygen divacancy in MgO is equally probable on either vacancy (F+ + V_O^..),
        # with equal charge separation, so the first such split is taken (rather than +1.5 on each):
        divacancy = self._complex("MgO", [("v", "O", [0.5, 0, 0]), ("v", "O", [0, 0.5, 0])])
        assert _get_constituent_charge_states(divacancy, 3) == [1, 2]
        assert _get_constituent_charge_states(divacancy, 1) == [0, 1]
        # likewise for the disproportionated Sn4+/Sn2+ and Tl3+/Tl+ pairs of valence-skipping elements on
        # equivalent sites; Sn_Cd^.. + Sn_Cd^x in CdTe (rather than 2Sn_Cd^., i.e. Sn3+), Tl_Na^.. +
        # Tl_Na^x in NaCl, and Sn_In^. + Sn_In' in CuInSe2 (opposite charges, but not opposite oxidation
        # states):
        sn_cd_pair = self._complex("CdTe", [("sub", "Sn", [0, 0, 0]), ("sub", "Sn", [0.5, 0.5, 0])])
        assert sorted(_get_constituent_charge_states(sn_cd_pair, 2)) == [0, 2]
        tl_na_pair = self._complex("NaCl", [("sub", "Tl", [0, 0, 0]), ("sub", "Tl", [0.5, 0.5, 0])])
        assert sorted(_get_constituent_charge_states(tl_na_pair, 2)) == [0, 2]
        sn_in_pair = self._complex("CuInSe2", [("sub", "Sn", [0, 0, 0.5]), ("sub", "Sn", [0.5, 0.5, 0])])
        assert sorted(_get_constituent_charge_states(sn_in_pair, 0)) == [-1, 1]

        # ...while the equally probable Te''/Te^.. permutations for the two Te_i of a +1 V_Te + 2Te_i
        # complex in CdTe (the parsed split-interstitial Te_i^+1; a Te-Te dimer) have opposite oxidation
        # states (Te2-/Te2+), so both are taken as neutral (here the products of the constituent
        # probabilities differ by floating point rounding); likewise H_i^. + H_i' for a neutral pair of H
        # interstitials (H2) in ZnO:
        self._check_charges(
            "CdTe",
            [("v", "Te", [0.25] * 3), ("i", "Te", [0.5] * 3), ("i", "Te", [0.75] * 3)],
            {1: {"v_Te": 1, "Te_i": 0}},
        )
        # ...independent of the constituent order (here with the tie arising before the last constituent):
        te_dimer_first = self._complex(
            "CdTe", [("i", "Te", [0.5] * 3), ("i", "Te", [0.75] * 3), ("v", "Te", [0.25] * 3)]
        )
        assert _get_constituent_charge_states(te_dimer_first, 1) == [0, 0, 1]
        h_pair = self._complex("ZnO", [("i", "H", [0.5, 0.5, 0.5]), ("i", "H", [0.6, 0.6, 0.6])])
        assert _get_constituent_charge_states(h_pair, 0) == [0, 0]

    def test_site_polarity(self):
        """
        Test that for substitutions of elements which have oxidation state(s)
        of the same polarity as the site (anionic on an anion site, or cationic
        on a cation site), their other (opposite polarity and zero) oxidation
        states are disfavoured, in both the charge split and charge state
        guessing.
        """
        # the neutral antisite pair in SiC is Si_C^x + C_Si^x (Si4- on the C4- site and C4+ on the Si4+
        # site), rather than their zero oxidation states (+4 and -4) or those in the host (Si4+ and C4-; +8
        # and -8), as shown by its supercell size convergence and far-field potential in DFT (see
        # ``test_neutral_isovalent_complex_vs_supercell_size`` in ``test_corrections.py``). Likewise for
        # the carbon antisite-vacancy pair in SiC, As_Ga + V_As (As3+ on the Ga3+ site) and the isovalent
        # P_As / Sb_As + V_Ga in GaAs, with any charge on the vacancy:
        for prototype, constituents, expected_charges in [
            ("SiC", [("sub", "Si", [0.25] * 3), ("sub", "C", [0, 0, 0])], {0: {"Si_C": 0, "C_Si": 0}}),
            (
                "SiC",
                [("sub", "C", [0, 0, 0]), ("v", "C", [0.25] * 3)],
                {q: {"C_Si": 0, "v_C": q} for q in [0, 1, 2]},
            ),
            (
                "GaAs",
                [("sub", "As", [0, 0, 0]), ("v", "As", [0.25] * 3)],
                {q: {"As_Ga": 0, "v_As": q} for q in [0, 1]},
            ),
            (
                "GaAs",
                [("sub", "P", [0.25] * 3), ("v", "Ga", [0, 0, 0])],
                {q: {"P_As": 0, "v_Ga": q} for q in [-3, 0]},
            ),
            ("GaAs", [("sub", "Sb", [0.25] * 3), ("v", "Ga", [0, 0, 0])], {0: {"Sb_As": 0, "v_Ga": 0}}),
        ]:
            self._check_charges(prototype, constituents, expected_charges)

        # amphoteric Si in GaAs is a donor on the Ga site and an acceptor on the As site (Si_Ga^. + Si_As'
        # for the neutral pair), and H on the O site in MgO is a hydride (H_O^.):
        si_pair = [("sub", "Si", [0.25] * 3), ("sub", "Si", [0, 0, 0])]
        self._check_charges("GaAs", si_pair, {0: {"Si_As": -1, "Si_Ga": 1}, -1: {"Si_As": -1, "Si_Ga": 0}})
        self._check_charges(
            "MgO",
            [("sub", "H", [0.5] * 3), ("v", "Mg", [0, 0, 0])],
            {q: {"H_O": 1, "v_Mg": q - 1} for q in [-1, 0, 1]},
        )
        # the candidate oxidation states are the same as in charge state guessing (> 0.1% occurrence of the
        # non-zero oxidation states, i.e. not diluted by the zero state included here); e.g. the rare Sn4-,
        # for Sn_As' + V_Ga^x in GaAs and Sn_C^x + V_Si' in SiC (rather than Sn_As^+3 + V_Ga^-4 etc.):
        self._check_charges(
            "GaAs", [("sub", "Sn", [0.25] * 3), ("v", "Ga", [0, 0, 0])], {-1: {"Sn_As": -1, "v_Ga": 0}}
        )
        self._check_charges(
            "SiC", [("sub", "Sn", [0.25] * 3), ("v", "Si", [0, 0, 0])], {-1: {"Sn_C": 0, "v_Si": -1}}
        )

        # sites with zero oxidation state (elemental hosts) have no polarity; Ge_Si in Si is neutral (the
        # zero oxidation state of Ge, rather than Ge2+ or Ge4+), with any charge on the vacancy:
        self._check_charges(
            "Si",
            [("sub", "Ge", [0, 0, 0]), ("v", "Si", [0.25] * 3)],
            {charge_state: {"Ge_Si": 0, "v_Si": charge_state} for charge_state in [-1, 0, 1]},
        )
        # ...and substitutions on sites of their usual polarity are just given by their usual (ICSD)
        # oxidation state probabilities; e.g. Pb(II) for a neutral Pb_Sn + V_O pair in SnO2 (rather than
        # Pb(IV) and a neutral vacancy), with Pb(IV) for the positive charge states:
        self._check_charges(
            "SnO2",
            [("sub", "Pb", [0, 0, 0]), ("v", "O", [0.307, 0.307, 0])],
            {0: {"Pb_Sn": -2, "v_O": 2}, 1: {"Pb_Sn": 0, "v_O": 1}, 2: {"Pb_Sn": 0, "v_O": 2}},
        )
        # and Th(IV) (Th_La^.) for a Th_La + V_N pair in LaN (both group 3), rather than a neutral Th(III):
        self._check_charges(
            "LaN",
            [("sub", "Th", [0, 0, 0]), ("v", "N", [0.5] * 3)],
            {1: {"Th_La": 1, "v_N": 0}, 2: {"Th_La": 1, "v_N": 1}, 4: {"Th_La": 1, "v_N": 3}},
        )

        # the same factor applies in charge state guessing; Si_As' (Si4-) rather than up to Si_As^+7
        # (Si4+ on the As3- site), with Si_Ga^. unchanged:
        si_as, si_ga = self._complex("GaAs", si_pair).defects
        assert guess_defect_charge_states(si_as) == [-1, 0]
        assert guess_defect_charge_states(si_ga) == [0, 1]
        # ...while elements with no oxidation state of the site polarity are unaffected (Cd_Te in CdTe):
        cd_te = self._complex("CdTe", [("sub", "Cd", [0.25] * 3), ("v", "Cd", [0, 0, 0])]).defects[0]
        assert guess_defect_charge_states(cd_te) == [0, 1, 2, 3, 4]
