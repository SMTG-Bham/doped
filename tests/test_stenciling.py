"""
Tests for the ``doped.utils.stenciling`` module.
"""

import os
import random
import unittest
import warnings
from copy import deepcopy

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from pymatgen.core.structure import PeriodicSite
from pymatgen.core.structure_matcher import ElementComparator
from test_utils import EXAMPLE_DIR, STYLE, _print_warning_info, custom_mpl_image_compare

from doped.analysis import DefectParser, defect_site_from_structures
from doped.core import DefectEntry
from doped.thermodynamics import DefectThermodynamics
from doped.utils.configurations import apply_s2_to_s1_transformation
from doped.utils.displacements import plot_site_displacements

# use doped efficiency functions for speed in structure-matching testing
from doped.utils.efficiency import (
    Structure,
    StructureMatcher_scan_stol,
    get_element_min_max_bond_length_dict,
)
from doped.utils.parsing import (
    check_atom_mapping_far_from_defect,
    get_composition_diff,
    get_point_defect_types_and_site_indices,
    get_site_mappings,
)
from doped.utils.stenciling import get_defect_in_supercell
from doped.utils.supercells import min_dist
from doped.utils.symmetry import apply_symm_op_to_struct, get_sga, remove_translation_drift

mpl.use("Agg")  # don't show interactive plots if testing from CLI locally

_DISP_STYLE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../doped/utils/displacement.mplstyle"
)

# Note: If we needed more tests, useful test cases could be to stencil split vacancies
# Note: If we wanted more invariant / noise-tolerant tests, could implement some energy-based tests (e.g.
# Madelung energies)


def _get_sorted_nn_distances(structure, frac_coords, n_neighbours=12):
    """
    Get the sorted nearest-neighbour distances around a given fractional
    coordinate position in a structure.

    Returns the ``n_neighbours`` shortest distances from the position to atoms
    in the structure (accounting for PBC).
    """
    all_dists = structure.lattice.get_all_distances(structure.frac_coords, [frac_coords]).ravel()
    # exclude zero distances (for interstitial/substitution defects)
    return np.sort(all_dists[all_dists > 1e-2])[:n_neighbours]


def plot_stenciled_vs_original_displacements(stenciled_entry: DefectEntry, original_entry: DefectEntry):
    """
    Create a 1x2 figure comparing site displacements of the original DFT defect
    entry (left) against the stenciled defect entry (right).

    Args:
        stenciled_entry (DefectEntry):
            The stenciled defect entry.
        original_entry (DefectEntry):
            The original defect entry.
    """
    with plt.style.context(_DISP_STYLE):
        styled_fig_size = plt.rcParams["figure.figsize"]
        styled_font_size = plt.rcParams["font.size"]
        fig, axes = plt.subplots(
            1, 2, figsize=(2 * styled_fig_size[0], styled_fig_size[1]), sharey=True, sharex=False
        )
        for ax, entry, title in zip(
            axes, [original_entry, stenciled_entry], ["Original DFT", "Stenciled"], strict=False
        ):
            plot_site_displacements(entry, ax=ax, style_file=_DISP_STYLE)
            ax.set_title(title, fontsize=styled_font_size)
        axes[1].set_ylabel("")
        axes[1].get_legend().remove()
        fig.subplots_adjust(wspace=0.15)
        # same x-limits on both axes (element-wise min/max of each subplot's auto limits)
        for ax in axes:
            ax.set(xlim=[np.min([ax.get_xlim() for ax in axes]), np.max([ax.get_xlim() for ax in axes])])
    return fig


def _site_matching_input_entry(defect_entry, stenciled_supercell, defect_site):
    """
    Re-pick ``defect_site`` in ``stenciled_supercell`` to be the candidate
    matching ``defect_entry``'s own defect site.

    For a `split` defect -- whose halves are equally valid defect sites --
    ``defect_site_from_structures`` can pick a different half for the stenciled
    cell than the input entry did, which shifts the whole distance-to-defect
    axis by the split separation (2.3 Å for ``Se_i_C2``) and makes the two less
    comparable (e.g. when analysing displacement fields). Here we distinguish
    by their sorted neighbour distances, and choose that which best matches the
    original defect site choice.
    """
    # This will likely become unnecessary when defect complexes support is added
    input_nn_dists = _get_sorted_nn_distances(
        defect_entry.defect_supercell, defect_entry.sc_defect_frac_coords
    )
    return min(  # ``defect_site`` is only in the sphere if an atom sits there (i.e. not for a vacancy)
        [defect_site, *stenciled_supercell.get_sites_in_sphere(defect_site.coords, 3.0)],
        key=lambda site: np.abs(
            _get_sorted_nn_distances(stenciled_supercell, site.frac_coords) - input_nn_dists
        ).sum(),
    )


def _make_stenciled_defect_entry(
    defect_entry: DefectEntry, stenciled_supercell: Structure, corresponding_bulk: Structure
) -> DefectEntry:
    """
    Create a copy of ``defect_entry`` with its ``defect_supercell`` and
    ``bulk_supercell`` replaced by the stenciled structures, for use with
    displacement plotting functions.

    Args:
        defect_entry (DefectEntry):
            Original ``DefectEntry`` (with DFT structures).
        stenciled_supercell (Structure):
            Stenciled defect supercell from ``get_defect_in_supercell``.
        corresponding_bulk (Structure):
            Corresponding bulk supercell from ``get_defect_in_supercell``.

    Returns:
        A deepcopy of ``defect_entry`` with updated supercell structures and
        defect site fractional coordinates.
    """
    stenciled_entry = deepcopy(defect_entry)
    stenciled_entry.defect_supercell = stenciled_supercell
    stenciled_entry.bulk_supercell = corresponding_bulk
    (
        defect_site,
        _,
        defect_site_in_bulk,
        _,
        bulk_site_index,
        _,
        _,
    ) = defect_site_from_structures(
        stenciled_supercell, corresponding_bulk, return_all_info=True, _parameter_order_warn=False
    )
    defect_site = _site_matching_input_entry(defect_entry, stenciled_supercell, defect_site)
    stenciled_entry.defect_supercell_site = defect_site
    stenciled_entry.sc_defect_frac_coords = defect_site.frac_coords
    # pop any previously-calculated site displacement data, and per-constituent (defect complex) site info
    # of the original supercells (re-parsed for the stenciled supercells when needed):
    for key in ("site_displacements", "bulk_sites", "defect_site_indices", "bulk_site_indices"):
        stenciled_entry.calculation_metadata.pop(key, None)
    stenciled_entry.calculation_metadata["bulk_site"] = (
        defect_site_in_bulk
        if bulk_site_index is None  # interstitial
        else corresponding_bulk[bulk_site_index]
    )
    return stenciled_entry


def _validate_stenciled_supercell(
    stenciled_supercell: Structure,
    defect_entry: DefectEntry,
    target_supercell: Structure,
    corresponding_bulk: Structure,
    min_dist_tol_factor: float = 0.85,
    check_exact_bulk_match: bool = False,
):
    """
    Validate the physical correctness of a stenciled defect supercell using
    checks that are invariant to the structural coordinate basis (if
    ``check_exact_bulk_match`` is ``False``).

    Args:
        stenciled_supercell (Structure):
            The generated stenciled defect supercell.
        defect_entry (DefectEntry):
            The original ``DefectEntry``.
        target_supercell (Structure):
            The target bulk supercell structure.
        corresponding_bulk (Structure):
            The bulk supercell, corresponding to the stenciled supercell,
            returned by ``get_defect_in_supercell``.
        min_dist_tol_factor (float):
            Tolerance factor for minimum bond length. Default = 0.85.
        check_exact_bulk_match (bool):
            Whether to check for an exact match (without reduction to the
            primitive cell) between the output bulk supercell and the target
            supercell. Default = ``False``.
    """
    orig_supercell = defect_entry.defect_supercell
    bulk_min_bond_length = min_dist(defect_entry.bulk_supercell)
    orig_supercell, _shifted_defect_frac_coords = remove_translation_drift(  # coords unused; the defect
        orig_supercell,  # site is re-derived from the drift-corrected structures for both cells below
        defect_entry.bulk_supercell,
        np.array(defect_entry.sc_defect_frac_coords),
    )
    bulk_min_dist_tol = bulk_min_bond_length * min_dist_tol_factor

    # 1. Lattice check: stenciled supercell lattice matches target
    np.testing.assert_allclose(
        stenciled_supercell.lattice.matrix,
        target_supercell.lattice.matrix,
        atol=1e-4,
        err_msg="Stenciled supercell lattice does not match target supercell lattice",
    )

    # 2. Composition check: defect type and composition difference are correct
    comp_diff = get_composition_diff(stenciled_supercell, target_supercell)
    orig_comp_diff = get_composition_diff(orig_supercell, defect_entry.bulk_supercell)
    assert comp_diff == orig_comp_diff, f"Composition diff mismatch: {comp_diff} != {orig_comp_diff}"

    # 3. Min bond length preservation: stenciled min dist >= original * tolerance
    stenciled_min_dist = min_dist(stenciled_supercell)
    orig_defect_min_dist = min_dist(orig_supercell)
    assert stenciled_min_dist >= min(orig_defect_min_dist, bulk_min_dist_tol) * 0.999, (
        f"Stenciled min dist ({stenciled_min_dist:.3f} Å) < original "
        f"({orig_defect_min_dist:.3f} Å) and bulk min dist tol "
        f"({bulk_min_bond_length:.3f} Å * {min_dist_tol_factor})"
    )  # we multiply min by 0.999 to account for small numerical differences

    stenciled_defect_site = defect_site_from_structures(
        stenciled_supercell, corresponding_bulk, _parameter_order_warn=False
    )
    assert isinstance(stenciled_defect_site, PeriodicSite)  # typing
    stenciled_defect_frac_coords = stenciled_defect_site.frac_coords

    # 4. Check atom displacements vs corresponding_bulk, away from defect site:
    assert check_atom_mapping_far_from_defect(
        bulk_supercell=corresponding_bulk,
        defect_supercell=stenciled_supercell,
        defect_coords=stenciled_defect_frac_coords,
        displacement_tol=0.25,  # less than 0.25 Å displacement from bulk site, outside of defect WZ region
    )

    # 5. Defect nearest-neighbour distances preserved:
    # Find the actual defect position in the stenciled supercell by comparing with the corresponding
    # bulk supercell:
    # the defect site is determined here with the same function used for the stenciled supercell above,
    # rather than from the stored ``sc_defect_frac_coords``, so that the two sides make the same choice
    # (e.g. for a `split` defect -- whose two halves are equally valid defect sites -- likely
    # unnecessary when defect complex support added):
    orig_defect_site = defect_site_from_structures(
        orig_supercell, defect_entry.bulk_supercell, _parameter_order_warn=False
    )
    assert isinstance(orig_defect_site, PeriodicSite)  # typing
    orig_nn_dists = _get_sorted_nn_distances(orig_supercell, orig_defect_site.frac_coords)
    stenciled_nn_dists = _get_sorted_nn_distances(stenciled_supercell, stenciled_defect_frac_coords)
    # The first few NN (=12 by default here) distances from the defect site should be preserved,
    # as this local geometry should be effectively fixed (assuming sufficiently large target supercell)
    np.testing.assert_allclose(
        stenciled_nn_dists,
        orig_nn_dists,
        atol=0.01,
        err_msg="Core defect nearest-neighbour distances not preserved",
    )

    # 6. Bulk supercell validation: corresponding_bulk should match target
    assert StructureMatcher_scan_stol(
        target_supercell,
        corresponding_bulk,
        "fit",
        max_stol=0.02,
        comparator=ElementComparator(),
        primitive_cell=True,  # should always match when allowing reduction to primitive cell
    ), "Corresponding bulk does not match target bulk supercell"

    if check_exact_bulk_match:  # check if the bulk supercells are the exact same (same basis definition)
        assert StructureMatcher_scan_stol(
            target_supercell,
            corresponding_bulk,
            "fit",
            max_stol=0.02,
            comparator=ElementComparator(),
            primitive_cell=False,  # check match of primitive cell tiling in the supercells
        ), "Corresponding bulk does not _exactly_ match target bulk supercell"


class DefectStencilingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Se_example_dir = os.path.join(EXAMPLE_DIR, "Se")
        cls.Se_20A_bulk_supercell = Structure.from_file(f"{cls.Se_example_dir}/Se_20Å_Supercell_POSCAR")
        cls.Se_222_expanded_supercell = Structure.from_file(
            f"{cls.Se_example_dir}/Se_222_Expanded_Supercell_POSCAR"
        )
        cls.Se_intrinsic_thermo = DefectThermodynamics.from_json(
            f"{cls.Se_example_dir}/Se_Intrinsic_Thermo.json.gz"
        )
        cls.Se_extrinsic_thermo = DefectThermodynamics.from_json(
            f"{cls.Se_example_dir}/Se_Amalgamated_Extrinsic_Thermo.json.gz"
        )
        cls.Se_old_new_names_dict = {
            "vac_1_Se": "v_Se",
            "Int_Se_1": "Se_i_C2",
            "sub_1_H_on_Se": "H_Se",
            "inter_1_F": "F_i_C2",
        }
        for thermo in [cls.Se_intrinsic_thermo, cls.Se_extrinsic_thermo]:
            for old_name in list(thermo.defect_entries.keys()):
                name = old_name
                for key, val in cls.Se_old_new_names_dict.items():
                    name = name.replace(key, val)
                thermo.defect_entries[name] = thermo.defect_entries.pop(old_name)

        cls.single_MgO_dp = DefectParser.from_paths(
            defect_path=os.path.join(EXAMPLE_DIR, "MgO/Defects/Pre_Calculated_Results/Mg_O_+2/vasp_std"),
            bulk_path=os.path.join(EXAMPLE_DIR, "MgO/Defects/Pre_Calculated_Results/MgO_bulk/vasp_std"),
            dielectric=9.9934,
        )

    def _run_stenciling_loop(
        self,
        target_supercell,
        test_files_tag,
        name_split_tag,
        get_input_fn=None,
        check_exact_bulk_match=True,
        reference_fn=None,
    ):
        """
        Common loop for Se stenciling tests.

        Iterates over all defect entries with matching reference supercell
        files, runs ``get_defect_in_supercell``, checks for no unexpected
        warnings, validates the stenciled supercell, and checks bulk
        consistency across defects.

        Args:
            target_supercell (Structure):
                Target supercell for stenciling.
            test_files_tag (str):
                Substring to identify reference POSCAR files (e.g.
                ``"20Å_Stenciled"``).
            name_split_tag (str):
                String used to split the filename to recover the defect name
                (e.g. ``"_20Å"``).
            get_input_fn (callable | None):
                Maps a ``DefectEntry`` to the first argument of
                ``get_defect_in_supercell`` (allowing easy switching between
                ``DefectEntry`` or ``Structure`` inputs). Defaults to the
                identity (i.e. passes the ``DefectEntry`` directly).
            check_exact_bulk_match (bool):
                Passed to ``_validate_stenciled_supercell``. Default ``True``.
            reference_fn (callable | None):
                Optional ``(name, stenciled_supercell) -> None`` callable for
                per-defect reference structure comparison.
        """
        if get_input_fn is None:

            def get_input_fn(defect_entry):
                return defect_entry  # just input ``defect_entry`` as is

        test_supercells = [i for i in os.listdir(self.Se_example_dir) if test_files_tag in i]
        previous_bulk = None
        for name, defect_entry in (
            self.Se_intrinsic_thermo.defect_entries | self.Se_extrinsic_thermo.defect_entries
        ).items():
            if name in [i.split(name_split_tag)[0] for i in test_supercells]:
                print(f"Testing {name}")
                with warnings.catch_warnings(record=True) as w:
                    expanded_defect_supercell, corresponding_bulk = get_defect_in_supercell(
                        get_input_fn(defect_entry), target_supercell
                    )
                _print_warning_info(w)
                assert not any("Note that the atomic position" in str(warning.message) for warning in w)
                assert not any("Note that the stenciled" in str(warning.message) for warning in w)
                _validate_stenciled_supercell(
                    expanded_defect_supercell,
                    defect_entry,
                    target_supercell,
                    corresponding_bulk,
                    check_exact_bulk_match=check_exact_bulk_match,
                )
                if previous_bulk is not None:  # check same bulk structure output in each case here
                    assert StructureMatcher_scan_stol(
                        previous_bulk, corresponding_bulk, "fit", primitive_cell=False, max_stol=0.02
                    )
                previous_bulk = corresponding_bulk
                if reference_fn is not None:
                    reference_fn(name, expanded_defect_supercell)

    def test_Se_20_A_supercell(self):
        """
        Tests stenciling from the original 13.0 x 13.0 x 14.9 Å 81-atom Se
        supercell to a 20.5 x 20.0 x 20.3 Å 234-atom Se supercell.

        234-atom supercell was generated from ``DefectsGenerator(prim_Se,
        supercell_gen_kwargs={"min_dist":20})``. These supercells were
        explicitly tested by performing hybrid DFT relaxations and comparing to
        directly-generated defects (see https://doi.org/10.1039/D4EE04647A).
        Note: previously we got non-tile-matching supercells for this 20Å
        target_supercell (raising "Note that the atomic position basis..."
        warnings), but updated pre-stenciling re-orientation now returns
        tile-matching supercells.
        """
        # Note: Direct structure comparisons are the most sensitive tests here, and can break with
        # updated edge-site handling -- which may be fine if _validate_stenciled_supercell passes.
        # stenciled.to(f"{self.Se_example_dir}/{name}_20Å_Stenciled_POSCAR")  # update refs

        def reference_fn(name, stenciled):
            reference_struct = Structure.from_file(f"{self.Se_example_dir}/{name}_20Å_Stenciled_POSCAR")
            # faster with ``primitive_cell=False`` when primitive reduction not possible:
            assert StructureMatcher_scan_stol(reference_struct, stenciled, "fit", primitive_cell=False)

        self._run_stenciling_loop(
            self.Se_20A_bulk_supercell, "20Å_Stenciled", "_20Å", reference_fn=reference_fn
        )

    def test_Se_20_A_supercell_structure_tuple_input(self):
        """
        Same as ``test_Se_20_A_supercell`` but using a ``(defect_supercell,
        bulk_supercell)`` tuple as input to ``get_defect_in_supercell``, with
        defect fractional coordinates determined automatically.
        """

        def reference_fn(name, stenciled):
            reference_struct = Structure.from_file(f"{self.Se_example_dir}/{name}_20Å_Stenciled_POSCAR")
            # faster with ``primitive_cell=False`` when primitive reduction not possible:
            assert StructureMatcher_scan_stol(reference_struct, stenciled, "fit", primitive_cell=False)

        self._run_stenciling_loop(
            self.Se_20A_bulk_supercell,
            "20Å_Stenciled",
            "_20Å",
            get_input_fn=lambda de: (de.defect_supercell, de.bulk_supercell),
            reference_fn=reference_fn,
        )

    def test_Se_20_A_supercell_structure_tuple_with_frac_coords_input(self):
        """
        Same as ``test_Se_20_A_supercell`` but using a ``(defect_supercell,
        bulk_supercell, defect_frac_coords)`` tuple as input to
        ``get_defect_in_supercell``, with defect fractional coordinates
        provided explicitly.
        """

        def reference_fn(name, stenciled):
            reference_struct = Structure.from_file(f"{self.Se_example_dir}/{name}_20Å_Stenciled_POSCAR")
            # faster with ``primitive_cell=False`` when primitive reduction not possible:
            assert StructureMatcher_scan_stol(reference_struct, stenciled, "fit", primitive_cell=False)

        self._run_stenciling_loop(
            self.Se_20A_bulk_supercell,
            "20Å_Stenciled",
            "_20Å",
            get_input_fn=lambda de: (
                de.defect_supercell,
                de.bulk_supercell,
                de.sc_defect_frac_coords,
            ),
            reference_fn=reference_fn,
        )

    def test_Se_222_expanded_supercell(self):
        """
        Tests stenciling from the original 13.0 x 13.0 x 14.9 Å 81-atom Se
        supercell to a 2x2x2 expansion of this cell; 26.0 x 26.0 x 29.8 Å
        648-atom supercell.

        These supercells were explicitly tested by performing hybrid DFT
        relaxations and comparing to directly-generated defects (see
        https://doi.org/10.1039/D4EE04647A).
        """
        # Note: Direct structure comparisons are the most sensitive tests here, and can break with
        # updated edge-site handling -- which may be fine if _validate_stenciled_supercell passes.
        # stenciled.to(f"{self.Se_example_dir}/{name}_222_Exp_Stenciled_POSCAR")  # update refs

        def reference_fn(name, stenciled):
            reference_struct = Structure.from_file(
                f"{self.Se_example_dir}/{name}_222_Exp_Stenciled_POSCAR"
            )
            ref_dict = get_element_min_max_bond_length_dict(reference_struct)
            stenciled_dict = get_element_min_max_bond_length_dict(stenciled)
            for elt in ref_dict:
                assert np.allclose(ref_dict[elt], stenciled_dict[elt], atol=1e-3)

        self._run_stenciling_loop(
            self.Se_222_expanded_supercell, "222_Exp_Stenciled", "_222", reference_fn=reference_fn
        )

    def test_edge_tol_min_dist_tol_ranges_and_warning_factor(self):
        """
        Test the usage of ``edge_tol_range`` and ``min_dist_tol_range`` inputs
        to ``get_defect_in_supercell`` for Se defects stenciled to the same 20Å
        supercell.

        234-atom supercell was generated from ``DefectsGenerator(prim_Se,
        supercell_gen_kwargs={"min_dist":20})``.
        """
        defect_entry = self.Se_intrinsic_thermo.defect_entries["Se_i_C2_-2"]
        expanded_defect_supercell, corresponding_bulk = get_defect_in_supercell(
            defect_entry, self.Se_20A_bulk_supercell, edge_tol_range=0.001
        )  # tight edge_tol_range, still fine here
        _validate_stenciled_supercell(
            expanded_defect_supercell,
            defect_entry,
            self.Se_20A_bulk_supercell,
            corresponding_bulk,
            check_exact_bulk_match=True,
        )

        with pytest.raises(RuntimeError) as exc:
            expanded_defect_supercell, corresponding_bulk = get_defect_in_supercell(
                defect_entry, self.Se_20A_bulk_supercell, min_dist_tol_factor_range=0.99
            )
        assert (
            "Minimum interatomic distance (2.24 Å) near the edge (within 3.80 Å) of the target cell is "
            "less than the minimum distance tolerance (2.34 Å), indicating a fatal issue with the "
            "stenciling process. Aborting" in str(exc.value)
        )
        # the successful stenciling of this defect entry is tested in ``test_Se_20_A_supercell``

        with warnings.catch_warnings(record=True) as w:
            expanded_defect_supercell, corresponding_bulk = get_defect_in_supercell(
                defect_entry, self.Se_20A_bulk_supercell, min_dist_warning_tol_factor=0.99
            )
        _print_warning_info(w)
        assert any(
            "Note that the generated stenciled structure has a minimum interatomic distance of 2.15 Å "
            "near the cell edge (within 2.36 Å), smaller than the warning threshold (0.99 of the bulk "
            "minimum interatomic distance (2.36 Å) = 2.34 Å). Some remnant structural noise is of course "
            "expected when stenciling with relatively small original/target supercells, so consider if "
            "this is reasonable for your system!" in str(warning.message)
            for warning in w
        )
        _validate_stenciled_supercell(
            expanded_defect_supercell,
            defect_entry,
            self.Se_20A_bulk_supercell,
            corresponding_bulk,
            check_exact_bulk_match=True,  # we now get tiling match with latest stenciling code
        )

    def test_orientation_template_radii_range(self):
        """
        Test the usage of ``orientation_template_radii_range`` input to
        ``get_defect_in_supercell``, scanning over sphere-radius scale factors
        for the pre-orientational matching step.
        """
        defect_entry = self.Se_intrinsic_thermo.defect_entries.get("v_Se_0")

        # With a very tiny radius, no atoms are found -> no transformation found -> fallback to using
        # the unoriented big super-supercell -> for the Se 20Å case, this triggers bulk mismatch warning
        with warnings.catch_warnings(record=True) as w:
            stenciled_supercell, corresponding_bulk = get_defect_in_supercell(
                defect_entry, self.Se_20A_bulk_supercell, orientation_template_radii_range=[0.01]
            )
        _print_warning_info(w)
        assert any(
            "Note that the atomic position basis of the generated defect/bulk supercell differs"
            in str(warning.message)
            for warning in w
        )
        # Stenciled supercell is still physically valid, just with a different atomic position basis:
        _validate_stenciled_supercell(
            stenciled_supercell,
            defect_entry,
            self.Se_20A_bulk_supercell,
            corresponding_bulk,
            check_exact_bulk_match=False,  # different basis expected here
        )

        # Scanning over radii (0.01 finds no atoms -> no match, 0.8 finds match) avoids the warning:
        with warnings.catch_warnings(record=True) as w:
            stenciled_supercell, corresponding_bulk = get_defect_in_supercell(
                defect_entry, self.Se_20A_bulk_supercell, orientation_template_radii_range=[0.01, 0.8]
            )
        _print_warning_info(w)
        assert not any(
            "Note that the atomic position basis of the generated defect/bulk supercell differs"
            in str(warning.message)
            for warning in w
        )
        _validate_stenciled_supercell(
            stenciled_supercell,
            defect_entry,
            self.Se_20A_bulk_supercell,
            corresponding_bulk,
            check_exact_bulk_match=True,
        )

    @custom_mpl_image_compare(filename="Se_v_Se_0_stenciled_vs_original_displacements.png", style=STYLE)
    def test_stenciling_displacement_plot_v_Se_0_20A(self):
        """
        Test 1x2 displacement comparison plot for ``v_Se_0`` stenciled to 20Å
        supercell.

        Left panel: site displacements of the stenciled defect supercell
        relative to the corresponding bulk. Right panel: original DFT defect
        entry displacements.
        The two panels should show very similar patterns, validating the
        stenciling algorithm.
        """
        defect_entry = self.Se_intrinsic_thermo.defect_entries.get("v_Se_0")
        stenciled_supercell, corresponding_bulk = get_defect_in_supercell(
            defect_entry, self.Se_20A_bulk_supercell
        )
        stenciled_entry = _make_stenciled_defect_entry(
            defect_entry, stenciled_supercell, corresponding_bulk
        )
        return plot_stenciled_vs_original_displacements(stenciled_entry, defect_entry)

    @custom_mpl_image_compare(filename="Se_i_C2_0_stenciled_vs_original_displacements.png", style=STYLE)
    def test_stenciling_displacement_plot_Se_i_C2_0_20A(self):
        """
        Test 1x2 displacement comparison plot for ``Se_i_C2_0`` stenciled to
        20Å supercell.
        """
        defect_entry = self.Se_intrinsic_thermo.defect_entries.get("Se_i_C2_0")
        stenciled_supercell, corresponding_bulk = get_defect_in_supercell(
            defect_entry, self.Se_20A_bulk_supercell
        )
        stenciled_entry = _make_stenciled_defect_entry(
            defect_entry, stenciled_supercell, corresponding_bulk
        )
        return plot_stenciled_vs_original_displacements(stenciled_entry, defect_entry)

    @custom_mpl_image_compare(filename="H_Se_-1_stenciled_vs_original_displacements.png", style=STYLE)
    def test_stenciling_displacement_plot_H_Se_m1_20A(self):
        """
        Test 1x2 displacement comparison plot for ``H_Se_-1`` stenciled to 20Å
        supercell.
        """
        defect_entry = self.Se_extrinsic_thermo.defect_entries.get("H_Se_-1")
        stenciled_supercell, corresponding_bulk = get_defect_in_supercell(
            defect_entry, self.Se_20A_bulk_supercell
        )
        stenciled_entry = _make_stenciled_defect_entry(
            defect_entry, stenciled_supercell, corresponding_bulk
        )
        return plot_stenciled_vs_original_displacements(stenciled_entry, defect_entry)

    @custom_mpl_image_compare(filename="Mg_O_+2_stenciled_vs_original_displacements.png", style=STYLE)
    def test_stenciling_displacement_plot_Mg_O_plus2(self):
        """
        Test stenciling with ``Mg_O_+2``; previously a failure case (issues
        with target composition handling).

        Example MgO data is from a cubic 12 Å cell (90° angles), while this
        uses a FCC-like 12 Å cell with ~62.5° angles as the stenciling target,
        which also has a different volume per atom!
        """
        from doped.generation import get_ideal_supercell_matrix

        # non-encompassing cell first:
        prim_MgO = Structure.from_file(os.path.join(EXAMPLE_DIR, "MgO/Input_files/prim_struc_POSCAR"))
        target_supercell = prim_MgO * get_ideal_supercell_matrix(structure=prim_MgO, min_image_distance=15)

        with warnings.catch_warnings(record=True) as w:
            stenciled_supercell, corresponding_bulk = get_defect_in_supercell(
                self.single_MgO_dp.defect_entry,
                target_supercell,
            )
        _print_warning_info(w)
        assert not any("Note that the atomic position" in str(warning.message) for warning in w)
        assert not any("Note that the stenciled" in str(warning.message) for warning in w)
        stenciled_entry = _make_stenciled_defect_entry(
            self.single_MgO_dp.defect_entry, stenciled_supercell, corresponding_bulk
        )
        return plot_stenciled_vs_original_displacements(stenciled_entry, self.single_MgO_dp.defect_entry)

    @custom_mpl_image_compare(
        filename="Mg_O_+2_stenciled_vs_original_displacements_10_A_cell.png", style=STYLE
    )
    def test_stenciling_displacement_plot_Mg_O_plus2_smaller_target(self):
        """
        Test stenciling with ``Mg_O_+2``; now using a target supercell which is
        smaller (10 Å min image distance) than the original 12 Å cubic
        supercell.
        """
        from doped.generation import get_ideal_supercell_matrix

        # non-encompassing cell first:
        prim_MgO = Structure.from_file(os.path.join(EXAMPLE_DIR, "MgO/Input_files/prim_struc_POSCAR"))
        target_supercell = prim_MgO * get_ideal_supercell_matrix(structure=prim_MgO, min_image_distance=10)

        with warnings.catch_warnings(record=True) as w:
            stenciled_supercell, corresponding_bulk = get_defect_in_supercell(
                self.single_MgO_dp.defect_entry,
                target_supercell,
            )
        _print_warning_info(w)
        assert not any("Note that the atomic position" in str(warning.message) for warning in w)
        assert not any("Note that the stenciled" in str(warning.message) for warning in w)
        stenciled_entry = _make_stenciled_defect_entry(
            self.single_MgO_dp.defect_entry, stenciled_supercell, corresponding_bulk
        )
        return plot_stenciled_vs_original_displacements(stenciled_entry, self.single_MgO_dp.defect_entry)

    def test_orientation_orbit_invariance(self):
        """
        Test that the stenciled output is invariant to which member of the host
        point group orbit the preemptive orientation matching in
        ``get_defect_in_supercell`` lands on.
        """
        from doped.generation import get_ideal_supercell_matrix

        prim_MgO = Structure.from_file(os.path.join(EXAMPLE_DIR, "MgO/Input_files/prim_struc_POSCAR"))
        target_supercell = prim_MgO * get_ideal_supercell_matrix(structure=prim_MgO, min_image_distance=10)
        defect_entry = self.single_MgO_dp.defect_entry

        def _sorted_displacements(stenciled_supercell, corresponding_bulk):
            return np.sort(
                [
                    dist
                    for dist, _i, _j in get_site_mappings(
                        stenciled_supercell, corresponding_bulk, allow_duplicates=True, threshold=np.inf
                    )
                    if dist is not None
                ]
            )

        ref_stenciled_supercell, ref_bulk = get_defect_in_supercell(defect_entry, target_supercell)
        ref_displacements = _sorted_displacements(ref_stenciled_supercell, ref_bulk)
        assert ref_displacements[-1] > 0.05  # some relaxation is retained; i.e. the test is not vacuous

        # space group operations of the bulk supercell in its fractional basis (integer rotations, so can
        # be applied without changing the lattice); excluding the pure translations, which don't re-orient
        # (and the identity is the reference above):
        symm_ops = [
            symm_op
            for symm_op in get_sga(defect_entry.bulk_supercell).get_symmetry_operations()
            if not np.allclose(symm_op.rotation_matrix, np.eye(3))
        ]
        for symm_op in random.Random(42).sample(symm_ops, 4):  # seeded, for reproducible failures
            rotated_defect_supercell, rotated_bulk_supercell = (
                apply_symm_op_to_struct(symm_op, struct, fractional=True, rotate_lattice=False)
                for struct in (defect_entry.defect_supercell, defect_entry.bulk_supercell)
            )
            stenciled_supercell, corresponding_bulk = get_defect_in_supercell(
                (
                    rotated_defect_supercell,
                    rotated_bulk_supercell,
                    symm_op.operate(defect_entry.sc_defect_frac_coords),
                ),
                target_supercell,
            )
            assert len(stenciled_supercell) == len(ref_stenciled_supercell)
            np.testing.assert_allclose(
                _sorted_displacements(stenciled_supercell, corresponding_bulk),
                ref_displacements,
                atol=1e-6,
            )  # retained relaxation independent of initial orientations (as we scan over all candidate
            # orientations in ``_get_max_retained_relaxation_symm_op``

    def test_complex_stenciling(self):
        """
        Test stenciling of defect complexes, here pairs of Cd vacancies (or a
        Cd vacancy and a Te-on-Cd antisite) in CdTe, with the complex midpoint
        given as the defect position.

        Previously failed with an ``IndexError`` for complexes with two or more
        net vacancies, and when the expanded original supercell did not fully
        encompass the target supercell (here for the 60° 54-atom supercell).
        Also tests that the warning is raised for complexes which do not fit
        within the target supercell, and not for one which fits within the
        target supercell but not the original supercell.
        """
        from doped.generation import get_ideal_supercell_matrix

        prim_CdTe = Structure.from_file(os.path.join(EXAMPLE_DIR, "CdTe/relaxed_primitive_POSCAR"))
        supercells = {  # 54, 78 and 180 atoms, with minimum image distances of 13.9, 15.3 and 20.2 Å
            min_dist: prim_CdTe * get_ideal_supercell_matrix(prim_CdTe, min_image_distance=min_dist)
            for min_dist in [10, 15, 20]
        }

        def _complex_input(bulk, separation, antisite=False):  # (defect, bulk, complex midpoint) input
            idx = bulk.indices_from_symbol("Cd")[0]
            other_site = next(  # (periodic image of a) Cd site at the given separation from the first
                site
                for site in bulk.get_neighbors(bulk[idx], separation + 0.01)
                if site.specie.symbol == "Cd" and abs(site.nn_distance - separation) < 0.01
            )
            midpoint = bulk.lattice.get_fractional_coords((bulk[idx].coords + other_site.coords) / 2)
            defect_supercell = bulk.copy()
            if antisite:  # v_Cd + Te_Cd, otherwise v_Cd + v_Cd
                defect_supercell.replace(other_site.index, "Te")
            defect_supercell.remove_sites([idx] if antisite else [idx, other_site.index])
            return defect_supercell, bulk, midpoint

        for bulk_supercell, target_supercell, separation in [
            (supercells[10], supercells[15], 4.62),  # 54 -> 78 atoms; previously ``IndexError``
            (supercells[10], supercells[20], 6.54),  # 54 -> 180 atoms; previously not fully encompassed
            (supercells[20], supercells[15], 8.01),  # 180 -> 78 atoms; largest separation which fits
            (supercells[10], supercells[20], 9.25),  # 54 -> 180 atoms; only fits in the target supercell
        ]:
            with warnings.catch_warnings(record=True) as w:
                stenciled_supercell, corresponding_bulk = get_defect_in_supercell(
                    _complex_input(bulk_supercell, separation), target_supercell
                )
            _print_warning_info(w)
            for message in ["Note that the", "The defect sites identified"]:  # no stenciling warnings
                assert not any(message in str(warning.message) for warning in w)
            assert len(stenciled_supercell) == len(target_supercell) - 2
            assert len(corresponding_bulk) == len(target_supercell)
            defects = get_point_defect_types_and_site_indices(stenciled_supercell, corresponding_bulk)
            assert [defect_type for defect_type, *_ in defects] == ["vacancy", "vacancy"]
            vacancy_idxs = [bulk_idx for _, bulk_idx, _ in defects]
            assert [corresponding_bulk[i].specie.symbol for i in vacancy_idxs] == ["Cd", "Cd"]
            assert np.isclose(corresponding_bulk.get_distance(*vacancy_idxs), separation, atol=0.01)

        # 9.25 Å separation is greater than half the minimum image distance of the 54-atom cell (13.9 Å),
        # where the point defects end up 4.62 Å from each other's periodic images (in any orientation):
        for antisite, point_defects_info in [(False, "v_Cd, v_Cd"), (True, "Te_Cd, v_Cd")]:
            with warnings.catch_warnings(record=True) as w:
                get_defect_in_supercell(_complex_input(supercells[20], 9.25, antisite), supercells[10])
            _print_warning_info(w)
            messages = [str(i.message) for i in w if "The defect sites identified" in str(i.message)]
            assert len(messages) == 1
            assert f"({point_defects_info}; with inter-site distances [4.62] Å)" in messages[0]
            assert f"({point_defects_info}; [9.25] Å)" in messages[0]
            assert "does not fit within ``target_supercell``" in messages[0]

    def test_new_lattice_apply_s2_to_s1_transformation(self):
        """
        Test the ``new_lattice`` behaviour and warnings in
        ``apply_s2_to_s1_transformation``.

        The general behaviour of this function is indirectly tested by the many
        integration tests in ``doped``, as well as ``pymatgen`` tests which use
        mostly the same code.
        """
        with warnings.catch_warnings(record=True) as w:
            transformed_struct = apply_s2_to_s1_transformation(
                self.Se_20A_bulk_supercell,
                self.Se_20A_bulk_supercell,
                np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
                np.array([0, 0, 0]),
                [],
                # new_lattice="struct1",  # default when ``new_lattice`` is ``None``, but reverts to
            )  # ``s2_like_s1`` if lattice swap changes the structure

        _print_warning_info(w)
        assert not w

        s2_like_s1_struct = apply_s2_to_s1_transformation(
            self.Se_20A_bulk_supercell,
            self.Se_20A_bulk_supercell,
            np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
            np.array([0, 0, 0]),
            [],
            new_lattice="s2_like_s1",
        )

        assert StructureMatcher_scan_stol(transformed_struct, s2_like_s1_struct, "fit", max_stol=0.01)

        with warnings.catch_warnings(record=True) as w:
            transformed_struct = apply_s2_to_s1_transformation(
                self.Se_20A_bulk_supercell,
                self.Se_20A_bulk_supercell,
                np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
                np.array([0, 0, 0]),
                [],
                new_lattice="struct1",  # uses s1 lattice, but throws warning because it gives an
            )  # inequivalent structure

        _print_warning_info(w)
        assert (
            "The chosen `new_lattice` (struct1) changes the minimum/maximum smallest bond lengths by "
            "more than 1%; i.e. changing the structure, which is typically not desired!"
            in str(w[0].message)
        )

    def test_divacancy_stenciling(self):
        from doped.generation import DefectsGenerator
        from doped.utils.stenciling import get_defect_in_supercell

        CdTe_prim = Structure.from_file("examples/CdTe/relaxed_primitive_POSCAR")
        defect_gen = DefectsGenerator(CdTe_prim, supercell_gen_kwargs={"min_image_distance": 10})
        defect_gen.generate_complex_chains(["v_Cd", "v_Cd"], chain_length=2, max_separation=5.0)

        complex_de = defect_gen["v_Cd-4.62-v_Cd-C2v_0"]
        template_supercell = DefectsGenerator(
            CdTe_prim, supercell_gen_kwargs={"min_image_distance": 20}
        ).bulk_supercell

        stencilled_complex, bulk = get_defect_in_supercell(
            complex_de,
            template_supercell,
        )

        def get_vacancy_indices(defect_supercell, bulk_supercell, tol=0.5):
            """
            Indices of bulk sites with no defect-supercell atom within ``tol``
            Å.
            """
            dists = bulk_supercell.lattice.get_all_distances(
                bulk_supercell.frac_coords, defect_supercell.frac_coords
            )
            return [i for i in range(len(bulk_supercell)) if dists[i].min() > tol], dists

        # check same lattice as target, with exactly two atoms removed
        np.testing.assert_allclose(
            stencilled_complex.lattice.matrix, template_supercell.lattice.matrix, atol=1e-4
        )
        assert len(stencilled_complex) == len(template_supercell) - 2

        # check two missing sites are both Cd
        vac_indices, _dists = get_vacancy_indices(stencilled_complex, bulk)
        assert [bulk[i].specie.symbol for i in vac_indices] == ["Cd", "Cd"]

        # vacancy separation matches the original complex
        orig_vac_indices, _ = get_vacancy_indices(complex_de.defect_supercell, complex_de.bulk_supercell)
        orig_separation = complex_de.bulk_supercell.get_distance(*orig_vac_indices)
        new_separation = bulk.get_distance(*vac_indices)
        assert np.isclose(new_separation, orig_separation, atol=0.01)

        # corresponding bulk matches the target supercell
        assert StructureMatcher_scan_stol(
            template_supercell, bulk, "fit", max_stol=0.02, primitive_cell=True
        )
