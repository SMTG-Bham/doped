"""
Test functions for getting freysoldt and kumagai corrections.

These tests are templated off those originally written by the PyCDT (
https://doi.org/10.1016/j.cpc.2018.01.004)
developers.
"""

import os
import tempfile
import unittest
import warnings
from copy import deepcopy
from functools import cache
from typing import Any
from unittest.mock import patch

import matplotlib as mpl
import numpy as np
import pytest
from monty.serialization import loadfn
from pymatgen.analysis.defects.corrections import freysoldt
from pymatgen.analysis.defects.utils import QModel
from pymatgen.core.entries import ComputedStructureEntry
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import PeriodicSite, Structure
from pymatgen.io.vasp.inputs import Poscar
from pymatgen.io.vasp.outputs import Locpot, Outcar
from test_utils import (
    EXAMPLE_DIR,
    _run_func_and_capture_stdout_warnings,
    custom_mpl_image_compare,
    data_dir,
    module_path,
)

from doped.analysis import DefectParser, DefectsParser, _needs_charge_correction
from doped.core import DefectComplex, DefectEntry, Vacancy
from doped.corrections import (
    get_ccd_correction,
    get_efnv_alignment_error,
    get_freysoldt_correction,
    get_gkfo_correction,
    get_kumagai_correction,
)
from doped.utils.parsing import (
    _get_defect_supercell_sites,
    _update_defect_entry_structure_metadata,
    get_core_potentials_from_outcar,
)
from doped.utils.supercells import (
    _get_complex_min_image_distance_from_matrix,
    _get_unwrapped_complex_frac_coords,
)

mpl.use("Agg")  # don't show interactive plots if testing from CLI locally


class FiniteSizeChargeCorrectionTest(unittest.TestCase):
    """
    Test functions for getting Freysoldt (FNV) and Kumagai (eFNV) corrections.
    """

    def setUp(self):
        self.dielectric = 15.0

        struct = Structure.from_file(os.path.join(data_dir, "VO2_POSCAR"))
        struct.make_supercell(3)
        vac = Vacancy(struct, struct.sites[0], charge=-3)

        ids = vac.defect_structure
        abc = struct.lattice.abc
        bldata = {
            i: np.array([1.0 for _ in np.arange(0.0, lattval, 0.2)]) for i, lattval in enumerate(abc)
        }
        dldata = {
            i: np.array([(-1 - np.cos(2 * np.pi * u / lattval)) for u in np.arange(0.0, lattval, 0.2)])
            for i, lattval in enumerate(abc)
        }
        # load necessary parameters for defect_entry to make use of Freysoldt and Kumagai corrections
        metadata = {
            "bulk_locpot_dict": bldata,
            "defect_locpot_dict": dldata,
            "defect_frac_sc_coords": struct.sites[0].frac_coords,
        }
        bulk_atomic_site_averages, defect_atomic_site_averages = [], []
        defect_site_with_sc_lattice = PeriodicSite(
            struct.sites[0].specie,
            struct.sites[0].coords,
            struct.lattice,
            coords_are_cartesian=True,
        )
        max_dist = 9.6
        pert_amnt = 1.0
        for site_ind, site in enumerate(struct.sites):
            if site.specie.symbol == "O":
                Oval = -30.6825
                bulk_atomic_site_averages.append(Oval)
                if site_ind:
                    dist_to_defect = site.distance_and_image(defect_site_with_sc_lattice)[0]
                    defect_site_val = (
                        Oval - 0.3 + pert_amnt * ((max_dist - dist_to_defect) / max_dist) ** 2
                    )
                    defect_atomic_site_averages.append(defect_site_val)
            else:
                Vval = -51.6833
                bulk_atomic_site_averages.append(Vval)
                if site_ind:
                    dist_to_defect = site.distance_and_image(defect_site_with_sc_lattice)[0]
                    defect_site_val = (
                        Vval - 0.3 + pert_amnt * ((max_dist - dist_to_defect) / max_dist) ** 2
                    )
                    defect_atomic_site_averages.append(defect_site_val)

        metadata.update(
            {
                "bulk_site_potentials": -1 * np.array(bulk_atomic_site_averages),
                "defect_site_potentials": -1 * np.array(defect_atomic_site_averages),
            }
        )

        self.defect_entry = DefectEntry(
            vac,
            charge_state=-3,
            sc_entry=ComputedStructureEntry(
                structure=ids,
                energy=0.0,  # needs to be set, so set to 0.0
            ),
            bulk_entry=ComputedStructureEntry(
                structure=struct,
                energy=0.0,  # needs to be set, so set to 0.0
            ),
            sc_defect_frac_coords=struct.sites[0].frac_coords,
            calculation_metadata=metadata,
        )

    def test_get_freysoldt_correction(self):
        fnv_corr_list = [get_freysoldt_correction(self.defect_entry, self.dielectric)]
        fnv_corr_list.append(get_freysoldt_correction(self.defect_entry, self.dielectric, axis=0))
        fnv_corr_list.append(get_freysoldt_correction(self.defect_entry, self.dielectric, axis=2))
        fnv_corr_list.append(
            get_freysoldt_correction(self.defect_entry, self.dielectric, axis=2, plot=True)[0]
        )

        for fnv_corr in fnv_corr_list:
            assert np.isclose(fnv_corr.correction_energy, 5.4464703687929905)

        # test verbose option:
        with patch("builtins.print") as mock_print:
            get_freysoldt_correction(self.defect_entry, self.dielectric, verbose=True)
        mock_print.assert_called_once_with("Calculated Freysoldt (FNV) correction is 5.446 eV")

        with patch("builtins.print") as mock_print:
            get_freysoldt_correction(self.defect_entry, self.dielectric, verbose=False)
        mock_print.assert_not_called()

    def test_defect_frac_coords_w_get_freysoldt_correction(self):
        defect_coords_kwarg = {"defect_frac_coords": [0.3, 0.4, 0.2]}
        fnv_corr_list = [
            get_freysoldt_correction(self.defect_entry, self.dielectric, **defect_coords_kwarg)
        ]
        fnv_corr_list.append(
            get_freysoldt_correction(self.defect_entry, self.dielectric, plot=True, **defect_coords_kwarg)[
                0
            ]
        )
        for fnv_corr in fnv_corr_list:
            assert np.isclose(fnv_corr.correction_energy, 7.49969540051394)

    def test_get_kumagai_correction(self):
        efnv_corr_list = [get_kumagai_correction(self.defect_entry, self.dielectric)]
        efnv_corr_list.append(get_kumagai_correction(self.defect_entry, self.dielectric, plot=True)[0])
        for efnv_corr in efnv_corr_list:
            assert np.isclose(efnv_corr.correction_energy, 1.2651776920778381)

        # test verbose option:
        with patch("builtins.print") as mock_print:
            get_kumagai_correction(self.defect_entry, self.dielectric, verbose=True)
        mock_print.assert_called_once_with("Calculated Kumagai (eFNV) correction is 1.265 eV")

        with patch("builtins.print") as mock_print:
            get_kumagai_correction(self.defect_entry, self.dielectric, verbose=False)
        mock_print.assert_not_called()

    def test_defect_coords_w_get_kumagai_correction(self):
        defect_coords_kwarg = {"defect_coords": [0.3, 0.4, 0.2]}
        efnv_corr_list = [
            get_kumagai_correction(self.defect_entry, self.dielectric, **defect_coords_kwarg)
        ]
        efnv_corr_list.append(
            get_kumagai_correction(self.defect_entry, self.dielectric, plot=True, **defect_coords_kwarg)[0]
        )
        for efnv_corr in efnv_corr_list:
            assert np.isclose(efnv_corr.correction_energy, 1.1194286233529542)

    def test_multiple_point_charges_w_get_kumagai_correction(self):
        """
        Test modelling the defect charge as multiple point charges in the eFNV
        correction, with ``point_charges``.
        """
        q = self.defect_entry.charge_state
        coords = np.array(self.defect_entry.sc_defect_frac_coords)
        single_corr = get_kumagai_correction(self.defect_entry, self.dielectric, verbose=False)

        # splitting the charge in two, 0.2 Å apart, closely reproduces the single point charge:
        shift = np.array([0.1 / self.defect_entry.sc_entry.structure.lattice.a, 0, 0])
        split_charges = [(q / 2, coords - shift), (q / 2, coords + shift)]
        split_corr = get_kumagai_correction(
            self.defect_entry, self.dielectric, verbose=False, point_charges=split_charges
        )
        assert np.isclose(split_corr.correction_energy, single_corr.correction_energy, atol=5e-4)
        assert split_corr.metadata["point_charges"] == [(qi, list(fc)) for qi, fc in split_charges]
        # likewise with the ``DefectEntry`` method (which also updates ``DefectEntry.corrections``):
        entry_split_corr = self.defect_entry.get_kumagai_correction(
            self.dielectric, point_charges=split_charges, verbose=False
        )
        assert np.isclose(entry_split_corr.correction_energy, split_corr.correction_energy, atol=1e-10)
        assert entry_split_corr.metadata["point_charges"] == split_corr.metadata["point_charges"]
        assert np.isclose(
            self.defect_entry.corrections["kumagai_charge_correction"], split_corr.correction_energy
        )

        # split-vacancy-like [V-V_i-V]^-3 model, with an anisotropic dielectric tensor
        aniso_dielectric = np.array([[12.0, 1.5, 0.0], [1.5, 9.0, -2.0], [0.0, -2.0, 20.0]])
        nn_v_coords = np.array([0.0, 0.09978070333333333, 0.09978070333333333])
        for point_charges in [
            [(-3, coords), (3, (coords + nn_v_coords) / 2), (-3, nn_v_coords)],
            [
                (-3, nn_v_coords + np.array([1, 0, -1])),
                (-3, coords),
                (3, (coords + nn_v_coords) / 2 + np.array([0, 1, 0])),
            ],
        ]:  # independent of the ordering and periodic images of the input point charges
            three_site_corr = get_kumagai_correction(
                self.defect_entry, aniso_dielectric, verbose=False, point_charges=point_charges
            )
            efnv_corr_obj = three_site_corr.metadata["pydefect_ExtendedFnvCorrection"]
            # matches an independent pymatgen ``EwaldSummation`` calculation:
            assert np.isclose(efnv_corr_obj.point_charge_correction, 1.0993703688, atol=1e-8)
            assert np.isclose(three_site_corr.correction_energy, 1.2856151718, atol=1e-8)

        for point_charges, message in [
            ([(-1, coords), (-1, nn_v_coords)], "does not match the total defect charge state"),
            ([(-1.5, coords), (-1.5, coords + np.array([1, 0, 0]))], "coincident"),  # periodic images
            ([(-1.5, coords), (-1.5, coords + shift / 4)], "coincident"),  # 0.05 Å apart
        ]:
            with pytest.raises(ValueError, match=message):
                get_kumagai_correction(
                    self.defect_entry, self.dielectric, verbose=False, point_charges=point_charges
                )

    def test_multiple_point_charges_w_get_freysoldt_correction(self):
        """
        Test modelling the defect charge as multiple (Gaussian) charges in the
        FNV correction, with ``point_charges``.
        """
        q = self.defect_entry.charge_state
        coords = np.array(self.defect_entry.sc_defect_frac_coords)
        lattice = self.defect_entry.sc_entry.structure.lattice
        aniso_dielectric = np.diag([10.0, 15.0, 25.0])
        rng = np.random.default_rng(0)
        locpots = [
            Locpot(Poscar(self.defect_entry.sc_entry.structure), {"total": rng.normal(size=(24, 28, 32))})
            for _ in range(2)
        ]

        # a single charge reproduces the ``pymatgen-analysis-defects`` FNV correction (to its 6 dp rounding
        # of the electrostatic energy), including for non-Gaussian model charges. Compared at the origin,
        # as ``pymatgen-analysis-defects`` <= 2026.10.24 otherwise takes the next grid plane above the
        # given coordinates as the defect position:
        origin = np.zeros(3)
        for dielectric, q_model in [
            (self.dielectric, None),
            (aniso_dielectric, QModel(beta=1.3, expnorm=0.3, gamma=2.5)),
        ]:
            pmg_corr = freysoldt.get_freysoldt_correction(
                q, dielectric, *locpots, origin, q_model=q_model, energy_cutoff=1500, mad_tol=1e-6
            )
            for kwargs in [{"defect_frac_coords": origin}, {"point_charges": [(q, origin)]}]:
                corr = get_freysoldt_correction(
                    self.defect_entry, dielectric, *locpots, verbose=False, q_model=q_model, **kwargs
                )
                assert ("point_charges" in corr.metadata) == ("point_charges" in kwargs)
                assert np.isclose(corr.correction_energy, pmg_corr.correction_energy, atol=1e-5)
                for key, atol in [("electrostatic", 1e-5), ("potential", 1e-10), ("alignments", 1e-10)]:
                    assert corr.metadata[key] == pytest.approx(pmg_corr.metadata[key], abs=atol)
                for axis in range(3):
                    for key, pmg_values in pmg_corr.metadata["plot_data"][axis]["pot_plot_data"].items():
                        values = corr.metadata["plot_data"][axis]["pot_plot_data"][key]
                        assert np.allclose(values, pmg_values, atol=1e-10)

        for dielectric in [self.dielectric, aniso_dielectric]:
            single_corr = get_freysoldt_correction(self.defect_entry, dielectric, verbose=False)
            # splitting the charge in two, 0.2 Å apart, closely reproduces the single charge:
            shift = np.array([0.1 / lattice.a, 0, 0])
            split_charges = [(q / 2, coords - shift), (q / 2, coords + shift)]
            split_corr = get_freysoldt_correction(
                self.defect_entry, dielectric, verbose=False, point_charges=split_charges
            )
            assert np.isclose(split_corr.correction_energy, single_corr.correction_energy, atol=5e-3)
            assert split_corr.metadata["point_charges"] == [(qi, list(fc)) for qi, fc in split_charges]
            # likewise with the ``DefectEntry`` method (which also updates ``DefectEntry.corrections``):
            entry_split_corr, _output, _w = _run_func_and_capture_stdout_warnings(
                self.defect_entry.get_freysoldt_correction,
                dielectric,
                point_charges=split_charges,
                verbose=False,
            )
            assert np.isclose(entry_split_corr.correction_energy, split_corr.correction_energy, atol=1e-10)
            assert entry_split_corr.metadata["point_charges"] == split_corr.metadata["point_charges"]

        # three-site (split-vacancy-like) model; independent of ordering and periodic images of the input:
        nn_coords = coords + np.array([0.2, 0.2, 0.2])
        point_charges = [(-3, coords), (3, (coords + nn_coords) / 2), (-3, nn_coords)]
        three_site_corrs = [
            get_freysoldt_correction(self.defect_entry, aniso_dielectric, verbose=False, point_charges=pcs)
            for pcs in [point_charges, [(-3, nn_coords + np.array([1, 0, -1])), *point_charges[:2]]]
        ]
        assert np.isclose(
            three_site_corrs[0].correction_energy, three_site_corrs[1].correction_energy, atol=1e-6
        )
        assert not np.isclose(
            three_site_corrs[0].metadata["electrostatic"],
            get_freysoldt_correction(self.defect_entry, aniso_dielectric, verbose=False).metadata[
                "electrostatic"
            ],
            atol=0.05,
        )
        assert np.isclose(three_site_corrs[0].metadata["electrostatic"], 0.9159909521, atol=1e-6)

        # for (non-overlapping) Gaussians, the electrostatic term matches the eFNV point charge energy:
        for dielectric in [self.dielectric, aniso_dielectric]:
            fnv_corr, efnv_corr = (
                func(self.defect_entry, dielectric, verbose=False, point_charges=point_charges)
                for func in [get_freysoldt_correction, get_kumagai_correction]
            )
            assert np.isclose(
                fnv_corr.metadata["electrostatic"],
                efnv_corr.metadata["pydefect_ExtendedFnvCorrection"].point_charge_correction,
                atol=1e-3,
            )

        # ``Locpot`` objects give the same result as dictionaries of their planar averages:
        locpot_dicts = [{i: locpot.get_average_along_axis(i) for i in range(3)} for locpot in locpots]
        fnv_corrs = [
            get_freysoldt_correction(
                self.defect_entry, aniso_dielectric, *inputs, verbose=False, point_charges=point_charges
            )
            for inputs in [locpots, locpot_dicts]
        ]
        assert np.isclose(fnv_corrs[0].correction_energy, fnv_corrs[1].correction_energy, atol=1e-8)

        # translating the potentials and charges by whole grid planes does not change the correction:
        planes = np.array([5, 9, 13])
        shifted_dicts = [{i: np.roll(d[i], planes[i]) for i in range(3)} for d in locpot_dicts]
        for pcs in [[(q, coords)], point_charges]:
            shifted_pcs = [(qi, fc + planes / locpots[0].dim) for qi, fc in pcs]
            fnv_corrs = [
                get_freysoldt_correction(
                    self.defect_entry, aniso_dielectric, *dicts, verbose=False, point_charges=charges
                )
                for dicts, charges in [(locpot_dicts, pcs), (shifted_dicts, shifted_pcs)]
            ]
            assert np.isclose(fnv_corrs[0].correction_energy, fnv_corrs[1].correction_energy, atol=1e-8)

        _corr, fig = get_freysoldt_correction(
            self.defect_entry, aniso_dielectric, verbose=False, point_charges=split_charges, plot=True
        )
        assert len(fig.axes) == 3
        mpl.pyplot.close(fig)

        with pytest.raises(ValueError, match="does not match the total defect charge state"):
            get_freysoldt_correction(self.defect_entry, self.dielectric, point_charges=[(q + 1, coords)])
        with pytest.raises(ValueError, match="Only Gaussian model charges"):
            get_freysoldt_correction(
                self.defect_entry,
                self.dielectric,
                point_charges=split_charges,
                q_model=QModel(expnorm=0.5),
            )

    def test_get_kumagai_correction_large_dielectric(self):
        """
        Test that the eFNV point charge energy is converged for large
        dielectric constants (scaling exactly as 1/eps), which was not the case
        with the default ``pydefect`` Ewald parameters.
        """
        pc_energies = {
            dielectric: get_kumagai_correction(self.defect_entry, dielectric, verbose=False)
            .metadata["pydefect_ExtendedFnvCorrection"]
            .point_charge_correction
            for dielectric in [1, 300]
        }
        assert np.isclose(pc_energies[300] * 300, pc_energies[1], rtol=1e-10)

    def test_get_kumagai_correction_slab_defect_region_radius(self):
        """
        Test that the default eFNV defect region radius is reduced when fewer
        than 3 atomic sites lie outside it (e.g. slab supercells with vacuum),
        while a user-supplied radius is used as given (with a warning if fewer
        than 3 sites lie outside it, or an error if none do).
        """
        slab = Structure(  # 4x4 square C monolayer (2 Å spacing), with 20 Å c-axis -> vacuum
            Lattice.from_parameters(8.0, 8.0, 20.0, 90, 90, 90),
            ["C"] * 16,
            [[i / 4, j / 4, 0.5] for i in range(4) for j in range(4)],
        )
        vac = Vacancy(slab, slab.sites[0], charge=-1)
        defect_structure = vac.defect_structure
        dists = np.array([site.distance(slab.sites[0]) for site in defect_structure])
        slab_entry = DefectEntry(
            vac,
            charge_state=-1,
            sc_entry=ComputedStructureEntry(structure=defect_structure, energy=0.0),
            bulk_entry=ComputedStructureEntry(structure=slab, energy=0.0),
            sc_defect_frac_coords=slab.sites[0].frac_coords,
            calculation_metadata={
                "bulk_site_potentials": np.full(len(slab), 30.0),
                "defect_site_potentials": 30.0 + 0.2 * np.exp(-dists),  # decaying defect perturbation
            },
        )

        # default radius (half the 20 Å c-axis) exceeds all (in-plane) site distances, so is reduced to
        # just below the 4 next-furthest sites (at 4.47 Å), giving 5 sampled sites, whereas a user-supplied
        # 5 Å radius is used as given, with only 1 site (at 5.66 Å) outside it:
        for kwargs, message, num_sampled, correction_energy in [
            ({}, "reduced to 4.47 Å to include at least 3 sites", 5, 2.6496062676),
            ({"defect_region_radius": 5}, "Only 1 atomic site lies outside the supplied", 1, 2.5472823613),
        ]:
            with pytest.warns(UserWarning, match=message):
                efnv_corr = get_kumagai_correction(slab_entry, [10, 10, 1], verbose=False, **kwargs)
            efnv_corr_obj = efnv_corr.metadata["pydefect_ExtendedFnvCorrection"]
            sampled = [s for s in efnv_corr_obj.sites if s.distance > efnv_corr_obj.defect_region_radius]
            assert len(sampled) == num_sampled
            assert np.isclose(efnv_corr_obj.point_charge_correction, -1.2461289533, atol=1e-8)
            assert np.isclose(efnv_corr.correction_energy, correction_energy, atol=1e-8)

        with pytest.raises(ValueError, match="No atomic sites lie outside the supplied"):
            get_kumagai_correction(slab_entry, [10, 10, 1], verbose=False, defect_region_radius=6)

    def test_unwrapped_complex_frac_coords_half_lattice_vector_separations(self):
        """
        Test that complexes with 3+ sites separated by exactly half lattice
        vectors (so that all pairs are Wigner-Seitz cell boundary ties) are
        unwrapped with a warning, rather than raising an error, and
        independently of the order of the sites.
        """
        # exact Wigner-Seitz cell ties between all constituents (half-lattice-vector separations in an fcc
        # cell), for which the lowest-variance arrangement (a regular tetrahedron) should be chosen:
        a = 10.2
        fcc_lattice = Lattice([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])
        tet_frac_coords = np.array([[0.1, 0.1, 0.1], [0.6, 0.1, 0.1], [0.1, 0.6, 0.1], [0.1, 0.1, 0.6]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # (not a minimum image of the supercell warning)
            cart_coords = fcc_lattice.get_cartesian_coords(
                _get_unwrapped_complex_frac_coords(fcc_lattice, tet_frac_coords)
            )
        pair_dists = np.linalg.norm(cart_coords[:, None] - cart_coords, axis=-1)[np.triu_indices(4, 1)]
        assert np.allclose(pair_dists, a / 8**0.5)  # all 3.606 Å

        for frac_coords in [
            [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0]],
            [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]],
        ]:
            with pytest.warns(UserWarning, match="not a minimum image of the supercell"):
                unwrapped_frac_coords = _get_unwrapped_complex_frac_coords(
                    Lattice.cubic(10), np.array(frac_coords, dtype=float)
                )
            shifts = np.array(unwrapped_frac_coords) - frac_coords
            assert np.allclose(shifts, np.round(shifts))  # same sites, modulo lattice vectors
            with pytest.warns(UserWarning, match="not a minimum image of the supercell"):
                reversed_frac_coords = _get_unwrapped_complex_frac_coords(  # sites in reversed order
                    Lattice.cubic(10), np.array(frac_coords, dtype=float)[::-1]
                )
            assert np.allclose(reversed_frac_coords[::-1], unwrapped_frac_coords)  # same unwrapping

    def test_neutral_complex_multi_site_correction_from_parsing(self):
        """
        Test that the (site) potentials are parsed for neutral defects, and
        that neutral defect complexes with charged constituents get the multi-
        site charge correction when parsing (i.e. the periodic image
        interaction of their constituent charges).

        Uses the neutral Mg_O antisite in MgO, which relaxes to a V_Mg + V_O +
        2Mg_i complex (a Mg split-interstitial next to V_O), with the split
        V_Mg'' + V_O^x + Mg_i^.. + Mg_i^x.
        """
        mgo_dir = os.path.join(EXAMPLE_DIR, "MgO/Defects/Pre_Calculated_Results")
        paths = {"defect_path": f"{mgo_dir}/Mg_O_0/vasp_std", "bulk_path": f"{mgo_dir}/MgO_bulk/vasp_std"}
        dp, _output, w = _run_func_and_capture_stdout_warnings(
            DefectParser.from_paths, **paths, dielectric=9.9934
        )
        assert len(w) == 1  # no warnings about the charge correction
        assert "Multiple `vasprun.xml` files found in defect directory" in str(w[0].message)
        entry = dp.defect_entry
        assert entry.charge_state == 0
        assert [defect.name for defect in entry.defect.defects] == ["v_Mg", "v_O", "Mg_i", "Mg_i"]
        assert sorted(entry.constituent_charge_states) == [-2, 0, 0, 2]
        assert entry.constituent_charge_states[:2] == [-2, 0]  # V_Mg'' + V_O^x (and Mg_i^.. + Mg_i^x)
        for key in ["bulk_site_potentials", "defect_site_potentials"]:
            assert entry.calculation_metadata[key] is not None

        assert list(entry.corrections) == ["kumagai_charge_correction"]
        assert np.isclose(entry.corrections["kumagai_charge_correction"], 0.0125, atol=1e-4)
        metadata = entry.corrections_metadata["kumagai_charge_correction"]
        assert [q for q, _frac_coords in metadata["point_charges"]] == entry.constituent_charge_states
        efnv = metadata["pydefect_ExtendedFnvCorrection"]
        assert np.isclose(efnv.point_charge_correction, entry.corrections["kumagai_charge_correction"])
        assert np.isclose(efnv.alignment_correction, 0, atol=1e-8)
        assert entry.corrections_metadata["kumagai_charge_correction_error"] == 0  # no alignment term
        single_charge_corr = get_kumagai_correction(entry, point_charges=[], verbose=False)
        assert np.isclose(single_charge_corr.correction_energy, 0, atol=1e-8)  # i.e. as for point defects

        # the dielectric constant is needed (and so warned about if not set) for such neutral complexes:
        dp, _output, w = _run_func_and_capture_stdout_warnings(DefectParser.from_paths, **paths)
        assert any("The dielectric constant (`dielectric`) is needed" in str(x.message) for x in w)
        assert not dp.defect_entry.corrections
        # likewise with ``DefectsParser``; here for neutral V_O in V2O5, two of which relax to v_V + v_O +
        # V_i complexes (a V atom displaced by ~1 Å) with charged constituents:
        dp, _output, w = _run_func_and_capture_stdout_warnings(
            DefectsParser, f"{data_dir}/V2O5", json_filename=False
        )
        assert any("The dielectric constant (`dielectric`) is needed" in str(x.message) for x in w)
        assert {name: entry.constituent_charge_states for name, entry in dp.defect_dict.items()} == {
            "v_O_1_0": [-5, 0, 5],
            "v_O_2_0": [-5, 0, 5],
            "v_O_3_0": [0],
        }
        # ...while with the dielectric constant, their corrections are computed without the site potentials
        # (no ``OUTCAR``/``LOCPOT`` files here), which are not required as there is no potential alignment
        # term for neutral defects (and so without warnings):
        dp, _output, w = _run_func_and_capture_stdout_warnings(
            DefectsParser, f"{data_dir}/V2O5", dielectric=[4.186, 19.33, 17.49], json_filename=False
        )
        assert not w
        for name, correction in {"v_O_1_0": 0.0435, "v_O_2_0": 0.0469}.items():
            entry = dp.defect_dict[name]
            assert "defect_site_potentials" not in entry.calculation_metadata
            assert np.isclose(entry.corrections["kumagai_charge_correction"], correction, atol=1e-4)
        assert not dp.defect_dict["v_O_3_0"].corrections  # point defect

        # ...but not if their correction is negligible (below ``error_tolerance``) even if unscreened (here
        # 0.125 eV for a dielectric constant of 1), as for e.g. very large supercells; the correction is
        # still computed if the dielectric constant is set:
        dp, _output, w = _run_func_and_capture_stdout_warnings(
            DefectParser.from_paths, **paths, error_tolerance=0.2
        )
        assert not any("dielectric" in str(x.message) for x in w)
        dp, _output, w = _run_func_and_capture_stdout_warnings(
            DefectParser.from_paths, **paths, dielectric=9.9934, error_tolerance=0.2
        )
        assert np.isclose(dp.defect_entry.corrections["kumagai_charge_correction"], 0.0125, atol=1e-4)

        # the (site) potentials are parsed for all charge states (here for neutral V_Zn in ZnS, which has
        # no charge correction), with no warnings for neutral defects if the ``OUTCAR``/``LOCPOT`` files
        # are missing (V_Ca in CaO):
        dp, _output, w = _run_func_and_capture_stdout_warnings(
            DefectParser.from_paths,
            defect_path=f"{data_dir}/ZnS/vac_1_Zn_0/vasp_std",
            bulk_path=f"{data_dir}/ZnS/bulk",
            dielectric=8.9,
        )
        assert not any("charge correction" in str(x.message) for x in w)  # (only INCAR mismatch warning)
        assert dp.defect_entry.calculation_metadata["defect_site_potentials"] is not None
        assert dp.defect_entry.constituent_charge_states == [0]  # point defect
        assert not dp.defect_entry.corrections
        dp, _output, w = _run_func_and_capture_stdout_warnings(
            DefectParser.from_paths,
            defect_path=f"{data_dir}/CaO/v_Ca_0",
            bulk_path=f"{data_dir}/CaO/CaO_bulk",
            dielectric=10,
        )
        assert not any("charge correction" in str(x.message) for x in w)
        assert "defect_site_potentials" not in dp.defect_entry.calculation_metadata
        assert not dp.defect_entry.corrections

        # ...while for charged defects without these files, only the point charge term of the correction is
        # applied (no potential alignment term), with a warning:
        dp, _output, w = _run_func_and_capture_stdout_warnings(
            DefectParser.from_paths,
            defect_path=f"{data_dir}/CaO/v_Ca_-2",
            bulk_path=f"{data_dir}/CaO/CaO_bulk",
            dielectric=10,
        )
        assert any("so only the point charge term will be applied" in str(x.message) for x in w)
        entry = dp.defect_entry
        metadata = entry.corrections_metadata["kumagai_charge_correction"]
        assert metadata["point_charge_only"]
        assert np.isclose(
            entry.corrections["kumagai_charge_correction"],
            metadata["pydefect_ExtendedFnvCorrection"].point_charge_correction,
        )
        assert entry.corrections["kumagai_charge_correction"] > 0.1
        assert np.isnan(entry.corrections_metadata["kumagai_charge_correction_error"])  # no error estimate

    def test_neutral_complex_correction_vs_supercell_size(self):
        """
        Test the multi-site correction for a neutral complex with charged
        constituents against real supercell size convergence data; an unrelaxed
        nearest-neighbour Schottky pair (``v_Mg^-2 + v_O^+2``) in 64 and
        216-atom supercells of MgO (see the ``README`` in the data folder).

        With no relaxation, the difference in energy between the supercell
        sizes is just the (electronically-screened) periodic image interaction
        of the defect dipole, which the correction should then remove.
        """
        entries = loadfn(f"{data_dir}/MgO_Schottky_pair/MgO_unrelaxed_Schottky_pair_defect_dict.json.gz")
        dielectric = 2.96  # experimental high-frequency (ion-clamped) dielectric constant of MgO
        energies, corrections, potential_offsets, volumes = {}, {}, {}, {}
        for num_atoms in [64, 216]:
            entry = entries[f"{num_atoms}_atoms"]
            assert [defect.name for defect in entry.defect.defects] == ["v_Mg", "v_O"]
            assert entry.constituent_charge_states == [-2, 2]
            energies[num_atoms] = entry.sc_entry.energy - entry.bulk_entry.energy
            correction = get_kumagai_correction(entry, dielectric=dielectric, verbose=False)
            corrections[num_atoms] = correction.correction_energy
            efnv = correction.metadata["pydefect_ExtendedFnvCorrection"]
            assert np.isclose(correction.correction_energy, efnv.point_charge_correction)  # no alignment

            # the point charge model matches the variation of the DFT potential over the sampled sites:
            sampled_sites = [site for site in efnv.sites if site.distance > efnv.defect_region_radius]
            dft_potentials = [site.potential for site in sampled_sites]
            model_potentials = [site.pc_potential for site in sampled_sites]
            assert np.std(dft_potentials) > 0.075  # V
            assert np.corrcoef(dft_potentials, model_potentials)[0, 1] > 0.9  # 0.95, 0.98
            assert np.std(np.subtract(dft_potentials, model_potentials)) < 0.5 * np.std(dft_potentials)
            potential_offsets[num_atoms] = np.mean(np.subtract(dft_potentials, model_potentials))
            volumes[num_atoms] = entry.defect_supercell.volume

            # with no potential alignment term for neutral defects, the correction needs neither the site
            # potentials (eFNV) nor the ``LOCPOT`` data (FNV; not stored here):
            assert "defect_locpot_dict" not in entry.calculation_metadata
            fnv_correction, _output, w = _run_func_and_capture_stdout_warnings(
                get_freysoldt_correction, entry, dielectric=dielectric, verbose=False
            )
            assert not w
            assert np.isclose(fnv_correction.correction_energy, correction.correction_energy, atol=2e-3)
            assert not fnv_correction.metadata["plot_data"]
            bare_entry = deepcopy(entry)
            for key in ["defect_site_potentials", "bulk_site_potentials"]:
                del bare_entry.calculation_metadata[key]
            bare_correction, _output, w = _run_func_and_capture_stdout_warnings(
                get_kumagai_correction, bare_entry, dielectric=dielectric, verbose=False
            )
            assert not w
            assert np.isclose(bare_correction.correction_energy, correction.correction_energy)
            with pytest.raises(ValueError, match="Cannot plot the FNV potential alignment"):
                get_freysoldt_correction(entry, dielectric=dielectric, plot=True, verbose=False)

        assert np.isclose(energies[64] - energies[216], -0.2244, atol=1e-3)  # uncorrected; 224 meV
        assert np.isclose(corrections[64], 0.3318, atol=1e-3)
        assert np.isclose(corrections[216], 0.0936, atol=1e-3)
        corrected_energies = {n: energies[n] + corrections[n] for n in energies}
        assert abs(corrected_energies[64] - corrected_energies[216]) < 0.02  # corrected; 14 meV diff

        # the remaining (constant) offset of the DFT potential far from the defect is finite (345 & 98 mV;
        # no contribution to the energy of a neutral defect), decaying with the inverse supercell volume:
        assert potential_offsets[216] > 0.09  # V
        assert np.isclose(
            potential_offsets[64] / potential_offsets[216], volumes[216] / volumes[64], rtol=0.1
        )

    def test_neutral_isovalent_complex_vs_supercell_size(self):
        """
        Test that no correction is applied to a neutral complex of isovalent
        (neutral) constituents, against real supercell size convergence data;
        an unrelaxed nearest-neighbour antisite pair (``Si_C + C_Si``) in 64
        and 216-atom supercells of SiC (see the ``README`` in the data folder).

        The formal oxidation states (Si4+ on a C4- site, and C4- on a Si4+
        site) would give constituent charges of +8 and -8, but the DFT energies
        and potentials show no such dipole.
        """
        entries = loadfn(f"{data_dir}/SiC_antisite_pair/SiC_unrelaxed_antisite_pair_defect_dict.json.gz")
        dielectric = 6.52  # experimental high-frequency (ion-clamped) dielectric constant of 3C-SiC
        energies, potential_offsets, volumes = {}, {}, {}
        for num_atoms in [64, 216]:
            entry = entries[f"{num_atoms}_atoms"]
            assert [defect.name for defect in entry.defect.defects] == ["Si_C", "C_Si"]
            assert entry.constituent_charge_states == [0, 0]  # isovalent substitutions
            assert not _needs_charge_correction(entry)
            assert not entry.corrections
            energies[num_atoms] = entry.sc_entry.energy - entry.bulk_entry.energy
            correction = get_kumagai_correction(entry, dielectric=dielectric, verbose=False)
            assert correction.correction_energy == 0

            efnv = correction.metadata["pydefect_ExtendedFnvCorrection"]
            sampled_sites = [site for site in efnv.sites if site.distance > efnv.defect_region_radius]
            dft_potentials = [site.potential for site in sampled_sites]
            assert np.std(dft_potentials) < 0.025  # V; flat potential far from the defect (21 & 4 mV)
            potential_offsets[num_atoms] = np.mean(dft_potentials)
            volumes[num_atoms] = entry.defect_supercell.volume

            # ...unlike that of the formal constituent charges, which would give a large spurious energy:
            formal_correction = get_kumagai_correction(
                entry,
                dielectric=dielectric,
                point_charges=[
                    (charge, site.frac_coords)
                    for charge, site in zip([8, -8], _get_defect_supercell_sites(entry), strict=True)
                ],
                verbose=False,
            )
            assert formal_correction.correction_energy > 0.4  # 1.52 & 0.46 eV
            efnv = formal_correction.metadata["pydefect_ExtendedFnvCorrection"]
            sampled_sites = [site for site in efnv.sites if site.distance > efnv.defect_region_radius]
            assert np.std([site.pc_potential for site in sampled_sites]) > 10 * np.std(
                [site.potential for site in sampled_sites]
            )  # 208 vs 19 mV, 100 vs 3 mV

        assert abs(energies[64] - energies[216]) < 0.002  # 1 meV; no supercell size dependence
        # the (constant) offset of the DFT potential far from the defect is again finite (24 & 7 mV), and
        # decays with the inverse supercell volume:
        assert potential_offsets[216] > 0.006  # V
        assert np.isclose(
            potential_offsets[64] / potential_offsets[216], volumes[216] / volumes[64], rtol=0.01
        )

    def test_mixed_valence_Sn_pair_in_Cs3Bi2Br9(self):
        """
        Test the constituent charges and multi-site corrections for a pair of
        Sn substitutions on neighbouring Bi sites (5.9 Å apart) in a 112-atom
        supercell of Cs3Bi2Br9, in charge states from -2 to +2 (HSE06+SOC);
        from Krajewska et al., "Enhanced visible light absorption in layered
        Cs3Bi2Br9 through mixed-valence Sn(II)/Sn(IV) doping", Chem. Sci. 2021;
        https://doi.org/10.1039/D1SC03775G (see the ``README`` in the data
        folder).

        Sn(II) and Sn(IV) on the Bi(III) sites have charges of -1 and +1, so
        the neutral pair is a mixed-valence Sn(II) + Sn(IV) complex (as found
        in this work), with a multi-site correction despite being neutral.
        """
        entries = loadfn(f"{data_dir}/Sn_doped_Cs3Bi2Br9/Sn_Bi_pair_defect_dict.json.gz")
        unit_charge_term = 0.1212  # eV; point charge term for a single charge of +/-1 in this supercell
        for charge_state, (charges, point_charge_term, alignment_term, error) in {
            -2: ([-1, -1], 0.4632, 0.1660, 0.0182),
            -1: ([-1, 0], unit_charge_term, 0.0573, 0.0095),
            0: ([1, -1], 0.0209, 0, 0),
            1: ([1, 0], unit_charge_term, -0.0394, 0.0065),
            2: ([1, 1], 0.4593, -0.0971, 0.0235),
        }.items():
            entry = entries[str(charge_state)]
            assert entry.charge_state == charge_state
            assert [defect.name for defect in entry.defect.defects] == ["Sn_Bi", "Sn_Bi"]
            assert entry.constituent_charge_states == charges
            assert np.allclose(entry.calculation_metadata["dielectric"], np.diag([9.39, 9.39, 11.74]))

            correction = get_kumagai_correction(entry, verbose=False)
            assert [charge for charge, _coords in correction.metadata["point_charges"]] == charges
            efnv = correction.metadata["pydefect_ExtendedFnvCorrection"]
            assert np.isclose(efnv.point_charge_correction, point_charge_term, atol=1e-3)
            assert np.isclose(efnv.alignment_correction, alignment_term, atol=1e-3)
            assert np.isclose(correction.correction_energy, entry.corrections["kumagai_charge_correction"])
            assert np.isclose(
                entry.corrections_metadata["kumagai_charge_correction_error"], error, atol=1e-3
            )  # all below the default ``error_tolerance`` (25 meV)

            # corrections differ by 21 - 80 meV from those with a single (total) charge at the complex
            # centre, for which the point charge term scales with the square of the total charge:
            single_charge_correction = get_kumagai_correction(entry, point_charges=[], verbose=False)
            assert abs(correction.correction_energy - single_charge_correction.correction_energy) > 0.02
            efnv = single_charge_correction.metadata["pydefect_ExtendedFnvCorrection"]
            assert np.isclose(
                efnv.point_charge_correction, charge_state**2 * unit_charge_term, atol=1e-3
            )  # i.e. larger than that of the two separated charges for the +/-2 states (0.485 eV)

        # the neutral pair is disproportionated; Sn(II) + Sn(IV) with mean Sn-Br bond lengths of 2.96 and
        # 2.63 Å (c.f. 2.82 Å for Sn(III) in the +1 state), as for the assigned charges (rather than two
        # neutral Sn(III), with no correction). Which Sn takes which charge is arbitrary for such equally
        # probable splits (the first is taken, here not matching the bond lengths), but this does not
        # affect the correction for the neutral pair (and changes those of the +/-1 states by < 1 meV):
        entry = entries["0"]
        bond_lengths = [
            np.mean(
                sorted(
                    neighbour.nn_distance
                    for neighbour in entry.defect_supercell.get_neighbors(site, 4)
                    if neighbour.specie.symbol == "Br"
                )[:6]
            )
            for site in _get_defect_supercell_sites(entry)
        ]
        assert np.allclose(bond_lengths, [2.964, 2.634], atol=5e-3)
        (charge_1, coords_1), (charge_2, coords_2) = get_kumagai_correction(entry, verbose=False).metadata[
            "point_charges"
        ]
        swapped_correction = get_kumagai_correction(
            entry, point_charges=[(charge_2, coords_1), (charge_1, coords_2)], verbose=False
        )
        assert np.isclose(swapped_correction.correction_energy, 0.0209, atol=1e-4)


class CorrectionsPlottingTestCase(unittest.TestCase):
    module_path: str
    example_dir: str
    CdTe_example_dir: str
    ytos_example_dir: str
    ytos_dielectric: list
    CdTe_bulk_data_dir: str
    CdTe_dielectric: np.ndarray
    v_Cd_dict: dict[Any, Any]
    F_O_1_entry: DefectEntry
    Te_i_2_ent: DefectEntry

    @classmethod
    def setUpClass(cls) -> None:
        # prepare parsed defect data (from doped parsing example)
        cls.CdTe_example_dir = os.path.join(EXAMPLE_DIR, "CdTe")
        cls.ytos_example_dir = os.path.join(EXAMPLE_DIR, "YTOS")
        cls.CdTe_bulk_data_dir = os.path.join(cls.CdTe_example_dir, "v_Cd_example_data/CdTe_bulk/vasp_ncl")
        cls.CdTe_dielectric = np.array([[9.13, 0, 0], [0.0, 9.13, 0], [0, 0, 9.13]])  # CdTe

        cls.v_Cd_dict = {}  # dictionary of parsed vacancy defect entries

        cls.v_Cd_dict = DefectsParser(
            f"{cls.CdTe_example_dir}/v_Cd_example_data",
            bulk_path=cls.CdTe_bulk_data_dir,
            dielectric=cls.CdTe_dielectric,
            json_filename=False,  # don't write parsed defect dict JSON into the example data folder
        ).defect_dict

        cls.ytos_dielectric = [40.7, 40.7, 25.2]  # from legacy Materials Project
        cls.F_O_1_entry = DefectParser.from_paths(
            defect_path=f"{cls.ytos_example_dir}/F_O_1",
            bulk_path=f"{cls.ytos_example_dir}/Bulk",
            dielectric=cls.ytos_dielectric,
        ).defect_entry

        cls.Te_i_2_ent = DefectParser.from_paths(
            defect_path=f"{cls.CdTe_example_dir}/Int_Te_3_2/vasp_ncl",
            bulk_path=f"{cls.CdTe_bulk_data_dir}",
            dielectric=9.13,
        ).defect_entry

    @custom_mpl_image_compare("v_Cd_-2_FNV_plot.png")
    def test_plot_freysoldt(self):
        """
        Test FNV correction plotting.
        """
        return get_freysoldt_correction(self.v_Cd_dict["v_Cd_-2"], 9.13, plot=True)[1]

    @custom_mpl_image_compare("v_Cd_-2_FNV_plot_custom.png")
    def test_plot_freysoldt_custom(self):
        """
        Test FNV correction plotting, with customisation.
        """
        from matplotlib.offsetbox import AnnotationBbox, OffsetImage

        _corr, fig = get_freysoldt_correction(self.v_Cd_dict["v_Cd_-2"], 9.13, plot=True)

        # add logo to fig:
        doped_logo = mpl.pyplot.imread(f"{module_path}/../docs/Images/doped_v2_logo.png")
        im = OffsetImage(doped_logo, zoom=0.05)
        ab = AnnotationBbox(im, (1, 0.3), xycoords="axes fraction", box_alignment=(1.1, -0.1))
        fig.gca().add_artist(ab)

        # now only show the c-axis subplot (which was the last axis and so has the logo) from the figure:
        fig.axes[0].set_visible(False)
        fig.axes[1].set_visible(False)

        return fig

    @custom_mpl_image_compare("v_Cd_-2_FNV_plot_onto_axes.png")
    def test_plot_freysoldt_onto_axes(self):
        """
        Test FNV correction plotting onto user-provided ``Axes``.
        """
        plt = mpl.pyplot
        v_Cd_entry = self.v_Cd_dict["v_Cd_-2"]
        # extra row to check only the given ``Axes`` are drawn on:
        user_fig, user_axes = plt.subplots(2, 3, figsize=(12, 7))
        user_fig.subplots_adjust(wspace=0.3, hspace=0.35)  # room for the per-panel axis labels & titles
        num_figs = len(plt.get_fignums())

        _corr, fig = get_freysoldt_correction(v_Cd_entry, 9.13, plot=True, ax=user_axes[0], verbose=False)
        assert fig is user_fig
        assert len(plt.get_fignums()) == num_figs  # no new figures
        assert all(ax.lines for ax in user_axes[0])
        assert not any(ax.lines for ax in user_axes[1])

        # single axis, also via ``DefectEntry`` method:
        _corr, fig = v_Cd_entry.get_freysoldt_correction(plot=True, axis=0, ax=user_axes[1, 1])
        assert fig is user_fig
        assert len(plt.get_fignums()) == num_figs
        assert user_axes[1, 1].lines
        assert user_axes[1, 1].get_title() == r"$a$-axis"

        root_fig = (
            plt.figure()
        )  # ``Axes`` within a ``SubFigure``; root ``Figure`` should be returned & saved
        sub_axes = root_fig.subfigures(2, 1)[0].subplots(1, 3)
        with tempfile.TemporaryDirectory() as tmp_dir:
            _corr, fig = get_freysoldt_correction(
                v_Cd_entry, 9.13, plot=True, ax=sub_axes, filename=f"{tmp_dir}/FNV.png", verbose=False
            )
            assert os.listdir(tmp_dir) == ["FNV.png"]
        assert fig is root_fig
        plt.close(root_fig)

        for ax, axis in [(user_axes[0], 0), (user_axes[1, 0], None)]:  # wrong number of ``Axes``
            with pytest.raises(ValueError, match="`Axes` with `ax`, but"):
                get_freysoldt_correction(v_Cd_entry, 9.13, plot=True, axis=axis, ax=ax, verbose=False)

        return user_fig

    @custom_mpl_image_compare("F_O_+1_eFNV_plot.png")  # same as ``test_plot_kumagai``
    def test_correction_plots_keep_user_figures_open(self):
        """
        Test that FNV/eFNV correction plotting doesn't close other open (user)
        figures.
        """
        plt = mpl.pyplot
        user_fig = plt.figure()
        _corr, fnv_fig = get_freysoldt_correction(
            self.v_Cd_dict["v_Cd_-2"], 9.13, plot=True, axis=0, verbose=False
        )
        assert plt.fignum_exists(user_fig.number)
        plt.figure(user_fig.number)  # make the user figure current again; eFNV must not draw on it
        _corr, fig = get_kumagai_correction(
            self.F_O_1_entry, dielectric=self.ytos_dielectric, plot=True, verbose=False
        )
        assert plt.fignum_exists(user_fig.number)
        assert fig is not user_fig
        assert not user_fig.axes  # nothing drawn on the user figure
        plt.close(user_fig)
        plt.close(fnv_fig)
        return fig

    def test_kumagai_min_inequivalent_sampled_sites(self):
        """
        Test that the default eFNV sampling region includes a minimum number of
        inequivalent sites, and that the error estimate uses these groups.
        """
        from scipy.stats import sem

        from doped.corrections import (
            MIN_EFNV_SAMPLED_GROUPS,
            _get_equivalent_site_groups,
            get_efnv_alignment_error,
            get_efnv_sampled_group_means,
        )

        groups = _get_equivalent_site_groups(
            ["Ga", "Ga", "O", "Ga", "Ga"], [5.0, 5.001, 5.0, 5.0, 6.0], [0.1, 0.1004, 0.1, 0.11, 0.1]
        )
        assert groups.tolist() == [0, 0, 1, 2, 3]  # same species, distance and potential -> equivalent

        corr = get_kumagai_correction(self.F_O_1_entry, dielectric=self.ytos_dielectric)
        efnv_corr_obj = corr.metadata["pydefect_ExtendedFnvCorrection"]
        all_groups = _get_equivalent_site_groups(
            [s.specie for s in efnv_corr_obj.sites],
            [s.distance for s in efnv_corr_obj.sites],
            [s.potential for s in efnv_corr_obj.sites],
        )
        group_means, multiplicities = get_efnv_sampled_group_means(efnv_corr_obj)
        assert len(group_means) >= min(MIN_EFNV_SAMPLED_GROUPS, int(np.ceil(len(set(all_groups)) / 4)))
        sampled = [s for s in efnv_corr_obj.sites if s.distance > efnv_corr_obj.defect_region_radius]
        assert len(group_means) <= len(sampled)
        assert multiplicities.sum() == len(sampled)
        assert (
            np.isclose(  # alignment (mean over sampled sites) = multiplicity-weighted mean of group means
                np.average(group_means, weights=multiplicities), np.mean([s.diff_pot for s in sampled])
            )
        )

        # a user-specified radius is not adjusted:
        corr = get_kumagai_correction(
            self.F_O_1_entry, dielectric=self.ytos_dielectric, defect_region_radius=8.5
        )
        assert corr.metadata["pydefect_ExtendedFnvCorrection"].defect_region_radius == 8.5

        _corr, corr_error = self.F_O_1_entry.get_kumagai_correction(return_correction_error=True)
        alignment_error = get_efnv_alignment_error(efnv_corr_obj)  # same (default) settings
        assert np.isclose(corr_error, alignment_error * abs(self.F_O_1_entry.charge_state))
        assert alignment_error > sem([s.diff_pot for s in sampled])  # equivalent sites are not independent

        from pydefect.corrections.efnv_correction import ExtendedFnvCorrection, PotentialSite

        def get_error(*sites):  # ``sites`` as (species, distance, potential)
            potential_sites = [PotentialSite(*site, pc_potential=0.0) for site in sites]
            return get_efnv_alignment_error(ExtendedFnvCorrection(1, 0.0, 1.0, potential_sites, (0, 0, 0)))

        # 3 equivalent sites and 1 other; weighted mean 0.125 V and variance 0.001875 V², n_eff = 1.6:
        assert np.isclose(get_error(*[("Ga", 3.0, 0.1)] * 3, ("O", 4.0, 0.2)), np.sqrt(0.001875 / 0.6))
        pots = [0.1, 0.13, 0.08, 0.2]  # no equivalent sites -> usual standard error of the mean:
        assert np.isclose(get_error(*[("Ga", 2.0 + i, pot) for i, pot in enumerate(pots)]), sem(pots))
        pots = [0.1, 0.1004, 0.1002]  # all equivalent -> standard error of the mean over these sites:
        assert np.isclose(get_error(*[("Ga", 2.0, pot) for pot in pots]), sem(pots))
        assert np.isnan(get_error(("Ga", 2.0, 0.1)))  # single sampled site

    @custom_mpl_image_compare("F_O_+1_eFNV_plot.png")
    def test_plot_kumagai(self):
        """
        Test eFNV correction plotting.
        """
        mpl.pyplot.clf()
        corr, fig = get_kumagai_correction(self.F_O_1_entry, dielectric=self.ytos_dielectric, plot=True)
        assert np.isclose(corr.correction_energy, 0.12414030313392746)
        return fig

    @custom_mpl_image_compare("F_O_+1_eFNV_wacky_region_plot.png")
    def test_plot_kumagai_adjusted_sampling_region(self):
        """
        Test eFNV correction plotting, with an adjusted sampling region.
        """
        mpl.pyplot.clf()
        orig_corr_error = self.F_O_1_entry.corrections_metadata.get("kumagai_charge_correction_error", 0)
        corr, fig = get_kumagai_correction(
            self.F_O_1_entry, dielectric=self.ytos_dielectric, defect_region_radius=7.5, plot=True
        )
        assert np.isclose(corr.correction_energy, 0.11110646242343837)
        assert np.isclose(
            sum(self.F_O_1_entry.corrections.values()), 0.12414030313392746
        )  # correction not applied to DefectEntry when using get_kumagai_correction directly
        assert np.isclose(
            orig_corr_error, self.F_O_1_entry.corrections_metadata["kumagai_charge_correction_error"]
        )  # correction error unchanged as correction not applied
        return fig

    @custom_mpl_image_compare("F_O_+1_eFNV_plot_custom.png")
    def test_plot_kumagai_custom(self):
        """
        Test eFNV correction plotting, with figure customisation.
        """
        mpl.pyplot.clf()
        _corr, fig = get_kumagai_correction(self.F_O_1_entry, dielectric=self.ytos_dielectric, plot=True)
        # add shading to plot:
        ax = fig.gca()
        ax.axvspan(5, 100, alpha=0.2, color="yellow")

        return fig

    @custom_mpl_image_compare("F_O_+1_eFNV_plot_excluded.png")
    def test_plot_kumagai_excluded(self):
        """
        Test eFNV correction plotting and correction, with excluded_indices
        parameter.
        """
        mpl.pyplot.clf()
        orig_corr_error = self.F_O_1_entry.corrections_metadata.get("kumagai_charge_correction_error", 0)
        corr, fig = get_kumagai_correction(
            self.F_O_1_entry,
            dielectric=self.ytos_dielectric,
            defect_region_radius=7.5,
            plot=True,
            excluded_indices=np.arange(0, 109),
        )
        # gives only Oxygens in the correction/plot
        assert np.isclose(corr.correction_energy, 0.12224386127739299)  # different by ~4 meV to above
        assert np.isclose(
            sum(self.F_O_1_entry.corrections.values()), 0.12414030313392746
        )  # correction not applied to DefectEntry when using get_kumagai_correction directly
        assert np.isclose(
            orig_corr_error, self.F_O_1_entry.corrections_metadata["kumagai_charge_correction_error"]
        )  # correction error unchanged as correction not applied

        # F substitution is site number 109, so whether or not it's excluded gives same figure and result
        corr, fig = self.F_O_1_entry.get_kumagai_correction(  # test as DefectEntry method this time
            dielectric=self.ytos_dielectric,
            defect_region_radius=7.5,
            plot=True,
            excluded_indices=np.arange(0, 110),
        )
        assert np.isclose(corr.correction_energy, 0.12224386127739299)  # different by ~4 meV to above
        assert np.isclose(
            sum(self.F_O_1_entry.corrections.values()), 0.12224386127739299
        )  # correction now applied to DefectEntry when using DefectEntry.get_kumagai_correction()
        return fig

    def test_kumagai_correction_w_outcar_objects(self):
        """
        Test that ``Outcar`` objects can be used as the ``defect_outcar`` and
        ``bulk_outcar`` inputs, giving the same result as their file paths.
        """
        outcar_paths = {
            "defect_outcar": f"{self.CdTe_example_dir}/Int_Te_3_2/vasp_ncl/OUTCAR.gz",
            "bulk_outcar": f"{self.CdTe_bulk_data_dir}/OUTCAR.gz",
        }
        corr_from_paths = get_kumagai_correction(self.Te_i_2_ent, verbose=False, **outcar_paths)
        corr_from_objs = get_kumagai_correction(
            self.Te_i_2_ent, verbose=False, **{k: Outcar(path) for k, path in outcar_paths.items()}
        )
        assert np.isclose(corr_from_objs.correction_energy, corr_from_paths.correction_energy, atol=1e-8)
        assert np.isclose(
            corr_from_objs.correction_energy,
            self.Te_i_2_ent.corrections["kumagai_charge_correction"],
            atol=1e-6,
        )

    @custom_mpl_image_compare("F_O_+1_eFNV_plot_bare_inputs.png")
    def test_corrections_from_bare_calculation_outputs(self):
        """
        Test computing the eFNV and FNV corrections directly from the bare
        calculation outputs (``defect_entry = None``; e.g. for polarons), which
        should match the ``DefectEntry`` results.
        """
        bare_kwargs = {"charge_state": 1, "dielectric": self.ytos_dielectric, "verbose": False}
        efnv_kwargs = {
            "defect_coords": self.F_O_1_entry.sc_defect_frac_coords,
            "defect_supercell": f"{self.ytos_example_dir}/F_O_1/CONTCAR",  # path or Structure:
            "bulk_supercell": Structure.from_file(f"{self.ytos_example_dir}/Bulk/POSCAR"),
            "defect_outcar": f"{self.ytos_example_dir}/F_O_1/OUTCAR.gz",
            "bulk_outcar": f"{self.ytos_example_dir}/Bulk/OUTCAR.gz",
        }
        corr, fig = get_kumagai_correction(**bare_kwargs, **efnv_kwargs, plot=True)
        assert np.isclose(
            corr.correction_energy, self.F_O_1_entry.corrections["kumagai_charge_correction"], atol=1e-8
        )

        locpots = {
            f"{k}_locpot": f"{self.ytos_example_dir}/{v}/LOCPOT.gz"
            for k, v in [("defect", "F_O_1"), ("bulk", "Bulk")]
        }
        fnv_kwargs = {"defect_frac_coords": self.F_O_1_entry.sc_defect_frac_coords, **locpots}
        fnv_corr = get_freysoldt_correction(**bare_kwargs, **fnv_kwargs)
        entry_fnv_corr = get_freysoldt_correction(
            self.F_O_1_entry, self.ytos_dielectric, verbose=False, **locpots
        )
        assert np.isclose(fnv_corr.correction_energy, entry_fnv_corr.correction_energy, atol=1e-8)

        # defect site is automatically determined from the structures if the coordinates are not given:
        efnv_kwargs.pop("defect_coords")
        fnv_kwargs.pop("defect_frac_coords")
        auto_corr = get_kumagai_correction(**bare_kwargs, **efnv_kwargs)
        assert np.isclose(auto_corr.correction_energy, corr.correction_energy, atol=1e-8)
        assert np.allclose(
            auto_corr.metadata["pydefect_ExtendedFnvCorrection"].defect_coords,
            self.F_O_1_entry.sc_defect_frac_coords,
            atol=1e-6,
        )
        auto_fnv_corr = get_freysoldt_correction(**bare_kwargs, **fnv_kwargs)
        assert np.isclose(auto_fnv_corr.correction_energy, fnv_corr.correction_energy, atol=1e-8)

        for func, kwargs in [
            (get_kumagai_correction, efnv_kwargs),
            (get_freysoldt_correction, fnv_kwargs),
        ]:
            for missing in ["charge_state", "bulk_supercell"]:
                if missing in {**bare_kwargs, **kwargs}:  # required inputs for bare calculation outputs
                    with pytest.raises(
                        ValueError, match="If `defect_entry` is not provided, then `charge_"
                    ):
                        func(**{k: v for k, v in {**bare_kwargs, **kwargs}.items() if k != missing})

        for locpot in ["defect_locpot", "bulk_locpot"]:  # no structure info, to determine the defect site
            with pytest.raises(
                TypeError, match="`defect_locpot` must be a `LOCPOT` path or `Locpot` object"
            ):
                get_freysoldt_correction(**bare_kwargs, **{**fnv_kwargs, locpot: {0: [1.0, 2.0]}})

        return fig

    def test_defect_site_from_bare_structures(self):
        """
        Test the automatic defect site determination used for corrections from
        bare calculation outputs, when the defect coordinates are not given.

        Point defects use the exact ``defect_site_from_structures`` site, while
        cases with no composition difference to the bulk supercell (e.g.
        polarons) are estimated with ``guess_defect_position``. Complexes are
        identified as in parsing, with their charge split over the constituent
        point defects by default (as for parsed complexes).
        """
        from doped.analysis import _get_defect_frac_coords_from_structures

        bulk = Structure.from_file(f"{self.ytos_example_dir}/Bulk/POSCAR")
        F_O_1_corr, _output, _w = _run_func_and_capture_stdout_warnings(
            get_kumagai_correction,
            charge_state=1,
            dielectric=self.ytos_dielectric,
            defect_supercell=self.F_O_1_entry.defect_supercell,
            bulk_supercell=bulk,
            verbose=False,
        )
        assert "point_charges" not in F_O_1_corr.metadata
        assert np.allclose(
            F_O_1_corr.metadata["pydefect_ExtendedFnvCorrection"].defect_coords,
            self.F_O_1_entry.sc_defect_frac_coords,
            atol=1e-6,
        )

        # complexes; charge split over the constituent point defects, here for a neighbouring Y-O pair
        # across the periodic boundary, as a divacancy and as a vacancy + substitution pair:
        _dist, image = bulk[0].distance_and_image(bulk[144])
        assert np.any(image)
        centroid = (bulk[0].frac_coords + bulk[144].frac_coords + image) / 2 % 1
        divacancy_supercell, vacancy_substitution_supercell = bulk.copy(), bulk.copy()
        vacancy_substitution_supercell.replace(144, "F")
        vacancy_substitution_supercell.remove_sites([0])
        divacancy_supercell.remove_sites([0, 144])
        for complex_supercell, charges in [
            (divacancy_supercell, [-3, 2]),  # v_Y^-3 + v_O^+2
            (vacancy_substitution_supercell, [-3, 1]),  # v_Y^-3 + F_O^+1
        ]:
            kwargs = {"dielectric": self.ytos_dielectric, "bulk_supercell": bulk, "verbose": False}
            complex_corr, _output, w = _run_func_and_capture_stdout_warnings(
                get_kumagai_correction,
                charge_state=sum(charges),
                defect_supercell=complex_supercell,
                **kwargs,
            )
            assert not any("centroid" in str(i.message) for i in w)
            assert not any("supercell definitions" in str(i.message) for i in w)
            fnv_corr = get_freysoldt_correction(  # likewise for FNV (sites from the ``LOCPOT`` structures)
                charge_state=sum(charges),
                dielectric=self.ytos_dielectric,
                defect_locpot=Locpot(Poscar(complex_supercell), {"total": np.zeros((24, 24, 48))}),
                bulk_locpot=Locpot(Poscar(bulk), {"total": np.zeros((24, 24, 48))}),
                verbose=False,
            )
            for corr in (complex_corr, fnv_corr):
                assert [q for q, _frac_coords in corr.metadata["point_charges"]] == charges
                for (_q, frac_coords), bulk_idx in zip(
                    corr.metadata["point_charges"], [0, 144], strict=True
                ):
                    assert (
                        bulk.lattice.get_distance_and_image(frac_coords, bulk[bulk_idx].frac_coords)[0]
                        < 1e-6
                    )

            # single point charge at the centroid if no split is possible (with a warning), or if chosen:
            for single_kwargs, warns in [({"charge_state": 7}, True), ({"point_charges": []}, False)]:
                single_corr, _output, w = _run_func_and_capture_stdout_warnings(
                    get_kumagai_correction,
                    **{"charge_state": sum(charges), "defect_supercell": complex_supercell, **kwargs}
                    | single_kwargs,
                )
                assert (
                    any("Could not split the charge of defect complex" in str(i.message) for i in w)
                    == warns
                )
                assert "point_charges" not in single_corr.metadata
                assert np.allclose(
                    np.array(single_corr.metadata["pydefect_ExtendedFnvCorrection"].defect_coords) % 1,
                    centroid,
                )

        # polaron-like structure; Ti-O bonds contracted around one Ti site, with some noise on all sites:
        ti_idx = next(i for i, site in enumerate(bulk) if site.specie.symbol == "Ti")
        cart_coords = bulk.cart_coords + np.random.default_rng(0).normal(0, 0.01, (len(bulk), 3))
        for neighbour in bulk.get_neighbors(bulk[ti_idx], 2.3):
            cart_coords[neighbour.index] -= 0.08 * (neighbour.coords - bulk[ti_idx].coords)
        polaron_supercell = Structure(bulk.lattice, bulk.species, cart_coords, coords_are_cartesian=True)
        polaron_frac_coords = _get_defect_frac_coords_from_structures(polaron_supercell, bulk)
        dist = bulk.lattice.get_distance_and_image(polaron_frac_coords, bulk[ti_idx].frac_coords)[0]
        assert dist < 0.1  # 0.02 Å here

        polaron_corr, _output, w = _run_func_and_capture_stdout_warnings(
            get_kumagai_correction,
            charge_state=-1,
            dielectric=self.ytos_dielectric,
            defect_supercell=polaron_supercell,
            bulk_supercell=bulk,
            verbose=False,
        )  # point-charge term only here, as no site potentials are provided:
        assert any("only the point charge term" in str(warning.message) for warning in w)
        assert not any("supercell definitions" in str(warning.message) for warning in w)
        assert np.allclose(
            polaron_corr.metadata["pydefect_ExtendedFnvCorrection"].defect_coords, polaron_frac_coords
        )

        # mismatching supercell definitions (here a shifted origin) are warned about, as for parsing:
        shifted_supercell = Structure(bulk.lattice, bulk.species, polaron_supercell.frac_coords + 0.1)
        _corr, _output, w = _run_func_and_capture_stdout_warnings(
            get_kumagai_correction,
            charge_state=-1,
            dielectric=self.ytos_dielectric,
            defect_coords=polaron_frac_coords,
            defect_supercell=shifted_supercell,
            bulk_supercell=bulk,
            verbose=False,
        )
        assert any(
            "mismatch between the bulk and defect supercell definitions" in str(i.message) for i in w
        )

    def test_gkfo_correction_defect_entry_vs_bare_inputs(self):
        """
        Test ``get_gkfo_correction`` with a ``DefectEntry`` input (using its
        stored dielectric and site potentials) against bare calculation
        outputs.

        Here the defect ``OUTCAR`` is used as a stand-in for the final state
        calculation (with an arbitrary ion-clamped dielectric constant).
        """
        final_outcar = f"{self.ytos_example_dir}/F_O_1/OUTCAR.gz"
        entry_corr = get_gkfo_correction(self.F_O_1_entry, final_outcar, -1, [6, 6, 5], verbose=False)
        bare_args = (None, final_outcar, -1, [6, 6, 5], self.ytos_dielectric)
        bare_kwargs = {
            "defect_outcar": final_outcar,
            "bulk_outcar": f"{self.ytos_example_dir}/Bulk/OUTCAR.gz",
            "charge_state": 1,
            "defect_coords": self.F_O_1_entry.sc_defect_frac_coords,
            "defect_supercell": f"{self.ytos_example_dir}/F_O_1/CONTCAR",
            "bulk_supercell": f"{self.ytos_example_dir}/Bulk/POSCAR",
            "verbose": False,
        }
        bare_corr = get_gkfo_correction(*bare_args, **bare_kwargs)
        assert np.isclose(entry_corr.correction_energy, bare_corr.correction_energy, atol=1e-8)

        # initial state and bulk site potentials are required (rather than a point-charge-only eFNV); e.g.
        # for a neutral initial state, where the eFNV correction itself doesn't need them:
        with pytest.raises(ValueError, match="`defect_outcar` and `bulk_outcar`"):
            get_gkfo_correction(*bare_args, **{**bare_kwargs, "bulk_outcar": None, "charge_state": 0})
        with pytest.raises(TypeError, match="multiple values for keyword argument 'plot'"):
            get_gkfo_correction(*bare_args, **bare_kwargs, plot=True)  # no plotting of the initial eFNV
        gkfo_correction = entry_corr.metadata["pydefect_GkfoCorrection"]
        assert gkfo_correction.charge == 1
        assert gkfo_correction.additional_charge == -1
        assert np.isclose(  # eFNV correction of the initial state
            gkfo_correction.init_efnv_correction.correction_energy,
            self.F_O_1_entry.corrections["kumagai_charge_correction"],
            atol=1e-8,
        )

    def test_ccd_correction_defect_entry_vs_bare_inputs(self):
        """
        Test ``get_ccd_correction`` with a ``DefectEntry`` input for the
        relaxed structure (using its stored charge state, defect site,
        dielectric and site potentials) against bare calculation outputs.

        Here the defect ``OUTCAR`` is used as a stand-in for the displaced
        structure calculation (with an arbitrary ion-clamped dielectric
        constant), with atomic displacements applied to the relaxed structure.
        """
        outcar = f"{self.ytos_example_dir}/F_O_1/OUTCAR.gz"
        relaxed_supercell = Structure.from_file(f"{self.ytos_example_dir}/F_O_1/CONTCAR")
        displaced_supercell = Structure(
            relaxed_supercell.lattice,
            relaxed_supercell.species,
            relaxed_supercell.cart_coords
            + np.random.default_rng(0).normal(0, 0.05, (len(relaxed_supercell), 3)),
            coords_are_cartesian=True,
        )
        entry_corr = get_ccd_correction(
            self.F_O_1_entry,
            displaced_supercell,
            0,
            0.6,
            [6, 6, 5],
            displaced_outcar=outcar,
            verbose=False,
        )
        bare_corr = get_ccd_correction(
            None,
            displaced_supercell,
            0,
            0.6,
            [6, 6, 5],
            self.ytos_dielectric,
            displaced_outcar=outcar,
            defect_outcar=outcar,
            charge_state=1,
            defect_coords=self.F_O_1_entry.sc_defect_frac_coords,
            defect_supercell=relaxed_supercell,
            verbose=False,
        )
        assert np.isclose(entry_corr.correction_energy, bare_corr.correction_energy, atol=1e-8)
        assert np.isclose(entry_corr.metadata["effective_charge"], 0.6)
        efnv_corr_obj = entry_corr.metadata["pydefect_ExtendedFnvCorrection"]
        assert np.isclose(efnv_corr_obj.charge, 0.6)
        assert np.allclose(efnv_corr_obj.defect_coords, self.F_O_1_entry.sc_defect_frac_coords, atol=1e-6)
        assert np.isclose(entry_corr.correction_energy, efnv_corr_obj.correction_energy)
        assert "point_charge_only" not in entry_corr.metadata

    @custom_mpl_image_compare("Te_i_+2_eFNV_plot.png")
    def test_plot_kumagai_Te_i_2(self):
        """
        Test eFNV correction plotting with Te_i^+2 (slightly trickier defect
        case).
        """
        mpl.pyplot.clf()
        # parsed as a Cd_i-Te_i-v_Cd complex with the default ``site_tol``; here with a single point charge
        # at the complex centroid (``defect_coords``; by default the charge is split over the constituents;
        # see ``test_kumagai_Te_i_2_charge_models``), so the eFNV sampling region is centred on the
        # centroid, ~1.4 Å from the Te_i site, which changes the alignment term (the point charge term is
        # the same); 0.9040 eV for Te_i (``site_tol=None``), and 0.9109 eV with the charge split over the
        # Te trimer (``test_plot_kumagai_Te_i_2_multiple_point_charges``):
        centroid = self.Te_i_2_ent.defect_supercell_site.frac_coords
        corr, fig = self.Te_i_2_ent.get_kumagai_correction(defect_coords=centroid, plot=True)
        assert np.isclose(corr.correction_energy, 0.9002, atol=1e-4)
        return fig

    def test_kumagai_Te_i_2_charge_models(self):
        """
        Test the eFNV correction for Te_i^+2 (parsed as a Cd_i-Te_i-v_Cd
        complex) with different models of the defect charge: a single point
        charge at the complex centroid or Te_i site, or multiple point charges
        on the Te trimer or the complex constituents (with their formal charges
        of v_Cd -2, Cd_i +2, Te_i +2; the default charge split is v_Cd 0, Cd_i
        +2, Te_i 0, i.e. a single point charge at the Cd_i site).
        """
        ent = self.Te_i_2_ent
        struct = ent.defect_supercell
        assert [defect.name for defect in ent.defect.defects] == ["v_Cd", "Cd_i", "Te_i"]
        constituent_sites = _get_defect_supercell_sites(ent)
        formal_charges = {"Cd_i": 2, "Te_i": 2, "v_Cd": -2}  # Cd_i is the displaced Cd, 1.58 Å from v_Cd
        default_corr = get_kumagai_correction(ent, verbose=False)  # constituent charges; +2 on Cd_i
        assert [q for q, _frac_coords in default_corr.metadata["point_charges"]] == [0, 2, 0]
        assert np.isclose(default_corr.correction_energy, 0.8964, atol=1e-4)

        for kwargs, correction, point_charge_correction, alignment_correction in [
            ({"defect_coords": ent.defect_supercell_site.frac_coords}, 0.9002, 0.6839, 0.2163),  # centroid
            ({"defect_coords": struct[64].frac_coords}, 0.9040, 0.6839, 0.2201),  # +2 at Te_i site
            (  # +2/3 on Te_i and its 2 Te nearest neighbours (Te trimer):
                {"point_charges": [(2 / 3, struct[i].frac_coords) for i in [64, 63, 53]]},
                0.9109,
                0.6598,
                0.2511,
            ),
            (  # formal charges on the complex constituents:
                {
                    "point_charges": [
                        (formal_charges[defect.name], site.frac_coords)
                        for defect, site in zip(ent.defect.defects, constituent_sites, strict=True)
                    ]
                },
                0.8888,
                0.6630,
                0.2258,
            ),
        ]:
            print(f"Testing with kwargs: {kwargs}")
            corr = get_kumagai_correction(ent, verbose=False, **kwargs)
            assert np.isclose(corr.correction_energy, correction, atol=1e-4)
            efnv = corr.metadata["pydefect_ExtendedFnvCorrection"]
            assert np.isclose(efnv.point_charge_correction, point_charge_correction, atol=1e-4)
            assert np.isclose(efnv.alignment_correction, alignment_correction, atol=1e-4)

    @custom_mpl_image_compare("Te_i_+2_eFNV_plot_multiple_point_charges.png")
    def test_plot_kumagai_Te_i_2_multiple_point_charges(self):
        """
        Test eFNV correction plotting with Te_i^+2 modelled as multiple point
        charges, split over the Te trimer (with one Te across the cell
        boundary, so also testing the unwrapping of the point charges).
        """
        mpl.pyplot.clf()
        struct = self.Te_i_2_ent.defect_supercell
        point_charges = [(2 / 3, struct[i].frac_coords) for i in [64, 63, 53]]  # Te_i & its 2 Te NNs
        corr, fig = get_kumagai_correction(self.Te_i_2_ent, point_charges=point_charges, plot=True)
        assert np.isclose(corr.correction_energy, 0.910851106265789, atol=1e-5)  # 0.904 eV for single PC
        assert corr.metadata["point_charges"] == [(q, list(fc)) for q, fc in point_charges]
        return fig


class GKFO_CCD_CorrectionsTestCase(unittest.TestCase):
    """
    Tests for the GKFO (vertical transition) and configuration coordinate
    diagram corrections, using the MgO oxygen vacancy +1 -> +2 vertical
    transition data from the ``pydefect`` tests.

    Note that the bulk supercell calculation here is `not` the one used for the
    ``pydefect`` reference values (it has a different lattice constant), so
    only the correction terms which are independent of the bulk site potentials
    are compared to the reference values.
    """

    def setUp(self):
        self.data_dir = os.path.join(data_dir, "MgO_v_O_vertical_transition")
        self.initial_outcar = f"{self.data_dir}/initial_+1/OUTCAR.gz"
        self.final_outcar = f"{self.data_dir}/final_+2/OUTCAR.gz"  # same geometry as initial, q = +2
        self.ion_clamped_dielectric = 2.769
        self.dielectric = 2.769 + 6.006378
        self.kwargs = {  # bare calculation outputs for the initial state
            "charge_state": 1,
            "defect_coords": [0.25, 0, 0],
            "defect_supercell": f"{self.data_dir}/initial_+1/POSCAR",
            "bulk_supercell": f"{self.data_dir}/bulk/POSCAR",
            "bulk_outcar": f"{self.data_dir}/bulk/OUTCAR.gz",
            "defect_region_radius": 4.172850425,  # as in pydefect reference
            "verbose": False,
        }

    def test_gkfo_correction_vs_pydefect(self):
        """
        Test the GKFO correction against the ``pydefect`` reference values.
        """
        gkfo_result, output, w = _run_func_and_capture_stdout_warnings(
            get_gkfo_correction,
            None,
            self.final_outcar,
            1,
            self.ion_clamped_dielectric,
            self.dielectric,
            defect_outcar=self.initial_outcar,
            **{**self.kwargs, "verbose": True},
        )
        assert "Calculated GKFO correction is" in output
        assert any(  # non-matching bulk supercell here, see class docstring
            "Bulk and defect supercells have different lattices" in str(warning.message) for warning in w
        )

        gkfo_correction = gkfo_result.metadata["pydefect_GkfoCorrection"]
        for term, reference_value in {  # from pydefect tests (``test_make_gkfo_correction.py``)
            "pc_1st_term": 0.5578636006366229,
            "pc_2nd_term": 0.883976881189451,
            "alignment_1st_term": -0.0743015221926139,
            "alignment_3rd_term": -0.0234452481649620,
        }.items():
            assert np.isclose(getattr(gkfo_correction, term), reference_value, atol=1e-8), term
        assert np.isclose(gkfo_result.correction_energy, gkfo_correction.correction_energy)
        assert np.isclose(
            gkfo_correction.correction_energy,
            gkfo_correction.sum_pc_correction + gkfo_correction.sum_alignment_term,
        )

    def test_gkfo_efnv_difference_identity(self):
        """
        Test that the GKFO correction reduces to the difference of the eFNV
        corrections of the final and initial states, when the ion-clamped
        dielectric equals the total dielectric, and that it is antisymmetric
        with respect to reversing the transition.
        """
        final_kwargs = {**self.kwargs, "charge_state": 2}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # non-matching bulk supercell here, see class docstring
            for dielectric in [self.dielectric, [5, 8, 12]]:  # isotropic and anisotropic
                gkfo_corr = get_gkfo_correction(
                    None, self.final_outcar, 1, dielectric, dielectric, self.initial_outcar, **self.kwargs
                ).correction_energy
                initial_efnv_corr = get_kumagai_correction(
                    dielectric=dielectric, defect_outcar=self.initial_outcar, **self.kwargs
                ).correction_energy
                final_efnv_corr = get_kumagai_correction(
                    dielectric=dielectric, defect_outcar=self.final_outcar, **final_kwargs
                ).correction_energy
                assert np.isclose(gkfo_corr, final_efnv_corr - initial_efnv_corr, atol=1e-8)

                reverse_gkfo_corr = get_gkfo_correction(
                    None,
                    self.initial_outcar,
                    -1,
                    dielectric,
                    dielectric,
                    self.final_outcar,
                    **final_kwargs,
                ).correction_energy
                assert np.isclose(reverse_gkfo_corr, -gkfo_corr, atol=1e-8)

            # ionic screening absent for the added charge, so larger correction than eFNV difference:
            assert (
                get_gkfo_correction(
                    None,
                    self.final_outcar,
                    1,
                    self.ion_clamped_dielectric,
                    self.dielectric,
                    self.initial_outcar,
                    **self.kwargs,
                ).correction_energy
                > gkfo_corr
            )

    def _get_ccd_kwargs(self):
        """
        Bare inputs for ``get_ccd_correction``; here the final and initial
        state calculations are used as stand-ins for the displaced and relaxed
        structure calculations (in charge state +1, displaced toward that of
        +2), with atomic displacements applied to the former structure.
        """
        relaxed_supercell = Structure.from_file(self.kwargs["defect_supercell"])
        displaced_supercell = Structure(
            relaxed_supercell.lattice,
            relaxed_supercell.species,
            relaxed_supercell.cart_coords
            + np.random.default_rng(0).normal(0, 0.05, (len(relaxed_supercell), 3)),
            coords_are_cartesian=True,
        )
        return {
            "defect_entry": None,
            "displaced_supercell": displaced_supercell,
            "other_charge_state": 2,
            "displaced_outcar": self.final_outcar,
            "defect_outcar": self.initial_outcar,
            "charge_state": 1,
            "defect_supercell": relaxed_supercell,
            "defect_coords": self.kwargs["defect_coords"],
            "verbose": False,
        }

    def test_ccd_correction_isotropic_vs_pydefect(self):
        """
        Test the configuration coordinate diagram correction for isotropic
        dielectric screening against the ``pydefect`` implementation
        (``calc_ccd_correction``); the eFNV correction for the effective.

        charge, with the effective dielectric constant ``ε_eff`` (``1/ε_eff =
        1/ε_∞ - 1/ε_0``), as in the original formulation
        (10.1103/PhysRevB.107.L220101).
        """
        from pydefect.analyzer.calc_results import CalcResults
        from pydefect.cli.vasp.make_efnv_correction import make_efnv_correction

        kwargs = self._get_ccd_kwargs()
        calc_results = [
            CalcResults(
                structure=kwargs[f"{key}_supercell"],
                energy=np.inf,
                magnetization=np.inf,
                potentials=get_core_potentials_from_outcar(kwargs[f"{key}_outcar"]),
            )
            for key in ("displaced", "defect")
        ]
        effective_dielectric = 1 / (1 / self.ion_clamped_dielectric - 1 / self.dielectric)
        for displacement in [0.5, -0.3, 1.5, 0]:
            ccd_corr = get_ccd_correction(
                displacement=displacement,
                ion_clamped_dielectric=self.ion_clamped_dielectric,
                dielectric=self.dielectric,
                **kwargs,
            )
            pydefect_corr = make_efnv_correction(  # effective charge = (1 - 2) * displacement
                -displacement,
                *calc_results,
                np.eye(3) * effective_dielectric,
                defect_coords=kwargs["defect_coords"],
            )
            assert np.isclose(ccd_corr.metadata["effective_charge"], -displacement)
            assert np.isclose(ccd_corr.correction_energy, pydefect_corr.correction_energy, atol=1e-8)
            ccd_obj = ccd_corr.metadata["pydefect_ExtendedFnvCorrection"]
            for attr in ["point_charge_correction", "alignment_correction", "defect_region_radius"]:
                assert np.isclose(getattr(ccd_obj, attr), getattr(pydefect_corr, attr), atol=1e-8)
        assert ccd_corr.correction_energy == 0  # no displacement, no correction

    def test_ccd_correction_anisotropic(self):
        """
        Test the configuration coordinate diagram correction for anisotropic
        dielectric screening, where the point charge energy and potentials are
        the differences of those with the ion-clamped and total dielectric
        tensors; only equivalent to an effective dielectric tensor if these are
        proportional.
        """
        kwargs = self._get_ccd_kwargs()
        efnv_kwargs = {  # corresponding eFNV inputs, with the relaxed structure as the 'bulk'
            "charge_state": -0.8,  # effective charge = (1 - 2) * displacement
            "defect_coords": kwargs["defect_coords"],
            "defect_supercell": kwargs["displaced_supercell"],
            "bulk_supercell": kwargs["defect_supercell"],
            "defect_outcar": self.final_outcar,
            "bulk_outcar": self.initial_outcar,
            "verbose": False,
        }
        ion_clamped = np.array([[6.0, 0.5, 0.0], [0.5, 7.0, -1.0], [0.0, -1.0, 10.0]])
        for total, proportional in [
            (1.7 * ion_clamped, True),
            (np.array([[30.0, 2.0, 0.0], [2.0, 25.0, 1.5], [0.0, 1.5, 12.0]]), False),
        ]:
            dielectrics = {"ion_clamped_dielectric": ion_clamped, "dielectric": total}
            ccd_corr = get_ccd_correction(displacement=0.8, **dielectrics, **kwargs)
            ccd_obj = ccd_corr.metadata["pydefect_ExtendedFnvCorrection"]
            efnv_ion_clamped, efnv_total, efnv_effective = (
                get_kumagai_correction(dielectric=eps, **efnv_kwargs).metadata[
                    "pydefect_ExtendedFnvCorrection"
                ]
                for eps in (
                    ion_clamped,
                    total,
                    np.linalg.inv(np.linalg.inv(ion_clamped) - np.linalg.inv(total)),
                )
            )
            # E_CCD = E_eFNV(ε_∞) - E_eFNV(ε_0) - q*<dV>; as the sampled site potential differences (dV) in
            # the eFNV alignment terms (-q*<dV - V_PC>) are the same for both dielectric tensors:
            mean_dV = np.mean(
                [site.potential for site in ccd_obj.sites if site.distance > ccd_obj.defect_region_radius]
            )
            assert np.isclose(
                ccd_corr.correction_energy,
                efnv_ion_clamped.correction_energy - efnv_total.correction_energy + 0.8 * mean_dV,
                atol=1e-8,
            )
            # effective dielectric tensor; equivalent only for proportional dielectric tensors:
            assert proportional == np.isclose(
                ccd_corr.correction_energy, efnv_effective.correction_energy, atol=1e-6
            )
            assert (
                proportional or abs(ccd_corr.correction_energy - efnv_effective.correction_energy) > 0.02
            )

            # point charge term only, if the site potentials are not available:
            pc_only_corr, _output, w = _run_func_and_capture_stdout_warnings(
                get_ccd_correction, displacement=0.8, **dielectrics, **{**kwargs, "displaced_outcar": None}
            )
            assert any("only the point charge term" in str(warning.message) for warning in w)
            assert pc_only_corr.metadata["point_charge_only"]
            assert np.isclose(
                pc_only_corr.correction_energy,
                efnv_ion_clamped.point_charge_correction - efnv_total.point_charge_correction,
                atol=1e-10,
            )

    def test_ccd_correction_multiple_point_charges(self):
        """
        Test modelling the charge difference of the two states as multiple
        point charges in the configuration coordinate diagram correction, with
        ``point_charges``.
        """
        kwargs = {
            **self._get_ccd_kwargs(),
            "ion_clamped_dielectric": [6, 7, 10],
            "dielectric": [30, 25, 12],
        }
        coords = np.array(kwargs["defect_coords"])
        shift = np.array([0.1 / kwargs["defect_supercell"].lattice.a, 0, 0])
        split_charges = [(-0.5, coords - shift), (-0.5, coords + shift)]  # charge difference = 1 - 2
        for displacement in [0.8, -0.5, 0]:
            single_corr = get_ccd_correction(displacement=displacement, **kwargs)
            assert "point_charges" not in single_corr.metadata
            # splitting the charge difference in two, 0.2 Å apart, closely reproduces the single charge:
            split_corr = get_ccd_correction(
                displacement=displacement, point_charges=split_charges, **kwargs
            )
            assert np.isclose(split_corr.correction_energy, single_corr.correction_energy, atol=5e-4)
            assert split_corr.metadata["point_charges"] == [  # scaled by the displacement
                (q * displacement, list(fc)) for q, fc in split_charges
            ]
        assert split_corr.correction_energy == 0  # no displacement, no correction

        with pytest.raises(ValueError, match="The sum of the supplied point charges"):
            get_ccd_correction(displacement=0.8, point_charges=split_charges[:1], **kwargs)

    def test_ccd_correction_output_and_errors(self):
        """
        Test the printed output and informative errors of
        ``get_ccd_correction``.
        """
        kwargs = {
            **self._get_ccd_kwargs(),
            "displacement": 0.5,
            "ion_clamped_dielectric": self.ion_clamped_dielectric,
        }
        ccd_corr, output, w = _run_func_and_capture_stdout_warnings(
            get_ccd_correction, dielectric=self.dielectric, **{**kwargs, "verbose": True}
        )
        assert not w
        energy = f"{ccd_corr.correction_energy:.3f} eV"
        assert f"Calculated configuration coordinate diagram correction is {energy}" in output

        for missing in ["charge_state", "defect_supercell"]:
            with pytest.raises(ValueError, match="then `charge_state` and `defect_supercell`"):
                get_ccd_correction(
                    dielectric=self.dielectric, **{k: v for k, v in kwargs.items() if k != missing}
                )
        with pytest.raises(ValueError, match="Dielectric constant must be provided"):
            get_ccd_correction(**kwargs)
        with pytest.raises(TypeError, match="multiple values for keyword argument 'bulk_outcar'"):
            get_ccd_correction(  # the relaxed structure is the reference here, rather than the bulk
                dielectric=self.dielectric, bulk_outcar=self.kwargs["bulk_outcar"], **kwargs
            )

    def test_gkfo_correction_errors(self):
        """
        Test the informative errors for unsupported ``get_gkfo_correction``
        inputs.
        """
        args = (
            None,
            self.final_outcar,
            1,
            self.ion_clamped_dielectric,
            self.dielectric,
            self.initial_outcar,
        )
        with pytest.raises(ValueError, match="`additional_charge` must be \\+1 or -1, but got 2"):
            get_gkfo_correction(*args[:2], 2, *args[3:], **self.kwargs)
        with pytest.raises(NotImplementedError, match="not implemented for multiple point charges"):
            get_gkfo_correction(*args, point_charges=[(1, [0.25, 0, 0])], **self.kwargs)
        with pytest.raises(ValueError, match="If `defect_entry` is not provided, then `charge_state`"):
            get_gkfo_correction(*args, **{k: v for k, v in self.kwargs.items() if k != "defect_supercell"})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # non-matching bulk supercell here, see class docstring
            with pytest.raises(ValueError, match="must match the sites of the defect supercell"):
                get_gkfo_correction(None, self.kwargs["bulk_outcar"], *args[2:], **self.kwargs)  # 64 sites


class Ga2O3SplitVacanciesTestCase(unittest.TestCase):
    """
    Tests of the multi-site (``point_charges``) eFNV and FNV corrections with
    DFT calculations of point and split Ga vacancies (q = -3) in β-Ga2O3, in 12
    supercells of 160-1280 atoms (see ``README.md`` in the test data folder).
    """

    defect_dict: dict[str, DefectEntry]
    charge_models = ("single site (centroid)", "multi-site")  # see ``_get_charge_models``

    @classmethod
    def setUpClass(cls) -> None:
        cls.defect_dict = loadfn(
            os.path.join(data_dir, "Ga2O3_split_vacancies/Ga2O3_split_vacancies_defect_dict.json.gz")
        )

    @staticmethod
    def _get_charge_models(defect_entry, fnv: bool = False) -> tuple[dict, dict]:
        """
        Get the ``get_kumagai_correction`` (or ``get_freysoldt_correction``, if
        ``fnv``) kwargs to model the charge of ``defect_entry`` at a single
        site (the centroid of the complex), and split over its constituent Ga
        vacancies (-3) and interstitials (+3).
        """
        point_charges = defect_entry.calculation_metadata["point_charges"]  # (already unwrapped)
        centroid = np.mean([frac_coords for _q, frac_coords in point_charges], axis=0)
        coords_kwarg = "defect_frac_coords" if fnv else "defect_coords"
        return {coords_kwarg: centroid}, {"point_charges": point_charges}

    @classmethod
    @cache
    def _get_corrections(cls) -> dict[str, dict]:
        """
        Get the eFNV and FNV corrections of each entry, with the charge at a
        single site (the centroid of the complex) and split over its
        constituents (see ``_get_charge_models``), as ``{key: {label:
        CorrectionResult}}``.

        Cached (used by multiple tests).
        """
        corrections: dict[str, dict] = {key: {} for key in cls.defect_dict}
        funcs: dict[str, Any] = {"eFNV": get_kumagai_correction, "FNV": get_freysoldt_correction}
        with warnings.catch_warnings():  # warnings for complexes spanning > half the smaller cells
            warnings.simplefilter("ignore")
            for key, entry in cls.defect_dict.items():
                for name, func in funcs.items():
                    models = cls._get_charge_models(entry, fnv=name == "FNV")
                    for model, kwargs in zip(cls.charge_models, models, strict=True):
                        corrections[key][f"{name}; {model}"] = func(entry, verbose=False, **kwargs)
        return corrections

    @custom_mpl_image_compare("Ga2O3_split_vacancies_charge_corrections_vs_supercell_size.png")
    def test_multi_site_corrections_vs_supercell_size(self):
        """
        Test the convergence with supercell size of the energies of point and
        split Ga vacancies in β-Ga2O3; uncorrected, and eFNV- or FNV-corrected
        with the charge at a single site (the centroid of the complex) or split
        over the constituent vacancies (-3) and interstitials (+3).

        The energies are plotted against the point-charge (lattice) energy of a
        single q = -3 charge in each supercell (E_PC; independent of its
        position, so set by the supercell and dielectric tensor alone), which
        the leading finite-size error scales with, accounting for the supercell
        shape and dielectric anisotropy (unlike the number of atoms or minimum
        image distance), with linear fits (weighted by 1/E_PC²) extrapolating
        to the dilute limit (E_PC = 0).
        """
        names = list(dict.fromkeys(key.split("/")[1] for key in self.defect_dict))
        # Γ-folded bulk VBMs differ by up to 24 meV between the supercells, so take the highest for all:
        vbm = max(entry.calculation_metadata["vbm"] for entry in self.defect_dict.values())
        labels = ["Uncorrected", *next(iter(self._get_corrections().values()))]
        data: dict = {name: {} for name in names}
        for key, entry in self.defect_dict.items():
            cell, name = key.split("/")
            raw_energy = entry.get_ediff() + entry.charge_state * vbm
            # formation energies (minus the Ga chemical potential) at E_F = VBM, and estimated eFNV errors:
            energies = [(raw_energy, 0)]
            corrections = self._get_corrections()[key]
            for label, corr in corrections.items():
                error = (
                    get_efnv_alignment_error(corr.metadata["pydefect_ExtendedFnvCorrection"])
                    if label.startswith("eFNV")
                    else 0
                )
                energies.append((raw_energy + corr.correction_energy, error * abs(entry.charge_state)))
            efnv = corrections["eFNV; single site (centroid)"].metadata["pydefect_ExtendedFnvCorrection"]
            data[name][cell] = {"pc_energy": efnv.point_charge_correction, "energies": np.array(energies)}

        # ranges (max - min) of the energies over the supercells (in eV), and linear fits vs E_PC, with
        # weights of 1/E_PC² (``polyfit`` squares ``w``), upweighting smaller finite-size errors, for each
        # model:
        ranges, fits = {}, {}
        for name in names:
            pc_energies = np.array([vals["pc_energy"] for vals in data[name].values()])
            energies = np.array([vals["energies"][:, 0] for vals in data[name].values()])  # cells x models
            ranges[name] = np.ptp(energies, axis=0)
            fits[name] = np.polyfit(pc_energies, energies, 1, w=1 / np.abs(pc_energies))

        # (uncorrected, eFNV single site, eFNV multi-site, FNV single site, FNV multi-site), and the dilute
        # limit extrapolated from the uncorrected energies:
        for name, (expected_ranges, extrapolated_energy) in {
            "v_Ga1_-3": ((1.190, 0.117, 0.117, 0.106, 0.106), 15.779),
            "v_Ga2_-3": ((1.200, 0.165, 0.165, 0.074, 0.074), 15.343),
            "v_Ga_2split_ic_-3": ((1.762, 0.157, 0.223, 0.197, 0.165), 14.613),
            "v_Ga_2split_ib_-3": ((1.142, 0.064, 0.108, 0.160, 0.212), 14.994),
            "v_Ga_3split_68_-3": ((1.055, 0.326, 0.272, 0.261, 0.309), 14.855),
            "v_Ga_3split_27_-3": ((1.361, 0.578, 0.222, 0.644, 0.376), 15.322),
            "v_Ga_4split_119_-3": ((1.626, 0.189, 0.336, 0.333, 0.391), 14.617),
            "v_Ga_4split_218_-3": ((0.760, 0.912, 0.483, 0.660, 0.203), 14.561),
        }.items():
            assert np.allclose(ranges[name], expected_ranges, atol=2e-3), name
            uncorrected, *corrected = ranges[name]
            for single_site, multi_site in [corrected[:2], corrected[2:]]:  # eFNV, FNV
                assert multi_site < uncorrected
                if "split" not in name:  # point vacancies; same single point charge in both models
                    assert np.isclose(single_site, multi_site, atol=1e-8)
                elif name in ["v_Ga_3split_27_-3", "v_Ga_4split_218_-3"]:  # most extended complexes; more
                    assert multi_site < single_site  # consistent with the multi-site model
            slopes, intercepts = fits[name]
            assert np.isclose(intercepts[0], extrapolated_energy, atol=2e-3), name
            # multi-site corrections remove most of the size scaling (single-site don't, for 4split_218):
            assert all(abs(slopes[[2, 4]]) < abs(slopes[0]) / 2), name

        fig, axes = mpl.pyplot.subplots(2, 4, figsize=(16, 8), layout="constrained")
        # colour by charge model, with filled markers & dashed fits for eFNV, open markers & dotted (FNV):
        styles = [(7, "o", "--"), (1, "s", "--"), (2, "D", "--"), (1, "s", ":"), (2, "D", ":")]
        for ax, name in zip(axes.ravel(), names, strict=True):
            pc_energies = np.array([vals["pc_energy"] for vals in data[name].values()])
            fit_range = np.array([min(0, pc_energies.min()), pc_energies.max()])
            for i, (label, (c, marker, ls)) in enumerate(zip(labels, styles, strict=True)):
                energy, error = np.array([vals["energies"][i] for vals in data[name].values()]).T
                style = {"c": f"C{c}", "marker": marker, "mfc": "white" if ls == ":" else f"C{c}"}
                ax.errorbar(pc_energies, energy, yerr=error, label=label, ls="", **style)
                ax.plot(fit_range, np.polyval(fits[name][:, i], fit_range), c=f"C{c}", ls=ls, lw=1)
            for cell, vals in data[name].items():  # label the supercells, next to the uncorrected energies
                ax.annotate(
                    cell, (vals["pc_energy"], vals["energies"][0, 0]), xytext=(3, -10),
                    textcoords="offset points", fontsize=7, c="C7",
                )  # fmt: skip
            ax.axvline(0, c="k", lw=0.5)
            _v, site, *config, charge = name.split("_")  # e.g. v_Ga1_-3, v_Ga_2split_ic_-3
            ax.set_title(rf"$V_{{\text{{{site}}}}}^{{{charge}}}$ {'_'.join(config)}".strip())
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=5)
        fig.supxlabel(r"Point-charge energy of a single $q = -3$ charge in the supercell, $E_{PC}$ (eV)")
        fig.supylabel(r"$E_f - \mu_{Ga}$ at $E_F$ = VBM (eV)")
        return fig

    @custom_mpl_image_compare("Ga2O3_split_vacancies_relative_energies_vs_supercell_size.png")
    def test_relative_energies_vs_supercell_size(self):
        """
        Test the convergence with supercell size of the energies of the point
        and split Ga vacancies in β-Ga2O3 relative to the ground-state split
        vacancy (``v_Ga_2split_ic``) in the same supercell; uncorrected, and
        eFNV-corrected with the charge at a single site (the centroid of the
        complex) or split over the constituent vacancies (-3) and interstitials
        (+3).

        The leading finite-size error (that of the total charge) cancels in
        these relative energies -- as does the point-charge term of the single-
        site corrections, being independent of the position of the charge --
        leaving the differences in the interactions of the charge distributions
        with their periodic images, which only the multi-site model accounts
        for. The relative energies are plotted against the supercell size (top
        row) and the complex minimum image distance (bottom row).
        """
        reference = "v_Ga_2split_ic_-3"
        labels = ["Uncorrected", *(f"eFNV; {model}" for model in self.charge_models)]
        num_atoms: dict[str, int] = {}
        cmids: dict = {}  # complex minimum image distance (CMID) of each configuration in each supercell
        data: dict = {}  # {name: {cell: [energies, estimated errors]}}; for each of ``labels``
        for key, entry in self.defect_dict.items():
            cell, name = key.split("/")
            num_atoms[cell] = len(entry.bulk_entry.structure)
            lattice = entry.bulk_entry.structure.lattice
            frac_coords = [fc for _q, fc in entry.calculation_metadata["point_charges"]]  # (unwrapped)
            cmids.setdefault(name, {})[cell] = _get_complex_min_image_distance_from_matrix(
                lattice.matrix, lattice.get_cartesian_coords(frac_coords)
            )
            energies_and_errors = [(entry.get_ediff(), 0)]
            for label in labels[1:]:
                correction = self._get_corrections()[key][label]
                error = get_efnv_alignment_error(correction.metadata["pydefect_ExtendedFnvCorrection"])
                energies_and_errors.append(
                    (entry.get_ediff() + correction.correction_energy, error * abs(entry.charge_state))
                )
            data.setdefault(name, {})[cell] = np.array(energies_and_errors).T
        relative = {  # energies relative to the ground state in the same supercell (and combined errors)
            name: {
                cell: (energies - data[reference][cell][0], np.hypot(errors, data[reference][cell][1]))
                for cell, (energies, errors) in cell_data.items()
            }
            for name, cell_data in data.items()
            if name != reference
        }

        # ranges (max - min) of the relative energies over the supercells (uncorrected, single-site,
        # multi-site; in eV):
        for name, expected_ranges in {
            "v_Ga1_-3": (0.058, 0.059, 0.157),
            "v_Ga2_-3": (0.027, 0.051, 0.103),
            "v_Ga_2split_ib_-3": (0.121, 0.155, 0.116),
            "v_Ga_3split_68_-3": (0.167, 0.199, 0.132),
            "v_Ga_3split_27_-3": (0.525, 0.683, 0.323),
            "v_Ga_4split_119_-3": (0.135, 0.110, 0.162),
            "v_Ga_4split_218_-3": (0.541, 0.773, 0.327),
        }.items():
            ranges = np.ptp([energies for energies, _errors in relative[name].values()], axis=0)
            assert np.allclose(ranges, expected_ranges, atol=2e-3), name
            if name in ["v_Ga_3split_27_-3", "v_Ga_4split_218_-3"]:  # most supercell-dependent energies
                assert ranges[2] < 0.65 * ranges[0] < 0.65 * ranges[1]  # multi < uncorrected < single site

        # with the multi-site corrections, ``v_Ga_2split_ic`` is the ground state in all supercells with at
        # least 240 atoms (but not in the two smallest), unlike with the single-site corrections:
        min_relative_energies = {
            cell: np.min([energies[cell][0] for energies in relative.values() if cell in energies], axis=0)
            for cell in num_atoms
            if any(cell in energies for energies in relative.values())
        }  # (uncorrected, single-site, multi-site) for each supercell
        assert all(
            (energies[2] > 0) == (num_atoms[cell] >= 240)
            for cell, energies in min_relative_energies.items()
        )
        assert np.isclose(min_relative_energies["3x4x2"][1], -0.141, atol=2e-3)  # 480 atoms; 4split_218

        # hue & marker shape by the number of vacancies in the configuration, with filled markers & solid
        # lines or open markers & dashed lines for the two configurations of each:
        styles = {
            "v_Ga1_-3": ("#2a78d6", "o", True),
            "v_Ga2_-3": ("#2a78d6", "o", False),
            "v_Ga_2split_ib_-3": ("#eb6834", "s", True),
            "v_Ga_3split_68_-3": ("#1baf7a", "D", True),
            "v_Ga_3split_27_-3": ("#1baf7a", "D", False),
            "v_Ga_4split_119_-3": ("#6250d6", "^", True),
            "v_Ga_4split_218_-3": ("#6250d6", "^", False),
        }
        # x-axes: the supercells in order of size (top row), and the complex minimum image distance (CMID)
        # of each configuration in each supercell (bottom row), i.e. the shortest distance from any
        # constituent to a constituent of a periodic image of the complex (the supercell minimum image
        # distance for the point vacancies), which the relative energies of the most extended
        # configurations track (being highest where they come within 6 Å of their images):
        for name, (max_cmid, min_energy, max_energy) in {
            "v_Ga_3split_27_-3": (6, 0.59, 0.27),
            "v_Ga_4split_218_-3": (5, 0.53, 0.31),
        }.items():  # uncorrected energies; > ``min_energy`` if CMID < ``max_cmid``, else < ``max_energy``
            assert all(
                (energies[0] > min_energy) if cmids[name][cell] < max_cmid else (energies[0] < max_energy)
                for cell, (energies, _errors) in relative[name].items()
            )
        cells = sorted(num_atoms, key=lambda cell: (num_atoms[cell], cell))
        x_values = [{name: {cell: i for i, cell in enumerate(cells)} for name in styles}, cmids]
        fig, axes = mpl.pyplot.subplots(
            2, 3, figsize=(15, 10), sharex="row", sharey=True, layout="constrained"
        )
        for row, x in zip(axes, x_values, strict=True):
            for i, ax in enumerate(row):  # uncorrected, single-site, multi-site
                ax.axhline(0, c="k", lw=0.75, label="2split_ic (reference)")
                for name, (colour, marker, filled) in styles.items():
                    ordered = sorted(relative[name], key=lambda cell: (x[name][cell], num_atoms[cell]))
                    energies, errors = np.array([relative[name][cell] for cell in ordered])[:, :, i].T
                    _v, site, *config, _charge = name.split("_")  # e.g. v_Ga1_-3, v_Ga_2split_ic_-3
                    ax.errorbar(
                        [x[name][cell] for cell in ordered],
                        energies,
                        yerr=errors if i else None,
                        c=colour,
                        marker=marker,
                        ms=6.5,
                        mew=1.25,
                        mfc=colour if filled else "white",
                        ls="-" if filled else "--",
                        label="_".join(config) or rf"$V_{{\text{{{site}}}}}$",
                    )
        for ax, label in zip(axes[0], labels, strict=True):
            ax.set_title(label)
            ax.set_xticks(range(len(cells)), [f"{cell}\n{num_atoms[cell]}" for cell in cells], size=8)
        axes[0, 1].set_xlabel("Supercell (number of atoms)")
        axes[1, 1].set_xlabel(
            "Complex minimum image distance (CMID) of the configuration in the supercell (Å)"
        )
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=8)
        fig.supylabel(r"Energy relative to $V_{\text{Ga}}^{-3}$ 2split_ic (eV)")
        return fig

    def test_multi_site_fnv_vs_efnv(self):
        """
        Cross-check the FNV and eFNV corrections of the point and split Ga
        vacancies in β-Ga2O3, for both single and multi-site charge models.

        The electrostatic (lattice) energies of the model charges should match
        (with Gaussian or point model charges respectively), while the
        potential alignments differ (from planar-averaged or atomic site
        potentials respectively), but converge with supercell size.

        Correspondence between multi-site FNV and eFNV correction schemes also
        tracked by the output plot in
        ``test_multi_site_corrections_vs_supercell_size``.
        """
        max_diffs: dict[int, float] = {}  # max |FNV - eFNV| for each supercell size
        for key, corrections in self._get_corrections().items():
            num_atoms = len(self.defect_dict[key].bulk_entry.structure)
            for model in self.charge_models:
                efnv, fnv = corrections[f"eFNV; {model}"], corrections[f"FNV; {model}"]
                efnv_pc_energy = efnv.metadata["pydefect_ExtendedFnvCorrection"].point_charge_correction
                assert np.isclose(fnv.metadata["electrostatic"], efnv_pc_energy, atol=2.5e-3), (key, model)
                diff = abs(fnv.correction_energy - efnv.correction_energy)
                max_diffs[num_atoms] = max(max_diffs.get(num_atoms, 0), diff)

        assert np.isclose(max_diffs[160], 0.337, atol=2e-3)  # 4-split 119 in 1x4x2, single site
        assert all(diff < 0.06 for num_atoms, diff in max_diffs.items() if num_atoms >= 960)

    def test_multi_site_corrections_from_parsed_sites(self):
        """
        End-to-end test of the multi-site corrections, with the point charges
        from ``doped``'s own parsing of the relaxed defect and bulk supercells
        (rather than the stored ``point_charges``); split vacancies are parsed
        as |DefectComplex| objects, for which the charge is split over the
        constituent defects (-3 for ``v_Ga``, +3 for ``Ga_i``) at their
        (wrapped) supercell sites by default, so the corrections must unwrap
        the complexes, which here cross the cell boundary.
        """
        for key, num_sites in {
            "3x4x2/v_Ga1_-3": 1,  # point vacancy; no spurious defect sites from the relaxation
            "4x4x2/v_Ga_2split_ic_-3": 3,
            "2x4x2/v_Ga_3split_68_-3": 5,
            "2x4x2/v_Ga_4split_119_-3": 7,  # spans > complex min image distance, but unwrapping consistent
        }.items():
            entry = deepcopy(self.defect_dict[key])  # don't modify the shared class entries
            with warnings.catch_warnings():  # (re-)parse defect sites, as a complex if multiple
                warnings.simplefilter("ignore")
                _update_defect_entry_structure_metadata(entry, overwrite=True, site_tol=0.4)
            is_complex = isinstance(entry.defect, DefectComplex)
            assert is_complex or entry.constituent_charge_states == [entry.charge_state], key
            defects = entry.defect.defects if is_complex else [entry.defect]
            # n Ga_i and n + 1 v_Ga constituents for n-split vacancies (n = 0 for point vacancy):
            assert sorted(d.name for d in defects) == ["Ga_i"] * (num_sites // 2) + ["v_Ga"] * (
                num_sites // 2 + 1
            ), key
            stored_point_charges = entry.calculation_metadata["point_charges"]  # unwrapped
            stored_frac_coords = np.array([frac_coords for _q, frac_coords in stored_point_charges])
            assert num_sites == 1 or np.any((stored_frac_coords < 0) | (stored_frac_coords >= 1)), key

            for func in [get_kumagai_correction, get_freysoldt_correction]:
                with warnings.catch_warnings():  # warnings for complexes spanning > half these cells
                    warnings.simplefilter("ignore")
                    default_corr = func(entry, verbose=False)
                    stored_corr = func(entry, point_charges=stored_point_charges, verbose=False)
                if is_complex:  # default point charges (stored in metadata) are the formal charges:
                    charges = sorted(q for q, _frac_coords in default_corr.metadata["point_charges"])
                    assert charges == sorted(q for q, _frac_coords in stored_point_charges), key
                else:  # single point charge (at the vacancy site) by default
                    assert "point_charges" not in default_corr.metadata, key
                # the stored Ga_i sites have the relaxation drift (mean displacement of the other atoms,
                # 0.001-0.012 Å here) removed, which changes the corrections by up to 2.6 meV:
                assert np.isclose(
                    default_corr.correction_energy, stored_corr.correction_energy, atol=3e-3
                ), key

            # bare calculation outputs give the same charge model as the parsed entry (here compared with
            # the point charge term, without the site potentials):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed_corr = get_kumagai_correction(
                    entry, defect_outcar=None, bulk_outcar=None, verbose=False
                )
                bare_corr = get_kumagai_correction(
                    charge_state=entry.charge_state,
                    dielectric=entry.calculation_metadata["dielectric"],
                    defect_supercell=entry.defect_supercell,
                    bulk_supercell=entry.bulk_supercell,
                    verbose=False,
                )
            parsed_point_charges, bare_point_charges = (
                corr.metadata.get("point_charges", []) for corr in (parsed_corr, bare_corr)
            )
            assert (
                len(parsed_point_charges) == len(bare_point_charges) == (num_sites if is_complex else 0)
            ), key
            for point_charge, bare_point_charge in zip(
                parsed_point_charges, bare_point_charges, strict=True
            ):
                assert point_charge[0] == bare_point_charge[0], key
                assert np.allclose(point_charge[1], bare_point_charge[1]), key
            assert np.isclose(
                *(
                    corr.metadata["pydefect_ExtendedFnvCorrection"].point_charge_correction
                    for corr in (parsed_corr, bare_corr)
                )
            ), key

    def test_ccd_correction_complex_charge_difference(self):
        """
        Test that the charge difference of the two states is split over the
        constituent point defects of a defect complex by default in the
        configuration coordinate diagram correction (as the differences of the
        constituent charge states for the two charge states).
        """
        entry = deepcopy(self.defect_dict["4x4x2/v_Ga_2split_ic_-3"])  # v_Ga + v_Ga + Ga_i
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _update_defect_entry_structure_metadata(entry, overwrite=True, site_tol=0.4)
        names = [defect.name for defect in entry.defect.defects]
        kwargs = {
            "displaced_supercell": entry.defect_supercell,
            "displacement": 0.5,
            "ion_clamped_dielectric": 3.6,
            "verbose": False,
        }
        for other_charge_state in [-2, -1]:  # 1 and 2 holes, each on one of the Ga vacancies
            with warnings.catch_warnings():  # (point charge term only, without the site potentials)
                warnings.simplefilter("ignore")
                default_corr, single_corr = (
                    get_ccd_correction(
                        entry, other_charge_state=other_charge_state, **kwargs, **charge_kwargs
                    )
                    for charge_kwargs in [{}, {"point_charges": []}]
                )
            assert "point_charges" not in single_corr.metadata  # single charge at the complex centroid
            charges = [
                q for q, _frac_coords in default_corr.metadata["point_charges"]
            ]  # (displacement-scaled)
            assert all(q == 0 for q, name in zip(charges, names, strict=True) if name == "Ga_i")
            assert sorted(q for q, name in zip(charges, names, strict=True) if name == "v_Ga") == sorted(
                [-0.5] * (other_charge_state + 3) + [0] * (-1 - other_charge_state)
            )
            # the point charge term is independent of the position of a single charge, but not of the
            # distribution of two charges:
            assert np.isclose(
                default_corr.correction_energy, single_corr.correction_energy, atol=1e-6
            ) == (other_charge_state == -2)

    def test_split_vacancy_constituent_charge_states(self):
        """
        Test the split of the charge states of the split Ga vacancies over
        their constituent vacancies and interstitials (as used for the default
        multi-site charge corrections), for the fully-ionised (-3) and
        partially-ionised charge states.

        The holes are spread over the (equally probable) ``v_Ga`` constituents,
        taking the first of the equally probable choices; as in hybrid DFT for
        the -2 V_Ga1-Ga_ib-V_Ga1 complex, where the hole localises on one O(I)
        next to one of the vacancies, giving two (inversion-related) variants
        of a -3/-2/+3 split (Skachkov et al., J. Appl. Phys. 125, 185701
        (2019)).
        """
        for key in ["4x4x2/v_Ga_2split_ic_-3", "2x4x2/v_Ga_3split_68_-3", "2x4x2/v_Ga_4split_119_-3"]:
            entry = deepcopy(self.defect_dict[key])  # don't modify the shared class entries
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _update_defect_entry_structure_metadata(entry, overwrite=True, site_tol=0.4)
            names = [defect.name for defect in entry.defect.defects]
            for charge_state in [-3, -2, -1, 0]:  # (-3 calculations, relabelled for the others)
                entry.charge_state = charge_state
                charges = entry.constituent_charge_states
                assert all(q == 3 for q, name in zip(charges, names, strict=True) if name == "Ga_i")
                # (charge_state + 3) holes, spread as evenly as possible over the Ga vacancies:
                holes, extra = divmod(charge_state + 3, names.count("v_Ga"))
                assert (
                    sorted(q for q, name in zip(charges, names, strict=True) if name == "v_Ga")
                    == [-3 + holes] * (names.count("v_Ga") - extra) + [-2 + holes] * extra
                ), (key, charge_state)

            # neutral complexes with charged constituents are also split by default, giving the periodic
            # image interaction of the (neutral) model charge distribution, with no potential alignment
            # term, which matches for eFNV and FNV:
            with warnings.catch_warnings():  # warnings for complexes spanning > half these cells
                warnings.simplefilter("ignore")
                neutral_corrs = [
                    func(entry, verbose=False)
                    for func in [get_kumagai_correction, get_freysoldt_correction]
                ]
            for corr in neutral_corrs:
                assert [q for q, _frac_coords in corr.metadata["point_charges"]] == charges, key
            efnv = neutral_corrs[0].metadata["pydefect_ExtendedFnvCorrection"]
            assert np.isclose(efnv.point_charge_correction, neutral_corrs[0].correction_energy), key
            assert np.isclose(efnv.alignment_correction, 0, atol=1e-8), key
            assert np.isclose(neutral_corrs[1].metadata["potential"], 0, atol=1e-8), key
            assert np.isclose(*(corr.correction_energy for corr in neutral_corrs), atol=1e-3), key
            assert 0.002 < abs(neutral_corrs[0].correction_energy) < 0.05, key  # (either sign)

            # charge states with no candidate split (here beyond any oxidation states of the constituents)
            # use a single point charge at the complex centroid, with a warning:
            entry.charge_state = -20
            assert entry.constituent_charge_states is None
            corr, _output, w = _run_func_and_capture_stdout_warnings(
                get_kumagai_correction, entry, verbose=False
            )
            assert any("Could not split the charge of defect complex" in str(x.message) for x in w), key
            assert "point_charges" not in corr.metadata, key

            # likewise if the constituent oxidation states are undetermined (here when re-parsing with a
            # set ``oxi_state``), while neutral complexes then get no charge correction (and no warning):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _update_defect_entry_structure_metadata(entry, overwrite=True, site_tol=0.4, oxi_state=-3)
            assert {defect.oxi_state for defect in entry.defect.defects} == {"Undetermined"}, key
            for charge_state in [-3, 0]:
                entry.charge_state = charge_state
                assert _needs_charge_correction(entry) == bool(charge_state), key
                corr, _output, w = _run_func_and_capture_stdout_warnings(
                    get_kumagai_correction, entry, verbose=False
                )
                warned = any("Could not split the charge of defect complex" in str(x.message) for x in w)
                assert warned == bool(charge_state), key
                assert "point_charges" not in corr.metadata, key

    @custom_mpl_image_compare("Ga2O3_v_Ga_2split_ic_-3_multi_site_eFNV_plot.png")
    def test_plot_kumagai_2split_multi_site(self):
        """
        Test eFNV correction plotting for the 2-split Ga vacancy (2 V_Ga +
        Ga_i; the ground state) in the largest (1280-atom) supercell, with the
        multi-site charge model.
        """
        entry = self.defect_dict["2x8x4/v_Ga_2split_ic_-3"]
        corr, fig = get_kumagai_correction(
            entry, plot=True, verbose=False, **self._get_charge_models(entry)[1]
        )
        assert np.isclose(corr.correction_energy, 0.685, atol=1e-3)  # 0.691 eV for a single site
        return fig

    @custom_mpl_image_compare("Ga2O3_v_Ga_4split_218_-3_multi_site_eFNV_plot.png")
    def test_plot_kumagai_4split_multi_site(self):
        """
        Test eFNV correction plotting for an extended 4-split Ga vacancy (4
        V_Ga + 3 Ga_i, spanning 8.1 Å) in a 960-atom supercell, with the multi-
        site charge model.
        """
        entry = self.defect_dict["2x4x6/v_Ga_4split_218_-3"]
        (corr, fig), _output, w = _run_func_and_capture_stdout_warnings(
            get_kumagai_correction, entry, plot=True, **self._get_charge_models(entry)[1]
        )
        assert np.isclose(corr.correction_energy, 0.611, atol=1e-3)
        # 4 pairs of charges are more than half the smallest cell dimension (12.2 Å) apart:
        assert sum("more than half the minimum image distance" in str(warn.message) for warn in w) == 4
        return fig

    @custom_mpl_image_compare("Ga2O3_v_Ga_4split_218_-3_single_site_eFNV_plot.png")
    def test_plot_kumagai_4split_single_site(self):
        """
        Test eFNV correction plotting for an extended 4-split Ga vacancy, as in
        ``test_plot_kumagai_4split_multi_site`` but with the charge at a single
        site (the centroid of the complex), for comparison.
        """
        entry = self.defect_dict["2x4x6/v_Ga_4split_218_-3"]
        corr, fig = get_kumagai_correction(
            entry, plot=True, verbose=False, **self._get_charge_models(entry)[0]
        )
        assert np.isclose(corr.correction_energy, 0.583, atol=1e-3)
        return fig

    @custom_mpl_image_compare("Ga2O3_v_Ga_2split_ic_-3_multi_site_FNV_plot.png")
    def test_plot_freysoldt_2split_multi_site(self):
        """
        Test FNV correction plotting for the 2-split Ga vacancy in the largest
        supercell with the multi-site charge model, as in
        ``test_plot_kumagai_2split_multi_site``.
        """
        entry = self.defect_dict["2x8x4/v_Ga_2split_ic_-3"]
        corr, fig = get_freysoldt_correction(
            entry, plot=True, verbose=False, **self._get_charge_models(entry, fnv=True)[1]
        )
        assert np.isclose(corr.correction_energy, 0.692, atol=1e-3)  # 0.685 eV with eFNV
        assert len(corr.metadata["point_charges"]) == 3
        return fig

    @custom_mpl_image_compare("Ga2O3_v_Ga_4split_218_-3_multi_site_FNV_plot.png")
    def test_plot_freysoldt_4split_multi_site(self):
        """
        Test FNV correction plotting for an extended 4-split Ga vacancy with
        the multi-site charge model, as in
        ``test_plot_kumagai_4split_multi_site``.
        """
        entry = self.defect_dict["2x4x6/v_Ga_4split_218_-3"]
        (corr, fig), _output, w = _run_func_and_capture_stdout_warnings(
            get_freysoldt_correction, entry, plot=True, **self._get_charge_models(entry, fnv=True)[1]
        )
        assert np.isclose(corr.correction_energy, 0.596, atol=1e-3)  # 0.611 eV with eFNV
        messages = [str(warn.message) for warn in w if "more than half the" in str(warn.message)]
        assert len(messages) == 4  # as for eFNV
        assert all("(and FNV correction) may be unreliable" in message for message in messages)
        return fig

    @custom_mpl_image_compare("Ga2O3_v_Ga_4split_218_-3_single_site_FNV_plot.png")
    def test_plot_freysoldt_4split_single_site(self):
        """
        Test FNV correction plotting for an extended 4-split Ga vacancy with
        the charge at a single site (the centroid of the complex), as in
        ``test_plot_kumagai_4split_single_site``.
        """
        entry = self.defect_dict["2x4x6/v_Ga_4split_218_-3"]
        corr, fig = get_freysoldt_correction(
            entry, plot=True, verbose=False, **self._get_charge_models(entry, fnv=True)[0]
        )
        assert np.isclose(corr.correction_energy, 0.544, atol=1e-3)  # 0.583 eV with eFNV
        assert "point_charges" not in corr.metadata
        return fig
