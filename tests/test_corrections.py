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
from pymatgen.io.common import VolumetricData
from pymatgen.io.vasp.inputs import Poscar
from pymatgen.io.vasp.outputs import Locpot, Outcar
from test_utils import (
    EXAMPLE_DIR,
    _assert_site_potentials_match,
    _outcar_site_potentials,
    _run_func_and_capture_stdout_warnings,
    _sampled_site_potentials,
    custom_mpl_image_compare,
    data_dir,
    module_path,
    vasp_data_dir,
)

from doped.core import DefectEntry, Vacancy
from doped.corrections import (
    get_ccd_correction,
    get_efnv_alignment_error,
    get_freysoldt_correction,
    get_gkfo_correction,
    get_kumagai_correction,
)
from doped.io.utils import (
    _FALLBACK_SMEARING_WIDTH,
    BOHR_TO_ANGSTROM,
    PAW_COMPENSATION_RADII,
    get_atomic_site_potentials,
)
from doped.io.vasp.outputs import get_core_potentials_from_outcar, get_locpot
from doped.parsing import DefectParser, DefectsParser
from doped.utils.mappings import get_defect_site_indices
from doped.utils.supercells import _get_unwrapped_complex_frac_coords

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
            "bulk_planar_averaged_potentials": bldata,
            "defect_planar_averaged_potentials": dldata,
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
        Test that ``Outcar`` objects can be used as the
        ``defect_site_potentials`` and ``bulk_site_potentials`` inputs, giving
        the same result as their file paths.
        """
        outcar_paths = {
            "defect_site_potentials": f"{self.CdTe_example_dir}/Int_Te_3_2/vasp_ncl/OUTCAR.gz",
            "bulk_site_potentials": f"{self.CdTe_bulk_data_dir}/OUTCAR.gz",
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
            "defect_site_potentials": f"{self.ytos_example_dir}/F_O_1/OUTCAR.gz",
            "bulk_site_potentials": f"{self.ytos_example_dir}/Bulk/OUTCAR.gz",
        }
        corr, fig = get_kumagai_correction(**bare_kwargs, **efnv_kwargs, plot=True)
        assert np.isclose(
            corr.correction_energy, self.F_O_1_entry.corrections["kumagai_charge_correction"], atol=1e-8
        )

        locpots = {
            f"{k}_planar_averaged_potentials": f"{self.ytos_example_dir}/{v}/LOCPOT.gz"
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

        for locpot in [
            "defect_planar_averaged_potentials",
            "bulk_planar_averaged_potentials",
        ]:  # no structure info, to determine the defect site
            with pytest.raises(
                TypeError,
                match="`defect_planar_averaged_potentials` must be a `LOCPOT` path or `Locpot` object",
            ):
                get_freysoldt_correction(**bare_kwargs, **{**fnv_kwargs, locpot: {0: [1.0, 2.0]}})

        return fig

    def test_defect_site_from_bare_structures(self):
        """
        Test the automatic defect site determination used for corrections from
        bare calculation outputs, when the defect coordinates are not given.

        Point defects use the exact ``defect_site_from_structures`` site, while
        cases with no composition difference to the bulk supercell (e.g.
        polarons) are estimated with ``guess_defect_position``. For complexes,
        the centroid of the constituent point defect sites is used.
        """
        from doped.parsing import _get_defect_frac_coords_from_structures

        bulk = Structure.from_file(f"{self.ytos_example_dir}/Bulk/POSCAR")
        assert np.allclose(
            _get_defect_frac_coords_from_structures(self.F_O_1_entry.defect_supercell, bulk),
            self.F_O_1_entry.sc_defect_frac_coords,
            atol=1e-6,
        )

        # complexes; centroid of the constituent defect sites, here for a neighbouring Y-O pair across the
        # periodic boundary, as a divacancy and as a vacancy + substitution pair:
        _dist, image = bulk[0].distance_and_image(bulk[144])
        assert np.any(image)
        centroid = (bulk[0].frac_coords + bulk[144].frac_coords + image) / 2 % 1
        divacancy_supercell, vacancy_substitution_supercell = bulk.copy(), bulk.copy()
        vacancy_substitution_supercell.replace(144, "F")
        vacancy_substitution_supercell.remove_sites([0])
        divacancy_supercell.remove_sites([0, 144])
        for complex_supercell in (divacancy_supercell, vacancy_substitution_supercell):
            complex_corr, _output, w = _run_func_and_capture_stdout_warnings(
                get_kumagai_correction,
                charge_state=-1,
                dielectric=self.ytos_dielectric,
                defect_supercell=complex_supercell,
                bulk_supercell=bulk,
                verbose=False,
            )
            assert any("so their centroid is used as the defect position" in str(i.message) for i in w)
            assert not any("supercell definitions" in str(i.message) for i in w)
            assert np.allclose(
                complex_corr.metadata["pydefect_ExtendedFnvCorrection"].defect_coords, centroid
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
            "defect_site_potentials": final_outcar,
            "bulk_site_potentials": f"{self.ytos_example_dir}/Bulk/OUTCAR.gz",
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
        with pytest.raises(ValueError, match="`defect_site_potentials` and `bulk_site_potentials`"):
            get_gkfo_correction(
                *bare_args, **{**bare_kwargs, "bulk_site_potentials": None, "charge_state": 0}
            )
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
            displaced_site_potentials=outcar,
            verbose=False,
        )
        bare_corr = get_ccd_correction(
            None,
            displaced_supercell,
            0,
            0.6,
            [6, 6, 5],
            self.ytos_dielectric,
            displaced_site_potentials=outcar,
            defect_site_potentials=outcar,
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
        return self.Te_i_2_ent.get_kumagai_correction(plot=True)[1]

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
        self.data_dir = os.path.join(vasp_data_dir, "MgO_v_O_vertical_transition")
        self.initial_outcar = f"{self.data_dir}/initial_+1/OUTCAR.gz"
        self.final_outcar = f"{self.data_dir}/final_+2/OUTCAR.gz"  # same geometry as initial, q = +2
        self.ion_clamped_dielectric = 2.769
        self.dielectric = 2.769 + 6.006378
        self.kwargs = {  # bare calculation outputs for the initial state
            "charge_state": 1,
            "defect_coords": [0.25, 0, 0],
            "defect_supercell": f"{self.data_dir}/initial_+1/POSCAR",
            "bulk_supercell": f"{self.data_dir}/bulk/POSCAR",
            "bulk_site_potentials": f"{self.data_dir}/bulk/OUTCAR.gz",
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
            defect_site_potentials=self.initial_outcar,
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
                    dielectric=dielectric, defect_site_potentials=self.initial_outcar, **self.kwargs
                ).correction_energy
                final_efnv_corr = get_kumagai_correction(
                    dielectric=dielectric, defect_site_potentials=self.final_outcar, **final_kwargs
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
            "displaced_site_potentials": self.final_outcar,
            "defect_site_potentials": self.initial_outcar,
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
                potentials=get_core_potentials_from_outcar(kwargs[f"{key}_site_potentials"]),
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
            "defect_site_potentials": self.final_outcar,
            "bulk_site_potentials": self.initial_outcar,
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
                get_ccd_correction,
                displacement=0.8,
                **dielectrics,
                **{**kwargs, "displaced_site_potentials": None},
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
        with pytest.raises(TypeError, match="multiple values for keyword argument 'bulk_site_potentials'"):
            get_ccd_correction(  # the relaxed structure is the reference here, rather than the bulk
                dielectric=self.dielectric,
                bulk_site_potentials=self.kwargs["bulk_site_potentials"],
                **kwargs,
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
                get_gkfo_correction(
                    None, self.kwargs["bulk_site_potentials"], *args[2:], **self.kwargs
                )  # 64 sites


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
        from ``doped``'s own identification of the defect sites in the relaxed.

        defect and bulk supercells (rather than the stored ``point_charges``):
        -3 on each vacated Ga site and +3 on each Ga interstitial, at their
        (wrapped) positions in the unit cell, so the corrections must unwrap
        the complexes, which here cross the cell boundary.
        """
        for key, num_sites in {
            "3x4x2/v_Ga1_-3": 1,  # point vacancy; no spurious defect sites from the relaxation
            "4x4x2/v_Ga_2split_ic_-3": 3,
            "2x4x2/v_Ga_3split_68_-3": 5,
            "2x4x2/v_Ga_4split_119_-3": 7,  # spans > complex min image distance, but unwrapping consistent
        }.items():
            entry = self.defect_dict[key]
            defect, bulk = entry.sc_entry.structure, entry.bulk_entry.structure
            bulk_idxs, defect_idxs = get_defect_site_indices(defect, bulk, site_tol=0.4)
            point_charges = [(-3, bulk[i].frac_coords) for i in bulk_idxs]
            point_charges += [(3, defect[i].frac_coords) for i in defect_idxs]
            stored_point_charges = entry.calculation_metadata["point_charges"]  # unwrapped
            assert len(point_charges) == len(stored_point_charges) == num_sites, key
            stored_frac_coords = np.array([frac_coords for _q, frac_coords in stored_point_charges])
            assert num_sites == 1 or np.any((stored_frac_coords < 0) | (stored_frac_coords >= 1)), key

            for func in [get_kumagai_correction, get_freysoldt_correction]:
                corrections = []
                for charges in [point_charges, stored_point_charges]:
                    with warnings.catch_warnings():  # warnings for complexes spanning > half these cells
                        warnings.simplefilter("ignore")
                        corrections.append(func(entry, point_charges=charges, verbose=False))
                # the stored Ga_i sites have the relaxation drift (mean displacement of the other atoms,
                # 0.001-0.012 Å here) removed, which changes the corrections by up to 2.6 meV:
                assert np.isclose(*(corr.correction_energy for corr in corrections), atol=3e-3), key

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


class AtomicSitePotentialsTestCase(unittest.TestCase):
    r"""
    Tests for the Gaussian-smeared atomic-site potentials sampled from
    volumetric electrostatic potentials (e.g. VASP ``LOCPOT``\s, espresso
    ``pp.x`` cubes), with ``doped.io.utils.get_atomic_site_potentials``, for
    the eFNV finite-size charge correction.
    """

    def test_smearing_matches_analytic_plane_wave_on_odd_grid(self):
        """
        Smearing a single plane wave must scale it by exactly ``exp(-beta^2
        |G|^2 / 2)``, on odd FFT grids as well as even ones.

        ``n = 35`` with ``h = 17`` places the wave in the Nyquist-most
        frequency bin, which is the one (and only) bin where an
        ``arange(-n//2, n//2)`` frequency ladder assigns the wrong Miller
        index for odd ``n`` (``-18`` rather than ``+17``, i.e. ``|G|^2`` 12%
        too large), giving a site potential ~23% too small here.
        """
        n, h, a, beta = 35, 17, 10.0, 0.3  # odd grid; Nyquist-most bin; cubic cell (Å); beta (Å)
        structure = Structure(Lattice.cubic(a), ["H"], [[0.0, 0.0, 0.0]])
        wave = np.cos(2 * np.pi * h * np.arange(n) / n)  # varies along the first lattice vector only
        data = np.broadcast_to(wave[:, None, None], (n, n, n)).copy()

        volumetric_data = VolumetricData(structure, {"total": data})
        # the sampled potentials are negated, for the ``doped``/``pydefect`` eFNV sign convention:
        site_potential = get_atomic_site_potentials(volumetric_data, beta=beta)["site_potentials"][0]

        # exact; as this site lies on a grid point; the wrong Miller index would shift the result by ~23%:
        assert np.isclose(site_potential, -np.exp(-0.5 * beta**2 * (2 * np.pi * h / a) ** 2), rtol=1e-12)

    def test_per_element_smearing_widths(self):
        """
        With ``beta=None`` (the default), each site must be sampled from the
        grid smeared with *its own* element's width (``rc``, from
        ``PAW_COMPENSATION_RADII``), with elements missing from that table
        falling back to the median tabulated radius with a warning.
        """
        assert np.isclose(_FALLBACK_SMEARING_WIDTH, np.median(list(PAW_COMPENSATION_RADII.values())))
        assert 0.6 < _FALLBACK_SMEARING_WIDTH < 0.7  # bohr; within 25% of the heavy elements it serves
        a, n = 8.0, 20
        structure = Structure(
            Lattice.cubic(a),
            ["Cd", "Te", "Cd", "Tc"],  # Tc is not in ``PAW_COMPENSATION_RADII``
            [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.5, 0.75], [0.75, 0.25, 0.5]],
        )
        axis = np.arange(n) / n
        data = (  # deterministic, non-separable, with enough structure to resolve the widths apart
            np.sin(2 * np.pi * axis)[:, None, None]
            * np.cos(6 * np.pi * axis)[None, :, None]
            * np.sin(8 * np.pi * axis)[None, None, :]
            + np.cos(4 * np.pi * (axis[:, None, None] + axis[None, :, None] + axis[None, None, :]))
        )
        volumetric_data = VolumetricData(structure, {"total": data})

        sampled, _output, w = _run_func_and_capture_stdout_warnings(
            get_atomic_site_potentials, volumetric_data
        )
        assert any(
            issubclass(warning.category, UserWarning)
            and "No PAW compensation-charge radius is tabulated for ['Tc']" in str(warning.message)
            for warning in w
        )
        per_element = sampled["site_potentials"]

        # widths are tabulated in bohr, and so converted here for this (eV, Å) ``VolumetricData`` input:
        for width_bohr, sites in [
            (PAW_COMPENSATION_RADII["Cd"], [0, 2]),
            (PAW_COMPENSATION_RADII["Te"], [1]),
            (_FALLBACK_SMEARING_WIDTH, [3]),  # the fallback width (table median), for Tc
        ]:
            single = get_atomic_site_potentials(volumetric_data, beta=width_bohr * BOHR_TO_ANGSTROM)[
                "site_potentials"
            ]
            assert np.allclose(per_element[sites], single[sites], rtol=0, atol=1e-12)
            others = [i for i in range(len(structure)) if i not in sites]
            assert not np.any(np.isclose(per_element[others], single[others], rtol=0, atol=1e-12))

    def test_beta_dict_input(self):
        """
        ``beta`` can be given as a ``{element symbol: width}`` dict, with
        unlisted elements taking their tabulated default, and keys for elements
        absent from the structure ignored without warning.
        """
        a, n = 8.0, 8
        structure = Structure(
            Lattice.cubic(a), ["Cd", "Te", "Cd"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.5, 0.75]]
        )
        axis = np.arange(n) / n
        data = np.cos(2 * np.pi * (axis[:, None, None] + 2 * axis[None, :, None] - axis[None, None, :]))
        volumetric_data = VolumetricData(structure, {"total": data})

        default = PAW_COMPENSATION_RADII["Te"] * BOHR_TO_ANGSTROM
        mixed = get_atomic_site_potentials(volumetric_data, beta={"Cd": 0.4})["site_potentials"]
        for width, sites in [(0.4, [0, 2]), (default, [1])]:
            single = get_atomic_site_potentials(volumetric_data, beta=width)["site_potentials"]
            assert np.allclose(mixed[sites], single[sites], rtol=0, atol=1e-12)
            others = [i for i in range(len(structure)) if i not in sites]
            assert not np.any(np.isclose(mixed[others], single[others], rtol=0, atol=1e-12))

        # keys for elements absent from the structure are ignored without warning, as the same dict
        # is used for the bulk and every defect supercell:
        sampled, _output, w = _run_func_and_capture_stdout_warnings(
            get_atomic_site_potentials, volumetric_data, beta={"Cd": 0.4, "Mg": 0.3}
        )
        assert not [warning for warning in w if issubclass(warning.category, UserWarning)]
        assert np.array_equal(mixed, sampled["site_potentials"])

    def test_spin_polarised_locpot(self):
        r"""
        Spin-polarised ``LOCPOT``\s hold ``spin_up``/``spin_down`` data, for
        which ``total`` is a deprecated alias in ``pymatgen-core`` (and so an
        error in these tests); their site potentials must match those of the
        same (spin-independent) potential as unpolarised ``total`` data.
        """
        structure = Structure(Lattice.cubic(8.0), ["Cd", "Te"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        axis = np.arange(8) / 8
        data = np.cos(2 * np.pi * (axis[:, None, None] + 2 * axis[None, :, None] - axis[None, None, :]))
        with tempfile.TemporaryDirectory() as tmpdir:
            locpot_path = os.path.join(tmpdir, "LOCPOT")
            Locpot(structure, {"spin_up": data, "spin_down": data}).write_file(locpot_path)
            spin_polarised = get_atomic_site_potentials(get_locpot(locpot_path))["site_potentials"]

        unpolarised = get_atomic_site_potentials(VolumetricData(structure, {"total": data}))
        assert np.allclose(spin_polarised, unpolarised["site_potentials"], rtol=0, atol=1e-10)

    def test_locpot_site_potentials_match_outcar(self):
        r"""
        The default per-element smearing widths (``beta = rc``), checked
        against VASP: site potentials sampled from ``LOCPOT``\s, against the
        core potentials that VASP writes to the ``OUTCAR`` of the same
        calculation (as used by ``pydefect``'s eFNV implementation, and so by
        ``doped`` with VASP).

        Both come from the same code, structures and POTCARs, so any mismatch
        in the (defect - bulk) site potentials far from the defect comes from
        the smearing alone. The mean (defect - bulk) site potentials over the
        eFNV sampling region must match to within 3 mV for each element, and
        the eFNV corrections to within 5 meV.

        Currently the largest differences are 2.2 mV (Cd) and 3.6 meV (CdTe
        ``v_Cd_-2``), and 1.9 mV (O) and 0.7 meV for MgO. Using ``rc /
        sqrt(2)``, or mixing up bohr and Å (widths 1.89x too small or large)
        breaks these, with Cd potentials off by 5.3, 6.9 and 15.9 mV, and the
        CdTe correction by 8.9, 12.2 and 24.0 meV.

        The MgO data is a single point of the unrelaxed ``Mg_O_+1`` supercell
        (so its defect entry is taken from the stored ``DefectsGenerator``),
        with reduced ``LOCPOT``\s; see
        ``tests/data/vasp/MgO_LOCPOT_vs_OUTCAR/README.md``.
        """
        cdte_dir = f"{data_dir}/vasp/CdTe_charge_correction_tests"
        mgo_dir = f"{data_dir}/vasp/MgO_LOCPOT_vs_OUTCAR"
        ytos_dir = f"{EXAMPLE_DIR}/YTOS"

        def parsed(defect_dir, bulk_dir, dielectric):
            entry = DefectParser.from_paths(defect_dir, bulk_dir, dielectric=dielectric).defect_entry
            return entry, {"defect": defect_dir, "bulk": bulk_dir}, dielectric

        with warnings.catch_warnings():  # parsing warnings are not under test here
            warnings.simplefilter("ignore")
            mgo_entry = loadfn(f"{EXAMPLE_DIR}/MgO/MgO_defects_generator.json.gz")["Mg_O_+1"]
            systems = {  # name: (defect entry, {"defect"/"bulk": calculation directory}, dielectric)
                "CdTe v_Cd_-2": parsed(f"{cdte_dir}/v_Cd_-2_vasp_gam", f"{cdte_dir}/bulk_vasp_gam", 9.13),
                "YTOS F_O_1": parsed(f"{ytos_dir}/F_O_1", f"{ytos_dir}/Bulk", [40.7, 40.7, 25.2]),
                "MgO Mg_O_+1": (
                    mgo_entry,
                    {"defect": f"{mgo_dir}/Mg_O_+1", "bulk": f"{mgo_dir}/MgO_bulk"},
                    9.9934,
                ),
            }

        for name, (entry, calc_dirs, dielectric) in systems.items():
            with self.subTest(name):
                sampled = {
                    key: get_atomic_site_potentials(get_locpot(f"{path}/LOCPOT.gz"))
                    for key, path in calc_dirs.items()
                }
                _assert_site_potentials_match(
                    name,
                    entry,
                    dielectric,
                    _sampled_site_potentials(sampled, entry),
                    _outcar_site_potentials(calc_dirs),
                )
