"""
Core functions and classes for defects in doped.
"""

import collections
import contextlib
import copy
import warnings
from collections.abc import Iterable
from copy import deepcopy
from functools import cached_property
from math import comb
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from monty.serialization import dumpfn, loadfn
from pymatgen.analysis.defects import core, thermo, utils
from pymatgen.core.bond_valence import BVAnalyzer
from pymatgen.core.entries import ComputedEntry, ComputedStructureEntry
from pymatgen.core.periodic_table import DummySpecies
from pymatgen.io.vasp.outputs import Locpot, Outcar, Procar, Vasprun
from pymatgen.util.typing import PathLike
from scipy.constants import value as constants_value

from doped._oxi_states import (
    _guess_and_set_struct_oxi_states_icsd_prob,
    _guess_and_set_struct_oxi_states_icsd_prob_process,
)
from doped.utils import (
    _doped_obj_properties_methods,
    _signed_charge,
    get_mp_context,
    vise_handling,
    warn_once,
)
from doped.utils.efficiency import (
    Composition,
    Element,
    PeriodicSite,
    Structure,
    StructureMatcher_scan_stol,
    cache_species,
)
from doped.utils.parsing import (
    _get_bulk_supercell,
    _get_output_files_and_check_if_multiple,
    _multiple_files_warning,
    _num_electrons_from_charge_state,
    _simple_spin_degeneracy_from_num_electrons,
    _update_defect_entry_structure_metadata,
    get_matching_site,
    get_procar,
    get_vasprun,
    spin_degeneracy_from_vasprun,
)

_kB = constants_value("Boltzmann constant in eV/K")

if TYPE_CHECKING:
    import matplotlib as mpl
    import plotly.graph_objects as go
    from matplotlib.pyplot import Figure
    from pydefect.analyzer.band_edge_states import BandEdgeStates


_mp = get_mp_context()  # https://github.com/python/cpython/pull/100229


_falling_back_to_common_oxi_states_warning = (
    "Oxidation states could not be guessed. The most common oxidation state for each element will be "
    "used, which may not be appropriate! Oxidation states are used in charge state guessing. You can "
    "manually edit charge states with the add/remove_charge_states methods (see tutorials), or you can "
    "set the oxidation states of the input structure (e.g. using "
    "structure.add_oxidation_state_by_element()) and re-initialize DefectsGenerator()."
)


class DefectEntry(thermo.DefectEntry):
    """
    ``doped`` |DefectEntry| object, representing a single calculation of a
    defect, in a given charge state and supercell.

    While |Defect| defines a defect type (in terms of its site(s) and host
    structure, independent of charge state or supercell), ``DefectEntry``
    represents a `calculation` of a defect; in a specific charge state and
    supercell, along with the associated calculation settings & metadata,
    results (energies, structures, eigenvalues etc.), finite-size charge
    corrections, degeneracy factors etc. These are the objects used to compute
    defect formation energies and concentrations (see |DefectThermodynamics|).
    """

    def __init__(
        self,
        defect: "Defect",
        charge_state: int,
        sc_entry: ComputedStructureEntry,
        corrections: dict[str, float] | None = None,
        corrections_metadata: dict[str, Any] | None = None,
        sc_defect_frac_coords: tuple[float, float, float] | None = None,
        bulk_entry: ComputedEntry | None = None,
        entry_id: str | None = None,
        name: str | None = None,
        calculation_metadata: dict[str, Any] | None = None,
        degeneracy_factors: dict[str, float] | None = None,
        conventional_structure: Structure | None = None,
        conv_cell_frac_coords: np.ndarray | None = None,
        equiv_conv_cell_frac_coords: list[np.ndarray] | None = None,
        _BilbaoCS_conv_cell_vector_mapping: list[int] | None = None,
        wyckoff: str | None = None,
        charge_state_guessing_log: list[dict] | None = None,
        defect_supercell: Structure | None = None,
        defect_supercell_site: PeriodicSite | None = None,
        equivalent_supercell_sites: list[PeriodicSite] | None = None,
        defect_supercell_sites: list[PeriodicSite] | None = None,
        equivalent_supercell_complexes: list[list[PeriodicSite]] | None = None,
        bulk_supercell: Structure | None = None,
        _bulk_entry_energy: float | None = None,
        _sc_entry_energy: float | None = None,
    ):
        """
        Subclass of the ``pymatgen-analysis-defects``
        :class:`~pymatgen.analysis.defects.thermo.DefectEntry` class, with
        additional attributes used by ``doped``.

        Core Attributes:
            defect:
                ``doped``/``pymatgen`` defect object corresponding to the
                defect in the entry.
            charge_state:
                Charge state of the defect.
            sc_entry:
                ``pymatgen`` |ComputedStructureEntry| for the `defect`
                supercell.
            sc_defect_frac_coords:
                The fractional coordinates of the defect in the supercell.
                For substitutions and interstitials this is the `relaxed` site
                of the substituting/interstitial atom, while for vacancies it
                is the vacated site from the (unrelaxed) `bulk` supercell.
            bulk_entry:
                ``pymatgen`` |ComputedEntry| for the bulk supercell
                reference. Required for calculating defect formation energy.
            corrections:
                A dictionary of energy corrections which are summed and added
                to the defect formation energy.
            corrections_metadata:
                A dictionary that acts as a generic container for storing
                information about how the corrections were calculated. Only
                used for debugging and plotting purposes.

        Parsing Attributes:
            calculation_metadata:
                A dictionary of calculation parameters and data, used to
                perform charge corrections and compute formation energies.
            degeneracy_factors:
                A dictionary of degeneracy factors contributing to the total
                degeneracy of the defect species (such as spin and
                configurational degeneracy etc). This is an important factor in
                the defect concentration equation
                (https://doi.org/10.1039/D2FD00043A,
                https://doi.org/10.1038/s41578-025-00879-y,
                https://doi.org/10.1039/D3CS00432E), and so affects the output
                of the defect concentration / Fermi level functions. Spin and
                configurational (geometry) degeneracy factors are automatically
                determined by ``doped`` during parsing (for details, see the
                ``spin_degeneracy_from_vasprun()``,
                |get_orientational_degeneracy| and
                |point_symmetry_from_defect_entry| functions), but can also be
                edited in ``DefectEntry.degeneracy_factors``.
                For discussion, see the :ref:`Tips:Magnetization` tips section.

        Generation Attributes:
            name:
                The ``doped``-generated name of the defect entry. See
                |DefectsGenerator| for the doped naming algorithm.
            conventional_structure:
                Conventional cell structure of the host according to the Bilbao
                Crystallographic Server (BCS) definition, used to determine
                defect site Wyckoff labels and multiplicities.
            conv_cell_frac_coords:
                Fractional coordinates of the defect in the conventional cell.
            equiv_conv_cell_frac_coords:
                Symmetry-equivalent defect positions in fractional coordinates
                of the conventional cell.
            _BilbaoCS_conv_cell_vector_mapping:
                A vector mapping the lattice vectors of the ``spglib``-defined
                conventional cell to that of the Bilbao Crystallographic Server
                definition (these are equal for most space groups).
            wyckoff:
                Wyckoff label of the defect site.
            charge_state_guessing_log:
                A log of the input & computed values used to determine charge
                state probabilities.
            defect_supercell:
                ``pymatgen`` |Structure| object of the defect supercell.
            defect_supercell_site:
                ``pymatgen`` |PeriodicSite| object of the defect in the
                defect supercell.
            equivalent_supercell_sites:
                List of ``pymatgen`` |PeriodicSite| objects of
                symmetry-equivalent defect sites in the defect supercell.
            defect_supercell_sites:
                For defect complexes, the ``pymatgen`` |PeriodicSite| objects
                of the constituent point defects in the defect supercell
                (ordered as ``DefectComplex.defects``). ``None`` for point
                defects, for which ``defect_supercell_site`` is used instead:
                the complex centroid is given by ``defect_supercell_site`` and
                ``sc_defect_frac_coords``.
            equivalent_supercell_complexes:
                For defect complexes, the symmetry-equivalent placements of
                the complex in the defect supercell, each a list of
                constituent |PeriodicSite| objects, ordered as
                ``defect_supercell_sites``. ``None`` for point defects, for
                which ``equivalent_supercell_sites`` is used instead.
            bulk_supercell:
                ``pymatgen`` |Structure| object of the bulk (pristine,
                defect-free) supercell.
        """
        # core attributes:
        self.defect = defect
        self.charge_state = int(charge_state)
        self.sc_entry = sc_entry
        self.corrections = corrections if corrections is not None else {}
        self.corrections_metadata = corrections_metadata if corrections_metadata is not None else {}
        self.sc_defect_frac_coords = sc_defect_frac_coords
        self.bulk_entry = bulk_entry
        if sc_entry is None and not entry_id:
            self.entry_id = "N/A"  # otherwise crashes unnecessarily with pymatgen defects
        else:
            self.entry_id = entry_id or sc_entry.entry_id

        # doped attributes:
        self.calculation_metadata = calculation_metadata if calculation_metadata is not None else {}
        self.degeneracy_factors = degeneracy_factors if degeneracy_factors is not None else {}
        self.conventional_structure = conventional_structure
        self.conv_cell_frac_coords = conv_cell_frac_coords
        self.equiv_conv_cell_frac_coords = (
            equiv_conv_cell_frac_coords if equiv_conv_cell_frac_coords is not None else []
        )
        self._BilbaoCS_conv_cell_vector_mapping = (
            _BilbaoCS_conv_cell_vector_mapping
            if _BilbaoCS_conv_cell_vector_mapping is not None
            else [0, 1, 2]
        )
        self.wyckoff = wyckoff
        self.charge_state_guessing_log = charge_state_guessing_log
        self.defect_supercell = defect_supercell
        self.defect_supercell_site = defect_supercell_site
        self.equivalent_supercell_sites = (
            equivalent_supercell_sites if equivalent_supercell_sites is not None else []
        )
        self.defect_supercell_sites = defect_supercell_sites  # ``None`` for point defects
        self.equivalent_supercell_complexes = equivalent_supercell_complexes
        self.bulk_supercell = bulk_supercell
        self._bulk_entry_energy = _bulk_entry_energy
        self._sc_entry_energy = _sc_entry_energy
        if name is None:
            # try get using doped functions:
            try:
                from doped.generation import get_defect_name_from_defect

                name_wout_charge = get_defect_name_from_defect(self.defect)
            except Exception:
                name_wout_charge = self.defect.name

            self.name = f"{name_wout_charge}_{_signed_charge(self.charge_state)}"
        else:
            self.name = name

    def to_json(self, filename: PathLike | None = None):
        """
        Save the |DefectEntry| object to a json file, which can be reloaded
        with the ``DefectEntry.from_json()`` class method.

        Note that file extensions with ".gz" will be automatically compressed
        (recommended to save space)!

        Args:
            filename (PathLike):
                Filename to save json file as. If None, the filename will
                be set as ``{DefectEntry.name}_DefectEntry.json.gz``.
        """
        # ignore warning about oxidation states not summing to Structure charge:
        warnings.filterwarnings("ignore", message=".*unset_charge.*")

        if filename is None:
            filename = f"{self.name}_DefectEntry.json.gz"

        dumpfn(self, filename)

    @classmethod
    def from_json(cls, filename: str):
        """
        Load a |DefectEntry| object from a json(.gz) file.

        Note that ``.json.gz`` files can be loaded directly.

        Args:
            filename (PathLike):
                Filename of json file to load |DefectEntry| from.

        Returns:
            |DefectEntry| object
        """
        return loadfn(filename)

    @classmethod
    def from_dict(cls, d: dict):
        """
        Class method to create a |DefectEntry| object from a dictionary.

        Defined to avoid unnecessary ``vise``/``pydefect`` INFO messages.

        Args:
            d (dict):
                Dictionary representation of the |DefectEntry| object.

        Returns:
            |DefectEntry| object
        """
        # drop legacy keys from JSONs generated with older ``doped`` versions (<v4)
        d = {k: v for k, v in d.items() if k not in ("_bulk_entry_hash", "_sc_entry_hash")}
        with vise_handling():  # avoid vise issues (warning suppression, logging, Windows bug)
            return super().from_dict(d)

    def _check_correction_error_and_return_output(
        self,
        correction_output,
        correction_error,
        return_correction_error=False,
        type="FNV",
        error_tolerance=0.025,
    ):
        if return_correction_error:
            if isinstance(correction_output, tuple):  # correction_output may be a tuple, so amalgamate:
                return (*correction_output, correction_error)
            return correction_output, correction_error

        if (
            correction_error > error_tolerance
        ):  # error in charge correction is greater than the tolerance, warn the user
            # if greater than 10 meV, round energy values to meV, else use scientific notation:
            error_str = f"{correction_error:.3f}" if error_tolerance >= 0.01 else f"{correction_error:.2e}"
            tol_str = f"{error_tolerance:.3f}" if error_tolerance >= 0.01 else f"{error_tolerance:.2e}"

            warnings.warn(
                f"Estimated error in the {'Freysoldt (FNV)' if type == 'FNV' else 'Kumagai (eFNV)'} "
                f"charge correction for defect {self.name} is {error_str} eV (i.e. which is greater than "
                f"the `error_tolerance`: {tol_str} eV). You may want to check the accuracy of the "
                f"correction by plotting the site potential differences (using "
                f"`defect_entry.get_{'freysoldt' if type == 'FNV' else 'kumagai'}_correction()` with "
                f"`plot=True`). Large errors are often due to unstable or shallow defect charge states ("
                f"which can't be accurately modelled with the supercell approach; see "
                f"https://doped.readthedocs.io/en/latest/Tips.html#perturbed-host-states-shallow-defects"
                f"). Note that this estimated error is a lower bound, from the sampling noise in the "
                f"potential alignment. If this error is not acceptable, you may need to use a larger "
                f"supercell for more accurate energies."
            )

        return correction_output

    def get_freysoldt_correction(
        self,
        dielectric: float | np.ndarray | list | None = None,
        defect_locpot: PathLike | Locpot | dict | None = None,
        bulk_locpot: PathLike | Locpot | dict | None = None,
        point_charges: list[tuple[float, np.ndarray | list]] | None = None,
        plot: bool = False,
        filename: PathLike | None = None,
        axis=None,
        return_correction_error: bool = False,
        error_tolerance: float = 0.025,
        style_file: PathLike | None = None,
        ax: "mpl.axes.Axes | list[mpl.axes.Axes] | np.ndarray | None" = None,
        **kwargs,
    ) -> utils.CorrectionResult:
        """
        Compute the Freysoldt (FNV) correction for the ``DefectEntry``.

        Note that the Kumagai-Oba (eFNV) correction
        (``get_kumagai_correction()``) is generally recommended over FNV, being
        more robust and efficient (and is used by default when parsing, if
        ``OUTCAR`` files are available).

        The correction is added to the ``defect_entry.corrections`` dictionary
        (to be used in following formation energy calculations). If this
        correction is used, please cite Freysoldt's original paper;
        10.1103/PhysRevLett.102.016402.

        Anisotropic dielectric screening is treated as in ``sxdefectalign``,
        using the full dielectric tensor for the periodic (lattice) energy of
        the model charge and its planar-averaged long-range potential, and the
        spherical average of the dielectric tensor for the isolated energy and
        the G = 0 (alignment) term.

        The charge correction error is estimated from the sampling noise in the
        potential alignment; the average standard deviation of the
        planar-averaged potential difference in the sampling region, multiplied
        by the defect charge. This is a lower bound on the error in the charge
        correction, which is itself a lower bound on the remnant finite-size
        error.

        The defect coordinates are taken as the relaxed defect site by default
        (``DefectEntry.defect_supercell_site``) -- which is the bulk site for
        vacancies, but this can be overridden with the ``defect_frac_coords``
        keyword argument. For defect complexes, the charge is instead split
        over the constituent point defects with the most probable (estimated)
        split by default (see ``point_charges`` in
        :func:`~doped.corrections.get_freysoldt_correction`).

        As a general rule of thumb, the charge correction terms should follow
        relatively consistent trends in terms of magnitudes. A large outlier
        (easily scanned with |get_formation_energies|) often indicates
        something unusual/unexpected. See the FNV/eFNV and other finite-size
        charge correction papers for further details.

        Args:
            dielectric (float or int or 3x1 matrix or 3x3 matrix):
                Total dielectric constance (ionic + static contributions), in
                the same xyz Cartesian basis as the bulk supercell calculation
                (likely but not necessarily the same as the raw output of a
                VASP dielectric calculation, if an oddly-defined primitive cell
                is used). If ``None``, then the dielectric constant is taken
                from the |DefectEntry| ``calculation_metadata`` if available.
                See the |Dielectric Constant| tutorial section for information
                on calculating and converging the dielectric constant.
            defect_locpot:
                Path to the output VASP ``LOCPOT`` file from the defect
                supercell calculation, or the corresponding ``pymatgen``
                ``Locpot`` object, or a dictionary of the planar-averaged
                potential in the form: ``{i: Locpot.get_average_along_axis(i)
                for i in [0,1,2]}``. If ``None``, will try to use
                ``defect_locpot`` from the ``defect_entry``
                ``calculation_metadata`` if available.
            bulk_locpot:
                Path to the output VASP ``LOCPOT`` file from the bulk supercell
                calculation, or the corresponding ``pymatgen`` ``Locpot``
                object, or a dictionary of the planar-averaged potential as:
                ``{i: Locpot.get_average_along_axis(i) for i in [0,1,2]}``.
                If ``None``, will try to use ``bulk_locpot`` from the
                ``defect_entry`` ``calculation_metadata`` if available.
            point_charges (list[tuple[float, ArrayLike]]):
                List of ``(charge, frac_coords)`` pairs specifying multiple
                (Gaussian) model charges for the defect (e.g. for the
                constituents of a defect complex), used in place of a single
                charge (total defect charge at the defect site), as with
                multiple charges in ``sxdefectalign``. The charges must sum to
                the defect charge state, and are unwrapped to a single (minimum
                image) configuration. The potential alignment along each axis
                is then sampled furthest from all charges. If ``None``
                (default), a single charge is used for point defects (or if
                ``defect_frac_coords`` is set), while the charge of a defect
                complex is split over its constituent point defects, using the
                most probable split of the charge state
                (``DefectEntry.constituent_charge_states``; based on the
                probabilities of the constituent oxidation states). This
                includes neutral complexes with charged constituents (e.g.
                Schottky pairs), for which the correction is the periodic image
                interaction of the model charges. If no such split can be
                determined, a single charge is used (with a warning). Set to
                ``[]`` to use a single charge for defect complexes.
            plot (bool):
                Whether to plot the FNV electrostatic potential plots (for
                manually checking the behaviour of the charge correction here).
            filename (PathLike):
                Filename to save the FNV electrostatic potential plots to.
                If None, plots are not saved.
            axis (int or None):
                If int, then the FNV electrostatic potential plot along the
                specified axis (0, 1, 2 for a, b, c) will be plotted. Note that
                the output charge correction is still that for `all` axes.
                If None, then all three axes are plotted.
            return_correction_error (bool):
                If True, also returns the average standard deviation of the
                planar-averaged potential difference times the defect charge; a
                lower bound on the error in the charge correction (itself a
                lower bound on the remnant finite-size error), based on
                sampling noise. Default is False.
            error_tolerance (float):
                If the estimated error in the charge correction (a lower bound,
                from the sampling noise in the potential alignment) is greater
                than this value (in eV), then a warning is raised.
                (default: 0.025 eV)
            style_file (PathLike):
                Path to a ``.mplstyle`` file to use for the plot. If ``None``
                (default), uses the default doped style
                (from ``doped/utils/doped.mplstyle``).
            ax (plt.Axes, list[plt.Axes]):
                ``matplotlib`` ``Axes`` to plot onto (e.g. for multi-panel
                figures), rather than creating a new figure, in which case the
                parent ``Figure`` of the ``Axes`` is returned. If ``axis`` is
                ``None`` (all three axes plotted), a list/array of three
                ``Axes`` (for the a, b and c axes, in order) should be given
                (note that the shared y-axis of the default three-panel figure
                is not applied to user-provided ``Axes``), otherwise a single
                ``Axes``. Default: None.
            **kwargs:
                Additional kwargs to pass to
                :func:`~doped.corrections.get_freysoldt_correction` (e.g.
                ``q_model``, ``energy_cutoff``, ``mad_tol``,
                ``defect_frac_coords``).

        Returns:
            ``utils.CorrectionResults`` (summary of the corrections applied and
            metadata), and the ``matplotlib`` ``Figure`` object (or axis object
            if axis specified) if ``plot`` is True, and the estimated charge
            correction error if ``return_correction_error`` is ``True``.
        """
        from doped.corrections import get_freysoldt_correction

        if dielectric is None:
            dielectric = self.calculation_metadata.get("dielectric")
        if dielectric is None:
            raise ValueError(
                "No dielectric constant provided, either as a function argument or in "
                "defect_entry.calculation_metadata."
            )

        fnv_correction_output = get_freysoldt_correction(
            defect_entry=self,
            dielectric=dielectric,
            defect_locpot=defect_locpot,
            bulk_locpot=bulk_locpot,
            point_charges=point_charges,
            plot=plot,
            filename=filename,
            axis=axis,
            style_file=style_file,
            ax=ax,
            **kwargs,
        )
        correction = fnv_correction_output if not plot and filename is None else fnv_correction_output[0]
        self.corrections.update({"freysoldt_charge_correction": correction.correction_energy})
        self._check_if_multiple_finite_size_corrections()
        self.corrections_metadata.update({"freysoldt_charge_correction": correction.metadata.copy()})

        # check accuracy of correction:
        correction_error = np.mean(
            [
                np.sqrt(axis_plot_data["pot_corr_uncertainty_md"]["stats"]["variance"])
                for axis_plot_data in correction.metadata["plot_data"].values()
            ]
            or [0.0]  # no potential alignment term (neutral defects without LOCPOTs)
        ) * abs(self.charge_state)
        self.corrections_metadata.update({"freysoldt_charge_correction_error": correction_error})

        return self._check_correction_error_and_return_output(
            fnv_correction_output,
            correction_error,
            return_correction_error,
            type="FNV",
            error_tolerance=error_tolerance,
        )

    def get_kumagai_correction(
        self,
        dielectric: float | np.ndarray | list | None = None,
        defect_region_radius: float | None = None,
        excluded_indices: list[int] | None = None,
        defect_outcar: PathLike | Outcar | None = None,
        bulk_outcar: PathLike | Outcar | None = None,
        point_charges: list[tuple[float, np.ndarray | list]] | None = None,
        plot: bool = False,
        filename: PathLike | None = None,
        return_correction_error: bool = False,
        error_tolerance: float = 0.025,
        style_file: PathLike | None = None,
        **kwargs,
    ):
        """
        Compute the Kumagai (eFNV) finite-size charge correction for the
        defect_entry. Compatible with both isotropic/cubic and anisotropic
        systems. This is the recommended charge correction scheme in ``doped``
        (used by default when parsing, if ``OUTCAR`` files are available),
        being more robust and efficient than the Freysoldt (FNV) scheme.

        The correction is added to the ``defect_entry.corrections`` dictionary
        (to be used in following formation energy calculations).

        Typically for reasonably well-converged supercell sizes, the default
        ``defect_region_radius`` works perfectly well. However, for certain
        materials at small/intermediate supercell sizes, you may want to adjust
        this (and/or ``excluded_indices``) to ensure the best sampling of the
        plateau region away from the defect position -- ``doped`` should throw
        a warning in these cases (about the correction error being above the
        default tolerance (25 meV)). For example, with layered materials, the
        defect charge is often localised to one layer, so we may want to adjust
        ``defect_region_radius`` and/or ``excluded_indices`` to ensure that
        only sites in other layers are used for the sampling region (plateau) -
        see example on doped docs ``Tips`` page.

        The correction error is estimated from the sampling noise in the
        potential alignment; the (multiplicity-weighted) standard error of the
        mean of the sampled (inequivalent) site potential differences,
        multiplied by the defect charge (see
        :func:`~doped.corrections.get_efnv_alignment_error`). This is a lower
        bound on the error in the charge correction, which is itself a lower
        bound on the remnant finite-size error.

        If this correction is used, please cite the Kumagai & Oba (eFNV) paper:
        10.1103/PhysRevB.89.195205 and the ``pydefect`` paper: "Insights into
        oxygen vacancies from high-throughput first-principles calculations" Yu
        Kumagai, Naoki Tsunoda, Akira Takahashi, and Fumiyasu Oba Phys. Rev.
        Materials 5, 123803 (2021) -- 10.1103/PhysRevMaterials.5.123803

        The defect coordinates are taken as the relaxed defect site by default
        (``DefectEntry.defect_supercell_site``) -- which is the bulk site for
        vacancies, but this can be overridden with the ``defect_coords``
        keyword argument. For defect complexes, the charge is instead split
        over the constituent point defects with the most probable (estimated)
        split by default (see ``point_charges`` in
        :func:`~doped.corrections.get_kumagai_correction`).

        As a general rule of thumb, the charge correction terms should follow
        relatively consistent trends in terms of magnitudes. A large outlier
        (easily scanned with |get_formation_energies|) often indicates
        something unusual/unexpected. See the FNV/eFNV and other finite-size
        charge correction papers for further details.

        Args:
            dielectric (float or int or 3x1 matrix or 3x3 matrix):
                Total dielectric constance (ionic + static contributions), in
                the same xyz Cartesian basis as the bulk supercell calculation
                (likely but not necessarily the same as the raw output of a
                VASP dielectric calculation, if an oddly-defined primitive cell
                is used). If ``None``, then the dielectric constant is taken
                from the |DefectEntry| ``calculation_metadata`` if available.
                See the |Dielectric Constant| tutorial section for information
                on calculating and converging the dielectric constant.
            defect_region_radius (float):
                Radius of the defect region (in Å). Sites outside the defect
                region are used for sampling the electrostatic potential far
                from the defect (to obtain the potential alignment). If
                ``None`` (default), uses half the largest distance between
                parallel cell faces (as in ``pydefect``), reduced as necessary
                to include at least 8 inequivalent sites in the sampling region
                (or a quarter of all inequivalent sites if fewer, with a
                minimum of 3 sites).
            excluded_indices (list):
                List of site indices (in the defect supercell) to exclude from
                the site potential sampling in the correction calculation/plot.
                If None (default), no sites are excluded.
            defect_outcar (PathLike or |Outcar|):
                Path to the output ``VASP`` ``OUTCAR`` file from the defect
                supercell calculation, or the corresponding ``pymatgen``
                |Outcar| object. If ``None``, will use
                ``defect_supercell_site_potentials`` from the ``defect_entry``
                ``calculation_metadata`` if available.
            bulk_outcar (PathLike or |Outcar|):
                Path to the output ``VASP`` ``OUTCAR`` file from the bulk
                supercell calculation, or the corresponding ``pymatgen``
                |Outcar| object. If None, will try to use
                ``bulk_supercell_site_potentials`` from the ``defect_entry``
                ``calculation_metadata`` if available.
            point_charges (list[tuple[float, ArrayLike]]):
                List of ``(charge, frac_coords)`` pairs specifying multiple
                point charges for the defect (e.g. for the constituents of a
                defect complex), used in place of a single point charge (total
                defect charge at
                ``DefectEntry.defect_supercell_site``/``defect_coords``). The
                charges must sum to the defect charge state. The point charges
                are unwrapped to a single (minimum image) configuration, and
                the potential sampling region is then defined by the distance
                to the nearest point charge (so ``defect_region_radius``
                applies around each). If ``None`` (default), a single point
                charge is used for point defects (or if ``defect_coords`` is
                set), while the charge of a defect complex is split over its
                constituent point defects, using the most probable split of the
                charge state (``DefectEntry.constituent_charge_states``; based
                on the probabilities of the constituent oxidation states). This
                includes neutral complexes with charged constituents (e.g.
                Schottky pairs), for which the correction is the periodic image
                interaction of the point charges (with no potential alignment
                term, so the site potentials are not required). If no such
                split can be determined, a single point charge is used (with a
                warning). Set to ``[]`` to use a single point charge for defect
                complexes.
            plot (bool):
                Whether to plot the Kumagai site potential plots (for
                manually checking the behaviour of the charge correction here).
            filename (PathLike):
                Filename to save the Kumagai site potential plots to.
                If None, plots are not saved.
            return_correction_error (bool):
                If True, also returns the (multiplicity-weighted) standard
                error of the mean of the sampled (inequivalent) site potential
                differences times the defect charge; a lower bound on the error
                in the charge correction (itself a lower bound on the remnant
                finite-size error), based on sampling noise. Default is False.
            error_tolerance (float):
                If the estimated error in the charge correction (a lower bound,
                from the sampling noise in the potential alignment) is greater
                than this value (in eV), then a warning is raised.
                (default: 0.025 eV)
            style_file (PathLike):
                Path to a ``.mplstyle`` file to use for the plot. If ``None``
                (default), uses the default doped style
                (from ``doped/utils/doped.mplstyle``).
            **kwargs:
                Additional kwargs to pass to
                :func:`~doped.corrections.get_kumagai_correction` (e.g.
                ``defect_coords``).

        Returns:
            ``utils.CorrectionResults`` (summary of the corrections applied and
            metadata), and the ``matplotlib`` ``Figure`` object if ``plot`` is
            ``True``, and the estimated charge correction error if
            ``return_correction_error`` is ``True``.
        """
        from doped.corrections import get_efnv_alignment_error, get_kumagai_correction

        if dielectric is None:
            dielectric = self.calculation_metadata.get("dielectric")
        if dielectric is None:
            raise ValueError(
                "No dielectric constant provided, either as a function argument or in "
                "defect_entry.calculation_metadata."
            )

        efnv_correction_output = get_kumagai_correction(
            defect_entry=self,
            dielectric=dielectric,
            defect_region_radius=defect_region_radius,
            excluded_indices=excluded_indices,
            defect_outcar=defect_outcar,
            bulk_outcar=bulk_outcar,
            point_charges=point_charges,
            plot=plot,
            filename=filename,
            style_file=style_file,
            **kwargs,
        )
        correction = efnv_correction_output if not plot and filename is None else efnv_correction_output[0]
        self.corrections.update({"kumagai_charge_correction": correction.correction_energy})
        self._check_if_multiple_finite_size_corrections()
        self.corrections_metadata.update({"kumagai_charge_correction": correction.metadata.copy()})

        # check accuracy of correction; error estimated from the (multiplicity-weighted) standard error of
        # the mean, taken over the _inequivalent_ sampled sites (as equivalent sites are not independent):
        correction_error = get_efnv_alignment_error(
            correction.metadata["pydefect_ExtendedFnvCorrection"]
        ) * abs(self.charge_state)
        if correction.metadata.get("point_charge_only") and self.charge_state:
            correction_error = np.nan  # no site potentials, so no potential alignment (error estimate)
        self.corrections_metadata.update({"kumagai_charge_correction_error": correction_error})
        return self._check_correction_error_and_return_output(
            efnv_correction_output,
            correction_error,
            return_correction_error,
            type="eFNV",
            error_tolerance=error_tolerance,
        )

    def _load_and_parse_eigenvalue_data(
        self,
        defect_vr: PathLike | Vasprun | None = None,
        defect_procar: PathLike | Procar | None = None,
        bulk_vr: PathLike | Vasprun | None = None,
        bulk_procar: PathLike | Procar | None = None,
        force_reparse: bool = False,
        clear_attributes: bool = True,
    ):
        """
        Load and parse the eigenvalue data for the defect entry, if not already
        present in the ``calculation_metadata``.

        Note that this function sets the ``eigenvalues``,
        ``projected_eigenvalues`` and ``projected_magnetization`` attributes
        to ``None`` to reduce memory demand (as these properties are not
        required in later stages of ``doped`` analysis workflows), if
        ``clear_attributes`` is ``True`` (default).

        Args:
            defect_vr (PathLike, |Vasprun|):
                Either a path to the ``VASP`` ``vasprun.xml(.gz)`` output file
                or a ``pymatgen`` |Vasprun| object, for the defect supercell
                calculation. If ``None`` (default), tries to load from a
                ``vasprun.xml(.gz)`` file at
                ``self.calculation_metadata["defect_path"]``.
            defect_procar (PathLike, |Procar|):
                Not required if projected eigenvalue data available from
                ``defect_vr`` (i.e. ``vasprun.xml(.gz)`` file from
                ``LORBIT > 10`` calculation).
                Either a path to the ``VASP`` ``PROCAR(.gz)`` output file (with
                ``LORBIT > 10`` in the ``INCAR``) or a ``pymatgen`` |Procar|
                object, for the defect supercell calculation. If ``None``
                (default), tries to load from a ``PROCAR(.gz)`` file at
                ``self.calculation_metadata["defect_path"]``.
            bulk_vr (PathLike, |Vasprun|):
                Either a path to the ``VASP`` ``vasprun.xml(.gz)`` output file
                or a ``pymatgen`` |Vasprun| object, for the reference bulk
                supercell calculation. If ``None`` (default), tries to load
                from a ``vasprun.xml(.gz)`` file at
                ``self.calculation_metadata["bulk_path"]``.
            bulk_procar (PathLike, |Procar|):
                Not required if projected eigenvalue data available from
                ``bulk_vr`` (i.e. ``vasprun.xml(.gz)`` file from
                ``LORBIT > 10`` calculation).
                Either a path to the ``VASP`` ``PROCAR(.gz)`` output file (with
                ``LORBIT > 10`` in the ``INCAR``) or a ``pymatgen`` |Procar|
                object, for the reference bulk supercell calculation. If
                ``None`` (default), tries to load from a ``PROCAR(.gz)`` file
                at ``self.calculation_metadata["bulk_path"]``.
            force_reparse (bool):
                Whether to force re-parsing of the eigenvalue data, even if
                already present in the ``calculation_metadata``.
            clear_attributes (bool):
                If ``True`` (default), sets the ``eigenvalues``,
                ``projected_eigenvalues`` and ``projected_magnetization``
                attributes to ``None`` to reduce memory demand (as these
                properties are not required in later stages of ``doped``
                analysis workflows).
        """
        if self.calculation_metadata.get("eigenvalue_data") is not None and not force_reparse:
            return

        from doped.utils.eigenvalues import _parse_procar, get_band_edge_info

        parsed_vr_procar_dict = {}
        for vr, procar, label in [(bulk_vr, bulk_procar, "bulk"), (defect_vr, defect_procar, "defect")]:
            path = self.calculation_metadata.get(f"{label}_path")
            if vr is not None and not isinstance(vr, Vasprun):  # just try loading from vasprun first
                with contextlib.suppress(Exception):
                    vr = get_vasprun(vr, parse_projected_eigen=True)  # noqa: PLW2901

            if vr is None or (isinstance(vr, Vasprun) and vr.projected_eigenvalues is None):
                (  # try load from path:
                    vr_path,
                    multiple,
                ) = _get_output_files_and_check_if_multiple("vasprun.xml", path)
                if multiple:
                    _multiple_files_warning(
                        "vasprun.xml",
                        path,
                        vr_path,
                        dir_type=label,
                    )
                with contextlib.suppress(Exception):
                    vr = get_vasprun(vr_path, parse_projected_eigen=True)  # noqa: PLW2901

            if not isinstance(vr, Vasprun):
                raise FileNotFoundError(
                    f"No {label} 'vasprun.xml(.gz)' file found (and successfully parsed) in path: "
                    f"{path}. Required for eigenvalue analysis!"
                )

            # try load procar data, to see if projected eigenvalues are available:
            if procar is not None and vr.projected_eigenvalues is None:
                procar = _parse_procar(procar)  # noqa: PLW2901

            if procar is None and path is not None and vr.projected_eigenvalues is None:
                # no procar, try parse from directory:
                try:
                    procar_path, multiple = _get_output_files_and_check_if_multiple("PROCAR", path)
                    if multiple:
                        _multiple_files_warning(
                            "PROCAR",
                            path,
                            procar_path,
                            dir_type=label,
                        )
                    procar = get_procar(procar_path)  # noqa: PLW2901

                except (FileNotFoundError, IsADirectoryError):
                    procar = None  # noqa: PLW2901

            if procar is None and (vr is None or vr.projected_eigenvalues is None):
                raise FileNotFoundError(
                    f"No {label} 'PROCAR' or 'vasprun.xml(.gz)' file found (and successfully parsed) with "
                    f"projected orbitals in path: {path}. Required for eigenvalue analysis!"
                )

            parsed_vr_procar_dict[label] = (vr, procar)

        bulk_vr, bulk_procar = parsed_vr_procar_dict["bulk"]
        defect_vr, defect_procar = parsed_vr_procar_dict["defect"]
        oriented_defect_vr = defect_vr
        if self.calculation_metadata.get("defect_supercell_transformation"):  # re-oriented to the bulk at
            # parsing (same site order), so match (e.g. re-parsed, original-frame) outputs to it, using a
            # shallow copy to not modify the input ``Vasprun`` (with attributes still cleared below):
            oriented_defect_vr = copy.copy(defect_vr)
            oriented_defect_vr.final_structure = self.defect_supercell

        with cache_species(Structure):
            band_orb, vbm_info, cbm_info = get_band_edge_info(
                bulk_vr=bulk_vr,
                defect_vr=oriented_defect_vr,
                bulk_procar=bulk_procar,  # if None, Vasprun.projected_eigenvalues used
                defect_procar=defect_procar,  # if None, Vasprun.projected_eigenvalues used
                defect_supercell_site=self.defect_supercell_site,
            )

        self.calculation_metadata["eigenvalue_data"] = {
            "band_orb": band_orb,
            "vbm_info": vbm_info,
            "cbm_info": cbm_info,
        }
        self.__dict__.pop("is_shallow", None)  # invalidate cached ``is_shallow`` (now (re)computable)

        if clear_attributes:
            # first check if spin degeneracy has been parsed (needs projected magnetization for SOC/NCL
            # calculations), and try parse if not:
            if "spin degeneracy" not in self.degeneracy_factors:
                with contextlib.suppress(Exception):
                    self.degeneracy_factors["spin degeneracy"] = spin_degeneracy_from_vasprun(
                        defect_vr, charge_state=self.charge_state
                    ) / spin_degeneracy_from_vasprun(bulk_vr, charge_state=0)

            # delete projected_eigenvalues attribute from defect_vr if present to expedite garbage
            # collection and thus reduce memory:
            defect_vr.projected_eigenvalues = None  # but keep for bulk_vr as this is likely being reused
            defect_vr.projected_magnetization = None  # but keep for bulk_vr as this is likely being reused
            defect_vr.eigenvalues = None  # but keep for bulk_vr as this is likely being reused

    def get_eigenvalue_analysis(
        self,
        plot: bool = True,
        filename: PathLike | None = None,
        defect_vr: PathLike | Vasprun | None = None,
        defect_procar: PathLike | Procar | None = None,
        bulk_vr: PathLike | Vasprun | None = None,
        bulk_procar: PathLike | Procar | None = None,
        force_reparse: bool = False,
        clear_attributes: bool = True,
        _parameter_order_warn: bool = True,
        **kwargs,
    ) -> "BandEdgeStates | tuple[BandEdgeStates, Figure]":
        r"""
        Returns information about the band edge and in-gap electronic states
        and their orbital character / localisation degree for the defect entry,
        as well as a plot of the single-particle electronic eigenvalues and
        their occupation (if ``plot=True``).

        Can be used to determine if a defect is adopting a perturbed host state
        (PHS / shallow state), see the |Shallow Defects| tips section.

        If eigenvalue data has not already been parsed for |DefectEntry|
        (default in ``doped`` is to parse this data with |DefectsParser|/
        ``DefectParser``, as controlled by the ``parse_projected_eigen`` flag),
        then this function will attempt to load the eigenvalue data from either
        the input |Vasprun|/|Procar| objects or files, or from the
        ``bulk/defect_path``\s in ``defect_entry.calculation_metadata``.
        If so, will initially try to load orbital projections from
        ``vasprun.xml(.gz)`` files (more accurate), or failing that from
        ``PROCAR(.gz)`` files if present.

        This function uses code from ``pydefect``, so please cite the
        ``pydefect`` paper: 10.1103/PhysRevMaterials.5.123803

        Note that this function sets the ``eigenvalues``,
        ``projected_eigenvalues`` and ``projected_magnetization`` attributes
        to ``None`` to reduce memory demand (as these properties are not
        required in later stages of ``doped`` analysis workflows), if
        ``clear_attributes`` is ``True`` (default).

        Args:
            plot (bool):
                Whether to plot the single-particle eigenvalues.
                (Default: True)
            filename (PathLike):
                Filename to save the eigenvalue plot to (if ``plot = True``).
                If ``None`` (default), plots are not saved.
            defect_vr (PathLike, |Vasprun|):
                Not required if eigenvalue data has already been parsed for
                |DefectEntry| (default behaviour when parsing, with data in
                ``defect_entry.calculation_metadata["eigenvalue_data"]``).
                Either a path to the ``VASP`` ``vasprun.xml(.gz)`` output file
                or a ``pymatgen`` |Vasprun| object, for the defect supercell
                calculation. If ``None`` (default), tries to load from a
                ``vasprun.xml(.gz)`` file at
                ``self.calculation_metadata["defect_path"]``.
            defect_procar (PathLike, |Procar|):
                Not required if eigenvalue data has already been parsed for
                |DefectEntry| (default behaviour when parsing, with data in
                ``defect_entry.calculation_metadata["eigenvalue_data"]``),
                and/or if ``defect_vr`` was parsed with
                ``parse_projected_eigen = True``.
            bulk_vr (PathLike, |Vasprun|):
                Not required if eigenvalue data has already been parsed for
                |DefectEntry| (default behaviour when parsing, with data in
                ``defect_entry.calculation_metadata["eigenvalue_data"]``).
                Either a path to the ``VASP`` ``vasprun.xml(.gz)`` output file
                or a ``pymatgen`` |Vasprun| object, for the reference bulk
                supercell calculation. If ``None`` (default), tries to load
                from a ``vasprun.xml(.gz)`` file at
                ``self.calculation_metadata["bulk_path"]``.
            bulk_procar (PathLike, |Procar|):
                Not required if eigenvalue data has already been parsed for
                |DefectEntry| (default behaviour when parsing, with data in
                ``defect_entry.calculation_metadata["eigenvalue_data"]``),
                and/or if ``bulk_vr`` was parsed with
                ``parse_projected_eigen = True``. Either a path to the ``VASP``
                ``PROCAR(.gz)`` output file (with ``LORBIT > 10`` in the
                ``INCAR``) or a ``pymatgen`` |Procar| object, for the reference
                bulk supercell calculation. If ``None`` (default), tries to
                load from a ``PROCAR(.gz)`` file at
                ``self.calculation_metadata["bulk_path"]``. Either a path to
                the ``VASP`` ``PROCAR(.gz)`` output file (with ``LORBIT > 10``
                in the ``INCAR``) or a ``pymatgen`` |Procar| object, for the
                defect supercell calculation. If ``None`` (default), tries to
                load from a ``PROCAR(.gz)`` file at
                ``self.calculation_metadata["defect_path"]``.
            force_reparse (bool):
                Whether to force re-parsing of the eigenvalue data, even if
                already present in the ``calculation_metadata``.
            clear_attributes (bool):
                If ``True`` (default), sets the ``eigenvalues``,
                ``projected_eigenvalues`` and ``projected_magnetization``
                attributes to ``None`` to reduce memory demand (as these
                properties are not required in later stages of ``doped``
                analysis workflows).
            **kwargs:
                Additional kwargs to pass to
                ``doped.utils.eigenvalues.get_eigenvalue_analysis``,
                such as ``style_file``, ``ks_levels``, ``ylims``,
                ``legend_kwargs``, ``similar_orb_criterion``,
                ``similar_energy_criterion``.

        Returns:
            ``pydefect`` ``BandEdgeStates`` object and ``matplotlib``
            ``Figure`` object (if ``plot=True``).
        """
        from doped.utils.eigenvalues import get_eigenvalue_analysis

        self._load_and_parse_eigenvalue_data(
            bulk_vr=bulk_vr,
            bulk_procar=bulk_procar,
            defect_vr=defect_vr,
            defect_procar=defect_procar,
            force_reparse=force_reparse,
            clear_attributes=clear_attributes,
        )

        if self.calculation_metadata.get("eigenvalue_data") is None:
            raise ValueError(
                "No projected eigenvalues/orbitals loaded for DefectEntry. Please parse your defects with "
                "parse_projected_eigen = True (with `DefectsParser`/`DefectParser`) or provide the "
                "necessary VASP output files for the defect and bulk supercells (see docstring)."
            )

        return get_eigenvalue_analysis(self, plot=plot, filename=filename, **kwargs)

    def _get_chempot_term(
        self, chemical_potentials: dict | None = None, missing_elts_warning: bool = True
    ) -> float:
        chempot_dict: dict = chemical_potentials or {}
        element_changes: dict[str, int] = collections.defaultdict(int)
        for elt, change in self.defect.element_changes.items():
            # named isotopes (e.g. D, symbol "H") take their parent element's chempot if not specified:
            use_symbol = elt.name not in chempot_dict and elt.symbol in chempot_dict
            element_changes[elt.symbol if use_symbol else elt.name] += change  # D_H: {"H": 0} w/μ_D = μ_H
        missing_elts = [elt for elt in element_changes if elt not in chempot_dict]
        if missing_elts and missing_elts_warning:
            warnings.warn(
                f"Chemical potentials not present for elements: {missing_elts}. Assuming zero chemical "
                f"potentials for these elements! (Absolute formation energies will likely be very "
                f"inaccurate)"
            )

        return sum(
            chem_pot * -element_changes[el]
            for el, chem_pot in chempot_dict.items()
            if el in element_changes
        )

    def get_ediff(self) -> float:
        """
        Get the energy difference between the defect and bulk supercell
        calculations, including finite-size corrections.

        Refactored from ``pymatgen-analysis-defects`` to be more efficient,
        reducing compute times when looping over formation energy /
        concentration functions.
        """
        if self.bulk_entry is None:
            raise RuntimeError(
                "Attempting to compute the energy difference without a defined bulk entry for the "
                "DefectEntry object!"
            )
        return self.corrected_energy - self.bulk_entry_energy

    @property
    def corrected_energy(self) -> float:
        """
        Get the energy of the defect supercell calculation, with `all`
        corrections (in ``DefectEntry.corrections``) applied.

        Refactored from ``pymatgen-analysis-defects`` to be more efficient,
        reducing compute times when looping over formation energy /
        concentration functions.
        """
        self._check_if_multiple_finite_size_corrections()
        return self.sc_entry_energy + sum(self.corrections.values())

    @property
    def constituent_charge_states(self) -> list[int] | None:
        """
        Estimated charge states of the constituent point defects of a defect
        complex (in the same order as ``DefectEntry.defect.defects``), taken as
        the most probable split of ``DefectEntry.charge_state`` over the
        constituents (see ``doped.generation._get_constituent_charge_states``).
        For point defects, this is just ``[DefectEntry.charge_state]``.

        This split is used as the default (multi-site) model charge
        distribution for finite-size charge corrections of defect complexes
        (including neutral complexes with charged constituents). ``None`` if no
        candidate split of the constituent charge states sums to
        ``DefectEntry.charge_state``. Errors are raised if the constituent
        oxidation states are undetermined (e.g. no oxidation states assigned to
        the bulk structure).
        """
        from doped.generation import _get_constituent_charge_states  # avoid circular import

        if not isinstance(self.defect, DefectComplex):
            return [self.charge_state]
        return _get_constituent_charge_states(self.defect, self.charge_state)

    def _check_if_multiple_finite_size_corrections(self):
        """
        Checks that there is no double counting of finite-size charge
        corrections, in the defect_entry.corrections dict.
        """
        if len(self.corrections) < 2:
            return  # break early for efficiency; if <2 corrections, no chance of double counting
        matching_finite_size_correction_keys = {
            key
            for key in self.corrections
            if any(x in key for x in ["FNV", "freysoldt", "Freysoldt", "Kumagai", "kumagai"])
        }
        if len(matching_finite_size_correction_keys) > 1:
            warnings.warn(
                f"It appears there are multiple finite-size charge corrections in the corrections dict "
                f"attribute for defect {self.name}. These are:"
                f"\n{matching_finite_size_correction_keys}."
                f"\nPlease ensure there is no double counting / duplication of energy corrections!"
            )

    def formation_energy(
        self,
        chempots: dict | None = None,
        limit: str | None = None,
        el_refs: dict | None = None,
        vbm: float | None = None,
        fermi_level: float = 0,
        missing_elts_warning: bool = True,
    ) -> float:
        r"""
        Compute the formation energy for the |DefectEntry| at a given chemical
        potential limit and fermi_level.

        Args:
            chempots (dict):
                Dictionary of chemical potentials to use for calculating the
                defect formation energy. This can have the form of:
                ``{"limits": [{'limit': [chempot_dict]}]}`` (the format
                generated by ``doped``\'s chemical potential parsing functions
                (see tutorials)) and specific limits (chemical potential
                limits) can then be chosen using ``limit``.

                Alternatively this can be a dictionary of chemical potentials
                for a single limit, in the format: ``{element symbol: chemical
                potential}``. If manually specifying chemical potentials this
                way, you can set the ``el_refs`` option with the (QM/DFT)
                reference energies of the elemental phases, in which case it is
                the formal chemical potentials (i.e. relative to the elemental
                references) that should be given here, otherwise the absolute
                (QM/DFT) chemical potentials should be given.

                If ``None`` (default), sets all chemical potentials to zero.
                (Default: None)
            limit (str):
                The chemical potential limit for which to
                calculate the formation energy. Can be either:

                - ``None``, default if ``chempots`` corresponds to a single
                  chemical potential limit -- otherwise will use the first
                  chemical potential limit in the ``chempots`` dict.
                - "X-rich"/"X-poor" where X is an element in the system, in
                  which case the most X-rich/poor limit will be used (e.g.
                  "Li-rich").
                - A key in the ``(self.)chempots["limits"]`` dictionary.

                The latter two options can only be used if ``chempots`` is in
                the ``doped`` format (see chemical potentials tutorial).
                (Default: None)
            el_refs (dict):
                Dictionary of elemental reference energies for the chemical
                potentials in the format: ``{element symbol: reference
                energy}`` (to determine the formal chemical potentials, when
                ``chempots`` has been manually specified as ``{element symbol:
                chemical potential}``). Unnecessary if ``chempots`` is
                provided/present in format generated by ``doped`` (see
                tutorials). (Default: None)
            vbm (float):
                VBM eigenvalue to use as Fermi level reference point for
                calculating formation energy. If ``None`` (default), will use
                ``"vbm"`` from the ``calculation_metadata`` dict attribute if
                present -- which corresponds to the VBM of the `bulk supercell`
                calculation by default, unless ``bulk_band_gap_vr`` is set
                during defect parsing).
            fermi_level (float):
                Value corresponding to the electron chemical potential,
                referenced to the VBM eigenvalue. Default is 0 (i.e. the VBM).
            missing_elts_warning (bool):
                Whether to warn if chemical potentials are missing for any
                elements involved in the defect. Default is ``True``.

        Returns:
            Formation energy value (float)
        """
        if chempots is None:
            _no_chempots_warning("Formation energies (and concentrations)")

        abs_chempots = _get_abs_chempots(chempots, el_refs, limit)
        return self._formation_energy(
            abs_chempots, vbm=vbm, fermi_level=fermi_level, missing_elts_warning=missing_elts_warning
        )

    def _formation_energy(
        self,
        abs_chempots: dict | None,
        vbm: float | None = None,
        fermi_level: float = 0,
        missing_elts_warning: bool = True,
    ) -> float:
        """
        Compute the formation energy from `already-resolved` single-limit
        absolute (QM/DFT) chemical potentials (``{elt: chempot}``), or ``None``
        for no chemical potentials).
        """
        chempot_correction = (
            0
            if abs_chempots is None
            else self._get_chempot_term(abs_chempots, missing_elts_warning=missing_elts_warning)
        )
        formation_energy = self.get_ediff() + chempot_correction

        if vbm is not None:
            formation_energy += self.charge_state * (vbm + fermi_level)
        elif "vbm" in self.calculation_metadata:
            formation_energy += self.charge_state * (self.calculation_metadata["vbm"] + fermi_level)
        elif self.charge_state != 0:  # fine if charge state is zero
            warnings.warn(
                "VBM eigenvalue was not set, and is not present in DefectEntry.calculation_metadata. "
                "Formation energy will be inaccurate!"
            )

        return formation_energy

    def _parse_and_set_symmetries_and_degeneracies(
        self,
        symprec: float | None = None,
        bulk_symprec: float | None = None,
        **kwargs,
    ):
        """
        Check if symmetry and degeneracy info is present in
        ``self.calculation_metadata``, and attempt to (re)-parse if not.

        e.g. if the |DefectEntry| was generated with older versions of
        ``doped``, manually, or with ``pymatgen-analysis-defects`` etc.

        Args:
            symprec (float):
                Symmetry precision to use for determining symmetry operations
                and thus point symmetries with ``spglib``, for the `relaxed`
                defect supercell. Default in ``doped`` is ``0.1`` which matches
                that used by the ``Materials Project`` and is larger than the
                ``pymatgen`` default of ``0.01`` to account for residual
                structural noise in relaxed defect supercells. If set, then
                site symmetries & degeneracies will be re-parsed/computed even
                if already present in the |DefectEntry| object
                ``calculation_metadata``.
                You may want to adjust for your system (e.g. if there are very
                slight octahedral distortions etc.).
                (Default: None)
            bulk_symprec (float):
                Symmetry precision to use for determining symmetry operations
                and thus point symmetries with ``spglib``, for the `unrelaxed`
                (bulk site) point symmetry. Default in ``doped`` is ``0.01``
                which matches the ``pymatgen`` default. You may want to adjust
                for your system (e.g. if there are very slight octahedral
                distortions etc.). If set, then site symmetries & degeneracies
                will be re-parsed/computed even if already present in the
                |DefectEntry| object ``calculation_metadata``.
                (Default: None)
            **kwargs:
                Additional keyword arguments to pass to
                ``get_all_equiv_sites`` /
                ``get_equiv_frac_coords_in_primitive``, such as
                ``dist_tol_factor`` and ``verbose``, and/or |Defect|
                initialization (such as ``oxi_state``, ``multiplicity``,
                ``dist_tol_factor``) in the ``defect_and_info_from_structures``
                function.
        """
        from doped.utils.symmetry import get_orientational_degeneracy, point_symmetry_from_defect_entry

        reparse = symprec is not None or bulk_symprec is not None
        if reparse or "relaxed point symmetry" not in self.calculation_metadata:
            try:
                self.calculation_metadata["relaxed point symmetry"] = point_symmetry_from_defect_entry(
                    self,
                    relaxed=True,
                    verbose=kwargs.get("verbose", False),
                    symprec=symprec,
                )

            except Exception as e:
                warnings.warn(
                    f"Unable to determine relaxed point group symmetry for {self.name}, got error:\n{e!r}"
                )
        if reparse or "bulk site symmetry" not in self.calculation_metadata:
            try:
                self.calculation_metadata["bulk site symmetry"] = point_symmetry_from_defect_entry(
                    self,
                    relaxed=False,
                    symprec=bulk_symprec,
                    **{k: v for k, v in kwargs.items() if k in ["dist_tol_factor", "verbose"]},
                )
            except Exception as e:
                warnings.warn(f"Unable to determine bulk site symmetry for {self.name}, got error:\n{e!r}")

            structure_metadata_kwargs = kwargs
            if bulk_symprec is not None:  # only include if not None
                structure_metadata_kwargs["symprec"] = bulk_symprec
            _update_defect_entry_structure_metadata(
                self,
                overwrite=True,
                **structure_metadata_kwargs,
            )  # re-determines site positions / multiplicities

        if reparse or (
            all(x in self.calculation_metadata for x in ["relaxed point symmetry", "bulk site symmetry"])
            and "orientational degeneracy" not in self.degeneracy_factors
        ):
            try:
                self.degeneracy_factors["orientational degeneracy"] = get_orientational_degeneracy(
                    relaxed_point_group=self.calculation_metadata["relaxed point symmetry"],
                    bulk_site_point_group=self.calculation_metadata["bulk site symmetry"],
                    symprec=symprec or 0.1,
                    bulk_symprec=bulk_symprec or 0.01,
                    **{k: v for k, v in kwargs.items() if k in ["dist_tol_factor", "verbose"]},
                )
            except Exception as e:
                warnings.warn(
                    f"Unable to determine orientational degeneracy for {self.name}, got error:\n{e!r}"
                )

        if "spin degeneracy" not in self.degeneracy_factors:  # if not set, use simple spin degeneracy
            try:
                self.degeneracy_factors["spin degeneracy"] = _simple_spin_degeneracy_from_num_electrons(
                    _num_electrons_from_charge_state(self.defect_supercell, self.charge_state)
                )
            except Exception as e:
                warnings.warn(f"Unable to determine spin degeneracy for {self.name}, got error:\n{e!r}")

        self._warn_about_degeneracy_factors()  # warn if degeneracy factors are not present

    def _warn_about_degeneracy_factors(self):
        """
        Warn about missing spin/orientational degeneracy factors (which affect
        the computed defect concentrations / Fermi level), if relevant for this
        |DefectEntry|.
        """
        if "spin degeneracy" not in self.degeneracy_factors:
            warn_once(  # warn once per defect entry
                f"'spin degeneracy' is not defined in the DefectEntry degeneracy_factors attribute "
                f"for {self.name}. "
                "This factor contributes to the degeneracy term 'g' in the defect concentration equation "
                "(N_X = N*g*exp(-E/kT)) and is automatically computed when parsing with doped "
                "(discussion in 10.1039/D2FD00043A, 10.1039/D3CS00432E, 10.1038/s41578-025-00879-y ...)."
                "This will affect the computed defect concentration / Fermi level!\n"
                "To avoid this, you can (re-)parse your defect(s) with doped, or manually set "
                "'spin degeneracy' in the degeneracy_factors attribute(s) -- usually 2 for odd-electron "
                "defect species and 1 for even-electron).",
            )

        if (
            "orientational degeneracy" not in self.degeneracy_factors
            and self.defect.defect_type != core.DefectType.Interstitial
        ):
            warn_once(  # warn once per defect entry
                f"'orientational degeneracy' is not defined in the DefectEntry degeneracy_factors "
                f"attribute for {self.name}. This factor contributes to the "
                "degeneracy term 'g' in the defect concentration equation (N_X = N*g*exp(-E/kT) -- "
                "discussion in 10.1039/D2FD00043A, 10.1039/D3CS00432E, 10.1038/s41578-025-00879-y ... "
                "-- and is automatically computed when parsing with doped, if possible. This will affect "
                "the computed defect concentrations / Fermi level!\n"
                "To avoid this, you can (re-)parse your defects with doped (if not tried already), or "
                "manually set 'orientational degeneracy' in the degeneracy_factors attribute(s).",
            )

    @staticmethod
    def _dilute_per_site_concentration(
        formation_energy: float | np.ndarray,
        temperature: float,
        degeneracy_factor: float | np.ndarray = 1.0,
    ) -> float | np.ndarray:
        """
        Dilute-limit per-site concentration(s) ``g * exp(-E_f/kT)``, floored at
        a minimum of 1e-150 for numerical stability.

        Operates on scalars or arrays (natively vectorised). The 1e-150 floor
        roughly corresponds to one 1e-100 defects per Earth volume (~10^27
        cm^3; ~10^23 sites per cm^3 ~> 10^50 sites per Earth); setting it to
        1e-50 can cause some oddities with the site competition routine (though
        only affecting low-concentration defects).
        """
        # Note: Could in future operate in logspace (logsumexp), as in py-sc-fermi, but so far unnecessary
        with np.errstate(over="ignore"):
            exp_factor = np.exp(-formation_energy / (_kB * temperature))
            return np.maximum(exp_factor * degeneracy_factor, 1e-150)

    def equilibrium_concentration(
        self,
        temperature: float = 300,
        chempots: dict | None = None,
        limit: str | None = None,
        el_refs: dict | None = None,
        fermi_level: float = 0,
        vbm: float | None = None,
        per_site: bool = False,
        symprec: float | None = None,
        formation_energy: float | None = None,
        site_competition: bool | None = True,
        **kwargs,
    ) -> float:
        r"""
        Compute the `equilibrium` concentration (in cm^-3) for the
        |DefectEntry| at a given chemical potential limit, fermi_level and
        temperature, assuming the dilute limit approximation.

        Note that these are the `equilibrium` defect concentrations!
        ``DefectThermodynamics.get_fermi_level_and_concentrations()`` can
        instead be used to calculate the Fermi level and defect concentrations
        for a material grown/annealed at higher temperatures and then cooled
        (quenched) to room/operating temperature (where defect concentrations
        are assumed to remain fixed) -- this is known as the frozen defect
        approach and is typically the most valid approximation (see its
        docstring for more information, and discussion in 10.1039/D3CS00432E).

        The degeneracy/multiplicity factor "g" is an important parameter in the
        defect concentration equation, affecting the final concentration by up
        to 2 orders of magnitude. This factor is taken from the product of the
        ``defect_entry.defect.multiplicity`` and
        ``defect_entry.degeneracy_factors`` attributes. Discussion in:
        https://doi.org/10.1039/D2FD00043A, https://doi.org/10.1039/D3CS00432E,
        https://doi.org/10.1038/s41578-025-00879-y...

        Note that this function sets lower and upper bounds on the per-site
        defect concentrations of 1e-50 and 1 (the latter only applying when
        ``site_competition = False``).

        Args:
            temperature (float):
                Temperature in Kelvin at which to calculate the equilibrium
                concentration. Default is 300 K.
            chempots (dict):
                Dictionary of chemical potentials to use for calculating the
                defect formation energy (and thus concentration). This can have
                the form of: ``{"limits": [{'limit': [chempot_dict]}]}`` (the
                format generated by ``doped``\'s chemical potential parsing
                functions (see tutorials)) and specific limits (chemical
                potential limits) can then be chosen using ``limit``.

                Alternatively this can be a dictionary of chemical potentials
                for a single limit, in the format: ``{element symbol: chemical
                potential}``. If manually specifying chemical potentials this
                way, you can set the ``el_refs`` option with the DFT reference
                energies of the elemental phases, in which case it is the
                formal chemical potentials (i.e. relative to the elemental
                references) that should be given here, otherwise the absolute
                (DFT) chemical potentials should be given.

                If ``None`` (default), sets all chemical potentials to 0
                (inaccurate formation energies and concentrations!).
            limit (str):
                The chemical potential limit for which to
                calculate the formation energy and thus concentration. Can be:

                - ``None``, default if ``chempots`` corresponds to a single
                  chemical potential limit -- otherwise will use the first
                  chemical potential limit in the ``chempots`` dict.
                - "X-rich"/"X-poor" where X is an element in the system, in
                  which case the most X-rich/poor limit will be used (e.g.
                  "Li-rich").
                - A key in the ``(self.)chempots["limits"]`` dictionary.

                The latter two options can only be used if ``chempots`` is in
                the ``doped`` format (see chemical potentials tutorial).
                (Default: None)
            el_refs (dict):
                Dictionary of elemental reference energies for the chemical
                potentials in the format: ``{element symbol: reference
                energy}`` (to determine the formal chemical potentials, when
                ``chempots`` has been manually specified as ``{element symbol:
                chemical potential}``). Unnecessary if ``chempots`` is
                provided/present in format generated by ``doped`` (see
                tutorials). (Default: None)
            vbm (float):
                VBM eigenvalue to use as Fermi level reference point for
                calculating the formation energy. If ``None`` (default), will
                use ``"vbm"`` from the ``calculation_metadata`` dict attribute
                if present -- which corresponds to the VBM of the
                `bulk supercell` calculation by default, unless
                ``bulk_band_gap_vr`` is set during defect parsing.
            fermi_level (float):
                Value corresponding to the electron chemical potential,
                referenced to the VBM. Default is 0 (i.e. the VBM).
            per_site (bool):
                Whether to return the concentration as fractional concentration
                per site, rather than the default of per cm^3. Multiply by 100
                for concentration in percent. Default is ``False``.
            symprec (float):
                Symmetry tolerance for ``spglib`` to use when determining
                `relaxed` defect point symmetries and thus orientational
                degeneracies. Default in ``doped`` is ``0.1`` which matches
                that used by the ``Materials Project`` and is larger than the
                ``pymatgen`` default of ``0.01`` to account for residual
                structural noise in relaxed defect supercells. If set, then
                site symmetries & degeneracies will be re-parsed/computed even
                if already present in the |DefectEntry| object
                ``calculation_metadata``. You may want to adjust for your
                system (e.g. if there are very slight octahedral distortions
                etc.).
            formation_energy (float):
                Pre-calculated formation energy to use for the defect
                concentration calculation, in order to reduce compute times
                (e.g. when looping over many chemical potential / temperature
                / etc ranges). Only really intended for internal ``doped``
                usage. If ``None`` (default), will calculate the formation
                energy using the input ``chempots``, ``limit``, ``el_refs``,
                ``vbm`` and ``fermi_level`` arguments. (Default: None)
            site_competition (bool):
                If ``True`` (default), uses the updated Fermi-Dirac-like
                formula for defect concentration, which accounts for defect
                site competition at high concentrations (see Kasamatsu et al.
                (10.1016/j.ssi.2010.11.022) appendix for derivation -- updated
                here to additionally account for configurational degeneracies
                ``g`` (see https://doi.org/10.1039/D3CS00432E)), which gives
                the following defect concentration equation:
                ``N_X = N*[g*exp(-E/kT) / (1 + sum(g_i*exp(-E_i/kT)))]``
                (https://doi.org/10.1038/s41578-025-00879-y,
                https://doi.org/10.1021/jacs.5c07104) where ``i`` runs over all
                defects which occupy the same site as the defect of interest.
                Otherwise, uses the standard dilute limit approximation. Note
                that when used with ``DefectEntry.equilibrium_concentration()``
                here, only this defect itself is considered in the sum over
                ``i`` in the denominator (as it has no knowledge of other
                defect concentrations), but if used with
                ``DefectThermodynamics.get_equilibrium_concentrations()`` or
                ``DefectThermodynamics.get_fermi_level_and_concentrations()``
                (recommended) then all defects in the system occupying the same
                lattice site are considered. If set to ``None`` (primarily
                intended for internal usage), the standard dilute limit is used
                without capping the defect concentration at the bulk site
                concentration.
            **kwargs:
                Additional keyword arguments to pass to
                ``_parse_and_set_symmetries_and_degeneracies``, such as
                ``bulk_symprec``, ``dist_tol_factor`` etc.

        Returns:
            float:
                Concentration in cm^-3 (or as fractional per site, if
                ``per_site`` is ``True``).
        """
        self._parse_and_set_symmetries_and_degeneracies(symprec=symprec, **kwargs)

        if formation_energy is None:
            formation_energy = self.formation_energy(  # if chempots is None, this will throw warning
                chempots=chempots, limit=limit, el_refs=el_refs, vbm=vbm, fermi_level=fermi_level
            )

        with np.errstate(over="ignore"):
            degeneracy_factor = (
                float(np.prod(list(self.degeneracy_factors.values()))) if self.degeneracy_factors else 1.0
            )
            per_site_concentration = self._dilute_per_site_concentration(
                formation_energy, temperature, degeneracy_factor
            )
            if site_competition:  # use 1 - 1/(1+x) instead of x/(1+x); equivalent but more stable
                per_site_concentration = 1.0 - 1.0 / (1.0 + per_site_concentration)
            elif site_competition is not None:  # cap max at 100% site concentration (obvs unphysical at
                # this point anyway, this just makes it less so and stabilises some numerics)
                # note that this sets the max at N_sites, rather than N_site * g_config,
                # as this theoretical limit assumes that different configurations of the same site cannot
                # be simultaneously occupied (i.e. gives an entropy boost but not site number boost)
                per_site_concentration = np.minimum(per_site_concentration, 1)

            if per_site:
                return float(per_site_concentration)

            return self.bulk_site_concentration * per_site_concentration

    @property
    def bulk_site_concentration(self):
        """
        Return the site concentration (in cm^-3) of the corresponding atomic
        site of the defect in the pristine bulk material (e.g. if the defect is
        V_O in SrTiO3, returns the site concentration of (symmetry-equivalent)
        oxygen atoms in SrTiO3).
        """
        volume_in_cm3 = self.defect.volume * 1e-24  # convert volume in Å^3 to cm^3
        return self.defect.multiplicity / volume_in_cm3

    def __repr__(self):
        """
        Returns a string representation of the |DefectEntry| object.
        """
        bulk_supercell = _get_bulk_supercell(self)
        try:
            defect_name = self.defect.name
            if bulk_supercell is not None:
                formula = bulk_supercell.composition.get_reduced_formula_and_factor(iupac_ordering=True)[0]
            else:
                formula = self.defect.structure.composition.get_reduced_formula_and_factor(
                    iupac_ordering=True
                )[0]
        except AttributeError:
            defect_name = "unknown"
            formula = "unknown"

        properties, methods = _doped_obj_properties_methods(self)
        return (
            f"doped DefectEntry: {self.name}, with bulk composition: {formula} and defect: {defect_name}. "
            f"Available attributes:\n{properties}\n\nAvailable methods:\n{methods}"
        )

    def __eq__(self, other) -> bool:
        """
        Determine whether two |DefectEntry| objects are equal, by comparing
        ``self.name``, ``self.sc_entry_energy``, ``self.bulk_entry_energy``,
        ``self.corrections`` and ``self.defect`` (i.e. name, energy,
        corrections and defect match, to determine equality).

        Much faster than the raw ``pymatgen-analysis-defects`` data-class
        version, using cheap early breaking and only reaching expensive defect
        (structure) comparison when absolutely necessary.
        """
        if self is other:
            return True
        if not isinstance(other, DefectEntry):
            return NotImplemented
        return (
            self.name == other.name
            and self.sc_entry_energy == other.sc_entry_energy
            and self.bulk_entry_energy == other.bulk_entry_energy
            and self.corrections == other.corrections
            and self.defect == other.defect
        )

    def __hash__(self):
        """
        Hash the |DefectEntry| object by its name, supercell energy, bulk
        energy and corrections.

        All fields hashed here are compared exactly by ``__eq__``, in addition
        to ``self.defect`` (which accounts for symmetry equivalency).
        """
        return hash(
            (  # these fields should not be mutated while the entry is in a ``set``/``dict``
                self.name,
                self.sc_entry_energy,
                self.bulk_entry_energy,
                tuple(sorted(self.corrections.items())),
            )
        )

    @property
    def bulk_entry_energy(self):
        r"""
        Get the raw energy of the bulk supercell calculation (i.e.
        ``bulk_entry.energy``).

        Refactored from ``pymatgen-analysis-defects`` to be more efficient,
        reducing compute times when looping over formation energy /
        concentration functions.
        """
        if self.bulk_entry is None:
            return None

        if getattr(self, "_bulk_entry_ref", None) is self.bulk_entry:  # staleness guarded by object id
            return self._bulk_entry_energy  # ~8x faster then ComputedEntry.energy (due to corrections)

        self._bulk_entry_ref = self.bulk_entry
        self._bulk_entry_energy = self.bulk_entry.energy

        return self._bulk_entry_energy

    @property
    def sc_entry_energy(self):
        r"""
        Get the raw energy of the defect supercell calculation (i.e.
        ``sc_entry.energy``).

        Refactored from ``pymatgen-analysis-defects`` to be more efficient,
        reducing compute times when looping over formation energy /
        concentration functions.
        """
        if self.sc_entry is None:
            return None

        if getattr(self, "_sc_entry_ref", None) is self.sc_entry:  # staleness guarded by object id
            return self._sc_entry_energy  # ~8x faster then ComputedEntry.energy (due to corrections)

        self._sc_entry_ref = self.sc_entry
        self._sc_entry_energy = self.sc_entry.energy

        return self._sc_entry_energy

    @cached_property  # efficiency, particularly w/``prune_to_stable_entries``
    def is_shallow(self) -> bool:
        """
        Whether the |DefectEntry| is determined to be a shallow (perturbed
        host) state, based on ``pydefect`` eigenvalue analysis, or not.
        """
        return is_shallow(self)

    def plot_site_displacements(
        self,
        relative_to_defect: bool = True,
        separated_by_direction: bool = False,
        relaxed_distances: bool = False,
        vector_to_project_on: list | None = None,
        use_plotly: bool = False,
        ax: "mpl.axes.Axes | None" = None,
        fig: "go.Figure | None" = None,
        style_file: PathLike | None = "",
    ):
        """
        Plot the site displacements as a function of distance from the defect
        site.

        Set ``use_plotly = True`` to get an interactive ``plotly`` plot, useful
        for analysis!

        The plot mode depends on the combination of options:

        - ``relative_to_defect=True`` (default): Single-panel signed
          displacement along the defect -> atom direction (negative = towards
          defect).

        - ``relative_to_defect=False``: Single-panel absolute displacement vs.
          distance to defect.

        - ``vector_to_project_on=[x,y,z]``: 2-panel plot showing displacement
          parallel and perpendicular to the given vector.

        - ``separated_by_direction=True``: 3-panel plot showing the ``x``,
          ``y``, ``z`` displacement components separately.

        ``separated_by_direction`` and ``vector_to_project_on`` are mutually
        exclusive, and if either is set then ``relative_to_defect`` is set to
        ``False``.

        Args:
            defect_entry (|DefectEntry|): |DefectEntry| object.
            relative_to_defect (bool):
                Whether to plot the signed displacements along the line from
                the (relaxed) defect site to that atom. Negative values
                indicate the atom moves towards the defect (compressive
                strain), positive values indicate the atom moves away from the
                defect (tensile strain). Default is ``True``.
            separated_by_direction (bool):
                Whether to plot site displacements separated into ``x``, ``y``,
                ``z`` components (3-panel figure). Default is ``False``.
            relaxed_distances (bool):
                Whether to use the atomic positions in the `relaxed` defect
                supercell for ``'Distance to defect'``,
                ``'Vector to site from defect'`` and
                ``'Displacement wrt defect'`` values (``True``), or unrelaxed
                positions (i.e. the bulk structure positions)(``False``).
                Defaults to ``False``.
            vector_to_project_on (list):
                Direction to project the site displacements along
                (e.g. ``[0, 0, 1]``). Produces a 2-panel figure showing
                displacement parallel and perpendicular to the given vector.
                Defaults to ``None`` (i.e. don't project displacements).
            use_plotly (bool):
                Whether to use ``plotly`` for plotting. Default is ``False``
                (i.e. use ``matplotlib`` for plotting). Set to ``True`` to get
                an interactive plot.
            ax (matplotlib.axes.Axes or sequence of matplotlib.axes.Axes):
                Optional ``matplotlib`` ``Axes`` to plot on. If ``None``, a new
                figure and axes are created. For single-panel modes (default),
                provide a single ``Axes``. For multi-panel modes, provide a
                matching sequence of ``Axes``: 2 axes for
                ``vector_to_project_on``, 3 axes for
                ``separated_by_direction``. A ``ValueError`` is raised if the
                wrong number of axes is supplied. Only used with
                ``use_plotly=False``. Default is ``None``.
            fig (plotly.graph_objects.Figure):
                Optional ``plotly`` ``Figure`` to add traces to. If ``None``, a
                new figure is created (including the required subplot layout
                and titles for multi-panel modes). When supplying an existing
                figure for multi-panel modes, it must already have the correct
                number of subplots configured (2 for ``vector_to_project_on``,
                3 for ``separated_by_direction``). Only used with
                ``use_plotly=True``. Default is ``None``.
            style_file (PathLike):
                Path to a ``matplotlib`` style file. If not set, uses the
                ``doped`` default displacement plotting style.
        """
        from doped.utils.displacements import plot_site_displacements

        return plot_site_displacements(
            defect_entry=self,
            relative_to_defect=relative_to_defect,
            separated_by_direction=separated_by_direction,
            relaxed_distances=relaxed_distances,
            vector_to_project_on=vector_to_project_on,
            use_plotly=use_plotly,
            ax=ax,
            fig=fig,
            style_file=style_file,
        )


def template_defect_entry_from_structures(
    defect_supercell: Structure, bulk_supercell: Structure, **kwargs
) -> DefectEntry:
    """
    Helper function to create a template/partial |DefectEntry| from the input
    bulk and defect supercells.

    Uses ``defect_and_info_from_structures`` to extract the defect structural
    information, and creates a corresponding |DefectEntry| object (which has
    no ``bulk_entry`` and a fake zero-energy ``sc_entry``, and so cannot be
    used for energy analyses). Primarily intended for internal usage in
    ``doped`` parsing/analysis functions, but can be useful in other workflows.

    Args:
        defect_supercell (|Structure|):
            The defect supercell structure.
        bulk_supercell (|Structure|):
            The bulk supercell structure.
        **kwargs:
            Keyword arguments to pass to ``defect_and_info_from_structures``,
            such as ``site_tol`` (site-matching tolerance, determining point
            defect vs defect complex parsing), and kwargs for
            ``get_equiv_frac_coords_in_primitive`` (such as ``symprec`` and
            ``dist_tol_factor``) and/or |Defect| initialization (such as
            ``oxi_state``, ``multiplicity``, ``symprec``, ``dist_tol_factor``).

    Returns:
        DefectEntry:
            A partial |DefectEntry| object containing the defect and defect
            site information, but no ``bulk_entry`` and a zero-energy
            ``sc_entry``.
    """
    from doped.analysis import defect_and_info_from_structures

    (
        defect,
        defect_site,
        defect_structure_metadata,
    ) = defect_and_info_from_structures(
        defect_supercell,
        bulk_supercell,
        _parameter_order_warn=False,
        **kwargs,  # pass any additional kwargs (e.g. oxidation state, multiplicity, etc.)
    )

    return DefectEntry(
        # pmg attributes:
        defect=defect,  # this corresponds to _unrelaxed_ defect
        charge_state=0,
        sc_entry=ComputedStructureEntry(
            structure=bulk_supercell,
            energy=0.0,  # needs to be set, so set to 0.0
        ),
        sc_defect_frac_coords=defect_site.frac_coords,  # _relaxed_ site (except for vacancies)
        bulk_entry=None,
        # doped attributes:
        name="Partial Defect Entry",
        defect_supercell_site=defect_site,  # _relaxed_ defect site
        defect_supercell=defect_supercell,
        bulk_supercell=bulk_supercell,
        calculation_metadata=defect_structure_metadata,  # only structural metadata here
    )


def is_shallow(defect_entry: DefectEntry, default: bool = False) -> bool:
    """
    Return whether a |DefectEntry| is determined to be a shallow (perturbed
    host) state, based on ``pydefect`` eigenvalue analysis.

    Args:
        defect_entry (|DefectEntry|):
            ``doped`` |DefectEntry| object.
        default (bool):
            Default value to return if the eigenvalue analysis fails
            (e.g. if eigenvalue data is not present).
            Default is ``False``.
    """
    try:
        analysis = defect_entry.get_eigenvalue_analysis(plot=False, _parameter_order_warn=False)
        return cast("BandEdgeStates", analysis).is_shallow  # plot=False returns only ``BandEdgeStates``
    except Exception:
        return default


def _parse_procar(procar: PathLike | Procar | None = None):
    """
    Parse the input path or ``pymatgen`` |Procar| to a |Procar| object in the
    correct format, for eigenvalue analysis.

    Args:
        procar (PathLike, |Procar|):
            Either a path to the ``VASP`` ``PROCAR``` output file (with
            ``LORBIT > 10`` in the ``INCAR``) or a``pymatgen`` |Procar|.

    Returns:
        Procar: The parsed |Procar| object in ``pymatgen`` format.
    """
    from pymatgen.electronic_structure.core import Spin

    if not hasattr(procar, "data"):  # not a parsed Procar object
        if procar and hasattr(procar, "proj_data") and not isinstance(procar, PathLike | Procar):
            if procar._is_soc:
                procar.data = {Spin.up: procar.proj_data[0]}
            else:
                procar.data = {Spin.up: procar.proj_data[0], Spin.down: procar.proj_data[1]}
            del procar.proj_data

        elif isinstance(procar, PathLike):  # path to PROCAR file
            procar = get_procar(procar)

    return procar


def _no_chempots_warning(property="Formation energies (and concentrations)"):
    warnings.warn(
        f"No chemical potentials supplied, so using 0 for all chemical potentials. {property} will likely "
        f"be highly inaccurate!"
    )


def _get_abs_chempots(chempots: dict | None, el_refs: dict | None = None, limit: str | None = None):
    """
    Parse the absolute (e.g. DFT) chempots from the input chempots and limit.
    """
    from doped.thermodynamics import _parse_chempots, _parse_limit

    chempots, _el_refs = _parse_chempots(chempots, el_refs, update_el_refs=True)
    if chempots is not None:
        limit = _parse_limit(chempots, limit)
        if limit is None:
            limit = next(iter(chempots["limits"].keys()))
            if len(chempots["limits"]) > 1:  # more than 1 limit, so warn
                warnings.warn(
                    f"No chemical potential limit specified! Using {limit} for computing the "
                    f"formation energy"
                )

    elif limit is not None:
        warnings.warn(
            "You have specified a chemical potential limit but no chemical potentials "
            "(`chempots`) were supplied, so `limit` will be ignored."
        )

    if limit is not None and chempots is not None:
        return chempots["limits"][limit]

    return chempots


def _guess_and_set_struct_oxi_states(structure: Structure) -> Structure | bool:
    """
    Tries to guess (and set) the oxidation states of the input structure, using
    the ``pymatgen`` ``BVAnalyzer`` class.

    If a single-element structure is passed, the oxidation state is assumed to
    be zero (no mixed-valence single-element systems that I know of, would be
    pretty wild).

    Args:
        structure (|Structure|):
            The structure for which to guess the oxidation states.

    Returns:
        Structure:
            The structure with oxidation states guessed and set, or ``False``
            if oxidation states could not be guessed.
    """
    if len(structure.composition.elements) == 1:
        oxi_dec_structure = structure.copy()  # don't modify original structure
        oxi_dec_structure.add_oxidation_state_by_element(
            {next(iter(structure.composition.elements)).symbol: 0}
        )
        return oxi_dec_structure

    for symm_tol in [0.1, 0]:  # default, then with no symmetry
        with contextlib.suppress(ValueError):
            bv_analyzer = BVAnalyzer(symm_tol=symm_tol)
            # ValueError raised if oxi states can't be assigned
            oxi_dec_structure = bv_analyzer.get_oxi_state_decorated_structure(structure)
            if all(
                np.isclose(int(specie.oxi_state), specie.oxi_state) for specie in oxi_dec_structure.species
            ):
                return oxi_dec_structure

    return False  # if oxi states could not be guessed


def guess_and_set_struct_oxi_states(structure: Structure, try_without_max_sites: bool = False):
    """
    Tries to guess (and set) the oxidation states of the input structure, first
    using the ``pymatgen`` ``BVAnalyzer`` class, and if that fails, using the
    ICSD oxidation state probabilities to guess.

    Args:
        structure (|Structure|):
            The structure for which to guess the oxidation states.
        try_without_max_sites (bool):
            Whether to try to guess the oxidation states
            without using the ``max_sites=-1`` argument (``True``)(which
            attempts to use the reduced composition for guessing oxi states) or
            not (``False``; default), when using the ICSD oxidation state
            probability guessing.

    Returns:
        Structure: The structure with oxidation states guessed and set, or
        ``False`` if oxidation states could not be guessed.
    """
    if structure_with_oxi := _guess_and_set_struct_oxi_states(structure):
        return structure_with_oxi

    return _guess_and_set_struct_oxi_states_icsd_prob(structure, try_without_max_sites)


def guess_and_set_oxi_states_with_timeout(
    structure: Structure,
    timeout_1: float = 10,
    timeout_2: float = 15,
    break_early_if_expensive: bool = False,
    common_oxi_states: bool = True,
) -> Structure | bool:
    """
    Tries to guess (and set) the oxidation states of the input structure, with
    a timeout catch for cases where the structure is complex and oxi state
    guessing will take a very very long time.

    Tries first without using the ``pymatgen`` ``BVAnalyzer`` class, and if
    this fails, tries using the ICSD oxidation state probabilities (with
    timeouts) to guess.

    Args:
        structure (|Structure|):
            The structure for which to guess the oxidation states.
        timeout_1 (float):
            Timeout in seconds for the second attempt to guess the oxidation
            states, using ICSD oxidation state probabilities (with
            ``max_sites=-1``). Default is 10 seconds.
        timeout_2 (float):
            Timeout in seconds for the third attempt to guess the oxidation
            states, using ICSD oxidation state probabilities (without
            ``max_sites=-1``). Default is 15 seconds.
        break_early_if_expensive (bool):
            Whether to stop the function if the first oxi state guessing
            attempt (with ``BVAnalyzer``) fails and the cost estimate for the
            ICSD probability guessing is high (expected to take a long time;
            > 10 seconds). Default is ``False``.
        common_oxi_states (bool):
            Whether to allow falling back to just using the most common
            oxidation states for the elements present (with a warning), if
            other oxidation state guessing routines fail.
            Default is ``True``.

    Returns:
        Structure:
            The structure with oxidation states guessed and set, or ``False``
            if oxidation states could not be guessed.
    """
    if structure_with_oxi := _guess_and_set_struct_oxi_states(structure):
        return structure_with_oxi  # BVAnalyzer succeeded

    if (  # if BVAnalyzer failed and cost estimate is high, break early:
        (
            break_early_if_expensive or _mp.current_process().daemon
        )  # if in a daemon process, can't spawn new `Process`s
        and _rough_oxi_state_cost_icsd_prob_from_comp(structure.composition) > 1.4e8  # ~10 s
    ):
        structure_with_oxi = False

    elif _mp.current_process().daemon:  # if in a daemon process, can't spawn new `Process`s
        structure_with_oxi = _guess_and_set_struct_oxi_states_icsd_prob(structure)

    else:
        structure_with_oxi = _guess_and_set_oxi_states_with_timeout_icsd_prob(
            structure, timeout_1, timeout_2
        )

    if not structure_with_oxi and common_oxi_states:
        warnings.warn(_falling_back_to_common_oxi_states_warning)
        oxi_dec_structure = structure.copy()  # don't modify original structure
        oxi_dec_structure.add_oxidation_state_by_element(
            {elt.symbol: most_common_oxi(elt.symbol) for elt in structure.elements}
        )
        return oxi_dec_structure

    return structure_with_oxi


def get_oxi_probabilities(element_symbol: str, include_zero: bool = False) -> dict:
    """
    Get a dictionary of oxidation states and their probabilities for an
    element.

    Tries to get the probabilities from the ``pymatgen`` tabulated ICSD
    oxidation state probabilities, and if not available, uses the common
    oxidation states of the element.

    Args:
        element_symbol (str): Element symbol.
        include_zero (bool):
            Whether to include the zero oxidation state (as tabulated for
            e.g. elemental and intermetallic phases in the ICSD) in the
            (normalised) probabilities. Default is ``False``.

    Returns:
        dict:
            Dictionary of oxidation states (ints) and their probabilities
            (floats).
    """
    comp_obj = Composition(element_symbol)
    comp_obj.add_charges_from_oxi_state_guesses()  # add oxidation states to Composition object
    if oxi_probabilities := {
        k.oxi_state: v
        for k, v in comp_obj.oxi_prob.items()
        if k.element.symbol == element_symbol and (include_zero or k.oxi_state != 0)
    }:  # not empty
        normalised_oxi_probabilities = {
            int(k): round(v / sum(oxi_probabilities.values()), 3) for k, v in oxi_probabilities.items()
        }
        return dict(  # sorted by value, descending (max probability first)
            sorted(normalised_oxi_probabilities.items(), key=lambda item: item[1], reverse=True)
        )
    # Note that most_common_oxi() relies on the ordering of the oxi probability dicts here!

    element_obj = Element(element_symbol)
    if element_obj.common_oxidation_states:
        return {
            int(k): 1 / len(element_obj.common_oxidation_states)
            for k in element_obj.common_oxidation_states
        }  # known common oxidation states

    # no known _common_ oxidation state, make guess and warn user
    if element_obj.oxidation_states:
        oxi_states = {
            int(k): 1 / len(element_obj.oxidation_states) for k in element_obj.oxidation_states
        }  # known oxidation states
    else:
        oxi_states = {0: 1}  # no known oxidation states, return 0 with 100% probability

    warnings.warn(
        f"No known common oxidation states in pymatgen/ICSD dataset for element "
        f"{element_obj.name}. If this results in unreasonable charge states, you "
        f"should manually edit the defect charge states."
    )

    return oxi_states


def most_common_oxi(element_symbol: str) -> int:
    """
    Convenience function to get the most common oxidation state of an element,
    using elemental data from ``pymatgen``.

    Args:
        element_symbol (str): Element symbol.

    Returns:
        Most common oxidation state of the element.
    """
    # Note this relies on ordering conventions in ``get_oxi_probabilities``!
    return next(iter(get_oxi_probabilities(element_symbol).keys()))


def _guess_and_set_oxi_states_with_timeout_icsd_prob(
    structure,
    timeout_1: float = 10,
    timeout_2: float = 15,
) -> Structure | bool:
    """
    Tries to guess (and set) the oxidation states of the input structure using
    the ICSD oxidation state probabilities approach, with a timeout catch for
    cases where the structure is complex and oxi state guessing will take a
    very very long time.

    Tries first without using the ``max_sites=-1`` argument with ``pymatgen``'s
    oxidation state guessing functions (which attempts to use the reduced
    composition for guessing oxi states, but can be a little less reliable for
    tricky cases), and if that times out, tries without ``max_sites=-1``.

    Args:
        structure (|Structure|):
            The structure for which to guess the oxidation states.
        timeout_1 (float):
            Timeout in seconds for the first attempt to guess the oxidation
            states (with ``max_sites=-1``). Default is 10 seconds.
        timeout_2 (float):
            Timeout in seconds for the second attempt to guess the oxidation
            states (without ``max_sites=-1``). Default is 15 seconds.

    Returns:
        Structure:
            The structure with oxidation states guessed and set, or ``False``
            if oxidation states could not be guessed.
    """
    queue = _mp.SimpleQueue()

    # try without max sites first, if that times out, try with max sites:
    for try_without_max_sites, timeout in ((True, timeout_1), (False, timeout_2)):
        started = _mp.Event()
        guess_oxi_process = _mp.Process(
            target=_guess_and_set_struct_oxi_states_icsd_prob_process,
            args=(structure, queue, try_without_max_sites, started),
        )
        guess_oxi_process.start()
        # the timeouts are for the oxi state guessing itself, so first wait (up to 60 s) for the process to
        # start up, which can be slow if run from a script importing ``doped`` (as it is then re-imported):
        started.wait(60)
        guess_oxi_process.join(timeout=timeout)  # wait for pymatgen to guess oxi states
        if not guess_oxi_process.is_alive():
            return queue.get()  # apply oxi states to structure

        guess_oxi_process.terminate()  # still running
        guess_oxi_process.join()

    return False  # otherwise revert to all Defect oxi states being set to 0


def _rough_oxi_state_cost_icsd_prob_from_comp(comp: str | Composition, max_sites=True) -> float:
    """
    A cost function which roughly estimates the computational cost of guessing
    the oxidation states of a given composition, using the ICSD oxidation state
    probabilities approach.

    Follows ``pymatgen``'s ``Composition.oxi_state_guesses()`` algorithm, which
    enumerates the oxidation state combinations of each element, then all
    combinations of their distinct oxidation state sums. The returned cost is
    roughly the number of sum combinations, at ~1.4e7 per second on a modern
    CPU, with the (vectorised, ~20x cheaper per operation) enumeration of
    per-element combinations scaled to match.
    """
    if isinstance(comp, str):
        comp = Composition(comp)

    if max_sites:
        comp, _factor = comp.get_reduced_composition_and_factor()

    combos_cost, num_sum_combos = 0, 1
    for el, amt in comp.get_el_amt_dict().items():
        oxi_states = Element(el).icsd_oxidation_states or Element(el).common_oxidation_states or (0,)
        num_atoms = int(amt)
        num_combos = comb(len(oxi_states) + num_atoms - 1, num_atoms)
        num_sums = min(num_combos, num_atoms * (max(oxi_states) - min(oxi_states)) + 1)  # distinct sums
        combos_cost += num_combos * (num_atoms + num_sums)
        num_sum_combos *= num_sums

    return combos_cost / 20 + num_sum_combos


class Defect(core.Defect):
    """
    ``doped`` |Defect| object, defining a defect by its (unrelaxed) bulk
    site(s) in a given host structure (typically the primitive cell of the host
    crystal).

    This defines the defect type (i.e. what the defect is and where it sits in
    the ideal bulk crystal), independent of charge state, supercell or any
    calculation results -- a single ``Defect`` is shared by all charge states
    of that defect, and can be shared by multiple |DefectEntry| objects from
    different supercells, calculation settings, spin states, relaxed geometries
    etc.

    Note that for interstitials parsed/generated from `relaxed` calculations,
    the defect ``site`` is the `relaxed` interstitial site, placed in the
    (unrelaxed) host structure. ``Defect.site`` is used for site multiplicity
    and bulk site point symmetry analyses.

    The ``defect_structure`` attribute included with ``Defect`` objects from
    ``pymatgen-analysis-defects`` (which places the 'defect' in a primitive
    cell) is not used nor (directly) supported with ``doped``.
    """

    def __init__(
        self,
        structure: Structure,
        site: PeriodicSite,
        multiplicity: int | None = None,
        oxi_state: float | str | None = None,
        equivalent_sites: list[PeriodicSite] | None = None,
        symprec: float = 0.01,
        angle_tolerance: float = 5,
        user_charges: list[int] | None = None,
        map_to_unit_cell: bool = True,
        **doped_kwargs,
    ):
        """
        Subclass of the ``pymatgen-analysis-defects``
        :class:`~pymatgen.analysis.defects.core.Defect` class, with additional
        attributes and methods used by ``doped``.

        Args:
            structure (|Structure|):
                The structure in which to create the defect. Typically
                the primitive structure of the host crystal for defect
                generation, and/or the calculation supercell for defect
                parsing.
            site (|PeriodicSite|):
                The defect site in the structure.
            multiplicity (int):
                The multiplicity of the defect in the structure.
            oxi_state (float, int or str):
                The oxidation state of the defect. If not specified,
                this will be determined automatically.
            equivalent_sites (list[|PeriodicSite|]):
                A list of equivalent sites for the defect in the structure.
            symprec (float):
                Symmetry tolerance for identifying equivalent sites.
                Default is ``0.01``.
            angle_tolerance (float):
                Angle tolerance for identifying equivalent sites.
                Default is ``5``.
            user_charges (list[int]):
                User specified charge states. If specified,
                ``get_charge_states`` will return this list. If ``None`` or
                an empty list, the charge states will be determined
                automatically.
            map_to_unit_cell (bool):
                Whether to map ``site`` to the unit cell upon initialisation.
                Default is ``True``, but should be set to ``False`` for
                constituent point defects of a complex defect, such that their
                relative geometry is not lost.
            **doped_kwargs:
                Additional keyword arguments to define doped-specific
                attributes (listed below), in the form
                ``doped_attribute_name=value``; (e.g. ``wyckoff = "4a"``).
        """
        super().__init__(
            structure=structure,
            site=site.to_unit_cell() if map_to_unit_cell else site,  # mapped to unit cell unless disabled
            # eg for constituent point defects of a complex to preserve relative geometry
            multiplicity=multiplicity,
            oxi_state=0,  # set oxi_state in more efficient and robust way below (crashes for large
            # input structures)
            equivalent_sites=(
                [site.to_unit_cell() for site in equivalent_sites]
                if equivalent_sites is not None
                else None
            ),
            symprec=symprec,
            angle_tolerance=angle_tolerance,
            user_charges=user_charges,
        )  # core attributes

        if oxi_state is None:
            self._set_oxi_state()
        else:
            self.oxi_state = oxi_state

        self.map_to_unit_cell = map_to_unit_cell  # store to keep relative sites for serialisation
        self.conventional_structure: Structure | None = doped_kwargs.get("conventional_structure")
        self.conv_cell_frac_coords: np.ndarray | None = doped_kwargs.get("conv_cell_frac_coords")
        self.equiv_conv_cell_frac_coords: list[np.ndarray] = doped_kwargs.get(
            "equiv_conv_cell_frac_coords", []
        )
        self._BilbaoCS_conv_cell_vector_mapping: list[int] = doped_kwargs.get(
            "_BilbaoCS_conv_cell_vector_mapping", [0, 1, 2]
        )
        self.wyckoff: str | None = doped_kwargs.get("wyckoff")

    def _set_oxi_state(self):
        # only try guessing bulk oxi states if not already set:
        if not (
            all(hasattr(site.specie, "oxi_state") for site in self.structure.sites)
            and all(isinstance(site.specie.oxi_state, int | float) for site in self.structure.sites)
        ):
            # try guess oxi-states but with timeout:
            if struct_w_oxi := guess_and_set_oxi_states_with_timeout(
                self.structure, timeout_1=5, timeout_2=5, break_early_if_expensive=True
            ):
                self.structure = struct_w_oxi
            else:
                self.oxi_state = "Undetermined"
                return

        self.oxi_state = self._guess_oxi_state()

    @classmethod
    def _from_pmg_defect(
        cls,
        defect: core.Defect,
        bulk_oxi_states: Structure | Composition | dict | bool = False,
        **doped_kwargs,
    ) -> "Defect":
        """
        Create a ``doped`` |Defect| from a ``pymatgen-analysis-defects``
        ``Defect`` object.

        Args:
            defect:
                ``pymatgen-analysis-defects`` ``Defect`` object.
            bulk_oxi_states:
                Controls oxi-state guessing (later used for charge state
                guessing). By default, oxidation states are taken from
                ``doped_kwargs['oxi_state']`` if set, otherwise from
                ``bulk_oxi_states`` which can be either a ``pymatgen``
                |Structure| or |Composition| object, or a dict (of
                ``{element: oxi_state}``), or otherwise guessed using the
                ``doped`` methods.
                If ``bulk_oxi_states`` is ``False``, then just uses the
                already-set |Defect| ``oxi_state`` attribute (default = 0),
                with no more guessing.
                If ``True``, re-guesses the oxidation state of the defect
                (ignoring the ``pymatgen-analysis-defects`` ``Defect``
                ``oxi_state`` attribute).

                If the structure is mixed-valence, then ``bulk_oxi_states``
                should be either a structure input or ``True`` (to re-guess).

                Default behaviour in ``doped`` generation is to provide
                ``bulk_oxi_states`` as an oxi-state decorated |Structure|, to
                make defect setup more robust and efficient (particularly for
                odd input structures, such as defect supercells etc). Oxidation
                states are removed from structures in the ``pymatgen`` defect
                generation functions, so this allows us to re-add them after.
            **doped_kwargs:
                Additional keyword arguments to define doped-specific
                attributes (see class docstring).
        """
        # get doped kwargs from defect attributes, if defined:
        for doped_attr in [
            "conventional_structure",
            "conv_cell_frac_coords",
            "equiv_conv_cell_frac_coords",
            "_BilbaoCS_conv_cell_vector_mapping",
            "wyckoff",
        ]:
            if (
                hasattr(defect, doped_attr)
                and getattr(defect, doped_attr) is not None
                and doped_attr not in doped_kwargs
            ):
                doped_kwargs[doped_attr] = getattr(defect, doped_attr)

        oxi_state = None
        if doped_kwargs.get("oxi_state", False):
            oxi_state = doped_kwargs.pop("oxi_state")

        if oxi_state is None and isinstance(bulk_oxi_states, Structure):
            # if input structure was oxi-state-decorated, use these oxi states for defect generation:
            if not all(
                hasattr(site.specie, "oxi_state") and isinstance(site.specie.oxi_state, int | float)
                for site in bulk_oxi_states.sites
            ):
                warnings.warn(
                    "Input structure for ``bulk_oxi_states`` is not oxi-state decorated. "
                    "Setting ``bulk_oxi_states`` to ``True`` (i.e. re-guess oxi-states)."
                )
                bulk_oxi_states = True

            else:
                single_valence_oxi_states = {
                    el.symbol: el.oxi_state for el in bulk_oxi_states.composition.elements
                }
                if len(single_valence_oxi_states) == len(bulk_oxi_states.composition.elements):
                    bulk_oxi_states = single_valence_oxi_states

                else:  # otherwise it's mixed-valence! need to add oxi-states to structure
                    # first, if structures without oxi-states exactly match, then just use
                    # ``bulk_oxi_states`` structure:
                    defect_struct_wout_oxi = defect.structure.copy()
                    defect_struct_wout_oxi.remove_oxidation_states()
                    input_struct_wout_oxi = bulk_oxi_states.copy()
                    input_struct_wout_oxi.remove_oxidation_states()
                    if defect_struct_wout_oxi == input_struct_wout_oxi:
                        defect.structure = bulk_oxi_states

                    else:
                        mapping_to_defect = StructureMatcher_scan_stol(
                            defect.structure,
                            bulk_oxi_states,
                            func_name="get_mapping",
                            primitive_cell=False,  # required for ``get_mapping``
                        )
                        if mapping_to_defect is None:
                            raise ValueError(
                                "Could not find a match between the defect and bulk oxi-state decorated "
                                "structure (in `bulk_oxi_states`). Please ensure the defect and bulk "
                                "structures are the same, or provide the bulk oxi-state decorated "
                                "structure directly."
                            )

                        site_oxi_states = np.zeros(len(defect.structure.sites))
                        for defect_struct_idx, oxi_dec_site in zip(
                            mapping_to_defect, bulk_oxi_states.sites, strict=False
                        ):
                            site_oxi_states[defect_struct_idx] = oxi_dec_site.specie.oxi_state
                        defect.structure.add_oxidation_state_by_site(site_oxi_states)

        if oxi_state is None and isinstance(bulk_oxi_states, Composition):
            try:
                bulk_oxi_states = {el.symbol: el.oxi_state for el in bulk_oxi_states.elements}
            except Exception as exc:
                warnings.warn(f"Could not extract oxidation states from Composition: {exc!r}")

            if len(bulk_oxi_states) != len(defect.structure.composition.elements):
                warnings.warn(
                    f"A mixed-valence Composition object was supplied for bulk_oxi_states, "
                    f"but only single-valence oxidation states can be extracted (use structure "
                    f"input if mixed-valence is required). Using {bulk_oxi_states}."
                )

        if oxi_state is None and isinstance(bulk_oxi_states, dict):
            req_elt_symbols = [elt.symbol for elt in defect.structure.composition.elements]
            if not all(i in req_elt_symbols for i in bulk_oxi_states):
                raise ValueError(
                    f"Input bulk_oxi_states {bulk_oxi_states} do not match all the elements in the defect "
                    f"structure {req_elt_symbols}."
                )
            defect.structure.add_oxidation_state_by_element(bulk_oxi_states)

        oxi_state = defect.oxi_state if oxi_state is None and not bulk_oxi_states else None

        return cls(
            structure=defect.structure,
            site=defect.site.to_unit_cell(),  # ensure mapped to unit cell
            multiplicity=defect.multiplicity,
            oxi_state=oxi_state,  # if still None, then taken from structure or re-guessed
            equivalent_sites=(
                [site.to_unit_cell() for site in defect.equivalent_sites]
                if defect.equivalent_sites is not None
                else None
            ),
            symprec=defect.symprec,
            angle_tolerance=defect.angle_tolerance,
            user_charges=defect.user_charges,
            **doped_kwargs,
        )

    def get_supercell_structure(
        self,
        sc_mat: np.ndarray | None = None,
        target_frac_coords: np.ndarray | list[float] | None = None,
        return_sites: bool = False,
        min_image_distance: float = 10.0,  # same as current ``pymatgen`` default
        min_atoms: int = 50,  # different to current ``pymatgen`` default (80)
        force_cubic: bool = False,
        force_diagonal: bool = False,  # same as current ``pymatgen`` default
        ideal_threshold: float = 0.1,
        min_length: float | None = None,  # same as current ``pymatgen`` default, kept for compatibility
        dummy_species: str | None = None,
    ) -> Structure:
        """
        Generate the simulation supercell for a defect.

        Redefined from the parent class to allow the use of
        ``target_frac_coords`` to place the defect at the closest equivalent
        site to the target fractional coordinates in the supercell, while
        keeping the supercell fixed (to avoid any issues with defect parsing).
        Also returns information about equivalent defect sites in the
        supercell.

        If ``sc_mat`` is None, then the supercell is generated automatically
        using the ``doped`` algorithm described in the
        ``get_ideal_supercell_matrix`` function docstring in
        ``doped.generation``.

        Args:
            sc_mat (3x3 matrix):
                Transformation matrix of ``self.structure`` to create the
                supercell. If ``None`` (default), then automatically computed
                using ``get_ideal_supercell_matrix`` from ``doped.generation``.
            target_frac_coords (3x1 matrix):
                If set, the defect will be placed at the closest equivalent
                site to these fractional coordinates (using
                ``self.equivalent_sites``).
            return_sites (bool):
                If True, returns a tuple of the defect supercell, defect
                supercell site and list of equivalent supercell sites.
            dummy_species (str):
                Dummy species to highlight the defect position (for visualizing
                vacancies).
            min_image_distance (float):
                Minimum image distance in Å of the generated supercell (i.e.
                minimum distance between periodic images of atoms/sites in the
                lattice), if ``sc_mat`` is None.
                (Default = 10.0)
            min_atoms (int):
                Minimum number of atoms allowed in the generated supercell, if
                ``sc_mat`` is ``None``.
                (Default = 50)
            force_cubic (bool):
                Enforce usage of ``CubicSupercellTransformation`` from
                ``pymatgen`` for supercell generation (if ``sc_mat`` is
                ``None``). (Default = False)
            force_diagonal (bool):
                If True, return a transformation with a diagonal
                transformation matrix (if ``sc_mat`` is None).
                (Default = False)
            ideal_threshold (float):
                Threshold for increasing supercell size (beyond that which
                satisfies ``min_image_distance`` and ``min_atoms``) to achieve
                an ideal supercell matrix (i.e. a diagonal expansion of the
                primitive or conventional cell). Supercells up to
                ``1 + ideal_threshold`` times larger (rounded up) are trialled,
                and will instead be returned if they yield an ideal
                transformation matrix (if ``sc_mat`` is ``None``). (Default =
                0.1; i.e. 10% larger than the minimum size)
            min_length (float):
                Same as ``min_image_distance`` (kept for compatibility).

        Returns:
            The defect supercell structure. If ``return_sites`` is True, also
            returns the defect supercell site and list of equivalent supercell
            sites.
        """
        if sc_mat is None:
            if min_length is not None:
                min_image_distance = min_length

            from doped.generation import get_ideal_supercell_matrix

            sc_mat = get_ideal_supercell_matrix(
                self.structure,
                min_image_distance=min_image_distance,
                min_atoms=min_atoms,
                ideal_threshold=ideal_threshold,
                force_cubic=force_cubic,
                force_diagonal=force_diagonal,
            )

        sites = self.equivalent_sites or [self.site]
        structure_w_all_defect_sites = Structure.from_sites(
            [PeriodicSite("X", site.frac_coords, self.structure.lattice) for site in sites]
        )
        sc_structure_w_all_defect_sites = structure_w_all_defect_sites * sc_mat
        equiv_sites = [
            PeriodicSite(self.site.specie, sc_x_site.frac_coords, sc_x_site.lattice).to_unit_cell()
            for sc_x_site in sc_structure_w_all_defect_sites
        ]

        if target_frac_coords is None:
            sc_structure = self.structure * sc_mat
            sc_mat_inv = np.linalg.inv(sc_mat)
            sc_pos = np.dot(self.site.frac_coords, sc_mat_inv)
            sc_site = PeriodicSite(self.site.specie, sc_pos, sc_structure.lattice).to_unit_cell()

        else:
            # sort by distance from target_frac_coords, then by magnitude of fractional coordinates:
            sc_site = sorted(
                equiv_sites,
                key=lambda site: (
                    round(
                        np.linalg.norm(site.frac_coords - np.array(target_frac_coords)),
                        4,
                    ),
                    round(np.linalg.norm(site.frac_coords), 4),
                    round(np.abs(site.frac_coords[0]), 4),
                    round(np.abs(site.frac_coords[1]), 4),
                    round(np.abs(site.frac_coords[2]), 4),
                ),
            )[0]

        sc_defect_struct = defect_structure_from_sites(
            self.structure * sc_mat,  # ``self.structure`` may be oxi-state-decorated
            vacancy_sites=sc_site if isinstance(self, core.Vacancy) else None,
            interstitial_sites=sc_site if isinstance(self, core.Interstitial) else None,
            substitution_sites=sc_site if isinstance(self, core.Substitution) else None,
        )

        # remove oxidation states from supercell structure and sites:
        sc_defect_struct.remove_oxidation_states()
        for site in [sc_site, *equiv_sites]:
            remove_site_oxi_state(site)

        if dummy_species is not None:
            sc_defect_struct.insert(len(self.structure * sc_mat), dummy_species, sc_site.frac_coords)

        from doped.utils.symmetry import _round_struct_coords

        sorted_sc_defect_struct = sc_defect_struct.get_sorted_structure()  # ensure proper sorting
        sorted_sc_defect_struct = _round_struct_coords(sorted_sc_defect_struct, to_unit_cell=True)

        return (
            (
                sorted_sc_defect_struct,
                sc_site,
                equiv_sites,
            )
            if return_sites
            else sorted_sc_defect_struct
        )

    def as_dict(self):
        """
        JSON-serializable dict representation of |Defect|.

        Needs to be redefined because attributes not explicitly specified in
        subclasses, which is required for monty functions.
        """
        dict_wout_elt_changes = self.__dict__
        dict_wout_elt_changes.pop("_element_changes", None)  # not JSON serializable and unnecessary
        return {"@module": type(self).__module__, "@class": type(self).__name__, **dict_wout_elt_changes}

    def to_json(self, filename: PathLike | None = None):
        """
        Save the |Defect| object to a json file, which can be reloaded with the
        ``Defect.from_json()`` class method.

        Note that file extensions with ".gz" will be automatically compressed
        (recommended to save space)!

        Args:
            filename (PathLike):
                Filename to save json file as. If None, the filename will
                be set as ``{Defect.name}_Defect.json.gz``.
        """
        if filename is None:
            filename = f"{self.name}_Defect.json.gz"

        dumpfn(self, filename)

    @classmethod
    def from_json(cls, filename: str):
        """
        Load a |Defect| object from a json(.gz) file.

        Note that ``.json.gz`` files can be loaded directly.

        Args:
            filename (PathLike):
                Filename of json file to load |Defect| from.

        Returns:
            |Defect| object
        """
        return loadfn(filename)

    def get_charge_states(self, padding: int = 1) -> list[int]:
        """
        Refactored version of ``pymatgen-analysis-defects``'s
        ``get_charge_states`` to not break when ``oxi_state`` is not set.

        Note that this method is only retained for compatibility with the
        ``pymatgen-analysis-defects`` API, and is not used for ``doped`` charge
        state guessing (in |DefectsGenerator|), which instead uses the
        probability-based :func:`~doped.generation.guess_defect_charge_states`.
        """
        if self.user_charges:
            return self.user_charges

        if self.oxi_state is None or not isinstance(self.oxi_state, int | float):
            self._set_oxi_state()  # try guessing

        if self.oxi_state is None or not isinstance(self.oxi_state, int | float):  # still not set
            warnings.warn(
                f"Defect oxidation state not set and couldn't be guessed, returning charge"
                f"state range from -{padding} to +{padding}"
            )
            return [*range(-padding, padding + 1)]

        if isinstance(self.oxi_state, int) or self.oxi_state.is_integer():
            oxi_state = int(self.oxi_state)
        else:
            raise ValueError("Oxidation state must be an integer")

        if oxi_state >= 0:
            charges = [*range(-padding, oxi_state + padding + 1)]
        else:
            charges = [*range(oxi_state - padding, padding + 1)]

        return charges

    def get_multiplicity(
        self,
        symprec: float | None = None,
        dist_tol_factor: float = 1.0,
        primitive_structure: Structure | None = None,
        **kwargs,
    ) -> int:
        """
        Calculate the multiplicity of the defect site (``self.site``) in the
        host structure (``self.structure``).

        This function determines all equivalent sites of ``self.site`` in
        ``self.structure`` using ``get_all_equiv_sites``, which internally
        folds down to the primitive unit cell (if smaller than
        ``self.structure``) to generate the complete site orbit -- avoiding
        issues with periodicity-breaking supercells (where direct supercell
        symmetry analysis undercounts orbits) and boosting efficiency.

        The determined site orbit is also used to populate
        ``self.equivalent_sites``, if not already set.

        Args:
            symprec (float):
                Symmetry precision to use for determining symmetry operations
                and thus equivalent sites with ``spglib``. Default is ``None``,
                which uses ``self.symprec`` (which is ``0.01`` by default,
                matching the ``pymatgen`` default. You may want to adjust
                for your system (e.g. if there are very slight octahedral
                distortions etc.).
            dist_tol_factor (float):
                Distance tolerance for clustering generated sites (to ensure
                they are truly distinct), as a multiplicative factor of
                ``symprec``. Default is 1.0 (i.e. ``dist_tol = symprec``, in
                Å).
            primitive_structure (|Structure| | None):
                (Deprecated, to be removed in v4.1.) Unused; retained for
                backwards compatibility. Primitive cell folding is now handled
                internally in ``get_all_equiv_sites``.
            **kwargs:
                Additional keyword arguments to pass to
                ``get_all_equiv_sites``, such as ``fold_to_primitive``.

        Returns:
            int: The multiplicity of ``self.site`` in ``self.structure``.
        """
        if primitive_structure is not None:
            warnings.warn(  # TODO: Remove ``primitive_structure`` in v4.1
                "The ``primitive_structure`` parameter of ``Defect.get_multiplicity`` is deprecated "
                "and will be removed in v4.1. Primitive cell folding is now handled internally in "
                "``get_all_equiv_sites``.",
                DeprecationWarning,
                stacklevel=2,
            )

        from doped.utils.symmetry import get_all_equiv_sites

        assert isinstance(self.structure, Structure)
        equiv_frac_coords = get_all_equiv_sites(  # folds to the primitive cell by default
            self.site.frac_coords,  # (``fold_to_primitive=True``), giving the complete orbit even in
            self.structure,  # periodicity-breaking cells
            just_frac_coords=True,
            symprec=symprec or self.symprec,
            dist_tol_factor=dist_tol_factor,
            **kwargs,
        )
        # populate ``equivalent_sites`` if not set, for use in e.g. ``get_supercell_structure()``;
        # attribute existence check as the parent ``__init__`` calls this method before setting it:
        if hasattr(self, "equivalent_sites") and not self.equivalent_sites:
            self.equivalent_sites: list[PeriodicSite] = [
                PeriodicSite(self.site.species, frac_coords, self.structure.lattice, to_unit_cell=True)
                for frac_coords in equiv_frac_coords
            ]
        return len(equiv_frac_coords)

    def __setattr__(self, name, value):
        """
        Handle attribute updates.

        Safety function to ensure properties (``defect_site``, ``volume``,
        ``element_changes``) are recomputed whenever any defect attributes are
        changed, to ensure consistency and correct predictions.
        """
        super().__setattr__(name, value)
        if name in ["site", "structure"]:
            # delete internal pre-computed attributes, so they are re-computed when needed:
            self.__dict__.pop("defect_site", None)  # invalidate ``defect_site`` cached_property
            for attr in ["_volume", "_element_changes"]:
                if hasattr(self, attr):
                    delattr(self, attr)

    def __eq__(self, other) -> bool:
        """
        Determine whether two |Defect| objects are equal.

        Redefined from the parent method to be more robust and much more
        efficient; comparing defects based on the (1) defect type, (2) defect
        name, (3) host material (``structure``) and (4) the defect ``site``/s
        (if they are equivalent (to within ``self.symprec`` Å; 0.01 Å by
        default) and correspond to the same element).

        Structures and sites are compared in their canonical primitive cell
        representations, so equivalent defects defined in differently-
        oriented/-defined host cells (e.g. primitive vs supercell definitions,
        or differently oxi-state-decorated hosts) are recognised as equal.

        Uses the stricter (smaller) ``self.symprec`` of the two defects, so
        equality is symmetric.
        """
        if not isinstance(other, type(self) | core.Defect):
            return NotImplemented

        if self is other:
            return True

        if self.name != other.name:
            return False

        symprec = min(self.symprec, getattr(other, "symprec", self.symprec))

        # cheap sufficient (but not necessary) check first: same host and (essentially) same site:
        if self.structure == other.structure and self.site.distance(other.site) < symprec:
            return True

        from doped.utils.symmetry import get_min_dist_between_equiv_sites

        return get_min_dist_between_equiv_sites(self, other, symprec=symprec) < symprec

    @cached_property
    def defect_site(self) -> PeriodicSite:
        """
        The defect site in the structure.

        Re-written from ``pymatgen-analysis-defects`` version to be far more
        efficient, when used in loops (e.g. for calculating defect
        concentrations as functions of chemical potentials, temperature etc.).

        Cached for efficiency; the cache is invalidated (in ``__setattr__``)
        whenever ``structure`` or ``site`` are changed.
        """
        if self.defect_type == core.DefectType.Interstitial:
            return self.site  # same as self.defect_site

        # else defect_site is the closest site in ``structure`` to the provided ``site``:
        return min(
            self.structure.get_sites_in_sphere(
                self.site.coords,
                0.5,
            ),
            key=lambda x: x[1],
        )

    @property
    def volume(self) -> float:
        """
        The volume (in Å³) of the structure in which the defect is created
        (i.e. ``Defect.structure``).

        Ensures volume is only computed once when calculating defect
        concentrations in loops (e.g. for calculating defect concentrations as
        functions of chemical potentials, temperature etc.).
        """
        if not hasattr(self, "_volume"):
            self._volume = self.structure.volume

        return self._volume

    @property
    def element_changes(self) -> dict[Element, int]:
        """
        The stoichiometry changes of the defect, as a dict.

        e.g. {"Mg": -1, "O": +1} for a O-on-Mg antisite in MgO. Redefined from
        the ``pymatgen-analysis-defects`` method to be far more efficient when
        used in loops (e.g. for calculating defect concentrations as functions
        of chemical potentials, temperature etc.).

        Returns:
            dict[Element, int]: The species changes of the defect.
        """
        if not hasattr(self, "_element_changes"):
            self._element_changes = super().element_changes

        return self._element_changes

    @property
    def net_name(self) -> str:
        """
        Name of the point defect type of the defect, used to group defects of
        the same type in thermodynamic analyses (e.g. ``"v_Cd"``, ``"Te_i"``).

        For point defects this is ``Defect.name``, while for defect complexes
        it is the name of the single point defect with the same net composition
        change (e.g. ``"Te_i"`` for a split interstitial ``Te_i-Te_i-v_Te``);
        see ``DefectComplex.net_name``.
        """
        return self.name

    def __hash__(self):
        """
        Hash the |Defect| object, based on the defect name.

        Deliberately coarse: the name is the only attribute shared by *all*
        equal defects (``__eq__`` matches symmetry-equivalent defects across
        host cell settings).
        """
        return hash(self.name)


def remove_site_oxi_state(site: PeriodicSite):
    """
    Remove site oxidation state in-place.

    Same method as ``Structure.remove_oxidation_states()``,
    but applied to an individual site.

    Args:
        site (|PeriodicSite|):
            The site to remove oxidation states from.
    """
    new_sp: dict[Element, float] = collections.defaultdict(float)
    for el, occu in site.species.items():
        sym = el.symbol
        new_sp[Element(sym)] += occu
    site.species = Composition(new_sp)


def _get_oxi_state_modes(bulk_oxi_states: Structure | Composition | dict = False) -> dict:
    """
    Get the mode (most common) oxidation state for each element from the input
    oxidation-state information.

    For mixed-valence inputs (where an element takes multiple oxidation
    states), the most common oxidation state per element -- weighted by the
    composition / site amounts -- is returned.

    Args:
        bulk_oxi_states:
            Either an oxidation-state-decorated ``pymatgen`` |Structure| or
            |Composition| object, or a dict of ``{element: oxi_state}`` (which
            is assumed to already be single-valence and returned unchanged).

    Returns:
        dict:
            ``{element_symbol: oxi_state}`` with a single (mode) oxidation
            state per element.
    """
    if isinstance(bulk_oxi_states, dict):
        return bulk_oxi_states
    if isinstance(bulk_oxi_states, Structure):
        composition = bulk_oxi_states.composition
    elif isinstance(bulk_oxi_states, Composition):
        composition = bulk_oxi_states
    else:
        raise TypeError(
            f"Input bulk_oxi_states must be a pymatgen Structure, Composition or dict, not "
            f"{type(bulk_oxi_states)}."
        )

    # accumulate the total amount for each (element, oxi_state) pair, then take the most common oxidation
    # state (by amount) per element:
    element_oxi_amounts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for species, amount in composition.items():
        element_oxi_amounts[species.symbol][getattr(species, "oxi_state", 0)] += amount

    return {
        element: oxi_amounts.most_common(1)[0][0] for element, oxi_amounts in element_oxi_amounts.items()
    }


def defect_structure_from_sites(
    bulk_supercell: Structure,
    vacancy_sites: Iterable[PeriodicSite] | PeriodicSite | None = None,
    interstitial_sites: Iterable[PeriodicSite] | PeriodicSite | None = None,
    substitution_sites: Iterable[PeriodicSite] | PeriodicSite | None = None,
) -> Structure:
    """
    Generate a defect structure (single defect or defect complex), given the
    bulk supercell and the site(s) of the defect(s) to create.

    The coordinates of the input defect sites should correspond to the input
    ``bulk_supercell``. For vacancies/substitutions, the closest site in the
    bulk supercell to the supplied site(s) will be removed (and replaced with
    the input ``substitution_sites`` for substitutions).

    Args:
        bulk_supercell (Structure):
            The bulk supercell structure in which to generate the defect(s).
        vacancy_sites (Iterable[PeriodicSite] | PeriodicSite | None):
            The site(s) of vacancies to include in the defect structure.
            Default is None.
        interstitial_sites (Iterable[PeriodicSite] | PeriodicSite | None):
            The site(s) of interstitials to include in the defect structure.
            Default is None.
        substitution_sites (Iterable[PeriodicSite] | PeriodicSite | None):
            The site(s) of substitutions to include in the defect structure.
            Default is None.

    Returns:
        Structure: The defect supercell structure.
    """
    from doped.utils.symmetry import get_distance_matrix

    defect_dict = {
        "vacancy_sites": vacancy_sites or [],
        "interstitial_sites": interstitial_sites or [],
        "substitution_sites": substitution_sites or [],
    }
    for key, value in list(defect_dict.items()):
        if isinstance(value, PeriodicSite):
            defect_dict[key] = [value]  # convert to Iterable

        if defect_dict[key] and (
            not isinstance(defect_dict[key], Iterable)
            or not isinstance(next(iter(defect_dict[key])), PeriodicSite)
        ):
            raise TypeError(
                f"Defect sites input arguments must be a list, set, or tuple of defect sites. Got "
                f"{type(defect_dict[key])} for {key}."
            )

    # check no sites are the same:
    frac_coords = [site.frac_coords for sites in defect_dict.values() for site in sites]
    # ``.copy()`` as the cached distance matrix is shared (read-only) and we mutate it (fill diag) below:
    distance_matrix = get_distance_matrix(frac_coords, bulk_supercell.lattice).copy()
    np.fill_diagonal(distance_matrix, np.inf)  # set diagonal to np.inf to ignore self-distances of 0
    if np.min(distance_matrix) < 0.1:
        warnings.warn(
            "Some input defect sites are less than 0.1 Å from each other, indicating they may be the same "
            "site, which will prevent complex defect generation!"
        )

    defect_struct = bulk_supercell.copy()

    # matching ``pymatgen-analysis-defect`` ``get_supercell_structure()`` site placement:
    for site in defect_dict["vacancy_sites"]:
        vac_site = get_matching_site(site, bulk_supercell)
        defect_struct.remove(vac_site)

    for site in defect_dict["interstitial_sites"]:
        defect_struct.insert(
            0,
            species=site.specie,
            coords=site.frac_coords,
        )

    for site in defect_dict["substitution_sites"]:
        bulk_site_idx = defect_struct.index(get_matching_site(site, bulk_supercell, anonymous=True))
        defect_struct.remove_sites([bulk_site_idx])
        defect_struct.insert(bulk_site_idx, species=site.specie, coords=site.frac_coords)

    return defect_struct


# TODO doped DefectComplex from pmg DefectComplex
def doped_defect_from_pmg_defect(
    defect: core.Defect, bulk_oxi_states: Structure | Composition | dict | bool = False, **doped_kwargs
):
    """
    Create the corresponding ``doped`` |Defect| (``Vacancy``, ``Interstitial``,
    ``Substitution``) from an input ``pymatgen-analysis-defects`` ``Defect``
    object.

    Args:
        defect:
            ``pymatgen-analysis-defects`` ``Defect`` object.
        bulk_oxi_states:
            Controls oxi-state guessing (later used for charge state guessing).
            By default, oxidation states are taken from
            ``doped_kwargs['oxi_state']`` if set, otherwise from
            ``bulk_oxi_states`` which can be either a ``pymatgen``
            |Structure| or |Composition| object, or a dict (of
            ``{element: oxi_state}``), or otherwise guessed using the ``doped``
            methods.
            If ``bulk_oxi_states`` is ``False``, then just uses the already-set
            |Defect| ``oxi_state`` attribute (default = 0), with no more
            guessing. If ``True``, re-guesses the oxidation state of the defect
            (ignoring the ``pymatgen-analysis-defects`` ``Defect``
            ``oxi_state`` attribute).

            If the structure is mixed-valence, then ``bulk_oxi_states``
            should be either a structure input or ``True`` (to re-guess).

            Default behaviour in ``doped`` generation is to provide
            ``bulk_oxi_states`` as an oxi-state decorated |Structure|, to
            make defect setup more robust and efficient (particularly for odd
            input structures, such as defect supercells etc.). Oxidation states
            are removed from structures in the ``pymatgen`` defect generation
            functions, so this allows us to re-add them after.
        **doped_kwargs:
            Additional keyword arguments to define doped-specific attributes
            (see class docstring).
    """
    # determine defect type:
    if isinstance(defect, core.Vacancy):
        defect_type = Vacancy
    elif isinstance(defect, core.Substitution):
        defect_type = Substitution
    elif isinstance(defect, core.Interstitial):
        defect_type = Interstitial
    else:
        raise TypeError(
            f"Input defect must be a pymatgen Vacancy, Substitution or Interstitial object, "
            f"not {type(defect)}."
        )

    return defect_type._from_pmg_defect(defect, bulk_oxi_states=bulk_oxi_states, **doped_kwargs)


class Vacancy(Defect, core.Vacancy):
    def __init__(self, *args, **kwargs):
        """
        Subclass of the ``pymatgen-analysis-defects``
        :class:`~pymatgen.analysis.defects.core.Vacancy` class, with additional
        attributes and methods used by ``doped``.
        """
        super().__init__(*args, **kwargs)

    def __repr__(self) -> str:
        """
        String representation of a vacancy defect.
        """
        frac_coords_string = ",".join(f"{x:.3f}" for x in self.site.frac_coords)
        return f"{self.name} vacancy defect at site [{frac_coords_string}] in structure"

    @property
    def name(self) -> str:
        """
        Name of the defect (e.g. ``v_Cd``), with named isotopes labelled as
        such (e.g. ``v_D`` rather than ``v_H`` for deuterium).
        """
        return f"v_{core.get_element(self.defect_site.specie).name}"  # not symbol ("H" for D/T)


class Substitution(Defect, core.Substitution):
    def __init__(self, *args, **kwargs):
        """
        Subclass of the ``pymatgen-analysis-defects``
        :class:`~pymatgen.analysis.defects.core.Substitution` class, with
        additional attributes and methods used by ``doped``.
        """
        super().__init__(*args, **kwargs)

    def __repr__(self) -> str:
        """
        String representation of a substitutional defect.
        """
        frac_coords_string = ",".join(f"{x:.3f}" for x in self.site.frac_coords)
        return f"{self.name} substitution defect at site [{frac_coords_string}] in structure"

    @property
    def name(self) -> str:
        """
        Name of the defect (e.g. ``Te_Cd``), with named isotopes labelled as
        such (e.g. ``D_Si`` rather than ``H_Si`` for deuterium).
        """
        return (
            f"{core.get_element(self.site.specie).name}_{core.get_element(self.defect_site.specie).name}"
        )


class Interstitial(Defect, core.Interstitial):
    def __init__(self, *args, **kwargs):
        """
        Subclass of the ``pymatgen-analysis-defects``
        :class:`~pymatgen.analysis.defects.core.Interstitial` class, with
        additional attributes and methods used by ``doped``.

        If ``multiplicity`` is not set in ``kwargs``, then it will be
        automatically calculated using ``get_multiplicity``. Keyword arguments
        for ``get_multiplicity``, such as ``symprec`` (-> ``self.symprec``),
        ``dist_tol_factor`` can also be passed in ``kwargs``.
        """
        if calc_multiplicity := "multiplicity" not in kwargs and len(args) < 3:  # kwarg or 3rd positional
            kwargs["multiplicity"] = 1  # placeholder; ``pymatgen`` breaks for Interstitials if not set
        multiplicity_kwargs = {
            k: kwargs.pop(k) for k in ["dist_tol_factor"] if k in kwargs
        }  # symprec set as self.symprec and used by default in ``get_multiplicity``
        super().__init__(*args, **kwargs)
        if calc_multiplicity:  # efficient ``doped`` auto multiplicity determination
            self.multiplicity = self.get_multiplicity(**multiplicity_kwargs)

    def __repr__(self) -> str:
        """
        String representation of an interstitial defect.
        """
        frac_coords_string = ",".join(f"{x:.3f}" for x in self.site.frac_coords)
        return f"{self.name} interstitial defect at site [{frac_coords_string}] in structure"

    @property
    def name(self) -> str:
        """
        Name of the defect (e.g. ``Cd_i``), with named isotopes labelled as
        such (e.g. ``D_i`` rather than ``H_i`` for deuterium).
        """
        return f"{core.get_element(self.site.specie).name}_i"


class DefectComplex(core.DefectComplex, Defect):
    """
    ``doped`` ``DefectComplex`` object, defining a complex of point defects
    (e.g. vacancy-substitution pairs) in a given host structure.

    The complex is defined by its constituent point defects (``doped``
    |Defect| objects), whose sites share a common host structure frame and
    are kept `unwrapped` (i.e. not individually mapped back to the unit
    cell), such that the relative geometry of the complex is preserved.
    The complex ``site`` is the (dummy species) centroid of the constituent
    defect sites.
    """

    def __init__(
        self,
        defects: list[Defect],
        oxi_state: float | str | None = None,
        multiplicity: int | None = None,
        equivalent_complexes: list[list[PeriodicSite]] | None = None,
        point_group: str | None = None,
        map_to_unit_cell: bool = True,
        **doped_kwargs,
    ):
        """
        Subclass of :class:`~pymatgen.analysis.defects.core.DefectComplex` with
        additional attributes and methods used by ``doped``.

        Args:
            defects (list[Defect]):
                List of constituent point defect objects (sharing the same host
                ``structure``), with (unwrapped) sites defining the complex
                geometry. Constituents should generally be consistent as
                `standalone` point defect objects, except that ``site`` may lie
                outside the unit cell. Note that direct initialisation of a
                |DefectComplex| will take these |Defect| instances directly,
                instead of copying them.
            oxi_state (float, int or str):
                The oxidation state of the defect complex. If not specified,
                this is set to the sum of the constituent point defect
                oxidation states (or ``"Undetermined"`` if any of these are
                non-numeric).
            multiplicity (int):
                The multiplicity of the defect complex in ``structure``. If
                not specified, this is automatically calculated using
                ``get_multiplicity()``.
            equivalent_complexes (list[list[PeriodicSite]]):
                List of the symmetry-equivalent configurations of the
                complex in the host structure, as lists of constituent sites
                (with constituent ordering matching ``defects``, and each
                configuration rigidly translated such that its centroid lies
                within the unit cell).
            point_group (str):
                The Schoenflies point group symbol of the defect complex (i.e.
                of its stabiliser). Optional; ``None`` if not determined.
            map_to_unit_cell (bool):
                Whether to transform the defect complex site, as well as the
                constituent point defect sites, to the unit cell, by an integer
                lattice vector.
            **doped_kwargs:
                Additional keyword arguments to define doped-specific
                attributes (see |Defect| docstring), applied to the complex
                itself, `not` to the constituent point defects (e.g.
                ``symprec``, ``user_charges``, ``wyckoff`` etc.).
        """
        # derived attributes popped if coming from dict
        for derived_attr in ("structure", "site"):
            doped_kwargs.pop(derived_attr, None)

        if not defects:
            raise ValueError("A `DefectComplex` requires at least one constituent point defect.")
        if any(defect.structure != defects[0].structure for defect in defects[1:]):
            raise ValueError(
                "All constituent point defects of a `DefectComplex` must share the same host structure."
            )

        # TODO: sort on init, so that any DefectComplex has canonical order regardless of how it was
        # constructed (rather than only those from _sorted_defect_complex)?
        # e.g. split sorted_defect_complex into a sorting function to call here, maybe add a
        # DefectComplex._from_sorted method for internal callers we know have already sorted because
        # they need the sort index. we can do a 2D sort here over both orbit elements and constituents,
        # if done as intended they should commute
        # TODO: warning for coincident sites - map_to_unit_cell should be False for your constituents?
        self.defects = defects
        for defect in self.defects:  # constituent sites are kept unwrapped, so ensure that they are not...
            defect.map_to_unit_cell = False  # ...mapped back to unit cell when reloaded (from dict/JSON)
        self.equivalent_complexes = equivalent_complexes
        self.point_group = point_group
        self.structure = defects[0].structure
        centroid_frac_coords = np.mean([defect.site.frac_coords for defect in defects], axis=0)

        # rigid translation of the whole complex back to unit cell
        if map_to_unit_cell:
            centroid_cell = np.floor(centroid_frac_coords)
            if np.any(centroid_cell):
                centroid_frac_coords += -centroid_cell
                for defect in self.defects:
                    translated_site = deepcopy(defect.site)
                    translated_site.frac_coords = defect.site.frac_coords - centroid_cell
                    defect.site = translated_site  # invalidate old site...?

        centroid_site = PeriodicSite(
            species=DummySpecies(), coords=centroid_frac_coords, lattice=self.structure.lattice
        )

        Defect.__init__(
            self,
            structure=self.structure,
            site=centroid_site,
            multiplicity=multiplicity or 1,  # placeholder if not set, computed below (like Interstitial)
            oxi_state=oxi_state,
            map_to_unit_cell=False,  # already mapped if necessary
            **doped_kwargs,
        )
        if multiplicity is None:
            self.multiplicity = self.get_multiplicity()

    def _set_oxi_state(self):
        """
        Set the oxidation state of the defect complex, as the sum of the
        constituent point defect oxidation states (``_guess_oxi_state()``).

        If any oxidation states of the constituent point defects are non-
        numeric, sets the oxidation state as Undetermined.
        """
        # don't send non-numeric oxi states to pymatgen _guess_oxi_state
        undetermined_defects = [
            (defect.name, defect.oxi_state)
            for defect in self.defects
            if not isinstance(defect.oxi_state, int | float)
        ]
        if any(undetermined_defects):
            self.oxi_state = "Undetermined"
            undet_names, undet_oxi = zip(*undetermined_defects, strict=True)
            warnings.warn(
                f"Constituent point defects {', '.join(undet_names)} of {self.name} have "
                f"non-numeric oxidation states ({', '.join(map(str, undet_oxi))}), so the complex "
                f"oxidation state is set to 'Undetermined'."
            )
        else:
            self.oxi_state = self._guess_oxi_state()

    # override pymatgen - AttributeError as DefectComplex name is not Other
    @property
    def defect_type(self) -> core.DefectType:
        """
        The defect type of a complex is defined as ``Other``.
        """
        return core.DefectType.Other

    @cached_property
    def defect_site(self) -> PeriodicSite:
        """
        The defect site of the complex in the structure: the (dummy species)
        centroid of the constituent point defect sites (i.e. ``self.site``).
        """
        return self.site

    @property
    def name(self) -> str:
        """
        Short name of the defect complex: the joined names of the
        constituent point defects, sorted alphabetically, e.g.
        ``"Te_Cd-v_Cd"``.
        """
        return "-".join(sorted(defect.name for defect in self.defects))

    @property
    def net_name(self) -> str:
        """
        Name of the point defect with the same net composition change as the
        defect complex.

        For example ``"Te_i"`` for a split interstitial (``Te_i-Te_i-v_Te``),
        ``"v_Ga"`` for a split vacancy (``Ga_i-v_Ga-v_Ga``) or ``"Te_Cd"`` for
        a displaced antisite (``Te_i-v_Cd``), so that the complex is grouped
        with the corresponding point defect configurations in thermodynamic
        analyses. If the net composition change does not correspond to a
        single point defect (such as ``Al_Zn-v_S``), this is the complex
        ``name``.
        """
        changes = {element.symbol: change for element, change in self.element_changes.items() if change}
        removed, added = ([el for el, change in changes.items() if change == sign] for sign in (-1, 1))
        if len(changes) == 1 and removed:
            return f"v_{removed[0]}"
        if len(changes) == 1 and added:
            return f"{added[0]}_i"
        if len(changes) == 2 and len(removed) == len(added) == 1:
            return f"{added[0]}_{removed[0]}"
        return self.name

    def get_multiplicity(
        self,
        symprec: float | None = None,
        dist_tol_factor: float = 1.0,
        primitive_structure: Structure | None = None,
        **kwargs,
    ) -> int:
        """
        Calculate the multiplicity of the defect complex.

        The multiplicity is the number of symmetry-equivalent configurations of
        the complex in ``self.structure``.

        Uses ``self.equivalent_complexes`` if already set, otherwise computes
        the equivalent complexes with ``get_all_equiv_complexes`` (which folds
        to the primitive cell, generates the orbit, and unfolds it back into
        ``self.structure``), and stores the orbit as
        ``self.equivalent_complexes``.

        Args:
            symprec (float):
                Symmetry precision for determining the host structure
                symmetry operations, and thus equivalent complex
                configurations. Default is ``None``, which uses
                ``self.symprec`` (``0.01`` by default).
            dist_tol_factor (float):
                Distance tolerance for clustering equivalent complex
                configurations, as a multiplicative factor of ``symprec``.
                Default is 1.0.
            primitive_structure (|Structure| | None):
                (Deprecated, to be removed in v4.1.) Unused; retained for
                backwards compatibility. Primitive cell folding is now handled
                internally in ``get_all_equiv_complexes``.
            **kwargs:
                Unused; retained for signature compatibility with
                ``Defect.get_multiplicity``.

        Returns:
            int: The multiplicity of the complex (number of symmetry-equivalent
            configurations in ``self.structure``).
        """
        if primitive_structure is not None:
            warnings.warn(  # TODO: Remove ``primitive_structure`` in v4.1
                "The ``primitive_structure`` parameter of ``DefectComplex.get_multiplicity`` is "
                "deprecated and will be removed in v4.1. Primitive cell folding is now handled "
                "internally in ``get_all_equiv_complexes``.",
                DeprecationWarning,
                stacklevel=2,
            )

        # TODO we actually don't do this for doped Defect
        # remove early return so input symprec is actually used...?
        if self.equivalent_complexes and self.point_group:  # both are set by the orbit analysis below
            return len(self.equivalent_complexes)

        from doped.complexes import get_all_equiv_complexes

        assert isinstance(self.structure, Structure)
        self.equivalent_complexes, self.point_group = cast(
            "tuple[list[list[PeriodicSite]], str]",
            get_all_equiv_complexes(
                [defect.site for defect in self.defects],
                self.structure,
                symprec=symprec or self.symprec,
                dist_tol_factor=dist_tol_factor,
                return_point_group=True,
            ),
        )
        return len(self.equivalent_complexes)

    def _orbit_cart_coords(self) -> list[np.ndarray]:
        """
        The unwrapped Cartesian coordinates of each symmetry-equivalent
        configuration of this complex, in the ``self.structure`` frame.
        """
        if not self.equivalent_complexes:
            with contextlib.suppress(Exception):
                self.get_multiplicity()  # populates the orbit

        return [
            self.structure.lattice.get_cartesian_coords([site.frac_coords for site in config])
            for config in self.equivalent_complexes or [[defect.site for defect in self.defects]]
        ]

    def __eq__(self, other) -> bool:
        """
        Determine whether two ``DefectComplex`` objects are equal.

        Two complexes are equal if they share equivalent structures, and
        are related by a space group operation of their shared structure.

        Uses the stricter (smaller) ``symprec`` of the two complexes, so
        equality is symmetric.
        """
        if not isinstance(other, core.Defect):
            return NotImplemented
        if not isinstance(other, core.DefectComplex):
            return False  # unless we want to check if point defect = complex with one constituent?

        if self is other:
            return True

        if self.name != other.name:
            return False

        symprec = min(self.symprec, getattr(other, "symprec", self.symprec))

        # quick check for exact match - no symmetry other than integer lattice translation
        if self.structure == other.structure and [defect.name for defect in self.defects] == [
            defect.name for defect in other.defects
        ]:
            self_fcs = np.array([defect.site.frac_coords for defect in self.defects])
            other_fcs = np.array([defect.site.frac_coords for defect in other.defects])
            shift = np.round(self_fcs.mean(axis=0) - other_fcs.mean(axis=0))
            disps = (self_fcs - other_fcs - shift) @ self.structure.lattice.matrix
            if np.linalg.norm(disps, axis=-1).max() < symprec:
                return True

        from doped.complexes import _get_min_dist_between_equiv_complexes

        return _get_min_dist_between_equiv_complexes(self, other, symprec=symprec) < symprec

    def __hash__(self):
        """
        Hash the ``DefectComplex`` object, based on the constituent names.

        Equal hashes implies equal complexes, but equal complexes may have
        unequal hashes.
        """
        return hash(self.name)

    def get_supercell_structure(
        self,
        sc_mat: np.ndarray | None = None,
        target_frac_coords: np.ndarray | list[float] | None = None,
        return_sites: bool = False,
        min_image_distance: float | None = None,
        min_atoms: int = 50,
        force_cubic: bool = False,
        force_diagonal: bool = False,
        ideal_threshold: float = 0.1,
        min_length: float | None = None,  # as in Defect for compatibility
        dummy_species: str | None = None,
        min_span_factor: float = 1.5,
    ) -> Structure | tuple[Structure, list[PeriodicSite], list[list[PeriodicSite]]]:
        r"""
        Generate the simulation supercell for the defect complex.

        If ``sc_mat`` is ``None``, the supercell is generated using
        ``get_ideal_complex_supercell_matrix``: an equivalent of the
        ``doped`` algorithm used for point defects, but maximising the
        complex minimum image distance (i.e. the minimum distance between
        any constituent point defect and a constituent point defect of a
        periodic image), which may vary between complexes.

        If ``sc_mat`` is provided, the symmetry-equivalent complex will be
        chosen that maximises the complex minimum image distance.

        Warns if the complex minimum image distance is not appreciably larger
        than the complex span (the largest separation between its
        constituents), as the constituents are then as close (or closer) to
        those of neighbouring complex images as they are to each other, so the
        complex is not well-defined in this supercell.

        Args:
            sc_mat (np.ndarray | None):
                Transformation matrix of ``self.structure`` to create the
                supercell in which to place the complex. If ``None``,
                automatically computed using
                ``get_ideal_complex_supercell_matrix``.
            target_frac_coords (np.ndarray | list[float] | None):
                If set, the complex is translated to place its centroid at the
                closest equivalent position to these fractional coordinates in
                the supercell, while keeping the supercell fixed.
            return_sites (bool):
                If ``True``, returns a tuple of the defect supercell, the
                constituent sites therein (ordered as ``self.defects``), and
                all symmetry-equivalent placements of the complex in the
                supercell (each a list of constituent sites, in the same
                order). (Default: False)
            min_image_distance (float | None):
                Minimum complex minimum image distance (in Å) of the generated
                supercell, if ``sc_mat`` is ``None``. If ``None`` (default),
                ``max(10, 2 * span)`` is used.
            min_atoms (int):
                Minimum number of atoms in the generated supercell, if
                ``sc_mat`` is ``None``. (Default: 50)
            force_cubic (bool):
                Whether to enforce the most cubic supercell of the chosen
                size, if ``sc_mat`` is ``None``. (Default: False)
            force_diagonal (bool):
                If True, return a transformation with a diagonal
                transformation matrix (if ``sc_mat`` is None).
                (Default: False)
            ideal_threshold (float):
                Threshold for increasing supercell size (beyond that which
                satisfies ``min_image_distance`` and ``min_atoms``) to achieve
                an ideal supercell matrix, if ``sc_mat`` is ``None``.
                (Default: 0.1)
            min_length (float | None):
                Alias for ``min_image_distance``, for compatibility.
            dummy_species (str | None):
                Dummy species with which to mark the complex centroid (for
                visualising). If ``None`` (default), no dummy species is added.
            min_span_factor (float):
                Factor of the complex span below which the complex minimum
                image distance triggers a warning. (Default: 1.5)

        Returns:
            |Structure| | tuple[|Structure|, list[|PeriodicSite|], list[list[|PeriodicSite|]]]:
                The defect supercell structure, and if ``return_sites`` is
                ``True``, the constituent sites therein and all equivalent
                placements of the complex in the supercell.
        """
        from pymatgen.util.coord import lattice_points_in_supercell

        from doped.utils.supercells import _get_complex_min_image_distance_from_matrix, _get_complex_span

        # worth trying to get equivalent_complexes as orientation of complex
        # in cell can make significant difference to min image distance
        if not self.equivalent_complexes and sc_mat is not None:
            with contextlib.suppress(Exception):
                self.get_multiplicity()
        orbit = self.equivalent_complexes or [[defect.site for defect in self.defects]]
        all_cart_coords = [
            self.structure.lattice.get_cartesian_coords([site.frac_coords for site in member])
            for member in orbit
        ]

        if sc_mat is None:
            from doped.generation import get_ideal_complex_supercell_matrix

            if min_length is not None:
                min_image_distance = min_length

            # get sc_mat for arbitrary orbit member - all lattice orientations will be tested
            sc_mat = get_ideal_complex_supercell_matrix(
                self.structure,
                all_cart_coords[0],
                min_image_distance=min_image_distance,
                min_atoms=min_atoms,
                force_cubic=force_cubic,
                force_diagonal=force_diagonal,
                ideal_threshold=ideal_threshold,
            )

        sc_mat = np.asarray(sc_mat)
        sc_structure = self.structure * sc_mat  # ``self.structure`` may be oxi-state-decorated

        # we want to choose orbit element which maximises complex min image distance as
        # primary criterion
        min_image_dists = np.array(
            [
                _get_complex_min_image_distance_from_matrix(sc_structure.lattice.matrix, cart_coords)
                for cart_coords in all_cart_coords
            ]
        )
        # transform to supercell frame
        all_frac_coords = [
            np.array([site.frac_coords for site in member]) @ np.linalg.inv(sc_mat) for member in orbit
        ]
        # possible equivalent translations
        cosets = lattice_points_in_supercell(sc_mat) if target_frac_coords is not None else [0]

        # all max complex min image distance complexes at any translation
        equiv_complexes = [
            (int(idx), all_frac_coords[idx] + coset)
            for idx in np.flatnonzero(min_image_dists.round(4) == min_image_dists.max().round(4))
            for coset in cosets
        ]  # (index in orbit, (n,3) frac coords)

        # distances of the complex centroids from target_frac_coords
        centroids = np.array([np.mean(frac_coords, axis=0) for _idx, frac_coords in equiv_complexes])
        target_dists = (
            sc_structure.lattice.get_all_distances(centroids, target_frac_coords).ravel()
            if target_frac_coords is not None
            else np.zeros(len(centroids))
        )

        # sort: distance from target frac coords, then centroid magnitude then coords, then all
        # constituent coords
        best, frac_coords = equiv_complexes[
            min(
                range(len(equiv_complexes)),
                key=lambda i: (
                    round(float(target_dists[i]), 4),  # dist to target frac coords
                    round(float(np.linalg.norm(centroids[i])), 4),  # centroid magnitude, then coords
                    *np.round(np.abs(centroids[i]), 4),
                    *np.round(equiv_complexes[i][1], 4).ravel(),  # all constituent coordinates
                ),
            )
        ]
        sites, min_image_dist, cart_coords = orbit[best], min_image_dists[best], all_cart_coords[best]

        span = _get_complex_span(cart_coords)  # largest separation between constituents
        if min_image_dist < span * min_span_factor:
            warnings.warn(
                f"The complex minimum image distance of {self.name} in this supercell "
                f"({min_image_dist:.2f} Å) is "
                + ("no larger than" if min_image_dist <= span else "not appreciably larger than")
                + f" its span ({span:.2f} Å; the largest separation between its constituent sites), "
                f"so its constituents are as close (or closer) to those of neighbouring complex "
                f"images as they are to each other, and the complex is not well-defined in this "
                f"supercell. A larger and/or complex-optimised supercell is recommended (see "
                f"``find_ideal_complex_supercell``).",
                UserWarning,
                stacklevel=2,
            )

        # build defect supercell structure
        sc_sites = [
            PeriodicSite(site.species, site_frac_coords, sc_structure.lattice)
            for site, site_frac_coords in zip(sites, frac_coords, strict=True)
        ]
        sc_defect_struct = defect_structure_from_sites(
            sc_structure,
            vacancy_sites=[
                site
                for defect, site in zip(self.defects, sc_sites, strict=True)
                if isinstance(defect, core.Vacancy)
            ],
            interstitial_sites=[
                site
                for defect, site in zip(self.defects, sc_sites, strict=True)
                if isinstance(defect, core.Interstitial)
            ],
            substitution_sites=[
                site
                for defect, site in zip(self.defects, sc_sites, strict=True)
                if isinstance(defect, core.Substitution)
            ],
        )
        sc_defect_struct.remove_oxidation_states()
        for site in sc_sites:
            remove_site_oxi_state(site)

        if dummy_species is not None:  # mark the complex centroid
            sc_defect_struct.append(dummy_species, np.mean([s.frac_coords for s in sc_sites], axis=0))

        if not return_sites:
            return sc_defect_struct

        # construct all equivalent supercell frame complexes
        equiv_sc_complexes = [
            [
                PeriodicSite(site.species, site_frac_coords, sc_structure.lattice)
                for site, site_frac_coords in zip(member, member_frac_coords + coset, strict=True)
            ]
            for member, member_frac_coords in zip(orbit, all_frac_coords, strict=True)
            for coset in lattice_points_in_supercell(sc_mat)
        ]
        for equiv_sc_complex in equiv_sc_complexes:
            for site in equiv_sc_complex:
                remove_site_oxi_state(site)

        return sc_defect_struct, sc_sites, equiv_sc_complexes

    def __repr__(self) -> str:
        """
        String representation of the defect complex.
        """
        frac_coords_string = ",".join(f"{x:.3f}" for x in self.site.frac_coords)
        return (
            f"{self.name} defect complex at centroid site [{frac_coords_string}], with constituents "
            f"[{', '.join(defect.name for defect in self.defects)}] in structure"
        )

    def defect_structure(self) -> Structure:
        """
        Generate the defect structure for the defect complex.

        Not yet implemented for ``DefectComplex`` objects. Note - the input
        cell Defect.structure (eg primitive) may be too small for the complex -
        then a supercell will have to be generated? Should we do minimal
        supercell? But risk non-symmomorphic elements appearing in
        defect_structure - probably not an issue?
        """
        raise NotImplementedError("Structure generation for defect complexes is not yet implemented.")
