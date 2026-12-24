"""
Code to generate VASP defect calculation input files.
"""

import contextlib
import copy
import json
import os
import warnings
from collections.abc import Callable
from functools import lru_cache, wraps
from importlib import resources
from math import ceil
from numbers import Real
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from monty.io import zopen
from monty.json import MSONable
from monty.serialization import dumpfn, loadfn
from pymatgen.core import SETTINGS
from pymatgen.core.entries import ComputedEntry
from pymatgen.core.periodic_table import Element
from pymatgen.core.structure import Structure
from pymatgen.io.vasp.inputs import BadIncarWarning, Incar, Kpoints, Poscar, Potcar
from pymatgen.io.vasp.sets import VaspInputSet
from pymatgen.util.typing import PathLike

from doped.core import (
    DefectEntry,
    _get_bulk_supercell,
    _get_defect_supercell,
    _get_defect_supercell_frac_coords,
)
from doped.generation import DefectsGenerator, get_defect_name_from_entry
from doped.io.inputs import (
    DefectsSetBase,
    _get_bulk_folder_name,
    _get_competing_phase_magnetization,
    _get_constrained_total_magnetization,
)
from doped.utils import _doped_obj_properties_methods, _ignore_pmg_warnings, _signed_charge, warn_once

if TYPE_CHECKING:
    from doped.chemical_potentials import CompetingPhases

_ignore_pmg_warnings()


def deep_dict_update(d: dict, u: dict) -> dict:
    """
    Recursively update nested dictionaries without overwriting existing keys.
    """
    for k, v in u.items():
        d[k] = deep_dict_update(d.get(k, {}), v) if isinstance(v, dict) else v
    return d


_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
default_potcar_dict = loadfn(os.path.join(_MODULE_DIR, "VASP_sets/VASP_PotcarSet.yaml"))["POTCAR"]
"""
Default ``POTCAR`` symbol for each element, from |PotcarSet.yaml|.
"""

default_relax_set = loadfn(os.path.join(_MODULE_DIR, "VASP_sets/VASP_RelaxSet.yaml"))
"""
Default ``INCAR`` and ``KPOINTS`` settings for geometry relaxations, from
|RelaxSet.yaml|.
"""

default_HSE_set = loadfn(os.path.join(_MODULE_DIR, "VASP_sets/VASP_HSESet.yaml"))
"""
``INCAR`` settings for hybrid DFT calculations (HSE06 by default), from
|HSESet.yaml|.
"""

default_defect_set = loadfn(os.path.join(_MODULE_DIR, "VASP_sets/VASP_DefectSet.yaml"))
"""
``INCAR`` settings specific to defect supercell calculations, from
|DefectSet.yaml|.
"""

convergence_set = loadfn(os.path.join(_MODULE_DIR, "VASP_sets/VASP_ConvergenceSet.yaml"))
"""
``INCAR`` settings used for the ``k``-point convergence calculations of
competing phases, from |ConvergenceSet.yaml|.
"""

default_defect_relax_set = copy.deepcopy(default_relax_set)
default_defect_relax_set = deep_dict_update(
    default_defect_relax_set, default_defect_set
)  # defect set is just INCAR settings
"""
Default ``INCAR`` and ``KPOINTS`` settings for defect supercell relaxations;
``default_relax_set`` updated with ``default_defect_set``.
"""

_ = default_defect_relax_set["INCAR"].pop("EDIFF_PER_ATOM")  # remove EDIFF_PER_ATOM and use defect EDIFF
singlepoint_incar_settings = loadfn(os.path.join(_MODULE_DIR, "VASP_sets/VASP_SinglePointSet.yaml"))[
    "INCAR"
]
"""
``INCAR`` setting overrides for single-point (static) calculations, applied on
top of the relaxation settings, from |SinglePointSet.yaml| (with ``EDIFF`` only
used if ``EDIFF``/``EDIFF_PER_ATOM`` are not set by the user).
"""

_potcar_setup_warning = (  # appended to with ", so ..." by the callers
    "POTCAR directory not set up with pymatgen (see the doped docs Installation page: "
    "https://doped.readthedocs.io/en/latest/Installation.html for instructions on setting this up). "
    "This is required to generate `POTCAR` files and set the `NELECT` and `NUPDOWN` `INCAR` tags"
)
_PBE_POTCAR_FUNCTIONALS = ("PBE_64", "PBE_54", "PBE_52", "PBE")  # newest first; VASP recommends latest


def _first_available_potcar_functional(symbols: tuple, functionals: list[str]) -> str | None:
    r"""
    Return the first functional in ``functionals`` for which ``POTCAR``\s can
    be generated for ``symbols``, or ``None`` if none of them work.
    """
    for functional in functionals:
        with contextlib.suppress(OSError):  # ``FileNotFoundError`` if library/symbol unavailable
            _get_potcar(symbols, potcar_functional=functional)
            return functional

    return None


def _test_potcar_functional_choice(potcar_functional: str = "PBE", symbols: list | None = None):
    """
    Check if the ``POTCAR`` functional choice needs to be changed to match
    those available.

    ``"PBE"`` (the ``doped`` default) chooses whichever ``PBE`` ``POTCAR``
    library is installed, and is resolved newest-first (``PBE_64`` ->
    ``PBE_54`` -> ``PBE_52`` -> ``PBE``).
    """
    symbol_tuple = tuple(symbols or ["Mg"])  # hashable, for ``_get_potcar`` caching
    if potcar_functional == "PBE":  # the default; resolve newest-first rather than taking it literally
        candidates = list(_PBE_POTCAR_FUNCTIONALS)
    elif potcar_functional.startswith("PBE"):  # requested choice first, then the other PBE libraries
        candidates = list(dict.fromkeys([potcar_functional, *_PBE_POTCAR_FUNCTIONALS]))
    else:  # no PBE fallbacks for non-PBE choices (e.g. ``LDA``), to avoid silently switching functional
        candidates = [potcar_functional]

    if (functional := _first_available_potcar_functional(symbol_tuple, candidates)) is not None:
        if functional != potcar_functional != "PBE":
            warn_once(
                f"The requested ``POTCAR`` functional ({potcar_functional}) was not found in your VASP "
                f"pseudopotential directory, so {functional} is being used instead. Note that ``POTCAR`` "
                f"choices should be consistent between all calculations being compared.",
                key=(potcar_functional, functional),
            )
        return functional

    # none worked; the issue may be with just one symbol, so re-test individually and raise for the failure
    for symbol in symbol_tuple:
        if _first_available_potcar_functional((symbol,), candidates) is None:
            return _get_potcar((symbol,), potcar_functional=potcar_functional)  # raises

    return _get_potcar(symbol_tuple, potcar_functional=potcar_functional)  # raises


@lru_cache(maxsize=1000)  # cache POTCAR generation to speed up POTCAR writing
def _cached_potcar(potcar_symbols, potcar_functional) -> Potcar:
    return Potcar(list(potcar_symbols), functional=potcar_functional)


def _get_potcar(potcar_symbols, potcar_functional) -> Potcar:
    # shallow-copy on every call (incl. cache hits) so caller mutation can't corrupt the cached object:
    return copy.copy(_cached_potcar(potcar_symbols, potcar_functional))


def _kspacing_kpts(structure: Structure, kspacing: float | str | None) -> tuple[int, ...] | None:
    """
    Get the Γ-centred k-point mesh which ``VASP`` generates for ``structure``
    from an ``INCAR`` ``KSPACING`` setting (in Å⁻¹), being ``N_i = max(1,
    ceil(|b_i|/KSPACING))`` for the reciprocal lattice vectors ``b_i``
    (matching the implementation in ``pymatgen.io.validation``).

    Returns ``None`` if ``kspacing`` is not a positive number; i.e. unset, or
    ``pymatgen``'s ``"auto"`` setting left unresolved (being determined from
    the band gap).
    """
    if not isinstance(kspacing, float | int) or kspacing <= 0:
        return None
    return tuple(max(1, ceil(b / kspacing)) for b in structure.lattice.reciprocal_lattice.abc)


def _parse_incar_value(key: str, value):
    """
    Parse a (string) ``INCAR`` value as ``pymatgen`` does when writing it,
    ignoring any comment (e.g. ``"0  # ..."`` -> 0, ``"False"`` -> ``False``).
    """
    return Incar.proc_val(key, value.split("#")[0].strip()) if isinstance(value, str) else value


def _is_singlepoint(dict_set: "DopedDictSet") -> bool:
    """
    Whether ``dict_set`` is for a single-point (static) calculation, rather
    than a relaxation; i.e. ``NSW <= 1`` (``NSW = 0`` being the ``VASP``
    default) or ``IBRION = -1``, from its ``INCAR`` settings.
    """
    incar_settings = dict_set.config_dict.get("INCAR", {}) | dict_set.user_incar_settings
    nsw, ibrion = (_parse_incar_value(key, incar_settings.get(key, 0)) for key in ("NSW", "IBRION"))
    return (nsw or 0) <= 1 or ibrion == -1


def _is_hybrid(user_incar_settings: dict | None) -> bool:
    """
    Whether hybrid DFT is used; i.e. unless ``LHFCALC`` is set to ``False`` (or
    ``None``) in ``user_incar_settings``.
    """
    return bool(_parse_incar_value("LHFCALC", (user_incar_settings or {}).get("LHFCALC", True)))


def _use_user_nupdown(user_incar_settings: dict, nelect: float) -> bool:
    """
    Whether to use the ``NUPDOWN`` setting in ``user_incar_settings``, rather
    than the default of 0 or 1 for an even or odd number of electrons
    (``nelect``); i.e. if set to ``None`` (unset), -1 (unconstrained) or a
    value with the same parity as ``nelect``, otherwise warning (once) that the
    default is used instead.
    """
    if "NUPDOWN" not in user_incar_settings:
        return False
    nupdown = _parse_incar_value("NUPDOWN", user_incar_settings["NUPDOWN"])
    if nupdown is None or nupdown == -1 or (nelect - nupdown) % 2 == 0:
        return True

    warn_once(
        f"NUPDOWN = {user_incar_settings['NUPDOWN']} in user_incar_settings is incompatible with "
        f"supercells with an {'odd' if nelect % 2 else 'even'} number of electrons (NELECT), so the "
        f"default NUPDOWN = {1 if nelect % 2 else 0} is used for these instead (see "
        f"https://doped.readthedocs.io/en/latest/Tips.html#magnetization)."
    )
    return False


def _deprecated_poscar_kwarg[F: Callable[..., Any]](func: F) -> F:
    """
    Decorator for the ``VASP`` input-writing functions, to accept the
    ``poscar`` keyword argument -- renamed to ``positions`` in ``doped`` v4.0,
    for consistency between calculator backends -- with a
    ``DeprecationWarning``.

    TODO: Remove in v4.1 or later.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        if "poscar" in kwargs:  # TODO: Remove this deprecated alias in v4.1
            warnings.warn(
                "The `poscar` argument has been renamed to `positions` (for consistency between "
                "calculator backends) in doped v4.0; `poscar` is deprecated and will be removed in a "
                "future release.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs.setdefault("positions", kwargs.pop("poscar"))
        return func(*args, **kwargs)

    return cast("F", wrapper)


class DopedDictSet(VaspInputSet):
    """
    Modified version of ``pymatgen`` |VaspInputSet|, to have more robust
    ``POTCAR`` handling, expedited I/O (particularly for ``POTCAR`` generation,
    which can be slow when generating many folders), ensure ``POSCAR`` atom
    sorting etc.
    """

    def __init__(
        self,
        structure: Structure,
        user_incar_settings: dict | None = None,
        user_kpoints_settings: dict | Kpoints | None = None,
        user_potcar_functional: str = "PBE",
        user_potcar_settings: dict | None = None,
        auto_kpar: bool = True,
        poscar_comment: str | None = None,
        charge_state: int = 0,
        **kwargs,
    ):
        r"""
        Args:
            structure (|Structure|):
                ``pymatgen`` |Structure| object for the input structure file.
            user_incar_settings (dict):
                Dictionary of user ``INCAR`` settings (``AEXX``, ``NCORE``
                etc.). ``DopedDictSet`` applies no default ``INCAR`` settings
                of its own (unlike ``DefectDictSet``), so these become the
                ``INCAR`` settings, aside from ``KPAR``/``NELECT`` set
                according to ``auto_kpar``/``charge_state``. Note that any
                flags which aren't numbers or ``True/False`` need to be input
                as strings with quotation marks (e.g. ``{"ALGO": "All"}``).
                (default: None)
            user_kpoints_settings (dict or Kpoints):
                Dictionary of user ``KPOINTS`` settings (in ``pymatgen``
                |VaspInputSet| format) e.g., ``{"reciprocal_density": 123}``,
                or a ``Kpoints`` object. No default; either this or
                ``KSPACING`` in ``user_incar_settings`` must be set (unlike
                ``DefectDictSet``, which defaults to a ``reciprocal_density``
                of 100 [kpoints/Å⁻³]). Generated meshes are Γ-centred by
                default (``force_gamma = True``, unlike ``pymatgen``'s default
                of ``False``).
            user_potcar_functional (str):
                ``POTCAR`` functional to use. Default is ``"PBE"``, which uses
                whichever ``PBE`` ``POTCAR`` library is installed, resolved
                newest-first (``PBE_64`` -> ``PBE_54`` -> ``PBE_52`` ->
                ``PBE``); if a specific library is requested but unavailable,
                the others are tried in this same order.
            user_potcar_settings (dict):
                Override the default ``POTCAR``\s, e.g. {"Li": "Li_sv"}. See
                |PotcarSet.yaml| for the default ``POTCAR`` set.
            auto_kpar (bool):
                If ``True``, and ``KPAR`` is not set in
                ``user_incar_settings``, attempts to set ``KPAR`` to a
                reasonable value based on the k-point grid. Specifically, sets
                ``KPAR`` to 2 if there are 2 or >=4 k-points in any direction,
                or 4 if there are at least 2 directions with 2 or >=4 k-points
                (otherwise remains as the default of ``1``).
                Default is ``True``.
            poscar_comment (str):
                Comment line to use for ``POSCAR`` file. Default is structure
                formula.
            charge_state (int):
                Total charge of the structure, used to set ``NELECT`` in the
                ``INCAR`` (if non-zero), and to determine whether errors should
                be thrown for ``INCAR`` write attempts without ``POTCAR``
                information -- where ``NELECT`` cannot be set. Default is 0
                (neutral).
            **kwargs:
                Additional kwargs to pass to |VaspInputSet|.
        """
        _ignore_pmg_warnings()
        self.auto_kpar = auto_kpar
        self.poscar_comment = poscar_comment or structure.formula
        self.charge_state = charge_state

        if user_incar_settings is not None:
            # copy (to not modify the input) without ``None`` values, which unset tags as in ``pymatgen``
            # (which doesn't do this here, as ``DopedDictSet`` settings are passed via ``config_dict``):
            user_incar_settings = {k: v for k, v in user_incar_settings.items() if v is not None}
            ediff_per_atom = user_incar_settings.pop("EDIFF_PER_ATOM", None)  # pop un-used tag
            if ediff_per_atom is not None and "EDIFF" in user_incar_settings:  # as in ``pymatgen``
                warn_once(
                    "EDIFF_PER_ATOM and EDIFF both set in user_incar_settings. EDIFF will be used "
                    "(as in pymatgen).",
                    BadIncarWarning,
                )
            elif ediff_per_atom is not None:
                ediff = scaled_ediff(
                    len(structure),
                    ediff_per_atom=ediff_per_atom,
                    # only cap ``EDIFF`` when using the default ``EDIFF_PER_ATOM``; otherwise user setting:
                    max_ediff=(
                        1e-4 if ediff_per_atom == default_relax_set["INCAR"]["EDIFF_PER_ATOM"] else np.inf
                    ),
                )
                if ediff > 1e-3:
                    warnings.warn(
                        f"EDIFF_PER_ATOM was set to {ediff_per_atom:.2e} eV/atom, which gives an "
                        f"EDIFF of {ediff:.2e} eV here. This is a very large EDIFF for VASP, and "
                        f"may cause convergence issues. Please check your INCAR settings.",
                        BadIncarWarning,
                    )
                user_incar_settings["EDIFF"] = ediff

            # Load INCAR tag/value check reference file from pymatgen.io.vasp.inputs
            with open(f"{resources.files('pymatgen.io.vasp')}/incar_parameters.json") as json_file:
                incar_params = json.load(json_file)

            for k in user_incar_settings:
                # check INCAR flags and warn if they don't exist (typos)
                if k not in incar_params and "#" not in k:
                    warnings.warn(  # but only checking keys, not values so we can add comments etc
                        f"Cannot find {k} from your user_incar_settings in the list of INCAR flags",
                        BadIncarWarning,
                    )

        potcar_settings = copy.deepcopy(default_potcar_dict)

        # check POTCAR settings not in config dict format:
        if isinstance(user_potcar_settings, dict):
            user_potcar_settings = user_potcar_settings.copy()  # don't modify input (shared) dict
            if "POTCAR_FUNCTIONAL" in user_potcar_settings and user_potcar_functional == "PBE":
                # i.e. default
                user_potcar_functional = user_potcar_settings.pop("POTCAR_FUNCTIONAL")
            if "POTCAR" in user_potcar_settings:
                user_potcar_settings = user_potcar_settings["POTCAR"]

        potcar_settings.update(user_potcar_settings or {})
        base_config_dict = {"POTCAR": potcar_settings}  # needs to be set with ``VaspInputSet``
        config_dict = deep_dict_update(base_config_dict, kwargs.pop("config_dict", {}))
        config_dict["INCAR"] = user_incar_settings or {}
        magmom = config_dict["INCAR"].get("MAGMOM")
        if isinstance(magmom, dict) and "magmom" in structure.site_properties:
            # user ``MAGMOM``s take precedence over site magmoms, as in ``pymatgen`` (which does this for
            # ``user_incar_settings``, rather than ``config_dict`` settings as here):
            site_magmoms = [magmom.get(site.species_string, site.magmom) for site in structure]
            if any(
                _parse_incar_value(tag, config_dict["INCAR"].get(tag))
                for tag in ["LSORBIT", "LNONCOLLINEAR"]
            ):
                # non-collinear, so set collinear moments along z (default ``SAXIS``), as ``pymatgen``
                # otherwise writes scalar ``MAGMOM``\s in a ``3*N*m`` format here:
                site_magmoms = [[0, 0, m] if isinstance(m, Real) else m for m in site_magmoms]
            structure = structure.copy(site_properties={"magmom": site_magmoms})
        if magmom is not None and _parse_incar_value("ISPIN", config_dict["INCAR"].get("ISPIN", 1)) == 1:
            warn_once(
                "MAGMOM in user_incar_settings is ignored for calculations with ISPIN = 1 (no spin "
                "polarisation, VASP default). Set ISPIN = 2 to allow spin polarisation."
            )

        super().__init__(
            structure,
            config_dict=config_dict,
            user_kpoints_settings=user_kpoints_settings or {},
            user_potcar_functional=user_potcar_functional,
            force_gamma=kwargs.pop("force_gamma", True),  # force gamma-centred k-points by default
            **kwargs,
        )

    @property
    def incar(self):
        """
        Returns the ``Incar`` object generated from the |VaspInputSet| config,
        with ``KPAR`` reset to 1 (with a warning) if it was set and the k-point
        mesh is Γ-only, and with ``NELECT`` set according to
        ``self.charge_state`` if it is non-zero (raising an error for non-zero
        charge states with no ``POTCAR`` information available to set
        ``NELECT``).
        """
        incar_obj = super().incar

        if kpts := self._kpts:  # k-point mesh known
            if "KPAR" not in incar_obj and self.auto_kpar:  # determine appropriate KPAR setting
                num_kpts_2_or_4_or_more = sum(i == 2 or i >= 4 for i in kpts)
                if num_kpts_2_or_4_or_more == 1:
                    incar_obj["KPAR"] = "2  # 2 or >=4 k-points in one direction"
                elif num_kpts_2_or_4_or_more >= 2:
                    incar_obj["KPAR"] = "4  # 2 or >=4 k-points in at least two directions"

            elif "KPAR" in incar_obj and np.prod(kpts) == 1:
                # check KPAR setting is reasonable for number of KPOINTS
                warnings.warn("KPOINTS are Γ-only (i.e. only one kpoint), so KPAR is being set to 1")
                incar_obj["KPAR"] = "1  # Only one k-point (Γ-only)"

        try:
            # getting NELECT can take time with many file IO calls, so only call once
            nelect = incar_obj.get("NELECT", self.nelect)
            if self.charge_state != 0:  # only set NELECT in the INCAR if non-neutral (easier copying of
                incar_obj["NELECT"] = nelect  # INCARs for different supercell sizes etc)

        except Exception as e:  # POTCARs unavailable, so NELECT (and NUPDOWN) can't be set
            # if it's a neutral structure, then this is ok, otherwise break
            if self.charge_state != 0:
                raise ValueError(
                    "NELECT (i.e. structure charge) INCAR flag cannot be set due to the non-availability "
                    "of POTCARs!\n(see the doped docs Installation page: "
                    "https://doped.readthedocs.io/en/latest/Installation.html for instructions on setting "
                    "this up)."
                ) from e

        return incar_obj

    @property
    def potcar(self) -> Potcar:
        """
        ``Potcar`` object.

        Redefined to intelligently handle ``pymatgen`` ``POTCAR`` issues.
        """
        if any("VASP_PSP_DIR" in i for i in SETTINGS):
            self.user_potcar_functional: str = _test_potcar_functional_choice(
                self.user_potcar_functional, self.potcar_symbols
            )

        # use our own POTCAR generation function to expedite generation and writing
        return _get_potcar(tuple(self.potcar_symbols), self.user_potcar_functional)

    @property
    def poscar(self) -> Poscar:
        """
        Return ``Poscar`` object with comment, ensuring atom sorting.
        """
        unsorted_poscar = Poscar(self.structure, comment=self.poscar_comment)

        # check if POSCAR should be sorted:
        if len(unsorted_poscar.site_symbols) == len(set(unsorted_poscar.site_symbols)):
            # no duplicates, return poscar as is
            return unsorted_poscar

        return Poscar(self.structure, comment=self.poscar_comment, sort_structure=True)

    @property
    def kpoints(self):
        """
        Return ``kpoints`` object with comment, or ``None`` if ``KSPACING`` is
        set in the ``INCAR`` -- in which case ``VASP`` generates the k-point
        mesh itself and no ``KPOINTS`` file is written -- or if the structure
        is a placeholder (``structure.properties["_is_nominal_structure"]``;
        e.g. for competing phases with no known structure), for which the
        k-point mesh is unknown.
        """
        doped_kpoints = super().kpoints  # new object each access, so safe to set comment in place
        if doped_kpoints is None or self.structure.properties.get("_is_nominal_structure"):
            return None  # ``KSPACING`` set in ``INCAR`` / placeholder structure; no ``KPOINTS`` file

        kpt_density = self.config_dict.get("KPOINTS", {}).get("reciprocal_density", False)
        if (
            isinstance(self.user_kpoints_settings, dict)
            and "reciprocal_density" in self.user_kpoints_settings
        ):
            kpt_density = self.user_kpoints_settings.get("reciprocal_density", False)

        if kpt_density and all(i not in doped_kpoints.comment for i in ["doped", "ShakeNBreak"]):
            with contextlib.suppress(Exception):
                assert np.prod(doped_kpoints.kpts[0])  # check if it's a kpoint mesh (not custom kpoints)
                doped_kpoints.comment = f"KPOINTS from doped, with reciprocal_density = {kpt_density}/Å⁻³"

        elif all(i not in doped_kpoints.comment for i in ["doped", "ShakeNBreak"]):
            doped_kpoints.comment = "KPOINTS from doped"

        return doped_kpoints

    @property
    def _kpts(self) -> tuple[int, ...] | None:
        """
        The k-point mesh, from ``self.kpoints``, or as generated by ``VASP``
        from ``KSPACING`` if set in the ``INCAR`` (where ``self.kpoints`` is
        ``None``), as predicted by ``_kspacing_kpts`` (``None`` if unknown --
        including for placeholder structures -- or for explicit `k`-point lists
        rather than meshes).
        """
        if self.structure.properties.get("_is_nominal_structure"):
            return None
        if (kpoints := self.kpoints) is not None:
            return None if kpoints.num_kpts > 0 else tuple(kpoints.kpts[0])  # explicit list; not a mesh
        kspacing = _parse_incar_value("KSPACING", self._config_dict["INCAR"].get("KSPACING"))
        return _kspacing_kpts(self.structure, kspacing)

    @property
    def nelect(self):
        r"""
        Number of electrons (``NELECT``) for the given structure and charge
        state.

        This is equal to the sum of valence electrons (``ZVAL``) of the
        ``POTCAR``\s for each atom in the structure (supercell), minus the
        charge state.
        """
        neutral_nelect = super().nelect
        return neutral_nelect - self.charge_state

    @_deprecated_poscar_kwarg
    def write_input(
        self,
        output_path: PathLike,
        positions: bool = True,
        rattle: bool = False,
        make_dir_if_not_present: bool = True,
        include_cif: bool = False,
        potcar_spec: bool = False,
        zip_output: bool = False,
        snb: bool = False,
        stdev: float | None = None,
        d_min: float | None = None,
        kpoints: bool = True,
    ):
        r"""
        Writes out all input to a directory.

        Refactored slightly from ``pymatgen`` ``VaspInputSet.write_input()`` to
        allow checking of user ``POTCAR`` setup, generation of rattled
        structures, and sub-selection of ``POSCAR`` / ``KPOINTS`` file writing.

        Args:
            output_path (PathLike):
                Directory to output the ``VASP`` input files.
            positions (bool):
                If True, write the ``POSCAR`` to the generated folder as well.
                If ``rattle=True``, this will be a rattled structure, otherwise
                the unperturbed defect structure. (default: True)
            rattle (bool):
                If writing ``POSCAR`` for a `relaxation` (not single-point),
                apply random displacements to all atomic positions in the
                structure using the |ShakeNBreak| rattling algorithm; i.e. with
                the displacement distances randomly drawn from a Gaussian
                distribution of standard deviation equal to 10% of the nearest
                neighbour distance and using a Monte Carlo algorithm to
                penalise displacements that bring atoms closer than 80% of the
                nearest neighbour distance. ``stdev`` and ``d_min`` can also be
                given as input kwargs. This is intended to partially aid
                location of lower-energy broken-symmetry structures, but is far
                less effective than |ShakeNBreak| or more comprehensive energy
                landscape exploration strategies. Default is ``False``.
            make_dir_if_not_present (bool):
                Set to ``True`` if you want the directory (and the whole path)
                to be created if it is not present. (default: True)
            include_cif (bool):
                Whether to write a CIF file in the output
                directory for easier opening by VESTA. (default: False)
            potcar_spec (bool):
                Instead of writing ``POTCAR``, write a ``POTCAR.spec`` file.
                This is intended to help sharing an input set with people who
                might not have a license to specific ``POTCAR`` files. Given a
                ``POTCAR.spec`` file, the specific ``POTCAR`` file can be
                re-generated using ``pymatgen`` with the ``generate_potcar``
                function in the ``pymatgen`` CLI. (default: False)
            zip_output (bool):
                Whether to zip each ``VASP`` input file written to the output
                directory. (default: False)
            snb (bool):
                If input structures are from |ShakeNBreak| (so ``POSCAR``\s
                aren't 'unperturbed') -- only really intended for internal use
                by |ShakeNBreak|. (default: False)
            stdev (float):
                Standard deviation for the Gaussian distribution of
                displacements for the |ShakeNBreak| rattling algorithm (if
                ``rattle`` is ``True``). If ``None`` (default) this is set to
                10% of the nearest neighbour distance in the structure.
            d_min (float):
                Minimum interatomic distance (in Angstroms) in the rattled
                structure (if ``rattle`` is ``True``). Monte Carlo rattle moves
                that put atoms at distances less than this will be heavily
                penalised. Default is to set this to 80% of the nearest
                neighbour distance in the structure.
            kpoints (bool):
                Whether to write ``KPOINTS`` file to the generated folder. If
                ``True`` and ``KSPACING`` is set in the ``INCAR`` (so no
                ``KPOINTS`` file is written), any existing ``KPOINTS`` file in
                ``output_path`` is removed, as ``VASP`` would otherwise use it
                in place of ``KSPACING``. Default is ``True``.
        """
        potcars = True if potcar_spec else self._check_user_potcars(positions=positions, snb=snb)
        if kpoints and super().kpoints is None and os.path.isfile(f"{output_path}/KPOINTS"):
            # ``KSPACING`` set, and ``VASP`` would use this stale ``KPOINTS`` file in its place:
            os.remove(f"{output_path}/KPOINTS")

        if positions and rattle and not _is_singlepoint(self):  # (single-points are never rattled)
            try:
                from shakenbreak.distortions import rattle as SnB_rattle
            except ImportError as e:
                raise ImportError(
                    "ShakeNBreak must be installed (pip install shakenbreak) to use the rattle option!"
                ) from e
            self.structure: Structure = SnB_rattle(self.structure, stdev=stdev, d_min=d_min)

        if positions and potcars and kpoints:  # write everything, use VaspInputSet.write_input()
            try:
                super().write_input(
                    output_path,
                    make_dir_if_not_present=make_dir_if_not_present,
                    include_cif=include_cif,
                    potcar_spec=potcar_spec,
                    zip_output=zip_output,
                )
            except ValueError as e:
                if not str(e).startswith("NELECT") or not potcar_spec:
                    raise e

                os.makedirs(output_path, exist_ok=True)
                with zopen(os.path.join(output_path, "POTCAR.spec"), "wt") as pot_spec_file:
                    pot_spec_file.write("\n".join(self.potcar_symbols))

                if (doped_kpoints := self.kpoints) is not None:  # ``None`` if ``KSPACING`` set in INCAR
                    doped_kpoints.write_file(f"{output_path}/KPOINTS")
                self.poscar.write_file(f"{output_path}/POSCAR")

        else:  # use `write_file()`s rather than `write_input()` to avoid writing POSCARs/POTCARs
            os.makedirs(output_path, exist_ok=True)

            # if not POTCARs and charge_state not 0, then skip INCAR write attempt (POSCARs and KPOINTS
            # will be written (if ``positions``/``kpoints`` are ``True``), and user already warned):
            if potcars or self.charge_state == 0:
                self.incar.write_file(f"{output_path}/INCAR")

            if potcars:
                if potcar_spec:
                    with zopen(os.path.join(output_path, "POTCAR.spec"), "wt") as pot_spec_file:
                        pot_spec_file.write("\n".join(self.potcar_symbols))
                else:
                    self.potcar.write_file(f"{output_path}/POTCAR")

            if kpoints and (doped_kpoints := self.kpoints) is not None:  # ``None`` if ``KSPACING`` set
                doped_kpoints.write_file(f"{output_path}/KPOINTS")

            if positions:
                self.poscar.write_file(f"{output_path}/POSCAR")

    def _check_user_potcars(self, positions: bool = False, snb: bool = False) -> bool:
        r"""
        Check and warn the user if ``POTCAR``\s are not set up with
        ``pymatgen``.
        """
        potcars = any("VASP_PSP_DIR" in i for i in SETTINGS)
        if not potcars:
            if positions:
                if self.charge_state != 0:
                    warnings.warn(  # snb -> ShakeNBreak hidden flag (POSCARs aren't unperturbed for it)
                        f"{_potcar_setup_warning}, so only {'' if snb else '(unperturbed) '}`POSCAR` and "
                        f"`KPOINTS` files will be generated."
                    )
                    return False

            elif self.charge_state != 0:  # only KPOINTS can be written so no good
                raise ValueError(f"{_potcar_setup_warning}, so no input files will be generated.")

            # if at this point, means charge_state == 0, so neutral INCAR can be generated
            warnings.warn(f"{_potcar_setup_warning}, so `POTCAR` files will not be generated.")

            return False

        return True

    def __repr__(self):
        """
        Returns a string representation of the ``DopedDictSet`` object.
        """
        properties, methods = _doped_obj_properties_methods(self)
        return (
            f"doped DopedDictSet with structure composition {self.structure.composition}. "
            f"Available attributes:\n{properties}\n\nAvailable methods:\n{methods}"
        )


class DefectDictSet(DopedDictSet):
    """
    Extension to ``pymatgen`` |VaspInputSet| object for ``VASP`` defect
    calculations.
    """

    def __init__(
        self,
        structure: Structure,
        charge_state: int = 0,
        user_incar_settings: dict | None = None,
        user_kpoints_settings: dict | Kpoints | None = None,
        user_potcar_functional: str = "PBE",
        user_potcar_settings: dict | None = None,
        poscar_comment: str | None = None,
        **kwargs,
    ):
        r"""
        Args:
            structure (|Structure|):
                ``pymatgen`` |Structure| object of the defect supercell.
            charge_state (int):
                Charge of the defect (to set ``NELECT`` -- total number of
                electrons).
            user_incar_settings (dict):
                Dictionary of user ``INCAR`` settings (AEXX, NCORE etc.) to
                override default settings. Highly recommended to look at output
                ``INCAR``\s or |RelaxSet.yaml|, |DefectSet.yaml| and
                |HSESet.yaml| (applied by default, unless ``LHFCALC = False``),
                to see what the default ``INCAR`` settings are. Note that any
                flags which aren't numbers or ``True/False`` need to be input
                as strings with quotation marks (e.g. ``{"ALGO": "All"}``).
                (default: None)
            user_kpoints_settings (dict or Kpoints):
                Dictionary of user ``KPOINTS`` settings (in ``pymatgen``
                |VaspInputSet| format) e.g., ``{"reciprocal_density": 123}``,
                or a ``Kpoints`` object. Default is Gamma-centred,
                ``reciprocal_density = 100`` [kpoints/Å⁻³], or ``KSPACING`` if
                set in ``user_incar_settings`` (with no ``KPOINTS`` file then
                written).
            user_potcar_functional (str):
                ``POTCAR`` functional to use. Default is ``"PBE"``, which uses
                whichever ``PBE`` ``POTCAR`` library is installed, resolved
                newest-first (``PBE_64`` -> ``PBE_54`` -> ``PBE_52`` ->
                ``PBE``); if a specific library is requested but unavailable,
                the others are tried in this same order.
            user_potcar_settings (dict):
                Override the default ``POTCAR``\s, e.g. ``{"Li": "Li_sv"}``.
                See |PotcarSet.yaml| for the default ``POTCAR`` set.
            poscar_comment (str):
                Comment line to use for ``POSCAR`` files. Default is the
                structure formula and charge state (``DefectRelaxSet`` instead
                passes down the defect name, fractional coordinates of the
                initial site and charge state).
            **kwargs:
                Additional kwargs to pass to |VaspInputSet|.
        """
        _ignore_pmg_warnings()
        self.poscar_comment = poscar_comment or f"{structure.formula} {_signed_charge(charge_state)}"
        custom_user_incar_settings = user_incar_settings or {}

        # get base config and set EDIFF
        relax_set = copy.deepcopy(default_defect_relax_set)

        if _is_hybrid(user_incar_settings):  # hybrid DFT by default
            relax_set = deep_dict_update(relax_set, default_HSE_set)  # HSE set is just INCAR settings

        _handle_EDIFF_and_update_incar_settings(relax_set["INCAR"], user_incar_settings)

        # if "length" in user kpoint settings then pop reciprocal_density and use length instead
        if user_kpoints_settings is not None and (
            "length" in user_kpoints_settings
            if isinstance(user_kpoints_settings, dict)
            else "length" in user_kpoints_settings.as_dict()
        ):
            relax_set["KPOINTS"].pop("reciprocal_density")
        if relax_set["INCAR"].get("KSPACING") is not None:  # user ``KSPACING`` used in place of default
            relax_set["KPOINTS"] = {}  # k-point density (``VASP`` generates mesh, no ``KPOINTS`` written)

        super(self.__class__, self).__init__(
            structure,
            user_incar_settings=relax_set["INCAR"],
            user_kpoints_settings=user_kpoints_settings or relax_set["KPOINTS"] or {},
            user_potcar_functional=user_potcar_functional,
            user_potcar_settings=user_potcar_settings,
            force_gamma=kwargs.pop("force_gamma", True),  # force gamma-centred k-points by default
            poscar_comment=self.poscar_comment,
            charge_state=charge_state,
            **kwargs,
        )
        self.user_incar_settings = custom_user_incar_settings
        self.user_potcar_settings = user_potcar_settings

    @property
    def incar(self):
        """
        Returns the ``Incar`` object generated from ``DopedDictSet``, with
        ``NUPDOWN`` set to 0 or 1 for an even or odd number of electrons,
        unless set in ``user_incar_settings`` (and compatible with the number
        of electrons; i.e. same parity, ``-1`` or ``None``).

        See the :ref:`Tips:Magnetization` tips section for discussion about
        appropriate ``NUPDOWN``/``MAGMOM`` settings.
        """
        incar_obj = super(self.__class__, self).incar

        try:
            # getting NELECT can take time with many file IO calls, so only call once
            nelect = incar_obj.get("NELECT", self.nelect)
            if _use_user_nupdown(self.user_incar_settings, nelect):
                pass  # user setting already in ``incar_obj`` (or unset if ``None``)
            elif nelect % 2 != 0:  # odd number of electrons
                incar_obj["NUPDOWN"] = 1
            else:
                nup_0_str = "0  # see https://doped.readthedocs.io/en/latest/Tips.html#magnetization"
                incar_obj["NUPDOWN"] = nup_0_str  # just set to 0 upon file writing by pymatgen anyway

        except Exception as e:  # POTCARs unavailable, so NELECT and NUPDOWN can't be set
            # if it's a neutral defect, then this is ok (warn the user and write files), otherwise break
            if self.charge_state != 0:
                raise ValueError(
                    "NELECT (i.e. supercell charge) and NUPDOWN (i.e. spin state) INCAR flags cannot be "
                    "set due to the non-availability of POTCARs!\n(see the doped docs Installation page: "
                    "https://doped.readthedocs.io/en/latest/Installation.html for instructions on setting "
                    "this up)."
                ) from e

            if "NUPDOWN" in self.user_incar_settings:  # user setting used (parity unchecked)
                return incar_obj

            warnings.warn(
                f"NUPDOWN (i.e. spin state) INCAR flag cannot be set due to the non-availability of "
                f"POTCARs!\n(see the doped docs Installation page: "
                f"https://doped.readthedocs.io/en/latest/Installation.html for instructions on setting "
                f"this up). As this is a neutral supercell, the INCAR file will be written without this "
                f"flag, but it is often important to explicitly set this spin state in VASP to avoid "
                f"unphysical solutions (see "
                f"https://doped.readthedocs.io/en/latest/Tips.html#magnetization), and POTCARs are also "
                f"needed to set the charge state (i.e. NELECT) of charged defect supercells. Got "
                f"error:\n{e!r}"
            )

        return incar_obj

    def __repr__(self):
        """
        Returns a string representation of the ``DefectDictSet`` object.
        """
        properties, methods = _doped_obj_properties_methods(self)
        return (
            f"doped DefectDictSet with supercell composition {self.structure.composition}. "
            f"Available attributes:\n{properties}\n\nAvailable methods:\n{methods}"
        )


def _handle_EDIFF_and_update_incar_settings(
    incar_settings: dict, user_incar_settings: dict | None
) -> None:
    """
    Update ``incar_settings`` (in place) with ``user_incar_settings``, where a
    user ``EDIFF`` or ``EDIFF_PER_ATOM`` setting replaces any default ``EDIFF``
    or ``EDIFF_PER_ATOM`` in ``incar_settings`` (so that default and user
    settings are not mixed; if both are set by the user, ``EDIFF`` is used, as
    in ``pymatgen``).
    """
    user_incar_settings = user_incar_settings or {}
    if user_incar_settings.get("EDIFF") is not None:  # (``None`` = unset, as in ``pymatgen``)
        incar_settings.pop("EDIFF_PER_ATOM", None)
    if user_incar_settings.get("EDIFF_PER_ATOM") is not None:
        incar_settings.pop("EDIFF", None)
    incar_settings.update(user_incar_settings)


def scaled_ediff(natoms: int, ediff_per_atom: float = 2e-7, max_ediff: float = 1e-4) -> float:
    """
    Returns a scaled ``EDIFF`` value for VASP calculations, based on the number
    of atoms in the structure.

    Args:
        natoms (int): Number of atoms in the structure.
        ediff_per_atom (float):
            Per-atom ``EDIFF`` in eV. Default is 2e-7 (1e-5 per 50 atoms).
        max_ediff (float): Maximum ``EDIFF`` value. Default is 1e-4 eV.

    Returns:
        float: Scaled ``EDIFF`` value.
    """
    ediff = float(f"{natoms * ediff_per_atom:.1g}")
    return min(ediff, max_ediff)


class DefectRelaxSet(MSONable):
    """
    Class for generating input files for ``VASP`` defect relaxation
    calculations for a single |DefectEntry| or |Structure| object.
    """

    def __init__(
        self,
        defect_entry: DefectEntry | Structure,
        charge_state: int | None = None,
        soc: bool | None = None,
        user_incar_settings: dict | None = None,
        user_kpoints_settings: dict | Kpoints | None = None,
        user_potcar_functional: str = "PBE",
        user_potcar_settings: dict | None = None,
        poscar_comment: str | None = None,
        **kwargs,
    ):
        r"""
        The supercell structure and charge state are taken from the
        |DefectEntry| attributes, or if a |Structure| is provided, then from
        the ``defect_supercell`` and ``charge_state`` input parameters.

        Creates attributes:

        - ``DefectRelaxSet.vasp_gam``:
            ``DefectDictSet`` for Gamma-point only relaxation. Usually not
            needed if |ShakeNBreak| (or other) structure searching has been
            performed (recommended), unless only Γ-point `k`-point sampling is
            required (converged) for your system, and no ``vasp_std``
            calculations with multiple `k`-points are required (determined from
            kpoint settings).
        - ``DefectRelaxSet.vasp_nkred_std``:
            ``DefectDictSet`` for relaxation with a kpoint mesh and using
            ``NKRED``. Not generated for GGA calculations (if ``LHFCALC`` is
            set to ``False`` in ``user_incar_settings``) or if only Gamma
            `k`-point sampling is required.
        - ``DefectRelaxSet.vasp_std``:
            ``DefectDictSet`` for relaxation with a kpoint mesh, not using
            ``NKRED``. Not generated if only Gamma kpoint sampling is required.
        - ``DefectRelaxSet.vasp_ncl``:
            ``DefectDictSet`` for single-point (static) energy calculation with
            SOC included. Generated if ``soc=True``. If ``soc`` is not set,
            then by default is only generated for defect supercells with a max
            atomic number (Z) >= 31 (i.e. further down the periodic table than
            Zn).

        where ``DefectDictSet`` is an extension of ``pymatgen``'s
        |VaspInputSet| class for defect calculations, with
        :attr:`DefectDictSet.incar`, :attr:`DopedDictSet.poscar`,
        :attr:`DopedDictSet.kpoints` and :attr:`DopedDictSet.potcar` attributes
        for the corresponding VASP defect calculations (see docstring). Also
        creates the corresponding ``bulk_vasp_...`` attributes for single-point
        (static) energy calculations of the bulk (pristine, defect-free)
        supercell. This needs to be calculated once with the same settings as
        the defect calculations, for the later calculation of defect formation
        energies.

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.

        Args:
            defect_entry (|DefectEntry|, |Structure|):
                ``doped``/``pymatgen`` |DefectEntry| or |Structure| (defect
                supercell) for which to generate ``DefectDictSet``\s for.
            charge_state (int):
                Charge state of the defect. Overrides
                ``DefectEntry.charge_state`` if |DefectEntry| is input; for
                |Structure| input with no |DefectEntry| charge state to fall
                back on, defaults to 0.
            soc (bool):
                Whether to generate the :attr:`DefectRelaxSet.vasp_ncl`
                ``DefectDictSet`` attribute for spin-orbit coupling
                single-point (static) energy calculations. If not set, then by
                default is set to ``True`` if the max atomic number (Z) in the
                defect supercell is >= 31 (i.e. further down the periodic table
                than Zn), otherwise ``False``.
            user_incar_settings (dict):
                Dictionary of user ``INCAR`` settings (AEXX, NCORE etc.) to
                override default settings. Highly recommended to look at output
                ``INCAR``\s or |RelaxSet.yaml|, |DefectSet.yaml| and
                |HSESet.yaml| (applied by default, unless ``LHFCALC = False``),
                to see what the default ``INCAR`` settings are. Note that any
                flags which aren't numbers or ``True/False`` need to be input
                as strings with quotation marks (e.g. ``{"ALGO": "All"}``).
                ``MAGMOM`` keys should be element symbols (e.g. ``{"Fe": 5}``).
                Also used for the singlepoint (``vasp_ncl``/bulk) calculations,
                bar the |SinglePointSet.yaml| and ``LSORBIT`` tags, while
                ``NUPDOWN`` is reset to 0/1 for supercells where its parity
                mismatches ``NELECT`` (with warnings). Default is ``None``.
            user_kpoints_settings (dict or Kpoints):
                Dictionary of user ``KPOINTS`` settings (in ``pymatgen``
                |VaspInputSet| format) e.g., ``{"reciprocal_density": 123}``,
                or a ``Kpoints`` object, to use for the ``vasp_std``,
                ``vasp_nkred_std`` and ``vasp_ncl`` ``DefectDictSet``\s (Γ-only
                for ``vasp_gam``). Default is Gamma-centred,
                ``reciprocal_density = 100`` [kpoints/Å⁻³], or ``KSPACING`` if
                set in ``user_incar_settings`` (with no ``KPOINTS`` files then
                written).
            user_potcar_functional (str):
                ``POTCAR`` functional to use. Default is ``"PBE"``, which uses
                whichever ``PBE`` ``POTCAR`` library is installed, resolved
                newest-first (``PBE_64`` -> ``PBE_54`` -> ``PBE_52`` ->
                ``PBE``); if a specific library is requested but unavailable,
                the others are tried in this same order.
            user_potcar_settings (dict):
                Override the default ``POTCAR``\s, e.g. ``{"Li": "Li_sv"}``.
                See |PotcarSet.yaml| for the default ``POTCAR`` set.
            poscar_comment (str):
                Comment to write at the top of the ``POSCAR`` files. Default is
                the defect entry name, defect frac coords and charge state (if
                inputting a |DefectEntry| object), or the formula of the input
                structure and charge state (if inputting a |Structure| object).
                For the bulk supercell, it's ``"{formula} -- Bulk"``.
            **kwargs: Additional kwargs to pass to ``DefectDictSet``.

        Key Attributes:
            defect_supercell (|Structure|):
                Supercell structure for defect calculations, taken from
                ``defect_entry.defect_supercell`` (if defined), otherwise from
                ``defect_entry.sc_entry.structure`` if inputting a
                |DefectEntry| object, or the input structure if inputting a
                |Structure| object.
            bulk_supercell (|Structure|):
                Supercell structure of the bulk (pristine, defect-free)
                material, taken from ``defect_entry.bulk_supercell`` (if
                defined), otherwise from ``defect_entry.bulk_entry.structure``
                if inputting a |DefectEntry| object, or ``None`` if inputting
                a |Structure| object.
            Input parameters are also set as attributes.
        """
        if not isinstance(defect_entry, DefectEntry | Structure):
            raise TypeError("defect_entry must be a doped/pymatgen DefectEntry or Structure object.")
        self.defect_entry = defect_entry
        if charge_state is None:  # getattr with default 0 for Structure input:
            charge_state = getattr(defect_entry, "charge_state", 0)
        self.charge_state = charge_state
        self.user_incar_settings = user_incar_settings or {}
        self.user_kpoints_settings = user_kpoints_settings or {}
        self.user_potcar_functional = user_potcar_functional
        self.user_potcar_settings = user_potcar_settings or {}
        self.kwargs = kwargs or {}

        if isinstance(self.defect_entry, Structure):
            self.defect_supercell = self.defect_entry
            self.poscar_comment = poscar_comment or (
                f"{self.defect_supercell.formula} {_signed_charge(self.charge_state)}"
            )
            self.bulk_supercell = None

        elif isinstance(self.defect_entry, DefectEntry):
            self.defect_supercell = _get_defect_supercell(self.defect_entry)
            self.bulk_supercell = _get_bulk_supercell(self.defect_entry)
            if self.bulk_supercell is None:
                raise ValueError(
                    "Bulk supercell must be defined in DefectEntry object attributes. Both "
                    "DefectEntry.bulk_supercell and DefectEntry.bulk_entry are None!"
                )

            # get POSCAR comment:
            sc_frac_coords = _get_defect_supercell_frac_coords(self.defect_entry)
            if sc_frac_coords is None:  # should basically never happen
                raise ValueError(
                    "Fractional coordinates of defect in the supercell must be defined in "
                    "DefectEntry object attributes, but DefectEntry.sc_defect_frac_coords "
                    "is None!"
                )
            approx_coords = f"~[{sc_frac_coords[0]:.4f},{sc_frac_coords[1]:.4f},{sc_frac_coords[2]:.4f}]"
            # Gets truncated to 40 characters in the CONTCAR (so kept to less than 40 chars here)
            if hasattr(self.defect_entry, "name"):
                name = self.defect_entry.name.rsplit("_", 1)[0]  # remove charge state from name
            else:
                name = self.defect_supercell.formula

            self.poscar_comment = poscar_comment or (
                f"{name} {approx_coords} {_signed_charge(self.charge_state)}"
            )

        if soc is not None:
            self.soc = soc
        else:
            self.soc = max(self.defect_supercell.atomic_numbers) >= 31  # use defect supercell rather
            # than defect.defect_structure because could be e.g. a vacancy in a 2-atom primitive
            # structure where the atom being removed is the heavy (Z>=31) one

        # warn (once) here if any user settings are overridden or ignored (e.g. in the singlepoint (static)
        # calculations), as these sets are often generated under warning filters (e.g. in ``write_all()``):
        if self.soc or self.bulk_supercell is not None:
            self._singlepoint_incar_settings(soc=self.soc)
        if self.user_kpoints_settings and self.user_incar_settings.get("KSPACING") is not None:
            warn_once(
                "KSPACING in user_incar_settings is ignored, as user_kpoints_settings is also set (so "
                "KPOINTS files are written, as in pymatgen)."
            )
        if self.user_incar_settings:  # ``DefectDictSet`` init warns for e.g. ``MAGMOM`` with ``ISPIN = 1``
            vasp_gam = self.vasp_gam
            if "NUPDOWN" in self.user_incar_settings:  # check compatibility with the number of electrons
                bulk_vasp_gam = self.bulk_vasp_gam if self.bulk_supercell is not None else None
                for dds in filter(None, [vasp_gam, bulk_vasp_gam]):
                    with contextlib.suppress(Exception):  # NELECT unknown if ``POTCAR``s unavailable
                        _use_user_nupdown(self.user_incar_settings, dds.nelect)
            # than defect.defect_structure because could be e.g. a vacancy in a 2-atom primitive
            # structure where the atom being removed is the heavy (Z>=31) one

    @property
    def vasp_gam(
        self,
    ) -> DefectDictSet:
        """
        ``DefectDictSet`` for a Γ-point-only (``vasp_gam``) defect supercell
        relaxation. Typically not needed if |ShakeNBreak| (or other) structure
        searching has been performed (recommended), unless only Γ-point
        `k`-point sampling is required (converged) for your system, and no
        ``vasp_std`` calculations with multiple `k`-points are required
        (determined from kpoints settings).

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` for GGA)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.
        """
        return DefectDictSet(
            self.defect_supercell,
            charge_state=self.charge_state,
            user_incar_settings=self.user_incar_settings,
            user_kpoints_settings=Kpoints.gamma_automatic(comment="Γ-only KPOINTS from doped"),
            user_potcar_functional=self.user_potcar_functional,
            user_potcar_settings=self.user_potcar_settings,
            poscar_comment=self.poscar_comment,
            **self.kwargs,
        )

    def _check_vstd_kpoints(
        self, vasp_std_defect_set: DefectDictSet, warn: bool = True, info: bool = True
    ) -> DefectDictSet | None:
        try:
            kpts = vasp_std_defect_set._kpts  # ``None`` if unknown (e.g. unresolved ``KSPACING``)
            vasp_std = None if kpts is not None and np.prod(kpts) == 1 else vasp_std_defect_set
        except Exception:  # different kpoint generation scheme, not Gamma-only
            vasp_std = vasp_std_defect_set

        if vasp_std is None and (warn or info):
            kspacing = self.user_incar_settings.get("KSPACING")
            current_kpoint_settings = self.user_kpoints_settings or (
                f"KSPACING = {kspacing}"
                if kspacing is not None
                else "default `reciprocal_density = 100` [kpoints/Å⁻³] (see "
                "doped/io/vasp/VASP_sets/VASP_RelaxSet.yaml)"
            )
            info_message = (
                f"With the current kpoint settings ({current_kpoint_settings}), the k-point "
                f"mesh is Γ-only (see docstrings)."
            )
            if warn:
                warnings.warn(
                    f"{info_message} Thus, vasp_std should not be used, and vasp_gam should be used "
                    f"instead."
                )
            else:
                print(info_message)

        return vasp_std

    @property
    def vasp_std(self) -> DefectDictSet | None:
        """
        ``DefectDictSet`` for a VASP defect supercell relaxation using
        ``vasp_std`` (i.e. with a non-Γ-only kpoint mesh). Returns ``None`` and
        a warning if the input kpoint settings correspond to a Γ-only kpoint
        mesh (in which case ``vasp_gam`` should be used).

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` for GGA)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.
        """
        # determine if vasp_std required or only vasp_gam:
        return self._check_vstd_kpoints(self._vasp_std)

    @property
    def _vasp_std(self) -> DefectDictSet:
        return DefectDictSet(
            self.defect_supercell,
            charge_state=self.charge_state,
            user_incar_settings=self.user_incar_settings,
            user_kpoints_settings=self.user_kpoints_settings,
            user_potcar_functional=self.user_potcar_functional,
            user_potcar_settings=self.user_potcar_settings,
            poscar_comment=self.poscar_comment,
            **self.kwargs,
        )

    @property
    def vasp_nkred_std(self) -> DefectDictSet | None:
        """
        ``DefectDictSet`` for a VASP defect supercell relaxation using
        ``vasp_std`` (i.e. with a non-Γ-only kpoint mesh) and ``NKRED(X,Y,Z)``
        ``INCAR`` tag(s) to downsample kpoints for the HF exchange part of
        hybrid DFT calculations, following the doped recommended defect
        calculation workflow (see docs). By default, sets ``NKRED(X,Y,Z)`` to 2
        or 3 in the directions for which the k-point grid is divisible by this
        factor. Returns ``None`` with a warning if the input kpoint settings
        correspond to a Γ-only kpoint mesh (in which case ``vasp_gam`` should
        be used), and ``None`` for GGA calculations (if ``LHFCALC`` is set to
        ``False`` in ``user_incar_settings``, in which case ``vasp_std`` should
        be used).

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.
        """
        if not _is_hybrid(self.user_incar_settings):  # GGA
            return None

        std_defect_set = self.vasp_std  # warns the user if Γ-only

        return self._vasp_nkred_std if std_defect_set is not None else None  # non Γ-only kpoint mesh?

    @property
    def _vasp_nkred_std(self):
        incar_settings = copy.deepcopy(self.user_incar_settings)
        if all("NKRED" not in k for k in incar_settings):  # determine appropriate NKRED, if not user-set
            try:
                kpt_mesh = np.array(self._vasp_std._kpts)
                # NKRED = 2 or 3 if all divisible by 2 or 3, otherwise NKREDX/Y/Z for divisible directions:
                nkred_settings = {}
                for k in [2, 3]:
                    if np.all(kpt_mesh % k == 0):
                        nkred_settings = {"NKRED": k}
                        break
                    nkred_settings.update(
                        {f"NKRED{i}": k for i, n in zip("XYZ", kpt_mesh, strict=True) if n % k == 0}
                    )
                incar_settings.update(nkred_settings)

            except Exception:
                warnings.warn(
                    f"The specified kpoint settings ({self.user_kpoints_settings}) do not give a "
                    f"grid-like k-point mesh and so the appropriate NKRED settings cannot be "
                    f"automatically determined. Either set NKRED manually using `user_incar_settings`, "
                    f"or adjust your k-point settings."
                )
                return None

        return DefectDictSet(
            self.defect_supercell,
            charge_state=self.charge_state,
            user_incar_settings=incar_settings,
            user_kpoints_settings=self.user_kpoints_settings,
            user_potcar_functional=self.user_potcar_functional,
            user_potcar_settings=self.user_potcar_settings,
            poscar_comment=self.poscar_comment,
            **self.kwargs,
        )

    @property
    def vasp_ncl(self) -> DefectDictSet | None:
        """
        ``DefectDictSet`` for a VASP defect supercell single-point calculation
        with spin-orbit coupling (SOC) included (i.e. ``LSORBIT = True``),
        using ``vasp_ncl``. If ``DefectRelaxSet.soc`` is ``False``, then this
        returns ``None``. If the ``soc`` parameter is not set when initializing
        ``DefectRelaxSet``, then this is set to ``True`` for defect supercells
        with a max atomic number (Z) >= 31 (i.e. further down the periodic
        table than Zn), otherwise ``False``.

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.
        """
        if not self.soc:
            return None

        user_incar_settings = self._singlepoint_incar_settings(soc=True)

        return DefectDictSet(
            self.defect_supercell,
            charge_state=self.charge_state,
            user_incar_settings=user_incar_settings,
            user_kpoints_settings=self.user_kpoints_settings,
            user_potcar_functional=self.user_potcar_functional,
            user_potcar_settings=self.user_potcar_settings,
            poscar_comment=self.poscar_comment,
            **self.kwargs,
        )

    def _check_bulk_supercell_and_warn(self):
        if self.bulk_supercell is None:
            warnings.warn(
                "DefectRelaxSet.bulk_supercell is None because a Structure object rather than "
                "DefectEntry was provided (see docstring), and so bulk supercell files cannot "
                "be generated this way. Either provide a DefectEntry or manually copy and edit "
                "the input files from defect calculations to use for the bulk supercell "
                "reference calculation."
            )
            return None

        # without oxidation states, matching the defect supercells, so species-keyed ``INCAR`` settings
        # (i.e. ``MAGMOM``) apply equally to the bulk and defect calculations:
        bulk_supercell = self.bulk_supercell.copy()
        bulk_supercell.remove_oxidation_states()
        return bulk_supercell

    def _singlepoint_incar_settings(self, soc: bool = False) -> dict:
        """
        Returns ``self.user_incar_settings`` with the |SinglePointSet.yaml|
        settings (and ``LSORBIT = True`` if ``soc``) applied, for the
        singlepoint (static) calculations, warning (once) if any user settings
        are overridden.

        The singlepoint ``EDIFF`` is only used if ``EDIFF`` or
        ``EDIFF_PER_ATOM`` are not set in ``user_incar_settings``.
        """
        incar_settings = copy.deepcopy(self.user_incar_settings)
        if "EDIFF" not in incar_settings and incar_settings.get("EDIFF_PER_ATOM") is None:
            incar_settings["EDIFF"] = singlepoint_incar_settings["EDIFF"]  # else user setting used

        forced = {k: v for k, v in singlepoint_incar_settings.items() if k != "EDIFF"}  # no ionic relax
        if soc:
            forced["LSORBIT"] = True  # ISYM already 0
        if overridden := {  # compare to parsed user values (e.g. "0  # ..." -> 0)
            k: v for k, v in forced.items() if _parse_incar_value(k, incar_settings.get(k, v)) != v
        }:
            warn_once(
                "The following user_incar_settings are overridden for the singlepoint (static) "
                "calculations (vasp_ncl and/or bulk): "
                + ", ".join(
                    f"{k} = {incar_settings[k]} -> {'not set' if v is None else v}"
                    for k, v in overridden.items()
                )
            )

        incar_settings.update(forced)
        return incar_settings

    @property
    def bulk_vasp_gam(self) -> DefectDictSet | None:
        """
        ``DefectDictSet`` for a VASP `bulk` Γ-point-only (``vasp_gam``) single-
        point (static) supercell calculation. Often not used, as the bulk
        supercell only needs to be calculated once with the same settings as
        the final defect calculations, which is ``vasp_std`` if we have a non-
        Γ-only final k-point mesh, or ``vasp_ncl`` if SOC effects are being
        included. If the final converged k-point mesh is Γ-only, then this
        ``DefectDictSet`` should be used to calculate the single-point (static)
        bulk supercell reference energy. Can also sometimes be useful for the
        purpose of calculating defect formation energies at early stages of the
        typical ``vasp_gam`` -> ``vasp_nkred_std`` (if hybrid & non-Γ-only
        k-points) -> ``vasp_std`` (if non-Γ-only k-points) -> ``vasp_ncl`` (if
        SOC included) workflow, to obtain rough formation energy estimates and
        flag any potential issues with defect calculations early on.

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.
        """
        if (bulk_supercell := self._check_bulk_supercell_and_warn()) is None:
            return None

        user_incar_settings = self._singlepoint_incar_settings()

        return DefectDictSet(
            bulk_supercell,
            charge_state=0,
            user_incar_settings=user_incar_settings,
            user_kpoints_settings=Kpoints.gamma_automatic(comment="Γ-only KPOINTS from doped"),
            user_potcar_functional=self.user_potcar_functional,
            user_potcar_settings=self.user_potcar_settings,
            poscar_comment=f"{bulk_supercell.formula} -- Bulk",
            **self.kwargs,
        )

    @property
    def bulk_vasp_std(self) -> DefectDictSet | None:
        """
        ``DefectDictSet`` for a single-point (static) `bulk` ``vasp_std``
        supercell calculation. Returns ``None`` and a warning if the input
        kpoint settings correspond to a Γ-only kpoint mesh (in which case
        ``(bulk_)vasp_gam`` should be used).

        The bulk supercell only needs to be calculated once with the same
        settings as the final defect calculations, which is ``vasp_std`` if we
        have a non-Γ-only final k-point mesh, ``vasp_ncl`` if SOC effects are
        being included (in which case :attr:`DefectRelaxSet.bulk_vasp_ncl`
        should be used for the single-point bulk supercell reference
        calculation), or ``vasp_gam`` if the final converged k-point mesh is
        Γ-only (in which case :attr:`DefectRelaxSet.bulk_vasp_gam` should be
        used for the single-point bulk supercell reference calculation). Can
        also sometimes be useful for the purpose of calculating defect
        formation energies at midway stages of the typical ``vasp_gam`` ->
        ``vasp_nkred_std`` (if hybrid & non-Γ-only k-points) -> ``vasp_std``
        (if non-Γ-only k-points) -> ``vasp_ncl`` (if SOC included) workflow, to
        obtain rough formation energy estimates and flag any potential issues
        with defect calculations early on.

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.
        """
        if (bulk_supercell := self._check_bulk_supercell_and_warn()) is None:
            return None

        user_incar_settings = self._singlepoint_incar_settings()

        return self._check_vstd_kpoints(
            DefectDictSet(
                bulk_supercell,
                charge_state=0,
                user_incar_settings=user_incar_settings,
                user_kpoints_settings=self.user_kpoints_settings,
                user_potcar_functional=self.user_potcar_functional,
                user_potcar_settings=self.user_potcar_settings,
                poscar_comment=f"{bulk_supercell.formula} -- Bulk",
                **self.kwargs,
            )
        )

    @property
    def bulk_vasp_nkred_std(self) -> DefectDictSet | None:
        """
        ``DefectDictSet`` for a single-point (static) `bulk` ``vasp_std``
        supercell calculation (i.e. with a non-Γ-only kpoint mesh) and
        ``NKRED(X,Y,Z)`` INCAR tag(s) to downsample kpoints for the HF exchange
        part of the hybrid DFT calculation. By default, sets ``NKRED(X,Y,Z)``
        to 2 or 3 in the directions for which the k-point grid is divisible by
        this factor. Returns ``None`` with a warning if the input kpoint
        settings correspond to a Γ-only kpoint mesh (in which case
        ``(bulk_)vasp_gam`` should be used), and ``None`` for GGA calculations
        (if ``LHFCALC`` is set to ``False`` in ``user_incar_settings``, in
        which case ``(bulk_)vasp_std`` should be used).

        The bulk supercell only needs to be calculated once with the same
        settings as the final defect calculations, which is ``vasp_std`` if we
        have a non-Γ-only final k-point mesh, ``vasp_ncl`` if SOC effects are
        being included (in which case :attr:`DefectRelaxSet.bulk_vasp_ncl`
        should be used for the single-point bulk supercell reference
        calculation), or ``vasp_gam`` if the final converged k-point mesh is
        Γ-only (in which case :attr:`DefectRelaxSet.bulk_vasp_gam` should be
        used for the single-point bulk supercell reference calculation). Can
        also sometimes be useful for the purpose of calculating defect
        formation energies at midway stages of the typical ``vasp_gam`` ->
        ``vasp_nkred_std`` (if hybrid & non-Γ-only k-points) -> ``vasp_std``
        (if non-Γ-only k-points) -> ``vasp_ncl`` (if SOC included) workflow, to
        obtain rough formation energy estimates and flag any potential issues
        with defect calculations early on.

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.
        """
        if (bulk_supercell := self._check_bulk_supercell_and_warn()) is None:
            return None

        if (nkred_defect_dict_set := self.vasp_nkred_std) is None:  # check and get NKRED settings
            return None

        user_incar_settings = self._singlepoint_incar_settings()
        user_incar_settings.update(  # add NKRED settings; from the input settings rather than...
            {k: v for k, v in nkred_defect_dict_set.user_incar_settings.items() if "NKRED" in k}
        )  # ...``.incar``, which requires ``POTCAR``s (to set ``NELECT``) for charged defect supercells

        return DefectDictSet(
            bulk_supercell,
            charge_state=0,
            user_incar_settings=user_incar_settings,
            user_kpoints_settings=self.user_kpoints_settings,
            user_potcar_functional=self.user_potcar_functional,
            user_potcar_settings=self.user_potcar_settings,
            poscar_comment=f"{bulk_supercell.formula} -- Bulk",
            **self.kwargs,
        )

    @property
    def bulk_vasp_ncl(self) -> DefectDictSet | None:
        """
        ``DefectDictSet`` for VASP `bulk` supercell single-point calculations
        with spin-orbit coupling (SOC) included (i.e. ``LSORBIT = True``),
        using ``vasp_ncl``. If ``DefectRelaxSet.soc`` is ``False``, then this
        returns ``None``. If the ``soc`` parameter is not set when initializing
        ``DefectRelaxSet``, then this is set to ``True`` when the defect
        supercell has a max atomic number (Z) >= 31 (i.e. further down the
        periodic table than Zn), otherwise ``False``.

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.
        """
        if (bulk_supercell := self._check_bulk_supercell_and_warn()) is None:
            return None

        if not self.soc:
            return None

        user_incar_settings = self._singlepoint_incar_settings(soc=True)

        return DefectDictSet(
            bulk_supercell,
            charge_state=0,
            user_incar_settings=user_incar_settings,
            user_kpoints_settings=self.user_kpoints_settings,
            user_potcar_functional=self.user_potcar_functional,
            user_potcar_settings=self.user_potcar_settings,
            poscar_comment=f"{bulk_supercell.formula} -- Bulk",
            **self.kwargs,
        )

    def _get_output_path(self, defect_dir: PathLike | None = None, subfolder: PathLike | None = None):
        if defect_dir is None:
            if isinstance(self.defect_entry, Structure):  # no defect name, use unreduced formula & charge
                formula = self.defect_entry.formula.replace(" ", "")
                defect_dir = f"{formula}_{_signed_charge(self.charge_state)}"
            else:
                if self.defect_entry.name is None:
                    self.defect_entry.name = get_defect_name_from_entry(self.defect_entry, relaxed=False)

                defect_dir = self.defect_entry.name

        return f"{defect_dir}/{subfolder}" if subfolder is not None else defect_dir

    def _write_vasp_xxx_files(
        self, defect_dir, subfolder, positions, rattle, vasp_xxx_attribute, **kwargs
    ):
        output_path = self._get_output_path(defect_dir, subfolder)

        stdev, d_min = kwargs.pop("stdev", None), kwargs.pop("d_min", None)  # user-specified, if given
        if rattle and (stdev is None or d_min is None):
            if isinstance(self.defect_entry, Structure):
                trial_structures = [self.defect_entry, self.defect_entry * 2]
            else:
                trial_structures = [
                    self.defect_entry.defect.structure,
                    self.defect_entry.bulk_supercell,
                    self.defect_entry.bulk_supercell * 2,
                ]
            for trial_structure in trial_structures:
                distance_matrix = trial_structure.distance_matrix
                distances = distance_matrix[distance_matrix > 0.8]
                if distances.size > 0:
                    min_distance = distances.min()
                    stdev = 0.1 * min_distance if stdev is None else stdev
                    d_min = 0.8 * min_distance if d_min is None else d_min
                    break

        vasp_xxx_attribute.write_input(
            output_path,
            positions,
            rattle=rattle,
            stdev=stdev,
            d_min=d_min,
            **kwargs,  # kwargs to allow POTCAR testing on GH Actions
        )

        if not str(defect_dir).endswith("_bulk") and isinstance(self.defect_entry, DefectEntry):
            # not a bulk supercell folder, and DefectEntry provenance to write (to the defect folder):
            self.defect_entry.to_json(f"{defect_dir}/{self.defect_entry.name}_DefectEntry.json.gz")

    def _write_bulk_files(self, defect_dir, subfolder, vasp_xxx_attribute, **kwargs):
        """
        Write the bulk supercell input files to
        ``"{formula}_bulk/{subfolder}"``, in the parent folder of
        ``defect_dir``, for the ``bulk=True`` option of the
        ``write_gam``/``write_std``/``write_nkred_std``/``write_ncl`` methods.

        Does nothing if the bulk supercell is unavailable.
        """
        if (bulk_supercell := self._check_bulk_supercell_and_warn()) is None:
            return

        output_path = os.path.dirname(defect_dir) or "."
        self._write_vasp_xxx_files(
            f"{output_path}/{_get_bulk_folder_name(bulk_supercell)}",
            subfolder,
            positions=True,
            rattle=False,
            vasp_xxx_attribute=vasp_xxx_attribute,
            **kwargs,
        )

    @_deprecated_poscar_kwarg
    def write_gam(
        self,
        defect_dir: PathLike | None = None,
        subfolder: PathLike | None = "vasp_gam",
        positions: bool = True,
        rattle: bool = True,
        bulk: bool = False,
        **kwargs,
    ):
        r"""
        Write the input files for VASP Γ-point-only (``vasp_gam``) defect
        supercell relaxation. Typically not recommended for use, as the
        recommended workflow is to perform ``vasp_gam`` calculations using
        |ShakeNBreak| (or other approaches) for defect structure-searching and
        initial relaxations, but should be used if the final, converged
        `k`-point mesh is Γ-point-only. If ``bulk`` is True, the input files
        for a single-point calculation of the bulk supercell are also written
        to ``"{formula}_bulk/{subfolder}"``.

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.

        The |DefectEntry| object is also written to a ``json.gz`` file in
        ``defect_dir`` to aid calculation provenance -- can be reloaded
        directly with ``loadfn()`` from ``monty.serialization``, or
        ``DefectEntry.from_json()``.

        Args:
            defect_dir (PathLike):
                Folder in which to create the ``VASP`` defect calculation
                inputs. Default is to use the |DefectEntry| name (e.g.
                ``"Y_i_C4v_O1.92_+2"`` etc.), from ``self.defect_entry.name``.
                If this attribute is not set, it is automatically generated
                according to the doped convention (using
                ``get_defect_name_from_entry()``).
            subfolder (PathLike):
                Output folder structure is ``<defect_dir>/<subfolder>`` where
                ``subfolder`` = 'vasp_gam' by default. Setting ``subfolder`` to
                ``None`` will write the ``vasp_gam`` input files directly to
                the ``<defect_dir>`` folder, with no subfolders created.
            positions (bool):
                If ``True`` (default), writes the defect ``POSCAR`` to the
                generated folder as well. Typically not recommended, as the
                recommended workflow is to initially perform ``vasp_gam``
                ground-state structure searching using |ShakeNBreak|
                (https://shakenbreak.readthedocs.io) or another approach, then
                continue the ``vasp(_nkred)_std`` relaxations from the
                ground-state structures (e.g. using ``-d vasp_nkred_std`` with
                ``snb-groundstate`` (CLI) or
                ``groundstate_folder="vasp_nkred_std"`` with
                ``write_groundstate_structure`` (Python API)).
                (default: True)
            rattle (bool):
                If writing ``POSCAR`` for a `relaxation` (not single-point),
                apply random displacements to all atomic positions in the
                structure using the |ShakeNBreak| rattling algorithm; i.e. with
                the displacement distances randomly drawn from a Gaussian
                distribution of standard deviation equal to 10% of the bulk
                nearest neighbour distance and using a Monte Carlo algorithm to
                penalise displacements that bring atoms closer than 80% of the
                bulk nearest neighbour distance. ``stdev`` and ``d_min`` can
                also be given as input kwargs. This is intended to partially
                aid location of lower-energy broken-symmetry structures, but is
                far less effective than |ShakeNBreak| or more comprehensive
                energy landscape exploration strategies. Default is ``True``.
            bulk (bool):
                If ``True``, the input files for a single-point calculation of
                the bulk supercell are also written to
                "{formula}_bulk/{subfolder}". (Default: False)
            **kwargs:
                Keyword arguments to pass to ``DefectDictSet.write_input()``,
                such as ``stdev`` and ``d_min`` to control the magnitude of
                ``rattle`` displacements, or ``potcar_spec``.
        """
        if defect_dir is None:
            defect_dir = self._get_output_path()  # handles Structure input & unset DefectEntry.name

        self._write_vasp_xxx_files(
            defect_dir,
            subfolder,
            positions=positions,
            rattle=rattle,
            vasp_xxx_attribute=self.vasp_gam,
            **kwargs,
        )
        if bulk:
            self._write_bulk_files(defect_dir, subfolder, self.bulk_vasp_gam, **kwargs)

    @_deprecated_poscar_kwarg
    def write_std(
        self,
        defect_dir: PathLike | None = None,
        subfolder: PathLike | None = "vasp_std",
        positions: bool = False,
        rattle: bool = True,
        bulk: bool = False,
        **kwargs,
    ):
        r"""
        Write the input files for a VASP defect supercell calculation using
        ``vasp_std`` (i.e. with a non-Γ-only kpoint mesh).

        By default, does not generate ``POSCAR`` (input structure) files, as
        these should be taken from the ``CONTCAR``\s of ``vasp_std``
        relaxations using ``NKRED(X,Y,Z)`` (originally from structure-searching
        relaxations) if using hybrid DFT, or from |ShakeNBreak| calculations
        (via ``snb-groundstate -d vasp_std``) if using GGA, or, if not
        following the recommended structure-searching workflow, from the
        ``CONTCAR``\s of ``vasp_gam`` calculations. If ``POSCAR`` files are
        desired, set ``positions=True``. If ``bulk`` is ``True``, the input
        files for a single-point calculation of the bulk supercell are also
        written to "{formula}_bulk/{subfolder}".

        Returns None and a warning if the input kpoint settings correspond to a
        Γ-only kpoint mesh (in which case ``vasp_gam`` should be used).

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.

        The |DefectEntry| object is also written to a ``json.gz`` file in
        ``defect_dir`` to aid calculation provenance -- can be reloaded
        directly with ``loadfn()`` from ``monty.serialization``, or
        ``DefectEntry.from_json()``.

        Args:
            defect_dir (PathLike):
                Folder in which to create the ``VASP`` defect calculation
                inputs. Default is to use the |DefectEntry| name (e.g.
                ``"Y_i_C4v_O1.92_+2"`` etc.), from ``self.defect_entry.name``.
                If this attribute is not set, it is automatically generated
                according to the doped convention (using
                ``get_defect_name_from_entry()``).
            subfolder (PathLike):
                Output folder structure is ``<defect_dir>/<subfolder>`` where
                ``subfolder`` = 'vasp_std' by default. Setting ``subfolder`` to
                ``None`` will write the ``vasp_std`` input files directly to
                the ``<defect_dir>`` folder, with no subfolders created.
            positions (bool):
                If ``True``, writes the defect ``POSCAR`` to the generated
                folder as well. Typically not recommended, as the recommended
                workflow is to initially perform ``vasp_gam`` ground-state
                structure searching using |ShakeNBreak|
                (https://shakenbreak.readthedocs.io) or another approach, then
                continue the ``vasp(_nkred)_std`` relaxations from the
                ground-state structures (e.g. using ``-d vasp_nkred_std`` with
                ``snb-groundstate`` (CLI) or
                ``groundstate_folder="vasp_nkred_std"`` with
                ``write_groundstate_structure`` (Python API)).
                (default: False)
            rattle (bool):
                If writing ``POSCAR`` for a `relaxation` (not single-point),
                apply random displacements to all atomic positions in the
                structure using the |ShakeNBreak| rattling algorithm; i.e. with
                the displacement distances randomly drawn from a Gaussian
                distribution of standard deviation equal to 10% of the bulk
                nearest neighbour distance and using a Monte Carlo algorithm to
                penalise displacements that bring atoms closer than 80% of the
                bulk nearest neighbour distance. ``stdev`` and ``d_min`` can
                also be given as input kwargs. This is intended to partially
                aid location of lower-energy broken-symmetry structures, but is
                far less effective than |ShakeNBreak| or more comprehensive
                energy landscape exploration strategies. Default is ``True``.
            bulk (bool):
                If ``True``, the input files for a single-point calculation of
                the bulk supercell are also written to
                "{formula}_bulk/{subfolder}". (Default: False)
            **kwargs:
                Keyword arguments to pass to ``DefectDictSet.write_input()``,
                such as ``stdev`` and ``d_min`` to control the magnitude of
                ``rattle`` displacements, or ``potcar_spec``.
        """
        if self.vasp_std is None:  # warns user if vasp_std is None
            return

        if defect_dir is None:
            defect_dir = self._get_output_path()  # handles Structure input & unset DefectEntry.name

        self._write_vasp_xxx_files(
            defect_dir,
            subfolder,
            positions=positions,
            rattle=rattle,
            vasp_xxx_attribute=self.vasp_std,
            **kwargs,
        )
        if bulk:
            self._write_bulk_files(defect_dir, subfolder, self.bulk_vasp_std, **kwargs)

    @_deprecated_poscar_kwarg
    def write_nkred_std(
        self,
        defect_dir: PathLike | None = None,
        subfolder: PathLike | None = "vasp_nkred_std",
        positions: bool = False,
        rattle: bool = True,
        bulk: bool = False,
        **kwargs,
    ):
        r"""
        Write the input files for defect calculations using ``vasp_std`` (i.e.
        with a non-Γ-only kpoint mesh) and ``NKRED(X,Y,Z)`` INCAR tag(s) to
        downsample kpoints for the HF exchange part of hybrid DFT calculations,
        following the doped recommended defect calculation workflow (see docs).
        By default, sets ``NKRED(X,Y,Z)`` to 2 or 3 in the directions for which
        the k-point grid is divisible by this factor.

        By default, does not generate ``POSCAR`` (input structure) files, as
        these should be taken from the ``CONTCAR``\s of structure-searching
        calculations (e.g. via ``snb-groundstate -d vasp_nkred_std``) or, if
        not following the recommended structure-searching workflow, from the
        ``CONTCAR``\s of ``vasp_gam`` calculations. If ``POSCAR`` files are
        desired, set ``positions=True``. If ``bulk`` is ``True``, the input
        files for a single-point calculation of the bulk supercell are also
        written to ``"{formula}_bulk/{subfolder}"``.

        Returns None and a warning if the input kpoint settings correspond to a
        Γ-only kpoint mesh (in which case ``vasp_gam`` should be used) or for
        GGA calculations (if ``LHFCALC`` is set to ``False`` in
        user_incar_settings, in which case ``vasp_std`` should be used).

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.

        The |DefectEntry| object is also written to a ``json.gz`` file in
        ``defect_dir`` to aid calculation provenance -- can be reloaded
        directly with ``loadfn()`` from ``monty.serialization``, or
        ``DefectEntry.from_json()``.

        Args:
            defect_dir (PathLike):
                Folder in which to create the ``VASP`` defect calculation
                inputs. Default is to use the |DefectEntry| name (e.g.
                ``"Y_i_C4v_O1.92_+2"`` etc.), from ``self.defect_entry.name``.
                If this attribute is not set, it is automatically generated
                according to the doped convention (using
                ``get_defect_name_from_entry()``).
            subfolder (PathLike):
                Output folder structure is ``<defect_dir>/<subfolder>`` where
                ``subfolder`` = 'vasp_nkred_std' by default. Setting
                ``subfolder`` to ``None`` will write the ``vasp_nkred_std``
                input files directly to the ``<defect_dir>`` folder, with no
                subfolders created.
            positions (bool):
                If ``True``, writes the defect ``POSCAR`` to the generated
                folder as well. Typically not recommended, as the recommended
                workflow is to initially perform ``vasp_gam`` ground-state
                structure searching using |ShakeNBreak|
                (https://shakenbreak.readthedocs.io) or another approach, then
                continue the ``vasp(_nkred)_std`` relaxations from the
                ground-state structures (e.g. using ``-d vasp_nkred_std`` with
                ``snb-groundstate`` (CLI) or
                ``groundstate_folder="vasp_nkred_std"`` with
                ``write_groundstate_structure`` (Python API)).
                (default: False)
            rattle (bool):
                If writing ``POSCAR`` for a `relaxation` (not single-point),
                apply random displacements to all atomic positions in the
                structure using the |ShakeNBreak| rattling algorithm; i.e. with
                the displacement distances randomly drawn from a Gaussian
                distribution of standard deviation equal to 10% of the bulk
                nearest neighbour distance and using a Monte Carlo algorithm to
                penalise displacements that bring atoms closer than 80% of the
                bulk nearest neighbour distance. ``stdev`` and ``d_min`` can
                also be given as input kwargs. This is intended to partially
                aid location of lower-energy broken-symmetry structures, but is
                far less effective than |ShakeNBreak| or more comprehensive
                energy landscape exploration strategies. Default is ``True``.
            bulk (bool):
                If ``True``, the input files for a single-point calculation of
                the bulk supercell are also written to
                "{formula}_bulk/{subfolder}". (Default: False)
            **kwargs:
                Keyword arguments to pass to ``DefectDictSet.write_input()``,
                such as ``stdev`` and ``d_min`` to control the magnitude of
                ``rattle`` displacements, or ``potcar_spec``.
        """
        if self.vasp_nkred_std is None:  # warn user if vasp_nkred_std is None
            warnings.warn(
                "`LHFCALC` is set to `False` in user_incar_settings, so `vasp_nkred_std` is None (as "
                "NKRED acts to downsample the Fock exchange potential in _hybrid DFT_ calculations), "
                "and so `vasp_std` should be used instead."
            )
            return

        if defect_dir is None:
            defect_dir = self._get_output_path()  # handles Structure input & unset DefectEntry.name

        self._write_vasp_xxx_files(
            defect_dir,
            subfolder,
            positions=positions,
            rattle=rattle,
            vasp_xxx_attribute=self.vasp_nkred_std,
            **kwargs,
        )
        if bulk:
            self._write_bulk_files(defect_dir, subfolder, self.bulk_vasp_nkred_std, **kwargs)

    @_deprecated_poscar_kwarg
    def write_ncl(
        self,
        defect_dir: PathLike | None = None,
        subfolder: PathLike | None = "vasp_ncl",
        positions: bool = False,
        bulk: bool = False,
        **kwargs,
    ):
        r"""
        Write the input files for ``VASP`` defect supercell single-point
        calculations with spin-orbit coupling (SOC) (``LSORBIT = True``)
        included, using ``vasp_ncl``.

        By default, does not generate ``POSCAR`` (input structure) files, as
        these should be taken from the ``CONTCAR``\s of ``vasp_std``
        relaxations (originally from structure-searching relaxations), or
        directly from |ShakeNBreak| calculations (via ``snb-groundstate -d
        vasp_ncl``) if only Γ-point reciprocal space sampling is required. If
        ``POSCAR`` files are desired, set ``positions=True``.

        If ``DefectRelaxSet.soc`` is False, then this returns ``None`` and a
        warning. If the ``soc`` parameter is not set when initializing
        ``DefectRelaxSet``, then it is set to True for systems with a max
        atomic number (Z) >= 31 (i.e. further down the periodic table than Zn),
        otherwise False. If bulk is True, the input files for a single-point
        calculation of the bulk supercell are also written to
        "{formula}_bulk/{subfolder}".

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.

        The |DefectEntry| object is also written to a ``json.gz`` file in
        ``defect_dir`` to aid calculation provenance -- can be reloaded
        directly with ``loadfn()`` from ``monty.serialization``, or
        ``DefectEntry.from_json()``.

        Args:
            defect_dir (PathLike):
                Folder in which to create the ``VASP`` defect calculation
                inputs. Default is to use the |DefectEntry| name (e.g.
                ``"Y_i_C4v_O1.92_+2"`` etc.), from ``self.defect_entry.name``.
                If this attribute is not set, it is automatically generated
                according to the doped convention (using
                ``get_defect_name_from_entry()``).
            subfolder (PathLike):
                Output folder structure is ``<defect_dir>/<subfolder>`` where
                ``subfolder`` = 'vasp_ncl' by default. Setting ``subfolder`` to
                ``None`` will write the ``vasp_ncl`` input files directly to
                the ``<defect_dir>`` folder, with no subfolders created.
            positions (bool):
                If ``True``, writes the defect ``POSCAR`` to the generated
                folder as well. Typically not recommended, as the recommended
                workflow is to initially perform ``vasp_gam`` ground-state
                structure searching (e.g. using |ShakeNBreak|
                (https://shakenbreak.readthedocs.io)), then continue the
                ``vasp(_nkred)_std`` relaxations from the ground-state
                structures (e.g. using ``-d vasp_nkred_std`` with
                ``snb-groundstate`` (CLI) or
                ``groundstate_folder="vasp_nkred_std"`` with
                ``write_groundstate_structure`` (Python API)), first with
                ``NKRED`` if using hybrid DFT, then without, then use the
                ``vasp_std`` ``CONTCAR``\s as the input structures for final
                ``vasp_ncl`` single-point calculations. If ``True``, the
                unperturbed defect structure is written (not rattled). Default
                is ``False``.
            bulk (bool):
                If ``True``, the input files for a single-point calculation of
                the bulk supercell are also written to
                "{formula}_bulk/{subfolder}". (Default: False)
            **kwargs:
                Keyword arguments to pass to ``DefectDictSet.write_input()``,
                such as ``potcar_spec``.
        """
        if self.vasp_ncl is None:
            warnings.warn(
                "DefectRelaxSet.soc is False, so `vasp_ncl` is None (i.e. no `vasp_ncl` input files "
                "have been generated). If SOC calculations are desired, set soc=True when initializing "
                "DefectRelaxSet. Otherwise, use bulk_vasp_std or bulk_vasp_gam instead."
            )
            return

        if defect_dir is None:
            defect_dir = self._get_output_path()  # handles Structure input & unset DefectEntry.name

        self._write_vasp_xxx_files(
            defect_dir,
            subfolder,
            positions=positions,
            rattle=False,  # single-point calculation
            vasp_xxx_attribute=self.vasp_ncl,
            **kwargs,
        )
        if bulk:
            self._write_bulk_files(defect_dir, subfolder, self.bulk_vasp_ncl, **kwargs)

    @_deprecated_poscar_kwarg
    def write_all(
        self,
        defect_dir: PathLike | None = None,
        positions: bool = False,
        rattle: bool = True,
        vasp_gam: bool | None = None,
        bulk: bool | str = False,
        relax_set_json: bool = False,
        **kwargs,
    ):
        r"""
        Write all VASP input files to subfolders in the ``defect_dir`` folder.

        The following subfolders are generated:

        - ``vasp_nkred_std``:
            Defect relaxation with a kpoint mesh and using ``NKRED``. Not
            generated for GGA calculations (if ``LHFCALC`` is set to ``False``
            in ``user_incar_settings``) or if only Γ-point sampling required.
        - ``vasp_std``:
            Defect relaxation with a kpoint mesh, not using ``NKRED``. Not
            generated if only Γ-point sampling required.
        - ``vasp_ncl``:
            Singlepoint (static) energy calculation with SOC included.
            Generated if ``soc=True``. If ``soc`` is not set, then by default
            is only generated when the defect supercell has a max atomic number
            (Z) >= 31 (i.e. further down the periodic table than Zn).

        If ``vasp_gam=True`` (not recommended) or ``self.vasp_std = None``
        (i.e. Γ-only `k`-point sampling converged for the kpoints settings
        used), then also outputs:

        - ``vasp_gam``:
            Γ-point only defect relaxation. Usually not needed if structure
            searching has been performed (e.g. with |ShakeNBreak|)
            (recommended).

        By default, does not generate a ``vasp_gam`` folder unless
        ``self.vasp_std`` is ``None`` (i.e. only Γ-point sampling required for
        this system), as ``vasp_gam`` calculations should be performed with
        defect structure-searching (e.g. with |ShakeNBreak|) and initial
        relaxations. If ``vasp_gam`` files are desired, set ``vasp_gam=True``.

        By default, ``POSCAR`` files are not generated for the
        ``vasp_(nkred_)std`` (and ``vasp_ncl`` if ``self.soc`` is True)
        folders, as these should be taken from structure-searching calculations
        (e.g. ``snb-groundstate -d vasp_nkred_std``) or, if not following the
        recommended structure-searching workflow, from the ``CONTCAR``\s of
        ``vasp_gam`` calculations. If including SOC effects (i.e.
        ``self.soc = True``), then the ``vasp_std`` ``CONTCAR``\s should be
        used as the ``vasp_ncl`` ``POSCAR``\s. If ``POSCAR`` files are desired
        for the ``vasp_(nkred_)std`` (and ``vasp_ncl``) folders, set
        ``positions=True``.

        Input files for the single-point (static) bulk supercell reference
        calculation are also written to ``"{formula}_bulk/{subfolder}"`` if
        ``bulk`` is ``True`` (``False`` by default), where ``subfolder``
        corresponds to the final (highest accuracy) VASP calculation in the
        workflow (i.e. ``vasp_ncl`` if ``self.soc=True``, otherwise
        ``vasp_std`` or ``vasp_gam`` if only Γ-point reciprocal space sampling
        is required). If ``bulk = "all"``, then the input files for all VASP
        calculations in the workflow are written to the bulk supercell folder.

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.

        The |DefectEntry| object is also written to a ``json.gz`` file in
        ``defect_dir`` to aid calculation provenance -- can be reloaded
        directly with ``loadfn()`` from ``monty.serialization``, or
        ``DefectEntry.from_json()``.

        Args:
            defect_dir (PathLike):
                Folder in which to create the ``VASP`` defect calculation
                inputs. Default is to use the |DefectEntry| name (e.g.
                ``"Y_i_C4v_O1.92_+2"`` etc.), from ``self.defect_entry.name``.
                If this attribute is not set, it is automatically generated
                according to the doped convention (using
                ``get_defect_name_from_entry()``).
                Output folder structure is ``<defect_dir>/<subfolder>`` where
                ``subfolder`` is the name of the corresponding VASP program to
                run (e.g. ``vasp_std``).
            positions (bool):
                If ``True``, writes the defect ``POSCAR`` to the generated
                folders as well. Typically not recommended, as the recommended
                workflow is to initially perform ``vasp_gam`` ground-state
                structure searching using |ShakeNBreak|
                (https://shakenbreak.readthedocs.io) or another approach, then
                continue the ``vasp(_nkred)_std`` relaxations from the
                ground-state structures (e.g. using ``-d vasp_nkred_std`` with
                ``snb-groundstate`` (CLI) or
                ``groundstate_folder="vasp_nkred_std"`` with
                ``write_groundstate_structure`` (Python API)), first with
                ``NKRED`` if using hybrid DFT, then without ``NKRED``.
                (default: False)
            rattle (bool):
                If writing ``POSCAR``\s for `relaxations` (i.e. not for the
                ``vasp_ncl`` single-point calculations), apply random
                displacements to all atomic positions in the structures using
                the |ShakeNBreak| rattling algorithm; i.e. with the
                displacement distances randomly drawn from a Gaussian
                distribution of standard deviation equal to 10% of the bulk
                nearest neighbour distance and using a Monte Carlo algorithm to
                penalise displacements that bring atoms closer than 80% of the
                bulk nearest neighbour distance. ``stdev`` and ``d_min`` can
                also be given as input kwargs. This is intended to partially
                aid location of lower-energy broken-symmetry structures, but is
                far less effective than |ShakeNBreak| or more comprehensive
                energy landscape exploration strategies. Default is ``True``.
            vasp_gam (bool | None):
                If ``True``, writes the ``vasp_gam`` input files, with defect
                ``POSCAR``. Not recommended, as the recommended workflow is to
                initially perform ``vasp_gam`` ground-state structure searching
                (e.g. using |ShakeNBreak|; https://shakenbreak.readthedocs.io),
                then continue the ``vasp_std`` relaxations from the
                ground-state structures. Default is ``None``, where
                ``vasp_gam`` folders are written if ``self.vasp_std`` is
                ``None`` (i.e. only Γ-point reciprocal space sampling is
                required).
            bulk (bool, str):
                If ``True``, the input files for a single-point calculation of
                the bulk supercell are also written to
                ``"{formula}_bulk/{subfolder}"``, where ``subfolder``
                corresponds to the final (highest accuracy) ``VASP``
                calculation in the workflow (i.e. ``vasp_ncl`` if
                ``self.soc=True``, otherwise ``vasp_std`` or ``vasp_gam`` if
                only Γ-point reciprocal space sampling is required). If
                ``bulk = "all"`` then the input files for all ``VASP``
                calculations in the workflow (``vasp_gam``, ``vasp_nkred_std``,
                ``vasp_std``, ``vasp_ncl`` (if applicable)) are written to the
                bulk supercell folder. Default is ``False``.
            relax_set_json (bool):
                If ``True``, the ``DefectRelaxSet`` object is also written to a
                ``{defect name}_DefectRelaxSet.json.gz`` file in the defect
                folder, for calculation provenance (reloadable with
                ``DefectRelaxSet.from_json()``). Default is ``False``.
            **kwargs:
                Keyword arguments to pass to ``DefectDictSet.write_input()``,
                such as ``stdev`` and ``d_min`` to control the magnitude of
                ``rattle`` displacements, or ``potcar_spec``.
        """
        # check `bulk` input:
        bulk_vasp = []
        if bulk and isinstance(bulk, str) and bulk.lower() == "all":
            bulk_vasp = ["vasp_gam", "vasp_nkred_std", "vasp_std", "vasp_ncl"]
        elif bulk and not isinstance(bulk, str) and bulk is not True:
            raise ValueError("Unrecognised input for `bulk` argument. Must be True, False, or 'all'.")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if bulk is True:
                # get top-level VASP (ncl > std > gam): first self.vasp_xxx attribute that isn't None:
                top_vasp = next(  # top boy
                    (
                        vasp
                        for vasp in ["vasp_ncl", "vasp_std", "vasp_gam"]
                        if getattr(self, vasp) is not None
                    ),
                    None,
                )
                if top_vasp is None:  # should basically never happen
                    raise ValueError("No VASP input files to generate for the bulk supercell.")

                bulk_vasp = [top_vasp]

            if vasp_gam or (self.vasp_std is None and vasp_gam is None):
                self.write_gam(  # if vasp_std is None and vasp_gam not set to ``False``, write vasp_gam
                    defect_dir=defect_dir,
                    bulk=any("vasp_gam" in vasp_type for vasp_type in bulk_vasp),
                    positions=positions or vasp_gam is True,  # unperturbed positions
                    rattle=rattle,
                    # only if `vasp_gam` explicitly set to True
                    **kwargs,
                )

            if self.vasp_std is not None:  # k-point mesh
                self.write_std(
                    defect_dir=defect_dir,
                    positions=positions,
                    rattle=rattle,
                    bulk=any("vasp_std" in vasp_type for vasp_type in bulk_vasp),
                    **kwargs,
                )

            if self.vasp_nkred_std is not None:  # k-point mesh and not GGA
                self.write_nkred_std(
                    defect_dir=defect_dir,
                    positions=positions,
                    rattle=rattle,
                    bulk=any("vasp_nkred_std" in vasp_type for vasp_type in bulk_vasp),
                    **kwargs,
                )

        if self.soc:  # SOC
            self.write_ncl(  # (single-point, so never rattled)
                defect_dir=defect_dir,
                positions=positions,
                bulk=any("vasp_ncl" in vasp_type for vasp_type in bulk_vasp),
                **kwargs,
            )

        if relax_set_json:  # write this ``DefectRelaxSet`` to json in the defect folder, for provenance
            name = self._get_output_path()  # defect name, or formula & charge for ``Structure`` input
            defect_dir = self._get_output_path(defect_dir)
            # folder already created by the ``write_...()`` calls above, unless none were written (i.e.
            # Γ-only with ``soc=False`` and ``vasp_gam=False``):
            os.makedirs(defect_dir, exist_ok=True)
            self.to_json(f"{defect_dir}/{name}_DefectRelaxSet.json.gz")

    def to_json(self, filename: PathLike | None = None):
        """
        Save the ``DefectRelaxSet`` object to a json file, which can be
        reloaded with ``DefectRelaxSet.from_json()`` (or ``loadfn()`` from
        ``monty.serialization``).

        Note that file extensions with ".gz" will be automatically compressed
        (recommended to save space)!

        Args:
            filename (PathLike):
                Filename to save ``json`` file as. If ``None``, set as
                ``{defect name}_DefectRelaxSet.json.gz``.
        """
        dumpfn(self, filename or f"{self._get_output_path()}_DefectRelaxSet.json.gz")

    @classmethod
    def from_json(cls, filename: PathLike) -> "DefectRelaxSet":
        """
        Load a ``DefectRelaxSet`` object from a ``json(.gz)`` file.

        Args:
            filename (PathLike):
                Filename of json file to load a ``DefectRelaxSet`` object from.

        Returns:
            ``DefectRelaxSet`` object
        """
        return loadfn(filename)

    def __repr__(self):
        """
        Returns a string representation of the ``DefectRelaxSet`` object.
        """
        supercell = self.bulk_supercell if self.bulk_supercell is not None else self.defect_supercell
        formula = supercell.composition.get_reduced_formula_and_factor(iupac_ordering=True)[0]
        properties, methods = _doped_obj_properties_methods(self)
        return (
            f"doped DefectRelaxSet for bulk composition {formula}, and defect entry "
            f"{getattr(self.defect_entry, 'name', self.defect_supercell.formula)}. "
            f"Available attributes:\n{properties}\n\n"
            f"Available methods:\n{methods}"
        )


class DefectsSet(DefectsSetBase):
    """
    Class for generating input files for ``VASP`` defect calculations for a set
    of ``doped``/``pymatgen`` |DefectEntry| objects.
    """

    _input_set_name = "DefectRelaxSet"

    def __init__(
        self,
        defect_entries: DefectsGenerator | dict[str, DefectEntry] | list[DefectEntry] | DefectEntry,
        soc: bool | None = None,
        user_incar_settings: dict | None = None,
        user_kpoints_settings: dict | Kpoints | None = None,
        user_potcar_functional: str = "PBE",
        user_potcar_settings: dict | None = None,
        **kwargs,  # to allow POTCAR testing on GH Actions
    ):
        r"""
        Creates a dictionary of: ``{defect name: DefectRelaxSet}``.

        ``DefectRelaxSet`` has the attributes:

        - ``DefectRelaxSet.vasp_gam``:
            ``DefectDictSet`` for Gamma-point only relaxation. Usually not
            needed if structure searching (e.g. |ShakeNBreak|) has been
            performed (recommended), unless only Γ-point `k`-point sampling is
            required (converged) for your system, and no ``vasp_std``
            calculations with multiple `k`-points are required (determined from
            kpoint settings).
        - ``DefectRelaxSet.vasp_nkred_std``:
            ``DefectDictSet`` for relaxation with a kpoint mesh and using
            ``NKRED``. Not generated for GGA calculations (if ``LHFCALC`` is
            set to ``False`` in ``user_incar_settings``) or if only Gamma
            `k`-point sampling is required.
        - ``DefectRelaxSet.vasp_std``:
            ``DefectDictSet`` for relaxation with a kpoint mesh, not using
            ``NKRED``. Not generated if only Gamma kpoint sampling is required.
        - ``DefectRelaxSet.vasp_ncl``:
            ``DefectDictSet`` for single-point (static) energy calculation with
            SOC included. Generated if ``soc=True``. If ``soc`` is not set,
            then by default is only generated when the max atomic number (Z)
            over all defect supercells is >= 31 (i.e. further down the periodic
            table than Zn).

        where ``DefectDictSet`` is an extension of ``pymatgen``'s
        |VaspInputSet| class for defect calculations, with
        :attr:`DefectDictSet.incar`, :attr:`DopedDictSet.poscar`,
        :attr:`DopedDictSet.kpoints` and :attr:`DopedDictSet.potcar` attributes
        for the corresponding VASP defect calculations (see docstring). Also
        creates the corresponding ``bulk_vasp_...`` attributes for single-point
        (static) energy calculations of the bulk (pristine, defect-free)
        supercell. This needs to be calculated once with the same settings as
        the final defect calculations, for the later calculation of defect
        formation energies.

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.

        Args:
            defect_entries (|DefectsGenerator|, dict/list of |DefectEntry|\s, or |DefectEntry|):
                Either a |DefectsGenerator| object, or a dictionary/list of
                |DefectEntry|\s, or a single |DefectEntry| object, for
                which to generate VASP input files.
                If a |DefectsGenerator| object or a dictionary (->
                ``{defect name: DefectEntry}``), the defect folder names
                will be set equal to ``defect name``. If a list or single
                |DefectEntry| object is provided, the defect folder names
                will be set equal to ``DefectEntry.name`` if the ``name``
                attribute is set, otherwise generated according to the
                ``doped`` convention (see ``doped.generation``).
                Defect charge states are taken from
                ``DefectEntry.charge_state``.
            soc (bool):
                Whether to generate the :attr:`DefectRelaxSet.vasp_ncl`
                ``DefectDictSet`` attribute for spin-orbit coupling
                single-point (static) energy calculations. If not set, then by
                default is set to ``True`` if the max atomic number (Z) over
                all defect supercells is >= 31 (i.e. further down the periodic
                table than Zn).
            user_incar_settings (dict):
                Dictionary of user ``INCAR`` settings (AEXX, NCORE etc.) to
                override default settings. Highly recommended to look at output
                ``INCAR``\s or |RelaxSet.yaml|, |DefectSet.yaml| and
                |HSESet.yaml| (applied by default, unless ``LHFCALC = False``),
                to see what the default ``INCAR`` settings are. Note that any
                flags which aren't numbers or ``True/False`` need to be input
                as strings with quotation marks (e.g. ``{"ALGO": "All"}``).
                ``MAGMOM`` keys should be element symbols (e.g. ``{"Fe": 5}``).
                Also used for the singlepoint (``vasp_ncl``/bulk) calculations,
                bar the |SinglePointSet.yaml| and ``LSORBIT`` tags, while
                ``NUPDOWN`` is reset to 0/1 for supercells where its parity
                mismatches ``NELECT`` (with warnings). Default is ``None``.
            user_kpoints_settings (dict or Kpoints):
                Dictionary of user ``KPOINTS`` settings (in ``pymatgen``
                |VaspInputSet| format) e.g., ``{"reciprocal_density": 123}``,
                or a ``Kpoints`` object, to use for the ``vasp_std``,
                ``vasp_nkred_std`` and ``vasp_ncl`` ``DefectDictSet``\s (Γ-only
                for ``vasp_gam``). Default is Gamma-centred,
                ``reciprocal_density = 100`` [kpoints/Å⁻³], or ``KSPACING`` if
                set in ``user_incar_settings`` (with no ``KPOINTS`` files then
                written).
            user_potcar_functional (str):
                ``POTCAR`` functional to use. Default is ``"PBE"``, which uses
                whichever ``PBE`` ``POTCAR`` library is installed, resolved
                newest-first (``PBE_64`` -> ``PBE_54`` -> ``PBE_52`` ->
                ``PBE``); if a specific library is requested but unavailable,
                the others are tried in this same order.
            user_potcar_settings (dict):
                Override the default ``POTCAR``\s, e.g. ``{"Li": "Li_sv"}``.
                See |PotcarSet.yaml| for the default ``POTCAR`` set.
            **kwargs: Additional kwargs to pass to each ``DefectRelaxSet()``.

        Key Attributes:
            defect_sets (dict):
                Dictionary of ``{defect name: DefectRelaxSet}``.
            defect_entries (dict):
                Dictionary of ``{defect name: DefectEntry}`` for the input
                defect species, for which to generate ``VASP`` input files.
            bulk_vasp_gam (DefectDictSet):
                ``DefectDictSet`` for a `bulk` Γ-point-only single-point
                (static) supercell calculation. Often not used, as the bulk
                supercell only needs to be calculated once with the same
                settings as the final defect calculations, which may be with
                ``vasp_std`` or ``vasp_ncl``.
            bulk_vasp_nkred_std (DefectDictSet):
                ``DefectDictSet`` for a single-point (static) `bulk`
                ``vasp_std`` supercell calculation (i.e. with a non-Γ-only
                kpoint mesh) and ``NKRED(X,Y,Z)`` ``INCAR`` tag(s) to
                downsample kpoints for the HF exchange part of the hybrid DFT
                calculation. Not generated for GGA calculations (if ``LHFCALC``
                is set to ``False`` in ``user_incar_settings``) or if only
                Gamma kpoint sampling is required.
            bulk_vasp_std (DefectDictSet):
                ``DefectDictSet`` for a single-point (static) `bulk`
                ``vasp_std`` supercell calculation with a non-Γ-only kpoint
                mesh, not using ``NKRED``. Not generated if only Gamma kpoint
                sampling is required.
            bulk_vasp_ncl (DefectDictSet):
                ``DefectDictSet`` for single-point (static) energy calculation
                of the `bulk` supercell with SOC included. Generated if
                ``soc=True``. If ``soc`` is not set, then by default is only
                generated if the max atomic number (Z) over all defect
                supercells is >= 31 (i.e. further down the periodic table than
                Zn).
            bulk_supercell (|Structure|):
                Supercell structure of the bulk (pristine) material.
            json_obj (dict | |DefectsGenerator|):
                Either the |DefectsGenerator| object if input
                ``defect_entries`` is a |DefectsGenerator| object, otherwise
                the ``defect_entries`` dictionary. Used in place of
                ``defect_entries`` when serialising (``as_dict()`` /
                ``to_json()``), so that defect generation provenance is
                retained where possible.
            json_name (PathLike):
                Default filename for saving this |DefectsSet| to ``JSON`` (i.e.
                ``{Chemical Formula}_DefectsSet.json.gz``), used by
                ``to_json()`` and ``write_files()``.

            Input parameters are also set as attributes.
        """
        self.user_incar_settings = user_incar_settings
        self.user_kpoints_settings = user_kpoints_settings
        self.user_potcar_functional = user_potcar_functional
        self.user_potcar_settings = user_potcar_settings
        self._input_soc = soc
        super().__init__(defect_entries, **kwargs)  # format entries & build ``DefectRelaxSet``s

        # set bulk vasp attributes:
        defect_relax_set = list(self.defect_sets.values())[-1]
        self.bulk_supercell = defect_relax_set.bulk_supercell
        self.bulk_vasp_gam = defect_relax_set.bulk_vasp_gam
        with warnings.catch_warnings():  # ignore vasp_std kpoints warnings if vasp_gam only here
            warnings.filterwarnings("ignore", "With the current")
            self.bulk_vasp_nkred_std = defect_relax_set.bulk_vasp_nkred_std
            self.bulk_vasp_std = defect_relax_set.bulk_vasp_std
            if self.bulk_vasp_std is None:  # print one info message about this
                defect_relax_set._check_vstd_kpoints(defect_relax_set._vasp_std, warn=False, info=True)

        self.bulk_vasp_ncl = defect_relax_set.bulk_vasp_ncl

    def _setup(self):
        """
        Determine whether SOC (``vasp_ncl``) input sets should be generated, if
        ``soc`` was not explicitly set.
        """
        if self._input_soc is not None:
            self.soc = self._input_soc
            return

        def _get_atomic_numbers(defect_entry):
            # use defect supercell rather than defect.defect_structure because could be e.g. a
            # vacancy in a 2-atom primitive structure where the atom being removed is the heavy
            # (Z>=31) one
            defect_supercell = _get_defect_supercell(defect_entry)
            if defect_supercell is not None:
                return defect_supercell.atomic_numbers

            raise ValueError(
                "Defect supercell needs to be defined in the DefectEntry attributes, but both "
                "DefectEntry.defect_supercell and DefectEntry.sc_entry.structure are None!"
            )

        max_atomic_num = np.max(
            [np.max(_get_atomic_numbers(defect_entry)) for defect_entry in self.defect_entries.values()]
        )
        self.soc = max_atomic_num >= 31

    def _defect_input_set(self, defect_entry: DefectEntry) -> DefectRelaxSet:
        """
        Build the ``DefectRelaxSet`` for a single defect entry.
        """
        return DefectRelaxSet(
            defect_entry=defect_entry,
            charge_state=defect_entry.charge_state,
            soc=self.soc,
            user_incar_settings=self.user_incar_settings,
            user_kpoints_settings=self.user_kpoints_settings,
            user_potcar_functional=self.user_potcar_functional,
            user_potcar_settings=self.user_potcar_settings,
            **self.kwargs,
        )

    @staticmethod
    def _write_defect(args):
        defect_species, defect_relax_set, output_path, bulk, write_kwargs = args
        kwargs = dict(write_kwargs)
        defect_relax_set.write_all(
            defect_dir=os.path.join(output_path, defect_species),
            positions=kwargs.pop("positions", False),
            rattle=kwargs.pop("rattle", True),
            vasp_gam=kwargs.pop("vasp_gam", None),
            bulk=bulk,
            relax_set_json=kwargs.pop("relax_set_json", False),
            **kwargs,
        )

    def _defect_sets_to_write(self, write_kwargs: dict) -> dict:
        r"""
        Get the ``DefectRelaxSet``\s to write in :meth:`write_files`.

        If ``POTCAR``\s are not set up, the ``INCAR``\s for charged defects
        cannot be written (``NELECT`` cannot be determined), so these are skipped
        (with a warning), unless ``positions = True`` in which case only their
        ``POSCAR`` and ``KPOINTS`` files are written.
        """
        defect_sets = self.defect_sets
        positions = write_kwargs.get("positions", False)
        if not any("VASP_PSP_DIR" in i for i in SETTINGS) and (  # no `NELECT` for charged defects
            charged := [name for name, drs in defect_sets.items() if drs.charge_state != 0]
        ):
            if not positions:
                defect_sets = {k: v for k, v in defect_sets.items() if k not in charged}
                if not defect_sets:  # only charged defects, so nothing writable
                    raise ValueError(
                        f"{_potcar_setup_warning}, so no input files will be generated (all defects in "
                        f"this `DefectsSet` are charged). Set `positions=True` to write their `POSCAR` "
                        f"and `KPOINTS` files."
                    )

            warnings.warn(
                f"{_potcar_setup_warning}, so the `INCAR`s for the {len(charged)} charged defects "
                + (
                    "cannot be written; only `POSCAR` and `KPOINTS` files will be generated for these "
                    "folders."
                    if positions
                    else "cannot be written; these folders will be skipped (set `positions=True` to write "
                    "their `POSCAR` and `KPOINTS` files)."
                )
            )

        return defect_sets

    @_deprecated_poscar_kwarg
    def write_files(  # type: ignore[override]  # deliberately extends the base signature
        self,
        output_path: PathLike = ".",
        positions: bool = False,
        rattle: bool = True,
        vasp_gam: bool | None = None,
        bulk: bool | str = True,
        processes: int | None = None,
        relax_set_json: bool = False,
        **kwargs,
    ):
        r"""
        Write VASP input files to folders for all defects in
        ``self.defect_entries``. Folder names are set to the key of the
        DefectRelaxSet in ``self.defect_sets`` (same as self.defect_entries
        keys, see |DefectsSet| docstring).

        For each defect folder, the following subfolders are generated:

        - ``vasp_nkred_std``:
            Defect relaxation with a kpoint mesh and using ``NKRED``. Not
            generated for GGA calculations (if ``LHFCALC`` is set to ``False``
            in ``user_incar_settings``) or if only Γ-point sampling required.
        - ``vasp_std``:
            Defect relaxation with a kpoint mesh, not using ``NKRED``. Not
            generated if only Γ-point sampling required.
        - ``vasp_ncl``:
            Singlepoint (static) energy calculation with SOC included.
            Generated if ``soc=True``. If ``soc`` is not set, then by default
            is only generated if the max atomic number (Z) over all defect
            supercells is >= 31 (i.e. further down the periodic table than Zn).

        If ``vasp_gam=True`` (not recommended) or ``self.vasp_std = None``
        (i.e. Γ-only `k`-point sampling converged for the kpoints settings
        used), then also outputs:

        - ``vasp_gam``:
            Γ-point only defect relaxation. Usually not needed if structure
            searching has been performed (e.g. with |ShakeNBreak|)
            (recommended).

        By default, does not generate a ``vasp_gam`` folder unless
        :attr:`DefectRelaxSet.vasp_std` is ``None`` (i.e. only Γ-point sampling
        required for this system), as ``vasp_gam`` calculations should be
        performed with defect structure-searching (e.g. with |ShakeNBreak|) and
        initial relaxations. If ``vasp_gam`` files are desired, set
        ``vasp_gam=True``.

        By default, ``POSCAR`` files are not generated for the
        ``vasp_(nkred_)std`` (and ``vasp_ncl`` if ``self.soc`` is ``True``)
        folders, as these should be taken from structure-searching calculations
        (e.g. ``snb-groundstate -d vasp_nkred_std``) or, if not following the
        recommended structure-searching workflow, from the ``CONTCAR``\s of
        ``vasp_gam`` calculations. If including SOC effects (i.e.
        ``self.soc = True``), then the ``vasp_std`` ``CONTCAR``\s should be
        used as the ``vasp_ncl`` ``POSCAR``\s. If ``POSCAR`` files are desired
        for the ``vasp_(nkred_)std`` (and ``vasp_ncl``) folders, set
        ``positions=True``.

        Input files for the single-point (static) bulk supercell reference
        calculation are also written to ``"{formula}_bulk/{subfolder}"`` if
        ``bulk`` is ``True`` (default), where ``subfolder`` corresponds to the
        final (highest accuracy) VASP calculation in the workflow (i.e.
        ``vasp_ncl`` if ``self.soc=True``, otherwise ``vasp_std`` or
        ``vasp_gam`` if only Γ-point reciprocal space sampling is required). If
        ``bulk = "all"``, then the input files for all VASP calculations
        (gam/std/ncl) are written to the bulk supercell folder, or if
        ``bulk = False``, then no bulk folder is created.

        The |DefectEntry| objects are also written to ``json.gz`` files in the
        defect folders, as well as this |DefectsSet| object itself to a
        ``{Chemical Formula}_DefectsSet.json.gz`` file in the top folder, to
        aid calculation provenance -- these can be reloaded directly with
        ``loadfn()`` from ``monty.serialization``, or individually with
        ``DefectsSet.from_json()``/``DefectEntry.from_json()``.

        See |RelaxSet.yaml|, |DefectSet.yaml| and |HSESet.yaml| (hybrid DFT by
        default; set ``LHFCALC = False`` in ``user_incar_settings`` otherwise)
        for the default ``INCAR`` and ``KPOINTS`` settings,
        |SinglePointSet.yaml| for the single-point (static) calculation
        overrides, and |PotcarSet.yaml| for the default ``POTCAR`` settings.
        **These are reasonable defaults that roughly match the typical values
        needed for accurate defect calculations, but usually will need to be
        modified for your specific system, such as converged ENCUT and KPOINTS,
        and NCORE / KPAR matching your HPC setup.**

        Note that any changes to the default ``INCAR``/``POTCAR`` settings
        should be consistent with those used for all defect and competing phase
        (chemical potential) calculations -- this will be automatically checked
        upon defect & competing phases parsing in ``doped``.

        Args:
            output_path (PathLike):
                Folder in which to create the VASP defect calculation folders.
                Default is the current directory ("."). Output folder structure
                is ``<output_path>/<defect name>/<subfolder>`` where
                ``defect name`` is the key of the DefectRelaxSet in
                ``self.defect_sets`` (same as ``self.defect_entries`` keys, see
                |DefectsSet| docstring) and ``subfolder`` is the name of the
                corresponding VASP program to run (e.g. ``vasp_std``).
            positions (bool):
                If ``True``, writes the defect ``POSCAR`` to the generated
                folders as well. Typically not recommended, as the recommended
                workflow is to initially perform ``vasp_gam`` ground-state
                structure searching using |ShakeNBreak|
                (https://shakenbreak.readthedocs.io) or another approach, then
                continue the ``vasp(_nkred)_std`` relaxations from the
                ground-state structures (e.g. using ``-d vasp_nkred_std`` with
                ``snb-groundstate`` (CLI) or
                ``groundstate_folder="vasp_nkred_std"`` with
                ``write_groundstate_structure`` (Python API)), first with
                ``NKRED`` if using hybrid DFT, then without ``NKRED``.
                (default: False)
            rattle (bool):
                If writing ``POSCAR``\s for `relaxations` (i.e. not for the
                ``vasp_ncl`` single-point calculations), apply random
                displacements to all atomic positions in the structures using
                the |ShakeNBreak| rattling algorithm; i.e. with the
                displacement distances randomly drawn from a Gaussian
                distribution of standard deviation equal to 10% of the bulk
                nearest neighbour distance and using a Monte Carlo algorithm to
                penalise displacements that bring atoms closer than 80% of the
                bulk nearest neighbour distance. ``stdev`` and ``d_min`` can
                also be given as input kwargs. This is intended to partially
                aid location of lower-energy broken-symmetry structures, but is
                far less effective than |ShakeNBreak| or more comprehensive
                energy landscape exploration strategies. Default is ``True``.
            vasp_gam (bool | None):
                If ``True``, writes the ``vasp_gam`` input files, with defect
                ``POSCAR``\s. Not recommended, as the recommended workflow is
                to initially perform ``vasp_gam`` ground-state structure
                searching (e.g. using |ShakeNBreak|;
                https://shakenbreak.readthedocs.io), then continue the
                ``vasp_std`` relaxations from the ground-state structures.
                Default is ``None``, where ``vasp_gam`` folders are written if
                ``self.vasp_std`` is ``None`` (i.e. only Γ-point reciprocal
                space sampling is required).
            bulk (bool, str):
                If ``True``, the input files for a single-point calculation of
                the bulk supercell are also written to
                ``"{formula}_bulk/{subfolder}"``, where ``subfolder``
                corresponds to the final (highest accuracy) ``VASP``
                calculation in the workflow (i.e. ``vasp_ncl`` if
                ``self.soc=True``, otherwise ``vasp_std`` or ``vasp_gam`` if
                only Γ-point reciprocal space sampling is required). If
                ``bulk = "all"`` then the input files for all ``VASP``
                calculations in the workflow (``vasp_gam``, ``vasp_nkred_std``,
                ``vasp_std``, ``vasp_ncl`` (if applicable)) are written to the
                bulk supercell folder.
                (Default: True)
            processes (int):
                Number of processes to use for ``multiprocessing`` for file
                writing. If ``None`` (default), then is dynamically set to the
                optimal value for the number of folders to write.
                (Default: None)
            relax_set_json (bool):
                If ``True``, the ``DefectRelaxSet`` object for each defect is
                also written to a ``{defect name}_DefectRelaxSet.json.gz`` file
                in its defect folder, for calculation provenance (reloadable
                with ``DefectRelaxSet.from_json()``). Default is ``False``.
            **kwargs:
                Keyword arguments to pass to ``DefectDictSet.write_input()``,
                such as ``stdev`` and ``d_min`` to control the magnitude of
                ``rattle`` displacements, or ``potcar_spec``.
        """
        super().write_files(
            output_path=output_path,
            bulk=bulk,
            processes=processes,
            positions=positions,
            rattle=rattle,
            vasp_gam=vasp_gam,
            relax_set_json=relax_set_json,
            **kwargs,
        )

    def __setitem__(self, key, value):
        """
        Set the value of a specific key (defect name) in the ``defect_sets``
        dictionary.

        Note that other |DefectsSet| attributes, like ``self.soc`` (whether to
        perform SOC calculations) and ``self.bulk_vasp...`` are not changed.
        """
        # check the input, must be a ``DefectRelaxSet`` object:
        if not isinstance(value, DefectRelaxSet):
            raise TypeError(f"Value must be a DefectRelaxSet object, not {type(value).__name__}")

        # check it has the same bulk supercell, and warn if not:
        if value.bulk_supercell != self.bulk_supercell:
            warnings.warn(
                "Note that the bulk supercell of the input DefectRelaxSet differs from that of the "
                "DefectsSet. This could lead to inaccuracies in parsing/predictions if the bulk "
                "supercells are not the same!\n"
                f"DefectRelaxSet bulk supercell:\n{value.bulk_supercell}\n"
                f"DefectsSet bulk supercell:\n{self.bulk_supercell}"
            )

        self.defect_sets[key] = value


# TODO: (Likely with IO refactor); should rename similar to chemical_potentials.py, as "pre-relax", "relax"
#  and "singlepoint" or similar, rather than "vasp_gam", "vasp_std" etc, to be code agnostic


# ---------------------------------------------------------------------------------------------------- #
# Competing phase (bulk crystal) calculation inputs, for chemical potential analysis.
# These functions are part of the ``doped.io`` input-generation backend protocol, and are dispatched to
# by the corresponding :class:`~doped.chemical_potentials.CompetingPhases` methods.
# ---------------------------------------------------------------------------------------------------- #


def get_kpoint_convergence_sets(
    competing_phases: "CompetingPhases",
    kpoints_metals: tuple[float, float, float] = (40.0, 1000.0, 5.0),
    kpoints_nonmetals: tuple[float, float, float] = (5.0, 120.0, 5.0),
    user_incar_settings: dict | None = None,
    user_potcar_functional: str = "PBE",
    user_potcar_settings: dict | None = None,
    extrinsic_only: bool = False,
    output_path: PathLike = "CompetingPhases",
) -> dict[str, DopedDictSet]:
    r"""
    Generates a dictionary of ``DopedDictSet``\s (subclasses of
    :class:`~pymatgen.io.vasp.sets.VaspInputSet`) for k-point convergence
    testing of competing phases, using GGA DFT by default.

    Automatically sets the smearing method (``ISMEAR`` ``INCAR`` tag in
    ``VASP``) to 2 (Methfessel-Paxton)(if metallic) or 0 (Gaussian) if not,
    matching the geometry relaxation (:meth:`get_relaxation_sets`)
    defaults. Note that the `final` single-point calculations
    (:meth:`get_singlepoint_sets`) use tetrahedron smearing by default
    (``ISMEAR = -5`` in ``VASP``), which typically converges at lower
    `k`-point densities (particularly for metals). Thus for phases
    requiring high `k`-point densities (e.g. metals), which can become very
    computationally expensive with e.g. hybrid DFT and/or non-collinear
    magnetisation / spin-orbit coupling (removing spin-rotational
    `k`-point symmetries), it can be worth also running their `k`-point
    convergence tests with tetrahedron smearing (e.g.
    ``user_incar_settings={"ISMEAR": -5}`` with ``VASP``)  to determine if
    reduced `k`-point densities are sufficiently converged for their
    single-point calculations (tetrahedron smearing is non-variational for
    metals, and so cannot be used with geometry relaxations). ``ISMEAR`` is
    automatically reverted to 2 (if metallic) or 0 (otherwise) when there
    are too few `k`-points (<4) for the tetrahedron method.
    One can typically also use down-sampling in the Fock exchange `q`-point
    grid (i.e. ``NKRED`` in ``VASP``) for phases requiring high `k`-point
    densities, to further reduce computational costs without significant
    loss of accuracy; see |Competing Phases Tips|.

    Args:
        competing_phases (CompetingPhases):
            The :class:`~doped.chemical_potentials.CompetingPhases` object
            whose entries to generate calculation inputs for.
        kpoints_metals (tuple[float, float, float]):
            Kpoint density per inverse volume (kpoints/Å⁻³) to be tested
            for metallic entries (those with zero band gap), as a
            ``(min, max, step)`` tuple. Note that only unique kpoint
            combinations are generated, so small step sizes (as default)
            just results in each k-points choice between ``min`` and
            ``max`` being included.
        kpoints_nonmetals (tuple[float, float, float]):
            Kpoint density per inverse volume (kpoints/Å⁻³) to be tested
            for non-metallic entries (those with a non-zero band gap), as a
            ``(min, max, step)`` tuple. Note that only unique kpoint
            combinations are generated, so small step sizes (as default)
            just results in each k-points choice between ``min`` and
            ``max`` being included.
        user_incar_settings (dict):
            Override the default INCAR settings e.g. ``{"EDIFF": 1e-5, "LDAU":
            False, "ALGO": "All"}``. Note that any non-numerical or
            non-``True``/``False`` flags need to be input as strings with
            quotation marks. See |ConvergenceSet.yaml| for the default
            settings. If ``LHFCALC`` is set to ``True``, the ``doped`` hybrid
            DFT (HSE06) default settings (|HSESet.yaml|) are added.
        user_potcar_functional (str):
            ``POTCAR`` functional to use. Default is ``"PBE"``, which uses
            whichever ``PBE`` ``POTCAR`` library is installed, resolved
            newest-first (``PBE_64`` -> ``PBE_54`` -> ``PBE_52`` ->
            ``PBE``); if a specific library is requested but unavailable,
            the others are tried in this same order.
        user_potcar_settings (dict):
            Override the default POTCARs, e.g. {"Li": "Li_sv"}. See
            |PotcarSet.yaml| for the default ``POTCAR`` set.
        extrinsic_only (bool):
            If ``True``, only generate inputs for
            ``competing_phases.extrinsic_entries`` (useful when adding dopants to an
            existing intrinsic competing-phases set). Default is ``False``
            (generate inputs for all entries).
        output_path (PathLike):
            Top-level output directory name (used as a key prefix).
            Default is ``"CompetingPhases"``.

    Returns:
        dict[str, DopedDictSet]:
            Mapping of output folder paths to generated ``DopedDictSet``\s
            (subclasses of :class:`~pymatgen.io.vasp.sets.VaspInputSet`). For
            placeholder entries with no known structure (so no k-point meshes
            can be generated), a single set (for ``INCAR``/``POTCAR``
            generation) is given, for the ``kpoint_converge`` folder.
    """
    base_incar_settings = copy.deepcopy(convergence_set["INCAR"])
    if _parse_incar_value("LHFCALC", (user_incar_settings or {}).get("LHFCALC", False)):  # hybrid DFT
        base_incar_settings.update(default_HSE_set["INCAR"])  # HSE06 (VASP defaults give PBE0)
    _handle_EDIFF_and_update_incar_settings(base_incar_settings, user_incar_settings)
    if base_incar_settings.pop("KSPACING", None) is not None:  # k-point meshes set here
        warnings.warn("KSPACING in user_incar_settings is ignored for k-point convergence tests.")
    kpoints_by_metallicity = {"non-metals": kpoints_nonmetals, "metals": kpoints_metals}
    dict_sets: dict[str, DopedDictSet] = {}
    extrinsic_entries = getattr(competing_phases, "extrinsic_entries", [])

    for entry, category, structure, folder_name in competing_phases._iter_entries_with_categories():
        if extrinsic_only and entry not in extrinsic_entries:
            continue
        if category == "molecules":
            continue  # no molecular entries as they don't need convergence testing

        min_k, max_k, step_k = kpoints_by_metallicity[category]
        incar_settings = copy.deepcopy(base_incar_settings or {})
        _set_spin_polarisation(incar_settings, user_incar_settings or {}, entry, structure)
        if category == "metals":
            _set_default_metal_smearing(incar_settings, user_incar_settings or {})

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="KPOINTS are Γ")  # Γ only KPAR warning
            dict_set = DopedDictSet(  # ``doped`` DopedDictSet for quicker IO functions
                structure=structure,
                user_incar_settings=incar_settings,
                user_kpoints_settings={"reciprocal_density": min_k},
                user_potcar_settings=user_potcar_settings or {},
                user_potcar_functional=user_potcar_functional,
                force_gamma=True,
            )
            phase_folder = f"{output_path}/{folder_name}/kpoint_converge"
            if structure.properties.get("_is_nominal_structure"):  # unknown structure, no k-point...
                dict_sets[phase_folder] = dict_set  # ...meshes can be generated; INCAR/POTCAR only
                continue

            _generated_kpoints_folders = []
            for kpoint in np.arange(min_k, max_k + step_k / 2, step_k):  # (inclusive of ``max_k``)
                kpoint_dict_set = copy.deepcopy(dict_set)  # copy base set, as ISMEAR may be reverted
                kpoint_dict_set.user_kpoints_settings = {"reciprocal_density": kpoint}
                kpts = kpoint_dict_set.kpoints.kpts[0]
                kname = "k" + "_" * (kpts[0] // 10) + ",".join(str(k) for k in kpts)
                if kname in _generated_kpoints_folders:
                    continue  # this set of kpoints already generated, bump reciprocal density more

                _revert_sparse_tetrahedron_smearing(kpoint_dict_set, category)
                dict_sets[f"{phase_folder}/{kname}"] = kpoint_dict_set
                _generated_kpoints_folders.append(kname)

    molecular_entries_to_report = (
        [entry for entry in competing_phases.molecular_entries if entry in extrinsic_entries]
        if extrinsic_only
        else competing_phases.molecular_entries
    )
    if molecular_entries_to_report:
        print(
            f"Note that diatomic molecular phases, calculated as molecules-in-a-box "
            f"({', '.join([e.name for e in molecular_entries_to_report])} in this case), "
            f"do not require k-point convergence testing, as Γ-only sampling is sufficient."
        )
    return dict_sets


def get_relaxation_sets(
    competing_phases: "CompetingPhases",
    kpoints_metals: float = 200.0,
    kpoints_nonmetals: float = 64.0,  # MPRelaxSet default
    user_incar_settings: dict | None = None,
    user_potcar_functional: str = "PBE",
    user_potcar_settings: dict | None = None,
    extrinsic_only: bool = False,
    output_path: PathLike = "CompetingPhases",
    subfolder: PathLike = "Relax",
) -> dict[str, DopedDictSet]:
    r"""
    Generates ``DopedDictSet``\s for relaxations of the competing phases, using
    HSE06 (hybrid DFT) by default (consistent with the default input settings
    for defect calculations in :mod:`doped.io.vasp.inputs`).

    Automatically sets the ``ISMEAR`` ``INCAR`` tag to 2 (if metallic) or 0
    if not. Note that any changes to the default ``INCAR``/``POTCAR``
    settings should be consistent with those used for the defect supercell
    calculations.

    Note that this function uses a single kpoint density setting each for
    metals (``kpoints_metals``), non-metals (``kpoints_nonmetals``) and
    molecules (Gamma-only), while one will often want to specify custom
    k-point settings for each material individually based on convergence
    testing (e.g. using :meth:`get_kpoint_convergence_sets`) to minimise
    cost.

    Note that, because these relaxations usually involve volume relaxation,
    one should successively repeat the relaxation from the previous relaxed
    geometry until convergence (no more significant volume changes), or use
    a higher plane-wave cutoff energy (``ENCUT`` in ``VASP``) for the
    volume relaxations (but using an energy cutoff consistent with any
    defect calculations for a final single-point energy calculation), to
    avoid spurious Pulay stress effects.

    For hybrid DFT relaxations, one can typically use down-sampling in the Fock
    exchange `q`-point grid (i.e. ``NKRED`` in ``VASP``) for phases requiring
    high `k`-point densities (e.g. metals), to reduce computational costs
    without significant loss of accuracy. ``NKRED(X,Y,Z)`` is not set
    automatically, and must divide the number of `k`-points in each direction.
    It can be set for each phase by updating the ``user_incar_settings`` of the
    ``DopedDictSet``\s from :func:`get_relaxation_sets` -- see the example in
    the :ref:`chemical_potentials_tutorial:Generating input files` section of
    the competing phases tutorial. See the |Competing Phases Tips| tips section
    for further tips on boosting the efficiency of competing phases
    calculations.

    Args:
        competing_phases (CompetingPhases):
            The :class:`~doped.chemical_potentials.CompetingPhases` object
            whose entries to generate calculation inputs for.
        kpoints_metals (float):
            Kpoint density per inverse volume (kpoints/Å⁻³) for metallic
            entries (those with zero band gap). Default is 200 kpoints/Å⁻³.
            Note that you may want to specify custom k-point settings for
            each material individually based on convergence testing to
            minimise cost.
        kpoints_nonmetals (float):
            Kpoint density per inverse volume (kpoints/Å⁻³) for
            non-metallic entries (those with non-zero band gap). Default is
            64 kpoints/Å⁻³, matching the ``MPRelaxSet`` default). Note that
            you may want to specify custom k-point settings for each
            material individually based on convergence testing to minimise
            cost.
        user_incar_settings (dict):
            Override the default INCAR settings e.g. ``{"EDIFF": 1e-5, "LDAU":
            False, "ALGO": "All"}``. Note that any non-numerical or
            non-``True``/``False`` flags need to be input as strings with
            quotation marks. See |RelaxSet.yaml| and |HSESet.yaml| for the
            default settings. ``KSPACING`` (if set) is used in place of
            ``kpoints_metals`` and ``kpoints_nonmetals`` (except for the Γ-only
            molecules).
        user_potcar_functional (str):
            ``POTCAR`` functional to use. Default is ``"PBE"``, which uses
            whichever ``PBE`` ``POTCAR`` library is installed, resolved
            newest-first (``PBE_64`` -> ``PBE_54`` -> ``PBE_52`` ->
            ``PBE``); if a specific library is requested but unavailable,
            the others are tried in this same order.
        user_potcar_settings (dict):
            Override the default POTCARs, e.g. {"Li": "Li_sv"}. See
            |PotcarSet.yaml| for the default ``POTCAR`` set.
        extrinsic_only (bool):
            If ``True``, only generate inputs for
            ``competing_phases.extrinsic_entries`` (useful when adding dopants to an
            existing intrinsic competing-phases set). Default is ``False``
            (generate inputs for all entries).
        output_path (PathLike):
            Top-level output directory name (used as a key prefix).
            Default is ``"CompetingPhases"``.
        subfolder (PathLike):
            Output folder structure is
            ``<output_path>/<competing_phase_dir>/<subfolder>``.
            Default is ``"Relax"``. Set to ``"."`` to write input files
            directly to ``<output_path>/<competing_phase_dir>``, with no
            subfolders created.

    Returns:
        dict[str, DopedDictSet]:
            Mapping of output folder paths to generated ``DopedDictSet``\s
            (subclasses of :class:`~pymatgen.io.vasp.sets.VaspInputSet`).
    """
    base_incar_settings = copy.deepcopy(default_relax_set["INCAR"])
    if _is_hybrid(user_incar_settings):
        base_incar_settings.update(default_HSE_set["INCAR"])

    _handle_EDIFF_and_update_incar_settings(base_incar_settings, user_incar_settings)
    dict_sets: dict[str, DopedDictSet] = {}
    extrinsic_entries = getattr(competing_phases, "extrinsic_entries", [])

    for entry, category, structure, folder_name in competing_phases._iter_entries_with_categories():
        if extrinsic_only and entry not in extrinsic_entries:
            continue
        if category == "molecules":
            user_kpoints_settings = Kpoints.gamma_automatic(
                comment="Gamma-only kpoints for molecule-in-a-box"
            )
        elif (user_incar_settings or {}).get("KSPACING") is not None:  # used in place of ``kpoints_...``
            user_kpoints_settings = {}  # (``VASP`` generates the mesh; no ``KPOINTS`` file written)
        elif category == "non-metals":
            user_kpoints_settings = {"reciprocal_density": kpoints_nonmetals}
        else:  # metals
            user_kpoints_settings = {"reciprocal_density": kpoints_metals}

        incar_settings = copy.deepcopy(base_incar_settings or {})
        if category == "molecules":
            incar_settings["ISIF"] = 2  # don't change the volume
            incar_settings["KPAR"] = 1  # don't use k-point parallelization, gamma only

        _set_spin_polarisation(incar_settings, user_incar_settings or {}, entry, structure)
        if category == "metals":
            _set_default_metal_smearing(incar_settings, user_incar_settings or {})

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="KPOINTS are Γ")  # Γ only KPAR warning
            dict_set = DopedDictSet(  # ``doped`` DopedDictSet for quicker IO functions
                structure=structure,
                user_incar_settings=incar_settings,
                user_kpoints_settings=user_kpoints_settings,
                user_potcar_settings=user_potcar_settings or {},
                user_potcar_functional=user_potcar_functional,
                force_gamma=True,
            )
            _revert_sparse_tetrahedron_smearing(dict_set, category)

            fname = f"{output_path}/{folder_name}/{subfolder}"
            dict_sets[fname] = dict_set

    return dict_sets


def get_singlepoint_sets(
    competing_phases: "CompetingPhases",
    kpoints_metals: float = 200.0,
    kpoints_nonmetals: float = 64.0,  # MPRelaxSet default
    soc: bool | None = None,
    user_incar_settings: dict | None = None,
    user_potcar_functional: str = "PBE",
    user_potcar_settings: dict | None = None,
    extrinsic_only: bool = False,
    output_path: PathLike = "CompetingPhases",
    subfolder: PathLike = "SinglePoint",
) -> dict[str, DopedDictSet]:
    r"""
    Generates ``DopedDictSet``\s for single-point (static) energy calculations
    of the competing phases (i.e. ``NSW = 0``, ``IBRION = -1`` in ``VASP``),
    using HSE06 (hybrid DFT) by default (consistent with the default input
    settings for defect calculations in :mod:`doped.io.vasp.inputs`).

    These are expected to be used as the final energy calculation after
    geometry relaxation (from :meth:`write_relaxation_files`), to obtain
    accurate total energies with tight convergence settings.

    If ``soc=True``, spin-orbit coupling (SOC) is included (by setting
    ``LSORBIT = True`` for ``VASP``). If ``soc`` is not explicitly set
    (i.e. is ``None``), it defaults to ``True`` for systems where the max
    atomic number across all species (host and extrinsic) is Z >= 31
    (heavier than Zn), matching the convention in :mod:`doped.io.vasp.inputs`.

    Inclusion of SOC is crucial for accurate formation energies and
    chemical potentials in heavy-element systems, as discussed in
    |Guidelines Perspective|. However, non-SOC energies can generally be
    reliably used to determine `relative` energies of polymorphs, of the
    same composition/oxidation states, to good accuracy, which can be
    useful for pre-screening (e.g. with energies from the non-SOC
    relaxations, then only performing more expensive SOC single-point
    calculations on the ground-state polymorph of each candidate competing
    phase). Moreover, one typically turns off symmetry for SOC calculations
    (i.e. ``ISYM`` set to ``-1`` or ``0`` in ``VASP``), as SOC can break
    crystal symmetries due to spin-space coupling. However, one generally
    finds that total energies from SOC calculations with (``VASP``)
    symmetry routines turned on give energies consistent with no-symmetry
    calculations, and can be much faster. Thus by default we do not turn
    off symmetry for SOC calculations here -- note that the electronic band
    structure from these calculations is thus unreliable.

    Automatically sets the ``ISMEAR`` ``INCAR`` tag to -5 (tetrahedron
    smearing) for all solid phases, or 0 (Gaussian) for molecules (Γ-only
    `k`-point sampling). Note that any changes to the default ``INCAR`` /
    ``POTCAR`` settings should be consistent with those used for the defect
    supercell calculations.

    While Gaussian and Methfessel-Paxton smearing (``ISMEAR = 0`` and
    ``2``; the defaults for the geometry relaxations) are well-suited to
    geometry relaxations, tetrahedron smearing (``ISMEAR = -5``; default
    here) typically gives more accurate total energies for these final
    single-point calculations at modest `k`-point densities -- particularly
    for metals. Set e.g. ``user_incar_settings={"ISMEAR": 0}`` to override.
    ``ISMEAR`` is automatically reverted to 2 (if metallic) or 0
    (otherwise) when there are too few `k`-points (<4) for the tetrahedron
    method. Tetrahedron smearing often requires a lower `k`-point density
    than Methfessel-Paxton/Gaussian smearing for convergence, and so it can
    be worth re-running k-point convergence tests (with
    :meth:`get_kpoint_convergence_sets`, using
    ``user_incar_settings={"ISMEAR": -5}``) for particularly expensive
    phases, to check for cheaper converged `k`-point densities for these
    final single-point calculations -- particularly useful if e.g. using
    hybrid DFT and/or SOC. One can typically also use down-sampling in the
    Fock exchange `q`-point grid (i.e. ``NKRED`` in ``VASP``) for phases
    requiring high `k`-point densities, to further reduce computational
    costs without significant loss of accuracy. See the
    |Competing Phases Tips| tips section for further tips on boosting the
    efficiency of competing phases calculations.

    Note that this function uses a single kpoint density setting each for
    metals (``kpoints_metals``), non-metals (``kpoints_nonmetals``) and
    molecules (Gamma-only), while one will often want to specify custom
    k-point settings for each material individually based on convergence
    testing (e.g. using :meth:`get_kpoint_convergence_sets`) to minimise
    cost.

    Args:
        competing_phases (CompetingPhases):
            The :class:`~doped.chemical_potentials.CompetingPhases` object
            whose entries to generate calculation inputs for.
        kpoints_metals (float):
            Kpoint density per inverse volume (kpoints/Å⁻³) for metallic
            entries (those with zero band gap). Default is 200 kpoints/Å⁻³.
            Note that you may want to specify custom k-point settings for
            each material individually based on convergence testing to
            minimise cost.
        kpoints_nonmetals (float):
            Kpoint density per inverse volume (kpoints/Å⁻³) for
            non-metallic entries (those with non-zero band gap). Default is
            64 kpoints/Å⁻³, matching the ``MPRelaxSet`` default). Note that
            you may want to specify custom k-point settings for each
            material individually based on convergence testing to minimise
            cost.
        soc (bool):
            Whether to include spin-orbit coupling (SOC), by setting
            ``LSORBIT = True`` in ``VASP`` ``INCAR`` files. If not set
            (when ``soc = None``; default), SOC is enabled when the max
            atomic number across all species (host and extrinsic) is Z >=
            31. The ``vasp_ncl`` executable is required to run ``VASP`` SOC
            calculations.
        user_incar_settings (dict):
            Override the default INCAR settings e.g. ``{"EDIFF": 1e-5, "LDAU":
            False, "ALGO": "All"}``. Note that any non-numerical or
            non-``True``/``False`` flags need to be input as strings with
            quotation marks. See |RelaxSet.yaml| and |HSESet.yaml| for the
            default settings. ``KSPACING`` (if set) is used in place of
            ``kpoints_metals`` and ``kpoints_nonmetals`` (except for the Γ-only
            molecules).
        user_potcar_functional (str):
            ``POTCAR`` functional to use. Default is ``"PBE"``, which uses
            whichever ``PBE`` ``POTCAR`` library is installed, resolved
            newest-first (``PBE_64`` -> ``PBE_54`` -> ``PBE_52`` ->
            ``PBE``); if a specific library is requested but unavailable,
            the others are tried in this same order.
        user_potcar_settings (dict):
            Override the default POTCARs, e.g. {"Li": "Li_sv"}. See
            |PotcarSet.yaml| for the default ``POTCAR`` set.
        extrinsic_only (bool):
            If ``True``, only generate inputs for
            ``competing_phases.extrinsic_entries`` (useful when adding dopants to an
            existing intrinsic competing-phases set). Default is ``False``
            (generate inputs for all entries).
        output_path (PathLike):
            Top-level output directory name (used as a key prefix).
            Default is ``"CompetingPhases"``.
        subfolder (PathLike):
            Output folder structure is
            ``<output_path>/<competing_phase_dir>/<subfolder>``.
            Default is ``"SinglePoint"``. Set to ``"."`` to write input
            files directly to ``<output_path>/<competing_phase_dir>``, with
            no subfolders created.

    Returns:
        dict[str, DopedDictSet]:
            Mapping of output folder paths to generated ``DopedDictSet``\s
            (subclasses of :class:`~pymatgen.io.vasp.sets.VaspInputSet`).
    """
    if soc is None:
        all_elements = competing_phases.intrinsic_elements + getattr(
            competing_phases, "extrinsic_elements", []
        )
        max_Z = max(Element(el).Z for el in all_elements)
        soc = max_Z >= 31

        if soc:  # if SOC being automatically determined, print an info message
            print(
                "Spin-orbit coupling (SOC) is being used by default for competing phase single-point "
                "calculations, as the heaviest element present (across intrinsic and extrinsic "
                "species) has an atomic number Z >= 31 -- consistent with the convention in "
                "`DefectsSet`. Set `soc` explicitly to control this behaviour (and suppress this "
                "message). As always, consistent settings with the defect supercell calculations "
                "should be used for the final single-point energy calculations.",
            )

    # build merged INCAR settings: user settings on top of singlepoint tags (+ SOC)
    sp_incar_settings = copy.deepcopy(singlepoint_incar_settings)
    # tetrahedron smearing by default, to maximise k-point sampling accuracy; reverted to 0 for
    sp_incar_settings["ISMEAR"] = -5  # molecules and 2/0 for phases with < 4 k-points
    if soc:
        sp_incar_settings["LSORBIT"] = True
    # user settings take precedence:
    _handle_EDIFF_and_update_incar_settings(sp_incar_settings, user_incar_settings)

    # reuse relaxation set generation with the singlepoint INCAR overrides
    return get_relaxation_sets(
        competing_phases,
        kpoints_metals=kpoints_metals,
        kpoints_nonmetals=kpoints_nonmetals,
        user_incar_settings=sp_incar_settings,
        user_potcar_functional=user_potcar_functional,
        user_potcar_settings=user_potcar_settings,
        extrinsic_only=extrinsic_only,
        output_path=output_path,
        subfolder=subfolder,
    )


@_deprecated_poscar_kwarg
def write_input_sets(
    input_sets: dict[str, DopedDictSet], positions: bool = True, **kwargs
) -> dict[str, DopedDictSet]:
    r"""
    Write a dictionary of ``DopedDictSet``\s to their corresponding output
    folders, warning if any already exist.

    ``POSCAR`` writing is controlled by the ``positions`` argument (default
    ``True``). ``POSCAR``/``KPOINTS`` are always skipped for nominal
    (placeholder) structures, regardless of ``positions``.
    """
    for fname, input_set in input_sets.items():
        write_kwargs = copy.deepcopy(kwargs)
        write_kwargs["positions"] = positions
        if input_set.structure.properties.get("_is_nominal_structure", False):
            write_kwargs.update({"positions": False, "kpoints": False})

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="KPOINTS are Γ")  # Γ only KPAR warning
            if os.path.exists(fname):
                warnings.warn(f"Output folder {fname} already exists. Overwriting files.")
            input_set.write_input(fname, **write_kwargs)

    return input_sets


def _set_spin_polarisation(
    incar_settings: dict,
    user_incar_settings: dict,
    entry: ComputedEntry,
    structure: Structure,
) -> None:
    r"""
    Set the spin polarisation settings for the calculation of ``entry`` with
    ``structure`` (from ``_iter_entries_with_categories()``, which can be a
    smaller cell than that of the Materials Project calculation).

    If ``structure`` has non-zero ``magmom`` site properties or the entry
    has a total magnetization (scaled to ``structure``) greater than
    0.1 μB, ``ISPIN`` is set to 2 (allowing spin polarisation), with
    ``MAGMOM`` initialised from any non-zero ``magmom`` site properties,
    and ``NUPDOWN`` set to the integer-rounded total magnetization for
    non-metals (but not metals, which can have fractional magnetizations),
    if consistent with any ``magmom`` site properties (neither being set if
    ``ISPIN = 1`` is set in ``user_incar_settings``).

    Otherwise ``ISPIN`` is not set, so spin polarisation is not allowed (as
    typically desired for non-magnetic phases, for efficiency).

    See the :ref:`Tips:Magnetization` tips section.
    """
    summary = entry.data.get("summary", {})
    magnetization = _get_competing_phase_magnetization(entry, structure)
    magmoms = structure.site_properties.get("magmom", [])
    has_magmoms = bool(np.any(magmoms))
    if not has_magmoms and (magnetization is None or magnetization <= 0.1):
        return  # ISPIN not set, so no spin polarisation

    incar_settings["ISPIN"] = user_incar_settings.get("ISPIN", 2)
    if _parse_incar_value("ISPIN", incar_settings["ISPIN"]) != 2:
        return  # user-set ``ISPIN = 1``, so no ``MAGMOM`` / ``NUPDOWN``
    if has_magmoms:
        incar_settings.setdefault("MAGMOM", {})  # {}: initialise from the ``magmom`` site properties
    # (``None`` if the MP magnetization is inconsistent with the site moments, so don't constrain it):
    nupdown = _get_constrained_total_magnetization(magnetization, magmoms) or 0
    if "NUPDOWN" not in incar_settings and summary.get("band_gap") != 0 and nupdown > 0:
        incar_settings["NUPDOWN"] = nupdown


def _set_default_metal_smearing(incar_settings: dict, user_incar_settings: dict) -> None:
    """
    Set the smearing parameters to the ``doped`` defaults for metallic phases
    (i.e. ``ISMEAR`` = 2 (Methfessel-Paxton) and ``SIGMA`` = 0.2 eV).
    """
    incar_settings["ISMEAR"] = user_incar_settings.get("ISMEAR", 2)
    incar_settings["SIGMA"] = user_incar_settings.get("SIGMA", 0.2)


def _revert_sparse_tetrahedron_smearing(dict_set: DopedDictSet, category: str) -> None:
    """
    Revert tetrahedron smearing (``ISMEAR = -5``) to 2 (Methfessel-Paxton) for
    metals or 0 (Gaussian) otherwise, if there are too few (< 4) k-points for
    the tetrahedron method (rather than ``pymatgen``'s blanket revert to
    ``ISMEAR = 0``).
    """
    ismear = _parse_incar_value("ISMEAR", dict_set._config_dict["INCAR"].get("ISMEAR"))
    if ismear == -5 and (kpts := dict_set._kpts) and np.prod(kpts) < 4:
        dict_set.user_incar_settings["ISMEAR"] = 2 if category == "metals" else 0


def write_kpoint_convergence_files(
    competing_phases: "CompetingPhases",
    kpoints_metals: tuple[float, float, float] = (40.0, 1000.0, 5.0),
    kpoints_nonmetals: tuple[float, float, float] = (5.0, 120.0, 5.0),
    user_incar_settings: dict | None = None,
    user_potcar_functional: str = "PBE",
    user_potcar_settings: dict | None = None,
    extrinsic_only: bool = False,
    output_path: PathLike = "CompetingPhases",
    **kwargs,
) -> dict[str, DopedDictSet]:
    r"""
    Generates and writes VASP input files for k-point convergence testing of
    competing phases, using GGA DFT by default.

    Automatically sets the smearing method (``ISMEAR`` ``INCAR`` tag in
    ``VASP``) to 2 (Methfessel-Paxton)(if metallic) or 0 (Gaussian) if not,
    matching the geometry relaxation (:meth:`get_relaxation_sets`)
    defaults. Note that the `final` single-point calculations
    (:meth:`get_singlepoint_sets`) use tetrahedron smearing by default
    (``ISMEAR = -5`` in ``VASP``), which typically converges at lower
    `k`-point densities (particularly for metals). Thus for phases
    requiring high `k`-point densities (e.g. metals), which can become very
    computationally expensive with e.g. hybrid DFT and/or non-collinear
    magnetisation / spin-orbit coupling (removing spin-rotational
    `k`-point symmetries), it can be worth also running their `k`-point
    convergence tests with tetrahedron smearing (e.g.
    ``user_incar_settings={"ISMEAR": -5}`` with ``VASP``)  to determine if
    reduced `k`-point densities are sufficiently converged for their
    single-point calculations (tetrahedron smearing is non-variational for
    metals, and so cannot be used with geometry relaxations). ``ISMEAR`` is
    automatically reverted to 2 (if metallic) or 0 (otherwise) when there
    are too few `k`-points (<4) for the tetrahedron method.
    One can typically also use down-sampling in the Fock exchange `q`-point
    grid (i.e. ``NKRED`` in ``VASP``) for phases requiring high `k`-point
    densities, to further reduce computational costs without significant
    loss of accuracy; see |Competing Phases Tips|.

    https://github.com/kavanase/vaspup2.0 can be useful in automatically
    running and parsing these ``VASP`` convergence calculations. Returns
    the corresponding dictionary of ``DopedDictSet`` objects (subclasses of
    :class:`~pymatgen.io.vasp.sets.VaspInputSet`) which contain the input
    file settings.

    Args:
        competing_phases (CompetingPhases):
            The :class:`~doped.chemical_potentials.CompetingPhases` object
            whose entries to generate calculation inputs for.
        kpoints_metals (tuple[float, float, float]):
            Kpoint density per inverse volume (kpoints/Å⁻³) to be tested
            for metallic entries (those with zero band gap), as a
            ``(min, max, step)`` tuple. Note that only unique kpoint
            combinations are generated, so small step sizes (as default)
            just results in each k-points choice between ``min`` and
            ``max`` being included.
        kpoints_nonmetals (tuple[float, float, float]):
            Kpoint density per inverse volume (kpoints/Å⁻³) to be tested
            for non-metallic entries (those with a non-zero band gap), as a
            ``(min, max, step)`` tuple. Note that only unique kpoint
            combinations are generated, so small step sizes (as default)
            just results in each k-points choice between ``min`` and
            ``max`` being included.
        user_incar_settings (dict):
            Override the default INCAR settings e.g. ``{"EDIFF": 1e-5, "LDAU":
            False, "ALGO": "All"}``. Note that any non-numerical or
            non-``True``/``False`` flags need to be input as strings with
            quotation marks. See |ConvergenceSet.yaml| for the default
            settings. If ``LHFCALC`` is set to ``True``, the ``doped`` hybrid
            DFT (HSE06) default settings (|HSESet.yaml|) are added.
        user_potcar_functional (str):
            ``POTCAR`` functional to use. Default is ``"PBE"``, which uses
            whichever ``PBE`` ``POTCAR`` library is installed, resolved
            newest-first (``PBE_64`` -> ``PBE_54`` -> ``PBE_52`` ->
            ``PBE``); if a specific library is requested but unavailable,
            the others are tried in this same order.
        user_potcar_settings (dict):
            Override the default POTCARs, e.g. {"Li": "Li_sv"}. See
            |PotcarSet.yaml| for the default ``POTCAR`` set.
        extrinsic_only (bool):
            If ``True``, only generate inputs for
            ``competing_phases.extrinsic_entries`` (useful when adding dopants to an
            existing intrinsic competing-phases set). Default is ``False``
            (generate inputs for all entries).
        output_path (PathLike):
            Top-level output directory name. Default is
            ``"CompetingPhases"``.
        **kwargs:
            Additional kwargs to pass to ``DictSet.write_input()``

    Returns:
        dict[str, DopedDictSet]:
            Mapping of output folder paths to generated ``DopedDictSet``\s
            (subclasses of :class:`~pymatgen.io.vasp.sets.VaspInputSet`).
    """
    input_sets = get_kpoint_convergence_sets(
        competing_phases,
        kpoints_metals=kpoints_metals,
        kpoints_nonmetals=kpoints_nonmetals,
        user_potcar_functional=user_potcar_functional,
        user_potcar_settings=user_potcar_settings,
        user_incar_settings=user_incar_settings,
        extrinsic_only=extrinsic_only,
        output_path=output_path,
    )
    return write_input_sets(input_sets, **kwargs)


def write_relaxation_files(
    competing_phases: "CompetingPhases",
    kpoints_metals: float = 200.0,
    kpoints_nonmetals: float = 64.0,  # MPRelaxSet default
    user_incar_settings: dict | None = None,
    user_potcar_functional: str = "PBE",
    user_potcar_settings: dict | None = None,
    extrinsic_only: bool = False,
    output_path: PathLike = "CompetingPhases",
    subfolder: PathLike = "Relax",
    **kwargs,
) -> dict[str, DopedDictSet]:
    r"""
    Generates and writes VASP input files for relaxations of the competing
    phases, using HSE06 (hybrid DFT) by default (consistent with the default
    input settings for defect calculations in :mod:`doped.io.vasp.inputs`).

    Automatically sets the ``ISMEAR`` ``INCAR`` tag to 2 (if metallic) or 0
    if not. Note that any changes to the default ``INCAR``/``POTCAR``
    settings should be consistent with those used for the defect supercell
    calculations.

    Note that this function uses a single kpoint density setting each for
    metals (``kpoints_metals``), non-metals (``kpoints_nonmetals``) and
    molecules (Gamma-only), while one will often want to specify custom
    k-point settings for each material individually based on convergence
    testing (e.g. using :meth:`get_kpoint_convergence_sets`) to minimise
    cost.

    Returns the corresponding dictionary of ``DopedDictSet`` objects
    (subclasses of :class:`~pymatgen.io.vasp.sets.VaspInputSet`) which
    contain the input file settings.

    Note that, because these relaxations usually involve volume relaxation,
    one should successively repeat the relaxation from the previous relaxed
    geometry until convergence (no more significant volume changes), or use
    a higher plane-wave cutoff energy (``ENCUT`` in ``VASP``) for the
    volume relaxations (but using an energy cutoff consistent with any
    defect calculations for a final single-point energy calculation), to
    avoid spurious Pulay stress effects.

    For hybrid DFT relaxations, one can typically use down-sampling in the Fock
    exchange `q`-point grid (i.e. ``NKRED`` in ``VASP``) for phases requiring
    high `k`-point densities (e.g. metals), to reduce computational costs
    without significant loss of accuracy. ``NKRED(X,Y,Z)`` is not set
    automatically, and must divide the number of `k`-points in each direction.
    It can be set for each phase by updating the ``user_incar_settings`` of the
    ``DopedDictSet``\s from :func:`get_relaxation_sets` -- see the example in
    the :ref:`chemical_potentials_tutorial:Generating input files` section of
    the competing phases tutorial. See the |Competing Phases Tips| tips section
    for further tips on boosting the efficiency of competing phases
    calculations.

    Args:
        competing_phases (CompetingPhases):
            The :class:`~doped.chemical_potentials.CompetingPhases` object
            whose entries to generate calculation inputs for.
        kpoints_metals (float):
            Kpoint density per inverse volume (kpoints/Å⁻³) for metallic
            entries (those with zero band gap). Default is 200 kpoints/Å⁻³.
            Note that you may want to specify custom k-point settings for
            each material individually based on convergence testing to
            minimise cost.
        kpoints_nonmetals (float):
            Kpoint density per inverse volume (kpoints/Å⁻³) for
            non-metallic entries (those with non-zero band gap). Default is
            64 kpoints/Å⁻³, matching the ``MPRelaxSet`` default). Note that
            you may want to specify custom k-point settings for each
            material individually based on convergence testing to minimise
            cost.
        user_incar_settings (dict):
            Override the default INCAR settings e.g. ``{"EDIFF": 1e-5, "LDAU":
            False, "ALGO": "All"}``. Note that any non-numerical or
            non-``True``/``False`` flags need to be input as strings with
            quotation marks. See |RelaxSet.yaml| and |HSESet.yaml| for the
            default settings. ``KSPACING`` (if set) is used in place of
            ``kpoints_metals`` and ``kpoints_nonmetals`` (except for the Γ-only
            molecules).
        user_potcar_functional (str):
            ``POTCAR`` functional to use. Default is ``"PBE"``, which uses
            whichever ``PBE`` ``POTCAR`` library is installed, resolved
            newest-first (``PBE_64`` -> ``PBE_54`` -> ``PBE_52`` ->
            ``PBE``); if a specific library is requested but unavailable,
            the others are tried in this same order.
        user_potcar_settings (dict):
            Override the default POTCARs, e.g. {"Li": "Li_sv"}. See
            |PotcarSet.yaml| for the default ``POTCAR`` set.
        extrinsic_only (bool):
            If ``True``, only generate inputs for
            ``competing_phases.extrinsic_entries`` (useful when adding dopants to an
            existing intrinsic competing-phases set). Default is ``False``
            (generate/write inputs for all entries).
        output_path (PathLike):
            Top-level output directory name. Default is
            ``"CompetingPhases"``.
        subfolder (PathLike):
            Output folder structure is
            ``<output_path>/<competing_phase_dir>/<subfolder>``.
            Default is ``"Relax"``. Set to ``"."`` to write input files
            directly to ``<output_path>/<competing_phase_dir>``, with no
            subfolders created.
        **kwargs:
            Additional kwargs to pass to ``DictSet.write_input()``

    Returns:
        dict[str, DopedDictSet]:
            Mapping of output folder paths to generated
            ``DopedDictSet``\s (subclasses of
            :class:`~pymatgen.io.vasp.sets.VaspInputSet`).
    """
    input_sets = get_relaxation_sets(
        competing_phases,
        kpoints_metals=kpoints_metals,
        kpoints_nonmetals=kpoints_nonmetals,
        user_potcar_functional=user_potcar_functional,
        user_potcar_settings=user_potcar_settings,
        user_incar_settings=user_incar_settings,
        extrinsic_only=extrinsic_only,
        output_path=output_path,
        subfolder=subfolder,
    )
    return write_input_sets(input_sets, **kwargs)


@_deprecated_poscar_kwarg
def write_singlepoint_files(
    competing_phases: "CompetingPhases",
    kpoints_metals: float = 200.0,
    kpoints_nonmetals: float = 64.0,
    soc: bool | None = None,
    user_incar_settings: dict | None = None,
    user_potcar_functional: str = "PBE",
    user_potcar_settings: dict | None = None,
    extrinsic_only: bool = False,
    output_path: PathLike = "CompetingPhases",
    subfolder: PathLike = "SinglePoint",
    positions: bool = False,
    **kwargs,
) -> dict[str, DopedDictSet]:
    r"""
    Generates and writes ``DopedDictSet``\s for single-point (static) energy
    calculations of the competing phases (i.e. ``NSW = 0``, ``IBRION = -1`` in
    ``VASP``), using HSE06 (hybrid DFT) by default (consistent with the default
    input settings for defect calculations in :mod:`doped.io.vasp.inputs`).

    These are expected to be used as the final energy calculation after
    geometry relaxation (from :meth:`write_relaxation_files`), to obtain
    accurate total energies with tight convergence settings.

    If ``soc=True``, spin-orbit coupling (SOC) is included (by setting
    ``LSORBIT = True`` for ``VASP``). If ``soc`` is not explicitly set
    (i.e. is ``None``), it defaults to ``True`` for systems where the max
    atomic number across all species (host and extrinsic) is Z >= 31
    (heavier than Zn), matching the convention in :mod:`doped.io.vasp.inputs`.

    Inclusion of SOC is crucial for accurate formation energies and
    chemical potentials in heavy-element systems, as discussed in
    |Guidelines Perspective|. However, non-SOC energies can generally be
    reliably used to determine `relative` energies of polymorphs, of the
    same composition/oxidation states, to good accuracy, which can be
    useful for pre-screening (e.g. with energies from the non-SOC
    relaxations, then only performing more expensive SOC single-point
    calculations on the ground-state polymorph of each candidate competing
    phase). Moreover, one typically turns off symmetry for SOC calculations
    (i.e. ``ISYM`` set to ``-1`` or ``0`` in ``VASP``), as SOC can break
    crystal symmetries due to spin-space coupling. However, one generally
    finds that total energies from SOC calculations with (``VASP``)
    symmetry routines turned on give energies consistent with no-symmetry
    calculations, and can be much faster. Thus by default we do not turn
    off symmetry for SOC calculations here -- note that the electronic band
    structure from these calculations is thus unreliable.

    Automatically sets the ``ISMEAR`` ``INCAR`` tag to -5 (tetrahedron
    smearing) for all solid phases, or 0 (Gaussian) for molecules (Γ-only
    `k`-point sampling). Note that any changes to the default ``INCAR`` /
    ``POTCAR`` settings should be consistent with those used for the defect
    supercell calculations.

    While Gaussian and Methfessel-Paxton smearing (``ISMEAR = 0`` and
    ``2``; the defaults for the geometry relaxations) are well-suited to
    geometry relaxations, tetrahedron smearing (``ISMEAR = -5``; default
    here) typically gives more accurate total energies for these final
    single-point calculations at modest `k`-point densities -- particularly
    for metals. Set e.g. ``user_incar_settings={"ISMEAR": 0}`` to override.
    ``ISMEAR`` is automatically reverted to 2 (if metallic) or 0
    (otherwise) when there are too few `k`-points (<4) for the tetrahedron
    method. Tetrahedron smearing often requires a lower `k`-point density
    than Methfessel-Paxton/Gaussian smearing for convergence, and so it can
    be worth re-running k-point convergence tests (with
    :meth:`get_kpoint_convergence_sets`, using
    ``user_incar_settings={"ISMEAR": -5}``) for particularly expensive
    phases, to check for cheaper converged `k`-point densities for these
    final single-point calculations -- particularly useful if e.g. using
    hybrid DFT and/or SOC. One can typically also use down-sampling in the
    Fock exchange `q`-point grid (i.e. ``NKRED`` in ``VASP``) for phases
    requiring high `k`-point densities, to further reduce computational
    costs without significant loss of accuracy. See the
    |Competing Phases Tips| tips section for further tips on boosting the
    efficiency of competing phases calculations.

    Note that this function uses a single kpoint density setting each for
    metals (``kpoints_metals``), non-metals (``kpoints_nonmetals``) and
    molecules (Gamma-only), while one will often want to specify custom
    k-point settings for each material individually based on convergence
    testing (e.g. using :meth:`get_kpoint_convergence_sets`) to minimise
    cost.

    Args:
        competing_phases (CompetingPhases):
            The :class:`~doped.chemical_potentials.CompetingPhases` object
            whose entries to generate calculation inputs for.
        kpoints_metals (float):
            Kpoint density per inverse volume (kpoints/Å⁻³) for metallic
            entries (those with zero band gap). Default is 200 kpoints/Å⁻³.
            Note that you may want to specify custom k-point settings for
            each material individually based on convergence testing to
            minimise cost.
        kpoints_nonmetals (float):
            Kpoint density per inverse volume (kpoints/Å⁻³) for
            non-metallic entries (those with non-zero band gap). Default is
            64 kpoints/Å⁻³, matching the ``MPRelaxSet`` default). Note that
            you may want to specify custom k-point settings for each
            material individually based on convergence testing to minimise
            cost.
        soc (bool):
            Whether to include spin-orbit coupling (SOC), by setting
            ``LSORBIT = True`` in ``VASP`` ``INCAR`` files. If not set
            (when ``soc = None``; default), SOC is enabled when the max
            atomic number across all species (host and extrinsic) is Z >=
            31. The ``vasp_ncl`` executable is required to run ``VASP`` SOC
            calculations.
        user_incar_settings (dict):
            Override the default INCAR settings e.g. ``{"EDIFF": 1e-5, "LDAU":
            False, "ALGO": "All"}``. Note that any non-numerical or
            non-``True``/``False`` flags need to be input as strings with
            quotation marks. See |RelaxSet.yaml| and |HSESet.yaml| for the
            default settings. ``KSPACING`` (if set) is used in place of
            ``kpoints_metals`` and ``kpoints_nonmetals`` (except for the Γ-only
            molecules).
        user_potcar_functional (str):
            ``POTCAR`` functional to use. Default is ``"PBE"``, which uses
            whichever ``PBE`` ``POTCAR`` library is installed, resolved
            newest-first (``PBE_64`` -> ``PBE_54`` -> ``PBE_52`` ->
            ``PBE``); if a specific library is requested but unavailable,
            the others are tried in this same order.
        user_potcar_settings (dict):
            Override the default POTCARs, e.g. {"Li": "Li_sv"}. See
            |PotcarSet.yaml| for the default ``POTCAR`` set.
        extrinsic_only (bool):
            If ``True``, only generate inputs for
            ``competing_phases.extrinsic_entries`` (useful when adding dopants to an
            existing intrinsic competing-phases set). Default is ``False``
            (generate inputs for all entries).
        output_path (PathLike):
            Top-level output directory name (used as a key prefix).
            Default is ``"CompetingPhases"``.
        subfolder (PathLike):
            Output folder structure is
            ``<output_path>/<competing_phase_dir>/<subfolder>``.
            Default is ``"SinglePoint"``. Set to ``"."`` to write input
            files directly to ``<output_path>/<competing_phase_dir>``, with
            no subfolders created.
        positions (bool):
            Whether to write ``POSCAR`` files. Defaults to ``False``, as
            single-point (static) calculations are intended to be run on
            `relaxed` structures (e.g. from relaxations with
            :func:`write_relaxation_files`), so using the (unrelaxed)
            Materials Project structure is typically undesirable.
        **kwargs:
            Additional kwargs to pass to ``DictSet.write_input()``

    Returns:
        dict[str, DopedDictSet]:
            Mapping of output folder paths to generated ``DopedDictSet``\s
            (subclasses of :class:`~pymatgen.io.vasp.sets.VaspInputSet`).
    """
    input_sets = get_singlepoint_sets(
        competing_phases,
        kpoints_metals=kpoints_metals,
        kpoints_nonmetals=kpoints_nonmetals,
        soc=soc,
        user_potcar_functional=user_potcar_functional,
        user_potcar_settings=user_potcar_settings,
        user_incar_settings=user_incar_settings,
        extrinsic_only=extrinsic_only,
        output_path=output_path,
        subfolder=subfolder,
    )
    return write_input_sets(input_sets, positions=positions, **kwargs)
