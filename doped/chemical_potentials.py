"""
Functions for setting up and parsing competing phase calculations, in order to
determine and analyse elemental chemical potential limits for a given host
system.
"""

import contextlib
import copy
import itertools
import math
import os
import warnings
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from functools import cache
from numbers import Real
from pathlib import Path
from re import sub
from typing import TYPE_CHECKING, Any, overload

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.ticker import AutoMinorLocator
from matplotlib.tri import Triangulation
from monty.json import MontyDecoder, MSONable
from monty.serialization import dumpfn, loadfn
from numpy.typing import NDArray
from pymatgen.analysis.chempot_diagram import ChemicalPotentialDiagram
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition, Element, Lattice, Structure
from pymatgen.core.entries import (
    ComputedEntry,
    ComputedStructureEntry,
    ConstantEnergyAdjustment,
    ManualEnergyAdjustment,
)
from pymatgen.io.vasp.inputs import Kpoints
from pymatgen.io.vasp.outputs import UnconvergedVASPWarning
from pymatgen.util.coord import pbc_diff
from pymatgen.util.string import latexify, latexify_spacegroup
from pymatgen.util.typing import PathLike
from requests.exceptions import RequestException
from scipy.spatial import ConvexHull, Delaunay
from tqdm import tqdm

from doped.generation import _element_sort_func
from doped.utils import _doped_obj_properties_methods, _ignore_pmg_warnings, get_mp_context, pool_manager
from doped.utils._optimise import _independent_columns
from doped.utils.efficiency import StructureMatcher_scan_stol
from doped.utils.parsing import (
    _element_from_potcar_symbol,
    _find_calc_outputs,
    _format_mismatching_incar_warning,
    _get_output_files_and_check_if_multiple,
    _multiple_files_warning,
    compare_incar_tags,
    compare_potcar_symbols,
    get_magnetization_from_vasprun,
    get_vasprun,
)
from doped.utils.plotting import (
    _add_line_labels,
    _get_line_intersections,
    _nudge_labels_inside_axes,
    doped_plot_style,
    get_colormap,
)
from doped.utils.symmetry import _custom_round, _round_floats, get_clean_structure, get_primitive_structure
from doped.vasp import (
    _MODULE_DIR,
    DopedDictSet,
    _handle_EDIFF_and_update_incar_settings,
    _is_hybrid,
    _parse_incar_value,
    default_HSE_set,
    default_relax_set,
    singlepoint_incar_settings,
)

if TYPE_CHECKING:  # ``mp_api`` is slow to import, so is only imported in the functions which use it
    from mp_api.client.mprester import MPRester

# globally ignore:
_ignore_pmg_warnings()

convergence_set = loadfn(os.path.join(_MODULE_DIR, "VASP_sets/ConvergenceSet.yaml"))
"""
``INCAR`` settings used for the ``k``-point convergence calculations of
competing phases, from |ConvergenceSet.yaml|.
"""

elemental_diatomic_bond_lengths = {"H": 0.74, "O": 1.21, "N": 1.10, "F": 1.42, "Cl": 1.99}
"""
Equilibrium bond lengths (in Å) of the diatomic gaseous elements, used when
generating molecule-in-a-box structures.
"""

# TODO: Use Codex and Claude to review the full new module

MPRESTER_PROPERTY_DATA = (
    "material_id",  # populated in ``entry.data``; needed to map entries to summary docs
    "formula_pretty",
    "energy_above_hull",
    "nsites",
    "volume",
    "formation_energy_per_atom",  # note: these hull-referenced fields are re-derived locally in...
    "energy_per_atom",  # ...``get_entries_in_chemsys()``, for self-consistency with the returned PDs
    "nelements",
    "elements",
)
"""
Entry properties to request from the Materials Project API, populated in
``entry.data``.
"""

MPRESTER_SUMMARY_DATA = (
    "material_id",  # required so we can map docs back to entries via MPID
    "band_gap",
    "total_magnetization",
    "total_magnetization_normalized_formula_units",  # MP cells can differ, so used to set ``NUPDOWN``
    "theoretical",
    "database_IDs",  # dict, possibly with an "icsd" key with list of ICSD entry codes
)
"""
Fields to request from the Materials Project summary documents, attached to
``entry.data["summary"]``.
"""


default_get_entries_kwargs: dict[str, Any] = {"property_data": list(MPRESTER_PROPERTY_DATA)}
"""
Default keyword arguments for Materials Project entry queries; any user-
supplied ``kwargs`` take precedence over these.
"""


def _attach_summary_data_to_entries(
    entries: list[ComputedEntry],
    mpr: "MPRester",
    summary_data: Iterable[str] = MPRESTER_SUMMARY_DATA,
) -> None:
    """
    Fetch ``summary_data`` fields for ``entries`` via
    ``mpr.materials.summary.search(fields=summary_data)`` and attach them in-
    place to ``entry.data["summary"]``.

    Stores values as JSON-safe dicts (via
    ``SummaryDoc.model_dump(mode="json")``) so entries round-trip cleanly
    through ``MontyEncoder`` (and ``ComputedEntry.to_json()``).
    """
    summary_data = list(summary_data)
    material_ids = [mpid for entry in entries if (mpid := entry.data.get("material_id"))]
    if material_ids:  # otherwise mp-api treats material_ids=[] as "no filter" and returns the entire DB...
        docs_by_mpid = {
            doc.material_id: doc.model_dump(mode="json")
            for doc in mpr.materials.summary.search(material_ids=material_ids, fields=summary_data)
        }
        for entry in entries:
            if doc := docs_by_mpid.get(entry.data.get("material_id")):
                # only the requested fields (``mp-api`` docs also carry e.g. ``fields_not_requested``),
                # without ``material_id`` (already in the entry data):
                entry.data["summary"] = {
                    k: doc[k] for k in summary_data if k in doc and k != "material_id"
                }


def _get_magnetic_ordering(magmoms: Iterable[float | None]) -> str:
    """
    Get the (coarse) magnetic ordering of a set of collinear site moments;
    ``"NM"`` (non-magnetic), ``"FM"`` (ferromagnetic) or ``"AFM/FiM"`` (anti-
    or ferri-magnetic), considering only moments greater than 0.5 μB (so that
    small induced moments, which can differ between functionals, are ignored).
    """
    signs = {magmom > 0 for magmom in magmoms if magmom is not None and abs(magmom) > 0.5}
    return ("NM", "FM", "AFM/FiM")[len(signs)]


def _attach_r2SCAN_magnetic_data_to_entries(entries: list[ComputedEntry], mpr: "MPRester") -> None:
    r"""
    Attach magnetic data of Materials Project (MP) r2SCAN calculations to their
    ``entries``, in-place.

    The structures of many (older) MP r2SCAN calculations lack ``magmom`` site
    properties (unlike those of GGA(+U) calculations; an MP data issue, see
    https://github.com/materialsproject/emmet/issues/1546), so these are added
    from the per-site moments in the calculation task docs
    (``output.outcar["magnetization"]``), when the task output structure
    matches the entry structure (same sites in the same order). This is skipped
    (no task docs queried) if no ``magmom``\s are missing, and so can be
    removed once fixed in the MP data. The (coarse) magnetic orderings (see
    :func:`_get_magnetic_ordering`) of the r2SCAN and (if available) GGA(+U)
    calculations of each material are also added to
    ``entry.data["magnetic_orderings"]``, as these can differ (e.g. due to
    ferromagnetic initial moments in the r2SCAN calculations).
    """
    r2SCAN_entries = [
        entry
        for entry in entries
        if entry.parameters.get("run_type") == "r2SCAN" and hasattr(entry, "structure")
    ]
    if task_ids := [  # (empty lists are treated as "no filter" by mp-api, returning the entire database)
        str(entry.data["task_id"])
        for entry in r2SCAN_entries
        if "magmom" not in entry.structure.site_properties and entry.data.get("task_id")
    ]:
        task_outputs = {
            str(doc.task_id): doc.output
            for doc in mpr.materials.tasks.search(
                task_ids=task_ids, fields=["task_id", "output.outcar", "output.structure"]
            )
        }
        for entry in r2SCAN_entries:
            output = task_outputs.get(str(entry.data.get("task_id")))
            if output is None or output.structure is None:
                continue
            magnetization = (output.outcar or {}).get("magnetization") or []
            task_structure, structure = output.structure, entry.structure
            if (
                len(magnetization) == len(structure)
                and [site.species_string for site in task_structure]
                == [site.species_string for site in structure]
                and np.allclose(task_structure.lattice.matrix, structure.lattice.matrix, atol=1e-3)
                and np.allclose(pbc_diff(task_structure.frac_coords, structure.frac_coords), 0, atol=1e-3)
            ):  # calculation task matches entry
                structure.add_site_property("magmom", [site["tot"] for site in magnetization])

    gga_orderings = {}  # material ID: {run type: magnetic ordering} of the GGA(+U) calculation
    if material_ids := [str(mpid) for entry in r2SCAN_entries if (mpid := entry.data.get("material_id"))]:
        for doc in mpr.materials.thermo.search(
            material_ids=material_ids, thermo_types=["GGA_GGA+U"], fields=["material_id", "entries"]
        ):
            doc_entries = doc.entries or {}
            run_type = "GGA+U" if "GGA+U" in doc_entries else "GGA"
            gga_structure = getattr(doc_entries.get(run_type), "structure", None)
            if gga_structure is not None and "magmom" in gga_structure.site_properties:
                gga_orderings[str(doc.material_id)] = {
                    run_type: _get_magnetic_ordering(gga_structure.site_properties["magmom"])
                }

    for entry in r2SCAN_entries:
        if "magmom" in entry.structure.site_properties:
            entry.data["magnetic_orderings"] = {
                "r2SCAN": _get_magnetic_ordering(entry.structure.site_properties["magmom"]),
                **gga_orderings.get(str(entry.data.get("material_id")), {}),
            }


def _warn_if_r2SCAN_magnetic_orderings_differ(entries: list[ComputedEntry]) -> None:
    """
    Warn if the magnetic orderings of the Materials Project r2SCAN and GGA(+U)
    calculations differ for any of ``entries`` (from
    ``entry.data["magnetic_orderings"]``; see
    :func:`_attach_r2SCAN_magnetic_data_to_entries`).
    """
    if differing := [
        f"{entry.data.get('doped_name', entry.name)} ({entry.data['material_id']}; "
        + ", ".join(f"{run_type}: {ordering}" for run_type, ordering in orderings.items())
        + ")"
        for entry in entries
        if len(set((orderings := entry.data.get("magnetic_orderings", {})).values())) > 1
    ]:
        warnings.warn(
            f"The magnetic orderings of the Materials Project (MP) r2SCAN and GGA(+U) calculations differ "
            f"for the following competing phases: {', '.join(differing)}.\nThe r2SCAN results determine "
            f"the MP energies (and thus which competing phases are selected) and the spin polarisation "
            f"settings (e.g. ``MAGMOM``) used here, but may not be the magnetic ground state (e.g. if "
            f"initialised ferromagnetically), so it is recommended to check the magnetic ordering of "
            f"these phases (e.g. comparing the energies of both orderings; the GGA(+U) structures with "
            f"magnetic moments can be obtained with ``get_entries(mpid, "
            f"additional_criteria={{'thermo_types': ['GGA_GGA+U']}})``)."
        )


def _sanitise_entry_data_keys(entries: list[ComputedEntry]) -> None:
    """
    Convert any non-JSON-serialisable ``dict`` keys in ``entry.data`` to
    strings, in-place.

    Entries from the (default) mixed GGA/GGA+U/r2SCAN Materials Project thermo
    docs carry ``entry.data["oxidation_states"]`` dicts keyed by ``Element``
    objects, which ``json``/``MontyEncoder`` cannot encode (non-string ``dict``
    keys are not JSON-serialisable), breaking JSON serialisation here.

    See https://github.com/materialsproject/emmet/issues/1511. This may no
    longer be needed if/when ``emmet`` PR #1431 (proper ``pydantic`` models for
    ``ComputedEntry`` objects and their data;
    https://github.com/materialsproject/emmet/pull/1431) is merged.
    """

    def _str_keys(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k if isinstance(k, str | int | float | None) else str(k): _str_keys(v)
                for k, v in obj.items()
            }
        # tuple -> list; serialised as a JSON array either way:
        return [_str_keys(v) for v in obj] if isinstance(obj, list | tuple) else obj

    for entry in entries:
        entry.data = _str_keys(entry.data)


def make_molecule_in_a_box(element: str) -> Structure:
    """
    Generate an X2 'molecule-in-a-box' structure for the input element X, (i.e.
    a 30 Å cuboid supercell with a single X2 molecule in the centre).

    This is the natural state of several elemental competing phases, such as
    O2, N2, H2, F2 and Cl2. Initial bond lengths are set to the experimental
    bond lengths of these gaseous molecules.

    Args:
        element (str):
            Element symbol of the molecule to generate.

    Returns:
        Structure:
            ``pymatgen`` |Structure| of the molecule in a box.
    """
    element = sub(r"\d+$", "", element)  # remove digits in case provided as X2 etc
    if element not in elemental_diatomic_bond_lengths:
        from shakenbreak.distortions import get_dimer_bond_length

        bond_length = get_dimer_bond_length(element, element)

    else:
        bond_length = elemental_diatomic_bond_lengths[element]

    lattice = np.array([[30.01, 0, 0], [0, 30.00, 0], [0, 0, 29.99]])
    return Structure(
        lattice=lattice,
        species=[element, element],
        coords=[[15, 15, 15], [15, 15, 15 + bond_length]],
        coords_are_cartesian=True,
    )


def make_molecular_entry(computed_entry: ComputedEntry) -> ComputedStructureEntry:
    """
    Generate a |ComputedStructureEntry| for a diatomic 'molecule-in-a-box' (X2)
    structure (e.g. O2, H2, Cl2, etc.), with composition and energy-per-atom
    set to match the input elemental |ComputedEntry|.

    The magnetization of the output molecular entry (as in
    ``entry.data["summary"]["total_magnetization"]``) is set to 0 for all X2
    except O2, which has a triplet ground state (S = 1) -- this is then used to
    set spin polarisation input settings (``ISPIN`` and ``NUPDOWN`` in
    ``VASP``) appropriately, with ``_set_spin_polarisation()``.

    Args:
        computed_entry (|ComputedEntry|):
            |ComputedEntry| object for a single-element entry, for which to
            generate a corresponding diatomic 'molecule-in-a-box' entry (with
            matching composition and energy-per-atom).

    Returns:
        |ComputedStructureEntry|:
            |ComputedStructureEntry| for the diatomic (X2) 'molecule-in-a-box'.
    """
    assert len(computed_entry.composition.elements) == 1  # Elemental!
    element = computed_entry.composition.elements[0].symbol
    return ComputedStructureEntry(
        structure=make_molecule_in_a_box(element),
        energy=computed_entry.energy_per_atom * 2,  # set entry energy to be hull energy
        data={
            "formula_pretty": computed_entry.data.get("formula_pretty", "N/A"),
            "energy_above_hull": 0.0,
            "nsites": 2,
            "volume": 27000,
            "formation_energy_per_atom": 0.0,
            "energy_per_atom": computed_entry.energy_per_atom,
            "nelements": 1,
            "elements": [element],
            "molecule": True,
            "material_id": "mp-0",
            "summary": {
                "band_gap": None,
                "total_magnetization": 0 if element != "O" else 2,  # O2 has a triplet ground state (S = 1)
                "theoretical": False,
                "database_IDs": {},
            },
        },
    )


def _renormalise_entry(
    entry: ComputedEntry | ComputedStructureEntry,
    renormalisation_energy_per_atom: float,
    name: str | None = None,
    description: str | None = None,
) -> ComputedEntry | ComputedStructureEntry:
    """
    Regenerate the input entry (|ComputedEntry|/|ComputedStructureEntry|) with
    an energy per atom `decreased` by ``renormalisation_energy_per_atom``, by
    appending an ``EnergyAdjustment`` object to ``entry.energy_adjustments``.

    Args:
        entry (|ComputedEntry|/|ComputedStructureEntry|):
            Input entry to renormalise.
        renormalisation_energy_per_atom (float):
            Energy to subtract from the entry's energy per atom.
        name (str):
            Name for the ``EnergyAdjustment`` object to be added to the entry.
            Default is ``None``.
        description (str):
            Description for the ``EnergyAdjustment`` object to be added to the
            entry. Default is ``None``.

    Returns:
        |ComputedEntry|/|ComputedStructureEntry|: Renormalised entry.
    """
    renormalisation_energy = -renormalisation_energy_per_atom * sum(entry.composition.values())
    if name is not None or description is not None:
        energy_adjustment = ConstantEnergyAdjustment(
            renormalisation_energy, name=name, description=description, cls=None
        )
    else:
        energy_adjustment = ManualEnergyAdjustment(renormalisation_energy)
    renormalised_entry = copy.deepcopy(entry)
    renormalised_entry.energy_adjustments += [energy_adjustment]  # includes MP corrections as desired

    return renormalised_entry


def get_chempots_from_phase_diagram(
    bulk_computed_entry: ComputedEntry, phase_diagram: PhaseDiagram
) -> dict[str, dict[Element, float]]:
    """
    Get the chemical potential limits for the bulk computed entry in the
    supplied phase diagram.

    Args:
        bulk_computed_entry (|ComputedEntry|):
            |ComputedEntry|/|ComputedStructureEntry| object for the host
            composition.
        phase_diagram (PhaseDiagram):
            |PhaseDiagram| object for the system of interest.

    Returns:
        dict:
            Dictionary of the chemical potential limits for the bulk
            computed entry in the phase diagram.
    """
    # append bulk_computed_entry to phase diagram, if not present
    entries = phase_diagram.all_entries.copy()
    if not any(
        (ent.composition == bulk_computed_entry.composition and ent.energy == bulk_computed_entry.energy)
        for ent in entries
    ):
        entries.append(
            PDEntry(
                bulk_computed_entry.composition,
                bulk_computed_entry.energy,
                attribute="Bulk Material",
            )
        )
        phase_diagram = PhaseDiagram(entries)

    return phase_diagram.get_all_chempots(bulk_computed_entry.composition.reduced_composition)


def _get_all_chemsyses(chemsys: str | list[str]) -> list[str]:
    """
    Convert a chemical system (``chemsys``) string (in the old/usual "A-B-C" or
    ["A", "B", "C"] formats, used on Materials Project website) to format
    required for the new MP API (i.e. only returns AxBy phases for "A-B", and
    no A-only or B-only phases).

    See https://github.com/materialsproject/api/issues/918
    """
    if isinstance(chemsys, str):
        chemsys = chemsys.split("-")
    elements_set = set(chemsys)  # remove duplicate elements
    return [
        "-".join(sorted(els))
        for i in range(1, len(elements_set) + 1)
        for els in itertools.combinations(elements_set, i)
    ]


def get_entries_in_chemsys(
    chemsys: str | list[str],
    api_key: str | None = None,
    energy_above_hull: float | None = None,
    bulk_composition: str | Composition | None = None,
    **kwargs: Any,
) -> list[ComputedStructureEntry]:
    r"""
    Convenience function to get a list of |ComputedStructureEntry|\s for an
    input chemical system, using ``MPRester.get_entries_in_chemsys()``.

    Automatically uses the appropriate format and syntax required for the (new)
    Materials Project (MP) API. ``chemsys = ["Li", "Fe", "O"]`` will return a
    list of all entries in the Li-Fe-O chemical system, i.e., all LixOy, FexOy,
    LixFey, LixFeyOz, Li, Fe and O phases. Extremely useful for creating phase
    diagrams of entire chemical systems.

    If ``energy_above_hull`` is supplied, then only entries with energies above
    hull (according to the MP-computed phase diagram) less than this value (in
    eV/atom) will be returned.

    By default, entries are taken from the Materials Project mixed
    GGA/GGA+U/r2SCAN thermodynamic data (``thermo_type = "GGA_GGA+U_R2SCAN"``;
    the MP default since ``mp-api`` 0.46.5), where the MP mixing scheme gives
    one corrected energy per material on a single mixed phase diagram (hull).
    See ``**kwargs`` below for querying other thermo types.

    Many (older) Materials Project r2SCAN structures lack ``magmom`` site
    properties, so these are added from the per-site magnetic moments in their
    calculation task docs, and the (coarse) magnetic orderings of the r2SCAN
    and (if available) GGA(+U) calculations of r2SCAN materials are added to
    ``entry.data["magnetic_orderings"]``.

    The output entries list is sorted by energy above hull, then by the number
    of elements in the formula, then by the position of elements in the
    periodic table (main group elements, then transition metals, sorted by
    row).

    Args:
        chemsys (str, list[str]):
            Chemical system to get entries for, in the format "A-B-C" or
            ["A", "B", "C"]. E.g. "Li-Fe-O" or ["Li", "Fe", "O"].
        api_key (str):
            Materials Project (MP) API key, needed to access the MP database to
            obtain the corresponding |ComputedStructureEntry|\s. If not
            supplied, will attempt to read from ``~/.pmgrc.yaml`` or
            ``~/.config/.pmgrc.yaml`` (under ``PMG_MAPI_KEY``) or from the
            ``MP_API_KEY`` environment variable -- see the ``doped``
            |Installation docs|.
        energy_above_hull (float):
            If supplied, only entries with energies above hull (according to
            the MP-computed phase diagram) less than this value (in eV/atom)
            will be returned. Set to 0 to only return phases on the MP convex
            hull. Default is ``None`` (i.e. all entries are returned).
        bulk_composition (str/|Composition|):
            Optional input; formula of the bulk host material, to use for
            sorting the output entries (with those matching the bulk
            composition first, among entries with equal energies above hull).
            Default is ``None``.
        **kwargs:
            Additional keyword arguments to pass to the Materials Project API
            ``get_entries_in_chemsys()`` query -- e.g.
            ``additional_criteria={"thermo_types": ["GGA_GGA+U"]}`` to query
            only GGA/GGA+U data, rather than the default mixed
            GGA/GGA+U/r2SCAN phase diagrams (``"GGA_GGA+U_R2SCAN"``; the MP
            default since ``mp-api`` 0.46.5, where the MP mixing scheme gives
            one corrected energy per material on a single mixed hull). Under
            the mixed default, any further ``additional_criteria`` (e.g.
            ``{"is_stable": True}``) are applied by ``mp-api`` as a post-hoc
            filter on the (common energy scale) chemical system entries, with
            MP's own per-material semantics; i.e. ``is_stable`` /
            ``energy_above_hull`` refer to each material's own chemical-system
            mixing frame, so for multi-element systems they can differ slightly
            from hull distances on the returned (full chemical system) phase
            diagram -- use the ``energy_above_hull`` argument here to filter on
            the latter.

    Returns:
        list[|ComputedStructureEntry|]:
            List of |ComputedStructureEntry| objects for the input chemical
            system.
    """
    kwargs = {**default_get_entries_kwargs, **kwargs}  # User-supplied kwargs win over the defaults

    from mp_api.client.mprester import MPRester  # ``mp_api`` can be slow to import; only imported if used

    with MPRester(api_key) as mpr:  # get all entries in the chemical system:
        MP_full_pd_entries = mpr.get_entries_in_chemsys(elements=chemsys, **kwargs)
        _sanitise_entry_data_keys(MP_full_pd_entries)  # Element keys in mixed thermo doc entry data
        _attach_summary_data_to_entries(MP_full_pd_entries, mpr)
        _attach_r2SCAN_magnetic_data_to_entries(MP_full_pd_entries, mpr)

    temp_phase_diagram = PhaseDiagram(MP_full_pd_entries)
    for entry in MP_full_pd_entries:
        # (re)parse energy above hull, energy per atom, formation energy and formula data fields locally,
        # so they are always present and self-consistent with the returned entry energies regardless of
        # query path -- the ``property_data`` fields come from the per-material thermo docs, whose
        # hull-referenced values (EaH, formation energy) refer to MP's per-chemical-system mixing frames
        # and so may not match the returned (full chemical system) phase diagram:
        entry.data["energy_above_hull"] = temp_phase_diagram.get_e_above_hull(entry)
        entry.data["energy_per_atom"] = entry.energy_per_atom
        entry.data["formation_energy_per_atom"] = temp_phase_diagram.get_form_energy_per_atom(entry)
        entry.data["formula_pretty"] = entry.composition.reduced_formula

    if energy_above_hull is not None:
        MP_full_pd_entries = [
            entry
            for entry in MP_full_pd_entries
            if entry.data.get("energy_above_hull", 0) <= energy_above_hull
        ]

    # sort by energy above hull, host composition?, num_species, then by periodic table positioning:
    MP_full_pd_entries.sort(key=lambda x: _entries_sort_func(x, bulk_composition=bulk_composition))

    return MP_full_pd_entries


def get_entries(
    chemsys_formula_id_criteria: str | dict[str, Any],
    api_key: str | None = None,
    bulk_composition: str | Composition | None = None,
    **kwargs: Any,
) -> list[ComputedStructureEntry]:
    r"""
    Convenience function to get a list of |ComputedStructureEntry|\s for an
    input single composition/formula, chemical system, MPID or full criteria,
    using ``MPRester.get_entries()``.

    As in :func:`get_entries_in_chemsys`, missing ``magmom`` site properties
    of Materials Project r2SCAN structures are added from their calculation
    task docs, along with ``entry.data["magnetic_orderings"]``.

    The output entries list is sorted by energy above hull, then by the number
    of elements in the formula, then by the position of elements in the
    periodic table (main group elements, then transition metals, sorted by
    row).

    Args:
        chemsys_formula_id_criteria (str/dict):
            A formula (e.g., Fe2O3), chemical system (e.g., Li-Fe-O) or MPID
            (e.g., mp-1234) or full Mongo-style dict criteria.
        api_key (str):
            Materials Project (MP) API key, needed to access the MP database to
            obtain the corresponding |ComputedStructureEntry|\s. If not
            supplied, will attempt to read from ``~/.pmgrc.yaml`` or
            ``~/.config/.pmgrc.yaml`` (under ``PMG_MAPI_KEY``) or from the
            ``MP_API_KEY`` environment variable -- see the ``doped``
            |Installation docs|.
        bulk_composition (str/|Composition|):
            Optional input; formula of the bulk host material, to use for
            sorting the output entries (with those matching the bulk
            composition first, among entries with equal energies above hull).
            Default is ``None``.
        **kwargs:
            Additional keyword arguments to pass to the Materials Project API
            ``get_entries()`` query -- e.g.
            ``additional_criteria={"thermo_types": ["GGA_GGA+U"]}`` to query
            only GGA/GGA+U data, rather than the default mixed
            GGA/GGA+U/r2SCAN phase diagrams (``"GGA_GGA+U_R2SCAN"``).

    Returns:
        list[|ComputedStructureEntry|]:
            List of |ComputedStructureEntry| objects for the input chemical
            system.
    """
    # ``mp_api`` can be slow to import; only imported if used:
    from mp_api.client.mprester import DEFAULT_THERMOTYPE_CRITERIA, MPRester

    # default the thermo type to match ``get_entries_in_chemsys()`` handling; unlike
    # ``MPRester.get_entries_in_chemsys`` (currently); plain ``MPRester.get_entries`` applies no
    # ``thermo_types`` default, and so would otherwise return multiple (inconsistent) thermo types:
    additional_criteria = {
        **DEFAULT_THERMOTYPE_CRITERIA,
        **(kwargs.pop("additional_criteria", None) or {}),
    }

    with MPRester(api_key) as mpr:
        entries = mpr.get_entries(
            chemsys_formula_id_criteria,
            additional_criteria=additional_criteria,
            **{**default_get_entries_kwargs, **kwargs},  # user-supplied kwargs (property_data etc) win
        )
        _sanitise_entry_data_keys(entries)  # Element keys in mixed thermo doc entry data
        _attach_summary_data_to_entries(entries, mpr)
        _attach_r2SCAN_magnetic_data_to_entries(entries, mpr)

    # sort by energy above hull, host composition?, num_species, then by periodic table positioning:
    entries.sort(key=lambda x: _entries_sort_func(x, bulk_composition=bulk_composition))

    return entries


def _check_MP_API_key(api_key: str | None = None) -> str | None:
    """
    Check that the Materials Project (MP) API key is valid, throwing an
    informative error if not.

    Connection issues when querying the MP API (e.g. network problems or API
    rate limits) are re-raised as is, as these do not relate to the API key.

    Args:
        api_key (str):
            Materials Project (MP) API key, needed to access the MP database
            (for phase diagram analysis, competing phase generation etc). If
            not supplied, will attempt to read from ``~/.pmgrc.yaml`` or
            ``~/.config/.pmgrc.yaml`` (under ``PMG_MAPI_KEY``) or from the
            ``MP_API_KEY`` environment variable -- see the ``doped``
            |Installation docs|.

    Returns:
        str | None:
            The Materials Project (MP) API key, if valid.
    """
    # ``mp_api`` can be slow to import; only imported if used:
    from mp_api.client.mprester import MPRester, MPRestError

    try:
        with MPRester(api_key) as mpr:
            mpr.get_entry_by_material_id("mp-1")  # check if API key is valid
    except MPRestError as mp_exc:
        if isinstance(mp_exc.__context__, RequestException):  # connection issue (network, rate limits...)
            raise

        masked_api_key = f"'{api_key[:4]}...'" if api_key else repr(api_key)  # don't print private keys
        raise ValueError(
            f"The supplied API key (either ``api_key={masked_api_key}``, the ``MP_API_KEY`` environment "
            f"variable, or 'PMG_MAPI_KEY' in ``~/.pmgrc.yaml`` or ``~/.config/.pmgrc.yaml``; in order of "
            f"precedence) is not a valid Materials Project API key, which is required for automatic "
            f"competing phase generation. See the doped installation instructions for details:\n"
            f"https://doped.readthedocs.io/en/latest/Installation.html#setup-potcars-and-materials"
            f"-project-api"
        ) from mp_exc

    return api_key


def get_MP_summary_dicts(
    entries: list[ComputedEntry] | None = None,
    chemsys: str | list[str] | None = None,
    api_key: str | None = None,
    **kwargs: Any,
) -> dict[str, dict]:
    r"""
    Get the corresponding Materials Project (MP) summary dictionaries for
    computed entries in the input ``entries`` list or ``chemsys`` chemical
    system.

    If ``entries`` is provided (which should be a list of |ComputedEntry|\s
    from the Materials Project), then only summary dictionaries in this
    chemical system which match one of these entries (based on the MPIDs given
    in ``ComputedEntry.data["material_id"]`` / ``summary_dict["material_id"]``)
    are returned.

    Args:
        entries (list[|ComputedEntry|]):
            Optional input; list of |ComputedEntry| objects for the input
            chemical system. If provided, only summary dictionaries which match
            one of these entries (based on the MPIDs given in
            ``ComputedEntry.data["material_id"]`` and
            ``summary_dict["material_id"]``) are returned.
        chemsys (str, list[str]):
            Optional input; chemical system to get entries for, in the format
            ``"A-B-C"`` or ``["A", "B", "C"]``. E.g. ``"Li-Fe-O"`` or
            ``["Li", "Fe", "O"]``. Either ``entries`` or ``chemsys`` must be
            provided!
        api_key (str):
            Materials Project (MP) API key, needed to access the MP database to
            obtain the corresponding summary dictionaries. If not supplied,
            will attempt to read from ``~/.pmgrc.yaml`` or
            ``~/.config/.pmgrc.yaml`` (under ``PMG_MAPI_KEY``) or from the
            ``MP_API_KEY`` environment variable -- see the ``doped``
            |Installation docs|.
        **kwargs:
            Additional keyword arguments to pass to the Materials Project API
            query, e.g. ``MPRester.materials.summary.search()``.

    Returns:
        dict[str, dict]:
            Dictionary of summary dictionaries for the input chemical system.
            The keys are the MPIDs (e.g. ``"mp-1234"``) and the values are the
            corresponding summary dictionaries.
    """
    _check_MP_API_key(api_key)
    if not entries and chemsys is None:
        raise ValueError("Either `entries` or `chemsys` must be provided!")

    summary_search_kwargs = {**kwargs}
    if entries:
        summary_search_kwargs["material_ids"] = [entry.data["material_id"] for entry in entries]
    elif chemsys is not None:  # convert to ``MPRester.summary.search`` chemsys format:
        summary_search_kwargs["chemsys"] = _get_all_chemsyses(chemsys)

    from mp_api.client.mprester import MPRester  # ``mp_api`` can be slow to import; only imported if used

    with MPRester(api_key) as mpr:  # ``SummaryDoc`` -> JSON-safe dict via ``model_dump(mode="json")``
        MP_doc_dicts = {
            doc.material_id: doc.model_dump(mode="json")
            for doc in mpr.materials.summary.search(**summary_search_kwargs)
        }

    if not entries:
        return MP_doc_dicts

    for entry in entries:
        entry.MP_doc_dict = MP_doc_dicts.get(entry.data["material_id"])
        if entry.MP_doc_dict is None and entry.data["material_id"] != "mp-0":
            warnings.warn(
                f"No matching summary dictionary found for entry {entry.name, entry.data['material_id']} "
                f"in the Materials Project API database."
            )

    return MP_doc_dicts


def _entries_sort_func(
    entry: ComputedEntry,
    bulk_composition: str | Composition | dict | list | None = None,
) -> tuple[float, bool, int, list[tuple[int, int, float]], str]:
    r"""
    Function to sort |ComputedEntry|\s by energy above hull, then if
    composition matches ``bulk_composition`` (if provided), then by the number
    of elements in the formula, then by the position of elements in the
    periodic table (main group elements, then transition metals, sorted by
    row), then alphabetically.

    Usage: ``entries_list.sort(key=_entries_sort_func)``

    Args:
        entry (|ComputedEntry|):
            |ComputedEntry| object to sort.
        bulk_composition (str/|Composition|/dict/list):
            Bulk composition; to sort entries matching this composition first.
            Default is ``None`` (don't sort according to this).

    Returns:
        tuple[float, bool, int, list[tuple[int, int, float]], str]:
            Sort key: energy above hull, whether the composition differs from
            the bulk composition (when ``bulk_composition`` is set), number of
            species in ``entry.name``, periodic-table ordering tuples for each
            element, then ``entry.name``.
    """
    bulk_reduced_comp = Composition(bulk_composition).reduced_composition if bulk_composition else None
    return (
        entry.data.get("energy_above_hull", 0),
        entry.composition.reduced_composition != bulk_reduced_comp,  # goes from False to True
        len(Composition(entry.name).as_dict()),
        sorted([_element_sort_func(i.symbol) for i in Composition(entry.name).elements]),
        entry.name,
    )


def prune_entries_to_border_candidates(
    entries: list[ComputedEntry],
    bulk_computed_entry: ComputedEntry,
    phase_diagram: PhaseDiagram | None = None,
    energy_above_hull: float = 0.05,
) -> list[ComputedEntry]:
    r"""
    Given an input list of |ComputedEntry|/|ComputedStructureEntry|\s
    (``entries``) and a single entry for the host material
    (``bulk_computed_entry``), returns the subset of entries which `could`
    border the host on the phase diagram (and therefore be a competing phase
    which determines the host chemical potential limits), allowing for an error
    tolerance (i.e. for the semi-local (mixed GGA/GGA+U/r2SCAN) DFT database
    energies (``energy_above_hull``; 0.05 eV/atom by default)).

    If ``phase_diagram`` is provided then this is used as the reference phase
    diagram, otherwise it is generated from ``entries`` and
    ``bulk_computed_entry``.

    Args:
        entries (list[|ComputedEntry|]):
            List of |ComputedEntry| objects to prune down to potential host
            border candidates on the phase diagram.
        bulk_computed_entry (|ComputedEntry|):
            |ComputedEntry| object for the host material.
        phase_diagram (PhaseDiagram):
            Optional input; |PhaseDiagram| object for the system of interest.
            If provided, this is used as the reference phase diagram from which
            to determine the (potential) chemical potential limits, otherwise
            it is generated from ``entries`` and ``bulk_computed_entry``.
        energy_above_hull (float):
            Maximum energy above hull (in eV/atom) of Materials Project entries
            to be considered as competing phases. This is an uncertainty range
            for the MP-calculated formation energies (mixed GGA/GGA+U/r2SCAN
            data by default), which may not be accurate due to functional
            choice (semi-local DFT vs hybrid DFT / RPA etc.), lack of vdW
            corrections etc. All phases that would border the host material on
            the phase diagram, if their relative energy was downshifted by
            ``energy_above_hull``, are included.
            (Default is 0.05 eV/atom).

    Returns:
        list[|ComputedEntry|]:
            List of all |ComputedEntry| objects in ``entries`` which could
            border the host material on the phase diagram (and thus set the
            chemical potential limits), if their relative energy was
            downshifted by ``energy_above_hull`` eV/atom.
    """
    if not phase_diagram:
        phase_diagram = PhaseDiagram(
            [bulk_computed_entry, *[entry for entry in entries if entry != bulk_computed_entry]]
        )

    # cull to only include any phases that would border the host material on the phase
    # diagram, if their relative energy was downshifted by ``energy_above_hull``:
    MP_chempots = get_chempots_from_phase_diagram(bulk_computed_entry, phase_diagram)
    MP_bordering_phases = {phase for limit in MP_chempots for phase in limit.split("-")}
    bordering_entries = [
        entry for entry in entries if entry.name in MP_bordering_phases or entry.is_element
    ]
    # for determining phases which alter the chemical potential limits when renormalised, only need to
    # retain the EaH=0 entries from above, so we use this reduced PD to save compute time when looping
    # below:
    reduced_pd_entries = {
        entry for entry in bordering_entries if entry.data.get("energy_above_hull", 0) == 0
    }

    # then add any other phases that would border the host material on the phase diagram, if their
    # relative energy was downshifted by ``energy_above_hull``:
    # only check if not already bordering (all phases with bordering compositions are included above):
    entries_to_test = [
        entry for entry in entries if entry.name not in MP_bordering_phases and not entry.is_element
    ]
    entries_to_test.sort(key=_entries_sort_func)  # sort by energy above hull
    # to save unnecessary looping, whenever we encounter a phase that is not being added to the border
    # candidates list, skip all following phases with this composition (because they have higher
    # energies above hull (because we've sorted by this) and so will also not border the host):
    compositions_to_skip = []
    for entry in entries_to_test:
        if entry.name not in compositions_to_skip:
            # decrease entry energy per atom by ``energy_above_hull`` eV/atom
            renormalised_entry = _renormalise_entry(entry, energy_above_hull)
            new_phase_diagram = PhaseDiagram(
                [*reduced_pd_entries, bulk_computed_entry, renormalised_entry]
            )
            shifted_MP_chempots = get_chempots_from_phase_diagram(bulk_computed_entry, new_phase_diagram)
            shifted_MP_bordering_phases = {
                phase for limit in shifted_MP_chempots for phase in limit.split("-")
            }

            if shifted_MP_bordering_phases != MP_bordering_phases:  # new bordering phase, add to list
                bordering_entries.append(entry)
            else:
                compositions_to_skip.append(entry.name)

    return bordering_entries


@cache
def _known_MP_ground_states() -> dict[Composition, frozenset[str]]:
    """
    Load the ``known_MP_ground_states.yaml`` data file as a mapping of reduced
    |Composition| to the set of Materials Project IDs to retain when
    ``expected_polymorphs=True`` in |CompetingPhases|.
    """
    raw: dict[str, list[str]] = loadfn(
        str(Path(__file__).parent / "utils" / "known_MP_ground_states.yaml")
    )
    return {Composition(formula).reduced_composition: frozenset(mpids) for formula, mpids in raw.items()}


def prune_to_expected_polymorphs(entries: list[ComputedEntry]) -> list[ComputedEntry]:
    r"""
    For each composition listed in |known_MP_ground_states.yaml|, retain only
    the lowest energy-above-hull entry plus any entries whose Materials Project
    ID is included in the listed set; entries for compositions not listed in
    the data file are returned unchanged.

    Args:
        entries (list[|ComputedEntry|]):
            Input list of |ComputedEntry| objects to prune.

    Returns:
        list[|ComputedEntry|]:
            Pruned list of entries.
    """
    known = _known_MP_ground_states()
    grouped: dict[Composition, list[ComputedEntry]] = defaultdict(list)
    for entry in entries:
        grouped[entry.composition.reduced_composition].append(entry)

    pruned: list[ComputedEntry] = []
    for reduced_comp, comp_entries in grouped.items():
        if reduced_comp not in known:
            pruned.extend(comp_entries)
            continue

        allowed_mpids = known[reduced_comp]  # Materials Project IDs to retain
        lowest = min(comp_entries, key=lambda e: e.data.get("energy_above_hull", float("inf")))
        pruned.extend(e for e in comp_entries if e is lowest or e.data.get("material_id") in allowed_mpids)

    return pruned


def _warn_if_many_polymorphs_per_composition(entries: list[ComputedEntry], threshold: int = 5) -> None:
    """
    Warn if any composition in ``entries`` has more than ``threshold``
    polymorphs, suggesting that the user prune them using knowledge of the
    expected ground-state / room-temperature phase(s).
    """
    comp_counts = Counter(entry.composition.reduced_formula for entry in entries)
    many_polymorphs = {comp: n for comp, n in comp_counts.items() if n > threshold}
    if not many_polymorphs:
        return

    details = ", ".join(f"{comp} ({n})" for comp, n in many_polymorphs.items())
    warnings.warn(
        f"The following competing phase composition(s) have more than {threshold} entries to consider: "
        f"{details}. While often unavoidable (e.g. for chemical systems with many low-energy "
        f"polymorphs/allotropes), in some cases knowledge of the expected ground-state phase(s) can be "
        f"used to prune these entries and minimise costs. See the discussion and examples at "
        f"https://doped.readthedocs.io/en/latest/chemical_potentials_tutorial.html"
        f"#chemical-systems-with-many-polymorphs"
    )


def get_and_set_competing_phase_name(
    entry: ComputedStructureEntry | ComputedEntry,
    regenerate: bool = False,
    ndigits: int = 3,
) -> str:
    """
    Get the ``doped`` name for a competing phase entry from the Materials
    Project (MP) database.

    The default naming convention in ``doped`` for competing phases is:
    ``"{Chemical Formula}_{Space Group}_EaH_{MP Energy above Hull}"``. This is
    stored in the ``entry.data["doped_name"]`` key-value pair. If this value is
    already set, then this function just returns the previously-generated
    ``doped`` name, unless ``regenerate=True``.

    Args:
        entry (|ComputedStructureEntry|, |ComputedEntry|):
            ``pymatgen`` |ComputedStructureEntry| object for the competing
            phase.
        regenerate (bool):
            Whether to regenerate the ``doped`` name for the competing phase,
            if ``entry.data["doped_name"]`` already set. Default is ``False``.
        ndigits (int):
            Number of digits to round the energy above hull value (in eV/atom)
            to. Default is 3.

    Returns:
        doped_name (str):
            The ``doped`` name for the competing phase.
    """
    if not entry.data.get("doped_name") or regenerate:  # not set, so generate
        rounded_eah = round(entry.data.get("energy_above_hull", 0), ndigits)

        if np.isclose(rounded_eah, 0):
            rounded_eah = 0

        if entry.data.get("molecule"):
            space_group = "mmm"  # just point group
        elif hasattr(entry, "structure"):
            space_group = entry.structure.get_space_group_info(symprec=0.1)[0]
        else:
            space_group = "NA"
        entry.data["doped_name"] = f"{entry.name}_{space_group}_EaH_{rounded_eah}"

    return entry.data.get("doped_name")


def _nominal_structure_for_input_writing(composition: Composition) -> Structure:
    """
    Build a sparse cubic cell with the correct stoichiometry so VASP input sets
    can be written when an entry has no crystal structure (e.g. MP-missing host
    composition represented only by a hull-energy |ComputedEntry|).
    """
    reduced_comp = Composition(composition.get_integer_formula_and_factor()[0])  # Li0.5CoO2 -> LiCo2O4
    species: list[Element | str] = []
    for element in sorted(reduced_comp.elements, key=lambda el: el.symbol):
        species.extend([element] * round(reduced_comp[element]))

    lattice_parameter = 100.0
    site_spacing = lattice_parameter / len(species)
    cart_coords = [
        [site_spacing * (i + 1), lattice_parameter / 2, lattice_parameter / 2] for i in range(len(species))
    ]
    return Structure(
        lattice=Lattice.cubic(lattice_parameter),
        species=species,
        coords=cart_coords,
        coords_are_cartesian=True,
        properties={"_is_nominal_structure": True},
    )


def _get_cleaned_magmoms(structure: Structure, tol: float = 0.1) -> NDArray:
    """
    Get the (collinear) ``magmom`` site properties of ``structure`` with
    numerical noise removed, so that this noise (common in Materials Project
    structures) is not mistaken for magnetic ordering.

    Moments with magnitudes below ``tol`` (in μB) are set to zero, then the
    moments of each species are clustered (splitting the sorted moments
    wherever consecutive values differ by more than ``tol``), with each cluster
    set to its mean (rounded to 2 decimal places). All moments are then flipped
    if their sum is negative (an equivalent magnetic state), to match the sign
    of the (absolute) Materials Project total magnetizations.

    Args:
        structure (|Structure|):
            |Structure| with ``magmom`` site properties.
        tol (float):
            Noise tolerance for the moments, in μB. Default is 0.1.

    Returns:
        NDArray: The cleaned moments, in site order.
    """
    magmoms = np.array([float(magmom or 0) for magmom in structure.site_properties["magmom"]])
    magmoms[np.abs(magmoms) < tol] = 0
    species = np.array([site.species_string for site in structure])
    for species_string in np.unique(species):
        indices = np.flatnonzero(species == species_string)
        indices = indices[np.argsort(magmoms[indices])]
        for cluster in np.split(indices, np.flatnonzero(np.diff(magmoms[indices]) > tol) + 1):
            magmoms[cluster] = round(magmoms[cluster].mean(), 2) + 0.0  # + 0.0 to avoid -0.0

    return 0.0 - magmoms if magmoms.sum() < -tol else magmoms  # (0.0 - to avoid -0.0)


def _get_competing_phase_structure(structure: Structure) -> Structure:
    r"""
    Get the structure to use for calculations of a (crystalline) competing
    phase; the smallest cell which retains its magnetic ordering, cleaned with
    :func:`~doped.utils.symmetry.get_clean_structure` (standardised lattice
    orientation and site ordering) and Niggli-reduced if very skewed.

    If ``structure`` has (collinear) ``magmom`` site properties, the primitive
    cell compatible with its (noise-cleaned) magnetic moments is used, with
    these cleaned moments set as its ``magmom`` site properties. Otherwise its
    magnetic ordering is unknown, so the input cell (which may be a magnetic
    supercell) is kept (without ``magmom``\s) if it has non-collinear
    ``magmom``\s or contains any `d`/`f`-block elements, else the primitive
    structure is used.

    The standardised cells from ``get_clean_structure()`` are not necessarily
    Niggli-reduced; e.g. the ``a = b = c`` setting of rhombohedral lattices is
    used, which keeps Γ-centred `k`-point meshes symmetric (and so reduces the
    number of irreducible `k`-points), but for very skewed cells gives
    inefficiently large FFT grids (which scale with the product of lattice
    vector lengths) and warnings from GPAW. Thus the cell is Niggli-reduced if
    any lattice angles are outside 40-140° (matching the GPAW warning
    criterion).

    Args:
        structure (|Structure|):
            |Structure| of the competing phase.

    Returns:
        |Structure|: The |Structure| to use for calculations.
    """
    magmoms = structure.site_properties.get("magmom")
    bare_structure = Structure(structure.lattice, structure.species_and_occu, structure.frac_coords)
    if magmoms is None or not all(magmom is None or isinstance(magmom, Real) for magmom in magmoms):
        # no (collinear) magmoms, so keep the cell (without magmoms) if it could be a magnetic supercell:
        if magmoms is not None or any(el.block in {"d", "f"} for el in structure.composition.elements):
            cell = get_clean_structure(bare_structure)
        else:
            cell = get_primitive_structure(bare_structure)

    else:
        magmoms = _get_cleaned_magmoms(structure).tolist()
        species_strings = [site.species_string for site in structure]
        species_magmoms = dict(zip(species_strings, magmoms, strict=True))
        if magmoms == [species_magmoms[species_string] for species_string in species_strings]:
            # moments are uniform for each species (e.g. non- or ferro-magnetic), so the magnetic primitive
            # cell is the structural primitive cell:
            cell = get_primitive_structure(bare_structure)
            cell.add_site_property("magmom", [species_magmoms[site.species_string] for site in cell])

        else:  # get the primitive cell compatible with the magnetic ordering (which ``pymatgen``'s
            # primitive cell search respects with ``use_site_props=True``), with the tolerance (0.01 Å) of
            # ``doped``'s ``get_primitive_structure()``:
            bare_structure.add_site_property("magmom", magmoms)
            cell = get_clean_structure(
                bare_structure.get_primitive_structure(tolerance=0.01, use_site_props=True)
            )

    assert isinstance(cell, Structure)  # return_T = False
    if all(40 < angle < 140 for angle in cell.lattice.angles):  # not very skewed, keep (see docstring)
        return cell
    return get_clean_structure(cell.get_reduced_structure())


def _get_competing_phase_folder_name(
    entry: ComputedStructureEntry | ComputedEntry,
    regenerate: bool = False,
    ndigits: int = 3,
) -> str:
    """
    Get the ``doped`` `folder` name for a competing phase entry from the
    Materials Project (MP) database, handling the possibility of slashes ("/")
    in the formula name (due to space group symbols such as C2/m, P2_1/c etc.)
    by removing them (-> C2m, P2_1c etc.).

    The default naming convention in ``doped`` for competing phases is:
    ``"{Chemical Formula}_{Space Group}_EaH_{MP Energy above Hull}"``, which is
    stored in the ``entry.data["doped_name"]`` key-value pair. If this value is
    already set, then this function just returns the previously-generated
    ``doped`` name, unless ``regenerate=True``.

    Args:
        entry (|ComputedStructureEntry|, |ComputedEntry|):
            ``pymatgen`` |ComputedStructureEntry| object for the competing
            phase.
        regenerate (bool):
            Whether to regenerate the ``doped`` name for the competing phase,
            if ``entry.data["doped_name"]`` already set. Default is ``False``.
        ndigits (int):
            Number of digits to round the energy above hull value (in eV/atom)
            to. Default is 3.

    Returns:
        folder_name (str):
            The ``doped`` `folder` name for the competing phase, to use
            when generating calculation inputs.
    """
    return get_and_set_competing_phase_name(entry, regenerate=regenerate, ndigits=ndigits).replace("/", "")


def _name_entries_and_handle_duplicates(
    entries: list[ComputedStructureEntry | ComputedEntry],
) -> None:
    """
    Set ``entry.data["doped_name"]`` for each |ComputedEntry| in ``entries``,
    using ``get_and_set_competing_phase_name``, increasing ``ndigits``
    (rounding for energy above hull in name) dynamically from 3 -> 4 -> 5 on
    any entries with duplicate names, then appending the MP material IDs of any
    remaining duplicates (i.e. near-degenerate entries whose energies above
    hull match to 5 decimal places), to ensure unique naming.
    """
    ndigits = 3
    entry_names = [get_and_set_competing_phase_name(entry, ndigits=ndigits) for entry in entries]
    while duplicate_entries := [
        entries[i] for i, name in enumerate(entry_names) if entry_names.count(name) > 1
    ]:
        ndigits += 1
        if ndigits > 5:  # EaH rounding cannot separate near-degenerate entries; append MP IDs
            for entry in duplicate_entries:
                mpid = entry.data.get("material_id") or str(entry.entry_id)
                entry.data["doped_name"] = f"{get_and_set_competing_phase_name(entry)}_{mpid}"
            entry_names = [get_and_set_competing_phase_name(entry) for entry in entries]
            for i, name in enumerate(entry_names):  # same ``material_id`` (e.g. one material via...
                # ...multiple thermo types)? -- append the (run-type-suffixed, unique) entry id:
                if entry_names.count(name) > 1 and entries[i].entry_id:
                    entries[i].data["doped_name"] = f"{name}_{entries[i].entry_id}"
            break

        # regenerate names for duplicates only; ``entry_names`` then picks up the set values via
        # ``regenerate=False`` (which returns the already-updated ``entry.data["doped_name"]``):
        for entry in duplicate_entries:
            get_and_set_competing_phase_name(entry, regenerate=True, ndigits=ndigits)
        entry_names = [get_and_set_competing_phase_name(entry, regenerate=False) for entry in entries]


class _EntriesMixin:
    """
    Dict-like access to competing phase ``entries`` by ``doped`` name
    (``entry.data["doped_name"]``), plus list-style integer/slice indexing;
    shared by |CompetingPhases| and |CompetingPhasesAnalyzer|.
    """

    if TYPE_CHECKING:  # type-only declaration (set by the subclass ``__init__``); hidden from autodoc...
        entries: list[ComputedEntry]  # ... so documented once, in the class docstring ``Key Attributes``

    @property
    def entries_dict(self) -> dict[str, ComputedEntry]:
        """
        Mapping of ``doped`` competing phase names to entries.
        """
        entries_dict: dict[str, ComputedEntry] = {}
        for entry in self.entries:
            doped_name = get_and_set_competing_phase_name(entry, regenerate=False)
            if doped_name in entries_dict:
                raise KeyError(
                    f"Duplicate competing phase key encountered in `self.entries`: {doped_name}. "
                    "Please regenerate entries / entry names to ensure uniqueness."
                )
            entries_dict[doped_name] = entry
        return entries_dict

    def __getattr__(self, attr: str) -> Any:
        """
        Redirect unknown attribute/method lookups to the entries dictionary.
        """
        # ``__getattr__`` is only called when normal lookup has already failed (including when the
        # ``entries_dict`` property itself raises ``AttributeError``, e.g. ``entries`` not yet set on a
        # partially-initialised object), so guard against infinite recursion:
        if attr in ("entries", "entries_dict"):
            raise AttributeError(attr)
        if attr in ("pop", "popitem", "update", "clear", "setdefault"):  # would mutate a temporary dict
            raise AttributeError(f"'{type(self).__name__}' has no '{attr}' method; modify `entries`.")
        return getattr(self.entries_dict, attr)

    @overload
    def __getitem__(self, key: str | int) -> ComputedEntry: ...

    @overload
    def __getitem__(self, key: slice) -> list[ComputedEntry]: ...

    def __getitem__(self, key: str | int | slice) -> ComputedEntry | list[ComputedEntry]:
        """
        Make the object subscriptable.

        String keys index by ``entry.data["doped_name"]`` (dict-like), while
        integer / slice keys use list-style indexing on ``self.entries``.
        """
        if isinstance(key, str):
            return self.entries_dict[key]
        return self.entries[key]  # integer / slice keys; apply to ``entries`` list

    def __contains__(self, item: str | ComputedEntry) -> bool:
        """
        Return ``True`` if ``item`` is in the entries.

        For string inputs this checks ``entry.data["doped_name"]`` keys, while
        for non-strings this falls back to list-style membership in
        ``self.entries``.
        """
        if isinstance(item, str):
            return item in self.entries_dict
        return item in self.entries

    def __len__(self) -> int:
        """
        Return the number of competing phase entries.
        """
        return len(self.entries)

    def __iter__(self) -> Iterator[str]:
        """
        Return an iterator over ``entry.data["doped_name"]`` keys.
        """
        return iter(self.entries_dict)


class CompetingPhases(_EntriesMixin, MSONable):
    def __init__(
        self,
        composition: str | Composition | Structure,
        energy_above_hull: float = 0.05,
        extrinsic: str | Element | Iterable[str] | Iterable[Element] | None = None,
        full_phase_diagram: bool = False,
        single_extrinsic_phase_limits: bool = False,
        codoping: bool = False,
        expected_polymorphs: bool = False,
        MP_doc_dicts: bool = False,
        api_key: str | None = None,
        **kwargs: Any,
    ):
        """
        Class to generate VASP input files for competing phases on the phase
        diagram for the host material (and any extrinsic (dopant/impurity)
        elements), which determine the chemical potential limits for elements
        in that compound.

        For this, the Materials Project (MP) database is queried using the
        ``MPRester`` API, and any calculated compounds which `could` border the
        host material within an error tolerance for the semi-local DFT (mixed
        GGA/GGA+U/r2SCAN) database energies (``energy_above_hull``, 0.05
        eV/atom by default) are generated, along with the elemental reference
        phases. Diatomic gaseous molecules are generated as molecules-in-a-box
        as appropriate (e.g. for O2, F2, H2 etc).

        Materials Project energies are taken from the mixed GGA/GGA+U/r2SCAN
        thermodynamic data by default (``thermo_type = "GGA_GGA+U_R2SCAN"``;
        the MP default since ``mp-api`` 0.46.5), where the MP mixing scheme
        gives one corrected energy per material on a single mixed phase diagram
        (hull). Other thermo types (e.g. GGA/GGA+U-only or r2SCAN-only data)
        can be queried by passing e.g. ``additional_criteria={"thermo_types":
        ["GGA_GGA+U"]}`` via ``**kwargs``.

        Often ``energy_above_hull`` can be lowered (e.g. to ``0``) to reduce
        the number of calculations while retaining good accuracy relative to
        the typical error of defect calculations.

        The default ``energy_above_hull`` of 50 meV/atom works well in
        accounting for MP formation energy inaccuracies in most known cases.
        However, some critical thinking is key (as always!) and so if there are
        any obvious missing phases or known failures of the Materials Project
        energetics in your chemical space of interest, you should adjust this
        parameter to account for this (or alternatively manually include these
        known missing phases in your competing phase calculations, to be
        included in parsing and chemical potential analysis later on).

        Particular attention should be paid for materials containing transition
        metals, (inter)metallic systems, mixed oxidation states, van der Waals
        (vdW) binding and/or large spin-orbit coupling (SOC) effects, for which
        the Materials Project energetics are typically less reliable. The mixed
        GGA/GGA+U/r2SCAN data (the current default) improves on the older
        GGA/GGA+U-only energetics in many such cases, but can still be
        inaccurate under various circumstances.

        Calculation inputs are generated for the primitive cells of the
        competing phases which retain their magnetic ordering (according to the
        Materials Project magnetic moments, after removing numerical noise), in
        standardised form (Niggli-reduced if very skewed), with spin
        polarisation settings set accordingly. Magnetic moments missing from
        (older) Materials Project r2SCAN structures are taken from their
        calculation task docs, and when no magnetic moments are available, the
        Materials Project cell is used for phases containing `d`/`f`-block
        elements, as it may be a magnetic supercell. Warnings are given if the
        magnetic orderings of the Materials Project r2SCAN and GGA(+U)
        calculations differ for any competing phases, when using r2SCAN data,
        or if a host |Structure| without ``magmom`` site properties is supplied
        for a magnetic host (as any non-ferromagnetic ordering is then not
        retained).

        Args:
            composition (str, |Composition|, |Structure|):
                Composition of the host material (e.g. ``'LiFePO4'``, or
                ``Composition('LiFePO4')``, or ``Composition({"Li":1, "Fe":1,
                "P":1, "O":4})``). Alternatively a ``pymatgen`` |Structure|
                object for the host material can be supplied (recommended), in
                which case the primitive structure (retaining any magnetic
                ordering, if ``magmom`` site properties are present) will be
                used as the only host composition phase, reducing the number of
                calculations. It is matched to the Materials Project entries
                for the host composition (preferentially those within
                ``energy_above_hull``), with the data of the matching entry (or
                the lowest energy one, if none match) being used for it.
            energy_above_hull (float):
                Maximum energy above hull (in eV/atom) of Materials Project
                entries to be considered as competing phases. This is an
                uncertainty range for the MP-calculated formation energies
                (mixed GGA/GGA+U/r2SCAN data by default), which may not be
                accurate due to functional choice (semi-local vs hybrid DFT /
                RPA / CCSD), lack of vdW corrections etc.
                All phases that would border the host material on the phase
                diagram, if their relative energy was downshifted by
                ``energy_above_hull``, are included.
                Often ``energy_above_hull`` can be lowered (e.g. to ``0``) to
                reduce the number of calculations while retaining good accuracy
                relative to the typical error of defect calculations.
                (Default is 0.05 eV/atom).
            extrinsic (str | Element | Iterable[str] | Iterable[Element] | None):
                Extrinsic dopant/impurity species to consider, to generate the
                relevant competing phases to additionally determine their
                chemical potential limits within the host. Can be a single
                element as a string (e.g. "Mg") or an iterable of element
                strings (list, set, tuple, dict) (e.g. ["Mg", "Na"]). All
                entries are taken from a single MP query over the full
                (host + extrinsic) chemical system, so intrinsic and extrinsic
                entries share one common energy scale; as the MP mixing-scheme
                energy frame is chemical-system-dependent, the intrinsic
                entries (and their energies above hull, and so which low-energy
                polymorphs fall within ``energy_above_hull``) can then differ
                from those of an intrinsic-only query in some cases.
            full_phase_diagram (bool):
                If ``True``, include all phases on the MP phase diagram (with
                energy above hull < ``energy_above_hull`` eV/atom) for the
                chemical system of the input composition and any extrinsic
                species. Typically not recommended. If ``False`` (default),
                only includes phases that `would` border the host material on
                the phase diagram (and thus set the chemical potential limits),
                if their relative energy was downshifted by
                ``energy_above_hull`` eV/atom. (Default is ``False``).
            single_extrinsic_phase_limits (bool):
                If ``True``, and ``extrinsic`` is not ``None``, only consider
                chemical potential limits where the host composition borders a
                maximum of 1 extrinsic phase (composition with extrinsic
                element(s)). This is an approximation that can reduce the
                number of extrinsic phases to consider (to reduce computational
                costs, e.g. when considering many possible extrinsic dopants /
                impurities), while often (but not always) being `reasonably`
                accurate for dilute extrinsic concentrations. Default is
                ``False``.
            codoping (bool):
                Whether to consider extrinsic competing phases containing
                `multiple` extrinsic species (e.g. ``KInO2`` as a potential
                competing phase for ``BaSnO3`` with ``K`` and ``In`` extrinsic
                species). Usually only relevant under high (non-dilute)
                co-doping concentrations. Ignored if ``extrinsic`` is a single
                element. If set to ``True`` (and multiple extrinsic species
                present), then ``single_extrinsic_phase_limits`` is forced to
                be ``False``. Default is ``False``.
            expected_polymorphs (bool):
                If ``True``, prune competing phase entries to expected
                ground-state / room-temperature polymorphs for compositions
                listed in |known_MP_ground_states.yaml| (common elements and
                oxides with many low-energy polymorphs on the MP database, and
                known ground-state phases). For each listed composition, only
                the lowest MP energy-above-hull entry plus any entries whose
                Materials Project ID is in the listed set are retained. See
                :doc:`known_MP_ground_states` for the rationale and citations
                behind each composition's curated set. See the
                :ref:`chemical_potentials_tutorial:Chemical Systems with Many Polymorphs`
                section of the competing phases tutorial for discussion and
                examples. Default is ``False``.
            MP_doc_dicts (bool):
                If ``True``, also queries the Materials Project (MP) for
                summary doc dicts with ``MPRester.summary_search()`` for the
                competing phase entries, and stores them in
                ``CompetingPhases.MP_doc_dicts``. Default is ``False``.
            api_key (str):
                Materials Project (MP) API key, needed to access the MP
                database for competing phase generation. If not supplied, will
                attempt to read from ``~/.pmgrc.yaml`` or
                ``~/.config/.pmgrc.yaml`` (under ``PMG_MAPI_KEY``) or from the
                ``MP_API_KEY`` environment variable -- see the ``doped``
                |Installation docs|.
            **kwargs:
                Additional keyword arguments to pass to the Materials Project
                API ``get_entries_in_chemsys()`` query used to pull competing
                phase entries -- e.g. ``additional_criteria={"thermo_types":
                ["GGA_GGA+U"]}`` to query only GGA/GGA+U data, rather than the
                default mixed GGA/GGA+U/r2SCAN phase diagrams
                (``"GGA_GGA+U_R2SCAN"``). Under the mixed default, any further
                ``additional_criteria`` (e.g. ``{"is_stable": True}``) are
                applied by ``mp-api`` as a post-hoc filter on the (common
                energy scale) chemical system entries (see
                :func:`get_entries_in_chemsys`).

        Key Attributes:
            entries (list[|ComputedEntry|]):
                Final list of competing phase entries (intrinsic and, if
                requested, extrinsic) to consider for chemical potential
                analysis.
            intrinsic_entries (list[|ComputedEntry|]):
                Subset of ``entries`` corresponding to phases in the host
                (intrinsic) chemical system only (no extrinsic species).
            extrinsic_entries (list[|ComputedEntry|]):
                Subset of ``entries`` corresponding to phases containing one
                or more extrinsic species. Empty if ``extrinsic`` is ``None``.
            metallic_entries / nonmetallic_entries / molecular_entries (list[|ComputedEntry|]):
                Properties returning the subsets of ``entries`` that are
                metallic, non-metallic (according to the Materials Project band
                gap values), or diatomic molecules (generated by ``doped``),
                respectively (used to set smearing parameters, `k`-point
                convergence ranges etc. when writing calculation input files).
            composition (|Composition|):
                ``pymatgen`` |Composition| of the host material.
            bulk_structure (|Structure| | None):
                Primitive ``pymatgen`` |Structure| of the host (if a
                |Structure| was supplied as ``composition``), else ``None``.
            intrinsic_elements (list[str]):
                Element symbols of the host composition.
            extrinsic_elements (list[str]):
                Element symbols of the extrinsic species (empty when
                ``extrinsic`` is ``None``).
            MP_full_pd_entries (list[|ComputedStructureEntry|]):
                All Materials Project entries in the (intrinsic + extrinsic)
                chemical system with energy above hull < ``energy_above_hull``
                (including any multi-extrinsic "codoping" phases, which are
                excluded from the calculation ``entries`` unless
                ``codoping=True``), used to build ``MP_full_pd``. All entries
                come from a single MP query over the full chemical system,
                sharing one common, self-consistent energy scale.
            MP_full_pd (|PhaseDiagram|):
                ``pymatgen`` |PhaseDiagram| built from ``MP_full_pd_entries``.
            MP_intrinsic_full_pd_entries (list[|ComputedStructureEntry|]):
                ``MP_full_pd_entries`` restricted to the intrinsic chemical
                system (only set when ``extrinsic`` is ``None``).
            MP_bulk_computed_entry (|ComputedStructureEntry|):
                Materials Project |ComputedStructureEntry| for the host
                composition (or a hull-energy placeholder if not present on
                MP). If MP-unstable, a copy of this entry is used, downshifted
                to the convex hull, to determine the competing phases.
            MP_doc_dicts (dict[str, dict]):
                Materials Project summary dictionaries for ``self.entries``,
                keyed by Materials Project ID (empty unless
                ``MP_doc_dicts=True``).
            intrinsic_MP_doc_dicts (dict[str, dict]):
                Materials Project summary dictionaries for
                ``self.intrinsic_entries`` only (set when ``MP_doc_dicts=True``
                and extrinsic species are present).
            X (Any):
                Stored constructor (initialisation) arguments, for reference.
                e.g. ``CompetingPhases.energy_above_hull``. See ``Args``.
            _get_entries_kwargs (dict):
                ``**kwargs`` passed to the MP ``get_entries_in_chemsys()``
                query; see ``Args``.
        """
        if "full_sub_approach" in kwargs:  # TODO: remove in v4.1
            raise ValueError(
                "`full_sub_approach` was renamed to `single_extrinsic_phase_limits` in doped v4.0, "
                "with inverted polarity (``full_sub_approach=True`` corresponds to "
                "``single_extrinsic_phase_limits=False``). The default has also changed: "
                "``single_extrinsic_phase_limits=False`` is now the default and recommended approach."
            )
        self.energy_above_hull = energy_above_hull  # store parameters for reference
        self.full_phase_diagram = full_phase_diagram
        self.extrinsic = extrinsic
        self.codoping = codoping
        self.single_extrinsic_phase_limits = single_extrinsic_phase_limits
        self.expected_polymorphs = expected_polymorphs
        _check_MP_API_key(api_key)
        self.api_key = api_key
        self._get_entries_kwargs = kwargs

        if isinstance(composition, Structure):
            composition = composition.copy().remove_oxidation_states()  # these break phase diagrams
            primitive_structure = (  # retaining any magnetic ordering
                _get_competing_phase_structure(composition)
                if "magmom" in composition.site_properties
                else get_primitive_structure(composition)
            )
            self.bulk_structure = (  # use primitive structure if input is not primitive
                primitive_structure if len(primitive_structure) < len(composition) else composition
            )
            self.composition = self.bulk_structure.composition

        else:
            self.bulk_structure = None
            self.composition = Composition(composition)

        self.intrinsic_elements = [s.symbol for s in self.composition.reduced_composition.elements]

        # parse & validate any extrinsic species first, for the single chemsys query below:
        extrinsic = [extrinsic] if isinstance(extrinsic, str | Element) else extrinsic or []
        self.extrinsic_elements = list(dict.fromkeys(Element(el).symbol for el in extrinsic))  # unique
        if ext_int_overlap := [el for el in self.extrinsic_elements if el in self.intrinsic_elements]:
            raise ValueError(
                f"Extrinsic species {ext_int_overlap} are already present in the host composition "
                f"({self.composition}), and so cannot be considered as extrinsic species!"
            )
        codoping = self.codoping and len(self.extrinsic_elements) > 1  # ignored for a single element
        if codoping:  # codoping implies no single-extrinsic-phase limits
            self.single_extrinsic_phase_limits = False

        # now we use a single MP query over the full (host + extrinsic) chemical system, so that all
        # intrinsic and extrinsic entries share one common, self-consistent energy scale (the
        # GGA(+U)/r2SCAN mixing scheme energy frame is chemical-system-dependent). Fetched unpruned (no
        # ``energy_above_hull`` filter) so the host composition entries are always included (for the
        # unstable-host fallback below) on the same energy scale, `then` pruned to EaH < energy_above_hull:
        all_chemsys_entries = get_entries_in_chemsys(
            self.intrinsic_elements + self.extrinsic_elements,
            api_key=self.api_key,
            bulk_composition=self.composition.reduced_formula,  # for sorting
            **self._get_entries_kwargs,
        )
        intrinsic_el_set = {Element(el) for el in self.intrinsic_elements}
        self.MP_full_pd_entries = [  # intrinsic-system entries within the EaH window for now; updated...
            entry  # ...to the full (host + extrinsic) chemical system below if extrinsic species present
            for entry in all_chemsys_entries
            if set(entry.composition.elements) <= intrinsic_el_set
            and entry.data.get("energy_above_hull", 0) <= self.energy_above_hull
        ]
        # ``mp_api`` can be slow to import; only imported if used:
        from mp_api.client.mprester import DEFAULT_THERMOTYPE_CRITERIA

        # record the effective ``mp-api`` thermo-type criteria (for reference/serialisation). Copies avoid
        # mutating the caller's dict or aliasing the ``mp-api`` module-level list:
        self._get_entries_kwargs["additional_criteria"] = {
            "thermo_types": list(DEFAULT_THERMOTYPE_CRITERIA["thermo_types"]),
            **(self._get_entries_kwargs.get("additional_criteria") or {}),
        }  # user thermo_types kwarg in additional_criteria will overwrite the default if relevant

        self.MP_full_pd = PhaseDiagram(self.MP_full_pd_entries)

        # convert any gaseous elemental entries to molecules in a box
        formatted_entries = self._generate_elemental_diatomic_phases(self.MP_full_pd_entries)

        # get bulk entry, and warn if not stable or not present on MP database:
        def _host_entries(entries: list[ComputedEntry]) -> list[ComputedEntry]:
            return [  # sorted by energy above hull (in ``get_entries_in_chemsys``)
                entry
                for entry in entries
                if entry.composition.reduced_composition == self.composition.reduced_composition
            ]

        # host entries in the pruned (EaH window) set, else in the full (same energy scale) query:
        if bulk_entries := _host_entries(formatted_entries) or _host_entries(all_chemsys_entries):
            self.MP_bulk_computed_entry = bulk_computed_entry = bulk_entries[0]  # lowest energy host entry
            if eah := bulk_computed_entry.data.get("energy_above_hull", 0):  # present in MP, but unstable
                warnings.warn(
                    f"Note that the Materials Project (MP) database entry for "
                    f"{self.composition.reduced_formula} is not stable with respect to competing phases, "
                    f"having an energy above hull of {eah:.4f} eV/atom.\n"
                    f"Formally, this means that the host material is unstable and so has no chemical "
                    f"potential limits; though in reality there may be errors in the MP energies "
                    f"(semi-local DFT, no vdW corrections, no SOC...), the host may be stabilised by "
                    f"temperature effects etc, or just a metastable phase.\n"
                    f"Here we downshift the host compound entry to the convex hull energy, and then "
                    f"determine the possible competing phases with the same approach as usual."
                )
                # decrease bulk_computed_entry energy per atom by ``energy_above_hull`` + 0.1 meV/atom:
                name = description = (
                    "Manual energy adjustment to move the host composition to the MP convex hull"
                )
                bulk_computed_entry = _renormalise_entry(
                    bulk_computed_entry, eah + 1e-4, name=name, description=description
                )
                bulk_computed_entry.data["energy_above_hull"] = 0.0

        else:  # composition not on MP, warn and add shifted bulk entry to entries
            warnings.warn(
                f"Note that no Materials Project (MP) database entry exists for "
                f"{self.composition.reduced_formula}. Here we assume the host material has an energy "
                f"equal to the MP convex hull energy at the corresponding point in chemical space, and "
                f"then determine the possible competing phases with the same approach as usual."
            )
            self.MP_bulk_computed_entry = bulk_computed_entry = ComputedEntry(
                self.composition,
                self.MP_full_pd.get_hull_energy(self.composition) - 1e-4,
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

        if self.MP_bulk_computed_entry not in formatted_entries:
            formatted_entries.append(self.MP_bulk_computed_entry)

        if self.bulk_structure:  # prune all bulk phases to this structure
            manual_bulk_entry = None
            window_entries = _host_entries(formatted_entries)  # within the EaH window; matched first
            other_entries = [e for e in _host_entries(all_chemsys_entries) if e not in window_entries]
            for candidate_host_entries in (window_entries, other_entries):
                rms_dists = [
                    (
                        entry,
                        StructureMatcher_scan_stol(
                            self.bulk_structure, entry.structure, func_name="get_rms_dist", max_stol=0.5
                        ),
                    )
                    for entry in candidate_host_entries
                    if hasattr(entry, "structure")
                ]
                if matching_bulk_entries := [(entry, rms) for entry, rms in rms_dists if rms]:
                    manual_bulk_entry = min(matching_bulk_entries, key=lambda x: x[1])[0]  # lowest RMS
                    break

            mp_bulk_entry = self.MP_bulk_computed_entry if manual_bulk_entry is None else manual_bulk_entry
            if "magmom" not in self.bulk_structure.site_properties and hasattr(mp_bulk_entry, "structure"):
                mp_magmoms = mp_bulk_entry.structure.site_properties.get("magmom", [])
                if (mp_ordering := _get_magnetic_ordering(mp_magmoms)) != "NM":
                    warnings.warn(
                        f"The input host structure has no ``magmom`` site properties, but the Materials "
                        f"Project (MP) host entry ({mp_bulk_entry.data['material_id']}) is magnetic "
                        f"({mp_ordering}). Without these, its primitive structure is used, with spin "
                        f"polarisation only set from the MP total magnetization (giving ferromagnetic "
                        f"initial moments in ``VASP`` by default), so any other magnetic ordering of the "
                        f"host is not retained. To set the magnetic ordering, add ``magmom`` site "
                        f"properties to  the host structure (in a cell which can accommodate the "
                        f"ordering), e.g. with ``structure.add_site_property('magmom', magmoms)``."
                    )

            if manual_bulk_entry is not None:
                manual_bulk_entry._structure = self.bulk_structure
            else:  # take the lowest energy bulk entry
                manual_bulk_entry_dict = self.MP_bulk_computed_entry.as_dict()
                manual_bulk_entry_dict["structure"] = self.bulk_structure.as_dict()
                manual_bulk_entry = ComputedStructureEntry.from_dict(manual_bulk_entry_dict)
            if "magmom" in self.bulk_structure.site_properties:  # input magnetic ordering used, not MP's
                manual_bulk_entry.data.pop("magnetic_orderings", None)

            formatted_entries = [  # remove bulk entries from formatted_entries and add the new bulk entry
                entry
                for entry in formatted_entries
                if entry.composition.reduced_composition != self.composition.reduced_composition
            ]
            formatted_entries.append(manual_bulk_entry)

        if not self.full_phase_diagram:  # default, prune to only phases that would border the host
            # on the phase diagram, if their relative energy was downshifted by ``energy_above_hull``:
            self.entries: list[ComputedEntry] = prune_entries_to_border_candidates(
                entries=formatted_entries,
                bulk_computed_entry=bulk_computed_entry,
                energy_above_hull=self.energy_above_hull,
            )

        else:  # self.full_phase_diagram = True
            self.entries = formatted_entries

        if self.expected_polymorphs:
            self.entries = prune_to_expected_polymorphs(self.entries)

        # sort by energy above hull, host composition?, num_species, then by periodic table positioning:
        self.entries.sort(key=lambda x: _entries_sort_func(x, bulk_composition=self.composition))
        _name_entries_and_handle_duplicates(self.entries)  # set entry names

        if not self.extrinsic:  # extrinsic path emits its own warnings after extrinsic entries added
            _warn_if_many_polymorphs_per_composition(self.entries)
            _warn_if_r2SCAN_magnetic_orderings_differ(self.entries)

        if MP_doc_dicts:
            self.MP_doc_dicts = get_MP_summary_dicts(entries=self.entries, api_key=self.api_key)
        else:
            self.MP_doc_dicts = {}

        if not self.extrinsic:
            self.intrinsic_entries: list[ComputedEntry] = self.entries
            self.extrinsic_entries: list[ComputedEntry] = []
            self.MP_intrinsic_full_pd_entries = self.MP_full_pd_entries  # includes molecules-in-boxes
            return

        # otherwise, we have extrinsic species present (parsed & validated above):
        self.intrinsic_entries = copy.deepcopy(self.entries)

        # update ``MP_full_pd_entries`` to all entries in the full (host + extrinsic) chemical system
        # within the EaH window -- all on the one common energy scale from the single query above:
        self.MP_full_pd_entries = [
            entry
            for entry in all_chemsys_entries
            if entry.data.get("energy_above_hull", 0) <= self.energy_above_hull
        ]
        formatted_full_pd_entries = self._generate_elemental_diatomic_phases(self.MP_full_pd_entries)
        if self.MP_bulk_computed_entry not in formatted_full_pd_entries:
            # ensure the host entry is present, as in the intrinsic stage above (it is otherwise missing
            # here for MP-missing or beyond-EaH-window unstable hosts):
            formatted_full_pd_entries.append(self.MP_bulk_computed_entry)

        if codoping:
            codoping_entries = formatted_full_pd_entries
            if not self.full_phase_diagram:
                codoping_entries = prune_entries_to_border_candidates(
                    entries=codoping_entries,
                    bulk_computed_entry=bulk_computed_entry,  # downshifted bulk entry, if MP-unstable
                    energy_above_hull=self.energy_above_hull,
                )  # prune using phase diagram with all extrinsic species

            self.entries += [  # intrinsic entries as determined above (e.g. with ``bulk_structure``)
                entry
                for entry in codoping_entries
                if not set(entry.composition.elements) <= intrinsic_el_set
            ]

        else:  # not co-doping, so consider each extrinsic species separately (via subsets of the single
            # shared entry pool; multi-extrinsic (co-doping) phases are thus excluded):
            candidate_extrinsic_entries = []
            for ext_elt in self.extrinsic_elements:
                ext_elt_pd_entries = [
                    entry
                    for entry in formatted_full_pd_entries
                    if set(entry.composition.elements) <= intrinsic_el_set | {Element(ext_elt)}
                ]

                if not self.full_phase_diagram:  # default, prune to only phases that would border the host
                    # material on the phase diagram, if their relative energy was downshifted by
                    # `energy_above_hull`; prune using phase diagrams for one extrinsic species at a time:
                    ext_elt_pd_entries = prune_entries_to_border_candidates(
                        entries=ext_elt_pd_entries,
                        bulk_computed_entry=bulk_computed_entry,  # downshifted bulk entry, if MP-unstable
                        energy_above_hull=self.energy_above_hull,
                    )

                candidate_extrinsic_entries += [
                    entry for entry in ext_elt_pd_entries if ext_elt in entry.composition
                ]

            if not self.single_extrinsic_phase_limits:
                self.entries += candidate_extrinsic_entries

            else:  # single_extrinsic_phase_limits: only retain extrinsic competing phases when they border
                # the host with no other extrinsic phases in equilibrium at the same limit
                for ext_elt in self.extrinsic_elements:
                    ext_elt_entries = [
                        entry for entry in candidate_extrinsic_entries if ext_elt in entry.composition
                    ]

                    if not ext_elt_entries:
                        raise ValueError(
                            f"No Materials Project entries found for the given chemical system: "
                            f"{[*self.intrinsic_elements, ext_elt]}"
                        )

                    ext_elt_phase_diagram = PhaseDiagram([*self.intrinsic_entries, *ext_elt_entries])
                    MP_extrinsic_gga_chempots = get_chempots_from_phase_diagram(
                        bulk_computed_entry,
                        ext_elt_phase_diagram,  # downshifted bulk, if MP-unstable
                    )
                    MP_extrinsic_bordering_phases: list[str] = []

                    for limit in MP_extrinsic_gga_chempots:
                        # note that the number of phases in equilibria at each vertex (limit) is equal
                        # to the number of elements in the chemical system (here being the host
                        # composition plus the extrinsic species)
                        extrinsic_bordering_phases = {  # matching based on ``Composition``
                            phase for phase in limit.split("-") if ext_elt in Composition(phase)
                        }
                        if len(  # only add when <=1 extrinsic bordering phase
                            extrinsic_bordering_phases
                        ) == 1 and not extrinsic_bordering_phases.issubset(MP_extrinsic_bordering_phases):
                            MP_extrinsic_bordering_phases.extend(extrinsic_bordering_phases)

                    self.entries += [
                        entry
                        for entry in ext_elt_entries
                        if entry.name in MP_extrinsic_bordering_phases or entry.is_element
                    ]

        if self.expected_polymorphs:  # also prune extrinsic entries added above
            self.entries = prune_to_expected_polymorphs(self.entries)
            self.intrinsic_entries = prune_to_expected_polymorphs(self.intrinsic_entries)

        # sort by energy above hull, host composition?, num_species, then by periodic table positioning:
        self.MP_full_pd_entries.sort(
            key=lambda x: _entries_sort_func(x, bulk_composition=self.composition.reduced_composition)
        )
        self.MP_full_pd = PhaseDiagram(self.MP_full_pd_entries)
        self.entries.sort(
            key=lambda x: _entries_sort_func(x, bulk_composition=self.composition.reduced_composition)
        )
        _name_entries_and_handle_duplicates(self.entries)  # set entry names
        self.extrinsic_entries = [entry for entry in self.entries if entry not in self.intrinsic_entries]
        assert len(self.intrinsic_entries) + len(self.extrinsic_entries) == len(self.entries), (
            "Error in extrinsic entries generation, please report this to the doped developers!"
        )

        _warn_if_many_polymorphs_per_composition(self.entries)
        _warn_if_r2SCAN_magnetic_orderings_differ(self.entries)

        if MP_doc_dicts:
            self.intrinsic_MP_doc_dicts = copy.deepcopy(self.MP_doc_dicts)
            self.MP_doc_dicts = get_MP_summary_dicts(entries=self.entries, api_key=self.api_key)

    @property
    def metallic_entries(self) -> list[ComputedEntry]:
        """
        Returns a list of entries in ``self.entries`` which are metallic (i.e.
        have a band gap = 0) according to the Materials Project database.
        """
        return [entry for entry in self.entries if entry.data.get("summary", {}).get("band_gap") == 0]

    @property
    def nonmetallic_entries(self) -> list[ComputedEntry]:
        """
        Returns a list of entries in ``self.entries`` which are non-metallic
        (i.e. have a band gap > 0, or no recorded band gap) according to the
        Materials Project database.

        Note that the ``doped``-generated diatomic molecule phases, which are
        insulators, are not included here.
        """
        return [
            entry
            for entry in self.entries
            if (
                entry.data.get("summary", {}).get("band_gap") is None
                or entry.data.get("summary", {}).get("band_gap") > 0
            )
            and not entry.data.get("molecule")
        ]

    @property
    def molecular_entries(self) -> list[ComputedEntry]:
        """
        Returns a list of entries in ``self.entries`` which are diatomic
        molecules generated by ``doped`` (i.e. O2, N2, H2, F2, or Cl2).
        """
        return [entry for entry in self.entries if entry.data.get("molecule")]

    def _iter_entries_with_categories(self) -> Iterator[tuple[ComputedEntry, str, Structure]]:
        """
        Yield ``(entry, category, structure)`` tuples for all entries in
        ``self.entries``, where ``category`` is one of ``"non-metals"``,
        ``"metals"`` or ``"molecules"``, and ``structure`` is the |Structure|
        to use for calculations.

        When no structure exists in the entry (e.g. MP-missing bulk represented
        by a hull-energy |ComputedEntry|), emits a ``UserWarning`` and supplies
        a nominal large-cell |Structure| so that ``INCAR`` and ``POTCAR`` files
        can still be written.
        """
        categorised_entries = [
            (self.nonmetallic_entries, "non-metals"),
            (self.metallic_entries, "metals"),
            (self.molecular_entries, "molecules"),
        ]
        for entry_list, category in categorised_entries:
            for entry in entry_list:
                if hasattr(entry, "structure"):
                    structure = (
                        entry.structure
                        if category == "molecules"
                        else _get_competing_phase_structure(entry.structure)
                    )
                else:
                    warnings.warn(
                        f"No structure is available for '{entry.name}'. This is likely because the phase "
                        f"is a placeholder (e.g. a hull-energy estimate for a composition with no "
                        f"Materials Project crystal structure). INCAR and POTCAR files will be written "
                        f"assuming a non-metallic, non-magnetic material (when determining smearing / "
                        f"magnetic moment input settings), and POTCAR ordering according to the printed "
                        f"composition. One should of course check that these choices are appropriate!"
                    )
                    structure = _nominal_structure_for_input_writing(entry.composition)
                yield entry, category, structure

    def get_kpoint_convergence_sets(
        self,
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
        |VaspInputSet|) for k-point convergence testing of competing phases,
        using GGA DFT by default.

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
                Override the default INCAR settings e.g. ``{"EDIFF": 1e-5,
                "LDAU": False, "ALGO": "All"}``. Note that any non-numerical or
                non-``True``/``False`` flags need to be input as strings with
                quotation marks. See |ConvergenceSet.yaml| for the default
                settings. If ``LHFCALC`` is set to ``True``, the ``doped``
                hybrid DFT (HSE06) default settings (|HSESet.yaml|) are added.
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
                ``self.extrinsic_entries`` (useful when adding dopants to an
                existing intrinsic competing-phases set). Default is ``False``
                (generate inputs for all entries).
            output_path (PathLike):
                Top-level output directory name (used as a key prefix).
                Default is ``"CompetingPhases"``.

        Returns:
            dict[str, DopedDictSet]:
                Mapping of output folder paths to generated ``DopedDictSet``\s
                (subclasses of |VaspInputSet|). For placeholder entries with no
                known structure (so no k-point meshes can be generated), a
                single set (for ``INCAR``/``POTCAR`` generation) is given, for
                the ``kpoint_converge`` folder.
        """
        user_incar_settings = user_incar_settings or {}
        base_incar_settings = copy.deepcopy(convergence_set["INCAR"])
        if _parse_incar_value("LHFCALC", user_incar_settings.get("LHFCALC", False)):  # hybrid requested
            base_incar_settings.update(default_HSE_set["INCAR"])  # HSE06 (VASP defaults give PBE0)
        _handle_EDIFF_and_update_incar_settings(base_incar_settings, user_incar_settings)
        if base_incar_settings.pop("KSPACING", None) is not None:  # k-point meshes set here
            warnings.warn("KSPACING in user_incar_settings is ignored for k-point convergence tests.")
        kpoints_by_metallicity = {"non-metals": kpoints_nonmetals, "metals": kpoints_metals}
        dict_sets: dict[str, DopedDictSet] = {}
        extrinsic_entries = getattr(self, "extrinsic_entries", [])

        for entry, category, structure in self._iter_entries_with_categories():
            if extrinsic_only and entry not in extrinsic_entries:
                continue
            if category == "molecules":
                continue  # no molecular entries as they don't need convergence testing

            min_k, max_k, step_k = kpoints_by_metallicity[category]
            incar_settings = copy.deepcopy(base_incar_settings)
            self._set_spin_polarisation(incar_settings, user_incar_settings, entry, structure)
            if category == "metals":
                self._set_default_metal_smearing(incar_settings, user_incar_settings)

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
                phase_folder = f"{output_path}/{_get_competing_phase_folder_name(entry)}/kpoint_converge"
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

                    self._revert_sparse_tetrahedron_smearing(kpoint_dict_set, category)
                    dict_sets[f"{phase_folder}/{kname}"] = kpoint_dict_set
                    _generated_kpoints_folders.append(kname)

        molecular_entries_to_report = (
            [entry for entry in self.molecular_entries if entry in extrinsic_entries]
            if extrinsic_only
            else self.molecular_entries
        )
        if molecular_entries_to_report:
            print(
                f"Note that diatomic molecular phases, calculated as molecules-in-a-box "
                f"({', '.join([e.name for e in molecular_entries_to_report])} in this case), "
                f"do not require k-point convergence testing, as Γ-only sampling is sufficient."
            )
        return dict_sets

    def write_kpoint_convergence_files(
        self,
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
        Generates and writes VASP input files for k-point convergence testing
        of competing phases, using GGA DFT by default.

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
        |VaspInputSet|) which contain the input file settings.

        Args:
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
                Override the default INCAR settings e.g. ``{"EDIFF": 1e-5,
                "LDAU": False, "ALGO": "All"}``. Note that any non-numerical or
                non-``True``/``False`` flags need to be input as strings with
                quotation marks. See |ConvergenceSet.yaml| for the default
                settings. If ``LHFCALC`` is set to ``True``, the ``doped``
                hybrid DFT (HSE06) default settings (|HSESet.yaml|) are added.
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
                ``self.extrinsic_entries`` (useful when adding dopants to an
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
                (subclasses of |VaspInputSet|).
        """
        dict_sets = self.get_kpoint_convergence_sets(
            kpoints_metals=kpoints_metals,
            kpoints_nonmetals=kpoints_nonmetals,
            user_potcar_functional=user_potcar_functional,
            user_potcar_settings=user_potcar_settings,
            user_incar_settings=user_incar_settings,
            extrinsic_only=extrinsic_only,
            output_path=output_path,
        )
        return self._write_competing_phase_dict_sets(dict_sets, **kwargs)

    def convergence_setup(self, **kwargs) -> dict[str, DopedDictSet]:
        r"""
        Deprecated alias for :meth:`write_kpoint_convergence_files`.

        .. deprecated:: 4.0
            Use :meth:`write_kpoint_convergence_files` instead; this name will
            be removed in v4.1.
        """
        warnings.warn(
            "`CompetingPhases.convergence_setup` is deprecated and will be removed in the next "
            "minor release (v4.1); use `CompetingPhases.write_kpoint_convergence_files` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.write_kpoint_convergence_files(**kwargs)

    def get_relaxation_sets(
        self,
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
        Generates ``DopedDictSet``\s for relaxations of the competing phases,
        using HSE06 (hybrid DFT) by default (consistent with the default input
        settings for defect calculations in :mod:`doped.vasp`).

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

        For hybrid DFT relaxations, one can typically use down-sampling in the
        Fock exchange `q`-point grid (i.e. ``NKRED`` in ``VASP``) for phases
        requiring high `k`-point densities (e.g. metals), to reduce
        computational costs without significant loss of accuracy.
        ``NKRED(X,Y,Z)`` is not set automatically, and must divide the number
        of `k`-points in each direction. It can be set for each phase by
        updating the ``user_incar_settings`` of the ``DopedDictSet``\s from
        :meth:`get_relaxation_sets` -- see the example in the
        :ref:`chemical_potentials_tutorial:Generating input files` section of
        the competing phases tutorial. See the |Competing Phases Tips| tips
        section for further tips on boosting the efficiency of competing phases
        calculations.

        Args:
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
                Override the default INCAR settings e.g. ``{"EDIFF": 1e-5,
                "LDAU": False, "ALGO": "All"}``. Note that any non-numerical or
                non-``True``/``False`` flags need to be input as strings with
                quotation marks. See |RelaxSet.yaml| and |HSESet.yaml| for the
                default settings. ``KSPACING`` (if set) is used in place of
                ``kpoints_metals`` and ``kpoints_nonmetals`` (except for the
                Γ-only molecules).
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
                ``self.extrinsic_entries`` (useful when adding dopants to an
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
                (subclasses of |VaspInputSet|).
        """
        user_incar_settings = user_incar_settings or {}
        base_incar_settings = copy.deepcopy(default_relax_set["INCAR"])

        if _is_hybrid(user_incar_settings):
            base_incar_settings.update(default_HSE_set["INCAR"])

        _handle_EDIFF_and_update_incar_settings(base_incar_settings, user_incar_settings)
        dict_sets: dict[str, DopedDictSet] = {}
        extrinsic_entries = getattr(self, "extrinsic_entries", [])

        for entry, category, structure in self._iter_entries_with_categories():
            if extrinsic_only and entry not in extrinsic_entries:
                continue
            if category == "molecules":
                user_kpoints_settings = Kpoints.gamma_automatic(
                    comment="Gamma-only kpoints for molecule-in-a-box"
                )
            elif user_incar_settings.get("KSPACING") is not None:  # used in place of ``kpoints_...``
                user_kpoints_settings = {}  # (``VASP`` generates the mesh; no ``KPOINTS`` file written)
            elif category == "non-metals":
                user_kpoints_settings = {"reciprocal_density": kpoints_nonmetals}
            else:  # metals
                user_kpoints_settings = {"reciprocal_density": kpoints_metals}

            incar_settings = copy.deepcopy(base_incar_settings)
            if category == "molecules":
                incar_settings["ISIF"] = 2  # don't change the volume
                incar_settings["KPAR"] = 1  # don't use k-point parallelization, gamma only

            self._set_spin_polarisation(incar_settings, user_incar_settings, entry, structure)
            if category == "metals":
                self._set_default_metal_smearing(incar_settings, user_incar_settings)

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
                self._revert_sparse_tetrahedron_smearing(dict_set, category)

                fname = f"{output_path}/{_get_competing_phase_folder_name(entry)}/{subfolder}"
                dict_sets[fname] = dict_set

        return dict_sets

    def write_relaxation_files(
        self,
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
        phases, using HSE06 (hybrid DFT) by default (consistent with the
        default input settings for defect calculations in :mod:`doped.vasp`).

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
        (subclasses of |VaspInputSet|) which contain the input file settings.

        Note that, because these relaxations usually involve volume relaxation,
        one should successively repeat the relaxation from the previous relaxed
        geometry until convergence (no more significant volume changes), or use
        a higher plane-wave cutoff energy (``ENCUT`` in ``VASP``) for the
        volume relaxations (but using an energy cutoff consistent with any
        defect calculations for a final single-point energy calculation), to
        avoid spurious Pulay stress effects.

        For hybrid DFT relaxations, one can typically use down-sampling in the
        Fock exchange `q`-point grid (i.e. ``NKRED`` in ``VASP``) for phases
        requiring high `k`-point densities (e.g. metals), to reduce
        computational costs without significant loss of accuracy.
        ``NKRED(X,Y,Z)`` is not set automatically, and must divide the number
        of `k`-points in each direction. It can be set for each phase by
        updating the ``user_incar_settings`` of the ``DopedDictSet``\s from
        :meth:`get_relaxation_sets` -- see the example in the
        :ref:`chemical_potentials_tutorial:Generating input files` section of
        the competing phases tutorial. See the |Competing Phases Tips| tips
        section for further tips on boosting the efficiency of competing phases
        calculations.

        Args:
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
                Override the default INCAR settings e.g. ``{"EDIFF": 1e-5,
                "LDAU": False, "ALGO": "All"}``. Note that any non-numerical or
                non-``True``/``False`` flags need to be input as strings with
                quotation marks. See |RelaxSet.yaml| and |HSESet.yaml| for the
                default settings. ``KSPACING`` (if set) is used in place of
                ``kpoints_metals`` and ``kpoints_nonmetals`` (except for the
                Γ-only molecules).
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
                ``self.extrinsic_entries`` (useful when adding dopants to an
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
                Mapping of output folder paths to generated ``DopedDictSet``\s
                (subclasses of |VaspInputSet|).
        """
        dict_sets = self.get_relaxation_sets(
            kpoints_metals=kpoints_metals,
            kpoints_nonmetals=kpoints_nonmetals,
            user_potcar_functional=user_potcar_functional,
            user_potcar_settings=user_potcar_settings,
            user_incar_settings=user_incar_settings,
            extrinsic_only=extrinsic_only,
            output_path=output_path,
            subfolder=subfolder,
        )
        return self._write_competing_phase_dict_sets(dict_sets, **kwargs)

    def vasp_std_setup(self, **kwargs) -> dict[str, DopedDictSet]:
        r"""
        Deprecated alias for :meth:`write_relaxation_files`.

        .. deprecated:: 4.0
            Use :meth:`write_relaxation_files` instead; this name will be
            removed in v4.1.
        """
        warnings.warn(
            "`CompetingPhases.vasp_std_setup` is deprecated and will be removed in the next minor "
            "release (v4.1); use `CompetingPhases.write_relaxation_files` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.write_relaxation_files(**kwargs)

    def get_singlepoint_sets(
        self,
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
        Generates ``DopedDictSet``\s for single-point (static) energy
        calculations of the competing phases (i.e. ``NSW = 0``, ``IBRION = -1``
        in ``VASP``), using HSE06 (hybrid DFT) by default (consistent with the
        default input settings for defect calculations in :mod:`doped.vasp`).

        These are expected to be used as the final energy calculation after
        geometry relaxation (from :meth:`write_relaxation_files`), to obtain
        accurate total energies with tight convergence settings.

        If ``soc=True``, spin-orbit coupling (SOC) is included (by setting
        ``LSORBIT = True`` for ``VASP``). If ``soc`` is not explicitly set
        (i.e. is ``None``), it defaults to ``True`` for systems where the max
        atomic number across all species (host and extrinsic) is Z >= 31
        (heavier than Zn), matching the convention in :mod:`doped.vasp`.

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
                Override the default INCAR settings e.g. ``{"EDIFF": 1e-5,
                "LDAU": False, "ALGO": "All"}``. Note that any non-numerical or
                non-``True``/``False`` flags need to be input as strings with
                quotation marks. See |RelaxSet.yaml| and |HSESet.yaml| for the
                default settings. ``KSPACING`` (if set) is used in place of
                ``kpoints_metals`` and ``kpoints_nonmetals`` (except for the
                Γ-only molecules).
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
                ``self.extrinsic_entries`` (useful when adding dopants to an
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
                (subclasses of |VaspInputSet|).
        """
        if soc is None:
            all_elements = self.intrinsic_elements + getattr(self, "extrinsic_elements", [])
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
        return self.get_relaxation_sets(
            kpoints_metals=kpoints_metals,
            kpoints_nonmetals=kpoints_nonmetals,
            user_incar_settings=sp_incar_settings,
            user_potcar_functional=user_potcar_functional,
            user_potcar_settings=user_potcar_settings,
            extrinsic_only=extrinsic_only,
            output_path=output_path,
            subfolder=subfolder,
        )

    def write_singlepoint_files(
        self,
        kpoints_metals: float = 200.0,
        kpoints_nonmetals: float = 64.0,
        soc: bool | None = None,
        user_incar_settings: dict | None = None,
        user_potcar_functional: str = "PBE",
        user_potcar_settings: dict | None = None,
        extrinsic_only: bool = False,
        output_path: PathLike = "CompetingPhases",
        subfolder: PathLike = "SinglePoint",
        poscar: bool = False,
        **kwargs,
    ) -> dict[str, DopedDictSet]:
        r"""
        Generates and writes ``DopedDictSet``\s for single-point (static)
        energy calculations of the competing phases (i.e. ``NSW = 0``, ``IBRION
        = -1`` in ``VASP``), using HSE06 (hybrid DFT) by default (consistent
        with the default input settings for defect calculations in
        :mod:`doped.vasp`).

        These are expected to be used as the final energy calculation after
        geometry relaxation (from :meth:`write_relaxation_files`), to obtain
        accurate total energies with tight convergence settings.

        If ``soc=True``, spin-orbit coupling (SOC) is included (by setting
        ``LSORBIT = True`` for ``VASP``). If ``soc`` is not explicitly set
        (i.e. is ``None``), it defaults to ``True`` for systems where the max
        atomic number across all species (host and extrinsic) is Z >= 31
        (heavier than Zn), matching the convention in :mod:`doped.vasp`.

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
                Override the default INCAR settings e.g. ``{"EDIFF": 1e-5,
                "LDAU": False, "ALGO": "All"}``. Note that any non-numerical or
                non-``True``/``False`` flags need to be input as strings with
                quotation marks. See |RelaxSet.yaml| and |HSESet.yaml| for the
                default settings. ``KSPACING`` (if set) is used in place of
                ``kpoints_metals`` and ``kpoints_nonmetals`` (except for the
                Γ-only molecules).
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
                ``self.extrinsic_entries`` (useful when adding dopants to an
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
            poscar (bool):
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
                (subclasses of |VaspInputSet|).
        """
        dict_sets = self.get_singlepoint_sets(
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
        return self._write_competing_phase_dict_sets(dict_sets, poscar=poscar, **kwargs)

    def _write_competing_phase_dict_sets(
        self, dict_sets: dict[str, DopedDictSet], poscar: bool = True, **kwargs
    ) -> dict[str, DopedDictSet]:
        r"""
        Write a dictionary of ``DopedDictSet``\s to their corresponding output
        folders, warning if any already exist.

        ``POSCAR`` writing is controlled by the ``poscar`` argument (default
        ``True``). ``POSCAR``/``KPOINTS`` are always skipped for nominal
        (placeholder) structures, regardless of ``poscar``.
        """
        for fname, dict_set in dict_sets.items():
            write_kwargs = {**kwargs, "poscar": poscar}
            if dict_set.structure.properties.get("_is_nominal_structure", False):
                write_kwargs.update({"poscar": False, "kpoints": False})

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="KPOINTS are Γ")  # Γ only KPAR warning
                if os.path.exists(fname):
                    warnings.warn(f"Output folder {fname} already exists. Overwriting files.")
                dict_set.write_input(fname, **write_kwargs)

        return dict_sets

    @staticmethod
    def _set_spin_polarisation(
        incar_settings: dict,
        user_incar_settings: dict,
        entry: ComputedEntry,
        structure: Structure,
    ) -> None:
        r"""
        Set the spin polarisation settings for the calculation of ``entry``
        with ``structure`` (from ``_iter_entries_with_categories()``, which can
        be a smaller cell than that of the Materials Project calculation).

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
        magnetization = summary.get("total_magnetization")  # of the Materials Project calculation cell
        if (per_fu := summary.get("total_magnetization_normalized_formula_units")) is not None:
            magnetization = per_fu * structure.composition.get_reduced_composition_and_factor()[1]
        elif magnetization is not None and hasattr(entry, "structure"):
            magnetization *= len(structure) / len(entry.structure)  # scale to the calculation cell

        magmoms = structure.site_properties.get("magmom", [])
        has_magmoms = bool(np.any(magmoms))
        if not has_magmoms and (magnetization is None or magnetization <= 0.1):
            return  # ISPIN not set, so no spin polarisation

        incar_settings["ISPIN"] = user_incar_settings.get("ISPIN", 2)
        if _parse_incar_value("ISPIN", incar_settings["ISPIN"]) != 2:
            return  # user-set ``ISPIN = 1``, so no ``MAGMOM`` / ``NUPDOWN``
        if has_magmoms:
            incar_settings.setdefault("MAGMOM", {})  # {}: initialise from the ``magmom`` site properties
        nupdown = round(magnetization or 0)
        if has_magmoms and abs(nupdown - sum(magmoms)) > max(1, 0.3 * nupdown):
            # MP magnetization inconsistent with the site moments (e.g. for user-supplied host structures
            # with different magnetic ordering; tolerance for the site-projected moments, which can
            # differ by up to ~30% from the integrated total magnetization), so don't constrain it:
            nupdown = 0
        if "NUPDOWN" not in incar_settings and summary.get("band_gap") != 0 and nupdown > 0:
            incar_settings["NUPDOWN"] = nupdown

    def _set_default_metal_smearing(self, incar_settings: dict, user_incar_settings: dict) -> None:
        """
        Set the smearing parameters to the ``doped`` defaults for metallic
        phases (i.e. ``ISMEAR`` = 2 (Methfessel-Paxton) and ``SIGMA`` = 0.2
        eV).
        """
        incar_settings["ISMEAR"] = user_incar_settings.get("ISMEAR", 2)
        incar_settings["SIGMA"] = user_incar_settings.get("SIGMA", 0.2)

    def _revert_sparse_tetrahedron_smearing(self, dict_set: DopedDictSet, category: str) -> None:
        """
        Revert tetrahedron smearing (``ISMEAR = -5``) to 2 (Methfessel-Paxton)
        for metals or 0 (Gaussian) otherwise, if there are too few (< 4)
        k-points for the tetrahedron method (rather than ``pymatgen``'s blanket
        revert to ``ISMEAR = 0``).
        """
        ismear = _parse_incar_value("ISMEAR", dict_set._config_dict["INCAR"].get("ISMEAR"))
        if ismear == -5 and (kpts := dict_set._kpts) and np.prod(kpts) < 4:
            dict_set.user_incar_settings["ISMEAR"] = 2 if category == "metals" else 0

    def _generate_elemental_diatomic_phases(self, entries: list[ComputedEntry]) -> list[ComputedEntry]:
        r"""
        Given an input list of |ComputedEntry| objects, adds a
        |ComputedStructureEntry| for each diatomic elemental phase (O2, N2, H2,
        F2, Cl2) to ``entries`` using ``make_molecular_entry``, and generates
        an output list of |ComputedEntry| / |ComputedStructureEntry|\s
        containing all entries in ``entries``, with `all` elemental phases of
        O, N, H, F, Cl replaced by the single corresponding molecule-in-a-box
        entry.

        Also sets the ``ComputedEntry.data["molecule"]`` flag for each entry in
        ``entries`` (``True`` for diatomic gases, ``False`` for all others).

        The output entries list is sorted by energy above hull, then by the
        number of elements in the formula, then by the position of elements in
        the periodic table (main group elements, then transition metals, sorted
        by row).

        Args:
            entries (list[|ComputedEntry|]):
                List of |ComputedEntry|/|ComputedStructureEntry| objects
                for the input chemical system.

        Returns:
            list[|ComputedEntry|]:
                List of |ComputedEntry|/|ComputedStructureEntry| objects
                for the input chemical system, with diatomic elemental phases
                replaced by the single molecule-in-a-box entry.
        """
        formatted_entries: list[ComputedEntry] = []

        for entry in entries.copy():
            if entry.is_element and str(next(iter(entry.elements))) in elemental_diatomic_bond_lengths:
                if entry.data.get("energy_above_hull", 0) == 0.0 and not any(
                    other_entry.data["molecule"] and other_entry.elements == entry.elements
                    for other_entry in formatted_entries
                ):  # only once for each matching gaseous elemental entry
                    molecular_entry = make_molecular_entry(entry)
                    entries.append(molecular_entry)
                    formatted_entries.append(molecular_entry)
            else:
                entry.data["molecule"] = False
                formatted_entries.append(entry)

        # sort by energy above hull, num_species, then by periodic table positioning:
        formatted_entries.sort(key=_entries_sort_func)

        return formatted_entries

    def __repr__(self) -> str:
        """
        Returns a string representation of the |CompetingPhases| object.
        """
        formula = self.composition.get_reduced_formula_and_factor(iupac_ordering=True)[0]
        properties, methods = _doped_obj_properties_methods(self)
        joined_entry_list = "\n".join(get_and_set_competing_phase_name(entry) for entry in self.entries)
        return (
            f"doped CompetingPhases for bulk composition {formula} with {len(self.entries)} entries "
            f"(in self.entries):\n{joined_entry_list}\n\n"
            f"Available attributes:\n{properties}\n\nAvailable methods:\n{methods}"
        )

    def as_dict(self) -> dict:
        """
        Returns:
            JSON-serializable dict representation of |CompetingPhases|.
        """
        cp_dict = {  # ``api_key`` nulled to avoid saving private MP API keys to (shareable) JSONs:
            "@module": type(self).__module__,
            "@class": type(self).__name__,
            **self.__dict__,
            "api_key": None,
        }
        if isinstance(cp_dict.get("extrinsic"), set):  # JSON-serialisable, without mutating ``self``
            cp_dict["extrinsic"] = sorted(cp_dict["extrinsic"])
        return cp_dict

    @classmethod
    def from_dict(cls, d: dict) -> "CompetingPhases":
        """
        Reconstitute a |CompetingPhases| object from a dict representation
        created using ``as_dict()``.

        Args:
            d (dict): dict representation of |CompetingPhases|.

        Returns:
            |CompetingPhases| object
        """
        competing_phases = cls.__new__(cls)  # skip __init__ and avoid MP re-querying
        d = dict(d)  # copy, avoiding mutation of the caller's dict
        if "full_sub_approach" in d:  # TODO: remove ``full_sub_approach`` translation in v4.1
            warnings.warn(
                "Loading a `CompetingPhases` saved with `full_sub_approach`; this attribute was renamed "
                "to `single_extrinsic_phase_limits` (with inverted polarity) in doped v4.0. Translating "
                "on load — re-save to silence this warning.",
                DeprecationWarning,
                stacklevel=2,
            )
            d["single_extrinsic_phase_limits"] = not d.pop("full_sub_approach", True)
        if "extrinsic_species" in d:  # TODO: remove ``extrinsic_species`` translation in v4.1
            warnings.warn(
                "Loading a `CompetingPhases` saved with `extrinsic_species`; this attribute was renamed "
                "to `extrinsic_elements` in doped v4.0 (for consistency with "
                "`CompetingPhasesAnalyzer.extrinsic_elements`). Translating on load — re-save to silence "
                "this warning.",
                DeprecationWarning,
                stacklevel=2,
            )
            d["extrinsic_elements"] = d.pop("extrinsic_species", [])
        for key, value in d.items():
            if key not in {"@module", "@class", "@version"}:
                setattr(competing_phases, key, MontyDecoder().process_decoded(value))
        return competing_phases


def get_doped_chempots_from_entries(
    entries: Sequence[ComputedEntry | ComputedStructureEntry | PDEntry],
    composition: str | Composition | ComputedEntry,
    single_chempot_limit: bool = False,
) -> dict:
    r"""
    Given a list of |ComputedEntry|\s / |ComputedStructureEntry|\s /
    ``PDEntry``\s and the bulk ``composition``, returns the chemical potential
    limits dictionary in the ``doped`` format (i.e. ``{"limits": [{'limit':
    [chempot_dict]}], ...}``) for the host material.

    Limits are named by the phases in equilibrium at that limit (e.g.
    ``"Zr3O-ZrO2"``). If extrinsic phases (with elements not in
    ``composition``) are present, the intrinsic phases are listed first, as in
    the corresponding intrinsic limit name, followed by the extrinsic phases
    (e.g. ``"Zr3O-ZrO2-La2Zr2O7"``).

    Args:
        entries (list[|ComputedEntry|]):
            List of |ComputedEntry|\s / |ComputedStructureEntry|\s /
            ``PDEntry``\s for the chemical system, from which to determine
            the chemical potential limits for the host material
            (``composition``).
        composition (str, |Composition|, |ComputedEntry|):
            Composition of the host material either as a string
            (e.g. 'LiFePO4') a ``pymatgen`` |Composition| object (e.g.
            ``Composition('LiFePO4')``), or a |ComputedEntry| object.
        single_chempot_limit (bool):
            If set to ``True``, only returns the first chemical potential limit
            in the calculated chemical potentials dictionary. Mainly intended
            for internal ``doped`` usage when the host material is calculated
            to be unstable with respect to the competing phases.

    Returns:
        dict:
            Dictionary of chemical potential limits in the ``doped`` format.
    """
    if isinstance(composition, str | Composition):
        composition = Composition(composition)
    else:
        composition = composition.composition

    phase_diagram = PhaseDiagram(entries)
    chem_lims = phase_diagram.get_all_chempots(composition.reduced_composition)
    host_elements = composition.chemical_system_set  # (element symbols)
    intrinsic_entries = [e for e in entries if e.composition.chemical_system_set <= host_elements]
    if len(intrinsic_entries) < len(entries):  # extrinsic phases present; name limits with the intrinsic
        # phases first (as in the corresponding intrinsic limit name, if any), then the extrinsic phases:
        intrinsic_limit_names = {
            frozenset(limit.split("-")): limit
            for limit in PhaseDiagram(intrinsic_entries).get_all_chempots(composition.reduced_composition)
        }
        intrinsic_phases = {entry.name for entry in intrinsic_entries}

        def _intrinsic_first(limit: str) -> str:
            intrinsic = [phase for phase in limit.split("-") if phase in intrinsic_phases]
            extrinsic = sorted(  # ordered by extrinsic element, as with single-extrinsic-phase limits
                (phase for phase in limit.split("-") if phase not in intrinsic_phases),
                key=lambda phase: min(
                    _element_sort_func(el) for el in Composition(phase).chemical_system_set - host_elements
                ),
            )
            intrinsic_name = intrinsic_limit_names.get(frozenset(intrinsic), "-".join(intrinsic))
            return "-".join([intrinsic_name, *extrinsic])

        chem_lims = {_intrinsic_first(limit): chempot_dict for limit, chempot_dict in chem_lims.items()}

    chem_lims_iterator = list(chem_lims.items())[:1] if single_chempot_limit else chem_lims.items()

    chempots = {  # convert ``Element``\s to ``str`` to make dict ``JSONable``:
        "limits": {k: {str(kk): vv for kk, vv in v.items()} for k, v in chem_lims_iterator},
        "elemental_refs": {str(el): ent.energy_per_atom for el, ent in phase_diagram.el_refs.items()},
    }
    chempots["limits_wrt_el_refs"] = {  # relate the limits to the elemental energies:
        limit: {el: mu - chempots["elemental_refs"][el] for el, mu in chempot_dict.items()}
        for limit, chempot_dict in chempots["limits"].items()
    }

    # round all floats to 4 decimal places (0.1 meV/atom) for cleanliness (well below DFT accuracy):
    return _round_floats(chempots, 4)


class ChemicalPotentialGrid(MSONable):
    """
    A class to represent a grid in chemical potential space and to perform
    operations such as generating a grid within the convex hull of given
    vertices (chemical potential limits).

    This class provides methods for handling and manipulating chemical
    potential data, including the creation of a grid that spans a specified
    chemical potential space.
    """

    def __init__(self, chempots: dict[str, Any], format_chempot_labels: bool = True):
        r"""
        Initializes the |ChemicalPotentialGrid| with chemical potential data.

        This constructor takes a dictionary of chemical potentials and sets up
        the initial vertices of the grid.

        Args:
            chempots (dict):
                Dictionary of chemical potentials for the grid. This can have
                the form of ``{"limits": {limit: chempot_dict, ...},
                "elemental_refs": {...}, "limits_wrt_el_refs": {...}}`` (the
                format generated by ``doped``\'s chemical potential parsing
                functions), or alternatively can be a dictionary of the form
                ``{limit: chempot_dict, ...}`` (i.e. matching the format of
                ``chempots["limits_wrt_el_refs"]`` from the ``doped``
                ``chempots`` dict) where the keys are the limit names (e.g.
                "Cd-CdTe", "Cd-rich" etc) and the values are dictionaries of a
                single chemical potential limit in the format: ``{element
                symbol: chemical potential}``.

                If ``chempots`` in the ``doped`` format is supplied, then the
                chemical potentials `with respect to the elemental reference
                energies` will be used (i.e.
                ``chempots["limits_wrt_el_refs"]``)!
            format_chempot_labels (bool):
                Whether to format the elemental chemical potential labels as
                "µ_{elt} (eV)" (default) or just "{elt}" (if ``False``).
        """
        if "limits" in chempots and "limits_wrt_el_refs" not in chempots:
            raise ValueError(
                "`chempots` has 'limits' but no 'limits_wrt_el_refs'; the chemical potential limits with "
                "respect to the elemental reference energies are required for `ChemicalPotentialGrid`!"
            )
        chempots_dict = chempots.get("limits_wrt_el_refs", chempots)  # unformatted chempots dict
        if format_chempot_labels:
            chempots_dict = {
                limit: {
                    f"μ_{k} (eV)" if Element.is_valid_symbol(k) else k: v
                    for (k, v) in unformatted_chempots_subdict.items()
                }
                for limit, unformatted_chempots_subdict in chempots_dict.items()
            }

        self.vertices = pd.DataFrame.from_dict(chempots_dict, orient="index")

    @classmethod
    def from_dataframe(cls, vertices: pd.DataFrame) -> "ChemicalPotentialGrid":
        """
        Create a |ChemicalPotentialGrid| object from a dataframe of the
        chemical potential limits (i.e. vertices).

        Args:
            vertices (pd.DataFrame):
                A ``DataFrame`` of the chemical potential limits (i.e.
                vertices). The columns should be the chemical potentials of the
                elements, and the rows should be the limits.

        Returns:
            ChemicalPotentialGrid:
                A |ChemicalPotentialGrid| object.
        """
        self = cls.__new__(cls)  # skip init function
        self.vertices = vertices
        return self

    def as_dict(self) -> dict:
        """
        Returns:
            JSON-serializable dict representation of |ChemicalPotentialGrid|.
        """
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "vertices": self.vertices.to_dict(orient="split"),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChemicalPotentialGrid":
        """
        Reconstitute a |ChemicalPotentialGrid| object from a dict
        representation created using ``as_dict()``.

        Args:
            d (dict): dict representation of |ChemicalPotentialGrid|.

        Returns:
            |ChemicalPotentialGrid| object
        """
        return cls.from_dataframe(pd.DataFrame(**d["vertices"]))

    def get_grid(
        self,
        n_points: int = 1000,
        fixed_elements: dict[str, float] | None = None,
        cartesian: bool = False,
        resolution: float | None = None,
        max_points: int | None = None,
        decimal_places: int = 4,
        drop_duplicates: bool = True,
        include_vertices: bool = True,
        sort: bool = True,
    ) -> pd.DataFrame:
        r"""
        Generates a grid of points that spans the chemical potential space
        defined by the vertices. It ensures that the generated points lie
        within the convex hull of the provided vertices and interpolates the
        chemical potential values at these points.

        By default, the grid is generated in barycentric coordinates (i.e. in
        'relative' coordinates, as weighted averages of the chemical potential
        limits). This is far more efficient than generating a Cartesian grid,
        but means that the grid is evenly spaced in barycentric ('relative')
        coordinates, and not necessarily in Cartesian coordinates. If
        ``cartesian`` is set to ``True``, then a regular grid in Cartesian
        coordinates is generated (however this can be much slower).

        1D chemical potential spaces -- i.e. any `collinear` set of vertices,
        such as a binary system or two chemical potential limits of a
        multinary system -- are handled as line segments, with points uniformly
        spaced between the two endpoints.

        Args:
            n_points (int | None):
                `Minimum` number of grid points to generate. The output grid
                will contain at least this many distinct points (regularly
                spaced in barycentric or Cartesian space depending on
                ``cartesian``), as well as the exact vertices themselves if
                ``include_vertices`` is ``True`` (default). Default is 1000.
                Note that large values (>= 1e5) with multinary systems can
                explode, crashing system memory (especially with
                ``cartesian=True``).
            fixed_elements (dict | None):
                A dictionary of chemical potentials to fix (in the format:
                ``{column_name: value}``; e.g. ``{"Li": -2}``), if a reduced /
                constrained chemical potential grid is desired. If provided,
                the ``get_constrained_grid`` method is used.
            cartesian (bool):
                Whether to generate the grid in Cartesian coordinates. If
                ``False`` (default), the grid is generated in barycentric
                coordinates, which is far more efficient, but means that the
                grid is evenly spaced in barycentric ('relative') coordinates,
                and not necessarily in Cartesian coordinates. Irrelevant if it
                is a 1D chemical potential space.
            resolution (float | None):
                If set (and finite), used as the target grid spacing in eV,
                overriding ``n_points``. This is measured over the independent
                chemical potentials (i.e. excluding those which are determined
                by the others). With barycentric generation, the number of
                subdivisions along each simplex dimension is set to
                ``ceil(max_vertex_separation / resolution)`` (so the spacing
                along the longest hull edge is at most ``resolution``); with
                ``cartesian=True``, the range of each chemical potential is
                divided into equal steps of at most ``resolution``. Default is
                ``None`` (use ``n_points``).
            max_points (int | None):
                If set (with ``resolution``), hard cap on the number of grid
                points generated -- i.e. before any points outside the convex
                hull (with ``cartesian``) or duplicates (``drop_duplicates``)
                are dropped, and the exact vertices are added
                (``include_vertices``). A warning stating the achieved vs
                requested resolution is thrown if this cap is hit. Default is
                ``None`` (no cap).
            decimal_places (int):
                The number of decimal places to round the grid coordinates to.
                Note that the tolerance for grid-point matching is
                10^[-decimal_places]. Default is 4.
            drop_duplicates (bool):
                Whether to drop duplicate points in the generated grid. With
                barycentric coordinate generation, there can be duplicate
                points in the generated grid from overlapping simplices, and
                with either generation scheme from ``decimal_places`` rounding
                (when the grid spacing is finer than 10^[-decimal_places]).
                If duplicates are acceptable (likely true for most downstream
                usages; e.g. plotting etc) then this can be set to ``False`` to
                speed up runtime and reduce peak memory. Default is ``True``.
            include_vertices (bool):
                Whether to include the vertices themselves in the generated
                grid. If ``False``, they are not added (``cartesian=True``) or
                are excluded (barycentric generation, where the vertices are
                otherwise grid points). Default is ``True``.
            sort (bool):
                Whether to sort the output rows along the largest-span chemical
                potential coordinate (e.g. so 1D chemical potential spaces are
                path-ordered along the line). Only worth disabling for
                extremely large grids, where this can speed up runtime and
                reduce peak memory. Default is ``True``.

        Returns:
            pd.DataFrame:
                A ``DataFrame`` containing the points within the convex hull.
                Each row represents a point in the grid, with rows sorted along
                the largest-span chemical potential coordinate (if ``sort`` is
                ``True``).
        """
        if fixed_elements:
            return self.get_constrained_grid(
                fixed_elements,
                n_points,
                cartesian,
                resolution,
                max_points,
                decimal_places,
                drop_duplicates,
                include_vertices,
                sort,
            )

        use_resolution = resolution is not None and np.isfinite(resolution)
        if resolution is not None and resolution <= 0:
            raise ValueError(f"`resolution` must be positive, but got {resolution}!")
        if not use_resolution and n_points is None:
            raise ValueError("Either `n_points` or a (finite) `resolution` must be set to generate grids!")

        if self.vertices.shape[1] < 2:
            raise ValueError(
                "Chemical potential grid generation requires at least one independent variable (chemical "
                "potential), i.e. a binary or higher-dimensional system!"
            )
        independent_indices = _independent_columns(self.vertices.to_numpy())
        if not len(independent_indices):
            raise ValueError(
                "All supplied chemical potential limits (vertices) are identical, so no grid can be "
                "generated between them!"
            )
        independent_vars = self.vertices.iloc[:, independent_indices]
        dependent_vars = self.vertices.drop(columns=list(independent_vars.columns))
        n_dims = independent_vars.shape[1]  # affine dimensionality of the chemical-potential region

        ind_vars = independent_vars.to_numpy()
        spans = np.ptp(ind_vars, axis=0)

        if n_dims == 1:  # 1D space (e.g. a binary system, or two limits of a multinary system); stable
            # chemical potential range is just a line segment, for which barycentric and Cartesian grids
            cartesian = False  # are identical -> "hull" = the segment endpoints,
            span_coords = ind_vars[:, int(np.argmax(spans))]  # largest-span μ coordinate
            hull_idx = np.array([np.argmin(span_coords), np.argmax(span_coords)])
        else:
            hull = ConvexHull(ind_vars)  # convex hull of the vertices
            hull_idx = hull.vertices  # indices of the hull points

        # ensure vertices and dependent values are aligned:
        coords_hull = ind_vars[hull_idx]
        values_hull = dependent_vars.to_numpy()[hull_idx]

        if cartesian:  # dense grid covering the entire range of the vertices (inclusive of its bounds)

            def _num_intervals(grid_step: float) -> list[int]:  # per axis (>= 1), so spacings <= step
                return [max(math.ceil(float(span) / grid_step), 1) for span in spans]

            def _num_cartesian_points(grid_step: float) -> int:  # interval endpoints along each axis
                return math.prod(n + 1 for n in _num_intervals(grid_step))

            if resolution is not None and use_resolution:
                step = resolution  # direct (maximum) grid spacing (eV) requested
                if max_points is not None and (n := _num_cartesian_points(step)) > max_points:
                    if max_points < 2**n_dims:  # fewer than the 2 points per axis of the coarsest grid
                        raise ValueError(
                            f"No points found inside convex hull (of chemical potentials); `max_points` "
                            f"({max_points}) is below the minimum {n_dims}-D Cartesian grid size!"
                        )
                    while n > max_points:  # scale to implied density; loop covers ``ceil`` leftovers
                        step = float(np.nextafter(step * (n / max_points) ** (1 / n_dims), np.inf))
                        n = _num_cartesian_points(step)
                    _warn_resolution_clamped(resolution, max_points, step)
            else:  # hull volume (in N-D) / num points = volume per point = step size^N:
                step = (hull.volume / n_points) ** (1 / n_dims)

            while True:  # (refining ``step`` until ``n_points`` are in the hull, if not ``resolution``)
                grid_ranges = [
                    np.linspace(ind_vars[:, i].min(), ind_vars[:, i].max(), num_intervals + 1)
                    for i, num_intervals in enumerate(_num_intervals(step))
                ]
                # flattened N-D grid of points, without full-grid temporaries (for memory):
                grid_points = np.stack(np.meshgrid(*grid_ranges, indexing="ij", copy=False), axis=-1)
                grid_points = grid_points.reshape(-1, n_dims)

                try:  # Delaunay triangulation to get points inside the convex hull
                    grid_with_values = _griddata_linear_in_hull(
                        coords_hull, values_hull, grid_points, tol=10 ** (-decimal_places)
                    )
                except ValueError:  # no grid points inside the convex hull
                    if use_resolution:
                        raise
                else:
                    if use_resolution or len(grid_with_values) >= n_points:
                        break
                step *= 0.9

        else:  # efficiently generate a grid of points inside the convex hull, using barycentric coords:
            grid_with_values = _lattice_in_hull(
                coords_hull,
                values_hull,
                n_points=n_points,
                resolution=resolution,  # resolution handling in ``_lattice_in_hull``
                max_points=max_points,
                include_vertices=include_vertices,
                decimal_places=decimal_places,
            )

        grid_df = pd.DataFrame(  # round in-place & don't copy, to minimise memory for large grids
            np.round(grid_with_values, decimal_places, out=grid_with_values),
            columns=[*list(independent_vars.columns), *list(dependent_vars.columns)],
            copy=False,
        )

        if include_vertices:  # prepend the exact (unrounded) vertices, ensuring the chemical potential
            # limits are in the grid `exactly` (``drop_duplicates`` only drops exactly-equal rows):
            grid_df = pd.concat([self.vertices[grid_df.columns], grid_df], ignore_index=True)

        if drop_duplicates:  # dependent μ is a function of independent coordinates, so compare only those
            grid_df = grid_df.drop_duplicates(subset=list(independent_vars.columns))

        grid_df = (
            grid_df.sort_values(  # sort along the largest-span μ coordinate; giving path-ordered...
                independent_vars.columns[
                    int(np.argmax(spans))
                ],  # ...outputs for 1D spaces (e.g. line plots)
                key=lambda col: col.round(
                    decimal_places
                ),  # rounding so each prepended exact vertex ties..
                kind="stable",  # ...with (and so stably sorts ahead of) its rounded lattice copy
                ignore_index=True,
            )
            if sort
            else grid_df
        )
        return grid_df[list(self.vertices.columns)]  # retain column ordering

    def get_constrained_grid(
        self,
        fixed_elements: dict[str, float],
        n_points: int = 1000,
        cartesian: bool = False,
        resolution: float | None = None,
        max_points: int | None = None,
        decimal_places: int = 4,
        drop_duplicates: bool = True,
        include_vertices: bool = True,
        sort: bool = True,
    ) -> pd.DataFrame:
        r"""
        Generates a grid of points that spans the chemical potential space
        defined by the vertices, constrained by a set of fixed chemical
        potentials.

        By default, the grid is generated in barycentric coordinates (i.e. in
        'relative' coordinates, as weighted averages of the chemical potential
        limits). This is far more efficient than generating a Cartesian grid,
        but means that the grid is evenly spaced in barycentric ('relative')
        coordinates, and not necessarily in Cartesian coordinates. If
        ``cartesian`` is set to ``True``, then a regular grid in Cartesian
        coordinates is generated (however this can be much slower).

        Args:
            fixed_elements (dict):
                A dictionary of chemical potentials to fix (in the format:
                ``{column_name: value}``; e.g. ``{"Li": -2}``). At least two
                chemical potentials must be left free (i.e. a ternary or higher
                system, with at most ``n_elements - 2`` fixed), otherwise no
                chemical potential range remains to grid over.
            n_points (int | None):
                `Minimum` number of grid points to generate, within the
                constrained subspace. The output grid will contain at least
                this many distinct points (regularly spaced in barycentric or
                Cartesian space depending on ``cartesian``), as well as the
                exact vertices of the constrained subspace if
                ``include_vertices`` is ``True`` (default). Default is 1000.
                Note that large values (>= 1e5) with multinary systems can
                explode, crashing system memory (especially with
                ``cartesian=True``).
            cartesian (bool):
                Whether to generate the grid in Cartesian coordinates. If
                ``False`` (default), the grid is generated in barycentric
                coordinates, which is far more efficient, but means that the
                grid is evenly spaced in barycentric ('relative') coordinates,
                and not necessarily in Cartesian coordinates. Irrelevant if it
                is a 1D chemical potential space.
            resolution (float | None):
                If set (and finite), used as the target grid spacing in eV
                within the constrained subspace, overriding ``n_points`` -- see
                the ``get_grid`` docstring. Default is ``None`` (use
                ``n_points``).
            max_points (int | None):
                If set (with ``resolution``), used as a hard cap on the number
                of generated grid points -- see the ``get_grid`` docstring.
                Default is ``None`` (no cap).
            decimal_places (int):
                The number of decimal places to round the grid coordinates to.
                Default is 4.
            drop_duplicates (bool):
                Whether to drop duplicate points in the generated grid. With
                barycentric coordinate generation, there can be duplicate
                points in the generated grid from overlapping simplices, and
                with either generation scheme from ``decimal_places`` rounding
                (when the grid spacing is finer than 10^[-decimal_places]).
                If duplicates are acceptable (likely true for most downstream
                usages; e.g. plotting etc) then this can be set to ``False`` to
                speed up runtime and reduce peak memory. Default is ``True``.
            include_vertices (bool):
                Whether to include the vertices themselves in the generated
                grid. If ``False``, they are not added (``cartesian=True``) or
                are excluded (barycentric generation, where the vertices are
                otherwise grid points). Default is ``True``.
            sort (bool):
                Whether to sort the output rows along the largest-span chemical
                potential coordinate (e.g. so 1D chemical potential spaces are
                path-ordered along the line). Only worth disabling for
                extremely large grids, where this can speed up runtime and
                reduce peak memory. Default is ``True``.

        Returns:
            pd.DataFrame:
                A ``DataFrame`` containing the points within the convex hull,
                constrained by the fixed chemical potentials. Each row
                represents a point in the grid, with rows sorted along the
                largest-span chemical potential coordinate (if ``sort`` is
                ``True``).
        """
        fixed_elements = {
            k if k in self.vertices.columns else f"μ_{k} (eV)": v for k, v in fixed_elements.items()
        }
        variables = [col for col in self.vertices.columns if col not in fixed_elements]
        if len(variables) < 2:  # need >= 2 free chemical potentials (1 independent + 1 dependent) left
            raise ValueError(
                f"Fixing {len(fixed_elements)} of the {len(self.vertices.columns)} chemical potentials "
                f"({', '.join(fixed_elements)}) leaves no free chemical potential range to scan over! "
                f"`fixed_elements` requires a ternary or higher-dimensional system, with at most "
                f"`n_elements - 2` fixed chemical potentials."
            )
        vertices = self.vertices.to_numpy()

        for element, value in fixed_elements.items():
            try:
                vertices = _intersect_hull_with_plane(
                    vertices,
                    list(self.vertices.columns).index(element),
                    value,
                    tol=10 ** (-decimal_places),
                )
            except ValueError as e:
                if "does not meet the hull" in str(e):
                    raise ValueError(
                        f"The input set of fixed chemical potentials does not intersect with the convex "
                        f"hull (i.e. stable chemical potential range) of the host material. Convex hull "
                        f"vertices:\n{self.vertices}\n"
                    ) from e

                raise

        constrained_vertices = pd.DataFrame(vertices, columns=self.vertices.columns).drop_duplicates()
        # these are our new constrained vertices, now we generate the grid (without the fixed element):
        input_constrained_vertices = constrained_vertices.drop(columns=list(fixed_elements.keys()))
        constrained_grid = ChemicalPotentialGrid.from_dataframe(input_constrained_vertices)
        grid_df = constrained_grid.get_grid(
            n_points=n_points,
            cartesian=cartesian,
            resolution=resolution,
            max_points=max_points,
            decimal_places=decimal_places,
            drop_duplicates=drop_duplicates,
            include_vertices=include_vertices,
            sort=sort,
        )

        for element_col_name, value in fixed_elements.items():  # add fixed-element values to the grid
            grid_df[element_col_name] = value

        return grid_df[list(self.vertices.columns)]  # retain column ordering


def _warn_resolution_clamped(resolution: float, max_points: int, achieved_resolution: float) -> None:
    """
    Warn that the requested grid ``resolution`` was coarsened to satisfy the
    ``max_points`` cap.
    """
    warnings.warn(
        f"The requested grid resolution ({resolution:.3g} eV) would generate more than `max_points` "
        f"({max_points}) grid points; which now clamps to an achieved resolution of "
        f"~{achieved_resolution:.3g} eV. Consider a coarser `resolution`, a larger points cap, or "
        f"reducing the grid dimensionality (e.g. via `fixed_elements`); if necessary."
    )


def _intersect_hull_with_plane(
    vertices: np.ndarray,
    axis: int,
    value: float,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Intersect the convex hull with a plane defined by a fixed value of a given
    axis, returning the vertices of the (convex) intersection.

    These lie on the hull edges crossing the plane (or are hull vertices on the
    plane), so are found among the plane crossings of all vertex pairs, reduced
    to the vertices of their convex hull (to within ``tol``).

    Args:
        vertices (np.ndarray):
            Coordinates of the convex-hull vertices.
        axis (int):
            Index of the coordinate you want to fix (0-based).
        value (float):
            The plane, such that ``x[axis] = value``.
        tol (float):
            Numerical tolerance for deciding if points lie on the plane, and
            for merging near-coincident/collinear intersection points.

    Returns:
        np.ndarray:
            Coordinates of the vertices of the intersection between the convex
            hull and the plane.
    """
    signed_dist = vertices[:, axis] - value  # signed distances from the plane along ``axis``
    signed_dist[np.abs(signed_dist) <= tol] = 0.0  # snap vertices (within ``tol``) onto the plane
    if signed_dist.min() > 0 or signed_dist.max() < 0:
        raise ValueError(f"The plane {axis} = {value} does not meet the hull.")

    i, j = np.triu_indices(len(vertices), k=1)  # all vertex pairs (a superset of the hull edges)
    crossing = signed_dist[i] * signed_dist[j] < 0  # opposite signs -> pair crosses the plane
    i, j = i[crossing], j[crossing]
    frac = (signed_dist[i] / (signed_dist[i] - signed_dist[j]))[:, None]  # fraction along the pair (0, 1)
    crossings = vertices[i] + frac * (vertices[j] - vertices[i])
    return _hull_vertices(np.vstack([vertices[signed_dist == 0], crossings]), tol=tol)


def _hull_vertices(points: np.ndarray, tol: float = 0.0) -> np.ndarray:
    """
    Reduce ``points`` to the vertices of their convex hull, within their affine
    subspace (a single point, the endpoints of a line segment, or the
    ``ConvexHull`` vertices over the independent coordinates), merging hull
    facets within ``tol`` of each other (``qhull`` ``C-n``) so that near-
    coincident/collinear boundary points are not returned as spurious vertices.
    """
    points = points[np.sort(np.unique(points, axis=0, return_index=True)[1])]  # dedupe, keep input order
    independent = _independent_columns(points)
    if not len(independent):  # all points identical
        return points
    if len(independent) == 1:  # collinear points -> the segment endpoints
        return points[[points[:, independent[0]].argmin(), points[:, independent[0]].argmax()]]
    qhull_options = f"C-{tol:g}" + (" Qx" if len(independent) > 4 else "")  # ``Qx``: ``scipy`` >4D default
    hull = ConvexHull(points[:, independent], qhull_options=qhull_options)
    return points[np.sort(hull.vertices)]  # hull vertices, in input order


def _lattice_in_hull(
    vertices: np.ndarray,
    Y: np.ndarray | None = None,
    n_points: int = 1000,
    qhull_options: str = "QJ Qbb Qc",
    resolution: float | None = None,
    max_points: int | None = None,
    include_vertices: bool = True,
    decimal_places: int | None = None,
) -> np.ndarray:
    """
    Generate a grid of points inside the convex hull of the given vertices,
    using barycentric coordinates (i.e. weighted averages of the vertices).

    This is a far more efficient way to generate a grid of points inside the
    convex hull than the brute-force approach of generating a Cartesian grid of
    points in the range of the vertices and then filtering out points outside
    the convex hull, but means that the grid is evenly spaced in barycentric
    ('relative') coordinates, but not necessarily in Cartesian coordinates.
    If greater precision is needed in output predictions, one can just scale
    ``n_points`` until convergence.

    Args:
        vertices (np.ndarray):
            (n, k) float array of data points to interpolate between.
        Y (np.ndarray):
            ``(n,)`` or ``(n, m)`` float array of dependent values at
            ``vertices``. If provided, the function also interpolates these
            values at the generated points inside the convex hull. Default is
            ``None``.
        n_points (int):
            `Minimum` number of grid points to generate. The output grid will
            contain at least this many `distinct` points (i.e. not counting
            the copies of points on faces shared between simplices), regularly
            spaced in barycentric space. Default is 1000.
        qhull_options (str):
            Options to pass to ``QHull`` via ``~scipy.spatial.Delaunay``.
            Default is "QJ Qbb Qc", where "QJ" means joggled input to avoid
            precision problems, "Qbb" scales coordinates for better
            conditioning, and "Qc" keeps coplanar points.
        resolution (float | None):
            If set (and finite), used as the target grid spacing (in the units
            of ``vertices``, i.e. eV for chemical potentials), overriding
            ``n_points``: the number of barycentric subdivisions along each
            simplex dimension is set directly to
            ``ceil(max_vertex_separation / resolution)``, so the grid spacing
            along the longest hull edge is at most ``resolution`` (and smaller
            for shorter edges). Default is ``None`` (use ``n_points``).
        max_points (int | None):
            If set (with ``resolution``), used as a hard cap on the number of
            generated grid points (including any copies of points on shared
            simplex faces). A warning stating the achieved vs requested
            resolution is thrown if this cap is hit. Default is ``None`` (no
            cap).
        include_vertices (bool):
            Whether to include the vertices themselves in the generated grid.
            If ``False``, they are excluded (and not counted for
            ``n_points``). Default is ``True``.
        decimal_places (int | None):
            If set, the output grid is rounded to this many decimal places,
            with ``n_points`` then being the minimum number of distinct points
            after rounding. Default is ``None`` (no rounding).

    Returns:
        np.ndarray:
            A grid of points inside the convex hull, in Cartesian coordinates,
            with shape ``(M, k)`` -- or ``(M, k+m)`` if ``Y`` is provided (the
            ``m`` interpolated values appended as the last columns) -- where
            ``M`` is the number of points in the grid.
    """
    if vertices.ndim != 2:
        raise ValueError("`vertices` must be a 2-D array (N_points, N_dimensions)")

    k = vertices.shape[-1]  # ambient dimensionality (of the space the points live in)
    # vertices defines the polytope (k-D polyhedron) of the convex hull; shape (N, k)
    # we then tessellate the hull with Delaunay triangulation, which breaks the polytope into a set of
    # k-D simplices (e.g. triangles in 2D, tetrahedra in 3D; simplest possible polytope in k-D space),
    # which each have k+1 vertices (e.g. 3 vertices for triangles, 4 vertices for tetrahedra, etc)
    if vertices.shape[0] in (2, k + 1):  # single simplex; either a line segment or single full k-simplex
        simplices = np.array([np.arange(vertices.shape[0])])  # no triangulation needed
    else:  # setup Delaunay triangulation
        simplices = Delaunay(vertices, qhull_options=qhull_options).simplices
    k_s = simplices.shape[1] - 1  # intrinsic simplex dimensionality (= k, except for line segments)

    # generate a grid of barycentric coordinates (i.e. weighted averages of the vertices) which are inside
    # the convex hull; for this the total weight should sum to 1, so generate tuples (n0,..,nk) with
    # sum = ``n_points_per_dim``, and then divide by ``n_points_per_dim``:
    def _compositions(r: int, k: int) -> Iterator[tuple[int, ...]]:
        """
        Yield all tuples (n0,...,nk) such that  ∑ n_i = r and n_i ≥ 0.

        Stars-and-bars: choose k cut positions in r+k slots.
        """
        # choose k cut indices; add sentinels at -1 and r+k
        for cuts in itertools.combinations(range(r + k), k):
            prev = -1
            parts = []
            for c in (*cuts, r + k):
                parts.append(c - prev - 1)
                prev = c
            yield tuple(parts)  # (L, k+1); where L depends on binomial(n_points_per_dim + k, k)

    def _n_bary_points(n: int) -> int:  # exact total grid points generated for n subdivisions per simplex
        return len(simplices) * math.comb(n + k_s, k_s)

    max_edge = np.linalg.norm(vertices[:, None] - vertices[None], axis=-1).max()
    use_resolution = resolution is not None and np.isfinite(resolution)
    if resolution is not None and use_resolution:  # direct spacing-based entry point:
        n_points_per_dim = requested_n_per_dim = max(int(np.ceil(max_edge / resolution)), 1)
        if max_points is not None:  # clamp `before` materialising the grid, to the largest n (floored
            # at 1) within budget; ``_n_bary_points`` increases monotonically with n, so bisect:
            n_points_per_dim = max(
                bisect_right(range(n_points_per_dim + 1), max_points, key=_n_bary_points) - 1, 1
            )
            if n_points_per_dim < requested_n_per_dim:
                _warn_resolution_clamped(resolution, max_points, max_edge / n_points_per_dim)
    else:  # smallest n reaching ``n_points``; ``_n_bary_points(n) >= n+1``, so terminates by n = n_points:
        n_points_per_dim = next(n for n in itertools.count(1) if _n_bary_points(n) >= n_points)

    # Note: If one really wanted a regular(ish) grid spacing in Cartesian (i.e. energy) coordinates,
    # the barycentric coordinate grid spacing could be scaled by the Euclidean distance between the simplex
    # vertices (for each simplex), but this should not be necessary/important for most use cases (if
    # more precision is needed in output predictions, can just scale ``n_points`` as needed). Can always
    # be implemented if needed

    Y_2d = np.empty((len(vertices), 0)) if Y is None else np.asarray(Y).reshape(len(Y), -1)  # (n, m)
    precision = 9 if decimal_places is None else decimal_places  # for distinguishing grid points
    while True:  # (refining until ``n_points`` grid points are distinct, if not using ``resolution``)
        compositions = np.array(list(_compositions(n_points_per_dim, k_s)))  # (L, k_s+1)
        if not include_vertices:  # drop the simplex vertices (i.e. all weight on a single vertex)
            compositions = compositions[compositions.max(axis=1) < n_points_per_dim]
        bary_coords = compositions / n_points_per_dim

        # Vectorised Cartesian coordinates (and interpolated values if ``Y`` is provided), written directly
        # into the output array to avoid output-sized temporaries; (S, L, k[+m]) -> reshape -> (S*L, k[+m])
        out = np.empty((len(simplices), len(bary_coords), k + Y_2d.shape[1]))  # S = number of simplices
        np.einsum("LK,SKk->SLk", bary_coords, vertices[simplices], out=out[..., :k])  # K = k_s+1
        np.einsum("LK,SKm->SLm", bary_coords, Y_2d[simplices], out=out[..., k:])  # (S, L, m)
        out = out.reshape(-1, out.shape[-1])
        if decimal_places is not None:
            np.round(out, decimal_places, out=out)

        # simplices share faces, and so the grid points on them (and can overlap for coplanar vertices), so
        # count the distinct points -- stopping if the grid spacing reaches the precision of the points:
        if use_resolution or max_edge / n_points_per_dim < 10.0**-precision:
            return out
        coords = out[:, :k] if decimal_places is not None else np.round(out[:, :k], precision)
        if len(coords) - pd.DataFrame(coords).duplicated().sum() >= n_points:
            return out
        n_points_per_dim += 1


def _griddata_linear_in_hull(
    X: np.ndarray, Y: np.ndarray, xi: np.ndarray, tol: float = 1e-6, qhull_options: str = "QJ Qbb Qc"
):
    """
    Linear ND interpolation of ``xi``, using input data ``X`` and ``Y``, which
    also returns values `on` the convex hull boundary (which ``griddata`` often
    fails to do), dropping query points outside the convex hull.

    Args:
        X (np.ndarray):
            (n, k) float array of data points to interpolate between.
        Y (np.ndarray):
            ``(n,)`` or ``(n, m)`` float array of values at ``X``.
        xi (np.ndarray):
            (L, k) float array of query points to interpolate values for.
        tol (float):
            Tolerance for including boundary points as inside; query points
            within ``tol`` (in the units of ``X``) of the convex hull are kept.
            Default is 1e-6.
        qhull_options (str):
            Options to pass to ``QHull`` via ``~scipy.spatial.Delaunay``.
            Default is "QJ Qbb Qc", where "QJ" means joggled input to avoid
            precision problems, "Qbb" scales coordinates for better
            conditioning, and "Qc" keeps coplanar points.

    Returns:
        np.ndarray:
            ``(N, k+m)`` float array of the ``N <= L`` query points inside the
            convex hull (first ``k`` columns) with their interpolated values
            (last ``m`` columns; ``m = 1`` if ``Y`` is 1D). Raises
            ``ValueError`` if no query points lie inside the hull.
    """
    n, k = np.shape(X)
    # Delaunay triangulation breaks our k-D polyhedron (polytope) of the convex hull into k-D
    # simplices (e.g. triangles in 2D, tetrahedra in 3D; simplest possible polytope in k-D space),
    # which each have k+1 vertices (e.g. 3 vertices for triangles, 4 vertices for tetrahedra, etc).

    if n == k + 1:  # Qhull's lifted-hull Delaunay needs N >= k+2 points, so handle single-simplex cases:
        simplices = np.arange(k + 1)[None, :]  # (1, k+1); S = 1
        Tinv = np.linalg.inv((X[:k] - X[k]).T)  # (k, k); T has columns (v_i - v_k)
        transform = np.empty((1, k + 1, k))  # (1, k+1, k)
        transform[0, :k, :], transform[0, k, :] = Tinv, X[k]  # (k, k) and (k,)
        lam_xi = (xi - X[k]) @ Tinv.T  # (L, k)
        bary = np.concatenate([lam_xi, 1.0 - lam_xi.sum(axis=1, keepdims=True)], axis=1)  # (L, k+1)
        simplex_indices = np.where(np.all(bary >= -tol, axis=1), 0, -1)  # (L,)
    else:  # setup Delaunay triangulation
        delaunay_tri = Delaunay(X, qhull_options=qhull_options)
        simplex_indices = np.concatenate(  # simplex indices; (L,) -> L is len(xi); chunked as ``find_...``
            [delaunay_tri.find_simplex(c, tol=tol) for c in np.array_split(xi, len(xi) // 2**20 + 1)]
        )  # ``...simplex`` copies its input (e.g. otherwise +4 GB for a 1e8-point 4D grid)
        simplices = delaunay_tri.simplices  # (S, k+1)
        transform = delaunay_tri.transform  # (S, k+1, k)

    # ``find_simplex``'s ``tol`` is barycentric, so scales with simplex size; so also require query points
    # to be within ``tol`` (absolute) of the hull:
    candidates = np.flatnonzero(simplex_indices >= 0)  # (N,)
    xi_candidates = xi[candidates]  # (N, k)
    outside = np.zeros(len(candidates), dtype=bool)
    for equation in ConvexHull(X).equations:  # (k+1,) outward facet normal & offset; facet-by-facet, to...
        outside |= xi_candidates @ equation[:-1] + equation[-1] > tol  # ...avoid an (N, F) temporary array
    simplex_indices[candidates[outside]] = -1

    inside_hull = simplex_indices >= 0  # outside = -1; tol treats near-edge as inside; (L,)
    if not inside_hull.any():  # no query points inside the hull
        raise ValueError("No points found inside convex hull (of chemical potentials)")

    X_inside = xi[inside_hull]  # (N, k) where N is number of points inside hull; N <= L
    inside_simplex_indices = simplex_indices[inside_hull]  # (N,); k is the xi (chempot space) dimension

    # Linear interpolation via barycentric coordinates:
    # SciPy exposes an affine map from x to barycentric coords via tri.transform:
    #   For each simplex i:  T_i c = x - r_i, with c[:-1] first d barycentric coordinates,
    #   and c_last = 1 - sum(c[:-1])
    # (This mirrors what ``LinearNDInterpolator`` does under the hood)
    Ti = transform[inside_simplex_indices]  # (N, k+1, k)
    Xdif = X_inside - Ti[:, -1, :]  # x - r, shape (N, k)
    lam = np.einsum("Nij,Nj->Ni", Ti[:, :k, :], Xdif)  # first k barycentrics; (N, k)
    bary_coords = np.concatenate([lam, 1.0 - lam.sum(axis=1, keepdims=True)], axis=1)  # (N, k+1)

    vertex_indices_of_simplices = simplices[inside_simplex_indices]  # (N, k+1)
    Y_2d = np.asarray(Y).reshape(len(Y), -1)  # (n, m); promotes (n,) -> (n, 1)
    vertex_values_of_simplices = Y_2d[vertex_indices_of_simplices]  # (N, k+1, m)
    values_inside = np.einsum("Ni,Nim->Nm", bary_coords, vertex_values_of_simplices)
    # combine input xi points (which are inside hull) with interpolated values for returned output:
    return np.hstack((X_inside, values_inside))


def entries_from_chempot_limits(
    chempots_dict: dict[str, dict],
) -> list[ComputedEntry]:
    """
    Generate a list of |ComputedEntry| objects from a ``doped`` dictionary of
    chemical potential limits.

    These entries will correspond to the ground-state phase for each
    chemically-stable composition in the chemical system, and can be used to
    generate a ``ChemicalPotentialDiagram`` object (used in chemical potential
    heatmap plotting).

    Args:
        chempots_dict (dict[str, dict]):
            ``doped`` chemical potential limits dictionary, as output by
            ``CompetingPhasesAnalyzer.chempots``, having the keys:

                - "limits": {"phaseA-phaseB-phaseC":
                    {"Li": mu_Li, "P": mu_P, ...}, ... }
                - "elemental_refs":
                    {"Li": mu_Li_ref, "P": mu_P_ref, ...}

    Returns:
        list[|ComputedEntry|]:
            List of |ComputedEntry| objects, with energies per formula unit.
    """
    phase_energies: dict[str, list[float]] = defaultdict(list)

    for limit, chempots in chempots_dict["limits"].items():
        for phase in limit.split("-"):
            composition = Composition(phase)
            phase_energies[phase].append(
                sum(composition[el] * float(chempots[str(el)]) for el in composition.elements)
            )  # total energy per formula unit from summed chemical potentials:

    # average duplicates (should all be the same energy anyway)
    entries = [
        ComputedEntry(phase, sum(energies) / len(energies)) for phase, energies in phase_energies.items()
    ]

    # ensure elemental references are included as entries:
    for element, elemental_chempot in chempots_dict.get("elemental_refs", {}).items():
        if element not in phase_energies:
            entries.append(ComputedEntry(element, float(elemental_chempot)))

    return entries


class CompetingPhasesAnalyzer(_EntriesMixin, MSONable):
    def __init__(
        self,
        composition: str | Composition,
        entries: (
            PathLike | list[PathLike] | list[ComputedEntry] | list[ComputedStructureEntry]
        ) = "CompetingPhases",
        subfolder: PathLike | None = None,
        single_extrinsic_phase_limits: bool = False,
        verbose: bool = True,
        processes: int | None = None,
        check_compatibility: bool = True,
    ):
        r"""
        Class for post-processing competing phases calculations, to determine
        the corresponding chemical potentials for the host ``composition``.

        This class can be initialised from VASP outputs (``vasprun.xml``\s) by
        specifying the path to the directory containing the outputs (e.g.
        ``"CompetingPhases"``) or a list of directories, or from a list of
        |ComputedEntry|\s / |ComputedStructureEntry|\s (e.g. for use with
        high-throughput computing architectures such as ``atomate2`` or
        ``AiiDA``).

        Multiprocessing is used by default to speed up parsing of VASP outputs,
        which can be controlled with ``processes``. If parsing hangs, this may
        be due to memory issues, in which case you should reduce ``processes``
        (e.g. 4 or less).

        If extrinsic (dopant/impurity) elements are present, their chemical
        potential limits will also be calculated, where every facet (limit)
        jointly determines ``μ_host`` and ``μ_extrinsic``.

        Args:
            composition (str, |Composition|):
                Composition of the host material (e.g. ``'LiFePO4'``, or
                ``Composition('LiFePO4')``, or ``Composition({"Li":1, "Fe":1,
                "P":1, "O":4})``).
            entries (PathLike, list[PathLike], list[|ComputedEntry|], list[|ComputedStructureEntry|]):
                Either a path to the base folder containing the VASP outputs
                (e.g. ``"CompetingPhases"``; default), which is searched
                recursively for ``vasprun.xml(.gz)`` files, or a list of
                paths to ``vasprun.xml(.gz)`` files / directories.
                Alternatively, can be a list of |ComputedEntry|\s /
                |ComputedStructureEntry|\s.
            subfolder (PathLike):
                Restrict parsing to ``vasprun.xml(.gz)`` files inside
                directories with this name (e.g. ``"Relax"``) -- i.e. with a
                file-structure like:
                ``{Formula}_{spg}_EaH_{EaH}/{subfolder}/vasprun.xml(.gz)``)
                If ``None`` (default), then auto-detects the subfolder: the
                highest-priority name (case-insensitive) among
                ``_SUBFOLDER_PRIORITY`` (``vasp_ncl``, ``singlepoint``,
                ``final``, ``relax``, ``vasp_std``, ``vasp_nkred_std``,
                ``vasp_gam``), `with calculation outputs` (``vasprun.xml(.gz)``
                files) and present in the discovered paths, is used. If none
                match, all found vaspruns are parsed. Set ``subfolder = "."``
                to parse calculation files from the competing phase directory
                with no subfolder.
            single_extrinsic_phase_limits (bool):
                If ``True``, pin ``μ_host`` at the intrinsic chemical potential
                limits, with the corresponding ``μ_extrinsic`` then determined
                at these points -- equivalent to only considering the chemical
                potential limits with a `single` extrinsic competing phase
                (as with ``single_extrinsic_phase_limits`` in
                :class:`CompetingPhases` initialisation). This typically
                returns fewer limits, which can simplify analysis when
                considering multiple extrinsic species at once, but can result
                in substantial portions of the chemical stability region being
                overlooked, and so is rarely recommended. Setting
                ``single_extrinsic_phase_limits=True`` in
                :class:`CompetingPhases` initialisation (to reduce the number
                of extrinsic phases to calculate), but keeping it as ``False``
                in parsing here is a significantly improved (though still
                imperfect) approximation, compared to ``True`` for parsing.
                Default is ``False`` (recommended; parse as normal with no
                restriction on the number of extrinsic phases in equilibrium at
                each facet (limit)).
            verbose (bool):
                Whether to print out information about directories that were
                skipped (due to no ``vasprun.xml(.gz)`` files being found),
                when parsing VASP outputs.
                Default is ``True``.
            processes (int):
                Number of processes to use for multiprocessing for expedited
                parsing of VASP outputs. If ``None`` (default), then the
                parsing time with multiprocessing is estimated based on
                ``vasprun.xml(.gz)`` file sizes, and used if predicted to be
                faster than serial processing. Set to 1 to prevent
                multiprocessing.
            check_compatibility (bool):
                Whether to check the compatibility of the parsed entries,
                by comparing their ``INCAR`` and ``POTCAR`` settings (if
                available). Default is ``True``.

        Key attributes:
            composition (str):
                The bulk (host) composition.
            chempots (dict):
                Dictionary of the chemical potential limits for the host
                material, in the ``doped`` format (i.e. ``{"limits": [{'limit':
                [chempot_dict]}], ...}``). This can be directly used with the
                |DefectThermodynamics| plotting & analysis methods, and saved
                to file with ``dumpfn`` from ``monty.serialization``.
            chempots_df (DataFrame):
                ``DataFrame`` of the chemical potential limits for the host.
            intrinsic_chempots (dict):
                Dictionary of the chemical potential limits for the host
                material considering only intrinsic competing phases (i.e.
                ignoring extrinsic species), in the ``doped`` format. Equal
                to ``chempots`` when no extrinsic species are present.
            intrinsic_chempots_df (DataFrame):
                ``DataFrame`` of the intrinsic chemical potential limits for
                the host (i.e. ignoring extrinsic species).
            elements (list):
                List of all elements in the chemical system (host + extrinsic),
                from all parsed calculations.
            extrinsic_elements (list[str]):
                List of extrinsic elements in the chemical system (not present
                in ``composition``).
            intrinsic_elements (list[str]):
                List of intrinsic elements (i.e. those in ``composition``).
            bulk_entry (|ComputedStructureEntry|):
                The lowest energy computed entry for the host material.
            unstable_host (bool):
                Whether the host material is unstable with respect to competing
                phases (i.e. has an energy above hull > 0).
            entries (list[|ComputedEntry|, |ComputedStructureEntry|]):
                List of all parsed |ComputedEntry|\s /
                |ComputedStructureEntry|\s.
            extrinsic_entries (list[|ComputedEntry|, |ComputedStructureEntry|]):
                Subset of ``entries`` containing one or more extrinsic
                species. Empty if no extrinsic species are present.
            phase_diagram (PhaseDiagram):
                A ``pymatgen`` phase diagram generated from the parsed entries.
                Note that this phase diagram is likely not a full phase diagram
                for this chemical space, as we typically only generate the
                nearby competing phases for the host material to reduce the
                number of calculations.
            intrinsic_phase_diagram (PhaseDiagram):
                A ``pymatgen`` phase diagram containing only entries with
                elements from the host material (i.e. no extrinsic elements).
            elemental_energies (dict):
                Dictionary of the lowest energy elemental phases for each
                element in the chemical system.
            vasprun_paths (list[str]):
                List of paths to the ``vasprun.xml(.gz)`` files that were
                parsed (empty if initialised directly from entries).
            parsed_folders (list):
                List of folders from which VASP calculation outputs were
                parsed, if ``entries`` was given as a path / paths to
                directories.
            single_extrinsic_phase_limits (bool):
                Stored input parameter (see ``Args`` above).
        """
        self.composition = Composition(composition)
        self.elements: list[str] = [c.symbol for c in self.composition.elements]
        self.intrinsic_elements = self.elements.copy()
        self.extrinsic_elements: list[str] = []
        self.single_extrinsic_phase_limits = single_extrinsic_phase_limits

        # _from_vaspruns or _from_entries depending on input
        if not isinstance(entries, PathLike | list):
            raise TypeError(
                f"`entries` must be either a path to a directory containing VASP outputs, "
                f"a list of paths, or a list of ComputedEntry/ComputedStructureEntry objects, "
                f"got type {type(entries)} instead!"
            )
        if not entries:
            raise ValueError("`entries` is empty! Please supply a path / list of paths or entries.")

        self.vasprun_paths: list[str] = []
        self.parsed_folders: list[str] = []

        if isinstance(entries, PathLike) or isinstance(entries[0], PathLike):
            self._from_vaspruns(
                path=entries,
                subfolder=subfolder,
                verbose=verbose,
                processes=processes,
                check_compatibility=check_compatibility,
            )
        else:  # copy, to avoid modifying the input entries (e.g. names & energies above hull):
            self._from_entries(copy.deepcopy(entries), check_compatibility=check_compatibility)

    def _from_entries(
        self, entries: list[ComputedEntry | ComputedStructureEntry], check_compatibility: bool = True
    ) -> None:
        r"""
        Initialises the |CompetingPhasesAnalyzer| object from a list of
        ``pymatgen`` |ComputedEntry|\s / |ComputedStructureEntry|\s.

        Args:
            entries (list[|ComputedEntry|, |ComputedStructureEntry|]):
                List of |ComputedEntry|\s / |ComputedStructureEntry|\s,
                from which to compute the phase diagram and chemical
                potential limits.
            check_compatibility (bool):
                Whether to check the compatibility of the parsed entries,
                by comparing their ``INCAR`` and ``POTCAR`` settings.
                Default is ``True``.
        """
        # drop exact duplicates (i.e. the same calculation, e.g. when combining entries from multiple
        # analyzers, which would otherwise give non-unique names):
        entries = [entry for i, entry in enumerate(entries) if entry not in entries[:i]]
        self.entries = list(entries)  # copy, to avoid re-ordering the input list
        intrinsic_entries: list[ComputedEntry | ComputedStructureEntry] = []
        extrinsic_entries: list[ComputedEntry | ComputedStructureEntry] = []
        bulk_comp_entries: list[ComputedEntry | ComputedStructureEntry] = []
        self.elemental_energies: dict[str, float] = {}

        for entry in entries:
            if len(entry.composition.elements) == 1:  # check if elemental
                el = next(iter(entry.composition.elements)).symbol
                if el not in self.elemental_energies:
                    self.elemental_energies[el] = entry.energy_per_atom
                    if el not in self.elements + self.extrinsic_elements:  # new (extrinsic) element
                        self.extrinsic_elements.append(el)

                elif entry.energy_per_atom < self.elemental_energies[el]:
                    # only include lowest energy elemental polymorph
                    self.elemental_energies[el] = entry.energy_per_atom

            if set(entry.composition.elements).issubset(self.composition.elements):
                intrinsic_entries.append(entry)  # intrinsic phase
                if entry.composition.reduced_composition == self.composition.reduced_composition:  # bulk
                    bulk_comp_entries.append(entry)

            else:  # extrinsic
                extrinsic_entries.append(entry)

        # check elemental references (both intrinsic and extrinsic) have been parsed; and error/warn if not
        all_parsed_entry_element_symbols = {
            el.symbol for entry in entries for el in entry.composition.elements
        }
        missing_elemental_refs = sorted(all_parsed_entry_element_symbols - set(self.elemental_energies))
        if missing_elemental_refs:
            missing_intrinsic = sorted(set(self.intrinsic_elements) & set(missing_elemental_refs))
            if missing_intrinsic:
                raise ValueError(
                    f"No elemental reference phase was parsed for host element(s): {missing_intrinsic}, "
                    f"which is required for chemical potential analyses (phase diagram construction). "
                    f"Please ensure unary (reference) calculations are included for each element in "
                    f"{self.composition.reduced_formula}."
                )
            warnings.warn(  # otherwise we are (just) missing extrinsic elemental references
                f"No elemental reference phase (required for chemical potential analysis) was parsed for "
                f"element(s): {missing_elemental_refs}, but these appear in some parsed (extrinsic) "
                f"competing phase entries. Entries containing these elements will be excluded from "
                f"analysis. Add the missing unary reference calculations to include them."
            )

            def _entry_contains_missing_elemental_ref(
                entry: ComputedEntry | ComputedStructureEntry,
            ) -> bool:
                return any(el.symbol in missing_elemental_refs for el in entry.composition.elements)

            filtered_entries = [e for e in entries if not _entry_contains_missing_elemental_ref(e)]
            if not filtered_entries:
                raise ValueError(
                    "After excluding phases containing elements without elemental reference entries, "
                    "no computed entries remained!"
                )
            extrinsic_entries = [
                e for e in extrinsic_entries if not _entry_contains_missing_elemental_ref(e)
            ]
            self.entries = filtered_entries

        if not bulk_comp_entries:
            intrinsic_compositions = (
                {entry.composition.reduced_formula for entry in intrinsic_entries}
                if intrinsic_entries
                else None
            )
            raise ValueError(
                f"Could not find bulk phase for {self.composition.reduced_formula} in the supplied "
                f"data. Found intrinsic phase diagram entries for: {intrinsic_compositions}"
            )

        # lowest energy bulk phase
        self.bulk_entry = min(bulk_comp_entries, key=lambda x: x.energy_per_atom)
        self.unstable_host = False

        # sort extrinsic elements and energies dict by periodic table positioning (deterministically),
        # and add to self.elements:
        self.extrinsic_elements = sorted(self.extrinsic_elements, key=_element_sort_func)
        self.elemental_energies = dict(
            sorted(self.elemental_energies.items(), key=lambda x: _element_sort_func(x[0]))
        )  # comprises all elements for which at least 1 elemental (unary) phase has been parsed
        self.elements += self.extrinsic_elements

        self.intrinsic_phase_diagram = PhaseDiagram(
            intrinsic_entries,
            list(map(Element, self.composition.elements)),  # preserve bulk comp element ordering
        )

        # check if it's stable and if not, warn user and downshift to get _least_ unstable point on convex
        # hull for the host material
        if self.bulk_entry not in self.intrinsic_phase_diagram.stable_entries:
            self.unstable_host = True
            eah = self.intrinsic_phase_diagram.get_e_above_hull(self.bulk_entry)
            warnings.warn(
                f"{self.composition.reduced_formula} is not stable with respect to competing phases, "
                f"having an energy above hull of {eah:.4f} eV/atom.\n"
                f"Formally, this means that (based on the supplied athermal calculation data) the host "
                f"material is unstable and so has no chemical potential limits; though in reality the "
                f"host may be stabilised by temperature effects etc, or just a metastable phase.\n"
                f"Here we will determine a single chemical potential 'limit' corresponding to the least "
                f"unstable (i.e. closest) point on the convex hull for the host material, "
                f"as an approximation for the true chemical potentials.\n"
                f"If you have calculated energy corrections for the host and/or competing phases (e.g. "
                f"finite-temperature free energy contributions), these can be included by adjusting the "
                f"entry energies, as shown at: "
                f"https://doped.readthedocs.io/en/latest/Tips.html#formation-energy-corrections-"
                f"temperature-theory"
            )
            # decrease bulk_pde energy per atom by ``energy_above_hull`` + 0.1 meV/atom
            name = description = (
                "Manual energy adjustment to move the host composition to the calculated convex hull"
            )
            renormalised_bulk_entry = _renormalise_entry(
                self.bulk_entry, eah + 1e-4, name=name, description=description
            )
            self.intrinsic_phase_diagram = PhaseDiagram(
                [*self.intrinsic_phase_diagram.entries, renormalised_bulk_entry],
                list(map(Element, self.composition.elements)),  # preserve bulk comp element ordering
            )

        self.phase_diagram = PhaseDiagram(
            [*self.intrinsic_phase_diagram.entries, *extrinsic_entries],
            list(map(Element, self.composition.elements + self.extrinsic_elements)),  # preserve ordering
        )

        for entry in self.phase_diagram.entries:
            formation_energy = self.phase_diagram.get_form_energy_per_atom(entry)
            if not np.isfinite(formation_energy):
                warnings.warn(
                    f"Entry for {entry.reduced_formula} has an infinite/NaN calculated formation energy, "
                    f"indicating an issue with parsing. This may cause failures in chemical potential "
                    f"analyses, and should be checked!"
                )

            # set energies above hull of entries in the intrinsic phase diagram
            entry.data["energy_above_hull"] = self.phase_diagram.get_e_above_hull(entry)

        for entry in self.entries:  # regenerate existing ``doped`` names with outdated energies above hull
            # (e.g. entries reused from another analyzer, with different competing phases / energies):
            named_eah = (entry.data.get("doped_name") or "").partition("_EaH_")[2].split("_")[0]
            if named_eah.replace(".", "", 1).isdigit() and float(named_eah) != round(
                entry.data.get("energy_above_hull", 0), max(len(named_eah.partition(".")[2]), 3)
            ):
                entry.data["doped_name"] = None

        # then sort:
        self.entries.sort(key=lambda x: _entries_sort_func(x, bulk_composition=self.composition))
        _name_entries_and_handle_duplicates(self.entries)  # set entry names

        if check_compatibility:  # after naming, so that warnings distinguish polymorphs
            # check entry compatibilities:
            # take first of bulk entry, bulk comp entries, intrinsic, all entries which have INCAR/POTCAR
            # data as template entries for compatibility checking:
            candidate_entries = [self.bulk_entry, *bulk_comp_entries, *intrinsic_entries, *self.entries]
            incar_template_entry = next((e for e in candidate_entries if e.data.get("incar")), None)
            potcar_template_entry = next(
                (e for e in candidate_entries if e.data.get("potcar_symbols")), None
            )
            if incar_template_entry is not None:
                for entry in self.entries:
                    if not entry.data.get("incar"):
                        continue  # e.g. MP entries mixed with parsed calculations; nothing to compare
                    incar_mismatches = compare_incar_tags(
                        entry.data["incar"],
                        incar_template_entry.data["incar"],
                        ignore_tags={"NKRED"},  # no NKRED mismatch warnings for competing phases
                        warn=False,
                    )  # warned collectively below if any mismatches
                    # ignore ISIF warnings in cases of supercell calculations (i.e. either gas calculations
                    # or bulk supercell -- assumed to be the correct volume), or unknown cell volumes:
                    entry.data["mismatching_INCAR_tags"] = [
                        i
                        for i in incar_mismatches
                        if i[0] != "ISIF"
                        or all(
                            (ent.structure.volume if hasattr(ent, "structure") else np.inf) < 800
                            for ent in [incar_template_entry, entry]
                        )
                    ] or False

                mismatching_INCAR_warnings = sorted(
                    [
                        (entry.data["doped_name"], tuple(entry.data.get("mismatching_INCAR_tags")))
                        for entry in self.entries
                        if entry.data.get("mismatching_INCAR_tags")
                    ],
                    key=lambda x: (len(x[1]), x[0]),
                    reverse=True,
                )  # sort by number of mismatches, reversed
                if mismatching_INCAR_warnings:
                    warnings.warn(
                        f"There are mismatching INCAR tags for (some of) your competing phases "
                        f"calculations which are likely to cause errors in the parsed results (energies "
                        f"& thus chemical potential limits). Found the following differences:\n"
                        f"(in the format: 'Entries: (INCAR tag, value in entry calculation, "
                        f"value in reference calculation))':"
                        f"\n{_format_mismatching_incar_warning(mismatching_INCAR_warnings)}\n"
                        f"Where {incar_template_entry.data['doped_name']} was used as the reference entry "
                        f"calculation.\n"
                        f"In general, the same INCAR settings should be used in all final calculations "
                        f"for these tags which can affect energies!"
                    )

            if potcar_template_entry is not None:
                # reference POTCAR for each element, from the template entry, or (for elements absent from
                # it, e.g. extrinsic species) the lowest energy above hull entry containing that element:
                reference_potcar_symbols: dict[str, dict] = {}
                for ref_entry in [potcar_template_entry, *self.entries]:
                    for symbol in ref_entry.data.get("potcar_symbols") or []:
                        reference_potcar_symbols.setdefault(_element_from_potcar_symbol(symbol), symbol)

                for entry in self.entries:
                    if not entry.data.get("potcar_symbols"):
                        continue
                    potcar_mismatches = compare_potcar_symbols(
                        entry.data["potcar_symbols"],
                        list(reference_potcar_symbols.values()),
                        warn=False,
                        only_matching_elements=True,
                    )  # warned collectively below if any mismatches
                    entry.data["mismatching_POTCAR_symbols"] = potcar_mismatches or False

                mismatching_potcars_warnings = sorted(
                    [
                        (entry.data["doped_name"], entry.data.get("mismatching_POTCAR_symbols"))
                        for entry in self.entries
                        if entry.data.get("mismatching_POTCAR_symbols")
                    ],
                    key=lambda x: (len(x[1]), x[0]),
                    reverse=True,
                )  # sort by number of mismatches, reversed
                if mismatching_potcars_warnings:
                    joined_info_string = "\n".join(
                        [f"{name}: {mismatching}" for name, mismatching in mismatching_potcars_warnings]
                    )
                    warnings.warn(
                        f"There are mismatching POTCAR symbols for (some of) your competing phases "
                        f"calculations which are likely to cause errors in the parsed results (energies & "
                        f"thus chemical potential limits). Found the following differences:\n"
                        f"(in the format: (entry POTCARs, reference POTCARs)):"
                        f"\n{joined_info_string}\n"
                        f"Where {potcar_template_entry.data['doped_name']} (or, for elements absent from "
                        f"it, the lowest energy above hull entry containing that element) was used as the "
                        f"reference entry calculation.\n"
                        f"In general, the same POTCAR settings should be used in all final calculations "
                        f"for these tags which can affect energies!"
                    )

        self.extrinsic_entries = [
            entry
            for entry in self.entries
            if not set(entry.composition.elements).issubset(self.composition.elements)
        ]

        # update ordering in PhaseDiagram entries to match:
        self.intrinsic_phase_diagram.entries = sorted(
            self.intrinsic_phase_diagram.entries,
            key=lambda x: _entries_sort_func(x, bulk_composition=self.composition),
        )
        self.phase_diagram.entries = sorted(
            self.phase_diagram.entries,
            key=lambda x: _entries_sort_func(x, bulk_composition=self.composition),
        )
        self.chempots_df = self.calculate_chempots(
            verbose=False, single_extrinsic_phase_limits=self.single_extrinsic_phase_limits
        )

    def _from_vaspruns(
        self,
        path: PathLike | list[PathLike] = "CompetingPhases",
        subfolder: PathLike | None = None,
        verbose: bool = True,
        processes: int | None = None,
        check_compatibility: bool = True,
    ) -> None:
        r"""
        Parses competing phase energies from ``vasprun.xml(.gz)`` outputs,
        generating |ComputedStructureEntry|\s and then continuing
        initialisation with the ``CompetingPhasesAnalyzer._from_entries``
        method.

        Recursively searches for ``vasprun.xml(.gz)`` files under ``path``.
        When ``subfolder`` is set, only vaspruns inside directories with that
        name are used.  When ``subfolder`` is ``None`` (default), the
        highest-priority subfolder present among ``_SUBFOLDER_PRIORITY``
        (``vasp_ncl``, ``singlepoint``, ``final``, ``relax``, ``vasp_std``,
        ``vasp_nkred_std``, ``vasp_gam``; case-insensitive),
        `with calculation outputs` (``vasprun.xml(.gz)`` files) and present in
        the discovered paths, is used. If none of these are found, all
        discovered ``vasprun.xml(.gz)`` files are parsed.

        If ``path`` is a list, each element may be a direct path to a
        ``vasprun.xml(.gz)`` file **or** to the directory directly containing
        one (i.e. not searched recursively).

        Args:
            path (PathLike or list):
                Either a path to the base folder containing competing phase
                calculation outputs (searched recursively for
                ``vasprun.xml(.gz)`` files), or a list of paths to
                ``vasprun.xml(.gz)`` files / directories.
            subfolder (PathLike):
                Restrict to ``vasprun.xml(.gz)`` files in directories with
                this name.  Default is ``None``, in which case the subfolder is
                auto-detected (see above).
            verbose (bool):
                Whether to print out information about directories that were
                skipped (due to no ``vasprun.xml(.gz)`` files being found).
                Default is ``True``.
            processes (int):
                Number of processes to use for multiprocessing for expedited
                parsing of VASP outputs. If ``None`` (default), then the
                parsing time with multiprocessing is estimated based on
                ``vasprun.xml(.gz)`` file sizes, and used if predicted to be
                faster than serial processing. Set to 1 to prevent
                multiprocessing.
            check_compatibility (bool):
                Whether to check the compatibility of the parsed entries,
                by comparing their ``INCAR`` and ``POTCAR`` settings.
                Default is ``True``.
        """
        if isinstance(path, list):
            self._collect_vaspruns_from_list(path, verbose)
        else:
            self._collect_vaspruns_from_directory(path, subfolder, verbose)

        if not self.vasprun_paths:
            raise FileNotFoundError(
                f"No vasprun.xml(.gz) files found under '{path}'. Please check that the folder structure "
                f"and input parameters are in the correct format (see docs/tutorials)."
            )

        # Ignore POTCAR warnings when loading vasprun.xml
        # pymatgen assumes the default PBE with no way of changing this
        _ignore_pmg_warnings()

        self.entries = []
        failed_parsing_dict: dict[str, list] = {}
        if processes is None:  # multiprocessing?
            # from quick tests; Pool takes about 2.75s to initialise, with negligible additional cost per
            # process, and vasprun parsing with pymatgen v2025.1.9 takes ~0.025 s/MB (uncompressed file
            # size; with gzip compressing large vasprun.xml files by ~15-20x) -- (~1.5-3x faster after SK's
            # updates to vasprun parsing in pymatgen v2025.4.16).
            # So for multiprocessing to be worth it, we need at least 2 vaspruns to parse, with a summed
            # uncompressed vasprun file size, excluding the largest one, of around >100 Mb
            def _estimate_uncompressed_vasprun_size(vasprun_path: str) -> float:
                if not os.path.exists(vasprun_path):  # e.g. listed without ``.gz``; handled when parsing
                    return 0
                return (os.path.getsize(vasprun_path) / 1e6) * (20 if vasprun_path.endswith(".gz") else 1)

            vasprun_sizes_MB = [
                _estimate_uncompressed_vasprun_size(vasprun_path) for vasprun_path in self.vasprun_paths
            ]
            mp_context = get_mp_context()
            if sum(vasprun_sizes_MB) - max(vasprun_sizes_MB) > 100:
                # only multiprocess as much as makes sense (at most one process per large vasprun):
                num_large_vaspruns = sum(1 for size in vasprun_sizes_MB if size > 20)
                processes = min(max(1, mp_context.cpu_count() - 1), num_large_vaspruns)
            else:
                processes = 1

        parsing_results = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UnconvergedVASPWarning)  # checked and warned later
            if processes > 1:  # multiprocessing
                with pool_manager(processes) as pool:  # result is parsed vasprun
                    for result in tqdm(
                        pool.imap_unordered(
                            _parse_entry_from_vasprun_and_catch_exception, self.vasprun_paths
                        ),
                        total=len(self.vasprun_paths),
                        desc="Parsing vaspruns...",
                    ):
                        parsing_results.append(result)
            else:
                for vasprun_path in tqdm(self.vasprun_paths, desc="Parsing vaspruns..."):
                    parsing_results.append(_parse_entry_from_vasprun_and_catch_exception(vasprun_path))

        electronic_unconverged_vaspruns = []
        ionic_unconverged_vaspruns = []
        for result in parsing_results:
            if isinstance(result[0], ComputedEntry):
                # successful parse; result is entry, parsed folder, converged electronic and ionic
                self.entries.append(result[0])
                self.parsed_folders.append(result[1])
                if not result[2]:
                    electronic_unconverged_vaspruns.append(result[1])
                if not result[3]:
                    ionic_unconverged_vaspruns.append(result[1])
            else:  # failed parse; result is error message and path
                failed_parsing_dict.setdefault(str(result[0]), []).append(result[1])

        if failed_parsing_dict:
            warning_string = (
                "Failed to parse the following `vasprun.xml` files:\n(files: error)\n"
                + "\n".join([f"{paths}: {error}" for error, paths in failed_parsing_dict.items()])
            )
            warnings.warn(warning_string)

        # check if any vaspruns are unconverged, and warn together:
        for unconverged_vaspruns, unconverged_type in zip(
            [electronic_unconverged_vaspruns, ionic_unconverged_vaspruns],
            ["Electronic", "Ionic"],
            strict=False,
        ):
            if unconverged_vaspruns:
                warnings.warn(
                    f"{unconverged_type} convergence was not reached for vaspruns in:\n"
                    + "\n".join(unconverged_vaspruns)
                )

        if not self.entries:
            raise FileNotFoundError(
                "No vasprun files have been parsed, suggesting issues with parsing! Please check that "
                "folders and input parameters are in the correct format (see docstrings/tutorials)."
            )

        return self._from_entries(self.entries, check_compatibility=check_compatibility)

    def _collect_vaspruns_from_list(self, path_list: list[PathLike], verbose: bool = True) -> None:
        """
        Populate ``self.vasprun_paths`` from a list of paths, where each entry
        can be a direct ``vasprun.xml(.gz)`` path or the directory directly
        containing one.

        Directories without one are skipped, with a warning if ``verbose``.
        """
        skipped_folders = []
        for entry_path in path_list:
            if os.path.isfile(entry_path) or (
                "vasprun.xml" in str(entry_path) and not os.path.basename(entry_path).startswith(".")
            ):
                self.vasprun_paths.append(str(entry_path))
                continue

            vasprun_path = self._find_vasprun_in_directory(entry_path)
            if vasprun_path is not None:
                self.vasprun_paths.append(str(vasprun_path))
            else:
                skipped_folders.append(str(entry_path))

        if verbose:
            _warn_skipped_folders("vasprun.xml", skipped_folders)

    def _collect_vaspruns_from_directory(
        self,
        path: PathLike,
        subfolder: PathLike | None = None,
        verbose: bool = True,
    ) -> None:
        """
        Recursively search ``path`` for ``vasprun.xml(.gz)`` files, using the
        :func:`~doped.utils.parsing._find_calc_outputs` helper for file
        discovery and subfolder auto-detection.
        """
        root = Path(path)
        if not root.is_dir():
            raise FileNotFoundError(f"No such file or directory: '{path}'")

        calc_files_df, _folders, resolved_subfolder = _find_calc_outputs(root, subfolder)
        if not calc_files_df.empty:  # ignore ``k``-point convergence test calculations:
            calc_files_df = calc_files_df[
                ["kpoint_converge" not in p.relative_to(root).parts for p in calc_files_df["folder_path"]]
            ]
        if calc_files_df.empty:
            return

        subfolder_suffix = ""  # for the skipped folders warning
        if resolved_subfolder != ".":  # actual subfolder found
            filtered = calc_files_df[
                calc_files_df["folder_path"].apply(lambda p: p.name.lower() == resolved_subfolder.lower())
            ]
            if not filtered.empty:
                calc_files_df = filtered
                subfolder_suffix = f"/{resolved_subfolder}"
            else:
                warnings.warn(
                    f"No vasprun.xml files found in '{resolved_subfolder}' subfolders under {path}. "
                    f"Using all {len(calc_files_df)} vasprun.xml files found."
                )
        elif subfolder is not None:  # ``subfolder = "."``; only outputs directly in the phase directories
            calc_files_df = calc_files_df[calc_files_df["folder_path"].apply(lambda p: p.parent == root)]

        parsed_folders = set()  # top-level folders in ``path`` with parsed outputs
        for directory in sorted(calc_files_df["folder_path"].unique()):
            if (vasprun_path := self._find_vasprun_in_directory(directory)) is not None:
                self.vasprun_paths.append(vasprun_path)
                parsed_folders.add(os.path.relpath(directory, root).split(os.sep)[0])

        if verbose:  # warn about calculation folders in ``path`` without parsed outputs
            _warn_skipped_folders(
                "vasprun.xml",
                [
                    f"{folder.name}{subfolder_suffix}"
                    for folder in sorted(root.iterdir())
                    if folder.is_dir()
                    and not folder.name.startswith(".")
                    and folder.name not in parsed_folders
                    and _is_calc_folder_name(folder.name)
                ],
                path,
            )

    @staticmethod
    def _find_vasprun_in_directory(directory: PathLike) -> str | None:
        """
        Find a single ``vasprun.xml(.gz)`` in ``directory``.

        Returns the path as a string, or ``None`` if not found.
        """
        vasprun_path, multiple = None, False
        with contextlib.suppress(FileNotFoundError):
            vasprun_path, multiple = _get_output_files_and_check_if_multiple("vasprun.xml", str(directory))
        if vasprun_path and os.path.exists(vasprun_path):
            if multiple:
                _multiple_files_warning("vasprun.xml", directory, vasprun_path, dir_type="competing phase")
            return str(vasprun_path)
        return None

    def get_formation_energy_df(
        self,
        prune_polymorphs: bool = False,
        include_raw_energies: bool = False,
        skip_rounding: bool = False,
    ) -> pd.DataFrame:
        """
        Generate a ``DataFrame`` of the formation energies of parsed competing
        phases calculations.

        Useful for quick summary and analysis of results, e.g. to include in
        the SI of journal articles or a thesis -- to aid open-science and
        reproducibility, or for quick data sharing, or for use with other
        codes. Can be saved to file with ``formation_energy_df.to_csv()`` etc.

        Rows are sorted according to ``CompetingPhasesAnalyzer.entries``, which
        by default is sorted by energy above hull (with the host composition
        first), then by the number of elements in the formula, then by the
        position of elements in the periodic table (main group elements, then
        transition metals, sorted by row), then alphabetically.

        Args:
            prune_polymorphs (bool):
                Whether to only write the lowest energy polymorphs for each
                composition. Doesn't affect chemical potential limits (only the
                ground-state polymorphs matter for this).
                Default is False.
            include_raw_energies (bool):
                Whether to include the raw (QM/DFT) energies in the output
                ``DataFrame``. Default is ``False``.
            skip_rounding (bool):
                Whether to skip rounding the energies to 3 decimal places
                (1 meV/atom or meV/fu) for cleanliness. Default is ``False``.
        """
        rows = []
        for entry in self.entries:
            composition = entry.composition
            formula_units = composition.get_reduced_composition_and_factor()[1]
            kpoints_data = entry.data.get("kpoints")
            kpoints_string = (
                "x".join(str(k) for k in kpoints_data[0])
                if (kpoints_data and len(kpoints_data) == 1)
                else "N/A"
            )
            space_group = (
                entry.data.get("doped_name", f"{entry.name}_N/A_EaH_")
                .split(f"{entry.name}_")[1]
                .split("_EaH_")[0]
            )

            rows.append(
                {
                    "Formula": composition.reduced_formula,
                    "Space Group": space_group,
                    "Energy above Hull (eV/atom)": entry.data.get("energy_above_hull", "N/A"),
                    "Formation Energy (eV/fu)": self.phase_diagram.get_form_energy(entry) / formula_units,
                    "Formation Energy (eV/atom)": self.phase_diagram.get_form_energy_per_atom(entry),
                    "Raw Energy (eV/fu)": entry.energy / formula_units,
                    "Raw Energy (eV/atom)": entry.energy_per_atom,
                    "k-points": kpoints_string,
                }
            )

        formation_energy_df = pd.DataFrame(rows)

        if prune_polymorphs:  # only keep the lowest energy polymorphs
            indices = formation_energy_df.groupby("Formula")["Raw Energy (eV/atom)"].idxmin()
            formation_energy_df = formation_energy_df.loc[sorted(indices)]  # retain ordering

        if not include_raw_energies:
            formation_energy_df = formation_energy_df.drop(
                columns=["Raw Energy (eV/fu)", "Raw Energy (eV/atom)"]
            )
        formation_energy_df = formation_energy_df.round(3) if not skip_rounding else formation_energy_df

        return formation_energy_df.set_index("Formula")

    def calculate_chempots(
        self,
        extrinsic: str | Element | Iterable[str] | Iterable[Element] | None = None,
        single_extrinsic_phase_limits: bool | None = None,
        sort_by: str | None = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Calculates the chemical potential limits for the host composition
        (``self.composition``) and any ``extrinsic`` elements (which defaults
        to ``self.extrinsic_elements`` -- i.e. all extrinsic elements present
        in ``self.entries``).

        If extrinsic (dopant/impurity) elements are present, their chemical
        potential limits will also be calculated, where every facet (limit)
        jointly determines ``μ_host`` and ``μ_extrinsic``.

        Args:
            extrinsic (str | Element | Iterable[str] | Iterable[Element] | None):
                If set, will calculate the chemical potential limits for these
                extrinsic elements (and all intrinsic elements) only. Can be a
                single element (``str`` or ``Element``), or a list of elements.
                If ``None`` (default), uses ``self.extrinsic_elements`` (all
                extrinsic elements present).
            single_extrinsic_phase_limits (bool | None):
                If ``True``, pin ``μ_host`` at the intrinsic chemical potential
                limits, with the corresponding ``μ_extrinsic`` then determined
                at these points -- equivalent to only considering the chemical
                potential limits with a `single` extrinsic competing phase
                (as with ``single_extrinsic_phase_limits`` in
                :class:`CompetingPhases` initialisation). This typically
                returns fewer limits, which can simplify analysis when
                considering multiple extrinsic species at once, but can result
                in substantial portions of the chemical stability region being
                overlooked, and so is rarely recommended. Setting
                ``single_extrinsic_phase_limits=True`` in
                :class:`CompetingPhases` initialisation (to reduce the number
                of extrinsic phases to calculate), but keeping it as ``False``
                in parsing here is a significantly improved (though still
                imperfect) approximation, compared to ``True`` for parsing.
                If ``None`` (default), uses
                ``self.single_extrinsic_phase_limits`` (as set in
                initialisation; ``False`` by default (recommended), parsing as
                normal with no restriction on the number of extrinsic phases in
                equilibrium at each facet (limit)).
            sort_by (str):
                If set, will sort the chemical potential limits in
                ``self.(intrinsic_)chempots`` and the output ``DataFrame``
                according to the chemical potential of the specified element
                (from element-rich to element-poor conditions).
            verbose (bool):
                If ``True`` (default), will print the parsed chemical potential
                limits.

        Returns:
            pd.DataFrame:
                ``DataFrame`` of the chemical potential limits (with respect to
                the elemental reference energies), also stored as
                ``self.chempots_df``.
        """
        if extrinsic is None:
            extrinsic_iter: Iterable[str | Element] = self.extrinsic_elements
        elif isinstance(extrinsic, str | Element):
            extrinsic_iter = [extrinsic]
        else:
            extrinsic_iter = list(extrinsic)
        extrinsic_elements = [  # (ignoring any host elements, which are always included)
            Element(e) for e in extrinsic_iter if Element(e).symbol not in self.intrinsic_elements
        ]
        if single_extrinsic_phase_limits is None:
            single_extrinsic_phase_limits = self.single_extrinsic_phase_limits

        if missing_extrinsic := [
            elt for elt in extrinsic_elements if elt.symbol not in self.elemental_energies
        ]:
            raise ValueError(
                f"Elemental reference phase for the specified extrinsic species "
                f"{[elt.symbol for elt in missing_extrinsic]} was not parsed, but is necessary for "
                f"chemical potential calculations. Please ensure that this phase is present in the "
                f"calculation directory and is being correctly parsed."
            )
        if sort_by is not None and sort_by not in (
            elements := [*self.intrinsic_elements, *(elt.symbol for elt in extrinsic_elements)]
        ):
            raise ValueError(f"`sort_by` ({sort_by}) must be one of the elements considered: {elements}!")

        self.chempots = self.intrinsic_chempots = get_doped_chempots_from_entries(
            self.intrinsic_phase_diagram.entries,
            self.composition,
            single_chempot_limit=self.unstable_host,
        )  # self.chempots overwritten below when extrinsic elements present

        def _get_chempots_df_from_chempots(chempots: dict) -> pd.DataFrame:
            return pd.DataFrame.from_dict(  # chemical potentials as pandas dataframe
                chempots["limits_wrt_el_refs"], orient="index"
            ).rename_axis("Limit")

        chempots_df = self.intrinsic_chempots_df = _get_chempots_df_from_chempots(self.intrinsic_chempots)

        if extrinsic_elements:
            if not single_extrinsic_phase_limits:
                allowed_symbols = set(self.intrinsic_elements) | {elt.symbol for elt in extrinsic_elements}
                self.chempots = get_doped_chempots_from_entries(
                    [
                        entry
                        for entry in self.phase_diagram.entries
                        if {el.symbol for el in entry.composition.elements}.issubset(allowed_symbols)
                    ],
                    self.composition,
                    single_chempot_limit=self.unstable_host,
                )
                chempots_df = _get_chempots_df_from_chempots(self.chempots)
            else:  # single extrinsic phase limits
                for extrinsic_element in extrinsic_elements:
                    chempots_df = self._calculate_dilute_extrinsic_chempot_lims(
                        extrinsic_element=extrinsic_element,
                        chempots_df=chempots_df,
                    )  # updates self.chempots, returns the updated chempots_df

        if sort_by is not None:  # sort chempots_df, self.chempots and self.intrinsic_chempots:
            # (stable sort, for the same ordering of tied limits in the ``DataFrame``\s and dicts)
            chempots_df = chempots_df.sort_values(by=sort_by, ascending=False, kind="stable")

            def _sort_chempots_dict_by(chempots_dict: dict, sort_by: str) -> dict:
                for limit_key in ["limits_wrt_el_refs", "limits"]:
                    chempots_dict[limit_key] = dict(
                        sorted(chempots_dict[limit_key].items(), key=lambda x: x[1][sort_by], reverse=True)
                    )
                return chempots_dict

            _sort_chempots_dict_by(self.chempots, sort_by)
            if sort_by in self.intrinsic_elements:  # extrinsic species are absent from intrinsic_chempots
                self.intrinsic_chempots_df = self.intrinsic_chempots_df.sort_values(
                    by=sort_by, ascending=False, kind="stable"
                )
                _sort_chempots_dict_by(self.intrinsic_chempots, sort_by)

        # re-sort chempots_df columns and self.chempots inner dicts to match self.elements ordering:
        chempots_df = chempots_df[[el for el in self.elements if el in chempots_df.columns]]
        self.intrinsic_chempots_df = self.intrinsic_chempots_df[
            [el for el in self.intrinsic_elements if el in chempots_df.columns]
        ]
        for limit_key in ["limits", "limits_wrt_el_refs"]:
            self.chempots[limit_key] = {
                limit: {el: chempot_dict[el] for el in self.elements if el in chempot_dict}
                for limit, chempot_dict in self.chempots[limit_key].items()
            }
            self.intrinsic_chempots[limit_key] = {
                limit: {el: chempot_dict[el] for el in self.intrinsic_elements if el in chempot_dict}
                for limit, chempot_dict in self.intrinsic_chempots[limit_key].items()
            }

        if verbose:
            print("Calculated chemical potential limits (in eV wrt elemental reference phases): \n")
            print(chempots_df)

        self.chempots_df = chempots_df
        return chempots_df

    def _calculate_dilute_extrinsic_chempot_lims(
        self, extrinsic_element: Element, chempots_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        This function calculates chemical potential limits for extrinsic /
        dopant elements, using the single-extrinsic-phase-limits approximation
        (``full_sub_approach=False`` in PyCDT): host (intrinsic) element
        chemical potentials are pinned by the intrinsic phase diagram limits
        (computed without any extrinsic phases), and for each intrinsic limit
        we then find the extrinsic phase that most strictly bounds
        ``μ_extrinsic_element``.

        This is the ``single_extrinsic_phase_limits=True`` procedure, where
        only chemical potential limits with 1 extrinsic phase in equilibrium
        are considered.

        As discussed in the :class:`CompetingPhasesAnalyzer` docstring, this
        approach is very rarely recommended, as it can result in substantial
        portions of the chemical stability region being neglected.

        For an extrinsic phase with formula ``{host}X_n``, its stability
        constraint is: ``n_X·μ_X + Σ_{i ∈ host} n_i·μ_i <= E_form(phase)``
        (with ``μ_i`` relative to elemental refs). So at fixed ``μ_host``
        (which is the case for a chemical potential limit with only 1 extrinsic
        phase; the other N phases in equilibrium fully determine ``μ_host``):
        ``μ_X <= (E_form - Σ n_i·μ_i) / n_X``. The maximum allowed ``μ_X`` is
        the minimum of this RHS inequality over all extrinsic entries; the
        corresponding entry being the (extrinsic) limiting phase.

        This function assumes ``single_extrinsic_phase_limits=True`` and
        therefore skips any co-doping competing phases (i.e. those containing
        more than one distinct extrinsic species), which would otherwise
        mis-state the ``μ_X`` bound (since here only ``μ_host`` is pinned,
        while the other extrinsic species' chempots are not).
        """
        host_element_symbols = {elt.symbol for elt in self.composition.elements}
        # co-doping phases (containing ``extrinsic_element`` and other extrinsic species with chempots
        # already determined) are skipped below, and so could be violated by the returned limits; warn:
        prior_extrinsic = set(chempots_df.columns) - host_element_symbols - {extrinsic_element.symbol}
        if co_doping_phases := [
            entry.data.get("doped_name", entry.name)
            for entry in self.extrinsic_entries
            if extrinsic_element in entry.composition
            and prior_extrinsic & {el.symbol for el in entry.composition.elements}
        ]:
            warnings.warn(
                f"Competing phases containing both {extrinsic_element.symbol} and other extrinsic species "
                f"({co_doping_phases}) are not considered with `single_extrinsic_phase_limits=True`, and "
                f"so the returned chemical potential limits may lie outside their stability constraints. "
                f"Use `single_extrinsic_phase_limits=False` (recommended) to account for these phases."
            )

        for limit, chempot_series in list(chempots_df.iterrows()):
            assert isinstance(limit, str)  # typing
            potential_limiting_extrinsic_entries: list[tuple[ComputedEntry, float]] = []
            for entry in self.extrinsic_entries:
                n_extrinsic_entry = entry.composition[extrinsic_element]  # n_X

                # skip phases with only other extrinsic species, as they don't constrain μ_X in the
                # ``single_extrinsic_phase_limits=True`` approach:
                if any(
                    el
                    for el in entry.composition.elements
                    if el != extrinsic_element and el.symbol not in host_element_symbols
                ):
                    continue

                formation_energy = self.phase_diagram.get_form_energy(entry)  # E_form(phase)
                intrinsic_chempot_contribution = sum(  # Σ_{i ∈ host} n_i·μ_i
                    chempot_series[elt.symbol] * entry.composition[elt]
                    for elt in self.composition.elements
                )
                extrinsic_chempot = _custom_round(  # μ_X <= (E_form - Σ n_i·μ_i) / n_X
                    (formation_energy - intrinsic_chempot_contribution) / n_extrinsic_entry, 4
                )
                if np.isfinite(extrinsic_chempot):
                    potential_limiting_extrinsic_entries.append((entry, extrinsic_chempot))

            # most-restrictive (smallest) finite μ_extrinsic_element -> limiting phase:
            # in rare cases of numerical degeneracy, two or more extrinsic phases can tie at the host limit
            # (giving the same extrinsic chemical potential). Thus for determinism we favour the phase with
            # the simplest (reduced) composition and (if still tied) the lowest formation energy:
            potential_limiting_extrinsic_entries.sort(
                key=lambda x: (
                    x[1],
                    sum(x[0].composition.reduced_composition.get_el_amt_dict().values()),
                    self.phase_diagram.get_form_energy(x[0]),
                )
            )
            limiting_extrinsic_entry, limiting_extrinsic_chempot = potential_limiting_extrinsic_entries[0]
            chempots_df.loc[limit, extrinsic_element.symbol] = _custom_round(limiting_extrinsic_chempot, 4)
            chempots_df = chempots_df.rename(  # Append the limiting phase to the limit key
                index={limit: f"{limit}-{limiting_extrinsic_entry.name}"}
            )

        limits_wrt_el_refs = {
            limit: {el: chempots_df.loc[limit, el] for el in chempots_df.columns}
            for limit in chempots_df.index
        }
        self.chempots = _round_floats(  # round all floats to 4 decimal places (0.1 meV/atom)
            {
                "limits": {
                    limit: {  # convert limits wrt el refs to absolute chempots
                        el: mu_wrt_el_ref + self.elemental_energies[el]
                        for el, mu_wrt_el_ref in limits_wrt_el_refs[limit].items()
                    }
                    for limit in limits_wrt_el_refs
                },
                "elemental_refs": {  # only for the elements considered here (as in the joint approach)
                    el: self.elemental_energies[el] for el in self.elemental_energies if el in chempots_df
                },
                "limits_wrt_el_refs": limits_wrt_el_refs,
            },
            4,
        )
        return chempots_df

    def to_LaTeX_table(self, splits: int = 1, prune_polymorphs: bool = True) -> str:
        """
        A very simple function to print out the competing phase formation
        energies in a LaTeX table format, showing the formula, space group,
        energy above hull, kpoints (if present in the parsed data) and
        formation energy.

        Needs the ``mhchem`` package to work and does `not` use the
        ``booktabs`` package; change ``hline`` to ``toprule``, ``midrule`` and
        ``bottomrule`` if you want to use ``booktabs`` style.

        Args:
            splits (int):
                Number of splits for the table; either 1 (default) or 2 (with
                two large columns, each with the formula, kpoints (if present)
                and formation energy (sub-)columns).
            prune_polymorphs (bool):
                Whether to only print out the lowest energy polymorphs for each
                composition.
                Default is True.

        Returns:
            str: LaTeX table string
        """
        if splits not in [1, 2]:
            raise ValueError("`splits` must be either 1 or 2")
        # done in the pyscfermi report style
        form_e_df = self.get_formation_energy_df(prune_polymorphs)
        form_e_df["Formula"] = form_e_df.index
        formation_energy_data = form_e_df.to_dict(orient="records")

        kpoints_col = any(row["k-points"] != "N/A" for row in formation_energy_data)

        string = "\\begin{table}[h]\n\\centering\n"
        string += (
            "\\caption{Formation energies per formula unit ($\\Delta E_f$) of \\ce{"
            + self.composition.reduced_formula
            + "} and all competing phases"
            + (", with k-meshes used in calculations." if kpoints_col else ".")
            + (" Only the lowest energy polymorphs are included.}\n" if prune_polymorphs else "}\n")
        )
        string += "\\label{tab:competing_phase_formation_energies}\n"
        column_names_string = (
            "Formula & Space Group & E$_{\\textrm{Hull}}$ (eV/atom)"
            + (" & k-mesh" if kpoints_col else "")
            + " & $\\Delta E_f$ (eV/fu)"
        )

        def _format_row_cells(row: dict) -> str:
            r"""
            Render one competing-phase entry as LaTeX table cells (no trailing
            ``\\\\``).
            """
            cells = [
                "\\ce{" + row["Formula"] + "}",
                latexify_spacegroup(row["Space Group"]),
                f"{row['Energy above Hull (eV/atom)']:.3f}",
            ]
            if kpoints_col:  # "N/A" for any entries without a single k-point mesh
                cells.append("$\\times$".join(row["k-points"].split("x")))
            cells.append(f"{row['Formation Energy (eV/fu)']:.3f}")
            return " & ".join(cells)

        if splits == 1:
            string += "\\begin{tabular}" + ("{ccccc}" if kpoints_col else "{cccc}") + "\n"
            string += "\\hline\n"
            string += column_names_string + " \\\\ \\hline\n"
            for row in formation_energy_data:
                string += _format_row_cells(row) + " \\\\\n"

        elif splits == 2:
            string += "\\begin{tabular}" + ("{ccccc|ccccc}" if kpoints_col else "{cccc|cccc}") + "\n"
            string += "\\hline\n"
            string += column_names_string + " & " + column_names_string + " \\\\ \\hline\n"

            mid = (len(formation_energy_data) + 1) // 2  # extra row (odd count) goes in the left half
            blank_cells = " & ".join([""] * (5 if kpoints_col else 4))
            for left_row, right_row in itertools.zip_longest(
                formation_energy_data[:mid], formation_energy_data[mid:]
            ):
                right_cells = _format_row_cells(right_row) if right_row else blank_cells
                string += _format_row_cells(left_row) + " & " + right_cells + " \\\\\n"

        string += "\\hline\n"
        string += "\\end{tabular}\n"
        string += "\\end{table}\n"

        return string

    def plot_chempot_heatmap(
        self,
        dependent_element: str | Element | None = None,
        fixed_elements: dict[str, float] | None = None,
        bordering_phases: bool = True,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        cbar_range: tuple[float, float] | None = None,
        colormap: str | colors.Colormap | None = None,
        padding: float | None = None,
        title: str | bool = False,
        label_positions: bool | dict[str, tuple[float, float]] | list[tuple[float, float]] = True,
        filename: PathLike | None = None,
        style_file: PathLike | None = None,
        ax: plt.Axes | None = None,
        **kwargs,
    ) -> plt.Figure:
        """
        Plot a heatmap of the chemical potentials for a multinary system,
        showing bordering secondary phases.

        In this plot, the ``dependent_element`` chemical potential is plotted
        as a heatmap over the stability region of the host composition, as a
        function of two other elemental chemical potentials on the x and y
        axes.

        3-D data is required to plot a 2-D heatmap, and so this function can be
        applied as-is for ternary systems (or binary systems with an extrinsic
        element), but for higher-dimensional systems a set of chemical
        potential constraints must be provided (as ``fixed_elements``) to
        project the chemical stability region to 3-D; see the competing phases
        tutorial section on |chempot limits tutorial|.

        Extrinsic chemical potentials are also supported; added as additional
        dimensions to the chemical potential diagram and can be used as plot
        axes (see ``dependent_element`` / ``fixed_elements``).

        Note that due to an issue with ``matplotlib`` ``Stroke`` path effects,
        sometimes there can be odd holes in the whitespace around the chemical
        formula labels (see:
        https://github.com/matplotlib/matplotlib/issues/25669).
        This is only the case for ``png`` output, so saving to e.g. ``svg``
        or ``pdf`` instead will avoid this issue.

        If the heatmap interpolation looks odd (e.g. striation effects),
        generally this can be easily solved by setting ``n_points`` (via
        ``**kwargs``) to a higher value (default = 10000 for heatmap plotting).

        If using the default colour map (``batlow``) in publications, please
        consider citing: https://zenodo.org/records/8409685

        Tip: https://github.com/frssp/cplapy can be used to generate 3D plots
        of chemical stability regions, to show the bordering competing phases
        in quaternary systems.

        Args:
            dependent_element (str or Element):
                The element for which the chemical potential is plotted as a
                heatmap. If None (default), the last element of the host
                composition (in the order written in its formula, i.e.
                ``Composition`` order) which is not in ``fixed_elements`` is
                used (typically the most electronegative element, for
                conventionally-ordered formulae).
            fixed_elements (dict):
                A dictionary of chemical potentials to fix (in the format:
                ``{element: value}``; e.g. ``{"Li": -2}``) if the chemical
                system is >3-D. Constraining chemical potentials is required
                for multinary systems, in order to reduce the dimensionality to
                3-D for plotting a 2-D heatmap. For a system with N elements,
                N-3 fixed chemical potentials should be specified. If ``None``
                (default), the chemical potentials of the first N-3 elements in
                the bulk composition are fixed to their mean values in the
                stability region (i.e. the centroid of the stability region).
            bordering_phases (bool):
                Whether to plot the competing/secondary phases which border the
                host composition in the chemical potential diagram.
                Default is ``True``.
            xlim (tuple):
                The x-axis limits for the plot. If None (default), the limits
                are set to the minimum and maximum values of the x-axis data,
                with padding equal to ``padding`` (default = 10% of the range).
            ylim (tuple):
                The y-axis limits for the plot. If None (default), the limits
                are set to the minimum and maximum values of the y-axis data,
                with padding equal to ``padding`` (default = 10% of the range).
            cbar_range (tuple):
                The range for the colourbar. If None (default), the range is
                set to the minimum and maximum values of the data.
            colormap (str, matplotlib.colors.Colormap):
                Colormap to use for the heatmap, either as a string (which can
                be a colormap name from https://www.fabiocrameri.ch/colourmaps
                / https://matplotlib.org/stable/users/explain/colors/colormaps)
                or a ``Colormap`` / ``ListedColormap`` object. If ``None``
                (default), uses ``batlow`` from
                https://www.fabiocrameri.ch/colourmaps.

                Append "S" to the colormap name if using a sequential colormap
                from https://www.fabiocrameri.ch/colourmaps.
            padding (float):
                The padding to add to the x and y axis limits. If ``None``
                (default), the padding is set to 10% of the range.
            title (str or bool):
                The title for the plot. If ``False`` (default), no title is
                added. If ``True``, the title is set to the bulk composition
                formula, or if ``str``, the title is set to the provided
                string.
            label_positions (bool, dict or list):
                The positions for the chemical formula line labels. If ``True``
                (default), the labels are placed using a custom ``doped``
                algorithm which attempts to find the best possible positions
                (minimising overlap). If ``False``, no labels are added.
                Alternatively a dictionary can be provided, where the keys are
                the chemical formulae and the values are tuples of
                ``(x_coord, y-offset)`` at which to place the line labels
                (where y-offset is the offset from the line at ``x=x_coord``).
                A list of tuples can also be provided, where the order is
                assumed to match the competing phase lines.
            filename (PathLike):
                The filename to save the plot to. If ``None`` (default), the
                plot is not saved.
            style_file (PathLike):
                Path to a mplstyle file to use for the plot. If ``None``
                (default), uses the default ``doped`` style (from
                ``doped/utils/doped.mplstyle``).
            ax (plt.Axes):
                ``matplotlib`` ``Axes`` to plot onto (e.g. for multi-panel
                figures), rather than creating a new figure, in which case the
                parent ``Figure`` of the ``Axes`` is returned (and saved, if
                ``filename`` is set). Creating the figure within the
                ``doped_plot_style()`` context manager (from
                ``doped.utils.plotting``) applies the ``doped`` plot style to
                the whole figure. Default: None.
            **kwargs:
                Additional keyword arguments to pass to
                ``ChemicalPotentialGrid.get_grid()``, such as ``n_points``
                (default = 10,000 for heatmap plotting, rather than the
                ``get_grid()`` default of 1000) and ``cartesian`` (default =
                ``True`` for heatmap plotting, to ensure smooth interpolation).

        Returns:
            plt.Figure: The ``matplotlib`` ``Figure`` object.
        """
        return plot_chempot_heatmap(
            self.chempots,
            composition=self.composition,
            dependent_element=dependent_element,
            fixed_elements=fixed_elements,
            bordering_phases=bordering_phases,
            xlim=xlim,
            ylim=ylim,
            cbar_range=cbar_range,
            colormap=colormap,
            padding=padding,
            title=title,
            label_positions=label_positions,
            filename=filename,
            style_file=style_file,
            ax=ax,
            **kwargs,
        )

    def as_dict(self) -> dict:
        """
        Returns:
            JSON-serializable dict representation of
            |CompetingPhasesAnalyzer|.
        """
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "composition": self.composition.as_dict(),
            "entries": self.entries,
            "unstable_host": self.unstable_host,
            "bulk_entry": self.bulk_entry,
            "parsed_folders": self.parsed_folders,
            "vasprun_paths": self.vasprun_paths,
            "single_extrinsic_phase_limits": self.single_extrinsic_phase_limits,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CompetingPhasesAnalyzer":
        """
        Reconstitute a |CompetingPhasesAnalyzer| object from a dict
        representation created using ``as_dict()``.

        Args:
            d (dict): dict representation of |CompetingPhasesAnalyzer|.

        Returns:
            |CompetingPhasesAnalyzer| object
        """
        entries = d["entries"]

        def get_entry(entry_or_dict):
            if isinstance(entry_or_dict, dict):
                try:
                    return ComputedStructureEntry.from_dict(entry_or_dict)
                except Exception:
                    return ComputedEntry.from_dict(entry_or_dict)
            return entry_or_dict

        cpa = cls(  # ``unstable_host`` & ``bulk_entry`` are re-determined from ``entries``
            composition=Composition.from_dict(d["composition"]),
            entries=[get_entry(entry) for entry in entries],
            single_extrinsic_phase_limits=d.get("single_extrinsic_phase_limits", False),
            check_compatibility=False,  # already checked (and warned) when first parsed
        )
        cpa.parsed_folders = d.get("parsed_folders", cpa.parsed_folders)
        cpa.vasprun_paths = d.get("vasprun_paths", cpa.vasprun_paths)
        return cpa

    def to_json(self, filename: PathLike | None = None):
        """
        Save the |CompetingPhasesAnalyzer| object as a json file, which can be
        reloaded with the ``CompetingPhasesAnalyzer.from_json()`` class method.

        Note that file extensions with ".gz" will be automatically compressed
        (recommended to save space)!

        Args:
            filename (PathLike):
                Filename to save ``json`` file as. If ``None``, set to
                ``{Chemical Formula}_competing_phases_analyzer.json.gz`` by
                default, where ``{Chemical Formula}`` is the reduced chemical
                formula of the host material.
        """
        if filename is None:
            formula = self.composition.get_reduced_formula_and_factor(iupac_ordering=True)[0]
            filename = f"{formula}_competing_phases_analyzer.json.gz"

        dumpfn(self, filename)

    @classmethod
    def from_json(cls, filename: PathLike):
        """
        Load a |CompetingPhasesAnalyzer| object from a json(.gz) file.

        Note that ``.json.gz`` files can be loaded directly.

        Args:
            filename (PathLike):
                Filename of json file to load |CompetingPhasesAnalyzer| object
                from.

        Returns:
            |CompetingPhasesAnalyzer| object
        """
        return loadfn(filename)

    @property
    def chempot_grid(self) -> ChemicalPotentialGrid:
        """
        |ChemicalPotentialGrid| object for the chemical potential limits of the
        host composition.

        This object can be used for plotting and numerical analyses of chemical
        stability regions. See the |ChemicalPotentialGrid| class for more
        details.
        """
        return ChemicalPotentialGrid(self.chempots)

    def __repr__(self) -> str:
        """
        Returns a string representation of the |CompetingPhasesAnalyzer|
        object.
        """
        formula = self.composition.get_reduced_formula_and_factor(iupac_ordering=True)[0]
        properties, methods = _doped_obj_properties_methods(self)
        joined_entry_list = "\n".join([entry.data.get("doped_name", "N/A") for entry in self.entries])
        return (
            f"doped CompetingPhasesAnalyzer for bulk composition {formula} with {len(self.entries)} "
            f"entries (in self.entries):\n{joined_entry_list}\n\n"
            f"Available attributes:\n{properties}\n\nAvailable methods:\n{methods}"
        )


def plot_chempot_heatmap(
    chempots: dict,
    composition: str | Composition | ComputedEntry,
    dependent_element: str | Element | None = None,
    fixed_elements: dict[str, float] | None = None,
    bordering_phases: bool = True,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    cbar_range: tuple[float, float] | None = None,
    colormap: str | colors.Colormap | None = None,
    padding: float | None = None,
    title: str | bool = False,
    label_positions: bool | dict[str, tuple[float, float]] | list[tuple[float, float]] = True,
    filename: PathLike | None = None,
    style_file: PathLike | None = None,
    ax: plt.Axes | None = None,
    **kwargs,
) -> plt.Figure:
    """
    Plot a heatmap of the chemical potentials (``chempots``) for a multinary
    system (``composition``), showing bordering secondary phases.

    In this plot, the ``dependent_element`` chemical potential is plotted
    as a heatmap over the stability region of the host composition, as a
    function of two other elemental chemical potentials on the x and y
    axes.

    3-D data is required to plot a 2-D heatmap, and so this function can be
    applied as-is for ternary systems (or binary systems with an extrinsic
    element), but for higher-dimensional systems a set of chemical potential
    constraints must be provided (as ``fixed_elements``) to project the
    chemical stability region to 3-D; see the competing phases tutorial section
    on |chempot limits tutorial|.

    Extrinsic chemical potentials are also supported; added as additional
    dimensions to the chemical potential diagram and can be used as plot axes
    (see ``dependent_element`` / ``fixed_elements``). Note that extrinsic
    chemical potentials are unbounded at the poor (low) chemical potential
    limit, and so by default their lower axis limit is set to 3 eV below their
    lowest chemical potential limit. This behavior can be controlled by setting
    ``xlim``, ``ylim`` and/or ``cbar_range``.

    Note that due to an issue with ``matplotlib`` ``Stroke`` path effects,
    sometimes there can be odd holes in the whitespace around the chemical
    formula labels (see:
    https://github.com/matplotlib/matplotlib/issues/25669).
    This is only the case for ``png`` output, so saving to e.g. ``svg``
    or ``pdf`` instead will avoid this issue.

    If the heatmap interpolation looks odd (e.g. striation effects), generally
    this can be easily solved by setting ``n_points`` (via ``**kwargs``) to a
    higher value (default = 10,000 for heatmap plotting).

    If using the default colour map (``batlow``) in publications, please
    consider citing: https://zenodo.org/records/8409685

    Tip: https://github.com/frssp/cplapy can be used to generate 3D plots
    of chemical stability regions, to show the bordering competing phases
    in quaternary systems.

    Args:
        chempots (dict):
            Chemical potential limits dictionary in the ``doped`` format (i.e.
            ``{"limits": [{'limit': [chempot_dict]}], ...}``) for the host
            material (``composition``).
        composition (str or |Composition| or |ComputedEntry|):
            Host material composition as a string, |Composition| object or
            |ComputedEntry|, for which to plot the chemical stability region
            (and for which ``chempots`` corresponds to).
        dependent_element (str or Element):
            The element for which the chemical potential is plotted as a
            heatmap. If None (default), the last element of the host
            composition (in the order written in its formula, i.e.
            ``Composition`` order) which is not in ``fixed_elements`` is used
            (typically the most electronegative element, for
            conventionally-ordered formulae).
        fixed_elements (dict):
            A dictionary of chemical potentials to fix (in the format:
            ``{element: value}``; e.g. ``{"Li": -2}``) if the chemical
            system is >3-D. Constraining chemical potentials is required for
            multinary systems, in order to reduce the dimensionality to 3-D
            for plotting a 2-D heatmap. For a system with N elements, N-3
            fixed chemical potentials should be specified. If ``None``
            (default), the chemical potentials of the first N-3 elements in
            the bulk composition are fixed to their mean values in the
            stability region (i.e. the centroid of the stability region).
        bordering_phases (bool):
            Whether to plot the competing/secondary phases which border the
            host composition in the chemical potential diagram.
            Default is ``True``.
        xlim (tuple):
            The x-axis limits for the plot. If None (default), the limits
            are set to the minimum and maximum values of the x-axis data,
            with padding equal to ``padding`` (default = 10% of the range).
        ylim (tuple):
            The y-axis limits for the plot. If None (default), the limits
            are set to the minimum and maximum values of the y-axis data,
            with padding equal to ``padding`` (default = 10% of the range).
        cbar_range (tuple):
            The range for the colourbar. If None (default), the range is
            set to the minimum and maximum values of the data.
        colormap (str, matplotlib.colors.Colormap):
            Colormap to use for the heatmap, either as a string (which can
            be a colormap name from https://www.fabiocrameri.ch/colourmaps
            / https://matplotlib.org/stable/users/explain/colors/colormaps)
            or a ``Colormap`` / ``ListedColormap`` object. If ``None``
            (default), uses ``batlow`` from
            https://www.fabiocrameri.ch/colourmaps.

            Append "S" to the colormap name if using a sequential colormap
            from https://www.fabiocrameri.ch/colourmaps.
        padding (float):
            The padding to add to the x and y axis limits. If ``None``
            (default), the padding is set to 10% of the range.
        title (str or bool):
            The title for the plot. If ``False`` (default), no title is
            added. If ``True``, the title is set to the bulk composition
            formula, or if ``str``, the title is set to the provided
            string.
        label_positions (bool, dict or list):
            The positions for the chemical formula line labels. If ``True``
            (default), the labels are placed using a custom ``doped``
            algorithm which attempts to find the best possible positions
            (minimising overlap). If ``False``, no labels are added.
            Alternatively a dictionary can be provided, where the keys are
            the chemical formulae and the values are tuples of
            ``(x_coord, y-offset)`` at which to place the line labels
            (where y-offset is the offset from the line at ``x=x_coord``).
            A list of tuples can also be provided, where the order is
            assumed to match the competing phase lines.
        filename (PathLike):
            The filename to save the plot to. If ``None`` (default), the
            plot is not saved.
        style_file (PathLike):
            Path to a mplstyle file to use for the plot. If ``None``
            (default), uses the default ``doped`` style (from
            ``doped/utils/doped.mplstyle``).
        ax (plt.Axes):
            ``matplotlib`` ``Axes`` to plot onto (e.g. for multi-panel
            figures), rather than creating a new figure, in which case the
            parent ``Figure`` of the ``Axes`` is returned (and saved, if
            ``filename`` is set). Creating the figure within the
            ``doped_plot_style()`` context manager (from
            ``doped.utils.plotting``) applies the ``doped`` plot style to the
            whole figure. Default: None.
        **kwargs:
            Additional keyword arguments to pass to
            ``ChemicalPotentialGrid.get_grid()``, such as ``n_points``
            (default = 10,000 for heatmap plotting, rather than the
            ``get_grid()`` default of 1000) and ``cartesian`` (default =
            ``True`` for heatmap plotting, to ensure smooth interpolation).

    Returns:
        plt.Figure: The ``matplotlib`` ``Figure`` object.
    """
    # Note that we could also add option to instead plot competing phases lines coloured,
    # with a legend added giving the composition of each competing phase line (as in the SI of
    # 10.1021/acs.jpcc.3c05204; Cs2SnTiI6 notebooks), but this isn't as nice/clear, and the same effect
    # can be achieved by the user by saving to PDF without labels, and manually colouring and adding
    # a legend in a vector graphics editor (e.g. Inkscape, Affinity Designer, Adobe Illustrator, etc.).
    composition = Composition(getattr(composition, "composition", composition))  # entries accepted too
    entries = entries_from_chempot_limits(chempots)  # intrinsic and extrinsic entries
    limits_wrt_el_refs = chempots.get("limits_wrt_el_refs", chempots.get("limits", {}))
    element_wise_min_limit = {
        el: min(limit_dict[el] for limit_dict in limits_wrt_el_refs.values())
        for el in next(iter(limits_wrt_el_refs.values()))
    }
    default_min_limit = np.floor(
        min(
            *element_wise_min_limit.values(),
            *(fixed_elements or {}).values(),  # e.g. (unbounded) extrinsic chempots fixed at low values
            min(xlim) if xlim else 0,
            min(ylim) if ylim else 0,
            min(cbar_range) if cbar_range else 0,
        )
        - 3
    )  # floor to a round integer limit, safely below all plotted chemical potentials
    cpd = ChemicalPotentialDiagram(entries, default_min_limit=default_min_limit)
    host_domains = cpd.domains[composition.reduced_formula]
    cpg = ChemicalPotentialGrid.from_dataframe(
        pd.DataFrame(host_domains, columns=[el.symbol for el in cpd.elements])
    )

    fixed_elements = fixed_elements or {}
    chemsys_symbols = [el.symbol for el in cpd.elements]
    if unknown_elements := [
        str(el)
        for el in [*fixed_elements, dependent_element]
        if el is not None and str(el) not in chemsys_symbols
    ]:
        raise ValueError(
            f"Element(s) {unknown_elements} in `fixed_elements` / `dependent_element` are not in the "
            f"chemical system of the input chemical potentials ({chemsys_symbols})!"
        )
    host_elements = list(composition.elements)
    extrinsic_elements = [el for el in cpd.elements if el not in host_elements]
    # ordered host-first, then extrinsic; used both for default ``dependent_element`` selection and
    # (preferentially) for auto-fixing additional chempots when needed:
    ordered_variable_elements = [
        el for el in (*host_elements, *extrinsic_elements) if el.symbol not in fixed_elements
    ]
    if dependent_element is None:  # default to the last non-fixed host element (typically the most
        # electronegative anion, for conventionally-ordered formulae):
        if all(el.symbol in fixed_elements for el in host_elements):
            raise ValueError("All host elements are in `fixed_elements`, leaving no dependent element!")
        dependent_element = next(el for el in reversed(host_elements) if el.symbol not in fixed_elements)
    elif isinstance(dependent_element, str):
        dependent_element = Element(dependent_element)
    assert isinstance(dependent_element, Element)  # typing
    if dependent_element.symbol in fixed_elements:
        raise ValueError(
            f"`dependent_element` ({dependent_element.symbol}) cannot also be fixed in `fixed_elements`!"
        )
    if dependent_element not in host_elements:  # only host chempots are constrained (dependent)
        raise ValueError(
            f"`dependent_element` ({dependent_element.symbol}) must be an element of the host composition "
            f"({composition.reduced_formula}), as extrinsic chemical potentials are not determined by "
            f"those of the other elements!"
        )
    ordered_variable_elements.remove(dependent_element)

    # check dimensionality:
    if len(cpd.elements) == 2:  # switch to line plot
        raise ValueError(
            "Chemical potential heatmap (i.e. 2D) plotting is not possible for a binary system! You "
            "can use ``cpd = ChemicalPotentialDiagram(cpa.entries / "
            "entries_from_chempot_limits(chempots)); cpd.get_plot()`` to generate a line plot of the "
            "chemical potentials as shown in the doped competing phases tutorial."
        )
    if len(limits_wrt_el_refs) < len(host_elements):  # an (N-1)-D host region needs >= N limits (vertices)
        warnings.warn(
            f"Only {len(limits_wrt_el_refs)} chemical potential limit(s) are present in `chempots`, fewer "
            f"than the {len(host_elements)} needed to enclose the stability region of the "
            f"{len(host_elements)}-element host {composition.reduced_formula}, so the plotted stability "
            f"region (bounded only by the competing phases in these limit names and the elemental "
            f"references) is likely not physical!"
        )
    if len(cpd.elements) - len(fixed_elements) != 3:  # auto fix to centroid of stability region:
        info_message = (
            f"Chemical potential heatmap plotting requires 3-D data, requiring fixed chemical "
            f"potential constraints for >ternary systems; such that the number of elements in the "
            f"chemical system ({len(cpd.elements)}) minus the number of fixed chemical potentials "
            f"({len(fixed_elements)}) must be equal to 3."
        )
        if len(cpd.elements) - len(fixed_elements) < 3:
            raise ValueError(info_message)

        # use centroid in the user-constrained subspace to auto-fix additional elements as necessary:
        centroid = cpg.get_grid(
            cartesian=True, include_vertices=False, fixed_elements=fixed_elements or None
        ).mean(axis=0)
        # additional constraints required to reduce to 3-D (after existing ``fixed_elements``):
        req_num_constraints = len(cpd.elements) - len(fixed_elements) - 3
        additional_fixed_elements = {
            el.symbol: float(round(centroid[el.symbol], 4))
            for el in ordered_variable_elements[:req_num_constraints]
        }
        print(
            f"{info_message} The following chemical potentials will additionally be constrained to "
            f"their mean (centroid) values in the chemical stability region: "
            f"{additional_fixed_elements}"
        )
        fixed_elements = {**fixed_elements, **additional_fixed_elements}

    independent_elts = [
        el for el in cpd.elements if el.symbol not in fixed_elements and el != dependent_element
    ]

    # Generate grid data. Use a Cartesian (uniform) grid by default: barycentric grid sampling places
    # points unevenly across narrow / elongated regions of the host stability polygon, which can cause
    # streaking artifacts under triangle-based interpolation in ``tripcolor``. Denser than the ``get_grid``
    # default (cheap in the 2-D plotting subspace), as ``gouraud`` shading interpolates colours (not
    # values) across each triangle, so coarse triangles give faint streaks across smooth gradients:
    grid_kwargs: dict[str, Any] = {"cartesian": True, "fixed_elements": fixed_elements, "n_points": 10000}
    grid_kwargs.update(kwargs)
    grid_data = cpg.get_grid(**grid_kwargs)
    values_inside = grid_data[dependent_element.symbol].to_numpy()
    points_inside = grid_data.drop(  # only independent (X) points, no dependent or fixed elements
        columns=[*list(fixed_elements.keys()), dependent_element.symbol]
    ).to_numpy()
    # densify the hull edges so that the boundary triangles stay as small as the interior grid triangles
    # (to avoid odd colour interpolation effects at the hull edges):
    hull = ConvexHull(points_inside)
    edges = list(zip(hull.vertices, np.roll(hull.vertices, -1), strict=True))  # consecutive (CCW) vertices
    points_inside = np.vstack(
        [points_inside, *(np.linspace(points_inside[i], points_inside[j], 101)[1:-1] for i, j in edges)]
    )
    values_inside = np.concatenate(
        [values_inside, *(np.linspace(values_inside[i], values_inside[j], 101)[1:-1] for i, j in edges)]
    )
    tri = Triangulation(points_inside[:, 0], points_inside[:, 1])

    # Create plot
    with doped_plot_style(style_file):
        fig, ax = plt.subplots() if ax is None else (ax.figure.figure, ax)  # user ``ax``; root ``Figure``
        user_texts = set(ax.texts)  # pre-existing (e.g. panel labels on user ``ax``); not to be nudged
        vmin = cbar_range[0] if cbar_range else None
        vmax = cbar_range[1] if cbar_range else None
        if vmax is None and np.isclose(values_inside.max(), 0, atol=3e-2):  # extend to 0 if close
            vmax = 0

        cmap = get_colormap(colormap, default="batlow")
        dep_mu = ax.tripcolor(
            tri,
            values_inside,
            rasterized=True,
            cmap=cmap,
            shading="gouraud",  # smooth
            vmin=vmin,
            vmax=vmax,
        )
        cbar = fig.colorbar(dep_mu, ax=ax)  # take colorbar space from ``ax`` only

        # Set plot limits and labels
        def _axis_limits(i: int) -> tuple[float, float]:
            axis_min, axis_max = points_inside[:, i].min(), points_inside[:, i].max()
            unbounded = np.isclose(axis_min, default_min_limit)  # default_min_limit -> unbounded extrinsic
            if unbounded:  # 3 eV below lowest limit, without padding:
                axis_min = element_wise_min_limit[independent_elts[i].symbol] - 3
            pad = 0.1 * abs(axis_max - axis_min) if padding is None else padding  # (0 is a valid choice)
            return float(axis_min - (0 if unbounded else pad)), float(axis_max + pad)

        ax.set_xlim(*(xlim if xlim is not None else _axis_limits(0)))
        ax.set_ylim(*(ylim if ylim is not None else _axis_limits(1)))
        cbar.set_label(rf"$\Delta\mu$ ({dependent_element.symbol}) (eV)")
        ax.set_xlabel(rf"$\Delta\mu$ ({independent_elts[0].symbol}) (eV)")
        ax.set_ylabel(rf"$\Delta\mu$ ({independent_elts[1].symbol}) (eV)")
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

        if title:  # add title
            title_str = title if isinstance(title, str) else latexify(f"{composition.reduced_formula}")
            ax.set_title(title_str)

        if bordering_phases:
            _plot_competing_phase_lines(  # plot competing phase lines and labels
                composition, ax, cpd, fixed_elements, independent_elts, label_positions
            )
            _nudge_labels_inside_axes(ax, padding, exclude=user_texts)  # keep labels within plot bounds

        if filename:
            fig.savefig(filename, bbox_inches="tight", dpi=600)

    return fig


def _plot_competing_phase_lines(
    composition: Composition,
    ax: plt.Axes,
    cpd: ChemicalPotentialDiagram,
    fixed_elements: dict[str, float],
    independent_elts: list[Element],
    label_positions: bool | dict[str, tuple[float, float]] | list[tuple[float, float]] = True,
) -> None:
    """
    Plot competing phase lines and add labels.
    """
    lines = {}  # {formula: matplotlib line object}
    intersections = []
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    host_domains = cpd.domains[composition.reduced_formula]
    fixed_elts = {Element(el) for el in fixed_elements}
    x_vals = np.linspace(-50, 50, 1000)

    for formula, pts in cpd.domains.items():
        if formula == composition.reduced_formula or set(Composition(formula).elements) <= fixed_elts:
            continue  # skip host or fixed elemental phases

        domain_pts = np.array(  # domain points that match host domains
            [
                chempot_coords
                for chempot_coords in pts
                if np.any(np.all(np.isclose(host_domains, chempot_coords), axis=1))  # (M, k)
            ]
        )
        if len(domain_pts) < 2:
            continue  # not a stable bordering phase

        try:
            for element, value in fixed_elements.items():
                domain_pts = _intersect_hull_with_plane(
                    domain_pts,
                    cpd.elements.index(Element(element)),
                    value,
                )  # handle fixed elements by intersecting with planes
        except ValueError:
            continue  # no intersection with plane, skip to next phase
        if len(domain_pts) < 2:
            continue  # borders the host at just a single point in the fixed-element plane(s); no line

        # Fit line function, plot and get intersections:
        formula_x_vals = domain_pts[:, cpd.elements.index(independent_elts[0])]
        formula_y_vals = domain_pts[:, cpd.elements.index(independent_elts[1])]
        intersection: np.ndarray | None  # typing
        if np.isclose(min(formula_x_vals), max(formula_x_vals), atol=5e-5):  # vertical line
            x = formula_x_vals[0]
            line = ax.axvline(x, label=latexify(formula), color="k")
            intersection = np.array(((x, ymin), (x, ymax))) if (x < xmax and x > xmin) else None
        else:
            m, b = np.polyfit(formula_x_vals, formula_y_vals, 1)

            def f(xx, m=m, b=b):  # line function for the fitted line
                return m * xx + b

            (line,) = ax.plot(x_vals, f(x_vals), label=latexify(formula), color="k")
            intersection = _get_line_intersections(f, (xmin, xmax), (ymin, ymax))

        if intersection is not None and np.size(intersection) >= 4:
            if np.size(intersection) == 4:
                # if 4 intersections, check if the midpoint of intersections is at an edge (skip if so)
                midpoint = np.mean(intersection, axis=0)
                if np.any(np.abs(midpoint - np.array([xmin, ymin])) < 1e-4) or np.any(
                    np.abs(midpoint - np.array([xmax, ymax])) < 1e-4
                ):
                    continue

            intersections.append(intersection)
            lines[formula] = line

    if label_positions and lines:  # add labels to lines
        _add_line_labels(
            intersections=intersections,
            lines=lines,  # {formula: matplotlib line object}
            x_range=abs(xmax - xmin),
            y_range=abs(ymax - ymin),
            label_positions=label_positions,
        )


def _parse_entry_from_vasprun_and_catch_exception(
    vasprun_path: PathLike,
) -> tuple[str | ComputedStructureEntry, PathLike, bool, bool]:
    """
    Parse a VASP ``vasprun.xml`` file into a |ComputedStructureEntry|, catching
    any exceptions and returning the error message and the path to the
    ``vasprun.xml`` file if an exception is raised.
    """
    try:
        vasprun = get_vasprun(vasprun_path)
        entry = vasprun.get_computed_entry()
        unique_symbols = sorted(set(vasprun.atomic_symbols))
        summary_dict = {}
        with contextlib.suppress(Exception):  # non-essential properties, can fail with incomplete vasprun
            summary_dict["band_gap"] = vasprun.eigenvalue_band_properties[0]
            summary_dict["total_magnetization"] = get_magnetization_from_vasprun(vasprun)

        entry.data.update(
            {
                "formula_pretty": entry.composition.reduced_formula,
                "nsites": len(entry.structure),
                "volume": entry.structure.volume,
                "energy_per_atom": entry.energy_per_atom,
                "elements": unique_symbols,
                "nelements": len(unique_symbols),
                "kpoints": vasprun.kpoints.kpts,
                "incar": {k: v for k, v in vasprun.incar.as_dict().items() if "@" not in k},
                "potcar_symbols": vasprun.potcar_spec,
                "summary": summary_dict,
            }
        )
        electronic_converged = vasprun.converged_electronic
        ionic_converged = vasprun.converged_ionic
        folder = str(vasprun_path).removesuffix(".gz").removesuffix("vasprun.xml")
        return entry, folder, electronic_converged, ionic_converged
    except Exception as e:
        return str(e), vasprun_path, False, False


def _is_calc_folder_name(folder_name: str) -> bool:
    """
    Whether ``folder_name`` looks like the name of a (competing phase)
    calculation folder, i.e. contains ``"EaH"`` (as in the default
    ``{Formula}_{spg}_EaH_{EaH}`` folder names) or a composition (e.g.
    ``"ZrO2"``) in its ``"_"``-separated parts.
    """
    if "EaH" in folder_name:
        return True
    for name_part in folder_name.split("_"):
        with contextlib.suppress(ValueError):  # not a composition
            if name_part and Composition(name_part):
                return True
    return False


def _warn_skipped_folders(
    output_file: str, folders: list[str], parent_folder: PathLike | None = None
) -> None:
    """
    Warn that calculation output files (``output_file``) could not be found in
    ``folders`` (in ``parent_folder``, if given), and so they are skipped.
    """
    if folders:
        parent_folder_string = f" (in {parent_folder})" if parent_folder is not None else ""
        warnings.warn(
            f"{output_file} files could not be found in the following directories{parent_folder_string}, "
            f"and so they will be skipped for parsing:\n" + "\n".join(folders)
        )


def _get_bulk_comp_from_chempots(chempots: dict) -> str | None:
    """
    Auto-determine the bulk/host composition from a ``doped`` chempots dict, as
    the composition which is present in every limit name (limit names being
    hyphen-separated composition strings; e.g. ``"CdTe-Te"``).

    If multiple compositions are present in every limit name (e.g. extrinsic
    chempots where an extrinsic competing phase borders the host stability
    region at every limit, or single-limit systems where this is every listed
    composition), the bulk composition is preferentially taken as one whose
    elements all also appear in the other (not-in-every-limit) phases (unlike
    such an extrinsic phase, which contains the extrinsic element; e.g.
    ``La2Zr2O7`` for La-doped ``ZrO2``, which can be listed first in the limit
    names), then that appearing earliest in the limit names, then with the
    fewest elements, then alphabetically.

    Returns ``None`` if the bulk composition cannot be determined (e.g. no
    shared composition in the limit names, or non-composition limit names).
    """
    try:
        limit_comps = [name.split("-") for name in chempots["limits"]]
        common = set.intersection(*(set(comps) for comps in limit_comps))
        other_elements = (  # elements in the other (not-in-every-limit) phases, only needed for ties
            set().union(*(Composition(c).elements for comps in limit_comps for c in set(comps) - common))
            if len(common) > 1
            else set()
        )
        bulk_comp = min(  # raises if ``common`` is empty or contains non-composition strings -> None
            common,
            key=lambda comp: (
                not set(Composition(comp).elements) <= other_elements,  # extrinsic phases deprioritised
                min(comps.index(comp) for comps in limit_comps),  # earliest position in limit names
                len(Composition(comp).elements),  # fewest elements
                comp,  # alphabetically
            ),
        )
        # ``Composition`` parses non-composition strings (e.g. "A") as dummy species, so check ``valid``:
        return bulk_comp if Composition(bulk_comp).valid else None
    except (KeyError, TypeError, ValueError):
        # no "limits" key, empty limits dict (``TypeError`` from argument-less ``set.intersection()``),
        # empty ``common`` (``ValueError`` from ``min()``) or invalid formula (from ``Composition``)
        return None


def get_X_rich_poor_limit(
    X: str,
    chempots: dict,
    rich: bool = True,
    warn_if_multiple: bool = True,
    tol: float = 0.01,
    bulk_composition: str | Composition | None = None,
) -> str:
    """
    Determine the chemical potential limit of the input ``chempots`` dict with
    extremal μ_X -- maximum μ_X for X-rich (``rich = True``; default) or
    minimum μ_X for X-poor (``rich = False``).

    If there are multiple chemical potential limits with the same extremal μ_X
    within an energy tolerance ``tol`` in eV (0.01 eV by default), a warning is
    thrown (if ``warn_if_multiple`` is ``True``, default) and the tie is broken
    by firstly sorting the other elements by:

    - Whether or not they are in the bulk composition, prioritising elements in
      the bulk composition (this aids determinism in this function output).
    - Electronegativity similarity to the extremal element ``X``, with more
      electronegatively-similar elements prioritised (such that in e.g. a
      multi-cation composition ``(A,B)Z``, 'A-rich' here will resolve to the
      A-rich limit with the most B-rich chemical potential -- i.e. the most
      'cation-rich' limit).

    Then, for each element Y in the sorted list, the ``max`` / ``min`` (for
    rich / poor respectively) of the μ_Y values among the still-tied limits is
    taken as μ_Y*, and only limits with ``|μ_Y - μ_Y*| < tol`` are kept. The
    process repeats until one limit remains, which is then returned. This is
    mostly equivalent to choosing the lexicographic ``max`` / ``min``
    (μ_Y, ...) tuple for X-rich/poor respectively, with a numerical tolerance
    ``tol``.

    This implementation is similar to that of
    ``FormationEnergyDiagram.get_chempots()`` in ``pymatgen.analysis.defects``,
    but using electronegativity instead of electron affinity.

    Args:
        X (str):
            Element symbol for the extremum species (e.g. "Te"), or a string as
            ``"X-rich"`` or ``"X-poor"`` where ``X`` is the extremum element --
            ``rich`` will be set automatically in this latter case (e.g.
            ``rich`` will be set to ``False`` for ``"Te-poor"``).
        chempots (dict):
            The chemical potential limits dict, as returned by
            ``CompetingPhasesAnalyzer.chempots`` (i.e. containing
            ``"limits"`` mapping limit names to ``{element: absolute μ}``).
        rich (bool):
            Whether to use the maximum μ_X (X-rich; ``True``) or minimum μ_X
            (X-poor; ``False``). Default is ``True``.
            Note that this setting will be overwritten if the ``X`` input is
            given as a ``"X-rich"`` / ``"X-poor"`` string (e.g. ``rich`` will
            be set to ``False`` for ``X = "Te-poor"``).
        warn_if_multiple (bool):
            Whether to warn if there are multiple chemical potential limits
            with the same extremal μ_X within an energy tolerance ``tol`` in
            eV. Default is ``True``.
        tol (float):
            Energy tolerance in eV. Limits whose μ_X satisfies
            ``|μ_X - μ_X*| < tol``, with μ_X* being the extremal value, are
            treated as tied. Default is 0.01 eV.
        bulk_composition (str | |Composition| | None):
            Host composition for intrinsic-vs-extrinsic ordering in ties. If
            ``None`` (default), auto-determines the bulk composition from the
            ``chempots`` dict (i.e. the composition which is present for each
            limit).

    Returns:
        str:
            The key in ``chempots["limits"]`` for the chosen limit.
    """
    # parse X:
    if "rich" in X.lower() or "poor" in X.lower():
        rich = "rich" in X.lower()
        X = X.split("-", maxsplit=1)[0]
    else:
        try:
            _ref = Element(X)
        except Exception as exc:
            raise ValueError(
                f"Invalid input for X: {X}. Must be an element symbol or a string as 'X-rich' or 'X-poor' "
                f"where X is the extremum element (e.g. 'Te-rich' or 'Te-poor')."
            ) from exc

    limits: dict[str, dict[str, float]] = chempots["limits"]  # same result with limits_wrt_el_refs
    X_chempots = [(limit, limit_dict[X]) for limit, limit_dict in limits.items() if X in limit_dict]
    if not X_chempots:
        raise ValueError(f"Could not find {X} in the chemical potential limits dict:\n{chempots}")

    extremum_fn = max if rich else min
    target = extremum_fn(X_chempot for _limit, X_chempot in X_chempots)
    tied = [limit for limit, X_chempot in X_chempots if abs(X_chempot - target) < tol]
    if len(tied) == 1:  # only one limit with the same extremal μ_X, return it
        return tied[0]

    if bulk_composition is None:  # auto-determine from limit names; ``None`` if undeterminable,
        bulk_composition = _get_bulk_comp_from_chempots(chempots)

    ref_EN = Element(X).X

    def EN_diff(sym: str) -> float:  # ``Element.X`` is NaN when no electronegativity data available
        diff = abs(Element(sym).X - ref_EN)
        return np.inf if np.isnan(diff) else diff  # deprioritise such elements

    bulk = {e.symbol for e in Composition(bulk_composition).elements} if bulk_composition else set()
    symbols = set().union(*(limits[limit] for limit in tied))
    el_order = sorted(
        (elt for elt in symbols if elt != X),
        key=lambda elt: (elt not in bulk, EN_diff(elt), elt),
    )  # sort by bulk presence (not extrinsic), then EN similarity, then alphabetically (for determinism)

    orig_tied = tied.copy()  # for later warning if necessary
    for element in el_order:
        extremal = extremum_fn(limits[lim][element] for lim in tied)
        tied = [lim for lim in tied if abs(limits[lim][element] - extremal) < tol]
        if len(tied) == 1:
            break

    return_limit = (
        tied[0]
        if len(tied) == 1
        # edge case handling; should very rarely get to this point (unless dealing w/tiny chempot ranges):
        else extremum_fn(tied, key=lambda lim: (tuple(limits[lim][elt] for elt in el_order), lim))
    )

    if warn_if_multiple:
        tied_list = ", ".join(sorted(orig_tied))
        min_max_str = "maximum" if rich else "minimum"
        rich_poor_str = "rich" if rich else "poor"
        warnings.warn(
            f"Multiple chemical potential limits are degenerate within tol={tol:.3f} eV for the "
            f"{min_max_str} ({rich_poor_str}) μ_{X}: [{tied_list}]. Choosing the most {rich_poor_str} "
            f"limit for the most electronegatively-similar element(s) to {X} of all tied limits; giving "
            f"{return_limit} (see ``get_X_rich_poor_limit`` docstring for details). If using the "
            f"thermodynamics functions, one can input the specific limit (e.g. 'Cd-CdTe' instead of "
            f"'Cd-rich') to avoid this warning."
        )

    return return_limit


def get_X_rich_limit(X: str, chempots: dict, **kwargs) -> str:
    """
    Deprecated alias for ``get_X_rich_poor_limit(..., rich=True)``.

    Will be removed in ``doped`` 4.1; use :func:`get_X_rich_poor_limit` (with
    ``rich=True``) instead.
    """
    warnings.warn(
        "`get_X_rich_limit` is deprecated and will be removed in doped 4.1; use "
        "`get_X_rich_poor_limit(X, chempots, rich=True, ...)` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return get_X_rich_poor_limit(X, chempots, rich=True, **kwargs)


def get_X_poor_limit(X: str, chempots: dict, **kwargs) -> str:
    """
    Deprecated alias for ``get_X_rich_poor_limit(..., rich=False)``.

    Will be removed in ``doped`` 4.1; use :func:`get_X_rich_poor_limit` (with
    ``rich=False``) instead.
    """
    warnings.warn(
        "`get_X_poor_limit` is deprecated and will be removed in doped 4.1; use "
        "`get_X_rich_poor_limit(X, chempots, rich=False, ...)` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return get_X_rich_poor_limit(X, chempots, rich=False, **kwargs)
