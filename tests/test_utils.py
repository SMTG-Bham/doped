"""
Utility functions for ``doped`` tests, which are used in multiple test modules.
"""

import numbers
import os
import shutil
import sys
import warnings
from functools import wraps
from io import StringIO

import numpy as np
import pytest
from pymatgen.core import SETTINGS

# Materials Project (MP) API key for tests querying the MP database, read as ``MPRester`` does: from the
# ``MP_API_KEY`` environment variable (a repository secret in CI) or ``PMG_MAPI_KEY`` in ``~/.pmgrc.yaml``.
# Tests needing it are marked with ``requires_api_key``, so are skipped without it (e.g. for PRs from
# forks). The CI key (``MP_API_KEY`` GitHub secret) is SK's 910 GMail MP API key, which has access to the
# (BY-NC licensed) GNoMe data; results can differ for keys without GNoMe access (see the note on GNoMe data
# access in the ``doped`` Installation docs):
api_key = os.environ.get("MP_API_KEY") or SETTINGS.get("PMG_MAPI_KEY")
requires_api_key = pytest.mark.skipif(
    not api_key,
    reason="No Materials Project API key (``MP_API_KEY`` or ``PMG_MAPI_KEY`` in ~/.pmgrc.yaml)",
)

# data/example directory paths for tests
module_path = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(module_path, "data")
vasp_data_dir = os.path.join(data_dir, "vasp")
gpaw_data_dir = os.path.join(data_dir, "gpaw")
EXAMPLE_DIR = os.path.join(module_path, "../examples")
# for pytest-mpl:
BASELINE_DIR = f"{data_dir}/remote_baseline_plots"
STYLE = f"{module_path}/../doped/utils/doped.mplstyle"


def custom_mpl_image_compare(filename, style=STYLE, **kwargs):
    """
    Set our default settings for MPL image compare.
    """

    def decorator(func):
        @pytest.mark.mpl_image_compare(
            baseline_dir=BASELINE_DIR,
            filename=filename,
            style=style,
            savefig_kwargs={"transparent": True, "bbox_inches": "tight"},
            **kwargs,
        )
        @wraps(func)  # applied first, so any marks on ``func`` are kept along with (not overwrite) this
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapper

    return decorator


def _print_warning_info(warnings_list):
    if not warnings_list:
        return

    for i, warn in enumerate(warnings_list, 1):
        # warn is a warnings.WarningMessage
        print(f"\n--- Warning {i}/{len(warnings_list)} ---")
        print(f"Category: {warn.category.__name__}")
        print(f"Message : {warn.message}")
        print(f"Origin  : {warn.filename}:{warn.lineno}")


def plot_chempot_heatmap_and_test_no_warnings(cpa_or_defect_thermo, **kwargs):
    """
    Plot chemical potential heatmap from a |CompetingPhasesAnalyzer| or
    |DefectThermodynamics| object and assert no warnings are raised.
    """
    with warnings.catch_warnings(record=True) as w:
        plot = cpa_or_defect_thermo.plot_chempot_heatmap(**kwargs)
    _print_warning_info(w)
    assert not w
    return plot


def if_present_rm(path):
    """
    Remove file or directory if it exists.
    """
    if os.path.exists(path):
        if os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)


def _run_func_and_capture_stdout_warnings(func, *args, **kwargs):
    original_stdout = sys.stdout  # Save a reference to the original standard output
    sys.stdout = StringIO()  # Redirect standard output to a stringIO object.
    w = None
    try:
        with warnings.catch_warnings(record=True) as w:
            result = func(*args, **kwargs)
        output = sys.stdout.getvalue()  # Return a str containing the printed output
    finally:
        sys.stdout = original_stdout  # Reset standard output to its original value.

    print(f"Running {func.__name__} with args: {args} and kwargs: {kwargs}:")
    print(output)
    if w:
        print(f"Warnings ({len(w)}):")
        _print_warning_info(w)
    print(f"Result: {result}\n")

    return result, output, w


def _potcars_available() -> bool:
    """
    Check if the POTCARs are available for the tests (i.e. testing locally).

    If not (testing on GitHub Actions), POTCAR testing will be skipped.
    """
    from doped.io.vasp.inputs import _test_potcar_functional_choice

    try:
        _test_potcar_functional_choice("PBE")
        return True
    except (ValueError, OSError):  # OSError (FileNotFoundError) if PMG_VASP_PSP_DIR unset/empty
        return False


def _run_heavy_tests() -> bool:
    """
    Whether or not to run (computationally-)heavy tests.
    """
    return _potcars_available() and os.getenv("DOPED_SKIP_HEAVY_TESTS", "false").lower() != "true"


def _compare_prim_interstitial_coords(result, expected):
    """
    Check that prim_interstitial_coords_mult_and_equiv_coords attribute values
    match.
    """
    if result is None:
        assert expected is None
        return

    assert len(result) == len(expected), "Lengths do not match"

    for (r_coord, r_num, r_list), (e_coord, e_num, e_list) in zip(result, expected, strict=False):
        assert np.array_equal(r_coord, e_coord), "Coordinates do not match"
        assert r_num == e_num, "Number of coordinates do not match"
        assert all(np.array_equal(r, e) for r, e in zip(r_list, e_list, strict=False)), (
            "List of arrays do not match"
        )


def _compare_attributes(obj1, obj2, exclude=None):
    """
    Check that two objects are equal by comparing their public
    attributes/properties.

    Handles special cases for |DefectsGenerator|
    (``prim_interstitial_coords_mult_and_equiv_coords``)
    and |DefectThermodynamics| (``bulk_dos``) objects.
    """
    if exclude is None:
        exclude = set()  # Create an empty set if no exclusions

    for attr in dir(obj1):
        if attr.startswith("_") or attr in exclude or callable(getattr(obj1, attr)):
            continue  # Skip private, excluded, and callable attributes

        print(attr)
        val1 = getattr(obj1, attr)
        val2 = getattr(obj2, attr)

        if isinstance(val1, np.ndarray):
            assert np.allclose(val1, val2)
        elif isinstance(val1, list | tuple) and all(isinstance(i, numbers.Real) for i in val1):
            # numeric sequences: compare values, as the container type (tuple vs list) can change on
            # JSON round-trips (e.g. ``sc_defect_frac_coords``: tuple in generation, list on reload)
            assert np.shape(val1) == np.shape(val2)
            assert np.allclose(val1, val2)
        elif attr == "prim_interstitial_coords_mult_and_equiv_coords":
            _compare_prim_interstitial_coords(val1, val2)
        elif attr == "defects" and any(len(i.defect_structure) == 0 for i in val1["vacancies"]):
            continue  # StructureMatcher comparison breaks for empty structures, which we can have with
            # our 1-atom primitive Cu input
        elif attr == "bulk_dos" and val1 is not None:
            assert val1.as_dict() == val2.as_dict()
        elif isinstance(val1, list | tuple) and all(isinstance(i, np.ndarray) for i in val1):
            assert all(np.array_equal(i, j) for i, j in zip(val1, val2, strict=False)), (
                "List of arrays do not match"
            )
        else:
            assert val1 == val2


def assert_df_rows_equal(df, expected_rows, check_len=False):
    """
    Assert that a ``DataFrame``'s rows match the expected values.

    Handles float comparisons with ``np.isclose`` and exact comparisons
    for other types.

    Args:
        df: ``pandas`` ``DataFrame`` to check.
        expected_rows: List of lists containing expected row values.
        check_len: If ``True``, also verify the number of rows matches.
            Default is ``False``.
    """
    if check_len:
        assert len(df) == len(expected_rows), (
            f"DataFrame has {len(df)} rows, expected {len(expected_rows)}"
        )

    for i, row in enumerate(expected_rows):
        for ii, entry in enumerate(row):
            actual = df.iloc[i, ii]
            if isinstance(entry, float):
                assert np.isclose(actual, entry), (
                    f"Row {i}, column {ii}: {actual} != {entry} (float comparison)"
                )
            else:
                assert actual == entry, f"Row {i}, column {ii}: {actual} != {entry}"


def _outcar_site_potentials(calc_dirs: dict) -> dict:
    """
    Get the VASP ``OUTCAR`` core potentials of the defect and bulk
    calculations, for comparing against sampled site potentials.

    These are parsed here rather than by ``get_kumagai_correction`` (which
    passes already-parsed lists straight through), as defect entries taken from
    a ``DefectsGenerator`` have no energies for its ``OUTCAR`` energy check.

    Args:
        calc_dirs (dict):
            ``{"defect"/"bulk": calculation directory}``, each with an
            ``OUTCAR.gz``.

    Returns:
        dict: ``{"defect"/"bulk": list of core potentials}``.
    """
    from doped.io.vasp.outputs import get_core_potentials_from_outcar

    return {
        key: list(get_core_potentials_from_outcar(f"{path}/OUTCAR.gz")) for key, path in calc_dirs.items()
    }


def _sampled_site_potentials(sampled: dict, entry) -> dict:
    """
    Get the sampled defect and bulk site potentials, checking that their sites
    match those of the ``entry`` supercells (in the same order), to which the
    potentials are mapped for the eFNV correction.

    Args:
        sampled (dict):
            ``{"defect"/"bulk": output dict}`` of
            ``doped.io.utils.get_atomic_site_potentials`` (or a backend wrapper
            of it).
        entry (DefectEntry):
            The defect entry, with ``defect_supercell`` and ``bulk_supercell``.

    Returns:
        dict: ``{"defect"/"bulk": list of site potentials}``.
    """
    site_potentials = {}
    for key, sampled_dict in sampled.items():
        structure = entry.defect_supercell if key == "defect" else entry.bulk_supercell
        assert sampled_dict["atoms"] == [site.specie.symbol for site in structure]
        frac_coords = structure.lattice.get_fractional_coords(sampled_dict["positions"])
        frac_diffs = frac_coords - structure.frac_coords
        assert np.allclose(frac_diffs - np.round(frac_diffs), 0, atol=1e-4)
        site_potentials[key] = list(sampled_dict["site_potentials"])
    return site_potentials


def _assert_site_potentials_match(name: str, entry, dielectric, site_potentials: dict, reference: dict):
    """
    Assert that the mean (defect - bulk) ``site_potentials`` over the eFNV
    sampling region match the ``reference`` ones to within 3 mV for each
    element, and the eFNV corrections to within 5 meV.

    Absolute potentials are not compared, as sampled and ``OUTCAR`` site
    potentials differ by an element-dependent offset (of tens of eV), which
    cancels in the (defect - bulk) differences.

    Args:
        name (str): Label for assertion messages.
        entry (DefectEntry): The defect entry.
        dielectric (float | list): The dielectric constant (tensor).
        site_potentials (dict):
            ``{"defect"/"bulk": list of site potentials}`` to check.
        reference (dict):
            ``{"defect"/"bulk": list of site potentials}`` to compare against.
    """
    from doped.corrections import get_kumagai_correction

    reference_correction = get_kumagai_correction(
        entry,
        dielectric=dielectric,
        defect_site_potentials=reference["defect"],
        bulk_site_potentials=reference["bulk"],
        verbose=False,
    )
    reference_efnv = reference_correction.metadata["pydefect_ExtendedFnvCorrection"]
    radius = reference_efnv.defect_region_radius
    correction = get_kumagai_correction(
        entry,
        dielectric=dielectric,
        defect_site_potentials=site_potentials["defect"],
        bulk_site_potentials=site_potentials["bulk"],
        defect_region_radius=radius,  # the same sampling region (the default depends on the site
        # potentials, so can otherwise differ)
        verbose=False,
    )

    differences: dict[str, list[float]] = {}
    for site, reference_site in zip(
        correction.metadata["pydefect_ExtendedFnvCorrection"].sites, reference_efnv.sites, strict=True
    ):
        assert site.specie == reference_site.specie
        if reference_site.distance > radius:  # in the sampling region
            differences.setdefault(site.specie, []).append(site.potential - reference_site.potential)

    assert len(differences) > 1, differences  # multiple elements sampled
    for element, values in differences.items():
        assert abs(np.mean(values)) < 3e-3, f"{name} {element}: {np.mean(values)}"
    difference = correction.correction_energy - reference_correction.correction_energy
    assert abs(difference) < 5e-3, f"{name}: {difference}"
