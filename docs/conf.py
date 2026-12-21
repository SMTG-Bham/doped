# Configuration file for the Sphinx documentation builder.
# build with ``sphinx-build . _build`` (add ``-b linkcheck`` to check links)

import importlib
import os
import sys

from docutils import nodes
from recommonmark.transform import AutoStructify

# -- Path setup --------------------------------------------------------------
sys.path.insert(0, os.path.abspath(".."))

# -- Project information -----------------------------------------------------
project = "doped"
copyright = "2026, Seán R. Kavanagh"
author = "Seán R. Kavanagh"  # https://sam-lab.net

# The full version, including alpha/beta/rc tags
release = "4.0.0"


# -- General configuration ---------------------------------------------------
# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named "sphinx.ext.*") or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",  # for automatic documentation
    "sphinx.ext.coverage",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosectionlabel",
    "sphinx_click",
    "sphinx_design",
    "myst_nb",  # for jupyter notebooks
    "sphinx_copybutton",
]

# Make sure the target is unique
autosectionlabel_prefix_document = True

source_suffix = {
    ".rst": "restructuredtext",
    ".ipynb": "myst-nb",
}

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    "_build",
    "jupyter_execute",  # notebook execution output; picked up as (duplicate) source documents otherwise
    "Thumbs.db",
    ".DS_Store",
    "JOSS",
    "Dev_ToDo.md",
    "Future_ToDo.md",
]

myst_enable_extensions = [
    "html_admonition",
    "html_image",  # to parse html syntax to insert images
    "dollarmath",  # "amsmath", # to parse Latex-style math
]

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "renku"  # "sphinx_book_theme"

# The name of an image file (relative to this directory) to place at the top
# of the sidebar.
html_logo = "Images/doped_logo_inverted.png"
html_title = "doped"
html_static_path = ["_static"]
html_css_files = ["tutorial_gallery.css", "tables.css"]  # not custom.css; would overwrite renku theme's

# If true, SmartyPants will be used to convert quotes and dashes to
# typographically correct entities.
html_use_smartypants = True

# If true, "Created using Sphinx" is shown in the HTML footer. Default is True.
# html_show_sphinx = True

html_theme_options = {  # renku unsupported options commented out here
    # "repository_url": "https://github.com/SMTG-Bham/doped",
    # "github_repo": "https://github.com/SMTG-Bham/doped",
    "github_button": True,
    "github_user": "SMTG-Bham",  # Username
    # "description": "Python package for setting up, parsing and analysing charged defect supercell calculations",
    # "repository_branch": "develop",
    # "path_to_docs": "docs",
    # "use_repository_button": True,
    # "home_page_in_toc": True,
    # "launch_buttons": {
    #     "binderhub_url": "https://mybinder.org",
    #     "colab_url": "https://colab.research.google.com",
    # },
}

# Adding “Edit Source” links on your Sphinx theme
html_context = {
    "display_github": True,  # Integrate GitHub
    "github_user": "SMTG-Bham",  # Username
    "github_repo": "doped",  # Repo name
    "github_version": "main",  # Version
    "conf_py_path": "/docs/",  # Path in the checkout to the docs root
}

# -- Options for intersphinx extension ---------------------------------------

# Example configuration for intersphinx: refer to the Python standard library.
intersphinx_mapping = {
    "pymatgen": ("https://pymatgen.org/", None),
    "shakenbreak": ("https://shakenbreak.readthedocs.io/en/latest/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "ase": ("https://docs.ase-lib.org/", None),
    "spglib": ("https://spglib.readthedocs.io/en/stable/", None),
    "python": ("https://docs.python.org/3", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
}

nitpicky = True  # Warn (loudly) about unresolvable cross-references
# ``doped`` docstrings use short type names in ``Args:`` sections (e.g. ``Structure``, ``np.ndarray``,
# ``3x3 matrix``), which napoleon/autodoc turn into ``py:class`` references that can never be resolved,
# so these are ignored -- only for ``py:class``, keeping explicit ``:meth:``/``:func:``/``:attr:`` loud:
nitpick_ignore_regex = [  # note: these are full-match (i.e. ``re.fullmatch``) patterns:
    ("py:class", r"[^.]+"),  # bare type names; e.g. ``Structure``, ``PathLike``, ``ArrayLike``...
    ("py:class", r".*\s.*"),  # prose type descriptions; e.g. ``3x3 matrix``, ``2D sequence``...
    ("py:class", r"(np|pd|plt|mpl|go)\..*"),  # abbreviated module names in docstring types
    ("py:class", r"pathlib\._local\..*"),  # ``pathlib.Path`` annotations, with python >= 3.13
    ("py:class", r"doped\.[\w.]*\._\w+"),  # private ``doped`` helper classes shown as bases (e.g. mixins)
    ("py:.*", r"([\w.]+\.)?_\w+"),  # private functions/methods/constants, which are not in the API docs
    # packages with no (Python-domain) Sphinx inventories to link against:
    ("py:.*", r"(monty|tqdm|sympy|pydefect|vise|plotly|dscribe)\..*"),
    ("py:.*", r"pymatgen\.io\.espresso\..*"),
]

# ``pymatgen-analysis-defects`` API docs are built with ``pdoc``, which publishes no Sphinx inventory, so
# references to it (e.g. ``Bases:`` of ``doped`` subclasses) are linked to its API pages directly:
_PMGAD_API_URL = "https://materialsproject.github.io/pymatgen-analysis-defects/api/"


def _is_module(name):
    # import rather than checking ``sys.modules``, as with ``sphinx-build -j`` autodoc imports modules in
    # worker processes, while references are resolved in the main process
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


def _link_pmgad_api(app, env, node, contnode):
    target = node.get("reftarget", "")
    if node.get("refdomain") != "py" or not target.startswith("pymatgen.analysis.defects."):
        return None
    parts = target.split(".")
    n = max(i for i in range(3, len(parts) + 1) if _is_module(".".join(parts[:i])))  # module path depth
    uri = f"{_PMGAD_API_URL}{'/'.join(parts[:n])}.html#{'.'.join(parts[n:])}"  # pdoc anchors are qualnames
    return nodes.reference("", "", contnode, internal=False, refuri=uri.rstrip("#"))

# -- Options for autodoc -----------------------------------------------------
autoclass_content = "both"

# ``doped`` groups attribute docs under bespoke headings; alias them to napoleon's
# ``Attributes`` section so they generate real ``py:attribute`` targets (and hence
# working ``:attr:`` cross-references) while keeping their descriptive headings:
napoleon_custom_sections = [
    ("Key Attributes", "Attributes"),
    ("Core Attributes", "Attributes"),
    ("Parsing Attributes", "Attributes"),
    ("Generation Attributes", "Attributes"),
]

# -- Options for nb extension -----------------------------------------------
nb_execution_mode = "off"
# nb_render_image_options = {"height": "300",}  # Reduce plots size
# myst_render_markdown_format = "gfm"
myst_heading_anchors = 3


def setup(app):
    app.add_config_value("myst_parser_config", {"auto_toc_tree_section": "Contents"}, True)
    app.add_transform(AutoStructify)
    app.connect("missing-reference", _link_pmgad_api)


# ignore non-consecutive level header warnings, and attempted image editing:
suppress_warnings = ["myst.header", "mystnb.image", "mystnb.unknown_mime_type"]

# -- Global substitutions for external links ------------------------------------
# These substitutions are available in all RST files
rst_prolog = """
.. |DefectsGenerator| replace:: :class:`~doped.generation.DefectsGenerator`
.. |DefectsParser| replace:: :class:`~doped.parsing.DefectsParser`
.. |DefectThermodynamics| replace:: :class:`~doped.thermodynamics.DefectThermodynamics`
.. |get_TLs| replace:: :meth:`~doped.thermodynamics.DefectThermodynamics.get_transition_levels`
.. |get_formation_energies| replace:: :meth:`~doped.thermodynamics.DefectThermodynamics.get_formation_energies`
.. |ChemicalPotentialGrid| replace:: :class:`~doped.chemical_potentials.ChemicalPotentialGrid`
.. |get_grid| replace:: :meth:`~doped.chemical_potentials.ChemicalPotentialGrid.get_grid`
.. |get_constrained_grid| replace:: :meth:`~doped.chemical_potentials.ChemicalPotentialGrid.get_constrained_grid`
.. |CompetingPhases| replace:: :class:`~doped.chemical_potentials.CompetingPhases`
.. |CompetingPhasesAnalyzer| replace:: :class:`~doped.chemical_potentials.CompetingPhasesAnalyzer`
.. |Defect| replace:: :class:`~doped.core.Defect`
.. |DefectEntry| replace:: :class:`~doped.core.DefectEntry`
.. |bulk_site_concentration| replace:: :attr:`DefectEntry.bulk_site_concentration <doped.core.DefectEntry.bulk_site_concentration>`
.. |DefectsSet| replace:: :class:`~doped.io.vasp.inputs.DefectsSet`
.. |get_orientational_degeneracy| replace:: :func:`~doped.utils.symmetry.get_orientational_degeneracy()`
.. |point_symmetry_from_defect_entry| replace:: :func:`~doped.utils.symmetry.point_symmetry_from_defect_entry()`
.. |get_X_rich_poor_limit| replace:: :func:`~doped.chemical_potentials.get_X_rich_poor_limit`
.. |Structure| replace:: :class:`~pymatgen.core.structure.Structure`
.. |PeriodicSite| replace:: :class:`~pymatgen.core.sites.PeriodicSite`
.. |Composition| replace:: :class:`~pymatgen.core.composition.Composition`
.. |Lattice| replace:: :class:`~pymatgen.core.lattice.Lattice`
.. |Atoms| replace:: :class:`~ase.Atoms`
.. |Vasprun| replace:: :class:`~pymatgen.io.vasp.outputs.Vasprun`
.. |Procar| replace:: :class:`~pymatgen.io.vasp.outputs.Procar`
.. |Outcar| replace:: :class:`~pymatgen.io.vasp.outputs.Outcar`
.. |Locpot| replace:: :class:`~pymatgen.io.vasp.outputs.Locpot`
.. |StructureMatcher| replace:: :class:`~pymatgen.core.structure_matcher.StructureMatcher`
.. |VaspInputSet| replace:: :class:`~pymatgen.io.vasp.sets.VaspInputSet`
.. |StructureMatcher_scan_stol| replace:: :func:`~doped.utils.efficiency.StructureMatcher_scan_stol`
.. |ComputedEntry| replace:: :class:`~pymatgen.core.entries.ComputedEntry`
.. |ComputedStructureEntry| replace:: :class:`~pymatgen.core.entries.ComputedStructureEntry`
.. |PhaseDiagram| replace:: :class:`~pymatgen.analysis.phase_diagram.PhaseDiagram`
.. |ShakeNBreak| replace:: `ShakeNBreak <https://shakenbreak.readthedocs.io>`__
.. |ShakeNBreakDocs| replace:: `ShakeNBreak documentation <https://shakenbreak.readthedocs.io>`__
.. |DeepWiki| replace:: `DeepWiki <https://deepwiki.com/SMTG-Bham/doped>`__
.. |known_MP_ground_states.yaml| replace:: `doped/utils/known_MP_ground_states.yaml <https://github.com/SMTG-Bham/doped/blob/develop/doped/utils/known_MP_ground_states.yaml>`__
.. |Dielectric Constant| replace:: :ref:`Dielectric Constant <GGA_workflow_tutorial:7. Dielectric constant>`
.. |DOS Calculations| replace:: :ref:`Tips:Density of States (DOS) Calculations`
.. |Installation docs| replace:: :ref:`Installation docs <setup_potcars_mp_api>`
.. |Shallow Defects| replace:: :ref:`Tips:Perturbed Host States (Shallow Defects)`
.. |Competing Phases Tips| replace:: :ref:`Tips:Competing Phases & Chemical Potentials`
.. |FermiSolver tutorial| replace:: :doc:`FermiSolver tutorial <fermisolver_tutorial>`
.. |chempot limits tutorial| replace:: :ref:`chemical_potentials_tutorial:Analysing and visualising the chemical potential limits`
.. |Guidelines Perspective| replace:: `Guidelines for robust and reproducible point defect simulations in crystals <https://doi.org/10.1038/s41578-025-00879-y>`__
.. |RelaxSet.yaml| replace:: :ref:`VASP_RelaxSet.yaml <RelaxSet.yaml>`
.. |DefectSet.yaml| replace:: :ref:`VASP_DefectSet.yaml <DefectSet.yaml>`
.. |HSESet.yaml| replace:: :ref:`VASP_HSESet.yaml <HSESet.yaml>`
.. |SinglePointSet.yaml| replace:: :ref:`VASP_SinglePointSet.yaml <SinglePointSet.yaml>`
.. |ConvergenceSet.yaml| replace:: :ref:`VASP_ConvergenceSet.yaml <ConvergenceSet.yaml>`
.. |PotcarSet.yaml| replace:: :ref:`VASP_PotcarSet.yaml <PotcarSet.yaml>`
.. |GPAW_DefectSet.yaml| replace:: :ref:`GPAW_DefectSet.yaml <GPAW_DefectSet.yaml>`
"""
