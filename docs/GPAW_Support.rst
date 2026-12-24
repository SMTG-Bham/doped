.. _gpaw-support:

GPAW Support
============

``doped`` provides an interface for generating and parsing defect calculations
with `GPAW <https://gpaw.readthedocs.io/>`__, alongside the existing defect
generation, correction and thermodynamic-analysis tools.

Installation
------------

Install GPAW (which includes its PAW datasets) following the
`GPAW installation guide <https://gpaw.readthedocs.io/install.html>`__. A typical
``pip`` installation is:

.. code-block:: bash

   pip install doped[gpaw]

``GPAW`` 26.11.0 or newer is required, as relaxations with hybrid functionals
(the default) fail at the second ionic step with GPAW 26.7.0, and forces for
spin-polarised hybrid calculations are incorrect in earlier versions.

.. note::

    GPAW support is **experimental**. See the
    `tracking issue <https://github.com/SMTG-Bham/doped/issues/156>`__ for
    development status, and the :doc:`Supported_Codes` page for a summary of
    functionality and default settings compared with the other supported
    codes. The sections below describe the current restrictions.

Workflow
--------

The GPAW workflow follows the usual ``doped`` sequence:

#. Generate defect supercells with |DefectsGenerator|.
#. Write ``structure.cif`` and GPAW Python inputs with
   :class:`~doped.io.gpaw.inputs.DefectsSet`.
#. Run the GPAW calculations locally or through a scheduler.
#. Parse the bulk and defect ``.gpw`` restart files with |DefectsParser| (with
   ``calculator="gpaw"``).
#. Analyse the resulting |DefectEntry| objects with |DefectThermodynamics|.

The executed :doc:`GPAW tutorial <GPAW_tutorial>` walks through this workflow
for MgO, including new GPAW calculations for all competing-phase references.
It runs without a Materials Project API key, using candidate structures from
the supplied MgO example. Its eight-atom supercell and restricted defect
selection keep the calculation short; larger cells, structure searching and
numerical convergence are needed for quantitative defect predictions.

.. figure:: Images/GPAW_MgO_formation_energies.png
   :alt: GPAW MgO defect formation energies at the Mg-rich and O-rich limits.
   :align: center

   Formation energies from the executed tutorial: PBE, a 400 eV plane-wave
   cutoff, 2×2×2 k-point sampling of eight-atom bulk/defect cells and eFNV
   corrections, with Mg-rich and O-rich chemical potentials recomputed from
   GPAW phase outputs.
   These small-cell, spin-paired calculations illustrate the workflow and
   are not converged MgO defect predictions.

Input generation
----------------

The calculator settings are supplied as a dictionary, which overrides the
default settings in |GPAW_DefectSet.yaml|. Settings consumed by the input
generator, such as ``optimizer`` and ``fmax``, are not passed on to the GPAW
calculator. The HSE06 hybrid DFT functional is used by default (which
requires plane-wave mode in GPAW), no point-group symmetry, and Gaussian
smearing of 0.05 eV. Relaxations use ``PreconLBFGS`` by default, with the
settings tuned for defect relaxations in
`ML-PEG <https://github.com/ddmms/ml-peg/pull/863>`__.

:class:`~doped.io.gpaw.inputs.DefectsSet` writes the inputs for all defects
from a |DefectsGenerator| (or a dictionary/list of |DefectEntry| objects), with
``structure.cif`` and a ``relax.py`` GPAW script in a ``<defect name>/`` folder
for each, and a static ``singlepoint.py`` reference calculation for the bulk
supercell in ``{formula}_bulk/`` (e.g. ``MgO_bulk/``). The defect structures
are rattled by default for relaxations (controlled by the ``rattle`` option in
``write_files()``), to break symmetry if |ShakeNBreak| structure-searching is
being skipped:

.. code-block:: python

   from pymatgen.core import Structure

   from doped.generation import DefectsGenerator
   from doped.io.gpaw import DefectsSet

   defect_gen = DefectsGenerator(Structure.from_file("MgO_POSCAR"))
   gpaw_settings = {
       "mode": {"name": "pw", "ecut": 400},
       "xc": "PBE",
       "kpts": {"size": (2, 2, 2), "gamma": True},
       "optimizer": "FIRE",
       "fmax": 0.05,
   }

   defects_set = DefectsSet(defect_gen, gpaw_settings=gpaw_settings)
   defects_set.write_files()

Inputs for an individual supercell |Structure| (e.g.
``DefectEntry.defect_supercell``) can be generated with
:class:`~doped.io.gpaw.inputs.DefectDictSet`:

.. code-block:: python

   from doped.io.gpaw import DefectDictSet

   structure = Structure.from_file("POSCAR")
   relax_set = DefectDictSet(
       structure,
       charge_state=1,
       gpaw_settings=gpaw_settings,
   )
   relax_set.write_input("v_Mg_+1")

This writes ``v_Mg_+1/structure.cif`` and ``v_Mg_+1/relax.py``. Static
single-point inputs can be generated with ``calculation_type="singlepoint"``:

.. code-block:: python

   singlepoint_set = DefectDictSet(
       structure,
       charge_state=1,
       gpaw_settings=gpaw_settings,
       calculation_type="singlepoint",
   )
   singlepoint_set.write_input("v_Mg_+1_singlepoint")

Initial magnetic moments can be set per element, with
``gpaw_settings={"initial_magnetic_moments": {"Fe": 4.0}}`` (unlisted elements
are set to zero), or per site with a list of one value per atom (e.g.
``[1.0, 1.0]`` for an isolated triplet O2 reference). ``DefectsSet`` requires
the per-element form, as defect and bulk supercells differ in composition.

To specify the basis setting (e.g. for LCAO calculations), supply the basis as a
GPAW calculator setting, e.g. ``gpaw_settings={"mode": {"name": "lcao"}, "basis": "dzp", "xc": "PBE"}``.

Gamma-only pre-relaxation
~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``gamma_pre_relax=True`` on
:class:`~doped.io.gpaw.inputs.DefectsSet` to use a Gamma-only pre-relaxation
before relaxing with the requested k-points:

.. code-block:: python

   defects_set = DefectsSet(
       defect_gen,
       gpaw_settings=gpaw_settings,
       gamma_pre_relax=True,
   )
   defects_set.write_files()

Each defect folder then contains a ``run.py`` driver and ``gpaw_gam`` /
``gpaw_std`` subfolders, each with its own ``relax.py``, trajectory and
``relaxed.gpw`` output. The same charge and calculator settings are used
throughout, except that the pre-relaxation has Gamma-only k-points. The bulk
reference remains a single static calculation using the final k-points.
Only the first-stage input is rattled when ``rattle=True``.

Run ``python run.py`` in the defect folder, or launch the whole sequence
within one MPI job, e.g. ``mpiexec -n 8 gpaw python run.py``. The driver runs
the stages in order and propagates failures; a failed pre-relaxation does not
start the full-k stage. It does not submit separate scheduler jobs or launch
MPI subprocesses.

The full-k stage reads the Gamma-relaxed geometry from
``../gpaw_gam/relaxed.gpw`` only when it has no local trajectory frames.
Otherwise its own ``relax.traj`` takes precedence, so an interrupted full-k
relaxation resumes from its latest positions. Empty or header-only
trajectories are treated as having no frames. If the preceding restart is
required but missing, an informative error is raised. Re-running the driver
re-enters both stages from their respective trajectories; existing output
files alone do not cause stages to be skipped.

The final ``gpaw_std`` output is preferred during automatic parsing, with
``gpaw_gam`` as a fallback if no full-k output is present. Inspect the run
logs to confirm that the final relaxation completed. Explicit paths or
``subfolder`` choices can be used to inspect a particular stage.

A Gamma-only target mesh is written as just one ``gpaw_std`` stage, avoiding
a duplicate calculation. ``gamma_pre_relax=False`` (default) retains the
existing single-calculation layout and trajectory behaviour.

For an individual defect supercell, use
:class:`~doped.io.gpaw.inputs.DefectRelaxSet` directly:

.. code-block:: python

   from doped.io.gpaw import DefectRelaxSet

   DefectRelaxSet(
       structure,
       charge_state=1,
       gpaw_settings=gpaw_settings,
   ).write_input("v_Mg_+1")

Non-self-consistent SOC final stage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``soc=True`` to append a ``gpaw_soc/soc.py`` post-processing stage after
the final relaxation. It uses GPAW's
`non-SCF SOC diagonalisation <https://gpaw.readthedocs.io/tutorialsexercises/electronic/spinorbit/spinorbit.html>`__
on the frozen scalar-relativistic state. For example:

.. code-block:: python

   inputs = DefectsSet(
       defect_gen,
       gpaw_settings=gpaw_settings,
       gamma_pre_relax=True,
       soc=True,
       soc_settings={"theta": 0.0, "phi": 0.0, "zora": True},
   )
   inputs.write_files()

The calculation machine must have a ``doped`` version containing the SOC
module installed, in addition to GPAW and ASE. The drivers import it before
starting the scalar stages so a missing installation fails immediately.

Run ``python run.py`` in each defect folder and in ``MgO_bulk``. Defect
drivers run the requested relaxation stages before SOC; the bulk driver runs
a static scalar reference in ``gpaw_std/`` before SOC, using the same final k-points and SOC
options. With ``gamma_pre_relax=False`` only the full-k relaxation precedes
SOC. ``soc=False`` retains the existing scripts. Angles are in degrees and
``zora`` selects GPAW's ZORA correction. Unknown SOC options raise an error.

The SOC stage writes ``soc.json.gz`` with its approximate energy, spinor bands,
PAW weights and magnetic moments. GPAW parsing prefers this completed stage
and also accepts the result file directly. The native scalar ``.gpw`` remains
available for scalar analysis. Each driver removes its previous completed
SOC result on rank zero, then synchronises MPI ranks before starting the
scalar stages. A failed earlier stage stops the driver without leaving a
stale SOC result to parse. Check that every final SOC result exists before
analysis.

SOC results are parsed by default, so ``subfolder`` only needs to be set to
parse the scalar stages instead, if desired, with ``subfolder="gpaw_std"``.
An explicit ``subfolder`` (including ``"."``) only matches files directly in
that folder, so e.g. ``"SinglePoint"`` should not be used for competing phases
with ``soc=True``, where the outputs are in ``SinglePoint/gpaw_std`` and
``SinglePoint/gpaw_soc``.

The energy is the scalar total energy plus the change in band free energy
between SOC and a zero-SOC reference on the same frozen state, including
GPAW's entropy and zero-smearing extrapolation terms. This is the
**force-theorem approximation**, not a self-consistent SOC total energy.
Electrostatic potentials and charge-correction inputs retain the frozen scalar
density. Energy components and scalar provenance are retained in run metadata;
the ``non_scf_soc`` record includes ``scalar_nbands``, ``soc_nbands`` and
``nelect`` for checking the subspace and electron counts. The
compatibility checks detect mixing scalar and non-SCF SOC energies or different
SOC orientations. Use the same SOC prescription for bulk, defects and all
competing-phase references.

The non-SCF stage requires the new GPAW implementation, a collinear scalar
source, PAW setups and SCF Brillouin-zone sampling. Explicit k-point lists,
including ``[[0, 0, 0]]``, are supported. Band-path restarts without stored
total energies cannot supply the source. Calculations requiring GPAW's
legacy calculator, meta-GGAs, existing non-collinear sources and fixed-spin
separate Fermi levels (``fixmagmom=True``) are rejected.
Converge the number and accuracy of empty
states in the SOC subspace, in addition to smearing, cutoff and k-points.
All stored bands enter the SOC diagonalisation. SOC source calculations
default to ``nbands="200%"`` unless explicitly
overridden. This is a starting point: converge the empty-band subspace,
particularly for heavy elements, using the same ``nbands`` percentage for
bulk, defects and competing phases. For instance,
``gpaw_settings['convergence'] = {'bands': 'all'}`` requests convergence of
all bands; explicit eigensolver tuning or fewer empty bands may be needed to
converge the highest states. The generator preserves the user's convergence
settings.

The scalar ``.gpw`` files in ``gpaw_std/`` are not needed for parsing SOC
results, except for FNV (not eFNV) charge corrections of defects whose
supercells do not match the bulk supercell definition, and so are re-oriented
when parsing.

Running the calculations
------------------------

The generated scripts can be run serially with ``python relax.py`` or in
parallel, for example:

.. code-block:: bash

   mpirun -np 8 gpaw python relax.py

If a relaxation is interrupted (e.g. by the job time limit), rerunning
``relax.py`` continues from the last step in ``relax.traj``. Delete
``relax.traj`` to restart from ``structure.cif``.

.. warning::

    With GPAW 26.11.0, the SCF cycle of spin-polarised hybrid calculations can
    diverge in its first few iterations after the atoms have moved (i.e. from
    the second ionic step of a relaxation), before converging again -- possibly
    to a different magnetic state. It is therefore recommended to check the
    total magnetic moment and SCF convergence in ``gpaw_output.txt`` along
    relaxations of open-shell defects. Fixing the total magnetic moment (with
    ``"fixmagmom": True`` in the ``occupations`` setting) prevents the change
    of magnetic state.

Converge the plane-wave cutoff, k-point sampling, supercell size, smearing and
relaxation settings for the material being studied. The example settings are
chosen to demonstrate the workflow and are not universal production settings.

Parsing and charge corrections
------------------------------

GPAW calculations are parsed with ``doped``'s usual |DefectsParser|, by setting
``calculator="gpaw"``. It finds recognised GPAW restart files inside each
calculation directory and stores the parsed entries in ``defect_dict``:

.. code-block:: python

   from doped.parsing import DefectsParser

   parser = DefectsParser(
       output_path=".",
       bulk_path="MgO_bulk",
       dielectric=9.9934,
       calculator="gpaw",
   )
   defect_dict = parser.defect_dict

When a dielectric constant is supplied, the Kumagai (eFNV) finite-size charge
correction is applied by default. Plot the site potentials to inspect the
far-field sampling region and the residual after subtracting the point-charge
model:

.. code-block:: python

   entry = defect_dict["v_Mg_-2"]
   correction, fig = entry.get_kumagai_correction(plot=True)

The Freysoldt (FNV) correction is also supported. To compare it for a particular
entry, remove the existing eFNV correction from a copy to avoid counting both
corrections, then pass the bulk and defect
calculation directories, from which the planar-averaged potentials are loaded
(they are not kept in ``calculation_metadata`` when the eFNV correction has
been applied):

.. code-block:: python

   import copy

   entry = copy.deepcopy(defect_dict["v_Mg_-2"])
   entry.corrections.pop("kumagai_charge_correction", None)
   entry.corrections_metadata.pop("kumagai_charge_correction", None)
   correction, fig = entry.get_freysoldt_correction(
       defect_planar_averaged_potentials="v_Mg_-2",  # the calculation directories
       bulk_planar_averaged_potentials="MgO_bulk",
       plot=True,
   )

Inspect the far-field sampling and correction-error estimate. FNV and eFNV
need not agree for poorly converged potentials. The sampling error is a lower
bound and does not replace supercell-size and numerical convergence checks.

Eigenvalue and orbital analysis
-------------------------------

Use :meth:`~doped.core.DefectEntry.get_eigenvalue_analysis` (e.g.
``defect_dict["v_Mg_-2"].get_eigenvalue_analysis()``) to analyse the band edge
and in-gap states of a GPAW defect calculation, as described in the
:ref:`eigenvalue analysis tips <Tips:Eigenvalue / Electronic Structure Analysis>`,
using the PAW projections stored in the bulk and defect ``.gpw`` files (summed
over the two spinor components of each band for non-collinear calculations).

Chemical potentials and formation energies
------------------------------------------

GPAW competing-phase outputs can be parsed directly with
``CompetingPhasesAnalyzer(..., calculator="gpaw")``:

.. code-block:: python

   from doped.chemical_potentials import CompetingPhasesAnalyzer
   from doped.thermodynamics import DefectThermodynamics

   phase_analyzer = CompetingPhasesAnalyzer(
       "MgO",
       entries="CompetingPhases_GPAW",
       calculator="gpaw",
   )
   defect_thermodynamics = DefectThermodynamics(defect_dict, chempots=phase_analyzer.chempots)
   defect_thermodynamics.plot(limit="Mg-rich")
   defect_thermodynamics.plot(limit="O-rich")

The parser reads the stored structures, total energies and GPAW parameters, and
warns if the functional, PAW datasets, basis set or mode (e.g. plane-wave
cutoff) differ between competing phases (while k-point and real-space meshes
can differ). Ensure energies use consistent functionals, PAW datasets, basis
sets and cutoffs with the bulk and defects. Stored pressures are included
when stress was calculated, with the shared warnings for unusually large
pressures. Non-SCF SOC entries retain the frozen scalar pressure; no SOC
stress is calculated. GPAW's plane-wave stress can have large Pulay errors
at cutoffs suitable for energies, so converge the cutoff separately for
cell relaxation.

Competing-phase inputs
~~~~~~~~~~~~~~~~~~~~~~

Use ``CompetingPhases(..., calculator="gpaw")`` to query candidate phases
and generate their GPAW inputs through the usual backend interface:

.. code-block:: python

   from doped.chemical_potentials import CompetingPhases

   phases = CompetingPhases("MgO", calculator="gpaw")  # requires an MP API key
   settings = {"mode": {"name": "pw", "ecut": 400}, "xc": "PBE"}
   phases.write_kpoint_convergence_files(gpaw_settings=settings)
   relaxation_settings = {**settings, "mode": {"name": "pw", "ecut": 800}}
   phases.write_relaxation_files(gpaw_settings=relaxation_settings, relax_cell=True)
   # Run the relaxations before preparing final geometries.
   phases.write_singlepoint_files(gpaw_settings=settings)

The corresponding ``get_*_sets()`` methods return dictionaries of output
paths to :class:`~doped.io.gpaw.inputs.DefectDictSet` objects without writing
files. The shared phase categorisation and magnetism-aware primitive-cell
selection are used, preserving any site-resolved magnetic order. Initial
moments are taken from site moments, or seeded uniformly from the recorded
total moment when site moments are unavailable; they are not constrained.
Explicit ``gpaw_settings`` take precedence, including spin and occupations.
``extrinsic_only=True`` selects only the dopant-containing phase entries.
Entries without real crystal structures are skipped with a warning.
An element-to-moment dictionary changes only the listed elements, retaining
the other phase seeds (including triplet O2). A complete moment list replaces
all site moments. Explicit ``spinpol=False`` disables spin polarisation.

K-point settings follow the common ``doped`` reciprocal-density convention
(k-points/Å\ :sup:`-3`), with defaults of 200 for metals and 64 for other
crystals. These are starting points which must be converged. Molecules always
use Gamma-only sampling, retain their vacuum cell and are excluded from mesh
convergence tests. ``gpaw_settings['kpts']`` overrides the crystal meshes for
relaxations and final single points, but is rejected for convergence tests,
whose ``kpoints_metals`` / ``kpoints_nonmetals`` are ``(min, max, step)``
density ranges. Repeated meshes are written only once.

Metals use Methfessel-Paxton smearing of order 1 and width 0.2 eV in all
stages, with ``nbands="200%"`` to include more empty bands. GPAW's
linear tetrahedron method does not include the Blöchl corrections used by
VASP's ``ISMEAR=-5``. Non-metal relaxations and mesh tests use Gaussian
smearing of width 0.05 eV; their final single points use tetrahedron
occupations on regular meshes with at least two k-points in each direction.
Sparse meshes and molecules retain Gaussian smearing. Explicit occupations
and band counts override these defaults.

Fixed-cell atomic relaxation is the default, with HSE06 as for defects.
Phase relaxations use ASE's ``BFGS`` optimizer and enable point-group
symmetry by default; both can be overridden through ``gpaw_settings``.
``relax_cell=True`` additionally relaxes the shape and volume through ASE's
``FrechetCellFilter``, and is currently restricted to non-hybrid plane-wave
calculations. Converge the cutoff for stress, which is more sensitive to
Pulay errors than the final energies. Final single-point energies must use
settings consistent with the defect and bulk calculations. Set ``soc=True``
on ``get_singlepoint_sets`` / ``write_singlepoint_files`` to write a static
scalar calculation followed by non-SCF SOC, with ``soc_settings`` as above.
Run the generated ``run.py`` in every final phase folder. SOC is opt-in;
there is no atomic-number-based automatic selection. Individual static
references can use :class:`~doped.io.gpaw.inputs.SOCSinglePointSet` directly.

Final single-point scripts do not write structures by default, preserving
any relaxed geometries already present. There is no automatic transfer from
relaxation folders: add the final relaxation geometry as ``structure.cif``
before running each single point. Missing structures cause the script to
fail immediately. Set ``positions=True`` to write the supplied phase
structures instead. For the default folder layout:

.. code-block:: python

   from pathlib import Path
   from ase.io import read, write

   for folder in Path("CompetingPhases").glob("*/Relax"):
       atoms = read(folder / "relax.traj", index=-1)
       target = folder.parent / "SinglePoint"
       if (target / "gpaw_std").is_dir():  # scalar stage of a SOC single point
           target /= "gpaw_std"
       write(target / "structure.cif", atoms)

The complete MgO example prepares a primitive-cell MgO host calculation, Mg
structures obtained from the |CompetingPhases| workflow and an isolated triplet
O2 reference, then generates Mg-rich and O-rich formation-energy diagrams.

Bulk DOS and carrier concentrations
-----------------------------------

A bulk DOS ``.gpw`` file (or its containing directory) can be supplied directly
to |DefectThermodynamics| and :class:`~doped.thermodynamics.FermiSolver` with ``calculator="gpaw"`` on the
thermodynamics object:

.. code-block:: python

   from doped.thermodynamics import DefectThermodynamics, FermiSolver

   thermo = DefectThermodynamics(
       defect_dict,
       chempots=phase_analyzer.chempots,
       calculator="gpaw",
       bulk_dos="MgO_DOS/singlepoint.gpw",
   )
   solver = FermiSolver(thermo)
   equilibrium = solver.scan_temperature(temperature_range=[300, 600, 1000], limit="Mg-rich")

Run a separate self-consistent static bulk DOS calculation, usually in the
primitive cell, with a converged regular three-dimensional k-point mesh and
sufficient empty bands. Use consistent functionals, PAW datasets and basis settings with the
defect calculations. A Gamma-only bulk supercell restart is insufficient:
the DOS reader requires at least two k-points along each reciprocal direction.
This minimum is a technical requirement, not a convergence recommendation.
The SCF calculation must be run on the DOS mesh: ``fixed_density()`` restarts
without stored total energies cannot be read by this interface.

:func:`~doped.io.gpaw.outputs.get_fermi_dos` uses energy-bin differences of
integrated linear-tetrahedron state counts. This preserves narrow
semicore bands which point sampling can miss, without Gaussian broadening.
Band edges are resolved to the energy-bin width.
It retains the absolute GPAW energy reference and obtains the VBM and gap
from the stored occupations, as for supercell parsing. For insulators the
``FermiDos.efermi`` is set to mid-gap, independently of the stored SCF Fermi
level, so smearing does not change the carrier-integration bounds.

Unpolarised, spin-polarised and non-collinear calculations are supported, as
are non-SCF SOC results. To include SOC in the DOS, write the bulk calculation
with :class:`~doped.io.gpaw.inputs.SOCSinglePointSet` and the DOS k-point mesh,
run its ``run.py``, and set ``bulk_dos`` to its folder. Metals with separate
spin-channel Fermi levels (``fixmagmom=True``), irregular k-point lists and
reduced-dimensional meshes are not currently supported; an independently
constructed ``FermiDos`` may be supplied instead. These restrictions concern
the DOS reader, not defect output parsing. The returned DOS is in states/eV
per calculation cell; ``FermiDos`` uses the GPAW valence-electron count and
cell volume to calculate carrier concentrations in cm\ :sup:`-3`.

The DOS energy grid has a spacing (``resolution``) of 2 meV by default, which
converges carrier concentrations to within ~0.03% at 300 K. The k-point mesh
and number of empty bands should be converged over the intended temperature
and Fermi-level range.

Anisotropic and two-dimensional systems
---------------------------------------

An anisotropic dielectric tensor should be supplied for anisotropic systems.
For example, the graphene regression test uses
``numpy.diag([1e6, 1e6, 1.0])`` to represent metallic in-plane screening and a
vacuum-like out-of-plane response.

Examples and API
----------------

- ``examples/MgO_with_GPAW``: three-dimensional MgO workflow, competing-phase
  references, chemical potentials and formation-energy diagrams.
- :doc:`GPAW_tutorial`: executed MgO notebook, including competing-phase
  calculations and the formation-energy diagram above.
- ``examples/Graphene_with_GPAW``: anisotropic two-dimensional parsing example.
- :doc:`doped.io`: complete GPAW API reference (``doped.io.gpaw``).
