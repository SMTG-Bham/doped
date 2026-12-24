.. _tutorials:

Tutorials
===========================================================

.. _tutorials-literature:

Literature
----------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: YouTube Overview (14 mins)
      :link: https://www.youtube.com/watch?v=-Z-R9sedeqY
      :img-top: Images/tutorial_thumbnails/lit_overview.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      doped: Python package for charged defect supercell calculations

      `B站 (Bilibili), 有中文字幕 <https://www.bilibili.com/list/6073855/?sid=4603908>`__

   .. grid-item-card:: Code Paper
      :link: https://doi.org/10.21105/joss.06433
      :img-top: Images/tutorial_thumbnails/lit_joss.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Kavanagh et al. *Journal of Open Source Software* 9 (96), 6433, **2024**

   .. grid-item-card:: Introduction to Defect Modelling Webinar
      :link: https://youtu.be/4HbJ_Mrlr-g
      :img-top: Images/tutorial_thumbnails/lit_webinar.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Modelling Defects in Solids with DFT

      `B站 (Bilibili), 有中文字幕 <https://www.bilibili.com/list/6073855/?sid=4603908&oid=113988666990435&bvid=BV1V5KVeYEMn>`__

   .. grid-item-card:: ShakeNBreak Documentation
      :link: https://shakenbreak.readthedocs.io
      :img-top: Images/tutorial_thumbnails/lit_snb.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Defect structure searching with ``ShakeNBreak``

   .. grid-item-card:: Guidelines for Defect Simulations
      :link: https://doi.org/10.1038/s41578-025-00879-y
      :img-top: Images/tutorial_thumbnails/lit_guidelines.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Squires et al. *Guidelines for robust and reproducible point defect simulations in crystals*. *Nature Reviews Materials* **2026**

See the :ref:`Literature` section on the main page for further recommended literature on defect 
simulations.

Code Tutorials
--------------

The typical defect calculation, parsing and analysis workflow using ``doped`` is exemplified through the
tutorials:

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Quickstart ``doped`` Tutorial
      :link: quickstart_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/quickstart.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      A condensed walkthrough of the core workflow, from defect generation to thermodynamic analysis.

   .. grid-item-card:: Generating defects with ``doped``
      :link: generation_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/generation.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Generating defects, ground-state structure searching and writing ``VASP`` input files.

   .. grid-item-card:: Defect Calculation Parsing
      :link: parsing_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/parsing.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Parsing defect calculations, formation energy diagrams and finite-size charge corrections.

   .. grid-item-card:: Defect Thermodynamics & Doping
      :link: thermodynamics_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/thermodynamics.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Defect & carrier concentrations, Fermi levels and doping vs chemical potentials and temperature.

   .. grid-item-card:: Competing Phases
      :link: chemical_potentials_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/chemical_potentials.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Generating, parsing and analysing competing phases to obtain the chemical potential limits.

   .. grid-item-card:: Advanced Defect Analysis
      :link: advanced_analysis_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/advanced_analysis.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Site displacements, electronic structure, point symmetry and local structure analysis.

   .. grid-item-card:: Advanced Defect/Carrier Concentration Analysis
      :link: fermisolver_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/fermisolver.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Chemical potential & temperature scans, dopants and custom constraints with ``FermiSolver``.

   .. grid-item-card:: Plot Customisation with ``doped``
      :link: plotting_customisation_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/plotting_customisation.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Customising formation energy, transition level, chemical potential, correction and eigenvalue plots.

   .. grid-item-card:: Full Defect Workflow Example (w/GGA)
      :link: GGA_workflow_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/GGA_workflow.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      A complete defect workflow for MgO, from bulk relaxation and convergence tests to thermodynamics.

   .. grid-item-card:: MgO Defects with GPAW
      :link: GPAW_tutorial
      :link-type: doc
      :img-top: Images/GPAW_MgO_formation_energies.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Run GPAW bulk, defect and competing-phase calculations, then plot MgO formation energies.

   .. grid-item-card:: NEB / CC Diagram Path Generation
      :link: CCD_NEB_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/CCD_NEB.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Generating NEB and configuration coordinate diagram paths between defect or polymorph structures.

   .. grid-item-card:: Supercell Stenciling with ``doped``
      :link: stenciling_tutorial
      :link-type: doc
      :img-top: Images/tutorial_thumbnails/stenciling.png
      :class-card: tutorial-card
      :class-img-top: tutorial-thumb
      :text-align: center

      Transferring relaxed defect structures to supercells of different shapes or sizes.

.. dropdown:: All tutorial sections
   :icon: list-unordered

   .. toctree::
      :maxdepth: 2

      quickstart_tutorial
      quickstart_tutorial_aims
      generation_tutorial
      parsing_tutorial
      thermodynamics_tutorial
      chemical_potentials_tutorial
      advanced_analysis_tutorial
      fermisolver_tutorial
      plotting_customisation_tutorial
      GGA_workflow_tutorial
      GPAW_tutorial
      CCD_NEB_tutorial
      stenciling_tutorial
