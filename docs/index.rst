.. image:: https://github.com/SMTG-Bham/doped/actions/workflows/test.yml/badge.svg
   :target: https://github.com/SMTG-Bham/doped/actions
.. image:: https://img.shields.io/pypi/v/doped
   :target: https://pypi.org/project/doped
.. image:: https://img.shields.io/conda/vn/conda-forge/doped?label=conda
   :target: https://anaconda.org/conda-forge/doped
.. image:: https://img.shields.io/pypi/dm/doped
   :target: https://pypi.org/project/doped
.. image:: https://joss.theoj.org/papers/10.21105/joss.06433/status.svg
   :target: https://doi.org/10.21105/joss.06433

.. raw:: html

   <br><br>

.. workshop-announcement: start; remove after 16 Dec 2026

.. note::
   **Workshop:** Computational Methods for Defects in Solids, Cambridge, UK, 6–8 Jan 2027. Talk abstracts due
   23 Nov; registration open until 16 Dec.
   `Details <https://aichemy.ac.uk/event/computational-methods-for-defects-in-solids-workshop/>`__

.. workshop-announcement: end
.. raw:: html

   <img src="https://raw.githubusercontent.com/SMTG-Bham/doped/develop/docs/Images/doped_v2_logo.png" align="right" width="200" alt="Schematic of a doped (defect-containing) crystal, inspired by the biological analogy to (semiconductor) doping." title="Schematic of a doped (defect-containing) crystal, inspired by the biological analogy to (semiconductor) doping.">


``doped`` is a Python software for the generation, pre-/post-processing and analysis of defect supercell
calculations, implementing the defect simulation workflow in an efficient, reproducible, user-friendly yet
powerful and fully-customisable manner.
``doped`` is open-source, developed by members of the `Simulation of Advanced Materials <https://sam-lab.net>`__ 
lab at Cambridge, the Scanlon group at Birmingham, the Walsh group at Imperial College and contributors 
from across the globe.

Tutorials showing the code functionality and usage are provided on the :ref:`Tutorials` page, and an
overview of the key advances of the package is given in the
`JOSS paper <https://doi.org/10.21105/joss.06433>`__.
For questions related to ``doped``, please post on the 
`doped MatSci community forum <https://matsci.org/c/doped/70>`__, and see 
`instructions here <https://matsci.org/t/questions-related-to-doped/66448>`__.

.. image:: JOSS/doped_JOSS_workflow_figure.png
   :target: https://doi.org/10.21105/joss.06433

Key Features
============
All features and functionality are fully-customisable:

- **Supercell Generation**: Generate an optimal supercell, maximising periodic image separation for the minimum number of atoms (computational cost).
- **Defect Generation**: Generate defect supercells and likely charge states from chemical intuition.
- **Calculation I/O**: Automatically write inputs & parse calculations (``VASP`` & other QM/DFT/force-field codes).
- **Chemical Potentials**: Determine relevant competing phases for chemical potential limits, with automated calculation setup, parsing and analysis.
- **Defect Analysis**: Automatically parse calculation outputs to compute defect formation energies, finite-size corrections (FNV & eFNV), symmetries, degeneracies, transition levels, etc.
- **Thermodynamic Analysis**: Compute (non-)equilibrium Fermi levels, defect/carrier concentrations etc. as functions of annealing/cooling temperature, chemical potentials, full inclusion of metastable states etc.
- **Plotting**: Generate publication-quality plots of defect formation energies, chemical potential limits, defect/carrier concentrations, Fermi levels, charge corrections, etc.
- ``Python`` **Interface**: Fully-customisable and modular ``Python`` API, being plug-and-play with |ShakeNBreak| for `defect structure-searching <https://www.nature.com/articles/s41524-023-00973-1>`_, `easyunfold <https://smtg-bham.github.io/easyunfold/>`__ for band unfolding, `CarrierCapture.jl <https://github.com/WMD-group/CarrierCapture.jl>`__/`nonrad <https://nonrad.readthedocs.io/en/latest/>`__ for non-radiative recombination etc.
- Reproducibility, tabulation, automated compatibility/sanity checking, strain/displacement analysis, shallow defect / eigenvalue analysis, high-throughput compatibility, Wyckoff analysis...

Performance and Example Outputs
-------------------------------

.. image:: JOSS/doped_JOSS_figure.png
   :target: https://doi.org/10.21105/joss.06433

**(a)** Optimal supercell generation comparison. **(b)** Charge state estimation comparison.
Example **(c)** Kumagai-Oba (eFNV) finite-size correction plot, **(d)** defect formation energy diagram,
**(e)** chemical potential / stability region, **(f)** Fermi level vs. annealing temperature, **(g)**
defect/carrier concentrations vs. annealing temperature and **(h)** Fermi level / carrier concentration
heatmap plots from ``doped``. Automated plots of **(i,j)** single-particle eigenvalues and **(k)** site
displacements from supercell calculations. See the `JOSS paper <https://doi.org/10.21105/joss.06433>`__
for more details.

Installation
============
``doped`` can be installed via PyPI (``pip install doped``) or ``conda`` if preferred
(``conda install -c conda-forge doped``), and further instructions for setting up ``POTCAR`` files with ``pymatgen``
(needed for input file generation), if not already done, are provided on the :ref:`Installation` page.

Citation
========

If you use ``doped`` in your research, please cite:

- S\. R. Kavanagh et al. `doped: Python toolkit for robust and repeatable charged defect supercell calculations <https://doi.org/10.21105/joss.06433>`__. *Journal of Open Source Software* 9 (96), 6433, **2024**

.. _literature:

Literature
==========
The following literature contain useful discussions of various aspects of defect calculations:

- `Quick-Start Guide on Defect Calculations – Kim et al. <https://doi.org/10.1088/2515-7655/aba081>`__
- `Guidelines for Defect Simulations – Squires et al. <https://doi.org/10.1038/s41578-025-00879-y>`__
- `Large Review on Defect Calculations – Freysoldt et al. <https://doi.org/10.1103/RevModPhys.86.253>`__
- `Guide to Understanding Formation Energy / Transition Level Diagrams – Gorai <https://3d-materials-lab.gitbook.io/3dmaterialslab-tutorials/defects/interpreting-defect-and-energy-level-diagrams>`__
- `Defect Structure Searching – Mosquera-Lois et al. <https://doi.org/10.1038/s41524-023-00973-1>`__
- `Free Energies of Defects – Mosquera-Lois et al. <https://doi.org/10.1039/D3CS00432E>`__
- |DeepWiki|


``ShakeNBreak``
================
As shown in the tutorials, it is highly recommended to use the |ShakeNBreak| approach when calculating
point defects in solids, to ensure you have identified the ground-state structures of your defects. As
detailed in the `theory paper`_, skipping this step can result in drastically incorrect formation
energies, transition levels, carrier capture (basically any property associated with defects). This
approach is followed in the :ref:`Tutorials`, with a more in-depth explanation and tutorial
given on the |ShakeNBreakDocs|.

.. _theory paper: https://www.nature.com/articles/s41524-023-00973-1

.. image:: https://raw.githubusercontent.com/SMTG-Bham/ShakeNBreak/main/docs/Images/SnB_Supercell_Schematic_PES_2sec_Compressed.gif

Studies using ``doped``, so far
===============================

- N\.-R. Skogemyr **First-Principles Defect Thermodynamics of MgSnN₂: Origin and Suppression of Unintentional n-Type Conductivity** `MSc Thesis, Linköping University <https://urn.kb.se/resolve?urn=urn:nbn:se:liu:diva-224510>`__ 2026
- Z\. Zhu et al. **Defect Thermodynamics and Dielectric Reliability in High-κ HfSiO₄ Dielectrics** `Journal of Physical Chemistry C <https://doi.org/10.1021/acs.jpcc.6c06379>`__ 2026
- Z\. Zhou, Y. Li, Y. Cao and Z. Yao **Uncovering the Electronic and Structural Origins of Oxygen-Vacancy Formation Energies through Data-Driven Learning** `arXiv <https://doi.org/10.48550/arXiv.2611.37684>`__ 2026
- R\. Claes, A. G. Squires and D. O. Scanlon **Resonant doping design for ternary n-type oxides: the case of CdSnO₃** `ChemRxiv <https://doi.org/10.26434/chemrxiv.15012056/v1>`__ 2026
- S\. Jeon, A. Soon and Y. Shin **Defect Chemistry of Hafnia-Based Ferroelectrics under Oxide-Electrode Constraints** `arXiv <https://doi.org/10.48550/arXiv.2611.02317>`__ 2026
- L\. Shi et al. **Defect compensation-limited carrier tuning reveals sulfur vacancy tolerance and an n-type growth window in β-AgBiS₂** `Journal of Materials Chemistry A <https://doi.org/10.1039/D6TA06121D>`__ 2026
- C\. Morel et al. **Mechanochemically Disordered Li₂Ta₂OCl₁₀ Oxyhalide Unlocks Superionic Conductivity (>10 mS.cm⁻¹)** `Advanced Energy Materials <https://doi.org/10.1002/aenm.71736>`__ 2026
- M\. J. Brady et al. **High Defect Formation Energies Limit Ionic Conductivity in Na₃Ga₂Li₃F₁₂ and Na₃Al₂Li₃F₁₂** `Chemistry of Materials <https://doi.org/10.1021/acs.chemmater.6c01542>`__ 2026
- N\. Singh, V. Agarwal and D. Ghosh **Deep Learning the Defect Landscape: Long-Timescale Vacancy Dynamics in Lead-Free Double Perovskites** `ACS Applied Energy Materials <https://doi.org/10.1021/acsaem.6c02409>`__ 2026
- H\. Lee et al. **Identification and Structural Decomposition of Hidden Defect Configurations: A Case Study of Charged Oxygen Divacancies in HfO₂** `arXiv <https://doi.org/10.48550/arXiv.2610.04892>`__ 2026
- L\. D. Salzer et al. **DFT reveals why Mo substitution enables multi-electron redox in Wadsley–Roth Mo** :sub:`x` **W** :sub:`1-x` **Nb₁₂O₃₃** `Journal of Materials Chemistry A <https://doi.org/10.1039/D6TA05468D>`__ 2026
- M\. W. Swift et al. **Copper–vacancy center in gallium oxide: A telecom quantum defect** `Applied Physics Letters <https://doi.org/10.1063/5.0350234>`__ 2026
- K\. Li, J. Yang, Y. Zhai and H. Li **Disentangling cation–polyanion coupling reveals which anion motion dominates cation transport in solid electrolytes** `Nature Communications <https://doi.org/10.1038/s41467-026-77273-x>`__ 2026
- J\. Yi et al. **Thermal cycling–induced nitriding increases energy-storage density in titanate ferroelectric films** `Science <https://doi.org/10.1126/science.aeb5274>`__ 2026
- J\. Zhou et al. **Antimony sulfide photovoltaics with high open-circuit voltage not limited by self-trapped excitons** `Nature Communications <https://doi.org/10.1038/s41467-026-76845-1>`__ 2026
- X\. Pan et al. **Understanding the Origins of Self-Recoverable Mechanoluminescence for Rational Materials Design** `Journal of the American Chemical Society <https://doi.org/10.1021/jacs.6c07144>`__ 2026
- D\. Sutarma and P. Kratzer **Facet-Dependent Electronic Properties and Interfacial Point Defect Interactions in WS₂/ZnO Heterostructures** `arXiv <https://doi.org/10.48550/arXiv.2607.25999>`__ 2026
- A\. S. Hauck, M. Jin and B. R. Tuttle **Nonradiative carrier capture by point defects in irradiated GaN** `Journal of Applied Physics <https://doi.org/10.1063/5.0325688>`__ 2026
- X\. Lei et al. **Enhanced antibonding coupling enables optical transparency in p-type semiconductors by orbital engineering** `Applied Physics Letters <https://doi.org/10.1063/5.0342323>`__ 2026
- L\.-B. Paşca, H. J. Snaith and V. L. Deringer **Data-driven atomistic modelling of hybrid halide perovskite passivation** `arXiv <https://doi.org/10.48550/arXiv.2607.05321>`__ 2026
- R\. Claes, P. P. Russell, A. G. Squires and D. O. Scanlon **Optimizing the Thermoelectric Performance of the Earth-Abundant Layered Phosphide BaCuP through Defect Engineering** `ChemRxiv <https://doi.org/10.26434/chemrxiv.15005826/v1>`__ 2026
- G\. Pustorino et al. **Multi-ion defect model for space-charge layer formation at LiPON/Li** :sub:`x` **V** :sub:`2` **O** :sub:`5` **electrochemical interfaces** `npj Computational Materials <https://doi.org/10.1038/s41524-026-02182-y>`__ 2026
- A\. G. Squires, S. R. Kavanagh, A. Walsh and D. O. Scanlon **Guidelines for robust and reproducible point defect simulations in crystals** `Nature Reviews Materials <https://doi.org/10.1038/s41578-025-00879-y>`__ 2026
- H\. Jang et al. **A Unified Mechanism for Strain- and Anneal-Induced Oxygen-Vacancy Behavior in Oxide Semiconductors** `Chemistry of Materials <https://doi.org/10.1021/acs.chemmater.6c00577>`__ 2026
- M\. A. Fadla, M. Grüning and L. Stella **Universal Stability of Ga Split Vacancies across α-, β-, and κ-Ga₂O₃ Polymorphs: A Machine-Learning Accelerated Study** `arXiv <https://doi.org/10.48550/arXiv.2605.28743>`__ 2026
- N\. Kawashima and S. Botti **Intrinsic Point Defects and Frenkel Pair Formation in Photovoltaic Absorber Zn₃P₂: Regulating p-type Conductivity through Growth and Annealing Conditions** `arXiv <https://doi.org/10.48550/arXiv.2605.23479>`__ 2026
- M\. Birare, A. Dębski, W. Gąsior and W. Gierlotka **Defect Thermodynamics and the Intrinsic Stability Window of Mg₃Sb₂** `Metals <https://doi.org/10.3390/met16050558>`__ 2026
- D\. Halbing et al. **Oxygen Vacancy Evolution at Li** :sub:`x` **V** :sub:`2` **O** :sub:`5` **/LiPON Solid State Electrochemical Interfaces Using Depth Resolved Cathodoluminescence Spectroscopy** `ACS Applied Materials & Interfaces <https://doi.org/10.1021/acsami.5c25104>`__ 2026
- K\. Li et al. **Resonant Doping in Binary Sb(V)-oxide Sb₂O₅ for High-Mobility Transparent Conductors** `ChemRxiv <https://doi.org/10.26434/chemrxiv.15001890/v1>`__ 2026
- R\. Wu & J. J. Acton, S. Wang and A. M. Ganose **On the possibility of hybrid chalcogenide perovskite photovoltaics** `arXiv <https://doi.org/10.48550/arXiv.2604.06555>`__ 2026
- P\. Panagis Filippatos, T. J. P. Irons, N. Kuganathan and A. Chroneos **First-principles calculations of quantum defects in bulk WS₂: Effect of carbon doping in spin-photon interfaces** `Physical Review B <https://doi.org/10.1103/d3bx-gnhq>`__ 2026
- P\. Panagis Filippatos and A. Chroneos **Carbon substitutional spin defects in bulk hBN using r2SCAN** `Low Temperature Physics <https://doi.org/10.1063/10.0043202>`__ 2026
- N\. Singh et al. **Data-driven discovery of high-performance quaternary chalcogenide photovoltaics** `Physical Review Applied <https://doi.org/10.1103/r77p-wl3l>`__ 2026
- S\. Meher, M. Dey and A\. K. Singh **Origin of Bright Quantum Emissions with a High Debye-Waller Factor in Silicon Nitride** `Nano Letters <https://doi.org/10.1021/acs.nanolett.5c06190>`__ 2026
- B\. Bakhit et al. **HfO₂-based memristive synapses with asymmetrically extended p-n heterointerfaces for highly energy-efficient neuromorphic hardware** `Science Advances <https://doi.org/10.1126/sciadv.aec2324>`__ 2026
- M\. Saminathan et al. **Interplay between Cu Delocalization and Bonding Anisotropy on the Thermoelectric Performance of Double-Cation Chalcohalides CuBiSeX₂ (X = Cl, Br)** `ACS Applied Energy Materials <https://doi.org/10.1021/acsaem.6c00087>`__ 2026
- A\. Zhang et al. **Theoretical insight into the strategy for high electron carrier concentration in Bi₂WO₆ with intrinsic point defects** `Physical Review B <https://doi.org/10.1103/jkj7-dnqj>`__ 2026
- L\. Zhang, M. Zhou and A. M. Ganose **Dopability limits in Al-rich AlGaN alloys for far-UVC LEDs** `arXiv <https://doi.org/10.48550/arXiv.2603.16310>`__ 2026
- X\. Wang, I. Mosquera-Lois and A. Walsh **Multi-fidelity Machine Learning Interatomic Potentials for Charged Point Defects** `arXiv <https://doi.org/10.48550/arXiv.2603.05238>`__ 2026
- R\. Claes et al. **Screening ASb₂O₆ (A = Mg, Ca, Sr, Ba, or Cd) for High-Performance Transparent Conducting Oxides** `Chemistry of Materials <https://doi.org/10.1021/acs.chemmater.6c00854>`__ 2026
- S\. Ling et al. **Investigations of Defect Physics and Quenching Effect for Optimizing n-type Carrier Concentration in CuWO** :sub:`4` **Photocatalyst** `Inorganic Chemistry <https://doi.org/10.1021/acs.inorgchem.5c05718>`__ 2026
- W\. Yang et al. **Electronic origins of p-type transparent conductivity in SrCu₂O₂** `Applied Physics Letters <https://doi.org/10.1063/5.0324820>`__ 2026
- G\. Arora et al. **Development of interatomic potential and effect of ordering on defect properties in CrMnV** `Journal of Applied Physics <https://doi.org/10.1063/5.0302848>`__ 2025
- A\. Abudulimu et al. **Radiative Defects in Chloride-Activated CdSe Thin Films** `ACS Energy Letters <https://doi.org/10.1021/acsenergylett.5c03191>`__ 2026
- H\. Ma, J. E. McLeod and C. Stampfl **Toward tunable carrier polarity in monolayer ZrS₂: A hybrid functional study of intrinsic and extrinsic defects** `Physical Review B <https://doi.org/10.1103/spjk-wj13>`__ 2026
- E\. I. Jaffal et al. **Investigating mechanical properties through defect chemistry in hard binary phosphide material Ta₃P** `Solid State Communications <https://doi.org/10.1016/j.ssc.2025.116250>`__ 2026
- A\. Lannerd et al. **Thermodynamics of proton insertion across the perovskite-brownmillerite transition in La** :sub:`0.5` **Sr** :sub:`0.5` **CoO** :sub:`3-δ` `Physical Review Materials <https://doi.org/10.1103/tgp7-n673>`__ 2026
- L\. Tian et al. **Optical Spectroscopic Determination of Photoexcited Small-Polaron Hopping in Transition Metal Oxide Photocatalysts** `Chemical Science <https://doi.org/10.1039/D5SC08101G>`__ 2026
- M\. Biswas et al. **Unified Graph-based Interatomic Potential for Perovskite Structure Optimization** `Journal of Chemical Information and Modeling <https://doi.org/10.1021/acs.jcim.5c01611>`__ 2026
- M\. E. Turiansky et al. **Machine Learning Phonon Spectra for Fast and Accurate Optical Lineshapes of Defects** `ACS Nano <https://doi.org/10.1021/acsnano.5c15446>`__ 2026
- S\. R. Kavanagh **Identifying Split Vacancy Defects with Machine-Learned Foundation Models and Electrostatics** `JPhys Energy <https://doi.org/10.1088/2515-7655/ade916>`__ 2025
- R\. Claes, A. G. Squires and D. O. Scanlon **Establishing Doping Limits for ZnGa₂O₄ for Ultra Wide Bandgap Semiconductor Applications** `ACS Applied Materials & Interfaces <https://doi.org/10.1021/acsami.5c19146>`__ 2025
- T\. Oikawa et al. **Semi-automated estimation of hydrogenic initial states for localized Wannier functions** `arXiv <https://arxiv.org/abs/2512.19900>`__ 2025
- K\. Talit et al. **Structural and electronic properties of Ti- and Ca-doped hexagonal TbInO₃** `Physical Review Materials <https://doi.org/10.1103/hww6-snlj>`__ 2025
- I\. Mosquera-Lois and A. Walsh **Dynamic Vacancy Levels in CsPbCl₃ Obey Equilibrium Defect Thermodynamics** `PRX Energy <https://doi.org/10.1103/dxmb-8s96>`__ 2025
- B\. I. J. Johnston et al. **Enhanced cycling stability of LiNiO₂ cathodes through a Mg/W dual-cation modification strategy** `Journal of Materials Chemistry A <https://doi.org/10.1039/D5TA05316A>`__ 2025
- Z\. Li and A. Walsh **Thermodynamics of Sulfur Vacancy Formation in the Chalcogenide Perovskite BaZrS₃** `Journal of Physical Chemistry C <https://pubs.acs.org/doi/10.1021/acs.jpcc.5c00828>`__ 2025
- P\. Russell et al. **Computational prediction of Y-doped Cd₂Sb₂O₇ as a competitive Sb-based n-type Transparent Conducting Oxide** `ChemRxiv <https://doi.org/10.26434/chemrxiv-2025-c1r3l>`__ 2025
- V\. Watson et al. **Enhanced Oxide Ion Diffusion by Lanthanum Substitution in the Palmierite Sr** :sub:`3–3x` **La** :sub:`2x` **V₂O₈ via Increased Tetrahedral Distortion and Cation Vacancies** `Chemistry of Materials <https://pubs.acs.org/doi/full/10.1021/acs.chemmater.5c01856>`__ 2025
- P\. Deng et al. **Temperature and Doping Dependence of Carbon Interstitial Diffusion in 4H-SiC from First Principles** `Advanced Electronic Materials <https://doi.org/10.1002/aelm.202500467>`__ 2025
- P\. Deng et al. **Carbon Interstitial Diffusion in 3C-SiC: Role of Charge-State Transitions and Entropy** `Advanced Theory and Simulations <https://doi.org/10.1002/adts.202501088>`__ 2025
- P\. Panagis Filippatos et al. **Ab initio investigation of the Cr substitutional defect in α-quartz for quantum applications** `Journal of Applied Physics <https://doi.org/10.1063/5.0303245>`__ 2025
- P\. Panagis Filippatos, A. Chroneos and N. Kelaidis **A first-principles investigation of halogen doped diamond and its application to quantum technologies** `Journal of Applied Physics <https://doi.org/10.1063/5.0279139>`__ 2025
- P\. Panagis Filippatos, T. J. P. Irons and K. Inzani **Revisiting intrinsic spin defects in hexagonal boron nitride with r2SCAN** `arXiv <https://dx.doi.org/10.48550/arXiv.2509.09002>`__ 2025
- M\. A. Fadla et al. **Tailoring the Electronic Properties of Monoclinic (In** :sub:`x` **Al** :sub:`1-x` **)₂O₃ Alloys via Substitutional Donors and Acceptors** `Physical Review Materials <https://doi.org/10.1103/78f8-j9m2>`__ 2025
- C\. López et al. **Chalcogen Vacancies Rule Charge Recombination in Pnictogen Chalcohalide Solar-Cell Absorbers** `ACS Energy Letters <https://pubs.acs.org/doi/10.1021/acsenergylett.5c01267>`__ 2025
- K\. Ogawa et al. **Defect Tolerance via External Passivation in the Photocatalyst SrTiO₃:Al** `Journal of the American Chemical Society <https://doi.org/10.1021/jacs.5c07104>`__ 2025
- M\. S. Islam et al. **Diffusion Characteristics of Ru and Oxygen Vacancies in Ta₂O₅ for Resistive Random Access Memory Devices: A Density Functional Theory Investigation** `Advanced Electronic Materials <https://doi.org/10.1002/aelm.202500128>`__ 2025
- J\. Tu et al. **Giant switchable ferroelectric photovoltage in double-perovskite epitaxial films through chemical negative strain** `Science Advances <https://doi.org/10.1126/sciadv.ads4925>`__ 2025
- Y\. Fu & H. Lohan et al. **Factors Enabling Delocalized Charge-Carriers in Pnictogen-Based Solar Absorbers: In-depth Investigation into CuSbSe₂** `Nature Communications <https://doi.org/10.1038/s41467-024-55254-2>`__ 2025
- S\. R. Kavanagh et al. **Intrinsic point defect tolerance in selenium for indoor and tandem photovoltaics** `Energy & Environmental Science <https://doi.org/10.1039/D4EE04647A>`__ 2025
- N\. T. Taylor et al. **Instability of oxide perovskite surfaces induced by vacancy formation** `Physical Review B <https://doi.org/10.1103/w683-tvc4>`__ 2025
- J\. Hu et al. **Enabling ionic transport in Li₃AlP₂ the roles of defects and disorder** `Journal of Materials Chemistry A <https://doi.org/10.1039/D4TA04347B>`__ 2025
- X\. Jiang et al. **Carrier lifetime killer in 4H-SiC: carrier capture path via carbon vacancies** `Journal of Materials Chemistry C <https://doi.org/10.1039/D4TC04558K>`__ 2025
- G\. Kalemai et al. **Flexible Inorganic/Organic Memristor Based on W-Doped MoOx/Poly(methyl methacrylate) Heterostructure** `Nanomaterials <https://doi.org/10.3390/nano15221707>`__ 2025
- M\. R. Khan et al. **Interplay between intrinsic defects and optoelectronic properties of semi-Heusler gapped metals** `Physical Chemistry Chemical Physics <https://doi.org/10.1039/D5CP00673B>`__ 2025
- F\. Wang et al. **Investigation of hydrogen diffusion in zirconia under extreme conditions** `Physical Chemistry Chemical Physics <https://doi.org/10.1039/D5CP00434A>`__ 2025
- R\. Chinnappan **First-principles study of defect energetics and magnetic properties of Cr, Ru and Rh doped AlN** `Physica Scripta <https://doi.org/10.1088/1402-4896/adca71>`__ 2025
- R\. Desai et al. **Exploring the Defect Landscape and Dopability of Chalcogenide Perovskite BaZrS₃** `Journal of Physical Chemistry C <https://doi.org/10.1021/acs.jpcc.5c01597>`__ 2025
- C\. Kaewmeechai, J. Strand & A. Shluger **Structure and Migration Mechanisms of Oxygen Interstitial Defects in β-Ga₂O₃** `Physica Status Solidi B <https://onlinelibrary.wiley.com/doi/10.1002/pssb.202400652>`__ 2025
- Y\. Gong Wang et al. **Influence of Vanadium and Chromium Doping on the Thermoelectric Performance of AgSbTe₂** `Physica Scripta <https://doi.org/10.1088/1402-4896/ae26ec>`__ 2025
- W\. Gierlotka et al. **Thermodynamics of point defects in the AlSb phase and its influence on phase equilibrium** `Computational Materials Science <https://doi.org/10.1016/j.commatsci.2025.113934>`__ 2025
- X\. Wang et al. **Sulfur vacancies limit the open-circuit voltage of Sb₂S₃ solar cells** `ACS Energy Letters <https://doi.org/10.1021/acsenergylett.4c02722>`__ 2024
- A\. Zhang et al. **Optimizing the n-type carrier concentration of an InVO₄ photocatalyst by codoping with donors and intrinsic defects** `Physical Review Applied <https://doi.org/10.1103/PhysRevApplied.22.044047>`__ 2024
- M-L\. Wang et al. **Impact of sulfur doping on copper-substituted lead apatite** `Physical Review B <https://doi.org/10.1103/PhysRevB.110.104109>`__ 2024
- S\. Quadir et al. **Low-Temperature Synthesis of Stable CaZn₂P₂ Zintl Phosphide Thin Films as Candidate Top Absorbers** `Advanced Energy Materials <https://doi.org/10.1002/aenm.202402640>`__ 2024
- M\. Elgaml et al. **Controlling the Superconductivity of Nb₂Pd** :sub:`x` **S₅ via Reversible Li Intercalation** `Inorganic Chemistry <https://pubs.acs.org/doi/full/10.1021/acs.inorgchem.3c03524>`__ 2024
- Z\. Yuan & G. Hautier **First-principles study of defects and doping limits in CaO** `Applied Physics Letters <https://doi.org/10.1063/5.0211707>`__ 2024
- B\. E. Murdock et al. **Li-Site Defects Induce Formation of Li-Rich Impurity Phases: Implications for Charge Distribution and Performance of LiNi** :sub:`0.5-x` **M** :sub:`x` **Mn** :sub:`1.5` **O₄ Cathodes (M = Fe and Mg; x = 0.05–0.2)** `Advanced Materials <https://doi.org/10.1002/adma.202400343>`__ 2024
- A\. G. Squires et al. **Oxygen dimerization as a defect-driven process in bulk LiNiO₂** `ACS Energy Letters <https://pubs.acs.org/doi/10.1021/acsenergylett.4c01307>`__ 2024
- X\. Wang et al. **Upper efficiency limit of Sb₂Se₃ solar cells** `Joule <https://doi.org/10.1016/j.joule.2024.05.004>`__ 2024
- I\. Mosquera-Lois et al. **Machine-learning structural reconstructions for accelerated point defect calculations** `npj Computational Materials <https://doi.org/10.1038/s41524-024-01303-9>`__ 2024
- W\. Dou et al. **Band Degeneracy and Anisotropy Enhances Thermoelectric Performance from Sb₂Si₂Te₆ to Sc₂Si₂Te₆** `Journal of the American Chemical Society <https://doi.org/10.1021/jacs.4c01838>`__ 2024
- K\. Li et al. **Computational Prediction of an Antimony-based n-type Transparent Conducting Oxide: F-doped Sb₂O₅** `Chemistry of Materials <https://doi.org/10.1021/acs.chemmater.3c03257>`__ 2024
- S\. Hachmioune et al. **Exploring the Thermoelectric Potential of MgB₄: Electronic Band Structure, Transport Properties, and Defect Chemistry** `Chemistry of Materials <https://doi.org/10.1021/acs.chemmater.4c00584>`__ 2024
- Y\. Zeng et al. **Role of carbon in α-Al2O3:C crystals investigated with first-principles calculations and experiment** `Ceramics International <https://doi.org/10.1016/j.ceramint.2024.12.512>`__ 2024
- X\. Wang et al. **Four-electron negative-U vacancy defects in antimony selenide** `Physical Review B <https://journals.aps.org/prb/abstract/10.1103/PhysRevB.108.134102>`__ 2023
- Y\. Kumagai et al. **Alkali Mono-Pnictides: A New Class of Photovoltaic Materials by Element Mutation** `PRX Energy <https://dx.doi.org/10.1103/PRXEnergy.2.043002>`__ 2023
- S\. M. Liga & S. R. Kavanagh, A. Walsh, D. O. Scanlon, G. Konstantatos **Mixed-Cation Vacancy-Ordered Perovskites (Cs₂Ti** :sub:`1–x` **Sn** :sub:`x` **X₆; X = I or Br): Low-Temperature Miscibility, Additivity, and Tunable Stability** `Journal of Physical Chemistry C <https://doi.org/10.1021/acs.jpcc.3c05204>`__ 2023
- A\. T. J. Nicolson et al. **Cu₂SiSe₃ as a promising solar absorber: harnessing cation dissimilarity to avoid killer antisites** `Journal of Materials Chemistry A <https://doi.org/10.1039/D3TA02429F>`__ 2023
- Y\. W. Woo, Z. Li, Y-K. Jung, J-S. Park, A. Walsh **Inhomogeneous Defect Distribution in Mixed-Polytype Metal Halide Perovskites** `ACS Energy Letters <https://doi.org/10.1021/acsenergylett.2c02306>`__ 2023
- P\. A. Hyde et al. **Lithium Intercalation into the Excitonic Insulator Candidate Ta₂NiSe₅** `Inorganic Chemistry <https://doi.org/10.1021/acs.inorgchem.3c01510>`__ 2023
- J\. Willis, K. B. Spooner, D. O. Scanlon. **On the possibility of p-type doping in barium stannate** `Applied Physics Letters <https://doi.org/10.1063/5.0170552>`__ 2023
- J\. Cen et al. **Cation disorder dominates the defect chemistry of high-voltage LiMn** :sub:`1.5` **Ni** :sub:`0.5` **O₄ (LMNO) spinel cathodes** `Journal of Materials Chemistry A <https://doi.org/10.1039/D3TA00532A>`__ 2023
- J\. Willis & R. Claes et al. **Limits to Hole Mobility and Doping in Copper Iodide** `Chemistry of Materials <https://doi.org/10.1021/acs.chemmater.3c01628>`__ 2023
- I\. Mosquera-Lois & S. R. Kavanagh, A. Walsh, D. O. Scanlon **Identifying the ground state structures of point defects in solids** `npj Computational Materials <https://www.nature.com/articles/s41524-023-00973-1>`__ 2023
- Y\. T. Huang & S. R. Kavanagh et al. **Strong absorption and ultrafast localisation in NaBiS₂ nanocrystals with slow charge-carrier recombination** `Nature Communications <https://www.nature.com/articles/s41467-022-32669-3>`__ 2022
- S\. R. Kavanagh, D. O. Scanlon, A. Walsh, C. Freysoldt **Impact of metastable defect structures on carrier recombination in solar cells** `Faraday Discussions <https://doi.org/10.1039/D2FD00043A>`__ 2022
- Y-S\. Choi et al. **Intrinsic Defects and Their Role in the Phase Transition of Na-Ion Anode Na₂Ti₃O₇** `ACS Applied Energy Materials <https://doi.org/10.1021/acsaem.2c03466>`__ 2022
- S\. R. Kavanagh, D. O. Scanlon, A. Walsh **Rapid Recombination by Cadmium Vacancies in CdTe** `ACS Energy Letters <https://pubs.acs.org/doi/full/10.1021/acsenergylett.1c00380>`__ 2021
- C\. J. Krajewska et al. **Enhanced visible light absorption in layered Cs₃Bi₂Br₉ through mixed-valence Sn(II)/Sn(IV) doping** `Chemical Science <https://doi.org/10.1039/D1SC03775G>`__ 2021

.. Oba book

Open Science and Reproducibility
================================
Robust, open and reproducible science greatly strengthens the impact of research. This is especially true 
for computational defect modelling, given the many steps and complexities involved -- see 
|Guidelines Perspective| for discussion.

``doped`` has been built to aid robustness and reproducibility for computational defect studies. 
**We highly recommend** that the ``doped``/|ShakeNBreak| class objects, which store key metadata and can 
be directly output to lightweight ``json(.gz)`` files be shared in open-access repositories upon 
publication, along with relevant raw computational data. It is also helpful to use the ``doped`` summary 
functions to tabulate key quantities in Supplementary Information files. See the 
:ref:`Open Science <Tips:Open Science and Reproducibility>` section of the docs Tips page for details.


Acknowledgements
================

``doped`` (née ``DefectsWithTheBoys``) has benefitted from feedback from many users, in particular
members of the `Scanlon <https://davidscanlon.com/>`_ and
`Walsh <https://wmd-group.github.io/>`_ research groups who have / are using it in their work.
Direct contributors are listed in the GitHub ``Contributors`` sidebar; including `Seán Kavanagh <https://sam-lab.net>`__,
Alex Squires, Irea Mosquera-Lois, Sefer Bora Lisesivdin, Sheharyar Pervez, Atharva Anturkar, Adair Nicolson, Alex
Ganose, Bonan Zhu, Katarina Brlec, Sabrine Hachmioune and Savya Aggarwal.

``doped`` was originally based on the excellent ``PyCDT`` (no longer maintained), but transformed and morphed
over time as more and more functionality was added. After breaking changes in ``pymatgen``, the package
was entirely refactored and rewritten, to work with the new ``pymatgen-analysis-defects`` package.

Thanks to `Chaoqun Zhang <https://github.com/Warlocat>`__ for uploading the
`YouTube tutorials <https://youtu.be/FWz7nm9qoNg>`__ with Chinese subtitles to
`Bilibili <https://www.bilibili.com/list/6073855/?sid=4603908>`__!


.. raw:: html

    <!-- Default Statcounter code for doped docs
    https://doped.readthedocs.io -->
    <script type="text/javascript">
    var sc_project=12911549;
    var sc_invisible=1;
    var sc_security="2e6f5c70";
    </script>
    <script type="text/javascript"
    src="https://www.statcounter.com/counter/counter.js"
    async></script>
    <noscript><div class="statcounter"><a title="Web Analytics"
    href="https://statcounter.com/" target="_blank"><img
    class="statcounter"
    src="https://c.statcounter.com/12911549/0/2e6f5c70/1/"
    alt="Web Analytics"
    referrerPolicy="no-referrer-when-downgrade"></a></div></noscript>
    <!-- End of Statcounter Code -->

.. toctree::
   :hidden:
   :maxdepth: 1

   Home <self>

.. toctree::
   :hidden:
   :caption: Usage
   :maxdepth: 4

   Installation
   Python API <doped>
   Tutorials
   Tips
   Code Overview & Workflow Diagrams <https://deepwiki.com/SMTG-Bham/doped>
   Troubleshooting

.. toctree::
   :hidden:
   :caption: Information
   :maxdepth: 1

   Contributing
   Supported_Codes
   GPAW_Support
   Adding_Calculators
   Code_Compatibility
   changelog_link
   doped on GitHub <https://github.com/SMTG-Bham/doped>
