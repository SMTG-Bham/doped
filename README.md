[![Build status](https://github.com/SMTG-Bham/doped/actions/workflows/test.yml/badge.svg)](https://github.com/SMTG-Bham/doped/actions)
[![Documentation Status](https://readthedocs.org/projects/doped/badge/?version=latest&style=flat)](https://doped.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/doped)](https://pypi.org/project/doped)
[![Conda Version](https://img.shields.io/conda/vn/conda-forge/doped?label=conda)](https://anaconda.org/conda-forge/doped)
[![Downloads](https://img.shields.io/pypi/dm/doped)](https://pypi.org/project/doped)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.06433/status.svg)](https://doi.org/10.21105/joss.06433)
[![DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/SMTG-Bham/doped)

<!-- workshop-announcement: start; remove after 16 Dec 2026 -->
> **Workshop:** Computational Methods for Defects in Solids, Cambridge, UK, 6–8 Jan 2027. Talk abstracts due 23 Nov; registration open until 16 Dec. [Details](https://aichemy.ac.uk/event/computational-methods-for-defects-in-solids-workshop)
<!-- workshop-announcement: end -->
<a href="https://doped.readthedocs.io/en/latest/"><img align="right" width="150" src="https://raw.githubusercontent.com/SMTG-Bham/doped/main/docs/Images/doped_v2_logo.png" alt="Schematic of a doped (defect-containing) crystal, inspired by the biological analogy to (semiconductor) doping." title="Schematic of a doped (defect-containing) crystal, inspired by the biological analogy to (semiconductor) doping."></a>`doped` is a Python software for the generation, pre-/post-processing and analysis of defect supercell calculations, implementing the defect simulation workflow in an efficient, reproducible, user-friendly yet powerful and fully-customisable manner.
`doped` is open-source, developed by members of the [Simulation of Advanced Materials](https://sam-lab.net) lab at
Cambridge, the Scanlon group at Birmingham, the Walsh group at Imperial College and contributors from across the globe.

- [**`doped` Documentation Site**](https://doped.readthedocs.io)
- [**Questions Related to `doped`**](https://matsci.org/c/doped/70) and [Instructions](https://matsci.org/t/questions-related-to-doped/66448)

Tutorials showing the code functionality and usage are provided on the [docs](https://doped.readthedocs.io/en/latest/) site, and an overview of the key advances of the package is given in the [JOSS paper](https://doi.org/10.21105/joss.06433).

![https://joss.theoj.org/papers/10.21105/joss.06433](docs/JOSS/doped_JOSS_workflow_figure.png)

## Key Features
All features and functionality are fully-customisable:
- **Supercell Generation**: Generate an optimal supercell, maximising periodic image separation for the minimum number of atoms (computational cost).
- **Defect Generation**: Generate defect supercells and guess likely charge states based on chemical intuition.
- **Calculation I/O**: Automatically write inputs and parse calculations (`VASP` & other QM/DFT/force-field codes).
- **Chemical Potentials**: Determine relevant competing phases for chemical potential limits, with automated calculation setup, parsing and analysis.
- **Defect Analysis**: Automatically parse calculation outputs to compute defect formation energies, finite-size corrections (FNV & eFNV), symmetries, degeneracies, transition levels, etc.
- **Thermodynamic Analysis**: Compute (non-)equilibrium Fermi levels, defect/carrier concentrations etc. as functions of annealing/cooling temperature, chemical potentials etc.
- **Plotting**: Generate publication-quality plots of defect formation energies, chemical potential limits, defect/carrier concentrations, Fermi levels, charge corrections, etc.
- **`Python` Interface**: Fully-customisable, modular `Python` API. Plug-and-play w/[`ShakeNBreak`](https://shakenbreak.readthedocs.io) – [defect structure-searching](https://www.nature.com/articles/s41524-023-00973-1), [`easyunfold`](https://smtg-bham.github.io/easyunfold/) – band unfolding, [`CarrierCapture.jl`](https://github.com/WMD-group/CarrierCapture.jl)/[`nonrad`](https://nonrad.readthedocs.io/en/latest/) – non-radiative recombination etc.
- Reproducibility, tabulation, automated compatibility/sanity checking, strain/displacement analysis, shallow defect analysis, high-throughput compatibility, Wyckoff analysis...

### Performance and Example Outputs
![https://joss.theoj.org/papers/10.21105/joss.06433](docs/JOSS/doped_JOSS_figure.png)
**(a)** Optimal supercell generation comparison. **(b)** Charge state estimation comparison. Example **(c)** Kumagai-Oba (eFNV) finite-size correction plot, **(d)** defect formation energy diagram, **(e)** chemical potential / stability region, **(f)** Fermi level vs. annealing temperature, **(g)** defect/carrier concentrations vs. annealing temperature and **(h)** Fermi level / carrier concentration heatmap plots from `doped`. Automated plots of **(i,j)** single-particle eigenvalues and **(k)** site
displacements from supercell calculations. See the [JOSS paper](https://doi.org/10.21105/joss.06433) for more details.

## Installation
```bash
pip install doped  # install doped and dependencies
```

If you want to install the latest development version of `doped`, this can be done following the
[Developer Installation](https://doped.readthedocs.io/en/latest/Installation.html#developer-installation) instructions,
or with:
```bash
pip install https://github.com/SMTG-Bham/doped/archive/develop.zip
```

Alternatively if desired, `doped` can also be installed from `conda` with:

```bash
  conda install -c conda-forge doped
```

If you haven't done so already, you will need to set up your VASP `POTCAR` files and `Materials Project` API with `pymatgen` using the `.pmgrc.yaml` file, in order for `doped` to automatically generate VASP input files for defect calculations and determine competing phases for chemical potentials.
See the docs [Installation](https://doped.readthedocs.io/en/latest/Installation.html) page for details on this.

## Citation
If you use `doped` in your research, please cite:
- S. R. Kavanagh et al. [doped: Python toolkit for robust and repeatable charged defect supercell calculations](https://doi.org/10.21105/joss.06433). _Journal of Open Source Software_ 9 (96), 6433, **2024**

## Literature
The following literature contain useful discussions of various aspects of defect calculations:
- [Quick-Start Guide on Defect Calculations – Kim et al.](https://doi.org/10.1088/2515-7655/aba081)
- [Guidelines for Defect Simulations – Squires et al.](https://doi.org/10.1038/s41578-025-00879-y)
- [Large Review on Defect Calculations – Freysoldt et al.](https://doi.org/10.1103/RevModPhys.86.253)
- [Guide to Understanding Formation Energy / Transition Level Diagrams – Gorai](https://3d-materials-lab.gitbook.io/3dmaterialslab-tutorials/defects/interpreting-defect-and-energy-level-diagrams)
- [Defect Structure Searching – Mosquera-Lois et al.](https://doi.org/10.1038/s41524-023-00973-1)
- [Free Energies of Defects – Mosquera-Lois et al.](https://doi.org/10.1039/D3CS00432E)
- [DeepWiki Code Overview & Workflow](https://deepwiki.com/SMTG-Bham/doped)

## `ShakeNBreak`
As shown in the `doped` tutorials, it is highly recommended to use the [`ShakeNBreak`](https://shakenbreak.readthedocs.io/en/latest/) approach when calculating point defects in solids, to ensure you have identified the groundstate structures of your defects. As detailed in the [theory paper](https://doi.org/10.1038/s41524-023-00973-1), skipping this step can result in drastically incorrect formation energies, transition levels, carrier capture (basically any property associated with defects). This approach is followed in the [doped defect generation tutorial](https://doped.readthedocs.io/en/latest/generation_tutorial.html), with a more in-depth explanation and tutorial given on the [ShakeNBreak](https://shakenbreak.readthedocs.io/en/latest/) website.

![ShakeNBreak Summary](https://raw.githubusercontent.com/SMTG-Bham/ShakeNBreak/main/docs/Images/SnB_Supercell_Schematic_PES_2sec_Compressed.gif)

## Studies using `doped`, so far

- N.-R. Skogemyr **_First-Principles Defect Thermodynamics of MgSnN<sub>2</sub>: Origin and Suppression of Unintentional n-Type Conductivity_** [_MSc Thesis, Linköping University_](https://urn.kb.se/resolve?urn=urn:nbn:se:liu:diva-224510) 2026
- Z. Zhu et al. **_Defect Thermodynamics and Dielectric Reliability in High-κ HfSiO<sub>4</sub> Dielectrics_** [_Journal of Physical Chemistry C_](https://doi.org/10.1021/acs.jpcc.6c06379) 2026
- Z. Zhou, Y. Li, Y. Cao and Z. Yao **_Uncovering the Electronic and Structural Origins of Oxygen-Vacancy Formation Energies through Data-Driven Learning_** [_arXiv_](https://doi.org/10.48550/arXiv.2611.37684) 2026
- R. Claes, A. G. Squires and D. O. Scanlon **_Resonant doping design for ternary n-type oxides: the case of CdSnO<sub>3</sub>_** [_ChemRxiv_](https://doi.org/10.26434/chemrxiv.15012056/v1) 2026
- S. Jeon, A. Soon and Y. Shin **_Defect Chemistry of Hafnia-Based Ferroelectrics under Oxide-Electrode Constraints_** [_arXiv_](https://doi.org/10.48550/arXiv.2611.02317) 2026
- L. Shi et al. **_Defect compensation-limited carrier tuning reveals sulfur vacancy tolerance and an n-type growth window in β-AgBiS<sub>2</sub>_** [_Journal of Materials Chemistry A_](https://doi.org/10.1039/D6TA06121D) 2026
- C. Morel et al. **_Mechanochemically Disordered Li<sub>2</sub>Ta<sub>2</sub>OCl<sub>10</sub> Oxyhalide Unlocks Superionic Conductivity (>10 mS.cm⁻¹)_** [_Advanced Energy Materials_](https://doi.org/10.1002/aenm.71736) 2026
- M. J. Brady et al. **_High Defect Formation Energies Limit Ionic Conductivity in Na<sub>3</sub>Ga<sub>2</sub>Li<sub>3</sub>F<sub>12</sub> and Na<sub>3</sub>Al<sub>2</sub>Li<sub>3</sub>F<sub>12</sub>_** [_Chemistry of Materials_](https://doi.org/10.1021/acs.chemmater.6c01542) 2026
- N. Singh, V. Agarwal and D. Ghosh **_Deep Learning the Defect Landscape: Long-Timescale Vacancy Dynamics in Lead-Free Double Perovskites_** [_ACS Applied Energy Materials_](https://doi.org/10.1021/acsaem.6c02409) 2026
- H. Lee et al. **_Identification and Structural Decomposition of Hidden Defect Configurations: A Case Study of Charged Oxygen Divacancies in HfO<sub>2</sub>_** [_arXiv_](https://doi.org/10.48550/arXiv.2610.04892) 2026
- L. D. Salzer et al. **_DFT reveals why Mo substitution enables multi-electron redox in Wadsley–Roth Mo<sub>x</sub>W<sub>1-x</sub>Nb<sub>12</sub>O<sub>33</sub>_** [_Journal of Materials Chemistry A_](https://doi.org/10.1039/D6TA05468D) 2026
- M. W. Swift et al. **_Copper–vacancy center in gallium oxide: A telecom quantum defect_** [_Applied Physics Letters_](https://doi.org/10.1063/5.0350234) 2026
- K. Li, J. Yang, Y. Zhai and H. Li **_Disentangling cation–polyanion coupling reveals which anion motion dominates cation transport in solid electrolytes_** [_Nature Communications_](https://doi.org/10.1038/s41467-026-77273-x) 2026
- J. Yi et al. **_Thermal cycling–induced nitriding increases energy-storage density in titanate ferroelectric films_** [_Science_](https://doi.org/10.1126/science.aeb5274) 2026
- J. Zhou et al. **_Antimony sulfide photovoltaics with high open-circuit voltage not limited by self-trapped excitons_** [_Nature Communications_](https://doi.org/10.1038/s41467-026-76845-1) 2026
- X. Pan et al. **_Understanding the Origins of Self-Recoverable Mechanoluminescence for Rational Materials Design_** [_Journal of the American Chemical Society_](https://doi.org/10.1021/jacs.6c07144) 2026
- D. Sutarma and P. Kratzer **_Facet-Dependent Electronic Properties and Interfacial Point Defect Interactions in WS<sub>2</sub>/ZnO Heterostructures_** [_arXiv_](https://doi.org/10.48550/arXiv.2607.25999) 2026
- A. S. Hauck, M. Jin and B. R. Tuttle **_Nonradiative carrier capture by point defects in irradiated GaN_** [_Journal of Applied Physics_](https://doi.org/10.1063/5.0325688) 2026
- X. Lei et al. **_Enhanced antibonding coupling enables optical transparency in p-type semiconductors by orbital engineering_** [_Applied Physics Letters_](https://doi.org/10.1063/5.0342323) 2026
- L.-B. Paşca, H. J. Snaith and V. L. Deringer **_Data-driven atomistic modelling of hybrid halide perovskite passivation_** [_arXiv_](https://doi.org/10.48550/arXiv.2607.05321) 2026
- R. Claes, P. P. Russell, A. G. Squires and D. O. Scanlon **_Optimizing the Thermoelectric Performance of the Earth-Abundant Layered Phosphide BaCuP through Defect Engineering_** [_ChemRxiv_](https://doi.org/10.26434/chemrxiv.15005826/v1) 2026
- G. Pustorino et al. **_Multi-ion defect model for space-charge layer formation at LiPON/Li<sub>x</sub>V<sub>2</sub>O<sub>5</sub> electrochemical interfaces_** [_npj Computational Materials_](https://doi.org/10.1038/s41524-026-02182-y) 2026
- A. G. Squires, S. R. Kavanagh, A. Walsh and D. O. Scanlon **_Guidelines for robust and reproducible point defect simulations in crystals_** [_Nature Reviews Materials_](https://doi.org/10.1038/s41578-025-00879-y) 2026
- H. Jang et al. **_A Unified Mechanism for Strain- and Anneal-Induced Oxygen-Vacancy Behavior in Oxide Semiconductors_** [_Chemistry of Materials_](https://doi.org/10.1021/acs.chemmater.6c00577) 2026
- M. A. Fadla, M. Grüning and L. Stella **_Universal Stability of Ga Split Vacancies across α-, β-, and κ-Ga<sub>2</sub>O<sub>3</sub> Polymorphs: A Machine-Learning Accelerated Study_** [_arXiv_](https://doi.org/10.48550/arXiv.2605.28743) 2026
- N. Kawashima and S. Botti **_Intrinsic Point Defects and Frenkel Pair Formation in Photovoltaic Absorber Zn<sub>3</sub>P<sub>2</sub>: Regulating p-type Conductivity through Growth and Annealing Conditions_** [_arXiv_](https://doi.org/10.48550/arXiv.2605.23479) 2026
- M. Birare, A. Dębski, W. Gąsior and W. Gierlotka **_Defect Thermodynamics and the Intrinsic Stability Window of Mg<sub>3</sub>Sb<sub>2</sub>_** [_Metals_](https://doi.org/10.3390/met16050558) 2026
- D. Halbing et al. **_Oxygen Vacancy Evolution at Li<sub>x</sub>V<sub>2</sub>O<sub>5</sub>/LiPON Solid State Electrochemical Interfaces Using Depth Resolved Cathodoluminescence Spectroscopy_** [_ACS Applied Materials & Interfaces_](https://doi.org/10.1021/acsami.5c25104) 2026
- K. Li et al. **_Resonant Doping in Binary Sb(V)-oxide Sb<sub>2</sub>O<sub>5</sub> for High-Mobility Transparent Conductors_** [_ChemRxiv_](https://doi.org/10.26434/chemrxiv.15001890/v1) 2026
- R. Wu & J. J. Acton, S. Wang and A. M. Ganose **_On the possibility of hybrid chalcogenide perovskite photovoltaics_** [_arXiv_](https://doi.org/10.48550/arXiv.2604.06555) 2026
- P. Panagis Filippatos, T. J. P. Irons, N. Kuganathan and A. Chroneos **_First-principles calculations of quantum defects in bulk WS<sub>2</sub>: Effect of carbon doping in spin-photon interfaces_** [_Physical Review B_](https://doi.org/10.1103/d3bx-gnhq) 2026
- P. Panagis Filippatos and A. Chroneos **_Carbon substitutional spin defects in bulk hBN using r2SCAN_** [_Low Temperature Physics_](https://doi.org/10.1063/10.0043202) 2026
- N. Singh et al. **_Data-driven discovery of high-performance quaternary chalcogenide photovoltaics_** [_Physical Review Applied_](https://doi.org/10.1103/r77p-wl3l) 2026
- S. Meher, M. Dey and A. K. Singh **_Origin of Bright Quantum Emissions with a High Debye–Waller Factor in Silicon Nitride_** [_Nano Letters_](https://doi.org/10.1021/acs.nanolett.5c06190) 2026
- B. Bakhit et al. **_HfO<sub>2</sub>-based memristive synapses with asymmetrically extended p-n heterointerfaces for highly energy-efficient neuromorphic hardware_** [_Science Advances_](https://doi.org/10.1126/sciadv.aec2324) 2026
- M. Saminathan et al. **_Interplay between Cu Delocalization and Bonding Anisotropy on the Thermoelectric Performance of Double-Cation Chalcohalides CuBiSeX<sub>2</sub> (X = Cl, Br)_** [_ACS Applied Energy Materials_](https://doi.org/10.1021/acsaem.6c00087) 2026
- A. Zhang et al. **_Theoretical insight into the strategy for high electron carrier concentration in Bi<sub>2</sub>WO<sub>6</sub> with intrinsic point defects_** [_Physical Review B_](https://doi.org/10.1103/jkj7-dnqj) 2026
- L. Zhang, M. Zhou and A. M. Ganose **_Dopability limits in Al-rich AlGaN alloys for far-UVC LEDs_** [_arXiv_](https://doi.org/10.48550/arXiv.2603.16310) 2026
- X. Wang, I. Mosquera-Lois and A. Walsh **_Multi-fidelity Machine Learning Interatomic Potentials for Charged Point Defects_** [_arXiv_](https://doi.org/10.48550/arXiv.2603.05238) 2026
- R. Claes et al. **_Screening ASb<sub>2</sub>O<sub>6</sub> (A = Mg, Ca, Sr, Ba, or Cd) for High-Performance Transparent Conducting Oxides_** [_Chemistry of Materials_](https://doi.org/10.1021/acs.chemmater.6c00854) 2026
- S. Ling et al. **_Investigations of Defect Physics and Quenching Effect for Optimizing n-type Carrier Concentration in CuWO<sub>4</sub> Photocatalyst_** [_Inorganic Chemistry_](https://doi.org/10.1021/acs.inorgchem.5c05718) 2026
- W. Yang et al. **_Electronic origins of p-type transparent conductivity in SrCu<sub>2</sub>O<sub>2</sub>_** [_Applied Physics Letters_](https://doi.org/10.1063/5.0324820) 2026
- G. Arora et al. **_Development of interatomic potential and effect of ordering on defect properties in CrMnV_** [_Journal of Applied Physics_](https://doi.org/10.1063/5.0302848) 2025
- A. Abudulimu et al. **_Radiative Defects in Chloride-Activated CdSe Thin Films_** [_ACS Energy Letters_](https://doi.org/10.1021/acsenergylett.5c03191) 2026  <!-- SI cite though unfortunately, likely also used SnB -->
- H. Ma, J. E. McLeod and C. Stampfl **_Toward tunable carrier polarity in monolayer ZrS<sub>2</sub>: A hybrid functional study of intrinsic and extrinsic defects_** [_Physical Review B_](https://doi.org/10.1103/spjk-wj13) 2026
- E. I. Jaffal et al. **_Investigating mechanical properties through defect chemistry in hard binary phosphide material Ta<sub>3</sub>P_** [_Solid State Communications_](https://doi.org/10.1016/j.ssc.2025.116250) 2026
- A. Lannerd et al. **_Thermodynamics of proton insertion across the perovskite-brownmillerite transition in La<sub>0.5</sub>Sr<sub>0.5</sub>CoO<sub>3-δ</sub>_** [_Physical Review Materials_](https://doi.org/10.1103/tgp7-n673) 2026
- L. Tian et al. **_Optical Spectroscopic Determination of Photoexcited Small-Polaron Hopping in Transition Metal Oxide Photocatalysts_** [_Chemical Science_](https://doi.org/10.1039/D5SC08101G) 2026
- M. Biswas et al. **_Unified Graph-based Interatomic Potential for Perovskite Structure Optimization_** [_Journal of Chemical Information and Modeling_](https://doi.org/10.1021/acs.jcim.5c01611) 2026
- M. E. Turiansky et al. **_Machine Learning Phonon Spectra for Fast and Accurate Optical Lineshapes of Defects_** [_ACS Nano_](https://doi.org/10.1021/acsnano.5c15446) 2026
- S. R. Kavanagh **_Identifying Split Vacancy Defects with Machine-Learned Foundation Models and Electrostatics_** [_JPhys Energy_](https://doi.org/10.1088/2515-7655/ade916) 2025
- R. Claes, A. G. Squires and D. O. Scanlon **_Establishing Doping Limits for ZnGa<sub>2</sub>O<sub>4</sub> for Ultra Wide Bandgap Semiconductor Applications_** [_ACS Applied Materials & Interfaces_](https://doi.org/10.1021/acsami.5c19146) 2025
- T. Oikawa et al. **_Semi-automated estimation of hydrogenic initial states for localized Wannier functions_** [_arXiv_](https://arxiv.org/abs/2512.19900) 2025
- K. Talit et al. **_Structural and electronic properties of Ti- and Ca-doped hexagonal TbInO<sub>3</sub>_** [_Physical Review Materials_](https://doi.org/10.1103/hww6-snlj) 2025
- I. Mosquera-Lois and A. Walsh **_Dynamic Vacancy Levels in CsPbCl<sub>3</sub> Obey Equilibrium Defect Thermodynamics_** [_PRX Energy_](https://doi.org/10.1103/dxmb-8s96) 2025
- B. I. J. Johnston et al. **_Enhanced cycling stability of LiNiO<sub>2</sub> cathodes through a Mg/W dual-cation modification strategy_** [_Journal of Materials Chemistry A_](https://doi.org/10.1039/D5TA05316A) 2025
- Z. Li and A. Walsh **_Thermodynamics of Sulfur Vacancy Formation in the Chalcogenide Perovskite BaZrS<sub>3</sub>_** [_Journal of Physical Chemistry C_](https://pubs.acs.org/doi/10.1021/acs.jpcc.5c00828) 2025
- P. Russell et al. **_Computational prediction of Y-doped Cd<sub>2</sub>Sb<sub>2</sub>O<sub>7</sub> as a competitive Sb-based n-type Transparent Conducting Oxide_** [_ChemRxiv_](https://doi.org/10.26434/chemrxiv-2025-c1r3l) 2025
- V. Watson et al. **_Enhanced Oxide Ion Diffusion by Lanthanum Substitution in the Palmierite Sr<sub>3–3x</sub>La<sub>2x</sub>V<sub>2</sub>O<sub>8</sub> via Increased Tetrahedral Distortion and Cation Vacancies_** [_Chemistry of Materials_](https://pubs.acs.org/doi/full/10.1021/acs.chemmater.5c01856) 2025
- P. Deng et al. **_Temperature and Doping Dependence of Carbon Interstitial Diffusion in 4H-SiC from First Principles_** [_Advanced Electronic Materials_](https://doi.org/10.1002/aelm.202500467) 2025
- P. Deng et al. **_Carbon Interstitial Diffusion in 3C-SiC: Role of Charge-State Transitions and Entropy_** [_Advanced Theory and Simulations_](https://doi.org/10.1002/adts.202501088) 2025
- P. Panagis Filippatos et al. **_Ab initio investigation of the Cr substitutional defect in α-quartz for quantum applications_** [_Journal of Applied Physics_](https://doi.org/10.1063/5.0303245) 2025
- P. Panagis Filippatos, T. J. P. Irons and K. Inzani **_Revisiting intrinsic spin defects in hexagonal boron nitride with r2SCAN_** [_arXiv_](https://dx.doi.org/10.48550/arXiv.2509.09002) 2025
- P. Panagis Filippatos, A. Chroneos and N. Kelaidis **_A first-principles investigation of halogen doped diamond and its application to quantum technologies_** [_Journal of Applied Physics_](https://doi.org/10.1063/5.0279139) 2025
- M. A. Fadla et al. **_Tailoring the Electronic Properties of Monoclinic (In<sub>x</sub>Al<sub>1-x</sub>)<sub>2</sub>O<sub>3</sub> Alloys via Substitutional Donors and Acceptors_** [_Physical Review Materials_](https://doi.org/10.1103/78f8-j9m2) 2025
- C. López et al. **_Chalcogen Vacancies Rule Charge Recombination in Pnictogen Chalcohalide Solar-Cell Absorbers_** [_ACS Energy Letters_](https://pubs.acs.org/doi/10.1021/acsenergylett.5c01267) 2025
- K. Ogawa et al. **_Defect Tolerance via External Passivation in the Photocatalyst SrTiO<sub>3</sub>:Al_** [_Journal of the American Chemical Society_](https://doi.org/10.1021/jacs.5c07104) 2025
- M. S. Islam et al. **_Diffusion Characteristics of Ru and Oxygen Vacancies in Ta<sub>2</sub>O<sub>5</sub> for Resistive Random Access Memory Devices: A Density Functional Theory Investigation_** [_Advanced Electronic Materials_](https://doi.org/10.1002/aelm.202500128) 2025
- J. Tu et al. **_Giant switchable ferroelectric photovoltage in double-perovskite epitaxial films through chemical negative strain_** [_Science Advances_](https://doi.org/10.1126/sciadv.ads4925) 2025
- Y. Fu & H. Lohan et al. **_Factors Enabling Delocalized Charge-Carriers in Pnictogen-Based Solar Absorbers: In-depth Investigation into CuSbSe<sub>2</sub>_** [_Nature Communications_](https://doi.org/10.1038/s41467-024-55254-2) 2025
- S. R. Kavanagh et al. **_Intrinsic point defect tolerance in selenium for indoor and tandem photovoltaics_** [_Energy & Environmental Science_](https://doi.org/10.1039/D4EE04647A) 2025
- N. T. Taylor et al. **_Instability of oxide perovskite surfaces induced by vacancy formation_** [_Physical Review B_](https://doi.org/10.1103/w683-tvc4) 2025
- J. Hu et al. **_Enabling ionic transport in Li<sub>3</sub>AlP<sub>2</sub> the roles of defects and disorder_** [_Journal of Materials Chemistry A_](https://doi.org/10.1039/D4TA04347B) 2025
- X. Jiang et al. **_Carrier lifetime killer in 4H-SiC: carrier capture path via carbon vacancies_** [_Journal of Materials Chemistry C_](https://doi.org/10.1039/D4TC04558K) 2025
- G. Kalemai et al. **_Flexible Inorganic/Organic Memristor Based on W-Doped MoOx/Poly(methyl methacrylate) Heterostructure_** [_Nanomaterials_](https://doi.org/10.3390/nano15221707) 2025
- M. R. Khan et al. **_Interplay between intrinsic defects and optoelectronic properties of semi-Heusler gapped metals_** [_Physical Chemistry Chemical Physics_](https://doi.org/10.1039/D5CP00673B) 2025
- F. Wang et al. **_Investigation of hydrogen diffusion in zirconia under extreme conditions_** [_Physical Chemistry Chemical Physics_](https://doi.org/10.1039/D5CP00434A) 2025
- R. Chinnappan **_First-principles study of defect energetics and magnetic properties of Cr, Ru and Rh doped AlN_** [_Physica Scripta_](https://doi.org/10.1088/1402-4896/adca71) 2025
- R. Desai et al. **_Exploring the Defect Landscape and Dopability of Chalcogenide Perovskite BaZrS<sub>3</sub>_** [_Journal of Physical Chemistry C_](https://doi.org/10.1021/acs.jpcc.5c01597) 2025
- C. Kaewmeechai, J. Strand & A. Shluger **_Structure and Migration Mechanisms of Oxygen Interstitial Defects in β-Ga<sub>2</sub>O<sub>3</sub>_** [_Physica Status Solidi B_](https://onlinelibrary.wiley.com/doi/10.1002/pssb.202400652) 2025 <!-- though didn't cite properly SnB or doped code papers... -->
- Y. Gong Wang et al. **_Influence of Vanadium and Chromium Doping on the Thermoelectric Performance of AgSbTe<sub>2</sub>_** [_Physica Scripta_](https://doi.org/10.1088/1402-4896/ae26ec) 2025
- W. Gierlotka et al. **_Thermodynamics of point defects in the AlSb phase and its influence on phase equilibrium_** [_Computational Materials Science_](https://doi.org/10.1016/j.commatsci.2025.113934) 2025 <!-- didn't cite SnB code paper... -->
- X. Wang et al. **_Sulfur Vacancies Limit the Open-circuit Voltage of Sb<sub>2</sub>S<sub>3</sub> Solar Cells_** [_ACS Energy Letters_](https://doi.org/10.1021/acsenergylett.4c02722) 2024
- A. Zhang et al. **_Optimizing the n-type carrier concentration of an InVO<sub>4</sub> photocatalyst by codoing with donors and intrinsic defects_** [_Physical Review Applied_](https://doi.org/10.1103/PhysRevApplied.22.044047) 2024
- M-L. Wang et al. **_Impact of sulfur doping on copper-substituted lead apatite_** [_Physical Review B_](https://doi.org/10.1103/PhysRevB.110.104109) 2024
- S. Quadir et al. **_Low-Temperature Synthesis of Stable CaZn<sub>2</sub>P<sub>2</sub> Zintl Phosphide Thin Films as Candidate Top Absorbers_** [_Advanced Energy Materials_](https://doi.org/10.1002/aenm.202402640) 2024
- M. Elgaml et al. **_Controlling the Superconductivity of Nb<sub>2</sub>Pd<sub>x</sub>S<sub>5</sub> via Reversible Li Intercalation_** [_Inorganic Chemistry_](https://pubs.acs.org/doi/full/10.1021/acs.inorgchem.3c03524) 2024
- Z. Yuan & G. Hautier **_First-principles study of defects and doping limits in CaO_** [_Applied Physics Letters_](https://doi.org/10.1063/5.0211707) 2024
- B. E. Murdock et al. **_Li-Site Defects Induce Formation of Li-Rich Impurity Phases: Implications for Charge Distribution and Performance of LiNi<sub>0.5-x</sub>M<sub>x</sub>Mn<sub>1.5</sub>O<sub>4</sub> Cathodes (M = Fe and Mg; x = 0.05–0.2)_** [_Advanced Materials_](https://doi.org/10.1002/adma.202400343) 2024
- A. G. Squires et al. **_Oxygen dimerization as a defect-driven process in bulk LiNiO2<sub>2</sub>_** [_ACS Energy Letters_](https://pubs.acs.org/doi/10.1021/acsenergylett.4c01307) 2024
- X. Wang et al. **_Upper efficiency limit of Sb<sub>2</sub>Se<sub>3</sub> solar cells_** [_Joule_](https://doi.org/10.1016/j.joule.2024.05.004) 2024
- I. Mosquera-Lois et al. **_Machine-learning structural reconstructions for accelerated point defect calculations_** [_npj Computational Materials_](https://doi.org/10.1038/s41524-024-01303-9) 2024
- W. Dou et al. **_Band Degeneracy and Anisotropy Enhances Thermoelectric Performance from Sb<sub>2</sub>Si<sub>2</sub>Te<sub>6</sub> to Sc<sub>2</sub>Si<sub>2</sub>Te<sub>6</sub>_** [_Journal of the American Chemical Society_](https://doi.org/10.1021/jacs.4c01838) 2024
- K. Li et al. **_Computational Prediction of an Antimony-based n-type Transparent Conducting Oxide: F-doped Sb<sub>2</sub>O<sub>5</sub>_** [_Chemistry of Materials_](https://doi.org/10.1021/acs.chemmater.3c03257) 2024
- S. Hachmioune et al. **_Exploring the Thermoelectric Potential of MgB<sub>4</sub>: Electronic Band Structure, Transport Properties, and Defect Chemistry_** [_Chemistry of Materials_](https://doi.org/10.1021/acs.chemmater.4c00584) 2024
- Y. Zeng et al. **_Role of carbon in α-Al2O3:C crystals investigated with first-principles calculations and experiment_** [_Ceramics International_](https://doi.org/10.1016/j.ceramint.2024.12.512) 2024
- X. Wang et al. **_Four-electron negative-U vacancy defects in antimony selenide_** [_Physical Review B_](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.108.134102) 2023
- Y. Kumagai et al. **_Alkali Mono-Pnictides: A New Class of Photovoltaic Materials by Element Mutation_** [_PRX Energy_](https://dx.doi.org/10.1103/PRXEnergy.2.043002) 2023
- S. M. Liga & S. R. Kavanagh, A. Walsh, D. O. Scanlon, G. Konstantatos **_Mixed-Cation Vacancy-Ordered Perovskites (Cs<sub>2</sub>Ti<sub>1–x</sub>Sn<sub>x</sub>X<sub>6</sub>; X = I or Br): Low-Temperature Miscibility, Additivity, and Tunable Stability_** [_Journal of Physical Chemistry C_](https://doi.org/10.1021/acs.jpcc.3c05204) 2023
- A. T. J. Nicolson et al. **_Cu<sub>2</sub>SiSe<sub>3</sub> as a promising solar absorber: harnessing cation dissimilarity to avoid killer antisites_** [_Journal of Materials Chemistry A_](https://doi.org/10.1039/D3TA02429F) 2023
- Y. W. Woo, Z. Li, Y-K. Jung, J-S. Park, A. Walsh **_Inhomogeneous Defect Distribution in Mixed-Polytype Metal Halide Perovskites_** [_ACS Energy Letters_](https://doi.org/10.1021/acsenergylett.2c02306) 2023
- P. A. Hyde et al. **_Lithium Intercalation into the Excitonic Insulator Candidate Ta<sub>2</sub>NiSe<sub>5</sub>_** [_Inorganic Chemistry_](https://doi.org/10.1021/acs.inorgchem.3c01510) 2023
- J. Willis, K. B. Spooner, D. O. Scanlon **_On the possibility of p-type doping in barium stannate_** [_Applied Physics Letters_](https://doi.org/10.1063/5.0170552) 2023
- J. Cen et al. **_Cation disorder dominates the defect chemistry of high-voltage LiMn<sub>1.5</sub>Ni<sub>0.5</sub>O<sub>4</sub> (LMNO) spinel cathodes_** [_Journal of Materials Chemistry A_](https://doi.org/10.1039/D3TA00532A) 2023
- J. Willis & R. Claes et al. **_Limits to Hole Mobility and Doping in Copper Iodide_** [_Chemistry of Materials_](https://doi.org/10.1021/acs.chemmater.3c01628) 2023
- I. Mosquera-Lois & S. R. Kavanagh, A. Walsh, D. O. Scanlon **_Identifying the ground state structures of point defects in solids_** [_npj Computational Materials_](https://www.nature.com/articles/s41524-023-00973-1) 2023
- Y. T. Huang & S. R. Kavanagh et al. **_Strong absorption and ultrafast localisation in NaBiS<sub>2</sub> nanocrystals with slow charge-carrier recombination_** [_Nature Communications_](https://www.nature.com/articles/s41467-022-32669-3) 2022
- S. R. Kavanagh, D. O. Scanlon, A. Walsh, C. Freysoldt **_Impact of metastable defect structures on carrier recombination in solar cells_** [_Faraday Discussions_](https://doi.org/10.1039/D2FD00043A) 2022
- Y-S. Choi et al. **_Intrinsic Defects and Their Role in the Phase Transition of Na-Ion Anode Na<sub>2</sub>Ti<sub>3</sub>O<sub>7</sub>_** [_ACS Applied Energy Materials_](https://doi.org/10.1021/acsaem.2c03466) 2022
- S. R. Kavanagh, D. O. Scanlon, A. Walsh **_Rapid Recombination by Cadmium Vacancies in CdTe_** [_ACS Energy Letters_](https://pubs.acs.org/doi/full/10.1021/acsenergylett.1c00380) 2021
- C. J. Krajewska et al. **_Enhanced visible light absorption in layered Cs<sub>3</sub>Bi<sub>2</sub>Br<sub>9</sub> through mixed-valence Sn(II)/Sn(IV) doping_** [_Chemical Science_](https://doi.org/10.1039/D1SC03775G) 2021

## Open Science and Reproducibility
Robust, open and reproducible science greatly strengthens the impact of research. This is especially true for
computational defect modelling, given the many steps and complexities involved -- see
[_Guidelines for robust and reproducible point defect simulations in crystals_](https://doi.org/10.1038/s41578-025-00879-y)
for discussion.

`doped` has been built to aid robustness and reproducibility for computational defect studies.
**We highly recommend** that the `doped`/`ShakeNBreak` class objects, which store key metadata and can be directly
output to lightweight `json(.gz)` files be shared in open-access repositories upon publication, along with relevant raw
computational data. It is also helpful to use the `doped` summary functions to tabulate key quantities in Supplementary
Information files. See the [Open Science](https://doped.readthedocs.io/en/latest/Tips.html#open-science-and-reproducibility)
section of the docs Tips page for details.

## Acknowledgments
`doped` (née `DefectsWithTheBoys`) has benefitted from feedback from many users, in particular members of the
[Scanlon](https://davidscanlon.com/) and [Walsh](https://wmd-group.github.io/) research groups who have used / are using it in their work. Direct contributors are
listed in the `Contributors` sidebar above; including [Seán Kavanagh](https://sam-lab.net), Alex Squires, Irea Mosquera-Lois, Sefer Bora
Lisesivdin, Sheharyar Pervez, Atharva Anturkar, Adair Nicolson, Alex Ganose, Bonan Zhu, Katarina Brlec, Sabrine
Hachmioune and Savya Aggarwal.

`doped` was originally based on the excellent `PyCDT` (no longer maintained), but transformed and morphed over time as more and more functionality was added. After breaking changes in `pymatgen`, the package was entirely refactored and rewritten, to work with the new
`pymatgen-analysis-defects` package.

Thanks to [Chaoqun Zhang](https://github.com/Warlocat) for uploading the [YouTube tutorials](https://youtu.be/FWz7nm9qoNg) with Chinese
subtitles to [Bilibili](https://www.bilibili.com/list/6073855/?sid=4603908)!
