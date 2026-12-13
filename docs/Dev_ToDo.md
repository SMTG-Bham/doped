# `doped` Development To-Do List
## Post-processing / analysis / plotting
- Option for degeneracy-weighted ('reduced') formation energy diagrams, similar to reduced energies in SOD. See Slack discussion and CdTe pyscfermi notebooks.
- Could also add an optional right-hand-side y-axis for defect concentration (for a chosen anneal temp) to formation energy plotting (e.g. `concentration_T = None`) as done for SK thesis, noting in docstring that this obvs doesn't account for degeneracy! (Unless combined with the degeneracy-weighted formation energy option)
- Any useful functionality in other defect codes we want to add?



## Docs
- Notebook using MLIPs to relax defects and compute formation energies via ASE calculators (and of course noting inability to do charges / charge corrections)
- Workflow diagram with https://twitter.com/Andrew_S_Rosen/status/1678115044348039168?s=20?

## SK To-Do for next update: 
- It will also be good to use the `scan_X` functions now in the main thermodynamics tutorial as this should now be the most convenient and recommended way of doing this, unless extra control is needed e.g. to do the bandgap scissoring shown for CdTe. Keep old code for reference at the bottom maybe? With delta_VBM/CBM as a function example 
  - Ideally, would implement the general ``scan()`` function and then showcase it in the tutorials?
- Tutorials general structure clean-up?
- Update all tutorial notebooks to use latest codebase
- Add example to chemical potentials / thermodynamics analysis tutorials of varying chemical potentials as a function of temperature/pressure (i.e. gas phases), using the `Spinney` functions detailed here (https://spinney.readthedocs.io/en/latest/tutorial/chemipots.html#including-temperature-and-pressure-effects-through-the-gas-phase-chemical-potentials) or possibly `DefAP` functions otherwise. Xinwei Sb2S3 stuff possibly a decent example for this, see our notebooks. TODO in ``doped.chemical_potentials``.
- Re-run pytest timings (with proper heavy-test skipping now, updated pmg `LOCPOT` parsing, many test changes/additions etc)
- Adversarial/ultra review on all changes
- Remove SnB/doped co-dependent develop-branch pin in GH actions testing (and any other co-dependencies). Remove "With `doped` (>= v4.0 / `develop` branch)" from SnB polaron tutorial
- For v4.1; search for deprecation warnings, parameter-order warnings and remove (mostly flagged by TODOs) -- also a couple in SnB to remove.
- After modelling workshop (January 2027), remove advertisement badge (from doped, SnB, SAM repos)
