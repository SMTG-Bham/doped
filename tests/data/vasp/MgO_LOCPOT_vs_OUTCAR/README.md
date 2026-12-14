# MgO `Mg_O_+1` single point: `LOCPOT` vs `OUTCAR` site potentials

VASP single-point calculations (PBEsol, `ENCUT = 400`, `ISPIN = 2`, `LVHAR = True`) of the
unrelaxed `Mg_O_+1` supercell and the bulk supercell, identical to the `Mg_O_+1` entry of
`examples/MgO/MgO_defects_generator.json.gz` (same site order). Used in
`tests/test_corrections.py` (`AtomicSitePotentialsTestCase`) to check the Gaussian-smeared site
potentials sampled from the `LOCPOT`s against the `OUTCAR` core potentials.

- `OUTCAR.gz`: unmodified VASP output.
- `LOCPOT.gz`: reduced from the original 168×168×168 grid (~60 MB gzipped each), by keeping only
  the Fourier components which fit on a 72×72×72 grid, and storing one spin channel (the
  `spin_up` and `spin_down` potentials are identical here, as `LVHAR` potentials are
  spin-independent). This changes the far-from-defect site potential differences and the eFNV
  correction sampled from them by less than 0.001 mV / 0.001 meV, as the Gaussian smearing
  already removes those components.
