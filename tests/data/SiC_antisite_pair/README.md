# Unrelaxed antisite pair in SiC, in 64 and 216-atom supercells

Test data for a _neutral_ defect complex whose constituents are neutral, despite the large charges implied
by their formal oxidation states; a nearest-neighbour antisite pair (Si_C + C_Si, 1.89 Å apart) in 2x2x2
(64-atom) and 3x3x3 (216-atom) supercells of the conventional 3C-SiC cell. The usual oxidation states
(Si⁴⁺ on a C⁴⁻ site, and C⁴⁻ on a Si⁴⁺ site) would give constituent charges of +8 and -8, and a multi-site
correction of 1.52 / 0.46 eV for the two supercells (with the experimental high-frequency dielectric
constant of 6.52), whereas `E(defect) - E(bulk)` differs by only 1 meV between them.

`SiC_unrelaxed_antisite_pair_defect_dict.json.gz` is a dictionary of `DefectEntry` objects, keyed
`64_atoms` and `216_atoms`, each holding the defect and bulk supercells with their energies, and the atomic
core potentials (`calculation_metadata["defect_site_potentials"]` / `["bulk_site_potentials"]`), so no
`OUTCAR` files are required.

All calculations are single points with the atoms at their bulk positions (PBEsol, `ENCUT` = 450 eV;
Γ-centred 3x3x3 and 2x2x2 k-point meshes for the 64 and 216-atom supercells, with the bulk supercells
calculated with the same settings).

The potential far from the defect is flat (standard deviations of 21 and 4 mV over the sampled sites, c.f.
208 and 100 mV for the +8 / -8 point charge model), with offsets of 23.8 and 7.0 mV for the two
supercells; finite for a neutral defect (though with no contribution to its energy), and decaying with the
inverse supercell volume (offset x volume = 15.76 and 15.75 V Å³). The charge density change obtained from
the electrostatic potentials (`LOCPOT` difference, with Poisson's equation) for the 64-atom supercell has a
dipole moment equivalent to charges of just ±0.01 e on the two sites (±0.07 e before screening), with
changes of ±1.2 e in the atomic (Voronoi) cells of the two antisites which are compensated by their
neighbours.
