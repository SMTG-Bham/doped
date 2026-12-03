# Unrelaxed Schottky pair in MgO, in 64 and 216-atom supercells

Test data for the multi-site (`point_charges`) finite-size correction of a _neutral_ defect complex with
charged constituents; a nearest-neighbour Schottky pair (V_Mg²⁻ + V_O²⁺, 2.10 Å apart) in 2x2x2 (64-atom)
and 3x3x3 (216-atom) supercells of the conventional MgO cell.

`MgO_unrelaxed_Schottky_pair_defect_dict.json.gz` is a dictionary of `DefectEntry` objects, keyed
`64_atoms` and `216_atoms`, each holding the defect and bulk supercells with their energies, and the atomic
core potentials (`calculation_metadata["defect_site_potentials"]` / `["bulk_site_potentials"]`), so no
`OUTCAR` files are required.

All calculations are single points with the atoms at their bulk positions (PBEsol, `ENCUT` = 450 eV;
Γ-centred 3x3x3 and 2x2x2 k-point meshes for the 64 and 216-atom supercells, with the bulk supercells
calculated with the same settings). With no relaxation, the difference in `E(defect) - E(bulk)` between the
two supercell sizes (224 meV) is just the periodic image interaction of the defect dipole, screened by the
high-frequency (ion-clamped) dielectric constant, which the correction removes (to 14 meV with the
experimental value of 2.96; e.g. as tabulated in Sun et al., Phys. Rev. B 77, 134303 (2008)). The value
which exactly removes it is 3.14, consistent with the overestimated electronic screening of PBEsol
(underestimated band gap).

The offset of the potential far from the defect (relative to the point charge model) is 345 and 98 mV for
the two supercells; finite for a neutral defect (though with no contribution to its energy), and
decaying with the inverse supercell volume.
