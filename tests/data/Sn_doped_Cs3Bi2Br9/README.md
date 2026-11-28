# Sn_Bi-Sn_Bi pair in Cs3Bi2Br9, in charge states from -2 to +2

Test data for the constituent charges and multi-site (`point_charges`) finite-size corrections of a
mixed-valence defect complex; a pair of Sn substitutions on neighbouring Bi sites (5.9 Å apart) in a
112-atom supercell of Cs3Bi2Br9, from:

C. J. Krajewska, S. R. Kavanagh, L. Zhang, D. J. Kubicki, K. Dey, K. Gałkowski, C. P. Grey, S. D. Stranks,
A. Walsh, D. O. Scanlon and R. G. Palgrave, "Enhanced visible light absorption in layered Cs3Bi2Br9 through
mixed-valence Sn(II)/Sn(IV) doping", _Chem. Sci._ **12**, 14686-14699 (2021);
https://doi.org/10.1039/D1SC03775G

with the calculation data from the corresponding Zenodo repository; https://doi.org/10.5281/zenodo.5507962
(`VASP_Files/Sn2_Bi_5.92_sep_<charge>/vasp_ncl` and
`VASP_Files/Bulk_Supercell/112_atom_double_supercell_vasp_ncl`; HSE06 with spin-orbit coupling, `ENCUT` =
350 eV, 4 k-points).

`Sn_Bi_pair_defect_dict.json.gz` is a dictionary of `DefectEntry` objects, keyed by charge state (`"-2"`
to `"2"`), each holding the (relaxed) defect and bulk supercells with their energies, and the atomic core
potentials (`calculation_metadata["defect_site_potentials"]` / `["bulk_site_potentials"]`), so no `OUTCAR`
files are required. These were parsed with the static dielectric constants of 9.39 (a, b) and 11.74 (c)
used in that work.

Sn(II) and Sn(IV) on the Bi(III) sites have charges of -1 and +1, so the neutral pair (Sn(II) + Sn(IV),
with mean Sn-Br bond lengths of 2.96 and 2.63 Å) has a multi-site correction (21 meV) despite being
neutral, while the other charge states correspond to Sn(II) + Sn(II) (-2), Sn(II) + Sn(III) (-1), Sn(III) +
Sn(IV) (+1) and Sn(IV) + Sn(IV) (+2).

Note that parsing the bulk supercell calculation gives an (incorrect) electronic convergence warning, as
it is a restart from converged wavefunctions with `NELM` = 2 (which reaches `EDIFF`; an energy change of
4e-8 eV in the last step). Only 8 - 9 sites are far enough from both Sn to be sampled for the potential
alignment in this supercell (with estimated errors of 7 - 24 meV), and the relaxed defect supercells
differ from the bulk supercell by distortions throughout the supercell (0.26 Å mean displacement).
