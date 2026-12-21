"""Prepare GPAW inputs for MgO defects and their competing-phase references."""

from pathlib import Path

from pymatgen.core.entries import ComputedStructureEntry
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure

from doped.chemical_potentials import CompetingPhases
from doped.generation import DefectsGenerator
from doped.io.gpaw import DefectDictSet, DefectsSet, write_input_sets
from doped.io.vasp.outputs import get_competing_phase_entry


def write_competing_phase_inputs(gpaw_settings, host_structure):
    """Write GPAW single-point inputs for the host and elemental references."""
    # Reuse the supplied VASP reference structures and phase metadata for an offline example;
    # new studies normally query them with CompetingPhases("MgO", calculator="gpaw"). These VASP
    # energies only identify candidate phases; chemical potentials are recomputed from the GPAW outputs.
    script_dir = Path(__file__).resolve().parent
    reference_dir = script_dir.parent / "MgO" / "CompetingPhases"
    entries = []
    for name in ("MgO_Fm-3m_EaH_0", "Mg_P6_3mmc_EaH_0", "Mg_P6_3mmc_EaH_0.009", "O2_mmm_EaH_0"):
        reference = get_competing_phase_entry(reference_dir / name / "vasp_std" / "vasprun.xml.gz")
        structure = (
            host_structure.get_primitive_structure()
            if name.startswith("MgO_")
            else reference.structure.get_reduced_structure()
        )
        entry = ComputedStructureEntry(
            structure, reference.energy_per_atom * len(structure), data=reference.data
        )
        entry.data["doped_name"] = name
        entry.data["molecule"] = name.startswith("O2_")
        entries.append(entry)
    phases = CompetingPhases.from_dict({"entries": entries, "calculator": "gpaw"})
    phase_sets = phases.get_singlepoint_sets(
        output_path="CompetingPhases_GPAW",
        subfolder=".",
        gpaw_settings={
            **gpaw_settings,
            "kpts": {"density": 4.0, "gamma": True},
            "occupations": {"name": "fermi-dirac", "width": 0.1},
        },
    )
    for input_set in phase_sets.values():
        if input_set.structure.composition.reduced_formula == "O2":
            input_set.gpaw_settings["occupations"] = {"name": "fermi-dirac", "width": 0.01}
    write_input_sets(phase_sets)


def main():
    """Write the defect, bulk and competing-phase calculation inputs."""
    print("Generating MgO bulk structure natively...")
    # Native structure generation
    lattice = Lattice.cubic(4.21)
    bulk_structure = Structure.from_spacegroup(
        "Fm-3m",
        lattice,
        ["Mg", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )

    print("Generating MgO defects (forcing Mg_O antisites)...")
    # Force the generation of the Mg_O antisite using the extrinsic flag
    defect_gen = DefectsGenerator(bulk_structure, extrinsic={"O": "Mg"})

    # GPAW Parameters
    gpaw_settings = {
        "mode": {"name": "pw", "ecut": 400},  # (lower cutoffs give inconsistent bulk/host-phase energies)
        "kpts": {"size": (1, 1, 1), "gamma": True},
        "xc": "PBE",
    }

    print("Writing GPAW input files...")

    # Write a ``<defect name>/relax.py`` relaxation for each defect, and a static reference calculation for
    # the bulk supercell (``MgO_bulk/singlepoint.py``):
    DefectsSet(defect_gen, gpaw_settings=gpaw_settings).write_files()

    for defect_name, defect_entry in defect_gen.defect_entries.items():
        # Create a true static single-point example for the Mg_O +1 state
        if "Mg_O" in defect_name and defect_entry.charge_state == 1:
            unrelaxed_name = defect_name + "_unrelaxed"
            print(f"Setting up {unrelaxed_name}...")

            singlepoint_set = DefectDictSet(
                defect_entry.defect_supercell,
                charge_state=defect_entry.charge_state,
                gpaw_settings=gpaw_settings,
                calculation_type="singlepoint",
            )
            singlepoint_set.write_input(unrelaxed_name)

    print("Writing GPAW inputs for the MgO and Mg/O competing phases...")
    write_competing_phase_inputs(gpaw_settings, bulk_structure)

    print("Workflow setup complete! You can now run the calculations.")


if __name__ == "__main__":
    main()
