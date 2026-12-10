---
name: structure-building
description: Use ase and pymatgen to build simple structures
metadata:
  tags:
    - ase
    - pymatgen
    - rdkit
---

# Build simple structures with ase and pymatgen 

## Overview 
Main rule of structure building: 
1. Atoms shouldn't crowd together. `ase.data` provides a  `covalent_radii` dict containing the covalent radii of atoms. The sum of the covalent radii of two atoms is a good reference for the reasonable distance between atoms.
2. Molecules shouldn't dissociate in vacuum, they only dissociate on a site of catalyst.
3. For NEB task, the atomic indices must be matched and orientation of fragments must be aligned. If not, NEB interpolation will produce a atom-crowded and twisted NEB path, NEB will never converge (See tools in "stepnode-tools" skill, they directly generate non-crowded, atomic indices matched and fragments orientation aligned IS and FS).

Structure building is not a mathematically strict problem. In most cases, it is correlated with the scientific problem we are study, it is a progressive process instead of oneshot task. Below are two typical cases:

**A. Build IS and FS for the reaction NH3<->NH2+H on Fe(111) surface**: Fe(111) is very rugged, it's hard to determine the binding sites only by structure geometry. More importantly, even if you find geometrically *reasonable* sites and put NH3 and co-adsorbed NH2+H on them, these adsorbates will drift from their initial position during DFT or MLFF relaxation, making your previous effort meaningless. Because we can't control the position of adsorbates in advance, the actual distance between IS and FS may be large after relaxation, this further increases the difficulty of subsequent NEB calculation.

**B. Build IS and FS for acidic Volmer reaction on Pt(111) surface**: This difficulty comes from the water layer. We need to carefully place the H2O molecules and ensure there is a *nice* proton transfer chain formed by 2 or 3 H2O molecules, so that the proton in a $H_3O^{+}$ can be transfered to the surface, and the whole hydrogen bond network won't change too much during this process. HOWEVER, if you write a script to handle all of these, you are overcomplicating this problem. And again, your effort maybe meaningless, because you build the structure without energy and force information, the water layer will reorganized in subsequent DFT relaxation.

The solution to these problems is: Structure building should be combined with DFT or MLFF. Firstly build a rough initial structure (as long as it satisfies some basic requirements, such as 1,2,3 mentioned above) and let DFT or MLFF structure relaxation to relax the structure to reasonable configuration. Then revise the structure, adjust the positions of critical molecules and adsorbates.

**For A**: Put NH3 and co-adsorbed NH2+H on Fe(111), ensure there is not atom overlapping, atomic indices are matched, position of NH3 and NH2+H are aligned (e.g, N atoms in NH3 and NH2 should be placed in close positions, otherwise NEB path is distorted) and the distance bewteen NH2 and H are large enough so that they won't combine in relaxation. Then relax IS and FS by DFT. The distance between IS and FS maybe very large, if there are possible stable sites which draw closer their distance, move the positions of adsorbates and try again. If not, or the distance is still large, then go directly to NEB interpolation. To get the TS structure, you may try re-interpolation, convert NEB results to dimer or scan the bond length of N-H by restricted structural optimization (see "ts-search" skill). 

**For B**: The fastest way is, forget the hydrogen bond network at the beginning. Use a large Pt(111) surface, at least 4×4, to reduce the hydrogen bond distortion resulting from the mismatch between slab lattice and water layer. Put H2O molecules evenly above the surface and add a extra H to a H2O to form $H_3O^{+}$, don't care about the orientations of H2O, just ensure no overlapping. Proton transfer chain in the same water layer usually cause smaller hydrogen bond distortion, so we'd better to make H2O molecules form a monolayer. Directly relax this structure by a cheap DFT (e.g. ENCUT = 350, EDIFF = 1.0e-4, EDIFFG = -0.1, Gamma only KPOINTS). After relaxation, find an appropriate H2O chain to build the FS. 

In short, for real and complex scenarios, we should build structure with the help of DFT, MLFF or even human-in-the-loop. 

Below are basic usage of `ase` and `pymatgen` on structure building.
## Structure format conversion
You can use `ase` or `pymatgen` to convert a format into another, for example:
```bash
python3 << 'EOF'
from ase.io import read, write
# use `index` argument if you want a slice of the structures
atoms = read('OUTCAR', format='vasp-out', index=':') 
write('results.extxyz', atoms, format='extxyz')
EOF 
```
```bash
python3 << 'EOF'
from pymatgen.core import Structure
structure = Structure.from_file("POSCAR")
structure.to(filename="output.cif")
EOF
```

## Molecules
Use `scripts/build_molecule.py` to build a molecule by chemical formula, smiles string or molecular graph.
```bash
# By chemical formula
python3 build_molecule.py -o POSCAR formula CH3CHO

# By smiles string
python3 build_molecule.py -o C2H4.xyz smiles "C=C" --addH

# By molecular graph
python3 build_molecule.py -o POSCAR graph --vertexes 'H,C,O,O,H' --edges '0-1,1-2,1-3,3-4'
```
Use `-h` option to see the help messages.

## Bulk
Use `ase.build.bulk` to build simple bulk structures. For example:
```bash
python3 << 'EOF'
from ase.build import bulk
from ase.io import write
atoms = bulk(name='Pt', crystalstructure='fcc', cubic=True) # You can also set lattice constant here
write("POSCAR", atoms)
EOF
```
You can use `scripts/conv_prim.py` to convert between conventional cell and primitive cell.
```bash
# Conver conventional cell to primitive cell
python3 conv_prim.py --conv POSCAR -o POSCAR_prim

# Conver primitive cell to conventional cell
python3 conv_prim.py --prim structure.cif -o conv.cif
```

If material project apikey is provided
```python
from mp_api.client import MPRester
fields = ["nsites", 
          "material_id", 
          "structure", 
          "formation_energy_per_atom", 
          "energy_above_hull", 
          "ordering", 
          "total_magnetization", 
          "band_gap", 
          "symmetry", 
          "formula_pretty"]
with MPRester(api_key) as mpr:
    docs = mpr.materials.summary.search(
      material_ids = material_ids, fields=fields)
    docs = mpr.materials.summary.search(
      formula = formula, fields=fields)
```

## Slab (surface)
Use ase to build simple slabs, NOTE: the `vacuum` arg set the thickness of **both** side of the slab.
```python
from ase.build import fcc111
# Note: The slab is always centered, along z-direction.
# vacuum set the thickness of vacuum region on both side, total vacuum*2
Ag_slab = fcc111('Ag', (3,3,4), vacuum=8)
```
Use `scripts/build_slab.py` to build a surface/slab.
```bash
# Build simple slab by ase
# Support fcc100, fcc110, fcc111, fcc211, bcc100, bcc110, bcc111, hcp0001 and hcp10m10
python3 build_slab.py -o POSCAR_Cu211 ase -e Cu -f fcc211 -s '3,3,6' --vacuum_eachside 8 --nfix 3

# Build complex slab from a bulk structure by pymatgen
python3 build_slab.py -o POSCAR_result pymatgen --bulk POSCAR_NiO --miller '2,1,1' --size_ab 16.0 --size_c 8.0 --size_fix 4.0
```
`pymatgen` tends to build a tilted slab, for simple slabs of fcc, hcp and bcc, try `ase` first.

## Scripts
Below are the related scripts in `scripts` dir. Run these scripts without parameters or with `-h` to get the helps.

| Name | Purpose|
| ---- | ---- |
|conv_prim.py| Converting between conventional cell and primitive cell |
|build_molecule.py|Build molecules|
|build_slab.py|Build slabs (surface)|