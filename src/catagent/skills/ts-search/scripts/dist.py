"""
Calculate the distance between two structures: 
Usage: python3 dist.py POSCAR_1 POSCAR_2
"""

from ase.io import read 
import numpy as np
import sys
from ase.geometry import find_mic

def get_structures_distance(atoms1, atoms2)->float:
    if len(atoms1)!= len(atoms2):
        raise ValueError("The number of atoms in two structures are not the same.")
    cell = atoms1.get_cell()
    if not np.all(np.isclose(atoms2.get_cell(), cell)):
        raise ValueError("The cells of two structures are not the same.")
    diff_cart = find_mic(atoms1.get_positions() - atoms2.get_positions(), 
                         cell, pbc=True)[0]
    return np.sum(diff_cart**2.0) ** 0.5 

if len(sys.argv) != 3:
    print("Calculate the distance between two structures: ")
    print("Usage: python3 dist.py POSCAR_1 POSCAR_2")
    exit(1)

if len(sys.argv) != 3:
    print("ERROR: Need two arguments, two POSCARs")
    print("Usage: python3 dist.py POSCAR_1 POSCAR_2")
    exit(1)
atoms1 = read(sys.argv[1])
atoms2 = read(sys.argv[2])
d = get_structures_distance(atoms1, atoms2)
print(f"Distance (Angstrom): {d:.3f}")

