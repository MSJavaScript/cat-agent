'''
Check if the POSCAR and POTCAR are consistent. That is, the order of elments are the same.
Usage:
python3 check_poscar_potcar.py POSCAR POTCAR
'''
import sys, os
from subprocess import check_output
from ase.io import read 

if len(sys.argv) != 3:
    print("ERROR: Need only two args, POSCAR and POTCAR.")
    print("Usage: python3 check_poscar_potcar.py path/to/POSCAR path/to/POTCAR")
    exit(1)
poscar = sys.argv[1]
potcar = sys.argv[2]
if not os.path.isfile(poscar):
    raise FileNotFoundError(f"Error: {poscar} is not a file.")
if not os.path.isfile(potcar):
    raise FileNotFoundError(f"Error: {potcar} is not a file.")

poscar_atoms = read(poscar)
symbols = poscar_atoms.get_chemical_symbols()
elements_order = []

e = symbols[0]
n = 1
for i in range(1, len(symbols)):
    if e != symbols[i]:
        elements_order.append((e, n))
        e = symbols[i]
        n = 1
    else:
        n += 1
elements_order.append((e, n))
elements_list = [p[0] for p in elements_order]
n_atms = sum([p[1] for p in elements_order])
assert n_atms == len(poscar_atoms)

elements_list_potcar = check_output(f"grep TITEL {potcar}  | awk '{{print $4}}'", shell=True)
elements_list_potcar = elements_list_potcar.decode("utf-8").split()
elements_list_potcar = [s.strip() for s in elements_list_potcar]

if len(elements_list_potcar) != len(elements_list):
    print(f"Error: The number of elements groups in {poscar} are not the same as {potcar}.")
    exit(1)
for i in range(len(elements_list)):
    if '_' in elements_list_potcar[i]:
        ep, _ = elements_list_potcar[i].split('_')
    else:
        ep = elements_list_potcar[i]
    if elements_list[i] != ep:
        print(f"Error: The elements order in {poscar} and {potcar} is not consistent. Got {elements_list} vs {elements_list_potcar}.")
        exit(1)
print("Validation pass.")
