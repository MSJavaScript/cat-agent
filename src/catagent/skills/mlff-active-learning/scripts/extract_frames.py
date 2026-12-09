'''
Given frame indices, extract frames from ase trajectory. For NEB, the frame indices are the actual indices of relaxation steps (NEB frames are saved in a flat layout: i*N, i*N+1, ..., i*N+nimage, i*N+nimage+1).

Usage:
# Extract frames from the traj of structure relaxation or MD 
python extract_frames.py -i ini_opt.traj -o frames.extxyz --indices "10,20,30"

# Extract frames from the traj of NEB
# Here, "10,20,30" are the actual indices of relaxation steps, not the frame indices in traj file
# Two end points of neb path are not written, because they are IS and FS, keep fix during relaxation
python extract_frames.py -i r10_neb.traj -o frames.extxyz --neb --indices "55,62" 
'''

from ase.io import read, write 
from ase import Atoms
import numpy as np
from typing import List 
import argparse

def get_structures_distance(atoms1: Atoms, atoms2: Atoms) -> float:
    """
    计算两个结构之间的距离，考虑周期性边界条件
    """
    if len(atoms1) != len(atoms2):
        return np.nan
    if atoms1.get_chemical_symbols() != atoms2.get_chemical_symbols():
        return np.nan

    cell1 = atoms1.get_cell()
    cell2 = atoms2.get_cell()
    if not np.all(np.isclose(cell1, cell2)):
        return np.nan

    diff = atoms1.get_scaled_positions() - atoms2.get_scaled_positions()
    diff -= np.round(diff)
    return float(np.sqrt(np.sum(np.matmul(diff, cell1) ** 2)))

def get_the_number_of_images(atoms_list:List[Atoms], 
                             threshold:float=1.0e-6,
                             n_period:int = 3,
                             n_calc:int = 100) -> int:
    '''
    Get the number of NEB images, given a traj of ase NEB.
    Args:
        atoms_list: A list of Atoms object, load from an ASE NEB traj.
        threshold: The threshold to take two structures as the same.
        n_period: The number of period to determine the number of images.
        n_calc: How many items will be scanned.
    '''
    if n_period < 2:
        raise ValueError("n_period must be >= 3.")
    atoms0 = atoms_list[0]
    n = min(len(atoms_list), n_calc)
    index = [0]
    for i in range(1, n):
        d = get_structures_distance(atoms1=atoms0, atoms2=atoms_list[i])
        if d < threshold:
            index.append(i)
        if len(index) > n_period:
            break 
    else:
        return -1 # 没办法确定image数，周期不够 
    n_images = np.diff(index)
    if np.all(n_images == n_images[0]):
        return n_images[0]
    else:
        return -1 


parser = argparse.ArgumentParser(description="Extract frames from ase traj.")
parser.add_argument('-i',
                    '--input',
                    required=True,
                    type=str,
                    help="Path to ase traj file.")
parser.add_argument('-o',
                    '--output',
                    required=True,
                    type=str,
                    help="Path to the output extxyz file.")
parser.add_argument('--indices',
                    required=True,
                    type=str,
                    help="Integers separated by comma. The frames indices you want to extract. For NEB, this is the actual relaxation steps indices.")
parser.add_argument('--neb',
                    action='store_true',
                    help='If this traj is a NEB traj.')
args = parser.parse_args()

traj = read(args.input, index=':')
indices = args.indices.replace(' ', '')
indices = list(map(int, indices.split(',')))

if args.neb:
    nimage = get_the_number_of_images(traj)
    n_frames_tot = len(traj)
    
    if nimage == -1:
        print("ERROR: Cannot determine the number of images from the traj.")
        exit(1)
    
    neb_pathes_list = []
    for i in range(0, n_frames_tot, nimage):
        if i+nimage >= n_frames_tot:
            break 
        neb_pathes_list.append(traj[i:(i+nimage)])
    n_neb_frames = len(neb_pathes_list)

    frames = []
    for i in indices:
        for j, item in enumerate(neb_pathes_list[i]):
            if j == 0 or j == nimage - 1:
                continue
            item.calc = None 
            frames.append(item)
    
    print(f"{len(frames)} frames are written to {args.output}")
    write(args.output, frames, format="extxyz")
else:
    frames = []
    for i in indices:
        traj[i].calc = None 
        frames.append(traj[i])

    print(f"{len(frames)} frames are written to {args.output}")
    write(args.output, frames, format="extxyz")
