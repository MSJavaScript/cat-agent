"""
Run structure relaxation, NEB, Dimer or PES scanning plus NEB with DPA force field. Cell is fixed, corresponding to VASP ISIF = 2. To relax cell, use script "run_ase_npt_md_with_dpa.py".
Usage:

# run structure relaxation
python3 run_ase_neb_with_dpa.py \
  --fmax 0.1 --nsteps 50 \
  --pt frozen.pt2 \
  --save_name opt1 \
  opt --infile POSCAR

# Add constraint on the bond length between atom 10 and 12. 
python3 run_ase_neb_with_dpa.py \
  --pt frozen.pt2 \
  --save_name opt2 \
  opt --infile POSCAR --bond "10,12"

# Set the atomic indices of adsorbate, check if the adsorbate dissociated or combined 
python3 run_ase_neb_with_dpa.py \
  --pt frozen.pt2 \
  --save_name opt3 \
  opt --infile POSCAR --ads_indices "10,11,12,13"

# Run NEB, providing initial and final states
python3 run_ase_neb_with_dpa.py \
  --pt frozen.pt2 \
  --save_name neb1 \
  neb --neb_ini POSCAR_ini --neb_fin POSCAR_fin

# Run NEB, providing an initial NEB path
python3 run_ase_neb_with_dpa.py \
  --pt frozen.pt2 \
  --save_name neb2 \
  neb --neb_path neb_path.extxyz

# Provide an initial guess of TS structure (usually from NEB results), run dimer 
# Dimer needs more steps to converge.
python3 run_ase_neb_with_dpa.py \
    --pt frozen.pt2 --fmax 0.08 --nstep 300 --save_name dimer_11 \
    dimer --ts POSCAR_TS --ads_indices "10,11,12" --mode MODECAR

# First scan the PES by restricted structure relaxation, then find a candidate TS
# make NEB interpolation and run NEB. 
# use --bond set a pair of atomic indices, the bond between these two atoms 
# form or break in the reaction
python3 run_ase_neb_with_dpa.py \
    --pt frozen.pt2 --fmax 0.08 --nstep 300 --save_name scan_pes \
    scan_neb --scan_ini POSCAR_ini --scan_fin POSCAR_fin --bond "10,12"
"""

from ase.io import read, write 
from ase.optimize import FIRE, LBFGS
from ase.mep import NEB
from ase.neighborlist import NeighborList, natural_cutoffs
from ase.constraints import FixBondLength, FixAtoms
from ase.geometry import find_mic
from ase import Atoms
from ase.mep import DimerControl, MinModeAtoms, MinModeTranslate
from ase.io import Trajectory

from subprocess import check_call
from deepmd.calculator import DP as DPCalculator
import argparse, json
import numpy as np


def run_dimer(atoms:Atoms, 
            pt_file:str, 
            save_name:str, 
            fmax=0.08, 
            nsteps=300,
            ads_index:list = None,
            ini_mode:np.ndarray = None ):

    natoms = len(atoms)
    if ads_index:
        mask = [True if i in ads_index else False for i in range(natoms)]
    else:
        fix_indices = atoms.constraints[0].get_indices().tolist()
        mask = [True if i not in fix_indices else False for i in range(natoms)]

    eigenmode = ini_mode
    if not ini_mode is None:
        # The mode must not move atoms that are fixed by the dimer mask.
        for i in range(natoms):
            if not mask[i]:
                eigenmode[i] = 0.0
        norm = np.linalg.norm(eigenmode)
        if norm < 1.0e-12:
            raise ValueError("The eigenmode is zero on all movable atoms.")
        eigenmode /= norm
    
    
    atoms.calc = DPCalculator(pt_file)
    result = dict() 

    try:
        d_control = DimerControl(logfile=f"{save_name}_dimer.log", 
                                 mask=mask) 
        d_atoms = MinModeAtoms(atoms, 
                               d_control, 
                               eigenmodes=[eigenmode] if eigenmode is not None else None)

        traj = Trajectory(f"{save_name}_dimer.traj", mode='w', properties=['energy', 'forces'])
        dim_rlx = MinModeTranslate(d_atoms, 
                                   trajectory=traj, 
                                   logfile=f"{save_name}_dimer_relax.log")
        
        dim_rlx.run(fmax=fmax, steps=nsteps)

        ff = np.max(np.abs(atoms.get_forces()))
        print(f"{save_name} dimer fmax = ", ff)
        if ff > fmax:
            result = {"state": "error", "message": f"Cannot converge after {nsteps} steps."}
        else:
            mode = d_atoms.get_eigenmode()
            np.savetxt(f"{save_name}_dimer_mode.txt", mode)

    except Exception as e:
        result = {"state": "error", "message": f"{e}"}

    result = {"state": "success", "message": "Converged."} if not result else result

    with open(f"{save_name}_dimer_state.json", mode='w') as f:
        json.dump(result, f)
    write(f"POSCAR_{save_name}_dimer.result", atoms, format="vasp")


def run_opt(atoms:Atoms, 
            pt_file:str, 
            save_name:str, 
            fmax=0.08, 
            nsteps=300,
            atom_pair:tuple=None,
            ads_index:list =None):
    
    result = dict()    
    if ads_index:
        nads_atoms = len(ads_index)
        idx_dict = {ads_index[i]:i for i in range(len(ads_index))} 
        adj_mat = np.zeros((nads_atoms, nads_atoms))
        nl = NeighborList(cutoffs=natural_cutoffs(atoms), self_interaction=False, bothways=True)
        nl.update(atoms)
        for ii in ads_index:
            indices, offsets = nl.get_neighbors(ii)
            for jj in indices:
                if jj in ads_index:
                    adj_mat[idx_dict[ii], idx_dict[jj]] = 1
                    adj_mat[idx_dict[jj], idx_dict[ii]] = 1

    atoms.calc = DPCalculator(pt_file)
    if atom_pair:
        c = FixBondLength(atom_pair[0], atom_pair[1])
        atoms.set_constraint(atoms.constraints + [c]) 
    try:
        opt = LBFGS(atoms, logfile=f"{save_name}_opt.log", trajectory=f"{save_name}_opt.traj")
        opt.run(fmax=fmax, steps=nsteps)

        ff = np.max(np.abs(atoms.get_forces()))
        print(f"{save_name} opt fmax = ", ff)
        if ff > fmax:
            result = {"state": "error", "message": f"Cannot converge after {nsteps} steps."}
    except Exception as e:
        if atom_pair:
            result = {"state": "error", "message": f"Cannot converge with FixBondLength{atom_pair} constraint."} 
        else:
            result = {"state": "error", "message": f"{e}"}

    # 优化之后吸附物原子之间的邻接矩阵
    if ads_index:
        new_adj_mat = np.zeros((nads_atoms, nads_atoms))
        nl = NeighborList(cutoffs=natural_cutoffs(atoms), self_interaction=False, bothways=True)
        nl.update(atoms)
        for ii in ads_index:
            indices, offsets = nl.get_neighbors(ii)
            for jj in indices:
                if jj in ads_index:
                    new_adj_mat[idx_dict[ii], idx_dict[jj]] = 1
                    new_adj_mat[idx_dict[jj], idx_dict[ii]] = 1
        if not np.all(new_adj_mat == adj_mat):
            result = {"state": "error", "message": "The adjacent matrix of adsorbate changed after relaxtion."}

    result = {"state": "success", "message": "Converged."} if not result else result
    with open(f"{save_name}_opt_state.json", mode='w') as f:
        json.dump(result, f)

    write(f"POSCAR_{save_name}.result", atoms, format="vasp")
    
    check_call(f"rm -f {save_name}_opt.log", shell=True)


def _get_fmax_neb(images)->float:
    """Largest force perpendicular to the NEB path, in eV/A.

    For a relaxation the convergence criterion is simply the largest force on
    any atom.  For an NEB this cannot be used directly: the spring force (and,
    for the climbing image, the force driving the image up the barrier) acts
    *along* the path, so a converged path can still have large tangential
    forces.  Only the force component perpendicular to the local tangent is
    relevant, i.e.

        F_perp = F - (F . t) t

    with ``t`` the normalized path tangent.  The tangent is the ASE
    "improved tangent" (Henkelman & Jonsson, J. Chem. Phys. 113, 9978, Eqs.
    8-11), computed from the image energies and minimum-image displacements in
    the same way as ``ase.mep.neb.ImprovedTangentMethod``.

    The IS and FS are fixed during a NEB and are ignored.  ``images`` may be a
    list of ``ase.Atoms`` taken from an NEB trajectory, so the helper works on
    both a live ``NEB`` object (``neb.images``) and a saved trajectory.
    """
    nimages = len(images)
    if nimages < 3:
        return 0.0

    energies = np.array([image.get_potential_energy() for image in images])

    # Vectors between consecutive images, as in ase.mep.neb.Spring.
    springs = []
    for i in range(nimages - 1):
        delta = images[i + 1].get_positions() - images[i].get_positions()
        delta = find_mic(delta, images[i].cell, images[i].pbc)[0]
        springs.append(delta.ravel())

    fmax_value = 0.0
    for i in range(1, nimages - 1):
        d_prev = springs[i - 1]
        d_next = springs[i]
        e_prev, e_cur, e_next = energies[i - 1], energies[i], energies[i + 1]

        if e_next > e_cur > e_prev:
            tangent = d_next
        elif e_next < e_cur < e_prev:
            tangent = d_prev
        else:
            dvmax = max(abs(e_next - e_cur), abs(e_prev - e_cur))
            dvmin = min(abs(e_next - e_cur), abs(e_prev - e_cur))
            if e_next > e_prev:
                tangent = d_next * dvmax + d_prev * dvmin
            else:
                tangent = d_next * dvmin + d_prev * dvmax

        norm = np.linalg.norm(tangent)
        if norm > 0:
            tangent = tangent / norm
        else:
            tangent = np.zeros_like(tangent)

        forces = images[i].get_forces().ravel()
        forces_perp = forces - np.vdot(forces, tangent) * tangent
        atom_fmax = np.linalg.norm(forces_perp.reshape(-1, 3), axis=1).max()
        fmax_value = max(fmax_value, atom_fmax)
    return float(fmax_value)

def get_structures_distance(atoms1, atoms2)->float:
    if len(atoms1)!= len(atoms2):
        raise ValueError("The number of atoms in two structures are not the same.")
    cell = atoms1.get_cell()
    if not np.all(np.isclose(atoms2.get_cell(), cell)):
        raise ValueError("The cells of two structures are not the same.")
    diff_cart = find_mic(atoms1.get_positions() - atoms2.get_positions(), 
                         cell, pbc=True)[0]
    return np.sum(diff_cart**2.0) ** 0.5 


def re_interpolation(atoms1:Atoms, 
                     atoms2:Atoms, 
                     atoms3:Atoms, 
                     spacing:float = 0.5):
    '''
    Make neb interpolation between new IS and FS.
    Args:
        atoms1: new IS structure. It is an image on old nebpath, don't need to relax.
        atoms2: Candidate TS structure.
        atoms3: new FS structure.
        spacing: The spacing between images.
    '''
    atoms1.calc = None 
    atoms2.calc = None 
    atoms3.calc = None 

    d1 = get_structures_distance(atoms1, atoms2)
    if d1 < spacing:
        path_12 = [atoms1, atoms2]
    else:
        n = int(d1 / spacing)
        path_12 = [atoms1]
        for i in range(n):
            path_12.append(atoms1.copy())
        path_12.append(atoms2)
        neb12 = NEB(path_12, method='improvedtangent')
        neb12.interpolate(method='idpp', mic=True)
        path_12 = neb12.images

    d2 = get_structures_distance(atoms2,  atoms3)
    if d2 < spacing:
        path_23 = [atoms2, atoms3]
    else:
        n = int(d2 / spacing)
        path_23 = [atoms2]
        for i in range(n):
            path_23.append(atoms2.copy())
        path_23.append(atoms3)
        neb23 = NEB(path_23, method='improvedtangent')
        neb23.interpolate(method='idpp', mic=True)
        path_23 = neb23.images

    path = path_12[0:-1] + path_23
    return path 

def run_pes_scan_plus_neb(
            pt_file, 
            save_name,
            atom_pair:tuple,
            atoms_ini=None, 
            atoms_fin=None, 
            spacing=0.5, 
            images=None,
            fmax=0.08, 
            nsteps=300):
    
    if images:
        for item in images:
            item.calc = DPCalculator(pt_file)
        neb = NEB(images, method='improvedtangent', k=0.1, climb=False)
    else:
        d = get_structures_distance(atoms_ini, atoms_fin)
        nimages = int(d / spacing) - 1

        images = [atoms_ini]
        images += [atoms_ini.copy() for _ in range(nimages)]
        images.append(atoms_fin)

        for item in images:
            item.calc = DPCalculator(pt_file)

        neb = NEB(images, method='improvedtangent', k=0.1, climb=False)
        neb.interpolate(method='idpp', mic=True)  

    fix_indices = None 
    if neb.images[0].constraints:
        fix_indices = neb.images[0].constraints[0].get_indices()

    result = None 
    # 对除了初末态的中间的image做限制性结构优化
    n_struct = len(neb.images)
    for i in range(1, n_struct-1):
        run_opt(neb.images[i], pt_file, f"scan{i}_{save_name}", fmax, nsteps, atom_pair)
        # 读取json文件
        with open(f"scan{i}_{save_name}_opt_state.json", mode='r') as f:
            obj = json.load(f)
            if obj["state"] == "error":
                result = {"state": "error",
                          "message": f"Restricted structure relaxation failed at image {i}. No structure file can be generated."}
    if result:
        with open(f"{save_name}_scan_state.json", mode='w') as f:
            json.dump(result, f)
        return
    
    # 读取每个image的优化结果，挑选最高点
    e = -np.inf
    select_i = 1
    relaxed_images = []
    for i in range(1, n_struct - 1):
        item = read(f"scan{i}_{save_name}_opt.traj")
        if not fix_indices is None:
            item.constraints = [ FixAtoms(indices=fix_indices)]
        relaxed_images.append(item)
        item_e = item.get_potential_energy()
        if item_e > e:
            e = item_e
            select_i = i

    # 选择最高点两侧的image作为新的IS和FS
    if select_i == 1:
        new_IS = neb.images[0]
        TS = relaxed_images[0]
        new_FS = relaxed_images[1]
    elif select_i == n_struct - 2:
        new_IS = relaxed_images[-2]
        TS = relaxed_images[-1]
        new_FS = neb.images[n_struct-1]
    else:
        new_IS = relaxed_images[select_i-2]
        TS = relaxed_images[select_i-1]
        new_FS = relaxed_images[select_i]

    new_path = re_interpolation(new_IS, TS, new_FS, spacing*0.6)
    run_neb(pt_file, f"scan_neb_{save_name}", images=new_path, fmax=fmax, nsteps=nsteps)
    with open(f"scan_neb_{save_name}_neb_state.json", mode='r') as f:
        obj = json.load(f)
        if obj["state"] == "error":
            result = {"state": "error",
                      "message": f"Subsequent NEB calculation failed, see scan_neb_{save_name}_neb_state.json."}
        else:
            result = {"state": "error",
                      "message": "Converged."}
    with open(f"{save_name}_scan_state.json", mode='w') as f:
        json.dump(result, f)

def run_neb(pt_file, 
            save_name,
            atoms_ini=None, 
            atoms_fin=None, 
            spacing=0.5, 
            images=None,
            fmax=0.08, 
            nsteps=300):
    if images:
        for item in images:
            item.calc = DPCalculator(pt_file)
        neb = NEB(images, method='improvedtangent', k=0.1, climb=False)
    else:
        d = get_structures_distance(atoms_ini, atoms_fin)
        nimages = int(d / spacing) - 1

        images = [atoms_ini]
        images += [atoms_ini.copy() for _ in range(nimages)]
        images.append(atoms_fin)

        for item in images:
            item.calc = DPCalculator(pt_file)

        neb = NEB(images, method='improvedtangent', k=0.1, climb=False)
        neb.interpolate(method='idpp', mic=True) 

    opt1 = FIRE(neb, maxstep=0.05,
                logfile=f"{save_name}_prev_neb.log", 
                trajectory=f"{save_name}_prev_neb.traj")
    opt1.run(fmax=fmax, steps=50)

    neb2 = NEB(neb.images, method='improvedtangent', k=0.1, climb=True)
    opt2 = FIRE(neb2, maxstep=0.1, 
                logfile=f"{save_name}_neb.log", 
                trajectory=f"{save_name}_neb.traj")
    opt2.run(fmax=fmax, steps=nsteps)

    # opt.converged() uses the NEB force including the spring (and climbing)
    # force along the path, which can stay above fmax on a converged path.
    # Judge convergence by the force perpendicular to the path instead.
    fmax_neb = _get_fmax_neb(neb2.images)
    print(f"{save_name} neb fmax = ", fmax_neb)

    if fmax_neb > fmax:
        result = {
            "state": "error",
            "message": f"Cannot converge after {nsteps} steps "
                       f"(max perpendicular force {fmax_neb:.3f} eV/A > {fmax} eV/A).",
        }
    else:
        result = {
            "state": "success",
            "message": f"Converged (max perpendicular force {fmax_neb:.3f} eV/A).",
        }

    with open(f"{save_name}_neb_state.json", mode='w') as f:
            json.dump(result, f)

    write(f"{save_name}.result.extxyz", 
          neb2.images, 
          format="extxyz")
    
    check_call(f"rm -f {save_name}_prev_neb.log  {save_name}_prev_neb.traj {save_name}_neb.log", shell=True)


parser = argparse.ArgumentParser(description="Use dpa4 force field run structure relaxation, NEB, dimer or scan the PES then run NEB. Cell parameters are not relaxed.")

parser.add_argument("--pt", 
                    required=True, 
                    type=str, 
                    help="Path to DPA checkpoint file.")

parser.add_argument("--save_name", 
                    required=True, 
                    type=str, 
                    help="Prefix of the *.traj and *.json file names.")

parser.add_argument("--fmax", type=float, default=0.08, help="Force convergence criterion (eV/A). Default 0.08. ")
parser.add_argument("--nsteps", type=int, default=150, help="Max relaxation or NEB steps. Default 150.")

subparsers = parser.add_subparsers(dest='task', help='Task type, run structure relaxation, NEB or dimer.')

opt_parser = subparsers.add_parser('opt', help='Structure relaxation')
opt_parser.add_argument("--infile", 
                        type=str,
                        help="Path to the input POSCAR file which requires structure relaxation.")
opt_parser.add_argument("--bond", 
                        required=False,
                        type=str,
                        help="Two integers separated by comma, FixBondLength constraint will be applied to these two atoms.")
opt_parser.add_argument("--ads_indices", 
                        required=False,
                        type=str,
                        help="Indices of adsorbate atoms, a list of integers separated by comma.")

neb_parser = subparsers.add_parser('neb', help='NEB task.')
neb_parser.add_argument("--neb_ini",
                    type=str,
                    required=False,
                    help="Path to initial state.")
neb_parser.add_argument("--neb_fin",
                    type=str,
                    required=False,
                    help="Path to final state.")
neb_parser.add_argument("--neb_path",
                    type=str,
                    required=False,
                    help="Path to an extxyz file which contains an initial NEB path.")

dimer_parser = subparsers.add_parser('dimer', help='Dimer task.')
dimer_parser.add_argument("--ts",
                          type=str,
                          required=True,
                          help="Path to the initial guess structure of transition state.")

dimer_parser.add_argument("--ads_indices",
                          type=str,
                          required=False,
                          help="Indices of adsorbate atoms, a list of integers separated by comma. If this option is set, only move the adsorbate atoms when find the eigenmode. By default move all the atoms allowed to relax.")

dimer_parser.add_argument("--mode",
                          type=str,
                          required=False,
                          help="A text file containing an initial eigenmode, 3 columns, the number of rows should be equal to the number of atoms.  If omitted, ASE generates a random initial mode.")

scan_parser = subparsers.add_parser('scan_neb', help="Firstly scan the PES, find a candidate TS, then run NEB.")
scan_parser.add_argument("--scan_ini",
                    type=str,
                    required=False,
                    help="Path to initial state.")
scan_parser.add_argument("--scan_fin",
                    type=str,
                    required=False,
                    help="Path to final state.")
scan_parser.add_argument("--scan_path",
                    type=str,
                    required=False,
                    help="Path to an extxyz file which contains an initial NEB path (the structures you want to run restricted structure relaxation).")
scan_parser.add_argument("--bond", 
                        required=True,
                        type=str,
                        help="Two atomic indices, the bond between these two atoms form or break in the reaction.")
 

args = parser.parse_args()

pt_file   = args.pt 
save_name = args.save_name

if args.task == 'opt':
    infile    = args.infile
    bond      = args.bond 
    ads_indices = args.ads_indices
    if bond:
        a, b = bond.replace(' ', '').split(',')
        atoms_pair = (int(a), int(b))
    else:
        atoms_pair = None 

    if ads_indices:
        ads_indices = [int(i) for i in ads_indices.replace(' ', '').split(',')]
    else:
        ads_indices = None 

    run_opt(read(infile), pt_file, save_name, args.fmax, args.nsteps, atoms_pair, ads_indices)
elif args.task == 'neb':
    neb_ini   = args.neb_ini
    neb_fin   = args.neb_fin
    neb_path  = args.neb_path
    if neb_path:
        images = read(neb_path, index=":")
        run_neb(pt_file, save_name, None, None, 0.5, images, args.fmax, args.nsteps)
    else:
        if neb_ini is None or neb_fin is None:
            print("Error: Must set initial and final states structures if you don't provide a NEB path.")
            exit(0)
        atoms_ini = read(neb_ini)
        atoms_fin = read(neb_fin)
        run_neb(pt_file, save_name, atoms_ini, atoms_fin, 0.5, None,  args.fmax, args.nsteps)

elif args.task == 'dimer':
    dimer_ts = read(args.ts)
    ads_indices = args.ads_indices
    mode = args.mode 
    if ads_indices:
        ads_indices = [int(i) for i in ads_indices.replace(' ', '').split(',')]
    else:
        ads_indices = None 
    if mode:
        ini_mode = np.loadtxt(mode)
    else:
        ini_mode = None  
    run_dimer(dimer_ts, pt_file, save_name, args.fmax, args.nsteps, ads_indices, ini_mode)
elif args.task == 'scan_neb':
    scan_ini   = args.scan_ini
    scan_fin   = args.scan_fin
    scan_path  = args.scan_path
    bond       = args.bond 
    a, b = bond.replace(' ', '').split(',')
    atoms_pair = (int(a), int(b))
    if scan_path:
        images = read(scan_path, index=":")
        run_pes_scan_plus_neb(pt_file, save_name, atoms_pair, None, None, 0.75, images, args.fmax, args.nsteps)
    else:
        if scan_ini is None or scan_fin is None:
            print("Error: Must set initial and final states structures if you don't provide a NEB path.")
            exit(0)
        atoms_ini = read(scan_ini)
        atoms_fin = read(scan_fin)
        run_pes_scan_plus_neb(pt_file, save_name, atoms_pair, atoms_ini, atoms_fin, 0.75, None, args.fmax, args.nsteps)
