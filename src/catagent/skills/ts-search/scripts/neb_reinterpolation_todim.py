"""Inspect, re-interpolate, or convert a reference NEB path into dimer inputs.

This script reads an ASE NEB ``.traj`` file or a VASP NEB directory containing
``00``, ``01``, ..., ``0x`` subdirectories.

Tasks (``--task``):

    inspection
        Print the reaction coordinate, relative energy and maximum
        perpendicular force of every image, then recommend a candidate TS
        using the reaction-coordinate jump and physical validity gates.
        No files are written.

    re-interpolation
        Use three image indices ``a1,a2,a3`` as the new IS, candidate TS and
        new FS, re-interpolate between them, and write only
        ``nebpath_<save_name>.extxyz``.

    todim
        Select a TS structure and write only ``POSCAR_<save_name>`` (initial
        TS guess) and ``MODECAR_<save_name>`` (initial eigenmode).  The
        ``MODECAR`` file can be supplied to an ASE dimer calculation via
        ``MinModeAtoms(atoms, control, eigenmodes=[mode])``.

TS selection for ``todim`` (``--ts_select``):

    recommend
        Reject images with ``RC > 1`` or too large a perpendicular force,
        locate the largest valid reaction-coordinate jump, and arbitrate the
        barrier inside that event window.  Falls back to ``spline`` when
        ``--ads_indices`` is absent or the reaction coordinate is unsupported.
        This is the default.

    spline
        Legacy VTST-style cubic-Hermite spline; take the highest extremum.

Output files:

    re-interpolation : nebpath_<save_name>.extxyz
    todim            : POSCAR_<save_name>, MODECAR_<save_name>

Examples:

    # Inspect a NEB trajectory (adsorbate atoms 27,28,29,30)
    python3 neb_reinterpolation_todim.py -i r6_neb.traj --task inspection \\
        --ads_indices "27,28,29,30"

    # Re-interpolate images 0 (IS), 5 (TS) and 9 (FS)
    python3 neb_reinterpolation_todim.py -i r6_neb.traj \\
        --task re-interpolation --image_indices "0,5,9" --save_name r6

    # Convert a VASP NEB directory into dimer inputs with the recommended TS
    python3 neb_reinterpolation_todim.py -i ./neb --task todim \\
        --ads_indices "36,37" --save_name ex3
"""

from ase import Atoms 
from ase.constraints import FixAtoms
from ase.neighborlist import NeighborList, natural_cutoffs
from ase.mep.neb import NEB 
from ase.io import read, write 
from ase.geometry import find_mic

from typing import List, Tuple, Dict, Any 
import numpy as np 
import argparse, os 

EPS = 1.0e-8
inspection_params = {
    # Reject TS candidates whose max perpendicular force exceeds this value (eV/A)
    "fmax_perp": 2.0,
    # Tolerance for the lower reaction-coordinate bound (RC >= -rc_tol). RC > 1 is always rejected.
    "rc_tol": 0.01,
    # Weight of the local barrier term in the TS score. Default: 2.0.
    "energy_weight": 2.0,
    # Cosine threshold used to flag a sharp path turn as distortion.
    "cos_cut": -0.3,
}

def mic_vector(a:Atoms, b:Atoms) -> np.ndarray:
    df = np.asarray(b.get_scaled_positions()) - np.asarray(a.get_scaled_positions())
    df -= np.round(df)
    return df @ np.asarray(a.get_cell())

def path_geometry(images: List[Atoms]) -> Dict[str, Any]:
    
    n = len(images)
    if n < 2:
        raise ValueError("a path needs at least 2 images")
    vectors = [mic_vector(images[i], images[i + 1]) for i in range(n - 1)]
    distances = np.array([float(np.linalg.norm(v)) for v in vectors], dtype=float)
    cosines = []
    for i in range(len(vectors) - 1):
        a = vectors[i].ravel()
        b = vectors[i + 1].ravel()
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < EPS or nb < EPS:
            # A zero-length segment makes the local tangent undefined.
            # Treat it as a fold; the stretch criterion also fires.
            cosines.append(-1.0)
        else:
            cosines.append(float(np.dot(a, b) / (na * nb)))
    cosines = np.array(cosines, dtype=float)
    energies = np.array([a.get_potential_energy() for a in images])
    return {
        "distances": distances, # 相邻image 之间的距离
        "cosines": cosines,     # i-1 → i 和 i → i+1 向量之间的cos 值，正常顺滑的路径应该接近于1
        "energies": energies    # 每个image 的能量
    }


def get_neb_forces(images:List[Atoms])->List[float]:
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

    result = []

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
        result.append(float(atom_fmax))
    return result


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
        d = np.linalg.norm(mic_vector(atoms0, atoms_list[i]))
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
    
# 根据初末态获取反应坐标。这里考虑的反应坐标只有两种类型。
# 1. 单一键长变化，这对应的是单个断键反应。例如 CO <-> C + O
# 2. 两个键的键长差的变化，这对应的是原子转移反应。例如 CO + CO <-> CO2 + C
def get_reaction_coordinates(ini:Atoms, fin:Atoms, ads_indices:List[int]) -> None|List[Tuple[int, int]]:
    if len(ini) != len(fin):
        return None 
    if not np.all(ini.get_atomic_numbers() == fin.get_atomic_numbers()):
        return None 
    ini_neighbor = dict()
    fin_neighbor = dict()
    nl_ini = NeighborList(cutoffs=natural_cutoffs(ini), self_interaction=False, bothways=True)
    nl_ini.update(ini)
    nl_fin = NeighborList(cutoffs=natural_cutoffs(fin), self_interaction=False, bothways=True)
    nl_fin.update(fin)

    n_bonds_ini = 0
    n_bonds_fin = 0
    for i in ads_indices:
        indices, offsets = nl_ini.get_neighbors(i)
        ini_neighbor[i] = [j for j in indices if j in ads_indices]
        n_bonds_ini += len(ini_neighbor[i])

        indices, offsets = nl_fin.get_neighbors(i)
        fin_neighbor[i] = [j for j in indices if j in ads_indices]
        n_bonds_fin += len(fin_neighbor[i])

    if abs(n_bonds_ini - n_bonds_fin) == 2: # 发生了单个断键反应
        one_bond_change = []
        for i in ads_indices:
            bond_change = len(ini_neighbor[i]) - len(fin_neighbor[i])
            if abs(bond_change) == 1:
                one_bond_change.append((i, bond_change))
        if len(one_bond_change) != 2:
            return None
        if one_bond_change[0][1] != one_bond_change[1][1]:
            return None 
        return [(one_bond_change[0][0], one_bond_change[1][0])]
    elif n_bonds_ini == n_bonds_fin: 
        #键的总数目没有变，发生了基团转移反应
        #一根键断裂一根键生成
        result = set()
        for i in ads_indices:
            i_neighbor_ini = np.sort(np.array(ini_neighbor[i]))
            i_neighbor_fin = np.sort(np.array(fin_neighbor[i]))
            if np.all(i_neighbor_ini == i_neighbor_fin): #键没有变化
                continue
            n_i_ini = len(i_neighbor_ini)
            n_i_fin = len(i_neighbor_fin)

            if n_i_ini != n_i_fin: # 邻居的数目发生了变化
                if abs(n_i_ini - n_i_fin) != 1: 
                    return None # 邻居数发生了变化，但是变化不是1，
                if n_i_ini > n_i_fin:
                    changed_index = np.setdiff1d(i_neighbor_ini, i_neighbor_fin)
                else:
                    changed_index = np.setdiff1d(i_neighbor_fin, i_neighbor_ini)
                if len(changed_index) != 1:
                    return None 
                result.add(tuple(sorted((int(changed_index[0]), i))))
            else: # 邻居数目没有改变。例如单原子转移 CH + O <-> C + OH中的H
                changed_index_1 = np.setdiff1d(i_neighbor_ini, i_neighbor_fin)
                changed_index_2 = np.setdiff1d(i_neighbor_fin, i_neighbor_ini)
                if len(changed_index_1) != 1 or len(changed_index_2) != 1:
                    return None 
                result.add(tuple(sorted((int(changed_index_1[0]), i))))
                result.add(tuple(sorted((int(changed_index_2[0]), i))))
        
        if len(result) != 2:
            return None 
        else:
            return list(result)      
    else:
        return None # 无法确定反应坐标

# 这里假设第0个元素是初态，最后一个元素是末态
def calc_reaction_coordinates(atoms_list:List[Atoms], coord:List[Tuple[int, int]]):
    if len(coord) == 1:
        i1 = coord[0][0]
        i2 = coord[0][1]
        result = np.array([atoms.get_distance(i1, i2, mic=True) for atoms in atoms_list])
    elif len(coord) == 2:
        i1 = coord[0][0]
        i2 = coord[0][1] 
        i3 = coord[1][0]
        i4 = coord[1][1]
        result = np.array([
            (atoms.get_distance(i1, i2, mic=True) - atoms.get_distance(i3, i4, mic=True))
            for atoms in atoms_list
        ])
    else:
        raise ValueError("Only support two kinds of reaction coordinates: bond length and difference between two bond lengthes.")
    return (result - result[0])/(result[-1] - result[0])


def analyze_ts_candidates(images: List[Atoms],
                          reac_coord: np.ndarray,
                          neb_forces: np.ndarray,
                          energies: np.ndarray,
                          fmax_perp: float = 2.0,
                          rc_tol: float = 1.0e-2,
                          energy_weight: float = 2.0,
                          cos_cut: float = -0.3) -> Dict[str, Any]:
    '''
    Quantitatively choose a candidate TS image from a NEB path.

    The selection is deliberately split into two stages:

    1. Reaction event (structure change).  A reaction is identified by an
       abrupt increase of the reaction coordinate, not by energy alone.
       Only images that pass the physical validity gates are eligible:

           -rc_tol <= RC <= 1                  (RC > 1 means the path overshot
                                             the product and is never a valid TS)
           Fperp <= fmax_perp               (a grossly unrelaxed image is not
                                             a useful TS candidate)

    2. Barrier arbitration.  Around the image with the largest valid RC jump,
       the image (and its two neighbours) with the best score is chosen:

           score = dRC / dRC_uniform + energy_weight * local_barrier

       where dRC_uniform = 1/(N-1) is the step of an ideal uniformly spaced
       path and local_barrier is the positive energy excess over the mean of
       the two neighbouring images, normalised by the path energy span.
       This keeps the RC discontinuity as the primary criterion while using
       energy only to pick the actual barrier top inside the event window.

    Returns a dictionary with per-image arrays and the recommendation.
    '''
    n = len(images)
    rc = np.asarray(reac_coord, dtype=float)
    e = np.asarray(energies, dtype=float)
    f = np.asarray(neb_forces, dtype=float)

    geometry = path_geometry(images)
    cosines = np.asarray(geometry['cosines'], dtype=float)

    interior = np.zeros(n, dtype=bool)
    if n > 2:
        interior[1:-1] = True

    rc_ok = (rc >= -rc_tol) & (rc <= 1.0 + EPS)
    force_ok = f <= fmax_perp
    valid = interior & rc_ok & force_ok

    # RC increment entering each image (image i-1 -> i).
    d_rc = np.zeros(n, dtype=float)
    d_rc[1:] = np.diff(rc)
    rise = np.clip(d_rc, 0.0, None)

    d_rc_uniform = 1.0 / max(n - 1, 1)
    jump_score = rise / max(d_rc_uniform, EPS)

    e_span = max(float(e.max() - e.min()), EPS)
    local_barrier = np.zeros(n, dtype=float)
    for i in range(1, n - 1):
        neighbour_mean = 0.5 * (e[i - 1] + e[i + 1])
        local_barrier[i] = max(0.0, (e[i] - neighbour_mean) / e_span)
    score = jump_score + energy_weight * local_barrier

    # Path-distortion diagnostics.  cosines[k] is the turn at image k+1.
    distorted = ~rc_ok
    for i in range(1, n - 1):
        if (i - 1) < len(cosines) and cosines[i - 1] < cos_cut:
            distorted[i] = True

    backtrack_tol = 0.05
    rc_overshoot = [int(i) for i in range(n) if rc[i] > 1.0 + EPS]
    rc_undershoot = [int(i) for i in range(n) if rc[i] < -rc_tol]
    rc_backtrack = [int(i) for i in range(1, n) if d_rc[i] < -backtrack_tol]
    sharp_turns = [int(k + 1) for k, c in enumerate(cosines) if c < cos_cut]
    path_distorted = bool(rc_overshoot or rc_undershoot or rc_backtrack or sharp_turns)

    result: Dict[str, Any] = {
        'n_images': n,
        'rc': rc,
        'energy': e,
        'force': f,
        'd_rc': d_rc,
        'rise': rise,
        'jump_score': jump_score,
        'local_barrier': local_barrier,
        'score': score,
        'valid': valid,
        'distorted': distorted,
        'd_rc_uniform': d_rc_uniform,
        'energy_weight': energy_weight,
        'path_distorted': path_distorted,
        'rc_overshoot': rc_overshoot,
        'rc_undershoot': rc_undershoot,
        'rc_backtrack': rc_backtrack,
        'sharp_turns': sharp_turns,
        'best': None,
        'event': None,
        'rejected_rise': None,
        'energy_peak': None,
        'notes': [],
    }

    if n < 3 or not np.any(valid):
        result['notes'].append(
            "no interior image passes the validity gates "
            f"(0 <= RC <= 1 and Fperp <= {fmax_perp:.3f}).")
        return result

    max_valid_rise = float(rise[valid].max())
    if max_valid_rise <= 0.0:
        # No bond-change event can be identified; fall back to the barrier.
        best = int(np.argmax(np.where(valid, e, -np.inf)))
        event = best
        result['notes'].append(
            "no positive reaction-coordinate change is found; "
            "falling back to the highest valid energy image.")
    else:
        event = int(np.argmax(np.where(valid, rise, -np.inf)))
        lo = max(1, event - 1)
        hi = min(n - 2, event + 1)
        window = np.arange(lo, hi + 1)
        window = window[valid[lo:hi + 1]]
        best = int(window[np.argmax(score[window])])

    result['best'] = best
    result['event'] = event

    # Strongest RC jump into an image rejected by the validity gates.
    invalid = interior & ~valid
    if np.any(invalid):
        j = int(np.argmax(np.where(invalid, rise, -np.inf)))
        if rise[j] > 0.0:
            result['rejected_rise'] = (j, float(rise[j]))

    # Highest-energy interior image (used to explain why energy alone is unsafe).
    interior_idx = np.arange(1, n - 1)
    peak = int(interior_idx[np.argmax(e[interior_idx])])
    result['energy_peak'] = peak

    notes = result['notes']
    if best != event:
        notes.append(
            f"the largest valid RC jump enters image {event} "
            f"(dRC={d_rc[event]:+.3f}), but image {best} wins the local "
            "barrier arbitration.")
    if result['rejected_rise'] is not None:
        j, dr = result['rejected_rise']
        if j != best:
            why = []
            if not rc_ok[j]:
                why.append(f"RC={rc[j]:.3f} outside [0, 1]")
            if not force_ok[j]:
                why.append(f"Fperp={f[j]:.3f} > {fmax_perp:.3f}")
            notes.append(
                f"the jump into image {j} (dRC={dr:+.3f}) is rejected: "
                + ", ".join(why) + ".")
    if peak != best:
        if not valid[peak]:
            why = []
            if not rc_ok[peak]:
                why.append(f"RC={rc[peak]:.3f}")
            if not force_ok[peak]:
                why.append(f"Fperp={f[peak]:.3f}")
            notes.append(
                f"image {peak} has the highest energy (E={e[peak]:.3f} eV) "
                "but is not a valid TS candidate (" + ", ".join(why) + ").")
        else:
            notes.append(
                f"image {peak} has the highest energy (E={e[peak]:.3f} eV) "
                f"but its RC jump is only dRC={d_rc[peak]:+.3f}; energy alone "
                "is not used as the selection criterion.")
    if path_distorted:
        detail = []
        if rc_overshoot:
            detail.append("RC>1 at images " + ",".join(map(str, rc_overshoot)))
        if rc_undershoot:
            detail.append("RC<0 at images " + ",".join(map(str, rc_undershoot)))
        if rc_backtrack:
            detail.append("RC backtracks at image " + ",".join(map(str, rc_backtrack)))
        if sharp_turns:
            detail.append("sharp turns at images " + ",".join(map(str, sharp_turns)))
        notes.append("path distortion detected: " + "; ".join(detail) + ".")
    return result


def print_ts_recommendation(result: Dict[str, Any]) -> None:
    '''Print the candidate-TS recommendation produced by analyze_ts_candidates.'''
    print()
    print("Candidate TS recommendation")
    print("---------------------------")
    best = result['best']
    if best is None:
        print("  none")
        for note in result['notes']:
            print(f"  note: {note}")
        return

    rc = result['rc']
    e = result['energy']
    f = result['force']
    d_rc = result['d_rc']
    i = int(best)
    print(f"  image index        : {i}")
    print(f"  reaction coordinate: {rc[i]:.3f}")
    print(f"  RC step            : {d_rc[i]:+.3f}  "
          f"({result['jump_score'][i]:.1f} x uniform step "
          f"{result['d_rc_uniform']:.3f})")
    print(f"  relative energy    : {e[i]:.3f} eV")
    print(f"  local barrier      : {e[i] - 0.5 * (e[i - 1] + e[i + 1]):+.3f} eV "
          "above the neighbour mean")
    print(f"  max perp. force    : {f[i]:.3f}")
    print(f"  TS score           : {result['score'][i]:.3f}  "
          f"(jump {result['jump_score'][i]:.3f} + "
          f"{result['energy_weight']:.1f} x barrier "
          f"{result['local_barrier'][i]:.3f})")
    for note in result['notes']:
        print(f"  note: {note}")


def re_interpolation(atoms1:Atoms, 
                     atoms2:Atoms, 
                     atoms3:Atoms, 
                     spacing:float = 0.5) -> List[Atoms]:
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

    d1 = np.linalg.norm(mic_vector(atoms1, atoms2))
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

    d2 = np.linalg.norm(mic_vector(atoms2, atoms3))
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


def load_neb_paths(input: str) -> List[List[Atoms]]:
    '''
    Load all NEB relaxation frames from an ASE ``.traj`` file or a VASP NEB
    directory containing ``00``, ``01``, ..., ``0x`` subdirectories.

    Each element of the returned list is one complete path (one NEB
    relaxation step).  The historical block-selection behaviour of this
    script is preserved so that existing ``inspect`` results do not change.
    '''
    neb_pathes_list: List[List[Atoms]] = []

    if input.endswith('.traj') and os.path.isfile(input):
        traj = read(input, index=':')
        n_frames_tot = len(traj)

        nimage = get_the_number_of_images(traj)
        if nimage == -1:
            raise RuntimeError("Cannot determine the number of images from the traj.")

        for i in range(0, len(traj), nimage):
            if i + nimage >= n_frames_tot:
                break
            neb_pathes_list.append(traj[i:(i + nimage)])

    elif os.path.isdir(input):
        nums = []
        for f in os.listdir(input):
            if '0' in f:
                try:
                    nums.append(int(f))
                except ValueError:
                    continue
        nums = np.sort(nums)
        if len(nums) == 0 or nums[0] != 0:
            raise RuntimeError("00 dir does not exist.")
        if not np.all(np.diff(nums) == 1):
            raise RuntimeError("The 0x dirs should from a continuous sequence.")
        nimage = len(nums)

        traj = []
        nframe = 100000000
        for i in range(1, nimage - 1):
            outcar = f"0{i}/OUTCAR" if i < 10 else f"{i}/OUTCAR"
            outcar = os.path.join(input, outcar)
            if not os.path.isfile(outcar):
                raise FileNotFoundError(f"OUTCAR {outcar} does not exist.")
            traj.append(read(outcar, index=':'))
            nframe = min(nframe, len(traj[-1]))

        ini_outcar = os.path.join(input, "00/OUTCAR")
        if not os.path.isfile(ini_outcar):
            raise FileNotFoundError(f"{ini_outcar} does not exist.")
        ini_atoms = read(ini_outcar)

        fin_outcar = os.path.join(
            input, f"0{nums[-1]}/OUTCAR" if nums[-1] < 10 else f"{nums[-1]}/OUTCAR")
        if not os.path.isfile(fin_outcar):
            raise FileNotFoundError(f"{fin_outcar} does not exist.")
        fin_atoms = read(fin_outcar)

        for i in range(nframe):
            row = [ini_atoms]
            row.extend([p[i] for p in traj])
            row.append(fin_atoms)
            neb_pathes_list.append(row)

    else:
        raise FileNotFoundError(f"{input} is neither a .traj file nor a directory.")

    if not neb_pathes_list:
        raise RuntimeError("No complete NEB frame could be read.")
    return neb_pathes_list


def inspect_path(refer_neb_path: List[Atoms],
                 ads_indices: List[int],
                 fmax_perp: float = 2.0,
                 rc_tol: float = 1.0e-2,
                 energy_weight: float = 2.0,
                 cos_cut: float = -0.3
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    '''
    Compute RC, relative energy, max perpendicular force and the quantitative
    candidate-TS recommendation for one NEB path.
    '''
    coord = get_reaction_coordinates(
        refer_neb_path[0], refer_neb_path[-1], ads_indices)
    if coord is None:
        raise ValueError(
            "Cannot determine reaction coordinate. Only support single bond "
            "formation or dissociation reaction, and atomic group transition "
            "reaction.")

    neb_forces = [np.max(np.abs(refer_neb_path[0].get_forces()))]
    neb_forces.extend(get_neb_forces(refer_neb_path))
    neb_forces.append(np.max(np.abs(refer_neb_path[-1].get_forces())))
    neb_forces = np.asarray(neb_forces, dtype=float)

    reac_coord = calc_reaction_coordinates(refer_neb_path, coord)
    energy = np.array([item.get_potential_energy() for item in refer_neb_path])
    energy = energy - energy[0]

    ts_result = analyze_ts_candidates(
        refer_neb_path, reac_coord, neb_forces, energy,
        fmax_perp=fmax_perp, rc_tol=rc_tol,
        energy_weight=energy_weight, cos_cut=cos_cut)
    return reac_coord, energy, neb_forces, ts_result

# ---------------------------------------------------------------------------
# Path geometry helpers for spline selection and eigenmode construction
# ---------------------------------------------------------------------------
def path_vectors(images: List[Atoms]) -> List[np.ndarray]:
    return [mic_vector(images[i], images[i + 1])
            for i in range(len(images) - 1)]


def relative_energies(images: List[Atoms]) -> np.ndarray:
    energies = np.array([a.get_potential_energy() for a in images], dtype=float)
    return energies - energies[0]


def tangential_projections(images: List[Atoms],
                           energies: np.ndarray) -> np.ndarray | None:
    '''Signed force projections on the path tangent, as in neb2dim.py.'''
    n = len(images)
    try:
        forces = [a.get_forces() for a in images]
    except Exception:
        return None
    vectors = path_vectors(images)
    projections = np.zeros(n, dtype=float)

    for i in range(1, n - 1):
        d_prev, d_next = vectors[i - 1], vectors[i]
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
        projections[i] = float(np.vdot(forces[i].ravel(), tangent.ravel()))

    for i, segment in ((0, vectors[0]), (n - 1, vectors[-1])):
        norm = np.linalg.norm(segment)
        if norm > 0:
            projections[i] = float(
                np.vdot(forces[i].ravel(), (segment / norm).ravel()))
    return projections


def path_positions(images: List[Atoms]) -> np.ndarray:
    distances = np.array([np.linalg.norm(v) for v in path_vectors(images)],
                         dtype=float)
    return np.cumsum(np.r_[0.0, distances])


def spline_extrema(positions: np.ndarray,
                   energies: np.ndarray,
                   projections: np.ndarray) -> List[Tuple[float, float]]:
    '''Extrema of the cubic-Hermite spline through the path.'''
    extrema = []
    for i in range(len(positions) - 1):
        dr = positions[i + 1] - positions[i]
        if dr <= EPS:
            continue
        f1 = projections[i] * dr
        f2 = projections[i + 1] * dr
        u1, u2 = energies[i], energies[i + 1]
        fs = f1 + f2
        ud = u2 - u1
        a = u1
        b = -f1
        c = 3.0 * ud + f1 + fs
        d = -2.0 * ud - fs
        disc = c * c - 3.0 * b * d
        if disc < 0.0:
            continue
        roots = []
        if d == 0.0 and c != 0.0:
            roots.append(-(b / (2.0 * c)))
        elif d != 0.0:
            roots.append(-(c + np.sqrt(disc)) / (3.0 * d))
            roots.append(-(c - np.sqrt(disc)) / (3.0 * d))
        for f in roots:
            if 0.0 <= f <= 1.0:
                extrema.append((i + f, d * f ** 3 + c * f ** 2 + b * f + a))
    extrema.sort(key=lambda item: item[0])
    return extrema


def interpolate_structure(structure_a: Atoms,
                          structure_b: Atoms,
                          fraction: float) -> Atoms:
    if fraction <= 0.0:
        return structure_a.copy()
    if fraction >= 1.0:
        return structure_b.copy()
    move = find_mic(structure_b.get_positions() - structure_a.get_positions(),
                    structure_a.cell, structure_a.pbc)[0]
    atoms = structure_a.copy()
    atoms.set_positions(structure_a.get_positions() + fraction * move)
    atoms.calc = None
    return atoms


def normalized_difference(structure_a: Atoms,
                          structure_b: Atoms) -> np.ndarray | None:
    diff = find_mic(structure_a.get_positions() - structure_b.get_positions(),
                    structure_a.cell, structure_a.pbc)[0]
    norm = np.linalg.norm(diff)
    if norm < EPS:
        return None
    return diff / norm


def build_mode(images: List[Atoms], index: int, fraction: float) -> np.ndarray:
    '''Build a MODECAR-like eigenmode from the image pairs around the TS.'''
    n = len(images)
    if n < 2:
        raise ValueError("Need at least two images to build an eigenmode.")
    index = max(0, min(index, n - 1))

    prev = max(0, index - 1)
    nxt = min(n - 1, index + 1)
    nxt2 = min(n - 1, index + 2)

    outer = normalized_difference(images[prev], images[nxt])
    inner = normalized_difference(images[index], images[nxt2])

    if outer is None and inner is None:
        raise RuntimeError("Zero path displacement; cannot build an eigenmode.")
    if outer is None:
        mode = inner
    elif inner is None:
        mode = outer
    else:
        mode = outer * (1.0 - fraction) + inner * fraction
    norm = np.linalg.norm(mode)
    if norm < EPS:
        raise RuntimeError("Degenerate eigenmode.")
    return mode / norm


def allowed_atoms(atoms: Atoms) -> set:
    '''Atoms allowed to contribute to the mode: all except FixAtoms.'''
    keep = set(range(len(atoms)))
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            keep -= set(constraint.get_indices().tolist())
    return keep


def apply_mask(mode: np.ndarray, keep: set, natoms: int) -> np.ndarray:
    masked = np.array(mode, dtype=float, copy=True)
    for i in range(natoms):
        if i not in keep:
            masked[i] = 0.0
    norm = np.linalg.norm(masked)
    if norm < EPS:
        raise RuntimeError("All eigenmode components were masked out.")
    return masked / norm


def write_mode(path: str, mode: np.ndarray) -> None:
    with open(path, "w") as fh:
        for row in mode:
            fh.write("%20.10E %20.10E %20.10E \n"
                     % (row[0], row[1], row[2]))


def select_ts_position(images: List[Atoms],
                       selection: str,
                       ads_indices: List[int] | None):
    '''Return (image index, fraction, info) for the dimer guess.'''
    energies = relative_energies(images)

    if selection == "recommend":
        if ads_indices is not None:
            try:
                _, _, _, result = inspect_path(
                    images, ads_indices, **inspection_params)
            except ValueError:
                result = None
            if result is not None and result["best"] is not None:
                index = int(result["best"])
                return index, 0.0, {"method": "recommend"}
        print("WARNING: 'recommend' needs --ads_indices and a supported "
              "reaction coordinate; falling back to 'spline'.")

    projections = tangential_projections(images, energies)
    if projections is None:
        index = int(np.argmax(energies))
        return index, 0.0, {"method": "energy_fallback"}

    positions = path_positions(images)
    extrema = spline_extrema(positions, energies, projections)
    if extrema:
        position, _ = max(extrema, key=lambda item: item[1])
        index = int(np.floor(position))
        return index, position - index, {"method": "spline"}

    index = int(np.argmax(energies))
    return index, 0.0, {"method": "energy_fallback"}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    tasktype_help = '''Task type, inspect the NEB results, re-interpolation or convert NEB results to dimer inputs:
- inspection: Inspect NEB calculation results, detect if there are distortion in the reference NEB path. Recommend a possible TS structure on the neb path for re-interpolation.
- re-interpolation: Given 3 image indices on the reference NEB path, use them as new IS, candidate TS and new FS, make interpolation between them and generate a new NEB path (a .extxyz file).
- todim: Convert NEB results to dimer inputs, generating POSCAR_<save_name> (initial guess TS structure) and MODECAR_<save_name> (initial eigenmode). <save_name> is set by option --save_name.
'''
    parser = argparse.ArgumentParser(
        description="Make inspect a reference NEB path, make interpolation between newly select IS, TS and FS, or convert NEB results to inputs of dimer method.")
    parser.add_argument("-i",
                        "--input",
                        required=True,
                        type=str,
                        help="Path to an ase NEB traj file, or path to a VASP NEB calculation dir, in which contains 00, 01, ..., 0x subdirs.")
    parser.add_argument("-r",
                        "--refer",
                        type=int,
                        default=-1,
                        help="The index of NEB frame taken as reference. This index is the actual NEB relaxation step, not the frame index in a traj file. Use the last frame by default.")
    parser.add_argument("--task",
                        choices=("inspection", "re-interpolation", "todim"),
                        default="inspection",
                        help=tasktype_help)
    parser.add_argument("--ads_indices",
                        required=False,
                        type=str,
                        help="The atomic indices of adsorbate atoms, separated by comma. If this option is set, reaction coordinate is calculated. Only support two types reaction: single bond formation or breaking (e.g. CH4 <-> CH3 + H) and atomic group transfer (e.g. CO2 + C <-> CO + CO).")
    parser.add_argument("--ts_select",
                        choices=("spline", "recommend"),
                        help="Only valid if task == 'todim'. Set how TS structure is generated from NEB path. 'spline' is the legacy VTST method, make spline interpolation between NEB images and use the higgest point as TS, which will cause problem if NEB path is distorted. 'recommend' will use physical criterion to select the TS structure on the reference NEB path, if --ads_indices is not set or the reaction coordinate is unsupported, fallback to 'spline'. Default: 'recommend'. ")
    parser.add_argument("--save_name",
                        required=False,
                        type=str,
                        help="Suffix of output files, the generated files will be have names such as nebpath_<save_name>.extxyz, POSCAR_<save_name>, MODECAR_<save_name>. Only valid when task == 're-interpolation' or 'todim'.")
    parser.add_argument("--image_indices",
                        required=False,
                        type=str,
                        help="Three integers separated by comma, 'a1,a2,a3'. 'a1' the index of image which will be used as new IS, 'a2' is the image index of candidate TS, 'a3' is the index of new FS. Only valid when task == 're-interpolation'. ")
    parser.add_argument("--spacing",
                        required=False,
                        type=float,
                        default=0.5,
                        help="The spacing between two adjacent images when perform neb interpolation. Only valid when task == 're-interpolation'.")

    args = parser.parse_args(argv)

    ads_indices = None
    if args.ads_indices:
        ads_indices = [int(x) for x in args.ads_indices.replace(" ", "").split(",")
                       if x != ""]

    try:
        neb_pathes_list = load_neb_paths(args.input)
        neb_frames = len(neb_pathes_list)

        refer_index = args.refer
        if refer_index < 0:
            refer_index += neb_frames
        if not 0 <= refer_index < neb_frames:
            print(f"ERROR: There are {neb_frames} NEB frames, only allow "
                  f"index 0~{neb_frames - 1}.")
            return 1
        refer_neb_path = neb_pathes_list[refer_index]

        if args.task == "inspection":
            if ads_indices is None:
                print("ERROR: --ads_indices is required for task "
                      "'inspection'.")
                return 1
            reac_coord, energy, neb_forces, ts_result = inspect_path(
                refer_neb_path, ads_indices, **inspection_params)
            print(f"{neb_frames} NEB frames.\n")
            print("|image index|reaction coordinate|energy|max perpendicular force|")
            print("|---|---|---|---|")
            for i in range(len(energy)):
                print("|%d|%.3f|%.3f|%.3f|"
                      % (i, reac_coord[i], energy[i], neb_forces[i]))
            print_ts_recommendation(ts_result)

        elif args.task == "re-interpolation":
            if args.save_name is None:
                args.save_name = "reinterp"
            if args.image_indices is None:
                print("ERROR: --image_indices is required for task "
                      "'re-interpolation'.")
                return 1
            image_indices = [int(x) for x in
                             args.image_indices.replace(" ", "").split(",")
                             if x != ""]
            if len(image_indices) != 3:
                print("ERROR: --image_indices needs exactly three integers, "
                      "e.g. '0,5,9'.")
                return 1
            a1, a2, a3 = image_indices
            n = len(refer_neb_path)
            if not 0 <= a1 < a2 < a3 < n:
                print(f"ERROR: --image_indices must satisfy "
                      f"0 <= a1 < a2 < a3 < {n}; got {a1},{a2},{a3}.")
                return 1
            result = re_interpolation(
                refer_neb_path[a1], refer_neb_path[a2], refer_neb_path[a3],
                args.spacing)
            output = f"nebpath_{args.save_name}.extxyz"
            write(output, result, format="extxyz")
            print(f"NEB path written to {output}.")

        elif args.task == "todim":
            if args.save_name is None:
                args.save_name = "dim"
            selection = args.ts_select or "recommend"
            index, fraction, info = select_ts_position(
                refer_neb_path, selection, ads_indices)
            n = len(refer_neb_path)
            index = max(0, min(index, n - 2))
            fraction = max(0.0, min(float(fraction), 1.0))

            guess = interpolate_structure(
                refer_neb_path[index], refer_neb_path[index + 1], fraction)
            mode = build_mode(refer_neb_path, index, fraction)
            keep = allowed_atoms(refer_neb_path[index])
            mode = apply_mask(mode, keep, len(guess))

            poscar = f"POSCAR_{args.save_name}"
            modecar = f"MODECAR_{args.save_name}"
            write(poscar, guess, format="vasp", direct=True)
            write_mode(modecar, mode)
            print(f"Selected TS: {info['method']}, image {index} "
                  f"(fraction {fraction:.3f}).")
            print(f"Dimer inputs written to {poscar} and {modecar}.")

    except (ValueError, RuntimeError, IndexError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
