'''
Check the trajectory of structure relaxation, see if adsorbate detached from the surface, dissociated or combined. Check the trajectory of NEB, check if the neb path distorted during relaxation. If the trajectory contains such abnormal frames, this script generates a json reporting the location of these frames, otherwise print a "trajectory is normal" message, no json is written.

For structure relaxation, the layout of json is:
```json
{
  "detaching": [
    {
      "persistent": true,
      "starting_index": 15,
      "steps_span": 52
    },
    ...
  ],
  "connection_change": [
  ]
}
```
"detaching" field contains all the adsorbate detaching frames, "connection_change" field contains the frames in which adsorbate dissociated or combined (the connection matrix changed). Each item has three fields:
- persistent: If this abnormal structure persists in the trajectory.
- starting_index: From which step the abnormal structure starts to appear.
- steps_span: The number of steps in which abnormal structure persists. If "persistent" is false, this value is null.

For NEB, the json layout is
```json
[
  {
    "pdi": 17.378485076049394,
    "persistent": true,
    "starting_index": 8,
    "steps_span": 142
  },
  ...
]
```
"pdi" is path distortion index, describes the severity of neb path distortion.

Usage:
# Check the relaxation trajectory
python3 check_traj.py -i ini_opt.traj --json ini.json opt --ads_indices "27,28" 

# Check the NEB trajectory
python3 check_traj.py -i r13_neb.traj --json r13.json neb
'''

from ase.io import read
from ase import Atoms
from ase.neighborlist import NeighborList, natural_cutoffs
from typing import List, Dict, Any
import argparse, json
import numpy as np 

EPS = 1.0e-6
CRITERIA: Dict[str, Dict[str, Any]] = {
    "stretch": {
        "threshold": 0.90,
        "unit": "max |ln(d/d0)|",
        "description": "largest relative image spacing change vs initial path",
    },
    "contrast": {
        "threshold": 0.50,
        "unit": "excess of dmax/dmin over initial",
        "description": "spacing non-uniformity relative to initial path",
    },
    "fold": {
        "threshold": 0.50,
        "unit": "drop of min cos(theta) vs initial",
        "description": "local tangent reversal (path folding)",
    },
    "arc": {
        "threshold": 0.50,
        "unit": "L/L0 - 1",
        "description": "total path-length inflation",
    },
    "progress": {
        "threshold": 0.10,
        "unit": "increase of arc-position deviation",
        "description": "image pile-up / sliding relative to uniform arc positions",
    },
}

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


def calc_score(ref:dict, geo:dict):
    '''
    Compare the features of a NEB path with a reference. The first frame of NEB is usually chosen as ref.
    '''
    # 1. 比较相邻image之间的距离变化
    n = len(ref["distances"])
    if n != len(geo["distances"]):
        raise ValueError("The length of distances are not the same in ref and geo.")
    
    # 如果优化后的NEB路径表现正常，geo的images之间的间距应该跟原来差不多。
    # 如果路径发生扭曲，距离可能增大或变小。
    log_ratio = np.log(geo["distances"]/(ref["distances"] + EPS))
    stretch = np.max(np.abs(log_ratio))

    a0 = np.max(ref["distances"]) / (np.min(ref["distances"]) + EPS)
    a1 = np.max(geo["distances"]) / (np.min(geo["distances"]) + EPS)
    a = a1 / a0 - 1.0 # 最长间距跟最小间距之间的比值，在优化前后的变化

    # image 之间间距的总和变化了多少
    d0_tot = np.sum(ref["distances"])
    d1_tot = np.sum(geo["distances"])
    arc_excess = max(0, d1_tot/d0_tot - 1.0)

    # image 之间的间距相对于均匀分布的偏离
    p = np.linspace(0, 1, n+1)
    p0 = np.cumsum(np.hstack((0.0, ref["distances"])))/d0_tot - p
    p0 = np.max(np.abs(p0))
    p1 = np.cumsum(np.hstack((0.0, geo["distances"])))/d1_tot - p
    p1 = np.max(np.abs(p1))
    p_score = max(0, p1 - p0)

    c0 = np.min(ref["cosines"])
    c1 = np.min(geo["cosines"])
    fold_drop = max(0, c0 - c1) # c0接近于1，当路径发生弯折时，c1会小于1。

    return {
        "stretch": float(stretch / CRITERIA["stretch"]["threshold"]),
        "contrast": float(a / CRITERIA["contrast"]["threshold"]),
        "fold": float(fold_drop / CRITERIA["fold"]["threshold"]),
        "arc": float(arc_excess / CRITERIA["arc"]["threshold"]),
        "progress": float(p_score / CRITERIA["progress"]["threshold"]),
    }

parser = argparse.ArgumentParser(description="Check the trajectory of structure relaxation and NEB.")

parser.add_argument("-i", 
                    "--input", 
                    type=str, 
                    required=True, 
                    help="The path to a traj file.")
parser.add_argument("--json", 
                    type=str,
                    required=True,
                    help="The json file to save the analysis result. If the trajectory is normal, this file won't be written, a message is printed instead.")

subparsers = parser.add_subparsers(dest='task', help='Task type, structure relaxation or NEB.')

opt_parser = subparsers.add_parser('opt', help='Structure relaxation')

opt_parser.add_argument("--ads_indices",
                        type=str,
                        required=True,
                        help="The atomic indices of adsorbate atoms, separated by comma, e.g., '11,12,13'.")

opt_parser.add_argument("--dz_threshold",
                        type=float,
                        default=1.0,
                        help="The change threshold of z-coordinate of the adsorbate center. If exceeds this threshold during structure relaxation, we think the adsorbate has detached from the surface. Recommend 1.0.")

opt_parser.add_argument("-w", 
                    "--window",
                    type=int, 
                    required=False, 
                    default = 5,
                    help="If the adsorbate detached, dissociated or combined keeps in '--window' steps, we take this as a real abnormal structure.")

neb_parser = subparsers.add_parser('neb', help='NEB')
neb_parser.add_argument("-w", 
                    "--window",
                    type=int, 
                    required=False, 
                    default = 5,
                    help="If the distortion keeps in '--window' steps, we take this as a real distortion. Otherwise this is a transient distortion (the path distorts shortly, but recovers after several steps).")

args = parser.parse_args()
traj = read(args.input, index=':')
if args.task == 'opt':
    ads_indices = args.ads_indices.replace(' ', '')
    ads_indices = list(map(int, ads_indices.split(',')))
    dz_threshold = args.dz_threshold
    win = args.window

    center0_z = np.mean(traj[0].positions[ads_indices, 2])

    neighbor0 = dict()
    nl = NeighborList(cutoffs=natural_cutoffs(traj[0]), self_interaction=False, bothways=True)
    nl.update(traj[0])
    for i in ads_indices:
        idx, offset = nl.get_neighbors(i)
        neighbor0[i] = np.sort([j for j in idx if j in ads_indices])

    center_z_list = [center0_z]
    neighbor_changed_flag = [False]
    for i in range(1, len(traj)):
        center_z_list.append(np.mean(traj[i].positions[ads_indices, 2]))
        nl.update(traj[i])
        for k in ads_indices:
            idx, offset = nl.get_neighbors(k)
            if not np.all(neighbor0[k] == np.sort([j for j in idx if j in ads_indices])):
                neighbor_changed_flag.append(True)
                break
        else:
            neighbor_changed_flag.append(False)
            
    center_z_list = np.array(center_z_list)
    center_z_change = (center_z_list - center_z_list[0]) > dz_threshold

    n = len(center_z_change)

    zchange_log = [] 
    i = 0
    while i < n - win:
        if center_z_change[i]:
            if not np.all(center_z_change[i:(i+win)]):
                zchange_log.append((False, i, None))
                i += 1
            else:
                j = i + 1
                while j < n and center_z_change[j]:
                    j += 1
                zchange_log.append((True, i, j-i))
                i = j
        else:
            i += 1
        

    neighbor_changed_flag = np.array(neighbor_changed_flag, dtype=bool)
    neigh_log = []
    i = 0
    while i < n - win:
        if neighbor_changed_flag[i]:
            if not np.all(neighbor_changed_flag[i:(i+win)]):
                neigh_log.append((False, i, None))
                i += 1
            else:
                j = i + 1
                while j < n and neighbor_changed_flag[j]:
                    j += 1
                neigh_log.append((True, i, j-i))
                i = j
        else:
            i += 1
        

    output = dict()
    output["detaching"] = []
    for flag, idx, n in zchange_log:
        output["detaching"].append({"persistent": flag, "starting_index":idx, "steps_span": n})
    output["connection_change"] = []
    for flag, idx, n in neigh_log:
        output["connection_change"].append({"persistent": flag, "starting_index":idx, "steps_span": n})

    if len( output["detaching"] ) == 0 and len(output["connection_change"]) == 0:
        print("The trajectory is normal, no json file is written.")
        exit(0)
    with open(args.json, mode='w') as f:
        print(f"The information of relaxation trajectory analysis is written to {args.json}")
        json.dump(output, f, indent=2)
else:
    win = args.window

    n_frames_tot = len(traj)
    nimage = get_the_number_of_images(traj)

    if nimage == -1:
        print("ERROR: Cannot determine the number of images from the traj.")
        exit(1)
    
    neb_pathes_list = []
    for i in range(0, n_frames_tot, nimage):
        if i+nimage >= n_frames_tot:
            break 
        neb_pathes_list.append(traj[i:(i+nimage)])
    n_neb_frames = len(neb_pathes_list)

    if n_neb_frames < win:
        print("ERROR: The length of NEB trajectory is too short, can't detect the distortion.")
        exit(1)

    distorted = []
    pdi_list = []
    ref_geo = path_geometry(neb_pathes_list[0])
    
    for i in range(1, n_neb_frames):
        geo = path_geometry(neb_pathes_list[i])
        score = calc_score(ref_geo, geo)
        path_distortion_index = max(score.values()) 
        pdi_list.append(path_distortion_index)
        if path_distortion_index > 1:
            distorted.append(True)
        else:
            distorted.append(False)

    distorted = np.array(distorted, dtype=bool)
    n = len(distorted)
    distortion_log = [] 
    i = 0
    while i < n - win:
        if distorted[i]:
            if not np.all(distorted[i:(i+win)]):
                distortion_log.append({
                    "pdi": pdi_list[i],
                    "persistent": False,
                    "starting_index":i+1, 
                    "steps_span": None
                })
                i += 1
            else:
                j = i + 1
                while j < n and distorted[j]:
                    j += 1
                distortion_log.append({
                                    "pdi": np.max(pdi_list[i:j]),
                                    "persistent": True,
                                    "starting_index":i+1, 
                                    "steps_span": j-i
                                })
                i = j
        else:
            i += 1
        

    if len(distortion_log) == 0:
        print("The trajectory is normal, no json file is written.")
        exit(0)

    with open(args.json, mode='w') as f:
        print(f"The information of NEB path distortion is written to {args.json}")
        json.dump(distortion_log, f, indent=2)
