---
name: mlff-active-learning
description: Skill of how to use finetuning to obtain a high-precision machine learning force field (MLFF) through active learning.
metadata:
  tags:
    - deepmd
    - dpa
    - finetuning
    - active learning
    - catalysis computation
--- 
# Obtain high-precision MLFF through finetuning and active learning 

Finetuing is a fast method to get accurate MLFF from a pre-trained model. This skill explains how to iteratively finetune a MLFF, especially the application on catalysis computation.  The basic workflow is a sampling & DFT labelling → finetuning MLFF → sampling & DFT labelling loop.

## Workflow in catalysis computation
Both IS/FS and NEB active learning loop are long, suggest separating the loop into steps: initial finetuing → second turn → third turn ...
### 1. Relax all the IS and FS structures by MLFF
The sampling and relaxation of initial and final states (IS and FS) are more simple and relaxation of IS and FS is the prerequisite of NEB interpolation. We need to do this first.
#### 1.1 Get initial dataset for finetuing (IS and FS)
Generate the reaction network and build IS and FS for all the elementary reactions (see `bind_to_surface` tool in "stepnode-tools" skill). Use `scripts/rattle_configs.py` to perturb the atom postions:
```bash
count=0
python3 rattle_configs.py -i POSCAR_ini -o ini_rattle.extxyz -n 2 --lift_ads 1.2 --ads_indices "indices..."
# Four structures:
# one unperturbed structure
# two perturbed structures
# one adsorbate lifted structure

python3 << 'EOF'
from ase.io import read, write
atoms_list = read('ini_rattle.extxyz')
for i, item in enumerate(atoms_list):
  write(f"POSCAR_{i}", item)
EOF
for POSCAR_ini POSCAR_0 POSCAR_1 POSCAR_2
do
    mkdir sp_${count}
    cd sp_${count}
    # Generate vasp inputs (single point calculation: NSW = 0, IBRION=-1) for these four structures
    cd ..
    count=$((count+1))
done
# do the same for FS
echo ${count} single point jobs preparation done.
``` 
This enlarges the configuration space covered by training dataset. The rattle displacement is larger for light elements and surface adsorbates, which can leave atom pairs too crowded and produce very large forces. Pass `--min_dist_delta D` to push apart any pair closer than the sum of the two covalent radii minus `D` (Å) after rattling (recommend 0.3~0.5, <0.3 usually destroys the structure); without this option no distance check is performed. `D` must be larger than `r_i + r_j - d_ij` of a normal bond, otherwise real bonds are treated as overlaps (covalent radii overestimate metallic bond lengths, so use a larger `D` for metals); larger `D` is more permissive. Overlaps that cannot be removed this way (for example because the perturbed cell itself is too small) are reported as a warning.

When run structure relaxation and NEB, one of the reason of failure is adsorbates detaching from the surface. If training dataset has no such configurations, MLFF cannot correctly predict the force. Use `--lift_ads` option to add an extra structure in which adsorbate atoms are lifted from the surface, recommended value is [1.0, 1.5]. Note that, this option simply add the z-coordinates by `lift_ads`, please make sure vacuum is in z-direction.

Perturb all the IS and FS pairs and generate single point vasp inputs for them. Check the INCAR, KPOINTS and POTCAR for each job.
```bash
# Firstly deduplicate structures
python3 structure_deduplicate.py --input_path ./ \
   --type poscar \
   --json out.json

discarded=`python3 << 'EOF'
import json
f = open('out.json', mode='r')
obj = json.load(f)
discarded = obj['discarded']
for item in discarded:
   print(item)
EOF`

for f in discarded
  d=`dirname ${f}`
  rm -f -r ${d} # Delete the dir of redundant POSCAR

for d in sp_*
do
    # MAGMOM, LDAUU and LDAUJ are related the POSCAR, if 
    # these tags are used, we should check one by one
    magmom=`grep MAGMOM INCAR| awk -F= '{print $2}'`
    # do some checking...

    # If there are cells of different shape, then KPOINTS are
    # also different, we should prepare a check list to log 
    # which KPOINTS is used in a subdir
    kpoints=`sed -n '4p' KPOINTS` # Get the number of KPOINTS
    # do some checking

    # Use check_poscar_potcar.py script from "vasp" skill
    # to check the consistency between POSCAR and POTCAR
    python3 check_poscar_potcar.py ${d}/POSCAR ${d}/POTCAR     
done
```
Submit these jobs in batch, use `scripts/gather_dft_results.py` to collect DFT results.
```bash
# Get initial training dataset
python3 gather_dft_results.py -o results.extxyz
```
Only ionic steps whose electronic loop converged (`|dE| < EDIFF`) are kept, and near-duplicate configurations are removed before writing. Use `--first/--last/--random` to select the steps to keep from each OUTCAR (`--first 5` is used when none of them is given), `--seed` to make a random selection reproducible, and `--min_dist`/`--metric` to control deduplication (default: 0.05 Å per-atom RMSD). OUTCARs that cannot be parsed or lack the `EDIFF` line are skipped with a warning; the command exits with a non-zero code when nothing can be collected. The atoms of every written frame are grouped by element (heavy elements first, stable within an element) and positions, forces and other per-atom data are permuted together, so frames of the same composition always share the same element order (required by `extxyz_to_hdf5.py`) and labels stay attached to their atoms.

#### 1.2 Finetune MLFF (IS and FS)

Take DPA4 as an example. Firstly, convert the collected data to `hdf5` format:
```bash
python3 extxyz_to_hdf5.py results.extxyz dataset1_IS_FS.hdf5
```
Then prepare the `input.json` for DPA4 finetuing.
```bash
python3 get_input_json.py --training_data_path "dataset1_IS_FS.hdf5" --training_natoms <Set appropriate value here>
```
Run DPA4 finetuning using the following commands
```bash
dp --pt train input.json --finetune ${model} > train_log 2>&1
dp --pt freeze -c model.ckpt.pt -o frozen
dp --pt test -m frozen.pt2 -s dataset1_IS_FS.hdf5 -d pred_val > infer_val_log 2>&1
```

#### 1.3 Run structure relaxation by MLFF
Now we get an initial force field, we can use it to run structure relaxation. Use `scripts/run_ase_neb_with_dpa.py` to run structure relaxation with DPA force field. It generates the final relaxed structures and a `*.json` file containing the state of this run (if this run converged and error message). To run relaxation in batch, you should copy `run_ase_neb_with_dpa.py` into job dir and write `run.sh` as shown below.
```bash
# Suppose there are POSCAR_*_ini and POSCAR_*_fin files in ini_fin dir.
# These files are the initial and final states of NEB path 

for poscar_ini in ini_fin/POSCAR_*_ini
do
  name=`echo ${poscar_ini} | cut -d_ -f2`
  poscar_fin=POSCAR_${name}_fin

  # Because MLFF may not describe the PES correctly, 
  # if a tight convergence criterion is used
  # The trajectory may oscillate around the local minimum 
  # and never converge. The longer the trajectory, the farther 
  # it may deviate from DFT, too large nsteps is meaningless
  # Set the atomic indices of adsorbate to check 
  # if the adsorbate dissociated or combined
  python3 run_ase_neb_with_dpa.py --fmax 0.08 --nsteps 150 \
    --pt frozen.pt2 \
    --save_name ${name}_ini \
    opt --infile ${poscar_ini} --ads_indices "indices..."
  
  # Will generate 
  # - POSCAR_<save_name>.result
  # - <save_name>_opt_state.json
  # - <save_name>_opt.traj

  # do the same for FS

done
mkdir json traj poscar
mv *.json json
mv *.traj traj
mv POSCAR* poscar
```

If the relaxation success, json file will contain:
```json
{"state": "success", "message": "Converged."}
```
Otherwise "state" will be error, and a error message is reported in "message" field.

#### 1.4 Check the trajectory and extract structures
Running structure relaxation with MLFF sometimes fails, the adsorbate may detach from the surface, dissociate or couple together. There are two reasons for this:

1. Insufficient accuracy of the MLFF. In this case, we need to sample from the trajectory, label the structures with DFT and add them to training dataset.
2. Intrinsic problem or feature of the adsorbate structure. More specifically:
  - Detaching: The molecule is physically adsorbed, in this case detaching from the surface is the right behavior. For example, CH4 on any surfaces, N2 on most surfaces, CO2 and H2 on inert surfaces. And sometimes, we need a molecule to detach from the surface. For example, on activate surfaces such as Ni and Rh, if H2 is too close to the surface, it will dissociate in relaxation. To get a initial state of "H2 <-> H + H" reaction, we should lift H2 from the surface or add constraint between H-H bond.
  - Dissociation: Bad initial structure, e.g. the bond is already stretched or the bond is too weak, e.g. X-H bonds (X=C,O,N,H), or the surface is too active. In this case, we need to adjust the bond length or add constraint to the bond in relaxation.
  - Coupling: Bad initial structure, two fragments are too close. We should move them more far apart.

We usually cannot determine the real cause of failure, we need to sample from the trajectory, and at the same time retry the failed calculation by all kinds of methods.

Use `scripts/check_traj.py` to check the trajectory:
```python
python3 check_traj.py -i ini_opt.traj \
  --json ini.json opt --ads_indices "27,28" 
```
`--ads_indices` set the atomic indices of adsorbates. If the trajectory is problematic, this script generates a json. The layout is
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
    ...
  ]
}
```
"detaching" field contains all the adsorbate detaching frames, "connection_change" field contains the frames in which adsorbate dissociated or combined (the connection matrix changed). Each item has three fields:
- persistent: If this abnormal structure persists in the trajectory.
- starting_index: From which step the abnormal structure starts to appear.
- steps_span: The number of steps in which abnormal structure persists. If "persistent" is false, this value is null.


Use `scripts/extract_frames.py` to extract 3~5 structures from the traj file and label them by DFT. The sampling points are centered around the starting point of persistent abnormal frames, so that MLFF can describe the abnormal trajectory:
```bash
# We extract structures from the part where abnormal frames persist.
# Extract structures before and after the starting point.
python extract_frames.py -i ini_opt.traj -o frames.extxyz --indices "5,10,15,20,25"
# Prepare single point DFT inputs for these structures:
python3 << 'EOF'
from ase.io import read, write
atoms_list = read('frames.extxyz')
for i, item in enumerate(atoms_list):
  write(f"POSCAR_{i}", item)
EOF

# Delete redundant POSCARs
python3 structure_deduplicate.py # ...

for p in POSCAR_*
do
# mkdir ....
done
```
The extracted `extxyz` contains geometry only, energies and forces evaluated by the MLFF are not copied, so the file can be sent to DFT without stale labels. 

We also need to retry the calculation by adjusting the initial structure or applying constraints. 
- For adsorbates expected chemical adsorption, try to move adsorbates closer to the surface.
- For fragments incorrectly coupled, move them more apart.
- For the bond broken in relaxation, add constraint on it 
  ```bash
  python3 run_ase_neb_with_dpa.py --fmax 0.08 --nsteps 150 \
      --pt frozen.pt2 \
      --save_name ${name}_fixbond_ini \
      opt --infile ${poscar_ini} --ads_indices "indices..." --bond "id1,id2"  
  ```
  If converge, use the relaxed structure as starting point to run the calculation again with the bond constraint removed.

#### 1.5 Repeat 2,3,4

After labelling the extract structures from trajectories, we get another training dataset, say "dataset2_IS_FS.hdf5". Then we finetune a new MLFF with "dataset1_IS_FS.hdf5" and "dataset2_IS_FS.hdf5" from scratch. This guarantees that both datasets are used in the same number of epoches during training and avoid overfitting.
```bash
python3 get_input_json.py --training_data_path "dataset1_IS_FS.hdf5,dataset2_IS_FS.hdf5" --training_natoms <Set appropriate value here>
```
**IMPORTANT**: Always finetune from scratch. 

Repeat the steps 2,3 and 4, until all the structure relaxations of IS and FS converge or we reach the max number of iterations.

### 2. Run NEB by MLFF 
After we get all the relaxed IS and FS, we can finetune the MLFF for NEB. Similar with IS and FS relaxation, we need to build initial dataset.

#### 2.1 Get initial dataset for finetuing (NEB)
Use `neb_make.py` to interpolate between relaxed IS and FS (got from step 1):
```bash
python3 neb_make.py --ini POSCAR_ini_relaxed --fin POSCAR_fin_relaxed --spacing 0.5 --exyxyz neb_path.extxyz
```
We then rattle the structures of intermediate images:
```bash
# We skip two endpoints, because they are IS and FS.
# We have generated their dataset in previous steps
python3 << 'EOF'
  from import ase.io import read, write
  configs = read('neb_path.extxyz', index=':')
  for i in range(1, len(configs)-1):
      write(f'POSCAR_{i}', configs[i])
EOF
for p in POSCAR_*
do
  python3 rattle_configs.py -i {p} \
     -o image_rattle.extxyz -n 2 \
     --lift_ads 1.0 \
     --ads_indices "indices..."
  # Four structures:
  # one unperturbed structure
  # two perturbed structures
  # one adsorbate lifted structure, here we use a smaller
  # lift_ads value than IS and FS, because some intermediate
  # images are already not in contact with the surface
  # Build vasp inputs (single point calculation: NSW = 0, IBRION=-1) for these four structures
done
```
Submit the single point vasp jobs in batch to get initial dataset of NEB finetuning.

#### 2.2 Finetune MLFF (NEB)
Now we get the dataset of NEB (say 'dataset1_NEB.hdf5'), collect all the previous datasets ('dataset1_IS_FS.hdf5' and 'dataset2_IS_FS.hdf5') and finetune the MLFF. 
```bash
python3 get_input_json.py --training_data_path "dataset1_IS_FS.hdf5,dataset2_IS_FS.hdf5,dataset1_NEB.hdf5" --training_natoms <Set appropriate value here>
```
#### 2.3 Run NEB by MLFF
Our MLFF can now describes the PES of transition state (TS), we can use it to run NEB. Use `run_ase_neb_with_dpa.py` to do this.
```bash
python3 run_ase_neb_with_dpa.py --fmax 0.08 --nsteps 150 \
  --pt frozen.pt2 --save_name neb \
  neb --neb_path neb_path.extxyz
# Generate three files, final NEB path, job state json and neb traj:
# - <save_name>.result.extxyz
# - <save_name>_neb_state.json
# - <save_name>_neb.traj
```
This script calculates the largest force perpendicular to the path (the spring force and the climbing-image force along the tangent are projected out; IS and FS are ignored), compares it with fmax and checks if NEB is converged.

You can use the relaxed IS and FS in step 1 as starting point and rerun structure relaxation by the new MLFF, and then make NEB interpolation. But this usually makes no difference because IS and FS are more easily to describe than TS, the relaxed IS and FS from step 1 are usually very close to the true relaxed IS and FS.

#### 2.4 Check the NEB trajectory and extract structures

Similar with IS and FS relaxation, NEB calculations may fail because of insufficient MLFF accuracy or the intrinsic problem of NEB itself (e.g, path distortion, see below). We can't determine the real cause, so we need to sample from the trajectory, and at the same time, retry NEB with all kinds of methods.
 
Use `check_traj.py` to check the NEB results
```bash
python3 check_traj.py -i r13_neb.traj --json r13.json neb
```
If the NEB trajectory is problematic, e.g., the path is distorted during relaxation, a json file with the following content will be generated:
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
"pdi" is path distortion index, describes the severity of neb path distortion. We should extract frames before and after the starting point of persistent distorted NEB frames (the index are the actual NEB steps, not the index of frames in the traj file), usually 3 frames are enough, because there will be 3*N_images structures.
```bash
# Extract the intermediate NEB images from the traj.
# centered around the starting point of distorted pathes
# Two endpoints of every NEB path are ignored, they are fixed IS and FS.
python extract_frames.py -i r13_neb.traj -o frames.extxyz --neb --indices "3,8,13" 

# Convert frames.extxyz to POSCARs
for p in POSCAR_*
do
# prepare single point DFT inputs
done
``` 
Label the extracted structures by DFT.

For failed NEB, we can retry it by re-interpolation or dimer method. See ts-search skill. The priority is re-interpolation > dimer.
```bash
# Get recommended TS
python3 neb_reinterpolation_todim.py \
         -i neb_results.traj \
         --task inspection --ads "36,37"

# re-interpolation
python3 neb_reinterpolation_todim.py \
    -i neb_results.traj \
    --task re-interpolation \
    --save_name re-inter \
    --image_indices "2,3,4"

# Run NEB with the new NEB path.
python3 run_ase_neb_with_dpa.py \
  --fmax 0.08 --nsteps 150 \
  --pt frozen.pt2 --save_name neb_new \
  neb --neb_path nebpath_re-inter.extxyz

# or convert NEB results to dimer
python3 neb_reinterpolation_todim.py \
    -i neb_results.traj \
    --task todim \
    --save_name rerun_todim \
    --ads "36,37"

# Run dimer
# Allow a larger nstep here, because dimer converges slowly
# MODECAR is strongly recommended!
python3 run_ase_neb_with_dpa.py \
    --pt frozen.pt2 \
    --fmax 0.08 --nstep 300 \
    --save_name dimer_rerun \
    dimer --ts POSCAR_rerun_todim \
    --mode MODECAR_rerun_todim
```
#### 2.5 Repeat 2,3,4. 
Collect all the IS, FS and NEB datasets ('dataset*_IS_FS.hdf5', 'dataset*_NEB.hdf5') and finetune MLFF again, until all the NEB converge or we reach the max number of iterations.

### Last two remedies for failed TS calculation and invalid TS

#### 1. PES scanning
PES scanning is the most effective method to find TS, because it explicitly requires the bond forming or breaking, **but the prerequisite is that MLFF is accurate enough**. After several turns finetuing, our MLFF usually satisfy this prerequisite well. If both NEB, re-interpolation and dimer fails, or the TS is invalid (frequency analysis shows there is no imaginary frequency or the vibration mode does not correspond to reaction coordinate). Run PES scanning by `run_ase_neb_with_dpa.py`:
```bash
# Scan the PES, find a candidate TS structure, then run NEB
# Similar with re-interpolation method. You should provide a
# --bond arg to set which bond will break or form in the reaction
python3 run_ase_neb_with_dpa.py \
    --pt frozen.pt2 --fmax 0.08 --nstep 300 --save_name scan_pes \
    scan_neb --scan_ini POSCAR_ini --scan_fin POSCAR_fin --bond "10,12"

# You can also pass an NEB path, the interpolation can be dense
# because MLFF is very fast
python3 neb_make.py --ini POSCAR_ini --fin POSCAR_fin --spacing 0.4 --exyxyz path.extxyz
python3 run_ase_neb_with_dpa.py \
    --pt frozen.pt2 --fmax 0.08 --nstep 300 --save_name scan_pes \
    scan_neb --scan_path path.extxyz --bond "10,12"
```
#### 2. Adjust the structure of IS and FS
See the corresponding content in "ts-search" skill.


### How to decrease the computational workload
Even though we accelerate the calculation with MLFF, the DFT labelling might be heavy for complex surface. For a step surface, there may be more than 5 different kinds of sites,  then for the co-adsorption of CO+O, there will be 10+ possibilities. However, these configs are not essentially different, when building the initial dataset, we can just select a part of them, e.g. 5 of 10. After we get the finetuned MLFF, run structure relaxation and NEB on all the configurations. The remaining procedure is the same sampling → finetuing → run relaxation and NEB loop.
```python
from pathlib import Path
from random import sample
from ase.io import read, write
# 0.5 ~ 0.75, determine it by estimating the total computational cost
selection_ratio = 0.75 
# Suppose these extxyz files contains the extracted NEB path, we need to label them by DFT
atoms_list = []
for extxyz in Path("./path/to/all/the/structures").glob("*.extxyz"):
    if extxyz.is_file():
        atoms_list.extend(read(extxyz, index=':'))
n_items = len(atoms_list)
selected_indices = sample(range(n_items), int(selection_ratio*n_items))
for i, j in enumerate(selected_indices):
    write(f"POSCAR_{j}", atoms_list[i])
# prepare single point vasp input for POSCAR_*
# ...
```

## Workflow for general systems
If you only want to run MD or calculate the state of equation (EOS) of a system, the workflow is much simpler.

### 1. Build the initial training dataset by running MD
For bulk system, each structure should contains sufficient number of atoms (e.g. > 30), use ase `.repeat()` to enlarge the cell.
```bash
python3 << 'EOF'
from ase.io import read, write
atoms = read("POSCAR_Si")
atoms.repeat((a1, a2, a3))
write("POSCAR_a1_a2_a3_Si")
EOF
```
If there are multiple elements, use sort_elements.py to sort them, because `.repeat()` does not adjust the order automatically.
```bash
python3 sort_elements.py -i POSCAR -o POSCAR_sorted
```
Then rattle the cell shape and atom positions of the supercell:
```bash
# use -c option to set the percentage of volume change when cell parameter is perturbed.
# positive value expands the cell, negative value compresses the cell
python3 rattle_configs.py -i POSCAR_a1_a2_a3_Si -o rattle_Si.extxyz -n 3 -c -5.0
```

For each of the rattled structure, run MD to sample the system. 
```bash
# Extract the rattled structures to POSCARs
python3 << 'EOF'
from ase.io import read, write
atoms_list = read("rattle_Si.extxyz", index=":")
for i in range(len(atoms_list)):
    write(f"POSCAR_{i}", atoms_list[i])
EOF
```
Because we don't have a finetune MLFF yet, we run MD with the pre-trained model. `run.sh` can be the following: 
```bash
# Path to pretained model on remote, 
# or if exists locally, copy it job submission dir
model=<model_path>/<model_name>
dp --pt freeze -c ${model} -o frozen
# suppose we get a frozen.pt2
for poscar in POSCAR_*
do
    idx=${poscar#POSCAR_}
    for t in t1 t2 # Temperature in K
    do
        for p in p1 p2 # pressure in GPa
        do
            python3 run_ase_md_with_dpa.py \
            --pt frozen.pt2 \
            --save_name MD_${idx}_${p}_${t} \
            --infile POSCAR_${idx} \
            md --NPT \ # or --NVT
            -t ${t} -p ${p} \
            --dt 2.0 --nsteps 2000 --log_interval 20 
        done
    done
done
```
We loop through all the POSCARs and run MD under different temperature and pressures. Here `scripts/run_ase_md_with_dpa.py` is a script for MD, you should copy it to the job dir.

### 2. Extract structures and label them by DFT
We then extract structures from the `*.traj` files. 
```bash
nframe=10
for traj in *.traj
do
    python3 - "${traj}" "${nframe}"<< 'EOF'
from ase.io import read, write
from random import sample
import sys
atoms_list = read(sys.argv[1], index=":")
indices = sample(range(len(atoms_list)), sys.argv[2])
for i in indices:
    write(f'POSCAR_{i}', atoms_list[i])
EOF
  for p in POSCAR_*
  do
    # Prepare single point VASP (NSW = 0, IBRION=-1) inputs ...
  done
done
```

### 3. Finetuning
We collect the DFT results, convert it to `hdf5` format and finetune the MLFF.
```bash
dp --pt train input.json --finetune ${model} > train_log 2>&1
dp --pt freeze -c model.ckpt.pt -o frozen
dp --pt test -m frozen.pt2 -s structs.hdf5 -d pred_val > infer_val_log 2>&1
```
We get a finetuned MLFF now, the RMSE of energy and force can be get by 
```bash
tail -n 15 infer_val_log
```
If the precision does not reach the target, we then generate rattle structures again and sample structures by MD using the **finetuned MLFF** and label them by DFT. Repeat these steps to improve the MLFF iteratively, until we reaches the target precision.

### NOTE for equation of state (EOS) calculation 
Calculating mechanical properties such as EOS, bulk modulus and elasticity modulus require accurate virial or stress. We need to sampling structures with different cell shapes. Take EOS as an example, suppose the range of volume change is [-10%, 10%], we should generate structures with various volumes:
```bash
for dv in -10.0 -5.0 0.0 +5.0 +10.0
do
  python3 rattle_configs.py \
    -i POSCAR -o rattle_${dv}.extxyz \
    -n 1 -c ${dv}
  python3 - "${dv}" << 'EOF'
from ase.io import read, write
import sys
write(f"POSCAR_{sys.argv[1]}", read(f"POSCAR -o rattle_${dv}.extxyz"))
  EOF
done
```
Use NVT MD to sample structures, because NPT with small `p` in fact only gives near-equilibrium structures:
```bash
# in run.sh
for p in POSCAR_*
do
  for T in 300 1000
  do
    python3 run_ase_md_with_dpa.py \
            --pt frozen.pt2 \
            --save_name MD_${idx}_${p}_${t} \
            --infile POSCAR_${idx} \
            md --NVT -t ${T} \
            --dt 2.0 --nsteps 2000 --log_interval 20 
  done
done
```
To calculate EOS with MLFF, run structure relaxation with fixed cell:
```bash
# Cell is fixed, analogue of VASP ISIF = 2 
python3 run_ase_neb_with_dpa.py --fmax 0.08 --nsteps 150 \
    --pt frozen.pt2 \
    --save_name realx \
    opt --infile POSCAR
```
or relax cell parameters but keep the cell volume fixed:
```bash
# relax cell constant volume, analogue of  VASP ISIF = 4 
python3 run_ase_md_with_dpa.py --pt frozen.pth \
    --save_name relax --infile POSCAR \
    opt --fmax 0.05 --constant_volume
```


## Practical suggestions for file and state management

There are many elementary reactions in a study, give them a descriptive name such as `<reaction_name>_<facet>_<index>`. To avoid omissions, StepNode should maintain a `report.md` during execution. For example:
```md
# report: iter0_mlff_neb
Run NEB and structure relaxation with MLFF.

## Results
25 Calculations in total.

Passed reactions (20)
> "CH4-CH3+H_Rh111_0", "CH2-CH+H_Rh111_0", "..."

Failed reactions (5)
> "CO2-CO+O_Pt111_0", "..."
```
Orchestrator will read `report.md` and log the status of this step in `state.md`. For example:
```md
## iter0_init_sampling
Build the initial training dataset of system xxx.
Status: Done
## iter0
...
## iter0_IS_FS_mlff_neb
Run structure relaxation with MLFF
Passed reactions (20)
> "CH4-CH3+H_Rh111_0", "CH2-CH+H_Rh111_0", "..."

Failed reactions (5)
> "CO2-CO+O_Pt111_0", "..."
```
With these records, we can identify which reaction failed when calculated using MLFF, and subsequent sampling and calculations will only be conducted on the failed reactions. After all tasks are completed, we can also collect results based on these records.


## Scripts

Below are the related scripts in `scripts` dir. Run these scripts without parameters or with `-h` to get the helps.
| Name | Purpose|
| ---- | ---- |
|check_traj.py| Check the trajectory of structure relaxation and NEB. |
|extract_frames.py| Extract structures from ase traj file.|
|structure_deduplicate.py| Deduplicate structures in POSCAR and extxyz format.|
|gather_dft_results.py| Collect the converged (`abs(dE) < EDIFF`), deduplicated structures from OUTCARs into an extxyz file|
|rattle_configs.py|Perturb the structures to enlarge the configuration space; optionally push apart overlapping atoms with `--min_dist_delta`. |
|run_ase_neb_with_dpa.py| Run structure relaxation (cell is fixed), NEB, dimer and PES scan with DPA force field|
|run_ase_md_with_dpa.py|Run structure relaxation (cell can be relaxed ) and NPT/NVT MD with DPA MLFF.|
|sort_elements.py| Sort the elements in a POSCAR.|
