---
name: ts-search
description: Instructions of performing transition state search by VASP and ASE.
metadata:
  tags:
    - neb
    - dimer
    - ase
    - vasp
    - transition state search 
    - machine-learning-potential
    - structure building
---

# Transition state search skill

Transition state (TS) is the first order saddle point on the potential energy surface (PES) which connects two local minimums, initial and final states (IS and FS). The correct transition state structure should have only one imaginary vibration mode along the reaction coordinate. There are mainly two methods to locate the TS on the PES, PES interpolation and PES walking. PES interpolation such as NEB builds an initial minimum energy path (MEP) between IS and FS, then optimizes this path to find the real MEP, the highest point of MEP is the TS. PES walking methods such as Dimer needs an initial guess of TS, optimize this structure while keeping curvature along reaction coordinate negative. This document explains the basic steps for transition state optimization using VASP and ASE.

NOTE: To perform NEB or Dimer calculation, VASP should be compiled with VTST. To check if VTST is installed, run 
```
grep VTST OUTCAR
```
to see if there is some output like
```
VTST: version 4.1, (05/19/21)
```
VASP has NEB and Dimer function by itself, but this skill may be not compatible with them.



## NEB

Follow the steps below to run a NEB calculation:

1. Build IS and FS, their atomic indices should be matched (use `build_ini_fin_structures_on_surface` tool, atomic indices are automatically matched, see "stepnode-tools" skill).
2. Perform structure relaxation on IS and FS. This is important, unless you just want to sample structures for MLFF training.
3. Use `script/neb_make.py` to interpolate between relaxed IS and FS and get an initial guess of NEB path (you can also use `build_nebpath_on_surface` tool, see "stepnode-tools" skill).
    ```python
    python3 neb_make.py --ini POSCAR_ini --fin POSCAR_fin --nimages 5 # or --spacing 0.5
    ```
    This will generate a series of `0x` dirs for VASP NEB calculation, you can also use `--extxyz` option to save NEB path in an `extxyz` file. Use `-h` to get all the help messages.

    For VASP NEB, a balance must be considered between computational efficiency and the convergence of NEB. For good convergence, the spacing between images should generally be within 0.5, but too many images can significantly increase computational workload. Considering various factors, the number of images should generally not exceed 8. If you use ASE with MLFF, the number of images can be large as MLFF is very fast.

    
4. Relax the NEB path:

    For VASP, `INCAR`, `POSCAR` and `KPOINTS` needs to be placed in the same dir as the `0x` dirs, the dir structure should be like:
    ```bash
    00 01 02 03 04 05 INCAR POSCAR KPOINTS
    ```
    INCAR tags of NEB should be set (see below).

    For ase, you need a calculator, we usually use a machine learning force field (MLFF). 
    ```python
    from ase.io import read, write
    from deepmd.calculator import DP as DPCalculator
    from ase.optimize import FIRE
    from ase.mep import NEB

    pt_file = "frozen_model.pt2"
    images = read("initial_path.extxyz", index=":")
    for image in images:
        image.calc = DPCalculator(pt_file)
    neb = NEB(images, k=0.1, method='improvedtangent', climb=True)
    optimizer = FIRE(neb, 
                    maxstep=0.1, 
                    trajectory="neb.traj", 
                    logfile="neb.log")
    optimizer.run(fmax=0.1, steps=50)
    write("result.extxyz", neb.images, format="extxyz")
    ```

## Parameter setting of NEB

NEB is usually difficult to converge, it's important to select a good optimization algorithm.

### VASP

The tags below should always be set in INCAR for NEB calculation:
```
ICHAIN = 0
#The number of intermediate images, should be determined from the distance between relaxed IS and FS
IMAGES = N
SPRING = -5
LCLIMB = .TRUE.
```
Three optimizers are frequently used:

#### IOPT = 7 (FIRE)
Set the tags below in INCAR:
```text
IBRION = 3
POTIM = 0.0
IOPT = 7
MAXMOVE = 0.2
```
FIRE is a robust but slow VTST optimizer, performs well for complex systems and when the initial guess of NEB path is bad.

#### IOPT = 1 (LBFGS)
Set the tags below in INCAR:
```text
IBRION = 3
POTIM = 0.0
IOPT = 1
MAXMOVE = 0.2
```
LBFGS is a fast but aggressive VTST optimizer, it may fail in some cases. Reduce `MAXMOVE` to 0.1 for complex reactions.

#### IBRION = 1 (RMM-DIIS)
Set the tags below in INCAR:

```text
IOPT = 0
IBRION = 1
POTIM = 0.15
NFREE = 8
```
RMM-DIIS is suitable for simple systems and situations where the initial configuration is close to the energy minimum. TIPS: You can also use a small POTIM and run NEB just a few steps to preconverge NEB, for example
```text
POTIM = 0.075
NSW = 30
```
This makes NEB path relax to a more reasonable position, then you can increase the step size or switch to another optimizer.

### ASE

For `ase.mep.NEB`, always use `k=0.1` and `method='improvedtangent'`. `ase.optimize.FIRE` is  recommended for most cases, `ase.optimize.MDMin` also performs well. You can also *preconverge* NEB by ASE, run neb a few steps with small step size and then increase the step size:
```python
# Firstly, preconverge the NEB path
neb = NEB(images, k=0.1, method='improvedtangent')
optimizer = FIRE(neb, maxstep=0.05, trajectory=f"{name}_prev.traj", logfile=f"{name}_prev.log")
optimizer.run(fmax=0.1, steps=50)

# Then increase the step size. Add `climb = True` here to use climbing image NEB.
neb2 = NEB(neb.images, k=0.1, method='improvedtangent', climb=True)
optimizer2 = FIRE(neb2, maxstep=0.1, trajectory=f"{name}_neb.traj", logfile=f"{name}_neb.log")
optimizer2.run(fmax=0.07, steps=500)
```
## Dimer

### VASP
Dimer needs a initial guess of TS and a `MODECAR` which contains the vibration mode of TS along reaction coordinate. These inputs are usually generated from the results of a NEB calculation. Firstly use `scripts/neb_reinterpolation_todim.py` to inspect the NEB results to see if NEB path is distorted near the TS structure:
```bash
python3 neb_reinterpolation_todim.py \
    -i ./neb \
    --task inspection \
    --ads_indices "indices..."
```
`-i` set the path to VASP NEB calculation directory. `--task` set the task type, "inspection" means inspect the NEB path. `--ads_indices` set the atomic indices of adsorbate atoms, this arg is required to calculate reaction coordinates, RC, (see -h for details). This script will print something like 
```text
90 NEB frames.

|image index|reaction coordinate|energy|max perpendicular force|
|---|---|---|---|
|0|0.000|0.000|0.082|
|1|0.055|0.982|9.053|
|2|0.041|0.531|0.402|
|3|0.501|0.467|1.496|
|4|0.579|-0.375|0.240|
|5|0.794|-0.369|0.249|
|6|1.000|-1.112|0.079|

Candidate TS recommendation
---------------------------
  image index        : 3
  reaction coordinate: 0.501
  RC step            : +0.460  (2.8 x uniform step 0.167)
  relative energy    : 0.467 eV
  local barrier      : +0.389 eV above the neighbour mean
  max perp. force    : 1.496
  TS score           : 3.131  (jump 2.760 + 2.0 x barrier 0.186)
  note: the jump into image 1 (dRC=+0.055) is rejected: Fperp=9.053 > 2.000.
  note: image 1 has the highest energy (E=0.982 eV) but is not a valid TS candidate (Fperp=9.053).
  note: path distortion detected: sharp turns at images 4.
```
`neb_reinterpolation_todim.py` prefers to take the image where RC has a large jump as a candidate TS. It also considers the distortion of NEB path and the max perpendicular force of each image. If the NEB path distorted, as the "note" says, the recommended TS is more physical that the one got by spline interpolation (the legacy VTST convention, use the highest point on the spline as the TS). However, if the path is smooth, spline interpolation is a better choice to generate TS. Set `--task todim` to generate the TS structure and MODECAR:
```bash
python3 neb_reinterpolation_todim.py -i ./neb \
        --task todim \
        --ads_indices "indices..." \
        --save_name dim
```
`todim` means convert NEB results to dimer inputs. If the reaction type is not supported by this script, you cannot use `--ads_indices` to calculate RC, then script will fallback to legacy spline interpolation method. The script will generate two files with "<save_name>" suffix, POSCAR_<save_name> containing the initial TS structure, MODECAR_<save_name> containing the eigenmode of TS.

VASP dimer params:
```
# Dimer converges slowly, need more steps
NSW = 300
# Dimer method
ICHAIN = 2
# Use CG optimizer, recommend
IOPT = 2
IBRION = 3
POTIM  = 0.0
# Dimer need accurate force
EDIFF  = 1.0e-7
```
The computational cost of dimer is more lower than NEB, but it also fails easily because there are no constraints of NEB path, the dimer may drift away from the real TS. Dimer can only be used as an auxiliary method of NEB.

### ASE

`-i` option of `neb_reinterpolation_todim.py` can also be an ASE traj file. You can use `neb_reinterpolation_todim.py` to generate TS initial guess and MODECAR from an ASE NEB traj file.
```python
from ase.mep import DimerControl, MinModeAtoms, MinModeTranslate
# atoms is an initial guess of TS structure.
atoms.calc = ...
fmax = 0.1
# Dimer needs more steps to converge
nsteps = 300
# mask is a list of bool values, it determines
# which atoms can move when find the eigenmodes.
mask = [True, False, ...]
# eigenmode should be a N*3 array, N is the number
# of atoms, representing the lowest eigenmode of TS
# If omitted, it is computed by DimerControl
eigenmode = np.loadtxt("MODECAR")
d_control = DimerControl(logfile="dimer.log", mask=mask)
d_atoms = MinModeAtoms(atoms, d_control, eigenmodes=[eigenmode])
dim_rlx = MinModeTranslate(d_atoms, trajectory="dimer.traj", logfile="dimer_relax.log")
dim_rlx.run(fmax=fmax, steps=nsteps)
```

## Find TS by scanning PES
A brute-force but effective method is PES scanning, for simple reactions such as one bond formation or breaking, we can fix the bond length and run restricted structure relaxation. Run a series of such calculations, the structure with the highest enery is the candidate TS structure. Then we can make NEB interpolation between TS and its adjacent structures and run NEB.
```python
from ase.constraints import FixBondLength
from ase.optimize import FIRE, LBFGS
from ase.mep import NEB
from ase.io import read
from ase.geometry import find_mic

import numpy as np
# suppose the bond bewteen atoms a1 and a2 breaks or forms in th reaction
bond = (a1, a2)
IS = read("POSCAR_IS")
FS = read("POSCAR_FS")
d_vec, _ = find_mic(IS.get_positions() - FS.get_positions(), IS.get_cell(), True)
d = np.linalg.norm(d_vec)
spacing_large = 0.5
n = int(d/spacing_large) - 1

images = [IS.copy()]
images.extend([IS.copy() for _ in range(n)])
images.append(FS.copy())

neb = NEB(images, method='improvedtangent')
neb.interpolate(method='idpp', mic=True)

# Run restricted structure relaxation for each image
max_e = -1.0e-8
max_e_i = 0
relaxed_images = [IS.copy()]
for i in range(1, 1+n):
    atoms = neb.images[i]
    c = FixBondLength(bond[0], bond[1])
    atoms.set_constraint(atoms.constraints + [c])
    atoms.calc = # Set a calculator
    opt = LBFGS(atoms, logfile=f"scan{i}.log", trajectory=f"scan{i}.traj")
    opt.run(fmax=0.08, steps=150)
    e = atoms.get_potential_energy()
    relaxed_images.append(atoms.copy())
    if e > max_e:
        max_e = e
        max_e_i = i

relaxed_images.append(FS.copy())
#Use adjacent images as new IS and FS
new_IS = relaxed_images[i-1] 
TS = relaxed_images[i]
new_FS = relaxed_images[i+1]

# make neb interpolation with smaller spacing, e.g. 0.2~0.3
images_IS_TS = # between new_IS and TS
images_TS_FS = # between TS and new_FS
# omit the repeated TS point
new_path = images_IS_TS + images_TS_FS[1:]
# run NEB on new_path
```

## Frequency Analysis

Calculating vibration free energy and validating if the TS is correct requires frequency analysis to obtain all vibration modes of the adsorbate. Firstly, fix the atomic positions of slab atoms by `script/fix_slab_atoms.py`.
```bash
python3 fix_slab_atoms.py --in POSCAR --out POSCAR_fixed --relax_ind "30,32,35"
```
Option `--relax_ind` sets the atomic indices of adsorbate or the atoms are allowed to relax during frequency analysis. Use `-h` option to see complete help messages.

Following tags are required in INCAR
```
IBRION = 5
POTIM = 0.015
NFREE = 2
```
This will use central difference method to get all the vibration modes of relaxed atoms.

`scripts/get_virb_mode.py` extracts a specific vibration mode from OUTCAR and save it to a `mode_i` file (`i` is the index of mode, start from 0).
```bash
# By default, extract the imaginary mode with the highest energy. This can be used as MODECAR for dimer.
python3 get_virb_mode.py --outcar OUTCAR

# Only print wave numbers
python3 get_virb_mode.py --outcar OUTCAR -p

# extract mode 12
python3 get_virb_mode.py --outcar OUTCAR -e 12
```

`scripts/get_virb_free_energy.py` calculates the vibration free energy:
```bash
python3 get_virb_free_energy.py --outcar OUTCAR -t 300

# Use --isotope option to set the atomic mass of isotope
# For each tuple, first element is the atom index
# second element is the atomic mass
python3 get_virb_free_energy.py --outcar OUTCAR -t 300 --isotope "(20,2.0), (21, 2.0)"
```

## How to deal with a failed NEB
NEB is VERY easily to fail, common failure modes and causes are:

- To few NEB images, the spacing between NEB images are too large.
- To much NEB images, NEB path may distort easily.
- There are too many local minimums on NEB path, NEB images are trapped in these local minimums and make NEB path distort.
- The images are constrained by spring force, the force on NEB path can't drop although the NEB path isn't distorted.

Below are some methods you can follow to retry a failed NEB.
1. **Re-interpolation**: Because the only useful structure on NEB path is the TS, as long as IS and FS are on the hill ridge of the saddle area, it's OK even if IS and FS are not in the local minimum. When the force of a NEB path can't drop, we firstly determine the TS structure on the NEB path, then select a new IS and FS (usually the adjacent images of the TS) and make interpolation between new IS-TS and TS-new FS. In this way, the distance between IS and FS become shorter and the number of NEB images become less, NEB may converge more easily. Use `neb_reinterpolation_todim.py` to get the candidate TS structure on the NEB path.
    ```bash
    python3 neb_reinterpolation_todim.py \
         -i neb_results.traj \
         --task inspection --ads "36,37"
    ```
    Suppose image index of TS is 3, we can use 2 as new IS, 4 as new FS and build a new NEB path with the newly selected IS, TS and FS.
    ```bash
    python3 neb_reinterpolation_todim.py \
    -i neb_results.traj \
    --task re-interpolation \
    --save_name re-inter \
    --image_indices "2,3,4"
    ```
    This will generate an extxyz file, containing the new NEB path, run NEB on this shorter path.

2. **Use Dimer**: Sometimes NEB cannot converge because the images are constrained by the spring force. In this case, we should use dimer method by using the result of NEB as starting point. Dimer is sensitive to the initial guess of TS structure and eigen mode, these two inputs should be selected carefully.
3. **Scan the PES**: We can also use the brute-force PES scanning method. For example, to get the TS of reaction N2 → N + N, we can run restricted structure relaxations in which N-N bond is fixed with different lengths. Suppose we run 5 calculations, with N-N bond lengths `[1.0, 2.0, 3.0, 4.0, 5.0]`, and 3.0 is at the highest point. Then we can use 2.0 as IS, 3.0 as TS, 4.0 and FS, make NEB interpolation between them and run NEB.
4. **Adjust the IS or FS structure**. This is the most tedious method, but it usually fundamentally solves the problem. NEB calculation also has the characteristics of garbage in and garbage out, if IS and FS are ill-conditioned, the TS searching task will also fail regardless what trick you use. Unlucky, there is no quantitative standard to follow to adjust an IS/FS pair, only several empirical guidelines:
    - **Extra diffusions make NEB harder to converge**: For a simple bond breaking reaction A + B <-> AB, in IS, A and B should be in the relative position of their second nearest neighbors. If they are more far away, NEB path will include extra diffusion barriers, which makes it hard to converge. In this case, we need to move A and B more closer. 
    - **Periodic image interaction usually corrupts NEB calculation**. Take reaction A + B <-> AB as an example, if A has the same distances between B and B in the periodic image, then NEB is usually hard to converge. In this case, we should move the lighter fragment, say B, more closer to A, to shorten the distance between A and B in the same cell. 
    - **The rotation of adsorbate distorts the NEB path**. This usually happens on rough surfaces, such as the staircase of 211 surface and surfaces with defect and bulge. The adsorbate will be caught separately by adsorption sites. Still taking A + B <-> AB as an example, binding separately on distant sites will include extra diffusion barriers and the fragments A, B and AB may be not aligned anymore. In this case, we need to manually move or rotate the fragments, to make the distance between IS and FS smaller.

## How to deal with an invalid TS 
A correct TS has one and only one imaginary vibration mode, corresponding the unstable mode along reaction coordinate. Below are some methods you can try to fix an invalid TS.

1. **If TS has more than one imaginary vibration mode**: 
    
    By `grep cm-1 OUTCAR | grep 'f/i'` you can get the energies and wave numbers of all the modes
    ```
     14 f/i=    1.055254 THz     6.630354 2PiTHz   35.199473 cm-1     4.364176 meV
     15 f/i=   28.280583 THz   177.692141 2PiTHz  943.338695 cm-1   116.959039 meV
    ```
    There maybe more than one imaginary mode, but it is OK if the energy of smaller mode is much less than primary one, as shown above. If the magnitudes of imaginary mode energis are comparable, we need to eliminate the wrong one. Suppose mode 15 is along reaction coordinate, mode 14 is the one need to be removed.
    ```bash
    python3 get_virb_mode.py --outcar OUTCAR -e 15
    mv mode_15 MODECAR
    python3 get_virb_mode.py --outcar OUTCAR -e 14

    # Push the TS a bit along the extra imaginary mode
    python3 << 'EOF'
    from ase.io import read, write
    import numpy as np
    mode = np.loadtxt('mode_14')
    mode /= np.linalg.norm(mode)
    ts = read('POSCAR_TS')
    pos = ts.get_positions()
    delta = 0.3
    pos += mode*0.3
    ts.set_positions(pos)
    write('POSCAR_TS_new', ts)
    EOF 

    # Then, run Dimer calculation with VASP or MLFF
    # Using the MODECAR of mode 15
    ```

2. **If ths TS has no imaginary mode**: This is normal if the reaction energy profile is extremely downhill or uphill. For example, adsorption and desorption of gas molecules (no bond breaking or forming), the breaking of very weak bonds on active surfaces, some electrochemical reactions. In these cases the TS got by NEB maybe just IS or FS, we just accept such results. It's also possible that the NEB result is wrong, then we can try PES scanning, in which the bond changing is explicitly considered by restricted structure relaxation.

3. **If the imaginary mode isn't along reaction coordinate**: The mode we get maybe some non-reactive modes, such as translation and rotation. In this case, try PES scanning


## Scripts

Below are the related scripts in `scripts` dir. Run these scripts without parameters or with `-h` to get the helps.

| Name | Purpose |
| ---- | ---- |
|neb_reinterpolation_todim.py | Check if the NEB path is distorted and recommend a TS structure; given newly selected IS, TS and FS, make interpolation; Convert NEB results to dimer inputs. |
|neb_make.py | Interpolate between IS and FS, generate an initial NEB path|
|fix_slab_atoms.py| Fix the slabs atoms for frequency analysis|
|get_virb_free_energy.py|Calculate vibration free energy from the OUTCAR of  frequency analysis|
|get_virb_mode.py|Print the wavenums of vibration mode and extract a specific vibration mode|
|dist.py| Calculate the distance between two structures|

## References
| Name | Purpose|
| ---- | ---- |
|job_submission.md| File template for job submission, only for StepNode |