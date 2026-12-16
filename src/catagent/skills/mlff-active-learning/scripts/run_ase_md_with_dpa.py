"""
Run structure relaxation (cell is also relaxed) or MD simulation with DPA force field.
Usage:

# Run structure relaxation, both cell shape and volume is changed. 
# Corresponding to VASP ISIF = 3
python3 run_ase_npt_md_with_dpa.py --pt frozen.pth \
    --save_name TiO2_opt \
    --infile POSCAR_TiO2 \
    opt --fmax 0.05

# Run structure relaxation, cell volume is fixed,
# corresponding to vasp ISIF = 4
python3 run_ase_npt_md_with_dpa.py --pt frozen.pth \
    --save_name SiO2_opt \
    --infile POSCAR_SiO2 \
    opt --fmax 0.05 --constant_volume

# Run NPT MD, 500K, 0.001 GPa 
python3 run_ase_npt_md_with_dpa.py --pt frozen.pth \
      --save_name Si_MD \
      --infile POSCAR_Si \
      md --ensemble NPT -t 500 -p 0.001 \
      --dt 2.0 --nsteps 2000 --log_interval 20

# run NVT md
python3 run_ase_npt_md_with_dpa.py --pt frozen.pth \
      --save_name Si_MD \
      --infile POSCAR_Si \
      md --ensemble NVT -t 500 --dt 2.0 --nsteps 2000 --log_interval 20
"""

from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase import Atoms, units
from ase.io.trajectory import Trajectory
from ase.filters import FrechetCellFilter
from ase.optimize import LBFGS
from deepmd.calculator import DP as DPCalculator

import argparse 

def run_NPT(atoms:Atoms,
            nsteps:int,
            dt:float,
            T:float,
            p:float,
            save_name:str,
            log_interval:int):
    MaxwellBoltzmannDistribution(atoms, temperature_K=T)
    try:
        from ase.md.nose_hoover_chain import IsotropicMTKNPT
        dyn = IsotropicMTKNPT(atoms=atoms,
                            timestep=dt*units.fs,
                            temperature_K=T,
                            pressure_au=p * units.GPa,
                            tdamp=100 * units.fs,
                            pdamp=1000 * units.fs,
                            logfile = f"{save_name}.log",
                            loginterval = log_interval)
    except ImportError as e:
        from ase.md.nptberendsen import NPTBerendsen
        dyn = NPTBerendsen(
            atoms = atoms,
            timestep = dt * units.fs,
            temperature_K = T,
            pressure_au= p * units.GPa,
            taut = 100 * units.fs,
            taup = 1000 * units.fs,
            compressibility_au = 4.5e-5/units.bar,
            logfile = f"{save_name}.log",
            loginterval = log_interval
        )

    traj = Trajectory(f"{save_name}.traj", 'w', atoms = atoms)
    dyn.attach(traj.write, interval = log_interval)
    dyn.run(nsteps)

def run_NVT(atoms:Atoms,
            nsteps:int,
            dt:float,
            T:float,
            save_name:str,
            log_interval:int):
    MaxwellBoltzmannDistribution(atoms, temperature_K=T)
    try:
        from ase.md.nose_hoover_chain import NoseHooverChainNVT
        dyn = NoseHooverChainNVT(atoms=atoms,
                                 timestep = dt * units.fs,
                                 temperature_K=T,
                                 tdamp=100*dt*units.fs,
                                 logfile=f"{save_name}.log", 
                                 loginterval=log_interval)
    except Exception as e:
        from ase.md.nvtberendsen import NVTBerendsen
        dyn = NVTBerendsen(atoms=atoms,
                           timestep=dt * units.fs,
                           temperature_K=T,
                           taut = 100 * units.fs,
                           logfile = f"{save_name}.log",
                           loginterval = log_interval 
                           )  
    traj = Trajectory(f"{save_name}.traj", 'w', atoms = atoms)
    dyn.attach(traj.write, interval = log_interval)
    dyn.run(nsteps)
    


parser = argparse.ArgumentParser(description="Run structure relaxation (cell is also relaxed) or NPT/NVT MD simulation with DPA force field.")
parser.add_argument("--pt", type=str, required=True, help="The path to DPA checkpoint file.")
parser.add_argument("--save_name", type=str, required=True, help="Prefix of the *.traj and *.log file names.")
parser.add_argument("--infile", type=str, required=True, help="File name of input POSCAR.")

subparsers = parser.add_subparsers(dest='task', help='Task type, run structure relaxation or MD.')

opt_parser = subparsers.add_parser('opt', help='Structure relaxation.')
opt_parser.add_argument("--fmax", type=float, default=0.08, help="Force convergence criterion (eV/A). Default 0.08.")
opt_parser.add_argument("--nsteps", type=int, default=100, help="Max relaxation steps. Default 100." )
opt_parser.add_argument("--constant_volume", action='store_true', help='Project out the diagonal elements of the virial tensor to allow relaxations at constant volume, e.g. for mapping out an energy-volume curve.')
opt_parser.add_argument("--hydrostatic_strain", action='store_true', help='Constrain the cell by only allowing hydrostatic deformation. The virial tensor is replaced by np.diag([np.trace(virial)]*3).')

md_parser = subparsers.add_parser('md', help='NPT/NVT MD simulation.')
md_parser.add_argument("--ensemble",  
                       choices=("NVT", "NPT"),
                       help="Ensemble of MD, NVT or NPT.")
md_parser.add_argument("-t", "--temperature", type=float, help="MD temperature (K).")
md_parser.add_argument("-p", "--pressure", type=float, help="MD pressure (GPa).")
md_parser.add_argument("--dt", type=float, default=2.0, help="MD time step (fs). Default 2.0.")
md_parser.add_argument("--nsteps",  type=int, help="The number of MD steps.")
md_parser.add_argument("--log_interval",  type=int, default=20, help="The step interval between two system snapshots and two log prints. Default 20.")

args = parser.parse_args()

dp_calc = DPCalculator(args.pt)
save_name = args.save_name
atoms = read(args.infile)
atoms.calc = dp_calc 

if args.task == 'opt':
    fcf = FrechetCellFilter(atoms, 
                            hydrostatic_strain=args.hydrostatic_strain, 
                            constant_volume=args.constant_volume)
    traj = Trajectory(f"{save_name}.traj", 'w', properties=['energy', 'forces'])
    opt = LBFGS(fcf, logfile=f"{save_name}.log", trajectory=traj, maxstep=0.1)
    opt.run(fmax=args.fmax, steps=args.nsteps)
else:
    if args.ensemble == "NPT":
        run_NPT(atoms=atoms, 
                nsteps=args.nsteps, 
                dt=args.dt, 
                T=args.temperature, 
                p=args.pressure,
                save_name=args.save_name,
                log_interval=args.log_interval) 
    else:
        run_NVT(atoms=atoms,
                nsteps=args.nsteps, 
                dt=args.dt, 
                T=args.temperature,
                save_name=args.save_name,
                log_interval=args.log_interval)
    

