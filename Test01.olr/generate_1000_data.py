from __future__ import division, print_function
import numpy as np
import sys, os
import time
from multiprocessing import Pool

# Ensure the repository root (containing 'pyrads') is on sys.path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import pyrads
from scipy.integrate import simps

# Helper class for passing params to multiprocessing pool
class Dummy:
    pass

# Thermodynamic parameters setup
params = Dummy()
params.Rv = pyrads.phys.H2O.R  # Moist component
params.cpv = pyrads.phys.H2O.cp
params.Lvap = pyrads.phys.H2O.L_vaporization_TriplePoint
params.satvap_T0 = pyrads.phys.H2O.TriplePointT
params.satvap_e0 = pyrads.phys.H2O.TriplePointP
params.esat = lambda T: pyrads.Thermodynamics.get_satvps(T, params.satvap_T0, params.satvap_e0, params.Rv, params.Lvap)

params.R = pyrads.phys.air.R  # Dry component
params.cp = pyrads.phys.air.cp
params.ps_dry = 1e5  # Surface pressure of dry component

params.g = 9.8  # Surface gravity
params.cosThetaBar = 3. / 5.  # Average zenith angle used in 2stream eqns
params.RH = 1.  # Relative humidity

# Setup resolution (vertical, spectral)
N_press = 60
wavenr_min = 0.1  # [cm^-1]
wavenr_max = 3500. #
dwavenr = 0.01  # High spectral resolution
Tstrat = 150.  # Stratospheric temperature

# Setup range of temperatures, and if/where output is saved to:
n_samples = 1000
Ts_grid = np.linspace(200., 350., n_samples)

filename_txt = 'output_1000_data.txt'
filename_npz = 'output_1000_data.npz'
OUTDIR = os.path.dirname(os.path.abspath(__file__)) 
output_path_txt = os.path.join(OUTDIR, filename_txt)
output_path_npz = os.path.join(OUTDIR, filename_npz)

print(f"Generating {n_samples} samples...")
print(f"Text logs will be saved to: {output_path_txt}")
print(f"Final NPZ data will be saved to: {output_path_npz}")

# Initialize file with header
with open(output_path_txt, 'w') as f:
    f.write("wavenr_min,wavenr_max,dwave [cm^-1] = %.4f,%.4f,%.4f\n" % (wavenr_min, wavenr_max, dwavenr))
    f.write("N_press = %.1f\n" % N_press)
    f.write("\n")
    f.write("Ts_K,ps_bar,olr_Wm2\n")

# Function for parallel processing
def compute_data_for_temperature(Ts):
    # Setup grid for this temperature
    g = pyrads.SetupGrids.make_grid(Ts, Tstrat, N_press, wavenr_min, wavenr_max, dwavenr, params, RH=params.RH)
    
    # Compute optical thickness
    g.tau = pyrads.OpticalThickness.compute_tau_H2ON2(g.p, g.T, g.q, g, params, RH=params.RH)
    
    # Compute Planck functions etc
    T_2D = np.tile(g.T, (g.Nn, 1)).T  # [press x wave]
    g.B_surf = np.pi * pyrads.Planck.Planck_n(g.n, Ts)  # [wave]
    g.B = np.pi * pyrads.Planck.Planck_n(g.wave, T_2D)  # [press x wave]
    
    # Compute Profile
    Fplus_prof = np.zeros_like(g.p, dtype=np.float64)
    for i in range(len(g.p)):
        Fplus_spec = pyrads.Get_Fluxes.Fplus_alternative(i, g)
        Fplus_prof[i] = simps(Fplus_spec, g.n)
    
    # Compute OLR etc
    olr = Fplus_prof[0]   # OLR at top of atmosphere
    ps = g.p[0] / 1e5

    return Ts, ps, olr, g.p, g.T, g.q, Fplus_prof


# Parallel processing using Pool
def main():
    n_workers = 10  # Set number of parallel workers
    
    # Start multiprocessing pool
    with Pool(processes=n_workers) as pool:
        results = pool.map(compute_data_for_temperature, Ts_grid)
    
    T_list, p_list, q_list, Fplus_list = [], [], [], []
    data_ps_bar = []
    data_olr_Wm2 = []

    for Ts, ps, olr, p, T, q, Fplus_prof in results:
        data_ps_bar.append(ps)
        data_olr_Wm2.append(olr)
        
        T_list.append(T)
        p_list.append(p)
        q_list.append(q)
        Fplus_list.append(Fplus_prof)

        # Write to text file immediately (as backup/progress log)
        with open(output_path_txt, 'a') as f:
            f.write("%.4f,%.5f,%.8f\n" % (Ts, ps, olr))
    
    T_arr = np.stack(T_list, axis=0)           # (S,N)
    p_arr = np.stack(p_list, axis=0)           # (S,N)
    q_arr = np.stack(q_list, axis=0)           # (S,N)
    Fplus_arr = np.stack(Fplus_list, axis=0)   # (S,N)
    logp_arr = np.log(p_arr)

    # Save as NPZ
    print(f"Saving data to {output_path_npz}...")
    np.savez(output_path_npz,
             Ts_K=Ts_grid,
             ps_bar=np.array(data_ps_bar),
             olr_Wm2=np.array(data_olr_Wm2),
             T_arr=T_arr,
             p_arr=p_arr,
             q_arr=q_arr,
             Fplus_arr=Fplus_arr,
             logp_arr=logp_arr,
             wavenr_min=wavenr_min,
             wavenr_max=wavenr_max,
             dwavenr=dwavenr,
             N_press=N_press,
             Tstrat=Tstrat)
    
    print("Done.")

if __name__ == "__main__":
    main()
