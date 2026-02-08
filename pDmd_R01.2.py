# ----------------------------------------------------------- #
#                            DMD                              #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
pDMD - Piecewise DMD - FEniCS Data
Considers only longitudinal velocity
Basic pDMD:
- Runs DMD on each subset and saves modes and snapshots
- Fixed number of subsets
- Calculates the global error
- Measures the total elapsed time for running the code (including reading)
'''

# ----------------------------------------------------------- #

from pydmd import DMD
import h5py
import meshio
import os
import numpy as np
import math
import time

# ------------------- Parameter inputs ---------------------- #

ti = 10                 # Initial timestep read
tf = 5000               # Final timestep read (max=5000)
par_svd = 100           # SVD rank
par_tlsq = 100          # TLSQ rank
par_exact = True        # Exact (boolean)
par_opt = True          # Opt (boolean)
Velocity_modes = 1      # Run velocity dmd modes? 1 = Y, 0 = N
Velocity_snaps = 1      # Run velocity dmd reconstruction? 1 = Y, 0 = N
N = 1                   # Pre-defined number of subsets

# ------------------------- Data ---------------------------- #

Velocity_data_code = 'f_20'
Velocity_mesh_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/Mesh_data_velocity.vtk'
Velocity_data_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/solution_u.h5'

# ----------------- Reading pressure data ------------------- #

def read_h5_libmesh(filename, dataset):
    """
    Function used to read nodal values from H5 files.

    Parameters
    ----------
    filename : str
        String containing the filename for reading files in h5 (libMesh and EdgeCFD).
    dataset : str
        String containing the dataset desired.

    Returns
    -------
    array : np.array
        Numpy array containing nodal values.
    """
    h5_file = h5py.File(filename, "r")
    data = h5_file[(dataset)]
    data_array = np.array(data, copy=True)
    h5_file.close()
    return data_array

# ----------------- Reading velocity data ------------------- #

current_t = 0 
start_time = time.time()

if Velocity_modes == 1 or Velocity_snaps == 1:
    mesh_velocity = meshio.read(Velocity_mesh_path)
    velocity = mesh_velocity.point_data[Velocity_data_code]
    print('Velocity data shape: ', velocity.shape)
    
    num_nodes = velocity.shape[0]
    num_time_steps = tf - ti

    snapshots_v = np.zeros((num_nodes, num_time_steps))

    for t in range(ti, tf):
        snapshots = read_h5_libmesh(Velocity_data_path, f'VisualisationVector/{t}')
        print(f'Reading time step number {t}')
        snapshots_v[:, current_t] = snapshots[:, 0]
        current_t = current_t + 1

    print(f'{snapshots_v.shape[1]} velocity snapshots were read')
    print()

    N_snaps = math.floor(snapshots_v.shape[1]/N)
    print(f'Number of subsets = {N}')
    print(f'Number of snaps per subset = {N_snaps}')
    print(f'Snapshots read shape: {snapshots_v.shape}')

    # ---------------------- Velocity DMD ----------------------- #

    current_t = 0

    snapshots_recon = np.zeros((num_nodes, num_time_steps))

    for n_part in range(0, N):
        partition_ti = n_part*N_snaps
        partition_tf = (n_part+1)*N_snaps

        print()
        print(f'Running subset N = {n_part}')
        print(f'subset_ti = {partition_ti}')
        print(f'subset_tf = {partition_tf}')
        print()

        dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
        dmd.fit(snapshots_v[:, partition_ti:partition_tf])
        print()
        if n_part == 0:
            directory = os.path.exists(f'Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N}')
            if directory == True:
                print(f'Directory Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N} already exists')
            else:
                os.mkdir(f'Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N}')

        if Velocity_modes == 1:
            print('DMD modes matrix shape:')
            print(dmd.modes.shape)
            num_modes=dmd.modes.shape[1]
            
            for n in range(0, num_modes):
                print(f'Writing dynamic mode number {n}')
                mode = dmd.modes.real[:, n]
                mesh_velocity.point_data[Velocity_data_code] = mode
                mesh_velocity.write(f'Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N}/Subset_{n_part}_Mode_{n}.vtk')
            print()

        if Velocity_snaps == 1:
            print('DMD reconstruction matrix shape:')
            print(dmd.reconstructed_data.real.T.shape)
            
            for t in range(0, partition_tf-partition_ti):
                print(f'Writing dmd timestep number {t}')
                step = dmd.reconstructed_data.real[:, t]
                mesh_velocity.point_data[Velocity_data_code] = step
                mesh_velocity.write(f'Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N}/DMD_timestep_{current_t}.vtk')
                snapshots_recon[:, current_t] = step
                current_t = current_t + 1
            print()

E = np.linalg.norm(snapshots_v[:, 0:partition_tf]-snapshots_recon[:, 0:partition_tf], 'fro')/np.linalg.norm(snapshots_v[:, 0:partition_tf], 'fro')
print(f'Error: {E}')

with open(f'Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N}/Error_v.txt', 'w') as error_v:
    error_txt = str(E)
    error_v.write(error_txt)

end_time = time.time()

elapsed_time = end_time - start_time
print("Elapsed time: ", elapsed_time) 

with open(f'Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N}/time.txt', 'w') as time_count:
    T = str(elapsed_time)
    time_count.write('Elapsed time: ' + T + '\n')

