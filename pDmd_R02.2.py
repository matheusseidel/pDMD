# ----------------------------------------------------------- #
#                            DMD                              #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
pDMD - Piecewise DMD - FEniCS Data
Considers only longitudinal velocity
Plots Error x N
Code does not save the DMD modes or reconstruction
'''

# ----------------------------------------------------------- #

from pydmd import DMD
import h5py
import meshio
import os
import numpy as np
import math
import matplotlib.pyplot as plt
import time

# ------------------- Parameter inputs ---------------------- #

ti = 10                 # Initial timestep read
tf = 5000               # Final timestep read (max=5000)
par_svd = 100            # SVD rank
par_tlsq = 100           # TLSQ rank
par_exact = True        # Exact (boolean)
par_opt = True          # Opt (boolean)
Velocity_modes = 1      # Run velocity dmd modes? 1 = Y, 0 = N
Velocity_snaps = 1      # Run velocity dmd reconstruction? 1 = Y, 0 = N
N_i = 1                 # Initial number of subsets
N_f = 25               # Final number of subsets
N_step = 1              # Number of subsets step

# ------------------------- Data ---------------------------- #

Velocity_data_code = 'f_20'
Velocity_mesh_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/Mesh_data_velocity.vtk'
Velocity_data_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/solution_u.h5'

# ----------------- Reading velocity data ------------------- #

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

start_time = time.time()
current_t = 0 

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

print(f'{snapshots_v.shape[1]} Velocity snapshots were read')
print()

# ---------------------- Velocity DMD ----------------------- #

N_total = int(np.floor((N_f - N_i) / N_step)) + 1
N_dataset = N_i + np.arange(N_total) * N_step
Error_dataset = np.zeros(N_total)

for N in range(N_i, N_f, N_step):
    N_snaps = math.floor(snapshots_v.shape[1]/N)
    print(f'N_snaps = {N_snaps}')
    print(f'Snapshots read shape: {snapshots_v.shape}')

    current_t = 0

    snapshots_approx = np.zeros((num_nodes, num_time_steps))

    for n_part in range(0, N):
        partition_ti = n_part*N_snaps
        partition_tf = (n_part+1)*N_snaps

        print()
        print(f'Running subset {n_part}/{N}')
        print(f'subset_ti = {partition_ti}')
        print(f'subset_tf = {partition_tf}')
        print()

        dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
        dmd.fit(snapshots_v[:, partition_ti:partition_tf])
        print()

        # ------------------- Create directory for saving data ------------------- #
        '''if n_part == 0:
            directory = os.path.exists(f'Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N}')
            if directory == True:
                print(f'Directory Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N} already exists')
            else:
                os.mkdir(f'Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N}')'''

        # ------------------- Saving dmd modes as vtk ------------------- #
        '''if Velocity_modes == 1:
            print('DMD modes matrix shape:')
            print(dmd.modes.shape)
            num_modes=dmd.modes.shape[1]
            
            for n in range(0, num_modes):
                print(f'Writing dynamic mode number {n}')
                mode = dmd.modes.real[:, n]
                mesh_velocity.point_data[Velocity_data_code] = mode
                mesh_velocity.write(f'Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N}/Subset_{n_part}_Mode_{n}.vtk')
            print()'''

        # ------------------- Saving dmd snapshots as vtk ------------------- #
        '''if Velocity_snaps == 1:
            print('DMD reconstruction matrix shape:')
            print(dmd.reconstructed_data.real.T.shape)
            
            for t in range(0, partition_tf-partition_ti):
                print(f'Writing dmd timestep number {t}')
                step = dmd.reconstructed_data.real[:, t]
                mesh_velocity.point_data[Velocity_data_code] = step
                mesh_velocity.write(f'Dmd - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N}/DMD_timestep_{current_t}.vtk')
                snapshots_approx[:, current_t] = step
                current_t = current_t + 1
            print()'''

        n_steps = partition_tf - partition_ti
        snapshots_approx[:, current_t:current_t + n_steps] = dmd.reconstructed_data.real[:, :n_steps]
        current_t += n_steps

    E = np.linalg.norm(snapshots_v[:, 0:partition_tf]-snapshots_approx[:, 0:partition_tf], 'fro')/np.linalg.norm(snapshots_v[:, 0:partition_tf], 'fro')
    print(f'Error for {N} subsets: {E}')
    idx = int((N - N_i) / N_step)
    Error_dataset[idx] = E

print()
print(N_dataset)
print()
print(Error_dataset)

mask = np.ones(len(Error_dataset), dtype=bool)
if len(Error_dataset) > 0 and Error_dataset[-1] == 0.0:
    mask[-1] = False

plt.plot(N_dataset[mask], Error_dataset[mask], color="blue")
plt.yscale("log")
plt.xlabel('N')
plt.ylabel('Error')
plt.title('Error x N')
plt.savefig(f'Error x N - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N_i}-{N_f}_{N_step}_ylog')

with open(f'Error x N - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N_i}-{N_f}_{N_step}-N_dataset.txt', 'w') as txt:
    txt.write("\n".join(str(x) for x in N_dataset))

with open(f'Error x N - V_{par_svd}_{par_tlsq}_{par_exact}_{par_opt}_{N_i}-{N_f}_{N_step}-Error_dataset.txt', 'w') as txt:
    txt.write("\n".join(str(x) for x in Error_dataset))

end_time = time.time()
elapsed_time = end_time - start_time
print("Elapsed time: ", elapsed_time)