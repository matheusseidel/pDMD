# ----------------------------------------------------------- #
#                    DMD - TIME MEASUREMENT                   #
# ----------------------------------------------------------- #

# Author:               Matheus Seidel (matheus.seidel@coc.ufrj.br)

# Description:
'''  
pDMD - Piecewise DMD - FEniCS Data - TIME MEASUREMENT
Considers pressure and velocity
Plots Time x N for different ranks
Measures only DMD computation + error time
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
ranks = [10, 20, 40, 100, 200]  # SVD/TLSQ ranks to test
par_exact = True        # Exact (boolean)
par_opt = True          # Opt (boolean)
N_i = 1                 # Initial number of subsets
N_f = 500               # Final number of subsets
N_step = 1              # Number of subsets step

# ------------------------- Data ---------------------------- #

Pressure_data_code = 'f_26'
Pressure_mesh_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/Mesh_data_pressure.vtk'
Pressure_data_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/solution_p.h5'

Velocity_data_code = 'f_20'
Velocity_mesh_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/Mesh_data_velocity.vtk'
Velocity_data_path = 'C:/Users/mathe/OneDrive/Doutorado/1_Data/FEniCS_Cilindro_2D/Cilindro_hdmf/solution_u.h5'

# ----------------- Reading function ------------------------- #

def read_h5_libmesh(filename, dataset):
    """
    Function used to read nodal values from H5 files.
    """
    h5_file = h5py.File(filename, "r")
    data = h5_file[(dataset)]
    data_array = np.array(data, copy=True)
    h5_file.close()
    return data_array

# ----------------- Reading pressure data ------------------- #

start_time_total = time.time()
current_t = 0 

mesh_pressure = meshio.read(Pressure_mesh_path)
pressure = mesh_pressure.point_data[Pressure_data_code]
print('Pressure data shape: ', pressure.shape)

num_nodes_p = pressure.shape[0]
num_time_steps = tf - ti

snapshots_p = np.zeros((num_nodes_p, num_time_steps))

for t in range(ti, tf):
    snapshots = read_h5_libmesh(Pressure_data_path, f'VisualisationVector/{t}')
    print(f'Reading pressure time step number {t}')
    snapshots_p[:, current_t] = snapshots[:, 0]
    current_t = current_t + 1

print(f'{snapshots_p.shape[1]} pressure snapshots were read')
print()

# ----------------- Reading velocity data ------------------- #

current_t = 0 

mesh_velocity = meshio.read(Velocity_mesh_path)
velocity = mesh_velocity.point_data[Velocity_data_code]
print('Velocity data shape: ', velocity.shape)

num_nodes_v = velocity.shape[0]

snapshots_v = np.zeros((num_nodes_v, num_time_steps))

for t in range(ti, tf):
    snapshots = read_h5_libmesh(Velocity_data_path, f'VisualisationVector/{t}')
    print(f'Reading velocity time step number {t}')
    snapshots_v[:, current_t] = snapshots[:, 0]
    current_t = current_t + 1

print(f'{snapshots_v.shape[1]} velocity snapshots were read')
print()

# ---------------------- TIME MEASUREMENT pDMD ----------------------- #

N_total = int(np.floor((N_f - N_i) / N_step)) + 1
N_dataset = N_i + np.arange(N_total) * N_step

# Pressure time measurements
Time_pressure = {rank: np.zeros(N_total) for rank in ranks}

# Velocity time measurements  
Time_velocity = {rank: np.zeros(N_total) for rank in ranks}

print("Starting time measurements...")
print()

for rank in ranks:
    par_svd = rank
    par_tlsq = rank
    
    print(f"Running rank = {rank}")
    print()
    
    # ---------------------- Pressure TIME ----------------------- #
    
    for N in range(N_i, N_f+1, N_step):
        N_snaps = math.floor(snapshots_p.shape[1]/N)
        
        t_start_dmd = time.time()
        
        current_t = 0
        snapshots_approx = np.zeros((num_nodes_p, num_time_steps))
        
        for n_part in range(0, N):
            partition_ti = n_part*N_snaps
            partition_tf = (n_part+1)*N_snaps
            
            dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
            dmd.fit(snapshots_p[:, partition_ti:partition_tf])
            
            n_steps = partition_tf - partition_ti
            snapshots_approx[:, current_t:current_t + n_steps] = dmd.reconstructed_data.real[:, :n_steps]
            current_t += n_steps
        
        E = np.linalg.norm(snapshots_p[:, 0:partition_tf]-snapshots_approx[:, 0:partition_tf], 'fro')/np.linalg.norm(snapshots_p[:, 0:partition_tf], 'fro')
        
        t_end_dmd = time.time()
        time_dmd = t_end_dmd - t_start_dmd
        
        idx = int((N - N_i) / N_step)
        Time_pressure[rank][idx] = time_dmd
        
        print(f'Rank {rank}, N={N}: Time={time_dmd:.2f}s, Error={E:.2e}')
    
    print()
    
    # ---------------------- Velocity TIME ----------------------- #
    
    for N in range(N_i, N_f+1, N_step):
        N_snaps = math.floor(snapshots_v.shape[1]/N)
        
        t_start_dmd = time.time()
        
        current_t = 0
        snapshots_approx = np.zeros((num_nodes_v, num_time_steps))
        
        for n_part in range(0, N):
            partition_ti = n_part*N_snaps
            partition_tf = (n_part+1)*N_snaps
            
            dmd = DMD(svd_rank=par_svd, tlsq_rank=par_tlsq, exact=par_exact, opt=par_opt)
            dmd.fit(snapshots_v[:, partition_ti:partition_tf])
            
            n_steps = partition_tf - partition_ti
            snapshots_approx[:, current_t:current_t + n_steps] = dmd.reconstructed_data.real[:, :n_steps]
            current_t += n_steps
        
        E = np.linalg.norm(snapshots_v[:, 0:partition_tf]-snapshots_approx[:, 0:partition_tf], 'fro')/np.linalg.norm(snapshots_v[:, 0:partition_tf], 'fro')
        
        t_end_dmd = time.time()
        time_dmd = t_end_dmd - t_start_dmd
        
        idx = int((N - N_i) / N_step)
        Time_velocity[rank][idx] = time_dmd
        
        print(f'Rank {rank}, N={N}: Velocity Time={time_dmd:.2f}s, Error={E:.2e}')
    
    print("----------------------------------------")
    print()

# ---------------------- Plotting ----------------------- #

mask = np.ones(N_total, dtype=bool)
if len(Time_pressure[ranks[0]]) > 0 and Time_pressure[ranks[0]][-1] == 0.0:
    mask[-1] = False

plt.figure(figsize=(12, 5))

# Pressure plot
plt.subplot(121)
colors = ['blue', 'green', 'orange', 'red', 'purple']
for i, rank in enumerate(ranks):
    plt.semilogy(N_dataset[mask], Time_pressure[rank][mask], color=colors[i], label=f'SVD/TLSQ rank {rank}', marker='o', markersize=3)
plt.xlabel('N')
plt.ylabel('Time (s)')
plt.title('Time x N - Pressure')
plt.legend()
plt.grid(True, alpha=0.3)

# Velocity plot
plt.subplot(122)
for i, rank in enumerate(ranks):
    plt.semilogy(N_dataset[mask], Time_velocity[rank][mask], color=colors[i], label=f'SVD/TLSQ rank {rank}', marker='s', markersize=3)
plt.xlabel('N')
plt.ylabel('Time (s)')
plt.title('Time x N - Velocity')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'Time_x_N_{par_exact}_{par_opt}_{N_i}-{N_f}_{N_step}_ylog.png', dpi=300, bbox_inches='tight')

# ---------------------- Save TXT files ----------------------- #

for rank in ranks:
    # Pressure
    with open(f'Time_x_N_P_{rank}_{rank}_{par_exact}_{par_opt}_{N_i}-{N_f}_{N_step}-N_dataset.txt', 'w') as txt:
        txt.write("\n".join(str(x) for x in N_dataset))
    
    with open(f'Time_x_N_P_{rank}_{rank}_{par_exact}_{par_opt}_{N_i}-{N_f}_{N_step}-Time_dataset.txt', 'w') as txt:
        txt.write("\n".join(str(x) for x in Time_pressure[rank]))
    
    # Velocity
    with open(f'Time_x_N_V_{rank}_{rank}_{par_exact}_{par_opt}_{N_i}-{N_f}_{N_step}-N_dataset.txt', 'w') as txt:
        txt.write("\n".join(str(x) for x in N_dataset))
    
    with open(f'Time_x_N_V_{rank}_{rank}_{par_exact}_{par_opt}_{N_i}-{N_f}_{N_step}-Time_dataset.txt', 'w') as txt:
        txt.write("\n".join(str(x) for x in Time_velocity[rank]))

end_time_total = time.time()
total_elapsed_time = end_time_total - start_time_total
print(f"Total elapsed time (including data reading): {total_elapsed_time:.2f}s")
