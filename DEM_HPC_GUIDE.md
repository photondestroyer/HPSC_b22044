# DEM Solver: OpenMP Build and HPC Usage Guide

This project contains a 3D Discrete Element Method (DEM) settling solver in `dem_solver.cpp`.
The code has been updated for cleaner output management and stronger CPU/OpenMP performance.

## 1) Compile for OpenMP and High Performance

Use `g++` (not `gcc`) so C++ standard library and OpenMP are linked correctly.

```bash
g++ -O3 -march=native -fopenmp -std=c++17 dem_solver.cpp -o dem_solver_hpc
```

Recommended flags:
- `-O3`: Aggressive optimization
- `-march=native`: CPU-specific vectorization/instruction tuning
- `-fopenmp`: Enable OpenMP multithreading
- `-std=c++17`: Required for `std::filesystem`

If your system uses an older GNU toolchain and `std::filesystem` link errors appear, add:

```bash
g++ -O3 -march=native -fopenmp -std=c++17 dem_solver.cpp -lstdc++fs -o dem_solver_hpc
```

## 2) Run

```bash
./dem_solver_hpc
```

The simulation parameters are currently configured inside `main()`.
Key runtime controls include:
- `params.N`
- `params.steps`
- `params.dt`
- `params.num_threads`
- `params.output_every`
- `params.snapshot_every`
- `params.use_cell_linked_list`
- `params.cell_size`
- `params.output_root`

## 3) Output Directory Layout

All generated results are written under a dedicated root directory:

```text
results/
  csv/
    dem_diagnostics.csv
    particles_step_000000.csv
    ...
  vtk/
    particles_step_000000.vtk
    ...
  particles_timeseries.pvd
```

Notes:
- CSV diagnostics and snapshot tables are in `results/csv/`
- VTK snapshots are in `results/vtk/`
- ParaView time-series file is `results/particles_timeseries.pvd`
- The PVD references VTK files using relative paths (`vtk/...`) for portable post-processing

## 4) Performance-Oriented Features in the Code

The current implementation includes several HPC-focused improvements:

1. OpenMP parallel loops
- Force initialization, contact evaluation, wall contacts, integration, and kinetic energy are parallelized.

2. Reused contact scratch buffers
- Thread-local force buffers are allocated once and reused each step (`ContactScratch`), avoiding repeated large allocations.

3. Cell-linked list neighbor search
- Contact search defaults to a cell-linked list, reducing complexity from all-pairs behavior for larger particle counts.

4. Reduced per-contact damping overhead
- A damping prefactor from restitution is precomputed; per-contact damping then uses only `sqrt(m_eff)`.

5. Fewer memory passes per step
- Force reset and gravity application are merged into one parallel pass (`reset_forces_with_gravity`).

6. Directory-safe output writes
- Output directories are created up front via `std::filesystem::create_directories`.

## 5) Practical HPC Tuning Tips

1. Start with CPU binding and thread control

```bash
export OMP_NUM_THREADS=10
export OMP_PROC_BIND=close
export OMP_PLACES=cores
./dem_solver_hpc
```

2. Tune cell size for contact search
- Good first guess: `cell_size` near particle diameter.
- Too small: many cells and overhead.
- Too large: too many candidates per cell.

3. Increase `output_every` and `snapshot_every` for production runs
- Frequent file output can dominate runtime.

4. Verify scaling
- Test wall-clock time at several thread counts (1, 2, 4, 8, ...).

## 6) Post-Processing

Open `results/particles_timeseries.pvd` in ParaView to visualize the snapshot sequence.
