# DEM Solver: OpenMP Build, Usage, and Optimization Flags Guide

This project contains a 3D Discrete Element Method (DEM) solver in `dem_solver.cpp`.
The solver now supports command-line run modes, analytical verification outputs, and internal profiling.

## 1) Build in Terminal

Use `g++` (not `gcc`) so C++ and OpenMP runtime libraries are linked correctly.

### Option A: Build with Makefile

```bash
make clean
make
```

### Option B: Portable release build

```bash
g++ -O3 -fopenmp -std=c++17 dem_solver.cpp -o dem_solver
```

### Option C: Host-tuned HPC build

```bash
g++ -O3 -march=native -mtune=native -fopenmp -std=c++17 -DNDEBUG dem_solver.cpp -o dem_solver_hpc
```

### Option D: Host-tuned + link-time optimization

```bash
g++ -O3 -march=native -mtune=native -flto -fopenmp -std=c++17 -DNDEBUG dem_solver.cpp -o dem_solver_hpc
```

### Option E: Debug/perf-investigation build

```bash
g++ -O0 -g -fno-omit-frame-pointer -fopenmp -std=c++17 dem_solver.cpp -o dem_solver_dbg
```

If older toolchains show `std::filesystem` linker errors:

```bash
g++ -O3 -fopenmp -std=c++17 dem_solver.cpp -lstdc++fs -o dem_solver
```

## 2) Optimization Flag Reference (Compile-Time)

- `-O3`: aggressive compiler optimization
- `-march=native`: enable CPU-specific ISA/vector instructions
- `-mtune=native`: tune scheduling/latency for local CPU
- `-fopenmp`: enable OpenMP multithreading
- `-flto`: link-time optimization across translation units
- `-DNDEBUG`: disable debug assertions in release builds
- `-fno-omit-frame-pointer`: easier profiling stack traces

Optional aggressive flags (validate numerics before submission):
- `-ffast-math`: faster floating-point transforms, can change numerical behavior
- `-funroll-loops`: may improve hot loops on some CPUs

Useful diagnostics flags while tuning:
- `-fopt-info-vec-optimized`: report vectorized loops
- `-fopt-info-vec-missed`: report loops that failed to vectorize

## 3) CLI Usage in Terminal

Show all options:

```bash
./dem_solver --help
```

Main modes:
- `settling`
- `free-fall`
- `constant-velocity`
- `bounce`
- `free-fall-dt-sweep`

Common runtime controls from terminal:
- `--N`
- `--num-threads`
- `--steps`
- `--dt`
- `--t-final`
- `--output-every`
- `--snapshot-every`
- `--output-root`
- `--use-cell-list` / `--no-cell-list`
- `--cell-size`

## 4) Assignment-Oriented Run Commands

### Verification test 1: free fall (N=1, gravity enabled)

```bash
./dem_solver --mode free-fall --dt 1e-4 --t-final 0.2 --output-root results/free_fall
```

### Verification test 2: constant velocity (N=1, gravity disabled)

```bash
./dem_solver --mode constant-velocity --dt 1e-4 --t-final 0.2 --output-root results/constant_velocity
```

### Verification test 3: bounce on bottom wall (N=1)

```bash
./dem_solver --mode bounce --dt 1e-4 --t-final 1.2 --output-root results/bounce
```

### Error vs timestep data for free fall

```bash
./dem_solver --mode free-fall-dt-sweep --dt-list 1e-3,5e-4,2.5e-4,1.25e-4 --t-final 0.2 --output-root results/free_fall_dt_sweep
```

### Neighbor-search candidate pairs comparison

Cell list:

```bash
./dem_solver --mode settling --N 1000 --steps 2000 --num-threads 8 --use-cell-list 1 --output-root results/pairs_cell
```

All pairs:

```bash
./dem_solver --mode settling --N 1000 --steps 2000 --num-threads 8 --no-cell-list --output-root results/pairs_all
```

## 5) Runtime Optimization Flags and Environment Variables

Set OpenMP behavior explicitly in terminal:

```bash
export OMP_NUM_THREADS=16
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_DYNAMIC=false
export OMP_SCHEDULE=static
./dem_solver --mode settling --N 5000 --steps 20000 --output-every 500 --snapshot-every 0 --output-root results/production
```

Notes:
- `OMP_PROC_BIND=close` is usually good for cache locality
- `OMP_PROC_BIND=spread` can help on some many-core systems
- `OMP_DYNAMIC=false` avoids runtime thread-count changes

Optional GNU affinity control:

```bash
export GOMP_CPU_AFFINITY="0-15"
```

NUMA-aware launch (if available):

```bash
numactl --cpunodebind=0 --membind=0 ./dem_solver --mode settling --N 5000 --num-threads 16 --steps 20000 --output-root results/numa_node0
```

## 6) Automation for Scaling Studies (Sections 10 and 14)

Example bash loop for `N = 200, 1000, 5000` and multiple thread counts:

```bash
for n in 200 1000 5000; do
  for t in 1 2 4 8 16; do
    out="results/scaling/N${n}_T${t}"
    /usr/bin/time -f "N=${n},T=${t},elapsed_s=%e" \
      ./dem_solver --mode settling --N "${n}" --num-threads "${t}" \
      --steps 20000 --output-every 500 --snapshot-every 0 --output-root "${out}"
  done
done
```

Use the measured elapsed times to compute:
- Speedup: `S(p) = T(1) / T(p)`
- Efficiency: `E(p) = S(p) / p`

## 7) Output and Profiling Data Produced by the Solver

General output layout for each run root:

```text
<output-root>/
  csv/
    dem_diagnostics.csv
    particles_step_XXXXXX.csv
    ...
  vtk/
    particles_step_XXXXXX.vtk
    ...
  particles_timeseries.pvd
```

`dem_diagnostics.csv` includes:
- `step`
- `time`
- `kinetic_energy`
- `candidate_pairs`
- `particle0_z`

Additional mode-specific CSV files:
- `free_fall_height_vs_time.csv`
- `constant_velocity_height_vs_time.csv`
- `bounce_height_vs_time.csv`
- `free_fall_analytical_error.csv`
- `free_fall_error_vs_dt.csv` (from sweep mode)

Console profiling summary includes cumulative time in:
- `reset_forces_with_gravity`
- `compute_particle_contacts`
- `compute_wall_contacts`
- `integrate_particles`
- total and average candidate pairs examined

## 8) Post-Processing

Open `<output-root>/particles_timeseries.pvd` in ParaView to visualize snapshots.
Use CSV outputs for publication-quality plots:
- kinetic energy vs time
- bouncing particle height vs time
- free-fall analytical error vs time and error vs timestep
- speedup and efficiency vs thread count
