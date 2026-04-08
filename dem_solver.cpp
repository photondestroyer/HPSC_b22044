#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef _OPENMP
inline int omp_get_max_threads() { return 1; }
inline int omp_get_thread_num() { return 0; }
inline void omp_set_num_threads(int) {}
inline void omp_set_dynamic(int) {}
#endif

// Small 3D vector utility used for positions, velocities, and forces.
struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

    Vec3& operator+=(const Vec3& other) {
        x += other.x;
        y += other.y;
        z += other.z;
        return *this;
    }

    Vec3& operator-=(const Vec3& other) {
        x -= other.x;
        y -= other.y;
        z -= other.z;
        return *this;
    }
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) {
    return Vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}

inline Vec3 operator-(const Vec3& a, const Vec3& b) {
    return Vec3(a.x - b.x, a.y - b.y, a.z - b.z);
}

inline Vec3 operator*(const Vec3& a, double s) {
    return Vec3(a.x * s, a.y * s, a.z * s);
}

inline Vec3 operator*(double s, const Vec3& a) {
    return a * s;
}

inline Vec3 operator/(const Vec3& a, double s) {
    return Vec3(a.x / s, a.y / s, a.z / s);
}

inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline double norm2(const Vec3& a) {
    return dot(a, a);
}

struct Particle {
    Vec3 x;  // Position
    Vec3 v;  // Velocity
    Vec3 f;  // Total force
    double m = 1.0;
    double R = 0.01;
};

struct SimulationParams {
    std::size_t N = 200;

    // Box bounds: 0 <= x <= Lx, 0 <= y <= Ly, 0 <= z <= Lz
    double Lx = 1.0;
    double Ly = 1.0;
    double Lz = 1.0;

    // Normal contact spring stiffness.
    double kn = 2.0e4;

    // Coefficients of restitution used to derive dashpot damping.
    // e = 1 is perfectly elastic, smaller e values dissipate more impact energy.
    double restitution_pp = 0.65;  // Particle-particle restitution
    double restitution_pw = 0.75;  // Particle-wall restitution

    Vec3 gravity = Vec3(0.0, 0.0, -9.81);

    double dt = 2.0e-6;
    int steps = 400000;
    int output_every = 500;
    int snapshot_every = 4000;

    // Requested OpenMP thread count (used when compiled with -fopenmp).
    int num_threads = 4;

    bool use_cell_linked_list = true;
    double cell_size = 0.05;  // Should be >= typical contact diameter.

    // Root directory where diagnostics, snapshots, and time-series files are written.
    std::string output_root = "results";
};

struct CellLinkedList {
    int nx = 1;
    int ny = 1;
    int nz = 1;
    std::vector<int> head;
    std::vector<int> next;
    std::vector<int> particle_cell;
};

// Reusable scratch storage used by contact force kernels.
struct ContactScratch {
    int n_particles = 0;
    int n_threads = 0;
    std::vector<Vec3> thread_forces;
};

struct OutputPaths {
    std::string root_dir;
    std::string csv_dir;
    std::string vtk_dir;
    std::string diagnostics_csv;
    std::string pvd_file;
};

inline double clamp_double(double v, double lo, double hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

inline int clamp_int(int v, int lo, int hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

inline int flatten_cell(int cx, int cy, int cz, int nx, int ny) {
    return (cz * ny + cy) * nx + cx;
}

inline void unflatten_cell(int c, int nx, int ny, int& cx, int& cy, int& cz) {
    cz = c / (nx * ny);
    const int rem = c - cz * nx * ny;
    cy = rem / nx;
    cx = rem - cy * nx;
}

OutputPaths make_output_paths(const std::string& root_dir) {
    OutputPaths out;
    out.root_dir = root_dir;
    out.csv_dir = root_dir + "/csv";
    out.vtk_dir = root_dir + "/vtk";
    out.diagnostics_csv = out.csv_dir + "/dem_diagnostics.csv";
    out.pvd_file = out.root_dir + "/particles_timeseries.pvd";
    return out;
}

bool ensure_output_directories(const OutputPaths& out) {
    std::error_code ec;

    std::filesystem::create_directories(out.csv_dir, ec);
    if (ec) {
        std::cerr << "Failed to create output directory " << out.csv_dir << ": " << ec.message() << "\n";
        return false;
    }

    ec.clear();
    std::filesystem::create_directories(out.vtk_dir, ec);
    if (ec) {
        std::cerr << "Failed to create output directory " << out.vtk_dir << ": " << ec.message() << "\n";
        return false;
    }

    return true;
}

void resize_contact_scratch(ContactScratch& scratch, int n_particles, int n_threads) {
    if (scratch.n_particles == n_particles && scratch.n_threads == n_threads) {
        return;
    }

    scratch.n_particles = n_particles;
    scratch.n_threads = n_threads;
    scratch.thread_forces.assign(
        static_cast<std::size_t>(n_particles) * static_cast<std::size_t>(n_threads), Vec3(0.0, 0.0, 0.0));
}

inline void reset_forces_with_gravity(std::vector<Particle>& particles, const Vec3& g) {
    const int n = static_cast<int>(particles.size());

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        const double m = particles[i].m;
        particles[i].f = Vec3(m * g.x, m * g.y, m * g.z);
    }
}

inline double damping_prefactor_from_restitution(double restitution, double kn) {
    if (kn <= 0.0) {
        return 0.0;
    }

    // zeta = -ln(e) / sqrt(pi^2 + ln(e)^2), gamma_n = (2 zeta sqrt(k_n)) * sqrt(m_eff)
    constexpr double pi = 3.14159265358979323846;
    const double e = clamp_double(restitution, 1.0e-4, 0.999999);
    const double ln_e = std::log(e);
    const double zeta = -ln_e / std::sqrt(pi * pi + ln_e * ln_e);
    return 2.0 * zeta * std::sqrt(kn);
}

inline double normal_damping_from_restitution(double restitution, double kn, double m_eff) {
    if (m_eff <= 0.0) {
        return 0.0;
    }

    const double prefactor = damping_prefactor_from_restitution(restitution, kn);
    return prefactor * std::sqrt(m_eff);
}

// Required function: initialize particles for a standard settling experiment.
void initialize_particles(std::vector<Particle>& particles, const SimulationParams& params) {
    particles.clear();
    particles.resize(params.N);

    const double radius = 0.02;
    const double density = 2500.0;
    constexpr double pi = 3.14159265358979323846;
    const double mass = density * (4.0 / 3.0) * pi * radius * radius * radius;

    // Place particles on a jittered lattice in the upper half of the domain.
    const int n_per_dim = static_cast<int>(std::ceil(std::cbrt(static_cast<double>(params.N))));

    const double x_min = radius + 0.03 * params.Lx;
    const double x_max = params.Lx - radius - 0.03 * params.Lx;
    const double y_min = radius + 0.03 * params.Ly;
    const double y_max = params.Ly - radius - 0.03 * params.Ly;
    const double z_min = std::max(radius + 0.02 * params.Lz, 0.55 * params.Lz);
    const double z_max = params.Lz - radius - 0.03 * params.Lz;

    const double dx = (n_per_dim > 1) ? (x_max - x_min) / static_cast<double>(n_per_dim - 1) : 0.0;
    const double dy = (n_per_dim > 1) ? (y_max - y_min) / static_cast<double>(n_per_dim - 1) : 0.0;
    const double dz = (n_per_dim > 1) ? (z_max - z_min) / static_cast<double>(n_per_dim - 1) : 0.0;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> jitter(-0.10 * radius, 0.10 * radius);
    std::uniform_real_distribution<double> vel_perturb(-0.02, 0.02);

    std::size_t idx = 0;
    for (int kz = 0; kz < n_per_dim && idx < params.N; ++kz) {
        for (int ky = 0; ky < n_per_dim && idx < params.N; ++ky) {
            for (int kx = 0; kx < n_per_dim && idx < params.N; ++kx) {
                Particle p;
                p.R = radius;
                p.m = mass;

                const double px = x_min + dx * static_cast<double>(kx) + jitter(rng);
                const double py = y_min + dy * static_cast<double>(ky) + jitter(rng);
                const double pz = z_min + dz * static_cast<double>(kz) + jitter(rng);

                p.x.x = clamp_double(px, p.R, params.Lx - p.R);
                p.x.y = clamp_double(py, p.R, params.Ly - p.R);
                p.x.z = clamp_double(pz, p.R, params.Lz - p.R);

                p.v = Vec3(vel_perturb(rng), vel_perturb(rng), vel_perturb(rng));
                p.f = Vec3(0.0, 0.0, 0.0);

                particles[idx] = p;
                ++idx;
            }
        }
    }
}

// Required function: set all particle forces to zero.
void zero_forces(std::vector<Particle>& particles) {
    const int n = static_cast<int>(particles.size());

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        particles[i].f = Vec3(0.0, 0.0, 0.0);
    }
}

// Required function: add body force m_i * g.
void add_gravity(std::vector<Particle>& particles, const Vec3& g) {
    const int n = static_cast<int>(particles.size());

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        particles[i].f += particles[i].m * g;
    }
}

// Build a uniform Cartesian cell-linked list for neighbor search.
void build_cell_linked_list(const std::vector<Particle>& particles, const SimulationParams& params, CellLinkedList& grid) {
    grid.nx = std::max(1, static_cast<int>(std::floor(params.Lx / params.cell_size)));
    grid.ny = std::max(1, static_cast<int>(std::floor(params.Ly / params.cell_size)));
    grid.nz = std::max(1, static_cast<int>(std::floor(params.Lz / params.cell_size)));

    const int n_cells = grid.nx * grid.ny * grid.nz;
    const int n = static_cast<int>(particles.size());

    if (static_cast<int>(grid.head.size()) != n_cells) {
        grid.head.resize(static_cast<std::size_t>(n_cells));
    }
    if (static_cast<int>(grid.next.size()) != n) {
        grid.next.resize(static_cast<std::size_t>(n));
    }
    if (static_cast<int>(grid.particle_cell.size()) != n) {
        grid.particle_cell.resize(static_cast<std::size_t>(n));
    }

    std::fill(grid.head.begin(), grid.head.end(), -1);
    std::fill(grid.next.begin(), grid.next.end(), -1);
    std::fill(grid.particle_cell.begin(), grid.particle_cell.end(), -1);

    for (int i = 0; i < n; ++i) {
        const int cx = clamp_int(static_cast<int>(particles[i].x.x / params.cell_size), 0, grid.nx - 1);
        const int cy = clamp_int(static_cast<int>(particles[i].x.y / params.cell_size), 0, grid.ny - 1);
        const int cz = clamp_int(static_cast<int>(particles[i].x.z / params.cell_size), 0, grid.nz - 1);
        const int c = flatten_cell(cx, cy, cz, grid.nx, grid.ny);

        grid.next[i] = grid.head[c];
        grid.head[c] = i;
        grid.particle_cell[i] = c;
    }
}

// Required function: compute all particle-particle contact forces.
// Uses thread-local force arrays to avoid races when adding +/- pair forces.
void compute_particle_contacts(
    std::vector<Particle>& particles,
    const SimulationParams& params,
    CellLinkedList& grid,
    ContactScratch& scratch) {
    const int n = static_cast<int>(particles.size());
    const int n_threads = std::max(1, omp_get_max_threads());
    const double damping_prefactor = damping_prefactor_from_restitution(params.restitution_pp, params.kn);

    resize_contact_scratch(scratch, n, n_threads);

    const long long n_force_entries = static_cast<long long>(scratch.thread_forces.size());
#pragma omp parallel for schedule(static)
    for (long long idx = 0; idx < n_force_entries; ++idx) {
        scratch.thread_forces[static_cast<std::size_t>(idx)] = Vec3(0.0, 0.0, 0.0);
    }

    Vec3* const thread_force_data = scratch.thread_forces.data();

    auto pair_contact = [&](int i, int j, Vec3* local_f) {
        const Particle& pi = particles[i];
        const Particle& pj = particles[j];

        const Vec3 rij = pj.x - pi.x;
        const double dij2 = norm2(rij);
        const double rsum = pi.R + pj.R;
        const double rsum2 = rsum * rsum;

        if (dij2 >= rsum2) {
            return;
        }

        const double dij = std::sqrt(std::max(dij2, 1.0e-24));
        const Vec3 nij = rij / dij;
        const double delta = rsum - dij;

        // v_n,ij = (v_j - v_i) dot n_ij
        const Vec3 vij = pj.v - pi.v;
        const double vn = dot(vij, nij);

        // Effective mass for two-body normal impact and damping from restitution.
        const double m_eff = (pi.m * pj.m) / (pi.m + pj.m);
        const double gamma_n = damping_prefactor * std::sqrt(std::max(m_eff, 0.0));

        // F_n = max(0, k_n * delta - gamma_n * v_n)
        const double fn = std::max(0.0, params.kn * delta - gamma_n * vn);
        if (fn <= 0.0) {
            return;
        }

        const Vec3 fij = fn * nij;

        // Equal and opposite force contributions.
        local_f[i] -= fij;
        local_f[j] += fij;
    };

    if (params.use_cell_linked_list) {
        build_cell_linked_list(particles, params, grid);

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            Vec3* local_f = thread_force_data + static_cast<std::size_t>(tid) * static_cast<std::size_t>(n);

#pragma omp for schedule(guided, 32)
            for (int i = 0; i < n; ++i) {
                int cx = 0;
                int cy = 0;
                int cz = 0;
                unflatten_cell(grid.particle_cell[i], grid.nx, grid.ny, cx, cy, cz);

                for (int dz = -1; dz <= 1; ++dz) {
                    const int nz = cz + dz;
                    if (nz < 0 || nz >= grid.nz) {
                        continue;
                    }
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int ny = cy + dy;
                        if (ny < 0 || ny >= grid.ny) {
                            continue;
                        }
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int nx = cx + dx;
                            if (nx < 0 || nx >= grid.nx) {
                                continue;
                            }

                            const int neighbor_cell = flatten_cell(nx, ny, nz, grid.nx, grid.ny);

                            for (int j = grid.head[neighbor_cell]; j != -1; j = grid.next[j]) {
                                if (j <= i) {
                                    continue;
                                }
                                pair_contact(i, j, local_f);
                            }
                        }
                    }
                }
            }
        }
    } else {
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            Vec3* local_f = thread_force_data + static_cast<std::size_t>(tid) * static_cast<std::size_t>(n);

#pragma omp for schedule(guided, 16)
            for (int i = 0; i < n - 1; ++i) {
                for (int j = i + 1; j < n; ++j) {
                    pair_contact(i, j, local_f);
                }
            }
        }
    }

    // Reduction of thread-local force buffers into particle force array.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        Vec3 sum_f(0.0, 0.0, 0.0);
        for (int t = 0; t < n_threads; ++t) {
            sum_f += thread_force_data[static_cast<std::size_t>(t) * static_cast<std::size_t>(n) +
                                       static_cast<std::size_t>(i)];
        }
        particles[i].f += sum_f;
    }
}

inline void apply_wall_force(Particle& p, double overlap, const Vec3& normal, double kn, double gamma_n) {
    if (overlap <= 0.0) {
        return;
    }

    // Here v_n is the particle velocity projected on the wall normal.
    const double vn = dot(p.v, normal);
    const double fn = std::max(0.0, kn * overlap - gamma_n * vn);
    if (fn <= 0.0) {
        return;
    }

    p.f += fn * normal;
}

// Required function: compute contact forces with 6 box walls.
void compute_wall_contacts(std::vector<Particle>& particles, const SimulationParams& params) {
    const int n = static_cast<int>(particles.size());
    const double damping_prefactor = damping_prefactor_from_restitution(params.restitution_pw, params.kn);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        Particle& p = particles[i];
        // Wall has infinite mass, so m_eff = m_particle.
        const double gamma_n = damping_prefactor * std::sqrt(std::max(p.m, 0.0));

        // x = 0 wall (normal points +x)
        apply_wall_force(p, p.R - p.x.x, Vec3(1.0, 0.0, 0.0), params.kn, gamma_n);
        // x = Lx wall (normal points -x)
        apply_wall_force(p, p.R - (params.Lx - p.x.x), Vec3(-1.0, 0.0, 0.0), params.kn, gamma_n);

        // y = 0 wall (normal points +y)
        apply_wall_force(p, p.R - p.x.y, Vec3(0.0, 1.0, 0.0), params.kn, gamma_n);
        // y = Ly wall (normal points -y)
        apply_wall_force(p, p.R - (params.Ly - p.x.y), Vec3(0.0, -1.0, 0.0), params.kn, gamma_n);

        // z = 0 wall (normal points +z)
        apply_wall_force(p, p.R - p.x.z, Vec3(0.0, 0.0, 1.0), params.kn, gamma_n);
        // z = Lz wall (normal points -z)
        apply_wall_force(p, p.R - (params.Lz - p.x.z), Vec3(0.0, 0.0, -1.0), params.kn, gamma_n);
    }
}

// Required function: semi-implicit Euler time integration.
void integrate_particles(std::vector<Particle>& particles, double dt) {
    const int n = static_cast<int>(particles.size());

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        Particle& p = particles[i];
        const Vec3 a = p.f / p.m;

        // v^(n+1) = v^n + (F^n/m) dt
        p.v += a * dt;
        // x^(n+1) = x^n + v^(n+1) dt
        p.x += p.v * dt;
    }
}

// Required function: compute total kinetic energy.
double compute_kinetic_energy(const std::vector<Particle>& particles) {
    const int n = static_cast<int>(particles.size());
    double ke = 0.0;

#pragma omp parallel for reduction(+ : ke) schedule(static)
    for (int i = 0; i < n; ++i) {
        ke += 0.5 * particles[i].m * norm2(particles[i].v);
    }

    return ke;
}

// Write one particle snapshot in VTK legacy format for ParaView/VTK post-processing.
// Particles are exported as vertex cells with per-particle scalar/vector fields.
void write_vtk_snapshot(int step, const std::vector<Particle>& particles, const OutputPaths& out) {
    std::ostringstream name;
    name << out.vtk_dir << "/particles_step_" << std::setw(6) << std::setfill('0') << step << ".vtk";

    std::ofstream vtk(name.str());
    if (!vtk) {
        std::cerr << "Warning: failed to open " << name.str() << " for VTK output.\n";
        return;
    }

    const std::size_t n = particles.size();

    vtk << "# vtk DataFile Version 3.0\n";
    vtk << "DEM particle cloud\n";
    vtk << "ASCII\n";
    vtk << "DATASET POLYDATA\n";
    vtk << std::setprecision(16);

    vtk << "POINTS " << n << " double\n";
    for (const Particle& p : particles) {
        vtk << p.x.x << " " << p.x.y << " " << p.x.z << "\n";
    }

    vtk << "\nVERTICES " << n << " " << 2 * n << "\n";
    for (std::size_t i = 0; i < n; ++i) {
        vtk << "1 " << i << "\n";
    }

    vtk << "\nPOINT_DATA " << n << "\n";
    vtk << "SCALARS radius double 1\n";
    vtk << "LOOKUP_TABLE default\n";
    for (const Particle& p : particles) {
        vtk << p.R << "\n";
    }

    vtk << "\nSCALARS mass double 1\n";
    vtk << "LOOKUP_TABLE default\n";
    for (const Particle& p : particles) {
        vtk << p.m << "\n";
    }

    vtk << "\nSCALARS speed double 1\n";
    vtk << "LOOKUP_TABLE default\n";
    for (const Particle& p : particles) {
        vtk << std::sqrt(norm2(p.v)) << "\n";
    }

    vtk << "\nVECTORS velocity double\n";
    for (const Particle& p : particles) {
        vtk << p.v.x << " " << p.v.y << " " << p.v.z << "\n";
    }

    vtk << "\nVECTORS force double\n";
    for (const Particle& p : particles) {
        vtk << p.f.x << " " << p.f.y << " " << p.f.z << "\n";
    }
}

struct SnapshotRecord {
    int step = 0;
    double time = 0.0;
};

inline bool is_snapshot_step(int step, const SimulationParams& params) {
    const bool periodic_snapshot = (params.snapshot_every > 0) && (step % params.snapshot_every == 0);
    const bool final_snapshot = (step == params.steps - 1);
    return periodic_snapshot || final_snapshot;
}

// Build a ParaView collection file that references all VTK snapshots as a time series.
void write_pvd_time_series(const std::vector<SnapshotRecord>& snapshots, const OutputPaths& out) {
    std::ofstream pvd(out.pvd_file);
    if (!pvd) {
        std::cerr << "Warning: failed to open " << out.pvd_file << " for writing.\n";
        return;
    }

    pvd << "<?xml version=\"1.0\"?>\n";
    pvd << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    pvd << "  <Collection>\n";
    pvd << std::setprecision(16);

    for (const SnapshotRecord& rec : snapshots) {
        std::ostringstream vtk_name;
        vtk_name << "vtk/particles_step_" << std::setw(6) << std::setfill('0') << rec.step << ".vtk";

        pvd << "    <DataSet timestep=\"" << rec.time << "\" group=\"\" part=\"0\" file=\"" << vtk_name.str()
            << "\"/>\n";
    }

    pvd << "  </Collection>\n";
    pvd << "</VTKFile>\n";
}

// Required function: write diagnostics and particle snapshots.
bool write_output(
    std::ofstream& diag,
    int step,
    double time,
    double kinetic_energy,
    const std::vector<Particle>& particles,
    const OutputPaths& out,
    const SimulationParams& params) {
    diag << step << "," << std::setprecision(10) << time << "," << kinetic_energy << "\n";

    if (!is_snapshot_step(step, params)) {
        return false;
    }

    std::ostringstream name;
    name << out.csv_dir << "/particles_step_" << std::setw(6) << std::setfill('0') << step << ".csv";
    std::ofstream snapshot(name.str());
    if (!snapshot) {
        std::cerr << "Warning: failed to open " << name.str() << " for snapshot CSV output.\n";
        return false;
    }

    snapshot << "id,x,y,z,vx,vy,vz,fx,fy,fz\n";

    for (std::size_t i = 0; i < particles.size(); ++i) {
        const Particle& p = particles[i];
        snapshot << i << "," << p.x.x << "," << p.x.y << "," << p.x.z << "," << p.v.x << "," << p.v.y << ","
                 << p.v.z << "," << p.f.x << "," << p.f.y << "," << p.f.z << "\n";
    }

    write_vtk_snapshot(step, particles, out);
    return true;
}

int main() {
    SimulationParams params;
    params.N = 100;
    params.Lx = 2.0;
    params.Ly = 2.0;
    params.Lz = 5.0;
    params.kn = 2.0e4;
    params.restitution_pp = 0.60;
    params.restitution_pw = 0.85;
    params.dt = 5.0e-6;
    params.steps = 1.0e6;
    params.output_every = 250;
    params.snapshot_every = 2500;
    params.num_threads = 15;
    params.use_cell_linked_list = true;
    params.cell_size = 0.05;
    params.output_root = "results";

    // Request a specific OpenMP team size for all subsequent parallel regions.
    omp_set_dynamic(0);
    omp_set_num_threads(std::max(1, params.num_threads));

    const OutputPaths output_paths = make_output_paths(params.output_root);
    if (!ensure_output_directories(output_paths)) {
        return 1;
    }

    std::vector<Particle> particles;
    CellLinkedList grid;
    ContactScratch contact_scratch;
    std::vector<SnapshotRecord> snapshot_records;
    if (params.snapshot_every > 0) {
        const int estimated_snapshots = params.steps / params.snapshot_every + 2;
        snapshot_records.reserve(static_cast<std::size_t>(estimated_snapshots));
    }

    initialize_particles(particles, params);

    if (particles.size() != params.N) {
        std::cerr << "Initialization error: expected " << params.N << " particles but created " << particles.size()
                  << ".\n";
        return 1;
    }

    std::ofstream diag(output_paths.diagnostics_csv);
    if (!diag) {
        std::cerr << "Failed to open " << output_paths.diagnostics_csv << " for writing.\n";
        return 1;
    }
    diag << "step,time,kinetic_energy\n";

    std::cout << "3D DEM settling test started\n";
    std::cout << "Particles: " << params.N << "\n";
    std::cout << "Requested OpenMP threads: " << params.num_threads << "\n";
    std::cout << "OpenMP threads available: " << omp_get_max_threads() << "\n";
    std::cout << "Neighbor search: " << (params.use_cell_linked_list ? "cell-linked list" : "all-pairs") << "\n";
    std::cout << "Restitution (particle-particle): " << params.restitution_pp << "\n";
    std::cout << "Restitution (particle-wall): " << params.restitution_pw << "\n";
    std::cout << "Output root: " << output_paths.root_dir << "\n";

    for (int step = 0; step < params.steps; ++step) {
        // Algorithm step 1: reset force and apply gravity in one pass.
        reset_forces_with_gravity(particles, params.gravity);

        // Algorithm step 3: particle-particle contact forces.
        compute_particle_contacts(particles, params, grid, contact_scratch);

        // Algorithm step 4: wall contact forces.
        compute_wall_contacts(particles, params);

        // Algorithm step 5: update velocity then position.
        integrate_particles(particles, params.dt);

        if (step % params.output_every == 0 || step == params.steps - 1) {
            // Algorithm step 6: diagnostics and output.
            const double time = static_cast<double>(step) * params.dt;
            const double ke = compute_kinetic_energy(particles);
            const bool wrote_snapshot = write_output(diag, step, time, ke, particles, output_paths, params);
            if (wrote_snapshot) {
                snapshot_records.push_back(SnapshotRecord{step, time});
            }

            std::cout << "step=" << std::setw(6) << step << "  t=" << std::fixed << std::setprecision(4) << time
                      << "  KE=" << std::scientific << std::setprecision(6) << ke << "\n";
        }
    }

    write_pvd_time_series(snapshot_records, output_paths);

    std::cout << "Simulation completed. Diagnostics: " << output_paths.diagnostics_csv
              << ", PVD: " << output_paths.pvd_file << "\n";
    return 0;
}
