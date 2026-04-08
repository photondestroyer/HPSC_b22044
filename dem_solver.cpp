#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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
inline double omp_get_wtime() {
    using Clock = std::chrono::steady_clock;
    static const auto start = Clock::now();
    const auto now = Clock::now();
    return std::chrono::duration<double>(now - start).count();
}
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

struct ProfilingStats {
    double reset_forces_seconds = 0.0;
    double particle_contacts_seconds = 0.0;
    double wall_contacts_seconds = 0.0;
    double integration_seconds = 0.0;
    double total_simulation_seconds = 0.0;
    unsigned long long total_candidate_pairs = 0;
};

enum class RunMode {
    Settling,
    FreeFall,
    ConstantVelocity,
    Bounce,
    FreeFallDtSweep
};

struct RunOptions {
    RunMode mode = RunMode::Settling;
    bool use_single_particle = false;
    double single_z0 = 0.0;
    double single_vz0 = 0.0;
    bool track_particle_height = false;
    bool track_free_fall_analytic = false;
    std::string particle_height_csv = "particle0_height_vs_time.csv";
    std::string free_fall_error_csv = "free_fall_analytical_error.csv";
};

struct SimulationSummary {
    double final_time = 0.0;
    double final_kinetic_energy = 0.0;
    double final_particle_z = 0.0;
    double final_analytical_z = 0.0;
    double final_abs_error = 0.0;
    ProfilingStats profiling;
};

struct CliConfig {
    bool valid = true;
    bool show_help = false;
    std::string error_message;

    RunMode mode = RunMode::Settling;

    bool override_N = false;
    std::size_t N = 0;

    bool override_num_threads = false;
    int num_threads = 1;

    bool override_steps = false;
    int steps = 0;

    bool override_dt = false;
    double dt = 0.0;

    bool override_output_every = false;
    int output_every = 0;

    bool override_snapshot_every = false;
    int snapshot_every = 0;

    bool override_use_cell_linked_list = false;
    bool use_cell_linked_list = true;

    bool override_cell_size = false;
    double cell_size = 0.0;

    bool override_output_root = false;
    std::string output_root;

    bool override_gravity_z = false;
    double gravity_z = 0.0;

    bool override_restitution_pp = false;
    double restitution_pp = 0.0;

    bool override_restitution_pw = false;
    double restitution_pw = 0.0;

    bool override_z0 = false;
    double z0 = 0.0;

    bool override_vz0 = false;
    double vz0 = 0.0;

    bool override_t_final = false;
    double t_final = 0.0;

    std::vector<double> dt_list;
};

struct SnapshotRecord {
    int step = 0;
    double time = 0.0;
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

inline bool is_single_particle_mode(RunMode mode) {
    return mode == RunMode::FreeFall || mode == RunMode::ConstantVelocity || mode == RunMode::Bounce ||
           mode == RunMode::FreeFallDtSweep;
}

const char* run_mode_name(RunMode mode) {
    switch (mode) {
        case RunMode::Settling:
            return "settling";
        case RunMode::FreeFall:
            return "free-fall";
        case RunMode::ConstantVelocity:
            return "constant-velocity";
        case RunMode::Bounce:
            return "bounce";
        case RunMode::FreeFallDtSweep:
            return "free-fall-dt-sweep";
    }

    return "settling";
}

std::string to_lower_copy(const std::string& s) {
    std::string lower = s;
    for (char& c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return lower;
}

bool parse_run_mode(const std::string& text, RunMode& mode) {
    std::string normalized = to_lower_copy(text);
    std::replace(normalized.begin(), normalized.end(), '_', '-');

    if (normalized == "settling") {
        mode = RunMode::Settling;
        return true;
    }
    if (normalized == "free-fall" || normalized == "freefall") {
        mode = RunMode::FreeFall;
        return true;
    }
    if (normalized == "constant-velocity" || normalized == "constantvelocity") {
        mode = RunMode::ConstantVelocity;
        return true;
    }
    if (normalized == "bounce" || normalized == "particle-bounce") {
        mode = RunMode::Bounce;
        return true;
    }
    if (normalized == "free-fall-dt-sweep" || normalized == "freefall-dt-sweep" ||
        normalized == "free-fall-sweep") {
        mode = RunMode::FreeFallDtSweep;
        return true;
    }

    return false;
}

template <typename T>
bool parse_scalar(const std::string& text, T& out) {
    std::istringstream iss(text);
    iss >> out;
    return iss && iss.eof();
}

bool parse_bool_text(const std::string& text, bool& value) {
    const std::string lower = to_lower_copy(text);
    if (lower == "1" || lower == "true" || lower == "yes" || lower == "on") {
        value = true;
        return true;
    }
    if (lower == "0" || lower == "false" || lower == "no" || lower == "off") {
        value = false;
        return true;
    }
    return false;
}

bool parse_double_list(const std::string& text, std::vector<double>& values) {
    values.clear();

    std::stringstream ss(text);
    std::string token;

    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            return false;
        }

        double v = 0.0;
        if (!parse_scalar(token, v)) {
            return false;
        }

        values.push_back(v);
    }

    return !values.empty();
}

int ceil_steps_for_time(double t_final, double dt) {
    if (t_final <= 0.0 || dt <= 0.0) {
        return 1;
    }

    const double raw = std::ceil(t_final / dt);
    const double max_int = static_cast<double>(std::numeric_limits<int>::max());
    if (raw > max_int) {
        return std::numeric_limits<int>::max();
    }

    return std::max(1, static_cast<int>(raw));
}

void print_usage(const char* exe_name) {
    std::cout << "Usage: " << exe_name << " [options]\n\n";
    std::cout << "Modes:\n";
    std::cout << "  --mode settling               : default particle cloud settling run\n";
    std::cout << "  --mode free-fall              : verification test N=1 under gravity\n";
    std::cout << "  --mode constant-velocity      : verification test N=1 with gravity=0\n";
    std::cout << "  --mode bounce                 : verification test N=1 bouncing on bottom wall\n";
    std::cout << "  --mode free-fall-dt-sweep     : run multiple free-fall cases and write error-vs-dt CSV\n\n";

    std::cout << "Common options:\n";
    std::cout << "  --N <int>                     : number of particles (settling mode)\n";
    std::cout << "  --num-threads <int>           : OpenMP thread count\n";
    std::cout << "  --steps <int>                 : number of timesteps\n";
    std::cout << "  --dt <double>                 : timestep size\n";
    std::cout << "  --t-final <double>            : target final time (used to derive steps if --steps not set)\n";
    std::cout << "  --output-every <int>          : diagnostics output cadence\n";
    std::cout << "  --snapshot-every <int>        : particle snapshot cadence\n";
    std::cout << "  --output-root <path>          : output root directory\n";
    std::cout << "  --use-cell-list <0|1>         : enable/disable cell-linked list search\n";
    std::cout << "  --cell-size <double>          : cell size for linked-list search\n";
    std::cout << "  --gravity-z <double>          : z-component of gravity\n";
    std::cout << "  --z0 <double>                 : initial z for single-particle verification runs\n";
    std::cout << "  --vz0 <double>                : initial vz for single-particle verification runs\n";
    std::cout << "  --dt-list a,b,c               : list of dt values for free-fall-dt-sweep\n";
    std::cout << "  --help                        : print this message\n\n";

    std::cout << "Examples:\n";
    std::cout << "  " << exe_name << " --mode free-fall --dt 1e-4 --t-final 0.2\n";
    std::cout << "  " << exe_name << " --mode bounce --dt 5e-5 --num-threads 4\n";
    std::cout << "  " << exe_name << " --mode settling --N 5000 --num-threads 16\n";
    std::cout << "  " << exe_name
              << " --mode free-fall-dt-sweep --dt-list 1e-3,5e-4,2.5e-4,1.25e-4 --t-final 0.2\n";
}

CliConfig parse_cli_arguments(int argc, char* argv[]) {
    CliConfig cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        auto take_value = [&](const std::string& key, std::string& value) -> bool {
            const std::string prefix = key + "=";
            if (arg.rfind(prefix, 0) == 0) {
                value = arg.substr(prefix.size());
                return true;
            }
            if (arg == key) {
                if (i + 1 >= argc) {
                    cfg.valid = false;
                    cfg.error_message = "Missing value for option " + key;
                    return true;
                }
                value = argv[++i];
                return true;
            }
            return false;
        };

        if (arg == "--help" || arg == "-h") {
            cfg.show_help = true;
            continue;
        }

        std::string value;

        if (take_value("--mode", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            if (!parse_run_mode(value, cfg.mode)) {
                cfg.valid = false;
                cfg.error_message = "Unknown mode: " + value;
                return cfg;
            }
            continue;
        }

        if (take_value("--N", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            std::size_t parsed = 0;
            if (!parse_scalar(value, parsed) || parsed == 0) {
                cfg.valid = false;
                cfg.error_message = "Invalid --N value: " + value;
                return cfg;
            }
            cfg.override_N = true;
            cfg.N = parsed;
            continue;
        }

        if (take_value("--num-threads", value) || take_value("--threads", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            int parsed = 0;
            if (!parse_scalar(value, parsed) || parsed <= 0) {
                cfg.valid = false;
                cfg.error_message = "Invalid --num-threads value: " + value;
                return cfg;
            }
            cfg.override_num_threads = true;
            cfg.num_threads = parsed;
            continue;
        }

        if (take_value("--steps", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            int parsed = 0;
            if (!parse_scalar(value, parsed) || parsed <= 0) {
                cfg.valid = false;
                cfg.error_message = "Invalid --steps value: " + value;
                return cfg;
            }
            cfg.override_steps = true;
            cfg.steps = parsed;
            continue;
        }

        if (take_value("--dt", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            double parsed = 0.0;
            if (!parse_scalar(value, parsed) || parsed <= 0.0) {
                cfg.valid = false;
                cfg.error_message = "Invalid --dt value: " + value;
                return cfg;
            }
            cfg.override_dt = true;
            cfg.dt = parsed;
            continue;
        }

        if (take_value("--t-final", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            double parsed = 0.0;
            if (!parse_scalar(value, parsed) || parsed <= 0.0) {
                cfg.valid = false;
                cfg.error_message = "Invalid --t-final value: " + value;
                return cfg;
            }
            cfg.override_t_final = true;
            cfg.t_final = parsed;
            continue;
        }

        if (take_value("--output-every", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            int parsed = 0;
            if (!parse_scalar(value, parsed) || parsed <= 0) {
                cfg.valid = false;
                cfg.error_message = "Invalid --output-every value: " + value;
                return cfg;
            }
            cfg.override_output_every = true;
            cfg.output_every = parsed;
            continue;
        }

        if (take_value("--snapshot-every", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            int parsed = 0;
            if (!parse_scalar(value, parsed) || parsed < 0) {
                cfg.valid = false;
                cfg.error_message = "Invalid --snapshot-every value: " + value;
                return cfg;
            }
            cfg.override_snapshot_every = true;
            cfg.snapshot_every = parsed;
            continue;
        }

        if (take_value("--use-cell-list", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            bool parsed = true;
            if (!parse_bool_text(value, parsed)) {
                cfg.valid = false;
                cfg.error_message = "Invalid --use-cell-list value: " + value;
                return cfg;
            }
            cfg.override_use_cell_linked_list = true;
            cfg.use_cell_linked_list = parsed;
            continue;
        }

        if (arg == "--no-cell-list") {
            cfg.override_use_cell_linked_list = true;
            cfg.use_cell_linked_list = false;
            continue;
        }

        if (arg == "--cell-list") {
            cfg.override_use_cell_linked_list = true;
            cfg.use_cell_linked_list = true;
            continue;
        }

        if (take_value("--cell-size", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            double parsed = 0.0;
            if (!parse_scalar(value, parsed) || parsed <= 0.0) {
                cfg.valid = false;
                cfg.error_message = "Invalid --cell-size value: " + value;
                return cfg;
            }
            cfg.override_cell_size = true;
            cfg.cell_size = parsed;
            continue;
        }

        if (take_value("--output-root", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            if (value.empty()) {
                cfg.valid = false;
                cfg.error_message = "Invalid --output-root value";
                return cfg;
            }
            cfg.override_output_root = true;
            cfg.output_root = value;
            continue;
        }

        if (take_value("--gravity-z", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            double parsed = 0.0;
            if (!parse_scalar(value, parsed)) {
                cfg.valid = false;
                cfg.error_message = "Invalid --gravity-z value: " + value;
                return cfg;
            }
            cfg.override_gravity_z = true;
            cfg.gravity_z = parsed;
            continue;
        }

        if (take_value("--restitution-pp", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            double parsed = 0.0;
            if (!parse_scalar(value, parsed) || parsed <= 0.0 || parsed > 1.0) {
                cfg.valid = false;
                cfg.error_message = "Invalid --restitution-pp value: " + value;
                return cfg;
            }
            cfg.override_restitution_pp = true;
            cfg.restitution_pp = parsed;
            continue;
        }

        if (take_value("--restitution-pw", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            double parsed = 0.0;
            if (!parse_scalar(value, parsed) || parsed <= 0.0 || parsed > 1.0) {
                cfg.valid = false;
                cfg.error_message = "Invalid --restitution-pw value: " + value;
                return cfg;
            }
            cfg.override_restitution_pw = true;
            cfg.restitution_pw = parsed;
            continue;
        }

        if (take_value("--z0", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            double parsed = 0.0;
            if (!parse_scalar(value, parsed)) {
                cfg.valid = false;
                cfg.error_message = "Invalid --z0 value: " + value;
                return cfg;
            }
            cfg.override_z0 = true;
            cfg.z0 = parsed;
            continue;
        }

        if (take_value("--vz0", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            double parsed = 0.0;
            if (!parse_scalar(value, parsed)) {
                cfg.valid = false;
                cfg.error_message = "Invalid --vz0 value: " + value;
                return cfg;
            }
            cfg.override_vz0 = true;
            cfg.vz0 = parsed;
            continue;
        }

        if (take_value("--dt-list", value)) {
            if (!cfg.valid) {
                return cfg;
            }
            if (!parse_double_list(value, cfg.dt_list)) {
                cfg.valid = false;
                cfg.error_message = "Invalid --dt-list value: " + value;
                return cfg;
            }
            continue;
        }

        cfg.valid = false;
        cfg.error_message = "Unknown argument: " + arg;
        return cfg;
    }

    return cfg;
}

SimulationParams default_simulation_params() {
    SimulationParams params;
    params.N = 100;
    params.Lx = 2.0;
    params.Ly = 2.0;
    params.Lz = 5.0;
    params.kn = 2.0e4;
    params.restitution_pp = 0.60;
    params.restitution_pw = 0.85;
    params.dt = 5.0e-6;
    params.steps = 1000000;
    params.output_every = 250;
    params.snapshot_every = 2500;
    params.num_threads = 15;
    params.use_cell_linked_list = true;
    params.cell_size = 0.05;
    params.output_root = "results";
    return params;
}

void configure_mode_defaults(RunMode mode, SimulationParams& params, RunOptions& options, double& target_t_final) {
    options.mode = mode;
    target_t_final = -1.0;

    switch (mode) {
        case RunMode::Settling:
            options.use_single_particle = false;
            options.track_particle_height = false;
            options.track_free_fall_analytic = false;
            break;

        case RunMode::FreeFall:
            params.N = 1;
            params.use_cell_linked_list = false;
            params.output_every = 1;
            params.snapshot_every = 0;
            params.dt = 1.0e-4;
            params.output_root = "results/free_fall";

            options.use_single_particle = true;
            options.single_z0 = 4.0;
            options.single_vz0 = 0.0;
            options.track_particle_height = true;
            options.track_free_fall_analytic = true;
            options.particle_height_csv = "free_fall_height_vs_time.csv";
            options.free_fall_error_csv = "free_fall_analytical_error.csv";

            target_t_final = 0.2;
            break;

        case RunMode::ConstantVelocity:
            params.N = 1;
            params.use_cell_linked_list = false;
            params.output_every = 1;
            params.snapshot_every = 0;
            params.dt = 1.0e-4;
            params.gravity = Vec3(0.0, 0.0, 0.0);
            params.output_root = "results/constant_velocity";

            options.use_single_particle = true;
            options.single_z0 = 4.0;
            options.single_vz0 = -0.5;
            options.track_particle_height = true;
            options.track_free_fall_analytic = false;
            options.particle_height_csv = "constant_velocity_height_vs_time.csv";

            target_t_final = 0.2;
            break;

        case RunMode::Bounce:
            params.N = 1;
            params.use_cell_linked_list = false;
            params.output_every = 1;
            params.snapshot_every = 0;
            params.dt = 1.0e-4;
            params.gravity = Vec3(0.0, 0.0, -9.81);
            params.output_root = "results/bounce";

            options.use_single_particle = true;
            options.single_z0 = 1.2;
            options.single_vz0 = 0.0;
            options.track_particle_height = true;
            options.track_free_fall_analytic = false;
            options.particle_height_csv = "bounce_height_vs_time.csv";

            target_t_final = 1.2;
            break;

        case RunMode::FreeFallDtSweep:
            params.N = 1;
            params.use_cell_linked_list = false;
            params.output_every = 1;
            params.snapshot_every = 0;
            params.dt = 5.0e-4;
            params.output_root = "results/free_fall_dt_sweep";

            options.use_single_particle = true;
            options.single_z0 = 4.0;
            options.single_vz0 = 0.0;
            options.track_particle_height = false;
            options.track_free_fall_analytic = true;
            options.free_fall_error_csv = "free_fall_analytical_error.csv";

            target_t_final = 0.2;
            break;
    }
}

bool apply_cli_overrides(const CliConfig& cli, SimulationParams& params, RunOptions& options, double& target_t_final) {
    if (cli.override_N) {
        params.N = cli.N;
    }

    if (cli.override_num_threads) {
        params.num_threads = cli.num_threads;
    }

    if (cli.override_dt) {
        params.dt = cli.dt;
    }

    if (cli.override_output_every) {
        params.output_every = cli.output_every;
    }

    if (cli.override_snapshot_every) {
        params.snapshot_every = cli.snapshot_every;
    }

    if (cli.override_use_cell_linked_list) {
        params.use_cell_linked_list = cli.use_cell_linked_list;
    }

    if (cli.override_cell_size) {
        params.cell_size = cli.cell_size;
    }

    if (cli.override_output_root) {
        params.output_root = cli.output_root;
    }

    if (cli.override_gravity_z) {
        params.gravity.z = cli.gravity_z;
    }

    if (cli.override_restitution_pp) {
        params.restitution_pp = cli.restitution_pp;
    }

    if (cli.override_restitution_pw) {
        params.restitution_pw = cli.restitution_pw;
    }

    if (cli.override_z0) {
        options.single_z0 = cli.z0;
    }

    if (cli.override_vz0) {
        options.single_vz0 = cli.vz0;
    }

    if (cli.override_t_final) {
        target_t_final = cli.t_final;
    }

    if (params.dt <= 0.0) {
        std::cerr << "Invalid configuration: dt must be > 0.\n";
        return false;
    }

    if (cli.override_steps) {
        params.steps = cli.steps;
    } else if (target_t_final > 0.0) {
        params.steps = ceil_steps_for_time(target_t_final, params.dt);
    }

    if (params.steps <= 0) {
        std::cerr << "Invalid configuration: steps must be > 0.\n";
        return false;
    }

    if (params.output_every <= 0) {
        params.output_every = 1;
    }

    if (params.snapshot_every < 0) {
        params.snapshot_every = 0;
    }

    if (params.num_threads <= 0) {
        params.num_threads = 1;
    }

    if (is_single_particle_mode(cli.mode)) {
        if (params.N != 1) {
            std::cout << "Warning: forcing N=1 for verification mode " << run_mode_name(cli.mode) << ".\n";
            params.N = 1;
        }
        options.use_single_particle = true;
    }

    return true;
}

std::vector<double> default_dt_sweep_values() {
    return {1.0e-3, 5.0e-4, 2.5e-4, 1.25e-4, 6.25e-5};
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

inline void particle_material_properties(double& radius, double& mass) {
    radius = 0.02;
    const double density = 2500.0;
    constexpr double pi = 3.14159265358979323846;
    mass = density * (4.0 / 3.0) * pi * radius * radius * radius;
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

    double radius = 0.0;
    double mass = 0.0;
    particle_material_properties(radius, mass);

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

void initialize_single_particle(std::vector<Particle>& particles, const SimulationParams& params, double z0, double vz0) {
    particles.clear();
    particles.resize(1);

    double radius = 0.0;
    double mass = 0.0;
    particle_material_properties(radius, mass);

    Particle p;
    p.R = radius;
    p.m = mass;

    p.x.x = clamp_double(0.5 * params.Lx, p.R, params.Lx - p.R);
    p.x.y = clamp_double(0.5 * params.Ly, p.R, params.Ly - p.R);
    p.x.z = clamp_double(z0, p.R, params.Lz - p.R);

    p.v = Vec3(0.0, 0.0, vz0);
    p.f = Vec3(0.0, 0.0, 0.0);

    particles[0] = p;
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
// Returns the number of candidate pairs whose distances were evaluated.
unsigned long long compute_particle_contacts(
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

    unsigned long long candidate_pairs = 0;

    if (params.use_cell_linked_list) {
        build_cell_linked_list(particles, params, grid);

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            Vec3* local_f = thread_force_data + static_cast<std::size_t>(tid) * static_cast<std::size_t>(n);
            unsigned long long local_candidate_pairs = 0;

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

                                ++local_candidate_pairs;
                                pair_contact(i, j, local_f);
                            }
                        }
                    }
                }
            }

#pragma omp atomic update
            candidate_pairs += local_candidate_pairs;
        }
    } else {
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            Vec3* local_f = thread_force_data + static_cast<std::size_t>(tid) * static_cast<std::size_t>(n);
            unsigned long long local_candidate_pairs = 0;

#pragma omp for schedule(guided, 16)
            for (int i = 0; i < n - 1; ++i) {
                for (int j = i + 1; j < n; ++j) {
                    ++local_candidate_pairs;
                    pair_contact(i, j, local_f);
                }
            }

#pragma omp atomic update
            candidate_pairs += local_candidate_pairs;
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

    return candidate_pairs;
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
    unsigned long long candidate_pairs,
    const std::vector<Particle>& particles,
    const OutputPaths& out,
    const SimulationParams& params) {
    const double particle0_z = particles.empty() ? std::numeric_limits<double>::quiet_NaN() : particles[0].x.z;
    diag << step << "," << std::setprecision(10) << time << "," << kinetic_energy << "," << candidate_pairs << ","
         << particle0_z << "\n";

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

double analytical_single_particle_z(double z0, double vz0, double gz, double t) {
    // z(t) = z0 + vz0 * t + 0.5 * gz * t^2
    return z0 + vz0 * t + 0.5 * gz * t * t;
}

void print_profiling_summary(const ProfilingStats& prof, int steps) {
    const double major_total =
        prof.reset_forces_seconds + prof.particle_contacts_seconds + prof.wall_contacts_seconds + prof.integration_seconds;

    auto pct = [&](double t) {
        if (major_total <= 0.0) {
            return 0.0;
        }
        return 100.0 * t / major_total;
    };

    std::cout << "\n=== Profiling Summary ===\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Total simulation walltime: " << prof.total_simulation_seconds << " s\n";
    std::cout << "Kernel timing breakdown:\n";
    std::cout << "  reset_forces_with_gravity : " << prof.reset_forces_seconds << " s (" << pct(prof.reset_forces_seconds)
              << "%)\n";
    std::cout << "  compute_particle_contacts : " << prof.particle_contacts_seconds << " s ("
              << pct(prof.particle_contacts_seconds) << "%)\n";
    std::cout << "  compute_wall_contacts     : " << prof.wall_contacts_seconds << " s (" << pct(prof.wall_contacts_seconds)
              << "%)\n";
    std::cout << "  integrate_particles       : " << prof.integration_seconds << " s (" << pct(prof.integration_seconds)
              << "%)\n";

    std::cout << "Candidate pairs examined (total): " << prof.total_candidate_pairs << "\n";
    if (steps > 0) {
        const double avg_pairs = static_cast<double>(prof.total_candidate_pairs) / static_cast<double>(steps);
        std::cout << "Candidate pairs examined (avg/step): " << std::setprecision(3) << avg_pairs << "\n";
    }

    std::cout << std::defaultfloat;
}

bool run_simulation(const SimulationParams& params, const RunOptions& options, SimulationSummary& summary) {
    // Request a specific OpenMP team size for all subsequent parallel regions.
    omp_set_dynamic(0);
    omp_set_num_threads(std::max(1, params.num_threads));

    const OutputPaths output_paths = make_output_paths(params.output_root);
    if (!ensure_output_directories(output_paths)) {
        return false;
    }

    std::vector<Particle> particles;
    if (options.use_single_particle) {
        initialize_single_particle(particles, params, options.single_z0, options.single_vz0);
    } else {
        initialize_particles(particles, params);
    }

    if (particles.size() != params.N) {
        std::cerr << "Initialization error: expected " << params.N << " particles but created " << particles.size()
                  << ".\n";
        return false;
    }

    std::ofstream diag(output_paths.diagnostics_csv);
    if (!diag) {
        std::cerr << "Failed to open " << output_paths.diagnostics_csv << " for writing.\n";
        return false;
    }
    diag << "step,time,kinetic_energy,candidate_pairs,particle0_z\n";

    std::ofstream height_trace;
    if (options.track_particle_height) {
        const std::string trace_path = output_paths.csv_dir + "/" + options.particle_height_csv;
        height_trace.open(trace_path);
        if (!height_trace) {
            std::cerr << "Failed to open " << trace_path << " for writing.\n";
            return false;
        }
        height_trace << "step,time,z\n";
    }

    std::ofstream analytic_trace;
    if (options.track_free_fall_analytic) {
        const std::string trace_path = output_paths.csv_dir + "/" + options.free_fall_error_csv;
        analytic_trace.open(trace_path);
        if (!analytic_trace) {
            std::cerr << "Failed to open " << trace_path << " for writing.\n";
            return false;
        }
        analytic_trace << "step,time,z_numeric,z_analytical,abs_error\n";
    }

    CellLinkedList grid;
    ContactScratch contact_scratch;
    std::vector<SnapshotRecord> snapshot_records;
    if (params.snapshot_every > 0) {
        const int estimated_snapshots = params.steps / std::max(1, params.snapshot_every) + 2;
        snapshot_records.reserve(static_cast<std::size_t>(estimated_snapshots));
    }

    std::cout << "3D DEM run started\n";
    std::cout << "Mode: " << run_mode_name(options.mode) << "\n";
    std::cout << "Particles: " << params.N << "\n";
    std::cout << "Requested OpenMP threads: " << params.num_threads << "\n";
    std::cout << "OpenMP threads available: " << omp_get_max_threads() << "\n";
    std::cout << "Neighbor search: " << (params.use_cell_linked_list ? "cell-linked list" : "all-pairs") << "\n";
    std::cout << "Restitution (particle-particle): " << params.restitution_pp << "\n";
    std::cout << "Restitution (particle-wall): " << params.restitution_pw << "\n";
    std::cout << "Output root: " << output_paths.root_dir << "\n";

    const int output_every = std::max(1, params.output_every);
    const double t_start = omp_get_wtime();

    for (int step = 0; step < params.steps; ++step) {
        // Algorithm step 1: reset force and apply gravity in one pass.
        double t0 = omp_get_wtime();
        reset_forces_with_gravity(particles, params.gravity);
        summary.profiling.reset_forces_seconds += omp_get_wtime() - t0;

        // Algorithm step 3: particle-particle contact forces.
        t0 = omp_get_wtime();
        const unsigned long long candidate_pairs = compute_particle_contacts(particles, params, grid, contact_scratch);
        summary.profiling.particle_contacts_seconds += omp_get_wtime() - t0;
        summary.profiling.total_candidate_pairs += candidate_pairs;

        // Algorithm step 4: wall contact forces.
        t0 = omp_get_wtime();
        compute_wall_contacts(particles, params);
        summary.profiling.wall_contacts_seconds += omp_get_wtime() - t0;

        // Algorithm step 5: update velocity then position.
        t0 = omp_get_wtime();
        integrate_particles(particles, params.dt);
        summary.profiling.integration_seconds += omp_get_wtime() - t0;

        const double time = static_cast<double>(step + 1) * params.dt;
        const double z_num = particles.empty() ? 0.0 : particles[0].x.z;

        if (options.track_particle_height) {
            height_trace << step << "," << std::setprecision(10) << time << "," << z_num << "\n";
        }

        if (options.track_free_fall_analytic && !particles.empty()) {
            const double z_exact = analytical_single_particle_z(options.single_z0, options.single_vz0, params.gravity.z, time);
            const double abs_error = std::abs(z_num - z_exact);
            analytic_trace << step << "," << std::setprecision(10) << time << "," << z_num << "," << z_exact << ","
                           << abs_error << "\n";
            summary.final_analytical_z = z_exact;
            summary.final_abs_error = abs_error;
        }

        if (step % output_every == 0 || step == params.steps - 1) {
            // Algorithm step 6: diagnostics and output.
            const double ke = compute_kinetic_energy(particles);
            const bool wrote_snapshot =
                write_output(diag, step, time, ke, candidate_pairs, particles, output_paths, params);
            if (wrote_snapshot) {
                snapshot_records.push_back(SnapshotRecord{step, time});
            }

            std::cout << "step=" << std::setw(8) << step << "  t=" << std::fixed << std::setprecision(6) << time
                      << "  KE=" << std::scientific << std::setprecision(6) << ke << "  pairs=" << candidate_pairs
                      << "\n";

            summary.final_time = time;
            summary.final_kinetic_energy = ke;
            summary.final_particle_z = z_num;
        }
    }

    summary.profiling.total_simulation_seconds = omp_get_wtime() - t_start;

    write_pvd_time_series(snapshot_records, output_paths);
    print_profiling_summary(summary.profiling, params.steps);

    std::cout << "Simulation completed. Diagnostics: " << output_paths.diagnostics_csv
              << ", PVD: " << output_paths.pvd_file << "\n";

    return true;
}

bool run_free_fall_dt_sweep(
    const SimulationParams& base_params,
    const RunOptions& base_options,
    const std::vector<double>& dt_values,
    double t_final) {
    if (dt_values.empty()) {
        std::cerr << "DT sweep error: no dt values provided.\n";
        return false;
    }

    const OutputPaths sweep_paths = make_output_paths(base_params.output_root);
    if (!ensure_output_directories(sweep_paths)) {
        return false;
    }

    const std::string sweep_csv = sweep_paths.csv_dir + "/free_fall_error_vs_dt.csv";
    std::ofstream sweep_out(sweep_csv);
    if (!sweep_out) {
        std::cerr << "Failed to open " << sweep_csv << " for writing.\n";
        return false;
    }

    sweep_out << "dt,steps,final_time,z_numeric,z_analytical,abs_error,total_runtime_s,candidate_pairs_total\n";

    int case_id = 0;
    for (double dt : dt_values) {
        if (dt <= 0.0) {
            std::cerr << "Skipping non-positive dt value in sweep: " << dt << "\n";
            continue;
        }

        SimulationParams params = base_params;
        params.dt = dt;
        params.steps = ceil_steps_for_time(t_final, params.dt);

        std::ostringstream root_name;
        root_name << base_params.output_root << "/dt_case_" << std::setw(3) << std::setfill('0') << case_id;
        params.output_root = root_name.str();

        RunOptions options = base_options;
        SimulationSummary summary;

        std::cout << "\nRunning free-fall dt sweep case " << case_id << " with dt=" << std::scientific
                  << std::setprecision(4) << dt << std::defaultfloat << "\n";

        if (!run_simulation(params, options, summary)) {
            return false;
        }

        sweep_out << std::setprecision(16) << dt << "," << params.steps << "," << summary.final_time << ","
                  << summary.final_particle_z << "," << summary.final_analytical_z << "," << summary.final_abs_error
                  << "," << summary.profiling.total_simulation_seconds << "," << summary.profiling.total_candidate_pairs
                  << "\n";

        ++case_id;
    }

    std::cout << "\nFree-fall error-vs-dt data written to " << sweep_csv << "\n";
    return true;
}

int main(int argc, char* argv[]) {
    const CliConfig cli = parse_cli_arguments(argc, argv);
    if (!cli.valid) {
        std::cerr << "Argument error: " << cli.error_message << "\n\n";
        print_usage(argv[0]);
        return 1;
    }

    if (cli.show_help) {
        print_usage(argv[0]);
        return 0;
    }

    SimulationParams params = default_simulation_params();
    RunOptions options;
    double target_t_final = -1.0;

    configure_mode_defaults(cli.mode, params, options, target_t_final);

    if (!apply_cli_overrides(cli, params, options, target_t_final)) {
        return 1;
    }

    if (cli.mode == RunMode::FreeFallDtSweep) {
        std::vector<double> dt_values = cli.dt_list;
        if (dt_values.empty()) {
            dt_values = default_dt_sweep_values();
        }

        if (target_t_final <= 0.0) {
            target_t_final = static_cast<double>(params.steps) * params.dt;
        }

        if (!run_free_fall_dt_sweep(params, options, dt_values, target_t_final)) {
            return 1;
        }

        return 0;
    }

    SimulationSummary summary;
    if (!run_simulation(params, options, summary)) {
        return 1;
    }

    // Free-fall verification summary explicitly reports analytical error at final time.
    if (cli.mode == RunMode::FreeFall) {
        std::cout << "Final free-fall analytical error: |z_num - z_exact| = " << std::scientific
                  << std::setprecision(6) << summary.final_abs_error << std::defaultfloat << "\n";
    }

    return 0;
}
