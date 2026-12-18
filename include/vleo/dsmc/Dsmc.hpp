#pragma once

// Time-dependent DSMC with elastic VHS collisions (No-Time-Counter scheme,
// Bird 1994), using the same geometry, inflow, GSI and tally definitions as
// TPMC. One time step (docs/dsmc.md section 1):
//
//   1. inject   free-stream molecules through the domain faces (count per
//               channel = rate dt / W, fractional part by a random number);
//               each enters at a random time within the step
//   2. move     ballistic motion for dt with surface interactions (Maxwell /
//               CLL), multiple reflections and domain exit (open boundary) or
//               specular reflection at the box walls (closed test boxes)
//   3. sample   (sampling phase only) momentum / energy transferred to the
//               body in this step, surface fields, cell populations
//   4. compact  remove particles that left or failed (order preserving)
//   5. bin      cell index, histogram + exclusive prefix sum, fill, and a
//               per-cell sort by particle id (deterministic order)
//   6. collide  NTC per cell: N_cand = N (N-1) W (sigma g)_max dt / (2 V_eff)
//               + remainder; uniform pairs without self-pairing; accept with
//               sigma g / (sigma g)_max; isotropic VHS scattering
//
// Reproducibility: all random numbers are bound to (cell, step), (particle,
// event) or (step, channel); particle order is deterministic (prefix-sum
// compaction, id-sorted cells) and the global tallies are reduced, not
// accumulated atomically. A run is therefore bitwise reproducible for a given
// backend and configuration.
//
// Several MPI ranks (M6.3, docs/parallel.md): the cell planes along z are
// split into contiguous ranges, one per rank. Injection and fill are split by
// particle id; after the move every particle migrates to the rank owning its
// cell, and the cell lists are sorted by the global particle id. Every cell
// therefore sees the same particles in the same order as in a single-rank
// run: integer counters are identical, floating-point results differ only by
// the rounding of the sums over ranks.

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "vleo/core/Profiler.hpp"
#include "vleo/dsmc/CollisionGrid.hpp"
#include "vleo/dsmc/Vhs.hpp"
#include "vleo/geometry/Geometry.hpp"
#include "vleo/io/Config.hpp"
#include "vleo/particles/Inflow.hpp"
#include "vleo/particles/ParticleStorage.hpp"
#include "vleo/tally/Statistics.hpp"
#include "vleo/tally/TimeSeries.hpp"
#include "vleo/tpmc/Tpmc.hpp"

namespace vleo {

enum class DsmcBoundary {
  Open,      // free-stream inflow through all faces, outflow removes particles
  Specular,  // closed box with specular walls, no inflow (homogeneous test cases)
};

// Boundary of one face of the box (dsmc.faces, docs/dsmc.md section 11.1).
// Default follows DsmcSettings::boundary (open: particles exit; specular:
// mirror). Periodic faces re-enter at the opposite face; a wall re-emits
// fully diffuse at its temperature, moving with its tangential velocity, and
// the momentum and energy it receives are tallied (DsmcResult::walls). An
// inflow face injects its own drifting Maxwellian (n, T, u) and removes the
// particles that leave through it; fill_depth_m > 0 fills the slab next to
// it with that state at the start (fill_freestream).
enum class DsmcFace { Default, Specular, Periodic, Wall, Inflow, Outflow };
struct DsmcFaceBoundary {
  DsmcFace type = DsmcFace::Default;
  double temperature_K = 0.0;
  Vec3 velocity_mps;
  double number_density_m3 = 0.0;  // inflow
  double fill_depth_m = 0.0;       // inflow
  std::vector<double> shares;      // inflow: share per species of gas.species (empty: the gas mixture)
};

// Part of a box face with its own type (dsmc.patches, M7.2) and injection
// plane inside the box (dsmc.emitters). Tangential ranges are clipped to the
// box; shares as in DsmcFaceBoundary.
struct DsmcPatch {
  std::string name;
  int face = 0;
  DsmcFace type = DsmcFace::Outflow;
  Vec3 lo, hi;
  double temperature_K = 0.0;
  Vec3 velocity_mps;
  double number_density_m3 = 0.0;
  std::vector<double> shares;
};
struct DsmcEmitter {
  std::string name;
  int axis = 0, direction = 1;
  double position_m = 0.0;
  Vec3 lo, hi;
  double temperature_K = 0.0;
  Vec3 velocity_mps;
  double number_density_m3 = 0.0;
  std::vector<double> shares;
};

// Resolved numerical parameters of a DSMC run.
// Collision kernel (results are identical, docs/dsmc.md section 4):
// PerCell = one thread per cell (default on host backends), Waves = one team
// per cell with conflict-free waves of candidates, Hybrid = PerCell for cells
// with at most 256 candidates and Waves for the heavier ones (default on GPUs).
enum class CollisionKernel { Automatic, PerCell, Waves, Hybrid };

// Weight field of a run (dsmc.weights, M7.4): W(cell) = particle_weight * radial factor * region factors.
struct DsmcWeighting {
  bool radial = false;
  double reference_radius_m = 0.0;
  std::vector<WeightRegion> regions;
  bool variable() const { return radial || !regions.empty(); }
};

struct DsmcSettings {
  double timestep_s = 0.0;
  double cell_size_m = 0.0;            // requested edge length (actual cells divide the box exactly)
  double particle_weight = 0.0;        // physical molecules per simulator particle W
  std::uint64_t warmup_steps = 0;
  std::uint64_t sample_steps = 0;
  std::uint32_t blocks = 20;
  std::uint64_t max_particles = 0;
  std::uint32_t max_interactions_per_step = 1000;
  DsmcBoundary boundary = DsmcBoundary::Open;
  std::array<DsmcFaceBoundary, 6> faces{};  // x_min, x_max, y_min, y_max, z_min, z_max
  std::vector<DsmcPatch> patches;           // M7.2
  std::vector<DsmcEmitter> emitters;        // M7.2
  bool has_walls() const {
    for (const auto& f : faces)
      if (f.type == DsmcFace::Wall) return true;
    return false;
  }
  bool axisymmetric = false;           // M7.3: rings of revolution, motion in the (x, r) plane
  DsmcWeighting weights;               // M7.4: variable particle weights (particle_weight = reference weight)
  bool initial_fill = true;            // start from free-stream gas (else empty domain)
  bool profile = false;                // phase timings (also VLEO_PROFILE=1)
  bool load_balance = true;            // several ranks: re-split the planes at the end of the warm-up (M6.5)
  CollisionKernel collision_kernel = CollisionKernel::Automatic;
  int collision_team_size = 32;        // threads per cell of the waves kernel on GPUs
  std::uint64_t reorder_interval = 20; // steps between particle reorders into cell order (0: never)
  GridOptions grid;

  // Free-stream reference values used for the automatic choices.
  double lambda_inf_m = 0.0;
  double tau_inf_s = 0.0;
  double c_mp_inf_mps = 0.0;
  bool timestep_automatic = false, cell_size_automatic = false, warmup_automatic = false;
};

// Pilot runs for the automatic cell size (docs/dsmc.md section 3.1).
struct CellSizePilotOptions {
  // target: max cell edge <= lambda_fraction * min local lambda. Calibrated on
  // the M3.17 cell-size study (docs/dsmc.md section 3.1): the smallest local
  // lambda lies in the thin cold layer at the wall; C_D converged to 0.24 % at
  // dx = 1.7 lambda_min and was +3.6 % at 3.4 lambda_min.
  double lambda_fraction = 1.5;
  std::uint32_t particles_per_cell = 10;
  std::uint64_t sample_steps = 200;
  int max_pilots = 2;
  double min_gas_fraction = 0.25;       // cells used for the local lambda (cut cells below are noisy)
};

struct CellSizePilotReport {
  bool performed = false;
  int pilots = 0;
  double initial_cell_size_m = 0.0;     // free-stream rule min(lambda_inf / 2, L_max / 16)
  double min_local_lambda_m = 0.0;      // smallest local mean free path seen by the pilots
  double cell_size_m = 0.0;             // chosen cell size
  bool limited_by_max_cells = false;
  std::uint64_t steps = 0;
  double wall_time_s = 0.0;
};

// Mixture reference values (M4.2): with x_s the mole fractions and
// nu_s = sum_q n_q <sigma g>_sq the collision frequency of species s,
//   lambda_inf = sum_s x_s c_mean_s / nu_s,   tau_inf = 1 / sum_s x_s nu_s.
// Automatic rules (docs/dsmc.md section 3):
//   cell size  = min(lambda_inf / 2, L_max / 16)     (L_max: largest domain extent)
//   time step  = min(tau_inf / 10, dx_min / (4 (|V_inf| + 3 c_mp)))
//   W          = n_inf V_cell / particles_per_cell_target
//   warm-up    = 3 * (domain diagonal / max(|V_inf|, c_mp)) / dt   steps
DsmcSettings resolve_dsmc_settings(const SimulationConfig& cfg, const Domain& domain,
                                   std::optional<double> cell_size_override_m = std::nullopt);

struct DsmcCounters {
  std::uint64_t steps = 0;
  std::uint64_t injected = 0;
  std::uint64_t exited = 0;
  std::uint64_t truncated = 0;         // more than max_interactions_per_step in one step
  std::uint64_t lost_inside_body = 0;
  std::uint64_t invalid = 0;
  std::uint64_t removed_inside_at_fill = 0;
  std::uint64_t surface_interactions = 0;
  std::uint64_t collision_candidates = 0;
  std::uint64_t collisions = 0;
  std::uint64_t sigma_g_max_updates = 0;
  std::uint64_t weight_clones = 0;     // particles created / deleted by the weight adjustment (variable weights)
  std::uint64_t weight_deleted = 0;
};

// Per-species diagnostics of the sampling phase (M4.3).
struct DsmcSpeciesDiagnostics {
  std::string name;
  double mean_particles = 0.0;
  std::uint64_t injected = 0;          // whole run
  Vec3 force_N;                        // contribution of this species to the force on the body
  double heat_rate_W = 0.0;            // contribution to the heat rate
  std::vector<std::uint64_t> collisions_with;  // accepted collisions with species q (whole run)
};

struct DsmcDiagnostics {
  // resolution (M3.13)
  double cell_dx_m = 0.0, cell_dy_m = 0.0, cell_dz_m = 0.0;
  double timestep_s = 0.0;
  double lambda_inf_m = 0.0, tau_inf_s = 0.0;
  double cell_over_lambda_inf = 0.0;   // max cell edge / lambda_inf
  double dt_over_tau_inf = 0.0;
  double max_cfl = 0.0;                // max |v| dt / min cell edge over sampled steps
  double min_local_lambda_m = 0.0;     // from the sampled density: lambda_inf n_inf / n_cell
  double min_local_lambda_resolved_m = 0.0;  // same, cells with gas fraction >= 0.25 only
  double fraction_cells_dx_gt_lambda = 0.0;  // gas cells with max edge > local lambda
  double mean_particles_per_gas_cell = 0.0;
  double fraction_cells_below_5 = 0.0; // gas cells with < 5 particles on average
  double particles_mean = 0.0, particles_min = 0.0, particles_max = 0.0;
  // collisions (M3.8)
  double acceptance_ratio = 0.0;       // accepted / candidates
  double collisions_per_particle_per_step = 0.0;
  double free_stream_collisions_per_particle_per_step = 0.0;  // dt / tau_inf
};

// Domain decomposition over MPI ranks (M6.3, M6.5).
struct DsmcDecomposition {
  int ranks = 1;
  std::vector<int> initial_bounds;     // z-plane bounds (ranks + 1), split by gas volume
  std::vector<int> bounds;             // after load balancing
  bool rebalanced = false;
  double imbalance_before = 1.0;       // max / mean particles per rank at the end of the warm-up
  double imbalance_after = 1.0;
  std::uint64_t migrated = 0;          // particles sent to another rank (whole run)
  std::vector<double> rank_mean_particles;                 // per rank, sampling phase
  std::vector<std::map<std::string, double>> rank_profiles;  // per rank: phase -> seconds (profiling only)
};

// Momentum and energy received by a wall face of the box over the sampling
// phase (dsmc.faces with type wall): force on the wall and heat rate into the
// wall (kinetic energy in the wall frame plus internal energy), with block
// standard errors like the body quantities.
struct DsmcWallResult {
  std::string face;                // x_min ... z_max
  double area_m2 = 0.0;
  double temperature_K = 0.0;
  Vec3 velocity_mps;
  std::array<Estimate, 3> force_N;
  Estimate heat_rate_W;
};

// Molecule flux through a boundary region (face with inflow/outflow, patch, emitter) over the sampling phase
// (M7.2), per species: molecules entering (injected) and leaving the domain per second, block standard errors.
// Pump efficiency = out(outlet) / in(inlet) of the background species.
struct DsmcFluxResult {
  std::string region;    // face name, patch name or emitter name
  std::string kind;      // "face", "patch" or "emitter"
  std::string species;
  double mass_kg = 0.0;  // molecular mass (mass flow = rate * mass)
  Estimate in_per_s;     // injected through the region
  Estimate out_per_s;    // particles removed at the region
};

struct DsmcResult {
  TpmcEstimates estimates;                 // same quantities as TPMC, SE from block averaging
  std::array<SeriesStatistics, kHistoryQuantities> series;  // per quantity (rates, unscaled)
  DsmcSettings settings;
  DsmcCounters counters;
  DsmcDiagnostics diagnostics;
  GridReport grid;
  double critical_value = 0.0;
  double wall_time_s = 0.0;
  std::optional<SurfaceFields> surface;
  std::vector<DsmcSpeciesDiagnostics> species;
  std::map<std::string, Profiler::Entry> profile;  // phase timings (profiling enabled only)
  double particle_steps = 0.0;                     // sum over steps of the particle number
  std::vector<std::string> warnings;
  CellSizePilotReport pilot;               // set by refine_cell_size_with_pilot
  DsmcDecomposition decomposition;
  std::vector<DsmcWallResult> walls;       // wall faces only, in face order
  std::vector<DsmcFluxResult> fluxes;      // boundary fluxes (regions with inflow/outflow, M7.2)
};

struct DsmcProgress {
  std::uint64_t step;
  std::uint64_t total_steps;
  bool sampling;
  std::size_t particles;
  double elapsed_s;
};
using DsmcProgressCallback = std::function<void(const DsmcProgress&)>;

// Macroscopic state per grid cell, averaged over the time steps of one output
// window (dsmc.dt_DSMCState_out, docs/dsmc.md section 10). All per-cell vectors
// have grid.num_cells() entries, index c = ix + nx (iy + ny iz); velocities are
// in the body frame. Solid cells (gas_fraction 0) and cells without particles
// in the window have zero densities and NaN for the intensive quantities;
// temperatures, pressure and Mach number need at least two particle samples
// with a velocity spread in the window (NaN otherwise).
struct DsmcCellState {
  std::uint64_t index = 0;          // 0, 1, 2, ... (output number)
  double time_s = 0.0;              // physical time at the end of the window
  double window_s = 0.0;            // averaging window = steps of the window * dt (steps = samples taken)
  std::uint64_t first_step = 0;     // first and last time step of the window (0-based)
  std::uint64_t last_step = 0;
  std::uint64_t steps = 0;
  bool sampling = false;            // window ends in the sampling phase
  DeviceGrid grid;
  std::vector<std::string> species;
  std::vector<double> gas_fraction;
  std::vector<double> particles;               // mean simulator particles per cell
  std::vector<double> number_density_m3;
  std::vector<double> mass_density_kg_m3;
  std::vector<Vec3> velocity_mps;              // mass-averaged (body frame)
  std::vector<double> temperature_trans_K;
  std::vector<double> temperature_rot_K;       // NaN without rotating molecules
  std::vector<double> temperature_vib_K;       // NaN without vibrating molecules
  std::vector<double> temperature_K;           // overall, (3 T_tr + z_rot T_rot + z_vib T_vib) / (3 + z_rot + z_vib)
  std::vector<double> pressure_Pa;             // n k T_trans
  std::vector<double> mach;
  std::vector<double> mean_free_path_m;        // lambda_inf n_inf / n
  std::vector<double> cell_size_over_lambda;   // largest cell edge / local mean free path
  std::vector<double> collision_frequency_per_s;  // accepted collisions per molecule and second
  std::vector<std::vector<double>> species_number_density_m3;  // [species][cell]
  std::vector<std::vector<Vec3>> species_velocity_mps;         // [species][cell], mixtures only
  std::vector<std::vector<double>> species_temperature_K;      // translational, per species, mixtures only
};
using DsmcStateCallback = std::function<void(const DsmcCellState&)>;

class DsmcSimulation {
 public:
  DsmcSimulation(const SimulationConfig& cfg, const Geometry& geometry, const InflowModel& inflow,
                 const DsmcSettings& settings);
  ~DsmcSimulation();
  DsmcSimulation(const DsmcSimulation&) = delete;
  DsmcSimulation& operator=(const DsmcSimulation&) = delete;

  // Initial state: free-stream gas in the domain outside the body.
  void fill_freestream();
  // Replaces all particles (tests): velocities in the body frame, species index 0..
  void set_particles(const std::vector<Vec3>& positions, const std::vector<Vec3>& velocities,
                     const std::vector<std::uint32_t>& species, const std::vector<double>& e_rot = {},
                     const std::vector<double>& e_vib = {});

  // Advances one time step; `sample` adds the step to the sampling statistics.
  void step(bool sample);

  std::size_t num_particles() const;        // active particles (all ranks; collective)
  std::size_t num_local_particles() const;  // active particles on this rank
  // Several ranks: re-splits the cell planes by the current particle count
  // (collective; no effect on the results). Called by run_dsmc after the warm-up.
  void rebalance();
  const DsmcDecomposition& decomposition() const;
  // Adds an externally timed phase to the profile (profiling enabled only).
  void record_phase(const std::string& name, double seconds);
  // Removes ended particles now (the time step compacts lazily; tests call
  // this before inspecting the particle arrays).
  void compact();
  const DsmcCounters& counters() const;
  const CollisionGrid& grid() const;
  const DsmcSettings& settings() const;
  std::uint64_t sampled_steps() const;

  // counters() holds the contributions of this rank (result() sums them).
  // Host copies of the current particle state of this rank (tests, diagnostics),
  // in storage order. The storage order changes between steps (compaction,
  // dsmc.reorder_interval): combine only arrays read after the same step, or
  // match particles by particle_ids().
  std::vector<Vec3> velocities() const;
  std::vector<Vec3> positions() const;
  std::vector<std::uint64_t> particle_ids() const;
  // Per-cell (offset, count) and particle list of the last binning (tests).
  void binning(std::vector<int>& offsets, std::vector<int>& list) const;
  std::vector<std::uint32_t> species() const;
  std::vector<double> particle_weights() const;  // molecules per particle (variable weights: of its cell)
  std::vector<double> cell_weights() const;      // W per cell
  std::vector<double> rotational_energies() const;
  std::vector<double> vibrational_energies() const;
  // Accepted collisions per species pair (p <= q), whole run.
  std::uint64_t pair_collisions(int p, int q) const;

  // Statistics of the sampling phase (collective with several ranks).
  DsmcResult result() const;

  // Cell-state sampling (dsmc.dt_DSMCState_out): after enable, every step adds
  // the particle moments of each cell; take_cell_state() returns the average
  // over the steps since the previous call (or since enable) and resets it.
  void enable_cell_state_sampling();
  std::uint64_t cell_state_steps() const;
  DsmcCellState take_cell_state();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Complete run: warm-up, sampling, statistics.
// With cfg.dsmc.dt_DSMCState_out set and `on_state` given, the cell state is
// averaged over windows of that physical time (whole run: warm-up and
// sampling) and passed to `on_state` at the end of every window; a last,
// shorter window ends with the run. Windows shorter than dt hold one step.
DsmcResult run_dsmc(const SimulationConfig& cfg, const Geometry& geometry, const InflowModel& inflow,
                    const DsmcSettings& settings, const DsmcProgressCallback& progress = {},
                    const DsmcStateCallback& on_state = {});

// Cell-state file: VTKHDF unstructured grid of the gas cells (gas_fraction > 0)
// with all fields of `state` as cell data and TimeValue / Step as field data.
// Requires HDF5 support (vtkhdf_available()).
void write_dsmc_cell_state(const std::filesystem::path& path, const DsmcCellState& state);

// Automatic cell size from the local mean free path (M5, open item of M3.17):
// starting from the free-stream rule, short pilot runs with few particles per
// cell measure the smallest local mean free path lambda_loc = lambda_inf
// n_inf / n_cell; the cell size is reduced to lambda_fraction * lambda_loc
// (at most max_pilots pilots, a second pilot re-measures on the finer grid).
// Returns settings resolved for the chosen cell size; no-op for fixed cells.
DsmcSettings refine_cell_size_with_pilot(const SimulationConfig& cfg, const Geometry& geometry,
                                         const InflowModel& inflow, const DsmcSettings& settings,
                                         CellSizePilotReport& report, const CellSizePilotOptions& options = {});

}  // namespace vleo
