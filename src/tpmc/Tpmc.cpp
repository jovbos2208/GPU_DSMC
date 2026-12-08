#include "vleo/tpmc/Tpmc.hpp"

#include <chrono>
#include <type_traits>
#include <cmath>
#include <cstring>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "vleo/core/Comm.hpp"
#include "vleo/core/Species.hpp"

namespace vleo {

SurfaceProperties make_surface_properties(const SurfaceSection& s) {
  SurfaceProperties p;
  p.model = s.model;
  p.temperature_K = s.temperature_K;
  if (s.maxwell) p.diffuse_fraction = s.maxwell->diffuse_fraction;
  if (s.cll) {
    p.alpha_n = s.cll->alpha_n;
    p.sigma_t = s.cll->sigma_t;
    p.alpha_rot = s.cll->alpha_rot;
    p.alpha_vib = s.cll->alpha_vib;
  }
  p.wall_velocity = Vec3();
  return p;
}

void set_species_surface_models(GsiInteraction& gsi, const SimulationConfig& cfg, std::size_t n_species) {
  const auto& models = cfg.surface.species_models;
  if (models.empty()) return;
  std::vector<int> map(n_species, -1);
  std::vector<SurfaceProperties> props;
  for (const auto& m : models) {
    for (std::size_t i = 0; i < cfg.gas.species.size(); ++i) {
      if (cfg.gas.species[i].name != m.species) continue;
      SurfaceSection sec;
      sec.model = m.model;
      sec.temperature_K = cfg.surface.temperature_K;
      sec.maxwell = m.maxwell;
      sec.cll = m.cll;
      map[i] = static_cast<int>(props.size());
      props.push_back(make_surface_properties(sec));
    }
  }
  Kokkos::View<int*> dm("species_override", map.size());
  Kokkos::View<SurfaceProperties*> dp("override_properties", props.size());
  auto hm = Kokkos::create_mirror_view(dm);
  auto hp = Kokkos::create_mirror_view(dp);
  for (std::size_t i = 0; i < map.size(); ++i) hm(i) = map[i];
  for (std::size_t i = 0; i < props.size(); ++i) hp(i) = props[i];
  Kokkos::deep_copy(dm, hm);
  Kokkos::deep_copy(dp, hp);
  gsi.species_override = dm;
  gsi.override_properties = dp;
}

std::vector<SpeciesModes> make_species_modes(const GasSection& gas) {
  std::vector<SpeciesModes> v;
  for (const auto& sp : gas.species) {
    SpeciesModes m;
    m.mass = sp.mass_kg;
    m.rot_dof = sp.modes.rot_dof;
    m.rot_relax_prob = sp.modes.rot_collision_number > 0 ? 1.0 / sp.modes.rot_collision_number : 0.0;
    m.vib = sp.modes.vib_dof > 0 ? 1 : 0;
    m.theta_v = sp.modes.vib_temperature_K;
    m.vib_relax_prob = sp.modes.vib_collision_number > 0 ? 1.0 / sp.modes.vib_collision_number : 0.0;
    m.omega = sp.vhs.omega;
    v.push_back(m);
  }
  return v;
}

TpmcEstimates make_estimates(const MomentArray& m, double R, const SimulationConfig& cfg, double z) {
  TpmcEstimates e;
  auto est = [&](int q, double scale) { return make_estimate(m[static_cast<std::size_t>(q)], R * scale, z); };
  for (int k = 0; k < 3; ++k) {
    e.force_N[static_cast<std::size_t>(k)] = est(kQPx + k, 1.0);
    e.moment_Nm[static_cast<std::size_t>(k)] = est(kQLx + k, 1.0);
  }
  e.heat_rate_W = est(kQE, 1.0);
  e.heat_rate_positive_W = est(kQEPos, 1.0);
  e.heat_rate_negative_W = est(kQENeg, 1.0);
  e.drag_N = est(kQPDrag, 1.0);
  e.lift_N = est(kQPLift, 1.0);
  e.side_N = est(kQPSide, 1.0);
  const double qa = cfg.derived.dynamic_pressure_Pa * cfg.reference.area_m2;
  const double qal = qa * cfg.reference.length_m;
  e.C_D = est(kQPDrag, 1.0 / qa);
  e.C_L = est(kQPLift, 1.0 / qa);
  e.C_Y = est(kQPSide, 1.0 / qa);
  for (int k = 0; k < 3; ++k) e.C_M[static_cast<std::size_t>(k)] = est(kQLx + k, 1.0 / qal);
  return e;
}

const Estimate& select(const TpmcEstimates& e, ConvergenceQuantity q) {
  switch (q) {
    case ConvergenceQuantity::CD: return e.C_D;
    case ConvergenceQuantity::CL: return e.C_L;
    case ConvergenceQuantity::CY: return e.C_Y;
    case ConvergenceQuantity::CMx: return e.C_M[0];
    case ConvergenceQuantity::CMy: return e.C_M[1];
    case ConvergenceQuantity::CMz: return e.C_M[2];
    case ConvergenceQuantity::HeatRate: return e.heat_rate_W;
  }
  return e.C_D;
}

namespace {

template <class T>
Kokkos::View<const T*> to_device(const std::vector<T>& v, const char* label) {
  Kokkos::View<T*> d(std::string(label), v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < v.size(); ++i) h(i) = v[i];
  Kokkos::deep_copy(d, h);
  return d;
}

bool reached(const Estimate& e, const ConvergenceCriterion& c) {
  if (c.relative_error) return e.std_error > 0.0 && e.std_error <= *c.relative_error * std::fabs(e.value);
  return e.std_error > 0.0 && e.std_error <= *c.absolute_error;
}

}  // namespace

TpmcResult run_tpmc(const SimulationConfig& cfg, const Geometry& geometry, const InflowModel& inflow,
                    std::uint64_t histories_override, const TpmcProgressCallback& progress, bool profile) {
  Profiler prof(profile || profiling_requested_by_environment());
  const auto t0 = std::chrono::steady_clock::now();
  const std::uint64_t target = histories_override > 0 ? histories_override : cfg.tpmc.particle_histories;
  const std::size_t batch = static_cast<std::size_t>(std::min<std::uint64_t>(cfg.tpmc.batch_size, target));
  // Several ranks (M6.2): every global batch of histories [done, done + n) is
  // split into contiguous id ranges, one per rank. Each history keeps its id
  // and therefore its random streams; the per-rank moments are merged in rank
  // order, so the result equals the single-rank run up to rounding.
  const int nranks = comm::size(), me = comm::rank();
  auto share = [&](std::size_t n, int r) { return n * static_cast<std::size_t>(r) / static_cast<std::size_t>(nranks); };
  const std::size_t local_batch = share(batch, 1) + 1;

  // --- Device setup ---------------------------------------------------------
  std::vector<SurfaceProperties> props(geometry.host.material_names.size(), make_surface_properties(cfg.surface));
  GsiInteraction gsi;
  gsi.properties = to_device(props, "surface_properties");
  gsi.material = geometry.device.mesh.material;

  std::vector<double> masses;
  for (const auto& s : cfg.gas.species) masses.push_back(s.mass_kg);
  std::vector<SpeciesModes> modes = make_species_modes(cfg.gas);

  // MD kernel for atomic oxygen (surface.md_kernel). Fragments of O2 need the
  // O2 species data; if O2 is not part of the gas it gets an extra index that
  // only the transport uses (no inflow).
  std::optional<MdKernelInfo> md_info;
  if (cfg.surface.md_kernel) {
    Profiler::Scope ps(prof, "tpmc.md_kernel_load");
    const MdKernelTable table = read_md_kernel(cfg.surface.md_kernel->resolved_file);
    gsi.md = upload(table);
    auto index_of = [&](const std::string& name) -> std::optional<std::uint32_t> {
      for (std::size_t i = 0; i < cfg.gas.species.size(); ++i)
        if (cfg.gas.species[i].name == name) return static_cast<std::uint32_t>(i);
      return std::nullopt;
    };
    const auto o = index_of("O");
    if (!o) throw std::runtime_error("surface.md_kernel needs atomic oxygen 'O' in gas.species");
    gsi.md.species_in = *o;
    gsi.md.mass_o = masses[*o];
    if (const auto o2 = index_of("O2")) {
      gsi.md.species_o2 = *o2;
    } else {
      const auto info = find_species("O2");
      if (!info) throw std::runtime_error("species O2 missing from the species database");
      GasSection extra;
      extra.species.push_back({"O2", 0.0, info->mass_kg, info->vhs, info->modes});
      gsi.md.species_o2 = static_cast<std::uint32_t>(masses.size());
      masses.push_back(info->mass_kg);
      modes.push_back(make_species_modes(extra).front());
    }
    gsi.md.modes_o2 = modes[gsi.md.species_o2];
    if (std::fabs(masses[gsi.md.species_o2] - 2.0 * gsi.md.mass_o) > 1.0e-3 * masses[gsi.md.species_o2])
      throw std::runtime_error("species masses of O and O2 are inconsistent");
    md_info = MdKernelInfo{table.source.string(), table.speed_mps, table.theta_center_deg.size(),
                           table.impact_weight.size(), table.frag_atoms.size()};
  }

  TransportSetup setup;
  setup.geometry = geometry.device;
  setup.domain = inflow.domain;
  setup.inflow = upload(inflow);
  setup.seed = cfg.simulation.random_seed;
  setup.max_interactions = cfg.tpmc.max_reflections;
  setup.weight = inflow.total_rate_per_s / static_cast<double>(target);
  set_species_surface_models(gsi, cfg, masses.size());
  setup.species_mass = to_device(masses, "species_mass");
  setup.species_modes = to_device(modes, "species_modes");
  setup.tally.history = Kokkos::View<double**, Kokkos::LayoutLeft>("history_tallies", local_batch, kHistoryTallies);
  setup.tally.moment_center = cfg.reference.moment_center_m;
  if (cfg.output.save_surface_fields)
    setup.tally.surface =
        Kokkos::View<double**, Kokkos::LayoutLeft>("surface_tallies", geometry.host.size(), kSurfaceTallies);

  ParticleStorage particles(local_batch);
  const AeroAxes& axes = cfg.derived.aero_axes;

  TpmcResult r;
  r.md_kernel = md_info;
  r.inflow_rate_per_s = inflow.total_rate_per_s;
  r.critical_value = critical_value(cfg.statistics.confidence_level);
  const auto& conv = cfg.tpmc.convergence;

  // --- Batches --------------------------------------------------------------
  std::uint64_t done = 0;
  while (done < target) {
    const std::size_t n_global = static_cast<std::size_t>(std::min<std::uint64_t>(batch, target - done));
    const std::size_t lo = share(n_global, me);
    const std::size_t n = share(n_global, me + 1) - lo;
    const std::uint64_t first = done + lo;
    using policy = Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>;
    // Host backends: injection fused into the transport kernel (+9 % on the
    // CPU). Devices: separate kernels (the fused kernel needs more registers
    // and ran 2-10 % slower on RDNA3). Both use the same random streams and
    // give bitwise identical results (benchmarks/README.md).
    if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>) {
      Profiler::Scope ps(prof, "tpmc.histories");
      Kokkos::parallel_for("vleo::tpmc_histories", policy(0, n),
                           detail::FusedHistoryKernel<GsiInteraction>{
                               particles.status, particles.interactions, setup.inflow, setup.geometry, setup.domain,
                               gsi, setup.seed, first, setup.max_interactions, setup.species_mass,
                               setup.species_modes, setup.tally});
    } else {
      {
        Profiler::Scope ps(prof, "tpmc.inject");
        Kokkos::parallel_for("vleo::inject", policy(0, n),
                             detail::InjectKernel{particles, setup.inflow, setup.seed, first, setup.weight});
      }
      Profiler::Scope ps(prof, "tpmc.transport");
      Kokkos::parallel_for("vleo::transport", policy(0, n),
                           detail::TransportKernel<GsiInteraction>{particles, setup.geometry, setup.domain, gsi,
                                                                   setup.seed, setup.max_interactions,
                                                                   setup.species_mass, setup.species_modes,
                                                                   setup.tally});
    }
    TransportCounters c;
    {
      Profiler::Scope ps(prof, "tpmc.count");
      c = count_particles(particles, n);
    }
    r.counters += c;
    MomentArray bm;
    {
      Profiler::Scope ps(prof, "tpmc.moments");
      bm = reduce_history_moments(setup.tally.history, n, axes);
    }
    if (nranks > 1) {
      Profiler::Scope ps(prof, "tpmc.mpi");
      static_assert(std::is_trivially_copyable_v<MomentArray>);
      const std::vector<char> all = comm::allgather(&bm, sizeof(MomentArray));
      for (int q = 0; q < nranks; ++q) {
        MomentArray o;
        std::memcpy(&o, all.data() + static_cast<std::size_t>(q) * sizeof(MomentArray), sizeof(MomentArray));
        for (std::size_t k = 0; k < r.moments.size(); ++k) r.moments[k].merge(o[k]);
      }
    } else {
      for (std::size_t k = 0; k < r.moments.size(); ++k) r.moments[k].merge(bm[k]);
    }
    done += n_global;
    ++r.batches;

    const TpmcEstimates e = make_estimates(r.moments, r.inflow_rate_per_s, cfg, r.critical_value);
    const Estimate& monitored = conv ? select(e, conv->quantity) : e.C_D;
    if (progress) {
      const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      progress({done, target, el, monitored});
    }
    if (conv && done >= conv->min_histories && done >= 2 && reached(monitored, *conv)) {
      r.converged = true;
      break;
    }
  }
  Kokkos::fence();
  if (nranks > 1) {  // integer counters: exact
    TransportCounters& c = r.counters;
    std::uint64_t v[9] = {c.injected, c.active, c.exited, c.truncated, c.lost_inside_body, c.invalid,
                          c.surface_interactions, c.histories_with_hits, c.adsorbed};
    comm::sum(v, 9);
    c.injected = v[0];
    c.active = v[1];
    c.exited = v[2];
    c.truncated = v[3];
    c.lost_inside_body = v[4];
    c.invalid = v[5];
    c.surface_interactions = v[6];
    c.histories_with_hits = v[7];
    c.adsorbed = v[8];
    c.max_interactions = static_cast<std::uint64_t>(comm::max(static_cast<double>(c.max_interactions)));
  }
  r.histories = done;
  r.ranks = nranks;
  r.event_rate_factor_per_s = r.inflow_rate_per_s / static_cast<double>(done);
  r.estimates = make_estimates(r.moments, r.inflow_rate_per_s, cfg, r.critical_value);

  // --- Surface fields (same events, scaled by gamma = R / N) ------------------
  if (cfg.output.save_surface_fields) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), setup.tally.surface);
    comm::sum(h.data(), h.size());  // contiguous (LayoutLeft, no padding for a mirror)
    SurfaceFields f;
    const double g = r.event_rate_factor_per_s;
    for (std::size_t t = 0; t < geometry.host.size(); ++t) {
      f.force_N.push_back(g * Vec3(h(t, kSurfPx), h(t, kSurfPy), h(t, kSurfPz)));
      f.heat_rate_W.push_back(g * h(t, kSurfE));
      f.heat_rate_positive_W.push_back(g * h(t, kSurfEPos));
      f.heat_rate_negative_W.push_back(g * h(t, kSurfENeg));
      f.impingement_rate_per_s.push_back(g * h(t, kSurfHits));
    }
    r.surface = std::move(f);
  }

  // --- Quality warnings -------------------------------------------------------
  const TransportCounters& c = r.counters;
  if (c.truncated > 0) {
    std::ostringstream os;
    os << c.truncated << " histories reached tpmc.max_reflections = " << cfg.tpmc.max_reflections
       << " and were truncated (their remaining interactions are missing)";
    r.warnings.push_back(os.str());
  }
  if (c.lost_inside_body + c.invalid > 0) {
    std::ostringstream os;
    os << c.lost_inside_body << " histories lost inside the body and " << c.invalid
       << " invalid histories (numerical failures; please report)";
    r.warnings.push_back(os.str());
  }
  if (!c.balanced()) r.warnings.push_back("particle balance violated");
  if (conv && !r.converged)
    r.warnings.push_back("convergence criterion not reached within tpmc.particle_histories");

  r.wall_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  r.profile = prof.phases();
  return r;
}

}  // namespace vleo
