// Variable particle weights (M7.4, dsmc.weights): W(cell) with clone / delete at cell changes, thinned injection,
// per-cell NTC.
//   - radial weights (axisymmetric): the physical density of a free-molecular gas stays uniform, the particles are
//     uniform in r (not in r^2), the number of molecules is conserved,
//   - regions of other weight (3D): equal physical density, particle numbers in the ratio of the weights,
//   - injection through a patch that spans two weights: rate = n c_mean A / 4, injected = leaving,
//   - collision frequency per molecule independent of the weight.
//
// Tolerances (fixed before the tests were run): physical densities and counts per bin 6 % (the samples of one run are
// correlated; statistical noise ~ 1-2 %, the first-order wall bias of the axisymmetric scheme < 1 %);
// molecules conserved 3 % (the cloning noise is ~1 / sqrt(N)); rates 5 standard errors + 0.5 %; collision
// frequency 5 %.

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <filesystem>
#include <numeric>
#include <sstream>

#include "vleo/core/PhysicalConstants.hpp"
#include "vleo/core/Species.hpp"
#include "vleo/dsmc/Dsmc.hpp"
#include "vleo/geometry/Primitives.hpp"
#include "vleo/io/ConfigParser.hpp"

using namespace vleo;
namespace fs = std::filesystem;

namespace {

constexpr double kB = constants::k_B;
constexpr double kPi = constants::pi;

struct Case {
  SimulationConfig cfg;
  Geometry geometry;
  InflowModel inflow;
};

// Box [0, L] x [0, R] x [-h, h] (axisymmetric: (x, r)) or [0, L]^3 (3D) with a tiny body; `extra` is appended to the
// dsmc block.
Case make_case(bool axi, double L, double R, double n, const std::string& extra, double cell, int ppc) {
  static int counter = 0;
  const fs::path dir = fs::temp_directory_path() / "vleo_test_dsmc_weights";
  fs::create_directories(dir);
  const fs::path stl = dir / ("body" + std::to_string(counter++) + ".stl");
  const Vec3 c0(0.05 * L, 0.5 * R, axi ? 0.0 : 0.5 * R);
  const TriangleSoup soup = primitives::box(c0 - Vec3(1e-7, 1e-7, 1e-7), c0 + Vec3(1e-7, 1e-7, 1e-7));
  write_stl_ascii(stl, soup);
  const double zlo = axi ? -0.1 * R : 0.0, zhi = axi ? 0.1 * R : R;
  std::ostringstream y;
  y.precision(17);
  y << "geometry: {file: " << stl.string() << "}\n"
    << "simulation: {name: weights, mode: dsmc, random_seed: 57}\n"
    << "domain: {box_min_m: [0, 0, " << zlo << "], box_max_m: [" << L << ", " << R << ", " << zhi << "]}\n"
    << "reference: {area_m2: 1, length_m: 1, moment_center_m: [0,0,0], lift_axis_body: [0,0,1]}\n"
    << "gas: {number_density_m3: " << n << ", translational_temperature_K: 300"
    << ", bulk_velocity_body_mps: [-1.0e-3, 0, 0], species: {Ar: 1.0}}\n"
    << "surface: {model: maxwell, temperature_K: 300, maxwell: {diffuse_fraction: 0}}\n"
    << "dsmc:\n  boundary: specular\n"
    << (axi ? "  dimension: axisymmetric\n" : "") << "  cell_size_mode: fixed\n  cell_size_m: " << cell
    << "\n  particles_per_cell_target: " << ppc << "\n"
    << extra;
  Case c;
  c.cfg = parse_simulation_config(y.str(), dir);
  c.geometry = make_geometry(soup);
  const Domain dom = make_domain(c.cfg.domain, c.geometry.host.bbox, 1e3 * c.geometry.device.surface_offset_m);
  c.inflow = InflowModel::create(dom, c.cfg.gas);
  return c;
}

const DsmcFluxResult& flux(const DsmcResult& r, const std::string& region) {
  for (const auto& f : r.fluxes)
    if (f.region == region) return f;
  throw std::runtime_error("no flux result for " + region);
}

double sum(const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0); }

}  // namespace

TEST_CASE("Radial weights: uniform physical density, particles uniform in r, molecules conserved",
          "[dsmc][weights][axi][physics]") {
  const double L = 0.1, R = 0.05, n = 1e15;
  const Case c = make_case(true, L, R, n, "  weights:\n    radial: true\n", R / 10.0, 40);
  DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  REQUIRE(s.weights.radial);
  s.timestep_s *= 0.1;  // first-order wall bias of the axisymmetric scheme (test_dsmc_axi)
  DsmcSimulation sim(c.cfg, c.geometry, c.inflow, s);
  sim.fill_freestream();
  const double molecules0 = n * kPi * R * R * L;
  auto molecules = [&]() { return sum(sim.particle_weights()); };
  CHECK(std::abs(molecules() / molecules0 - 1.0) < 0.03);

  const int bins = 5;
  std::vector<double> phys(bins, 0.0), count(bins, 0.0);
  const int steps = 4000;
  double samples = 0.0;
  for (int step = 0; step < steps; ++step) {
    sim.step(false);
    if (step < 500 || step % 50 != 0) continue;
    sim.compact();  // deleted particles leave free slots behind
    const std::vector<Vec3> pos = sim.positions();
    const std::vector<double> w = sim.particle_weights();
    for (std::size_t i = 0; i < pos.size(); ++i) {
      const int br = std::min(bins - 1, static_cast<int>(pos[i].y / R * bins));
      const int b2 = std::min(bins - 1, static_cast<int>(pos[i].y * pos[i].y / (R * R) * bins));
      count[static_cast<std::size_t>(br)] += 1.0;
      phys[static_cast<std::size_t>(b2)] += w[i];
    }
    samples += 1.0;
  }
  sim.compact();
  CHECK(std::abs(molecules() / molecules0 - 1.0) < 0.03);
  const double pm = sum(phys) / bins, cm = sum(count) / bins;
  for (int b = 0; b < bins; ++b) {
    CHECK(std::abs(phys[static_cast<std::size_t>(b)] / pm - 1.0) < 0.06);
    CHECK(std::abs(count[static_cast<std::size_t>(b)] / cm - 1.0) < 0.06);
  }
  CHECK(sim.counters().weight_clones > 0);
  CHECK(sim.counters().weight_deleted > 0);
}

TEST_CASE("Weight regions: equal physical density, particle numbers in the ratio of the weights",
          "[dsmc][weights][physics]") {
  const double L = 0.1, n = 1e15;
  const Case c = make_case(false, L, L, n, "  weights:\n    regions:\n      fine: {x: [0, 0.05], factor: 0.1}\n", L / 10.0, 40);
  DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  DsmcSimulation sim(c.cfg, c.geometry, c.inflow, s);
  sim.fill_freestream();
  const double molecules0 = n * L * L * L;
  double left_w = 0.0, right_w = 0.0, left_n = 0.0, right_n = 0.0, samples = 0.0;
  for (int step = 0; step < 1500; ++step) {
    sim.step(false);
    if (step < 300 || step % 25 != 0) continue;
    sim.compact();  // deleted particles leave free slots behind
    const std::vector<Vec3> pos = sim.positions();
    const std::vector<double> w = sim.particle_weights();
    for (std::size_t i = 0; i < pos.size(); ++i) {
      (pos[i].x < 0.5 * L ? left_w : right_w) += w[i];
      (pos[i].x < 0.5 * L ? left_n : right_n) += 1.0;
    }
    samples += 1.0;
  }
  sim.compact();
  CHECK(std::abs(sum(sim.particle_weights()) / molecules0 - 1.0) < 0.03);
  CHECK(std::abs(left_w / right_w - 1.0) < 0.03);
  CHECK(std::abs(left_n / right_n - 10.0) < 0.3);
  const std::vector<double> cw = sim.cell_weights();
  CHECK(std::abs(cw.front() / cw.back() - 0.1) < 1e-12);
}

TEST_CASE("Thinned injection through a patch that spans two weights", "[dsmc][weights][patches][physics]") {
  const double L = 0.1, n = 1e17, T = 300.0;
  const std::string extra =
      "  weights:\n    regions:\n      fine: {y: [0, 0.04], factor: 0.2}\n"
      "  faces:\n    x_max: outflow\n"
      "  patches:\n    inlet: {face: x_min, type: inflow, range: {y: [0.02, 0.06], z: [0.03, 0.05]}, "
      "temperature_K: 300, number_density_m3: 1e17, species: {Ar: 1.0}}\n";
  const Case c = make_case(false, L, L, n, extra, L / 10.0, 100);
  DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  s.blocks = 10;
  DsmcSimulation sim(c.cfg, c.geometry, c.inflow, s);
  for (int k = 0; k < 1500; ++k) sim.step(false);
  for (int k = 0; k < 4000; ++k) sim.step(true);
  const DsmcResult r = sim.result();
  const double m = find_species("Ar")->mass_kg;
  const double c_mean = std::sqrt(8.0 * kB * T / (kPi * m));
  const double expected = 0.25 * n * c_mean * (0.04 * 0.02);
  const DsmcFluxResult& in = flux(r, "inlet");
  CHECK(std::abs(in.in_per_s.value - expected) <= 5.0 * in.in_per_s.std_error + 0.005 * expected);
  const DsmcFluxResult& out = flux(r, "x_max");
  const double rhs = in.out_per_s.value + out.out_per_s.value;
  CHECK(std::abs(in.in_per_s.value - rhs) <=
        5.0 * std::hypot(in.out_per_s.std_error, out.out_per_s.std_error) + 5.0 * in.in_per_s.std_error + 0.01 * expected);
  CHECK(r.counters.weight_clones + r.counters.weight_deleted > 0);
}

TEST_CASE("Collision frequency per molecule does not depend on the weight", "[dsmc][weights][physics]") {
  const double L = 0.02, n = 1e20;
  auto run = [&](const std::string& weights) {
    const Case c = make_case(false, L, L, n, weights, L / 10.0, 30);
    DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
    DsmcSimulation sim(c.cfg, c.geometry, c.inflow, s);
    sim.fill_freestream();
    for (int k = 0; k < 400; ++k) sim.step(false);
    sim.enable_cell_state_sampling();
    for (int k = 0; k < 800; ++k) sim.step(true);
    const DsmcCellState st = sim.take_cell_state();
    double left = 0.0, right = 0.0, nl = 0.0, nr = 0.0;
    for (std::size_t k = 0; k < st.collision_frequency_per_s.size(); ++k) {
      if (!(st.particles[k] > 0.0) || !std::isfinite(st.collision_frequency_per_s[k])) continue;
      const bool l = st.grid.cell_box(static_cast<int>(k)).center().x < 0.5 * L;
      (l ? left : right) += st.collision_frequency_per_s[k] * st.particles[k];
      (l ? nl : nr) += st.particles[k];
    }
    return std::make_pair(left / nl, right / nr);
  };
  const auto uniform = run("");
  const auto weighted = run("  weights:\n    regions:\n      fine: {x: [0, 0.01], factor: 0.25}\n");
  CHECK(uniform.first > 0.0);
  CHECK(std::abs(uniform.first / uniform.second - 1.0) < 0.05);
  CHECK(std::abs(weighted.first / weighted.second - 1.0) < 0.05);
  CHECK(std::abs(weighted.first / uniform.first - 1.0) < 0.05);
}
