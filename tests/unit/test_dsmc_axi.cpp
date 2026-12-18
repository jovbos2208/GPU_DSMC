// Axisymmetric DSMC (M7.3, dsmc.dimension: axisymmetric): the plane z = 0 of the box is the half-plane (x, r = y).
//   - ring volumes and the gas volume of a body of revolution,
//   - free-molecular gas in a specular box stays uniform in r^2 (the rotation back into the plane is correct)
//     and keeps its particle number and kinetic energy,
//   - injection through rings: rate = flux * pi (r2^2 - r1^2), balance injected = leaving,
//   - configuration errors.
//
// Tolerances (fixed before the tests were run): volumes 1e-9 relative; uniformity of the r^2 histogram:
// 5 sigma of the counts + 3 % (first-order wall bias, see the test); energy 1e-9; rates 5 standard errors + 0.5 %.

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

// Axisymmetric box [0, L] x [0, R] (x, r), z in [-h, h]. The body is a box of the (x, y) plane spanning z in
// [-1, 1] (a ring of revolution) when `ring` is set, else a tiny cube.
Case axi_case(double L, double R, double n, const std::string& dsmc_extra, bool ring = false, double cell = 0.0,
              int ppc = 50, const std::string& boundary = "specular") {
  static int counter = 0;
  const fs::path dir = fs::temp_directory_path() / "vleo_test_dsmc_axi";
  fs::create_directories(dir);
  const fs::path stl = dir / ("body" + std::to_string(counter++) + ".stl");
  const double h = 0.1 * R;
  TriangleSoup soup;
  if (ring)  // x in [0.4 L, 0.6 L], r in [0.5 R, 0.8 R]: cell-aligned for 10 x 10 cells
    soup = primitives::box(Vec3(0.4 * L, 0.5 * R, -1.0), Vec3(0.6 * L, 0.8 * R, 1.0));
  else
    soup = primitives::box(Vec3(0.05 * L - 1e-7, 0.5 * R - 1e-7, -1e-7), Vec3(0.05 * L + 1e-7, 0.5 * R + 1e-7, 1e-7));
  write_stl_ascii(stl, soup);
  std::ostringstream y;
  y.precision(17);
  y << "geometry: {file: " << stl.string() << "}\n"
    << "simulation: {name: axi, mode: dsmc, random_seed: 41}\n"
    << "domain: {box_min_m: [0, 0, " << -h << "], box_max_m: [" << L << ", " << R << ", " << h << "]"
    << (ring ? ", clip_geometry: true" : "") << "}\n"
    << "reference: {area_m2: 1, length_m: 1, moment_center_m: [0,0,0], lift_axis_body: [0,0,1]}\n"
    << "gas: {number_density_m3: " << n << ", translational_temperature_K: 300"
    << ", bulk_velocity_body_mps: [-1.0e-3, 0, 0], species: {Ar: 1.0}}\n"
    << "surface: {model: maxwell, temperature_K: 300, maxwell: {diffuse_fraction: 0}}\n"
    << "dsmc:\n  boundary: " << boundary << "\n  dimension: axisymmetric\n  cell_size_mode: fixed\n  cell_size_m: "
    << (cell > 0.0 ? cell : R / 10.0) << "\n  particles_per_cell_target: " << ppc << "\n"
    << dsmc_extra;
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

}  // namespace

TEST_CASE("Axisymmetric grid: ring volumes and the gas volume of a ring-shaped body", "[dsmc][axi][grid]") {
  const double L = 0.2, R = 0.1;
  const Case c = axi_case(L, R, 1e17, "", true, 0.0);
  const DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  REQUIRE(s.axisymmetric);
  const DeviceGrid& g = make_collision_grid(c.inflow.domain, s.cell_size_m, c.geometry, s.grid).grid;
  CHECK(g.axisymmetric);
  CHECK(g.nz == 1);
  double sum = 0.0;
  for (int k = 0; k < g.num_cells(); ++k) sum += g.volume(k);
  const double total = kPi * R * R * L;
  CHECK(std::abs(sum / total - 1.0) < 1e-12);
  CHECK(std::abs(g.total_volume() / total - 1.0) < 1e-12);
  const CollisionGrid cg = make_collision_grid(c.inflow.domain, s.cell_size_m, c.geometry, s.grid);
  const double ring = kPi * (0.8 * 0.8 - 0.5 * 0.5) * R * R * 0.2 * L;
  CHECK(std::abs(cg.report.gas_volume_m3 / (total - ring) - 1.0) < 1e-9);
}

TEST_CASE("Axisymmetric free-molecular gas stays uniform and conserves particles and energy", "[dsmc][axi][physics]") {
  const double L = 0.1, R = 0.05, n = 1e15;
  const Case c = axi_case(L, R, n, "", false, R / 5.0, 400);
  DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  s.blocks = 10;
  // The reflection at the outer radius is first order in w dt / R (the wall is hit in the plane, the rotation is
  // applied afterwards); a small step keeps the bias below 1 % (0.25 x the automatic step: 4.5 % in the outer ring).
  const double dt_scale = 0.1;
  s.timestep_s *= dt_scale;
  DsmcSimulation sim(c.cfg, c.geometry, c.inflow, s);
  sim.fill_freestream();
  const std::size_t n0 = sim.num_particles();
  const double expected = n * kPi * R * R * L / s.particle_weight;
  CHECK(std::abs(static_cast<double>(n0) / expected - 1.0) < 0.01);
  auto energy = [&]() {
    double e = 0.0;
    for (const Vec3& v : sim.velocities()) e += norm2(v);
    return e;
  };
  const double e0 = energy();
  const int bins = 8;
  std::vector<double> hist(static_cast<std::size_t>(bins), 0.0);
  double samples = 0.0;
  const int nsteps = static_cast<int>(600 / dt_scale);
  for (int step = 0; step < nsteps; ++step) {
    sim.step(false);
    if (step < nsteps / 6 || step % std::max(1, nsteps / 60) != 0) continue;
    for (const Vec3& p : sim.positions()) {
      const double q = (p.y * p.y) / (R * R);
      REQUIRE(q <= 1.0 + 1e-9);
      hist[static_cast<std::size_t>(std::min(bins - 1, static_cast<int>(q * bins)))] += 1.0;
      REQUIRE(std::abs(p.z) <= 1e-12);
    }
    samples += 1.0;
  }
  sim.compact();
  CHECK(sim.num_particles() == n0);
  CHECK(std::abs(energy() / e0 - 1.0) < 1e-9);
  const double mean = std::accumulate(hist.begin(), hist.end(), 0.0) / bins;
  for (double h : hist) CHECK(std::abs(h - mean) < 5.0 * std::sqrt(mean) + 0.03 * mean);
}

TEST_CASE("Axisymmetric ring emitter: rate and balance", "[dsmc][axi][physics]") {
  const double L = 0.1, R = 0.05, n = 1e17, T = 300.0, u = 800.0;
  const std::string extra =
      "  faces:\n    x_max: outflow\n    x_min: outflow\n    y_max: outflow\n"
      "  emitters:\n    ring: {axis: x, direction: '+', position_m: 0.05, range: {y: [0.01, 0.02]}, temperature_K: 300, "
      "number_density_m3: 1e17, velocity_mps: [800, 0, 0], species: {Ar: 1.0}}\n";
  const Case c = axi_case(L, R, n, extra, false, R / 5.0, 200);
  DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  s.blocks = 10;
  DsmcSimulation sim(c.cfg, c.geometry, c.inflow, s);
  for (int k = 0; k < 1500; ++k) sim.step(false);
  for (int k = 0; k < 4000; ++k) sim.step(true);
  const DsmcResult r = sim.result();
  const double m = find_species("Ar")->mass_kg;
  const double cth = std::sqrt(2.0 * kB * T / m);
  const double expected = number_flux(n, cth, u / cth) * kPi * (0.02 * 0.02 - 0.01 * 0.01);
  const DsmcFluxResult& e = flux(r, "ring");
  CHECK(std::abs(e.in_per_s.value - expected) <= 5.0 * e.in_per_s.std_error + 0.005 * expected);
  double out = 0.0, se2 = e.in_per_s.std_error * e.in_per_s.std_error;
  for (const auto& f : r.fluxes)
    if (f.region != "ring") {
      out += f.out_per_s.value;
      se2 += f.out_per_s.std_error * f.out_per_s.std_error;
    }
  CHECK(std::abs(e.in_per_s.value - out) <= 5.0 * std::sqrt(se2) + 0.01 * expected);
  CHECK(flux(r, "x_max").out_per_s.value > 0.5 * expected);
  CHECK(r.counters.lost_inside_body == 0);
}

TEST_CASE("Axisymmetric configuration errors", "[dsmc][axi][config]") {
  // open boundary is not supported
  const Case a = axi_case(0.1, 0.05, 1e17, "", false, 0.0, 50, "open");
  CHECK_THROWS(resolve_dsmc_settings(a.cfg, a.inflow.domain));
  // a patch perpendicular to z
  const Case b = axi_case(0.1, 0.05, 1e17,
                          "  patches:\n    p: {face: z_min, type: inflow, temperature_K: 300, number_density_m3: 1e17}\n");
  const DsmcSettings s = resolve_dsmc_settings(b.cfg, b.inflow.domain);
  CHECK_THROWS(DsmcSimulation(b.cfg, b.geometry, b.inflow, s));
}
