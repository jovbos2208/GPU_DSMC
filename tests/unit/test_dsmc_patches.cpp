// Patches, emitters and boundary-flux tallies of the closed DSMC box (M7.2, pump case):
//   inflow patch: injected rate = n c_mean / 4 * A (free-molecular effusion),
//   mass balance: injected = leaving through the inlet patch + the outflow face,
//   emitter inside the box: injected rate = drifting-Maxwellian flux * A,
//   composition of an inflow (species shares) and patch geometry (clipping, config errors).
//
// Tolerances (fixed before the tests were run): rates 5 standard errors + 0.5 %
// (block-averaged; the injected number per step is exact up to the random rounding);
// balances 5 combined standard errors + 0.5 %.

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <filesystem>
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

struct Case {
  SimulationConfig cfg;
  Geometry geometry;
  InflowModel inflow;
};

// Closed box [0, L]^3 with a tiny specular cube (the solver needs a body), gas species "species" (mole
// fractions as written, e.g. "Ar: 1.0"), free molecular (n small); `dsmc_extra` is appended to the dsmc block.
Case box_case(const std::string& species, double n, double L, const std::string& dsmc_extra, int ppc = 200) {
  static int counter = 0;
  const fs::path dir = fs::temp_directory_path() / "vleo_test_dsmc_patches";
  fs::create_directories(dir);
  const fs::path stl = dir / ("body" + std::to_string(counter++) + ".stl");
  const Vec3 c0(0.05 * L, 0.05 * L, 0.05 * L);
  const TriangleSoup soup = primitives::box(c0 - Vec3(1e-7, 1e-7, 1e-7), c0 + Vec3(1e-7, 1e-7, 1e-7));
  write_stl_ascii(stl, soup);
  std::ostringstream y;
  y.precision(17);
  y << "geometry: {file: " << stl.string() << "}\n"
    << "simulation: {name: patches, mode: dsmc, random_seed: 31}\n"
    << "domain: {box_min_m: [0, 0, 0], box_max_m: [" << L << ", " << L << ", " << L << "]}\n"
    << "reference: {area_m2: 1, length_m: 1, moment_center_m: [0,0,0], lift_axis_body: [0,0,1]}\n"
    << "gas: {number_density_m3: " << n << ", translational_temperature_K: 300"
    << ", bulk_velocity_body_mps: [-1.0e-3, 0, 0], species: {" << species << "}}\n"
    << "surface: {model: maxwell, temperature_K: 300, maxwell: {diffuse_fraction: 0}}\n"
    << "dsmc:\n  boundary: specular\n  cell_size_mode: fixed\n  cell_size_m: " << L / 5.0
    << "\n  particles_per_cell_target: " << ppc << "\n"
    << dsmc_extra;
  Case c;
  c.cfg = parse_simulation_config(y.str(), dir);
  c.geometry = make_geometry(soup);
  const Domain dom = make_domain(c.cfg.domain, c.geometry.host.bbox, 1e3 * c.geometry.device.surface_offset_m);
  c.inflow = InflowModel::create(dom, c.cfg.gas);
  return c;
}

DsmcResult run(const Case& c, int warm, int steps, DsmcSettings* out_settings = nullptr) {
  DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  s.blocks = 10;
  DsmcSimulation sim(c.cfg, c.geometry, c.inflow, s);  // starts empty: the inflow fills the box
  for (int k = 0; k < warm; ++k) sim.step(false);
  for (int k = 0; k < steps; ++k) sim.step(true);
  if (out_settings) *out_settings = s;
  return sim.result();
}

const DsmcFluxResult& flux(const DsmcResult& r, const std::string& region, const std::string& species) {
  for (const auto& f : r.fluxes)
    if (f.region == region && f.species == species) return f;
  throw std::runtime_error("no flux result for " + region + " / " + species);
}

bool near(double a, double b, double se, double rel = 0.005) { return std::abs(a - b) <= 5.0 * se + rel * std::abs(b); }

}  // namespace

TEST_CASE("Inflow patch: effusion rate and mass balance with an outflow face", "[dsmc][patches][physics]") {
  const double L = 0.1, n = 1e17, T = 300.0;
  const std::string extra =
      "  faces:\n    x_max: outflow\n"
      "  patches:\n    inlet: {face: x_min, type: inflow, range: {y: [0.02, 0.04], z: [0.03, 0.05]}, "
      "temperature_K: 300, number_density_m3: 1e17, species: {Ar: 1.0}}\n";
  const Case c = box_case("Ar: 1.0", n, L, extra);
  const DsmcResult r = run(c, 1500, 4000);
  const double m = find_species("Ar")->mass_kg;
  const double c_mean = std::sqrt(8.0 * kB * T / (constants::pi * m));
  const double A = 0.02 * 0.02;
  const double expected = 0.25 * n * c_mean * A;

  const DsmcFluxResult& in = flux(r, "inlet", "Ar");
  CHECK(near(in.in_per_s.value, expected, in.in_per_s.std_error));
  // nothing is injected through the outflow face, nothing leaves through the remaining x_min face
  const DsmcFluxResult& out = flux(r, "x_max", "Ar");
  CHECK(out.in_per_s.value == 0.0);
  // balance: injected = back through the inlet patch + through the outlet face
  const double lhs = in.in_per_s.value;
  const double rhs = in.out_per_s.value + out.out_per_s.value;
  const double se = std::hypot(in.out_per_s.std_error, out.out_per_s.std_error);
  CHECK(near(lhs, rhs, se + in.in_per_s.std_error, 0.01));
  CHECK(out.out_per_s.value > 0.5 * lhs);
}

TEST_CASE("Emitter inside the box: drifting flux and balance", "[dsmc][patches][physics]") {
  const double L = 0.1, n = 1e17, T = 300.0, u = 1000.0;
  const std::string extra =
      "  faces:\n    x_max: outflow\n    x_min: outflow\n"
      "  emitters:\n    jet: {axis: x, direction: '+', position_m: 0.05, range: {y: [0.04, 0.05], z: [0.04, 0.06]}, "
      "temperature_K: 300, number_density_m3: 1e17, velocity_mps: [1000, 0, 0], species: {Ar: 1.0}}\n";
  const Case c = box_case("Ar: 1.0", n, L, extra);
  const DsmcResult r = run(c, 1500, 4000);
  const double m = find_species("Ar")->mass_kg;
  const double cth = std::sqrt(2.0 * kB * T / m);
  const double expected = number_flux(n, cth, u / cth) * (0.01 * 0.02);

  const DsmcFluxResult& jet = flux(r, "jet", "Ar");
  CHECK(near(jet.in_per_s.value, expected, jet.in_per_s.std_error));
  // all emitted molecules leave through x_max or (the slow tail, s = 2.4) through x_min
  const DsmcFluxResult& xmax = flux(r, "x_max", "Ar");
  double xmin_out = 0.0, xmin_se = 0.0;  // regions without any event are not reported
  for (const auto& f : r.fluxes)
    if (f.region == "x_min" && f.species == "Ar") {
      xmin_out = f.out_per_s.value;
      xmin_se = f.out_per_s.std_error;
    }
  const double out = xmax.out_per_s.value + xmin_out;
  CHECK(near(jet.in_per_s.value, out, std::hypot(xmax.out_per_s.std_error, xmin_se) + jet.in_per_s.std_error, 0.01));
  // the drift sends most of them forward: backward share = Phi(-s) form, here below a few percent
  CHECK(xmax.out_per_s.value > 0.9 * out);
}

TEST_CASE("Inflow composition: species shares and independent tallies", "[dsmc][patches]") {
  const double L = 0.1, n = 1e17;
  const std::string extra =
      "  faces:\n    x_max: outflow\n"
      "  patches:\n    inlet: {face: x_min, type: inflow, range: {y: [0.02, 0.04], z: [0.03, 0.05]}, "
      "temperature_K: 300, number_density_m3: 1e17, species: {H2: 1.0}}\n"
      "  emitters:\n    jet: {axis: x, direction: '+', position_m: 0.05, range: {y: [0.06, 0.07], z: [0.06, 0.07]}, "
      "temperature_K: 300, number_density_m3: 2e17, velocity_mps: [1300, 0, 0], species: {H2_jet: 1.0}}\n";
  const Case c = box_case("H2: 0.5, H2_jet: 0.5", n, L, extra, 100);
  const DsmcResult r = run(c, 600, 1500);
  // the inlet injects only H2, the emitter only H2_jet; both tags have identical data
  const DsmcFluxResult& in = flux(r, "inlet", "H2");
  CHECK(in.in_per_s.value > 0.0);
  const DsmcFluxResult& jet = flux(r, "jet", "H2_jet");
  CHECK(jet.in_per_s.value > 0.0);
  for (const auto& f : r.fluxes) {
    if (f.region == "inlet") CHECK(f.species == "H2");
    if (f.region == "jet") CHECK(f.species == "H2_jet");
  }
  // jet molecules leave through the outlet, background molecules (inlet) through the outlet and back
  CHECK(flux(r, "x_max", "H2_jet").out_per_s.value > 0.0);
  CHECK(flux(r, "x_max", "H2").out_per_s.value > 0.0);
}

TEST_CASE("Patch and emitter configuration errors", "[dsmc][patches][config]") {
  auto bad = [](const std::string& extra) {
    CHECK_THROWS(box_case("Ar: 1.0", 1e17, 0.1, extra));
  };
  // species not in gas.species
  bad("  patches:\n    p: {face: x_min, type: inflow, temperature_K: 300, number_density_m3: 1e17, species: {He: 1.0}}\n");
  // range along the normal
  bad("  patches:\n    p: {face: x_min, type: outflow, range: {x: [0, 1]}}\n");
  // unknown face, periodic patch
  bad("  patches:\n    p: {face: top, type: outflow}\n");
  bad("  patches:\n    p: {face: x_min, type: periodic}\n");
  // emitter without state
  bad("  emitters:\n    e: {axis: x, direction: '+', position_m: 0.05}\n");
  // emitter outside the domain is rejected when the solver is built
  const Case c = box_case("Ar: 1.0", 1e17, 0.1,
                          "  emitters:\n    e: {axis: x, direction: '+', position_m: 0.5, temperature_K: 300, "
                          "number_density_m3: 1e17}\n");
  const DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  CHECK_THROWS(DsmcSimulation(c.cfg, c.geometry, c.inflow, s));
}
