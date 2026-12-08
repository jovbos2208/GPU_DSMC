// M2.5-M2.11, M2.13-M2.18: TPMC solver physics and statistics.
//
// Tolerances (fixed before the tests were run, docs/tpmc.md section 7):
//   statistical agreement with an analytic value: |x - x_ref| < 5 SE
//   two independent simulations:                  |a - b| < 5 sqrt(SE_a^2 + SE_b^2)
//   identities that are exact up to rounding:     1e-12 relative to the scale

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "vleo/core/PhysicalConstants.hpp"
#include "vleo/core/Species.hpp"
#include "vleo/geometry/Primitives.hpp"
#include "vleo/io/ConfigParser.hpp"
#include "vleo/io/ConfigWriter.hpp"
#include "vleo/tpmc/Results.hpp"
#include "vleo/tpmc/Tpmc.hpp"

using namespace vleo;
namespace fs = std::filesystem;

namespace {

constexpr double kSqrtPi = 1.77245385090551602730;

std::string vec(const Vec3& v) {
  std::ostringstream os;
  os.precision(17);
  os << "[" << v.x << ", " << v.y << ", " << v.z << "]";
  return os.str();
}

struct Problem {
  SimulationConfig cfg;
  Geometry geometry;
  InflowModel inflow;
};

// Builds a complete problem from a mesh and YAML fragments.
Problem make_problem(const TriangleSoup& soup, const std::string& surface_yaml, const Vec3& u, double T_gas,
                     const std::string& species_yaml = "    O: 1.0\n", const std::string& extra = "",
                     bool require_closed = true) {
  static int counter = 0;
  const fs::path dir = fs::temp_directory_path() / "vleo_test_tpmc";
  fs::create_directories(dir);
  const fs::path stl = dir / ("body" + std::to_string(counter++) + ".stl");
  write_stl_ascii(stl, soup);
  std::ostringstream y;
  y << "simulation:\n  name: test\n  mode: tpmc\n  random_seed: 4711\n"
    << "geometry:\n  file: " << stl.string() << "\n  require_closed: " << (require_closed ? "true" : "false") << "\n"
    << "domain:\n  margin_m: 0.1\n"
    << "reference:\n  area_m2: 1.0\n  length_m: 1.0\n  moment_center_m: [0, 0, 0]\n  lift_axis_body: [1, 0, 1]\n"  // projected normal to the flow
    << "gas:\n  number_density_m3: 1.0e14\n  translational_temperature_K: " << T_gas
    << "\n  bulk_velocity_body_mps: " << vec(u) << "\n  species:\n"
    << species_yaml << surface_yaml << extra;
  Problem p;
  p.cfg = parse_simulation_config(y.str(), dir);
  MeshOptions mo;
  mo.require_closed = require_closed;
  p.geometry = make_geometry(soup, mo);
  const Domain dom = make_domain(p.cfg.domain, p.geometry.host.bbox, 1e3 * p.geometry.device.surface_offset_m);
  p.inflow = InflowModel::create(dom, p.cfg.gas);
  return p;
}

std::string maxwell_yaml(double fd, double Tw = 300.0) {
  std::ostringstream os;
  os << "surface:\n  model: maxwell\n  temperature_K: " << Tw << "\n  maxwell:\n    diffuse_fraction: " << fd << "\n";
  return os.str();
}

std::string cll_yaml(double an, double st, double Tw = 300.0) {
  std::ostringstream os;
  os << "surface:\n  model: cll\n  temperature_K: " << Tw << "\n  cll:\n    alpha_n: " << an << "\n    sigma_t: " << st
     << "\n";
  return os.str();
}

// Debug builds (serial, unoptimised) run 1/VLEO_TEST_SCALE of the histories;
// the 5-sigma criteria hold for any sample size.
#ifndef VLEO_TEST_SCALE
#define VLEO_TEST_SCALE 1
#endif

std::string tpmc_yaml(std::uint64_t histories, std::uint64_t batch, bool surface_fields = false) {
  histories /= VLEO_TEST_SCALE;
  batch /= VLEO_TEST_SCALE;
  std::ostringstream os;
  os << "tpmc:\n  particle_histories: " << histories << "\n  batch_size: " << batch << "\n  max_reflections: 1000\n";
  if (surface_fields) os << "output:\n  save_surface_fields: true\n";
  return os.str();
}

// |x - ref| <= 5 SE + floor. The floor (1e-12 of the problem scale) only
// matters for quantities that are exactly zero in every history (e.g. the
// tangential force on a specular plate), where SE = 0.
void check_stat(const Estimate& e, double ref, const char* what, double floor = 0.0) {
  INFO(what << ": simulated " << e.value << " +- " << e.std_error << ", reference " << ref);
  CHECK(std::fabs(e.value - ref) <= 5.0 * e.std_error + floor);
}

void check_same(const Estimate& a, const Estimate& b, const char* what) {
  INFO(what << ": " << a.value << " +- " << a.std_error << " vs " << b.value << " +- " << b.std_error);
  CHECK(std::fabs(a.value - b.value) < 5.0 * std::sqrt(a.std_error * a.std_error + b.std_error * b.std_error));
}

// ---------------------------------------------------------------------------
// Free-molecular flat plate (one side with outward normal n), per species.
// Derivation in docs/tpmc.md section 6. Returns the force on the plate side
// (momentum transferred to the body) and the heat rate, per unit area.
// ---------------------------------------------------------------------------
struct SideFlux {
  double gamma;  // number flux
  double P_i;    // incident normal momentum flux
  Vec3 tau_i;    // incident tangential momentum flux (vector)
  double E_i;    // incident energy flux
  double Ecn2;   // n c^3 J3 / sqrt(pi) = Gamma <c_n^2>_flux
  double ut2;    // |u_t|^2
  double c2;     // c^2 = 2 k T / m
};

SideFlux side_flux(const Vec3& n, const Vec3& u, double nd, double T, double m) {
  SideFlux f;
  const double c = std::sqrt(2 * constants::k_B * T / m);
  const double s = dot(u, -n) / c;
  const Vec3 ut = reject_from_unit(u, n);
  const double A = 0.5 * kSqrtPi * std::erfc(-s), B = 0.5 * std::exp(-s * s);
  const double J2 = s * B + 0.5 * A * (1 + 2 * s * s);
  const double J3 = B * (s * s + 1) + A * s * (s * s + 1.5);
  f.gamma = number_flux(nd, c, s);
  f.P_i = nd * m * c * c / kSqrtPi * J2;
  f.tau_i = m * f.gamma * ut;
  f.Ecn2 = nd * c * c * c / kSqrtPi * J3;
  f.ut2 = norm2(ut);
  f.c2 = c * c;
  f.E_i = 0.5 * m * (f.Ecn2 + f.gamma * (f.ut2 + c * c));
  return f;
}

struct PlateResult {
  Vec3 force;
  double heat;
};

// Maxwell with diffuse fraction fd at wall temperature Tw, per unit area.
PlateResult plate_maxwell(const Vec3& n, const Vec3& u, double nd, double T, double m, double fd, double Tw) {
  const SideFlux f = side_flux(n, u, nd, T, m);
  const double sw = std::sqrt(constants::k_B * Tw / m);
  // diffuse: re-emitted normal momentum flux m Gamma <c_rn> = m Gamma sw sqrt(pi/2), energy Gamma 2 k Tw
  const Vec3 F_diff = -(f.P_i + m * f.gamma * sw * std::sqrt(constants::pi / 2)) * n + f.tau_i;
  const double Q_diff = f.E_i - f.gamma * 2 * constants::k_B * Tw;
  const Vec3 F_spec = -2.0 * f.P_i * n;  // tangential momentum conserved, normal reversed
  return {fd * F_diff + (1 - fd) * F_spec, fd * Q_diff};
}

// CLL: tangential force and heat (the mean normal re-emission speed has no closed form).
PlateResult plate_cll(const Vec3& n, const Vec3& u, double nd, double T, double m, double an, double st, double Tw) {
  const SideFlux f = side_flux(n, u, nd, T, m);
  const double sw2 = constants::k_B * Tw / m;
  const double E_r = 0.5 * m *
                     ((1 - st) * (1 - st) * f.gamma * (f.ut2 + f.c2) + 2 * sw2 * st * (2 - st) * f.gamma +
                      (1 - an) * f.Ecn2 + 2 * an * sw2 * f.gamma);
  return {st * f.tau_i, f.E_i - E_r};  // force: tangential part only
}

TriangleSoup unit_plate() {
  TriangleSoup s;
  primitives::add_rectangle(s, {-0.5, -0.5, 0}, {1, 0, 0}, {0, 1, 0});  // z = 0, normal +z, area 1
  return s;
}

}  // namespace

// ---------------------------------------------------------------------------

TEST_CASE("Flat plate: Maxwell against free-molecular theory", "[tpmc][physics][plate]") {
  const auto [fd, alpha_deg] = GENERATE(table<double, double>({{1.0, 30.0}, {0.0, 30.0}, {0.6, 60.0}, {1.0, 90.0}}));
  INFO("f_d = " << fd << ", angle of attack " << alpha_deg << " deg");
  const double a = alpha_deg * constants::pi / 180.0;
  const double V = 7500.0, T = 900.0, Tw = 300.0;
  const Vec3 u(-V * std::cos(a), 0.0, -V * std::sin(a));  // hits the +z side
  Problem p = make_problem(unit_plate(), maxwell_yaml(fd, Tw), u, T, "    O: 0.7\n    He: 0.3\n",
                           tpmc_yaml(4000000, 1000000), false);
  const TpmcResult r = run_tpmc(p.cfg, p.geometry, p.inflow);
  REQUIRE(r.counters.balanced());
  REQUIRE(r.counters.lost_inside_body + r.counters.invalid == 0);

  Vec3 F;
  double Q = 0;
  for (const auto& sp : p.cfg.gas.species) {
    const double nd = p.cfg.gas.number_density_m3 * sp.mole_fraction;
    for (const Vec3& n : {Vec3(0, 0, 1), Vec3(0, 0, -1)}) {
      const PlateResult pr = plate_maxwell(n, u, nd, T, sp.mass_kg, fd, Tw);
      F += pr.force;
      Q += pr.heat;
    }
  }
  const auto& e = r.estimates;
  const double floor = 1e-12 * norm(F);
  check_stat(e.force_N[0], F.x, "F_x", floor);
  check_stat(e.force_N[1], F.y, "F_y", floor);
  check_stat(e.force_N[2], F.z, "F_z", floor);
  CHECK(e.force_N[2].std_error < 0.01 * std::fabs(F.z));  // the comparison is sharp
  if (fd > 0)
    check_stat(e.heat_rate_W, Q, "Q");
  else
    CHECK(std::fabs(e.heat_rate_W.value) < 1e-12 * e.heat_rate_positive_W.value + 1e-30);
}

TEST_CASE("Flat plate: CLL tangential force and heat against free-molecular theory", "[tpmc][physics][plate]") {
  const auto [an, st] = GENERATE(table<double, double>({{0.85, 0.65}, {0.3, 1.4}, {1.0, 1.0}}));
  INFO("alpha_n = " << an << ", sigma_t = " << st);
  const double a = 25.0 * constants::pi / 180.0;
  const double V = 7500.0, T = 900.0, Tw = 300.0;
  const Vec3 u(-V * std::cos(a), 0.0, -V * std::sin(a));
  Problem p = make_problem(unit_plate(), cll_yaml(an, st, Tw), u, T, "    O: 0.7\n    He: 0.3\n",
                           tpmc_yaml(4000000, 1000000), false);
  const TpmcResult r = run_tpmc(p.cfg, p.geometry, p.inflow);
  Vec3 F;
  double Q = 0;
  for (const auto& sp : p.cfg.gas.species) {
    const double nd = p.cfg.gas.number_density_m3 * sp.mole_fraction;
    for (const Vec3& n : {Vec3(0, 0, 1), Vec3(0, 0, -1)}) {
      const PlateResult pr = plate_cll(n, u, nd, T, sp.mass_kg, an, st, Tw);
      F += pr.force;
      Q += pr.heat;
    }
  }
  check_stat(r.estimates.force_N[0], F.x, "F_x (tangential)");
  check_stat(r.estimates.force_N[1], F.y, "F_y", 1e-12 * norm(F));
  check_stat(r.estimates.heat_rate_W, Q, "Q");
  CHECK(r.estimates.heat_rate_W.std_error < 0.01 * std::fabs(Q));
}

TEST_CASE("Specular limit: no heat transfer, CLL(0,0) identical to Maxwell(0)", "[tpmc][physics]") {
  const TriangleSoup sat = read_stl(std::string(VLEO_SOURCE_DIR) + "/examples/geometry/satellite.stl");
  const Vec3 u(-7800, 300, -500);
  Problem pm = make_problem(sat, maxwell_yaml(0.0), u, 900.0, "    O: 0.8\n    He: 0.2\n", tpmc_yaml(500000, 100000));
  Problem pc = make_problem(sat, cll_yaml(0.0, 0.0), u, 900.0, "    O: 0.8\n    He: 0.2\n", tpmc_yaml(500000, 100000));
  const TpmcResult rm = run_tpmc(pm.cfg, pm.geometry, pm.inflow);
  const TpmcResult rc = run_tpmc(pc.cfg, pc.geometry, pc.inflow);
  // Energy is conserved in every specular reflection (up to rounding).
  CHECK(std::fabs(rm.estimates.heat_rate_W.value) < 1e-12 * rm.estimates.heat_rate_positive_W.value + 1e-30);
  CHECK(rm.counters.surface_interactions > 10000);
  // Same histories (specular needs no random numbers): identical results up to rounding.
  for (int k = 0; k < 3; ++k) {
    const double a = rm.estimates.force_N[static_cast<std::size_t>(k)].value;
    const double b = rc.estimates.force_N[static_cast<std::size_t>(k)].value;
    CHECK(std::fabs(a - b) <= 1e-12 * norm(Vec3(rm.estimates.force_N[0].value, 0, 0)));
  }
  CHECK(rm.counters.surface_interactions == rc.counters.surface_interactions);
}

TEST_CASE("Fully diffuse limit: CLL(1,1) statistically equals Maxwell(1)", "[tpmc][physics]") {
  const TriangleSoup sat = read_stl(std::string(VLEO_SOURCE_DIR) + "/examples/geometry/satellite.stl");
  const Vec3 u(-7800, 0, -300);
  Problem pm = make_problem(sat, maxwell_yaml(1.0), u, 900.0, "    O: 1.0\n", tpmc_yaml(1000000, 250000));
  Problem pc = make_problem(sat, cll_yaml(1.0, 1.0), u, 900.0, "    O: 1.0\n", tpmc_yaml(1000000, 250000));
  pc.cfg.simulation.random_seed = 99;  // independent sample
  const TpmcResult rm = run_tpmc(pm.cfg, pm.geometry, pm.inflow);
  const TpmcResult rc = run_tpmc(pc.cfg, pc.geometry, pc.inflow);
  check_same(rm.estimates.C_D, rc.estimates.C_D, "C_D");
  check_same(rm.estimates.C_L, rc.estimates.C_L, "C_L");
  check_same(rm.estimates.heat_rate_W, rc.estimates.heat_rate_W, "Q");
  for (std::size_t k = 0; k < 3; ++k) check_same(rm.estimates.C_M[k], rc.estimates.C_M[k], "C_M");
}

TEST_CASE("Thermal equilibrium: no net heat flux for any accommodation", "[tpmc][physics]") {
  const int model = GENERATE(0, 1, 2);
  // Concave geometry (narrow gap) to include multiple reflections.
  TriangleSoup soup = primitives::box({-0.5, -0.5, -0.5}, {0.0, 0.5, 0.5});
  primitives::add_box(soup, {0.02, -0.5, -0.5}, {0.5, 0.5, 0.5});
  const std::string surf = model == 0 ? maxwell_yaml(1.0, 400.0)
                           : model == 1 ? maxwell_yaml(0.4, 400.0)
                                        : cll_yaml(0.5, 0.8, 400.0);
  INFO("model " << model);
  // Gas at rest (a tiny drift defines the axes; its effect on Q is O(u^2)).
  Problem p = make_problem(soup, surf, Vec3(-1e-3, 0, 0), 400.0, "    O: 0.6\n    He: 0.4\n", tpmc_yaml(2000000, 500000));
  const TpmcResult r = run_tpmc(p.cfg, p.geometry, p.inflow);
  const Estimate& q = r.estimates.heat_rate_W;
  INFO("Q = " << q.value << " +- " << q.std_error << ", incident part " << r.estimates.heat_rate_positive_W.value);
  CHECK(std::fabs(q.value) < 5.0 * q.std_error);
  // The test is sensitive: the uncertainty is small compared to the exchanged energy.
  CHECK(q.std_error < 0.02 * r.estimates.heat_rate_positive_W.value);
  CHECK(r.counters.max_interactions > 5);
}

TEST_CASE("Symmetric body in symmetric flow: transverse forces and moments vanish", "[tpmc][physics]") {
  const TriangleSoup sat = read_stl(std::string(VLEO_SOURCE_DIR) + "/examples/geometry/satellite.stl");
  Problem p = make_problem(sat, cll_yaml(0.85, 0.65), Vec3(-7800, 0, 0), 900.0, "    O: 0.8\n    N: 0.15\n    He: 0.05\n",
                           tpmc_yaml(2000000, 500000));
  const TpmcResult r = run_tpmc(p.cfg, p.geometry, p.inflow);
  const auto& e = r.estimates;
  check_stat(e.force_N[1], 0.0, "F_y");
  check_stat(e.force_N[2], 0.0, "F_z");
  check_stat(e.C_L, 0.0, "C_L");
  check_stat(e.C_Y, 0.0, "C_Y");
  for (std::size_t k = 0; k < 3; ++k) check_stat(e.C_M[k], 0.0, "C_M");
  CHECK(e.C_D.value > 0.0);
  CHECK(e.C_D.std_error < 0.01 * e.C_D.value);
}

TEST_CASE("Surface fields sum to the global balance; batching and reproducibility", "[tpmc][tally]") {
  const TriangleSoup sat = read_stl(std::string(VLEO_SOURCE_DIR) + "/examples/geometry/satellite.stl");
  const Vec3 u(-7600, 400, -900);
  Problem p = make_problem(sat, maxwell_yaml(0.9), u, 900.0, "    O: 0.9\n    He: 0.1\n", tpmc_yaml(600000, 200000, true));
  const TpmcResult a = run_tpmc(p.cfg, p.geometry, p.inflow);
  REQUIRE(a.surface);
  Vec3 F;
  double Q = 0;
  for (std::size_t t = 0; t < p.geometry.host.size(); ++t) {
    F += a.surface->force_N[t];
    Q += a.surface->heat_rate_W[t];
  }
  const Vec3 Fg(a.estimates.force_N[0].value, a.estimates.force_N[1].value, a.estimates.force_N[2].value);
  CHECK(approx_equal(F, Fg, 0.0, 1e-10));
  CHECK_THAT(Q, Catch::Matchers::WithinRel(a.estimates.heat_rate_W.value, 1e-10));
  CHECK(a.batches == 3);

  // Same run again: bitwise identical. Different batch size: identical histories, sums equal up to rounding.
  const TpmcResult b = run_tpmc(p.cfg, p.geometry, p.inflow);
  CHECK(b.estimates.C_D.value == a.estimates.C_D.value);
  CHECK(b.estimates.heat_rate_W.value == a.estimates.heat_rate_W.value);
  p.cfg.tpmc.batch_size = 150000;
  const TpmcResult c = run_tpmc(p.cfg, p.geometry, p.inflow);
  CHECK(c.batches == (VLEO_TEST_SCALE == 1 ? 4u : (600000u / VLEO_TEST_SCALE + 149999u) / 150000u));
  CHECK_THAT(c.estimates.C_D.value, Catch::Matchers::WithinRel(a.estimates.C_D.value, 1e-12));
  CHECK_THAT(c.estimates.C_D.std_error, Catch::Matchers::WithinRel(a.estimates.C_D.std_error, 1e-9));
  CHECK(c.counters.surface_interactions == a.counters.surface_interactions);

  // Coefficients are the forces normalised with q A (and L for moments).
  const double qa = p.cfg.derived.dynamic_pressure_Pa * p.cfg.reference.area_m2;
  CHECK_THAT(a.estimates.C_D.value, Catch::Matchers::WithinRel(dot(Fg, p.cfg.derived.aero_axes.drag) / qa, 1e-12));
  CHECK_THAT(a.estimates.C_L.value, Catch::Matchers::WithinRel(dot(Fg, p.cfg.derived.aero_axes.lift) / qa, 1e-12));

  // Output writers.
  const std::string json = results_json(a, p.cfg, "2026-01-01T00:00:00Z");
  for (const std::string& key : std::vector<std::string>{
           "\"force_N\"", "\"moment_Nm\"", "\"C_D\"", "\"C_L\"", "\"C_M\"", "\"heat_rate_W\"", "\"std_error\"",
           "\"confidence_interval\"", "\"histories\": " + std::to_string(600000 / VLEO_TEST_SCALE)})
    CHECK(json.find(key) != std::string::npos);
  const std::string csv = results_csv(a);
  CHECK(csv.find("C_D,-,") != std::string::npos);
  const std::string sf = surface_fields_csv(a, p.geometry);
  CHECK(static_cast<std::size_t>(std::count(sf.begin(), sf.end(), '\n')) == p.geometry.host.size() + 1);
}

TEST_CASE("Convergence stop on the standard error of a target quantity", "[tpmc][statistics]") {
  const TriangleSoup sat = read_stl(std::string(VLEO_SOURCE_DIR) + "/examples/geometry/satellite.stl");
  Problem p = make_problem(sat, maxwell_yaml(1.0), Vec3(-7800, 0, 0), 900.0, "    O: 1.0\n",
                           "tpmc:\n  particle_histories: 50000000\n  batch_size: 20000\n"
                           "  convergence:\n    quantity: C_D\n    relative_error: 0.01\n    min_histories: 100000\n");
  const TpmcResult r = run_tpmc(p.cfg, p.geometry, p.inflow);
  CHECK(r.converged);
  CHECK(r.histories >= 100000);
  CHECK(r.histories < 50000000);
  CHECK(r.histories % 20000 == 0);
  CHECK(r.estimates.C_D.std_error <= 0.01 * r.estimates.C_D.value);
  // One batch earlier the criterion was not yet met (or min_histories not reached).
  CHECK(r.warnings.empty());

  // Unreachable target: runs to particle_histories and warns.
  p.cfg.tpmc.particle_histories = 60000;
  p.cfg.tpmc.convergence->relative_error = 1e-6;
  p.cfg.tpmc.convergence->min_histories = 0;
  const TpmcResult s = run_tpmc(p.cfg, p.geometry, p.inflow);
  CHECK(!s.converged);
  CHECK(s.histories == 60000);
  CHECK(!s.warnings.empty());
}

TEST_CASE("Statistics helpers", "[statistics]") {
  CHECK_THAT(critical_value(0.95), Catch::Matchers::WithinAbs(1.959963984540054, 1e-12));
  CHECK_THAT(critical_value(0.99), Catch::Matchers::WithinAbs(2.5758293035489004, 1e-12));
  CHECK_THAT(normal_quantile(0.5), Catch::Matchers::WithinAbs(0.0, 1e-15));
  CHECK_THAT(normal_quantile(1e-10), Catch::Matchers::WithinAbs(-6.361340902404056, 1e-10));
  // Chan merge equals the one-pass result.
  Moments a, b, all;
  auto add = [](Moments& m, double x) {
    Moments one;
    one.n = 1;
    one.mean = x;
    m.merge(one);
  };
  for (int i = 0; i < 1000; ++i) {
    const double x = (i % 7 == 0) ? 1e3 + i : 0.0;
    add(i < 400 ? a : b, x);
    add(all, x);
  }
  a.merge(b);
  CHECK(a.n == 1000);
  CHECK_THAT(a.mean, Catch::Matchers::WithinRel(all.mean, 1e-14));
  CHECK_THAT(a.m2, Catch::Matchers::WithinRel(all.m2, 1e-12));
  const Estimate e = make_estimate(a, 2.0, 1.96);
  CHECK_THAT(e.value, Catch::Matchers::WithinRel(2.0 * a.mean, 1e-15));
  CHECK_THAT(e.ci_high - e.ci_low, Catch::Matchers::WithinRel(2 * 1.96 * e.std_error, 1e-14));
}

// ---------------------------------------------------------------------------
// MD kernel (docs/md_kernel.md)
// ---------------------------------------------------------------------------

namespace {

fs::path write_kernel(const std::string& name, const std::string& text) {
  const fs::path dir = fs::temp_directory_path() / "vleo_test_tpmc";
  fs::create_directories(dir);
  const fs::path f = dir / name;
  std::ofstream(f) << text;
  return f;
}

// One bin; impacts: 25 % nothing, 25 % one O, 50 % one O2 + one O.
const char* kMixedKernel = R"(vleo_md_kernel 1
# test table
incident_species O
speed_mps 8000
bins 1
30.0 3
impacts 3
0.25 0
0.25 1
0.5 2
fragments 3
1 1000 500 2000
2 100 300 3000
1 0 -200 1500
end
)";

// Two bins (20 and 40 deg): below adsorbs everything, above emits one O.
const char* kTwoBinKernel = R"(vleo_md_kernel 1
incident_species O
speed_mps 8000
bins 2
20 1
40 1
impacts 2
1 0
1 1
fragments 1
1 0 0 1000
end
)";

const char* kAdsorbingKernel = R"(vleo_md_kernel 1
incident_species O
speed_mps 8000
bins 1
45 1
impacts 1
1 0
fragments 0
end
)";

struct ScatterSamples {
  std::vector<Vec3> dp;
  std::vector<double> de, weight;
  std::vector<int> absorbed, o2;
};

ScatterSamples sample_kernel(const MdKernelTable& table, const Vec3& v_in, std::size_t n) {
  MdKernelDevice md = upload(table);
  md.species_in = 0;
  md.species_o2 = 1;
  md.mass_o = find_species("O")->mass_kg;
  GasSection g;
  const auto o2 = *find_species("O2");
  g.species.push_back({"O2", 1.0, o2.mass_kg, o2.vhs, o2.modes});
  md.modes_o2 = make_species_modes(g).front();
  Kokkos::View<double* [6]> out("out", n);
  Kokkos::parallel_for(
      "md_samples", Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>(0, n), KOKKOS_LAMBDA(const std::size_t i) {
        SurfaceEvent e{};
        e.velocity_in = v_in;
        e.normal_gas = Vec3(0, 0, 1);
        e.species = 0;
        RandomStream rng(99, i, 1u, RngStream::Test);
        const InteractionResult r = md.scatter(e, Vec3(), 300.0, rng);
        out(i, 0) = r.dp.x;
        out(i, 1) = r.dp.y;
        out(i, 2) = r.dp.z;
        out(i, 3) = r.de;
        out(i, 4) = r.absorbed ? -1.0 : r.weight_factor;
        out(i, 5) = (!r.absorbed && r.species == 1u) ? 1.0 : 0.0;
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  ScatterSamples s;
  for (std::size_t i = 0; i < n; ++i) {
    s.dp.emplace_back(h(i, 0), h(i, 1), h(i, 2));
    s.de.push_back(h(i, 3));
    s.absorbed.push_back(h(i, 4) < 0 ? 1 : 0);
    s.weight.push_back(h(i, 4));
    s.o2.push_back(static_cast<int>(h(i, 5)));
  }
  return s;
}

template <class F>
void check_mean(std::size_t n, F value, double ref, const char* what) {
  double s = 0, s2 = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double v = value(i);
    s += v;
    s2 += v * v;
  }
  const double nn = static_cast<double>(n);
  const double mean = s / nn, se = std::sqrt(std::max(s2 / nn - mean * mean, 0.0) / nn);
  INFO(what << ": " << mean << " +- " << se << ", reference " << ref);
  CHECK(std::fabs(mean - ref) <= 5.0 * se + 1e-12 * std::fabs(ref));
}

std::string md_surface_yaml(const fs::path& kernel, const std::string& base = "maxwell") {
  std::ostringstream os;
  os << "surface:\n  model: " << base << "\n  temperature_K: 300\n  maxwell:\n    diffuse_fraction: 1.0\n"
     << "  md_kernel:\n    file: " << kernel.string() << "\n";
  return os.str();
}

}  // namespace

TEST_CASE("MD kernel: reading and checking the table", "[tpmc][md_kernel]") {
  const MdKernelTable t = read_md_kernel(write_kernel("mixed.txt", kMixedKernel));
  CHECK(t.incident_species == "O");
  CHECK(t.speed_mps == 8000.0);
  CHECK(t.theta_center_deg.size() == 1);
  CHECK(t.impact_weight.size() == 3);
  CHECK(t.frag_atoms.size() == 3);
  const auto m = md_kernel_bin_moments(t);
  REQUIRE(m.size() == 1);
  CHECK_THAT(m[0].atoms_out, Catch::Matchers::WithinRel(0.25 * 1 + 0.5 * 3, 1e-14));
  CHECK_THAT(m[0].p_out_n, Catch::Matchers::WithinRel(0.25 * 2000 + 0.5 * (2 * 3000 + 1500), 1e-14));

  auto bad = [](const std::string& name, std::string text, const std::string& from, const std::string& to) {
    text.replace(text.find(from), from.size(), to);
    return write_kernel(name, text);
  };
  const std::string k = kMixedKernel;
  CHECK_THROWS_WITH(read_md_kernel(bad("b1.txt", k, "vleo_md_kernel 1", "vleo_md_kernel 2")),
                    Catch::Matchers::ContainsSubstring("header"));
  CHECK_THROWS_WITH(read_md_kernel(bad("b2.txt", k, "0.5 2", "0.4 2")),
                    Catch::Matchers::ContainsSubstring("do not sum to 1"));
  CHECK_THROWS_WITH(read_md_kernel(bad("b3.txt", k, "1 0 -200 1500", "1 0 -200 -1500")),
                    Catch::Matchers::ContainsSubstring("v_n > 0"));
  CHECK_THROWS_WITH(read_md_kernel(bad("b4.txt", k, "1 0 -200 1500", "3 0 -200 1500")),
                    Catch::Matchers::ContainsSubstring("1 (O) or 2 (O2)"));
  CHECK_THROWS_WITH(read_md_kernel(bad("b5.txt", k, "fragments 3", "fragments 4")),
                    Catch::Matchers::ContainsSubstring("fragment count"));
  CHECK_THROWS_WITH(read_md_kernel(bad("b6.txt", k, "incident_species O", "incident_species N")),
                    Catch::Matchers::ContainsSubstring("incident_species O"));
  CHECK_THROWS_WITH(read_md_kernel(fs::path("/nonexistent/kernel.txt")), Catch::Matchers::ContainsSubstring("cannot open"));
}

TEST_CASE("MD kernel: sampled outcomes reproduce the table", "[tpmc][md_kernel][physics]") {
  const MdKernelTable t = read_md_kernel(write_kernel("mixed.txt", kMixedKernel));
  const double V = 8000.0, th = 30.0 * constants::pi / 180.0;
  const Vec3 v_in(V * std::sin(th), 0.0, -V * std::cos(th));  // t = +x, b = +y, n = +z
  const std::size_t n = 400000 / VLEO_TEST_SCALE;
  const ScatterSamples s = sample_kernel(t, v_in, n);
  const double m = find_species("O")->mass_kg;
  // mean outgoing momentum (local = global here): x 350 m, y 0 (mirror), z 4250 m
  check_mean(n, [&](std::size_t i) { return s.dp[i].x; }, m * v_in.x - 350.0 * m, "dp_x");
  check_mean(n, [&](std::size_t i) { return s.dp[i].y; }, 0.0, "dp_y");
  check_mean(n, [&](std::size_t i) { return s.dp[i].z; }, m * v_in.z - 4250.0 * m, "dp_z");
  check_mean(n, [&](std::size_t i) { return static_cast<double>(s.absorbed[i]); }, 0.25, "P(adsorbed)");
  check_mean(n, [&](std::size_t i) { return static_cast<double>(s.o2[i]); }, 0.25, "P(continue as O2)");
  check_mean(n, [&](std::size_t i) { return s.absorbed[i] ? 0.0 : s.weight[i]; }, 0.25 * 1 + 0.5 * 2, "weight");
  // energy: translational out plus O2 internal energy at T_w (rotation k T_w, harmonic vibration)
  const auto o2 = *find_species("O2");
  const double kT = constants::k_B * 300.0, tv = o2.modes.vib_temperature_K;
  const double e_vib = constants::k_B * tv / std::expm1(tv / 300.0);
  const double e_out = 0.25 * 0.5 * m * (1000. * 1000 + 500 * 500 + 2000 * 2000) +
                       0.5 * (0.5 * 2 * m * (100. * 100 + 300 * 300 + 3000 * 3000) + kT + e_vib +
                              0.5 * m * (200. * 200 + 1500 * 1500));
  check_mean(n, [&](std::size_t i) { return s.de[i]; }, 0.5 * m * V * V - e_out, "dE");
}

TEST_CASE("MD kernel: linear interpolation between bins", "[tpmc][md_kernel]") {
  const MdKernelTable t = read_md_kernel(write_kernel("twobin.txt", kTwoBinKernel));
  const std::size_t n = 100000 / VLEO_TEST_SCALE;
  for (const auto& [deg, p_ads] : {std::pair{10.0, 1.0}, {25.0, 0.75}, {35.0, 0.25}, {60.0, 0.0}}) {
    const double a = deg * constants::pi / 180.0;
    const ScatterSamples s = sample_kernel(t, {8000 * std::sin(a), 0, -8000 * std::cos(a)}, n);
    INFO("theta = " << deg);
    check_mean(n, [&](std::size_t i) { return static_cast<double>(s.absorbed[i]); }, p_ads, "P(adsorbed)");
  }
}

TEST_CASE("MD kernel in TPMC: adsorbing surface takes all incident momentum and energy", "[tpmc][md_kernel][plate]") {
  // O is adsorbed (MD kernel), He scatters diffusely (Maxwell fallback): the
  // plate force is the incident O flux plus the Maxwell result for He.
  const fs::path kernel = write_kernel("adsorbing.txt", kAdsorbingKernel);
  const double a = 40.0 * constants::pi / 180.0, V = 7500.0, T = 900.0, Tw = 300.0;
  const Vec3 u(-V * std::cos(a), 0.0, -V * std::sin(a));
  Problem p = make_problem(unit_plate(), md_surface_yaml(kernel), u, T, "    O: 0.7\n    He: 0.3\n",
                           tpmc_yaml(2000000, 500000), false);
  const TpmcResult r = run_tpmc(p.cfg, p.geometry, p.inflow);
  REQUIRE(r.counters.balanced());
  REQUIRE(r.md_kernel);
  CHECK(r.md_kernel->impacts == 1);
  CHECK(r.counters.adsorbed > 0);
  CHECK(r.counters.lost_inside_body + r.counters.invalid == 0);

  Vec3 F;
  double Q = 0;
  for (const auto& sp : p.cfg.gas.species) {
    const double nd = p.cfg.gas.number_density_m3 * sp.mole_fraction;
    for (const Vec3& nrm : {Vec3(0, 0, 1), Vec3(0, 0, -1)}) {
      if (sp.name == "O") {
        const SideFlux f = side_flux(nrm, u, nd, T, sp.mass_kg);
        F += -f.P_i * nrm + f.tau_i;
        Q += f.E_i;
      } else {
        const PlateResult pr = plate_maxwell(nrm, u, nd, T, sp.mass_kg, 1.0, Tw);
        F += pr.force;
        Q += pr.heat;
      }
    }
  }
  const auto& e = r.estimates;
  const double floor = 1e-12 * norm(F);
  check_stat(e.force_N[0], F.x, "F_x", floor);
  check_stat(e.force_N[1], F.y, "F_y", floor);
  check_stat(e.force_N[2], F.z, "F_z", floor);
  check_stat(e.heat_rate_W, Q, "Q");
  const std::string json = results_json(r, p.cfg, "2026-01-01T00:00:00Z");
  CHECK(json.find("\"md_kernel\"") != std::string::npos);
  CHECK(json.find("\"adsorbed\"") != std::string::npos);
}

TEST_CASE("MD kernel: configuration checks", "[tpmc][md_kernel][config]") {
  const fs::path kernel = write_kernel("adsorbing.txt", kAdsorbingKernel);
  const Vec3 u(-7500, 0, 0);
  // accepted: path resolved, written back by the config writer
  Problem p = make_problem(unit_plate(), md_surface_yaml(kernel), u, 900.0, "    O: 1.0\n", tpmc_yaml(1000, 1000), false);
  REQUIRE(p.cfg.surface.md_kernel);
  CHECK(p.cfg.surface.md_kernel->resolved_file == kernel);
  // rejected: DSMC, no O in the gas, missing file
  {
    const fs::path dir = kernel.parent_path();
    const fs::path stl = dir / "md_plate.stl";
    write_stl_ascii(stl, unit_plate());
    std::ostringstream y;
    y << "simulation:\n  name: t\n  mode: dsmc\n  random_seed: 1\n"
      << "geometry:\n  file: " << stl.string() << "\n  require_closed: false\n"
      << "reference:\n  area_m2: 1.0\n  length_m: 1.0\n  moment_center_m: [0, 0, 0]\n  lift_axis_body: [0, 0, 1]\n"
      << "gas:\n  number_density_m3: 1.0e14\n  translational_temperature_K: 900\n"
      << "  bulk_velocity_body_mps: [-7500, 0, 0]\n  species:\n    O: 1.0\n"
      << md_surface_yaml(kernel);
    CHECK_THROWS_WITH(parse_simulation_config(y.str(), dir),
                      Catch::Matchers::ContainsSubstring("supported for simulation.mode 'tpmc' only"));
  }
  CHECK_THROWS_WITH(make_problem(unit_plate(), md_surface_yaml(kernel), u, 900.0, "    He: 1.0\n",
                                 tpmc_yaml(1000, 1000), false),
                    Catch::Matchers::ContainsSubstring("has no 'O'"));
  CHECK_THROWS_WITH(make_problem(unit_plate(), md_surface_yaml(kernel.parent_path() / "missing.txt"), u, 900.0,
                                 "    O: 1.0\n", tpmc_yaml(1000, 1000), false),
                    Catch::Matchers::ContainsSubstring("cannot open"));
}

// ---------------------------------------------------------------------------
// Per-species surface models (surface.species.<name>)
// ---------------------------------------------------------------------------

TEST_CASE("Per-species surface models: each species follows its own model", "[tpmc][physics][plate][species_gsi]") {
  // base: Maxwell diffuse; He: specular override. With an MD kernel the O part
  // is fully adsorbed and He keeps its override.
  const bool with_md = GENERATE(false, true);
  INFO("MD kernel for O: " << with_md);
  const double a = 35.0 * constants::pi / 180.0, V = 7500.0, T = 900.0, Tw = 300.0;
  const Vec3 u(-V * std::cos(a), 0.0, -V * std::sin(a));
  std::string surf = maxwell_yaml(1.0, Tw) + "  species:\n    He:\n      model: maxwell\n      maxwell:\n"
                                             "        diffuse_fraction: 0.0\n";
  if (with_md) surf += "  md_kernel:\n    file: " + write_kernel("adsorbing.txt", kAdsorbingKernel).string() + "\n";
  Problem p = make_problem(unit_plate(), surf, u, T, "    O: 0.6\n    He: 0.4\n", tpmc_yaml(2000000, 500000), false);
  REQUIRE(p.cfg.surface.species_models.size() == 1);
  const TpmcResult r = run_tpmc(p.cfg, p.geometry, p.inflow);
  REQUIRE(r.counters.balanced());
  CHECK(r.counters.lost_inside_body + r.counters.invalid == 0);

  Vec3 F;
  double Q = 0;
  for (const auto& sp : p.cfg.gas.species) {
    const double nd = p.cfg.gas.number_density_m3 * sp.mole_fraction;
    for (const Vec3& nrm : {Vec3(0, 0, 1), Vec3(0, 0, -1)}) {
      if (sp.name == "He") {
        F += plate_maxwell(nrm, u, nd, T, sp.mass_kg, 0.0, Tw).force;  // specular: no heat
      } else if (with_md) {
        const SideFlux f = side_flux(nrm, u, nd, T, sp.mass_kg);
        F += -f.P_i * nrm + f.tau_i;
        Q += f.E_i;
      } else {
        const PlateResult pr = plate_maxwell(nrm, u, nd, T, sp.mass_kg, 1.0, Tw);
        F += pr.force;
        Q += pr.heat;
      }
    }
  }
  const auto& e = r.estimates;
  const double floor = 1e-12 * norm(F);
  check_stat(e.force_N[0], F.x, "F_x", floor);
  check_stat(e.force_N[1], F.y, "F_y", floor);
  check_stat(e.force_N[2], F.z, "F_z", floor);
  check_stat(e.heat_rate_W, Q, "Q");
}

TEST_CASE("Per-species surface models: configuration checks", "[tpmc][config][species_gsi]") {
  const Vec3 u(-7500, 0, 0);
  const std::string base = cll_yaml(0.9, 0.9);
  // accepted, round trip through the resolved configuration
  Problem p = make_problem(unit_plate(), base + "  species:\n    N2:\n      model: cll\n      cll:\n        alpha_n: 0.5\n"
                                                "        sigma_t: 0.7\n",
                           u, 900.0, "    O: 0.7\n    N2: 0.3\n", tpmc_yaml(1000, 1000), false);
  REQUIRE(p.cfg.surface.species_models.size() == 1);
  const auto& m = p.cfg.surface.species_models[0];
  CHECK(m.species == "N2");
  CHECK(m.model == GSIModel::CLL);
  CHECK(m.cll->alpha_n == 0.5);
  CHECK(m.cll->sigma_t == 0.7);
  CHECK(m.cll->alpha_rot == 0.5);  // default alpha_n
  const SimulationConfig again = parse_simulation_config(to_resolved_yaml(p.cfg), fs::temp_directory_path());
  REQUIRE(again.surface.species_models.size() == 1);
  CHECK(again.surface.species_models[0].cll->sigma_t == 0.7);

  auto bad = [&](const std::string& extra, const std::string& gas) {
    return make_problem(unit_plate(), base + extra, u, 900.0, gas, tpmc_yaml(1000, 1000), false);
  };
  CHECK_THROWS_WITH(bad("  species:\n    He:\n      model: maxwell\n      maxwell:\n        diffuse_fraction: 1\n",
                        "    O: 1.0\n"),
                    Catch::Matchers::ContainsSubstring("is not a species of gas.species"));
  CHECK_THROWS_WITH(bad("  species:\n    O:\n      model: cll\n", "    O: 1.0\n"),
                    Catch::Matchers::ContainsSubstring("required when model is 'cll'"));
  CHECK_THROWS_WITH(bad("  species:\n    O:\n      model: maxwell\n      maxwell:\n        diffuse_fraction: 1\n"
                        "  md_kernel:\n    file: " + write_kernel("adsorbing.txt", kAdsorbingKernel).string() + "\n",
                        "    O: 1.0\n"),
                    Catch::Matchers::ContainsSubstring("uses surface.md_kernel"));
}
