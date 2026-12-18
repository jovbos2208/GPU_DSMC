// Graded Cartesian grid (M7.5, dsmc.cell_size_profile):
//   - the nodes follow the size profile (geometric interpolation), cell_of is the inverse of cell_box, the cells tile
//     the box (3D and axisymmetric volumes),
//   - NTC on a graded grid: the collision frequency per molecule does not depend on the cell size,
//   - axisymmetric gas on a grid graded in r stays uniform in r^2,
//   - configuration errors and the resolved configuration.
//
// Tolerances (fixed before the tests were run): geometry 1e-12; collision frequency 5 %; uniformity 6 %.

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <filesystem>
#include <numeric>
#include <random>
#include <sstream>

#include "vleo/core/PhysicalConstants.hpp"
#include "vleo/dsmc/CollisionGrid.hpp"
#include "vleo/dsmc/Dsmc.hpp"
#include "vleo/geometry/Primitives.hpp"
#include "vleo/io/ConfigParser.hpp"
#include "vleo/io/ConfigWriter.hpp"

using namespace vleo;
namespace fs = std::filesystem;

namespace {

constexpr double kPi = constants::pi;

struct Case {
  SimulationConfig cfg;
  Geometry geometry;
  InflowModel inflow;
};

Case make_case(bool axi, double L, double R, double n, const std::string& extra, double cell, int ppc,
               const std::string& species = "Ar: 1.0") {
  static int counter = 0;
  const fs::path dir = fs::temp_directory_path() / "vleo_test_dsmc_graded";
  fs::create_directories(dir);
  const fs::path stl = dir / ("body" + std::to_string(counter++) + ".stl");
  const Vec3 c0(0.05 * L, 0.5 * R, axi ? 0.0 : 0.5 * R);
  const TriangleSoup soup = primitives::box(c0 - Vec3(1e-7, 1e-7, 1e-7), c0 + Vec3(1e-7, 1e-7, 1e-7));
  write_stl_ascii(stl, soup);
  const double zlo = axi ? -0.1 * R : 0.0, zhi = axi ? 0.1 * R : R;
  std::ostringstream y;
  y.precision(17);
  y << "geometry: {file: " << stl.string() << "}\n"
    << "simulation: {name: graded, mode: dsmc, random_seed: 63}\n"
    << "domain: {box_min_m: [0, 0, " << zlo << "], box_max_m: [" << L << ", " << R << ", " << zhi << "]}\n"
    << "reference: {area_m2: 1, length_m: 1, moment_center_m: [0,0,0], lift_axis_body: [0,0,1]}\n"
    << "gas: {number_density_m3: " << n << ", translational_temperature_K: 300"
    << ", bulk_velocity_body_mps: [-1.0e-3, 0, 0], species: {" << species << "}}\n"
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

std::vector<double> host_nodes(const Kokkos::View<const double*>& v) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  return std::vector<double>(h.data(), h.data() + h.extent(0));
}

}  // namespace

TEST_CASE("Graded grid: nodes follow the profile, cells tile the box", "[dsmc][graded][grid]") {
  const double L = 0.1, R = 0.05;
  const Case c = make_case(false, L, R, 1e17,
                           "  cell_size_profile:\n    x: [[0, 0.01], [0.05, 0.002], [0.1, 0.002]]\n    y: [[0, 0.005], [0.05, 0.01]]\n",
                           R / 5.0, 20);
  const DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  const DeviceGrid g = make_device_grid(c.inflow.domain, s.cell_size_m, s.grid.max_cells, false, s.grid.profile);
  REQUIRE(g.graded);
  const std::vector<double> nx = host_nodes(g.nodes_x), ny = host_nodes(g.nodes_y);
  REQUIRE(nx.size() == static_cast<std::size_t>(g.nx) + 1);
  CHECK(nx.front() == 0.0);
  CHECK(std::abs(nx.back() - L) < 1e-15);
  CHECK(std::abs(nx[1] - nx[0] - 0.01) < 1e-12);               // first cell: the size at x = 0
  CHECK(nx.back() - nx[nx.size() - 2] < 0.0025);  // the last cell follows the profile (0.002), a remainder is shorter
  for (std::size_t i = 1; i < nx.size(); ++i) CHECK(nx[i] > nx[i - 1]);
  // geometric: the ratio of two neighbouring sizes of the grading zone is constant (0.2^(dx/0.05))
  CHECK(std::abs((nx[2] - nx[1]) / (nx[1] - nx[0]) - std::pow(0.2, (nx[1] - nx[0]) / 0.05)) < 1e-3);
  CHECK(ny.size() == static_cast<std::size_t>(g.ny) + 1);
  CHECK(g.nz == 5);  // z uniform: cell_size_m = R / 5 divides the box
  CHECK(g.cell_size.x < g.cell_size_max.x);
  // cell_of is the inverse of cell_box
  std::mt19937_64 rng(5);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int k = 0; k < 20000; ++k) {
    const Vec3 p(L * u(rng), R * u(rng), R * u(rng));
    const Aabb b = g.cell_box(g.cell_of(p));
    for (int a = 0; a < 3; ++a) {
      CHECK(p[a] >= b.lo[a]);
      CHECK(p[a] <= b.hi[a]);
    }
  }
  // outside the box: nearest boundary cell
  CHECK(g.cell_of(Vec3(-1, -1, -1)) == 0);
  CHECK(g.cell_of(Vec3(2, 2, 2)) == g.num_cells() - 1);
  double sum = 0.0;
  for (int k = 0; k < g.num_cells(); ++k) sum += g.volume(k);
  CHECK(std::abs(sum / (L * R * R) - 1.0) < 1e-12);
  CHECK(std::abs(g.total_volume() / (L * R * R) - 1.0) < 1e-12);
}

TEST_CASE("Graded axisymmetric grid: ring volumes", "[dsmc][graded][axi][grid]") {
  const double L = 0.1, R = 0.05;
  const Case c = make_case(true, L, R, 1e17, "  cell_size_profile:\n    y: [[0, 0.002], [0.05, 0.01]]\n", R / 10.0, 20);
  const DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  const DeviceGrid g = make_device_grid(c.inflow.domain, s.cell_size_m, s.grid.max_cells, true, s.grid.profile);
  CHECK(g.graded);
  CHECK(g.nz == 1);
  CHECK(std::abs(g.total_volume() / (kPi * R * R * L) - 1.0) < 1e-12);
  const CollisionGrid cg = make_collision_grid(c.inflow.domain, s.cell_size_m, c.geometry, s.grid);
  CHECK(std::abs(cg.report.domain_volume_m3 / (kPi * R * R * L) - 1.0) < 1e-12);
  CHECK(std::abs(cg.report.gas_volume_m3 / (kPi * R * R * L) - 1.0) < 1e-3);  // the tiny body
}

TEST_CASE("Graded grid: collision frequency per molecule does not depend on the cell size", "[dsmc][graded][physics]") {
  const double L = 0.02, n = 1e20;
  auto run = [&](const std::string& extra) {
    const Case c = make_case(false, L, L, n, extra, L / 8.0, 80);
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
  const auto graded = run("  cell_size_profile:\n    x: [[0, 0.0025], [0.02, 0.00125]]\n");
  CHECK(uniform.first > 0.0);
  CHECK(std::abs(graded.first / graded.second - 1.0) < 0.05);
  CHECK(std::abs(graded.first / uniform.first - 1.0) < 0.05);
  CHECK(std::abs(graded.second / uniform.second - 1.0) < 0.05);
}

TEST_CASE("Axisymmetric gas on a grid graded in r stays uniform in r^2", "[dsmc][graded][axi][physics]") {
  const double L = 0.1, R = 0.05, n = 1e15;
  const Case c = make_case(true, L, R, n, "  cell_size_profile:\n    y: [[0, 0.003], [0.05, 0.009]]\n", R / 10.0, 200);
  DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  s.timestep_s *= 0.1;  // first-order wall bias of the axisymmetric scheme (test_dsmc_axi)
  DsmcSimulation sim(c.cfg, c.geometry, c.inflow, s);
  sim.fill_freestream();
  const std::size_t n0 = sim.num_particles();
  const int bins = 8;
  std::vector<double> hist(bins, 0.0);
  for (int step = 0; step < 3000; ++step) {
    sim.step(false);
    if (step < 500 || step % 50 != 0) continue;
    for (const Vec3& p : sim.positions())
      hist[static_cast<std::size_t>(std::min(bins - 1, static_cast<int>(p.y * p.y / (R * R) * bins)))] += 1.0;
  }
  sim.compact();
  CHECK(sim.num_particles() == n0);
  const double mean = std::accumulate(hist.begin(), hist.end(), 0.0) / bins;
  for (double h : hist) CHECK(std::abs(h / mean - 1.0) < 0.06);
}

TEST_CASE("Cell size profile: configuration", "[dsmc][graded][config]") {
  auto bad = [](const std::string& extra) { CHECK_THROWS(make_case(false, 0.1, 0.1, 1e17, extra, 0.01, 20)); };
  bad("  cell_size_profile:\n    x: [[0, 0.01]]\n");                      // one breakpoint
  bad("  cell_size_profile:\n    x: [[0.05, 0.01], [0.01, 0.01]]\n");     // positions decrease
  bad("  cell_size_profile:\n    x: [[0, 0.01], [0.05, -1]]\n");          // negative size
  bad("  cell_size_profile:\n    w: [[0, 0.01], [0.05, 0.01]]\n");        // unknown axis
  const Case c = make_case(false, 0.1, 0.1, 1e17, "  cell_size_profile:\n    x: [[0, 0.01], [0.1, 0.002]]\n", 0.01, 20);
  const std::string y = to_resolved_yaml(c.cfg);
  CHECK(y.find("cell_size_profile") != std::string::npos);
  CHECK(!c.cfg.dsmc.cell_size_profile[0].empty());
  CHECK(c.cfg.dsmc.cell_size_profile[1].empty());
}

TEST_CASE("Cell state of a mixture: per-species temperature and velocity (M7.6)", "[dsmc][state][physics]") {
  const double L = 0.02, n = 1e20;
  const Case c = make_case(false, L, L, n, "", L / 5.0, 100, "H2: 0.5, H2_jet: 0.5");
  DsmcSettings s = resolve_dsmc_settings(c.cfg, c.inflow.domain);
  DsmcSimulation sim(c.cfg, c.geometry, c.inflow, s);
  sim.fill_freestream();
  for (int k = 0; k < 200; ++k) sim.step(false);
  sim.enable_cell_state_sampling();
  for (int k = 0; k < 400; ++k) sim.step(true);
  const DsmcCellState st = sim.take_cell_state();
  REQUIRE(st.species_temperature_K.size() == 2);
  REQUIRE(st.species_velocity_mps.size() == 2);
  for (std::size_t q = 0; q < 2; ++q) {
    double t = 0.0, w = 0.0;
    Vec3 u(0, 0, 0);
    for (std::size_t k = 0; k < st.particles.size(); ++k) {
      if (!(st.species_number_density_m3[q][k] > 0.0) || !std::isfinite(st.species_temperature_K[q][k])) continue;
      const double wk = st.species_number_density_m3[q][k];
      t += wk * st.species_temperature_K[q][k];
      u += wk * st.species_velocity_mps[q][k];
      w += wk;
    }
    CHECK(std::abs(t / w / 300.0 - 1.0) < 0.03);
    CHECK(norm(u / w) < 15.0);  // thermal noise of the cell means, c_mp = 1.58 km/s
  }
}
