#include "vleo/dsmc/CollisionGrid.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

#include "vleo/core/Comm.hpp"

namespace vleo {

namespace {

// Cell size at coordinate x: geometric interpolation between the breakpoints, constant outside.
double profile_size(const SizeProfile& p, double x) {
  if (x <= p.front()[0]) return p.front()[1];
  if (x >= p.back()[0]) return p.back()[1];
  std::size_t k = 1;
  while (p[k][0] < x) ++k;
  const double t = (x - p[k - 1][0]) / (p[k][0] - p[k - 1][0]);
  return p[k - 1][1] * std::pow(p[k][1] / p[k - 1][1], t);
}

// Cell boundaries of a graded axis from lo to hi: x_{i+1} = x_i + size(x_i); a last cell shorter than a third of
// the preceding one is merged into it.
std::vector<double> graded_nodes(const SizeProfile& p, double lo, double hi, std::int64_t max_cells) {
  std::vector<double> nd{lo};
  double x = lo;
  while (x < hi) {
    double step = profile_size(p, x);
    if (!(step > 0.0)) throw GeometryError("DSMC cell size profile: sizes must be positive");
    double next = x + step;
    if (hi - next < step / 3.0) next = hi;
    nd.push_back(std::min(next, hi));
    x = nd.back();
    if (static_cast<std::int64_t>(nd.size()) > max_cells + 1) throw GeometryError("DSMC grid too fine along one axis");
  }
  return nd;
}

Kokkos::View<const double*> to_view(const std::vector<double>& v, const char* label) {
  Kokkos::View<double*> d(label, v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < v.size(); ++i) h(i) = v[i];
  Kokkos::deep_copy(d, h);
  return d;
}

Kokkos::View<const double*, Kokkos::HostSpace> to_host_view(const std::vector<double>& v, const char* label) {
  Kokkos::View<double*, Kokkos::HostSpace> h(label, v.size());
  for (std::size_t i = 0; i < v.size(); ++i) h(i) = v[i];
  return h;
}

}  // namespace

std::array<std::int64_t, 3> grid_dimensions(const Domain& domain, double cell_size, std::int64_t max_cells, bool axisymmetric,
                                            const std::array<SizeProfile, 3>& profile) {
  const Vec3 e = domain.box.extent();
  std::array<std::int64_t, 3> n{};
  for (int k = 0; k < 3; ++k) {
    if (!profile[static_cast<std::size_t>(k)].empty() && !(axisymmetric && k == 2)) {
      n[static_cast<std::size_t>(k)] = static_cast<std::int64_t>(
          graded_nodes(profile[static_cast<std::size_t>(k)], domain.box.lo[k], domain.box.hi[k], max_cells).size()) - 1;
    } else {
      n[static_cast<std::size_t>(k)] =
          (axisymmetric && k == 2) ? 1 : std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil(e[k] / cell_size * (1.0 - 1e-12))));
    }
  }
  return n;
}

DeviceGrid make_device_grid(const Domain& domain, double cell_size, std::int64_t max_cells, bool axisymmetric,
                            const std::array<SizeProfile, 3>& profile, bool with_views) {
  if (!(cell_size > 0.0)) throw GeometryError("DSMC cell size must be positive");
  const Vec3 e = domain.box.extent();
  DeviceGrid g;
  g.origin = domain.box.lo;
  g.axisymmetric = axisymmetric;
  if (axisymmetric && domain.box.lo.y != 0.0)
    throw GeometryError("axisymmetric DSMC: the box must start at the axis (y_min = 0)");
  int n[3];
  std::vector<double> nd[3];
  for (int k = 0; k < 3; ++k) {
    if (!profile[static_cast<std::size_t>(k)].empty() && !(axisymmetric && k == 2)) {
      nd[k] = graded_nodes(profile[static_cast<std::size_t>(k)], domain.box.lo[k], domain.box.hi[k], max_cells);
      if (nd[k].size() > 10000001) throw GeometryError("DSMC grid too fine along one axis");
      n[k] = static_cast<int>(nd[k].size()) - 1;
      continue;
    }
    const double cells = (axisymmetric && k == 2) ? 1.0 : std::ceil(e[k] / cell_size * (1.0 - 1e-12));
    if (cells > 1e7) throw GeometryError("DSMC grid too fine along one axis");
    n[k] = std::max(1, static_cast<int>(cells));
  }
  g.nx = n[0];
  g.ny = n[1];
  g.nz = n[2];
  const std::int64_t total = static_cast<std::int64_t>(n[0]) * n[1] * n[2];
  if (total > max_cells) {
    std::ostringstream os;
    os << "DSMC grid with " << n[0] << " x " << n[1] << " x " << n[2] << " = " << total
       << " cells exceeds the limit of " << max_cells << " cells; increase dsmc.cell_size_m";
    throw GeometryError(os.str());
  }
  g.cell_size = Vec3(e.x / n[0], e.y / n[1], e.z / n[2]);
  g.cell_size_max = g.cell_size;
  for (int k = 0; k < 3; ++k) {
    if (nd[k].empty()) continue;
    double mn = 1e300, mx = 0.0;
    for (std::size_t i = 1; i < nd[k].size(); ++i) {
      mn = std::min(mn, nd[k][i] - nd[k][i - 1]);
      mx = std::max(mx, nd[k][i] - nd[k][i - 1]);
    }
    g.cell_size[k] = mn;
    g.cell_size_max[k] = mx;
    g.graded = true;
  }
  g.inv_cell_size = Vec3(1.0 / g.cell_size.x, 1.0 / g.cell_size.y, 1.0 / g.cell_size.z);
  if (g.graded) {
    if (with_views && !nd[0].empty()) g.nodes_x = to_view(nd[0], "grid_nodes_x"), g.hnodes_x = to_host_view(nd[0], "grid_hnodes_x");
    if (with_views && !nd[1].empty()) g.nodes_y = to_view(nd[1], "grid_nodes_y"), g.hnodes_y = to_host_view(nd[1], "grid_hnodes_y");
    if (with_views && !nd[2].empty()) g.nodes_z = to_view(nd[2], "grid_nodes_z"), g.hnodes_z = to_host_view(nd[2], "grid_hnodes_z");
    // uniform axes of a graded grid: exact division as before
    for (int k = 0; k < 3; ++k)
      if (nd[k].empty()) g.inv_cell_size[k] = 1.0 / (e[k] / n[k]), g.cell_size[k] = e[k] / n[k];
  }
  return g;
}

namespace {

// Classifies the cells that are not cut candidates by their centre (cut
// candidates: CutCellKernel).
struct FractionKernel {
  DeviceGrid grid;
  DeviceGeometry geo;
  Kokkos::View<const std::uint8_t*> candidate;
  Kokkos::View<double*> fraction;
  int ns;
  bool has_closed;
  int first = 0, stride = 1;  // cells first, first + stride, ... (one share per MPI rank)

  KOKKOS_INLINE_FUNCTION void operator()(const int share_index) const {
    const int c = first + stride * share_index;
    if (!has_closed) {
      fraction(c) = 1.0;
      return;
    }
    if (candidate(c)) return;
    fraction(c) = inside_body(geo, grid.cell_box(c).center()) ? 0.0 : 1.0;
  }
};

// Cut candidates: one team per cell, the ns^3 stratified samples are shared
// among the team's threads (M6.7: one thread per cell left the GPU waiting
// for the few thousand cells near the body, independent of their number).
// The outside count is an integer, so the fraction does not depend on the
// summation order.
struct CutCellKernel {
  using Member = Kokkos::TeamPolicy<>::member_type;
  DeviceGrid grid;
  DeviceGeometry geo;
  Kokkos::View<const int*> cells;
  Kokkos::View<double*> fraction;
  int ns;

  KOKKOS_INLINE_FUNCTION void operator()(const Member& t) const {
    const int c = cells(t.league_rank());
    const Aabb b = grid.cell_box(c);
    if (grid.axisymmetric) {
      // (x, r) plane at the mid-plane of the slab: ns x ns points, equal-area strata in r (equal weights)
      const int total2 = ns * ns;
      int outside2 = 0;
      Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(t, total2),
          [&](const int q, int& o) {
            const int i = q % ns, j = q / ns;
            const double r2 = b.lo.y * b.lo.y + (j + 0.5) / ns * (b.hi.y * b.hi.y - b.lo.y * b.lo.y);
            const Vec3 p(b.lo.x + (i + 0.5) * (b.hi.x - b.lo.x) / ns, Kokkos::sqrt(r2), 0.5 * (b.lo.z + b.hi.z));
            o += inside_body(geo, p) ? 0 : 1;
          },
          outside2);
      Kokkos::single(Kokkos::PerTeam(t),
                     [&]() { fraction(c) = static_cast<double>(outside2) / static_cast<double>(total2); });
      return;
    }
    const int total = ns * ns * ns;
    int outside = 0;
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(t, total),
        [&](const int q, int& o) {
          const int i = q % ns, j = (q / ns) % ns, k = q / (ns * ns);
          const Vec3 p(b.lo.x + (i + 0.5) * (b.hi.x - b.lo.x) / ns, b.lo.y + (j + 0.5) * (b.hi.y - b.lo.y) / ns,
                       b.lo.z + (k + 0.5) * (b.hi.z - b.lo.z) / ns);
          o += inside_body(geo, p) ? 0 : 1;
        },
        outside);
    Kokkos::single(Kokkos::PerTeam(t), [&]() { fraction(c) = static_cast<double>(outside) / static_cast<double>(total); });
  }
};

}  // namespace

CollisionGrid make_collision_grid(const Domain& domain, double cell_size, const Geometry& geometry,
                                  const GridOptions& options) {
  CollisionGrid cg;
  cg.grid = make_device_grid(domain, cell_size, options.max_cells, options.axisymmetric, options.profile);
  const DeviceGrid& g = cg.grid;
  const int nc = g.num_cells();

  // Cut candidates: cells overlapping the bounding box of a closed-surface triangle.
  std::vector<std::uint8_t> cand(static_cast<std::size_t>(nc), 0);
  bool has_closed = false;
  for (std::size_t t = 0; t < geometry.host.size(); ++t) {
    if (geometry.host.two_sided[t]) continue;
    has_closed = true;
    const Aabb tb = bounding_box(geometry.host.triangles[t]);
    const int x0 = g.axis_index(0, tb.lo.x), x1 = g.axis_index(0, tb.hi.x);
    const int y0 = g.axis_index(1, tb.lo.y), y1 = g.axis_index(1, tb.hi.y);
    const int z0 = g.axis_index(2, tb.lo.z), z1 = g.axis_index(2, tb.hi.z);
    // A triangle exactly on a cell face touches both neighbours: include them.
    for (int z = std::max(0, z0 - 1); z <= std::min(g.nz - 1, z1 + 1); ++z)
      for (int y = std::max(0, y0 - 1); y <= std::min(g.ny - 1, y1 + 1); ++y)
        for (int x = std::max(0, x0 - 1); x <= std::min(g.nx - 1, x1 + 1); ++x)
          cand[static_cast<std::size_t>(x + g.nx * (y + g.ny * z))] = 1;
  }

  Kokkos::View<std::uint8_t*> d_cand("cut_candidates", static_cast<std::size_t>(nc));
  {
    auto h = Kokkos::create_mirror_view(d_cand);
    for (int c = 0; c < nc; ++c) h(c) = cand[static_cast<std::size_t>(c)];
    Kokkos::deep_copy(d_cand, h);
  }
  // Several MPI ranks (M6.3): every rank classifies every P-th cell
  // (interleaved, so the expensive cut cells near the body are shared evenly);
  // the sum over ranks is exact (one non-zero contribution per cell).
  const int nranks = comm::size(), me = comm::rank();
  cg.gas_fraction = Kokkos::View<double*>("gas_fraction", static_cast<std::size_t>(nc));
  const int mine = nc > me ? (nc - me + nranks - 1) / nranks : 0;
  if (mine > 0)
    Kokkos::parallel_for("vleo::cell_fractions", Kokkos::RangePolicy<>(0, mine),
                         FractionKernel{g, geometry.device, d_cand, cg.gas_fraction, options.samples_per_axis,
                                        has_closed, me, nranks});
  if (has_closed) {  // cut candidates of this rank: every P-th in index order
    std::vector<int> own;
    int k = 0;
    for (int c = 0; c < nc; ++c)
      if (cand[static_cast<std::size_t>(c)] && k++ % nranks == me) own.push_back(c);
    if (!own.empty()) {
      Kokkos::View<int*> d_own("cut_cells", own.size());
      auto h = Kokkos::create_mirror_view(d_own);
      for (std::size_t q = 0; q < own.size(); ++q) h(q) = own[q];
      Kokkos::deep_copy(d_own, h);
      Kokkos::parallel_for("vleo::cut_cell_fractions",
                           Kokkos::TeamPolicy<>(static_cast<int>(own.size()), Kokkos::AUTO),
                           CutCellKernel{g, geometry.device, d_own, cg.gas_fraction, options.samples_per_axis});
    }
  }
  Kokkos::fence();

  Kokkos::View<double*, Kokkos::HostSpace> f("gas_fraction_host", static_cast<std::size_t>(nc));
  Kokkos::deep_copy(f, cg.gas_fraction);
  if (nranks > 1) {
    comm::sum(f.data(), f.size());
    Kokkos::deep_copy(cg.gas_fraction, f);
  }
  Kokkos::View<double*> veff("collision_volume", static_cast<std::size_t>(nc));
  auto hv = Kokkos::create_mirror_view(veff);
  GridReport& r = cg.report;
  r.cells = nc;
  r.domain_volume_m3 = g.total_volume();
  for (int c = 0; c < nc; ++c) {
    const double fc = f(c);
    r.cut_candidates += cand[static_cast<std::size_t>(c)];
    if (fc > 0.0) {
      ++r.gas_cells;
      r.min_positive_fraction = std::min(r.min_positive_fraction, fc);
    } else {
      ++r.solid_cells;
    }
    if (fc > 0.0 && fc < 1.0) ++r.cut_cells;
    if (fc > 0.0 && fc < options.small_fraction) ++r.small_cells;
    const double vc = g.volume(c);
    r.gas_volume_m3 += fc * vc;
    hv(c) = std::max(fc, options.small_fraction) * vc;
  }
  Kokkos::deep_copy(veff, hv);
  cg.collision_volume = veff;
  return cg;
}

}  // namespace vleo
