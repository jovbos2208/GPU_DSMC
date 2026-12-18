#pragma once

// Cartesian background grid for DSMC collisions (docs/dsmc.md section 2).
//
// The grid covers the domain box with nx * ny * nz equal cells (cell edge as
// close as possible to the requested size, exactly dividing the box).
// Cell index c = ix + nx (iy + ny iz).
//
// Gas volume of each cell (M3.9): cells not touched by any closed surface are
// classified by a point-in-body test of their centre (fraction 0 or 1). Cells
// whose box overlaps a triangle's bounding box are "cut candidates"; their
// gas fraction is the share of n^3 stratified sample points (cell-centred
// sub-cell midpoints) that lie outside every closed component. Point-in-body
// uses crossing parity along three generic directions with a majority vote.
// Open (two-sided) surfaces have no volume.
//
// Small cut cells (M3.10): the collision volume is V_eff = max(f, f_min) V_cell
// so that tiny gas fractions cannot blow up the NTC candidate number; cells
// with 0 < f < f_min are counted and reported.

#include <array>
#include <cstdint>
#include <vector>

#include <Kokkos_Core.hpp>

#include "vleo/geometry/Geometry.hpp"
#include "vleo/particles/Domain.hpp"

namespace vleo {

// Cell size profile of one axis (dsmc.cell_size_profile, M7.5): (position, cell size) breakpoints; between them the
// size varies geometrically (log-linear), outside it keeps the value of the end point.
using SizeProfile = std::vector<std::array<double, 2>>;

struct DeviceGrid {
  Vec3 origin;
  Vec3 cell_size;      // uniform axes: the cell edge; graded axes: the smallest edge
  Vec3 cell_size_max;  // uniform axes: = cell_size; graded axes: the largest edge
  Vec3 inv_cell_size;  // uniform axes only
  int nx = 1, ny = 1, nz = 1;
  bool graded = false;                       // at least one axis has node coordinates
  Kokkos::View<const double*> nodes_x, nodes_y, nodes_z;  // n + 1 cell boundaries of a graded axis (empty: uniform)
  // Host copies of the nodes: host code (setup, output) must not read the device views (HIP/CUDA: other memory space).
  Kokkos::View<const double*, Kokkos::HostSpace> hnodes_x, hnodes_y, hnodes_z;
  bool axisymmetric = false;  // y is the radius (>= 0), nz = 1: cells are rings of revolution

  KOKKOS_INLINE_FUNCTION int num_cells() const { return nx * ny * nz; }

  // Cell containing p; points on or (by rounding) slightly outside the domain
  // boundary are clamped to the nearest boundary cell.
  KOKKOS_INLINE_FUNCTION const Kokkos::View<const double*>& nodes(int a) const {
    return a == 0 ? nodes_x : (a == 1 ? nodes_y : nodes_z);
  }
  KOKKOS_INLINE_FUNCTION const Kokkos::View<const double*, Kokkos::HostSpace>& host_nodes(int a) const {
    return a == 0 ? hnodes_x : (a == 1 ? hnodes_y : hnodes_z);
  }
  // Node i of axis a: the host copy in host code, the device view in kernels.
  KOKKOS_INLINE_FUNCTION double node_at(int a, int i) const {
    KOKKOS_IF_ON_HOST(return host_nodes(a)(i);)
    KOKKOS_IF_ON_DEVICE(return nodes(a)(i);)
  }
  KOKKOS_INLINE_FUNCTION int count(int a) const { return a == 0 ? nx : (a == 1 ? ny : nz); }

  // Index of the cell of coordinate x (absolute) along axis a; outside the domain: the nearest boundary cell.
  KOKKOS_INLINE_FUNCTION int axis_index(int a, double x) const {
    const int n = count(a);
    if (graded) {
      if (nodes(a).extent(0) > 0) {  // binary search: nd(i) <= x < nd(i + 1)
        int lo = 0, hi = n;
        while (hi - lo > 1) {
          const int mid = (lo + hi) / 2;
          if (node_at(a, mid) <= x)
            lo = mid;
          else
            hi = mid;
        }
        return lo;
      }
    }
    const int i = static_cast<int>(Kokkos::floor((x - origin[a]) * inv_cell_size[a]));
    return i < 0 ? 0 : (i >= n ? n - 1 : i);
  }
  // Lower and upper boundary of cell i along axis a.
  KOKKOS_INLINE_FUNCTION double node(int a, int i) const {
    if (graded && nodes(a).extent(0) > 0) return node_at(a, i);
    return origin[a] + i * cell_size[a];
  }

  KOKKOS_INLINE_FUNCTION int cell_of(const Vec3& p) const {
    if (!graded) {
      auto idx = [](double x, double inv, int n) {
        int i = static_cast<int>(Kokkos::floor(x * inv));
        return i < 0 ? 0 : (i >= n ? n - 1 : i);
      };
      const Vec3 r = p - origin;
      return idx(r.x, inv_cell_size.x, nx) + nx * (idx(r.y, inv_cell_size.y, ny) + ny * idx(r.z, inv_cell_size.z, nz));
    }
    return axis_index(0, p.x) + nx * (axis_index(1, p.y) + ny * axis_index(2, p.z));
  }

  KOKKOS_INLINE_FUNCTION void indices(int c, int& ix, int& iy, int& iz) const {
    ix = c % nx;
    iy = (c / nx) % ny;
    iz = c / (nx * ny);
  }

  KOKKOS_INLINE_FUNCTION Aabb cell_box(int c) const {
    int ix, iy, iz;
    indices(c, ix, iy, iz);
    Aabb b;
    if (!graded) {
      b.lo = origin + Vec3(ix * cell_size.x, iy * cell_size.y, iz * cell_size.z);
      b.hi = b.lo + cell_size;
      return b;
    }
    b.lo = Vec3(node(0, ix), node(1, iy), node(2, iz));
    b.hi = Vec3(node(0, ix + 1), node(1, iy + 1), node(2, iz + 1));
    return b;
  }

  KOKKOS_INLINE_FUNCTION double cell_volume() const { return cell_size.x * cell_size.y * cell_size.z; }

  // Volume of cell c: box volume, or the ring pi (r_hi^2 - r_lo^2) dx of an axisymmetric grid (r = y).
  KOKKOS_INLINE_FUNCTION double volume(int c) const {
    if (graded) {
      const Aabb b = cell_box(c);
      if (!axisymmetric) return (b.hi.x - b.lo.x) * (b.hi.y - b.lo.y) * (b.hi.z - b.lo.z);
      return 3.14159265358979323846 * (b.hi.y * b.hi.y - b.lo.y * b.lo.y) * (b.hi.x - b.lo.x);
    }
    if (!axisymmetric) return cell_volume();
    const int iy = (c / nx) % ny;
    const double r0 = origin.y + iy * cell_size.y, r1 = r0 + cell_size.y;
    return 3.14159265358979323846 * (r1 * r1 - r0 * r0) * cell_size.x;
  }
  // Total volume of the domain (sum over the cells).
  double total_volume() const {
    if (graded) {
      double v = 0.0;
      for (int c = 0; c < num_cells(); ++c) v += volume(c);
      return v;
    }
    if (!axisymmetric) return cell_volume() * num_cells();
    const double r1 = origin.y + ny * cell_size.y;
    return 3.14159265358979323846 * (r1 * r1 - origin.y * origin.y) * cell_size.x * nx;
  }
};

struct GridOptions {
  int samples_per_axis = 16;       // stratified samples per axis in cut candidates (16^3 = 4096)
  double small_fraction = 0.05;    // f_min for the collision volume
  std::int64_t max_cells = 1 << 24;
  bool axisymmetric = false;       // M7.3: rings of revolution, gas fraction from the (x, r) plane
  std::array<SizeProfile, 3> profile;  // M7.5: graded axes (empty: uniform cells of the nominal size)
};

struct GridReport {
  std::int64_t cells = 0;
  std::int64_t gas_cells = 0;          // f > 0
  std::int64_t solid_cells = 0;        // f == 0
  std::int64_t cut_candidates = 0;     // sampled cells
  std::int64_t cut_cells = 0;          // 0 < f < 1
  std::int64_t small_cells = 0;        // 0 < f < f_min
  double min_positive_fraction = 1.0;
  double gas_volume_m3 = 0.0;
  double domain_volume_m3 = 0.0;
};

struct CollisionGrid {
  DeviceGrid grid;
  Kokkos::View<double*> gas_fraction;      // f per cell
  Kokkos::View<double*> collision_volume;  // V_eff per cell
  GridReport report;
};

// Grid over `domain` with cells of (at most) `cell_size` edge length.
// Cells per axis of make_device_grid without creating device views (usable before Kokkos is initialised).
std::array<std::int64_t, 3> grid_dimensions(const Domain& domain, double cell_size, std::int64_t max_cells, bool axisymmetric = false,
                                            const std::array<SizeProfile, 3>& profile = {});

// with_views = false: no device views for the nodes of a graded grid (setup before Kokkos::initialize; the volume
// functions need the views).
DeviceGrid make_device_grid(const Domain& domain, double cell_size, std::int64_t max_cells = 1 << 24,
                            bool axisymmetric = false, const std::array<SizeProfile, 3>& profile = {},
                            bool with_views = true);

// Collective with several MPI ranks (the cells are classified in parallel).
CollisionGrid make_collision_grid(const Domain& domain, double cell_size, const Geometry& geometry,
                                  const GridOptions& options = {});

// Point-in-body test (majority of three parity rays) for use in kernels.
KOKKOS_INLINE_FUNCTION bool inside_body(const DeviceGeometry& g, const Vec3& p) {
  const Vec3 d1(0.8379611023, 0.4517368852, 0.3062154887);
  const Vec3 d2(-0.3874019561, 0.8436724091, 0.3716015832);
  const Vec3 d3(0.2143879951, -0.3349601827, 0.9175223469);
  const int a = g.bvh.count_crossings(g.mesh, p, d1) & 1;
  const int b = g.bvh.count_crossings(g.mesh, p, d2) & 1;
  const int c = g.bvh.count_crossings(g.mesh, p, d3) & 1;
  return a + b + c >= 2;
}

}  // namespace vleo
