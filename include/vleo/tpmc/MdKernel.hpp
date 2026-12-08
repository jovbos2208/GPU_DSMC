#pragma once

// Tabulated gas-surface scattering kernel from molecular dynamics (MD kernel).
// Physics, file format and validation: docs/md_kernel.md.
//
// The table holds MD impacts of one incident species (atomic oxygen) on a
// surface, binned in the polar incidence angle theta. Each impact has a weight
// (within its bin) and 0..k outgoing fragments of 1 or 2 O atoms, each with a
// velocity in the local frame of the impact:
//     t = tangential direction of the incident velocity (wall frame),
//     b = n x t,  n = unit normal pointing into the gas.
//
// Sampling one incident O atom (relative velocity c_in = v_in - v_w):
//   1. theta = angle between -c_in and n; choose one of the two neighbouring
//      bins by linear interpolation between the bin centres (clamped).
//   2. Draw one impact of the bin by weight (inverse CDF).
//   3. Mirror b -> -b with probability 1/2 (mirror-symmetric surface on average).
//   4. Fragments in the body frame: v_f = v_t t + v_b b + v_n n + v_w.
//      Internal energy of O2 fragments: equilibrium at the wall temperature.
//   5. Event balance with ALL fragments (explicit_balance):
//        dp = m_O v_in - sum_f m_f v_f
//        dE = 1/2 m_O |c_in|^2 + e_int,in - sum_f (1/2 m_f |c_f|^2 + e_int,f)
//      No fragment: the history ends (Adsorbed). Otherwise the history
//      continues with one fragment chosen uniformly, weight_factor = k.
//
// The table is used as recorded: its fragment velocities do not depend on the
// incident speed (MD data at one speed, e.g. 8 km/s), and the chemical energy
// of recombination is not part of the energy balance.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include "vleo/core/Frames.hpp"
#include "vleo/core/InternalEnergy.hpp"
#include "vleo/core/PhysicalConstants.hpp"
#include "vleo/core/Random.hpp"
#include "vleo/core/Vec3.hpp"
#include "vleo/particles/Transport.hpp"

namespace vleo {

// Host-side table as read from the file.
struct MdKernelTable {
  std::string incident_species;           // "O"
  double speed_mps = 0.0;                 // incident speed of the MD data (informational)
  std::vector<double> theta_center_deg;   // per bin, increasing
  std::vector<std::uint32_t> bin_start;   // impacts of bin b: [bin_start[b], bin_start[b+1])
  std::vector<double> impact_weight;      // within its bin, sums to 1 per bin
  std::vector<std::uint32_t> frag_start;  // fragments of impact i: [frag_start[i], frag_start[i+1])
  std::vector<std::uint8_t> frag_atoms;   // 1 (O) or 2 (O2)
  std::vector<Vec3> frag_velocity;        // (v_t, v_b, v_n) [m/s]
  std::filesystem::path source;
};

// Reads and checks a kernel file (format "vleo_md_kernel 1", docs/md_kernel.md).
// Throws std::runtime_error with the file name and line on any error.
MdKernelTable read_md_kernel(const std::filesystem::path& file);

// Mean outcome per incident atom at the bin centres, from the table alone
// (used for reporting and tests): atoms out, normal/tangential momentum and
// translational energy out, in units of m_O, m_O, m_O.
struct MdKernelBinMoments {
  double theta_deg, atoms_out, p_out_n, p_out_t, e_out;
};
std::vector<MdKernelBinMoments> md_kernel_bin_moments(const MdKernelTable& t);

struct MdKernelDevice {
  Kokkos::View<const double*> theta_center;  // [deg]
  Kokkos::View<const std::uint32_t*> bin_start;
  Kokkos::View<const double*> impact_cdf;    // cumulative weight within the bin, last = 1
  Kokkos::View<const std::uint32_t*> frag_start;
  Kokkos::View<const std::uint8_t*> frag_atoms;
  Kokkos::View<const double*[3]> frag_velocity;
  std::uint32_t species_in = 0;   // species index of O (the only species the kernel applies to)
  std::uint32_t species_o2 = 0;   // species index of O2 (may lie beyond the gas mixture)
  double mass_o = 0.0;
  SpeciesModes modes_o2;
  bool enabled = false;

  KOKKOS_INLINE_FUNCTION bool applies(std::uint32_t species) const { return enabled && species == species_in; }

  KOKKOS_INLINE_FUNCTION InteractionResult scatter(const SurfaceEvent& e, const Vec3& wall_velocity,
                                                   double wall_temperature_K, RandomStream& rng) const {
    const Vec3& n = e.normal_gas;
    const Vec3 c_in = e.velocity_in - wall_velocity;
    const double cn = dot(c_in, n);  // < 0
    const Vec3 ct = c_in - cn * n;
    const double ct_len = norm(ct);
    Vec3 t;
    if (ct_len > 1.0e-12 * norm(c_in)) {
      t = (1.0 / ct_len) * ct;
    } else {
      t = make_basis_from_normal(n).t1;  // normal incidence: direction irrelevant
    }
    const Vec3 b = cross(n, t);
    const double theta = Kokkos::atan2(ct_len, -cn) * (180.0 / constants::pi);

    // 1. bin (stochastic linear interpolation between centres)
    const int nb = static_cast<int>(theta_center.extent(0));
    int bin = 0;
    const double u_bin = rng.uniform();
    if (theta >= theta_center(nb - 1)) {
      bin = nb - 1;
    } else if (theta > theta_center(0)) {
      int hi = 1;
      while (theta_center(hi) < theta) ++hi;
      const double frac = (theta - theta_center(hi - 1)) / (theta_center(hi) - theta_center(hi - 1));
      bin = u_bin < frac ? hi : hi - 1;
    }
    // 2. impact by inverse CDF (binary search for the first cdf > u)
    const double u_imp = rng.uniform();
    std::uint32_t lo = bin_start(bin), hi = bin_start(bin + 1) - 1;
    while (lo < hi) {
      const std::uint32_t mid = lo + (hi - lo) / 2;
      if (impact_cdf(mid) > u_imp) hi = mid;
      else lo = mid + 1;
    }
    const std::uint32_t imp = lo;
    // 3. mirror
    const double mirror = rng.uniform() < 0.5 ? -1.0 : 1.0;

    // 4./5. fragments and balance
    const std::uint32_t f0 = frag_start(imp), f1 = frag_start(imp + 1);
    const std::uint32_t k = f1 - f0;
    InteractionResult r{e.velocity_in, e.e_rot_in, e.e_vib_in};
    r.explicit_balance = true;
    Vec3 p_out;
    double e_out = 0.0;
    const std::uint32_t chosen = k > 0 ? f0 + static_cast<std::uint32_t>(rng.uniform() * k) : f0;
    for (std::uint32_t f = f0; f < f1; ++f) {
      const bool o2 = frag_atoms(f) == 2;
      const double m = o2 ? 2.0 * mass_o : mass_o;
      const Vec3 c = frag_velocity(f, 0) * t + (mirror * frag_velocity(f, 1)) * b + frag_velocity(f, 2) * n;
      double er = 0.0, ev = 0.0;
      if (o2) {
        er = sample_rotational_energy(modes_o2.rot_dof, wall_temperature_K, rng);
        ev = sample_vibrational_energy(modes_o2.vib, modes_o2.theta_v, wall_temperature_K, rng);
      }
      p_out += m * (c + wall_velocity);
      e_out += 0.5 * m * norm2(c) + er + ev;
      if (f == chosen) {
        r.velocity = c + wall_velocity;
        r.e_rot = er;
        r.e_vib = ev;
        r.species = o2 ? species_o2 : species_in;
      }
    }
    r.dp = mass_o * e.velocity_in - p_out;
    r.de = 0.5 * mass_o * norm2(c_in) + e.e_rot_in + e.e_vib_in - e_out;
    r.absorbed = (k == 0);
    r.weight_factor = static_cast<double>(k > 0 ? k : 1);
    return r;
  }
};

// Uploads a table; species indices and masses are set by the caller.
MdKernelDevice upload(const MdKernelTable& t);

}  // namespace vleo
