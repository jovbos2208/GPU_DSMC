#include "vleo/particles/Inflow.hpp"

#include <cmath>
#include <sstream>

#include "vleo/core/PhysicalConstants.hpp"
#include "vleo/geometry/Mesh.hpp"

namespace vleo {

namespace {
constexpr double kSqrtPi = 1.77245385090551602730;
}

double flux_factor(double s) {
  // 1 + erf(s) = erfc(-s). For s < 0 both terms are ~exp(-s^2) and nearly
  // cancel; erfc keeps full relative accuracy in the tail, so the difference
  // loses only log10(2 s^2) digits (e.g. 2 digits at s = -8).
  return std::exp(-s * s) + kSqrtPi * s * std::erfc(-s);
}

double number_flux(double n, double c, double s) { return n * c / (2.0 * kSqrtPi) * flux_factor(s); }

double flux_normal_cdf(double z, double s) {
  if (z <= 0.0) return 0.0;
  // G(z) = s sqrt(pi)/2 erf(z - s) - exp(-(z - s)^2)/2 is an antiderivative of z exp(-(z - s)^2).
  auto g = [s](double x) { return 0.5 * kSqrtPi * s * std::erf(x - s) - 0.5 * std::exp(-(x - s) * (x - s)); };
  const double total = 0.5 * flux_factor(s);  // G(inf) - G(0)
  return (g(z) - g(0.0)) / total;
}

Domain make_domain(const DomainSection& cfg, const Aabb& mesh_box, double min_margin) {
  Domain d;
  if (cfg.box_min_m && cfg.box_max_m) {
    d.box.lo = *cfg.box_min_m;
    d.box.hi = *cfg.box_max_m;
    if (cfg.clip_geometry) {  // the box may cut the geometry, but must overlap it
      for (int k = 0; k < 3; ++k)
        if (!(d.box.lo[k] < mesh_box.hi[k] && d.box.hi[k] > mesh_box.lo[k]))
          throw GeometryError(std::string("domain box does not overlap the geometry along axis ") + "xyz"[k]);
      return d;
    }
    for (int k = 0; k < 3; ++k) {
      if (!(d.box.lo[k] <= mesh_box.lo[k] - min_margin && d.box.hi[k] >= mesh_box.hi[k] + min_margin)) {
        std::ostringstream os;
        os << "domain box does not contain the geometry with a margin of at least " << min_margin
           << " m along axis " << "xyz"[k] << " (geometry " << mesh_box.lo[k] << " .. " << mesh_box.hi[k]
           << ", domain " << d.box.lo[k] << " .. " << d.box.hi[k] << ")";
        throw GeometryError(os.str());
      }
    }
    return d;
  }
  const double margin =
      cfg.margin_m ? *cfg.margin_m : kDefaultDomainMarginFraction * max_abs_component(mesh_box.extent());
  if (!(margin >= min_margin)) {
    std::ostringstream os;
    os << "domain margin " << margin << " m is smaller than the minimum " << min_margin << " m";
    throw GeometryError(os.str());
  }
  const Vec3 m(margin, margin, margin);
  d.box.lo = mesh_box.lo - m;
  d.box.hi = mesh_box.hi + m;
  return d;
}

namespace {

// Channels of one face for a drifting Maxwellian (n, T, u) with the composition of `gas`.
struct RectSpec {
  bool in_plane = false;
  double plane = 0.0;
  Vec3 plo, phi;
  double area = 0.0;
  int tally = -1;
  bool axisymmetric = false;
};

void add_face_channels(InflowModel& model, const GasSection& gas, int face, double n, double T, const Vec3& u,
                       const std::vector<double>& shares = {}, const RectSpec* rect = nullptr) {
  double fraction_sum = 0.0;
  auto fraction = [&](std::size_t i) { return shares.empty() ? gas.species[i].mole_fraction : shares[i]; };
  for (std::size_t i = 0; i < gas.species.size(); ++i) fraction_sum += fraction(i);
  const int axis = face / 2;
  const double sign = (face % 2 == 0) ? 1.0 : -1.0;
  const double area = rect ? rect->area : model.domain.area_of_face(face);
  for (std::size_t i = 0; i < gas.species.size(); ++i) {
    const auto& sp = gas.species[i];
    if (!(fraction(i) > 0.0)) continue;  // species not part of this inflow
    InflowChannel ch;
    ch.face = face;
    if (rect) {
      ch.in_plane = rect->in_plane;
      ch.plane = rect->plane;
      ch.plo = rect->plo;
      ch.phi = rect->phi;
      ch.tally = rect->tally;
      ch.axisymmetric = rect->axisymmetric;
    }
    ch.species = static_cast<std::uint32_t>(i);
    ch.thermal_speed = std::sqrt(2.0 * constants::k_B * T / sp.mass_kg);
    ch.rot_dof = sp.modes.rot_dof;
    ch.vib = sp.modes.vib_dof > 0 ? 1 : 0;
    ch.theta_v = sp.modes.vib_temperature_K;
    ch.temperature = T;
    ch.bulk = u;
    ch.s = sign * u[axis] / ch.thermal_speed;
    ch.exp_s2 = std::exp(-ch.s * ch.s);
    if (ch.s >= 0.0) {
      const double mass_a = 1.0 - 0.5 * ch.exp_s2;
      const double mass_b = 0.5 * kSqrtPi * ch.s * std::erfc(-ch.s);
      ch.p_a = mass_a / (mass_a + mass_b);
    }
    const double n_s = n * fraction(i) / fraction_sum;
    ch.rate_per_s = number_flux(n_s, ch.thermal_speed, ch.s) * area;
    model.total_rate_per_s += ch.rate_per_s;
    model.channels.push_back(ch);
  }
}

}  // namespace

InflowModel InflowModel::create(const Domain& domain, const GasSection& gas) {
  InflowModel model;
  model.domain = domain;
  model.bulk_velocity = gas.bulk_velocity_body_mps;
  for (int face = 0; face < 6; ++face)
    add_face_channels(model, gas, face, gas.number_density_m3, gas.translational_temperature_K,
                      gas.bulk_velocity_body_mps);
  if (!(model.total_rate_per_s > 0.0)) throw GeometryError("inflow rate through the domain boundary is zero");
  return model;
}

InflowModel InflowModel::create_face(const Domain& domain, const GasSection& gas, int face, double number_density_m3,
                                     double temperature_K, const Vec3& velocity_mps) {
  InflowModel model;
  model.domain = domain;
  model.bulk_velocity = velocity_mps;
  add_face_channels(model, gas, face, number_density_m3, temperature_K, velocity_mps);
  return model;
}

InflowModel InflowModel::create_rect(const Domain& domain, const GasSection& gas, int face, double plane,
                                     const Vec3& plo, const Vec3& phi, double number_density_m3, double temperature_K,
                                     const Vec3& velocity_mps, const std::vector<double>& shares, int tally,
                                     bool axisymmetric) {
  InflowModel model;
  model.domain = domain;
  model.bulk_velocity = velocity_mps;
  const int axis = face / 2;
  RectSpec r;
  r.in_plane = true;
  r.plane = plane;
  r.plo = plo;
  r.phi = phi;
  r.axisymmetric = axisymmetric;
  r.area = 1.0;
  if (axisymmetric) {
    constexpr double kPi = 3.14159265358979323846;
    if (axis == 2) throw GeometryError("axisymmetric DSMC: no patch or emitter perpendicular to z");
    // ring perpendicular to x: pi (r2^2 - r1^2); cylinder perpendicular to y at r = plane: 2 pi r dx
    r.area = axis == 0 ? kPi * (phi.y * phi.y - plo.y * plo.y) : 2.0 * kPi * plane * (phi.x - plo.x);
  } else {
    for (int k = 0; k < 3; ++k)
      if (k != axis) r.area *= (phi[k] - plo[k]);
  }
  r.tally = tally;
  if (!(r.area > 0.0)) throw GeometryError("a patch or emitter has no area");
  add_face_channels(model, gas, face, number_density_m3, temperature_K, velocity_mps, shares, &r);
  return model;
}

DeviceInflow upload(const InflowModel& model) {
  const std::size_t n = model.channels.size();
  Kokkos::View<double*> cdf("inflow_cdf", n);
  Kokkos::View<InflowChannel*> ch("inflow_channels", n);
  auto hc = Kokkos::create_mirror_view(cdf);
  auto hch = Kokkos::create_mirror_view(ch);
  double acc = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    acc += model.channels[i].rate_per_s;
    hc(i) = acc;
    hch(i) = model.channels[i];
  }
  Kokkos::deep_copy(cdf, hc);
  Kokkos::deep_copy(ch, hch);
  DeviceInflow d;
  d.cdf = cdf;
  d.channels = ch;
  d.num_channels = static_cast<int>(n);
  d.total_rate = acc;
  d.domain = model.domain;
  d.bulk_velocity = model.bulk_velocity;
  return d;
}

}  // namespace vleo
