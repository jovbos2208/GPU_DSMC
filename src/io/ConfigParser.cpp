#include "vleo/io/ConfigParser.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

#include "YamlHelpers.hpp"
#include "vleo/core/PhysicalConstants.hpp"
#include "vleo/core/Species.hpp"

namespace vleo {

namespace fs = std::filesystem;
using namespace io_detail;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr Range kPositive{0.0, kInf, false, true};
constexpr Range kUnitInterval{0.0, 1.0, true, true};

// Tolerance for the sum of species mole fractions.
constexpr double kFractionSumTol = 1.0e-6;

constexpr std::array<EnumEntry<SolverMode>, 2> kModes{{{"tpmc", SolverMode::TPMC}, {"dsmc", SolverMode::DSMC}}};
constexpr std::array<EnumEntry<LengthUnit>, 3> kUnits{
    {{"m", LengthUnit::Metre}, {"cm", LengthUnit::Centimetre}, {"mm", LengthUnit::Millimetre}}};
constexpr std::array<EnumEntry<GSIModel>, 2> kGsi{{{"maxwell", GSIModel::Maxwell}, {"cll", GSIModel::CLL}}};
constexpr std::array<EnumEntry<CollisionModel>, 2> kCollision{
    {{"VHS", CollisionModel::VHS}, {"VSS", CollisionModel::VSS}}};
constexpr std::array<EnumEntry<CollisionKernelMode>, 4> kCollKernel{{{"automatic", CollisionKernelMode::Automatic},
                                                                   {"per_cell", CollisionKernelMode::PerCell},
                                                                   {"waves", CollisionKernelMode::Waves},
                                                                   {"hybrid", CollisionKernelMode::Hybrid}}};
constexpr std::array<EnumEntry<DomainBoundary>, 2> kBoundary{
    {{"open", DomainBoundary::Open}, {"specular", DomainBoundary::Specular}}};
constexpr std::array<EnumEntry<DsmcDimension>, 2> kDimension{{{"3d", DsmcDimension::ThreeD}, {"axisymmetric", DsmcDimension::Axisymmetric}}};
constexpr std::array<EnumEntry<FaceType>, 5> kFaceTypes{{{"specular", FaceType::Specular},
                                                         {"periodic", FaceType::Periodic},
                                                         {"wall", FaceType::Wall},
                                                         {"inflow", FaceType::Inflow},
                                                         {"outflow", FaceType::Outflow}}};
constexpr std::array<EnumEntry<ParameterMode>, 2> kParamMode{
    {{"automatic", ParameterMode::Automatic}, {"fixed", ParameterMode::Fixed}}};
constexpr std::array<EnumEntry<ConvergenceQuantity>, 7> kConvQuantities{{{"C_D", ConvergenceQuantity::CD},
                                                                          {"C_L", ConvergenceQuantity::CL},
                                                                          {"C_Y", ConvergenceQuantity::CY},
                                                                          {"C_Mx", ConvergenceQuantity::CMx},
                                                                          {"C_My", ConvergenceQuantity::CMy},
                                                                          {"C_Mz", ConvergenceQuantity::CMz},
                                                                          {"heat_rate_W", ConvergenceQuantity::HeatRate}}};
constexpr std::array<EnumEntry<OutputFormat>, 3> kFormats{
    {{"json", OutputFormat::JSON}, {"csv", OutputFormat::CSV}, {"hdf5", OutputFormat::HDF5}}};

bool valid_name(const std::string& s) {
  for (char c : s) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                    c == '-' || c == '.';
    if (!ok) return false;
  }
  return !s.empty();
}

fs::path resolve(const fs::path& base_dir, const std::string& p) {
  fs::path path(p);
  if (path.is_relative()) path = base_dir / path;
  return path.lexically_normal();
}

// Fetch an optional section; returns an undefined node if absent.
YAML::Node section(const YAML::Node& root, std::string_view key, Issues& is, Need need) {
  const auto n = child(root, key, "", is, need);
  return n ? *n : YAML::Node(YAML::NodeType::Undefined);
}

void parse_simulation(const YAML::Node& n, SimulationSection& out, Issues& is) {
  const std::string p = "simulation";
  if (!check_map(n, p, {"name", "mode", "random_seed"}, is)) return;
  if (auto v = get_string(n, "name", p, is, Need::Required)) {
    if (!valid_name(*v))
      is.add(p + ".name", "may only contain letters, digits, '_', '-' and '.' (got '" + *v + "')", &n);
    else
      out.name = *v;
  }
  if (auto v = get_enum(n, "mode", p, is, Need::Required, kModes)) out.mode = *v;
  if (auto v = get_uint64(n, "random_seed", p, is, Need::Required)) out.random_seed = *v;
}

void parse_geometry(const YAML::Node& n, const fs::path& base_dir, GeometrySection& out, Issues& is) {
  const std::string p = "geometry";
  if (!check_map(n, p, {"file", "units", "require_closed"}, is)) return;
  if (auto v = get_string(n, "file", p, is, Need::Required)) {
    out.file = *v;
    out.resolved_file = resolve(base_dir, *v);
  }
  if (auto v = get_enum(n, "units", p, is, Need::Optional, kUnits, {{"in", "use m, cm or mm"}})) out.units = *v;
  if (auto v = get_bool(n, "require_closed", p, is, Need::Optional)) out.require_closed = *v;
}

void parse_domain(const YAML::Node& n, DomainSection& out, Issues& is) {
  const std::string p = "domain";
  if (!n.IsDefined()) return;
  if (!check_map(n, p, {"margin_m", "box_min_m", "box_max_m", "clip_geometry"}, is)) return;
  if (auto c = get_bool(n, "clip_geometry", p, is, Need::Optional)) {
    if (!n["box_min_m"].IsDefined())
      is.add(p + ".clip_geometry", "only allowed with box_min_m / box_max_m");
    else
      out.clip_geometry = *c;
  }
  const bool has_margin = n["margin_m"].IsDefined();
  const bool has_min = n["box_min_m"].IsDefined();
  const bool has_max = n["box_max_m"].IsDefined();
  if (has_margin && (has_min || has_max)) {
    is.add(p, "give either margin_m or box_min_m/box_max_m, not both", &n);
    return;
  }
  if (has_margin) {
    if (auto v = get_double_in(n, "margin_m", p, is, Need::Required, kPositive)) out.margin_m = *v;
    return;
  }
  if (has_min || has_max) {
    const auto lo = get_vec3(n, "box_min_m", p, is, Need::Required);
    const auto hi = get_vec3(n, "box_max_m", p, is, Need::Required);
    if (lo && hi) {
      if (!(lo->x < hi->x && lo->y < hi->y && lo->z < hi->z))
        is.add(p, "box_min_m must be smaller than box_max_m in every component", &n);
      else {
        out.box_min_m = *lo;
        out.box_max_m = *hi;
      }
    }
  }
}

void parse_reference(const YAML::Node& n, ReferenceSection& out, Issues& is) {
  const std::string p = "reference";
  if (!check_map(n, p, {"area_m2", "length_m", "moment_center_m", "lift_axis_body"}, is)) return;
  if (auto v = get_double_in(n, "area_m2", p, is, Need::Required, kPositive)) out.area_m2 = *v;
  if (auto v = get_double_in(n, "length_m", p, is, Need::Required, kPositive)) out.length_m = *v;
  if (auto v = get_vec3(n, "moment_center_m", p, is, Need::Required)) out.moment_center_m = *v;
  if (auto v = get_vec3(n, "lift_axis_body", p, is, Need::Required)) {
    if (norm2(*v) == 0.0)
      is.add(p + ".lift_axis_body", "must be a non-zero vector");
    else
      out.lift_axis_body = *v;
  }
}

void parse_species(const YAML::Node& n, const std::string& p, std::vector<SpeciesFraction>& out, Issues& is) {
  if (!n.IsMap() || n.size() == 0) {
    is.add(p, "must be a non-empty mapping species: mole_fraction", &n);
    return;
  }
  std::vector<SpeciesFraction> list;
  bool ok = true;
  std::set<std::string> seen;
  for (auto it = n.begin(); it != n.end(); ++it) {
    const std::string name = it->first.IsScalar() ? it->first.Scalar() : std::string();
    const std::string sp = join_path(p, name);
    if (!seen.insert(name).second) {
      is.add(sp, "duplicate species", &it->first);
      ok = false;
      continue;
    }
    const auto info = find_species(name);
    if (!info) {
      std::string list_str;
      for (const auto& s : known_species())
        if (s.supported) list_str += (list_str.empty() ? "" : ", ") + std::string(s.name);
      is.add(sp, "unknown species (supported: " + list_str + ")", &it->first);
      ok = false;
      continue;
    }
    if (!info->supported) {
      is.add(sp,
             "molecular species are not supported yet: their rotational/vibrational energy modes "
             "(milestone M4) are required for a correct heat transfer",
             &it->first);
      ok = false;
      continue;
    }
    const auto x = scalar_to_double(it->second);
    if (!x) {
      is.add(sp, "mole fraction must be a finite real number", &it->second);
      ok = false;
      continue;
    }
    if (!check_range(*x, kUnitInterval, sp, is, &it->second)) {
      ok = false;
      continue;
    }
    list.push_back({name, *x, info->mass_kg, info->vhs, info->modes});
  }
  if (!ok) return;

  double sum = 0.0;
  for (const auto& s : list) sum += s.mole_fraction;
  if (!(std::fabs(sum - 1.0) <= kFractionSumTol)) {
    is.add(p, "mole fractions must sum to 1 (within " + format_double(kFractionSumTol) + "), got " + format_double(sum),
           &n);
    return;
  }
  // Fractions are kept exactly as given (so the resolved configuration
  // round-trips bit-exactly); consumers normalise by their sum.
  out = std::move(list);
}

void parse_gas(const YAML::Node& n, GasSection& out, Issues& is) {
  const std::string p = "gas";
  if (!check_map(n, p,
                 {"number_density_m3", "translational_temperature_K", "bulk_velocity_body_mps", "species",
                  "collision_data"},
                 is))
    return;
  if (auto v = get_double_in(n, "number_density_m3", p, is, Need::Required, kPositive)) out.number_density_m3 = *v;
  if (auto v = get_double_in(n, "translational_temperature_K", p, is, Need::Required, kPositive)) out.translational_temperature_K = *v;
  if (auto v = get_vec3(n, "bulk_velocity_body_mps", p, is, Need::Required)) {
    if (norm2(*v) == 0.0)
      is.add(p + ".bulk_velocity_body_mps", "must be non-zero (it defines the drag direction)");
    else
      out.bulk_velocity_body_mps = *v;
  }
  if (auto s = child(n, "species", p, is, Need::Required)) parse_species(*s, p + ".species", out.species, is);
  // gas.collision_data: VHS / VSS parameters replacing the database values of
  // listed species, e.g. {Ar: {d_ref_m: 3.595e-10, omega: 0.734, T_ref_K: 1000}}
  // (literature cases with other molecular models). Keys not given keep the
  // database value; d_vss_m defaults to d_ref_m when only d_ref_m is given.
  if (auto c = child(n, "collision_data", p, is, Need::Optional)) {
    const std::string cp = p + ".collision_data";
    if (!c->IsMap()) {
      is.add(cp, "must be a mapping species: {d_ref_m, omega, T_ref_K, d_vss_m, alpha}", &*c);
      return;
    }
    for (auto it = c->begin(); it != c->end(); ++it) {
      const std::string name = it->first.IsScalar() ? it->first.Scalar() : std::string();
      const std::string sp = join_path(cp, name);
      auto f = std::find_if(out.species.begin(), out.species.end(), [&](const auto& x) { return x.name == name; });
      if (f == out.species.end()) {
        is.add(sp, "species is not listed in gas.species", &it->first);
        continue;
      }
      const YAML::Node v = it->second;
      if (!check_map(v, sp, {"d_ref_m", "omega", "T_ref_K", "d_vss_m", "alpha"}, is)) continue;
      VhsParameters q = f->vhs;
      bool d_given = false, dvss_given = false;
      if (auto d = get_double_in(v, "d_ref_m", sp, is, Need::Optional, kPositive)) {
        q.d_ref_m = *d;
        d_given = true;
      }
      if (auto w = get_double_in(v, "omega", sp, is, Need::Optional, Range{0.5, 1.0, true, true})) q.omega = *w;
      if (auto t = get_double_in(v, "T_ref_K", sp, is, Need::Optional, kPositive)) q.T_ref_K = *t;
      if (auto d = get_double_in(v, "d_vss_m", sp, is, Need::Optional, kPositive)) {
        q.d_vss_m = *d;
        dvss_given = true;
      }
      if (auto a = get_double_in(v, "alpha", sp, is, Need::Optional, Range{1.0, 2.0, true, true})) q.alpha = *a;
      if (d_given && !dvss_given) q.d_vss_m = q.d_ref_m;
      q.available = true;
      q.source = "gas.collision_data";
      f->vhs = q;
      f->collision_data_from_input = true;
    }
  }
}

void parse_surface_block(const YAML::Node& n, const std::string& p, SurfaceSection& out, Issues& is) {
  if (!check_map(n, p, {"model", "temperature_K", "maxwell", "cll"}, is)) return;
  const auto model = get_enum(n, "model", p, is, Need::Required, kGsi);
  if (model) out.model = *model;
  if (auto v = get_double_in(n, "temperature_K", p, is, Need::Required, kPositive)) out.temperature_K = *v;

  if (auto m = child(n, "maxwell", p, is, Need::Optional)) {
    const std::string mp = p + ".maxwell";
    if (check_map(*m, mp, {"diffuse_fraction"}, is)) {
      if (auto v = get_double_in(*m, "diffuse_fraction", mp, is, Need::Required, kUnitInterval)) out.maxwell = MaxwellParameters{*v};
    }
  } else if (model == GSIModel::Maxwell) {
    is.add(p + ".maxwell", "required when model is 'maxwell'", &n);
  }

  if (auto c = child(n, "cll", p, is, Need::Optional)) {
    const std::string cp = p + ".cll";
    if (check_map(*c, cp, {"alpha_n", "sigma_t", "alpha_rot", "alpha_vib"}, is)) {
      const auto an = get_double_in(*c, "alpha_n", cp, is, Need::Required, kUnitInterval);
      const auto st = get_double_in(*c, "sigma_t", cp, is, Need::Required, Range{0.0, 2.0});
      const auto ar = get_double_in(*c, "alpha_rot", cp, is, Need::Optional, kUnitInterval);
      const auto av = get_double_in(*c, "alpha_vib", cp, is, Need::Optional, kUnitInterval);
      if (an && st) out.cll = CLLParameters{*an, *st, ar.value_or(*an), av.value_or(*an)};
    }
  } else if (model == GSIModel::CLL) {
    is.add(p + ".cll", "required when model is 'cll'", &n);
  }
}

void parse_surface(const YAML::Node& n, const fs::path& base_dir, SurfaceSection& out, Issues& is) {
  const std::string p = "surface";
  if (n.IsMap() && n["material_file"].IsDefined()) {
    if (!check_map(n, p, {"material_file"}, is)) return;
    const auto file = get_string(n, "material_file", p, is, Need::Required);
    if (!file) return;
    const fs::path path = resolve(base_dir, *file);
    YAML::Node doc;
    try {
      doc = YAML::LoadFile(path.string());
    } catch (const YAML::BadFile&) {
      is.add(p + ".material_file", "cannot open '" + path.string() + "'", &n);
      return;
    } catch (const YAML::Exception& e) {
      is.add(p + ".material_file", "YAML error in '" + path.string() + "': " + e.what(), &n);
      return;
    }
    const std::string mp = "surface(" + path.filename().string() + ")";
    if (!check_map(doc, mp, {"surface"}, is)) return;
    const auto block = child(doc, "surface", mp, is, Need::Required);
    if (!block) return;
    if (block->IsMap() && (*block)["material_file"].IsDefined()) {
      is.add(mp + ".surface.material_file", "material files cannot reference other material files", &*block);
      return;
    }
    parse_surface_block(*block, mp + ".surface", out, is);
    out.material_file = path;
    return;
  }
  parse_surface_block(n, p, out, is);
}

void parse_tpmc(const YAML::Node& n, TPMCSection& out, Issues& is) {
  const std::string p = "tpmc";
  if (!n.IsDefined()) return;
  if (!check_map(n, p, {"particle_histories", "max_reflections", "batch_size", "convergence"}, is)) return;
  if (auto c = child(n, "convergence", p, is, Need::Optional)) {
    const std::string cp = p + ".convergence";
    if (check_map(*c, cp, {"quantity", "relative_error", "absolute_error", "min_histories"}, is)) {
      ConvergenceCriterion crit;
      bool ok = true;
      if (auto q = get_enum(*c, "quantity", cp, is, Need::Required, kConvQuantities))
        crit.quantity = *q;
      else
        ok = false;
      const bool has_rel = (*c)["relative_error"].IsDefined(), has_abs = (*c)["absolute_error"].IsDefined();
      if (has_rel == has_abs) {
        is.add(cp, "give exactly one of relative_error or absolute_error", &*c);
        ok = false;
      } else if (has_rel) {
        crit.relative_error = get_double_in(*c, "relative_error", cp, is, Need::Required, kPositive);
        ok = ok && crit.relative_error.has_value();
      } else {
        crit.absolute_error = get_double_in(*c, "absolute_error", cp, is, Need::Required, kPositive);
        ok = ok && crit.absolute_error.has_value();
      }
      if (auto m = get_uint64(*c, "min_histories", cp, is, Need::Optional)) crit.min_histories = *m;
      if (ok) out.convergence = crit;
    }
  }
  if (auto v = get_uint64(n, "batch_size", p, is, Need::Optional)) {
    if (*v == 0 || *v > (std::uint64_t{1} << 31))
      is.add(p + ".batch_size", "must be in [1, 2147483648]");
    else
      out.batch_size = *v;
  }
  if (auto v = get_uint64(n, "particle_histories", p, is, Need::Optional)) {
    if (*v == 0)
      is.add(p + ".particle_histories", "must be at least 1");
    else
      out.particle_histories = *v;
  }
  if (auto v = get_uint64(n, "max_reflections", p, is, Need::Optional)) {
    if (*v == 0 || *v > std::numeric_limits<std::uint32_t>::max())
      is.add(p + ".max_reflections", "must be in [1, 4294967295]");
    else
      out.max_reflections = static_cast<std::uint32_t>(*v);
  }
}

// "<what>_mode: automatic | fixed" together with "<value_key>" (required iff fixed).
void parse_mode_value(const YAML::Node& n, const std::string& p, std::string_view mode_key, std::string_view value_key,
                      ParameterMode& mode, std::optional<double>& value, Issues& is) {
  if (auto m = get_enum(n, mode_key, p, is, Need::Optional, kParamMode)) mode = *m;
  const std::string vp = join_path(p, value_key);
  const bool present = n[std::string(value_key)].IsDefined();
  if (mode == ParameterMode::Fixed) {
    if (auto v = get_double_in(n, value_key, p, is, Need::Required, kPositive)) value = *v;
  } else if (present) {
    is.add(vp, "only allowed when " + std::string(mode_key) + " is 'fixed'");
  }
}

// species: {H2: 0.9, H2_jet: 0.1} (composition of an inflow; the names are checked against gas.species later).
void parse_shares(const YAML::Node& v, const std::string& p, SpeciesShares& out, Issues& is) {
  const YAML::Node sp = v["species"];
  if (!sp.IsDefined()) return;
  if (!sp.IsMap() || sp.size() == 0) {
    is.add(p + ".species", "must be a non-empty mapping species: fraction", &sp);
    return;
  }
  double sum = 0.0;
  for (auto it = sp.begin(); it != sp.end(); ++it) {
    const auto x = scalar_to_double(it->second);
    if (!x || !(*x >= 0.0)) {
      is.add(p + ".species." + it->first.as<std::string>(), "fraction must be a real number >= 0", &it->second);
      continue;
    }
    sum += *x;
    out.emplace_back(it->first.as<std::string>(), *x);
  }
  if (!(sum > 0.0)) is.add(p + ".species", "the fractions must not all be zero", &sp);
}

// Tangential ranges of a patch or emitter: range: {y: [lo, hi], z: [lo, hi]} (the axis along the normal is not allowed).
void parse_ranges(const YAML::Node& v, const std::string& p, int normal_axis, Vec3& lo, Vec3& hi, Issues& is) {
  const YAML::Node r = v["range"];
  if (!r.IsDefined()) return;
  if (!check_map(r, p + ".range", {"x", "y", "z"}, is)) return;
  static constexpr const char* kAxes[3] = {"x", "y", "z"};
  for (int a = 0; a < 3; ++a) {
    const YAML::Node q = r[kAxes[a]];
    if (!q.IsDefined()) continue;
    const std::string qp = p + ".range." + kAxes[a];
    if (a == normal_axis) {
      is.add(qp, "the range along the normal of the patch is not allowed", &q);
      continue;
    }
    if (!q.IsSequence() || q.size() != 2) {
      is.add(qp, "must be [lower, upper]", &q);
      continue;
    }
    const auto l = scalar_to_double(q[0]);
    const auto u = scalar_to_double(q[1]);
    if (!l || !u || !(*l < *u)) {
      is.add(qp, "must be two real numbers with lower < upper", &q);
      continue;
    }
    lo[a] = *l;
    hi[a] = *u;
  }
}

// Shared inflow state of patches and emitters.
void parse_state(const YAML::Node& v, const std::string& p, double& T, double& n, Vec3& u, SpeciesShares& sh,
                 Issues& is) {
  if (auto x = get_double_in(v, "temperature_K", p, is, Need::Required, kPositive)) T = *x;
  if (auto x = get_double_in(v, "number_density_m3", p, is, Need::Required, kPositive)) n = *x;
  if (auto x = get_vec3(v, "velocity_mps", p, is, Need::Optional)) u = *x;
  parse_shares(v, p, sh, is);
}

// dsmc.cell_size_profile: {x: [[position, size], ...], y: [...], z: [...]} (>= 2 breakpoints, positions increasing)
void parse_size_profile(const YAML::Node& n, const std::string& p, DSMCSection& out, Issues& is) {
  if (!check_map(n, p, {"x", "y", "z"}, is)) return;
  static constexpr const char* kAxes[3] = {"x", "y", "z"};
  for (int a = 0; a < 3; ++a) {
    const YAML::Node q = n[kAxes[a]];
    if (!q.IsDefined()) continue;
    const std::string qp = p + "." + kAxes[a];
    if (!q.IsSequence() || q.size() < 2) {
      is.add(qp, "must be a list of at least two [position, size] pairs", &q);
      continue;
    }
    std::vector<std::array<double, 2>> prof;
    bool ok = true;
    for (std::size_t i = 0; i < q.size(); ++i) {
      const YAML::Node e = q[i];
      const auto pos = e.IsSequence() && e.size() == 2 ? scalar_to_double(e[0]) : std::nullopt;
      const auto sz = e.IsSequence() && e.size() == 2 ? scalar_to_double(e[1]) : std::nullopt;
      if (!pos || !sz || !(*sz > 0.0) || (!prof.empty() && !(*pos > prof.back()[0]))) {
        is.add(qp + "[" + std::to_string(i) + "]", "must be [position, size] with size > 0 and increasing positions", &e);
        ok = false;
        break;
      }
      prof.push_back({*pos, *sz});
    }
    if (ok) out.cell_size_profile[static_cast<std::size_t>(a)] = prof;
  }
}

// dsmc.weights: {radial, reference_radius_m, reference_weight, regions: {name: {x: [lo, hi], y: [...], z: [...], factor}}}
void parse_weights(const YAML::Node& n, const std::string& p, DSMCSection& out, Issues& is) {
  if (!check_map(n, p, {"radial", "reference_radius_m", "reference_weight", "regions"}, is)) return;
  WeightingSection& w = out.weights;
  if (auto v = get_bool(n, "radial", p, is, Need::Optional)) w.radial = *v;
  if (auto v = get_double_in(n, "reference_radius_m", p, is, Need::Optional, kPositive)) w.reference_radius_m = *v;
  if (auto v = get_double_in(n, "reference_weight", p, is, Need::Optional, kPositive)) w.reference_weight = *v;
  if (auto r = child(n, "regions", p, is, Need::Optional)) {
    if (!r->IsMap()) {
      is.add(p + ".regions", "must be a mapping name: {...}", &*r);
      return;
    }
    for (auto it = r->begin(); it != r->end(); ++it) {
      const YAML::Node v = it->second;
      const std::string rp = p + ".regions." + it->first.as<std::string>();
      if (!check_map(v, rp, {"x", "y", "z", "factor"}, is)) continue;
      WeightRegion reg;
      reg.name = it->first.as<std::string>();
      if (auto f = get_double_in(v, "factor", rp, is, Need::Required, kPositive)) reg.factor = *f;
      static constexpr const char* kAxes[3] = {"x", "y", "z"};
      for (int a = 0; a < 3; ++a) {
        const YAML::Node q = v[kAxes[a]];
        if (!q.IsDefined()) continue;
        if (!q.IsSequence() || q.size() != 2) {
          is.add(rp + "." + kAxes[a], "must be [lower, upper]", &q);
          continue;
        }
        const auto l = scalar_to_double(q[0]);
        const auto u = scalar_to_double(q[1]);
        if (!l || !u || !(*l < *u)) {
          is.add(rp + "." + kAxes[a], "must be two real numbers with lower < upper", &q);
          continue;
        }
        reg.range_lo[a] = *l;
        reg.range_hi[a] = *u;
      }
      w.regions.push_back(reg);
    }
  }
}

// dsmc.patches: mapping name: {face, type, range, ...}: part of a box face with its own type.
void parse_patches(const YAML::Node& n, const std::string& p, DSMCSection& out, Issues& is) {
  if (!n.IsMap()) {
    is.add(p, "must be a mapping name: {...}", &n);
    return;
  }
  for (auto it = n.begin(); it != n.end(); ++it) {
    const YAML::Node v = it->second;
    const std::string pp = p + "." + it->first.as<std::string>();
    if (!check_map(v, pp,
                   {"face", "type", "range", "temperature_K", "velocity_mps", "number_density_m3", "species"},
                   is))
      continue;
    DomainPatch d;
    d.name = it->first.as<std::string>();
    bool face_ok = false;
    if (auto f = get_string(v, "face", pp, is, Need::Required)) {
      for (std::size_t k = 0; k < 6; ++k)
        if (*f == kFaceNames[k]) {
          d.face = static_cast<int>(k);
          face_ok = true;
        }
      if (!face_ok) is.add(pp + ".face", "must be one of x_min, x_max, y_min, y_max, z_min, z_max");
    }
    const auto t = get_enum(v, "type", pp, is, Need::Required, kFaceTypes);
    if (!t || !face_ok) continue;
    d.type = *t;
    if (d.type == FaceType::Periodic) {
      is.add(pp + ".type", "periodic is not possible for a patch");
      continue;
    }
    parse_ranges(v, pp, d.face / 2, d.range_lo, d.range_hi, is);
    if (d.type == FaceType::Inflow) {
      parse_state(v, pp, d.temperature_K, d.number_density_m3, d.velocity_mps, d.species, is);
    } else if (d.type == FaceType::Wall) {
      if (auto T = get_double_in(v, "temperature_K", pp, is, Need::Required, kPositive)) d.temperature_K = *T;
      if (auto u = get_vec3(v, "velocity_mps", pp, is, Need::Optional)) {
        if ((*u)[d.face / 2] != 0.0)
          is.add(pp + ".velocity_mps", "must be tangential to the face (component along the face normal = 0)");
        else
          d.velocity_mps = *u;
      }
    } else if (v["temperature_K"].IsDefined() || v["velocity_mps"].IsDefined() || v["number_density_m3"].IsDefined() ||
               v["species"].IsDefined()) {
      is.add(pp, "temperature_K, velocity_mps, number_density_m3 and species are only allowed for 'wall' and 'inflow'");
    }
    if (out.patches.size() >= 8) {
      is.add(p, "at most 8 patches");
      break;
    }
    out.patches.push_back(d);
  }
}

// dsmc.emitters: mapping name: {axis, direction, position_m, range, temperature_K, number_density_m3, velocity_mps, species}.
void parse_emitters(const YAML::Node& n, const std::string& p, DSMCSection& out, Issues& is) {
  if (!n.IsMap()) {
    is.add(p, "must be a mapping name: {...}", &n);
    return;
  }
  for (auto it = n.begin(); it != n.end(); ++it) {
    const YAML::Node v = it->second;
    const std::string pp = p + "." + it->first.as<std::string>();
    if (!check_map(v, pp,
                   {"axis", "direction", "position_m", "range", "temperature_K", "velocity_mps",
                    "number_density_m3", "species"},
                   is))
      continue;
    DomainEmitter d;
    d.name = it->first.as<std::string>();
    bool axis_ok = false;
    if (auto a = get_string(v, "axis", pp, is, Need::Required)) {
      if (*a == "x" || *a == "y" || *a == "z") {
        d.axis = *a == "x" ? 0 : (*a == "y" ? 1 : 2);
        axis_ok = true;
      } else {
        is.add(pp + ".axis", "must be x, y or z");
      }
    }
    if (auto a = get_string(v, "direction", pp, is, Need::Required)) {
      if (*a == "+" || *a == "plus" || *a == "+1")
        d.direction = 1;
      else if (*a == "-" || *a == "minus" || *a == "-1")
        d.direction = -1;
      else
        is.add(pp + ".direction", "must be '+' or '-' (emission along or against the axis)");
    }
    if (auto x = get_double_in(v, "position_m", pp, is, Need::Required, Range{-kInf, kInf, false, false}))
      d.position_m = *x;
    if (!axis_ok) continue;
    parse_ranges(v, pp, d.axis, d.range_lo, d.range_hi, is);
    parse_state(v, pp, d.temperature_K, d.number_density_m3, d.velocity_mps, d.species, is);
    if (out.emitters.size() >= 8) {
      is.add(p, "at most 8 emitters");
      break;
    }
    out.emitters.push_back(d);
  }
}

// dsmc.faces: per-face boundaries of the closed box. A face is either a
// scalar (specular | periodic) or a map {type, temperature_K, velocity_mps,
// number_density_m3, fill_depth_m}.
void parse_faces(const YAML::Node& n, const std::string& p, DSMCSection& out, Issues& is) {
  if (!check_map(n, p, {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}, is)) return;
  for (std::size_t f = 0; f < 6; ++f) {
    const std::string key(kFaceNames[f]);
    const YAML::Node v = n[key];
    if (!v.IsDefined()) continue;
    const std::string fp = p + "." + key;
    DomainFace face;
    if (v.IsScalar()) {
      const auto t = get_enum(n, key, p, is, Need::Required, kFaceTypes);
      if (!t) continue;
      if (*t == FaceType::Wall || *t == FaceType::Inflow) {
        is.add(fp, "a wall or inflow face needs a map: {type: ..., temperature_K: ..., ...}", &v);
        continue;
      }
      face.type = *t;
    } else {
      if (!check_map(v, fp, {"type", "temperature_K", "velocity_mps", "number_density_m3", "fill_depth_m", "species"},
                     is))
        continue;
      const auto t = get_enum(v, "type", fp, is, Need::Required, kFaceTypes);
      if (!t) continue;
      face.type = *t;
      if (face.type == FaceType::Wall) {
        if (auto T = get_double_in(v, "temperature_K", fp, is, Need::Required, kPositive)) face.temperature_K = *T;
        if (auto u = get_vec3(v, "velocity_mps", fp, is, Need::Optional)) {
          const int axis = static_cast<int>(f / 2);
          if ((*u)[axis] != 0.0)
            is.add(fp + ".velocity_mps", "must be tangential to the face (component along the face normal = 0)");
          else
            face.velocity_mps = *u;
        }
      } else if (face.type == FaceType::Inflow) {
        if (auto T = get_double_in(v, "temperature_K", fp, is, Need::Required, kPositive)) face.temperature_K = *T;
        if (auto nd = get_double_in(v, "number_density_m3", fp, is, Need::Required, kPositive))
          face.number_density_m3 = *nd;
        if (auto u = get_vec3(v, "velocity_mps", fp, is, Need::Optional)) face.velocity_mps = *u;
        if (auto d = get_double_in(v, "fill_depth_m", fp, is, Need::Optional, Range{0.0, kInf, true, false}))
          face.fill_depth_m = *d;
        parse_shares(v, fp, face.species, is);
      } else if (v["temperature_K"].IsDefined() || v["velocity_mps"].IsDefined()) {
        is.add(fp, "temperature_K and velocity_mps are only allowed for type 'wall' or 'inflow'");
      }
      if (face.type != FaceType::Inflow && (v["number_density_m3"].IsDefined() || v["fill_depth_m"].IsDefined()))
        is.add(fp, "number_density_m3 and fill_depth_m are only allowed for type 'inflow'");
    }
    out.faces[f] = face;
  }
  for (std::size_t a = 0; a < 3; ++a) {
    const bool lo = out.faces[2 * a] && out.faces[2 * a]->type == FaceType::Periodic;
    const bool hi = out.faces[2 * a + 1] && out.faces[2 * a + 1]->type == FaceType::Periodic;
    if (lo != hi)
      is.add(p, "periodic faces come in pairs: " + std::string(kFaceNames[2 * a]) + " and " +
                    std::string(kFaceNames[2 * a + 1]) + " must both be periodic");
  }
  int fill_axes = 0;
  for (std::size_t a = 0; a < 3; ++a) {
    bool fill = false;
    for (std::size_t k = 2 * a; k < 2 * a + 2; ++k) fill = fill || (out.faces[k] && out.faces[k]->fill_depth_m > 0.0);
    fill_axes += fill ? 1 : 0;
  }
  if (fill_axes > 1) is.add(p, "fill_depth_m is only supported on the two faces of one axis");
}

void parse_dsmc(const YAML::Node& n, DSMCSection& out, Issues& is) {
  const std::string p = "dsmc";
  if (!n.IsDefined()) return;
  if (!check_map(n, p,
                 {"collision_model", "timestep_mode", "timestep_s", "cell_size_mode", "cell_size_m", "cell_size_pilot",
                  "particles_per_cell_target", "warmup_steps", "sample_steps", "blocks", "max_particles",
                  "dt_DSMCState_out", "state_sample_every", "boundary", "collision_kernel", "collision_team_size",
                  "reorder_interval", "faces", "patches", "emitters", "dimension", "weights", "cell_size_profile"},
                 is))
    return;
  if (auto v = get_enum(n, "collision_model", p, is, Need::Optional, kCollision)) out.collision_model = *v;
  parse_mode_value(n, p, "timestep_mode", "timestep_s", out.timestep_mode, out.timestep_s, is);
  parse_mode_value(n, p, "cell_size_mode", "cell_size_m", out.cell_size_mode, out.cell_size_m, is);
  if (auto v = get_bool(n, "cell_size_pilot", p, is, Need::Optional)) {
    if (out.cell_size_mode == ParameterMode::Fixed)
      is.add(p + ".cell_size_pilot", "only allowed when cell_size_mode is 'automatic'");
    else
      out.cell_size_pilot = *v;
  }
  if (auto v = get_uint64(n, "particles_per_cell_target", p, is, Need::Optional)) {
    if (*v == 0 || *v > std::numeric_limits<std::uint32_t>::max())
      is.add(p + ".particles_per_cell_target", "must be in [1, 4294967295]");
    else
      out.particles_per_cell_target = static_cast<std::uint32_t>(*v);
  }
  if (auto v = get_uint64(n, "warmup_steps", p, is, Need::Optional)) out.warmup_steps = *v;
  if (auto v = get_uint64(n, "sample_steps", p, is, Need::Optional)) {
    if (*v < 2)
      is.add(p + ".sample_steps", "must be at least 2");
    else
      out.sample_steps = *v;
  }
  if (auto v = get_uint64(n, "blocks", p, is, Need::Optional)) {
    if (*v < 2 || *v > 100000)
      is.add(p + ".blocks", "must be in [2, 100000]");
    else
      out.blocks = static_cast<std::uint32_t>(*v);
  }
  if (auto v = get_uint64(n, "max_particles", p, is, Need::Optional)) {
    if (*v == 0)
      is.add(p + ".max_particles", "must be at least 1");
    else
      out.max_particles = *v;
  }
  if (auto v = get_double_in(n, "dt_DSMCState_out", p, is, Need::Optional, kPositive)) out.dt_DSMCState_out = *v;
  if (auto v = get_uint64(n, "state_sample_every", p, is, Need::Optional)) {
    if (*v == 0 || *v > 1000000)
      is.add(p + ".state_sample_every", "must be in [1, 1000000]");
    else if (!out.dt_DSMCState_out)
      is.add(p + ".state_sample_every", "only allowed together with dsmc.dt_DSMCState_out");
    else
      out.state_sample_every = static_cast<std::uint32_t>(*v);
  }
  if (auto v = get_enum(n, "boundary", p, is, Need::Optional, kBoundary)) out.boundary = *v;
  if (auto v = get_enum(n, "dimension", p, is, Need::Optional, kDimension)) out.dimension = *v;
  if (auto f = child(n, "faces", p, is, Need::Optional)) {
    if (out.boundary != DomainBoundary::Specular)
      is.add(p + ".faces", "only allowed with dsmc.boundary: specular (closed box without inflow)");
    else
      parse_faces(*f, p + ".faces", out, is);
  }
  if (auto w = child(n, "weights", p, is, Need::Optional)) parse_weights(*w, p + ".weights", out, is);
  if (auto w = child(n, "cell_size_profile", p, is, Need::Optional)) parse_size_profile(*w, p + ".cell_size_profile", out, is);
  for (const char* key : {"patches", "emitters"}) {
    if (auto f = child(n, key, p, is, Need::Optional)) {
      if (out.boundary != DomainBoundary::Specular)
        is.add(p + "." + key, "only allowed with dsmc.boundary: specular (closed box without free-stream inflow)");
      else if (std::string(key) == "patches")
        parse_patches(*f, p + ".patches", out, is);
      else
        parse_emitters(*f, p + ".emitters", out, is);
    }
  }
  if (auto v = get_enum(n, "collision_kernel", p, is, Need::Optional, kCollKernel)) out.collision_kernel = *v;
  if (auto v = get_uint64(n, "reorder_interval", p, is, Need::Optional)) out.reorder_interval = *v;
  if (auto v = get_uint64(n, "collision_team_size", p, is, Need::Optional)) {
    if (*v != 8 && *v != 16 && *v != 32 && *v != 64)
      is.add(p + ".collision_team_size", "must be 8, 16, 32 or 64");
    else if (out.collision_kernel == CollisionKernelMode::PerCell)
      is.add(p + ".collision_team_size", "not used by collision_kernel 'per_cell'");
    else
      out.collision_team_size = static_cast<std::uint32_t>(*v);
  }
  if (out.blocks > out.sample_steps) is.add(p + ".blocks", "must not exceed dsmc.sample_steps");
}

void parse_statistics(const YAML::Node& n, StatisticsSection& out, Issues& is) {
  const std::string p = "statistics";
  if (!n.IsDefined()) return;
  if (!check_map(n, p, {"confidence_level", "report_uncertainty"}, is)) return;
  if (auto v = get_double_in(n, "confidence_level", p, is, Need::Optional, Range{0.0, 1.0, false, false})) out.confidence_level = *v;
  if (auto v = get_bool(n, "report_uncertainty", p, is, Need::Optional)) out.report_uncertainty = *v;
}

void parse_output(const YAML::Node& n, OutputSection& out, Issues& is) {
  const std::string p = "output";
  if (!n.IsDefined()) return;
  if (!check_map(n, p, {"directory", "format", "save_surface_fields"}, is)) return;
  if (auto v = get_string(n, "directory", p, is, Need::Optional)) out.directory = *v;
  if (auto v = get_enum(n, "format", p, is, Need::Optional, kFormats)) out.format = *v;
  if (auto v = get_bool(n, "save_surface_fields", p, is, Need::Optional)) out.save_surface_fields = *v;
}

void compute_derived(SimulationConfig& cfg, Issues& is) {
  DerivedQuantities& d = cfg.derived;
  double fraction_sum = 0.0;
  double mass_sum = 0.0;
  for (const auto& s : cfg.gas.species) {
    fraction_sum += s.mole_fraction;
    mass_sum += s.mole_fraction * s.mass_kg;
  }
  d.mole_fraction_sum = fraction_sum;
  d.mean_molecular_mass_kg = mass_sum / fraction_sum;
  d.mass_density_kg_m3 = cfg.gas.number_density_m3 * d.mean_molecular_mass_kg;
  d.freestream_speed_mps = norm(cfg.gas.bulk_velocity_body_mps);
  d.dynamic_pressure_Pa = 0.5 * d.mass_density_kg_m3 * d.freestream_speed_mps * d.freestream_speed_mps;
  d.geometry_scale_to_m = length_unit_to_metre(cfg.geometry.units);

  const AeroAxesStatus st = make_aero_axes(cfg.gas.bulk_velocity_body_mps, cfg.reference.lift_axis_body, d.aero_axes);
  if (st == AeroAxesStatus::LiftParallelToFlow) {
    is.add("reference.lift_axis_body", "is (numerically) parallel to gas.bulk_velocity_body_mps; the lift "
                                       "direction must have a component orthogonal to the free stream");
    return;
  }
  if (st != AeroAxesStatus::Ok) {
    is.add("reference.lift_axis_body", "cannot construct aerodynamic axes");
    return;
  }
  const double cos_angle =
      dot(normalized(cfg.reference.lift_axis_body), d.aero_axes.drag);  // 0 for an exactly orthogonal input
  d.lift_axis_was_projected = std::fabs(cos_angle) > 1.0e-12;
}

SimulationConfig parse_root(const YAML::Node& root, const fs::path& base_dir) {
  Issues is;
  SimulationConfig cfg;
  if (!root.IsDefined() || root.IsNull()) {
    is.add("", "configuration is empty");
    is.throw_if_any("simulation configuration");
  }
  if (!check_map(root, "",
                 {"simulation", "geometry", "domain", "reference", "gas", "surface", "tpmc", "dsmc", "statistics",
                  "output"},
                 is)) {
    is.throw_if_any("simulation configuration");
  }

  if (auto n = child(root, "simulation", "", is, Need::Required)) parse_simulation(*n, cfg.simulation, is);
  if (auto n = child(root, "geometry", "", is, Need::Required)) parse_geometry(*n, base_dir, cfg.geometry, is);
  if (auto n = child(root, "reference", "", is, Need::Required)) parse_reference(*n, cfg.reference, is);
  if (auto n = child(root, "gas", "", is, Need::Required)) parse_gas(*n, cfg.gas, is);
  if (auto n = child(root, "surface", "", is, Need::Required)) parse_surface(*n, base_dir, cfg.surface, is);
  parse_domain(section(root, "domain", is, Need::Optional), cfg.domain, is);
  parse_tpmc(section(root, "tpmc", is, Need::Optional), cfg.tpmc, is);
  parse_dsmc(section(root, "dsmc", is, Need::Optional), cfg.dsmc, is);
  parse_statistics(section(root, "statistics", is, Need::Optional), cfg.statistics, is);
  parse_output(section(root, "output", is, Need::Optional), cfg.output, is);

  // DSMC: every species needs collision data; at most 8 species.
  if (cfg.domain.clip_geometry && cfg.simulation.mode != SolverMode::DSMC)
    is.add("domain.clip_geometry", "only supported in DSMC mode (symmetry planes and slabs need specular faces)");
  if (cfg.simulation.mode == SolverMode::DSMC && !cfg.gas.species.empty()) {
    if (cfg.gas.species.size() > 8) is.add("gas.species", "DSMC supports at most 8 species");
    for (const auto& sp : cfg.gas.species)
      if (!sp.vhs.available) is.add("gas.species." + sp.name, "no VHS collision data for DSMC");
    for (const auto& pr : cfg.dsmc.cell_size_profile)
      if (!pr.empty() && cfg.dsmc.cell_size_mode == ParameterMode::Automatic)
        is.add("dsmc.cell_size_profile", "needs cell_size_mode: fixed (cell_size_m is the size of the axes without a profile)");
    if (cfg.dsmc.weights.radial && cfg.dsmc.dimension != DsmcDimension::Axisymmetric)
      is.add("dsmc.weights.radial", "only allowed with dsmc.dimension: axisymmetric");
    if (cfg.dsmc.weights.variable() && cfg.dsmc.boundary != DomainBoundary::Specular)
      is.add("dsmc.weights", "variable weights need dsmc.boundary: specular (faces, patches and emitters)");
    // compositions of inflows (faces, patches, emitters) name species of gas.species
    auto check_shares = [&](const SpeciesShares& sh, const std::string& where) {
      for (const auto& [name, x] : sh) {
        const bool known = std::any_of(cfg.gas.species.begin(), cfg.gas.species.end(),
                                       [&](const SpeciesFraction& g) { return g.name == name; });
        if (!known) is.add(where + ".species." + name, "species is not listed in gas.species");
      }
    };
    for (std::size_t f = 0; f < 6; ++f)
      if (cfg.dsmc.faces[f]) check_shares(cfg.dsmc.faces[f]->species, "dsmc.faces." + std::string(kFaceNames[f]));
    for (const auto& pt : cfg.dsmc.patches) check_shares(pt.species, "dsmc.patches." + pt.name);
    for (const auto& em : cfg.dsmc.emitters) check_shares(em.species, "dsmc.emitters." + em.name);
  }

  // Cross-field checks need valid individual fields.
  if (is.empty()) compute_derived(cfg, is);

  is.throw_if_any("simulation configuration");
  return cfg;
}

}  // namespace

SimulationConfig parse_simulation_config(std::string_view yaml_text, const fs::path& base_dir) {
  YAML::Node root;
  try {
    root = YAML::Load(std::string(yaml_text));
  } catch (const YAML::Exception& e) {
    throw ConfigError({"YAML syntax error at line " + std::to_string(e.mark.line + 1) + ", column " +
                       std::to_string(e.mark.column + 1) + ": " + e.msg},
                      "simulation configuration");
  }
  return parse_root(root, fs::absolute(base_dir).lexically_normal());
}

void set_attitude(SimulationConfig& cfg, double alpha_deg, double beta_deg) {
  const double a = alpha_deg * constants::pi / 180.0, b = beta_deg * constants::pi / 180.0;
  const double speed = norm(cfg.gas.bulk_velocity_body_mps);
  const Vec3 d(std::cos(a) * std::cos(b), std::sin(b), std::sin(a) * std::cos(b));
  cfg.gas.bulk_velocity_body_mps = -speed * d;
  Issues is;
  compute_derived(cfg, is);
  is.throw_if_any("attitude");
}

SimulationConfig load_simulation_config(const fs::path& file) {
  const fs::path abs = fs::absolute(file).lexically_normal();
  std::ifstream in(abs, std::ios::binary);
  if (!in) throw ConfigError({"cannot open configuration file '" + abs.string() + "'"}, "simulation configuration");
  std::ostringstream text;
  text << in.rdbuf();
  SimulationConfig cfg = parse_simulation_config(text.str(), abs.parent_path());
  cfg.source_file = abs;
  return cfg;
}

}  // namespace vleo
