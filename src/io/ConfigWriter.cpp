#include "vleo/io/ConfigWriter.hpp"

#include <algorithm>

#include <yaml-cpp/yaml.h>

#include "YamlHelpers.hpp"

namespace vleo {

namespace {

// Both writers walk the configuration through this small interface so that
// the YAML and JSON outputs cannot drift apart.
template <class Sink>
void write_shares(Sink& s, const SpeciesShares& sh) {
  if (sh.empty()) return;
  s.begin("species");
  for (const auto& [name, x] : sh) s.dbl(name, x);
  s.end();
}

template <class Sink>
void write_ranges(Sink& s, const Vec3& lo, const Vec3& hi, int normal_axis) {
  bool any = false;
  for (int a = 0; a < 3; ++a) any = any || (a != normal_axis && (lo[a] > -1e299 || hi[a] < 1e299));
  if (!any) return;
  s.begin("range");
  for (int a = 0; a < 3; ++a) {
    if (a == normal_axis || !(lo[a] > -1e299 || hi[a] < 1e299)) continue;
    s.pair(a == 0 ? "x" : (a == 1 ? "y" : "z"), lo[a], hi[a]);
  }
  s.end();
}

template <class Sink>
void walk(const SimulationConfig& c, Sink& s) {
  s.begin("simulation");
  s.str("name", c.simulation.name);
  s.str("mode", to_string(c.simulation.mode));
  s.u64("random_seed", c.simulation.random_seed);
  s.end();

  s.begin("geometry");
  s.str("file", c.geometry.resolved_file.string());
  s.str("units", to_string(c.geometry.units));
  s.boolean("require_closed", c.geometry.require_closed);
  s.end();

  if (c.domain.margin_m || c.domain.box_min_m) {
    s.begin("domain");
    if (c.domain.margin_m) s.dbl("margin_m", *c.domain.margin_m);
    if (c.domain.box_min_m) s.vec("box_min_m", *c.domain.box_min_m);
    if (c.domain.box_max_m) s.vec("box_max_m", *c.domain.box_max_m);
    if (c.domain.clip_geometry) s.boolean("clip_geometry", true);
    s.end();
  }

  s.begin("reference");
  s.dbl("area_m2", c.reference.area_m2);
  s.dbl("length_m", c.reference.length_m);
  s.vec("moment_center_m", c.reference.moment_center_m);
  s.vec("lift_axis_body", c.reference.lift_axis_body);
  s.end();

  s.begin("gas");
  s.dbl("number_density_m3", c.gas.number_density_m3);
  s.dbl("translational_temperature_K", c.gas.translational_temperature_K);
  s.vec("bulk_velocity_body_mps", c.gas.bulk_velocity_body_mps);
  s.begin("species");
  for (const auto& sp : c.gas.species) s.dbl(sp.name, sp.mole_fraction);
  s.end();
  if (std::any_of(c.gas.species.begin(), c.gas.species.end(),
                  [](const auto& sp) { return sp.collision_data_from_input; })) {
    s.begin("collision_data");
    for (const auto& sp : c.gas.species) {
      if (!sp.collision_data_from_input) continue;
      s.begin(sp.name);
      s.dbl("d_ref_m", sp.vhs.d_ref_m);
      s.dbl("omega", sp.vhs.omega);
      s.dbl("T_ref_K", sp.vhs.T_ref_K);
      s.dbl("d_vss_m", sp.vhs.d_vss_m);
      s.dbl("alpha", sp.vhs.alpha);
      s.end();
    }
    s.end();
  }
  s.end();

  s.begin("surface");
  s.str("model", to_string(c.surface.model));
  s.dbl("temperature_K", c.surface.temperature_K);
  if (c.surface.maxwell) {
    s.begin("maxwell");
    s.dbl("diffuse_fraction", c.surface.maxwell->diffuse_fraction);
    s.end();
  }
  if (c.surface.cll) {
    s.begin("cll");
    s.dbl("alpha_n", c.surface.cll->alpha_n);
    s.dbl("sigma_t", c.surface.cll->sigma_t);
    s.dbl("alpha_rot", c.surface.cll->alpha_rot);
    s.dbl("alpha_vib", c.surface.cll->alpha_vib);
    s.end();
  }
  s.end();

  s.begin("tpmc");
  s.u64("particle_histories", c.tpmc.particle_histories);
  s.u64("max_reflections", c.tpmc.max_reflections);
  s.u64("batch_size", c.tpmc.batch_size);
  if (c.tpmc.convergence) {
    s.begin("convergence");
    s.str("quantity", to_string(c.tpmc.convergence->quantity));
    if (c.tpmc.convergence->relative_error) s.dbl("relative_error", *c.tpmc.convergence->relative_error);
    if (c.tpmc.convergence->absolute_error) s.dbl("absolute_error", *c.tpmc.convergence->absolute_error);
    s.u64("min_histories", c.tpmc.convergence->min_histories);
    s.end();
  }
  s.end();

  s.begin("dsmc");
  s.str("collision_model", to_string(c.dsmc.collision_model));
  s.str("timestep_mode", to_string(c.dsmc.timestep_mode));
  if (c.dsmc.timestep_s) s.dbl("timestep_s", *c.dsmc.timestep_s);
  s.str("cell_size_mode", to_string(c.dsmc.cell_size_mode));
  if (c.dsmc.cell_size_m) s.dbl("cell_size_m", *c.dsmc.cell_size_m);
  if (c.dsmc.cell_size_mode == ParameterMode::Automatic) s.boolean("cell_size_pilot", c.dsmc.cell_size_pilot);
  s.u64("particles_per_cell_target", c.dsmc.particles_per_cell_target);
  if (c.dsmc.warmup_steps) s.u64("warmup_steps", *c.dsmc.warmup_steps);
  s.u64("sample_steps", c.dsmc.sample_steps);
  s.u64("blocks", c.dsmc.blocks);
  if (c.dsmc.max_particles) s.u64("max_particles", *c.dsmc.max_particles);
  if (c.dsmc.dt_DSMCState_out) s.dbl("dt_DSMCState_out", *c.dsmc.dt_DSMCState_out);
  if (c.dsmc.state_sample_every != 1) s.u64("state_sample_every", c.dsmc.state_sample_every);
  if (c.dsmc.boundary != DomainBoundary::Open) s.str("boundary", to_string(c.dsmc.boundary));
  if (c.dsmc.dimension != DsmcDimension::ThreeD) s.str("dimension", to_string(c.dsmc.dimension));
  if (std::any_of(c.dsmc.faces.begin(), c.dsmc.faces.end(), [](const auto& f) { return f.has_value(); })) {
    s.begin("faces");
    for (std::size_t f = 0; f < 6; ++f) {
      if (!c.dsmc.faces[f]) continue;
      const DomainFace& d = *c.dsmc.faces[f];
      s.begin(kFaceNames[f]);
      s.str("type", to_string(d.type));
      if (d.type == FaceType::Wall || d.type == FaceType::Inflow) {
        s.dbl("temperature_K", d.temperature_K);
        s.vec("velocity_mps", d.velocity_mps);
      }
      if (d.type == FaceType::Inflow) {
        s.dbl("number_density_m3", d.number_density_m3);
        s.dbl("fill_depth_m", d.fill_depth_m);
        write_shares(s, d.species);
      }
      s.end();
    }
    s.end();
  }
  if (std::any_of(c.dsmc.cell_size_profile.begin(), c.dsmc.cell_size_profile.end(), [](const auto& p) { return !p.empty(); })) {
    s.begin("cell_size_profile");
    for (int a = 0; a < 3; ++a)
      if (!c.dsmc.cell_size_profile[static_cast<std::size_t>(a)].empty())
        s.table(a == 0 ? "x" : (a == 1 ? "y" : "z"), c.dsmc.cell_size_profile[static_cast<std::size_t>(a)]);
    s.end();
  }
  if (c.dsmc.weights.variable() || c.dsmc.weights.reference_weight) {
    const WeightingSection& w = c.dsmc.weights;
    s.begin("weights");
    s.boolean("radial", w.radial);
    if (w.reference_radius_m) s.dbl("reference_radius_m", *w.reference_radius_m);
    if (w.reference_weight) s.dbl("reference_weight", *w.reference_weight);
    if (!w.regions.empty()) {
      s.begin("regions");
      for (const WeightRegion& r : w.regions) {
        s.begin(r.name);
        s.dbl("factor", r.factor);
        for (int a = 0; a < 3; ++a)
          if (r.range_lo[a] > -1e299 || r.range_hi[a] < 1e299) s.pair(a == 0 ? "x" : (a == 1 ? "y" : "z"), r.range_lo[a], r.range_hi[a]);
        s.end();
      }
      s.end();
    }
    s.end();
  }
  if (!c.dsmc.patches.empty()) {
    s.begin("patches");
    for (const DomainPatch& d : c.dsmc.patches) {
      s.begin(d.name);
      s.str("face", kFaceNames[static_cast<std::size_t>(d.face)]);
      s.str("type", to_string(d.type));
      write_ranges(s, d.range_lo, d.range_hi, d.face / 2);
      if (d.type == FaceType::Wall || d.type == FaceType::Inflow) {
        s.dbl("temperature_K", d.temperature_K);
        s.vec("velocity_mps", d.velocity_mps);
      }
      if (d.type == FaceType::Inflow) {
        s.dbl("number_density_m3", d.number_density_m3);
        write_shares(s, d.species);
      }
      s.end();
    }
    s.end();
  }
  if (!c.dsmc.emitters.empty()) {
    s.begin("emitters");
    for (const DomainEmitter& d : c.dsmc.emitters) {
      s.begin(d.name);
      s.str("axis", d.axis == 0 ? "x" : (d.axis == 1 ? "y" : "z"));
      s.str("direction", d.direction > 0 ? "+" : "-");
      s.dbl("position_m", d.position_m);
      write_ranges(s, d.range_lo, d.range_hi, d.axis);
      s.dbl("temperature_K", d.temperature_K);
      s.vec("velocity_mps", d.velocity_mps);
      s.dbl("number_density_m3", d.number_density_m3);
      write_shares(s, d.species);
      s.end();
    }
    s.end();
  }
  if (c.dsmc.collision_kernel != CollisionKernelMode::Automatic)
    s.str("collision_kernel", to_string(c.dsmc.collision_kernel));
  if (c.dsmc.collision_team_size != 32) s.u64("collision_team_size", c.dsmc.collision_team_size);
  if (c.dsmc.reorder_interval != 20) s.u64("reorder_interval", c.dsmc.reorder_interval);
  s.end();

  s.begin("statistics");
  s.dbl("confidence_level", c.statistics.confidence_level);
  s.boolean("report_uncertainty", c.statistics.report_uncertainty);
  s.end();

  s.begin("output");
  s.str("directory", c.output.directory);
  s.str("format", to_string(c.output.format));
  s.boolean("save_surface_fields", c.output.save_surface_fields);
  s.end();
}

struct YamlSink {
  YAML::Emitter& e;
  void begin(std::string_view k) { e << YAML::Key << std::string(k) << YAML::Value << YAML::BeginMap; }
  void end() { e << YAML::EndMap; }
  void str(std::string_view k, std::string_view v) {
    e << YAML::Key << std::string(k) << YAML::Value << YAML::DoubleQuoted << std::string(v);
  }
  void dbl(std::string_view k, double v) { e << YAML::Key << std::string(k) << YAML::Value << io_detail::format_real(v); }
  void u64(std::string_view k, std::uint64_t v) { e << YAML::Key << std::string(k) << YAML::Value << v; }
  void boolean(std::string_view k, bool v) { e << YAML::Key << std::string(k) << YAML::Value << YAML::TrueFalseBool << YAML::LowerCase << v; }
  void table(std::string_view k, const std::vector<std::array<double, 2>>& t) {
    e << YAML::Key << std::string(k) << YAML::Value << YAML::BeginSeq;
    for (const auto& r : t)
      e << YAML::Flow << YAML::BeginSeq << io_detail::format_real(r[0]) << io_detail::format_real(r[1]) << YAML::EndSeq;
    e << YAML::EndSeq;
  }
  void pair(std::string_view k, double a, double b) {
    e << YAML::Key << std::string(k) << YAML::Value << YAML::Flow << YAML::BeginSeq << io_detail::format_real(a)
      << io_detail::format_real(b) << YAML::EndSeq;
  }
  void vec(std::string_view k, const Vec3& v) {
    e << YAML::Key << std::string(k) << YAML::Value << YAML::Flow << YAML::BeginSeq;
    for (int i = 0; i < 3; ++i) e << io_detail::format_real(v[i]);
    e << YAML::EndSeq;
  }
};

struct JsonSink {
  void table(std::string_view k, const std::vector<std::array<double, 2>>& t) {
    w.key(k).begin_array();
    for (const auto& r : t) {
      w.begin_array();
      w.value(r[0]);
      w.value(r[1]);
      w.end_array();
    }
    w.end_array();
  }
  void pair(std::string_view k, double a, double b) {
    w.key(k).begin_array();
    w.value(a);
    w.value(b);
    w.end_array();
  }
  JsonWriter& w;
  void begin(std::string_view k) { w.key(k).begin_object(); }
  void end() { w.end_object(); }
  void str(std::string_view k, std::string_view v) { w.key(k).value(v); }
  void dbl(std::string_view k, double v) { w.key(k).value(v); }
  void u64(std::string_view k, std::uint64_t v) { w.key(k).value(v); }
  void boolean(std::string_view k, bool v) { w.key(k).value(v); }
  void vec(std::string_view k, const Vec3& v) { w.key(k).value(v); }
};

}  // namespace

std::string to_resolved_yaml(const SimulationConfig& cfg) {
  YAML::Emitter e;
  e << YAML::Comment("Resolved configuration written by vleo_solver: all defaults applied.");
  e << YAML::Newline;
  e << YAML::BeginMap;
  YamlSink sink{e};
  walk(cfg, sink);
  e << YAML::EndMap;
  return std::string(e.c_str()) + "\n";
}

void write_resolved_json(JsonWriter& w, const SimulationConfig& cfg) {
  w.begin_object();
  JsonSink sink{w};
  walk(cfg, sink);
  w.end_object();
}

void write_derived_json(JsonWriter& w, const SimulationConfig& cfg) {
  const DerivedQuantities& d = cfg.derived;
  w.begin_object();
  w.field("mole_fraction_sum", d.mole_fraction_sum);
  w.field("mean_molecular_mass_kg", d.mean_molecular_mass_kg);
  w.field("mass_density_kg_m3", d.mass_density_kg_m3);
  w.field("freestream_speed_mps", d.freestream_speed_mps);
  w.field("dynamic_pressure_Pa", d.dynamic_pressure_Pa);
  w.field("geometry_scale_to_m", d.geometry_scale_to_m);
  w.key("aero_axes_body").begin_object();
  w.field("drag_e_D", d.aero_axes.drag);
  w.field("side_e_Y", d.aero_axes.side);
  w.field("lift_e_L", d.aero_axes.lift);
  w.end_object();
  w.field("lift_axis_was_projected", d.lift_axis_was_projected);
  w.key("species").begin_array();
  for (const auto& s : cfg.gas.species) {
    w.begin_object();
    w.field("name", s.name);
    w.field("mole_fraction", s.mole_fraction);
    w.field("normalised_mole_fraction", s.mole_fraction / d.mole_fraction_sum);
    w.field("mass_kg", s.mass_kg);
    w.end_object();
  }
  w.end_array();
  if (!cfg.surface.material_file.empty()) w.field("surface_material_file", cfg.surface.material_file.string());
  w.end_object();
}

}  // namespace vleo
