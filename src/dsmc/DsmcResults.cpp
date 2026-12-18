#include "vleo/dsmc/DsmcResults.hpp"

#include "vleo/io/JsonWriter.hpp"
#include "vleo/tpmc/Results.hpp"

namespace vleo {

std::string dsmc_results_json(const DsmcResult& r, const SimulationConfig& cfg, const std::string& timestamp_utc) {
  JsonWriter w;
  w.begin_object();
  w.field("schema", kResultsSchema);
  write_simulation_and_reference(w, cfg);
  write_estimate_blocks(w, r.estimates);

  const SeriesStatistics& drag = r.series[kQPDrag];
  const SeriesStatistics& heat = r.series[kQE];
  w.key("statistics").begin_object();
  w.field("confidence_level", cfg.statistics.confidence_level);
  w.field("critical_value", r.critical_value);
  w.field("method", "block averaging over the sampling phase: std_error = sd(block means) / sqrt(blocks)");
  w.field("warmup_steps", r.settings.warmup_steps);
  w.field("sample_steps", r.settings.sample_steps);
  w.field("blocks", static_cast<std::uint64_t>(drag.blocks));
  w.field("block_length_steps", static_cast<std::uint64_t>(drag.block_length));
  w.field("tau_int_steps_drag", drag.tau_int);
  w.field("tau_int_steps_heat", heat.tau_int);
  w.field("std_error_naive_C_D", r.estimates.C_D.std_error > 0 && drag.std_error_blocks > 0
                                     ? r.estimates.C_D.std_error * drag.std_error_naive / drag.std_error_blocks
                                     : 0.0);
  w.field("blocks_long_enough", drag.blocks_long_enough && heat.blocks_long_enough);
  w.field("converged", false);
  w.end_object();

  const DsmcSettings& s = r.settings;
  const DsmcDiagnostics& d = r.diagnostics;
  const DsmcCounters& c = r.counters;
  w.key("diagnostics").begin_object();
  w.field("timestep_s", s.timestep_s);
  w.field("timestep_automatic", s.timestep_automatic);
  w.field("cell_size_m", Vec3(d.cell_dx_m, d.cell_dy_m, d.cell_dz_m));
  w.field("cell_size_automatic", s.cell_size_automatic);
  if (r.pilot.performed) {
    w.key("cell_size_pilot").begin_object();
    w.field("pilots", static_cast<std::uint64_t>(r.pilot.pilots));
    w.field("initial_cell_size_m", r.pilot.initial_cell_size_m);
    w.field("min_local_mean_free_path_m", r.pilot.min_local_lambda_m);
    w.field("cell_size_m", r.pilot.cell_size_m);
    w.field("limited_by_max_cells", r.pilot.limited_by_max_cells);
    w.field("steps", r.pilot.steps);
    w.field("wall_time_s", r.pilot.wall_time_s);
    w.end_object();
  }
  w.field("particle_weight", s.particle_weight);
  w.field("mean_free_path_inf_m", d.lambda_inf_m);
  w.field("collision_time_inf_s", d.tau_inf_s);
  w.field("cell_over_lambda_inf", d.cell_over_lambda_inf);
  w.field("dt_over_tau_inf", d.dt_over_tau_inf);
  w.field("max_cfl", d.max_cfl);
  w.field("min_local_mean_free_path_m", d.min_local_lambda_m);
  w.field("min_local_mean_free_path_resolved_cells_m", d.min_local_lambda_resolved_m);
  w.field("fraction_cells_dx_gt_local_lambda", d.fraction_cells_dx_gt_lambda);
  w.field("mean_particles_per_gas_cell", d.mean_particles_per_gas_cell);
  w.field("fraction_cells_below_5_particles", d.fraction_cells_below_5);
  w.field("particles_mean", d.particles_mean);
  w.field("particles_min", d.particles_min);
  w.field("particles_max", d.particles_max);
  w.key("grid").begin_object();
  w.field("cells", r.grid.cells);
  w.field("gas_cells", r.grid.gas_cells);
  w.field("solid_cells", r.grid.solid_cells);
  w.field("cut_cells", r.grid.cut_cells);
  w.field("small_cut_cells", r.grid.small_cells);
  w.field("min_positive_gas_fraction", r.grid.min_positive_fraction);
  w.field("gas_volume_m3", r.grid.gas_volume_m3);
  w.field("domain_volume_m3", r.grid.domain_volume_m3);
  w.end_object();
  w.key("collisions").begin_object();
  w.field("candidates", c.collision_candidates);
  w.field("accepted", c.collisions);
  w.field("rejected", c.collision_candidates - c.collisions);
  w.field("sigma_g_max_updates", c.sigma_g_max_updates);
  w.field("acceptance_ratio_sampling", d.acceptance_ratio);
  w.field("collisions_per_particle_per_step", d.collisions_per_particle_per_step);
  w.field("free_stream_collisions_per_particle_per_step", d.free_stream_collisions_per_particle_per_step);
  w.end_object();
  w.field("steps", c.steps);
  w.field("injected", c.injected);
  w.field("exited", c.exited);
  w.field("truncated", c.truncated);
  w.field("lost_inside_body", c.lost_inside_body);
  w.field("invalid", c.invalid);
  w.field("removed_inside_at_fill", c.removed_inside_at_fill);
  w.field("surface_interactions", c.surface_interactions);
  w.field("particle_balance_ok", c.lost_inside_body + c.invalid == 0);
  if (r.settings.weights.variable()) {
    w.field("weight_clones", c.weight_clones);
    w.field("weight_deleted", c.weight_deleted);
  }
  w.key("species").begin_array();
  for (const auto& sd : r.species) {
    w.begin_object();
    w.field("name", sd.name);
    w.field("mean_particles", sd.mean_particles);
    w.field("injected", sd.injected);
    w.field("force_N", sd.force_N);
    w.field("heat_rate_W", sd.heat_rate_W);
    w.key("collisions_with").begin_object();
    for (std::size_t q = 0; q < sd.collisions_with.size(); ++q) w.field(r.species[q].name, sd.collisions_with[q]);
    w.end_object();
    w.end_object();
  }
  w.end_array();
  if (!r.walls.empty()) {
    auto est = [&w](const char* key, const Estimate& e) {
      w.key(key).begin_object();
      w.field("value", e.value);
      w.field("std_error", e.std_error);
      w.field("ci_low", e.ci_low);
      w.field("ci_high", e.ci_high);
      w.end_object();
    };
    w.key("walls").begin_array();
    for (const DsmcWallResult& wr : r.walls) {
      w.begin_object();
      w.field("face", wr.face);
      w.field("area_m2", wr.area_m2);
      w.field("temperature_K", wr.temperature_K);
      w.field("velocity_mps", wr.velocity_mps);
      est("force_x_N", wr.force_N[0]);
      est("force_y_N", wr.force_N[1]);
      est("force_z_N", wr.force_N[2]);
      est("heat_rate_W", wr.heat_rate_W);
      w.end_object();
    }
    w.end_array();
  }
  if (!r.fluxes.empty()) {
    auto est = [&w](const char* key, const Estimate& e) {
      w.key(key).begin_object();
      w.field("value", e.value);
      w.field("std_error", e.std_error);
      w.field("ci_low", e.ci_low);
      w.field("ci_high", e.ci_high);
      w.end_object();
    };
    w.key("boundary_fluxes").begin_array();
    for (const DsmcFluxResult& fr : r.fluxes) {
      w.begin_object();
      w.field("region", fr.region);
      w.field("kind", fr.kind);
      w.field("species", fr.species);
      w.field("mass_kg", fr.mass_kg);
      est("in_molecules_per_s", fr.in_per_s);
      est("out_molecules_per_s", fr.out_per_s);
      w.end_object();
    }
    w.end_array();
  }
  w.field("wall_time_s", r.wall_time_s);
  w.field("particle_steps", r.particle_steps);
  w.field("particle_steps_per_s", r.wall_time_s > 0 ? r.particle_steps / r.wall_time_s : 0.0);
  {
    const DsmcDecomposition& dc = r.decomposition;
    w.key("parallel").begin_object();
    w.field("ranks", static_cast<std::uint64_t>(dc.ranks));
    w.field("decomposition", "z planes");
    auto bounds = [&w](const char* key, const std::vector<int>& b) {
      w.key(key).begin_array();
      for (int v : b) w.value(v);
      w.end_array();
    };
    bounds("initial_plane_bounds", dc.initial_bounds);
    bounds("plane_bounds", dc.bounds);
    w.field("load_balanced", dc.rebalanced);
    w.field("imbalance_before", dc.imbalance_before);
    w.field("imbalance_after", dc.imbalance_after);
    w.field("migrated_particles", dc.migrated);
    w.key("rank_mean_particles").begin_array();
    for (double v : dc.rank_mean_particles) w.value(v);
    w.end_array();
    if (!dc.rank_profiles.empty()) {
      w.key("rank_profiles").begin_array();
      for (const auto& m : dc.rank_profiles) {
        w.begin_object();
        for (const auto& [name, sec] : m) w.field(name, sec);
        w.end_object();
      }
      w.end_array();
    }
    w.end_object();
  }
  if (!r.profile.empty()) {
    w.key("profile");
    write_profile(w, r.profile);
  }
  w.end_object();

  write_provenance(w, timestamp_utc);
  w.key("warnings").begin_array();
  for (const auto& m : r.warnings) w.value(m);
  w.end_array();
  w.end_object();
  return w.str();
}

}  // namespace vleo
