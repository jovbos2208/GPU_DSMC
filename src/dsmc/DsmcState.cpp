// Cell-state files of the DSMC solver (dsmc.dt_DSMCState_out): DsmcCellState
// -> VTKHDF unstructured grid of the gas cells (docs/dsmc.md section 10).

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

#include "vleo/dsmc/Dsmc.hpp"
#include "vleo/io/VtkHdf.hpp"

namespace vleo {

void write_dsmc_cell_state(const std::filesystem::path& path, const DsmcCellState& st) {
  VtkHexGrid g;
  g.origin = st.grid.origin;
  g.spacing = st.grid.cell_size;
  g.nx = st.grid.nx;
  g.ny = st.grid.ny;
  g.nz = st.grid.nz;
  auto copy_nodes = [](const Kokkos::View<const double*>& v) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
    return std::vector<double>(h.data(), h.data() + h.extent(0));
  };
  if (st.grid.graded) {
    g.nodes_x = copy_nodes(st.grid.nodes_x);
    g.nodes_y = copy_nodes(st.grid.nodes_y);
    g.nodes_z = copy_nodes(st.grid.nodes_z);
  }
  for (std::size_t c = 0; c < st.gas_fraction.size(); ++c)
    if (st.gas_fraction[c] > 0.0) g.cells.push_back(static_cast<std::int64_t>(c));

  auto scalar = [&](const std::string& name, const std::vector<double>& v) {
    VtkCellField f{name, 1, {}};
    f.values.reserve(g.cells.size());
    for (const std::int64_t c : g.cells) f.values.push_back(v[static_cast<std::size_t>(c)]);
    g.cell_fields.push_back(std::move(f));
  };
  scalar("number_density_m3", st.number_density_m3);
  scalar("mass_density_kg_m3", st.mass_density_kg_m3);
  {
    VtkCellField f{"velocity_mps", 3, {}};
    f.values.reserve(3 * g.cells.size());
    for (const std::int64_t c : g.cells) {
      const Vec3& v = st.velocity_mps[static_cast<std::size_t>(c)];
      f.values.insert(f.values.end(), {v.x, v.y, v.z});
    }
    g.cell_fields.push_back(std::move(f));
  }
  scalar("temperature_K", st.temperature_K);
  scalar("temperature_trans_K", st.temperature_trans_K);
  scalar("temperature_rot_K", st.temperature_rot_K);
  scalar("temperature_vib_K", st.temperature_vib_K);
  scalar("pressure_Pa", st.pressure_Pa);
  scalar("mach", st.mach);
  scalar("mean_free_path_m", st.mean_free_path_m);
  scalar("cell_size_over_lambda", st.cell_size_over_lambda);
  scalar("collision_frequency_per_s", st.collision_frequency_per_s);
  scalar("particles_per_cell", st.particles);
  scalar("gas_fraction", st.gas_fraction);
  for (std::size_t q = 0; q < st.species.size() && st.species.size() > 1; ++q)
    scalar("number_density_" + st.species[q] + "_m3", st.species_number_density_m3[q]);
  for (std::size_t q = 0; q < st.species_velocity_mps.size(); ++q) {
    scalar("temperature_trans_" + st.species[q] + "_K", st.species_temperature_K[q]);
    VtkCellField f{"velocity_" + st.species[q] + "_mps", 3, {}};
    f.values.reserve(3 * g.cells.size());
    for (const std::int64_t c : g.cells) {
      const Vec3& v = st.species_velocity_mps[q][static_cast<std::size_t>(c)];
      f.values.insert(f.values.end(), {v.x, v.y, v.z});
    }
    g.cell_fields.push_back(std::move(f));
  }
  {
    VtkCellField f{"cell_index", 1, {}};
    for (const std::int64_t c : g.cells) f.values.push_back(static_cast<double>(c));
    g.cell_fields.push_back(std::move(f));
  }

  g.field_data = {{"TimeValue", st.time_s},
                  {"AveragingWindow_s", st.window_s},
                  {"FirstStep", static_cast<double>(st.first_step)},
                  {"LastStep", static_cast<double>(st.last_step)},
                  {"SamplingPhase", st.sampling ? 1.0 : 0.0}};
  if (vtkhdf_available()) {
    write_vtkhdf_hex_grid(path, g);
    return;
  }
  // Without HDF5: CSV (one row per gas cell, cell box and all fields; vectors as _x/_y/_z), path with extension .csv
  auto edges = [](const std::vector<double>& nodes, double origin, double h, int i) {
    return nodes.empty() ? std::make_pair(origin + i * h, origin + (i + 1) * h)
                         : std::make_pair(nodes[static_cast<std::size_t>(i)], nodes[static_cast<std::size_t>(i) + 1]);
  };
  std::ofstream out(std::filesystem::path(path).replace_extension(".csv"));
  if (!out) throw std::runtime_error("cannot write " + path.string());
  out.precision(9);
  out << "# TimeValue=" << st.time_s << " AveragingWindow_s=" << st.window_s << " SamplingPhase=" << (st.sampling ? 1 : 0)
      << "\nx_lo,x_hi,y_lo,y_hi,z_lo,z_hi";
  for (const VtkCellField& f : g.cell_fields) {
    if (f.components == 1) out << "," << f.name;
    else out << "," << f.name << "_x," << f.name << "_y," << f.name << "_z";
  }
  out << "\n";
  for (std::size_t k = 0; k < g.cells.size(); ++k) {
    const std::int64_t c = g.cells[k];
    const int i = static_cast<int>(c % g.nx), j = static_cast<int>((c / g.nx) % g.ny), l = static_cast<int>(c / (static_cast<std::int64_t>(g.nx) * g.ny));
    const auto ex = edges(g.nodes_x, g.origin.x, g.spacing.x, i), ey = edges(g.nodes_y, g.origin.y, g.spacing.y, j),
               ez = edges(g.nodes_z, g.origin.z, g.spacing.z, l);
    out << ex.first << "," << ex.second << "," << ey.first << "," << ey.second << "," << ez.first << "," << ez.second;
    for (const VtkCellField& f : g.cell_fields)
      for (int q = 0; q < f.components; ++q) out << "," << f.values[k * static_cast<std::size_t>(f.components) + static_cast<std::size_t>(q)];
    out << "\n";
  }
}

}  // namespace vleo
