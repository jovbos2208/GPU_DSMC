#include "vleo/tpmc/MdKernel.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace vleo {

namespace {

// Line reader that skips blank lines and '#' comments and reports positions.
class Reader {
 public:
  explicit Reader(const std::filesystem::path& f) : file_(f), in_(f) {
    if (!in_) fail("cannot open file");
  }
  std::istringstream next(const char* what) {
    std::string line;
    while (std::getline(in_, line)) {
      ++line_no_;
      const auto hash = line.find('#');
      if (hash != std::string::npos) line.erase(hash);
      if (line.find_first_not_of(" \t\r") != std::string::npos) return std::istringstream(line);
    }
    fail(std::string("unexpected end of file, expected ") + what);
    return {};
  }
  std::string keyword_value(const char* key) {
    auto ls = next(key);
    std::string k, v, extra;
    ls >> k >> v;
    if (k != key || v.empty() || (ls >> extra)) fail(std::string("expected '") + key + " <value>'");
    return v;
  }
  [[noreturn]] void fail(const std::string& msg) const {
    std::ostringstream os;
    os << "MD kernel '" << file_.string() << "'";
    if (line_no_ > 0) os << ", line " << line_no_;
    os << ": " << msg;
    throw std::runtime_error(os.str());
  }

 private:
  std::filesystem::path file_;
  std::ifstream in_;
  long line_no_ = 0;
};

std::size_t parse_count(Reader& r, const std::string& s, const char* what) {
  try {
    std::size_t pos = 0;
    const long long v = std::stoll(s, &pos);
    if (pos != s.size() || v < 0) throw std::invalid_argument(s);
    return static_cast<std::size_t>(v);
  } catch (const std::exception&) {
    r.fail(std::string("invalid ") + what + " '" + s + "'");
  }
}

template <class... T>
void read_row(Reader& r, const char* what, T&... out) {
  auto ls = r.next(what);
  ((ls >> out), ...);
  std::string extra;
  if (ls.fail() || (ls >> extra)) r.fail(std::string("malformed ") + what + " row");
}

}  // namespace

MdKernelTable read_md_kernel(const std::filesystem::path& file) {
  Reader r(file);
  MdKernelTable t;
  t.source = file;
  {
    auto ls = r.next("header");
    std::string magic;
    int version = 0;
    ls >> magic >> version;
    if (magic != "vleo_md_kernel" || version != 1) r.fail("expected header 'vleo_md_kernel 1'");
  }
  t.incident_species = r.keyword_value("incident_species");
  if (t.incident_species != "O") r.fail("only incident_species O is supported");
  {
    const std::string v = r.keyword_value("speed_mps");
    try {
      t.speed_mps = std::stod(v);
    } catch (const std::exception&) {
      r.fail("invalid speed_mps");
    }
    if (!(t.speed_mps > 0.0) || !std::isfinite(t.speed_mps)) r.fail("speed_mps must be positive");
  }

  const std::size_t nb = parse_count(r, r.keyword_value("bins"), "bin count");
  if (nb == 0) r.fail("at least one bin is required");
  std::vector<std::size_t> per_bin(nb);
  t.bin_start.push_back(0);
  for (std::size_t b = 0; b < nb; ++b) {
    double th = 0.0;
    long long n = 0;
    read_row(r, "bin", th, n);
    if (!(th >= 0.0 && th < 90.0)) r.fail("bin centre must lie in [0, 90) deg");
    if (b > 0 && !(th > t.theta_center_deg.back())) r.fail("bin centres must increase");
    if (n <= 0) r.fail("every bin needs at least one impact");
    t.theta_center_deg.push_back(th);
    per_bin[b] = static_cast<std::size_t>(n);
    t.bin_start.push_back(t.bin_start.back() + static_cast<std::uint32_t>(n));
  }

  const std::size_t ni = parse_count(r, r.keyword_value("impacts"), "impact count");
  if (ni != t.bin_start.back()) r.fail("impact count does not match the sum over the bins");
  t.frag_start.push_back(0);
  for (std::size_t i = 0; i < ni; ++i) {
    double w = 0.0;
    long long k = 0;
    read_row(r, "impact", w, k);
    if (!(w >= 0.0) || !std::isfinite(w)) r.fail("impact weight must be finite and >= 0");
    if (k < 0 || k > 16) r.fail("fragments per impact must lie in [0, 16]");
    t.impact_weight.push_back(w);
    t.frag_start.push_back(t.frag_start.back() + static_cast<std::uint32_t>(k));
  }
  for (std::size_t b = 0; b < nb; ++b) {
    double s = 0.0;
    for (std::uint32_t i = t.bin_start[b]; i < t.bin_start[b + 1]; ++i) s += t.impact_weight[i];
    if (!(std::fabs(s - 1.0) < 1.0e-6)) r.fail("impact weights of bin " + std::to_string(b) + " do not sum to 1");
  }

  const std::size_t nf = parse_count(r, r.keyword_value("fragments"), "fragment count");
  if (nf != t.frag_start.back()) r.fail("fragment count does not match the sum over the impacts");
  for (std::size_t f = 0; f < nf; ++f) {
    int atoms = 0;
    double vt = 0.0, vb = 0.0, vn = 0.0;
    read_row(r, "fragment", atoms, vt, vb, vn);
    if (atoms != 1 && atoms != 2) r.fail("fragments must have 1 (O) or 2 (O2) atoms");
    if (!std::isfinite(vt) || !std::isfinite(vb) || !(vn > 0.0) || !std::isfinite(vn))
      r.fail("fragment velocity must be finite with v_n > 0");
    t.frag_atoms.push_back(static_cast<std::uint8_t>(atoms));
    t.frag_velocity.emplace_back(vt, vb, vn);
  }
  {
    auto ls = r.next("'end'");
    std::string e;
    ls >> e;
    if (e != "end") r.fail("expected 'end'");
  }
  return t;
}

std::vector<MdKernelBinMoments> md_kernel_bin_moments(const MdKernelTable& t) {
  std::vector<MdKernelBinMoments> out;
  for (std::size_t b = 0; b + 1 < t.bin_start.size(); ++b) {
    MdKernelBinMoments m{t.theta_center_deg[b], 0.0, 0.0, 0.0, 0.0};
    for (std::uint32_t i = t.bin_start[b]; i < t.bin_start[b + 1]; ++i) {
      for (std::uint32_t f = t.frag_start[i]; f < t.frag_start[i + 1]; ++f) {
        const double a = t.frag_atoms[f], w = t.impact_weight[i];
        const Vec3& v = t.frag_velocity[f];
        m.atoms_out += w * a;
        m.p_out_n += w * a * v.z;
        m.p_out_t += w * a * v.x;
        m.e_out += w * 0.5 * a * norm2(v);
      }
    }
    out.push_back(m);
  }
  return out;
}

MdKernelDevice upload(const MdKernelTable& t) {
  MdKernelDevice d;
  const std::size_t nb = t.theta_center_deg.size(), ni = t.impact_weight.size(), nf = t.frag_atoms.size();

  Kokkos::View<double*> th("md_theta_center", nb);
  Kokkos::View<std::uint32_t*> bs("md_bin_start", nb + 1);
  Kokkos::View<double*> cdf("md_impact_cdf", ni);
  Kokkos::View<std::uint32_t*> fs("md_frag_start", ni + 1);
  Kokkos::View<std::uint8_t*> fa("md_frag_atoms", nf > 0 ? nf : 1);
  Kokkos::View<double* [3]> fv("md_frag_velocity", nf > 0 ? nf : 1);
  auto hth = Kokkos::create_mirror_view(th);
  auto hbs = Kokkos::create_mirror_view(bs);
  auto hcdf = Kokkos::create_mirror_view(cdf);
  auto hfs = Kokkos::create_mirror_view(fs);
  auto hfa = Kokkos::create_mirror_view(fa);
  auto hfv = Kokkos::create_mirror_view(fv);
  for (std::size_t b = 0; b < nb; ++b) {
    hth(b) = t.theta_center_deg[b];
    double c = 0.0;
    for (std::uint32_t i = t.bin_start[b]; i < t.bin_start[b + 1]; ++i) {
      c += t.impact_weight[i];
      hcdf(i) = c;
    }
    // exact 1 at the end of every bin: the inverse-CDF search always finds an impact
    for (std::uint32_t i = t.bin_start[b]; i < t.bin_start[b + 1]; ++i) hcdf(i) /= c;
    hcdf(t.bin_start[b + 1] - 1) = 1.0;
  }
  for (std::size_t b = 0; b <= nb; ++b) hbs(b) = t.bin_start[b];
  for (std::size_t i = 0; i <= ni; ++i) hfs(i) = t.frag_start[i];
  for (std::size_t f = 0; f < nf; ++f) {
    hfa(f) = t.frag_atoms[f];
    hfv(f, 0) = t.frag_velocity[f].x;
    hfv(f, 1) = t.frag_velocity[f].y;
    hfv(f, 2) = t.frag_velocity[f].z;
  }
  Kokkos::deep_copy(th, hth);
  Kokkos::deep_copy(bs, hbs);
  Kokkos::deep_copy(cdf, hcdf);
  Kokkos::deep_copy(fs, hfs);
  Kokkos::deep_copy(fa, hfa);
  Kokkos::deep_copy(fv, hfv);
  d.theta_center = th;
  d.bin_start = bs;
  d.impact_cdf = cdf;
  d.frag_start = fs;
  d.frag_atoms = fa;
  d.frag_velocity = fv;
  d.enabled = true;
  return d;
}

}  // namespace vleo
