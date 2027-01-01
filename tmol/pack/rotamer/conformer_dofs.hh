#pragma once

#include <tmol/score/common/counting.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/utility/portable/device.hh>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/geom.hh>

namespace tmol::pack::rotamer {
template <template <Device> class Ops, Device D, class E, class C, class F>
void for_each_chi_atom(E& context, C const& c, char const* label, F f) {
  LAUNCH_BOX_128;
  int n = score::common::checked_dispatch_product(
      c.atoms.size(0), c.atoms.size(1), label);
  Ops<D>::template forall<launch_t>(context, n, f);
}

template <template <Device> class Ops, Device D, class E, class C, class F>
void for_each_mainchain_atom(E& context, C const& c, char const* label, F f) {
  LAUNCH_BOX_128;
  int n = score::common::checked_dispatch_product(
      c.source_types.size(0), c.source_atoms.size(1), label);
  Ops<D>::template forall<launch_t>(context, n, f);
}

template <template <typename, int> class View, typename Real, typename Int>
struct MainchainDofCopy {
  // Compact forests include the virtual root only where explicitly added.
  View<Int, 1> source_types, source_offsets, target_types, target_offsets;
  View<Int, 1> source_fingerprint;
  View<Int, 2> source_atoms;
  View<Int, 4> target_atoms;
  View<Int, 2> kinematic_index;
  View<Real, 2> source_dofs, target_dofs;
  int sampler;
};

// Metadata-only row selection also serves devices without a compiled binding.
// This plan is independent of floating DOFs; the scalar derivative plan below
// additionally masks nonfinite measurements and must be refreshed per call.
template <template <typename, int> class View, typename Int>
struct MainchainDofIndexPlan {
  View<Int, 1> source_types, source_offsets, target_types, target_offsets;
  View<Int, 1> source_fingerprint;
  View<Int, 2> source_atoms;
  View<Int, 4> target_atoms;
  View<Int, 2> kinematic_index;
  int sampler;
};

struct ConformerRowIndices {
  int64_t source, target;
};
template <class C>
TMOL_DEVICE_FUNC ConformerRowIndices
mainchain_dof_lookup(C const& c, int index) {
  int width = c.source_atoms.size(1), row = index / width, atom = index % width;
  auto source_type = c.source_types[row],
       fingerprint = c.source_fingerprint[source_type];
  if (fingerprint < 0) return {-1, -1};
  auto source_atom = c.source_atoms[source_type][atom],
       target_type = c.target_types[row];
  auto target_atom = c.target_atoms[c.sampler][fingerprint][target_type][atom];
  if (source_atom < 0 || target_atom < 0) return {-1, -1};
  auto source = c.kinematic_index[source_type][source_atom],
       target = c.kinematic_index[target_type][target_atom];
  if (source < 0 || target < 0) return {-1, -1};
  return {
      source + c.source_offsets[row] + 1, target + c.target_offsets[row] + 1};
}
template <
    template <Device> class Ops,
    Device D,
    class E,
    class C,
    class Indices>
void launch_mainchain_row_indices(E& context, C c, Indices indices) {
  for_each_mainchain_atom<Ops, D>(
      context, c, "mainchain copy atoms", [=] TMOL_DEVICE_FUNC(int index) {
        auto rows = mainchain_dof_lookup(c, index);
        indices[0][index] = rows.source;
        indices[1][index] = rows.target;
      });
}
template <class Real, class C>
TMOL_DEVICE_FUNC bool finite_mainchain_value(
    C const& c, int64_t source, int dof, Real& value) {
  if (source < 0) return false;
  value = c.source_dofs[source][dof];
  return std::isfinite(value);
}

// The derivative plan must select exactly the finite DOFs copied forward.
template <
    template <Device> class Ops,
    Device D,
    class T,
    class E,
    class C,
    class Indices>
void launch_mainchain_dof_indices(E& context, C c, Indices indices) {
  constexpr bool copy = std::is_same_v<Indices, std::nullptr_t>;
  auto label = copy ? "conformer mainchain DOFs" : "mainchain copy atoms";
  for_each_mainchain_atom<Ops, D>(
      context, c, label, [=] TMOL_DEVICE_FUNC(int index) {
        auto rows = mainchain_dof_lookup(c, index);
        if (copy && rows.source < 0) return;
        // NVCC requires the first capture outside the constexpr branch.
        [[maybe_unused]] auto output = indices;
        for (int dof = 0; dof < 9; ++dof) {
          T value;
          bool finite = finite_mainchain_value(c, rows.source, dof, value);
          if constexpr (copy) {
            // Missing sidechain-dependent hydrogens preserve the ideal DOF.
            if (finite) c.target_dofs[rows.target][dof] = value;
          } else {
            int64_t slot = int64_t(index) * 9 + dof;
            output[0][slot] = finite ? rows.source * 9 + dof : -1;
            output[1][slot] = finite ? rows.target * 9 + dof : -1;
          }
        }
      });
}

template <template <Device> class Ops, Device D, class T, class E, class C>
void launch_copy_mainchain_dofs(E& context, C c) {
  launch_mainchain_dof_indices<Ops, D, T>(context, c, nullptr);
}

template <template <typename, int> class View, typename Real, typename Int>
struct ChiDofAssignment {
  View<Int, 1> types, offsets, conformers;
  View<int32_t, 2> atoms;
  View<Real, 2> chi;
  View<Int, 2> kinematic_index;
  View<Real, 2> ring_corrections, dofs;
};

struct ChiDofIndices {
  int64_t destination, type;
  int atom;
};
template <class C>
TMOL_DEVICE_FUNC ChiDofIndices chi_dof_lookup(C const& c, int index) {
  int width = c.atoms.size(1), row = index / width, column = index % width;
  int atom = c.atoms[row][column];
  if (atom < 0) return {-1, -1, -1};
  auto conformer = c.conformers[row], type = c.types[conformer];
  return {c.kinematic_index[type][atom] + c.offsets[conformer] + 1, type, atom};
}

template <template <typename, int> class View, typename Int>
struct ChiDofIndexPlan {
  View<Int, 1> types, offsets, conformers;
  View<int32_t, 2> atoms;
  View<Int, 2> kinematic_index;
  View<int64_t, 2> indices;
  int64_t correction_width;
};
template <template <Device> class Ops, Device D, class E, class C>
void launch_chi_dof_indices(E& context, C c) {
  for_each_chi_atom<Ops, D>(
      context, c, "conformer chi indices", [=] TMOL_DEVICE_FUNC(int index) {
        auto i = chi_dof_lookup(c, index);
        c.indices[0][index] = i.destination < 0 ? -1 : i.destination * 9 + 3;
        c.indices[1][index] =
            i.atom < 0 ? -1 : i.type * c.correction_width + i.atom;
      });
}

template <template <Device> class Ops, Device D, class T, class E, class C>
void launch_assign_chi_dofs(E& context, C c) {
  for_each_chi_atom<Ops, D>(
      context, c, "conformer chi DOFs", [=] TMOL_DEVICE_FUNC(int index) {
        auto i = chi_dof_lookup(c, index);
        if (i.destination < 0) return;
        int width = c.atoms.size(1);
        c.dofs[i.destination][3] = c.chi[index / width][index % width]
                                   - c.ring_corrections[i.type][i.atom];
      });
}
// Copy complete current conformers without materializing two per-atom index
// arrays. Packed offsets delimit only the selected conformers; source and
// target offsets address their respective coordinate or internal-DOF layouts.
template <template <typename, int> class View, typename Real, typename Int>
struct ConformerRowCopy {
  View<Int, 1> source_offsets, target_offsets, packed_offsets;
  View<Real, 2> source_values, target_values;
};

template <class C>
TMOL_DEVICE_FUNC ConformerRowIndices
conformer_row_lookup(C const& c, int row, int root_shift) {
  int begin = 0, end = c.source_offsets.size(0);
  // Find the selected conformer containing this packed atom. Equal offsets
  // skip empty conformers, including leading and trailing empty segments.
  while (begin + 1 < end) {
    int middle = begin + (end - begin) / 2;
    if (c.packed_offsets[middle] <= row)
      begin = middle;
    else
      end = middle;
  }
  auto local = row - c.packed_offsets[begin];
  return {
      c.source_offsets[begin] + local + root_shift,
      c.target_offsets[begin] + local + root_shift};
}

template <template <Device> class Ops, Device D, class E, class C>
void launch_copy_conformer_rows(
    E& context, C c, int64_t n_rows, int root_shift) {
  LAUNCH_BOX_128;
  int count =
      score::common::checked_dispatch_size(n_rows, "conformer row copy");
  Ops<D>::template forall<launch_t>(
      context, count, [=] TMOL_DEVICE_FUNC(int row) {
        auto const [source, target] = conformer_row_lookup(c, row, root_shift);
        for (int component = 0; component < c.target_values.size(1);
             ++component)
          c.target_values[target][component] =
              c.source_values[source][component];
      });
}

template <template <typename, int> class View, typename Int>
struct ConformerRowIndexPlan {
  View<Int, 1> source_offsets, target_offsets, packed_offsets;
  View<int64_t, 2> indices;
};
template <template <Device> class Ops, Device D, class E, class C>
void launch_conformer_row_indices(E& context, C c, int root_shift) {
  LAUNCH_BOX_128;
  int n = score::common::checked_dispatch_size(
      c.indices.size(1), "conformer row indices");
  Ops<D>::template forall<launch_t>(context, n, [=] TMOL_DEVICE_FUNC(int row) {
    auto i = conformer_row_lookup(c, row, root_shift);
    c.indices[0][row] = i.source;
    c.indices[1][row] = i.target;
  });
}

// Projected-vector atan2 definition used by tmol.numeric.coord_dihedrals.
// The existing implementation credits the Praxeolitic construction:
// https://stackoverflow.com/questions/20305272
TMOL_HOST_DEVICE_FUNC double conformer_coordinate_dihedral(
    double const xyz[4][3]) {
  double ba[3], bc[3], cd[3], axis[3], v[3], w[3];
  double length2 = 0, ba_axis = 0, cd_axis = 0;
  for (int i = 0; i < 3; ++i) {
    ba[i] = xyz[0][i] - xyz[1][i];
    bc[i] = xyz[2][i] - xyz[1][i];
    cd[i] = xyz[3][i] - xyz[2][i];
    length2 += bc[i] * bc[i];
  }
  double length = std::sqrt(length2);
  for (int i = 0; i < 3; ++i) {
    axis[i] = bc[i] / length;
    ba_axis += ba[i] * axis[i];
    cd_axis += cd[i] * axis[i];
  }
  for (int i = 0; i < 3; ++i) {
    v[i] = ba[i] - ba_axis * axis[i];
    w[i] = cd[i] - cd_axis * axis[i];
  }
  double x = 0, y = 0;
  for (int i = 0; i < 3; ++i) {
    int j = (i + 1) % 3, k = (i + 2) % 3;
    x += v[i] * w[i];
    y += (axis[j] * v[k] - axis[k] * v[j]) * w[i];
  }
  return std::atan2(y, x);
}

template <template <typename, int> class View, typename Real, typename Int>
struct ChiDofCorrection {
  View<Int, 1> types, offsets, conformers;
  View<int32_t, 2> atoms;
  View<Real, 2> chi, trial_coords;
  View<Int, 3> chi_atoms;
  View<Int, 2> kinematic_index;
  View<Real, 2> dofs;
};

template <template <typename, int> class View, typename Int>
struct ChiCorrectionIndexPlan {
  View<Int, 1> types, offsets, conformers;
  View<int32_t, 2> atoms;
  View<Int, 3> chi_atoms;
  View<Int, 2> kinematic_index;
};
struct ChiCorrectionRows {
  int64_t destination, points[4];
};
template <class C>
TMOL_DEVICE_FUNC ChiCorrectionRows
chi_correction_lookup(C const& c, int index) {
  int width = c.atoms.size(1), row = index / width, column = index % width;
  int atom = c.atoms[row][column];
  ChiCorrectionRows result{-1, {-1, -1, -1, -1}};
  if (atom < 0) return result;
  auto conformer = c.conformers[row], type = c.types[conformer],
       offset = c.offsets[conformer];
  for (int point = 0; point < 4; ++point) {
    auto local = c.chi_atoms[type][atom][point];
    if (local < 0) return result;
    result.points[point] = offset + local;
  }
  result.destination = (c.kinematic_index[type][atom] + offset + 1) * 9 + 3;
  return result;
}
template <
    template <Device> class Ops,
    Device D,
    class E,
    class C,
    class Indices>
void launch_chi_correction_indices(E& context, C c, Indices indices) {
  for_each_chi_atom<Ops, D>(
      context, c, "chi correction indices", [=] TMOL_DEVICE_FUNC(int index) {
        auto rows = chi_correction_lookup(c, index);
        indices[0][index] = rows.destination;
        for (int point = 0; point < 4; ++point)
          indices[point + 1][index] =
              rows.destination >= 0 ? rows.points[point] : -1;
      });
}

template <template <Device> class Ops, Device D, class T, class E, class C>
void launch_correct_chi_dofs(E& context, C c) {
  for_each_chi_atom<Ops, D>(
      context, c, "conformer chi correction", [=] TMOL_DEVICE_FUNC(int index) {
        auto rows = chi_correction_lookup(c, index);
        if (rows.destination < 0) return;
        int row = index / c.atoms.size(1), column = index % c.atoms.size(1);
        double xyz[4][3];
        for (int point = 0; point < 4; ++point)
          for (int component = 0; component < 3; ++component)
            xyz[point][component] =
                double(c.trial_coords[rows.points[point]][component]);
        // Float32 reconstruction historically computes geometry in double and
        // rounds the measured angle before forming its double-precision delta.
        // Float64 reconstruction retains the measured double precision.
        T measured = T(conformer_coordinate_dihedral(xyz));
        double delta = double(c.chi[row][column]) - double(measured);
        constexpr double pi = 3.14159265358979323846;
        double wrapped = std::fmod(delta + pi, 2 * pi);
        if (wrapped < 0) wrapped += 2 * pi;
        delta = wrapped - pi;

        score::common::accumulate<D, T>::add(
            c.dofs[rows.destination / 9][3], T(delta));
      });
}

// Caller clears accumulation outputs. The first derivative reads no direction
// or weight-output buffer. The second computes H*direction and the transpose
// contribution to output weights, so framework adapters can preserve HVPs.
template <template <typename, int> class View, typename Real>
struct ChiCorrectionDerivatives {
  View<int64_t, 2> indices;
  View<Real, 2> coords, weights, direction, grad_coords, grad_weights;
};
template <
    template <Device> class Ops,
    Device D,
    class Real,
    bool Second,
    class E,
    class C>
void launch_chi_correction_derivatives(E& context, C c) {
  LAUNCH_BOX_128;
  int n = score::common::checked_dispatch_size(
      c.indices.size(1), "chi correction derivatives");
  Ops<D>::template forall<launch_t>(
      context, n, [=] TMOL_DEVICE_FUNC(int index) {
        auto destination = c.indices[0][index];
        if (destination < 0) return;
        using V = tmol::portable::Vec<double, 3>;
        using Geometry = score::common::dihedral_angle<double>;
        V xyz[4], d[4];
        for (int p = 0; p < 4; ++p)
          for (int k = 0; k < 3; ++k) {
            auto atom = c.indices[p + 1][index];
            xyz[p][k] = double(c.coords[atom][k]);
            if constexpr (Second) d[p][k] = double(c.direction[atom][k]);
          }
        auto gradient = Geometry::V_dV(xyz[0], xyz[1], xyz[2], xyz[3]);
        V values[4] = {
            gradient.dV_dI, gradient.dV_dJ, gradient.dV_dK, gradient.dV_dL};
        if constexpr (Second) {
          double product = 0;
          for (int p = 0; p < 4; ++p) product += values[p].dot(d[p]);
          score::common::accumulate<D, Real>::add(
              c.grad_weights[destination / 9][destination % 9], Real(-product));
          auto hvp = Geometry::gradient_jvp(
              xyz[0], xyz[1], xyz[2], xyz[3], d[0], d[1], d[2], d[3]);
          values[0] = hvp.dI;
          values[1] = hvp.dJ;
          values[2] = hvp.dK;
          values[3] = hvp.dL;
        }
        double weight = double(c.weights[destination / 9][destination % 9]);
        for (int p = 0; p < 4; ++p)
          for (int k = 0; k < 3; ++k)
            score::common::accumulate<D, Real>::add(
                c.grad_coords[c.indices[p + 1][index]][k],
                Real(-weight * values[p][k]));
      });
}

}  // namespace tmol::pack::rotamer
