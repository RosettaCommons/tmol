#pragma once

#include <cassert>
#include <type_traits>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/connection.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/geom.hh>
#include <tmol/score/common/launch_box_macros.hh>
#include <tmol/score/common/uaid_util.hh>
#include <tmol/score/dunbrack/potentials/potentials.hh>
#include <tmol/score/unresolved_atom_types.hh>
#include <tmol/utility/portable/matrix.hh>
#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol::score::dunbrack::potentials {

using tmol::portable::Vec;

namespace detail {

// Block-pair outputs have one writer per term. Pose totals need a reduction.
template <Device D, size_t Rank, typename EnergyReal, typename Real>
TMOL_HOST_DEVICE_FUNC void emit_dunbrack_energy(
    TView<EnergyReal, Rank, D> V,
    int term,
    int pose,
    int block,
    int rotamer,
    bool block_pairs,
    Real value) {
  if constexpr (Rank == 2) {
    if (block_pairs)
      V[term][rotamer] = value;
    else
      common::accumulate<D, EnergyReal>::add(V[term][pose], value);
  } else {
    if (block_pairs)
      V[term][pose][block][block] = value;
    else
      common::accumulate<D, EnergyReal>::add(V[term][pose][0][0], value);
  }
}

// Evaluate each derivative (including its score weight) in Real, then widen
// only its accumulation. CUDA float callers cast the completed sum once.
template <Device D, typename GradReal, typename Real>
TMOL_HOST_DEVICE_FUNC void emit_dunbrack_derivative(
    Vec<GradReal, 3>& target, Vec<Real, 3> value) {
  for (int axis = 0; axis < 3; ++axis)
    common::accumulate<D, GradReal>::add(target[axis], GradReal(value[axis]));
}

// Backward reads the diagonal of the dense block matrix or one weight
// per sparse entry. In fused forward the three weights share an output.
template <bool Backward, typename Real, typename Energy, size_t Rank, Device D>
TMOL_DEVICE_FUNC Vec<Real, 3> dunbrack_weights(
    TView<Energy, Rank, D> const& values,
    TView<Real, 1, D> const& weights,
    bool fused,
    int pose,
    int block,
    int rotamer) {
  Vec<Real, 3> result;
#pragma unroll
  for (int term = 0; term < 3; ++term) {
    if constexpr (!Backward)
      result[term] = fused ? weights[term] : Real(1);
    else if constexpr (Rank == 2)
      result[term] = values[term][rotamer];
    else
      result[term] = values[term][pose][block][block];
  }
  return result;
}

// All lanes in an active residue pass the same exits. Adjacent padded or
// frozen residues need not participate in its shuffle.
template <int Lanes, typename T>
TMOL_HOST_DEVICE_FUNC T from_lane(T value, int source) {
#ifdef __CUDA_ARCH__
  if constexpr (Lanes == 4)
    return __shfl_sync(0xfu << (threadIdx.x & 28), value, source, 4);
#endif
  return value;
}

template <typename Evaluate, typename Derivs, typename Lanes>
struct ResidueWork {
  Evaluate evaluate;
  TMOL_DEVICE_FUNC void operator()(int group) const {
    evaluate(group, Derivs{}, Lanes{});
  }
};

}  // namespace detail

// Residue groups share torsion angles in registers. Only accumulated
// energies and gradients need to start at zero.
template <
    bool Backward,
    template <tmol::Device> class DeviceDispatch,
    tmol::Device D,
    typename Real,
    typename Int,
    typename SizeInt = int64_t,
    size_t OutRank = 4,
    typename EnergyReal = Real,
    typename GradReal = Real>
void dunbrack_pose(
    ContextManager& mgr,
    TView<Vec<Real, 3>, 1, D> rot_coords,
    TView<Int, 1, D> rot_coord_offset,
    TView<Int, 2, D> first_rot_for_block,
    TView<Int, 2, D> first_rot_block_type,
    TView<Vec<Int, 2>, 3, D> pose_stack_inter_block_connections,
    TView<Int, 3, D> block_type_atom_downstream_of_conn,
    TView<Real, 3, D> rotameric_neglnprob_tables,
    TView<Vec<SizeInt, 2>, 1, D> rotprob_table_sizes,
    TView<Vec<SizeInt, 2>, 1, D> rotprob_table_strides,
    TView<Real, 3, D> rotameric_mean_tables,
    TView<Real, 3, D> rotameric_sdev_tables,
    TView<Vec<SizeInt, 2>, 1, D> rotmean_table_sizes,
    TView<Vec<SizeInt, 2>, 1, D> rotmean_table_strides,
    TView<Vec<Real, 2>, 1, D> rotameric_bb_start,
    TView<Vec<Real, 2>, 1, D> rotameric_bb_step,
    TView<Vec<Real, 2>, 1, D> rotameric_bb_periodicity,
    TView<Int, 1, D> rotameric_rotind2tableind,
    TView<Int, 1, D> semirotameric_rotind2tableind,
    TView<Real, 4, D> semirotameric_tables,
    TView<Vec<SizeInt, 3>, 1, D> semirot_table_sizes,
    TView<Vec<SizeInt, 3>, 1, D> semirot_table_strides,
    TView<Vec<Real, 3>, 1, D> semirot_start,
    TView<Vec<Real, 3>, 1, D> semirot_step,
    TView<Vec<Real, 3>, 1, D> semirot_periodicity,
    TView<Int, 1, D> block_n_dihedrals,
    TView<UnresolvedAtomID<Int>, 3, D> block_dih_uaids,
    TView<Int, 1, D> block_rotamer_table_set,
    TView<Int, 1, D> block_rotameric_index,
    TView<Int, 1, D> block_semirotameric_index,
    TView<Int, 1, D> block_n_chi,
    TView<Int, 1, D> block_n_rotameric_chi,
    TView<Int, 1, D> block_probability_table_offset,
    TView<Int, 1, D> block_mean_table_offset,
    TView<Int, 1, D> block_rotamer_index_to_table_index,
    TView<Int, 1, D> block_semirotameric_tableset_offset,
    TView<Int, 1, D> block_is_mirrored,
    TView<Int, 2, D> movable_blocks,
    bool output_block_pair_energies,
    bool compute_derivs,
    TView<EnergyReal, OutRank, D> values,
    TView<Vec<GradReal, 3>, 2, D> dV_dx,
    TView<Int, 1, D> pose_ind_for_rot = {},
    TView<Int, 1, D> block_ind_for_rot = {},
    TView<Int, 1, D> block_type_ind_for_rot = {},
    TView<Int, 2, D> dispatch_indices = {},
    TView<Real, 1, D> score_weights = {}) {
  static_assert(OutRank == 4 || OutRank == 2);

  int const n_poses = first_rot_for_block.size(0);
  int const n_rots = rot_coord_offset.size(0);
  int const max_n_blocks = first_rot_for_block.size(1);

  // Table dimensions are checked in bind_dunbrack_tables.
  assert(first_rot_block_type.size(0) == n_poses);
  assert(first_rot_block_type.size(1) == max_n_blocks);
  assert(pose_stack_inter_block_connections.size(0) == n_poses);
  assert(pose_stack_inter_block_connections.size(1) == max_n_blocks);

  bool const accumulate_derivs =
      Backward || (compute_derivs && !output_block_pair_energies);
  LAUNCH_BOX_128_OCC_AS(quartet_deriv_t, 4);
  LAUNCH_BOX_64_OCC_AS(scalar_deriv_t, 4);
  LAUNCH_BOX_64_OCC_AS(scalar_score_t, 6);
  LAUNCH_BOX_128_OCC_AS(score_launch_t, 6);
  int const count = OutRank == 2 ? n_rots
                                 : common::checked_dispatch_product(
                                       n_poses, max_n_blocks, "Dunbrack pose");
  auto func = ([=] TMOL_DEVICE_FUNC(int group, auto deriv_tag, auto lane_tag) {
    constexpr bool calc_derivs = Backward || decltype(deriv_tag)::value;
    constexpr int lanes = decltype(lane_tag)::value;
    (void)dV_dx;
    int ind = group, lane = 0;
#ifdef __CUDA_ARCH__
    if constexpr (D == Device::CUDA && lanes > 1) {
      int const tid = threadIdx.x & 31;
      ind = group * (32 / lanes) + tid / lanes;
      lane = tid % lanes;
    }
#endif
    if (ind >= count) return;
    int pose_index, block_index;
    if (OutRank == 2) {
      pose_index = pose_ind_for_rot[ind];
      block_index = block_ind_for_rot[ind];
    } else if (D == Device::CUDA && n_poses >= 32) {
      // Spread each warp's atomic adds across poses. Corresponding residues
      // also reuse library coefficients when scoring a batch of conformers.
      pose_index = ind % n_poses;
      block_index = ind / n_poses;
    } else {
      pose_index = ind / max_n_blocks;
      block_index = ind % max_n_blocks;
    }
    int const block_type_index =
        OutRank == 2 ? block_type_ind_for_rot[ind]
                     : first_rot_block_type[pose_index][block_index];
    if (block_type_index < 0) return;  // Padded block.
    if (common::region_is_frozen(
            movable_blocks,
            pose_stack_inter_block_connections,
            pose_index,
            block_index))
      return;

    int const rotamer_index =
        OutRank == 2 ? ind : first_rot_for_block[pose_index][block_index];
    // Use an ordinary condition so NVCC captures the dispatch view.
    if (lane == 0 && !Backward && OutRank == 2 && output_block_pair_energies) {
      dispatch_indices[0][rotamer_index] = pose_index;
      dispatch_indices[1][rotamer_index] = rotamer_index;
      dispatch_indices[2][rotamer_index] = rotamer_index;
    }
    if (rotamer_index < 0 || block_rotamer_table_set[block_type_index] < 0)
      return;

    bool const weighted =
        !Backward && score_weights.size(0) >= 3 && !output_block_pair_energies;
    auto const weights = detail::dunbrack_weights<Backward>(
        values,
        score_weights,
        weighted,
        pose_index,
        block_index,
        rotamer_index);
    if (Backward && weights[0] == 0 && weights[1] == 0 && weights[2] == 0)
      return;

    using Dihedral = typename dihedral_angle<Real>::V_dV_T;
    struct Torsion {
      Vec<Int, 4> atoms;
      Dihedral angle;
    };
    auto const local_offset = rot_coord_offset[rotamer_index];
    auto measure = [&](int index, Real fallback) {
      Torsion tor{};
      tor.atoms[0] = -1;
      tor.angle.V = fallback;
      if (index >= block_n_dihedrals[block_type_index]) return tor;
      Vec<Int, 4> atoms;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        auto uaid = block_dih_uaids[block_type_index][index][j];
        atoms[j] = uaid.atom_id >= 0 ? local_offset + uaid.atom_id
                                     : resolve_rotamer_atom_from_uaid(
                                           uaid,
                                           rotamer_index,
                                           block_index,
                                           pose_index,
                                           rot_coord_offset,
                                           first_rot_for_block,
                                           first_rot_block_type,
                                           pose_stack_inter_block_connections,
                                           block_type_atom_downstream_of_conn);
        if (atoms[j] < 0) return tor;
      }
      tor.atoms = atoms;
      auto point = [&](int j) { return rot_coords[atoms[j]]; };
      if constexpr (calc_derivs)
        tor.angle =
            dihedral_angle<Real>::V_dV(point(0), point(1), point(2), point(3));
      else
        tor.angle.V =
            dihedral_angle<Real>::V(point(0), point(1), point(2), point(3));
      return tor;
    };
    auto emit = [&](int term, Torsion const& tor, Real scale) {
      if (tor.atoms[0] < 0 || scale == 0) return;
      auto dst = dV_dx[weighted ? 0 : term];
      auto const& d = tor.angle;
      detail::emit_dunbrack_derivative<D>(dst[tor.atoms[0]], d.dV_dI * scale);
      detail::emit_dunbrack_derivative<D>(dst[tor.atoms[1]], d.dV_dJ * scale);
      detail::emit_dunbrack_derivative<D>(dst[tor.atoms[2]], d.dV_dK * scale);
      detail::emit_dunbrack_derivative<D>(dst[tor.atoms[3]], d.dV_dL * scale);
    };
    // Each backbone owner keeps its own Cartesian Jacobian for the final
    // scatter.
    Real const mirror =
        block_is_mirrored[block_type_index] ? Real(-1) : Real(1);
    int const total_chis = block_n_chi[block_type_index];
    int const n_chi = block_n_rotameric_chi[block_type_index];
    int const semi = block_semirotameric_index[block_type_index];
    Torsion backbone{}, psi{};
    if (lane < 2)
      backbone =
          measure(lane, mirror * Real((lane == 0 ? -60. : 60.) * M_PI / 180.));
    if constexpr (lanes == 1)
      psi = measure(1, mirror * Real(60. * M_PI / 180.));
    Real const angles[2] = {
        detail::from_lane<lanes>(backbone.angle.V, 0),
        lanes == 1 ? psi.angle.V
                   : detail::from_lane<lanes>(backbone.angle.V, 1)};
    Torsion first_chi{};
    Real chi1 = 0, chi2 = 0, chi3 = 0;
    int rot_ind = 0;
    for (int base = 0; base < n_chi; base += lanes) {
      int bin = 0;
      if (base + lane < n_chi) {
        auto const tor = measure(2 + base + lane, Real(0));
        if (base == 0) first_chi = tor;
        Real const chi = tor.angle.V;
        if constexpr (lanes == 1 && !calc_derivs) {
          if (base == 1)
            chi1 = chi;
          else if (base == 2)
            chi2 = chi;
          else if (base == 3)
            chi3 = chi;
        }
        bin = rotamer_bin(chi);
        if constexpr (std::is_same_v<Real, float>) {
          using tmol::portable::math::abs;
          Real const a = abs(chi);
          if (tor.atoms[0] >= 0
              && (a < 1e-5f || abs(a - Real(chi_boundary)) < 1e-5f)) {
            auto point = [&](int j) {
              auto v = rot_coords[tor.atoms[j]];
              return Vec<double, 3>{v[0], v[1], v[2]};
            };
            bin = rotamer_bin(
                dihedral_angle<double>::V(
                    point(0), point(1), point(2), point(3)));
          }
        }
      }
      for (int j = 0; j < lanes && base + j < n_chi; ++j)
        rot_ind = 3 * rot_ind + detail::from_lane<lanes>(bin, j);
    }
    int const table =
        block_rotamer_index_to_table_index[block_type_index] + rot_ind;
    int const rotameric_assignment = rotameric_rotind2tableind[table];
    Vec<Real, 2> prob_grad{}, dev_grad{}, semi_grad{};
    auto add_energy = [=] TMOL_DEVICE_FUNC(int term, Real value) {
      if (!Backward)
        detail::emit_dunbrack_energy<D>(
            values,
            weighted ? 0 : term,
            pose_index,
            block_index,
            rotamer_index,
            output_block_pair_energies,
            value * weights[term]);
    };
    int const table_set = block_rotamer_table_set[block_type_index];
    using Axis = CubicAxis<Real, calc_derivs>;
    auto axis = [&](int dim) {
      return Axis::make(
          angles[dim],
          rotameric_bb_start[table_set][dim],
          rotameric_bb_step[table_set][dim],
          rotameric_bb_periodicity[table_set][dim]);
    };
    auto const bb0 = axis(0), bb1 = axis(1);
    auto sample =
        [&](auto tables, int row, auto const& off0, auto const& off1) {
          Real value, d0, d1;
          eval_cubic_2d(
              tables.data() + row * tables.stride(0),
              off0,
              off1,
              bb0,
              bb1,
              value,
              d0,
              d1);
          return make_tuple(value, Vec<Real, 2>{d0, d1});
        };
    if (lane == 0 && block_rotameric_index[block_type_index] != -1) {
      int row = block_probability_table_offset[block_type_index]
                + rotameric_assignment;
      int64_t off0[4], off1[4];
      bb0.wrapped_offsets(
          rotprob_table_sizes[row][0], rotprob_table_strides[row][0], off0);
      bb1.wrapped_offsets(
          rotprob_table_sizes[row][1], rotprob_table_strides[row][1], off1);
      auto prob = sample(rotameric_neglnprob_tables, row, off0, off1);
      add_energy(0, get<0>(prob));
      if constexpr (calc_derivs) prob_grad = get<1>(prob);
    }
    Real penalty = 0;
    for (int i = lane; i < n_chi; i += lanes) {
      int const row = block_mean_table_offset[block_type_index]
                      + total_chis * rotameric_assignment + i;
      int64_t off0[4], off1[4];
      bb0.wrapped_offsets(
          rotmean_table_sizes[row][0], rotmean_table_strides[row][0], off0);
      bb1.wrapped_offsets(
          rotmean_table_sizes[row][1], rotmean_table_strides[row][1], off1);
      auto mean = sample(rotameric_mean_tables, row, off0, off1);
      auto sdev = sample(rotameric_sdev_tables, row, off0, off1);
      auto tor = first_chi;
      if constexpr (lanes == 1 && !calc_derivs) {
        if (i == 1)
          tor.angle.V = chi1;
        else if (i == 2)
          tor.angle.V = chi2;
        else if (i == 3)
          tor.angle.V = chi3;
        else if (i > 3)
          tor = measure(i + 2, Real(0));
      } else if (i >= lanes)
        tor = measure(i + 2, Real(0));
      auto dev = chi_deviation(
          tor.angle.V, get<0>(mean), get<1>(mean), get<0>(sdev), get<1>(sdev));
      penalty += get<0>(dev);
      if constexpr (calc_derivs) {
        auto const g = get<1>(dev);
        dev_grad[0] += g[0] * weights[1];
        dev_grad[1] += g[1] * weights[1];
        emit(1, tor, g[2] * weights[1]);
      }
    }
    auto sum_chis = [&](Real x) {
      Real sum = x;
      for (int j = 1; j < lanes && j < n_chi; ++j)
        sum += detail::from_lane<lanes>(x, j);
      return detail::from_lane<lanes>(sum, 0);
    };
    if constexpr (!Backward) {
      penalty = sum_chis(penalty);
      if (lane == 0 && penalty != 0) add_energy(1, penalty);
    }
    if (lane == 2 % lanes && semi != -1) {
      auto const tor = measure(total_chis + 1, Real(0));
      auto semi_axis = [&](int dim) {
        return Axis::make(
            dim == 2 ? tor.angle.V : angles[dim],
            semirot_start[semi][dim],
            semirot_step[semi][dim],
            semirot_periodicity[semi][dim]);
      };
      int const row = block_semirotameric_tableset_offset[block_type_index]
                      + semirotameric_rotind2tableind[table];
      auto const s0 = semi_axis(0), s1 = semi_axis(1), s2 = semi_axis(2);
      int64_t off0[4], off1[4], off2[4];
      s0.wrapped_offsets(
          semirot_table_sizes[row][0], semirot_table_strides[row][0], off0);
      s1.wrapped_offsets(
          semirot_table_sizes[row][1], semirot_table_strides[row][1], off1);
      s2.wrapped_offsets(
          semirot_table_sizes[row][2], semirot_table_strides[row][2], off2);
      Real value, d0, d1, d2;
      eval_cubic_3d(
          semirotameric_tables.data() + row * semirotameric_tables.stride(0),
          off0,
          off1,
          off2,
          s0,
          s1,
          s2,
          value,
          d0,
          d1,
          d2);
      add_energy(2, value);
      if constexpr (calc_derivs) {
        semi_grad = {d0, d1};
        emit(2, tor, d2 * weights[2]);
      }
    }
    if constexpr (calc_derivs) {
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        Real p = detail::from_lane<lanes>(prob_grad[d], 0) * weights[0];
        Real v = sum_chis(dev_grad[d]);
        Real s = detail::from_lane<lanes>(semi_grad[d], 2 % lanes) * weights[2];
        if (lane == d % lanes) {
          auto const& tor = lanes == 1 && d == 1 ? psi : backbone;
          if (weighted)
            emit(0, tor, p + v + s);
          else {
            emit(0, tor, p);
            emit(1, tor, v);
            emit(2, tor, s);
          }
        }
      }
    }
  });

  // Specialize score-only kernels so they carry no Cartesian Jacobians.
  auto launch = [&](auto tag, auto lane_tag) {
    constexpr int lanes = decltype(lane_tag)::value;
    using launch_t = std::conditional_t<
        lanes == 4,
        std::conditional_t<
            decltype(tag)::value,
            quartet_deriv_t,
            score_launch_t>,
        std::conditional_t<
            decltype(tag)::value,
            scalar_deriv_t,
            scalar_score_t>>;
    detail::ResidueWork<decltype(func), decltype(tag), decltype(lane_tag)> eval{
        func};
    if constexpr (lanes > 1) {
      constexpr int per_warp = 32 / lanes;
      DeviceDispatch<D>::template foreach_warp_workgroup<launch_t>(
          mgr, count / per_warp + (count % per_warp != 0), eval);
    } else if constexpr (OutRank == 4)
      DeviceDispatch<D>::template forall_grouped<launch_t>(
          mgr, n_poses, max_n_blocks, eval);
    else {
      if constexpr (!Backward && !decltype(tag)::value && D == Device::CPU) {
        if (output_block_pair_energies) {
          DeviceDispatch<D>::template foreach_independent_workgroup<launch_t>(
              mgr, n_rots, eval);
          return;
        }
      }
      DeviceDispatch<D>::template forall<launch_t>(mgr, n_rots, eval);
    }
  };
  auto dispatch = [&](auto tag) {
    // Sparse tables and FP64 geometry saturate earlier with independent
    // residues. Use quartets for latency-limited grids and FP32 derivative
    // work.
    if constexpr (D != Device::CUDA)
      launch(tag, std::integral_constant<int, 1>{});
    else if constexpr (
        std::is_same_v<Real, float> && (OutRank == 4 || decltype(tag)::value))
      launch(tag, std::integral_constant<int, 4>{});
    else if (count < 4096)
      launch(tag, std::integral_constant<int, 4>{});
    else
      launch(tag, std::integral_constant<int, 1>{});
  };
  if constexpr (Backward)
    dispatch(std::true_type{});
  else if (accumulate_derivs)
    dispatch(std::true_type{});
  else
    dispatch(std::false_type{});
}

}  // namespace tmol::score::dunbrack::potentials
