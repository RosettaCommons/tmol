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
  LAUNCH_BOX_128_OCC_AS(quartet_score_t, 5);
  LAUNCH_BOX_32_OCC_AS(scalar_deriv_t, (sizeof(Real) == 4 ? 16 : 0));
  LAUNCH_BOX_32_OCC_AS(scalar_score_t, (sizeof(Real) == 4 ? 24 : 0));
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
    } else if (D == Device::CUDA && n_poses >= 2) {
      // Spread each warp's atomic adds across poses. Corresponding residues
      // also share residue type and library coefficients in batched conformers.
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
    if (Backward && weights[0] == Real(0) && weights[1] == Real(0)
        && weights[2] == Real(0))
      return;

    auto const local_offset = rot_coord_offset[rotamer_index];
    int const n_dihedrals = block_n_dihedrals[block_type_index];
    auto resolve_atoms = [&](int index, Int& a0, Int& a1, Int& a2, Int& a3) {
      if (index >= n_dihedrals) return false;
      auto resolve_one = [&](int j) -> Int {
        auto const uaid = block_dih_uaids[block_type_index][index][j];
        return uaid.atom_id >= 0 ? local_offset + uaid.atom_id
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
      };
      a0 = resolve_one(0);
      if (a0 < 0) return false;
      a1 = resolve_one(1);
      if (a1 < 0) return false;
      a2 = resolve_one(2);
      if (a2 < 0) return false;
      a3 = resolve_one(3);
      return a3 >= 0;
    };
    auto measure_angle = [&](int index, Real fallback) -> Real {
      Int a0, a1, a2, a3;
      if (!resolve_atoms(index, a0, a1, a2, a3)) return fallback;
      return dihedral_angle<Real>::V(
          rot_coords[a0], rot_coords[a1], rot_coords[a2], rot_coords[a3]);
    };
    auto emit_dihedral = [&](int term, int index, Real scale) {
      if (scale == Real(0)) return;
      Int a0, a1, a2, a3;
      if (!resolve_atoms(index, a0, a1, a2, a3)) return;
      auto dst = dV_dx[weighted ? 0 : term];
      dihedral_grad_emit<Real>(
          rot_coords[a0],
          rot_coords[a1],
          rot_coords[a2],
          rot_coords[a3],
          scale,
          [&](int slot, Vec<Real, 3> const& g) {
            Int const atom =
                slot == 0 ? a0 : (slot == 1 ? a1 : (slot == 2 ? a2 : a3));
            detail::emit_dunbrack_derivative<D>(dst[atom], g);
          });
    };

    Real const mirror =
        block_is_mirrored[block_type_index] ? Real(-1) : Real(1);
    int const total_chis = block_n_chi[block_type_index];
    int const n_chi = block_n_rotameric_chi[block_type_index];
    int const semi = block_semirotameric_index[block_type_index];

    constexpr Real deg60 = Real(60.0 * M_PI / 180.0);
    Real phi = Real(0), psi = Real(0);
    if constexpr (lanes == 4) {
      Real bb_val = Real(0);
      if (lane < 2)
        bb_val = measure_angle(lane, mirror * (lane == 0 ? -deg60 : deg60));
      phi = detail::from_lane<lanes>(bb_val, 0);
      psi = detail::from_lane<lanes>(bb_val, 1);
    } else {
      phi = measure_angle(0, -mirror * deg60);
      psi = measure_angle(1, mirror * deg60);
    }

    Real chi0 = Real(0), chi1 = Real(0), chi2 = Real(0), chi3 = Real(0);
    int rot_ind = 0;
    for (int base = 0; base < n_chi; base += lanes) {
      int bin = 0;
      if (base + lane < n_chi) {
        Int a0, a1, a2, a3;
        bool const valid = resolve_atoms(2 + base + lane, a0, a1, a2, a3);
        Real const chi = valid ? dihedral_angle<Real>::V(
                                     rot_coords[a0],
                                     rot_coords[a1],
                                     rot_coords[a2],
                                     rot_coords[a3])
                               : Real(0);
        if constexpr (lanes == 4) {
          if (base == 0) chi0 = chi;
        } else {
          if (base == 0)
            chi0 = chi;
          else if (base == 1)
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
          if (valid && (a < 1e-5f || abs(a - Real(chi_boundary)) < 1e-5f)) {
            auto point = [&](Int atom) {
              auto v = rot_coords[atom];
              return Vec<double, 3>{v[0], v[1], v[2]};
            };
            bin = rotamer_bin(
                dihedral_angle<double>::V(
                    point(a0), point(a1), point(a2), point(a3)));
          }
        }
      }
      for (int j = 0; j < lanes && base + j < n_chi; ++j)
        rot_ind = 3 * rot_ind + detail::from_lane<lanes>(bin, j);
    }

    int const table =
        block_rotamer_index_to_table_index[block_type_index] + rot_ind;
    int const rotameric_assignment = rotameric_rotind2tableind[table];
    Real prob_g0 = Real(0), prob_g1 = Real(0);
    Real dev_g0 = Real(0), dev_g1 = Real(0);
    Real semi_g0 = Real(0), semi_g1 = Real(0);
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

    auto sum_chis = [&](Real x) {
      Real sum = x;
      for (int j = 1; j < lanes && j < n_chi; ++j)
        sum += detail::from_lane<lanes>(x, j);
      return detail::from_lane<lanes>(sum, 0);
    };

    int const table_set = block_rotamer_table_set[block_type_index];
    using Axis = CubicAxis<Real, calc_derivs>;
    {
      auto const bb0 = Axis::make(
          phi,
          rotameric_bb_start[table_set][0],
          rotameric_bb_step[table_set][0],
          rotameric_bb_periodicity[table_set][0]);
      auto const bb1 = Axis::make(
          psi,
          rotameric_bb_start[table_set][1],
          rotameric_bb_step[table_set][1],
          rotameric_bb_periodicity[table_set][1]);

      if (lane == 0 && block_rotameric_index[block_type_index] != -1) {
        int const row = block_probability_table_offset[block_type_index]
                        + rotameric_assignment;
        Real val, d0, d1;
        eval_cubic_2d(
            rotameric_neglnprob_tables.data()
                + row * rotameric_neglnprob_tables.stride(0),
            rotprob_table_sizes[row][0],
            rotprob_table_strides[row][0],
            rotprob_table_sizes[row][1],
            rotprob_table_strides[row][1],
            bb0,
            bb1,
            val,
            d0,
            d1);
        add_energy(0, val);
        if constexpr (calc_derivs) {
          prob_g0 = d0;
          prob_g1 = d1;
        }
      }

      Real penalty = Real(0);
      for (int i = lane; i < n_chi; i += lanes) {
        int const row = block_mean_table_offset[block_type_index]
                        + total_chis * rotameric_assignment + i;
        auto const s0 = rotmean_table_sizes[row][0];
        auto const st0 = rotmean_table_strides[row][0];
        auto const s1 = rotmean_table_sizes[row][1];
        auto const st1 = rotmean_table_strides[row][1];
        Real mean_v, mean_d0, mean_d1;
        eval_cubic_2d(
            rotameric_mean_tables.data()
                + row * rotameric_mean_tables.stride(0),
            s0,
            st0,
            s1,
            st1,
            bb0,
            bb1,
            mean_v,
            mean_d0,
            mean_d1);
        Real sdev_v, sdev_d0, sdev_d1;
        eval_cubic_2d(
            rotameric_sdev_tables.data()
                + row * rotameric_sdev_tables.stride(0),
            s0,
            st0,
            s1,
            st1,
            bb0,
            bb1,
            sdev_v,
            sdev_d0,
            sdev_d1);
        Real chi;
        if constexpr (lanes == 4) {
          chi = i < 4 ? chi0 : measure_angle(i + 2, Real(0));
        } else {
          chi = i == 0   ? chi0
                : i == 1 ? chi1
                : i == 2 ? chi2
                : i == 3 ? chi3
                         : measure_angle(i + 2, Real(0));
        }
        auto const dev = chi_deviation(
            chi,
            mean_v,
            Vec<Real, 2>{mean_d0, mean_d1},
            sdev_v,
            Vec<Real, 2>{sdev_d0, sdev_d1});
        penalty += get<0>(dev);
        if constexpr (calc_derivs) {
          auto const g = get<1>(dev);
          dev_g0 += g[0] * weights[1];
          dev_g1 += g[1] * weights[1];
          emit_dihedral(1, i + 2, g[2] * weights[1]);
        }
      }
      if constexpr (!Backward) {
        penalty = sum_chis(penalty);
        if (lane == 0 && penalty != Real(0)) add_energy(1, penalty);
      }
    }

    if (lane == (2 % lanes) && semi != -1) {
      Real const semi_chi = measure_angle(total_chis + 1, Real(0));
      int const row = block_semirotameric_tableset_offset[block_type_index]
                      + semirotameric_rotind2tableind[table];
      auto const s0 = Axis::make(
          phi,
          semirot_start[semi][0],
          semirot_step[semi][0],
          semirot_periodicity[semi][0]);
      auto const s1 = Axis::make(
          psi,
          semirot_start[semi][1],
          semirot_step[semi][1],
          semirot_periodicity[semi][1]);
      auto const s2 = Axis::make(
          semi_chi,
          semirot_start[semi][2],
          semirot_step[semi][2],
          semirot_periodicity[semi][2]);
      Real value, d0, d1, d2;
      eval_cubic_3d(
          semirotameric_tables.data() + row * semirotameric_tables.stride(0),
          semirot_table_sizes[row][0],
          semirot_table_strides[row][0],
          semirot_table_sizes[row][1],
          semirot_table_strides[row][1],
          semirot_table_sizes[row][2],
          semirot_table_strides[row][2],
          s0,
          s1,
          s2,
          value,
          d0,
          d1,
          d2);
      add_energy(2, value);
      if constexpr (calc_derivs) {
        semi_g0 = d0;
        semi_g1 = d1;
        emit_dihedral(2, total_chis + 1, d2 * weights[2]);
      }
    }

    if constexpr (calc_derivs) {
      auto emit_bb = [&](int dim, Real p, Real v, Real s) {
        if (weighted) {
          emit_dihedral(0, dim, p + v + s);
          return;
        }
        if (p == Real(0) && v == Real(0) && s == Real(0)) return;
        Int a0, a1, a2, a3;
        if (!resolve_atoms(dim, a0, a1, a2, a3)) return;
        dihedral_grad_emit<Real>(
            rot_coords[a0],
            rot_coords[a1],
            rot_coords[a2],
            rot_coords[a3],
            Real(1),
            [&](int slot, Vec<Real, 3> const& g) {
              Int const atom =
                  slot == 0 ? a0 : (slot == 1 ? a1 : (slot == 2 ? a2 : a3));
              if (p != Real(0))
                detail::emit_dunbrack_derivative<D>(dV_dx[0][atom], g * p);
              if (v != Real(0))
                detail::emit_dunbrack_derivative<D>(dV_dx[1][atom], g * v);
              if (s != Real(0))
                detail::emit_dunbrack_derivative<D>(dV_dx[2][atom], g * s);
            });
      };
      Real const p0 = detail::from_lane<lanes>(prob_g0, 0) * weights[0];
      Real const v0 = sum_chis(dev_g0);
      Real const s0 = detail::from_lane<lanes>(semi_g0, 2 % lanes) * weights[2];
      Real const p1 = detail::from_lane<lanes>(prob_g1, 0) * weights[0];
      Real const v1 = sum_chis(dev_g1);
      Real const s1 = detail::from_lane<lanes>(semi_g1, 2 % lanes) * weights[2];
      if (lane == 0) emit_bb(0, p0, v0, s0);
      if (lane == (1 % lanes)) emit_bb(1, p1, v1, s1);
    }
  });

  // Specialize score-only kernels so they carry no Cartesian Jacobians.
  auto launch = [&](auto tag) {
    constexpr int lanes =
        (D == Device::CUDA && std::is_same_v<Real, float>) ? 4 : 1;
    using lane_t = std::integral_constant<int, lanes>;
    using launch_t = std::conditional_t<
        lanes == 4,
        std::conditional_t<
            decltype(tag)::value,
            quartet_deriv_t,
            quartet_score_t>,
        std::conditional_t<
            decltype(tag)::value,
            scalar_deriv_t,
            scalar_score_t>>;
    detail::ResidueWork<decltype(func), decltype(tag), lane_t> eval{func};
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
  if constexpr (Backward)
    launch(std::true_type{});
  else if (accumulate_derivs)
    launch(std::true_type{});
  else
    launch(std::false_type{});
}

}  // namespace tmol::score::dunbrack::potentials
