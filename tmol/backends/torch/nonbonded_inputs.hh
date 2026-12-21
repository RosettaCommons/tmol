#pragma once

#include <tmol/native_scores.hh>

#include <cstddef>
#include <cstdint>
#include <vector>

#include <tmol/backends/torch/torch_common.hh>
#include <tmol/kernels/nonbonded_tables.hh>
#include <tmol/score/common/tview_binder.hh>
#include <tmol/score/elec/potentials/params.hh>
#include <tmol/score/hbond/potentials/hbond_ctx_tensor.hh>
#include <tmol/score/hbond/potentials/params.hh>
#include <tmol/score/ljlk/potentials/params.hh>
#include <tmol/score/lk_ball/potentials/lk_ball.hh>
#include <tmol/score/lk_ball/potentials/lk_ball_ctx.hh>
#include <tmol/score/lk_ball/potentials/params.hh>

namespace tmol::torch_bridge {

// This tag is internal. Serialized Torch calls keep the registered operator
// name.
enum class WaterScore {
#define TMOL_WATER_TAG(name, type) name,
  TMOL_WATER_PAIR_SCORES(TMOL_WATER_TAG)
#undef TMOL_WATER_TAG
};

namespace detail {

// The pose operators have 11 leading tensors. Rotamer operators also
// include the block neighbors at index 11 before the term-specific inputs.
template <int OutRank>
constexpr std::size_t term_offset = OutRank == 4 ? 11 : 12;

template <typename Ctx>
void bind_pair_inputs(
    Ctx& c,
    const Tensor& rot_coords,
    const std::vector<Tensor>& a,
    std::size_t near_blocks) {
  c.rot_coords = TCAST(rot_coords);
  c.rot_coord_offset = TCAST(a[0]);
  c.block_ind_for_rot = TCAST(a[4]);
  c.block_type_ind_for_rot = TCAST(a[6]);
  c.pose_stack_near_blocks = TCAST(a[near_blocks]);
  c.pose_stack_inter_block_bondsep = TCAST(a[near_blocks + 1]);
  c.block_type_n_atoms = TCAST(a[near_blocks + 2]);
  c.rot_offset_for_block = TCAST(a[10]);
  c.max_n_blocks = int32_t(a[2].size(1));
}

template <Device D, typename Real, int OutRank>
auto bind_fused_pair(const Tensor& rot_coords, const std::vector<Tensor>& a) {
  kernels::FusedPairContext<D, Real> c{};
  constexpr auto o = term_offset<OutRank>;
  bind_pair_inputs(c, rot_coords, a, o);
  kernels::bind_fused_tables<D, Real>(c, TorchViews<D>{a, o + 3});
  return c;
}

template <
    bool Charged,
    Device D,
    typename Real,
    int OutRank,
    typename GradReal = Real>
auto bind_atom_pair(const Tensor& rot_coords, const std::vector<Tensor>& a) {
  kernels::AtomPairContext<Charged, D, Real, OutRank, GradReal> c{};
  constexpr auto o = term_offset<OutRank>;
  bind_pair_inputs(c, rot_coords, a, o);
  if constexpr (!Charged) {
    c.first_rot_block_type = TCAST(a[3]);
    c.pose_ind_for_rot = TCAST(a[5]);
  }
  kernels::bind_radial_tables<Charged>(c, TorchViews<D>{a, o + 3});
  return c;
}

template <
    Device D,
    typename Real,
    int OutRank,
    int DispRank,
    int DerivRank,
    typename EnergyReal = Real,
    typename GradReal = Real>
auto bind_hbond_ctx(const Tensor& rot_coords, const std::vector<Tensor>& a) {
  score::hbond::potentials::HBondCtx<
      Real,
      int32_t,
      D,
      OutRank,
      DispRank,
      DerivRank,
      EnergyReal,
      GradReal>
      c{};
  constexpr auto o = term_offset<OutRank>;
  bind_pair_inputs(c, rot_coords, a, o);
  c.block_type_n_interblock_bonds = TCAST(a[o + 3]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[o + 4]);
  kernels::bind_hbond_tables<D, Real>(c, TorchViews<D>{a, o + 5});
  return c;
}

template <
    Device D,
    typename Real,
    int OutRank,
    typename Accum = Real,
    typename EnergyReal = Real>
auto bind_lk_ball_ctx(
    const Tensor& rot_coords,
    const Tensor& water_coords,
    const std::vector<Tensor>& a) {
  score::lk_ball::potentials::LKBallCtxT<
      score::common::TViewBinder<D>::template View,
      Real,
      int32_t,
      OutRank,
      Accum,
      EnergyReal>
      c{};
  constexpr auto o = term_offset<OutRank>;
  bind_pair_inputs(c, rot_coords, a, o + 1);
  c.water_coords = TCAST(water_coords);
  c.pose_stack_inter_residue_connections = TCAST(a[o]);
  c.block_type_n_interblock_bonds = TCAST(a[o + 4]);
  c.block_type_atoms_forming_chemical_bonds = TCAST(a[o + 5]);
  kernels::bind_lk_ball_tables<Real>(c, TorchViews<D>{a, o + 6});
  return c;
}

}  // namespace detail
}  // namespace tmol::torch_bridge
