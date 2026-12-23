#pragma once

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

#include <tmol/kernels/ops.hh>
#include <tmol/kernels/tensor_ref.hh>
#include <tmol/score/backbone_torsion/potentials/backbone_rotamer_kernels.hh>
#include <tmol/score/common/connected_rotamer_dispatch.hh>
#include <tmol/score/common/counting.hh>
#include <tmol/score/common/load_balance_core.hh>
#include <tmol/score/constraint/potentials/constraint_topology.hh>

namespace tmol::kernels {

namespace detail {
template <typename Int, Device D>
void check_rotamer_groups(
    TView<Int, 2, D> groups, int64_t poses, int64_t blocks) {
  check(
      groups.size(0) == 0
          || (groups.size(0) == poses && groups.size(1) == blocks),
      "lockstep groups must match the block layout");
}
}  // namespace detail

// Accumulate the total in int64 and check it before allocating any output.
template <Device D, size_t Rank>
int scan_counts(
    ContextManager& mgr,
    TView<int64_t, Rank, D> counts,
    TView<int64_t, Rank, D> offsets,
    int cells,
    const char* label) {
  auto total = KernelOps<D>::template scan_and_return_total<
      portable::scan_type::exclusive>(
      mgr, counts.data(), offsets.data(), cells, portable::plus_t<int64_t>());
  return score::common::checked_dispatch_size(total, label);
}

// The owner of a sparse row is the cell that generated it. Empty cells
// contribute no rows. The caller chooses the backend's owning buffer type.
template <class Owners, Device D, size_t Rank>
auto expand_counts(
    ContextManager& mgr,
    TView<int64_t, Rank, D> counts,
    TView<int64_t, Rank, D> offsets,
    int cells,
    const char* label) {
  int total = scan_counts(mgr, counts, offsets, cells, label);
  if constexpr (D == Device::CUDA)
    score::common::checked_load_balance_extent(
        total, cells, KernelOps<D>::load_balance_spacing());
  auto owners = Owners::empty({total});
  if (total)
    KernelOps<D>::load_balance_into(
        mgr, total, offsets.data(), cells, owners.view.data());
  return std::make_tuple(total, std::move(owners));
}

// Each valid rotamer owns one cell per connection and a final diagonal
// cell. Emit owners[nnz] and (pose, left, right) indices[3, nnz] in that order.
template <Device D, template <typename, size_t, Device> class Pack>
auto connected_rotamer_dispatch(ContextManager& mgr, Views<D> in) {
  using I = int32_t;
  auto blocks = in.template v<I, 1>(0, {-1});
  int64_t n = blocks.size(0);
  auto poses = in.template v<I, 1>(1, {n});
  auto types = in.template v<I, 1>(2, {n});
  auto counts = in.template v<I, 2>(3, {-1, -1});
  int64_t p = counts.size(0), b = counts.size(1);
  auto groups = in.template v<I, 2>(4, {-1, -1});
  detail::check_rotamer_groups(groups, p, b);
  auto conns = in.template v<Vec<I, 2>, 3>(5, {p, b, -1});
  auto first = in.template v<I, 2>(6, {p, b});
  int cells = score::common::checked_dispatch_product(
      n, conns.size(2) + 1, "bonded rotamer count dispatch");
  auto widths = Pack<int64_t, 1, D>::zeros({cells});
  auto offsets = Pack<int64_t, 1, D>::empty({cells});
  if (cells)
    score::common::connected_rotamer_count_native<KernelOps, D, float, I>(
        mgr, blocks, poses, types, counts, groups, conns, widths.view);
  auto [total, owners] = expand_counts<Pack<I, 1, D>>(
      mgr, widths.view, offsets.view, cells, "bonded rotamer output dispatch");
  auto indices = Pack<I, 2, D>::empty({3, total});
  if (total)
    score::common::connected_rotamer_fill_native<KernelOps, D, float, I>(
        mgr,
        first,
        blocks,
        poses,
        groups,
        conns,
        offsets.view,
        owners.view,
        indices.view);
  return std::make_tuple(std::move(owners), std::move(indices));
}

// Each block owns the pairs across its upper polymer connection. The
// backbone kernel handles closure bonds and matching lockstep rotamers.
template <Device D, template <typename, size_t, Device> class Pack>
auto backbone_rotamer_dispatch(
    ContextManager& mgr,
    TView<int32_t, 2, D> counts,
    TView<int32_t, 2, D> types,
    TView<Vec<int32_t, 2>, 3, D> conns,
    TView<int32_t, 1, D> upper,
    TView<int32_t, 2, D> first,
    TView<int32_t, 2, D> groups) {
  using namespace score::backbone_torsion::potentials;
  using I = int32_t;
  int64_t p = counts.size(0), b = counts.size(1);
  check(
      types.size(0) == p && types.size(1) == b && conns.size(0) == p
          && conns.size(1) == b && first.size(0) == p && first.size(1) == b,
      "backbone rotamer inputs must match the block layout");
  detail::check_rotamer_groups(groups, p, b);
  int cells = score::common::checked_dispatch_product(
      p, b, "backbone-torsion count dispatch");
  auto widths = Pack<int64_t, 2, D>::zeros({p, b});
  auto offsets = Pack<int64_t, 2, D>::empty({p, b});
  if (cells)
    backbone_rotamer_count_native<KernelOps, D, float, I>(
        mgr, counts, types, conns, upper, widths.view, groups);
  auto [total, owners] = expand_counts<Pack<I, 1, D>>(
      mgr,
      widths.view,
      offsets.view,
      cells,
      "backbone-torsion output dispatch");
  auto indices = Pack<I, 2, D>::empty({3, total});
  if (total)
    backbone_rotamer_fill_native<KernelOps, D, float, I>(
        mgr,
        first,
        counts,
        types,
        conns,
        upper,
        offsets.view,
        owners.view,
        indices.view,
        groups);
  return std::make_tuple(std::move(owners), std::move(indices));
}

// Both frontends pass the same six topology tensors. The optional seventh
// identifies blocks whose conformers must move together.
template <typename Int, Device D>
auto bind_constraint_topology(Views<D> in) {
  auto atoms = in.template v<Vec<Int, 3>, 2>(0, {-1, 4});
  auto counts = in.template v<Int, 2>(4, {-1, -1});
  int64_t n = atoms.size(0), p = counts.size(0), b = counts.size(1);
  TView<Int, 2, D> groups{};
  if (in.size() == 7) {
    groups = in.template v<Int, 2>(6, {-1, -1});
    detail::check_rotamer_groups(groups, p, b);
  }
  return score::constraint::potentials::ConstraintCandidateTopology<Int, D>{
      atoms,
      in(1, {n}),
      in(3, {-1}),
      in(2, {n}),
      counts,
      in(5, {p, b}),
      groups};
}

// Two-body rows precede one-body rows. Keep the source row for gathering
// live callback parameters, even when several rows share a rotamer pair.
template <
    template <typename, size_t, Device> class Pack,
    typename Index,
    typename Int,
    Device D>
auto constraint_rotamer_dispatch(
    ContextManager& mgr,
    score::constraint::potentials::ConstraintCandidateTopology<Int, D> ctx) {
  using namespace score::constraint::potentials;
  int cells = score::common::checked_dispatch_product(
      ctx.atoms.size(0), 2, "constraint count dispatch");
  auto counts = Pack<int64_t, 1, D>::empty({cells});
  auto offsets = Pack<int64_t, 1, D>::empty({cells});
  if (cells)
    constraint_candidate_count_native<KernelOps, D>(mgr, ctx, counts.view);
  auto [total, owners] = expand_counts<Pack<Int, 1, D>>(
      mgr, counts.view, offsets.view, cells, "expanded constraint rows");
  auto sources = Pack<Int, 1, D>::empty({total});
  auto atoms = Pack<Vec<Int, 4>, 1, D>::empty({total});
  auto indices = Pack<Vec<Index, 3>, 1, D>::empty({total});
  if (total)
    constraint_candidate_fill_native<KernelOps, D>(
        mgr,
        ctx,
        true,
        offsets.view,
        owners.view,
        sources.view,
        atoms.view,
        indices.view);
  return std::make_tuple(
      std::move(owners),
      std::move(sources),
      std::move(atoms),
      std::move(indices));
}

}  // namespace tmol::kernels
