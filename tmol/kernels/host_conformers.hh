#pragma once

#include <tmol/kernels/pack_kin_io_opt.hh>

namespace tmol::kernels {

// Borrow host arguments for the same shape-checked kernels used by adapters.
template <>
struct HostDecode<TensorRef> {
  static TensorRef get(HostArguments& args) {
    auto& a = args.array();
    constexpr DType types[] = {
        DType::I32, DType::Bool, DType::F32, DType::F64, DType::I64, DType::I8};
    TensorRef ref{
        const_cast<void*>(a.data),
        {},
        uint8_t(a.rank),
        types[a.scalar_type - 1]};
    std::copy_n(a.shape, a.rank, ref.shape);
    check(
        reinterpret_cast<uintptr_t>(a.data) % dtype_bytes(ref.dtype) == 0,
        "misaligned host tensor");
    return ref;
  }
};

// One Dunbrack sampler. The layout, including any input-only residues, is
// prepared by the same host planner as the framework-backed rotamer sets.
template <typename Real>
auto host_conformer_coords(
    ContextManager&,
    CpuView<kinematics::KinDofs<Real>> ideal,
    CpuView<int32_t> ideal_indices,
    TensorRef source_dofs,
    TensorRef source_types,
    TensorRef source_offsets,
    TensorRef target_types,
    TensorRef target_offsets,
    TensorRef source_fp,
    TensorRef source_atoms,
    TensorRef target_atoms,
    TensorRef kin_index,
    TensorRef ring_corrections,
    TensorRef chi_atoms,
    TensorRef types,
    TensorRef offsets,
    TensorRef selected,
    TensorRef atoms,
    TensorRef chi,
    TensorRef forest,
    TensorRef nodes,
    TensorRef scans,
    CpuView<int32_t, 2> gens) {
  using namespace kinematics;
  constexpr auto D = Device::CPU;
  constexpr auto dtype = ElemSpec<Real>::dtype;
  int64_t n = ideal_indices.size(0) + 1;
  check(n <= INT32_MAX && gens.size(1) == 2, "invalid conformer layout");
  auto dofs = Host1D<KinDofs<Real>>::empty(n);
  dofs.view[0].setZero();
  for (int i = 1; i < n; ++i) {
    auto index = ideal_indices[i - 1];
    check(index >= 0 && index < ideal.size(0), "ideal DOF index out of bounds");
    dofs.view[i] = ideal[index];
  }
  TensorRef d{dofs.view.data(), {n, 9}, 2, dtype};
  TensorRef copy[] = {
      d,
      source_dofs,
      source_types,
      source_offsets,
      target_types,
      target_offsets,
      source_fp,
      source_atoms,
      target_atoms,
      kin_index};
  CopyConformerDofsKernel::run<KernelOps, D, Real>(
      {{copy, std::size(copy)}, d}, 0);
  TensorRef assign[] = {
      d, chi, types, offsets, selected, atoms, kin_index, ring_corrections};
  AssignConformerChiKernel::run<KernelOps, D, Real>(
      {{assign, std::size(assign)}, d});

  auto transforms = Host1D<KinTransform<Real>>::empty(n);
  auto kin = Host1D<KinCoord<Real>>::empty(n);
  auto coords = Host1D<KinCoord<Real>>::empty(n - 1);
  TensorRef forward[] = {d, forest, nodes, scans};
  TensorRef out[] = {
      {transforms.view.data(), {n, 16}, 2, dtype},
      {nullptr, {0}, 1, DType::U8}};
  TensorRef xyz{kin.view.data(), {n, 3}, 2, dtype};
  auto rebuild = [&] {
    execute_kinematic_scan<D, Real, false>(
        {forward, std::size(forward)},
        xyz,
        {out, std::size(out)},
        gens.data(),
        gens.size(0) * 2);
    auto ids = ref_view<int32_t, 2, D>(forest);
    for (int i = 1; i < n; ++i) {
      auto id = ids[i][0];
      check(id >= 0 && id < n - 1, "conformer coordinate index out of bounds");
      coords.view[id] = kin.view[i];
    }
  };
  // The correction measures torsions on trial coordinates. Reuse both
  // kinematic work buffers when rebuilding the corrected conformations.
  rebuild();
  TensorRef trial{coords.view.data(), {n - 1, 3}, 2, dtype};
  TensorRef correct[] = {
      d, chi, trial, types, offsets, selected, atoms, chi_atoms, kin_index};
  CorrectConformerChiKernel::run<KernelOps, D, Real>(
      {{correct, std::size(correct)}, d});
  rebuild();
  return coords;
}

}  // namespace tmol::kernels
