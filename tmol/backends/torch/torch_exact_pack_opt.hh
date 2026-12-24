// Exact-math Torch packing, L-BFGS, Armijo, IO, and leaf-atom dispatch.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include <tmol/backends/torch/torch_exact_common.hh>
#ifdef __CUDACC__
#include <tmol/pack/compiled/cuda_annealer.cuh>
#else
#include <tmol/pack/compiled/annealer_cpu_funnel.hh>
#endif

#include <tmol/kernels/lbfgs_armijo.hh>
#include <tmol/kernels/pack_ig.hh>
#include <tmol/kernels/pack_kin_io_opt.hh>

namespace tmol::torch_bridge {

template <Device D>
std::vector<Tensor> armijo_typed(
    int64_t op, const std::vector<Tensor>& args_in, double f0, double f1) {
  auto a = contig_vec(args_in);
  int64_t const n = a[1].size(0);
  auto opts = a[1].options();
  auto bopts = opts.dtype(tmol::native::ScalarType::Bool);
  TORCH_CHECK(op >= 0 && op <= 4, "invalid armijo op");
  std::vector<Tensor> outs{tmol::native::empty({n}, opts)};
  if (op == 1 || op == 3) {
    auto index = op == 1 ? tmol::native::ScalarType::Long : a[0].scalar_type();
    outs.push_back(tmol::native::empty({n}, opts));
    outs.push_back(tmol::native::empty({n}, opts.dtype(index)));
    outs.push_back(tmol::native::empty({n}, bopts));
  }
  if (op == 3 || op == 4) outs.push_back(tmol::native::empty({n}, bopts));
  std::array<TensorRef, 8> inputs;
  std::array<TensorRef, 5> outputs;
  kernels::ArmijoStage::run<KernelOps, D>(
      {stage_refs(a, inputs), stage_refs(outs, outputs), op}, f0, f1);
  return outs;
}

template <Device D>
Tensor leaf_atoms_typed(bool backward, const std::vector<Tensor>& args_in) {
  auto a = contig_vec(args_in);
  // Zero output on forward too so padded pose atoms stay finite zeros.
  Tensor out = tmol::native::zeros(a[0].sizes(), a[0].options());
  std::array<TensorRef, 15> inputs;
  TensorRef output = to_ref(out);
  kernels::LeafAtomStage::run<KernelOps, D>(
      {stage_refs(a, inputs), {&output, 1}, backward});
  return out;
}

template <Device D>
std::vector<Tensor> io_stage(
    int64_t op,
    const std::vector<Tensor>& args,
    double tolerance,
    int64_t mode) {
  auto a = contig_vec(args);
  std::array<TensorRef, 16> inputs;
  std::array<TensorRef, 3> outputs;
  std::vector<Tensor> out;
  if (op == 0) {
    TORCH_CHECK(a.size() == 7, "invalid histidine inputs");
    auto indices = a[0].options().dtype(tmol::native::ScalarType::Long);
    out = {
        tmol::native::empty(a[2].sizes(), a[2].options()),
        tmol::native::empty(a[5].sizes(), indices),
        tmol::native::zeros(a[2].sizes(), indices)};
    kernels::HistidineStage::run<KernelOps, D>(
        {stage_refs(a, inputs), stage_refs(out, outputs)});
    return out;
  }
  if (op == 1) {
    TORCH_CHECK(
        a.size() >= 13 && mode >= 0 && mode <= 2,
        "invalid hydrogen completion inputs");
    out.push_back(tmol::native::empty(a[0].sizes(), a[0].options()));
    if (mode >= 1)
      out.push_back(tmol::native::empty(a[10].sizes(), a[10].options()));
    if (mode == 2)
      out.push_back(tmol::native::empty(a[0].sizes(), a[0].options()));
  } else {
    TORCH_CHECK(op == 2 && a.size() == 5, "invalid hydrogen input stage");
    mode = 3;
    out.push_back(tmol::native::empty(a[2].sizes(), a[2].options()));
  }
  kernels::StageCtx stage{
      stage_refs(a, inputs), stage_refs(out, outputs), mode};
  std::memcpy(&stage.extent, &tolerance, sizeof(tolerance));
  if (a[1].scalar_type() == tmol::native::ScalarType::Long)
    kernels::HydrogenStage::run<KernelOps, D, int64_t>(stage);
  else
    kernels::HydrogenStage::run<KernelOps, D>(stage);
  return out;
}

template <Device D, typename Real>
inline std::vector<Tensor> pack_build_ig_typed(
    int64_t bump_check,
    int64_t chunk_size_in,
    int64_t n_unique_entries,
    const std::vector<Tensor>& a) {
  auto& mgr = shared_ctx_mgr();
  using Int = int64_t;
  // Preserve native precision for bump-checked tables. Otherwise sum CUDA
  // duplicates in double and round once, without widening the input table.
  auto [ret, graph, bg_tp, e1_tp, e2_tp] =
      kernels::build_complete_ig<D, Real, Int, TorchPack>(
          mgr,
          TorchViews<D>{a},
          int(chunk_size_in),
          bump_check,
          n_unique_entries,
          /*wide_cuda=*/!bump_check,
          /*validate_entries=*/false);
  int const n_poses = int(ret.rotamer_pose_counts.view.size(0));
  int64_t const max_bc_pose = n_poses == 1
                                  ? ret.n_kept_rotamers
                                  : int64_t(
                                        KernelOps<D>::reduce(
                                            mgr,
                                            ret.rotamer_pose_counts.view.data(),
                                            n_poses,
                                            tmol::portable::maximum_t<Int>()));
  auto max_bc_tp = TPack<int64_t, 1, Device::CPU>::full({1}, max_bc_pose);

  return {
      max_bc_tp.tensor,
      ret.block_pose_counts.tensor,
      ret.rotamer_pose_counts.tensor,
      ret.rotamer_pose_offsets.tensor,
      ret.block_rotamer_counts.tensor,
      ret.block_rotamer_offsets.tensor,
      ret.block_for_rotamer.tensor,
      ret.fixed.tensor,
      ret.inverse_rotamers.tensor,
      bg_tp.tensor,
      e1_tp.tensor,
      graph.nb_row_off.tensor,
      graph.nb_blks.tensor,
      graph.nb_ch_off.tensor,
      graph.ch_off.tensor,
      e2_tp.tensor};
}

template <Device D, typename Real>
inline std::vector<Tensor> pack_stream_ig_typed(
    int64_t op, int64_t chunk_size_in, const std::vector<Tensor>& a) {
  auto& mgr = shared_ctx_mgr();
  using Int = int64_t;
  using namespace pack::compiled;
  TorchViews<D> in{a};
  int const cs = int(chunk_size_in);
  LAUNCH_BOX_128;
  if (op == 0) {
    TView<Int, 2, D> nr = TCAST(a[0]);
    TView<Int, 2, D> nrm = TCAST(a[1]);
    int p = int(nr.size(0)), b = int(nr.size(1)), m = int(nrm.size(1));
    auto adj = TPack<int32_t, 3, D>::zeros({p, m, (m + 31) / 32});
    auto o2m = TPack<int64_t, 2, D>::full({p, b}, -1);
    launch_ig_initialize_pose<KernelOps, D>(mgr, nr, o2m.view);
    return {adj.tensor, o2m.tensor};
  }
  if (op == 1) {
    kernels::run_ig_note<D, launch_t, false>(
        mgr, kernels::bind_ig_blocks<D, Int>(in));
    return {a[2]};
  }
  if (op == 2) {
    auto r = kernels::stream_ig_finalize_neighbors<D, Int, TorchPack>(
        mgr, cs, TCAST(a[0]), TCAST(a[1]));
    return {
        r.nb_row.tensor,
        r.nb_blk.tensor,
        r.nb_ch_off.tensor,
        r.nb_bs_off.tensor,
        r.ch_adj.tensor};
  }
  if (op == 3) {
    kernels::run_ig_note<D, launch_t, true>(
        mgr, kernels::bind_ig_chunks<D, Int>(in, cs));
    return {a[7]};
  }
  if (op == 4) {
    auto r = kernels::stream_ig_finalize_chunks<D, Int, TorchPack>(
        mgr,
        cs,
        TCAST(a[0]),
        TCAST(a[1]),
        TCAST(a[2]),
        TCAST(a[3]),
        TCAST(a[4]),
        TCAST(a[5]),
        true);
    auto e2 = TPack<Real, 1, D>::zeros({r.n_2b});
    return {r.ch_off.tensor, e2.tensor};
  }
  if (op == 5) {
    kernels::run_ig_accumulate<D>(
        mgr, kernels::bind_ig_energies<D, Int, Real>(in, cs));
    return {a[12], a[13], a[14]};
  }
  TORCH_CHECK(false, "invalid pack_stream_ig op");
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::armijo(
    int64_t op, const std::vector<Tensor>& args, double f0, double f1) {
  return with_device_ret<D>(
      args[1], [&] { return armijo_typed<D>(op, args, f0, f1); });
}

template <Device D>
void ExactDispatch<D>::lbfgs_op(
    int64_t op, const std::vector<Tensor>& args, int64_t i0, int64_t i1) {
  auto dev = args[0].device();
  for (size_t i = 1; i < args.size(); ++i)
    TORCH_CHECK(
        args[i].device() == dev, "lbfgs_op operands must share a device");
  dispatch_float_dev<D>(args[0], [&](auto real_tag) {
    using Real = decltype(real_tag);
    if (op == 0) {
      TORCH_CHECK(args.size() == 7, "lbfgs_op(0) requires 7 tensors");
      Tensor grad = ensure_contig(args[0]);
      for (size_t i = 1; i < 7; ++i)
        TORCH_CHECK(
            args[i].is_contiguous(), "lbfgs_op(0) buffers must be contiguous");
      TORCH_CHECK(grad.dim() == 2, "lbfgs_op(0) grad must be 2D [P, N]");
      int64_t const P = grad.size(0), N = grad.size(1);
      TORCH_CHECK(
          args[1].dim() == 3 && args[1].size(0) == P && args[1].size(2) == N
              && args[2].sizes() == args[1].sizes(),
          "lbfgs_op(0) Y/S must have shape [P, M_cap, N]");
      int64_t const M_cap = args[1].size(1);
      TORCH_CHECK(
          args[3].dim() == 3 && args[3].size(0) == P && args[3].size(1) == M_cap
              && args[3].size(2) == M_cap,
          "lbfgs_op(0) SY must have shape [P, M_cap, M_cap]");
      TORCH_CHECK(
          args[4].sizes() == grad.sizes() && args[6].sizes() == grad.sizes(),
          "lbfgs_op(0) q_buf/d_out must have shape [P, N]");
      TORCH_CHECK(
          i0 >= 0 && args[5].numel() >= 4 * P * i0,
          "lbfgs_op(0) small_buf requires at least 4 * P * m elements");
      kernels::lbfgs_direction_native<D, Real>(
          grad.data_ptr<Real>(),
          args[1].data_ptr<double>(),
          args[2].data_ptr<double>(),
          args[3].data_ptr<double>(),
          args[4].data_ptr<double>(),
          args[5].data_ptr<double>(),
          args[6].data_ptr<Real>(),
          int(P),
          int(M_cap),
          int(N),
          int(i0),
          int(i1));
    } else if (op == 1) {
      TORCH_CHECK(args.size() == 10, "lbfgs_op(1) requires 10 tensors");
      Tensor y = ensure_contig(args[6]), s = ensure_contig(args[7]),
             x = ensure_contig(args[8]), keep = ensure_contig(args[9]);
      for (size_t i = 0; i < 6; ++i)
        TORCH_CHECK(
            args[i].is_contiguous(), "lbfgs_op(1) buffers must be contiguous");
      TORCH_CHECK(
          args[2].dim() == 3 && args[3].sizes() == args[2].sizes(),
          "lbfgs_op(1) Y/S must have shape [P, M_cap, N]");
      int64_t const P = args[2].size(0), M_cap = args[2].size(1),
                    N = args[2].size(2), PN = P * N;
      TORCH_CHECK(
          args[4].dim() == 3 && args[4].size(0) == P && args[4].size(1) == M_cap
              && args[4].size(2) == M_cap,
          "lbfgs_op(1) SY must have shape [P, M_cap, M_cap]");
      TORCH_CHECK(
          args[0].numel() == PN && args[1].numel() == PN
              && args[5].numel() == PN && y.numel() == PN && s.numel() == PN
              && x.numel() == PN,
          "lbfgs_op(1) vector operands must have P * N elements");
      bool const has_keep = keep.numel() > 0;
      TORCH_CHECK(
          !has_keep || keep.numel() == P,
          "lbfgs_op(1) keep mask must be empty or length P");
      kernels::lbfgs_update_history_native<D, Real>(
          args[0].data_ptr<Real>(),
          args[1].data_ptr<Real>(),
          args[2].data_ptr<double>(),
          args[3].data_ptr<double>(),
          args[4].data_ptr<double>(),
          args[5].data_ptr<Real>(),
          y.data_ptr<Real>(),
          s.data_ptr<Real>(),
          x.data_ptr<Real>(),
          has_keep ? keep.data_ptr<bool>() : nullptr,
          int(P),
          int(M_cap),
          int(N),
          int(i0),
          int(i1),
          has_keep);
    } else if (op == 2) {
      TORCH_CHECK(args.size() == 22, "lbfgs_op(2) requires 22 tensors");
      TORCH_CHECK(args[20].numel() >= 7, "invalid L-BFGS control buffer");
      Tensor flat_grad = ensure_contig(args[3]);
      for (size_t i = 0; i < 22; ++i)
        if (i != 3)
          TORCH_CHECK(
              args[i].is_contiguous(),
              "lbfgs_op(2) buffers must be contiguous");
      TORCH_CHECK(args[0].dim() == 2, "lbfgs_op(2) x must be 2D [P, N]");
      int64_t const P = args[0].size(0), N = args[0].size(1);
      int64_t const M_cap = args[6].size(0);
      kernels::lbfgs_step_prep_cuda_native<D, Real>(
          args[0].data_ptr<Real>(),
          args[1].data_ptr<Real>(),
          args[2].data_ptr<Real>(),
          flat_grad.data_ptr<Real>(),
          args[4].data_ptr<Real>(),
          args[5].data_ptr<Real>(),
          args[6].data_ptr<Real>(),
          args[7].data_ptr<Real>(),
          args[8].data_ptr<double>(),
          args[9].data_ptr<double>(),
          args[10].data_ptr<double>(),
          args[11].data_ptr<double>(),
          args[12].data_ptr<double>(),
          args[13].data_ptr<Real>(),
          args[14].data_ptr<Real>(),
          args[15].data_ptr<bool>(),
          args[16].data_ptr<bool>(),
          args[17].data_ptr<bool>(),
          args[18].data_ptr<bool>(),
          args[19].data_ptr<bool>(),
          args[20].data_ptr<int32_t>(),
          args[21].data_ptr<double>(),
          int(P),
          int(M_cap),
          int(N),
          int(i0),
          int(i1));
    } else if (op == 3) {
      TORCH_CHECK(args.size() == 17, "lbfgs_op(3) requires 17 tensors");
      TORCH_CHECK(args[15].numel() >= 7, "invalid L-BFGS control buffer");
      Tensor flat_grad = ensure_contig(args[3]);
      Tensor phi_eval = ensure_contig(args[5]);
      for (size_t i = 0; i < 17; ++i)
        if (i != 3 && i != 5)
          TORCH_CHECK(
              args[i].is_contiguous(),
              "lbfgs_op(3) buffers must be contiguous");
      int64_t const P = args[0].size(0), N = args[0].size(1);
      kernels::lbfgs_armijo_classify_cuda_native<D, Real>(
          args[0].data_ptr<Real>(),
          args[1].data_ptr<Real>(),
          args[2].data_ptr<Real>(),
          flat_grad.data_ptr<Real>(),
          args[4].data_ptr<Real>(),
          phi_eval.data_ptr<Real>(),
          args[6].data_ptr<Real>(),
          args[7].data_ptr<int64_t>(),
          args[8].data_ptr<bool>(),
          args[9].data_ptr<Real>(),
          args[10].data_ptr<bool>(),
          args[11].data_ptr<bool>(),
          args[12].data_ptr<bool>(),
          args[13].data_ptr<bool>(),
          args[14].data_ptr<int64_t>(),
          args[15].data_ptr<int32_t>(),
          args[16].data_ptr<double>(),
          int(P),
          int(N));
    } else if (op == 4) {
      TORCH_CHECK(args.size() == 18, "lbfgs_op(4) requires 18 tensors");
      TORCH_CHECK(args[16].numel() >= 7, "invalid L-BFGS control buffer");
      Tensor phi_eval = ensure_contig(args[6]);
      for (size_t i = 0; i < 18; ++i)
        if (i != 6)
          TORCH_CHECK(
              args[i].is_contiguous(),
              "lbfgs_op(4) buffers must be contiguous");
      int64_t const P = args[0].size(0), N = args[0].size(1);
      kernels::lbfgs_armijo_update_cuda_native<D, Real>(
          args[0].data_ptr<Real>(),
          args[1].data_ptr<Real>(),
          args[2].data_ptr<Real>(),
          args[3].data_ptr<Real>(),
          args[4].data_ptr<Real>(),
          args[5].data_ptr<Real>(),
          phi_eval.data_ptr<Real>(),
          args[7].data_ptr<Real>(),
          args[8].data_ptr<int64_t>(),
          args[9].data_ptr<bool>(),
          args[10].data_ptr<Real>(),
          args[11].data_ptr<bool>(),
          args[12].data_ptr<bool>(),
          args[13].data_ptr<bool>(),
          args[14].data_ptr<bool>(),
          args[15].data_ptr<int64_t>(),
          args[16].data_ptr<int32_t>(),
          args[17].data_ptr<double>(),
          int(P),
          int(N));
    } else {
      TORCH_CHECK(false, "invalid lbfgs_op");
    }
  });
}

template <Device D>
Tensor ExactDispatch<D>::leaf_atoms(
    bool backward, const std::vector<Tensor>& args) {
  return with_device_ret<D>(
      args[0], [&] { return leaf_atoms_typed<D>(backward, args); });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::io_op(
    int64_t op, const std::vector<Tensor>& args_in, double f0, int64_t i0) {
  return with_device_ret<D>(
      args_in[0], [&] { return io_stage<D>(op, args_in, f0, i0); });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_build_ig(
    int64_t bump_check,
    int64_t chunk_size_in,
    int64_t n_unique_entries,
    const std::vector<Tensor>& a) {
  return dispatch_float_ret<D>(a.back(), [&](auto r) {
    return pack_build_ig_typed<D, decltype(r)>(
        bump_check, chunk_size_in, n_unique_entries, a);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_stream_ig(
    int64_t op, int64_t chunk_size_in, const std::vector<Tensor>& a) {
  return dispatch_float_ret<D>(a.back(), [&](auto r) {
    return pack_stream_ig_typed<D, decltype(r)>(op, chunk_size_in, a);
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_anneal(
    int64_t max_n_rots_per_pose,
    int64_t chunk_size_in,
    int64_t n_hitemp_traj,
    const std::vector<Tensor>& a) {
  return with_device_ret<D>(a[10], [&]() -> std::vector<Tensor> {
    auto seeds = a.size() == 13
                     ? a[12]
                     : native::random_seed_tensor(
                           {D == Device::CUDA ? 3 : 1}, a[10].device());
    auto [scores, best] = kernels::run_anneal_core<D, TorchPack>(
        max_n_rots_per_pose,
        chunk_size_in,
        n_hitemp_traj,
        TorchViews<D>{a},
        to_ref(seeds),
        D == Device::CPU ? native::get_num_threads() : 1,
        [](int64_t begin, int64_t end, int64_t grain, auto fn) {
          native::parallel_for(begin, end, grain, fn);
        });
    return {scores.tensor, best.tensor};
  });
}

}  // namespace tmol::torch_bridge
