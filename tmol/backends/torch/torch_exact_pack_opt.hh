#pragma once
// Exact-math Torch packing, L-BFGS, Armijo, IO, and leaf-atom dispatch.

#include <array>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/torch_exact_common.hh>
#include <tmol/kernels/anneal.hh>
#include <tmol/kernels/optimization_adapter.hh>
#if (defined(__CUDACC__) && !defined(TMOL_SHARED_PLAN_CUDA)) \
    || (!defined(__CUDACC__) && !defined(TMOL_SHARED_PLAN_CPU))
#include <tmol/kernels/optimization.impl.hh>
#endif
#include <tmol/kernels/pack_ig.hh>
#include <tmol/kernels/stage_adapter.hh>

namespace tmol::torch_bridge {

template <Device D>
std::vector<Tensor> ExactDispatch<D>::armijo(
    int64_t op, const std::vector<Tensor>& args_in, double f0, double f1) {
  return with_device_ret<D>(args_in[1], [&]() -> std::vector<Tensor> {
    auto a = contig_vec(args_in);
    int64_t const n = a[1].size(0);
    auto opts = a[1].options();
    auto bopts = opts.dtype(tmol::native::ScalarType::Bool);
    TORCH_CHECK(op >= 0 && op <= 4, "invalid armijo op");
    std::vector<Tensor> outs{tmol::native::empty({n}, opts)};
    if (op == 1 || op == 3) {
      auto index =
          op == 1 ? tmol::native::ScalarType::Long : a[0].scalar_type();
      outs.push_back(tmol::native::empty({n}, opts));
      outs.push_back(tmol::native::empty({n}, opts.dtype(index)));
      outs.push_back(tmol::native::empty({n}, bopts));
    }
    if (op == 3 || op == 4) outs.push_back(tmol::native::empty({n}, bopts));
    std::array<TensorRef, 8> inputs;
    std::array<TensorRef, 5> outputs;
    kernels::run_armijo<D>(
        {stage_refs(a, inputs), stage_refs(outs, outputs), op}, f0, f1);
    return outs;
  });
}

template <Device D>
Tensor ExactDispatch<D>::leaf_atoms(
    bool backward, const std::vector<Tensor>& args_in) {
  return with_device_ret<D>(args_in[0], [&]() -> Tensor {
    auto a = contig_vec(args_in);
    // Zero output on forward too so padded pose atoms stay finite zeros.
    Tensor out = tmol::native::zeros(a[0].sizes(), a[0].options());
    std::array<TensorRef, 15> inputs;
    TensorRef output = to_ref(out);
    kernels::run_structure<D, kernels::LeafAtomStage>(
        {stage_refs(a, inputs), {&output, 1}, backward});
    return out;
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::io_op(
    int64_t op,
    const std::vector<Tensor>& args,
    double tolerance,
    int64_t mode) {
  return with_device_ret<D>(args[0], [&]() -> std::vector<Tensor> {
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
      kernels::run_structure<D, kernels::HistidineStage>(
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
      kernels::run_structure<D, kernels::HydrogenStage, int64_t>(stage);
    else
      kernels::run_structure<D, kernels::HydrogenStage>(stage);
    return out;
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_build_ig(
    int64_t bump_check,
    int64_t chunk_size_in,
    int64_t n_unique_entries,
    const std::vector<Tensor>& a) {
  return dispatch_float_ret<D>(a.back(), [&](auto r) -> std::vector<Tensor> {
    using Real = decltype(r);
    auto& mgr = shared_ctx_mgr();
    using Int = int64_t;
    // Preserve native precision for bump-checked tables. Otherwise sum CUDA
    // duplicates in double and round once, without widening the input table.
    auto graph = kernels::build_complete_ig<D, Real, Int, TorchPack>(
        mgr,
        TorchViews<D>{a},
        int(chunk_size_in),
        bump_check,
        n_unique_entries,
        /*wide_cuda=*/!bump_check,
        /*validate_entries=*/false);
    auto& ret = graph.retained;
    int const n_poses = int(ret.rotamer_pose_counts.view.size(0));
    int64_t const max_bc_pose =
        n_poses == 1 ? ret.n_kept_rotamers
                     : int64_t(
                           KernelOps<D>::reduce(
                               mgr,
                               ret.rotamer_pose_counts.view.data(),
                               n_poses,
                               tmol::portable::maximum_t<Int>()));
    auto max_bc_tp = TPack<int64_t, 1, Device::CPU>::full({1}, max_bc_pose);

    return std::apply(
        [&](auto&... p) {
          return std::vector<Tensor>{max_bc_tp.tensor, p.tensor...};
        },
        graph.outputs());
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_stream_ig(
    int64_t op, int64_t chunk_size_in, const std::vector<Tensor>& a) {
  return dispatch_float_ret<D>(a.back(), [&](auto r) -> std::vector<Tensor> {
    using Real = decltype(r);
    auto& mgr = shared_ctx_mgr();
    using Int = int64_t;
    TorchViews<D> in{a};
    int const cs = int(chunk_size_in);
    LAUNCH_BOX_128;
    if (op == 0) {
      auto [adj, o2m] = kernels::stream_ig_initialize<D, Int, TorchPack>(
          mgr, TCAST(a[0]), TCAST(a[1]));
      return {adj.tensor, o2m.tensor};
    }
    if (op == 1) {
      kernels::run_ig_note<D, launch_t, false>(
          mgr, kernels::bind_ig_blocks<D, Int>(in));
      return {a[2]};
    }
    if (op == 2) {
      auto graph = kernels::stream_ig_finalize_neighbors<D, Int, TorchPack>(
          mgr, cs, TCAST(a[0]), TCAST(a[1]));
      return {
          graph.nb_row.tensor,
          graph.nb_blk.tensor,
          graph.nb_ch_off.tensor,
          graph.nb_bs_off.tensor,
          graph.ch_adj.tensor};
    }
    if (op == 3) {
      kernels::run_ig_note<D, launch_t, true>(
          mgr, kernels::bind_ig_chunks<D, Int>(in, cs));
      return {a[7]};
    }
    if (op == 4) {
      auto chunks = kernels::stream_ig_finalize_chunks<D, Int, TorchPack>(
          mgr,
          cs,
          TCAST(a[0]),
          TCAST(a[1]),
          TCAST(a[2]),
          TCAST(a[3]),
          TCAST(a[4]),
          TCAST(a[5]),
          true);
      auto e2 = TPack<Real, 1, D>::zeros({chunks.n_2b});
      return {chunks.ch_off.tensor, e2.tensor};
    }
    if (op == 5) {
      kernels::run_ig_accumulate<D>(
          mgr, kernels::bind_ig_energies<D, Int, Real>(in, cs));
      return {a[12], a[13], a[14]};
    }
    TORCH_CHECK(false, "invalid pack_stream_ig op");
  });
}

template <Device D>
void ExactDispatch<D>::lbfgs_op(
    int64_t op, const std::vector<Tensor>& args, int64_t i0, int64_t i1) {
  with_device_guard<D>(args.at(0), [&] {
    std::array<TensorRef, 22> refs;
    TORCH_CHECK(args.size() <= refs.size(), "too many lbfgs_op operands");
    // Only read-only inputs may be copied. Output aliases must stay intact.
    constexpr size_t first[] = {0, 6, 3, 5, 6};
    TORCH_CHECK(op >= 0 && op < 5, "invalid lbfgs_op");
    std::array<Tensor, 4> owned;
    for (size_t i = 0; i < args.size(); ++i) {
      auto& t = args[i];
      TORCH_CHECK(
          t.device() == args[0].device(),
          "lbfgs_op operands must share a device");
      if (!t.is_contiguous() && i >= first[op]
          && i - first[op] < (op == 1 ? 4 : 1)) {
        auto& copy = owned[i - first[op]];
        copy = t.contiguous();
        refs[i] = to_ref(copy);
      } else {
        refs[i] = to_ref(t);
      }
    }
    kernels::run_lbfgs<D>({{refs.data(), args.size()}, op, i0, i1});
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_anneal(
    int64_t max_n_rots_per_pose,
    int64_t chunk_size_in,
    int64_t n_hitemp_traj,
    const std::vector<Tensor>& a,
    bool allow_metal) {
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
        allow_metal);
    return {scores.tensor, best.tensor};
  });
}

}  // namespace tmol::torch_bridge
