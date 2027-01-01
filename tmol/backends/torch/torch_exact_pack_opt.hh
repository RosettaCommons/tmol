#pragma once
// Exact-math Torch packing, L-BFGS, Armijo, IO, and leaf-atom dispatch.

#include <array>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <vector>

#include <tmol/backends/torch/torch_exact_common.hh>
#ifdef __CUDACC__
#include <tmol/pack/compiled/cuda_annealer.cuh>
#else
#include <tmol/pack/compiled/annealer_cpu_funnel.hh>
#endif

#include <tmol/kernels/lbfgs_armijo.hh>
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
    kernels::ArmijoStage::run<KernelOps, D>(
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
    int64_t const max_bc_pose =
        n_poses == 1 ? ret.n_kept_rotamers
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
  });
}

template <Device D>
std::vector<Tensor> ExactDispatch<D>::pack_stream_ig(
    int64_t op, int64_t chunk_size_in, const std::vector<Tensor>& a) {
  return dispatch_float_ret<D>(a.back(), [&](auto r) -> std::vector<Tensor> {
    using Real = decltype(r);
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

// Tensor slots follow the native pointer parameters. Derive their dtypes from
// the signature so the bridge cannot silently diverge from the CUDA launcher.
struct LbfgsCall {
  std::array<const Tensor*, 22> buffers{};
  size_t count = 0;

  explicit LbfgsCall(const std::vector<Tensor>& args) : count(args.size()) {
    TORCH_CHECK(count <= buffers.size(), "too many lbfgs_op operands");
    for (size_t i = 0; i < count; ++i) buffers[i] = &args[i];
  }

  template <typename... Args, size_t N>
  void operator()(void (*launch)(Args...), const int64_t (&values)[N]) const {
    constexpr size_t pointers = (size_t(std::is_pointer_v<Args>) + ...);
    static_assert(sizeof...(Args) == pointers + N);
    TORCH_CHECK(count == pointers, "invalid lbfgs_op tensor count");
    size_t tensor = 0, scalar = 0;
    auto next = [&](auto tag) {
      using T = decltype(tag);
      if constexpr (std::is_pointer_v<T>) {
        using Element = std::remove_cv_t<std::remove_pointer_t<T>>;
        auto buffer = buffers[tensor++];
        return buffer ? buffer->data_ptr<Element>() : nullptr;
      } else {
        return T(values[scalar++]);
      }
    };
    // Braced initialization consumes both sequences left to right.
    std::apply(launch, std::tuple<Args...>{next(Args{})...});
  }
};

template <Device D>
void ExactDispatch<D>::lbfgs_op(
    int64_t op, const std::vector<Tensor>& args, int64_t i0, int64_t i1) {
  auto dev = args[0].device();
  for (size_t i = 1; i < args.size(); ++i)
    TORCH_CHECK(
        args[i].device() == dev, "lbfgs_op operands must share a device");
  dispatch_float_dev<D>(args[0], [&](auto real_tag) {
    using Real = decltype(real_tag);
    constexpr size_t counts[] = {7, 10, 22, 17, 18};
    TORCH_CHECK(op >= 0 && op < 5, "invalid lbfgs_op");
    size_t const count = counts[op];
    TORCH_CHECK(
        args.size() == count,
        "lbfgs_op(",
        op,
        ") requires ",
        count,
        " tensors");
    LbfgsCall call(args);
    auto check_buffers = [&](size_t first, size_t last) {
      for (size_t i = 0; i < count; ++i)
        TORCH_CHECK(
            (i >= first && i < last) || args[i].is_contiguous(),
            "lbfgs_op(",
            op,
            ") buffers must be contiguous");
    };
    auto check_sy = [&](size_t index, int64_t poses, int64_t capacity) {
      const auto& sy = args[index];
      TORCH_CHECK(
          sy.dim() == 3 && sy.size(0) == poses && sy.size(1) == capacity
              && sy.size(2) == capacity,
          "lbfgs_op(",
          op,
          ") SY must have shape [P, M_cap, M_cap]");
    };
    if (op == 0) {
      Tensor grad = ensure_contig(args[0]);
      check_buffers(0, 1);
      TORCH_CHECK(grad.dim() == 2, "lbfgs_op(0) grad must be 2D [P, N]");
      int64_t const P = grad.size(0), N = grad.size(1);
      TORCH_CHECK(
          args[1].dim() == 3 && args[1].size(0) == P && args[1].size(2) == N
              && args[2].sizes() == args[1].sizes(),
          "lbfgs_op(0) Y/S must have shape [P, M_cap, N]");
      int64_t const M_cap = args[1].size(1);
      check_sy(3, P, M_cap);
      TORCH_CHECK(
          args[4].sizes() == grad.sizes() && args[6].sizes() == grad.sizes(),
          "lbfgs_op(0) q_buf/d_out must have shape [P, N]");
      TORCH_CHECK(
          i0 >= 0 && args[5].numel() >= 4 * P * i0,
          "lbfgs_op(0) small_buf requires at least 4 * P * m elements");
      call.buffers[0] = &grad;
      call(kernels::lbfgs_direction_native<D, Real>, {P, M_cap, N, i0, i1});
    } else if (op == 1) {
      Tensor y = ensure_contig(args[6]), s = ensure_contig(args[7]),
             x = ensure_contig(args[8]), keep = ensure_contig(args[9]);
      check_buffers(6, 10);
      TORCH_CHECK(
          args[2].dim() == 3 && args[3].sizes() == args[2].sizes(),
          "lbfgs_op(1) Y/S must have shape [P, M_cap, N]");
      int64_t const P = args[2].size(0), M_cap = args[2].size(1),
                    N = args[2].size(2), PN = P * N;
      check_sy(4, P, M_cap);
      TORCH_CHECK(
          args[0].numel() == PN && args[1].numel() == PN
              && args[5].numel() == PN && y.numel() == PN && s.numel() == PN
              && x.numel() == PN,
          "lbfgs_op(1) vector operands must have P * N elements");
      bool const has_keep = keep.numel() > 0;
      TORCH_CHECK(
          !has_keep || keep.numel() == P,
          "lbfgs_op(1) keep mask must be empty or length P");
      call.buffers[6] = &y;
      call.buffers[7] = &s;
      call.buffers[8] = &x;
      call.buffers[9] = has_keep ? &keep : nullptr;
      call(
          kernels::lbfgs_update_history_native<D, Real>,
          {P, M_cap, N, i0, i1, has_keep});
    } else {
      // Classification omits the previous gradient (slot 4 in update).
      bool const prep = op == 2, classify = op == 3;
      size_t const input = prep ? 3 : classify ? 5 : 6;
      TORCH_CHECK(
          args[count - 2].numel() >= 7, "invalid L-BFGS control buffer");
      Tensor contiguous = ensure_contig(args[input]);
      check_buffers(input, input + 1);
      call.buffers[input] = &contiguous;
      if (prep) {
        TORCH_CHECK(args[0].dim() == 2, "lbfgs_op(2) x must be 2D [P, N]");
        call(
            kernels::lbfgs_step_prep_cuda_native<D, Real>,
            {args[0].size(0), args[6].size(0), args[0].size(1), i0, i1});
      } else {
        if (classify) {
          for (size_t i = count; i > 4; --i)
            call.buffers[i] = call.buffers[i - 1];
          call.buffers[4] = nullptr;
          ++call.count;
        }
        call(
            kernels::launch_lbfgs_armijo_phase<D, Real>,
            {!classify, args[0].size(0), args[0].size(1)});
      }
    }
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
