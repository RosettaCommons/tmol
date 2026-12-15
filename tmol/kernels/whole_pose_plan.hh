// Unified multi-stream concurrent WholePosePlan scorer for CPU and CUDA.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <iterator>
#include <limits>
#include <type_traits>
#include <vector>

#include <tmol/kernels/host_parallel.hh>
#include <tmol/kernels/plan_nonbonded.hh>
#include <tmol/kernels/registry.hh>
#include <tmol/kernels/score_bonded.hh>

namespace tmol::kernels {

template <typename Real, bool Precise>
struct PlanWorkspace {
  using AccumReal = std::conditional_t<Precise, double, Real>;
  ByteWorkspace storage;

  double* accum_energy = nullptr;
  double* accum_grad = nullptr;
  Real* spheres = nullptr;
  int32_t* neighbors = nullptr;
  size_t neighbor_capacity = 0;

  // Stream 0: LKBall scratch
  Real* lk_waters = nullptr;
  AccumReal* lk_water_grad = nullptr;
  Real* lk_weights = nullptr;
  double* lk_channel_energy = nullptr;
  int32_t* lk_lockstep = nullptr;

  DunbrackScratch<Real> dun{};

  PlanWorkspace(
      uint64_t term_mask,
      int64_t poses,
      int64_t blocks,
      int64_t atoms,
      int64_t dun_dihedrals,
      bool deriv,
      void* data = nullptr)
      : storage(data) {
    size_t count = size_t(
        score::common::checked_dispatch_product(
            poses, atoms, "WholePosePlan atoms"));
    size_t rots = size_t(
        score::common::checked_dispatch_product(
            poses, blocks, "WholePosePlan blocks"));
    bool has_spatial =
        (term_mask & (PLAN_LJLK_ELEC | PLAN_LK_BALL | PLAN_HBOND)) != 0;

    accum_energy = storage.take<double>(size_t(poses));
    accum_grad = storage.take<double>(Precise && deriv ? count * 3 : 0);
    if (has_spatial) {
      neighbor_capacity =
          pose_neighbor_capacity(poses, blocks, "WholePosePlan neighbors");
      spheres = storage.take<Real>(rots * 4);
      neighbors = storage.take<int32_t>(neighbor_capacity);
    }
    if (term_mask & PLAN_LK_BALL) {
      lk_waters = storage.take<Real>(count * 4 * 3);
      lk_water_grad = storage.take<AccumReal>(deriv ? count * 4 * 3 : 0);
      lk_weights = storage.take<Real>(deriv ? size_t(poses) * 4 : 0);
      lk_channel_energy = storage.take<double>(deriv ? 0 : size_t(poses) * 4);
      lk_lockstep = storage.take<int32_t>(1);
    }
    if (term_mask & PLAN_DUNBRACK) {
      check(dun_dihedrals >= 0, "WholePosePlan negative dun_dihedrals");
      score::common::checked_dispatch_product(
          int64_t(rots), dun_dihedrals, "WholePosePlan dunbrack");
      dun.bind(storage, rots, size_t(dun_dihedrals), deriv);
    }
  }
};

inline uint64_t whole_pose_plan_workspace_bytes(
    uint64_t term_mask,
    int64_t poses,
    int64_t blocks,
    int64_t atoms,
    int64_t dun_dihedrals,
    int bits,
    bool deriv,
    bool precise) {
  uint64_t base = 0;
  if (bits == 32) {
    if (precise)
      base = PlanWorkspace<float, true>(
                 term_mask, poses, blocks, atoms, dun_dihedrals, deriv)
                 .storage.size_bytes();
    else
      base = PlanWorkspace<float, false>(
                 term_mask, poses, blocks, atoms, dun_dihedrals, deriv)
                 .storage.size_bytes();
  } else {
    base = PlanWorkspace<double, false>(
               term_mask, poses, blocks, atoms, dun_dihedrals, deriv)
               .storage.size_bytes();
  }
  return base + 64;
}

namespace detail {

// The first task owns the already zeroed output. Each other task has a
// disjoint slice of caller-thread scratch, even when it runs on another thread.
template <typename T>
struct PlanGradients {
  T* output;
  T* partials;
  size_t width;
  size_t size;

  PlanGradients(T* out, size_t n, int tasks, std::vector<T>& pool)
      : output(out), width(n), size(n * (tasks - 1)) {
    if (pool.size() < size) pool.resize(size);
    partials = pool.data();
  }

  T* start(int task) const {
    if (task == 0 || !width) return output;
    auto* grad = partials + (task - 1) * width;
    std::fill_n(grad, width, T(0));
    return grad;
  }

  void reduce() const {
    for (size_t offset = 0; offset < size; offset += width)
      for (size_t i = 0; i < width; ++i) output[i] += partials[offset + i];
  }
};

template <typename Real, bool Precise, typename RunBonded>
void run_cpu_plan(
    const PlanHeader<Device::CPU, Real>& h,
    TensorSpan a,
    const PlanWorkspace<Real, Precise>& work,
    uint64_t mask,
    TView<int32_t, 1, Device::CPU> neighbors,
    typename PlanWorkspace<Real, Precise>::AccumReal* grad,
    bool deriv,
    size_t n_grad,
    size_t n_water_grad,
    RunBonded run_bonded) {
  using AccumReal = typename PlanWorkspace<Real, Precise>::AccumReal;
  using score::common::sphere_overlap::CpuNeighborShard;
  constexpr Device D = Device::CPU;
  auto run = [&](uint64_t terms,
                 CpuNeighborShard shard,
                 double* energy,
                 AccumReal* g,
                 AccumReal* water_grad,
                 double* channels) {
    auto grad_2d =
        contiguous_view<Vec<AccumReal, 3>, 2, D>(g, {1, deriv ? h.natoms : 0});
    if (terms & PLAN_LJLK_ELEC)
      plan_run_ljlk_elec_impl<KernelOps, D, Real, AccumReal>(
          h, a, neighbors, energy, grad_2d, deriv, shard);
    if (terms & PLAN_LK_BALL)
      plan_run_lk_ball_score_impl<KernelOps, D, Real, AccumReal>(
          h,
          a,
          neighbors,
          work.lk_waters,
          water_grad,
          work.lk_weights,
          channels,
          work.lk_lockstep,
          energy,
          contiguous_view<Vec<AccumReal, 3>, 1, D>(g, {deriv ? h.natoms : 0}),
          deriv,
          shard.count == 1,
          shard);
    if (terms & PLAN_HBOND)
      plan_run_hbond_impl<KernelOps, D, Real, AccumReal>(
          h, a, neighbors, energy, grad_2d, deriv, shard);
    run_bonded(terms, energy, grad_2d);
  };

  // Batches already parallelize over poses. For one pose, keep the task
  // indices in reduction order regardless of which worker finishes first.
  constexpr int max_pair_shards = 8, max_hbond_shards = 4;
  constexpr PlanTermBit bonded[] = {
      PLAN_CARTBONDED, PLAN_DUNBRACK, PLAN_BACKBONE, PLAN_GENBONDED};
  struct alignas(64) Task {
    PlanTermBit term;
    CpuNeighborShard shard;
    double energy;
  };
  std::array<Task, 2 * max_pair_shards + max_hbond_shards + std::size(bonded)>
      tasks;
  int n_tasks = 0, water_shards = 1;
  int const threads = host_parallel_threads();
  int const pairs = neighbors.size(0) ? neighbors[0] : 0;
  if (h.poses == 1 && threads >= 2 && (pairs >= 64 || h.blocks >= 8)) {
    auto add = [&](PlanTermBit term, int shards) {
      if (!(mask & term)) return;
      for (int i = 0; i < shards; ++i)
        tasks[n_tasks++] = {term, {i, shards}, 0.0};
    };
    if (pairs > 0) {
      int const shards =
          std::min({threads, max_pair_shards, std::max(1, pairs / 64)});
      add(PLAN_LJLK_ELEC, shards);
      add(PLAN_LK_BALL, shards);
      if (mask & PLAN_LK_BALL) water_shards = shards;
      add(PLAN_HBOND,
          std::min({threads, max_hbond_shards, std::max(1, pairs / 128)}));
    }
    for (auto term : bonded) add(term, 1);
  }
  if (n_tasks < 2) {
    run(mask,
        {},
        work.accum_energy,
        grad,
        work.lk_water_grad,
        work.lk_channel_energy);
    return;
  }

  // Multiple LK-Ball shards share waters and differentiate them once after
  // reducing the partial derivatives. A single shard does both steps inline.
  if (water_shards > 1)
    plan_run_lk_ball_water_gen_impl<KernelOps, D, Real>(
        h, a, work.lk_waters, work.lk_lockstep);
  thread_local std::vector<AccumReal> grad_pool, water_pool;
  PlanGradients<AccumReal> gradients(grad, n_grad, n_tasks, grad_pool);
  PlanGradients<AccumReal> water(
      work.lk_water_grad, n_water_grad, water_shards, water_pool);

  // Adjacent shards can be much more expensive than the bonded tasks.
  // Let each worker claim another task as soon as it finishes one.
  std::atomic<int> next{0};
  run_host_parallel(std::min(threads, n_tasks), 2, [&](int, int) {
    for (;;) {
      int const i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= n_tasks) return;
      auto& task = tasks[i];
      double channels[4] = {};
      run(task.term,
          task.shard,
          &task.energy,
          gradients.start(i),
          task.term == PLAN_LK_BALL ? water.start(task.shard.index) : nullptr,
          channels);
    }
  });
  for (int i = 0; i < n_tasks; ++i) work.accum_energy[0] += tasks[i].energy;
  gradients.reduce();
  if (deriv && water_shards > 1) {
    water.reduce();
    plan_run_lk_ball_water_bwd_impl<KernelOps, D, Real, AccumReal>(
        h,
        a,
        work.lk_waters,
        work.lk_water_grad,
        work.lk_lockstep,
        contiguous_view<Vec<AccumReal, 3>, 1, D>(grad, {h.natoms}));
  }
}

}  // namespace detail

template <Device D, typename Real, bool Precise>
void execute_whole_pose_plan_typed(
    void* stream_ptr,
    TensorSpan a,
    TensorRef energy_out,
    const TensorRef* grad_out,
    TensorRef workspace_ref,
    uint64_t term_mask,
    uint64_t flags,
    double shared_reach) {
  using Ops = KernelOps<D>;
  using AccumReal = std::conditional_t<Precise, double, Real>;
  bool deriv = grad_out != nullptr;

  auto h = bind_plan_header<D, Real>(a, term_mask, flags);
  require_shape(energy_out, ElemSpec<Real>::dtype, {h.poses});
  if (grad_out)
    require_shape(*grad_out, ElemSpec<Real>::dtype, {h.poses, h.atoms, 3});
  check(
      workspace_ref.dtype == DType::U8 && workspace_ref.ndim == 1
          && workspace_ref.shape[0] >= 0
          && (workspace_ref.data != nullptr || workspace_ref.size_bytes() == 0),
      "WholePosePlan workspace must be 1D uint8 buffer");
  bool has_spatial =
      (term_mask & (PLAN_LJLK_ELEC | PLAN_LK_BALL | PLAN_HBOND)) != 0;
  if (has_spatial)
    check(
        std::isfinite(shared_reach) && shared_reach > 0.0,
        "WholePosePlan shared_reach must be finite and positive");
  int64_t dun_dih =
      (term_mask & PLAN_DUNBRACK) ? a[h.dun_off + 19].shape[1] : 0;
  PlanWorkspace<Real, Precise> sizing(
      term_mask, h.poses, h.blocks, h.atoms, dun_dih, deriv);
  uintptr_t raw_ws = reinterpret_cast<uintptr_t>(workspace_ref.data);
  uintptr_t aligned_ws = (raw_ws + 63) & ~uintptr_t(63);
  size_t pad = size_t(aligned_ws - raw_ws);
  check(
      workspace_ref.size_bytes() >= sizing.storage.size_bytes() + pad,
      "WholePosePlan workspace buffer too small");
  PlanWorkspace<Real, Precise> work(
      term_mask,
      h.poses,
      h.blocks,
      h.atoms,
      dun_dih,
      deriv,
      reinterpret_cast<void*>(aligned_ws));

#ifdef __CUDACC__
  cudaStream_t main_stream = static_cast<cudaStream_t>(stream_ptr);
  detail::StreamScope main_scope(main_stream);
#else
  (void)stream_ptr;
#endif

  ContextManager ctx;
  LAUNCH_BOX_128;

  // Step 0: Single fused init/zero kernel for ALL accumulators & LKBall
  // buffers.
  size_t n_e = size_t(h.poses);
  size_t n_g = deriv ? size_t(
                           score::common::checked_dispatch_product(
                               h.natoms, 3, "WholePosePlan grad"))
                     : 0;
  bool has_lk = (term_mask & PLAN_LK_BALL) != 0;
  size_t n_lk_w = has_lk ? size_t(
                               score::common::checked_dispatch_product(
                                   h.natoms, 12, "WholePosePlan lk waters"))
                         : 0;
  size_t n_lk_wg = (has_lk && deriv) ? n_lk_w : 0;
  size_t n_lk_wt = (has_lk && deriv)
                       ? size_t(
                             score::common::checked_dispatch_product(
                                 h.poses, 4, "WholePosePlan lk weights"))
                       : 0;
  size_t n_lk_ce = (has_lk && !deriv)
                       ? size_t(
                             score::common::checked_dispatch_product(
                                 h.poses, 4, "WholePosePlan lk energy"))
                       : 0;
  int n_init = score::common::checked_dispatch_size(
      int64_t(
          std::max({n_e, n_g, n_lk_w, n_lk_wg, n_lk_wt, n_lk_ce, size_t(1)})),
      "WholePosePlan init");

  double* acc_e = work.accum_energy;
  AccumReal* acc_g_ptr = !deriv ? nullptr
                         : Precise
                             ? reinterpret_cast<AccumReal*>(work.accum_grad)
                             : static_cast<AccumReal*>(grad_out->data);
  Real* lk_w = work.lk_waters;
  AccumReal* lk_wg = work.lk_water_grad;
  Real* lk_wt = work.lk_weights;
  double* lk_ce = work.lk_channel_energy;
  int32_t* lk_ls = work.lk_lockstep;
  const Real* lk_user_w = h.weights.data() + 5;
  int64_t poses = h.poses;
  KernelOps<D>::template forall_independent<launch_t>(
      ctx, n_init, [=] TMOL_DEVICE_FUNC(int i) {
        size_t idx = size_t(i);
        if (idx < n_e) acc_e[idx] = 0.0;
        if (idx < n_g) acc_g_ptr[idx] = AccumReal(0);
        if (idx < n_lk_w) lk_w[idx] = std::numeric_limits<Real>::quiet_NaN();
        if (idx < n_lk_wg) lk_wg[idx] = AccumReal(0);
        if (idx < n_lk_wt) lk_wt[idx] = lk_user_w[idx / size_t(poses)];
        if (idx < n_lk_ce) lk_ce[idx] = 0.0;
        if (has_lk && idx == 0) lk_ls[0] = -1;
      });

  auto run_bonded = [&](uint64_t terms,
                        double* energy,
                        TView<Vec<AccumReal, 3>, 2, D> grad_2d) {
    Views<D> in{a};
    ContextManager mgr;
    auto e = contiguous_view<double, 4, D>(energy, {1, h.poses, 1, 1});
    auto weights = [&](int begin, int count) {
      return contiguous_view<Real, 1, D>(
          const_cast<Real*>(h.weights.data()) + begin, {count});
    };
    if (terms & PLAN_CARTBONDED)
      CartBondedKernel::launch<KernelOps, D, Real>(
          mgr,
          h,
          bind_cartbonded_tables<D, Real>(in.tail(h.cb_off), h.atom_paths),
          deriv,
          e,
          grad_2d,
          weights(9, 5));
    if (terms & PLAN_DUNBRACK)
      DunbrackKernel::launch<KernelOps, D, Real>(
          mgr,
          h,
          bind_dunbrack_tables<D, Real>(in.tail(h.dun_off), h.atom_downstream),
          deriv,
          e,
          grad_2d,
          work.dun,
          weights(14, 3));
    if (terms & PLAN_BACKBONE)
      BackboneTorsionKernel::launch<KernelOps, D, Real>(
          mgr,
          h,
          bind_backbone_tables<false, D, Real>(
              in.tail(h.bb_off), h.atom_downstream),
          deriv,
          e,
          grad_2d,
          weights(17, 2));
    if (terms & PLAN_GENBONDED)
      GenBondedKernel::launch<KernelOps, D, Real>(
          mgr,
          h,
          bind_genbonded_tables<D, Real>(in.tail(h.gb_off), h.atom_paths),
          deriv,
          e,
          grad_2d,
          weights(19, 1));
  };

  TView<int32_t, 1, D> neighbors{};
  auto build_neighbors = [&]() {
    if (!has_spatial) return;
    neighbors = contiguous_view<int32_t, 1, D>(
        work.neighbors, {int64_t(work.neighbor_capacity)});
    compute_pose_block_neighbors<KernelOps, D, Real>(
        ctx,
        h.xyz,
        h.coord_offset,
        h.block_ind,
        h.pose_ind,
        h.type_ind,
        h.type_n_atoms,
        h.block_type,
        contiguous_view<Real, 3, D>(work.spheres, {h.poses, h.blocks, 4}),
        neighbors,
        Real(shared_reach),
        h.movable);
  };

#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    auto grad_2d = contiguous_view<Vec<AccumReal, 3>, 2, D>(
        acc_g_ptr, {1, deriv ? h.natoms : 0});
    auto grad_1d = contiguous_view<Vec<AccumReal, 3>, 1, D>(
        acc_g_ptr, {deriv ? h.natoms : 0});

    // Overlap bonded terms and LK-Ball water_gen with Step 1 neighbor build,
    // then run LJLK/Elec, HBond, and LK-Ball score concurrently across streams.
    auto pool = detail::CudaWorkerPool::instance().acquire();
    bool use_lj = (term_mask & PLAN_LJLK_ELEC) != 0;
    bool use_hb = (term_mask & PLAN_HBOND) != 0;
    bool use_bd =
        (term_mask
         & (PLAN_CARTBONDED | PLAN_DUNBRACK | PLAN_BACKBONE | PLAN_GENBONDED))
        != 0;
    int active_groups = int(has_lk) + int(use_lj) + int(use_hb) + int(use_bd);
    using detail::check_cuda;
    if (pool && active_groups >= 2
        && cudaEventRecord(pool->fork_ev, main_stream) == cudaSuccess) {
      struct ForkJoinGuard {
        cudaStream_t main_s;
        detail::CudaWorkerPool::Entry* e;
        bool forked[detail::CudaWorkerPool::kWorkers] = {};
        bool joined[detail::CudaWorkerPool::kWorkers] = {};
        ~ForkJoinGuard() {
          for (int i = 0; i < detail::CudaWorkerPool::kWorkers; ++i) {
            if (forked[i] && !joined[i]) {
              cudaEventRecord(e->join_ev[i], e->streams[i]);
              cudaStreamWaitEvent(main_s, e->join_ev[i], 0);
            }
          }
        }
      } fj{main_stream, pool.get()};
      // Launch neighbor-independent work immediately after Step 0 init.
      if (use_bd) {
        check_cuda(cudaStreamWaitEvent(pool->streams[2], pool->fork_ev, 0));
        fj.forked[2] = true;
        {
          detail::StreamScope s2(pool->streams[2]);
          run_bonded(term_mask, acc_e, grad_2d);
        }
        check_cuda(cudaEventRecord(pool->join_ev[2], pool->streams[2]));
      }
      bool async_water = has_lk && has_spatial;
      if (async_water) {
        check_cuda(cudaStreamWaitEvent(pool->streams[1], pool->fork_ev, 0));
        fj.forked[1] = true;
        plan_run_lk_ball_water_gen_cuda<Real>(
            pool->streams[1], h, a, work.lk_waters, work.lk_lockstep);
        check_cuda(cudaEventRecord(pool->water_ev, pool->streams[1]));
      }
      // Step 1 on main_stream overlaps with bonded terms + water_gen.
      build_neighbors();
      if (use_lj || use_hb) {
        check_cuda(cudaEventRecord(pool->nb_ev, main_stream));
      }
      if (use_lj) {
        check_cuda(cudaStreamWaitEvent(pool->streams[0], pool->nb_ev, 0));
        fj.forked[0] = true;
        plan_run_ljlk_elec_cuda<Real, AccumReal>(
            pool->streams[0],
            h,
            a,
            neighbors,
            work.accum_energy,
            grad_2d,
            deriv);
        check_cuda(cudaEventRecord(pool->join_ev[0], pool->streams[0]));
      }
      if (use_hb) {
        check_cuda(cudaStreamWaitEvent(pool->streams[1], pool->nb_ev, 0));
        fj.forked[1] = true;
        plan_run_hbond_cuda<Real, AccumReal>(
            pool->streams[1],
            h,
            a,
            neighbors,
            work.accum_energy,
            grad_2d,
            deriv);
        check_cuda(cudaEventRecord(pool->join_ev[1], pool->streams[1]));
      } else if (async_water) {
        check_cuda(cudaEventRecord(pool->join_ev[1], pool->streams[1]));
      }
      if (has_lk) {
        if (async_water) {
          check_cuda(cudaStreamWaitEvent(main_stream, pool->water_ev, 0));
        }
        plan_run_lk_ball_score_cuda<Real, AccumReal>(
            main_stream,
            h,
            a,
            neighbors,
            work.lk_waters,
            work.lk_water_grad,
            work.lk_weights,
            work.lk_channel_energy,
            work.lk_lockstep,
            work.accum_energy,
            grad_1d,
            deriv,
            !async_water);
      }
      for (int i = 0; i < detail::CudaWorkerPool::kWorkers; ++i) {
        if (fj.forked[i]) {
          check_cuda(cudaStreamWaitEvent(main_stream, pool->join_ev[i], 0));
          fj.joined[i] = true;
        }
      }
    } else {
      build_neighbors();
      if (has_lk)
        plan_run_lk_ball_score_cuda<Real, AccumReal>(
            main_stream,
            h,
            a,
            neighbors,
            work.lk_waters,
            work.lk_water_grad,
            work.lk_weights,
            work.lk_channel_energy,
            work.lk_lockstep,
            work.accum_energy,
            grad_1d,
            deriv,
            true);
      if (use_lj)
        plan_run_ljlk_elec_cuda<Real, AccumReal>(
            main_stream, h, a, neighbors, work.accum_energy, grad_2d, deriv);
      if (use_hb)
        plan_run_hbond_cuda<Real, AccumReal>(
            main_stream, h, a, neighbors, work.accum_energy, grad_2d, deriv);
      if (use_bd) run_bonded(term_mask, acc_e, grad_2d);
    }
  } else
#endif
  {
    build_neighbors();
    detail::run_cpu_plan(
        h,
        a,
        work,
        term_mask,
        neighbors,
        acc_g_ptr,
        deriv,
        n_g,
        n_lk_wg,
        run_bonded);
  }

  // Step 3: Single fused finalize kernel (energy + ref + offset + grad
  // downcast).
  Real* out_e = static_cast<Real*>(energy_out.data);
  Real* out_g =
      (Precise && deriv) ? static_cast<Real*>(grad_out->data) : nullptr;
  const double* src_g = (Precise && deriv) ? work.accum_grad : nullptr;
  const Real* ref_e = (flags & PLAN_HAS_REF) ? h.ref_energies.data() : nullptr;
  const Real* off_e =
      (flags & PLAN_HAS_OFFSET) ? h.frozen_offset.data() : nullptr;
  const Real* w_ref_ptr = h.weights.data() + 20;
  int n_fin = score::common::checked_dispatch_size(
      int64_t(std::max(n_e, (Precise && deriv) ? n_g : size_t(0))),
      "WholePosePlan finalize");
  KernelOps<D>::template forall_independent<launch_t>(
      ctx, n_fin, [=] TMOL_DEVICE_FUNC(int i) {
        size_t idx = size_t(i);
        if (idx < n_e) {
          double v = acc_e[idx];
          if (ref_e) v += double(*w_ref_ptr) * double(ref_e[idx]);
          if (off_e) v += double(off_e[idx]);
          out_e[idx] = Real(v);
        }
        if (src_g && idx < n_g) out_g[idx] = Real(src_g[idx]);
      });
}

template <Device D>
void execute_whole_pose_plan(
    void* stream_ptr,
    TensorSpan a,
    TensorRef energy_out,
    const TensorRef* grad_out,
    TensorRef workspace_ref,
    uint64_t term_mask,
    uint64_t flags,
    double shared_reach,
    bool precise) {
  check(!a.empty(), "WholePosePlan requires operands");
  dispatch_real(a[0].dtype, [&](auto real) {
    using Real = decltype(real);
    if constexpr (std::is_same_v<Real, float>) {
      if (precise) {
        execute_whole_pose_plan_typed<D, float, true>(
            stream_ptr,
            a,
            energy_out,
            grad_out,
            workspace_ref,
            term_mask,
            flags,
            shared_reach);
        return;
      }
    }
    execute_whole_pose_plan_typed<D, Real, false>(
        stream_ptr,
        a,
        energy_out,
        grad_out,
        workspace_ref,
        term_mask,
        flags,
        shared_reach);
  });
}

}  // namespace tmol::kernels
