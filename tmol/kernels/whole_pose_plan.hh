#pragma once
// Unified multi-stream concurrent WholePosePlan scorer for CPU and CUDA.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <tmol/kernels/host_parallel.hh>
#ifdef __CUDACC__
#include <tmol/kernels/plan_layout.hh>
#else
#include <tmol/kernels/plan_nonbonded.hh>
#endif
#include <tmol/kernels/registry.hh>
#include <tmol/kernels/score_bonded.hh>
#ifdef TMOL_METAL_OFFLOAD
#include <tmol/backends/metal/plan.hh>
#endif

namespace tmol::kernels {

namespace detail {
inline constexpr uint64_t kPlanSpatialMask =
    PLAN_LJLK_ELEC | PLAN_LK_BALL | PLAN_HBOND;
inline constexpr uint64_t kPlanBondedMask =
    PLAN_CARTBONDED | PLAN_DUNBRACK | PLAN_BACKBONE | PLAN_GENBONDED
    | PLAN_DISULFIDE | PLAN_METAL | PLAN_NA_TORSION | PLAN_CONSTRAINT;

struct PlanDims {
  uint64_t mask;
  int64_t poses, blocks, atoms, dun_dih;
  bool deriv;
};

template <class Fn>
auto dispatch_plan_mode(DType dtype, bool precise, Fn fn) {
  return dispatch_real_bool(dtype, precise, [&](auto r, auto wide) {
    constexpr bool P =
        decltype(wide)::value && std::is_same_v<decltype(r), float>;
    return fn(r, std::bool_constant<P>{});
  });
}
}  // namespace detail

template <typename Real, bool Precise>
struct PlanWorkspace {
  using AccumReal = std::conditional_t<Precise, double, Real>;
  ByteWorkspace storage;
  double* accum_energy = nullptr;
  AccumReal* accum_grad = nullptr;
  Real* spheres = nullptr;
  int32_t* neighbors = nullptr;
  size_t neighbor_capacity = 0;
  PlanLKBallScratch<Real, AccumReal> lk{};

  explicit PlanWorkspace(detail::PlanDims d, void* data = nullptr)
      : PlanWorkspace(
            d.mask, d.poses, d.blocks, d.atoms, d.dun_dih, d.deriv, data) {}

  PlanWorkspace(
      uint64_t mask,
      int64_t poses,
      int64_t blocks,
      int64_t atoms,
      int64_t dun_dih,
      bool deriv,
      void* data = nullptr)
      : storage(data) {
    using score::common::checked_dispatch_product;
    size_t n = size_t(checked_dispatch_product(poses, atoms, "Plan atoms"));
    size_t rots =
        size_t(checked_dispatch_product(poses, blocks, "Plan blocks"));
    accum_energy = storage.take<double>(size_t(poses));
    accum_grad = storage.take<AccumReal>(Precise && deriv ? n * 3 : 0);
    if (mask & detail::kPlanSpatialMask) {
      neighbor_capacity =
          pose_neighbor_capacity(poses, blocks, "WholePosePlan neighbors");
      // Sphere (cx, cy, cz, r) + AABB (min_xyz, max_xyz) = 10 scalars/block.
      spheres = storage.take<Real>(rots * 10);
      neighbors = storage.take<int32_t>(neighbor_capacity);
    }
    if (mask & PLAN_LK_BALL) {
      lk.waters = storage.take<Real>(n * 12);
      lk.water_grad = storage.take<AccumReal>(deriv ? n * 12 : 0);
      lk.channels = storage.take<double>(deriv ? 0 : size_t(poses) * 4);
      lk.lockstep = storage.take<int32_t>(1);
    }
    if (mask & PLAN_DUNBRACK) {
      check(dun_dih >= 0, "WholePosePlan negative dun_dihedrals");
      checked_dispatch_product(int64_t(rots), dun_dih, "WholePosePlan dun");
      DunbrackWorkspace<Real>::reserve_torsions(
          storage, rots, size_t(dun_dih), deriv);
    }
  }
};

inline uint64_t whole_pose_plan_workspace_bytes(
    uint64_t mask,
    int64_t poses,
    int64_t blocks,
    int64_t atoms,
    int64_t dun_dih,
    int bits,
    bool deriv,
    bool precise) {
  auto dt = bits == 32 ? DType::F32 : DType::F64;
  return detail::dispatch_plan_mode(dt, precise, [&](auto r, auto wide) {
    using Ws = PlanWorkspace<decltype(r), decltype(wide)::value>;
    size_t bytes =
        Ws(mask, poses, blocks, atoms, dun_dih, deriv).storage.size_bytes();
    check(bytes <= INT64_MAX - 64, "WholePosePlan workspace size overflow");
    return bytes + 64;
  });
}

#ifndef __CUDACC__
namespace detail {
template <class T>
struct PlanGradients {
  T *output, *partials;
  size_t width;
  int capacity;
  PlanGradients(T* out, size_t n, int workers, std::vector<T>& pool)
      : output(out), width(n), capacity(std::max(1, workers)) {
    size_t need = width * size_t(capacity - 1);
    if (pool.size() < need) pool.resize(need);
    partials = pool.data();
  }
  T* slot(int worker) const {
    if (worker == 0 || !width) return output;
    auto* g = partials + size_t(worker - 1) * width;
    std::fill_n(g, width, T(0));
    return g;
  }
  void reduce(int used_workers) const {
    int count = std::min(used_workers, capacity) - 1;
    if (!width || count <= 0) return;
    size_t total = width * size_t(count);
    auto sum_range = [&](size_t begin, size_t end) {
      for (size_t off = 0; off < total; off += width)
        for (size_t i = begin; i < end; ++i) output[i] += partials[off + i];
    };
    constexpr size_t block = 4096;
    if (width < 2 * block || host_parallel_threads() < 2) {
      sum_range(0, width);
      return;
    }
    int chunks = int((width + block - 1) / block);
    run_host_parallel(chunks, 2, [&](int b, int e) {
      sum_range(size_t(b) * block, std::min(width, size_t(e) * block));
    });
  }
};

template <class Real, bool Precise, class RunBonded>
void run_cpu_plan(
    const PlanHeader<Device::CPU, Real>& h,
    TensorSpan a,
    const PlanWorkspace<Real, Precise>& work,
    uint64_t mask,
    TView<int32_t, 1, Device::CPU> nb,
    typename PlanWorkspace<Real, Precise>::AccumReal* grad,
    bool deriv,
    RunBonded run_bonded) {
  using A = typename PlanWorkspace<Real, Precise>::AccumReal;
  using Shard = score::common::sphere_overlap::CpuNeighborShard;
  constexpr Device D = Device::CPU;
  int64_t gn = deriv ? h.natoms : 0;
  auto& lk = work.lk;
  auto run = [&](uint64_t terms,
                 Shard sh,
                 TView<int32_t, 1, D> task_nb,
                 double* e,
                 A* g,
                 A* wg,
                 double* ch) {
    auto g2 = contiguous_view<Vec<A, 3>, 2, D>(g, {1, gn});
    if (terms & PLAN_LJLK_ELEC)
      plan_run_ljlk_elec_impl<KernelOps, D, Real, A>(
          h, a, task_nb, e, g2, deriv, sh);
    if (terms & PLAN_LK_BALL) {
      auto g1 = contiguous_view<Vec<A, 3>, 1, D>(g, {gn});
      PlanLKBallScratch<Real, A> s{lk.waters, wg, ch, lk.lockstep};
      plan_run_lk_ball_score_impl<KernelOps, D, Real, A>(
          h, a, task_nb, s, e, g1, deriv, sh.count == 1, sh);
    }
    if (terms & PLAN_HBOND)
      plan_run_hbond_impl<KernelOps, D, Real, A>(
          h, a, task_nb, e, g2, deriv, sh);
    run_bonded(terms, e, g2);
  };

  constexpr int max_pair = 32, max_hb = 16, n_bonded = 8;
  static_assert(kPlanBondedMask == ((1ULL << 11) - (1ULL << 3)));
  struct alignas(64) Task {
    uint64_t term;
    Shard shard;
  };
  std::array<Task, 2 * max_pair + max_hb + n_bonded> tasks;
  int n_tasks = 0, water_shards = 1, threads = host_parallel_threads();
  int pairs = nb.size(0) ? nb[0] : 0;
  uint64_t bonded_mask = mask & kPlanBondedMask;
  // For larger pose batches, bonded terms already parallelize across poses
  // directly into grad with zero partial copies; for 1-2 poses, overlap them
  // inside the nonbonded task pool to hide stragglers.
  bool bonded_outside = h.poses >= 4 && bonded_mask != 0;
  if (threads >= 2 && (pairs >= 64 || int64_t(h.poses) * h.blocks >= 8)) {
    auto add = [&](uint64_t term, int shards) {
      if (!(mask & term)) return;
      for (int i = 0; i < shards; ++i) tasks[n_tasks++] = {term, {i, shards}};
    };
    int pair_cap = h.poses > 1 ? max_pair : 8;
    int hb_cap = h.poses > 1 ? max_hb : 4;
    if (pairs > 0) {
      int s = std::min({threads, pair_cap, std::max(1, pairs / 64)});
      add(PLAN_LK_BALL, s);
      if (mask & PLAN_LK_BALL) water_shards = s;
      add(PLAN_LJLK_ELEC, s);
      add(PLAN_HBOND, std::min({threads, hb_cap, std::max(1, pairs / 128)}));
    } else if (nb.size(0) == 0) {
      add(PLAN_LJLK_ELEC, 1);
    }
    if (!bonded_outside) {
      for (uint64_t m = bonded_mask; m; m &= m - 1) add(m & (~m + 1), 1);
    }
  }
  if (n_tasks < 2)
    return run(
        mask, {}, nb, work.accum_energy, grad, lk.water_grad, lk.channels);

  if (water_shards > 1)
    plan_run_lk_ball_water_gen_impl<KernelOps, D, Real>(
        h, a, lk.waters, lk.lockstep);
  size_t ng = size_t(gn) * 3;
  size_t poses = size_t(h.poses);
  int n_workers = std::min(threads, n_tasks);
  if (deriv && ng > 0) {
    size_t per_worker = ng * (water_shards > 1 ? 5 : 1) * sizeof(A);
    constexpr size_t budget = size_t(128) << 20;
    int cap = std::max(8, int(budget / std::max(per_worker, size_t(1))) + 1);
    n_workers = std::min(n_workers, cap);
  }
  int water_workers = std::min(n_workers, water_shards);

  thread_local std::vector<A> grad_pool, water_pool;
  thread_local std::vector<double> energy_pool;
  size_t energy_total = size_t(n_tasks) * poses;
  if (energy_pool.size() < energy_total) energy_pool.resize(energy_total);
  double* energies = energy_pool.data();
  std::fill_n(energies, energy_total, 0.0);
  PlanGradients<A> gradients(grad, ng, n_workers, grad_pool);
  PlanGradients<A> water(lk.water_grad, ng * 4, water_workers, water_pool);

  // Prevent inner pose/block loops from spawning nested host parallelism or
  // racing on a task's private accumulators while tasks run concurrently.
  // Static round-robin assignment keeps per-slot accumulation and reduction
  // order bit-identical across runs.
  run_host_parallel(n_workers, 2, [&](int b, int e) {
    HostParallelScope serial(HostParallelHook{});
    thread_local std::vector<double> ch_buf;
    thread_local std::vector<int32_t> nb_buf;
    for (int w = b; w < e; ++w) {
      A* g = gradients.slot(w);
      A* wg = (deriv && (mask & PLAN_LK_BALL) && w < water_workers)
                  ? water.slot(w)
                  : nullptr;
      for (int i = w; i < n_tasks; i += n_workers) {
        auto& t = tasks[i];
        double* ch = nullptr;
        if (!deriv && t.term == PLAN_LK_BALL) {
          size_t n_ch = poses * 4;
          if (ch_buf.size() < n_ch) ch_buf.resize(n_ch);
          std::fill_n(ch_buf.data(), n_ch, 0.0);
          ch = ch_buf.data();
        }
        // For multi-pose batches, launch_precomputed_block_neighbors partitions
        // ascending neighbor lists by pose and ignores CpuNeighborShard.
        // Passing this shard's contiguous slice preserves exact ascending order
        // while evenly balancing pairs across heterogeneous poses.
        TView<int32_t, 1, D> task_nb = nb;
        if (h.poses > 1 && t.shard.count > 1 && pairs > 0) {
          int width = pairs / t.shard.count;
          int extra = pairs % t.shard.count;
          int first = t.shard.index * width + std::min(t.shard.index, extra);
          int len = width + (t.shard.index < extra);
          if (nb_buf.size() < size_t(len) + 1) nb_buf.resize(size_t(len) + 1);
          nb_buf[0] = len;
          if (len > 0)
            std::copy_n(nb.data() + 1 + first, len, nb_buf.data() + 1);
          task_nb = contiguous_view<int32_t, 1, D>(nb_buf.data(), {len + 1});
        }
        run(t.term,
            t.shard,
            task_nb,
            energies + size_t(i) * poses,
            g,
            t.term == PLAN_LK_BALL ? wg : nullptr,
            ch);
      }
    }
  });
  for (int i = 0; i < n_tasks; ++i) {
    const double* te = energies + size_t(i) * poses;
    for (size_t p = 0; p < poses; ++p) work.accum_energy[p] += te[p];
  }
  gradients.reduce(n_workers);
  if (deriv && water_shards > 1) {
    water.reduce(water_workers);
    auto g1 = contiguous_view<Vec<A, 3>, 1, D>(grad, {h.natoms});
    plan_run_lk_ball_water_bwd_impl<KernelOps, D, Real, A>(
        h, a, lk.water_grad, lk.lockstep, g1);
  }
  if (bonded_outside) {
    auto g2 = contiguous_view<Vec<A, 3>, 2, D>(grad, {1, gn});
    run_bonded(bonded_mask, work.accum_energy, g2);
  }
}
}  // namespace detail
#endif

template <Device D, typename Real, bool Precise>
void execute_whole_pose_plan_typed(
    void* stream_ptr,
    TensorSpan a,
    TensorRef energy_out,
    const TensorRef* grad_out,
    TensorRef ws_ref,
    uint64_t term_mask,
    uint64_t flags,
    double shared_reach) {
  using AccumReal = std::conditional_t<Precise, double, Real>;
  using Ws = PlanWorkspace<Real, Precise>;
  using score::common::checked_dispatch_product;
  using score::common::checked_dispatch_size;
  bool deriv = grad_out != nullptr;
  auto h = bind_plan_header<D, Real>(a, term_mask, flags);
  require_shape(energy_out, ElemSpec<Real>::dtype, {h.poses});
  if (grad_out)
    require_shape(*grad_out, ElemSpec<Real>::dtype, {h.poses, h.atoms, 3});
  check(
      ws_ref.dtype == DType::U8 && ws_ref.ndim == 1 && ws_ref.shape[0] >= 0
          && (ws_ref.data != nullptr || ws_ref.size_bytes() == 0),
      "WholePosePlan workspace must be 1D uint8 buffer");
  bool has_spatial = (term_mask & detail::kPlanSpatialMask) != 0;
  if (has_spatial)
    check(
        std::isfinite(shared_reach) && shared_reach > 0.0,
        "WholePosePlan shared_reach must be finite and positive");
  int64_t dd = h.layout.dun_dihedrals;
  auto mk_ws = [&](void* p) {
    return Ws(term_mask, h.poses, h.blocks, h.atoms, dd, deriv, p);
  };
  uintptr_t raw = reinterpret_cast<uintptr_t>(ws_ref.data);
  uintptr_t aligned = align_bytes<64>(raw);
  size_t pad = size_t(aligned - raw),
         need = mk_ws(nullptr).storage.size_bytes();
  check(
      ws_ref.size_bytes() >= pad && ws_ref.size_bytes() - pad >= need,
      "WholePosePlan workspace buffer too small");
  auto work = mk_ws(reinterpret_cast<void*>(aligned));

#ifdef __CUDACC__
  cudaStream_t main_stream = static_cast<cudaStream_t>(stream_ptr);
  detail::StreamScope main_scope(main_stream);
#else
  (void)stream_ptr;
#endif
  ContextManager ctx;
  LAUNCH_BOX_128;

  // Step 0: Single fused init/zero kernel for all accumulators & LKBall.
  auto prod = [](int64_t x, int64_t y, const char* msg) {
    return size_t(checked_dispatch_product(x, y, msg));
  };
  bool has_lk = (term_mask & PLAN_LK_BALL) != 0;
#ifdef TMOL_METAL_OFFLOAD
  std::unique_ptr<MetalPairs> pairs;
  if constexpr (std::is_same_v<AccumReal, float>) {
    // The two sphere passes pay off for large, unmasked single-thread
    // plans. Launch before initialization to skip the host water scratch.
    if ((flags & PLAN_ALLOW_METAL) && has_spatial && h.natoms && h.rots >= 1536
        && h.blocks >= 32 && !h.movable.size(0)
        && detail::host_parallel_threads() == 1) {
      pairs = launch_metal_pairs(h, a, {}, deriv, has_lk, shared_reach);
      if (pairs) {
        term_mask &= ~detail::kPlanSpatialMask;
        has_spatial = has_lk = false;
      }
    }
  }
#endif
  size_t n_e = size_t(h.poses);
  size_t n_g = deriv ? prod(h.natoms, 3, "WholePosePlan grad") : 0;
  size_t n_lk_w = has_lk ? prod(h.natoms, 12, "WholePosePlan lk waters") : 0;
  size_t n_ch = (has_lk && !deriv) ? prod(h.poses, 4, "WholePosePlan lk e") : 0;
  int n_init = checked_dispatch_size(
      int64_t(std::max({n_e, n_g, n_lk_w, n_ch, size_t(1)})),
      "WholePosePlan init");
  double* acc_e = work.accum_energy;
  AccumReal* acc_g_ptr = !deriv    ? nullptr
                         : Precise ? work.accum_grad
                                   : static_cast<AccumReal*>(grad_out->data);
  auto lk = work.lk;
  const Real* lk_user_w = h.weights.data() + 5;
  int64_t poses = h.poses;
  auto par = [&](int n, auto fn) {
    KernelOps<D>::template forall_independent<launch_t>(ctx, n, fn);
  };
  par(n_init, [=] TMOL_DEVICE_FUNC(int i) {
    size_t idx = size_t(i);
    if (idx < n_e) acc_e[idx] = 0.0;
    if (idx < n_g) acc_g_ptr[idx] = AccumReal(0);
    if (idx < n_lk_w) {
      lk.waters[idx] = std::numeric_limits<Real>::quiet_NaN();
      if (deriv) lk.water_grad[idx] = AccumReal(0);
    }
    if (idx < n_ch) lk.channels[idx] = 0.0;
    if (has_lk && idx == 0) lk.lockstep[0] = -1;
  });

  auto run_bonded = [&](uint64_t terms,
                        double* energy,
                        TView<Vec<AccumReal, 3>, 2, D> g2) {
    Views<D> in{a};
    ContextManager mgr;
    auto e = contiguous_view<double, 4, D>(energy, {1, h.poses, 1, 1});
    auto w = [&](int b, int n) {
      return contiguous_view<Real, 1, D>(
          const_cast<Real*>(h.weights.data()) + b, {n});
    };
    const auto& ly = h.layout;
    const auto& ap = h.atom_paths;
    const auto& ds = h.atom_downstream;
    using Ds = Disulfide;
    using Mc = MetalCoordination;
#define TMOL_GO(B, FN, T, F, X, W, N)               \
  if (terms & PLAN_##B)                             \
  FN<KernelOps, D, Real>(                           \
      mgr,                                          \
      h,                                            \
      bind_##T##_tables<D, Real>(in.tail(ly.F), X), \
      deriv,                                        \
      e,                                            \
      g2,                                           \
      w(W, N))
#define TMOL_GK(B, K, T, F, X, W, N) \
  TMOL_GO(B, K##Kernel::launch, T, F, X, W, N)
    TMOL_GK(CARTBONDED, CartBonded, cartbonded, cart, ap, 9, 5);
    TMOL_GK(DUNBRACK, Dunbrack, dunbrack, dun, ds, 14, 3);
    TMOL_GK(BACKBONE, BackboneTorsion, backbone, backbone, ds, 17, 2);
    TMOL_GK(GENBONDED, GenBonded, genbonded, gen, ap, 19, 1);
    TMOL_GO(DISULFIDE, Ds::launch_plan, disulfide_plan, disulfide, ds, 21, 1);
    TMOL_GO(METAL, Mc::launch_plan, metal, metal, h.ports, 22, 1);
#undef TMOL_GK
#undef TMOL_GO
    if (terms & PLAN_NA_TORSION) {
      TensorSpan na{a.ptr + ly.na_torsion, 23};
      NaTorsionKernel::launch_plan<KernelOps, D, Real>(
          mgr, h, na, deriv, energy, g2, w(23, 2));
    }
    if (terms & PLAN_CONSTRAINT)
      ConstraintPlanKernel::launch_plan<KernelOps, D, Real>(
          mgr, h, in.tail(ly.constraint), deriv, energy, g2, w(25, 1));
  };

  bool use_hb = (term_mask & PLAN_HBOND) != 0;
  bool skip_nb = has_spatial && h.blocks == 1 && h.movable.size(0) == 0
                 && !has_lk && !use_hb;
  TView<int32_t, 1, D> neighbors{};
  auto build_neighbors = [&] {
    if (!has_spatial || skip_nb) return;
    neighbors = contiguous_view<int32_t, 1, D>(
        work.neighbors, {int64_t(work.neighbor_capacity)});
    auto sph =
        contiguous_view<Real, 3, D>(work.spheres, {h.poses, h.blocks, 10});
    compute_pose_block_neighbors<KernelOps, D, Real>(
        ctx,
        h.xyz,
        h.coord_offset,
        h.block_ind,
        h.pose_ind,
        h.type_ind,
        h.type_n_atoms,
        h.block_type,
        sph,
        neighbors,
        Real(shared_reach),
        h.movable);
  };

#ifdef __CUDACC__
  static_assert(D == Device::CUDA, "CUDA translation unit executes CUDA plan");
  {
    using detail::check_cuda;
    using Pool = detail::CudaWorkerPool;
    bool use_lj = (term_mask & PLAN_LJLK_ELEC) != 0;
    auto g2 = contiguous_view<Vec<AccumReal, 3>, 2, D>(
        acc_g_ptr, {1, deriv ? h.natoms : 0});
    const Real* hb_b =
        (has_spatial && !skip_nb && h.blocks > 1) ? work.spheres : nullptr;
    PlanNonbondedCuda<Real, AccumReal> pairs{
        h, a, neighbors, hb_b, lk, acc_e, g2, deriv};
    bool use_bd = (term_mask & detail::kPlanBondedMask) != 0;
    int groups = int(has_lk) + int(use_lj) + int(use_hb) + int(use_bd);
    bool multi = groups >= 2
                 && (!detail::is_stream_capturing(main_stream)
                     || int64_t(h.poses) * h.blocks >= 192);
    auto pool = multi ? Pool::instance().acquire() : Pool::Lease{};
    if (pool
        && cudaEventRecord(pool->ev[Pool::kFork], main_stream) == cudaSuccess) {
      auto* ev = pool->ev;
      struct Guard {
        cudaStream_t ms;
        Pool::Entry* e;
        bool pending[Pool::kWorkers] = {};
        ~Guard() {
          for (int i = 0; i < Pool::kWorkers; ++i)
            if (pending[i]) {
              cudaEventRecord(e->ev[i], e->streams[i]);
              cudaStreamWaitEvent(ms, e->ev[i], 0);
            }
        }
      } fj{main_stream, pool.get()};
      auto wait = [&](cudaStream_t s, int id) {
        check_cuda(cudaStreamWaitEvent(s, ev[id], 0));
      };
      auto rec = [&](cudaStream_t s, int id) {
        check_cuda(cudaEventRecord(ev[id], s));
      };
      auto fork = [&](int i, int ready, int done, auto fn) {
        auto s = pool->streams[i];
        wait(s, ready);
        fj.pending[i] = true;
        detail::StreamScope scope(s);
        fn();
        rec(s, done);
      };
      if (use_bd)
        fork(2, Pool::kFork, 2, [&] { run_bonded(term_mask, acc_e, g2); });
      if (has_lk)
        fork(1, Pool::kFork, Pool::kWater, [&] { pairs.generate_waters(); });
      if (skip_nb) {
        if (use_lj) pairs.ljlk_elec();
      } else {
        build_neighbors();
        if (use_lj || use_hb) rec(main_stream, Pool::kNb);
        if (use_lj) fork(0, Pool::kNb, 0, [&] { pairs.ljlk_elec(); });
        if (use_hb) fork(1, Pool::kNb, 1, [&] { pairs.hbond(); });
        if (has_lk) {
          wait(main_stream, Pool::kWater);
          fj.pending[1] = use_hb;
          pairs.lk_ball(false);
        }
      }
      for (int i = 0; i < Pool::kWorkers; ++i)
        if (fj.pending[i]) {
          wait(main_stream, i);
          fj.pending[i] = false;
        }
    } else {
      build_neighbors();
      if (has_lk) pairs.lk_ball(true);
      if (use_lj) pairs.ljlk_elec();
      if (use_hb) pairs.hbond();
      if (use_bd) run_bonded(term_mask, acc_e, g2);
    }
  }
#else
  build_neighbors();
#ifdef TMOL_METAL_OFFLOAD
  if constexpr (std::is_same_v<AccumReal, float>) {
    constexpr uint64_t other_pairs = PLAN_LJLK_ELEC | PLAN_HBOND;
    if ((flags & PLAN_ALLOW_METAL) && (term_mask & (other_pairs | PLAN_LK_BALL))
        && h.natoms && neighbors.size(0) && neighbors[0] > 0) {
      // When the host can overlap LK-ball with the other Metal terms,
      // keep it there for small batches and multi-threaded executors.
      bool water = (term_mask & PLAN_LK_BALL)
                   && (!(term_mask & other_pairs)
                       || (detail::host_parallel_threads() == 1
                           && neighbors[0] >= 4096));
      pairs = launch_metal_pairs(h, a, neighbors, deriv, water, shared_reach);
      if (pairs) term_mask &= ~(other_pairs | (water ? PLAN_LK_BALL : 0));
    }
  }
#endif
  detail::run_cpu_plan(
      h, a, work, term_mask, neighbors, acc_g_ptr, deriv, run_bonded);
#ifdef TMOL_METAL_OFFLOAD
  if constexpr (std::is_same_v<AccumReal, float>) {
    if (pairs) pairs->accumulate(acc_e, acc_g_ptr);
  }
#endif
#endif

  // Step 3: Single fused finalize kernel (energy + ref + offset + grad cast).
  Real* out_e = static_cast<Real*>(energy_out.data);
  Real* out_g =
      (Precise && deriv) ? static_cast<Real*>(grad_out->data) : nullptr;
  const AccumReal* src_g = (Precise && deriv) ? work.accum_grad : nullptr;
  const Real* ref_e = (flags & PLAN_HAS_REF) ? h.ref_energies.data() : nullptr;
  const Real* off_e =
      (flags & PLAN_HAS_OFFSET) ? h.frozen_offset.data() : nullptr;
  const Real* w_ref_ptr = h.weights.data() + 20;
  int n_fin = checked_dispatch_size(
      int64_t(std::max(n_e, (Precise && deriv) ? n_g : size_t(0))),
      "WholePosePlan finalize");
  par(n_fin, [=] TMOL_DEVICE_FUNC(int i) {
    size_t idx = size_t(i);
    if (idx < n_e) {
      double v = acc_e[idx];
      if (D == Device::CUDA && n_ch) v += lk.energy(lk_user_w, poses, idx);
      if (ref_e) v += double(*w_ref_ptr) * double(ref_e[idx]);
      if (off_e) v += double(off_e[idx]);
      out_e[idx] = Real(v);
    }
    if (src_g && idx < n_g) out_g[idx] = Real(src_g[idx]);
  });
}

template <Device D>
void execute_whole_pose_plan(
    void* s,
    TensorSpan a,
    TensorRef e,
    const TensorRef* g,
    TensorRef ws,
    uint64_t mask,
    uint64_t flags,
    double reach,
    bool precise) {
  check(!a.empty(), "WholePosePlan requires operands");
  detail::dispatch_plan_mode(a[0].dtype, precise, [&](auto r, auto wide) {
    execute_whole_pose_plan_typed<D, decltype(r), decltype(wide)::value>(
        s, a, e, g, ws, mask, flags, reach);
  });
}

}  // namespace tmol::kernels
