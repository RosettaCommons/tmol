#pragma once
// The caller owns the graph, workspace and outputs until its stream finishes.
// CPU callbacks are synchronous.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <tmol/kernels/stage_adapter.hh>
#include <tmol/pack/compiled/annealer_policy.hh>
#ifdef __CUDACC__
#include <tmol/pack/compiled/cuda_annealer.cuh>
#else
#include <tmol/pack/compiled/annealer_cpu_funnel.hh>
#endif

namespace tmol::kernels {

template <Device D>
struct AnnealInvocation;

#ifdef __CUDACC__
template <>
struct AnnealInvocation<Device::CUDA> {
  static constexpr Device D = Device::CUDA;
  const pack::compiled::CudaInteractionGraph<D, int32_t, float>* graph;
  pack::compiled::CudaAnnealerWorkspace* workspace;
  const uint64_t* seeds;
  TView<float, 2, D> scores;
  TView<int32_t, 3, D> assignments;
  bool per_pose;
};
#else
template <>
struct AnnealInvocation<Device::CPU> {
  const pack::compiled::CpuAnnealerContext* context;
  // Null for a single trajectory.
  pack::compiled::CpuFunnelWorkspace* workspace;
  uint64_t seed;
};
#ifdef TMOL_METAL_OFFLOAD
bool anneal_metal(const AnnealInvocation<Device::CPU>&, int, int);
#endif
#endif

extern "C" {
#if defined(__APPLE__) && !defined(__CUDACC__)
__attribute__((visibility("default"))) int tmol_cpu_anneal_metal_v1(
    StageExecutor,
    const AnnealInvocation<Device::CPU>*,
    int,
    int,
    bool*,
    char*,
    size_t);
#endif
__attribute__((visibility("default"))) int tmol_cpu_anneal_v1(
    StageExecutor, const AnnealInvocation<Device::CPU>*, char*, size_t);
__attribute__((visibility("default"))) int tmol_cuda_anneal_v1(
    StageExecutor, const AnnealInvocation<Device::CUDA>*, char*, size_t);
}

template <Device D>
void execute_anneal(const AnnealInvocation<D>& call) {
  using namespace pack::compiled;
#ifdef __CUDACC__
  static_assert(D == Device::CUDA);
  check(
      call.graph && call.workspace,
      "missing CUDA annealing graph or workspace");
  auto launch = [&](auto width) {
    run_cuda_annealer<decltype(width)::value>(
        detail::tu_cuda_stream(),
        *call.graph,
        call.seeds,
        *call.workspace,
        call.scores,
        call.assignments,
        call.per_pose);
  };
  switch (call.graph->chunk_size_) {
    case 16:
      return launch(std::integral_constant<int, 16>{});
    case 32:
      return launch(std::integral_constant<int, 32>{});
    default:
      return launch(std::integral_constant<int, 0>{});
  }
#else
  static_assert(D == Device::CPU);
  check(call.context, "missing CPU annealing context");
  if (call.workspace)
    run_cpu_funnel(*call.context, *call.workspace, call.seed);
  else
    run_cpu_annealer(*call.context, call.seed);
#endif
}

template <Device D>
void run_anneal(const AnnealInvocation<D>& call) {
  if constexpr (!shared_stages<D>)
    execute_anneal(call);
  else if constexpr (D == Device::CUDA)
    call_stage_entry<D>(tmol_cuda_anneal_v1, &call);
  else
    call_stage_entry<D>(tmol_cpu_anneal_v1, &call);
}

template <Device D, template <class, size_t, Device> class Pack, class Inputs>
std::pair<Pack<float, 2, D>, Pack<int32_t, 3, D>> run_anneal_core(
    int64_t max_rotamers,
    int64_t chunk_size,
    int64_t n_trajectories,
    Inputs const& in,
    TensorRef const& seeds,
    bool allow_metal = false) {
  using namespace pack::compiled;
  using I = int32_t;
  auto pn = in.template v<I, 1>(0, {-1});
  int64_t const P = pn.size(0);
  auto np = in.template v<I, 1>(1, {P});
  auto op = in.template v<I, 1>(2, {P});
  auto nr = in.template v<I, 2>(3, {P, -1});
  int64_t const res = nr.size(1);
  auto ob = in.template v<I, 2>(4, {P, res});
  auto rr = in.template v<I, 1>(5, {-1});
  int64_t const R = rr.size(0);
  int64_t const pr =
      score::common::checked_dispatch_product(P, res, "anneal poses*res");
  auto row = in.template v<int64_t, 1>(6, {pr + 1});
  auto nb = in.template v<I, 1>(7, {-1});
  int64_t const E = nb.size(0);
  auto nc = in.template v<int64_t, 1>(8, {E});
  auto co = in.template v<int64_t, 1>(9, {-1});
  auto e1 = in.template v<float, 1>(10, {R});
  auto e2 = in.template v<float, 1>(11, {-1});

  if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
    check(
        max_rotamers >= 0 && max_rotamers <= INT32_MAX / 2,
        "CUDA annealer rotamer maximum exceeds dispatch capacity");
    constexpr size_t phases = 3 * sizeof(uint64_t);
    size_t const bytes = seeds.size_bytes();
    bool const per_pose = P > 1 && bytes == size_t(P) * phases;
    check(
        seeds.data && (per_pose || bytes == phases)
            && reinterpret_cast<uintptr_t>(seeds.data) % alignof(uint64_t) == 0,
        "anneal CUDA requires three aligned phase seeds, shared or per pose");
    AnnealerTrajectoryCounts cnt{int(n_trajectories)};
    auto sc = Pack<float, 2, D>::empty({P, cnt.final});
    auto asg = Pack<int32_t, 3, D>::zeros({P, cnt.final, res});
    auto mk_ws = [&](void* d, int64_t sz) {
      return CudaAnnealerWorkspace(P, res, R, nb.size(0), d, sz, cnt.high);
    };
    size_t wb = size_t(mk_ws(nullptr, -1).bytes);
    auto wbuf = Pack<uint8_t, 1, D>::empty({int64_t(wb)});
    auto ws = mk_ws(wbuf.view.data(), wb);
    auto cs32 = int32_t(chunk_size);
    auto rev = ws.reverse_offsets;
    CudaInteractionGraph<D, int, float> g{
        pn, np, op, nr, ob, rr, cs32, row, nb, nc, rev, co, e1, e2};
    auto* sd = static_cast<uint64_t const*>(seeds.data);
    run_anneal<D>({&g, &ws, sd, sc.view, asg.view, per_pose});
    return {std::move(sc), std::move(asg)};
#else
    throw std::runtime_error(
        "CUDA run_anneal_core called without CUDA support");
#endif
  } else {
#ifndef __CUDACC__
    check(
        max_rotamers >= 0 && max_rotamers <= INT32_MAX
            && n_trajectories <= INT32_MAX,
        "annealing dimensions exceed int32");
    uint64_t seed;
    check(
        seeds.data && seeds.size_bytes() == sizeof(seed),
        "anneal CPU requires an 8-byte seed");
    std::memcpy(&seed, seeds.data, sizeof(seed));
    AnnealerTrajectoryCounts cnt(int(n_trajectories), true);
    bool const funnel =
        detail::host_parallel_threads() >= FunnelSchedule::min_cpu_threads;
    int fn = funnel ? cnt.final : 1;
    auto sc = Pack<float, 2, D>::empty({P, fn});
    using Assignments = Pack<int32_t, 3, D>;
    // The funnel clears padding itself. The single schedule writes active
    // residues only, and initializes its own scratch before use.
    auto asg = funnel ? Assignments::empty({P, fn, res})
                      : Assignments::zeros({P, fn, res});
    CpuInteractionGraph g0{nr, ob, row, nc, co, nb, e1, e2, int(chunk_size)};
    CpuAnnealerContext c{g0, pn, np, op, rr, {}, sc.view, {}, asg.view};
#ifdef __APPLE__
    // Let Metal own its persistent trajectory buffers. Allocate CPU
    // workspace only if the device or requested schedule is unavailable.
    if (allow_metal) {
      AnnealInvocation<D> call{&c, nullptr, seed};
#ifdef TMOL_METAL_OFFLOAD
      if (anneal_metal(call, cnt.high, int(max_rotamers)))
        return {std::move(sc), std::move(asg)};
#else
      if constexpr (shared_stages<D>) {
        bool ran = false;
        call_stage_entry<D>(
            tmol_cpu_anneal_metal_v1, &call, cnt.high, int(max_rotamers), &ran);
        if (ran) return {std::move(sc), std::move(asg)};
      }
#endif
    }
#endif
    if (funnel) {
      size_t wb = size_t(CpuFunnelWorkspace(P, res, cnt.high).bytes);
      auto wbuf = Pack<uint8_t, 1, D>::empty({int64_t(wb)});
      CpuFunnelWorkspace ws(P, res, cnt.high, wbuf.view.data(), wb);
      run_anneal<D>({&c, &ws, seed});
    } else {
      auto cur = Assignments::empty({P, 1, res});
      auto rscr = Pack<int32_t, 1, D>::empty({R});
      c.current_rotamer_assignments = cur.view;
      c.quench_order = rscr.view;
      run_anneal<D>({&c, nullptr, seed});
    }
    return {std::move(sc), std::move(asg)};
#else
    throw std::runtime_error("CPU run_anneal_core called from CUDA TU");
#endif
  }
}

}  // namespace tmol::kernels
