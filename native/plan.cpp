#include "plan.h"

#include <cstdio>
#include <iterator>
#include <memory>
#include <tmol/kernels/anneal.hh>
#include <tmol/kernels/optimization.impl.hh>
#include <tmol/kernels/plan_adapter.hh>
#include <tmol/kernels/grid_adapter.hh>
#include <tmol/kernels/stage_adapter.hh>
#include <tmol/kernels/whole_pose_plan.hh>
#include <tmol/kernels/hbond_topology.hh>
#ifndef __CUDACC__
#include <tmol/kernels/host_ops.impl.hh>
#include "packing.hh"
#endif

using namespace tmol::kernels;

static_assert(PLAN_ALLOW_METAL == TMOL_PLAN_ALLOW_METAL);
#ifndef TMOL_METAL_OFFLOAD
uint64_t tmol_plan_metal_submissions() { return 0; }
int tmol_plan_metal_available() { return 0; }
#endif

struct TmolPlan {
  std::vector<TensorRef> refs;
  uint64_t terms, flags;
  double reach;
  bool precise;
  size_t scratch;
  TensorSpan inputs() const { return {refs.data(), refs.size()}; }
};

namespace {
#ifdef __CUDACC__
constexpr Device target = Device::CUDA;
#else
constexpr Device target = Device::CPU;
#endif

template <class F>
int boundary(char* error, size_t capacity, F fn) noexcept {
  auto fail = [&](const char* msg) {
    if (error && capacity) std::snprintf(error, capacity, "%s", msg);
    return 1;
  };
  try {
    fn();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  } catch (...) {
    return fail("unknown native execution error");
  }
}

TensorRef view(const TmolBuffer& b) {
  TensorRef ref{};
  check(b.rank <= std::size(ref.shape), "invalid tensor rank");
  ref.data = b.data;
  ref.dtype = static_cast<DType>(b.dtype);
  ref.ndim = b.rank;
  std::copy_n(b.shape, b.rank, ref.shape);
  check(
      ref.size_bytes() <= b.bytes && (b.data || !ref.size_bytes()),
      "invalid buffer extent");
  check(uintptr_t(b.data) % dtype_bytes(ref.dtype) == 0, "unaligned buffer");
  return ref;
}
void execute(const PlanInvocation& call) {
#ifdef __CUDACC__
  check(!call.host.fn, "CPU callback supplied to CUDA library");
#else
  check(!call.stream, "CUDA stream supplied to CPU library");
  detail::HostParallelScope scope(call.host);
#endif
  execute_whole_pose_plan<target>(
      call.stream,
      call.inputs,
      call.energy,
      call.gradient,
      call.scratch,
      call.terms,
      call.flags,
      call.reach,
      call.precise);
#ifdef __CUDACC__
  auto status = cudaGetLastError();
  check(status == cudaSuccess, cudaGetErrorString(status));
#endif
}
template <typename F>
void execute_stage(StageExecutor executor, F fn) {
#ifdef __CUDACC__
  detail::StreamScope scope(static_cast<cudaStream_t>(executor.stream));
#else
  detail::HostParallelScope scope(executor.host);
#endif
  fn();
#ifdef __CUDACC__
  detail::check_cuda(cudaGetLastError());
#endif
}
}  // namespace

namespace tmol::kernels {
#ifdef __CUDACC__
int tmol_cuda_lbfgs_v1(
#else
int tmol_cpu_lbfgs_v1(
#endif
    StageExecutor executor,
    const LbfgsCall* call,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(call, "missing L-BFGS stage");
    execute_stage(executor, [&] { execute_lbfgs<target>(*call); });
  });
}

#ifdef __CUDACC__
int tmol_cuda_armijo_v1(
#else
int tmol_cpu_armijo_v1(
#endif
    StageExecutor executor,
    const StageCtx* ctx,
    double first,
    double second,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(ctx, "missing Armijo stage");
    execute_stage(executor, [&] {
      ArmijoStage::run<KernelOps, target>(*ctx, first, second);
    });
  });
}

#ifdef __CUDACC__
int tmol_cuda_grid_v1(
#else
int tmol_cpu_grid_v1(
#endif
    StageExecutor executor,
    const StageCtx* ctx,
    double spacing,
    double penalty,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(ctx, "missing grid stage");
    execute_stage(executor, [&] {
      execute_grid<KernelOps, target>(*ctx, spacing, penalty);
    });
  });
}

#ifdef __CUDACC__
uint64_t tmol_cuda_workspace_v1(
#else
uint64_t tmol_cpu_workspace_v1(
#endif
    uint64_t terms,
    int64_t poses,
    int64_t blocks,
    int64_t atoms,
    int64_t dihedrals,
    int bits,
    bool deriv,
    bool precise) {
  // Match the XLA workspace ABI. Valid sizes are bounded by INT64_MAX.
  uint64_t bytes;
  auto failed = boundary(nullptr, 0, [&] {
    bytes = whole_pose_plan_workspace_bytes(
        terms, poses, blocks, atoms, dihedrals, bits, deriv, precise);
  });
  return failed ? UINT64_MAX : bytes;
}

#ifdef __CUDACC__
int tmol_cuda_structure_v1(
#else
int tmol_cpu_structure_v1(
#endif
    StageExecutor executor,
    StructureOp kind,
    const StageCtx* ctx,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(ctx, "missing structure stage");
    execute_stage(executor, [&] {
      switch (kind) {
        case StructureOp::Leaf:
          return LeafAtomStage::run<KernelOps, target>(*ctx);
        case StructureOp::Histidine:
          return HistidineStage::run<KernelOps, target>(*ctx);
        case StructureOp::Hydrogen:
          return HydrogenStage::run<KernelOps, target>(*ctx);
        case StructureOp::Hydrogen64:
          return HydrogenStage::run<KernelOps, target, int64_t>(*ctx);
        case StructureOp::NaTopology:
          return NaRotamerTopologyStage::run<KernelOps, target>(*ctx);
        case StructureOp::NaTopology64:
          return NaRotamerTopologyStage::run<KernelOps, target, int64_t>(*ctx);
        case StructureOp::HBondBases:
          return HBondBaseIndicesStage::run<KernelOps, target>(*ctx);
      }
      throw std::invalid_argument("unknown structure stage");
    });
  });
}

#ifndef __CUDACC__
int tmol_cpu_rotamer_radial_v1(
    StageExecutor executor,
    const StageCtx* ctx,
    double reach,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(ctx, "missing weighted rotamer stage");
    execute_stage(executor, [&] {
      RotamerRadialStage::run<KernelOps, target>(*ctx, reach);
    });
  });
}
#endif

#ifdef __CUDACC__
int tmol_cuda_packing_v1(
#else
int tmol_cpu_packing_v1(
#endif
    StageExecutor executor,
    const PackingInvocation* call,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(call && call->context, "missing packing stage");
    execute_stage(executor, [&] {
      dispatch_real_bool(
          require_real(call->context->a[0]),
          call->wide,
          [&](auto r, auto wide) {
            using Index =
                std::conditional_t<decltype(wide)::value, int64_t, int32_t>;
            execute_packing<target, Index, decltype(r)>(*call);
          });
    });
  });
}

#if defined(__APPLE__) && !defined(__CUDACC__)
int tmol_cpu_anneal_metal_v1(
    StageExecutor,
    const AnnealInvocation<target>* call,
    int trajectories,
    int maximum,
    bool* ran,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(call && call->context && ran, "missing Metal annealing stage");
#ifdef TMOL_METAL_OFFLOAD
    *ran = anneal_metal(*call, trajectories, maximum);
#else
    *ran = false;
#endif
  });
}
#endif

#ifdef __CUDACC__
int tmol_cuda_anneal_v1(
#else
int tmol_cpu_anneal_v1(
#endif
    StageExecutor executor,
    const AnnealInvocation<target>* call,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(call, "missing annealing stage");
    execute_stage(executor, [&] { execute_anneal(*call); });
  });
}

#ifdef __CUDACC__
int tmol_cuda_scan_v1(
#else
int tmol_cpu_scan_v1(
#endif
    StageExecutor executor,
    const ScanInvocation* scan,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(scan, "missing kinematic scan");
    execute_stage(executor, [&] {
      dispatch_real_bool(
          require_real(scan->result),
          scan->derivative,
          [&](auto real, auto deriv) {
            execute_kinematic_scan<
                target,
                decltype(real),
                decltype(deriv)::value>(
                scan->inputs,
                scan->result,
                scan->outputs,
                scan->generations,
                scan->count,
                scan->poses,
                scan->atoms_per_pose);
          });
    });
  });
}

#ifdef __CUDACC__
int tmol_cuda_plan_v1(
#else
int tmol_cpu_plan_v1(
#endif
    const PlanInvocation* call, char* error, size_t capacity) {
  return boundary(error, capacity, [&] {
    check(call, "missing plan invocation");
    execute(*call);
  });
}
}  // namespace tmol::kernels

#ifndef __CUDACC__
double tmol_cpu_hbond_reach_v1() {
  return tmol::score::hbond::potentials::hbond_neighbor_reach();
}

template <typename F>
static int host_stage(
    const TmolBuffer* inputs,
    size_t count,
    const TmolBuffer* outputs,
    size_t nout,
    char* error,
    size_t capacity,
    F run) {
  return boundary(error, capacity, [&] {
    TensorRef in[18], out[4];
    check(
        (!count || inputs) && count <= std::size(in) && outputs && nout
            && nout <= std::size(out),
        "invalid host stage buffers");
    for (size_t i = 0; i < count; ++i) in[i] = view(inputs[i]);
    for (size_t i = 0; i < nout; ++i) out[i] = view(outputs[i]);
    run(StageCtx{{in, count}, {out, nout}});
  });
}

int tmol_cpu_pack_v1(
    TmolReadPage read,
    void* context,
    uint64_t seed,
    int chunk_size,
    int trajectories,
    int bump_check,
    int allow_metal,
    const TmolBuffer* inputs,
    size_t count,
    const TmolBuffer* outputs,
    size_t nout,
    char* error,
    size_t capacity) {
  return host_stage(
      inputs, count, outputs, nout, error, capacity, [&](StageCtx ctx) {
        check(
            count == (read ? 1u : 3u) && nout == 2,
            "invalid sparse packing buffers");
        check(!read || !bump_check, "streamed packing cannot prune rotamers");
        auto counts = Views<target>{ctx.a}.v<int32_t, 2>(0, {-1, -1});
        auto p = counts.size(0), b = counts.size(1);
        auto cells = tmol::score::common::checked_dispatch_product(
            p, b, "packing block count");
        check(cells > 0, "empty packing layout");
        Views<target> out{ctx.out};
        auto energy = out.v<float, 1>(0, {p});
        auto selected = out.v<int32_t, 2>(1, {p, b});
        std::vector<int32_t> n(counts.data(), counts.data() + cells);
        check(*std::min_element(n.begin(), n.end()) > 0, "empty rotamer block");
        PackingLayout layout(p, std::move(n));
        auto args = layout.inputs(
            read ? TensorRef{nullptr, {3, 0}, 2, DType::I32} : ctx.a[1],
            read ? TensorRef{nullptr, {0}, 1, DType::F32} : ctx.a[2]);
        TensorSpan inputs{args.data(), args.size()};
        detail::HostParallelScope scope(detail::eager_host_parallel());
        auto page = [&](int pass, TensorRef* refs) {
          TmolBuffer ids{}, values{};
          int status = read(context, pass, &ids, &values);
          check(
              status == 0 || status == 1, "failed to read sparse packing page");
          if (!status) return false;
          refs[0] = view(ids);
          if (pass == 2) refs[1] = view(values);
          return true;
        };
        using Packing = PreparedPacking<target>;
        auto graph = read ? Packing::stream(inputs, chunk_size, page)
                          : Packing(inputs, chunk_size, bump_check);
        auto [scores, choices] = graph.anneal(
            {&seed, {1}, 1, DType::I64}, trajectories, allow_metal);
        auto const& r = graph.table.retained;
        for (int i = 0; i < p; ++i) {
          energy[i] = scores.view[i][0] + graph.table.background.view[i];
          int m = 0;
          for (int j = 0; j < b; ++j) {
            auto rot = r.fixed.view[i][j];
            if (rot < 0) {
              int choice = choices.view[i][0][m];
              check(
                  choice >= 0 && choice < r.block_rotamer_counts.view[i][m],
                  "invalid annealing assignment");
              auto offset = r.block_rotamer_offsets.view[i][m++];
              rot = r.inverse_rotamers.view[offset + choice];
            }
            selected[i][j] = rot;
          }
        }
      });
}

int tmol_cpu_grid_buffers_v1(
    int64_t operation,
    double spacing,
    double penalty,
    const TmolBuffer* inputs,
    size_t count,
    const TmolBuffer* outputs,
    size_t nout,
    char* error,
    size_t capacity) {
  return host_stage(
      inputs, count, outputs, nout, error, capacity, [&](StageCtx ctx) {
        ctx.op = operation;
        execute_grid<KernelOps, target>(ctx, spacing, penalty);
      });
}

int tmol_cpu_prepare_v1(
    TmolHostOp op,
    const TmolBuffer* inputs,
    size_t count,
    const TmolBuffer* outputs,
    size_t nout,
    char* error,
    size_t capacity) {
  return host_stage(
      inputs, count, outputs, nout, error, capacity, [&](StageCtx ctx) {
        check(nout <= 3, "invalid host preparation buffers");
        auto const out = ctx.out;
        switch (op) {
          case TMOL_HISTIDINE:
            return HistidineStage::run<KernelOps, target>(ctx);
          case TMOL_LEAF_ATOMS:
            return LeafAtomStage::run<KernelOps, target>(ctx);
          case TMOL_HYDROGEN:
            return HydrogenStage::run<KernelOps, target>(ctx);
          case TMOL_HBOND_BASES:
            check(out[0].ndim == 2, "invalid HBond base output");
            ctx.extent = out[0].shape[0];
            return HBondBaseIndicesStage::run<KernelOps, target>(ctx);
          case TMOL_SPLINE:
            check(!count && nout == 1, "expected one in-place spline table");
            return fit_spline_table(
                out[0].data, out[0].dtype, out[0].ndim, out[0].shape);
        }
        throw std::invalid_argument("unknown host preparation operation");
      });
}
#endif

int tmol_plan_prepare(
    uint32_t abi,
    const TmolBuffer* inputs,
    size_t count,
    uint64_t terms,
    uint64_t flags,
    double reach,
    int precise,
    TmolPlan** out,
    size_t* scratch,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(abi == TMOL_PLAN_ABI, "incompatible plan ABI");
    check(
        out && scratch && inputs && count >= 11 && count <= 224,
        "invalid operands");
    check(
        terms < (PLAN_CONSTRAINT << 1) && flags < (PLAN_ALLOW_METAL << 1),
        "unknown plan mask");
    auto plan = std::make_unique<TmolPlan>();
    plan->refs.reserve(count);
#ifdef __CUDACC__
    int device;
    auto status = cudaGetDevice(&device);
    check(status == cudaSuccess, cudaGetErrorString(status));
#endif
    for (size_t i = 0; i < count; ++i) {
      auto input = view(inputs[i]);
#ifdef __CUDACC__
      // Check placement once. The repeated call stays capture-safe.
      if (input.size_bytes()) {
        cudaPointerAttributes attributes{};
        status = cudaPointerGetAttributes(&attributes, input.data);
        check(status == cudaSuccess, cudaGetErrorString(status));
        check(
            attributes.type == cudaMemoryTypeDevice
                && attributes.device == device,
            "expected device memory on the current GPU");
      }
#endif
      plan->refs.push_back(input);
    }
    plan->terms = terms;
    plan->flags = flags;
    plan->reach = reach;
    plan->precise = precise != 0;
    auto span = plan->inputs();
    auto dtype = span[0].dtype;
    check(
        dtype == DType::F32 || dtype == DType::F64, "invalid coordinate dtype");
    auto layout = plan_layout(span, terms, flags);
    if (dtype == DType::F32)
      bind_plan_header<target, float>(span, terms, flags);
    else
      bind_plan_header<target, double>(span, terms, flags);
    plan->scratch = whole_pose_plan_workspace_bytes(
        terms,
        span[0].shape[0],
        span[4].shape[1],
        span[0].shape[1],
        layout.dun_dihedrals,
        dtype == DType::F32 ? 32 : 64,
        true,
        plan->precise);
    *scratch = plan->scratch;
    *out = plan.release();
  });
}

int tmol_plan_run(
    TmolPlan* plan,
    TmolExecutor executor,
    TmolBuffer coords,
    TmolBuffer energy,
    const TmolBuffer* gradient,
    void* scratch,
    size_t bytes,
    char* error,
    size_t capacity) {
  return boundary(error, capacity, [&] {
    check(
        plan && scratch && bytes >= plan->scratch && bytes <= INT64_MAX,
        "invalid plan or insufficient scratch");
    const auto& original = plan->refs[0];
    auto x = view(coords);
    require_shape(x, original.dtype, {original.shape[0], original.shape[1], 3});
    auto e = view(energy);
    TensorRef g{};
    if (gradient) g = view(*gradient);
    plan->refs[0].data = x.data;
    TensorRef work{scratch, {int64_t(bytes)}, 1, DType::U8};
    execute(
        {plan->inputs(),
         e,
         gradient ? &g : nullptr,
         work,
         plan->terms,
         plan->flags,
         plan->reach,
         plan->precise,
         executor.stream,
         {executor.parallel, executor.context, executor.threads}});
  });
}

void tmol_plan_destroy(TmolPlan* plan) { delete plan; }
