// CPU plans share the same shader sources, typed views and argument layout
// as explicit MPS tensors. Borrowed CPU arrays never outlive the FFI call.
#include "plan.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <tmol/backends/metal/pack/compiled/annealer_host.hh>
#include <tmol/backends/metal/pack/compiled/annealer_mps_kernels_source.h>
#include <tmol/backends/metal/plan.hh>
#include <tmol/backends/metal/score/common/atom_pair_mps_kernels_source.h>
#include <tmol/backends/metal/score/common/mps_launch.hh>
#include <tmol/backends/metal/score/common/pose_total_reduce_mps_kernels_source.h>
#include <tmol/backends/metal/score/common/sphere_overlap_mps_kernels_source.h>
#include <tmol/backends/metal/score/gridscore/potentials/grid_score_mps_kernels_source.h>
#include <tmol/backends/metal/score/hbond/potentials/hbond_mps_kernels_source.h>
#include <tmol/backends/metal/score/ljlk/potentials/ljlk_elec_mps_kernels_source.h>
#include <tmol/backends/metal/score/lk_ball/potentials/gen_pose_waters_mps_kernels_source.h>
#include <tmol/backends/metal/score/lk_ball/potentials/lk_ball_mps_kernels_source.h>
#include <tmol/kernels/grid.hh>
#include <tmol/kernels/anneal.hh>
#include <tmol/kernels/nonbonded_tables.hh>
#include <tmol/kernels/plan_hbond.hh>
#include <tmol/kernels/plan_lk_ball.hh>
#include <tmol/score/common/pose_total_reduce_ctx.hh>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace {
std::atomic<uint64_t> submissions{0};
}

uint64_t tmol_plan_metal_submissions() { return submissions.load(std::memory_order_relaxed); }

int tmol_plan_metal_available() {
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      return MTLCreateSystemDefaultDevice().hasUnifiedMemory;
    }
    return 0;
  }
}

namespace tmol::kernels {
namespace {
using namespace score::common;
constexpr auto CPU = Device::CPU;
using Header = PlanHeader<CPU, float>;

void check_metal(bool success, NSError* error) {
  if (!success) {
    throw std::runtime_error(
        error ? error.localizedDescription.UTF8String : "Metal command failed");
  }
}

struct Runtime {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  std::mutex mutex;
  std::unordered_map<const char*, id<MTLLibrary>> libraries;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
  // One bounded set of allocations from the last completed whole-pose call.
  // A concurrent call takes exclusive ownership or starts with empty scratch.
  std::vector<id<MTLBuffer>> scratch;

  id<MTLComputePipelineState> pipeline(const char* source, const char* name) {
    std::lock_guard lock(mutex);
    auto& p = pipelines[name];
    if (p) return p;
    auto& library = libraries[source];
    NSError* error = nil;
    if (!library) {
      // The process may be a Python interpreter built against an older SDK.
      // Its default Metal language version does not support shader lambdas.
      auto options = [MTLCompileOptions new];
      if (@available(macOS 15.0, *)) {
        options.languageVersion = MTLLanguageVersion3_2;
        // The hydrogen-bond polynomial and compensated reductions depend
        // on the residual of each separate arithmetic operation.
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
      }
      library = [device newLibraryWithSource:@(source) options:options error:&error];
      check_metal(library != nil, error);
    }
    auto fn = [library newFunctionWithName:@(name)];
    check(fn != nil, "missing Metal kernel");
    p = [device newComputePipelineStateWithFunction:fn error:&error];
    check_metal(p != nil, error);
    return p;
  }
};

Runtime* active_runtime() {
  const char* setting = std::getenv("TMOL_MPS_OFFLOAD");
  if (setting
      && (!std::strcmp(setting, "0") || !strcasecmp(setting, "false")
          || !strcasecmp(setting, "off")))
    return nullptr;
  if (@available(macOS 15.0, *)) {
    static Runtime runtime;
    if (runtime.device && runtime.device.hasUnifiedMemory) return &runtime;
  }
  return nullptr;
}

void wait_for(id<MTLCommandBuffer> command) {
  [command waitUntilCompleted];
  check_metal(command.status == MTLCommandBufferStatusCompleted, command.error);
}

struct Batch {
  Runtime& runtime;
  id<MTLCommandBuffer> command;
  id<MTLComputeCommandEncoder> encoder;
  std::unordered_map<const void*, id<MTLBuffer>> buffers;
  std::vector<id<MTLBuffer>> scratch;
  size_t cursor = 0, remaining = 0;

  explicit Batch(Runtime& rt) : runtime(rt) { begin(); }

  void borrow_scratch() {
    std::lock_guard lock(runtime.mutex);
    scratch.swap(runtime.scratch);
    remaining = 32u << 20;
  }

  void return_scratch() {
    scratch.resize(cursor);
    std::lock_guard lock(runtime.mutex);
    scratch.swap(runtime.scratch);
  }

  void begin() {
    command = [runtime.queue commandBuffer];
    encoder = [command computeCommandEncoder];
    check(encoder != nil, "unable to create Metal command encoder");
  }

  id<MTLBuffer> allocate(size_t bytes, const void* src = nullptr, int fill = 0) {
    id<MTLBuffer> b = cursor < scratch.size() ? scratch[cursor] : nil;
    if (!b || b.length != bytes)
      b = [runtime.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    check(b != nil, "unable to allocate Metal buffer");
    if (remaining && b.allocatedSize <= remaining) {
      if (cursor == scratch.size()) scratch.push_back(b);
      else scratch[cursor] = b;
      ++cursor;
      remaining -= b.allocatedSize;
    } else if (cursor < scratch.size()) {
      scratch.resize(cursor);
    }
    // Neither input addresses nor contents are stable between executions.
    if (src) {
      std::memcpy(b.contents, src, bytes);
    } else {
      std::memset(b.contents, fill, bytes);
    }
    buffers[src ? src : b.contents] = b;
    return b;
  }

  template <class Ctx>
  void encode(
      const char* source, const char* name, Ctx& ctx, size_t groups,
      id<MTLBuffer> indirect = nil) {
    encode_args(source, name, mps_collect(ctx), groups, indirect);
  }

  void encode_args(
      const char* source, const char* name, const MpsArgs& args,
      size_t groups, id<MTLBuffer> indirect = nil) {
    [encoder setComputePipelineState:runtime.pipeline(source, name)];
    [encoder setBytes:args.meta.data()
               length:args.meta.size() * sizeof(int64_t)
              atIndex:TMOL_META_BUFFER_INDEX];
    for (size_t i = 0; i < args.buffers.size(); ++i) {
      auto view = args.buffers[i];
      auto slot = i + TMOL_FIRST_VIEW_BUFFER_INDEX;
      if (!view.n_bytes) {
        int64_t placeholder = 0;
        [encoder setBytes:&placeholder length:sizeof(placeholder) atIndex:slot];
        continue;
      }
      auto b = buffers[view.data];
      if (!b || b.length < size_t(view.n_bytes)) b = allocate(view.n_bytes, view.data);
      [encoder setBuffer:b offset:0 atIndex:slot];
    }
    auto size = MTLSizeMake(TMOL_MPS_THREADGROUP_SIZE, 1, 1);
    if (indirect)
      [encoder dispatchThreadgroupsWithIndirectBuffer:indirect
                                indirectBufferOffset:0 threadsPerThreadgroup:size];
    else
      [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:size];
  }

  void submit() {
    [encoder endEncoding];
    [command commit];
    submissions.fetch_add(1, std::memory_order_relaxed);
  }
};

id<MTLBuffer> encode_neighbors(
    Batch& batch, const Header& h, float reach, TView<int32_t, 1, CPU>& nb) {
  using namespace sphere_overlap;
  auto d = checked_neighbor_dims(h.block_type);
  auto spheres = batch.allocate(10 * h.rots * sizeof(float));
  BlockSpheresCtx<CPU, float, int32_t> blocks{
      h.xyz, h.coord_offset, h.block_ind, h.pose_ind, h.type_ind, h.type_n_atoms,
      contiguous_view<float, 3, CPU>(spheres.contents, {h.poses, h.blocks, 10})};
  for (int i = 0; i < h.rots; ++i)
    checked_sphere_rot_n_atoms(blocks, i, h.poses, h.blocks);
  auto indices = batch.allocate(d.capacity * sizeof(int32_t));
  nb = contiguous_view<int32_t, 1, CPU>(indices.contents, {d.capacity});
  BlockNeighborListCtxT<TViewBinder<CPU>::template View, float, int32_t> list{
      h.block_type, blocks.block_spheres, h.movable, nb, d.max_n_blocks,
      d.n_pairs, d.n_candidates, reach};
  auto source = tmol_cpu_neighbors_shader_v1;
  batch.encode(source, "compute_block_spheres_f32", blocks, h.rots);
  constexpr size_t width = TMOL_MPS_THREADGROUP_SIZE;
  batch.encode(
      source, "detect_block_neighbor_list_f32", list, (d.n_candidates + width - 1) / width);
  auto args = batch.allocate(sizeof(MTLDispatchThreadgroupsIndirectArguments));
  auto shape = batch.runtime.pipeline(source, "block_neighbor_dispatch_args");
  [batch.encoder setComputePipelineState:shape];
  [batch.encoder setBuffer:indices offset:0 atIndex:0];
  [batch.encoder setBuffer:args offset:0 atIndex:1];
  auto one = MTLSizeMake(1, 1, 1);
  [batch.encoder dispatchThreadgroups:one threadsPerThreadgroup:one];
  return args;
}

struct PairTask : MetalPairs {
  Batch batch;
  struct Result {
    int channels, offset;
    id<MTLBuffer> energies, gradients;
    bool weighted = false;
  };
  std::vector<Result> results;
  const Header& h;

  PairTask(
      Runtime& rt, const Header& header, TensorSpan a,
      TView<int32_t, 1, CPU> nb, bool deriv, bool offload_water, float reach)
      : batch(rt), h(header) {
    batch.borrow_scratch();
    auto indirect = nb.size(0) ? nil : encode_neighbors(batch, h, reach, nb);
    auto groups = indirect ? 0 : nb[0];
    auto width = checked_dispatch_product(h.blocks, h.blocks, "Metal pair cells");
    auto count = checked_dispatch_product(width, h.poses, "Metal pair cells");
    auto encode = [&](auto& c, int channels, int offset, const char* source, const char* kernel) {
      auto cells = batch.allocate(channels * size_t(count) * sizeof(float));
      auto energies = batch.allocate(channels * h.poses * sizeof(float));
      id<MTLBuffer> gradients = nil;
      c.max_n_upper_triangle_inds =
          checked_triangular_size(h.blocks, true, "Metal atom-pair dispatch");
      c.output_block_pair_energies = true;
      c.output =
          contiguous_view<float, 4, CPU>(cells.contents, {channels, h.poses, h.blocks, h.blocks});
      if (deriv) {
        gradients = batch.allocate(channels * h.natoms * 3 * sizeof(float));
        c.dV_dcoords =
            contiguous_view<Vec<float, 3>, 2, CPU>(gradients.contents, {channels, h.natoms});
      }
      batch.encode(source, kernel, c, groups, indirect);
      PoseTotalReduceCtxT<TViewBinder<CPU>::template View, float> reduce{};
      reduce.n_cells = width;
      reduce.cells = c.output;
      reduce.totals = contiguous_view<float, 4, CPU>(energies.contents, {channels, h.poses, 1, 1});
      results.push_back({channels, offset, energies, gradients});
      batch.encode(
          tmol_cpu_reduce_shader_v1, "pose_total_reduce_f32", reduce, channels * h.poses);
    };
    if (h.layout.ljlk) {
      FusedPairContext<CPU, float> fused{};
      bind_pair_inputs(fused, h);
      bind_fused_tables<CPU, float>(fused, Views<CPU>{a}.tail(h.layout.ljlk));
      auto pair = [&](auto& c, auto params, int channels, int offset, const char* kernel) {
        bind_pair_inputs(c, h);
        c.block_type_n_interblock_bonds = fused.block_type_n_interblock_bonds;
        c.block_type_atoms_forming_chemical_bonds = fused.block_type_atoms_forming_chemical_bonds;
        c.block_type_all_atoms_ligand_typed = fused.block_type_all_atoms_ligand_typed;
        c.params = params;
        c.block_neighbors = nb;
        encode(c, channels, offset, tmol_cpu_pair_shader_v1, kernel);
      };
      using LJ = score::ljlk::potentials::AtomPairLayout;
      using Elec = score::elec::potentials::AtomPairLayout;
      AtomPairContext<LJ, CPU, float, 4> lj{};
      AtomPairContext<Elec, CPU, float, 4> elec{};
      pair(
          lj,
          fused.ljlk,
          3,
          0,
          deriv ? "ljlk_eval_energies_f32" : "ljlk_eval_energies_by_block_f32");
      pair(
          elec,
          fused.elec,
          1,
          3,
          deriv ? "elec_eval_energies_f32" : "elec_eval_energies_by_block_f32");
    }
    if (h.layout.hb) {
      score::hbond::potentials::HBondCtx<float, int32_t, CPU, 4, 1, 2> c{};
      bind_plan_hbond(c, h, a);
      c.dispatch_indices = nb;
      c.accumulate_derivs = deriv;
      // Metal reads each double as an unevaluated pair of float32 values.
      auto ptr = c.pair_polynomials.data();
      auto size = a[h.layout.hb + 15].size_bytes();
      if (size) {
        auto buffer = batch.allocate(size);
        auto out = static_cast<float*>(buffer.contents);
        auto bytes = reinterpret_cast<const char*>(ptr);
        for (size_t i = 0; i < size / sizeof(double); ++i) {
          double x;
          std::memcpy(&x, bytes + i * sizeof(double), sizeof(double));
          out[2 * i] = float(x);
          out[2 * i + 1] = float(x - out[2 * i]);
        }
        batch.buffers[ptr] = buffer;
      }
      encode(
          c,
          1,
          4,
          tmol_cpu_hbond_shader_v1,
          deriv ? "hbond_pose_eval_energies_derivs_f32" : "hbond_pose_eval_energies_f32");
    }
    if (offload_water) {
      using namespace score::lk_ball::potentials;
      using Binder = TViewBinder<CPU>;
      int32_t lockstep = -1;
      auto water = plan_bind_lk_ball_water_inputs(h, a, &lockstep);
      auto water_table = [&](int fill) {
        auto b = batch.allocate(3 * sizeof(float) * h.natoms * lk_max_n_water, nullptr, fill);
        return contiguous_view<Vec<float, 3>, 2, CPU>(b.contents, {h.natoms, lk_max_n_water});
      };
      // Absent water sites use NaN. Keep the table and all adjoints on Metal.
      WaterGenCtxT<Binder::template View, float, int32_t> build{water, water_table(0xff)};
      batch.encode(tmol_cpu_water_shader_v1, "water_gen_build_waters_f32", build, h.rots);
      LKBallCtx<float, int32_t, CPU, 4> c{};
      bind_plan_lk_ball(c, h, a, water);
      c.water_coords = build.water_coords;
      c.block_neighbors = nb;
      c.n_block_pairs = checked_triangular_size(h.blocks, true, "Metal LK-ball dispatch");
      int channels = deriv ? 1 : 4;
      auto energies = batch.allocate(channels * h.poses * sizeof(float));
      c.output = contiguous_view<float, 4, CPU>(energies.contents, {channels, h.poses, 1, 1});
      id<MTLBuffer> gradients = nil;
      if (deriv) {
        gradients = batch.allocate(3 * sizeof(float) * h.natoms);
        c.dTdV = lk_ball_weights<CPU>(h.weights.data() + 5, h.poses);
        c.dV_d_pose_coords = contiguous_view<Vec<float, 3>, 1, CPU>(gradients.contents, {h.natoms});
        c.dV_d_water_coords = water_table(0);
        batch.encode(
            tmol_cpu_lk_ball_shader_v1, "lk_ball_eval_weighted_derivs_f32", c, groups, indirect);
        WaterGenDerivCtxT<Binder::template View, float, int32_t> backward{
            water, c.dV_d_water_coords, c.dV_d_pose_coords};
        batch.encode(tmol_cpu_water_shader_v1, "water_gen_build_water_derivs_f32", backward, h.rots);
      } else {
        batch.encode(
            tmol_cpu_lk_ball_shader_v1, "lk_ball_eval_energies_by_block_f32", c, groups, indirect);
      }
      results.push_back({channels, 5, energies, gradients, deriv});
    }
    batch.submit();
  }

  void accumulate(double* energy, float* gradient) override {
    @autoreleasepool {
      wait_for(batch.command);
      for (auto& [channels, offset, energies, gradients, weighted] : results)
        for (int i = 0; i < channels; ++i) {
          auto w = weighted ? 1.0f : h.weights[offset + i];
          auto e = static_cast<float*>(energies.contents) + i * h.poses;
          for (int p = 0; p < h.poses; ++p) energy[p] += double(w) * e[p];
          if (gradients) {
            auto g = static_cast<float*>(gradients.contents) + i * h.natoms * 3;
            for (int64_t j = 0; j < h.natoms * 3; ++j) gradient[j] += w * g[j];
          }
        }
      batch.return_scratch();
    }
  }
};
}  // namespace

bool metal_rotamer_radial(FusedPairContext<CPU, float>& c) {
  @autoreleasepool {
    auto n = c.dispatch_indices.size(1);
    // Keep small pages on CPU to avoid copying the full rotamer metadata.
    if (n < 4096 || n > INT32_MAX) return false;
    auto* rt = active_runtime();
    if (!rt) return false;
    auto args = mps_collect(c);
    auto remaining = rt->device.recommendedMaxWorkingSetSize;
    for (auto v : args.buffers) {
      if (size_t(v.n_bytes) > rt->device.maxBufferLength || size_t(v.n_bytes) > remaining)
        return false;
      remaining -= v.n_bytes;
    }
    Batch batch(*rt);
    size_t bytes = n * sizeof(float);
    auto result = batch.allocate(bytes);
    batch.buffers[c.output.data()] = result;
    batch.encode_args(
        tmol_cpu_rotamer_shader_v1,
        "ljlk_elec_eval_weighted_rotamer_energies_f32", args, n);
    batch.submit();
    wait_for(batch.command);
    std::memcpy(c.output.data(), result.contents, bytes);
    return true;
  }
}

std::unique_ptr<MetalPairs> launch_metal_pairs(
    const Header& h, TensorSpan a, TView<int32_t, 1, CPU> neighbors,
    bool derivative, bool offload_water, float reach) {
  @autoreleasepool {
    auto* rt = active_runtime();
    if (!rt) return nullptr;
    // The pair shaders use dense block cells, unlike the CPU reduction.
    // Decline shapes beyond Metal's index or working-set limits before
    // allocating the first temporary buffer.
    uint64_t const cells = uint64_t(h.rots) * h.blocks;
    if (cells > INT32_MAX) return nullptr;
    uint64_t const channels = (h.layout.ljlk ? 4 : 0) + (h.layout.hb ? 1 : 0);
    uint64_t const elements = cells + h.poses + (derivative ? 3 * h.natoms : 0);
    uint64_t const water_xyz = 3ULL * h.natoms * score::lk_ball::potentials::lk_max_n_water;
    if (offload_water && water_xyz > INT32_MAX) return nullptr;
    uint64_t const water = !offload_water ? 0
        : derivative ? 2 * water_xyz + 3 * h.natoms + h.poses
                     : water_xyz + 4 * h.poses;
    uint64_t const spatial = neighbors.size(0) ? 0
        : 10 * h.rots + pose_neighbor_capacity(h.poses, h.blocks);
    uint64_t const bytes = (elements * channels + water + spatial) * sizeof(float);
    if (bytes > rt->device.maxBufferLength || bytes > rt->device.recommendedMaxWorkingSetSize)
      return nullptr;
    // The tail is capacity padding. Only upload the count and active indices.
    if (neighbors.size(0)) {
      auto const used = int64_t(neighbors[0]) + 1;
      check(used <= neighbors.size(0), "Metal neighbor count exceeds capacity");
      neighbors = contiguous_view<int32_t, 1, CPU>(neighbors.data(), {used});
    } else {
      // Only canonical whole-pose rows guarantee exclusive sphere writes.
      for (int i = 0; i < h.rots; ++i)
        if (h.type_ind[i] >= 0 && h.pose_ind[i] * h.blocks + h.block_ind[i] != i)
          return nullptr;
    }
    return std::make_unique<PairTask>(*rt, h, a, neighbors, derivative, offload_water, reach);
  }
}

template <typename Int>
bool score_metal_grid(MetalGrid<Int>& ctx, bool gradient) {
  @autoreleasepool {
    auto* rt = active_runtime();
    if (!rt) return false;
    Batch batch(*rt);
    auto energy = batch.allocate(size_t(ctx.n_items) * sizeof(float));
    batch.buffers[ctx.energy.data()] = energy;
    id<MTLBuffer> gradients = nil;
    if (gradient) {
      gradients =
          batch.allocate(size_t(ctx.coords.size(0)) * ctx.coords.size(1) * 3 * sizeof(float));
      batch.buffers[ctx.gradient.data()] = gradients;
    }
    auto name = std::is_same_v<Int, int64_t>
                    ? (gradient ? "grid_score_atoms_f32" : "grid_score_atoms_energy_f32")
                    : (gradient ? "grid_score_atoms_i32_f32" : "grid_score_atoms_energy_i32_f32");
    auto groups = 1 + (ctx.n_items - 1) / TMOL_MPS_THREADGROUP_SIZE;
    batch.encode(tmol_cpu_grid_shader_v1, name, ctx, groups);
    batch.submit();
    wait_for(batch.command);
    std::memcpy(ctx.energy.data(), energy.contents, energy.length);
    if (gradient) std::memcpy(ctx.gradient.data(), gradients.contents, gradients.length);
    return true;
  }
}
template bool score_metal_grid(MetalGrid<int32_t>&, bool);
template bool score_metal_grid(MetalGrid<int64_t>&, bool);

bool anneal_metal(const AnnealInvocation<CPU>& call, int trajectories, int hint) {
  using namespace pack::compiled;
  @autoreleasepool {
    auto* rt = active_runtime();
    auto const& c = *call.context;
    int const poses = c.pose_n_res.size(0);
    int const residues = c.n_rotamers_for_res.size(1);
    if (!rt || !poses || !residues || !c.energy1b.size(0)) return false;
    auto const counts = AnnealerTrajectoryCounts(trajectories, true);
    int const width = std::max(counts.high, counts.low);
    int const units = checked_dispatch_product(poses, width, "Metal trajectories");
    auto const actual = validate_annealer_poses(
        c.pose_n_res,
        c.n_rotamers_for_pose,
        c.rotamer_offset_for_pose,
        c.n_rotamers_for_res,
        c.oneb_offsets,
        c.res_for_rot);
    int const maximum = std::max(hint, actual);
    Batch batch(*rt);
    int64_t const edges = c.neighbor_blocks.size(0);
    auto reverse = contiguous_view<int64_t, 1, CPU>(
        edges ? batch.allocate(sizeof(int64_t) * edges).contents : nullptr, {edges});
    build_reverse_chunk_offsets(
        reverse,
        c.neighbor_row_offsets,
        c.neighbor_blocks,
        c.neighbor_chunk_offset_offsets,
        c.pose_n_res,
        c.n_rotamers_for_res,
        c.chunk_offsets,
        c.chunk_size,
        c.energy2b.size(0));
    auto assignments = [&] {
      return contiguous_view<int32_t, 3, CPU>(
          batch.allocate(sizeof(int32_t) * units * residues).contents, {poses, width, residues});
    };
    auto scores = batch.allocate(2 * sizeof(float) * units);
    auto ranked = contiguous_view<int32_t, 2, CPU>(
        batch.allocate(sizeof(int32_t) * units).contents, {poses, width});
    AnnealerCtx<float, int32_t, CPU> ctx{
        c.pose_n_res,
        c.n_rotamers_for_pose,
        c.rotamer_offset_for_pose,
        c.n_rotamers_for_res,
        c.oneb_offsets,
        c.res_for_rot,
        c.neighbor_row_offsets,
        c.neighbor_blocks,
        c.neighbor_chunk_offset_offsets,
        reverse,
        c.chunk_offsets,
        c.energy1b,
        c.energy2b,
        contiguous_view<float, 3, CPU>(scores.contents, {2, poses, width}),
        assignments(),
        assignments(),
        assignments(),
        c.chunk_size,
        residues};
    auto results = contiguous_view<float, 2, CPU>(scores.contents, {poses, width});
    ctx.seed_ranking = ranked;
    auto launch = [&](int64_t n, bool) {
      @autoreleasepool {
        if (batch.command.status == MTLCommandBufferStatusCompleted) batch.begin();
        batch.encode(tmol_cpu_anneal_shader_v1, "annealer_run_f32", ctx, n);
        batch.submit();
        wait_for(batch.command);
      }
    };
    auto rank = [&](int n_out, int expansions) {
      rank_trajectories(results, ranked, ctx.n_traj, n_out, expansions);
    };
    run_metal_funnel(ctx, counts, maximum, call.seed, launch, rank);
    int const winners = c.scores.size(1);
    rank(winners, 1);
    for (int p = 0; p < poses; ++p) {
      for (int t = 0; t < winners; ++t) {
        auto best = ranked[p][t];
        c.scores[p][t] = results[p][best];
        for (int r = 0; r < residues; ++r)
          c.best_rotamer_assignments[p][t][r] = ctx.best_assignments[p][best][r];
      }
    }
    return true;
  }
}
}  // namespace tmol::kernels
