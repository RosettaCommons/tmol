// Unified multi-stream concurrent WholePosePlan scorer for CPU and CUDA.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <tmol/kernels/plan_nonbonded.hh>
#include <tmol/kernels/score_bonded.hh>

namespace tmol::kernels {

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename AccumReal>
void plan_run_cartbonded_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 2, D> accum_grad,
    bool deriv) {
  using I = int32_t;
  Views<D> in{a};
  size_t t0 = h.cb_off;
  auto atom_uid = in.template v<I, 2>(t0 + 0, {h.types, -1});
  auto ta = atom_uid.size(1);
  auto subgraphs = in.template v<Vec<I, 4>, 1>(t0 + 10, {-1});
  auto sg_off = in.template v<I, 1>(t0 + 11, {h.types});
  auto w5 =
      contiguous_view<Real, 1, D>(const_cast<Real*>(h.weights.data()) + 9, {5});
  auto e = contiguous_view<double, 4, D>(accum_energy, {1, h.poses, 1, 1});
  ContextManager ctx;
  score::cartbonded::potentials::
      cartbonded_pose_forward<Ops, D, Real, I, AccumReal, double>(
          ctx,
          h.xyz,
          h.coord_offset,
          h.block_offset,
          h.block_type,
          h.conns,
          h.atom_paths,
          atom_uid,
          in.template v<I, 2>(t0 + 1, {h.types, ta}),
          in.template v<I, 2>(t0 + 2, {h.types, ta}),
          in.template v<I, 1>(t0 + 3, {h.types}),
          in.template v<I, 2>(t0 + 4, {h.types, ta}),
          in.template v<Vec<I, 5>, 1>(t0 + 5, {-1}),
          in.template v<Vec<I, 2>, 1>(t0 + 6, {-1}),
          in.template v<Vec<I, 5>, 1>(t0 + 7, {-1}),
          in.template v<Vec<I, 5>, 1>(t0 + 8, {-1}),
          in.template v<Vec<Real, 7>, 1>(t0 + 9, {-1}),
          subgraphs,
          sg_off,
          in.template v<Vec<I, 3>, 1>(t0 + 12, {h.types}),
          in.template v<Vec<I, 3>, 1>(t0 + 13, {h.types}),
          in.template v<I, 1>(t0 + 14, {subgraphs.size(0)}),
          h.movable,
          false,
          deriv,
          e,
          accum_grad,
          w5);
}

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename AccumReal>
void plan_run_dunbrack_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    Vec<int32_t, 4>* dun_atoms,
    Real* dun_values,
    tmol::portable::Mat<Real, 4, 3>* dun_dih_derivs,
    tmol::portable::Mat<Real, 4, 3>* dun_term_derivs,
    int32_t* dun_rot_assign,
    int32_t* dun_semi_assign,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 2, D> accum_grad,
    bool deriv) {
  using I = int32_t;
  using UAID = tmol::UnresolvedAtomID<I>;
  using Deriv = tmol::portable::Mat<Real, 4, 3>;
  Views<D> in{a};
  size_t t0 = h.dun_off;
  auto nlp = in.template v<Real, 3>(t0 + 0, {-1, -1, -1});
  auto n_nlp = nlp.size(0);
  auto mean = in.template v<Real, 3>(t0 + 3, {-1, -1, -1});
  auto n_mean = mean.size(0);
  auto bb_start = in.template v<Vec<Real, 2>, 1>(t0 + 7, {-1});
  auto n_bb = bb_start.size(0);
  auto semi = in.template v<Real, 4>(t0 + 12, {-1, -1, -1, -1});
  auto n_semi = semi.size(0);
  auto semi_start = in.template v<Vec<Real, 3>, 1>(t0 + 15, {-1});
  auto n_ss = semi_start.size(0);
  auto dih_uaids = in.template v<UAID, 3>(t0 + 19, {h.types, -1, 4});
  auto dihedrals = dih_uaids.size(1);

  auto w3 = contiguous_view<Real, 1, D>(
      const_cast<Real*>(h.weights.data()) + 14, {3});
  auto e = contiguous_view<double, 4, D>(accum_energy, {1, h.poses, 1, 1});
  auto drots = deriv ? h.rots : 0;
  ContextManager ctx;
  score::dunbrack::potentials::
      dunbrack_pose_forward<Ops, D, Real, I, I, 4, double, AccumReal>(
          ctx,
          h.xyz,
          h.coord_offset,
          h.block_offset,
          h.block_type,
          h.conns,
          h.atom_downstream,
          nlp,
          in.template v<Vec<I, 2>, 1>(t0 + 1, {n_nlp}),
          in.template v<Vec<I, 2>, 1>(t0 + 2, {n_nlp}),
          mean,
          in.template v<Real, 3>(t0 + 4, {n_mean, mean.size(1), mean.size(2)}),
          in.template v<Vec<I, 2>, 1>(t0 + 5, {n_mean}),
          in.template v<Vec<I, 2>, 1>(t0 + 6, {n_mean}),
          bb_start,
          in.template v<Vec<Real, 2>, 1>(t0 + 8, {n_bb}),
          in.template v<Vec<Real, 2>, 1>(t0 + 9, {n_bb}),
          in.template v<I, 1>(t0 + 10, {-1}),
          in.template v<I, 1>(t0 + 11, {-1}),
          semi,
          in.template v<Vec<I, 3>, 1>(t0 + 13, {n_semi}),
          in.template v<Vec<I, 3>, 1>(t0 + 14, {n_semi}),
          semi_start,
          in.template v<Vec<Real, 3>, 1>(t0 + 16, {n_ss}),
          in.template v<Vec<Real, 3>, 1>(t0 + 17, {n_ss}),
          in.template v<I, 1>(t0 + 18, {h.types}),
          dih_uaids,
          in.template v<I, 1>(t0 + 20, {h.types}),
          in.template v<I, 1>(t0 + 21, {h.types}),
          in.template v<I, 1>(t0 + 22, {h.types}),
          in.template v<I, 1>(t0 + 23, {h.types}),
          in.template v<I, 1>(t0 + 24, {h.types}),
          in.template v<I, 1>(t0 + 25, {h.types}),
          in.template v<I, 1>(t0 + 26, {h.types}),
          in.template v<I, 1>(t0 + 27, {h.types}),
          in.template v<I, 1>(t0 + 28, {h.types}),
          in.template v<I, 1>(t0 + 29, {h.types}),
          h.movable,
          false,
          deriv,
          e,
          accum_grad,
          contiguous_view<Vec<I, 4>, 2, D>(dun_atoms, {h.rots, dihedrals}),
          contiguous_view<Real, 2, D>(dun_values, {h.rots, dihedrals}),
          contiguous_view<Deriv, 2, D>(dun_dih_derivs, {drots, dihedrals}),
          contiguous_view<Deriv, 2, D>(dun_term_derivs, {drots, 3}),
          contiguous_view<I, 1, D>(dun_rot_assign, {h.rots}),
          contiguous_view<I, 1, D>(dun_semi_assign, {h.rots}),
          {},
          {},
          {},
          {},
          w3);
}

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename AccumReal>
void plan_run_backbone_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 2, D> accum_grad,
    bool deriv) {
  using I = int32_t;
  using Params = score::backbone_torsion::potentials::RamaTableParams<Real>;
  Views<D> in{a};
  size_t t0 = h.bb_off;
  auto rama = in.template v<Real, 3>(t0 + 6, {-1, -1, -1});
  auto omega = in.template v<Real, 4>(t0 + 8, {-1, 2, -1, -1});
  auto w2 = contiguous_view<Real, 1, D>(
      const_cast<Real*>(h.weights.data()) + 17, {2});
  auto e = contiguous_view<double, 4, D>(accum_energy, {1, h.poses, 1, 1});
  ContextManager ctx;
  score::backbone_torsion::potentials::
      backbone_torsion_pose_forward<Ops, D, Real, I, double, AccumReal>(
          ctx,
          h.xyz,
          h.coord_offset,
          h.block_offset,
          h.block_type,
          h.conns,
          h.atom_downstream,
          in.template v<I, 2>(t0 + 0, {h.types, 2}),
          in.template v<I, 2>(t0 + 1, {h.types, 2}),
          in.template v<I, 1>(t0 + 2, {h.types}),
          in.template v<I, 1>(t0 + 3, {h.types}),
          in.template v<I, 1>(t0 + 4, {h.types}),
          in.template v<UnresolvedAtomID<I>, 2>(t0 + 5, {h.types, 12}),
          rama,
          in.template v<Params, 1>(t0 + 7, {rama.size(0)}),
          omega,
          in.template v<Params, 1>(t0 + 9, {omega.size(0)}),
          h.movable,
          false,
          deriv,
          e,
          accum_grad,
          w2);
}

template <
    template <Device> class Ops,
    Device D,
    typename Real,
    typename AccumReal>
void plan_run_genbonded_impl(
    const PlanHeader<D, Real>& h,
    TensorSpan a,
    double* accum_energy,
    TView<Vec<AccumReal, 3>, 2, D> accum_grad,
    bool deriv) {
  using I = int32_t;
  Views<D> in{a};
  size_t t0 = h.gb_off;
  auto intra_sg = in.template v<Vec<I, 5>, 1>(t0 + 0, {-1});
  auto intra_off = in.template v<I, 1>(t0 + 1, {h.types});
  auto intra_p = in.template v<Vec<Real, 5>, 1>(t0 + 2, {intra_sg.size(0)});
  auto tor_a = in.template v<Vec<I, 5>, 2>(t0 + 3, {h.types, -1});
  auto ta = tor_a.size(1);
  auto w1 = contiguous_view<Real, 1, D>(
      const_cast<Real*>(h.weights.data()) + 19, {1});
  auto e = contiguous_view<double, 4, D>(accum_energy, {1, h.poses, 1, 1});
  ContextManager ctx;
  score::genbonded::potentials::
      genbonded_pose_forward<Ops, D, Real, I, double, AccumReal>(
          ctx,
          h.xyz,
          h.coord_offset,
          h.block_offset,
          h.block_type,
          h.conns,
          h.atom_paths,
          intra_sg,
          intra_off,
          intra_p,
          tor_a,
          in.template v<I, 2>(t0 + 4, {h.types, ta}),
          in.template v<I, 3>(t0 + 5, {h.types, h.ports, 14}),
          in.template v<I, 2>(t0 + 6, {h.types, h.ports}),
          in.template v<I, 2>(t0 + 7, {h.types, ta}),
          in.template v<I, 1>(t0 + 8, {h.types}),
          in.template v<Vec<I, 6>, 1>(t0 + 9, {-1}),
          in.template v<Vec<Real, 5>, 1>(t0 + 10, {-1}),
          in.template v<Vec<I, 5>, 1>(t0 + 11, {-1}),
          in.template v<Vec<Real, 5>, 1>(t0 + 12, {-1}),
          h.movable,
          false,
          deriv,
          e,
          accum_grad,
          w1);
}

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
  size_t n_lk_ce = has_lk ? size_t(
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

  // Step 1: Single shared compact neighbor list build (if any spatial term).
  TView<int32_t, 1, D> neighbors{};
  if (has_spatial) {
    neighbors = contiguous_view<int32_t, 1, D>(
        work.neighbors, {int64_t(work.neighbor_capacity)});
    if (h.rots == 0) {
      int32_t* nb = work.neighbors;
      KernelOps<D>::template forall_independent<launch_t>(
          ctx, 1, [=] TMOL_DEVICE_FUNC(int) { nb[0] = 0; });
    } else {
      auto spheres =
          contiguous_view<Real, 3, D>(work.spheres, {h.poses, h.blocks, 4});
      score::common::sphere_overlap::
          compute_block_spheres_native<KernelOps, D, Real, int32_t, true>(
              ctx,
              h.xyz,
              h.coord_offset,
              h.block_ind,
              h.pose_ind,
              h.type_ind,
              h.type_n_atoms,
              spheres,
              work.neighbors);
      score::common::sphere_overlap::
          detect_compact_block_neighbors<KernelOps, D, Real, int32_t>::f(
              ctx,
              h.block_type,
              spheres,
              neighbors,
              h.movable,
              Real(shared_reach));
    }
  }

  auto grad_2d = contiguous_view<Vec<AccumReal, 3>, 2, D>(
      acc_g_ptr, {1, deriv ? h.natoms : 0});
  auto grad_1d = contiguous_view<Vec<AccumReal, 3>, 1, D>(
      acc_g_ptr, {deriv ? h.natoms : 0});

  auto run_bonded = [&]() {
    if (term_mask & PLAN_CARTBONDED)
      plan_run_cartbonded_impl<KernelOps, D, Real, AccumReal>(
          h, a, work.accum_energy, grad_2d, deriv);
    if (term_mask & PLAN_DUNBRACK)
      plan_run_dunbrack_impl<KernelOps, D, Real, AccumReal>(
          h,
          a,
          work.dun_atoms,
          work.dun_values,
          work.dun_dih_derivs,
          work.dun_term_derivs,
          work.dun_rot_assign,
          work.dun_semi_assign,
          work.accum_energy,
          grad_2d,
          deriv);
    if (term_mask & PLAN_BACKBONE)
      plan_run_backbone_impl<KernelOps, D, Real, AccumReal>(
          h, a, work.accum_energy, grad_2d, deriv);
    if (term_mask & PLAN_GENBONDED)
      plan_run_genbonded_impl<KernelOps, D, Real, AccumReal>(
          h, a, work.accum_energy, grad_2d, deriv);
  };

#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    // Step 2 (CUDA): Fork up to 4 concurrent graph-safe worker streams with
    // exclusive per-call lease and exception-safe join guard!
    auto pool = detail::CudaWorkerPool::instance().acquire();
    bool use_lj = (term_mask & PLAN_LJLK_ELEC) != 0;
    bool use_hb = (term_mask & PLAN_HBOND) != 0;
    bool use_bd =
        (term_mask
         & (PLAN_CARTBONDED | PLAN_DUNBRACK | PLAN_BACKBONE | PLAN_GENBONDED))
        != 0;
    int active_groups = int(has_lk) + int(use_lj) + int(use_hb) + int(use_bd);
    auto check_cuda = [](cudaError_t err) {
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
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
      } fj{main_stream, pool.entry};
      if (use_lj) {
        check_cuda(cudaStreamWaitEvent(pool->streams[0], pool->fork_ev, 0));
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
        check_cuda(cudaStreamWaitEvent(pool->streams[1], pool->fork_ev, 0));
        fj.forked[1] = true;
        plan_run_hbond_cuda<Real, AccumReal>(
            pool->streams[1],
            h,
            a,
            neighbors,
            work.hb_derived_coords,
            work.accum_energy,
            grad_2d,
            deriv);
        check_cuda(cudaEventRecord(pool->join_ev[1], pool->streams[1]));
      }
      if (use_bd) {
        check_cuda(cudaStreamWaitEvent(pool->streams[2], pool->fork_ev, 0));
        fj.forked[2] = true;
        {
          detail::StreamScope s2(pool->streams[2]);
          run_bonded();
        }
        check_cuda(cudaEventRecord(pool->join_ev[2], pool->streams[2]));
      }
      if (has_lk) {
        plan_run_lk_ball_cuda<Real, AccumReal>(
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
            deriv);
      }
      for (int i = 0; i < detail::CudaWorkerPool::kWorkers; ++i) {
        if (fj.forked[i]) {
          check_cuda(cudaStreamWaitEvent(main_stream, pool->join_ev[i], 0));
          fj.joined[i] = true;
        }
      }
    } else {
      if (has_lk)
        plan_run_lk_ball_cuda<Real, AccumReal>(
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
            deriv);
      if (use_lj)
        plan_run_ljlk_elec_cuda<Real, AccumReal>(
            main_stream, h, a, neighbors, work.accum_energy, grad_2d, deriv);
      if (use_hb)
        plan_run_hbond_cuda<Real, AccumReal>(
            main_stream,
            h,
            a,
            neighbors,
            work.hb_derived_coords,
            work.accum_energy,
            grad_2d,
            deriv);
      if (use_bd) run_bonded();
    }
  } else
#endif
  {
    if (term_mask & PLAN_LJLK_ELEC)
      plan_run_ljlk_elec_impl<KernelOps, D, Real, AccumReal>(
          h, a, neighbors, work.accum_energy, grad_2d, deriv);
    if (has_lk)
      plan_run_lk_ball_impl<KernelOps, D, Real, AccumReal>(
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
          deriv);
    if (term_mask & PLAN_HBOND)
      plan_run_hbond_impl<KernelOps, D, Real, AccumReal>(
          h,
          a,
          neighbors,
          work.hb_derived_coords,
          work.accum_energy,
          grad_2d,
          deriv);
    run_bonded();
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
