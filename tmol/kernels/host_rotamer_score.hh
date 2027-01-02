#pragma once

#include <tmol/kernels/host_conformers.hh>
#include <tmol/kernels/pack_dlpack.hh>
#include <tmol/kernels/score_bonded.hh>
#include <tmol/kernels/score_nonbonded.hh>

namespace tmol::kernels {
namespace host_sparse {
constexpr Device cpu = Device::CPU;

inline auto operands(HostArguments& args) {
  std::vector<TensorRef> refs;
  refs.reserve(args.array_count - args.next_array);
  while (args.next_array < args.array_count)
    refs.push_back(HostDecode<TensorRef>::get(args));
  args.finish();
  return refs;
}

// Keep eager results alive through the host ABI, including partial results
// if a later candidate group fails to allocate.
struct Outputs {
  std::vector<DLManagedTensor*> raw;
  explicit Outputs(size_t count) : raw(count) {}
  ~Outputs() {
    for (auto p : raw)
      if (p) p->deleter(p);
  }
  template <class T, size_t N>
  void take(HostResult& out, size_t i) {
    auto& p = raw.at(i);
    auto r = dlpack_to_ref(p);
    check(
        r.ndim == N && r.dtype == ElemSpec<T>::dtype,
        "invalid sparse host output");
    auto v = ref_view<T, N, cpu>(r);
    auto owned = std::exchange(p, nullptr);
    std::shared_ptr<DLManagedTensor> owner(owned, owned->deleter);
    out.capture(OwnedHostTensor<T, N, cpu>{{owner, v.data()}, v});
  }
};

template <class Term>
void connection_rows(std::vector<TensorRef>& refs, HostResult& out) {
  using Stage = ConnectionTopologyStage<Term>;
  check(refs.size() == Stage::extra + 1, "invalid rotamer connection inputs");
  int64_t n = refs[1].shape[0];
  std::vector<int64_t> counts(n), starts(n);
  TensorRef cnt{counts.data(), {n}, 1, DType::I64};
  Stage::template run<KernelOps, cpu>({{refs.data(), refs.size()}, {&cnt, 1}});
  int64_t total = 0, width = 0;
  for (int64_t i = 0; i < n; ++i) {
    starts[i] = total;
    check(
        counts[i] >= 0 && counts[i] <= INT32_MAX - total,
        "too many connection candidates");
    total += counts[i];
    width = std::max(width, counts[i]);
  }
  auto indices = OwnedHostTensor<int32_t, 2, cpu>::zeros({3, total});
  auto ids = OwnedHostTensor<int32_t, 2, cpu>::zeros({Term::identities, total});
  TensorRef outputs[] = {
      {indices.view.data(), {3, total}, 2, DType::I32},
      {ids.view.data(), {Term::identities, total}, 2, DType::I32}};
  refs.insert(refs.end() - 1, {cnt, {starts.data(), {n}, 1, DType::I64}});
  Stage::template run<KernelOps, cpu>(
      {{refs.data(), refs.size()}, {outputs, 2}, 1, width, n * width});
  out.capture(indices);
  out.capture(ids);
}
}  // namespace host_sparse

inline void host_rotamer_candidates(HostArguments& args, HostResult& out) {
  using namespace host_sparse;
  detail::HostParallelScope scope(detail::eager_host_parallel());
  auto op = args.scalar();
  check(op >= 0 && op <= 3, "invalid host candidate operation");
  int64_t window[3]{};
  CpuView<double> reaches{};
  if (op == 1) {
    reaches = HostDecode<CpuView<double>>::get(args);
    window[1] = args.scalar();
    if (args.next_scalar < args.scalar_count) window[0] = args.scalar();
    window[2] = reaches.size(0);
    check(window[2] > 0, "missing rotamer reaches");
  }
  auto refs = operands(args);
  Outputs results(op == 1 ? window[2] : 2);
  execute_dlpack_rotamer_candidates<cpu>(
      op,
      {refs.data(), refs.size()},
      results.raw.data(),
      window,
      reaches.data());
  if (op == 0) {
    results.take<float, 2>(out, 0);
    results.take<float, 3>(out, 1);
  } else if (op == 1) {
    for (size_t i = 0; i < results.raw.size(); ++i)
      results.take<int32_t, 2>(out, i);
  } else {
    results.take<int32_t, 1>(out, 0);
    results.take<int32_t, 2>(out, 1);
  }
}

inline void host_rotamer_connections(HostArguments& args, HostResult& out) {
  using namespace host_sparse;
  auto op = args.scalar();
  auto refs = operands(args);
  if (op == PLAN_DISULFIDE) return connection_rows<Disulfide>(refs, out);
  check(op == PLAN_METAL, "invalid rotamer connection term");
  connection_rows<MetalCoordination>(refs, out);
}

inline void host_rotamer_hbond_bases(HostArguments& args, HostResult& out) {
  using namespace host_sparse;
  auto n = args.scalar();
  check(n >= 0 && n <= INT32_MAX / 3, "invalid rotamer atom count");
  auto refs = operands(args);
  auto bases = OwnedHostTensor<int32_t, 2, cpu>::full({n, 3}, -1);
  TensorRef b{bases.view.data(), {n, 3}, 2, DType::I32};
  HBondBaseIndicesStage::run<KernelOps, cpu>(
      {{refs.data(), refs.size()}, {&b, 1}, 1, n});
  out.capture(bases);
}

inline void host_rotamer_na_topology(HostArguments& args, HostResult& out) {
  using namespace host_sparse;
  auto refs = operands(args);
  check(refs.size() == 12, "invalid NA rotamer inputs");
  auto n = refs[0].shape[0];
  auto base = Host1D<int64_t>::empty(n), prev = Host1D<int64_t>::empty(n);
  auto active = Host1D<bool>::empty(n);
  auto tor = OwnedHostTensor<int64_t, 3, cpu>::empty({n, 10, 4});
  auto valid = OwnedHostTensor<bool, 3, cpu>::empty({n, 10, 4});
  auto ok = OwnedHostTensor<bool, 2, cpu>::empty({n, 10});
  auto rings = OwnedHostTensor<int64_t, 2, cpu>::empty({n, 5});
  auto ring_ok = OwnedHostTensor<bool, 2, cpu>::empty({n, 5});
  TensorRef outputs[] = {
      {base.view.data(), {n}, 1, DType::I64},
      {prev.view.data(), {n}, 1, DType::I64},
      {active.view.data(), {n}, 1, DType::Bool},
      {tor.view.data(), {n, 10, 4}, 3, DType::I64},
      {valid.view.data(), {n, 10, 4}, 3, DType::Bool},
      {ok.view.data(), {n, 10}, 2, DType::Bool},
      {rings.view.data(), {n, 5}, 2, DType::I64},
      {ring_ok.view.data(), {n, 5}, 2, DType::Bool}};
  NaRotamerTopologyStage::run<KernelOps, cpu>(
      {{refs.data(), refs.size()}, {outputs, std::size(outputs)}});
  out.capture(std::make_tuple(base, active, tor, ok, rings, ring_ok, prev));
}

// Generate the coordinate-dependent waters once for the whole page sequence.
using HostLK = RotamerLKBallStage<score::lk_ball::potentials::lk_ball_score>;
inline void host_rotamer_waters(HostArguments& args, HostResult& out) {
  using namespace host_sparse;
  detail::HostParallelScope scope(detail::eager_host_parallel());
  auto reach = HostDecode<CpuView<double>>::get(args);
  auto refs = operands(args);
  check(reach.size(0) == 1 && refs.size() == 36, "invalid water inputs");
  require_shape(refs[0], DType::F32, {-1, 3});
  auto n = refs[0].shape[0];
  constexpr auto sites = score::lk_ball::potentials::lk_max_n_water;
  auto waters = OwnedHostTensor<float, 3, cpu>::empty({n, sites, 3});
  TensorRef outputs[] = {
      {waters.view.data(), {n, sites, 3}, 3, DType::F32},
      {nullptr, {0}, 1, DType::U8}};
  refs.push_back({nullptr, {3, 0}, 2, DType::I32});
  HostLK::run<KernelOps, cpu>(
      {{refs.data(), refs.size()}, {outputs, 2}, 2}, reach[0]);
  out.capture(waters);
}

// Use the original sparse forward stages, workspaces and weighted reductions.
inline void host_rotamer_score(HostArguments& args, HostResult& out) {
  using namespace host_sparse;
  detail::HostParallelScope scope(detail::eager_host_parallel());
  auto term = args.scalar();
  bool metal = term == PLAN_LJLK_ELEC && args.scalar_count > 1
               && HostDecode<bool>::get(args);
  auto reach = HostDecode<CpuView<double>>::get(args);
  auto weights = HostDecode<CpuView<double>>::get(args);
  auto accum = HostDecode<TensorRef>::get(args);
  auto refs = operands(args);
  bool na = term == PLAN_NA_TORSION;
  check(
      refs.size() >= 3 && reach.size(0) == (na ? 2 : 1),
      "missing rotamer score inputs");
  require_shape(refs[0], DType::F32, {-1, 3});
  int64_t atoms = refs[0].shape[0];
  bool dun = term == PLAN_DUNBRACK;
  bool waters = term == PLAN_LK_BALL && refs.size() == 38;
  auto const& ids = waters ? refs[36] : refs.back();
  if (dun)
    check(refs.size() == 39, "invalid Dunbrack score inputs");
  else if (na)
    check(refs.size() == 23, "invalid NA score inputs");
  else
    require_shape(ids, DType::I32, {3, -1});
  int64_t n = (dun || na) ? refs[1].shape[0] : ids.shape[1];
  int64_t lanes = weights.size(0);
  check(
      lanes > 0 && lanes <= 8 && n <= INT32_MAX / lanes,
      "invalid sparse score size");
  require_shape(accum, DType::F32, {accum.numel() ? n : 0});
  size_t bytes = 0, nout = 1;
  if (term == PLAN_LK_BALL) {
    if (!waters)
      bytes = LKBallWorkspace<float, false, true>(0, 0, atoms, false)
                  .storage.size_bytes();
    nout = 2;
  } else if (term == PLAN_HBOND) {
    bytes = HBondWorkspace<float, true>(0, 0, atoms).storage.size_bytes();
    nout = 2;
  } else if (dun) {
    bytes = DunbrackWorkspace<float>(n, refs[25].shape[1], false)
                .storage.size_bytes();
    nout = 3;
  } else if (term == PLAN_DISULFIDE) {
    bytes = refs[0].size_bytes();
    nout = 2;
  }
  auto work = Host1D<uint8_t>::empty(bytes);
  auto assign = Host1D<int32_t>::empty(dun ? n * 3 : 0);
  auto values = Host1D<float>::zeros(lanes * n);
  TensorRef outputs[] = {
      {values.view.data(), {lanes, n}, 2, DType::F32},
      {work.view.data(), {int64_t(bytes)}, 1, DType::U8},
      {assign.view.data(), {3, n}, 2, DType::I32}};
  StageCtx c{{refs.data(), refs.size()}, {outputs, nout}};
  using HB = RotamerHBondStage<score::hbond::potentials::hbond_score>;
  switch (term) {
    case PLAN_NA_TORSION:
      RotamerNaTorsionStage::run_typed<KernelOps, cpu, float, false>(
          c, reach[0], reach[1]);
      break;
    case PLAN_LJLK_ELEC:
      c.width = metal;
      RotamerRadialStage::run<KernelOps, cpu>(c, reach[0]);
      break;
    case PLAN_HBOND:
      HB::run<KernelOps, cpu>(c, reach[0]);
      break;
    case PLAN_LK_BALL:
      c.op = waters ? 3 : 0;
      HostLK::run<KernelOps, cpu>(c, reach[0]);
      break;
    case PLAN_CARTBONDED:
      RotamerBondedStage<CartBonded>::run_typed<KernelOps, cpu, float, false>(
          c);
      break;
    case PLAN_GENBONDED:
      RotamerBondedStage<GenBonded>::run_typed<KernelOps, cpu, float, false>(c);
      break;
    case PLAN_BACKBONE:
      RotamerBackboneTorsionStageT<>::run_typed<KernelOps, cpu, float, false>(
          c);
      break;
    case PLAN_DUNBRACK:
      RotamerDunbrackStageT<>::run_typed<KernelOps, cpu, float, false>(c);
      break;
    case PLAN_DISULFIDE:
      RotamerConnectionStage<
          Disulfide>::run_typed<KernelOps, cpu, float, false>(c);
      break;
    case PLAN_METAL:
      RotamerConnectionStage<
          MetalCoordination>::run_typed<KernelOps, cpu, float, false>(c);
      break;
    default:
      throw std::invalid_argument("unsupported host rotamer score");
  }
  if (!accum.numel() && lanes == 1 && weights[0] == 1)
    return out.capture(values);
  int32_t select[] = {0, 1, 2, 3, 4, 5, 6, 7};
  TensorRef inputs[] = {outputs[0], accum};
  Outputs result(1);
  combine_channels_typed<cpu, float>(
      {inputs, accum.numel() ? 2u : 1u},
      result.raw.data(),
      lanes,
      select,
      weights.data(),
      accum.numel() != 0);
  result.take<float, 1>(out, 0);
}
}  // namespace tmol::kernels
