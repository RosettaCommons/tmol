#pragma once
#include <tmol/score/common/load_balance_core.hh>
#ifdef __NVCC__
#include <moderngpu/kernel_load_balance.hxx>
#endif

namespace tmol::score::common {
#ifdef __NVCC__
template <typename Offset, typename Int>
void load_balancing_search_into_cuda(
    int total,
    Offset const* offsets,
    int generators,
    Int* output,
    mgpu::context_t& context) {
  checked_load_balance_extent(
      total, generators, mgpu::default_load_balance_launch_t::nv(context));
  if (total == 0) return;
  mgpu::load_balance_search(total, offsets, generators, output, context);
}

// Number of Offset elements, not bytes. The canonical ModernGPU launch policy
// determines the partition spacing; no framework-specific tuning constants.
template <typename Offset>
std::size_t load_balancing_search_workspace_size(
    int total, int generators, int ptx_version) {
  static_assert(
      std::is_same_v<Offset, int32_t> || std::is_same_v<Offset, int64_t>);
  int const spacing =
      mgpu::default_load_balance_launch_t::cta_dim(ptx_version).nv();
  auto const combined = checked_load_balance_extent(total, generators, spacing);
  if (total == 0) return 0;
  return static_cast<std::size_t>((combined + spacing - 1) / spacing + 1);
}

namespace detail {
// Supply the canonical algorithm's single temporary allocation from caller
// storage. Neither allocation nor synchronization reaches the parent context.
// Storage lifetime must extend until all work on parent.stream() completes.
class LoadBalanceWorkspaceContext final : public mgpu::context_t {
  mgpu::context_t& parent_;
  void* storage_;
  std::size_t bytes_;
  bool active_ = false;
  bool used_ = false;

 public:
  LoadBalanceWorkspaceContext(
      mgpu::context_t& parent, void* storage, std::size_t bytes)
      : parent_(parent), storage_(storage), bytes_(bytes) {}
  const cudaDeviceProp& props() const override { return parent_.props(); }
  int ptx_version() const override { return parent_.ptx_version(); }
  cudaStream_t stream() override { return parent_.stream(); }
  void* alloc(std::size_t bytes, mgpu::memory_space_t space) override {
    if (used_ || space != mgpu::memory_space_device || bytes > bytes_
        || !storage_)
      throw std::invalid_argument(
          "insufficient or invalid load-balancing workspace");
    active_ = true;
    used_ = true;
    return storage_;
  }
  void free(void* pointer, mgpu::memory_space_t space) override {
    if (pointer != storage_ || space != mgpu::memory_space_device || !active_)
      throw std::logic_error("unexpected load-balancing workspace release");
    active_ = false;
  }
  void synchronize() override {
    throw std::logic_error("unexpected load-balancing synchronization");
  }
  cudaEvent_t event() override {
    throw std::logic_error("unexpected load-balancing event");
  }
  void timer_begin() override {
    throw std::logic_error("unexpected load-balancing timer");
  }
  double timer_end() override {
    throw std::logic_error("unexpected load-balancing timer");
  }
};
}  // namespace detail

template <typename Offset, typename Int>
void load_balancing_search_into_cuda(
    int total,
    Offset const* offsets,
    int generators,
    Int* output,
    Offset* partitions,
    std::size_t partition_capacity,
    mgpu::context_t& context) {
  auto const required = load_balancing_search_workspace_size<Offset>(
      total, generators, context.ptx_version());
  if (required == 0) return;
  if (!partitions || partition_capacity < required)
    throw std::invalid_argument(
        "insufficient load-balancing partition capacity");
  // Limit the allocator to the exact requested workspace even when the caller
  // supplies a larger reusable buffer; an algorithm change cannot hide a second
  // temporary allocation behind excess capacity.
  detail::LoadBalanceWorkspaceContext scratch(
      context, partitions, required * sizeof(Offset));
  mgpu::load_balance_search(total, offsets, generators, output, scratch);
}
#endif
}  // namespace tmol::score::common
