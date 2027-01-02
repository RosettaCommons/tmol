#include <tmol/backends/metal/score/common/mps_launch.hh>
#include <tmol/utility/tensor/native.hh>

#include <torch/csrc/inductor/aoti_torch/c/shim_mps.h>
#include <torch/csrc/stable/ops.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tmol::score::common {

namespace {
using native::Tensor;

void check(AOTITorchError err, char const* what) {
  if (err != AOTI_TORCH_SUCCESS) {
    throw std::runtime_error(std::string("tmol MPS: ") + what + " failed");
  }
}

// Generated shader constants have stable, distinct addresses for process life.
struct ShaderCache {
  std::mutex mutex;
  std::unordered_map<char const*, AOTIMetalShaderLibraryHandle> libraries;
  std::unordered_map<std::string, AOTIMetalKernelFunctionHandle> functions;

  AOTIMetalKernelFunctionHandle get(char const* source, char const* name) {
    std::lock_guard<std::mutex> guard(mutex);

    auto library = libraries.find(source);
    if (library == libraries.end()) {
      AOTIMetalShaderLibraryHandle handle = nullptr;
      check(
          aoti_torch_mps_create_shader_library(source, &handle),
          "shader library compilation");
      library = libraries.emplace(source, handle).first;
    }

    // Scope entry names to the library.
    std::string key =
        std::to_string(reinterpret_cast<uintptr_t>(source)) + ":" + name;
    if (auto it = functions.find(key); it != functions.end()) return it->second;

    AOTIMetalKernelFunctionHandle function = nullptr;
    check(
        aoti_torch_mps_get_kernel_function(library->second, name, &function),
        "kernel function lookup");
    functions.emplace(std::move(key), function);
    return function;
  }
};

// Cache the complete metadata bytes: equal shapes can carry different scalars.
// Bound retained device memory across trajectories with varying shapes.
struct MetaCache {
  std::mutex mutex;
  std::unordered_map<std::string, Tensor> entries;

  static constexpr size_t max_entries = 64;

  Tensor get(std::vector<int64_t> const& meta) {
    std::string key(
        reinterpret_cast<char const*>(meta.data()),
        meta.size() * sizeof(int64_t));

    std::lock_guard<std::mutex> guard(mutex);
    if (auto it = entries.find(key); it != entries.end()) return it->second;

    auto meta_cpu = native::empty(
        {int64_t(meta.size())},
        native::TensorOptions()
            .dtype(native::ScalarType::Long)
            .device(native::kCPU));
    std::memcpy(meta_cpu.data_ptr(), meta.data(), key.size());
    Tensor meta_mps(
        torch::stable::to(
            meta_cpu.handle(), torch::stable::Device(native::kMPS)));

    if (entries.size() >= max_entries) entries.clear();
    entries.emplace(std::move(key), meta_mps);
    return meta_mps;
  }
};

}  // namespace

void mps_launch(
    char const* shader_source,
    char const* kernel_name,
    MpsArgs const& args,
    int64_t n_items,
    int64_t threadgroup_size) {
  auto const n_views = args.buffers.size();

  static MetaCache metadata;
  auto meta_mps = metadata.get(args.meta);

  // Alias MTLBuffer handles as byte tensors for the stable Torch shim.
  std::vector<Tensor> wrappers;
  wrappers.reserve(n_views);
  auto const mps = torch::stable::Device(native::kMPS);
  for (size_t i = 0; i < n_views; ++i) {
    auto const& buffer = args.buffers[i];

    // Unset views still need positional bindings. Use the live metadata tensor
    // as a placeholder. Reject misaligned handles before they fault in Metal.
    if (!buffer.data) {
      wrappers.emplace_back(meta_mps);
      continue;
    }
    if (reinterpret_cast<uintptr_t>(buffer.data) % 16 != 0) {
      throw std::runtime_error(
          std::string("tmol: view ") + std::to_string(i) + " of Metal kernel "
          + kernel_name
          + " is not 16-byte aligned; copy it with "
            "tmol::native::realigned_copy before dispatching");
    }
    int64_t const stride = 1;
    wrappers.emplace_back(
        torch::stable::from_blob(
            buffer.data,
            torch::headeronly::IntHeaderOnlyArrayRef(&buffer.n_bytes, 1),
            torch::headeronly::IntHeaderOnlyArrayRef(&stride, 1),
            mps,
            torch::headeronly::ScalarType::Byte));
  }

  static ShaderCache shaders;
  auto function = shaders.get(shader_source, kernel_name);

  // Autograd workers share one encoder. Serialize the entire bind and dispatch.
  static std::mutex encode_mutex;
  std::lock_guard<std::mutex> encode_guard(encode_mutex);

  check(aoti_torch_mps_start_encoding(function), "start encoding");

  auto bind = [&](unsigned slot, Tensor& tensor, const char* what) {
    check(
        aoti_torch_mps_set_arg_tensor(function, slot, tensor.handle().get()),
        what);
  };
  bind(TMOL_META_BUFFER_INDEX, meta_mps, "binding metadata");
  for (size_t i = 0; i < n_views; ++i)
    bind(
        static_cast<unsigned>(TMOL_FIRST_VIEW_BUFFER_INDEX + i),
        wrappers[i],
        "binding a view");

  uint64_t const total = uint64_t(n_items);
  uint64_t const group = uint64_t(threadgroup_size);
  check(
      aoti_torch_mps_dispatch_array_with_group_size(
          function, &total, 1, &group, 1),
      "dispatch");
}

}  // namespace tmol::score::common
