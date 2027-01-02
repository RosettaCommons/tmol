#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "xla_bridge.hh"
#include <tmol/kernels/dlpack.hh>
#include <tmol/kernels/ops.hh>
#include <tmol/kernels/pack_dlpack.hh>

namespace tmol::jax::dlffi {

using namespace tmol::kernels;

struct LocalFfiError {
  std::string message;
  XLA_FFI_Error_Code code = XLA_FFI_Error_Code_INTERNAL;
};

inline XLA_FFI_Error* local_err_create(XLA_FFI_Error_Create_Args* args) {
  auto* e = new LocalFfiError{
      args->message ? args->message : "FFI error", args->errc};
  return reinterpret_cast<XLA_FFI_Error*>(e);
}

inline void local_err_details(XLA_FFI_Error_GetDetails_Args* args) {
  auto* e = reinterpret_cast<LocalFfiError*>(args->error);
  args->message = e ? e->message.c_str() : "";
  args->errc = e ? e->code : XLA_FFI_Error_Code_OK;
}

inline void local_err_destroy(XLA_FFI_Error_Destroy_Args* args) {
  delete reinterpret_cast<LocalFfiError*>(args->error);
}

inline XLA_FFI_Error* local_stream_get(XLA_FFI_Stream_Get_Args* args) {
  args->stream = nullptr;
  return nullptr;
}

inline XLA_FFI_Error* local_tp_num_threads(
    XLA_FFI_ThreadPool_NumThreads_Args* args) {
  *args->num_threads = 1;
  return nullptr;
}

inline XLA_FFI_Error* local_tp_schedule(
    XLA_FFI_ThreadPool_Schedule_Args* args) {
  if (args->task) args->task(args->data);
  return nullptr;
}

inline const XLA_FFI_Api* local_ffi_api() {
  static const XLA_FFI_Api api = []() {
    XLA_FFI_Api a{};
    a.struct_size = XLA_FFI_Api_STRUCT_SIZE;
    a.api_version.struct_size = XLA_FFI_Api_Version_STRUCT_SIZE;
    a.api_version.major_version = XLA_FFI_API_MAJOR;
    a.api_version.minor_version = XLA_FFI_API_MINOR;
    a.XLA_FFI_Error_Create = &local_err_create;
    a.XLA_FFI_Error_GetDetails = &local_err_details;
    a.XLA_FFI_Error_Destroy = &local_err_destroy;
    a.XLA_FFI_Stream_Get = &local_stream_get;
    a.XLA_FFI_ThreadPool_NumThreads = &local_tp_num_threads;
    a.XLA_FFI_ThreadPool_Schedule = &local_tp_schedule;
    return a;
  }();
  return &api;
}

inline XLA_FFI_Buffer buffer(
    DType dtype, void* data, int rank, int64_t* shape) {
  XLA_FFI_Buffer result{};
  result.struct_size = XLA_FFI_Buffer_STRUCT_SIZE;
  result.dtype = XLA_FFI_DataType_INVALID;
  for (auto type : ffi_dtypes)
    if (type.kernel == dtype)
      result.dtype = static_cast<XLA_FFI_DataType>(type.xla);
  result.data = data;
  result.rank = rank;
  result.dims = shape;
  return result;
}

template <Device D>
inline void copy_device_bytes(void* dst, const void* src, size_t bytes) {
  if (!bytes) return;
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    detail::check_cuda(cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyDeviceToDevice, detail::tu_cuda_stream()));
    return;
  }
#endif
  std::memcpy(dst, src, bytes);
}

constexpr Device device = XlaPolicy::device;

// Python may release input capsules immediately after any native error.
struct Completion {
  bool pending = true;
  ~Completion() noexcept {
#ifdef __CUDACC__
    if (pending) {
      cudaStreamSynchronize(detail::tu_cuda_stream());
      (void)cudaGetLastError();
    }
#endif
  }
};

// Bind eager operands once and contain exceptions at the C ABI boundary.
template <typename Fn>
int with_inputs(
    const DLManagedTensor* const* inputs,
    int32_t count,
    DLManagedTensor** outputs,
    char* error,
    size_t capacity,
    Fn fn) {
  try {
    std::array<TensorRef, 32> refs;
    check(
        count >= 0 && size_t(count) <= refs.size(),
        "DLPack input count out of range");
    check(outputs != nullptr, "null DLPack output array");
    DlpackExecGuard<device> guard(inputs, count);
    for (int i = 0; i < count; ++i) refs[i] = dlpack_to_ref(inputs[i]);
    Completion completion;
    fn(TensorSpan{refs.data(), size_t(count)});
    completion.pending = false;  // Each operation synchronizes before export.
    return 0;
  } catch (const std::exception& e) {
    return write_dlpack_error(e.what(), error, capacity);
  } catch (...) {
    return write_dlpack_error("unknown native exception", error, capacity);
  }
}

}  // namespace tmol::jax::dlffi

#pragma GCC visibility push(default)
extern "C" {

#define TMOL_DL_ERROR char *err_buf, size_t err_cap
int tmol_dlpack_call_ffi(
    void* handler_ptr,
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    const int32_t* out_dtypes,
    const int32_t* out_ndims,
    const int64_t* out_shapes,
    const int32_t* out_alias,
    const int32_t* out_keep,
    int32_t n_out,
    tmol::kernels::DLManagedTensor** out_ptrs,
    const char* const* attr_names,
    const int32_t* attr_kinds,
    const int64_t* attr_i64,
    const double* attr_f64,
    const int32_t* attr_i32_arr,
    const int32_t* attr_i32_offs,
    int32_t n_attrs,
    TMOL_DL_ERROR) {
  using namespace tmol::kernels;
  namespace dlffi = tmol::jax::dlffi;
  try {
    check(handler_ptr != nullptr, "null FFI handler pointer");
    check(n_in >= 0 && n_out >= 0 && n_attrs >= 0, "negative FFI arg count");
    check(
        n_out == 0
            || (out_dtypes != nullptr && out_ndims != nullptr
                && out_ptrs != nullptr),
        "null FFI output metadata");
    check(
        n_attrs == 0 || (attr_names != nullptr && attr_kinds != nullptr),
        "null FFI attribute metadata");
    DlpackExecGuard<dlffi::device> guard(in_ptrs, n_in);

    // XLA expects pointers to stable descriptors for both operands and results.
    std::vector<TensorRef> inputs(n_in);
    std::vector<XLA_FFI_ArgType> arg_types(n_in, XLA_FFI_ArgType_BUFFER);
    std::vector<XLA_FFI_Buffer> in_bufs(n_in);
    std::vector<void*> args(n_in);
    for (int32_t i = 0; i < n_in; ++i) {
      auto& r = inputs[i];
      r = dlpack_to_ref(in_ptrs[i]);
      in_bufs[i] = dlffi::buffer(r.dtype, r.data, r.ndim, r.shape);
      args[i] = &in_bufs[i];
    }

    // Validate all metadata before submitting any reads of borrowed inputs.
    struct Output {
      OwnedBytes<dlffi::device> storage;
      XLA_FFI_Buffer buffer;
      size_t bytes;
      DType dtype;
      int64_t shape[7];
    };
    std::vector<Output> owned_out(n_out);
    std::vector<XLA_FFI_RetType> results(n_out, XLA_FFI_RetType_BUFFER);
    std::vector<void*> rets(n_out);
    int64_t shape_pos = 0;
    for (int32_t i = 0; i < n_out; ++i) {
      auto code = size_t(out_dtypes[i]);
      check(
          code < std::size(tmol::jax::ffi_dtypes),
          "unknown DLPack output dtype code");
      auto& out = owned_out[i];
      out.dtype = tmol::jax::ffi_dtypes[code].kernel;
      int nd = out_ndims[i];
      check(nd >= 0 && nd <= 7, "FFI output rank out of range");
      check(nd == 0 || out_shapes != nullptr, "null FFI output shapes");
      if (nd) std::copy_n(out_shapes + shape_pos, nd, out.shape);
      shape_pos += nd;
      out.bytes = tensor_size(out.shape, nd, dtype_bytes(out.dtype));
      out.storage.reset(alloc_owned_bytes<dlffi::device>(out.bytes));
      int32_t alias_idx = out_alias ? out_alias[i] : -1;
      if (alias_idx >= 0) {
        check(alias_idx < n_in, "FFI alias index OOB");
        check(
            inputs[alias_idx].size_bytes() == out.bytes,
            "FFI aliased input and output sizes differ");
      }
      out.buffer = dlffi::buffer(out.dtype, out.storage.get(), nd, out.shape);
      rets[i] = &out.buffer;
    }

    // Build sorted attributes.
    std::vector<int32_t> order(n_attrs);
    std::iota(order.begin(), order.end(), 0);
    for (int i = 0; i < n_attrs; ++i)
      check(attr_names[i], "null FFI attribute name");
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      return std::strcmp(attr_names[a], attr_names[b]) < 0;
    });
    struct Attribute {
      XLA_FFI_ByteSpan name;
      XLA_FFI_Scalar scalar;
      XLA_FFI_Array array;
      int64_t i64;
      double f64;
      uint8_t boolean;
      int32_t i32;
    };
    std::vector<Attribute> attrs(n_attrs);
    std::vector<XLA_FFI_AttrType> kinds(n_attrs, XLA_FFI_AttrType_SCALAR);
    std::vector<XLA_FFI_ByteSpan*> names(n_attrs);
    std::vector<void*> values(n_attrs);
    for (int32_t k = 0; k < n_attrs; ++k) {
      auto& attr = attrs[k];
      int32_t idx = order[k];
      attr.name = {attr_names[idx], std::strlen(attr_names[idx])};
      names[k] = &attr.name;
      int32_t kind = attr_kinds[idx];
      if (kind == 0 || kind == 2 || kind == 3)
        check(attr_i64, "null FFI integer attributes");
      if (kind == 1) check(attr_f64, "null FFI floating attributes");
      values[k] = &attr.scalar;
      if (kind == 0) {
        attr.i64 = attr_i64[idx];
        attr.scalar = {XLA_FFI_DataType_S64, &attr.i64};
      } else if (kind == 1) {
        attr.f64 = attr_f64[idx];
        attr.scalar = {XLA_FFI_DataType_F64, &attr.f64};
      } else if (kind == 2) {
        attr.boolean = attr_i64[idx] != 0 ? 1 : 0;
        attr.scalar = {XLA_FFI_DataType_PRED, &attr.boolean};
      } else if (kind == 3) {
        attr.i32 = int32_t(attr_i64[idx]);
        attr.scalar = {XLA_FFI_DataType_S32, &attr.i32};
      } else if (kind == 4) {
        kinds[k] = XLA_FFI_AttrType_ARRAY;
        check(attr_i32_offs != nullptr, "null FFI int32 array offsets");
        int32_t beg = attr_i32_offs[idx], end = attr_i32_offs[idx + 1];
        check(
            beg >= 0 && end >= beg && (end == beg || attr_i32_arr != nullptr),
            "invalid FFI int32 array bounds");
        attr.array = {
            XLA_FFI_DataType_S32,
            size_t(end - beg),
            attr_i32_arr ? const_cast<int32_t*>(attr_i32_arr + beg) : nullptr};
        values[k] = &attr.array;
      } else {
        throw std::invalid_argument("unsupported FFI attr kind");
      }
    }

    XLA_FFI_CallFrame frame{};
    frame.struct_size = XLA_FFI_CallFrame_STRUCT_SIZE;
    frame.api = dlffi::local_ffi_api();
    frame.stage = XLA_FFI_ExecutionStage_EXECUTE;
    frame.args = {
        XLA_FFI_Args_STRUCT_SIZE, nullptr, n_in, arg_types.data(), args.data()};
    frame.rets = {
        XLA_FFI_Rets_STRUCT_SIZE, nullptr, n_out, results.data(), rets.data()};
    frame.attrs = {
        XLA_FFI_Attrs_STRUCT_SIZE,
        nullptr,
        n_attrs,
        kinds.data(),
        names.data(),
        values.data()};

    dlffi::Completion completion;
    for (int32_t i = 0; out_alias && i < n_out; ++i) {
      int32_t alias = out_alias[i];
      if (alias < 0) continue;
      auto& input = in_bufs[alias];
      auto& out = owned_out[i];
      dlffi::copy_device_bytes<dlffi::device>(
          out.buffer.data, input.data, out.bytes);
      input.data = out.buffer.data;
    }
    auto* fn = reinterpret_cast<XLA_FFI_Handler*>(handler_ptr);
    if (auto* err = fn(&frame)) {
      std::unique_ptr<dlffi::LocalFfiError> le(
          reinterpret_cast<dlffi::LocalFfiError*>(err));
      return write_dlpack_error(le->message.c_str(), err_buf, err_cap);
    }
    detail::sync_dlpack_cuda();
    completion.pending = false;

    int32_t out_pos = 0;
    for (int32_t i = 0; i < n_out; ++i) {
      if (!out_keep || out_keep[i]) {
        auto& out = owned_out[i];
        out_ptrs[out_pos++] = export_dlpack<dlffi::device>(
            out.storage, out.dtype, out.buffer.rank, out.shape);
      }
    }
    return 0;
  } catch (const std::exception& e) {
    return write_dlpack_error(e.what(), err_buf, err_cap);
  } catch (...) {
    return write_dlpack_error("unknown native exception", err_buf, err_cap);
  }
}

// All eager exports share the same borrowed buffers and exception boundary.
#define TMOL_DL_BUFFERS                                               \
  const tmol::kernels::DLManagedTensor *const *in_ptrs, int32_t n_in, \
      tmol::kernels::DLManagedTensor **out_ptrs
#define TMOL_DL_RUN(...)              \
  using namespace tmol::kernels;      \
  namespace dlffi = tmol::jax::dlffi; \
  return dlffi::with_inputs(          \
      in_ptrs,                        \
      n_in,                           \
      out_ptrs,                       \
      err_buf,                        \
      err_cap,                        \
      [&](TensorSpan in) __VA_ARGS__)

#define TMOL_DL_EXEC(op_name, ...) \
  TMOL_DL_RUN({ execute_dlpack_##op_name<dlffi::device>(__VA_ARGS__); })

int tmol_dlpack_build_ig(
    TMOL_DL_BUFFERS,
    int64_t bump_check,
    int64_t chunk_size,
    int64_t i64_as_u8,
    TMOL_DL_ERROR) {
  TMOL_DL_EXEC(build_ig, in, out_ptrs, bump_check, chunk_size, i64_as_u8 != 0);
}

int tmol_dlpack_stream_ig(
    int64_t op,
    TMOL_DL_BUFFERS,
    const int64_t* iattrs,
    int64_t i64_as_u8,
    TMOL_DL_ERROR) {
  TMOL_DL_EXEC(stream_ig, op, in, out_ptrs, iattrs, i64_as_u8 != 0);
}

int tmol_dlpack_anneal(
    TMOL_DL_BUFFERS,
    int64_t chunk_size,
    int64_t max_rotamers,
    int64_t n_trajectories,
    int64_t threads,
    TMOL_DL_ERROR) {
  TMOL_DL_EXEC(
      anneal, in, out_ptrs, chunk_size, max_rotamers, n_trajectories, threads);
}

int tmol_dlpack_anneal_metal(
    TMOL_DL_BUFFERS,
    int64_t chunk_size,
    int64_t max_rotamers,
    int64_t n_trajectories,
    int64_t threads,
    TMOL_DL_ERROR) {
  TMOL_DL_EXEC(
      anneal,
      in,
      out_ptrs,
      chunk_size,
      max_rotamers,
      n_trajectories,
      threads,
      true);
}

int tmol_dlpack_rotamer_candidates(
    int64_t op,
    TMOL_DL_BUFFERS,
    const int64_t* iattrs,
    const double* fattrs,
    TMOL_DL_ERROR) {
  TMOL_DL_EXEC(rotamer_candidates, op, in, out_ptrs, iattrs, fattrs);
}

int tmol_dlpack_combine_channels(
    TMOL_DL_BUFFERS,
    int32_t n_sel,
    const int32_t* sel_idx,
    const double* weights,
    TMOL_DL_ERROR) {
  TMOL_DL_RUN({
    check(n_in == 1 || n_in == 2, "combine_channels expects 1 or 2 inputs");
    check(
        n_sel == 0 || (sel_idx && weights),
        "combine_channels null selection or weights");
    dispatch_real(in[0].dtype, [&](auto real) {
      combine_channels_typed<dlffi::device, decltype(real)>(
          in, out_ptrs, n_sel, sel_idx, weights, n_in == 2);
    });
  });
}

int tmol_dlpack_index_rows(
    int32_t op,
    TMOL_DL_BUFFERS,
    int64_t param0,
    int64_t param1,
    TMOL_DL_ERROR) {
  TMOL_DL_RUN({
    check(op == 2 ? n_in > 0 : n_in == 2, "index_rows input count mismatch");
    dispatch_real(in[0].dtype, [&](auto real) {
      index_rows_typed<dlffi::device, decltype(real)>(
          op, in, out_ptrs, param0, param1);
    });
  });
}

#undef TMOL_DL_EXEC
#undef TMOL_DL_ERROR
#undef TMOL_DL_RUN
#undef TMOL_DL_BUFFERS

}  // extern "C"
#pragma GCC visibility pop
