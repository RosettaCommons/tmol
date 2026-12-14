// JAX eager C entry points and the DLPack adapter for XLA FFI handlers.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "xla/ffi/api/c_api.h"
#include <tmol/kernels/dlpack.hh>
#include <tmol/kernels/ops.hh>
#include <tmol/kernels/pack_dlpack.hh>

namespace tmol::jax {

namespace dlffi {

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

inline XLA_FFI_DataType dtype_to_xla(DType dt) {
  switch (dt) {
    case DType::F32:
      return XLA_FFI_DataType_F32;
    case DType::F64:
      return XLA_FFI_DataType_F64;
    case DType::I32:
      return XLA_FFI_DataType_S32;
    case DType::I64:
      return XLA_FFI_DataType_S64;
    case DType::I8:
      return XLA_FFI_DataType_S8;
    case DType::U8:
      return XLA_FFI_DataType_U8;
    case DType::Bool:
      return XLA_FFI_DataType_PRED;
  }
  return XLA_FFI_DataType_INVALID;
}

inline DType code_to_dtype(int32_t c) {
  switch (c) {
    case 0:
      return DType::F32;
    case 1:
      return DType::F64;
    case 2:
      return DType::I32;
    case 3:
      return DType::I64;
    case 4:
      return DType::I8;
    case 5:
      return DType::U8;
    case 6:
      return DType::Bool;
  }
  throw std::invalid_argument("unknown DLPack output dtype code");
}

template <Device D>
inline void copy_device_bytes(void* dst, const void* src, size_t bytes) {
  if (!bytes) return;
#ifdef __CUDACC__
  if constexpr (D == Device::CUDA) {
    cudaError_t err = cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyDeviceToDevice, detail::tu_cuda_stream());
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    return;
  }
#endif
  std::memcpy(dst, src, bytes);
}

#ifdef __CUDACC__
constexpr Device device = Device::CUDA;
#else
constexpr Device device = Device::CPU;
#endif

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
    fn(TensorSpan{refs.data(), size_t(count)});
    return 0;
  } catch (const std::exception& e) {
    return write_dlpack_error(e.what(), error, capacity);
  } catch (...) {
    return write_dlpack_error("unknown native exception", error, capacity);
  }
}

}  // namespace dlffi

}  // namespace tmol::jax

#pragma GCC visibility push(default)
extern "C" {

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
    char* err_buf,
    size_t err_cap) {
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

    // Bind inputs to XLA_FFI_Buffer.
    const size_t nin = static_cast<size_t>(n_in);
    const size_t nout = static_cast<size_t>(n_out);
    const size_t nattrs = static_cast<size_t>(n_attrs);
    std::vector<XLA_FFI_Buffer> in_bufs(nin);
    std::vector<TensorRef> inputs(nin);
    std::vector<XLA_FFI_ArgType> arg_types(nin, XLA_FFI_ArgType_BUFFER);
    std::vector<void*> arg_ptrs(nin);
    for (int32_t i = 0; i < n_in; ++i) {
      auto& r = inputs[i];
      r = dlpack_to_ref(in_ptrs[i]);
      in_bufs[i] = {};
      in_bufs[i].struct_size = XLA_FFI_Buffer_STRUCT_SIZE;
      in_bufs[i].dtype = dlffi::dtype_to_xla(r.dtype);
      in_bufs[i].data = r.data;
      in_bufs[i].rank = r.ndim;
      in_bufs[i].dims = r.shape;
      arg_ptrs[i] = &in_bufs[i];
    }

    // Allocate outputs (copying aliased inputs into owned outputs for
    // immutability).
    struct Output {
      OwnedBytes<dlffi::device> storage;
      DType dtype;
      int64_t shape[7];
    };
    std::vector<Output> owned_out(nout);
    std::vector<XLA_FFI_Buffer> out_bufs(nout);
    std::vector<XLA_FFI_RetType> ret_types(nout, XLA_FFI_RetType_BUFFER);
    std::vector<void*> ret_ptrs(nout);
    int64_t shape_pos = 0;
    for (int32_t i = 0; i < n_out; ++i) {
      DType dt = dlffi::code_to_dtype(out_dtypes[i]);
      int nd = out_ndims[i];
      check(nd >= 0 && nd <= 7, "FFI output rank out of range");
      auto& out = owned_out[i];
      out.dtype = dt;
      check(nd == 0 || out_shapes != nullptr, "null FFI output shapes");
      if (nd) std::copy_n(out_shapes + shape_pos, nd, out.shape);
      shape_pos += nd;
      size_t bytes = tensor_size(out.shape, nd, dtype_bytes(dt));
      out.storage.reset(alloc_owned_bytes<dlffi::device>(bytes));
      int32_t alias_idx = out_alias ? out_alias[i] : -1;
      if (alias_idx >= 0) {
        check(alias_idx < n_in, "FFI alias index OOB");
        check(
            inputs[alias_idx].size_bytes() == bytes,
            "FFI aliased input and output sizes differ");
        dlffi::copy_device_bytes<dlffi::device>(
            out.storage.get(), in_bufs[alias_idx].data, bytes);
        // The handler may mutate the copy while the original stays immutable.
        in_bufs[alias_idx].data = out.storage.get();
      }
      out_bufs[i] = {};
      out_bufs[i].struct_size = XLA_FFI_Buffer_STRUCT_SIZE;
      out_bufs[i].dtype = dlffi::dtype_to_xla(dt);
      out_bufs[i].data = out.storage.get();
      out_bufs[i].rank = nd;
      out_bufs[i].dims = out.shape;
      ret_ptrs[i] = &out_bufs[i];
    }

    // Build sorted attributes.
    std::vector<int32_t> order(nattrs);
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
    std::vector<Attribute> attrs(nattrs);
    std::vector<XLA_FFI_AttrType> a_types(nattrs, XLA_FFI_AttrType_SCALAR);
    std::vector<XLA_FFI_ByteSpan*> a_name_ptrs(nattrs);
    std::vector<void*> a_ptrs(nattrs);
    for (int32_t k = 0; k < n_attrs; ++k) {
      auto& attr = attrs[k];
      int32_t idx = order[k];
      attr.name = {attr_names[idx], std::strlen(attr_names[idx])};
      a_name_ptrs[k] = &attr.name;
      int32_t kind = attr_kinds[idx];
      if (kind == 0 || kind == 2 || kind == 3)
        check(attr_i64, "null FFI integer attributes");
      if (kind == 1) check(attr_f64, "null FFI floating attributes");
      a_ptrs[k] = &attr.scalar;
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
        a_types[k] = XLA_FFI_AttrType_ARRAY;
        check(attr_i32_offs != nullptr, "null FFI int32 array offsets");
        int32_t beg = attr_i32_offs[idx], end = attr_i32_offs[idx + 1];
        check(
            beg >= 0 && end >= beg && (end == beg || attr_i32_arr != nullptr),
            "invalid FFI int32 array bounds");
        attr.array = {
            XLA_FFI_DataType_S32,
            size_t(end - beg),
            attr_i32_arr ? const_cast<int32_t*>(attr_i32_arr + beg) : nullptr};
        a_ptrs[k] = &attr.array;
      } else {
        throw std::invalid_argument("unsupported FFI attr kind");
      }
    }

    XLA_FFI_CallFrame frame{};
    frame.struct_size = XLA_FFI_CallFrame_STRUCT_SIZE;
    frame.api = dlffi::local_ffi_api();
    frame.ctx = nullptr;
    frame.stage = XLA_FFI_ExecutionStage_EXECUTE;
    frame.args.struct_size = XLA_FFI_Args_STRUCT_SIZE;
    frame.args.size = n_in;
    frame.args.types = arg_types.data();
    frame.args.args = arg_ptrs.data();
    frame.rets.struct_size = XLA_FFI_Rets_STRUCT_SIZE;
    frame.rets.size = n_out;
    frame.rets.types = ret_types.data();
    frame.rets.rets = ret_ptrs.data();
    frame.attrs.struct_size = XLA_FFI_Attrs_STRUCT_SIZE;
    frame.attrs.size = n_attrs;
    frame.attrs.types = a_types.data();
    frame.attrs.names = a_name_ptrs.data();
    frame.attrs.attrs = a_ptrs.data();

    auto* fn = reinterpret_cast<XLA_FFI_Handler*>(handler_ptr);
    XLA_FFI_Error* err = fn(&frame);
    if (err != nullptr) {
      auto* le = reinterpret_cast<dlffi::LocalFfiError*>(err);
      int status = write_dlpack_error(le->message.c_str(), err_buf, err_cap);
      delete le;
      return status;
    }
    detail::sync_dlpack_cuda();

    int32_t out_pos = 0;
    for (int32_t i = 0; i < n_out; ++i) {
      if (!out_keep || out_keep[i]) {
        auto& out = owned_out[i];
        out_ptrs[out_pos++] = export_dlpack<dlffi::device>(
            out.storage, out.dtype, out_bufs[i].rank, out.shape);
      }
    }
    return 0;
  } catch (const std::exception& e) {
    return write_dlpack_error(e.what(), err_buf, err_cap);
  } catch (...) {
    return write_dlpack_error("unknown native exception", err_buf, err_cap);
  }
}

int tmol_dlpack_build_ig(
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    tmol::kernels::DLManagedTensor** out_ptrs,
    int64_t bump_check,
    int64_t chunk_size,
    int64_t i64_as_u8,
    char* err_buf,
    size_t err_cap) {
  using namespace tmol::kernels;
  namespace dlffi = tmol::jax::dlffi;
  return dlffi::with_inputs(
      in_ptrs, n_in, out_ptrs, err_buf, err_cap, [&](TensorSpan in) {
        execute_dlpack_build_ig<dlffi::device>(
            in, out_ptrs, bump_check, chunk_size, i64_as_u8 != 0);
      });
}

int tmol_dlpack_stream_ig(
    int64_t op,
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    tmol::kernels::DLManagedTensor** out_ptrs,
    const int64_t* iattrs,
    int64_t i64_as_u8,
    char* err_buf,
    size_t err_cap) {
  using namespace tmol::kernels;
  namespace dlffi = tmol::jax::dlffi;
  return dlffi::with_inputs(
      in_ptrs, n_in, out_ptrs, err_buf, err_cap, [&](TensorSpan in) {
        execute_dlpack_stream_ig<dlffi::device>(
            op, in, out_ptrs, iattrs, i64_as_u8 != 0);
      });
}

int tmol_dlpack_anneal(
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    tmol::kernels::DLManagedTensor** out_ptrs,
    int64_t chunk_size,
    int64_t max_rotamers,
    int64_t n_trajectories,
    int64_t threads,
    char* err_buf,
    size_t err_cap) {
  using namespace tmol::kernels;
  namespace dlffi = tmol::jax::dlffi;
  return dlffi::with_inputs(
      in_ptrs, n_in, out_ptrs, err_buf, err_cap, [&](TensorSpan in) {
        execute_dlpack_anneal<dlffi::device>(
            in, out_ptrs, chunk_size, max_rotamers, n_trajectories, threads);
      });
}

int tmol_dlpack_rotamer_candidates(
    int64_t op,
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    tmol::kernels::DLManagedTensor** out_ptrs,
    const int64_t* iattrs,
    const double* fattrs,
    char* err_buf,
    size_t err_cap) {
  using namespace tmol::kernels;
  namespace dlffi = tmol::jax::dlffi;
  return dlffi::with_inputs(
      in_ptrs, n_in, out_ptrs, err_buf, err_cap, [&](TensorSpan in) {
        execute_dlpack_rotamer_candidates<dlffi::device>(
            op, in, out_ptrs, iattrs, fattrs);
      });
}

int tmol_dlpack_combine_channels(
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    tmol::kernels::DLManagedTensor** out_ptrs,
    int32_t n_sel,
    const int32_t* sel_idx,
    const double* weights,
    char* err_buf,
    size_t err_cap) {
  using namespace tmol::kernels;
  namespace dlffi = tmol::jax::dlffi;
  return dlffi::with_inputs(
      in_ptrs, n_in, out_ptrs, err_buf, err_cap, [&](TensorSpan in) {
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
    const tmol::kernels::DLManagedTensor* const* in_ptrs,
    int32_t n_in,
    tmol::kernels::DLManagedTensor** out_ptrs,
    int64_t param0,
    int64_t param1,
    char* err_buf,
    size_t err_cap) {
  using namespace tmol::kernels;
  namespace dlffi = tmol::jax::dlffi;
  return dlffi::with_inputs(
      in_ptrs, n_in, out_ptrs, err_buf, err_cap, [&](TensorSpan in) {
        check(n_in == (op == 2 ? 1 : 2), "index_rows input count mismatch");
        dispatch_real(in[0].dtype, [&](auto real) {
          index_rows_typed<dlffi::device, decltype(real)>(
              op, in, out_ptrs, param0, param1);
        });
      });
}

}  // extern "C"
#pragma GCC visibility pop
