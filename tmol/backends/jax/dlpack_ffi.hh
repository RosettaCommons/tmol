// Universal zero-compile DLPack bridge for invoking any XLA FFI handler
// eagerly, plus tiny fused channel-combine and row gather/scatter kernels.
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

inline size_t dtype_bytes(DType dt) {
  switch (dt) {
    case DType::F32:
    case DType::I32:
      return 4;
    case DType::F64:
    case DType::I64:
      return 8;
    case DType::I8:
    case DType::U8:
    case DType::Bool:
      return 1;
  }
  return 1;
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

template <Device D>
struct RawOwnedBuffer {
  void* ptr = nullptr;
  DType dtype = DType::U8;
  int ndim = 0;
  int64_t shape[7] = {};
  size_t nbytes = 0;

  RawOwnedBuffer() = default;
  RawOwnedBuffer(const RawOwnedBuffer&) = delete;
  RawOwnedBuffer& operator=(const RawOwnedBuffer&) = delete;
  RawOwnedBuffer(RawOwnedBuffer&& o) noexcept
      : ptr(o.ptr), dtype(o.dtype), ndim(o.ndim), nbytes(o.nbytes) {
    for (int i = 0; i < 7; ++i) shape[i] = o.shape[i];
    o.ptr = nullptr;
  }
  ~RawOwnedBuffer() { free_owned_bytes<D>(ptr); }

  DLManagedTensor* release_dlpack() && {
    auto ctx = std::make_unique<OwnedDlpackCtx>();
    auto mt = std::make_unique<DLManagedTensor>();
#ifdef __CUDACC__
    if constexpr (D == Device::CUDA) {
      int dev = 0;
      cudaError_t err = cudaGetDevice(&dev);
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
      ctx->device_type = kDLCUDA;
      ctx->device_id = dev;
    } else
#endif
    {
      ctx->device_type = kDLCPU;
      ctx->device_id = 0;
    }
    for (int i = 0; i < ndim; ++i) ctx->shape[i] = shape[i];
    ctx->ptr = ptr;
    ptr = nullptr;
    mt->dl_tensor.data = ctx->ptr;
    mt->dl_tensor.device = {ctx->device_type, ctx->device_id};
    mt->dl_tensor.ndim = ndim;
    mt->dl_tensor.dtype = dtype_to_dlpack(dtype);
    mt->dl_tensor.shape = ctx->shape;
    mt->dl_tensor.strides = nullptr;
    mt->dl_tensor.byte_offset = 0;
    mt->manager_ctx = ctx.release();
    mt->deleter = &owned_dlpack_deleter<D>;
    return mt.release();
  }
};

template <Device D, typename Real>
void combine_channels_typed(
    TensorSpan in_span,
    DLManagedTensor** out_ptrs,
    int32_t n_sel,
    const int32_t* sel_idx,
    const double* weights,
    bool has_accum) {
  Views<D> in{in_span};
  auto vals = in.template v<Real, 2>(0, {-1, -1});
  int64_t c = vals.size(0), n = vals.size(1);
  check(n_sel >= 0 && n_sel <= 8, "combine_channels supports up to 8 channels");
  std::array<int32_t, 8> sidx{};
  std::array<Real, 8> warr{};
  for (int i = 0; i < n_sel; ++i) {
    check(sel_idx[i] >= 0 && sel_idx[i] < c, "combine_channels index OOB");
    sidx[i] = sel_idx[i];
    warr[i] = Real(weights[i]);
  }
  int n_d = score::common::checked_dispatch_size(n, "combine_channels");
  ContextManager mgr;
  LAUNCH_BOX_128;
  if (has_accum) {
    auto acc = in.template v<Real, 1>(1, {n});
    auto out = OwnedPack<Real, 1, D>::empty({n});
    auto out_v = out.view;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, n_d, [=] TMOL_DEVICE_FUNC(int j) {
          Real sum = acc[j];
          for (int k = 0; k < n_sel; ++k) sum += vals[sidx[k]][j] * warr[k];
          out_v[j] = sum;
        });
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(out).release_dlpack(false);
  } else {
    auto out = OwnedPack<Real, 1, D>::empty({n});
    auto out_v = out.view;
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, n_d, [=] TMOL_DEVICE_FUNC(int j) {
          Real sum = Real(0);
          for (int k = 0; k < n_sel; ++k) sum += vals[sidx[k]][j] * warr[k];
          out_v[j] = sum;
        });
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(out).release_dlpack(false);
  }
}

template <Device D, typename Real>
void index_rows_typed(
    int32_t op,
    TensorSpan in_span,
    DLManagedTensor** out_ptrs,
    int64_t param0,
    int64_t param1) {
  check(op == 0 || op == 1 || op == 2, "invalid index_rows op");
  Views<D> in{in_span};
  auto src = in.template v<Real, 2>(0, {-1, -1});
  int64_t cols = src.size(1);
  ContextManager mgr;
  LAUNCH_BOX_128;
  if (op == 2) {
    // all_finite check: src [N, cols] -> int32[1] (1 if all finite else 0)
    int64_t total_f = score::common::checked_dispatch_product(
        src.size(0), cols, "all_finite");
    auto flag = OwnedPack<int32_t, 1, D>::zeros({1});
    auto fv = flag.view;
    const Real* ptr = src.data();
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, int(total_f), [=] TMOL_DEVICE_FUNC(int k) {
          Real v = ptr[k];
          if (!(v == v) || v - v != Real(0)) KernelOps<D>::bitwise_or(fv[0], 1);
        });
    int32_t bad = KernelOps<D>::reduce(
        mgr, flag.view.data(), 1, tmol::portable::plus_t<int32_t>());
    auto out = OwnedPack<int32_t, 1, D>::full({1}, bad ? 0 : 1);
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(out).release_dlpack(false);
    return;
  }
  auto idx = in.template v<int32_t, 1>(1, {-1});
  int64_t n = idx.size(0);
  int64_t total_elems =
      score::common::checked_dispatch_product(n, cols, "index_rows");
  if (op == 0) {
    // Gather rows: out[pad + i, c] = src[idx[i], c] (with optional leading zero
    // row).
    check(param0 >= 0 && param0 <= INT32_MAX - n, "index_rows invalid pad");
    int64_t pad = param0;
    auto out = OwnedPack<Real, 2, D>::zeros({n + pad, cols});
    auto ov = out.view;
    auto bad_flag = OwnedPack<int32_t, 1, D>::zeros({1});
    auto bv = bad_flag.view;
    int64_t const src_rows = src.size(0);
    int c_i = int(cols), pad_i = int(pad);
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, int(total_elems), [=] TMOL_DEVICE_FUNC(int k) {
          int i = k / c_i, c = k % c_i;
          int row = idx[i];
          if (row < 0 || row >= src_rows) {
            KernelOps<D>::bitwise_or(bv[0], 1);
            return;
          }
          ov[i + pad_i][c] = src[row][c];
        });
    if (total_elems > 0
        && KernelOps<D>::reduce(
            mgr, bad_flag.view.data(), 1, tmol::portable::plus_t<int32_t>()))
      throw std::out_of_range("index_rows gather index out of bounds");
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(out).release_dlpack(false);
  } else {
    // Scatter rows: out[idx[i], c] = src[i + src_off, c] into [out_rows, cols].
    check(
        param0 >= 0 && param1 >= 0 && param1 + n <= src.size(0),
        "index_rows invalid scatter bounds");
    int64_t out_rows = param0, src_off = param1;
    auto out = OwnedPack<Real, 2, D>::zeros({out_rows, cols});
    auto ov = out.view;
    auto bad_flag = OwnedPack<int32_t, 1, D>::zeros({1});
    auto bv = bad_flag.view;
    int c_i = int(cols), so_i = int(src_off);
    KernelOps<D>::template forall_independent<launch_t>(
        mgr, int(total_elems), [=] TMOL_DEVICE_FUNC(int k) {
          int i = k / c_i, c = k % c_i;
          int row = idx[i];
          if (row < 0 || row >= out_rows) {
            KernelOps<D>::bitwise_or(bv[0], 1);
            return;
          }
          ov[row][c] = src[i + so_i][c];
        });
    if (total_elems > 0
        && KernelOps<D>::reduce(
            mgr, bad_flag.view.data(), 1, tmol::portable::plus_t<int32_t>()))
      throw std::out_of_range("index_rows scatter index out of bounds");
    detail::sync_dlpack_cuda();
    out_ptrs[0] = std::move(out).release_dlpack(false);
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
    DlpackExecGuard<TMOL_DLPACK_DEV> guard(in_ptrs, n_in);

    // Bind inputs to XLA_FFI_Buffer.
    const size_t nin = static_cast<size_t>(n_in);
    const size_t nout = static_cast<size_t>(n_out);
    const size_t nattrs = static_cast<size_t>(n_attrs);
    std::vector<XLA_FFI_Buffer> in_bufs(nin);
    std::vector<size_t> in_nbytes(nin, 0);
    std::vector<XLA_FFI_ArgType> arg_types(nin, XLA_FFI_ArgType_BUFFER);
    std::vector<void*> arg_ptrs(nin);
    std::vector<std::array<int64_t, 7>> in_dims(nin);
    for (int32_t i = 0; i < n_in; ++i) {
      TensorRef r = dlpack_to_ref(in_ptrs[i]);
      in_nbytes[i] = r.size_bytes();
      for (int d = 0; d < r.ndim; ++d) in_dims[i][d] = r.shape[d];
      in_bufs[i] = {};
      in_bufs[i].struct_size = XLA_FFI_Buffer_STRUCT_SIZE;
      in_bufs[i].dtype = dlffi::dtype_to_xla(r.dtype);
      in_bufs[i].data = r.data;
      in_bufs[i].rank = r.ndim;
      in_bufs[i].dims = in_dims[i].data();
      arg_ptrs[i] = &in_bufs[i];
    }

    // Allocate outputs (copying aliased inputs into owned outputs for
    // immutability).
    std::vector<dlffi::RawOwnedBuffer<TMOL_DLPACK_DEV>> owned_out(nout);
    std::vector<XLA_FFI_Buffer> out_bufs(nout);
    std::vector<XLA_FFI_RetType> ret_types(nout, XLA_FFI_RetType_BUFFER);
    std::vector<void*> ret_ptrs(nout);
    int64_t shape_pos = 0;
    for (int32_t i = 0; i < n_out; ++i) {
      DType dt = dlffi::code_to_dtype(out_dtypes[i]);
      int nd = out_ndims[i];
      check(nd >= 0 && nd <= 7, "FFI output rank out of range");
      constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
      size_t elems = 1;
      owned_out[i].dtype = dt;
      owned_out[i].ndim = nd;
      check(nd == 0 || out_shapes != nullptr, "null FFI output shapes");
      for (int d = 0; d < nd; ++d) {
        int64_t dim = out_shapes[shape_pos++];
        check(dim >= 0, "negative FFI output shape");
        owned_out[i].shape[d] = dim;
        size_t const ud = size_t(dim);
        if (ud != 0 && elems > kMaxSize / ud)
          throw std::overflow_error("FFI output element count overflow");
        elems *= ud;
      }
      size_t const elem_bytes = dlffi::dtype_bytes(dt);
      if (elems > kMaxSize / elem_bytes)
        throw std::overflow_error("FFI output byte size overflow");
      owned_out[i].nbytes = elems * elem_bytes;
      owned_out[i].ptr =
          alloc_owned_bytes<TMOL_DLPACK_DEV>(owned_out[i].nbytes);
      int32_t alias_idx = out_alias ? out_alias[i] : -1;
      if (alias_idx >= 0) {
        check(alias_idx < n_in, "FFI alias index OOB");
        check(
            in_nbytes[alias_idx] >= owned_out[i].nbytes,
            "FFI aliased input smaller than output");
        dlffi::copy_device_bytes<TMOL_DLPACK_DEV>(
            owned_out[i].ptr, in_bufs[alias_idx].data, owned_out[i].nbytes);
        // Point aliased input buffer to the copied buffer so handler mutates
        // output!
        in_bufs[alias_idx].data = owned_out[i].ptr;
      }
      out_bufs[i] = {};
      out_bufs[i].struct_size = XLA_FFI_Buffer_STRUCT_SIZE;
      out_bufs[i].dtype = dlffi::dtype_to_xla(dt);
      out_bufs[i].data = owned_out[i].ptr;
      out_bufs[i].rank = nd;
      out_bufs[i].dims = owned_out[i].shape;
      ret_ptrs[i] = &out_bufs[i];
    }

    // Build sorted attributes.
    std::vector<int32_t> order(nattrs);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      return std::strcmp(attr_names[a], attr_names[b]) < 0;
    });
    std::vector<XLA_FFI_AttrType> a_types(nattrs);
    std::vector<XLA_FFI_ByteSpan> a_name_spans(nattrs);
    std::vector<XLA_FFI_ByteSpan*> a_name_ptrs(nattrs);
    std::vector<XLA_FFI_Scalar> a_scalars(nattrs);
    std::vector<XLA_FFI_Array> a_arrays(nattrs);
    std::vector<int64_t> a_i64_store(nattrs);
    std::vector<double> a_f64_store(nattrs);
    std::vector<uint8_t> a_bool_store(nattrs);
    std::vector<int32_t> a_i32_store(nattrs);
    std::vector<void*> a_ptrs(nattrs);
    for (int32_t k = 0; k < n_attrs; ++k) {
      int32_t idx = order[k];
      a_name_spans[k] = {attr_names[idx], std::strlen(attr_names[idx])};
      a_name_ptrs[k] = &a_name_spans[k];
      int32_t kind = attr_kinds[idx];
      if (kind == 0) {
        a_types[k] = XLA_FFI_AttrType_SCALAR;
        a_i64_store[k] = attr_i64[idx];
        a_scalars[k] = {XLA_FFI_DataType_S64, &a_i64_store[k]};
        a_ptrs[k] = &a_scalars[k];
      } else if (kind == 1) {
        a_types[k] = XLA_FFI_AttrType_SCALAR;
        a_f64_store[k] = attr_f64[idx];
        a_scalars[k] = {XLA_FFI_DataType_F64, &a_f64_store[k]};
        a_ptrs[k] = &a_scalars[k];
      } else if (kind == 2) {
        a_types[k] = XLA_FFI_AttrType_SCALAR;
        a_bool_store[k] = attr_i64[idx] != 0 ? 1 : 0;
        a_scalars[k] = {XLA_FFI_DataType_PRED, &a_bool_store[k]};
        a_ptrs[k] = &a_scalars[k];
      } else if (kind == 3) {
        a_types[k] = XLA_FFI_AttrType_SCALAR;
        a_i32_store[k] = int32_t(attr_i64[idx]);
        a_scalars[k] = {XLA_FFI_DataType_S32, &a_i32_store[k]};
        a_ptrs[k] = &a_scalars[k];
      } else if (kind == 4) {
        a_types[k] = XLA_FFI_AttrType_ARRAY;
        check(attr_i32_offs != nullptr, "null FFI int32 array offsets");
        int32_t beg = attr_i32_offs[idx], end = attr_i32_offs[idx + 1];
        check(
            beg >= 0 && end >= beg && (end == beg || attr_i32_arr != nullptr),
            "invalid FFI int32 array bounds");
        a_arrays[k] = {
            XLA_FFI_DataType_S32,
            size_t(end - beg),
            const_cast<int32_t*>(attr_i32_arr + beg)};
        a_ptrs[k] = &a_arrays[k];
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
      std::string msg = le->message;
      delete le;
      return write_dlpack_error(msg.c_str(), err_buf, err_cap);
    }
    detail::sync_dlpack_cuda();

    int32_t out_pos = 0;
    for (int32_t i = 0; i < n_out; ++i) {
      if (!out_keep || out_keep[i]) {
        out_ptrs[out_pos++] = std::move(owned_out[i]).release_dlpack();
      }
    }
    return 0;
  } catch (const std::exception& e) {
    return write_dlpack_error(e.what(), err_buf, err_cap);
  } catch (...) {
    return write_dlpack_error("unknown native exception", err_buf, err_cap);
  }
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
  try {
    check(n_in == 1 || n_in == 2, "combine_channels expects 1 or 2 inputs");
    check(out_ptrs != nullptr, "combine_channels null output pointer");
    check(
        n_sel == 0 || (sel_idx != nullptr && weights != nullptr),
        "combine_channels null selection or weights");
    DlpackExecGuard<TMOL_DLPACK_DEV> guard(in_ptrs, n_in);
    std::array<TensorRef, 32> refs{};
    dlpack_bind_inputs<TMOL_DLPACK_DEV>(in_ptrs, n_in, refs);
    dispatch_real(refs[0].dtype, [&](auto real_tag) {
      dlffi::combine_channels_typed<TMOL_DLPACK_DEV, decltype(real_tag)>(
          {refs.data(), size_t(n_in)},
          out_ptrs,
          n_sel,
          sel_idx,
          weights,
          n_in == 2);
    });
    return 0;
  } catch (const std::exception& e) {
    return write_dlpack_error(e.what(), err_buf, err_cap);
  } catch (...) {
    return write_dlpack_error("unknown native exception", err_buf, err_cap);
  }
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
  try {
    check(n_in == (op == 2 ? 1 : 2), "index_rows input count mismatch");
    check(out_ptrs != nullptr, "index_rows null output pointer");
    DlpackExecGuard<TMOL_DLPACK_DEV> guard(in_ptrs, n_in);
    std::array<TensorRef, 32> refs{};
    dlpack_bind_inputs<TMOL_DLPACK_DEV>(in_ptrs, n_in, refs);
    dispatch_real(refs[0].dtype, [&](auto real_tag) {
      dlffi::index_rows_typed<TMOL_DLPACK_DEV, decltype(real_tag)>(
          op, {refs.data(), size_t(n_in)}, out_ptrs, param0, param1);
    });
    return 0;
  } catch (const std::exception& e) {
    return write_dlpack_error(e.what(), err_buf, err_cap);
  } catch (...) {
    return write_dlpack_error("unknown native exception", err_buf, err_cap);
  }
}

}  // extern "C"
#pragma GCC visibility pop
