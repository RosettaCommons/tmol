// Private, same-revision ABI for trusted, already prepared contiguous tensors.
// The caller owns all buffers. Use a separate plan and scratch per in-flight
// call. Keep buffers alive until the supplied CUDA stream completes.
// Use nonoverlapping outputs and scratch. All CUDA buffers (including each
// replacement coordinate array) and the stream must use the current device.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TMOL_PLAN_ABI 1
// Permit Metal acceleration of eligible float32 terms on CPU buffers.
#define TMOL_PLAN_ALLOW_METAL (1ULL << 5)
typedef struct TmolPlan TmolPlan;
typedef struct {
  void* data;
  size_t bytes;
  int64_t shape[6];
  uint8_t rank;
  uint8_t dtype;  // F32, F64, I32, I64, I8, U8, Bool in internal DType order
} TmolBuffer;
typedef void (*TmolRange)(void*, int, int);
typedef void (*TmolParallel)(void*, int, int, TmolRange, void*);
typedef struct {
  void* stream;
  TmolParallel parallel;  // synchronous CPU callback, optional
  void* context;
  int threads;
} TmolExecutor;

#define TMOL_EXPORT __attribute__((visibility("default")))
// Host preparation uses the same typed contiguous buffers as the scorer.
// The caller initializes output buffers, including -1 for absent HBond bases.
typedef enum {
  TMOL_HISTIDINE,
  TMOL_LEAF_ATOMS,
  TMOL_HYDROGEN,
  TMOL_HBOND_BASES,
  TMOL_SPLINE
} TmolHostOp;
TMOL_EXPORT int tmol_cpu_prepare_v1(
    TmolHostOp op,
    const TmolBuffer* inputs,
    size_t count,
    const TmolBuffer* outputs,
    size_t nout,
    char* error,
    size_t capacity);
TMOL_EXPORT double tmol_cpu_hbond_reach_v1(void);
// Synchronously replay identical ordered index pages for block and chunk
// support (passes 0 and 1), then supply matching energies (pass 2).
// Return 1 for a page valid until the next call, 0 at pass end, -1 on error.
typedef int (*TmolReadPage)(
    void*, int, TmolBuffer* indices, TmolBuffer* values);
// Pass unpadded per-block counts, then either append all [pose, left, right]
// entries and scores to inputs or supply a reader (unpruned layouts only).
// Both entry indices and returned rotamer ids are batch-global.
TMOL_EXPORT int tmol_cpu_pack_v1(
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
    size_t capacity);
TMOL_EXPORT int tmol_cpu_grid_buffers_v1(
    int64_t operation,
    double spacing,
    double penalty,
    const TmolBuffer* inputs,
    size_t count,
    const TmolBuffer* outputs,
    size_t nout,
    char* error,
    size_t capacity);
TMOL_EXPORT int tmol_plan_prepare(
    uint32_t abi,
    const TmolBuffer* inputs,
    size_t count,
    uint64_t terms,
    uint64_t flags,
    double reach,
    int precise,
    TmolPlan** plan,
    size_t* scratch,
    char* error,
    size_t capacity);
TMOL_EXPORT int tmol_plan_run(
    TmolPlan* plan,
    TmolExecutor executor,
    TmolBuffer coords,
    TmolBuffer energy,
    const TmolBuffer* gradient,
    void* scratch,
    size_t bytes,
    char* error,
    size_t capacity);
TMOL_EXPORT void tmol_plan_destroy(TmolPlan* plan);
// Process-wide number of command buffers committed by this runtime.
TMOL_EXPORT uint64_t tmol_plan_metal_submissions(void);
TMOL_EXPORT int tmol_plan_metal_available(void);
#undef TMOL_EXPORT
#ifdef __cplusplus
}
#endif
