/* native/hsk_result.h : Tier-0 P1/P2 C ABI device-result & DLPack event-sync header.
 * ====================================================================================
 * Standalone C / C++17 header requiring ZERO CUDA headers. When HSK_HAVE_CUDA and
 * __CUDACC__ are not defined, stream and event handles are opaque `void*` pointers
 * (matching `cudaStream_t` and `cudaEvent_t` binary representation on 64-bit platforms).
 *
 * P2 DLPack Stream & Event Synchronization Contract (for Wave D `native/cuda_bindings.cu`):
 *   - Producer kernels record `ready_event` on the producing CUDA stream before returning
 *     any `HskDeviceTensor` to the binding layer.
 *   - Consumer stream synchronization MUST use:
 *         cudaStreamWaitEvent(consumer_stream, ready_event, 0)
 *     NEVER call `cudaDeviceSynchronize()` for DLPack export/import handoffs.
 *   - NEVER rely on `nb::ndarray<nb::device::cuda>` auto-import / auto-sync on CUDA due
 *     to `wjakob/nanobind#1241`, and note that `DLManagedTensorVersioned` has NO `.stream`
 *     field: stream handoff occurs exclusively via the Python `__dlpack__(stream=...)`
 *     protocol using the exact sentinel values defined below:
 *       * HSK_DLPACK_STREAM_DEFAULT    =  1  (legacy default stream)
 *       * HSK_DLPACK_STREAM_PER_THREAD =  2  (per-thread default stream)
 *       * HSK_DLPACK_STREAM_NO_SYNC    = -1  (caller explicitly requests no stream wait)
 *       * Any other non-zero integer is interpreted as an opaque `cudaStream_t` pointer.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum supported tensor rank in the C ABI descriptors. */
#define HSK_MAX_NDIM 4

/* P2 DLPack stream-sentinel constants (DLPack Python Array API / __dlpack__(stream=...)). */
#define HSK_DLPACK_STREAM_DEFAULT    ((int64_t)1)
#define HSK_DLPACK_STREAM_PER_THREAD ((int64_t)2)
#define HSK_DLPACK_STREAM_NO_SYNC    ((int64_t)-1)

/* Scalar element data types supported by HSK C ABI tensors. */
typedef enum HskDType {
  HSK_F64 = 0,
  HSK_F32 = 1,
  HSK_I32 = 2,
  HSK_I64 = 3
} HskDType;

/* Device placement kinds matching DLPack `DLDeviceType` (`kDLCPU = 1`, `kDLCUDA = 2`). */
typedef enum HskDeviceKind {
  HSK_DEVICE_CPU  = 1,
  HSK_DEVICE_CUDA = 2
} HskDeviceKind;

/* C ABI status codes returned by native / device kernels. */
typedef enum HskResultStatus {
  HSK_OK              = 0,
  HSK_ERR_INVALID_ARG = 1,
  HSK_ERR_OOM         = 2,
  HSK_ERR_RUNTIME     = 3,
  HSK_ERR_BREAKDOWN   = 4
} HskResultStatus;

/* Non-owning strided buffer view (CPU or CUDA). Strides are expressed in elements. */
typedef struct HskBufferView {
  void* data;
  int32_t ndim;
  int64_t shape[HSK_MAX_NDIM];
  int64_t strides[HSK_MAX_NDIM];
  HskDType dtype;
  HskDeviceKind device_type;
  int32_t device_id;
  void* stream;       /* Opaque cudaStream_t (or NULL on CPU / default stream). */
  bool read_only;
} HskBufferView;

/* Owning or deleter-managed tensor descriptor with async CUDA event synchronization.
 * Strides are expressed in elements (not bytes). When `deleter != NULL`, the owner
 * releases underlying storage (and any associated event) by invoking `deleter(deleter_ctx)`.
 */
typedef struct HskDeviceTensor {
  void* data;
  int32_t ndim;
  int64_t shape[HSK_MAX_NDIM];
  int64_t strides[HSK_MAX_NDIM];
  HskDType dtype;
  HskDeviceKind device_type;
  int32_t device_id;
  void* stream;       /* Opaque producer cudaStream_t (or NULL). */
  void* ready_event;  /* Opaque cudaEvent_t recorded after producer completion (or NULL). */
  void (*deleter)(void*);
  void* deleter_ctx;
  bool read_only;
} HskDeviceTensor;

/* Device-resident SVD result (U may be empty when compute_u == false). */
typedef struct HskSvdResultDevice {
  HskDeviceTensor U;
  HskDeviceTensor S;
  HskDeviceTensor V;
  double certified_err;
  HskResultStatus status;
} HskSvdResultDevice;

/* Device-resident randomized Nystrom factors K ~= U diag(Lambda) U^T. */
typedef struct HskNystromFactorsDevice {
  HskDeviceTensor U;
  HskDeviceTensor Lambda;
  double shift_used;
  int64_t n;
  int64_t k;
  HskResultStatus status;
} HskNystromFactorsDevice;

/* Device-resident Nystrom-PCG solve result (single or batched RHS).
 * `pcg_status` mirrors `hsk::PcgStatus`: 0=Converged, 1=MaxIters, 2=ZeroRhs, 3=Breakdown.
 */
typedef struct HskPcgResultDevice {
  HskDeviceTensor Alpha;
  HskDeviceTensor col_iters;
  HskDeviceTensor col_rel_residual;
  HskDeviceTensor col_status;
  int32_t iters;
  double rel_residual;
  int32_t pcg_status;
  HskResultStatus status;
} HskPcgResultDevice;

static inline size_t hsk_dtype_size(HskDType dtype) {
  switch (dtype) {
    case HSK_F64: return 8;
    case HSK_F32: return 4;
    case HSK_I32: return 4;
    case HSK_I64: return 8;
    default:      return 0;
  }
}

static inline HskBufferView hsk_device_tensor_as_view(const HskDeviceTensor* t) {
  HskBufferView v;
  int i;
  v.data = t ? t->data : NULL;
  v.ndim = t ? t->ndim : 0;
  for (i = 0; i < HSK_MAX_NDIM; ++i) {
    v.shape[i] = t ? t->shape[i] : 0;
    v.strides[i] = t ? t->strides[i] : 0;
  }
  v.dtype = t ? t->dtype : HSK_F64;
  v.device_type = t ? t->device_type : HSK_DEVICE_CPU;
  v.device_id = t ? t->device_id : 0;
  v.stream = t ? t->stream : NULL;
  v.read_only = t ? t->read_only : true;
  return v;
}

static inline void hsk_device_tensor_release(HskDeviceTensor* t) {
  int i;
  if (!t) return;
  if (t->deleter != NULL) {
    void (*fn)(void*) = t->deleter;
    void* ctx = t->deleter_ctx;
    t->deleter = NULL;
    t->deleter_ctx = NULL;
    fn(ctx);
  }
  t->data = NULL;
  t->ndim = 0;
  for (i = 0; i < HSK_MAX_NDIM; ++i) {
    t->shape[i] = 0;
    t->strides[i] = 0;
  }
  t->stream = NULL;
  t->ready_event = NULL;
}

#ifdef __cplusplus
}  /* extern "C" */
#endif
