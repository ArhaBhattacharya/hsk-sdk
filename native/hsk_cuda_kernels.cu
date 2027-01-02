#include "hsk_cuda_kernels.hpp"

#include "hsk_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace hsk_cuda {
namespace {

cudaStream_t as_stream(void* stream) {
    const auto raw = reinterpret_cast<std::uintptr_t>(stream);
    if (raw == static_cast<std::uintptr_t>(HSK_DLPACK_STREAM_DEFAULT)) return cudaStreamLegacy;
    if (raw == static_cast<std::uintptr_t>(HSK_DLPACK_STREAM_PER_THREAD)) return cudaStreamPerThread;
    return reinterpret_cast<cudaStream_t>(stream);
}

struct ScopedDevice {
    int previous = 0;
    bool switched = false;
    explicit ScopedDevice(int target) {
        HSK_CUDA_CHECK(cudaGetDevice(&previous));
        if (previous != target) {
            HSK_CUDA_CHECK(cudaSetDevice(target));
            switched = true;
        }
    }
    ~ScopedDevice() noexcept {
        if (switched) cudaSetDevice(previous);
    }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
};

// The adapters drain their stream before releasing the workspace back to the
// thread-local cache. Calls can therefore reuse it even when the stream changes.
struct WorkspaceDeleter {
    int device_id;
    void operator()(ImplicitKernelWorkspace* workspace) const noexcept {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess) {
            delete workspace;
            return;
        }
        const bool switched = previous != device_id && cudaSetDevice(device_id) == cudaSuccess;
        delete workspace;
        if (switched) cudaSetDevice(previous);
    }
};

ImplicitKernelWorkspace& implicit_workspace(int device_id) {
    using WorkspacePtr = std::unique_ptr<ImplicitKernelWorkspace, WorkspaceDeleter>;
    thread_local std::unordered_map<int, WorkspacePtr> workspaces;
    auto it = workspaces.find(device_id);
    if (it == workspaces.end()) {
        WorkspacePtr entry(new ImplicitKernelWorkspace, WorkspaceDeleter{device_id});
        it = workspaces.emplace(device_id, std::move(entry)).first;
    }
    return *it->second;
}

struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool active = true;
    explicit StreamSyncGuard(cudaStream_t value) : stream(value) {}
    void sync() {
        if (active) {
            active = false;
            HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    ~StreamSyncGuard() noexcept {
        if (active) cudaStreamSynchronize(stream);
    }
    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
};

struct DeviceTensorOwner {
    void* device_ptr = nullptr;
    cudaEvent_t ready_event = nullptr;
    int device_id = 0;

    ~DeviceTensorOwner() noexcept {
        if (!device_ptr && !ready_event) return;
        int previous_device = 0;
        const cudaError_t get_status = cudaGetDevice(&previous_device);
        const cudaError_t set_status = (get_status == cudaSuccess && previous_device != device_id)
            ? cudaSetDevice(device_id)
            : cudaSuccess;
        if (set_status == cudaSuccess) {
            if (ready_event) cudaEventDestroy(ready_event);
            if (device_ptr) cudaFree(device_ptr);
        }
        if (get_status == cudaSuccess && previous_device != device_id) {
            cudaSetDevice(previous_device);
        }
    }
};

void destroy_tensor_owner(void* opaque) noexcept {
    std::unique_ptr<DeviceTensorOwner> owner(static_cast<DeviceTensorOwner*>(opaque));
}

// Device copies of host inputs. A buffer belongs to the device it was allocated on, so there is one
// set per device. cudaMalloc provides alignment for every supported index and value width.
struct HostStaging {
    DeviceBuf<std::uint8_t> dense, a, b, values;
};

HostStaging& host_staging() {
    thread_local std::unordered_map<int, HostStaging> by_device;
    return by_device[cuda_current_device()];
}

constexpr std::size_t kMaxSparseChunkNnz = 16000000;
constexpr std::int64_t kMaxCsrChunkRows = 1000000;

template <class T>
const T* stage_sparse(DeviceBuf<std::uint8_t>& buffer, const T* src, std::size_t count,
                      cudaStream_t stream) {
    const std::size_t bytes = mul_size_t(count, sizeof(T));
    buffer.alloc(bytes);
    HSK_CUDA_CHECK(cudaMemcpyAsync(buffer.get(), src, bytes, cudaMemcpyHostToDevice, stream));
    return reinterpret_cast<const T*>(buffer.get());
}

template <class Fn>
void dispatch_host_sparse(const void* a, const void* b, const void* values,
                          ScalarType index_type, ScalarType value_type, Fn&& fn) {
    if (value_type != ScalarType::F32 && value_type != ScalarType::F64)
        throw std::invalid_argument("sparse value dtype must be float32 or float64");
    auto dispatch_values = [&](const auto* first, const auto* second) {
        if (value_type == ScalarType::F32)
            fn(first, second, static_cast<const float*>(values));
        else
            fn(first, second, static_cast<const double*>(values));
    };
    if (index_type == ScalarType::I32)
        dispatch_values(static_cast<const std::int32_t*>(a), static_cast<const std::int32_t*>(b));
    else if (index_type == ScalarType::I64)
        dispatch_values(static_cast<const std::int64_t*>(a), static_cast<const std::int64_t*>(b));
    else
        throw std::invalid_argument("sparse index dtype must be int32 or int64");
}

template <class IT, class VT>
void update_coo_dispatch(GpuStreamingSketch& sketch, const void* rows, const void* cols,
                         const void* values, std::size_t nnz, ScalarType index_type,
                         ScalarType value_type, double scale, cudaStream_t stream,
                         bool skip_validation) {
    if (index_type == ScalarType::I32 && value_type == ScalarType::F32) {
        sketch.update_coo(static_cast<const std::int32_t*>(rows), static_cast<const std::int32_t*>(cols),
                          static_cast<const float*>(values), nnz, scale, stream, skip_validation);
    } else if (index_type == ScalarType::I32 && value_type == ScalarType::F64) {
        sketch.update_coo(static_cast<const std::int32_t*>(rows), static_cast<const std::int32_t*>(cols),
                          static_cast<const double*>(values), nnz, scale, stream, skip_validation);
    } else if (index_type == ScalarType::I64 && value_type == ScalarType::F32) {
        sketch.update_coo(static_cast<const std::int64_t*>(rows), static_cast<const std::int64_t*>(cols),
                          static_cast<const float*>(values), nnz, scale, stream, skip_validation);
    } else {
        sketch.update_coo(static_cast<const std::int64_t*>(rows), static_cast<const std::int64_t*>(cols),
                          static_cast<const double*>(values), nnz, scale, stream, skip_validation);
    }
}

}  // namespace

struct GpuStreamingSketchHandle {
    explicit GpuStreamingSketchHandle(std::unique_ptr<GpuStreamingSketch> value)
        : sketch(std::move(value)) {}
    std::unique_ptr<GpuStreamingSketch> sketch;
};

void* cuda_context_for_device(int device_id) {
    thread_local std::unordered_map<int, std::unique_ptr<CudaContext>> contexts;
    ScopedDevice dev(device_id);
    auto& context = contexts[device_id];
    if (!context) context = std::make_unique<CudaContext>();
    return context.get();
}
int cuda_current_device() {
    int device_id = 0;
    HSK_CUDA_CHECK(cudaGetDevice(&device_id));
    return device_id;
}
int cuda_device_count() {
    int count = 0;
    HSK_CUDA_CHECK(cudaGetDeviceCount(&count));
    return count;
}

SketchBlobInfo sketch_inspect_bytes(const std::uint8_t* bytes, std::size_t size) {
    const auto header = hsk2::read_header_any(bytes, size);
    SketchBlobInfo info;
    info.version = header.format_version;
    info.family = header.family == hsk2::SketchFamily::PureSparseStack
        ? SketchFamily::PureSparseStack : SketchFamily::CountSketchSRHT;
    info.m = header.m; info.n = header.n; info.rank = header.rank;
    info.oversample = header.oversample; info.l = header.l; info.s = header.s;
    info.core_factor = header.core_factor; info.c_factor = header.c_factor;
    info.zeta_omega = header.zeta_omega; info.zeta_psi = header.zeta_psi;
    info.seed = header.seed; info.checksum = header.checksum; info.blob_bytes = size;
    return info;
}

int cuda_pointer_device_id(const void* ptr) {
    if (!ptr) throw std::invalid_argument("CUDA pointer is null");
    cudaPointerAttributes attributes{};
    HSK_CUDA_CHECK(cudaPointerGetAttributes(&attributes, ptr));
#if CUDART_VERSION >= 10000
    if (attributes.type != cudaMemoryTypeDevice && attributes.type != cudaMemoryTypeManaged)
        throw std::invalid_argument("pointer is not CUDA device memory");
#else
    if (attributes.memoryType != cudaMemoryTypeDevice)
        throw std::invalid_argument("pointer is not CUDA device memory");
#endif
    return attributes.device;
}

void cuda_wait_external_stream(void* target_stream, void* producer_stream, int device_id) {
    int previous_device = 0;
    HSK_CUDA_CHECK(cudaGetDevice(&previous_device));
    HSK_CUDA_CHECK(cudaSetDevice(device_id));
    struct RestoreDevice { int device; ~RestoreDevice() { cudaSetDevice(device); } } restore{previous_device};
    cudaEvent_t event = nullptr;
    HSK_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    try {
        HSK_CUDA_CHECK(cudaEventRecord(event, as_stream(producer_stream)));
        HSK_CUDA_CHECK(cudaStreamWaitEvent(as_stream(target_stream), event, 0));
    } catch (...) {
        cudaEventDestroy(event);
        throw;
    }
    HSK_CUDA_CHECK(cudaEventDestroy(event));
}

GpuStreamingSketchHandle* sketch_create(int m, int n, int rank, int oversample,
                                        double core_factor, double c_factor,
                                        std::uint64_t seed, SketchFamily family,
                                        int zeta_omega, int zeta_psi) {
    const auto native_family = family == SketchFamily::PureSparseStack
        ? hsk2::SketchFamily::PureSparseStack : hsk2::SketchFamily::CountSketchSRHT;
    return new GpuStreamingSketchHandle(std::make_unique<GpuStreamingSketch>(
        m, n, rank, oversample, core_factor, c_factor, seed, native_family,
        zeta_omega, zeta_psi));
}

void sketch_destroy(GpuStreamingSketchHandle* sketch) noexcept { delete sketch; }
std::int64_t sketch_m(const GpuStreamingSketchHandle* s) { return s->sketch->m(); }
std::int64_t sketch_n(const GpuStreamingSketchHandle* s) { return s->sketch->n(); }
std::int64_t sketch_rank(const GpuStreamingSketchHandle* s) { return s->sketch->rank(); }
std::int64_t sketch_oversample(const GpuStreamingSketchHandle* s) { return s->sketch->oversample(); }
std::int64_t sketch_l(const GpuStreamingSketchHandle* s) { return s->sketch->l(); }
std::int64_t sketch_s(const GpuStreamingSketchHandle* s) { return s->sketch->s(); }
double sketch_core_factor(const GpuStreamingSketchHandle* s) { return s->sketch->core_factor(); }
double sketch_c_factor(const GpuStreamingSketchHandle* s) { return s->sketch->c_factor(); }
std::uint64_t sketch_seed(const GpuStreamingSketchHandle* s) { return s->sketch->seed(); }
SketchFamily sketch_family(const GpuStreamingSketchHandle* s) {
    return s->sketch->family() == hsk2::SketchFamily::PureSparseStack
        ? SketchFamily::PureSparseStack : SketchFamily::CountSketchSRHT;
}
int sketch_zeta_omega(const GpuStreamingSketchHandle* s) { return s->sketch->zeta_omega(); }
int sketch_zeta_psi(const GpuStreamingSketchHandle* s) { return s->sketch->zeta_psi(); }
std::size_t sketch_blob_size(const GpuStreamingSketchHandle* s) { return s->sketch->blob_size(); }
const double* sketch_d_yt(const GpuStreamingSketchHandle* s) { return s->sketch->d_yt(); }
const double* sketch_d_w(const GpuStreamingSketchHandle* s) { return s->sketch->d_w(); }
std::vector<double> sketch_copy_state(const GpuStreamingSketchHandle* s, bool yt, void* stream) {
    const std::size_t count = yt
        ? static_cast<std::size_t>(s->sketch->l()) * s->sketch->m()
        : static_cast<std::size_t>(s->sketch->s()) * s->sketch->n();
    std::vector<double> result(count);
    HSK_CUDA_CHECK(cudaMemcpyAsync(result.data(), yt ? s->sketch->d_yt() : s->sketch->d_w(),
                                   count * sizeof(double), cudaMemcpyDeviceToHost, as_stream(stream)));
    HSK_CUDA_CHECK(cudaStreamSynchronize(as_stream(stream)));
    return result;
}
void sketch_clear(GpuStreamingSketchHandle* sketch, void* stream) {
    sketch->sketch->clear(as_stream(stream));
}
void sketch_merge(GpuStreamingSketchHandle* dst, const GpuStreamingSketchHandle* src, void* stream) {
    if (!dst || !dst->sketch || !src || !src->sketch)
        throw std::invalid_argument("sketch handle is null");
    dst->sketch->merge(*src->sketch, as_stream(stream));
}

void sketch_update_dense_device(GpuStreamingSketchHandle* handle, const void* data,
                                ScalarType value_type, std::int64_t rows, std::int64_t cols,
                                std::int64_t row_stride, std::int64_t col_stride,
                                std::int64_t row_offset, std::int64_t col_offset,
                                double scale, void* stream) {
    if (!handle || !handle->sketch)
        throw std::invalid_argument("sketch handle is null");
    if (rows < 0 || cols < 0 || row_stride < 0 || col_stride < 0)
        throw std::invalid_argument("dense input has invalid dimensions or negative strides");
    if (value_type == ScalarType::F32) {
        handle->sketch->update_dense_block(static_cast<const float*>(data), rows, cols,
            row_stride, col_stride, row_offset, col_offset, scale, as_stream(stream));
    } else if (value_type == ScalarType::F64) {
        handle->sketch->update_dense_block(static_cast<const double*>(data), rows, cols,
            row_stride, col_stride, row_offset, col_offset, scale, as_stream(stream));
    } else {
        throw std::invalid_argument("dense value dtype must be float32 or float64");
    }
}

void sketch_update_dense_host(GpuStreamingSketchHandle* handle, const void* data,
                              ScalarType value_type, std::int64_t rows, std::int64_t cols,
                              std::int64_t row_stride, std::int64_t col_stride,
                              std::int64_t row_offset, std::int64_t col_offset,
                              double scale, void* stream) {
    if (!handle || !handle->sketch)
        throw std::invalid_argument("sketch handle is null");
    if (!data || rows < 0 || cols < 0 || row_stride < 0 || col_stride < 0)
        throw std::invalid_argument("dense input has invalid dimensions or negative strides");
    if (value_type != ScalarType::F32 && value_type != ScalarType::F64)
        throw std::invalid_argument("dense value dtype must be float32 or float64");
    const std::size_t element_size = value_type == ScalarType::F32 ? sizeof(float) : sizeof(double);
    const std::size_t max_index = rows == 0 || cols == 0 ? 0 :
        static_cast<std::size_t>((rows - 1) * row_stride + (cols - 1) * col_stride + 1);
    const std::size_t bytes = mul_size_t(max_index, element_size);
    const void* d_ptr = nullptr;
    if (bytes > 0) {
        auto& buffer = host_staging().dense;
        buffer.alloc(bytes);
        HSK_CUDA_CHECK(cudaMemcpyAsync(buffer.get(), data, bytes, cudaMemcpyHostToDevice, as_stream(stream)));
        d_ptr = buffer.get();
    }
    if (value_type == ScalarType::F32)
        handle->sketch->update_dense_block(reinterpret_cast<const float*>(d_ptr), rows, cols,
            row_stride, col_stride, row_offset, col_offset, scale, as_stream(stream));
    else
        handle->sketch->update_dense_block(reinterpret_cast<const double*>(d_ptr), rows, cols,
            row_stride, col_stride, row_offset, col_offset, scale, as_stream(stream));
    HSK_CUDA_CHECK(cudaStreamSynchronize(as_stream(stream)));
}

void sketch_update_coo_device(GpuStreamingSketchHandle* sketch, const void* rows,
                              const void* cols, const void* values, std::size_t nnz,
                              ScalarType index_type, ScalarType value_type,
                              double scale, void* stream, bool skip_validation) {
    if (index_type != ScalarType::I32 && index_type != ScalarType::I64)
        throw std::invalid_argument("COO index dtype must be int32 or int64");
    if (value_type != ScalarType::F32 && value_type != ScalarType::F64)
        throw std::invalid_argument("COO value dtype must be float32 or float64");
    update_coo_dispatch<int, double>(*sketch->sketch, rows, cols, values, nnz,
                                     index_type, value_type, scale, as_stream(stream), skip_validation);
}

void sketch_update_csr_device(GpuStreamingSketchHandle* handle, const void* indptr,
                              const void* indices, const void* values, std::size_t nnz,
                              std::int64_t rows, std::int64_t row_offset,
                              ScalarType index_type, ScalarType value_type,
                              double scale, void* stream, bool skip_validation) {
    auto& sketch = *handle->sketch;
    const cudaStream_t cuda_stream = as_stream(stream);
    if (index_type == ScalarType::I32 && value_type == ScalarType::F32) {
        sketch.update_csr<std::int32_t, float>(
            static_cast<const std::int32_t*>(indptr), static_cast<const std::int32_t*>(indices),
            static_cast<const float*>(values), nnz, scale, cuda_stream, row_offset, skip_validation, rows);
    } else if (index_type == ScalarType::I32 && value_type == ScalarType::F64) {
        sketch.update_csr<std::int32_t, double>(
            static_cast<const std::int32_t*>(indptr), static_cast<const std::int32_t*>(indices),
            static_cast<const double*>(values), nnz, scale, cuda_stream, row_offset, skip_validation, rows);
    } else if (index_type == ScalarType::I64 && value_type == ScalarType::F32) {
        sketch.update_csr<std::int64_t, float>(
            static_cast<const std::int64_t*>(indptr), static_cast<const std::int64_t*>(indices),
            static_cast<const float*>(values), nnz, scale, cuda_stream, row_offset, skip_validation, rows);
    } else if (index_type == ScalarType::I64 && value_type == ScalarType::F64) {
        sketch.update_csr<std::int64_t, double>(
            static_cast<const std::int64_t*>(indptr), static_cast<const std::int64_t*>(indices),
            static_cast<const double*>(values), nnz, scale, cuda_stream, row_offset, skip_validation, rows);
    } else {
        throw std::invalid_argument("CSR dtypes must use int32/int64 indices and float32/float64 values");
    }
}

namespace {

template <class IT, class VT>
void update_coo_host(GpuStreamingSketch& sketch, const IT* rows, const IT* cols,
                     const VT* values, std::size_t nnz, double scale, cudaStream_t stream) {
    if (!std::isfinite(scale))
        throw std::invalid_argument("update_coo: scale must be finite");
    if (nnz != 0 && (!rows || !cols || !values))
        throw std::invalid_argument("update_coo: null input pointer");
    for (std::size_t p = 0; p < nnz; ++p) {
        if (rows[p] < 0 || rows[p] >= sketch.m() || cols[p] < 0 || cols[p] >= sketch.n())
            throw std::out_of_range("update_coo: index outside [0,m) x [0,n)");
        const double v = static_cast<double>(values[p]);
        if (!std::isfinite(v) || !std::isfinite(v * scale))
            throw std::invalid_argument("update_coo: value must be finite");
    }
    if (nnz == 0 || scale == 0.0) return;

    auto& buffers = host_staging();
    StreamSyncGuard sync(stream);
    // Staging copies and kernels are ordered on the same stream.
    for (std::size_t begin = 0; begin < nnz;) {
        const std::size_t count = std::min(kMaxSparseChunkNnz, nnz - begin);
        const auto* d_rows = stage_sparse(buffers.a, rows + begin, count, stream);
        const auto* d_cols = stage_sparse(buffers.b, cols + begin, count, stream);
        const auto* d_values = stage_sparse(buffers.values, values + begin, count, stream);
        sketch.update_coo(d_rows, d_cols, d_values, count, scale, stream, true);
        begin += count;
    }
    sync.sync();
}

template <class IT, class VT>
void update_csr_host(GpuStreamingSketch& sketch, const IT* indptr, const IT* indices,
                     const VT* values, std::int64_t rows, std::size_t nnz, double scale,
                     cudaStream_t stream) {
    if (!std::isfinite(scale))
        throw std::invalid_argument("update_csr: scale must be finite");
    if (!indptr || (nnz != 0 && (!indices || !values)))
        throw std::invalid_argument("update_csr: null input pointer");
    if (rows < 0 || rows > sketch.m() ||
        nnz > static_cast<std::size_t>(std::numeric_limits<IT>::max()) ||
        indptr[0] != 0 || indptr[rows] != static_cast<IT>(nnz))
        throw std::invalid_argument("CSR host indptr must start at zero and end at nnz");
    for (std::int64_t r = 0; r < rows; ++r) {
        if (indptr[r + 1] < indptr[r])
            throw std::invalid_argument("CSR host indptr must be monotonic");
    }
    for (std::size_t p = 0; p < nnz; ++p) {
        if (indices[p] < 0 || indices[p] >= sketch.n())
            throw std::out_of_range("update_csr: column index outside [0,n)");
        const double v = static_cast<double>(values[p]);
        if (!std::isfinite(v) || !std::isfinite(v * scale))
            throw std::invalid_argument("update_csr: value must be finite");
    }
    if (nnz == 0 || scale == 0.0) return;

    auto& buffers = host_staging();
    std::vector<IT> local_indptr;
    auto submit = [&](const IT* ptr, std::int64_t row0, std::int64_t row_count,
                      std::size_t base, std::size_t count) {
        StreamSyncGuard sync(stream);
        const auto* d_ptr = stage_sparse(buffers.a, ptr, static_cast<std::size_t>(row_count) + 1, stream);
        const auto* d_indices = stage_sparse(buffers.b, indices + base, count, stream);
        const auto* d_values = stage_sparse(buffers.values, values + base, count, stream);
        sketch.update_csr(d_ptr, d_indices, d_values, count, scale, stream, row0, true, row_count);
        sync.sync();  // Keep the host indptr alive until its upload completes.
    };

    for (std::int64_t r0 = 0; r0 < rows;) {
        const IT base = indptr[r0];
        const std::size_t row_nnz = static_cast<std::size_t>(indptr[r0 + 1] - base);
        if (row_nnz > kMaxSparseChunkNnz) {
            // Split an oversized row without changing its global row index.
            for (std::size_t offset = 0; offset < row_nnz;) {
                const std::size_t count = std::min(kMaxSparseChunkNnz, row_nnz - offset);
                const IT ptr[] = {0, static_cast<IT>(count)};
                submit(ptr, r0, 1, static_cast<std::size_t>(base) + offset, count);
                offset += count;
            }
            ++r0;
            continue;
        }

        std::int64_t r1 = r0 + 1;
        while (r1 < rows && r1 - r0 < kMaxCsrChunkRows &&
               static_cast<std::size_t>(indptr[r1 + 1] - base) <= kMaxSparseChunkNnz)
            ++r1;
        const std::size_t count = static_cast<std::size_t>(indptr[r1] - base);
        if (count != 0) {
            local_indptr.resize(static_cast<std::size_t>(r1 - r0) + 1);
            for (std::int64_t r = r0; r <= r1; ++r)
                local_indptr[static_cast<std::size_t>(r - r0)] = indptr[r] - base;
            submit(local_indptr.data(), r0, r1 - r0, static_cast<std::size_t>(base), count);
        }
        r0 = r1;
    }
}

}  // namespace

void sketch_update_coo_host(GpuStreamingSketchHandle* handle, const void* rows,
                            const void* cols, const void* values, std::size_t nnz,
                            ScalarType index_type, ScalarType value_type,
                            double scale, void* stream) {
    if (!handle || !handle->sketch)
        throw std::invalid_argument("sketch handle is null");
    dispatch_host_sparse(rows, cols, values, index_type, value_type,
        [&](const auto* r, const auto* c, const auto* v) {
            update_coo_host(*handle->sketch, r, c, v, nnz, scale, as_stream(stream));
        });
}

void sketch_update_csr_host(GpuStreamingSketchHandle* handle, const void* indptr,
                            const void* indices, const void* values,
                            std::int64_t rows, std::size_t nnz,
                            ScalarType index_type, ScalarType value_type,
                            double scale, void* stream) {
    if (!handle || !handle->sketch)
        throw std::invalid_argument("sketch handle is null");
    dispatch_host_sparse(indptr, indices, values, index_type, value_type,
        [&](const auto* p, const auto* i, const auto* v) {
            update_csr_host(*handle->sketch, p, i, v, rows, nnz, scale, as_stream(stream));
        });
}

std::vector<std::uint8_t> sketch_serialize(const GpuStreamingSketchHandle* sketch, void* stream) {
    return sketch->sketch->serialize(as_stream(stream));
}
void sketch_load_bytes(GpuStreamingSketchHandle* sketch, const std::uint8_t* bytes, std::size_t size, void* stream) {
    sketch->sketch->load_bytes(bytes, size, as_stream(stream));
}
GpuStreamingSketchHandle* sketch_from_bytes(const std::uint8_t* bytes, std::size_t size) {
    return new GpuStreamingSketchHandle(std::make_unique<GpuStreamingSketch>(
        GpuStreamingSketch::from_bytes(bytes, size)));
}
void sketch_merge_bytes(GpuStreamingSketchHandle* sketch, const std::uint8_t* bytes, std::size_t size, void* stream) {
    sketch->sketch->merge_from_bytes(bytes, size, as_stream(stream));
}

HskDeviceTensor make_device_tensor(void* device_ptr, HskDType dtype, int ndim,
                                   const std::int64_t* shape, const std::int64_t* strides,
                                   int device_id, void* producer_stream, bool read_only) {
    auto owner = std::make_unique<DeviceTensorOwner>();
    owner->device_ptr = device_ptr;
    owner->device_id = device_id;
    if (device_ptr != nullptr) {
        ScopedDevice dev(device_id);
        HSK_CUDA_CHECK(cudaEventCreateWithFlags(&owner->ready_event, cudaEventDisableTiming));
        HSK_CUDA_CHECK(cudaEventRecord(owner->ready_event, as_stream(producer_stream)));
    }
    HskDeviceTensor tensor{};
    tensor.data = device_ptr; tensor.ndim = ndim; tensor.dtype = dtype;
    tensor.device_type = HSK_DEVICE_CUDA; tensor.device_id = device_id;
    tensor.stream = producer_stream; tensor.ready_event = owner->ready_event;
    tensor.deleter = destroy_tensor_owner; tensor.deleter_ctx = owner.release(); tensor.read_only = read_only;
    for (int i = 0; i < ndim && i < HSK_MAX_NDIM; ++i) {
        tensor.shape[i] = shape[i]; tensor.strides[i] = strides ? strides[i] : 0;
    }
    return tensor;
}

HskDeviceTensor upload_host_to_device(const void* host_src, HskDType dtype, int ndim,
                                      const std::int64_t* shape, const std::int64_t* strides,
                                      int device_id, void* stream, bool read_only) {
    if (ndim < 1 || ndim > HSK_MAX_NDIM || !shape)
        throw std::invalid_argument("upload_host_to_device: invalid ndim or shape");
    const std::size_t itemsize = hsk_dtype_size(dtype);
    if (itemsize == 0)
        throw std::invalid_argument("upload_host_to_device: unsupported dtype");
    std::size_t count = 1;
    for (int i = 0; i < ndim; ++i) {
        if (shape[i] < 0)
            throw std::invalid_argument("upload_host_to_device: negative dimension");
        count = mul_size_t(count, static_cast<std::size_t>(shape[i]));
    }
    const std::size_t bytes = mul_size_t(count, itemsize);
    if (bytes > 0 && !host_src)
        throw std::invalid_argument("upload_host_to_device: null host pointer");
    ScopedDevice dev(device_id);
    if (bytes == 0)
        return make_device_tensor(nullptr, dtype, ndim, shape, strides, device_id, stream, read_only);
    DeviceBuf<std::uint8_t> d_buf(bytes);
    HSK_CUDA_CHECK(cudaMemcpyAsync(d_buf.get(), host_src, bytes,
                                   cudaMemcpyHostToDevice, as_stream(stream)));
    void* raw_ptr = d_buf.release();
    return make_device_tensor(raw_ptr, dtype, ndim, shape, strides, device_id, stream, read_only);
}

HskDeviceTensor copy_device_tensor(const HskDeviceTensor* tensor, void* stream) {
    if (!tensor || !tensor->data) throw std::invalid_argument("cannot copy an empty DeviceTensor");
    std::size_t count = 1;
    for (int i = 0; i < tensor->ndim; ++i) count = mul_size_t(count, static_cast<std::size_t>(tensor->shape[i]));
    const std::size_t bytes = mul_size_t(count, hsk_dtype_size(tensor->dtype));
    ScopedDevice dev(tensor->device_id);
    if (bytes == 0) return make_device_tensor(nullptr, tensor->dtype, tensor->ndim,
        tensor->shape, tensor->strides, tensor->device_id, stream, tensor->read_only);
    DeviceBuf<std::uint8_t> copy(bytes);
    wait_for_device_tensor(tensor, stream);
    HSK_CUDA_CHECK(cudaMemcpyAsync(copy.get(), tensor->data, bytes, cudaMemcpyDeviceToDevice, as_stream(stream)));
    void* raw_copy = copy.release();
    return make_device_tensor(raw_copy, tensor->dtype, tensor->ndim, tensor->shape, tensor->strides,
                              tensor->device_id, stream, tensor->read_only);
}

void wait_for_device_tensor(const HskDeviceTensor* tensor, void* consumer_stream) {
    if (!tensor || !tensor->ready_event) return;
    ScopedDevice dev(tensor->device_id);
    HSK_CUDA_CHECK(cudaStreamWaitEvent(as_stream(consumer_stream), reinterpret_cast<cudaEvent_t>(tensor->ready_event), 0));
}
void copy_device_tensor_to_host(const HskDeviceTensor* tensor, void* host_dst, std::size_t bytes, void* stream) {
    if (bytes == 0) return;
    ScopedDevice dev(tensor->device_id);
    wait_for_device_tensor(tensor, stream);
    HSK_CUDA_CHECK(cudaMemcpyAsync(host_dst, tensor->data, bytes, cudaMemcpyDeviceToHost, as_stream(stream)));
    HSK_CUDA_CHECK(cudaStreamSynchronize(as_stream(stream)));
}
void release_device_tensor(HskDeviceTensor* tensor) noexcept { hsk_device_tensor_release(tensor); }

SketchFinalizeResult sketch_finalize(GpuStreamingSketchHandle* handle, int k, void* stream,
                                     bool, double rcond) {
    SketchDiagnostics diagnostics;
    int device_id = 0;
    HSK_CUDA_CHECK(cudaGetDevice(&device_id));
    SvdResultGpu result = handle->sketch->finalize(k, as_stream(stream),
        static_cast<CudaContext*>(cuda_context_for_device(device_id)), rcond, &diagnostics);
    const std::int64_t u_shape[2] = {result.m, result.k};
    const std::int64_t v_shape[2] = {result.n, result.k};
    const std::int64_t s_shape[1] = {result.k};
    const std::int64_t matrix_strides[2] = {1, result.m};
    const std::int64_t v_strides[2] = {1, result.n};
    const std::int64_t vector_strides[1] = {1};
    SketchFinalizeResult out{};
    try {
        out.svd.U = make_device_tensor(std::exchange(result.d_U, nullptr), HSK_F64, 2,
                                       u_shape, matrix_strides, device_id, stream, true);
        out.svd.S = make_device_tensor(std::exchange(result.d_S, nullptr), HSK_F64, 1,
                                       s_shape, vector_strides, device_id, stream, true);
        out.svd.V = make_device_tensor(std::exchange(result.d_V, nullptr), HSK_F64, 2,
                                       v_shape, v_strides, device_id, stream, true);
    } catch (...) {
        hsk_device_tensor_release(&out.svd.U);
        hsk_device_tensor_release(&out.svd.S);
        hsk_device_tensor_release(&out.svd.V);
        throw;
    }
    out.svd.certified_err = diagnostics.residual_frob;
    out.svd.status = HSK_OK;
    out.residual_frob = diagnostics.residual_frob;
    out.cond_pq = diagnostics.cond_psi_q;
    out.eff_rcond = diagnostics.effective_rcond;
    out.eff_rank = static_cast<int>(diagnostics.effective_rank);
    return out;
}
HskDeviceTensor block_krylov(GpuStreamingSketchHandle* handle, int k, int, void* stream, bool) {
    int device_id = 0;
    HSK_CUDA_CHECK(cudaGetDevice(&device_id));
    SvdResultGpu result = handle->sketch->finalize(k, as_stream(stream),
        static_cast<CudaContext*>(cuda_context_for_device(device_id)));
    const std::int64_t shape[2] = {result.m, result.k};
    const std::int64_t strides[2] = {1, result.m};
    return make_device_tensor(std::exchange(result.d_U, nullptr), HSK_F64, 2,
                              shape, strides, device_id, stream, true);
}
namespace {

template <typename T>
HskNystromFactorsDevice nystrom_fit_impl(const void* x, int n, int d, int k, double gamma,
                                         int oversample, int power_iters, double shift_eps,
                                         std::uint64_t seed, int k_tile, int kernel_type,
                                         void* stream, int device_id) {
    constexpr HskDType dtype = std::is_same_v<T, float> ? HSK_F32 : HSK_F64;
    if (device_id < 0) HSK_CUDA_CHECK(cudaGetDevice(&device_id));
    ScopedDevice dev(device_id);
    const cudaStream_t cuda_stream = as_stream(stream);
    NystromConfig config;
    config.kernel = static_cast<KernelType>(kernel_type);
    config.gamma = gamma;
    config.rank = k;
    config.oversample = oversample;
    config.power_iters = power_iters;
    config.shift_eps = shift_eps;
    config.seed = seed;
    auto& workspace = implicit_workspace(device_id);
    workspace.kTile = k_tile;
    StreamSyncGuard sync_guard(cuda_stream);
    auto factors = implicit_nystrom_fit(static_cast<const T*>(x), n, d,
        config, cuda_stream, static_cast<CudaContext*>(cuda_context_for_device(device_id)),
        &workspace);
    sync_guard.sync();
    const std::int64_t u_shape[2] = {factors.n, factors.k};
    const std::int64_t u_strides[2] = {1, factors.n};
    const std::int64_t l_shape[1] = {factors.k};
    const std::int64_t l_strides[1] = {1};
    HskNystromFactorsDevice output{};
    try {
        output.U = make_device_tensor(std::exchange(factors.d_U, nullptr), dtype, 2,
                                      u_shape, u_strides, device_id, stream, true);
        output.Lambda = make_device_tensor(std::exchange(factors.d_Lambda, nullptr), dtype, 1,
                                           l_shape, l_strides, device_id, stream, true);
    } catch (...) {
        hsk_device_tensor_release(&output.U);
        hsk_device_tensor_release(&output.Lambda);
        throw;
    }
    output.shift_used = factors.shift_used;
    output.n = factors.n;
    output.k = factors.k;
    output.status = HSK_OK;
    return output;
}

}  // namespace

HskNystromFactorsDevice nystrom_fit(const void* x, int n, int d, int k, double gamma,
                                    int oversample, int power_iters, double shift_eps,
                                    std::uint64_t seed, int k_tile, int kernel_type,
                                    void* stream, int device_id, HskDType compute_dtype) {
    switch (compute_dtype) {
        case HSK_F32:
            return nystrom_fit_impl<float>(x, n, d, k, gamma, oversample, power_iters,
                                            shift_eps, seed, k_tile, kernel_type, stream, device_id);
        case HSK_F64:
            return nystrom_fit_impl<double>(x, n, d, k, gamma, oversample, power_iters,
                                             shift_eps, seed, k_tile, kernel_type, stream, device_id);
        default:
            throw std::invalid_argument("nystrom_fit: compute dtype must be float32 or float64");
    }
}

HskNystromFactorsDevice nystrom_fit(const void* x, int n, int d, int k, double gamma,
                                    int oversample, int power_iters, double shift_eps,
                                    std::uint64_t seed, int k_tile, int kernel_type,
                                    void* stream, int device_id) {
    return nystrom_fit(x, n, d, k, gamma, oversample, power_iters, shift_eps,
                       seed, k_tile, kernel_type, stream, device_id, HSK_F64);
}

PcgAdapterResult nystrom_pcg(const void* x, int n, int d, const void* rhs,
                             int num_rhs, double gamma, double lambda,
                             const HskNystromFactorsDevice* factors, double tol,
                             int max_iters, int k_tile, int kernel_type, void* stream,
                             int device_id, const void* x0, const void* basis, int basis_cols) {
    if (device_id < 0) HSK_CUDA_CHECK(cudaGetDevice(&device_id));
    ScopedDevice dev(device_id);
    const cudaStream_t cuda_stream = as_stream(stream);
    if (n < 1 || d < 1 || num_rhs < 1)
        throw std::invalid_argument("nystrom_pcg: n, d and num_rhs must be >= 1");
    auto& workspace = implicit_workspace(device_id);
    NystromFactorsGpu borrowed;
    struct Unborrow {
        NystromFactorsGpu& f;
        ~Unborrow() noexcept { f.d_U = nullptr; f.d_Lambda = nullptr; }
    } unborrow{borrowed};
    if (factors) {
        if (factors->n != n || factors->k < 0 ||
            (factors->k > 0 && (factors->U.dtype != HSK_F64 || factors->Lambda.dtype != HSK_F64 ||
                                factors->U.device_type != HSK_DEVICE_CUDA ||
                                factors->Lambda.device_type != HSK_DEVICE_CUDA ||
                                factors->U.device_id != device_id || factors->Lambda.device_id != device_id)))
            throw std::invalid_argument("nystrom_pcg: factors must match X and use FP64 on the target device");
        borrowed.n = n;
        borrowed.k = checked_i32(factors->k);
        borrowed.d_U = static_cast<double*>(factors->U.data);
        borrowed.d_Lambda = static_cast<double*>(factors->Lambda.data);
        borrowed.shift_used = factors->shift_used;
    }
    DeviceBuf<double> alpha(mul_size_t(static_cast<std::size_t>(n), static_cast<std::size_t>(num_rhs)));
    StreamSyncGuard sync_guard(cuda_stream);
    if (factors && factors->k > 0) {
        wait_for_device_tensor(&factors->U, stream);
        wait_for_device_tensor(&factors->Lambda, stream);
    }
    PcgResult result = nystrom_pcg_solve_batched(static_cast<KernelType>(kernel_type),
        static_cast<const double*>(x), n, d, gamma, lambda, static_cast<const double*>(rhs),
        num_rhs, alpha.get(), factors ? &borrowed : nullptr, tol, max_iters, k_tile,
        cuda_stream, static_cast<CudaContext*>(cuda_context_for_device(device_id)), &workspace,
        static_cast<const double*>(x0), static_cast<const double*>(basis), basis_cols);
    sync_guard.sync();
    const std::int64_t shape[2] = {n, num_rhs};
    const std::int64_t strides[2] = {1, n};
    PcgAdapterResult output;
    output.result.iters = result.iters;
    output.result.rel_residual = result.rel_residual;
    output.result.pcg_status = static_cast<std::int32_t>(result.status);
    output.result.status = HSK_OK;
    output.col_iters.assign(result.col_iters.begin(), result.col_iters.end());
    output.col_rel = std::move(result.col_rel_residual);
    output.status.reserve(result.col_status.size());
    for (const auto status : result.col_status)
        output.status.push_back(static_cast<std::int32_t>(status));
    output.result.Alpha = make_device_tensor(alpha.release(), HSK_F64, 2, shape, strides,
                                             device_id, stream, true);
    return output;
}

PcgAdapterResult nystrom_pcg_batched(const void* x, int n, int d, const void* rhs,
                                     int num_rhs, double gamma, double lambda,
                                     const HskNystromFactorsDevice* factors, double tol,
                                     int max_iters, int k_tile, int kernel_type, void* stream,
                                     int device_id, const void* x0, const void* basis, int basis_cols) {
    return nystrom_pcg(x, n, d, rhs, num_rhs, gamma, lambda, factors, tol,
                       max_iters, k_tile, kernel_type, stream, device_id, x0, basis, basis_cols);
}

namespace {

template <typename T>
HskDeviceTensor kernel_matmul_impl(const void* xa, int m, const void* xb, int n, int d,
                                   int kernel_type, double gamma, const void* omega, int l,
                                   void* stream, int k_tile, int device_id) {
    constexpr HskDType dtype = std::is_same_v<T, float> ? HSK_F32 : HSK_F64;
    if (m < 1 || n < 1 || d < 1 || l < 1 || k_tile < 1 || (!xb && m != n))
        throw std::invalid_argument("kernel_matmul: invalid dimensions, k_tile or symmetric input");
    if (device_id < 0) HSK_CUDA_CHECK(cudaGetDevice(&device_id));
    ScopedDevice dev(device_id);
    const cudaStream_t cuda_stream = as_stream(stream);
    const void* xb_eff = xb ? xb : xa;
    DeviceBuf<T> output(mul_size_t(m, l));
    auto& workspace = implicit_workspace(device_id);
    workspace.kTile = k_tile;
    StreamSyncGuard sync_guard(cuda_stream);
    implicit_kernel_matmul(static_cast<KernelType>(kernel_type),
        static_cast<const T*>(xa), m, static_cast<const T*>(xb_eff), n, d,
        gamma, static_cast<const T*>(omega), l, output.get(), cuda_stream,
        static_cast<CudaContext*>(cuda_context_for_device(device_id)), &workspace);
    sync_guard.sync();
    const std::int64_t shape[2] = {m, l};
    const std::int64_t strides[2] = {1, m};
    return make_device_tensor(output.release(), dtype, 2, shape, strides,
                              device_id, stream, true);
}

}  // namespace

HskDeviceTensor kernel_matmul(const void* xa, int m, const void* xb, int n, int d,
                              int kernel_type, double gamma, const void* omega, int l,
                              void* stream, int k_tile, int device_id, HskDType compute_dtype) {
    switch (compute_dtype) {
        case HSK_F32:
            return kernel_matmul_impl<float>(xa, m, xb, n, d, kernel_type, gamma, omega, l,
                                              stream, k_tile, device_id);
        case HSK_F64:
            return kernel_matmul_impl<double>(xa, m, xb, n, d, kernel_type, gamma, omega, l,
                                               stream, k_tile, device_id);
        default:
            throw std::invalid_argument("kernel_matmul: compute dtype must be float32 or float64");
    }
}

HskDeviceTensor kernel_matmul(const void* xa, int m, const void* xb, int n, int d,
                              int kernel_type, double gamma, const void* omega, int l,
                              void* stream, int k_tile, int device_id) {
    return kernel_matmul(xa, m, xb, n, d, kernel_type, gamma, omega, l,
                         stream, k_tile, device_id, HSK_F64);
}

namespace {

template <typename T>
RbfVjpResultDevice rbf_vjp_impl(const void* xa, int m, const void* xb, int n, int d,
                                double gamma, const void* omega, int l, const void* h,
                                void* stream, int k_tile, int device_id) {
    constexpr HskDType dtype = std::is_same_v<T, float> ? HSK_F32 : HSK_F64;
    if (!xa || !omega || !h || m < 1 || n < 1 || d < 1 || l < 1 ||
        k_tile < 1 || (!xb && m != n))
        throw std::invalid_argument("rbf_vjp: invalid dimensions, tile size or input pointer");
    detail::check_kernel_config(KernelType::RBF, gamma);
    const bool self = (xb == nullptr);
    if (self) xb = xa;
    if (device_id < 0) device_id = cuda_current_device();
    ScopedDevice dev(device_id);
    const cudaStream_t cuda_stream = as_stream(stream);
    auto& workspace = implicit_workspace(device_id);
    workspace.kTile = k_tile;
    auto* context = static_cast<CudaContext*>(cuda_context_for_device(device_id));

    DeviceBuf<T> grad_a(mul_size_t(m, d)), grad_b, grad_omega(mul_size_t(n, l));
    if (!self) grad_b.alloc(mul_size_t(n, d));
    DeviceBuf<double> grad_gamma(1);
    RbfVjpResultDevice output{};
    StreamSyncGuard sync(cuda_stream);
    implicit_rbf_vjp_typed(context->blas, static_cast<const T*>(xa), m,
        static_cast<const T*>(xb), n, d, gamma, static_cast<const T*>(omega), l,
        static_cast<const T*>(h), grad_a.get(), self ? grad_a.get() : grad_b.get(),
        grad_omega.get(), grad_gamma.get(), cuda_stream, workspace);
    HSK_CUDA_CHECK(cudaMemcpyAsync(&output.d_gamma, grad_gamma.get(), sizeof(double),
                                   cudaMemcpyDeviceToHost, cuda_stream));
    sync.sync();  // Resolve the host scalar and drain the cached workspace before reuse.

    const std::int64_t a_shape[] = {m, d}, b_shape[] = {n, d}, omega_shape[] = {n, l};
    const std::int64_t x_strides[] = {d, 1}, omega_strides[] = {1, n};
    try {
        output.d_XA = make_device_tensor(grad_a.release(), dtype, 2, a_shape, x_strides,
                                         device_id, stream);
        if (!self)
            output.d_XB = make_device_tensor(grad_b.release(), dtype, 2, b_shape, x_strides,
                                             device_id, stream);
        output.d_Omega = make_device_tensor(grad_omega.release(), dtype, 2, omega_shape,
                                            omega_strides, device_id, stream);
    } catch (...) {
        release_device_tensor(&output.d_XA);
        release_device_tensor(&output.d_XB);
        release_device_tensor(&output.d_Omega);
        throw;
    }
    return output;
}

}  // namespace

RbfVjpResultDevice rbf_vjp(const void* xa, int m, const void* xb, int n, int d,
                           double gamma, const void* omega, int l, const void* h,
                           void* stream, int k_tile, int device_id, HskDType compute_dtype) {
    switch (compute_dtype) {
        case HSK_F32:
            return rbf_vjp_impl<float>(xa, m, xb, n, d, gamma, omega, l, h,
                                       stream, k_tile, device_id);
        case HSK_F64:
            return rbf_vjp_impl<double>(xa, m, xb, n, d, gamma, omega, l, h,
                                        stream, k_tile, device_id);
        default:
            throw std::invalid_argument("rbf_vjp: compute dtype must be float32 or float64");
    }
}

namespace {

// Uploads the warm-start basis and points the config at it. The caller keeps the returned buffer alive.
DeviceBuf<double> attach_seed(BlockKrylovConfig& config, int n, const double* seed_v, int seed_cols) {
    DeviceBuf<double> d_seed;
    if (seed_cols < 0 || (seed_cols > 0 && !seed_v))
        throw std::invalid_argument("block_krylov: invalid warm-start basis");
    if (seed_cols == 0) return d_seed;
    d_seed.alloc(mul_size_t(static_cast<std::size_t>(n), static_cast<std::size_t>(seed_cols)));
    // Synchronous: the solver reads it on a stream of its own.
    HSK_CUDA_CHECK(cudaMemcpy(d_seed.get(), seed_v, sizeof(double) * d_seed.size(), cudaMemcpyHostToDevice));
    config.d_seed_V = d_seed.get();
    config.seed_cols = seed_cols;
    return d_seed;
}

}  // namespace

HskSvdResultDevice pipelined_block_krylov_stream(int m, int n, int tile_rows,
                                                const DenseTileCallback& fill, int rank,
                                                int oversample, int power_iters,
                                                std::uint64_t seed, bool compute_u,
                                                void* stream, bool use_krylov,
                                                const double* seed_v, int seed_cols) {
    int device_id = 0;
    HSK_CUDA_CHECK(cudaGetDevice(&device_id));
    BlockKrylovConfig config;
    config.rank = rank;
    config.oversample = oversample;
    config.krylov_steps = power_iters;
    config.use_krylov = use_krylov;
    config.compute_U = compute_u;
    config.seed = seed;
    const DeviceBuf<double> d_seed = attach_seed(config, n, seed_v, seed_cols);
    SvdResultGpu result = pipelined_block_krylov_svd(m, n, tile_rows, fill, config,
        static_cast<CudaContext*>(cuda_context_for_device(device_id)));
    const std::int64_t u_shape[2] = {result.m, result.k};
    const std::int64_t v_shape[2] = {result.n, result.k};
    const std::int64_t s_shape[1] = {result.k};
    const std::int64_t u_strides[2] = {1, result.m};
    const std::int64_t v_strides[2] = {1, result.n};
    const std::int64_t s_strides[1] = {1};
    HskSvdResultDevice output{};
    try {
        output.U = make_device_tensor(std::exchange(result.d_U, nullptr), HSK_F64, 2,
                                      u_shape, u_strides, device_id, stream, true);
        output.S = make_device_tensor(std::exchange(result.d_S, nullptr), HSK_F64, 1,
                                      s_shape, s_strides, device_id, stream, true);
        output.V = make_device_tensor(std::exchange(result.d_V, nullptr), HSK_F64, 2,
                                      v_shape, v_strides, device_id, stream, true);
    } catch (...) {
        hsk_device_tensor_release(&output.U);
        hsk_device_tensor_release(&output.S);
        hsk_device_tensor_release(&output.V);
        throw;
    }
    output.certified_err = result.rel_frob_error;
    output.status = HSK_OK;
    return output;
}

HskSvdResultDevice pipelined_block_krylov_csr(int m, int n, const std::int32_t* indptr,
                                              const std::int32_t* indices, const double* values,
                                              int rank, int oversample, int power_iters,
                                              std::uint64_t seed, bool compute_u, int tile_rows,
                                              void* stream, bool use_krylov,
                                              const double* col_mean,
                                              const double* seed_v, int seed_cols) {
    if (m < 1 || n < 1 || tile_rows < 1 || !indptr)
        throw std::invalid_argument("pipelined_block_krylov_csr: invalid dimensions or indptr");
    const int total_nnz = indptr[m];
    if (total_nnz < 0 || (total_nnz > 0 && (!indices || !values)))
        throw std::invalid_argument("pipelined_block_krylov_csr: invalid CSR payload");
    int device_id = 0;
    HSK_CUDA_CHECK(cudaGetDevice(&device_id));
    CsrPinnedTiles tiles;
    tiles.build_from_csr(m, n, tile_rows, indptr, indices, values);
    BlockKrylovConfig config;
    config.rank = rank;
    config.oversample = oversample;
    config.krylov_steps = power_iters;
    config.use_krylov = use_krylov;
    config.compute_U = compute_u;
    config.seed = seed;
    const DeviceBuf<double> d_seed = attach_seed(config, n, seed_v, seed_cols);
    SvdResultGpu result = pipelined_block_krylov_svd(
        tiles, config, static_cast<CudaContext*>(cuda_context_for_device(device_id)), col_mean);
    const std::int64_t u_shape[2] = {result.m, result.k};
    const std::int64_t v_shape[2] = {result.n, result.k};
    const std::int64_t s_shape[1] = {result.k};
    const std::int64_t u_strides[2] = {1, result.m};
    const std::int64_t v_strides[2] = {1, result.n};
    const std::int64_t s_strides[1] = {1};
    HskSvdResultDevice output{};
    try {
        output.U = make_device_tensor(std::exchange(result.d_U, nullptr), HSK_F64, 2,
                                      u_shape, u_strides, device_id, stream, true);
        output.S = make_device_tensor(std::exchange(result.d_S, nullptr), HSK_F64, 1,
                                      s_shape, s_strides, device_id, stream, true);
        output.V = make_device_tensor(std::exchange(result.d_V, nullptr), HSK_F64, 2,
                                      v_shape, v_strides, device_id, stream, true);
    } catch (...) {
        hsk_device_tensor_release(&output.U);
        hsk_device_tensor_release(&output.S);
        hsk_device_tensor_release(&output.V);
        throw;
    }
    output.certified_err = result.rel_frob_error;
    output.status = HSK_OK;
    return output;
}

}  // namespace hsk_cuda
