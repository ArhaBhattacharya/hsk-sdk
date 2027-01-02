#pragma once

// Host-only boundary for the CUDA implementation. Keep CUDA types and launch syntax
// behind this interface so nanobind compiles this API as ordinary C++17.
#include "hsk_result.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace hsk_cuda {

struct GpuStreamingSketchHandle;
struct CudaContext;

enum class ScalarType : std::uint8_t { F32, F64, I32, I64 };
enum class SketchFamily : std::uint8_t { CountSketchSRHT = 0, PureSparseStack = 1 };

struct SketchBlobInfo {
    std::uint32_t version = 0;
    SketchFamily family = SketchFamily::CountSketchSRHT;
    std::int64_t m = 0, n = 0, rank = 0, oversample = 0, l = 0, s = 0;
    double core_factor = 0.0, c_factor = 0.0;
    int zeta_omega = 0, zeta_psi = 0;
    std::uint64_t seed = 0, checksum = 0;
    std::size_t blob_bytes = 0;
};

struct SketchFinalizeResult {
    HskSvdResultDevice svd{};
    double residual_frob = 0.0;
    double cond_pq = 1.0;
    double eff_rcond = 0.0;
    int eff_rank = 0;
    operator HskSvdResultDevice() const { return svd; }
};

struct PcgAdapterResult {
    HskPcgResultDevice result{};
    std::vector<std::int32_t> col_iters;
    std::vector<double> col_rel;
    std::vector<std::int32_t> status;
};

struct RbfVjpResultDevice {
    HskDeviceTensor d_XA{};     // Row-major [m, d]; combined feature gradient in self mode.
    HskDeviceTensor d_XB{};     // Row-major [n, d]; empty in self mode.
    HskDeviceTensor d_Omega{};  // Column-major [n, l].
    double d_gamma = 0.0;
};

using DenseTileCallback = std::function<void(int tile_idx, int row_offset, int rows,
                                              double* host_tile)>;

SketchBlobInfo sketch_inspect_bytes(const std::uint8_t* bytes, std::size_t size);
int cuda_pointer_device_id(const void* ptr);
int cuda_current_device();
void cuda_wait_external_stream(void* target_stream, void* producer_stream, int device_id);

void* cuda_context_for_device(int device_id);
int cuda_device_count();

GpuStreamingSketchHandle* sketch_create(int m, int n, int rank, int oversample,
                                        double core_factor, double c_factor,
                                        std::uint64_t seed, SketchFamily family,
                                        int zeta_omega, int zeta_psi);
void sketch_destroy(GpuStreamingSketchHandle* sketch) noexcept;
std::int64_t sketch_m(const GpuStreamingSketchHandle* sketch);
std::int64_t sketch_n(const GpuStreamingSketchHandle* sketch);
std::int64_t sketch_rank(const GpuStreamingSketchHandle* sketch);
std::int64_t sketch_oversample(const GpuStreamingSketchHandle* sketch);
std::int64_t sketch_l(const GpuStreamingSketchHandle* sketch);
std::int64_t sketch_s(const GpuStreamingSketchHandle* sketch);
double sketch_core_factor(const GpuStreamingSketchHandle* sketch);
double sketch_c_factor(const GpuStreamingSketchHandle* sketch);
std::uint64_t sketch_seed(const GpuStreamingSketchHandle* sketch);
SketchFamily sketch_family(const GpuStreamingSketchHandle* sketch);
int sketch_zeta_omega(const GpuStreamingSketchHandle* sketch);
int sketch_zeta_psi(const GpuStreamingSketchHandle* sketch);
std::size_t sketch_blob_size(const GpuStreamingSketchHandle* sketch);
const double* sketch_d_yt(const GpuStreamingSketchHandle* sketch);
const double* sketch_d_w(const GpuStreamingSketchHandle* sketch);
std::vector<double> sketch_copy_state(const GpuStreamingSketchHandle* sketch, bool yt, void* stream);
void sketch_clear(GpuStreamingSketchHandle* sketch, void* stream);
void sketch_merge(GpuStreamingSketchHandle* dst, const GpuStreamingSketchHandle* src, void* stream);
void sketch_update_coo_device(GpuStreamingSketchHandle* sketch, const void* rows,
                              const void* cols, const void* values, std::size_t nnz,
                              ScalarType index_type, ScalarType value_type,
                              double scale, void* stream, bool skip_validation = false);
void sketch_update_csr_device(GpuStreamingSketchHandle* sketch, const void* indptr,
                              const void* indices, const void* values, std::size_t nnz,
                              std::int64_t rows, std::int64_t row_offset,
                              ScalarType index_type, ScalarType value_type,
                              double scale, void* stream, bool skip_validation = false);
void sketch_update_dense_device(GpuStreamingSketchHandle* sketch, const void* data,
                                ScalarType value_type, std::int64_t rows, std::int64_t cols,
                                std::int64_t row_stride, std::int64_t col_stride,
                                std::int64_t row_offset, std::int64_t col_offset,
                                double scale, void* stream);
void sketch_update_coo_host(GpuStreamingSketchHandle* sketch, const void* rows,
                            const void* cols, const void* values, std::size_t nnz,
                            ScalarType index_type, ScalarType value_type,
                            double scale, void* stream);
void sketch_update_csr_host(GpuStreamingSketchHandle* sketch, const void* indptr,
                            const void* indices, const void* values,
                            std::int64_t rows, std::size_t nnz,
                            ScalarType index_type, ScalarType value_type,
                            double scale, void* stream);
void sketch_update_dense_host(GpuStreamingSketchHandle* sketch, const void* data,
                              ScalarType value_type, std::int64_t rows, std::int64_t cols,
                              std::int64_t row_stride, std::int64_t col_stride,
                              std::int64_t row_offset, std::int64_t col_offset,
                              double scale, void* stream);
std::vector<std::uint8_t> sketch_serialize(const GpuStreamingSketchHandle* sketch, void* stream);
void sketch_load_bytes(GpuStreamingSketchHandle* sketch, const std::uint8_t* bytes,
                       std::size_t size, void* stream);
GpuStreamingSketchHandle* sketch_from_bytes(const std::uint8_t* bytes, std::size_t size);
void sketch_merge_bytes(GpuStreamingSketchHandle* sketch, const std::uint8_t* bytes,
                        std::size_t size, void* stream);
SketchFinalizeResult sketch_finalize(GpuStreamingSketchHandle* sketch, int k, void* stream,
                                     bool return_device, double rcond = -1.0);

// CUDA storage owner helpers used by DeviceTensor and result conversion.
HskDeviceTensor make_device_tensor(void* device_ptr, HskDType dtype, int ndim,
                                   const std::int64_t* shape, const std::int64_t* strides,
                                   int device_id, void* producer_stream, bool read_only = true);
HskDeviceTensor upload_host_to_device(const void* host_src, HskDType dtype, int ndim,
                                      const std::int64_t* shape, const std::int64_t* strides,
                                      int device_id, void* stream, bool read_only = true);
HskDeviceTensor copy_device_tensor(const HskDeviceTensor* tensor, void* stream);
void wait_for_device_tensor(const HskDeviceTensor* tensor, void* consumer_stream);
void copy_device_tensor_to_host(const HskDeviceTensor* tensor, void* host_dst,
                                std::size_t bytes, void* stream);
void release_device_tensor(HskDeviceTensor* tensor) noexcept;

// Numerical entrypoints are declared here so bindings never need CUDA headers.
HskDeviceTensor block_krylov(GpuStreamingSketchHandle* sketch, int k, int power_iters,
                             void* stream, bool return_device);
HskNystromFactorsDevice nystrom_fit(const void* x, int n, int d, int k, double gamma,
                                    int oversample, int power_iters, double shift_eps,
                                    std::uint64_t seed, int k_tile, int kernel_type,
                                    void* stream, int device_id = -1);
// Explicit precision overloads. Input arrays already reside on the target
// CUDA device in the requested dtype; no conversion or input copy is made.
HskNystromFactorsDevice nystrom_fit(const void* x, int n, int d, int k, double gamma,
                                    int oversample, int power_iters, double shift_eps,
                                    std::uint64_t seed, int k_tile, int kernel_type,
                                    void* stream, int device_id, HskDType compute_dtype);
// x0 (n x num_rhs) and basis (n x basis_cols, orthonormal) are optional column-major FP64 device arrays.
PcgAdapterResult nystrom_pcg(const void* x, int n, int d, const void* rhs,
                             int num_rhs, double gamma, double lambda,
                             const HskNystromFactorsDevice* factors, double tol,
                             int max_iters, int k_tile, int kernel_type, void* stream,
                             int device_id = -1, const void* x0 = nullptr,
                             const void* basis = nullptr, int basis_cols = 0);
PcgAdapterResult nystrom_pcg_batched(const void* x, int n, int d, const void* rhs,
                                     int num_rhs, double gamma, double lambda,
                                     const HskNystromFactorsDevice* factors, double tol,
                                     int max_iters, int k_tile, int kernel_type, void* stream,
                                     int device_id = -1, const void* x0 = nullptr,
                                     const void* basis = nullptr, int basis_cols = 0);
HskDeviceTensor kernel_matmul(const void* xa, int m, const void* xb, int n, int d,
                              int kernel_type, double gamma, const void* omega, int l,
                              void* stream, int k_tile = 1024, int device_id = -1);
HskDeviceTensor kernel_matmul(const void* xa, int m, const void* xb, int n, int d,
                              int kernel_type, double gamma, const void* omega, int l,
                              void* stream, int k_tile, int device_id, HskDType compute_dtype);
// All inputs reside on the target device and use compute_dtype. Features are
// row-major; Omega and H (the upstream gradient) are column-major. A null XB
// requires m == n and denotes a self kernel, as does XA == XB with m == n.
// The caller releases each output descriptor with release_device_tensor.
RbfVjpResultDevice rbf_vjp(const void* xa, int m, const void* xb, int n, int d,
                           double gamma, const void* omega, int l, const void* h,
                           void* stream, int k_tile = 1024, int device_id = -1,
                           HskDType compute_dtype = HSK_F64);

// seed_v (n x seed_cols, column-major, on the host) replaces the first columns of the random start.
HskSvdResultDevice pipelined_block_krylov_stream(int m, int n, int tile_rows,
                                                const DenseTileCallback& fill, int rank,
                                                int oversample, int power_iters,
                                                std::uint64_t seed, bool compute_u,
                                                void* stream, bool use_krylov = true,
                                                const double* seed_v = nullptr, int seed_cols = 0);
HskSvdResultDevice pipelined_block_krylov_csr(int m, int n, const std::int32_t* indptr,
                                              const std::int32_t* indices, const double* values,
                                              int rank, int oversample, int power_iters,
                                              std::uint64_t seed, bool compute_u, int tile_rows,
                                              void* stream, bool use_krylov = true,
                                              const double* col_mean = nullptr,
                                              const double* seed_v = nullptr, int seed_cols = 0);

}  // namespace hsk_cuda
