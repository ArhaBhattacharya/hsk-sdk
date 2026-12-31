// hsk_duckdb_extension.cpp : Standalone DuckDB 2.0.x LTS extension via Stable C Extension API v1
// (`duckdb_extension.h`, `C_STRUCT`, `v1.2.0` stable struct subset; never `C_STRUCT_UNSTABLE`).
//
// Exposed SQL functions:
//   1) hsk_sketch_agg(r BIGINT, c BIGINT, v DOUBLE, m BIGINT, n BIGINT,
//                     rank INTEGER, seed UBIGINT) -> BLOB                              (aggregate, HSK2)
//      hsk_sketch_agg(r BIGINT, c BIGINT, v DOUBLE, m BIGINT, n BIGINT,
//                     rank INTEGER, seed UBIGINT,
//                     oversample INTEGER, core_factor DOUBLE, c_factor DOUBLE) -> BLOB (aggregate, HSK2)
//   2) hsk_sketch_sparsestack_agg(r BIGINT, c BIGINT, v DOUBLE, m BIGINT, n BIGINT,
//                                 rank INTEGER, seed UBIGINT) -> BLOB                  (aggregate, HSK2)
//      hsk_sketch_sparsestack_agg(r BIGINT, c BIGINT, v DOUBLE, m BIGINT, n BIGINT,
//                                 rank INTEGER, seed UBIGINT,
//                                 oversample INTEGER, core_factor DOUBLE,
//                                 zeta_omega INTEGER, zeta_psi INTEGER) -> BLOB        (aggregate, HSK2)
//   3) hsk_sketch_dense_agg(row_id BIGINT, emb ANY, m BIGINT, n BIGINT,
//                           rank INTEGER, seed UBIGINT) -> BLOB                        (aggregate, HSK2)
//      hsk_sketch_dense_agg(row_id BIGINT, emb ANY, m BIGINT, n BIGINT,
//                           rank INTEGER, seed UBIGINT,
//                           oversample INTEGER, core_factor DOUBLE, c_factor DOUBLE) -> BLOB
//   4) hsk_sketch_merge(a BLOB, b BLOB) -> BLOB                                        (scalar, HSK1/HSK2)
//   5) hsk_sketch_merge_agg(sk BLOB) -> BLOB                                           (aggregate, HSK1/HSK2)
//   6) hsk_sketch_svd_list(sk BLOB, k INTEGER)
//        -> LIST<STRUCT<component_idx INTEGER, singular_value DOUBLE,
//                       u_vec DOUBLE[], v_vec DOUBLE[]>>                               (scalar, HSK1/HSK2)
//   7) hsk_sketch_svd(sk BLOB, k INTEGER)
//        -> (component_idx INTEGER, singular_value DOUBLE,
//            u_vec DOUBLE[], v_vec DOUBLE[])                                           (table function, HSK1/HSK2)

#ifndef DUCKDB_EXTENSION_NAME
#define DUCKDB_EXTENSION_NAME hsk
#endif

#ifdef DUCKDB_EXTENSION_API_VERSION_UNSTABLE
#error "hsk_duckdb_extension targets Stable C Extension API v1 (v1.2.0); never define DUCKDB_EXTENSION_API_VERSION_UNSTABLE"
#endif

#ifndef DUCKDB_API_EXCLUDE_FUNCTIONS
#define DUCKDB_API_EXCLUDE_FUNCTIONS
#endif

#include "duckdb_c_api/duckdb_extension.h"

DUCKDB_EXTENSION_EXTERN
#include "hsk_extension.hpp"
#include "hybrid_sketch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace hsk {
namespace duckdb_capi {

namespace {

// ---------------------------------------------------------------------------
// Per-sketch memory limits & RAII C API handle wrappers
// ---------------------------------------------------------------------------
constexpr idx_t kHskDefaultMaxBytes = static_cast<idx_t>(1) << 30;          // 1 GiB per sketch
constexpr idx_t kHskHardMaxBytes = static_cast<idx_t>(3500) << 20;          // duckdb_string_t holds < 4 GiB
constexpr idx_t kHskMaxListElementsPerChunk = static_cast<idx_t>(1) << 24;  // bound table-function output
constexpr std::size_t kHskOperatorCacheMaxEntries = 64;
constexpr std::size_t kHskAggBufShrinkThreshold = 65536;
constexpr std::size_t kHskDenseStageShrinkBytes = static_cast<std::size_t>(4) << 20;    // 4 MiB
constexpr std::size_t kHskMergeScratchShrinkBytes = static_cast<std::size_t>(256) << 20; // 256 MiB

// Cached once per process (thread-safe C++17 function-local static init):
// no test mutates HSK_MAX_SKETCH_BYTES dynamically.
idx_t HskMaxSketchBytes() noexcept {
    static const idx_t cached_cap = []() noexcept -> idx_t {
        idx_t cap = kHskDefaultMaxBytes;
        const char *env = std::getenv("HSK_MAX_SKETCH_BYTES");
        if (env != nullptr && *env != '\0') {
            char *end = nullptr;
            const unsigned long long v = std::strtoull(env, &end, 10);
            if (end != nullptr && *end == '\0' && v > 0) {
                cap = static_cast<idx_t>(v);
            }
        }
        return std::min<idx_t>(cap, kHskHardMaxBytes);
    }();
    return cached_cap;
}

struct ScopedLogicalType {
    duckdb_logical_type handle = nullptr;

    explicit ScopedLogicalType(duckdb_logical_type h = nullptr) noexcept : handle(h) {}
    ~ScopedLogicalType() {
        if (handle != nullptr) {
            duckdb_destroy_logical_type(&handle);
        }
    }
    ScopedLogicalType(const ScopedLogicalType &) = delete;
    ScopedLogicalType &operator=(const ScopedLogicalType &) = delete;
    ScopedLogicalType(ScopedLogicalType &&o) noexcept : handle(o.handle) { o.handle = nullptr; }
    ScopedLogicalType &operator=(ScopedLogicalType &&o) noexcept {
        if (this != &o) {
            if (handle != nullptr) {
                duckdb_destroy_logical_type(&handle);
            }
            handle = o.handle;
            o.handle = nullptr;
        }
        return *this;
    }
    operator duckdb_logical_type() const noexcept { return handle; }
};

struct ScopedValue {
    duckdb_value handle = nullptr;

    explicit ScopedValue(duckdb_value h = nullptr) noexcept : handle(h) {}
    ~ScopedValue() {
        if (handle != nullptr) {
            duckdb_destroy_value(&handle);
        }
    }
    ScopedValue(const ScopedValue &) = delete;
    ScopedValue &operator=(const ScopedValue &) = delete;
    operator duckdb_value() const noexcept { return handle; }
};

struct ScopedBlob {
    duckdb_blob blob {nullptr, 0};

    explicit ScopedBlob(duckdb_blob b) noexcept : blob(b) {}
    ~ScopedBlob() {
        if (blob.data != nullptr) {
            duckdb_free(blob.data);
            blob.data = nullptr;
        }
    }
    ScopedBlob(const ScopedBlob &) = delete;
    ScopedBlob &operator=(const ScopedBlob &) = delete;
};

inline bool RowIsValid(const uint64_t *validity, idx_t row) noexcept {
    if (validity == nullptr) {
        return true;
    }
    return (validity[row / 64] & (static_cast<uint64_t>(1) << (row % 64))) != 0;
}

inline void SetRowNull(duckdb_vector vec, idx_t row) noexcept {
    duckdb_vector_ensure_validity_writable(vec);
    uint64_t *validity = duckdb_vector_get_validity(vec);
    duckdb_validity_set_row_invalid(validity, row);
}

template <typename SetErrorFn, typename Fn>
void GuardCallback(const char *where, SetErrorFn set_err, Fn &&fn) noexcept {
    try {
        fn();
    } catch (const std::bad_alloc &) {
        try {
            const std::string msg = std::string(where) + ": out of memory while handling a sketch";
            set_err(msg.c_str());
        } catch (...) {
            set_err("hsk: out of memory while handling a sketch");
        }
    } catch (const std::exception &e) {
        try {
            const std::string msg = std::string(where) + ": " + e.what();
            set_err(msg.c_str());
        } catch (...) {
            set_err(e.what());
        }
    } catch (...) {
        set_err("hsk: unknown C++ exception");
    }
}

// ---------------------------------------------------------------------------
// Bounded mutex-guarded cache of immutable sketch operators across GROUP BY states.
// Live HskAggState sketches hold shared_ptr refcounts, so clearing on overflow is safe.
// ---------------------------------------------------------------------------
struct HybridOpKey {
    hsk::Index in_dim;
    hsk::Index out_dim;
    uint64_t c_factor_bits;
    uint64_t seed;

    bool operator<(const HybridOpKey &o) const noexcept {
        return std::tie(in_dim, out_dim, c_factor_bits, seed) <
               std::tie(o.in_dim, o.out_dim, o.c_factor_bits, o.seed);
    }
};

std::shared_ptr<const hsk::HybridSketch> GetCachedHybridOp(
    hsk::Index in_dim, hsk::Index out_dim, double c_factor, uint64_t seed) {
    static std::mutex mu;
    static std::map<HybridOpKey, std::shared_ptr<const hsk::HybridSketch>> cache;
    const HybridOpKey key {
        in_dim, out_dim, hsk::detail::pack_double_u64(c_factor), seed};
    std::lock_guard<std::mutex> guard(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    if (cache.size() >= kHskOperatorCacheMaxEntries) {
        cache.clear();
    }
    auto op = std::make_shared<const hsk::HybridSketch>(in_dim, out_dim, c_factor, seed);
    cache.emplace(key, op);
    return op;
}

struct SparseStackOpKey {
    hsk::Index in_dim;
    hsk::Index out_dim;
    int32_t zeta;
    uint64_t seed;

    bool operator<(const SparseStackOpKey &o) const noexcept {
        return std::tie(in_dim, out_dim, zeta, seed) <
               std::tie(o.in_dim, o.out_dim, o.zeta, o.seed);
    }
};

std::shared_ptr<const hsk::SparseStackSketch> GetCachedSparseStackOp(
    hsk::Index in_dim, hsk::Index out_dim, int32_t zeta, uint64_t seed) {
    static std::mutex mu;
    static std::map<SparseStackOpKey, std::shared_ptr<const hsk::SparseStackSketch>> cache;
    const SparseStackOpKey key {in_dim, out_dim, zeta, seed};
    std::lock_guard<std::mutex> guard(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    if (cache.size() >= kHskOperatorCacheMaxEntries) {
        cache.clear();
    }
    auto op = std::make_shared<const hsk::SparseStackSketch>(in_dim, out_dim, zeta, seed);
    cache.emplace(key, op);
    return op;
}

// ---------------------------------------------------------------------------
// 1) Shared aggregate state & helpers for hsk_sketch_agg, hsk_sketch_sparsestack_agg,
//    and hsk_sketch_dense_agg
// ---------------------------------------------------------------------------
struct HskAggParams {
    hsk::SketchFamily family = hsk::SketchFamily::CountSketchSRHT;
    int64_t m = 0;
    int64_t n = 0;
    int32_t rank = 0;
    uint64_t seed = 0;
    int32_t oversample = static_cast<int32_t>(hsk::StreamingLowRank::kDefaultOversample);
    double core_factor = hsk::StreamingLowRank::kDefaultCoreFactor;
    double c_factor = hsk::StreamingLowRank::kDefaultCFactor;
    int32_t zeta_omega = 4;
    int32_t zeta_psi = 4;

    bool operator==(const HskAggParams &o) const noexcept {
        if (family != o.family || m != o.m || n != o.n || rank != o.rank ||
            seed != o.seed || oversample != o.oversample || core_factor != o.core_factor) {
            return false;
        }
        if (family == hsk::SketchFamily::CountSketchSRHT) {
            return c_factor == o.c_factor;
        }
        return zeta_omega == o.zeta_omega && zeta_psi == o.zeta_psi;
    }
    bool operator!=(const HskAggParams &o) const noexcept { return !(*this == o); }
};

struct HskAggState {
    hsk::StreamingLowRank *sketch;
    bool has_params;
    HskAggParams params;
};

const char *ParamMismatchMessage(hsk::SketchFamily family) noexcept {
    if (family == hsk::SketchFamily::PureSparseStack) {
        return "sketch parameters (m, n, rank, seed, oversample, core_factor, "
               "zeta_omega, zeta_psi) must be constant within each group";
    }
    return "sketch parameters (m, n, rank, seed, oversample, core_factor, c_factor) "
           "must be constant within each group";
}

void ValidateSketchParamsAndCap(const HskAggParams &p, idx_t cap) {
    std::size_t bytes = 0;
    if (p.family == hsk::SketchFamily::PureSparseStack) {
        (void)hsk::detail::make_dims_sparse_stack(
            p.m, p.n, p.rank, p.oversample, p.core_factor, p.zeta_omega, p.zeta_psi);
        bytes = hsk::StreamingLowRank::state_bytes_v2(
            static_cast<hsk::Index>(p.m), static_cast<hsk::Index>(p.n),
            static_cast<hsk::Index>(p.rank), static_cast<hsk::Index>(p.oversample),
            p.core_factor);
    } else {
        bytes = hsk::StreamingLowRank::state_bytes(
            static_cast<hsk::Index>(p.m), static_cast<hsk::Index>(p.n),
            static_cast<hsk::Index>(p.rank), static_cast<hsk::Index>(p.oversample),
            p.core_factor, p.c_factor);
    }
    if (bytes > static_cast<std::size_t>(cap)) {
        throw std::invalid_argument(
            "sketch would need " + std::to_string(bytes) + " bytes, above the limit of " +
            std::to_string(cap) + " bytes (raise HSK_MAX_SKETCH_BYTES or reduce m, n, rank)");
    }
}

hsk::StreamingLowRank CreateSketchFromParams(const HskAggParams &p) {
    if (p.family == hsk::SketchFamily::PureSparseStack) {
        const hsk::detail::Dims d = hsk::detail::make_dims_sparse_stack(
            p.m, p.n, p.rank, p.oversample, p.core_factor, p.zeta_omega, p.zeta_psi);
        auto om = GetCachedSparseStackOp(
            static_cast<hsk::Index>(p.n), static_cast<hsk::Index>(d.l),
            p.zeta_omega, p.seed);
        auto psi = GetCachedSparseStackOp(
            static_cast<hsk::Index>(p.m), static_cast<hsk::Index>(d.s),
            p.zeta_psi, p.seed ^ hsk::detail::kPsiSeedSalt);
        return hsk::StreamingLowRank::make_sparse_stack(
            static_cast<hsk::Index>(p.m),
            static_cast<hsk::Index>(p.n),
            static_cast<hsk::Index>(p.rank),
            static_cast<hsk::Index>(p.oversample),
            p.core_factor,
            p.zeta_omega,
            p.zeta_psi,
            p.seed,
            std::move(om),
            std::move(psi));
    }
    const hsk::detail::Dims d = hsk::detail::make_dims(
        p.m, p.n, p.rank, p.oversample, p.core_factor, p.c_factor);
    auto om = GetCachedHybridOp(
        static_cast<hsk::Index>(p.n), static_cast<hsk::Index>(d.l),
        p.c_factor, p.seed);
    auto psi = GetCachedHybridOp(
        static_cast<hsk::Index>(p.m), static_cast<hsk::Index>(d.s),
        p.c_factor, p.seed ^ hsk::detail::kPsiSeedSalt);
    return hsk::StreamingLowRank(
        static_cast<hsk::Index>(p.m),
        static_cast<hsk::Index>(p.n),
        static_cast<hsk::Index>(p.rank),
        static_cast<hsk::Index>(p.oversample),
        p.core_factor,
        p.c_factor,
        p.seed,
        std::move(om),
        std::move(psi));
}

// Deserializes on cached operators, so a scan over many blobs with equal parameters builds them once.
hsk::StreamingLowRank LoadSketch(const uint8_t *data, std::size_t size) {
    return hsk::StreamingLowRank::deserialize_from_buffer(
        data, size, [](const hsk::StreamingLowRank::BlobInfo &h) {
            HskAggParams p;
            p.family = h.family;
            p.m = h.m;
            p.n = h.n;
            p.rank = static_cast<int32_t>(h.rank);
            p.seed = h.seed;
            p.oversample = static_cast<int32_t>(h.oversample);
            p.core_factor = h.core_factor;
            p.c_factor = h.c_factor;
            p.zeta_omega = h.zeta_omega;
            p.zeta_psi = h.zeta_psi;
            return CreateSketchFromParams(p);
        });
}

idx_t HskAggStateSize(duckdb_function_info) noexcept {
    return sizeof(HskAggState);
}

void HskAggStateInit(duckdb_function_info, duckdb_aggregate_state state_p) noexcept {
    auto *st = reinterpret_cast<HskAggState *>(state_p);
    new (st) HskAggState {nullptr, false, HskAggParams {}};
}

void HskAggStateDestroy(duckdb_aggregate_state *states, idx_t count) noexcept {
    for (idx_t i = 0; i < count; ++i) {
        auto *st = reinterpret_cast<HskAggState *>(states[i]);
        if (st != nullptr) {
            delete st->sketch;
            st->sketch = nullptr;
            st->has_params = false;
        }
    }
}

void FlushAggBatch(HskAggState &st, const std::vector<int64_t> &rows,
                   const std::vector<int64_t> &cols, const std::vector<double> &vals) {
    if (rows.empty()) {
        return;
    }
    if (st.sketch == nullptr) {
        st.sketch = new hsk::StreamingLowRank(CreateSketchFromParams(st.params));
    }
    st.sketch->update_coo(rows.data(), cols.data(), vals.data(), rows.size());
}

void HskAggUpdateImpl(duckdb_function_info info, duckdb_data_chunk input,
                      duckdb_aggregate_state *states, bool has_custom_hyperparams,
                      hsk::SketchFamily family, const char *where) noexcept {
    GuardCallback(
        where,
        [&](const char *err) { duckdb_aggregate_function_set_error(info, err); },
        [&]() {
            const idx_t count = duckdb_data_chunk_get_size(input);
            if (count == 0) {
                return;
            }

            const bool is_sparse_stack = (family == hsk::SketchFamily::PureSparseStack);
            const char *mismatch_msg = ParamMismatchMessage(family);

            duckdb_vector v_r = duckdb_data_chunk_get_vector(input, 0);
            duckdb_vector v_c = duckdb_data_chunk_get_vector(input, 1);
            duckdb_vector v_val = duckdb_data_chunk_get_vector(input, 2);
            duckdb_vector v_m = duckdb_data_chunk_get_vector(input, 3);
            duckdb_vector v_n = duckdb_data_chunk_get_vector(input, 4);
            duckdb_vector v_rank = duckdb_data_chunk_get_vector(input, 5);
            duckdb_vector v_seed = duckdb_data_chunk_get_vector(input, 6);

            const auto *r_data = static_cast<const int64_t *>(duckdb_vector_get_data(v_r));
            const auto *c_data = static_cast<const int64_t *>(duckdb_vector_get_data(v_c));
            const auto *val_data = static_cast<const double *>(duckdb_vector_get_data(v_val));
            const auto *m_data = static_cast<const int64_t *>(duckdb_vector_get_data(v_m));
            const auto *n_data = static_cast<const int64_t *>(duckdb_vector_get_data(v_n));
            const auto *rank_data = static_cast<const int32_t *>(duckdb_vector_get_data(v_rank));
            const auto *seed_data = static_cast<const uint64_t *>(duckdb_vector_get_data(v_seed));

            const uint64_t *r_valid = duckdb_vector_get_validity(v_r);
            const uint64_t *c_valid = duckdb_vector_get_validity(v_c);
            const uint64_t *val_valid = duckdb_vector_get_validity(v_val);
            const uint64_t *m_valid = duckdb_vector_get_validity(v_m);
            const uint64_t *n_valid = duckdb_vector_get_validity(v_n);
            const uint64_t *rank_valid = duckdb_vector_get_validity(v_rank);
            const uint64_t *seed_valid = duckdb_vector_get_validity(v_seed);

            const int32_t *over_data = nullptr;
            const double *core_data = nullptr;
            const double *cfac_data = nullptr;
            const int32_t *zo_data = nullptr;
            const int32_t *zp_data = nullptr;
            const uint64_t *over_valid = nullptr;
            const uint64_t *core_valid = nullptr;
            const uint64_t *cfac_valid = nullptr;
            const uint64_t *zo_valid = nullptr;
            const uint64_t *zp_valid = nullptr;

            if (has_custom_hyperparams) {
                duckdb_vector v_over = duckdb_data_chunk_get_vector(input, 7);
                duckdb_vector v_core = duckdb_data_chunk_get_vector(input, 8);
                over_data = static_cast<const int32_t *>(duckdb_vector_get_data(v_over));
                core_data = static_cast<const double *>(duckdb_vector_get_data(v_core));
                over_valid = duckdb_vector_get_validity(v_over);
                core_valid = duckdb_vector_get_validity(v_core);
                if (is_sparse_stack) {
                    duckdb_vector v_zo = duckdb_data_chunk_get_vector(input, 9);
                    duckdb_vector v_zp = duckdb_data_chunk_get_vector(input, 10);
                    zo_data = static_cast<const int32_t *>(duckdb_vector_get_data(v_zo));
                    zp_data = static_cast<const int32_t *>(duckdb_vector_get_data(v_zp));
                    zo_valid = duckdb_vector_get_validity(v_zo);
                    zp_valid = duckdb_vector_get_validity(v_zp);
                } else {
                    duckdb_vector v_cfac = duckdb_data_chunk_get_vector(input, 9);
                    cfac_data = static_cast<const double *>(duckdb_vector_get_data(v_cfac));
                    cfac_valid = duckdb_vector_get_validity(v_cfac);
                }
            }

            // #1: Check all validity pointers once before the row loop.
            const bool all_valid_coord =
                (r_valid == nullptr && c_valid == nullptr && val_valid == nullptr);
            const bool all_valid_hyper =
                (m_valid == nullptr && n_valid == nullptr &&
                 rank_valid == nullptr && seed_valid == nullptr) &&
                (!has_custom_hyperparams ||
                 (over_valid == nullptr && core_valid == nullptr &&
                  (is_sparse_stack
                       ? (zo_valid == nullptr && zp_valid == nullptr)
                       : (cfac_valid == nullptr))));

            // #2: Read cached max sketch byte limit once per chunk.
            const idx_t cap = HskMaxSketchBytes();

            // #3: Reusable thread-local staging buffers (shrink only if capacity > 65536).
            static thread_local std::vector<int64_t> rbuf;
            static thread_local std::vector<int64_t> cbuf;
            static thread_local std::vector<double> vbuf;
            rbuf.clear();
            cbuf.clear();
            vbuf.clear();
            struct StagingGuard {
                std::vector<int64_t> &r;
                std::vector<int64_t> &c;
                std::vector<double> &v;
                ~StagingGuard() {
                    r.clear();
                    c.clear();
                    v.clear();
                    if (r.capacity() > kHskAggBufShrinkThreshold) {
                        r.shrink_to_fit();
                    }
                    if (c.capacity() > kHskAggBufShrinkThreshold) {
                        c.shrink_to_fit();
                    }
                    if (v.capacity() > kHskAggBufShrinkThreshold) {
                        v.shrink_to_fit();
                    }
                }
            } staging_guard {rbuf, cbuf, vbuf};
            rbuf.reserve(count);
            cbuf.reserve(count);
            vbuf.reserve(count);

            auto load_row_params = [&](idx_t i) noexcept -> HskAggParams {
                HskAggParams rp;
                rp.family = family;
                rp.m = m_data[i];
                rp.n = n_data[i];
                rp.rank = rank_data[i];
                rp.seed = seed_data[i];
                if (has_custom_hyperparams) {
                    rp.oversample = over_data[i];
                    rp.core_factor = core_data[i];
                    if (is_sparse_stack) {
                        rp.zeta_omega = zo_data[i];
                        rp.zeta_psi = zp_data[i];
                    } else {
                        rp.c_factor = cfac_data[i];
                    }
                }
                return rp;
            };

            // #4 + #15: Detect single-group chunks; hoist has_params & keep per-row mismatch checks.
            auto *first_st = reinterpret_cast<HskAggState *>(states[0]);
            bool single_group = (first_st != nullptr);
            if (single_group) {
                for (idx_t i = 1; i < count; ++i) {
                    if (states[i] != states[0]) {
                        single_group = false;
                        break;
                    }
                }
            }

            if (single_group && all_valid_hyper && all_valid_coord) {
                idx_t start = 0;
                if (!first_st->has_params) {
                    const HskAggParams p0 = load_row_params(0);
                    ValidateSketchParamsAndCap(p0, cap);
                    first_st->params = p0;
                    first_st->has_params = true;
                    rbuf.push_back(r_data[0]);
                    cbuf.push_back(c_data[0]);
                    vbuf.push_back(val_data[0]);
                    start = 1;
                }
                const HskAggParams cur_p = first_st->params;
                const int64_t pm = cur_p.m;
                const int64_t pn = cur_p.n;
                const int32_t pr = cur_p.rank;
                const uint64_t ps = cur_p.seed;
                if (!has_custom_hyperparams) {
                    for (idx_t i = start; i < count; ++i) {
                        if (m_data[i] != pm || n_data[i] != pn ||
                            rank_data[i] != pr || seed_data[i] != ps) {
                            throw std::invalid_argument(mismatch_msg);
                        }
                        rbuf.push_back(r_data[i]);
                        cbuf.push_back(c_data[i]);
                        vbuf.push_back(val_data[i]);
                    }
                } else if (!is_sparse_stack) {
                    const int32_t po = cur_p.oversample;
                    const double pcore = cur_p.core_factor;
                    const double pcf = cur_p.c_factor;
                    for (idx_t i = start; i < count; ++i) {
                        if (m_data[i] != pm || n_data[i] != pn ||
                            rank_data[i] != pr || seed_data[i] != ps ||
                            over_data[i] != po || core_data[i] != pcore ||
                            cfac_data[i] != pcf) {
                            throw std::invalid_argument(mismatch_msg);
                        }
                        rbuf.push_back(r_data[i]);
                        cbuf.push_back(c_data[i]);
                        vbuf.push_back(val_data[i]);
                    }
                } else {
                    const int32_t po = cur_p.oversample;
                    const double pcore = cur_p.core_factor;
                    const int32_t pzo = cur_p.zeta_omega;
                    const int32_t pzp = cur_p.zeta_psi;
                    for (idx_t i = start; i < count; ++i) {
                        if (m_data[i] != pm || n_data[i] != pn ||
                            rank_data[i] != pr || seed_data[i] != ps ||
                            over_data[i] != po || core_data[i] != pcore ||
                            zo_data[i] != pzo || zp_data[i] != pzp) {
                            throw std::invalid_argument(mismatch_msg);
                        }
                        rbuf.push_back(r_data[i]);
                        cbuf.push_back(c_data[i]);
                        vbuf.push_back(val_data[i]);
                    }
                }
                FlushAggBatch(*first_st, rbuf, cbuf, vbuf);
                return;
            }

            if (all_valid_hyper && all_valid_coord) {
                HskAggState *current = nullptr;
                for (idx_t i = 0; i < count; ++i) {
                    const HskAggParams row_p = load_row_params(i);
                    auto *st = reinterpret_cast<HskAggState *>(states[i]);
                    if (!st->has_params) {
                        ValidateSketchParamsAndCap(row_p, cap);
                        st->params = row_p;
                        st->has_params = true;
                    } else if (st->params != row_p) {
                        throw std::invalid_argument(mismatch_msg);
                    }
                    if (st != current) {
                        if (current != nullptr) {
                            FlushAggBatch(*current, rbuf, cbuf, vbuf);
                            rbuf.clear();
                            cbuf.clear();
                            vbuf.clear();
                        }
                        current = st;
                    }
                    rbuf.push_back(r_data[i]);
                    cbuf.push_back(c_data[i]);
                    vbuf.push_back(val_data[i]);
                }
                if (current != nullptr) {
                    FlushAggBatch(*current, rbuf, cbuf, vbuf);
                }
                return;
            }

            // NULL-aware path.
            HskAggState *current = nullptr;
            for (idx_t i = 0; i < count; ++i) {
                // Hyperparameters must never be NULL (even if r/c/v is NULL on that row).
                if (!RowIsValid(m_valid, i)) {
                    throw std::invalid_argument("argument 'm' must not be NULL");
                }
                if (!RowIsValid(n_valid, i)) {
                    throw std::invalid_argument("argument 'n' must not be NULL");
                }
                if (!RowIsValid(rank_valid, i)) {
                    throw std::invalid_argument("argument 'rank' must not be NULL");
                }
                if (!RowIsValid(seed_valid, i)) {
                    throw std::invalid_argument("argument 'seed' must not be NULL");
                }

                HskAggParams row_p;
                row_p.family = family;
                row_p.m = m_data[i];
                row_p.n = n_data[i];
                row_p.rank = rank_data[i];
                row_p.seed = seed_data[i];

                if (has_custom_hyperparams) {
                    if (!RowIsValid(over_valid, i)) {
                        throw std::invalid_argument("argument 'oversample' must not be NULL");
                    }
                    if (!RowIsValid(core_valid, i)) {
                        throw std::invalid_argument("argument 'core_factor' must not be NULL");
                    }
                    row_p.oversample = over_data[i];
                    row_p.core_factor = core_data[i];
                    if (is_sparse_stack) {
                        if (!RowIsValid(zo_valid, i)) {
                            throw std::invalid_argument("argument 'zeta_omega' must not be NULL");
                        }
                        if (!RowIsValid(zp_valid, i)) {
                            throw std::invalid_argument("argument 'zeta_psi' must not be NULL");
                        }
                        row_p.zeta_omega = zo_data[i];
                        row_p.zeta_psi = zp_data[i];
                    } else {
                        if (!RowIsValid(cfac_valid, i)) {
                            throw std::invalid_argument("argument 'c_factor' must not be NULL");
                        }
                        row_p.c_factor = cfac_data[i];
                    }
                }

                auto *st = reinterpret_cast<HskAggState *>(states[i]);
                if (!st->has_params) {
                    ValidateSketchParamsAndCap(row_p, cap);
                    st->params = row_p;
                    st->has_params = true;
                } else if (st->params != row_p) {
                    throw std::invalid_argument(mismatch_msg);
                }

                // Skip rows with NULL coordinate or value.
                if (!RowIsValid(r_valid, i) || !RowIsValid(c_valid, i) || !RowIsValid(val_valid, i)) {
                    continue;
                }

                if (st != current) {
                    if (current != nullptr) {
                        FlushAggBatch(*current, rbuf, cbuf, vbuf);
                        rbuf.clear();
                        cbuf.clear();
                        vbuf.clear();
                    }
                    current = st;
                }
                rbuf.push_back(r_data[i]);
                cbuf.push_back(c_data[i]);
                vbuf.push_back(val_data[i]);
            }

            if (current != nullptr) {
                FlushAggBatch(*current, rbuf, cbuf, vbuf);
            }
        });
}

void HskAggUpdate7(duckdb_function_info info, duckdb_data_chunk input,
                   duckdb_aggregate_state *states) noexcept {
    HskAggUpdateImpl(info, input, states, false,
                     hsk::SketchFamily::CountSketchSRHT, "hsk_sketch_agg");
}

void HskAggUpdate10(duckdb_function_info info, duckdb_data_chunk input,
                    duckdb_aggregate_state *states) noexcept {
    HskAggUpdateImpl(info, input, states, true,
                     hsk::SketchFamily::CountSketchSRHT, "hsk_sketch_agg");
}

void HskSparseStackAggUpdate7(duckdb_function_info info, duckdb_data_chunk input,
                              duckdb_aggregate_state *states) noexcept {
    HskAggUpdateImpl(info, input, states, false,
                     hsk::SketchFamily::PureSparseStack, "hsk_sketch_sparsestack_agg");
}

void HskSparseStackAggUpdate11(duckdb_function_info info, duckdb_data_chunk input,
                               duckdb_aggregate_state *states) noexcept {
    HskAggUpdateImpl(info, input, states, true,
                     hsk::SketchFamily::PureSparseStack, "hsk_sketch_sparsestack_agg");
}

void HskAggCombineImpl(duckdb_function_info info, duckdb_aggregate_state *source,
                       duckdb_aggregate_state *target, idx_t count, const char *where) noexcept {
    GuardCallback(
        where,
        [&](const char *err) { duckdb_aggregate_function_set_error(info, err); },
        [&]() {
            for (idx_t i = 0; i < count; ++i) {
                auto *s = reinterpret_cast<HskAggState *>(source[i]);
                auto *t = reinterpret_cast<HskAggState *>(target[i]);
                if (s == nullptr || t == nullptr) {
                    continue;
                }
                if (s->has_params) {
                    if (!t->has_params) {
                        t->params = s->params;
                        t->has_params = true;
                    } else if (t->params != s->params) {
                        throw std::invalid_argument(
                            "incompatible sketches in combine: parameters differ");
                    }
                }
                if (s->sketch == nullptr) {
                    continue;
                }
                if (t->sketch == nullptr) {
                    // Copy rather than steal: DuckDB may reuse source states (e.g. window segment trees).
                    t->sketch = new hsk::StreamingLowRank(*s->sketch);
                } else {
                    t->sketch->merge(*s->sketch);
                }
            }
        });
}

void HskAggCombine(duckdb_function_info info, duckdb_aggregate_state *source,
                   duckdb_aggregate_state *target, idx_t count) noexcept {
    HskAggCombineImpl(info, source, target, count, "hsk_sketch_agg");
}

void HskSparseStackAggCombine(duckdb_function_info info, duckdb_aggregate_state *source,
                              duckdb_aggregate_state *target, idx_t count) noexcept {
    HskAggCombineImpl(info, source, target, count, "hsk_sketch_sparsestack_agg");
}

void HskDenseAggCombine(duckdb_function_info info, duckdb_aggregate_state *source,
                        duckdb_aggregate_state *target, idx_t count) noexcept {
    HskAggCombineImpl(info, source, target, count, "hsk_sketch_dense_agg");
}

void HskAggFinalizeImpl(duckdb_function_info info, duckdb_aggregate_state *source,
                        duckdb_vector result, idx_t count, idx_t offset,
                        const char *where) noexcept {
    GuardCallback(
        where,
        [&](const char *err) { duckdb_aggregate_function_set_error(info, err); },
        [&]() {
            std::vector<uint8_t> buf;
            for (idx_t i = 0; i < count; ++i) {
                auto *st = reinterpret_cast<HskAggState *>(source[i]);
                if (st == nullptr || st->sketch == nullptr) {
                    SetRowNull(result, offset + i);
                    continue;
                }
                const std::size_t size = st->sketch->serialized_size_v2();
                buf.resize(size);
                st->sketch->serialize_to_buffer_v2(buf.data(), size);
                duckdb_vector_assign_string_element_len(
                    result, offset + i, reinterpret_cast<const char *>(buf.data()),
                    static_cast<idx_t>(size));
            }
        });
}

void HskAggFinalize(duckdb_function_info info, duckdb_aggregate_state *source,
                    duckdb_vector result, idx_t count, idx_t offset) noexcept {
    HskAggFinalizeImpl(info, source, result, count, offset, "hsk_sketch_agg");
}

void HskSparseStackAggFinalize(duckdb_function_info info, duckdb_aggregate_state *source,
                               duckdb_vector result, idx_t count, idx_t offset) noexcept {
    HskAggFinalizeImpl(info, source, result, count, offset, "hsk_sketch_sparsestack_agg");
}

void HskDenseAggFinalize(duckdb_function_info info, duckdb_aggregate_state *source,
                         duckdb_vector result, idx_t count, idx_t offset) noexcept {
    HskAggFinalizeImpl(info, source, result, count, offset, "hsk_sketch_dense_agg");
}

bool RegisterSketchAggFunctionSet(duckdb_connection connection) {
    ScopedLogicalType t_bigint(duckdb_create_logical_type(DUCKDB_TYPE_BIGINT));
    ScopedLogicalType t_double(duckdb_create_logical_type(DUCKDB_TYPE_DOUBLE));
    ScopedLogicalType t_int(duckdb_create_logical_type(DUCKDB_TYPE_INTEGER));
    ScopedLogicalType t_ubigint(duckdb_create_logical_type(DUCKDB_TYPE_UBIGINT));
    ScopedLogicalType t_blob(duckdb_create_logical_type(DUCKDB_TYPE_BLOB));

    duckdb_aggregate_function_set set = duckdb_create_aggregate_function_set("hsk_sketch_agg");
    if (set == nullptr) {
        return false;
    }

    auto configure_common = [&](duckdb_aggregate_function fn, duckdb_aggregate_update_t update_cb) {
        duckdb_aggregate_function_set_name(fn, "hsk_sketch_agg");
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // r
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // c
        duckdb_aggregate_function_add_parameter(fn, t_double);   // v
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // m
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // n
        duckdb_aggregate_function_add_parameter(fn, t_int);      // rank
        duckdb_aggregate_function_add_parameter(fn, t_ubigint);  // seed
        duckdb_aggregate_function_set_return_type(fn, t_blob);
        duckdb_aggregate_function_set_special_handling(fn);
        duckdb_aggregate_function_set_functions(
            fn, HskAggStateSize, HskAggStateInit, update_cb, HskAggCombine, HskAggFinalize);
        duckdb_aggregate_function_set_destructor(fn, HskAggStateDestroy);
    };

    // 7-arg default overload: (r, c, v, m, n, rank, seed)
    duckdb_aggregate_function fn7 = duckdb_create_aggregate_function();
    configure_common(fn7, HskAggUpdate7);
    const duckdb_state st7 = duckdb_add_aggregate_function_to_set(set, fn7);
    duckdb_destroy_aggregate_function(&fn7);

    // 10-arg custom overload: (r, c, v, m, n, rank, seed, oversample, core_factor, c_factor)
    duckdb_aggregate_function fn10 = duckdb_create_aggregate_function();
    configure_common(fn10, HskAggUpdate10);
    duckdb_aggregate_function_add_parameter(fn10, t_int);     // oversample
    duckdb_aggregate_function_add_parameter(fn10, t_double);  // core_factor
    duckdb_aggregate_function_add_parameter(fn10, t_double);  // c_factor
    const duckdb_state st10 = duckdb_add_aggregate_function_to_set(set, fn10);
    duckdb_destroy_aggregate_function(&fn10);

    bool ok = (st7 == DuckDBSuccess && st10 == DuckDBSuccess);
    if (ok) {
        ok = (duckdb_register_aggregate_function_set(connection, set) == DuckDBSuccess);
    }
    duckdb_destroy_aggregate_function_set(&set);
    return ok;
}

// ---------------------------------------------------------------------------
// 2) Aggregate function set: hsk_sketch_sparsestack_agg (7-arg default + 11-arg custom)
//    Emits 96-byte HSK2 PureSparseStack blobs.
// ---------------------------------------------------------------------------
bool RegisterSketchSparseStackAggFunctionSet(duckdb_connection connection) {
    ScopedLogicalType t_bigint(duckdb_create_logical_type(DUCKDB_TYPE_BIGINT));
    ScopedLogicalType t_double(duckdb_create_logical_type(DUCKDB_TYPE_DOUBLE));
    ScopedLogicalType t_int(duckdb_create_logical_type(DUCKDB_TYPE_INTEGER));
    ScopedLogicalType t_ubigint(duckdb_create_logical_type(DUCKDB_TYPE_UBIGINT));
    ScopedLogicalType t_blob(duckdb_create_logical_type(DUCKDB_TYPE_BLOB));

    duckdb_aggregate_function_set set =
        duckdb_create_aggregate_function_set("hsk_sketch_sparsestack_agg");
    if (set == nullptr) {
        return false;
    }

    auto configure_common = [&](duckdb_aggregate_function fn, duckdb_aggregate_update_t update_cb) {
        duckdb_aggregate_function_set_name(fn, "hsk_sketch_sparsestack_agg");
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // r
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // c
        duckdb_aggregate_function_add_parameter(fn, t_double);   // v
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // m
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // n
        duckdb_aggregate_function_add_parameter(fn, t_int);      // rank
        duckdb_aggregate_function_add_parameter(fn, t_ubigint);  // seed
        duckdb_aggregate_function_set_return_type(fn, t_blob);
        duckdb_aggregate_function_set_special_handling(fn);
        duckdb_aggregate_function_set_functions(
            fn, HskAggStateSize, HskAggStateInit, update_cb,
            HskSparseStackAggCombine, HskSparseStackAggFinalize);
        duckdb_aggregate_function_set_destructor(fn, HskAggStateDestroy);
    };

    // 7-arg default overload: (r, c, v, m, n, rank, seed)
    duckdb_aggregate_function fn7 = duckdb_create_aggregate_function();
    configure_common(fn7, HskSparseStackAggUpdate7);
    const duckdb_state st7 = duckdb_add_aggregate_function_to_set(set, fn7);
    duckdb_destroy_aggregate_function(&fn7);

    // 11-arg custom overload: (r, c, v, m, n, rank, seed, oversample, core_factor, zeta_omega, zeta_psi)
    duckdb_aggregate_function fn11 = duckdb_create_aggregate_function();
    configure_common(fn11, HskSparseStackAggUpdate11);
    duckdb_aggregate_function_add_parameter(fn11, t_int);     // oversample
    duckdb_aggregate_function_add_parameter(fn11, t_double);  // core_factor
    duckdb_aggregate_function_add_parameter(fn11, t_int);     // zeta_omega
    duckdb_aggregate_function_add_parameter(fn11, t_int);     // zeta_psi
    const duckdb_state st11 = duckdb_add_aggregate_function_to_set(set, fn11);
    duckdb_destroy_aggregate_function(&fn11);

    bool ok = (st7 == DuckDBSuccess && st11 == DuckDBSuccess);
    if (ok) {
        ok = (duckdb_register_aggregate_function_set(connection, set) == DuckDBSuccess);
    }
    duckdb_destroy_aggregate_function_set(&set);
    return ok;
}

// ---------------------------------------------------------------------------
// 3) Aggregate function set: hsk_sketch_dense_agg (6-arg default + 9-arg custom)
//    Vectorized zero-copy ARRAY[D] and LIST ingestion for FLOAT / DOUBLE embeddings.
//    Emits 96-byte HSK2 CountSketchSRHT blobs matching Python update_dense.
// ---------------------------------------------------------------------------
template <typename Scalar>
void FlushDenseRun(HskAggState &st, const Scalar *data, idx_t run_len,
                   idx_t dim, int64_t run_row0) {
    if (run_len == 0) {
        return;
    }
    if (st.sketch == nullptr) {
        st.sketch = new hsk::StreamingLowRank(CreateSketchFromParams(st.params));
    }
    const Eigen::Map<const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        block(data, static_cast<hsk::Index>(run_len), static_cast<hsk::Index>(dim));
    st.sketch->update_dense_block(
        block, static_cast<hsk::Index>(run_row0), static_cast<hsk::Index>(0));
}

template <typename Scalar, typename LoadParamsFn>
void HskDenseAggProcessArray(idx_t count, duckdb_aggregate_state *states,
                             const int64_t *rid_data, const uint64_t *rid_valid,
                             duckdb_vector v_emb, const uint64_t *emb_valid,
                             idx_t dim, bool all_valid_hyper, idx_t cap,
                             const char *mismatch_msg, LoadParamsFn &&load_params) {
    duckdb_vector child_vec = duckdb_array_vector_get_child(v_emb);
    const auto *child_data = static_cast<const Scalar *>(duckdb_vector_get_data(child_vec));
    const uint64_t *child_valid = duckdb_vector_get_validity(child_vec);

    HskAggState *run_st = nullptr;
    idx_t run_i0 = 0;
    int64_t run_row0 = 0;
    idx_t run_len = 0;

    for (idx_t i = 0; i < count; ++i) {
        HskAggParams row_p;
        if (all_valid_hyper) {
            row_p = load_params(i, false);
        } else {
            row_p = load_params(i, true);
        }

        auto *st = reinterpret_cast<HskAggState *>(states[i]);
        if (!st->has_params) {
            ValidateSketchParamsAndCap(row_p, cap);
            st->params = row_p;
            st->has_params = true;
        } else if (st->params != row_p) {
            throw std::invalid_argument(mismatch_msg);
        }

        if (dim != static_cast<idx_t>(st->params.n)) {
            throw std::invalid_argument(
                "embedding array length " + std::to_string(dim) +
                " does not match n (" + std::to_string(st->params.n) + ")");
        }

        if (!RowIsValid(rid_valid, i) || !RowIsValid(emb_valid, i)) {
            continue;
        }

        const int64_t rid = rid_data[i];
        if (rid < 0 || rid >= st->params.m) {
            throw std::out_of_range("row_id outside [0, m)");
        }
        if (child_data == nullptr) {
            throw std::runtime_error("unexpected NULL embedding array child buffer");
        }
        if (child_valid != nullptr) {
            const idx_t base = i * dim;
            for (idx_t d = 0; d < dim; ++d) {
                if (!RowIsValid(child_valid, base + d)) {
                    throw std::invalid_argument("embedding array must not contain NULL elements");
                }
            }
        }

        if (run_st == st && i == run_i0 + run_len &&
            rid == run_row0 + static_cast<int64_t>(run_len)) {
            ++run_len;
        } else {
            if (run_st != nullptr) {
                FlushDenseRun(*run_st, child_data + run_i0 * dim, run_len, dim, run_row0);
            }
            run_st = st;
            run_i0 = i;
            run_row0 = rid;
            run_len = 1;
        }
    }

    if (run_st != nullptr) {
        FlushDenseRun(*run_st, child_data + run_i0 * dim, run_len, dim, run_row0);
    }
}

template <typename Scalar, typename LoadParamsFn>
void HskDenseAggProcessList(idx_t count, duckdb_aggregate_state *states,
                            const int64_t *rid_data, const uint64_t *rid_valid,
                            duckdb_vector v_emb, const uint64_t *emb_valid,
                            bool all_valid_hyper, idx_t cap,
                            const char *mismatch_msg, LoadParamsFn &&load_params) {
    const auto *entries = static_cast<const duckdb_list_entry *>(duckdb_vector_get_data(v_emb));
    duckdb_vector child_vec = duckdb_list_vector_get_child(v_emb);
    const idx_t child_size = duckdb_list_vector_get_size(v_emb);
    const auto *child_data = static_cast<const Scalar *>(duckdb_vector_get_data(child_vec));
    const uint64_t *child_valid = duckdb_vector_get_validity(child_vec);

    static thread_local std::vector<Scalar> stage_buf;
    stage_buf.clear();
    struct DenseStageGuard {
        std::vector<Scalar> &buf;
        ~DenseStageGuard() {
            buf.clear();
            if (buf.capacity() * sizeof(Scalar) > kHskDenseStageShrinkBytes) {
                buf.shrink_to_fit();
            }
        }
    } stage_guard {stage_buf};

    HskAggState *run_st = nullptr;
    int64_t run_row0 = 0;
    idx_t run_len = 0;
    idx_t run_dim = 0;
    uint64_t run_src_off0 = 0;
    bool offsets_contiguous = true;

    auto flush_current = [&]() {
        if (run_st == nullptr) {
            return;
        }
        if (offsets_contiguous) {
            FlushDenseRun(*run_st, child_data + run_src_off0, run_len, run_dim, run_row0);
        } else {
            FlushDenseRun(*run_st, stage_buf.data(), run_len, run_dim, run_row0);
            stage_buf.clear();
        }
        run_st = nullptr;
        run_len = 0;
        offsets_contiguous = true;
    };

    for (idx_t i = 0; i < count; ++i) {
        const HskAggParams row_p = all_valid_hyper ? load_params(i, false) : load_params(i, true);

        auto *st = reinterpret_cast<HskAggState *>(states[i]);
        if (!st->has_params) {
            ValidateSketchParamsAndCap(row_p, cap);
            st->params = row_p;
            st->has_params = true;
        } else if (st->params != row_p) {
            throw std::invalid_argument(mismatch_msg);
        }

        if (!RowIsValid(rid_valid, i) || !RowIsValid(emb_valid, i)) {
            continue;
        }

        const int64_t rid = rid_data[i];
        if (rid < 0 || rid >= st->params.m) {
            throw std::out_of_range("row_id outside [0, m)");
        }

        const duckdb_list_entry entry = entries[i];
        const idx_t dim = static_cast<idx_t>(st->params.n);
        if (entry.length != static_cast<uint64_t>(dim)) {
            throw std::invalid_argument(
                "embedding list length " + std::to_string(entry.length) +
                " does not match n (" + std::to_string(st->params.n) + ")");
        }
        if (entry.offset > child_size || entry.length > child_size - entry.offset) {
            throw std::out_of_range("embedding list entry out of bounds");
        }
        if (child_data == nullptr) {
            throw std::runtime_error("unexpected NULL embedding list child buffer");
        }
        if (child_valid != nullptr) {
            for (idx_t d = 0; d < dim; ++d) {
                if (!RowIsValid(child_valid, entry.offset + d)) {
                    throw std::invalid_argument("embedding list must not contain NULL elements");
                }
            }
        }

        if (run_st == st && rid == run_row0 + static_cast<int64_t>(run_len)) {
            if (offsets_contiguous && entry.offset == run_src_off0 + run_len * run_dim) {
                ++run_len;
            } else {
                if (offsets_contiguous) {
                    const std::size_t prefix = static_cast<std::size_t>(run_len * run_dim);
                    stage_buf.assign(child_data + run_src_off0, child_data + run_src_off0 + prefix);
                    offsets_contiguous = false;
                }
                stage_buf.insert(stage_buf.end(),
                                 child_data + entry.offset, child_data + entry.offset + dim);
                ++run_len;
            }
        } else {
            flush_current();
            run_st = st;
            run_row0 = rid;
            run_len = 1;
            run_dim = dim;
            run_src_off0 = entry.offset;
            offsets_contiguous = true;
        }
    }

    flush_current();
}

void HskDenseAggUpdateImpl(duckdb_function_info info, duckdb_data_chunk input,
                           duckdb_aggregate_state *states, bool has_custom_hyperparams) noexcept {
    GuardCallback(
        "hsk_sketch_dense_agg",
        [&](const char *err) { duckdb_aggregate_function_set_error(info, err); },
        [&]() {
            const idx_t count = duckdb_data_chunk_get_size(input);
            if (count == 0) {
                return;
            }

            const char *mismatch_msg = ParamMismatchMessage(hsk::SketchFamily::CountSketchSRHT);

            duckdb_vector v_rid = duckdb_data_chunk_get_vector(input, 0);
            duckdb_vector v_emb = duckdb_data_chunk_get_vector(input, 1);
            duckdb_vector v_m = duckdb_data_chunk_get_vector(input, 2);
            duckdb_vector v_n = duckdb_data_chunk_get_vector(input, 3);
            duckdb_vector v_rank = duckdb_data_chunk_get_vector(input, 4);
            duckdb_vector v_seed = duckdb_data_chunk_get_vector(input, 5);

            const auto *rid_data = static_cast<const int64_t *>(duckdb_vector_get_data(v_rid));
            const auto *m_data = static_cast<const int64_t *>(duckdb_vector_get_data(v_m));
            const auto *n_data = static_cast<const int64_t *>(duckdb_vector_get_data(v_n));
            const auto *rank_data = static_cast<const int32_t *>(duckdb_vector_get_data(v_rank));
            const auto *seed_data = static_cast<const uint64_t *>(duckdb_vector_get_data(v_seed));

            const uint64_t *rid_valid = duckdb_vector_get_validity(v_rid);
            const uint64_t *emb_valid = duckdb_vector_get_validity(v_emb);
            const uint64_t *m_valid = duckdb_vector_get_validity(v_m);
            const uint64_t *n_valid = duckdb_vector_get_validity(v_n);
            const uint64_t *rank_valid = duckdb_vector_get_validity(v_rank);
            const uint64_t *seed_valid = duckdb_vector_get_validity(v_seed);

            const int32_t *over_data = nullptr;
            const double *core_data = nullptr;
            const double *cfac_data = nullptr;
            const uint64_t *over_valid = nullptr;
            const uint64_t *core_valid = nullptr;
            const uint64_t *cfac_valid = nullptr;
            if (has_custom_hyperparams) {
                duckdb_vector v_over = duckdb_data_chunk_get_vector(input, 6);
                duckdb_vector v_core = duckdb_data_chunk_get_vector(input, 7);
                duckdb_vector v_cfac = duckdb_data_chunk_get_vector(input, 8);
                over_data = static_cast<const int32_t *>(duckdb_vector_get_data(v_over));
                core_data = static_cast<const double *>(duckdb_vector_get_data(v_core));
                cfac_data = static_cast<const double *>(duckdb_vector_get_data(v_cfac));
                over_valid = duckdb_vector_get_validity(v_over);
                core_valid = duckdb_vector_get_validity(v_core);
                cfac_valid = duckdb_vector_get_validity(v_cfac);
            }

            const bool all_valid_hyper =
                (m_valid == nullptr && n_valid == nullptr &&
                 rank_valid == nullptr && seed_valid == nullptr) &&
                (!has_custom_hyperparams ||
                 (over_valid == nullptr && core_valid == nullptr && cfac_valid == nullptr));

            const idx_t cap = HskMaxSketchBytes();

            auto load_params = [&](idx_t i, bool check_nulls) -> HskAggParams {
                if (check_nulls) {
                    if (!RowIsValid(m_valid, i)) {
                        throw std::invalid_argument("argument 'm' must not be NULL");
                    }
                    if (!RowIsValid(n_valid, i)) {
                        throw std::invalid_argument("argument 'n' must not be NULL");
                    }
                    if (!RowIsValid(rank_valid, i)) {
                        throw std::invalid_argument("argument 'rank' must not be NULL");
                    }
                    if (!RowIsValid(seed_valid, i)) {
                        throw std::invalid_argument("argument 'seed' must not be NULL");
                    }
                }
                HskAggParams rp;
                rp.family = hsk::SketchFamily::CountSketchSRHT;
                rp.m = m_data[i];
                rp.n = n_data[i];
                rp.rank = rank_data[i];
                rp.seed = seed_data[i];
                if (has_custom_hyperparams) {
                    if (check_nulls) {
                        if (!RowIsValid(over_valid, i)) {
                            throw std::invalid_argument("argument 'oversample' must not be NULL");
                        }
                        if (!RowIsValid(core_valid, i)) {
                            throw std::invalid_argument("argument 'core_factor' must not be NULL");
                        }
                        if (!RowIsValid(cfac_valid, i)) {
                            throw std::invalid_argument("argument 'c_factor' must not be NULL");
                        }
                    }
                    rp.oversample = over_data[i];
                    rp.core_factor = core_data[i];
                    rp.c_factor = cfac_data[i];
                }
                return rp;
            };

            ScopedLogicalType col_type(duckdb_vector_get_column_type(v_emb));
            const duckdb_type tid = duckdb_get_type_id(col_type);

            if (tid == DUCKDB_TYPE_ARRAY) {
                ScopedLogicalType child_type(duckdb_array_type_child_type(col_type));
                const duckdb_type child_tid = duckdb_get_type_id(child_type);
                const idx_t dim = duckdb_array_type_array_size(col_type);
                if (child_tid == DUCKDB_TYPE_DOUBLE) {
                    HskDenseAggProcessArray<double>(
                        count, states, rid_data, rid_valid, v_emb, emb_valid,
                        dim, all_valid_hyper, cap, mismatch_msg, load_params);
                } else if (child_tid == DUCKDB_TYPE_FLOAT) {
                    HskDenseAggProcessArray<float>(
                        count, states, rid_data, rid_valid, v_emb, emb_valid,
                        dim, all_valid_hyper, cap, mismatch_msg, load_params);
                } else {
                    throw std::invalid_argument(
                        "emb ARRAY element type must be FLOAT or DOUBLE");
                }
                return;
            }

            if (tid == DUCKDB_TYPE_LIST) {
                ScopedLogicalType child_type(duckdb_list_type_child_type(col_type));
                const duckdb_type child_tid = duckdb_get_type_id(child_type);
                if (child_tid == DUCKDB_TYPE_DOUBLE) {
                    HskDenseAggProcessList<double>(
                        count, states, rid_data, rid_valid, v_emb, emb_valid,
                        all_valid_hyper, cap, mismatch_msg, load_params);
                } else if (child_tid == DUCKDB_TYPE_FLOAT) {
                    HskDenseAggProcessList<float>(
                        count, states, rid_data, rid_valid, v_emb, emb_valid,
                        all_valid_hyper, cap, mismatch_msg, load_params);
                } else {
                    throw std::invalid_argument(
                        "emb LIST element type must be FLOAT or DOUBLE");
                }
                return;
            }

            throw std::invalid_argument(
                "emb must be ARRAY or LIST of FLOAT or DOUBLE");
        });
}

void HskDenseAggUpdate6(duckdb_function_info info, duckdb_data_chunk input,
                        duckdb_aggregate_state *states) noexcept {
    HskDenseAggUpdateImpl(info, input, states, false);
}

void HskDenseAggUpdate9(duckdb_function_info info, duckdb_data_chunk input,
                        duckdb_aggregate_state *states) noexcept {
    HskDenseAggUpdateImpl(info, input, states, true);
}

bool RegisterSketchDenseAggFunctionSet(duckdb_connection connection) {
    ScopedLogicalType t_bigint(duckdb_create_logical_type(DUCKDB_TYPE_BIGINT));
    ScopedLogicalType t_any(duckdb_create_logical_type(DUCKDB_TYPE_ANY));
    ScopedLogicalType t_double(duckdb_create_logical_type(DUCKDB_TYPE_DOUBLE));
    ScopedLogicalType t_int(duckdb_create_logical_type(DUCKDB_TYPE_INTEGER));
    ScopedLogicalType t_ubigint(duckdb_create_logical_type(DUCKDB_TYPE_UBIGINT));
    ScopedLogicalType t_blob(duckdb_create_logical_type(DUCKDB_TYPE_BLOB));

    duckdb_aggregate_function_set set =
        duckdb_create_aggregate_function_set("hsk_sketch_dense_agg");
    if (set == nullptr) {
        return false;
    }

    auto configure_common = [&](duckdb_aggregate_function fn, duckdb_aggregate_update_t update_cb) {
        duckdb_aggregate_function_set_name(fn, "hsk_sketch_dense_agg");
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // row_id
        duckdb_aggregate_function_add_parameter(fn, t_any);      // emb (ARRAY or LIST of FLOAT/DOUBLE)
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // m
        duckdb_aggregate_function_add_parameter(fn, t_bigint);   // n
        duckdb_aggregate_function_add_parameter(fn, t_int);      // rank
        duckdb_aggregate_function_add_parameter(fn, t_ubigint);  // seed
        duckdb_aggregate_function_set_return_type(fn, t_blob);
        duckdb_aggregate_function_set_special_handling(fn);
        duckdb_aggregate_function_set_functions(
            fn, HskAggStateSize, HskAggStateInit, update_cb,
            HskDenseAggCombine, HskDenseAggFinalize);
        duckdb_aggregate_function_set_destructor(fn, HskAggStateDestroy);
    };

    // 6-arg default overload: (row_id, emb, m, n, rank, seed)
    duckdb_aggregate_function fn6 = duckdb_create_aggregate_function();
    configure_common(fn6, HskDenseAggUpdate6);
    const duckdb_state st6 = duckdb_add_aggregate_function_to_set(set, fn6);
    duckdb_destroy_aggregate_function(&fn6);

    // 9-arg custom overload: (row_id, emb, m, n, rank, seed, oversample, core_factor, c_factor)
    duckdb_aggregate_function fn9 = duckdb_create_aggregate_function();
    configure_common(fn9, HskDenseAggUpdate9);
    duckdb_aggregate_function_add_parameter(fn9, t_int);     // oversample
    duckdb_aggregate_function_add_parameter(fn9, t_double);  // core_factor
    duckdb_aggregate_function_add_parameter(fn9, t_double);  // c_factor
    const duckdb_state st9 = duckdb_add_aggregate_function_to_set(set, fn9);
    duckdb_destroy_aggregate_function(&fn9);

    bool ok = (st6 == DuckDBSuccess && st9 == DuckDBSuccess);
    if (ok) {
        ok = (duckdb_register_aggregate_function_set(connection, set) == DuckDBSuccess);
    }
    duckdb_destroy_aggregate_function_set(&set);
    return ok;
}

// ---------------------------------------------------------------------------
// 4) Scalar function: hsk_sketch_merge(a BLOB, b BLOB) -> BLOB
//    Auto-detects and merges HSK1+HSK1 or HSK2+HSK2; rejects cross-family/version merges.
// ---------------------------------------------------------------------------
void HskMergeScalarFunc(duckdb_function_info info, duckdb_data_chunk input,
                        duckdb_vector output) noexcept {
    GuardCallback(
        "hsk_sketch_merge",
        [&](const char *err) { duckdb_scalar_function_set_error(info, err); },
        [&]() {
            const idx_t count = duckdb_data_chunk_get_size(input);
            duckdb_vector v_a = duckdb_data_chunk_get_vector(input, 0);
            duckdb_vector v_b = duckdb_data_chunk_get_vector(input, 1);
            auto *a_data = static_cast<duckdb_string_t *>(duckdb_vector_get_data(v_a));
            auto *b_data = static_cast<duckdb_string_t *>(duckdb_vector_get_data(v_b));
            const uint64_t *a_valid = duckdb_vector_get_validity(v_a);
            const uint64_t *b_valid = duckdb_vector_get_validity(v_b);

            const idx_t cap = HskMaxSketchBytes();
            std::vector<uint8_t> out_buf;
            for (idx_t i = 0; i < count; ++i) {
                if (!RowIsValid(a_valid, i) || !RowIsValid(b_valid, i)) {
                    SetRowNull(output, i);
                    continue;
                }
                const std::size_t na = duckdb_string_t_length(a_data[i]);
                const std::size_t nb = duckdb_string_t_length(b_data[i]);
                if (na > static_cast<std::size_t>(cap) || nb > static_cast<std::size_t>(cap)) {
                    throw std::invalid_argument("blob exceeds HSK_MAX_SKETCH_BYTES limit");
                }
                const auto *pa = reinterpret_cast<const uint8_t *>(duckdb_string_t_data(&a_data[i]));
                const auto *pb = reinterpret_cast<const uint8_t *>(duckdb_string_t_data(&b_data[i]));
                out_buf.resize(na);
                hsk::StreamingLowRank::merge_buffers(pa, na, pb, nb, out_buf.data(), na);
                duckdb_vector_assign_string_element_len(
                    output, i, reinterpret_cast<const char *>(out_buf.data()),
                    static_cast<idx_t>(na));
            }
        });
}

bool RegisterSketchMergeScalar(duckdb_connection connection) {
    ScopedLogicalType t_blob(duckdb_create_logical_type(DUCKDB_TYPE_BLOB));
    duckdb_scalar_function fn = duckdb_create_scalar_function();
    if (fn == nullptr) {
        return false;
    }
    duckdb_scalar_function_set_name(fn, "hsk_sketch_merge");
    duckdb_scalar_function_add_parameter(fn, t_blob);
    duckdb_scalar_function_add_parameter(fn, t_blob);
    duckdb_scalar_function_set_return_type(fn, t_blob);
    duckdb_scalar_function_set_function(fn, HskMergeScalarFunc);
    const bool ok = (duckdb_register_scalar_function(connection, fn) == DuckDBSuccess);
    duckdb_destroy_scalar_function(&fn);
    return ok;
}

// ---------------------------------------------------------------------------
// 5) Aggregate function: hsk_sketch_merge_agg(sk BLOB) -> BLOB
//    Associatively merges HSK1 or HSK2 blobs across arbitrary rows/partitions/groups.
// ---------------------------------------------------------------------------
struct HskMergeAggState {
    std::vector<uint8_t> *blob;
};

idx_t HskMergeAggStateSize(duckdb_function_info) noexcept {
    return sizeof(HskMergeAggState);
}

void HskMergeAggStateInit(duckdb_function_info, duckdb_aggregate_state state_p) noexcept {
    auto *st = reinterpret_cast<HskMergeAggState *>(state_p);
    new (st) HskMergeAggState {nullptr};
}

void HskMergeAggStateDestroy(duckdb_aggregate_state *states, idx_t count) noexcept {
    for (idx_t i = 0; i < count; ++i) {
        auto *st = reinterpret_cast<HskMergeAggState *>(states[i]);
        if (st != nullptr) {
            delete st->blob;
            st->blob = nullptr;
        }
    }
}

void HskMergeAggUpdate(duckdb_function_info info, duckdb_data_chunk input,
                       duckdb_aggregate_state *states) noexcept {
    GuardCallback(
        "hsk_sketch_merge_agg",
        [&](const char *err) { duckdb_aggregate_function_set_error(info, err); },
        [&]() {
            const idx_t count = duckdb_data_chunk_get_size(input);
            if (count == 0) {
                return;
            }
            duckdb_vector v_sk = duckdb_data_chunk_get_vector(input, 0);
            auto *sk_data = static_cast<duckdb_string_t *>(duckdb_vector_get_data(v_sk));
            const uint64_t *sk_valid = duckdb_vector_get_validity(v_sk);

            const idx_t cap = HskMaxSketchBytes();
            std::vector<uint8_t> scratch;
            for (idx_t i = 0; i < count; ++i) {
                if (!RowIsValid(sk_valid, i)) {
                    continue;
                }
                const std::size_t len = duckdb_string_t_length(sk_data[i]);
                if (len > static_cast<std::size_t>(cap)) {
                    throw std::invalid_argument("blob exceeds HSK_MAX_SKETCH_BYTES limit");
                }
                const auto *ptr = reinterpret_cast<const uint8_t *>(duckdb_string_t_data(&sk_data[i]));
                auto *st = reinterpret_cast<HskMergeAggState *>(states[i]);
                if (st->blob == nullptr) {
                    (void)hsk::StreamingLowRank::verify_buffer(ptr, len);
                    st->blob = new std::vector<uint8_t>(ptr, ptr + len);
                } else {
                    scratch.resize(st->blob->size());
                    hsk::StreamingLowRank::merge_buffers(
                        st->blob->data(), st->blob->size(), ptr, len,
                        scratch.data(), scratch.size());
                    st->blob->swap(scratch);
                }
            }
        });
}

void HskMergeAggCombine(duckdb_function_info info, duckdb_aggregate_state *source,
                        duckdb_aggregate_state *target, idx_t count) noexcept {
    GuardCallback(
        "hsk_sketch_merge_agg",
        [&](const char *err) { duckdb_aggregate_function_set_error(info, err); },
        [&]() {
            // #13: Reusable thread-local scratch buffer; release only if > 256 MiB.
            static thread_local std::vector<uint8_t> scratch;
            struct ScratchGuard {
                std::vector<uint8_t> &buf;
                ~ScratchGuard() {
                    if (buf.capacity() > kHskMergeScratchShrinkBytes) {
                        std::vector<uint8_t>().swap(buf);
                    }
                }
            } scratch_guard {scratch};

            for (idx_t i = 0; i < count; ++i) {
                auto *s = reinterpret_cast<HskMergeAggState *>(source[i]);
                auto *t = reinterpret_cast<HskMergeAggState *>(target[i]);
                if (s == nullptr || t == nullptr || s->blob == nullptr) {
                    continue;
                }
                if (t->blob == nullptr) {
                    t->blob = new std::vector<uint8_t>(*s->blob);
                } else {
                    scratch.resize(t->blob->size());
                    hsk::StreamingLowRank::merge_buffers(
                        t->blob->data(), t->blob->size(),
                        s->blob->data(), s->blob->size(),
                        scratch.data(), scratch.size());
                    t->blob->swap(scratch);
                }
            }
        });
}

void HskMergeAggFinalize(duckdb_function_info info, duckdb_aggregate_state *source,
                         duckdb_vector result, idx_t count, idx_t offset) noexcept {
    GuardCallback(
        "hsk_sketch_merge_agg",
        [&](const char *err) { duckdb_aggregate_function_set_error(info, err); },
        [&]() {
            for (idx_t i = 0; i < count; ++i) {
                auto *st = reinterpret_cast<HskMergeAggState *>(source[i]);
                if (st == nullptr || st->blob == nullptr) {
                    SetRowNull(result, offset + i);
                    continue;
                }
                duckdb_vector_assign_string_element_len(
                    result, offset + i,
                    reinterpret_cast<const char *>(st->blob->data()),
                    static_cast<idx_t>(st->blob->size()));
            }
        });
}

bool RegisterSketchMergeAgg(duckdb_connection connection) {
    ScopedLogicalType t_blob(duckdb_create_logical_type(DUCKDB_TYPE_BLOB));
    duckdb_aggregate_function fn = duckdb_create_aggregate_function();
    if (fn == nullptr) {
        return false;
    }
    duckdb_aggregate_function_set_name(fn, "hsk_sketch_merge_agg");
    duckdb_aggregate_function_add_parameter(fn, t_blob);
    duckdb_aggregate_function_set_return_type(fn, t_blob);
    duckdb_aggregate_function_set_functions(
        fn, HskMergeAggStateSize, HskMergeAggStateInit,
        HskMergeAggUpdate, HskMergeAggCombine, HskMergeAggFinalize);
    duckdb_aggregate_function_set_destructor(fn, HskMergeAggStateDestroy);
    const bool ok = (duckdb_register_aggregate_function(connection, fn) == DuckDBSuccess);
    duckdb_destroy_aggregate_function(&fn);
    return ok;
}

// ---------------------------------------------------------------------------
// 6) Scalar function: hsk_sketch_svd_list(blob BLOB, k INTEGER)
//      -> LIST<STRUCT<component_idx INTEGER, singular_value DOUBLE,
//                     u_vec DOUBLE[], v_vec DOUBLE[]>>
//    Primary non-constant SQL path (`SELECT (UNNEST(hsk_sketch_svd_list(s.sk, 5))).* FROM s;`).
//    Auto-detects both 88-byte HSK1 and 96-byte HSK2 blobs.
// ---------------------------------------------------------------------------
void HskSvdListFunc(duckdb_function_info info, duckdb_data_chunk input,
                    duckdb_vector output) noexcept {
    GuardCallback(
        "hsk_sketch_svd_list",
        [&](const char *err) { duckdb_scalar_function_set_error(info, err); },
        [&]() {
            const idx_t row_count = duckdb_data_chunk_get_size(input);
            if (row_count == 0) {
                return;
            }
            duckdb_vector v_blob = duckdb_data_chunk_get_vector(input, 0);
            duckdb_vector v_k = duckdb_data_chunk_get_vector(input, 1);

            auto *blobs = static_cast<duckdb_string_t *>(duckdb_vector_get_data(v_blob));
            const auto *ks = static_cast<const int32_t *>(duckdb_vector_get_data(v_k));
            const uint64_t *blob_valid = duckdb_vector_get_validity(v_blob);
            const uint64_t *k_valid = duckdb_vector_get_validity(v_k);

            const idx_t cap = HskMaxSketchBytes();
            const idx_t base_struct_offset = duckdb_list_vector_get_size(output);
            duckdb_vector init_struct_vec = duckdb_list_vector_get_child(output);
            const idx_t base_u_offset =
                duckdb_list_vector_get_size(duckdb_struct_vector_get_child(init_struct_vec, 2));
            const idx_t base_v_offset =
                duckdb_list_vector_get_size(duckdb_struct_vector_get_child(init_struct_vec, 3));

            // #7: Header-only pre-flight pass (HSK1 & HSK2) to reserve list buffers once.
            // Stop cleanly on any invalid/corrupt row so the main loop reports the exact error in row order.
            idx_t total_struct = base_struct_offset;
            idx_t total_u = base_u_offset;
            idx_t total_v = base_v_offset;
            bool preflight_complete = true;
            const idx_t idx_max = (std::numeric_limits<idx_t>::max)();
            for (idx_t r = 0; r < row_count; ++r) {
                if (!RowIsValid(blob_valid, r) || !RowIsValid(k_valid, r)) {
                    continue;
                }
                const int32_t k = ks[r];
                if (k < 1) {
                    preflight_complete = false;
                    break;
                }
                const std::size_t blob_len = duckdb_string_t_length(blobs[r]);
                if (blob_len > static_cast<std::size_t>(cap)) {
                    preflight_complete = false;
                    break;
                }
                const auto *blob_ptr =
                    reinterpret_cast<const uint8_t *>(duckdb_string_t_data(&blobs[r]));
                try {
                    const hsk::StreamingLowRank::BlobInfo hdr =
                        hsk::StreamingLowRank::inspect_buffer(blob_ptr, blob_len);
                    const idx_t ncomp = static_cast<idx_t>(
                        std::min<int64_t>(static_cast<int64_t>(k), std::min(hdr.rank, hdr.l)));
                    const idx_t m = static_cast<idx_t>(hdr.m);
                    const idx_t n = static_cast<idx_t>(hdr.n);
                    if ((m > 0 && ncomp > idx_max / m) || (n > 0 && ncomp > idx_max / n)) {
                        preflight_complete = false;
                        break;
                    }
                    const idx_t add_u = ncomp * m;
                    const idx_t add_v = ncomp * n;
                    if (ncomp > idx_max - total_struct ||
                        add_u > idx_max - total_u ||
                        add_v > idx_max - total_v) {
                        preflight_complete = false;
                        break;
                    }
                    total_struct += ncomp;
                    total_u += add_u;
                    total_v += add_v;
                } catch (...) {
                    preflight_complete = false;
                    break;
                }
            }
            (void)preflight_complete;

            if (total_struct > base_struct_offset) {
                if (duckdb_list_vector_reserve(output, total_struct) == DuckDBError) {
                    throw std::runtime_error("duckdb_list_vector_reserve failed on outer list");
                }
            }
            duckdb_vector struct_vec = duckdb_list_vector_get_child(output);
            duckdb_vector u_list_vec = duckdb_struct_vector_get_child(struct_vec, 2);
            duckdb_vector v_list_vec = duckdb_struct_vector_get_child(struct_vec, 3);
            if (total_u > base_u_offset) {
                if (duckdb_list_vector_reserve(u_list_vec, total_u) == DuckDBError) {
                    throw std::runtime_error("duckdb_list_vector_reserve failed on u_vec list");
                }
            }
            if (total_v > base_v_offset) {
                if (duckdb_list_vector_reserve(v_list_vec, total_v) == DuckDBError) {
                    throw std::runtime_error("duckdb_list_vector_reserve failed on v_vec list");
                }
            }

            idx_t reserved_struct = total_struct;
            idx_t reserved_u = total_u;
            idx_t reserved_v = total_v;

            duckdb_vector comp_vec = nullptr;
            duckdb_vector sv_vec = nullptr;
            duckdb_list_entry *outer_entries = nullptr;
            int32_t *comp_data = nullptr;
            double *sv_data = nullptr;
            duckdb_list_entry *u_entries = nullptr;
            duckdb_list_entry *v_entries = nullptr;
            double *u_child = nullptr;
            double *v_child = nullptr;

            // CRITICAL C API v1 rule: re-fetch ALL child handles/pointers AFTER reserve().
            auto refresh_ptrs = [&]() {
                struct_vec = duckdb_list_vector_get_child(output);
                comp_vec = duckdb_struct_vector_get_child(struct_vec, 0);
                sv_vec = duckdb_struct_vector_get_child(struct_vec, 1);
                u_list_vec = duckdb_struct_vector_get_child(struct_vec, 2);
                v_list_vec = duckdb_struct_vector_get_child(struct_vec, 3);
                outer_entries = static_cast<duckdb_list_entry *>(duckdb_vector_get_data(output));
                comp_data = static_cast<int32_t *>(duckdb_vector_get_data(comp_vec));
                sv_data = static_cast<double *>(duckdb_vector_get_data(sv_vec));
                u_entries = static_cast<duckdb_list_entry *>(duckdb_vector_get_data(u_list_vec));
                v_entries = static_cast<duckdb_list_entry *>(duckdb_vector_get_data(v_list_vec));
                u_child = static_cast<double *>(
                    duckdb_vector_get_data(duckdb_list_vector_get_child(u_list_vec)));
                v_child = static_cast<double *>(
                    duckdb_vector_get_data(duckdb_list_vector_get_child(v_list_vec)));
            };
            refresh_ptrs();

            idx_t struct_offset = base_struct_offset;
            idx_t u_offset = base_u_offset;
            idx_t v_offset = base_v_offset;

            for (idx_t r = 0; r < row_count; ++r) {
                if (!RowIsValid(blob_valid, r) || !RowIsValid(k_valid, r)) {
                    outer_entries[r] = duckdb_list_entry {struct_offset, 0};
                    SetRowNull(output, r);
                    continue;
                }

                const int32_t k = ks[r];
                if (k < 1) {
                    throw std::invalid_argument("k must be >= 1");
                }
                const std::size_t blob_len = duckdb_string_t_length(blobs[r]);
                if (blob_len > static_cast<std::size_t>(cap)) {
                    throw std::invalid_argument("blob exceeds HSK_MAX_SKETCH_BYTES limit");
                }
                const auto *blob_ptr =
                    reinterpret_cast<const uint8_t *>(duckdb_string_t_data(&blobs[r]));

                hsk::StreamingLowRank sk = LoadSketch(blob_ptr, blob_len);
                hsk::SvdResult svd =
                    sk.finalize(static_cast<hsk::Index>(k));  // clamps min(k, min(rank, l))

                const idx_t ncomp = static_cast<idx_t>(svd.S.size());
                const idx_t m = static_cast<idx_t>(svd.U.rows());
                const idx_t n = static_cast<idx_t>(svd.V.rows());

                if (struct_offset + ncomp > reserved_struct ||
                    u_offset + ncomp * m > reserved_u ||
                    v_offset + ncomp * n > reserved_v) {
                    // Fallback reserve (only reachable if pre-flight stopped early).
                    if (duckdb_list_vector_set_size(u_list_vec, u_offset) == DuckDBError ||
                        duckdb_list_vector_set_size(v_list_vec, v_offset) == DuckDBError ||
                        duckdb_list_vector_set_size(output, struct_offset) == DuckDBError) {
                        throw std::runtime_error("duckdb_list_vector_set_size failed");
                    }
                    if (struct_offset + ncomp > reserved_struct) {
                        if (duckdb_list_vector_reserve(output, struct_offset + ncomp) == DuckDBError) {
                            throw std::runtime_error("duckdb_list_vector_reserve failed on outer list");
                        }
                        reserved_struct = struct_offset + ncomp;
                    }
                    struct_vec = duckdb_list_vector_get_child(output);
                    u_list_vec = duckdb_struct_vector_get_child(struct_vec, 2);
                    v_list_vec = duckdb_struct_vector_get_child(struct_vec, 3);
                    if (u_offset + ncomp * m > reserved_u) {
                        if (duckdb_list_vector_reserve(u_list_vec, u_offset + ncomp * m) == DuckDBError) {
                            throw std::runtime_error("duckdb_list_vector_reserve failed on u_vec list");
                        }
                        reserved_u = u_offset + ncomp * m;
                    }
                    if (v_offset + ncomp * n > reserved_v) {
                        if (duckdb_list_vector_reserve(v_list_vec, v_offset + ncomp * n) == DuckDBError) {
                            throw std::runtime_error("duckdb_list_vector_reserve failed on v_vec list");
                        }
                        reserved_v = v_offset + ncomp * n;
                    }
                    refresh_ptrs();
                }

                outer_entries[r] = duckdb_list_entry {struct_offset, ncomp};
                for (idx_t c = 0; c < ncomp; ++c) {
                    const idx_t s_idx = struct_offset + c;
                    const Eigen::Index col = static_cast<Eigen::Index>(c);
                    comp_data[s_idx] = static_cast<int32_t>(c);
                    sv_data[s_idx] = svd.S(col);

                    if (m > 0) {
                        std::memcpy(u_child + u_offset, svd.U.col(col).data(), m * sizeof(double));
                    }
                    u_entries[s_idx] = duckdb_list_entry {u_offset, m};
                    u_offset += m;

                    if (n > 0) {
                        std::memcpy(v_child + v_offset, svd.V.col(col).data(), n * sizeof(double));
                    }
                    v_entries[s_idx] = duckdb_list_entry {v_offset, n};
                    v_offset += n;
                }
                struct_offset += ncomp;
            }

            if (duckdb_list_vector_set_size(u_list_vec, u_offset) == DuckDBError ||
                duckdb_list_vector_set_size(v_list_vec, v_offset) == DuckDBError ||
                duckdb_list_vector_set_size(output, struct_offset) == DuckDBError) {
                throw std::runtime_error("duckdb_list_vector_set_size failed");
            }
        });
}

bool RegisterSketchSvdListScalar(duckdb_connection connection) {
    ScopedLogicalType t_blob(duckdb_create_logical_type(DUCKDB_TYPE_BLOB));
    ScopedLogicalType t_int(duckdb_create_logical_type(DUCKDB_TYPE_INTEGER));
    ScopedLogicalType t_double(duckdb_create_logical_type(DUCKDB_TYPE_DOUBLE));
    ScopedLogicalType t_double_list(duckdb_create_list_type(t_double));

    duckdb_logical_type member_types[4] = {t_int, t_double, t_double_list, t_double_list};
    const char *member_names[4] = {"component_idx", "singular_value", "u_vec", "v_vec"};
    ScopedLogicalType t_struct(duckdb_create_struct_type(member_types, member_names, 4));
    ScopedLogicalType t_ret_list(duckdb_create_list_type(t_struct));

    duckdb_scalar_function fn = duckdb_create_scalar_function();
    if (fn == nullptr || t_struct.handle == nullptr || t_ret_list.handle == nullptr) {
        if (fn != nullptr) {
            duckdb_destroy_scalar_function(&fn);
        }
        return false;
    }
    duckdb_scalar_function_set_name(fn, "hsk_sketch_svd_list");
    duckdb_scalar_function_add_parameter(fn, t_blob);
    duckdb_scalar_function_add_parameter(fn, t_int);
    duckdb_scalar_function_set_return_type(fn, t_ret_list);
    duckdb_scalar_function_set_function(fn, HskSvdListFunc);
    const bool ok = (duckdb_register_scalar_function(connection, fn) == DuckDBSuccess);
    duckdb_destroy_scalar_function(&fn);
    return ok;
}

// ---------------------------------------------------------------------------
// 7) Table function: hsk_sketch_svd(blob BLOB, k INTEGER)
//    Constant-blob compatibility path (HSK1 and HSK2) emitting:
//      (component_idx INTEGER, singular_value DOUBLE, u_vec DOUBLE[], v_vec DOUBLE[])
// ---------------------------------------------------------------------------
struct HskSvdBindData {
    bool empty = false;
    hsk::SvdResult result;
};

struct HskSvdInitData {
    idx_t next_component = 0;
};

void DestroySvdBindData(void *ptr) noexcept {
    delete static_cast<HskSvdBindData *>(ptr);
}

void DestroySvdInitData(void *ptr) noexcept {
    delete static_cast<HskSvdInitData *>(ptr);
}

void HskSvdBind(duckdb_bind_info info) noexcept {
    GuardCallback(
        "hsk_sketch_svd",
        [&](const char *err) { duckdb_bind_set_error(info, err); },
        [&]() {
            ScopedLogicalType t_int(duckdb_create_logical_type(DUCKDB_TYPE_INTEGER));
            ScopedLogicalType t_double(duckdb_create_logical_type(DUCKDB_TYPE_DOUBLE));
            ScopedLogicalType t_double_list(duckdb_create_list_type(t_double));

            duckdb_bind_add_result_column(info, "component_idx", t_int);
            duckdb_bind_add_result_column(info, "singular_value", t_double);
            duckdb_bind_add_result_column(info, "u_vec", t_double_list);
            duckdb_bind_add_result_column(info, "v_vec", t_double_list);

            ScopedValue val_blob(duckdb_bind_get_parameter(info, 0));
            ScopedValue val_k(duckdb_bind_get_parameter(info, 1));

            std::unique_ptr<HskSvdBindData> bind_data(new HskSvdBindData());
            if (val_blob.handle == nullptr || val_k.handle == nullptr ||
                duckdb_is_null_value(val_blob) || duckdb_is_null_value(val_k)) {
                bind_data->empty = true;
                duckdb_bind_set_cardinality(info, 0, true);
                duckdb_bind_set_bind_data(info, bind_data.release(), DestroySvdBindData);
                return;
            }

            const int32_t k = duckdb_get_int32(val_k);
            if (k < 1) {
                throw std::invalid_argument("k must be >= 1");
            }

            ScopedBlob raw_blob(duckdb_get_blob(val_blob));
            const idx_t cap = HskMaxSketchBytes();
            if (raw_blob.blob.size > cap) {
                throw std::invalid_argument("blob exceeds HSK_MAX_SKETCH_BYTES limit");
            }

            hsk::StreamingLowRank sk = LoadSketch(
                static_cast<const uint8_t *>(raw_blob.blob.data),
                static_cast<std::size_t>(raw_blob.blob.size));
            bind_data->result = sk.finalize(static_cast<hsk::Index>(k));

            duckdb_bind_set_cardinality(
                info, static_cast<idx_t>(bind_data->result.S.size()), true);
            duckdb_bind_set_bind_data(info, bind_data.release(), DestroySvdBindData);
        });
}

void HskSvdInit(duckdb_init_info info) noexcept {
    GuardCallback(
        "hsk_sketch_svd",
        [&](const char *err) { duckdb_init_set_error(info, err); },
        [&]() {
            duckdb_init_set_max_threads(info, 1);
            std::unique_ptr<HskSvdInitData> init_data(new HskSvdInitData());
            duckdb_init_set_init_data(info, init_data.release(), DestroySvdInitData);
        });
}

void HskSvdTableFunc(duckdb_function_info info, duckdb_data_chunk output) noexcept {
    GuardCallback(
        "hsk_sketch_svd",
        [&](const char *err) { duckdb_function_set_error(info, err); },
        [&]() {
            const auto *bind = static_cast<const HskSvdBindData *>(duckdb_function_get_bind_data(info));
            auto *st = static_cast<HskSvdInitData *>(duckdb_function_get_init_data(info));
            if (bind == nullptr || st == nullptr || bind->empty) {
                duckdb_data_chunk_set_size(output, 0);
                return;
            }

            const idx_t total = static_cast<idx_t>(bind->result.S.size());
            if (st->next_component >= total) {
                duckdb_data_chunk_set_size(output, 0);
                return;
            }

            const idx_t vec_cap = duckdb_vector_size();
            const idx_t m = static_cast<idx_t>(bind->result.U.rows());
            const idx_t n = static_cast<idx_t>(bind->result.V.rows());

            idx_t emit_count = 0;
            idx_t u_elems = 0;
            idx_t v_elems = 0;
            while (st->next_component + emit_count < total && emit_count < vec_cap) {
                if (emit_count > 0 &&
                    (u_elems + m > kHskMaxListElementsPerChunk ||
                     v_elems + n > kHskMaxListElementsPerChunk)) {
                    break;
                }
                u_elems += m;
                v_elems += n;
                ++emit_count;
            }

            duckdb_vector comp_vec = duckdb_data_chunk_get_vector(output, 0);
            duckdb_vector sv_vec = duckdb_data_chunk_get_vector(output, 1);
            duckdb_vector u_list_vec = duckdb_data_chunk_get_vector(output, 2);
            duckdb_vector v_list_vec = duckdb_data_chunk_get_vector(output, 3);

            if (duckdb_list_vector_reserve(u_list_vec, u_elems) == DuckDBError ||
                duckdb_list_vector_reserve(v_list_vec, v_elems) == DuckDBError) {
                throw std::runtime_error("duckdb_list_vector_reserve failed in hsk_sketch_svd");
            }

            // CRITICAL C API v1 rule: re-fetch child data pointers AFTER reserve()!
            auto *comp_data = static_cast<int32_t *>(duckdb_vector_get_data(comp_vec));
            auto *sv_data = static_cast<double *>(duckdb_vector_get_data(sv_vec));
            auto *u_entries = static_cast<duckdb_list_entry *>(duckdb_vector_get_data(u_list_vec));
            auto *v_entries = static_cast<duckdb_list_entry *>(duckdb_vector_get_data(v_list_vec));
            auto *u_child = static_cast<double *>(
                duckdb_vector_get_data(duckdb_list_vector_get_child(u_list_vec)));
            auto *v_child = static_cast<double *>(
                duckdb_vector_get_data(duckdb_list_vector_get_child(v_list_vec)));

            idx_t u_off = 0;
            idx_t v_off = 0;
            for (idx_t i = 0; i < emit_count; ++i) {
                const idx_t comp_idx = st->next_component + i;
                const Eigen::Index col = static_cast<Eigen::Index>(comp_idx);
                comp_data[i] = static_cast<int32_t>(comp_idx);
                sv_data[i] = bind->result.S(col);

                if (m > 0) {
                    std::memcpy(u_child + u_off, bind->result.U.col(col).data(), m * sizeof(double));
                }
                u_entries[i] = duckdb_list_entry {u_off, m};
                u_off += m;

                if (n > 0) {
                    std::memcpy(v_child + v_off, bind->result.V.col(col).data(), n * sizeof(double));
                }
                v_entries[i] = duckdb_list_entry {v_off, n};
                v_off += n;
            }

            if (duckdb_list_vector_set_size(u_list_vec, u_off) == DuckDBError ||
                duckdb_list_vector_set_size(v_list_vec, v_off) == DuckDBError) {
                throw std::runtime_error("duckdb_list_vector_set_size failed in hsk_sketch_svd");
            }
            st->next_component += emit_count;
            duckdb_data_chunk_set_size(output, emit_count);
        });
}

bool RegisterSketchSvdTableFunc(duckdb_connection connection) {
    ScopedLogicalType t_blob(duckdb_create_logical_type(DUCKDB_TYPE_BLOB));
    ScopedLogicalType t_int(duckdb_create_logical_type(DUCKDB_TYPE_INTEGER));

    duckdb_table_function fn = duckdb_create_table_function();
    if (fn == nullptr) {
        return false;
    }
    duckdb_table_function_set_name(fn, "hsk_sketch_svd");
    duckdb_table_function_add_parameter(fn, t_blob);
    duckdb_table_function_add_parameter(fn, t_int);
    duckdb_table_function_set_bind(fn, HskSvdBind);
    duckdb_table_function_set_init(fn, HskSvdInit);
    duckdb_table_function_set_function(fn, HskSvdTableFunc);
    const bool ok = (duckdb_register_table_function(connection, fn) == DuckDBSuccess);
    duckdb_destroy_table_function(&fn);
    return ok;
}

} // namespace

bool RegisterAll(duckdb_connection connection, duckdb_extension_info info,
                 struct duckdb_extension_access *access) noexcept {
    try {
        if (!RegisterSketchAggFunctionSet(connection)) {
            access->set_error(info, "hsk: failed to register hsk_sketch_agg");
            return false;
        }
        if (!RegisterSketchSparseStackAggFunctionSet(connection)) {
            access->set_error(info, "hsk: failed to register hsk_sketch_sparsestack_agg");
            return false;
        }
        if (!RegisterSketchDenseAggFunctionSet(connection)) {
            access->set_error(info, "hsk: failed to register hsk_sketch_dense_agg");
            return false;
        }
        if (!RegisterSketchMergeScalar(connection)) {
            access->set_error(info, "hsk: failed to register hsk_sketch_merge");
            return false;
        }
        if (!RegisterSketchMergeAgg(connection)) {
            access->set_error(info, "hsk: failed to register hsk_sketch_merge_agg");
            return false;
        }
        if (!RegisterSketchSvdListScalar(connection)) {
            access->set_error(info, "hsk: failed to register hsk_sketch_svd_list");
            return false;
        }
        if (!RegisterSketchSvdTableFunc(connection)) {
            access->set_error(info, "hsk: failed to register hsk_sketch_svd");
            return false;
        }
        return true;
    } catch (const std::bad_alloc &) {
        access->set_error(info, "hsk: out of memory while registering extension functions");
        return false;
    } catch (const std::exception &e) {
        access->set_error(info, e.what());
        return false;
    } catch (...) {
        access->set_error(info, "hsk: unknown C++ exception while registering extension functions");
        return false;
    }
}

} // namespace duckdb_capi
} // namespace hsk

DUCKDB_EXTENSION_ENTRYPOINT(duckdb_connection connection, duckdb_extension_info info,
                            struct duckdb_extension_access *access) {
    DUCKDB_EXTENSION_API_INIT(info, access, "v1.2.0");
    return hsk::duckdb_capi::RegisterAll(connection, info, access);
}
