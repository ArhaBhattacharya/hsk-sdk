// native/hsk_extension.hpp : DuckDB Stable C Extension API v1 declarations for `hsk`.
// Completely independent of DuckDB C++ internals (`duckdb.hpp`).
#pragma once

#ifndef DUCKDB_API_EXCLUDE_FUNCTIONS
#define DUCKDB_API_EXCLUDE_FUNCTIONS
#endif

#include "duckdb_c_api/duckdb.h"

#define HSK_DUCKDB_EXTENSION_NAME "hsk"
#define HSK_DUCKDB_CAPI_VERSION   "v1.2.0"

namespace hsk {
namespace duckdb_capi {

bool RegisterAll(duckdb_connection connection, duckdb_extension_info info,
                 struct duckdb_extension_access *access) noexcept;

} // namespace duckdb_capi
} // namespace hsk
