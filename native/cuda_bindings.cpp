#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/unique_ptr.h>

#include "hsk_result.h"
#include "hsk_cuda_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace hsk_cuda_py {

struct DeviceTensor {
    std::shared_ptr<HskDeviceTensor> tensor;
    explicit DeviceTensor(HskDeviceTensor value)
        : tensor(new HskDeviceTensor(value), [](HskDeviceTensor* p) {
              hsk_cuda::release_device_tensor(p);
              delete p;
          }) {}
};

struct GpuSketch {
    hsk_cuda::GpuStreamingSketchHandle* handle = nullptr;
    GpuSketch(int m, int n, int rank, int oversample, double core_factor, double c_factor,
              std::uint64_t seed, const std::string& family, int zeta_omega, int zeta_psi) {
        const auto type = family == "sparsestack" ? hsk_cuda::SketchFamily::PureSparseStack
                                                   : hsk_cuda::SketchFamily::CountSketchSRHT;
        if (family != "hybrid" && family != "sparsestack") throw std::invalid_argument("sketch_family must be hybrid or sparsestack");
        handle = hsk_cuda::sketch_create(m, n, rank, oversample, core_factor, c_factor,
                                         seed, type, zeta_omega, zeta_psi);
    }
    explicit GpuSketch(hsk_cuda::GpuStreamingSketchHandle* value) : handle(value) {}
    ~GpuSketch() { hsk_cuda::sketch_destroy(handle); }
    GpuSketch(const GpuSketch&) = delete;
    GpuSketch& operator=(const GpuSketch&) = delete;
};

}  // namespace hsk_cuda_py

using hsk_cuda_py::DeviceTensor;
using hsk_cuda_py::GpuSketch;

namespace {

struct HskBufferError : std::runtime_error { using std::runtime_error::runtime_error; };

// DLPack 1.0 ABI declarations. Keep these local because nanobind intentionally
// does not expose the managed-tensor C ABI types.
struct HskDLDevice { std::int32_t device_type; std::int32_t device_id; };
struct HskDLDataType { std::uint8_t code; std::uint8_t bits; std::uint16_t lanes; };
struct HskDLTensor {
    void* data; HskDLDevice device; std::int32_t ndim; HskDLDataType dtype;
    std::int64_t* shape; std::int64_t* strides; std::uint64_t byte_offset;
};
struct HskDLManagedTensor { HskDLTensor dl_tensor; void* manager_ctx; void (*deleter)(HskDLManagedTensor*); };
struct HskDLVersion { std::uint32_t major; std::uint32_t minor; };
struct HskDLManagedTensorVersioned {
    HskDLVersion version; void* manager_ctx;
    void (*deleter)(HskDLManagedTensorVersioned*); std::uint64_t flags;
    HskDLTensor dl_tensor;
};
constexpr std::uint64_t kDLPackReadOnly = 1ULL;
constexpr std::uint64_t kDLPackIsCopied = 2ULL;

void register_exception_translators() {
    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        if (!p) return;
        try { std::rethrow_exception(p); }
        catch (const nb::builtin_exception&) { throw; }
        catch (const std::out_of_range& e) { PyErr_SetString(PyExc_IndexError, e.what()); }
        catch (const std::invalid_argument& e) { PyErr_SetString(PyExc_ValueError, e.what()); }
        catch (const std::length_error& e) { PyErr_SetString(PyExc_ValueError, e.what()); }
        catch (const HskBufferError& e) { PyErr_SetString(PyExc_BufferError, e.what()); }
        catch (const std::overflow_error& e) { PyErr_SetString(PyExc_OverflowError, e.what()); }
        catch (const std::runtime_error& e) { PyErr_SetString(PyExc_RuntimeError, e.what()); }
    });
}

struct BufView {
    Py_buffer view{};
    bool acquired = false;
    explicit BufView(nb::handle object) {
        if (PyObject_GetBuffer(object.ptr(), &view, PyBUF_SIMPLE | PyBUF_CONTIG_RO) != 0) {
            PyErr_Clear();
            throw std::invalid_argument("expected a contiguous 1-D byte buffer");
        }
        acquired = true;
        if (view.ndim != 1 || view.itemsize != 1) {
            PyBuffer_Release(&view);
            acquired = false;
            throw std::invalid_argument("expected a contiguous 1-D byte buffer");
        }
    }
    ~BufView() { if (acquired) PyBuffer_Release(&view); }
    BufView(const BufView&) = delete;
    BufView& operator=(const BufView&) = delete;
    const std::uint8_t* data() const { return static_cast<const std::uint8_t*>(view.buf); }
    std::size_t size() const { return static_cast<std::size_t>(view.len); }
};

using CpuArray = nb::ndarray<nb::ro, nb::device::cpu>;

struct DLPackOwner {
    std::shared_ptr<HskDeviceTensor> tensor;
};

void dlpack_delete(HskDLManagedTensor* managed) {
    delete static_cast<DLPackOwner*>(managed->manager_ctx);
    delete managed;
}

void dlpack_delete_versioned(HskDLManagedTensorVersioned* managed) {
    delete static_cast<DLPackOwner*>(managed->manager_ctx);
    delete managed;
}

void capsule_delete_legacy(PyObject* capsule) {
    if (PyCapsule_IsValid(capsule, "dltensor")) {
        auto* managed = static_cast<HskDLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
        if (managed && managed->deleter) managed->deleter(managed);
    }
}

void capsule_delete_versioned(PyObject* capsule) {
    if (PyCapsule_IsValid(capsule, "dltensor_versioned")) {
        auto* managed = static_cast<HskDLManagedTensorVersioned*>(PyCapsule_GetPointer(capsule, "dltensor_versioned"));
        if (managed && managed->deleter) managed->deleter(managed);
    }
}

std::size_t tensor_numel(const HskDeviceTensor& tensor) {
    std::size_t count = 1;
    for (int i = 0; i < tensor.ndim; ++i) count *= static_cast<std::size_t>(tensor.shape[i]);
    return count;
}

HskDLDataType dlpack_dtype(HskDType dtype) {
    switch (dtype) {
        case HSK_F64: return {2, 64, 1};
        case HSK_F32: return {2, 32, 1};
        case HSK_I32: return {0, 32, 1};
        case HSK_I64: return {0, 64, 1};
        default: throw std::invalid_argument("unsupported DeviceTensor dtype");
    }
}

nb::object tensor_dlpack(DeviceTensor& self, nb::object stream_obj, nb::object max_version,
                         nb::object dl_device, nb::object copy_obj) {
    auto& tensor = *self.tensor;
    if (!dl_device.is_none()) {
        auto requested = nb::cast<std::pair<int, int>>(dl_device);
        if (requested.first != 2 || requested.second != tensor.device_id)
            throw HskBufferError("DeviceTensor cannot satisfy the requested DLPack device");
    }
    bool copied = false;
    if (!copy_obj.is_none()) {
        copied = nb::cast<bool>(copy_obj);
        if (!copied && tensor.data == nullptr)
            throw HskBufferError("DeviceTensor cannot export an empty tensor without copying");
    }
    const bool versioned = !max_version.is_none() &&
        nb::cast<std::pair<int, int>>(max_version) >= std::pair<int, int>{1, 0};
    std::int64_t stream_id = HSK_DLPACK_STREAM_DEFAULT;
    if (!stream_obj.is_none()) {
        stream_id = nb::cast<std::int64_t>(stream_obj);
        if (stream_id == 0 || stream_id < HSK_DLPACK_STREAM_NO_SYNC)
            throw nb::value_error("DLPack CUDA stream must be -1 or a positive integer");
    }
    std::shared_ptr<HskDeviceTensor> owner_tensor = copied
        ? std::shared_ptr<HskDeviceTensor>(
              new HskDeviceTensor(hsk_cuda::copy_device_tensor(&tensor, nullptr)),
              [](HskDeviceTensor* p) {
                  hsk_cuda::release_device_tensor(p);
                  delete p;
              })
        : self.tensor;
    HskDeviceTensor& output = *owner_tensor;
    if (stream_id != HSK_DLPACK_STREAM_NO_SYNC) {
        void* consumer = stream_id == HSK_DLPACK_STREAM_DEFAULT
            ? reinterpret_cast<void*>(static_cast<std::uintptr_t>(1))
            : stream_id == HSK_DLPACK_STREAM_PER_THREAD
                ? reinterpret_cast<void*>(static_cast<std::uintptr_t>(2))
                : reinterpret_cast<void*>(static_cast<std::uintptr_t>(stream_id));
        hsk_cuda::wait_for_device_tensor(&output, consumer);
    }

    auto* owner = new DLPackOwner{owner_tensor};
    HskDLTensor dl{};
    dl.data = output.data;
    dl.device = {2, output.device_id};
    dl.ndim = output.ndim;
    dl.dtype = dlpack_dtype(output.dtype);
    dl.shape = owner->tensor->shape;
    dl.strides = owner->tensor->strides;
    dl.byte_offset = 0;
    if (versioned) {
        auto* managed = new HskDLManagedTensorVersioned{};
        managed->version = {1, 0};
        managed->manager_ctx = owner;
        managed->deleter = dlpack_delete_versioned;
        managed->flags = (output.read_only ? kDLPackReadOnly : 0ULL) | (copied ? kDLPackIsCopied : 0ULL);
        managed->dl_tensor = dl;
        PyObject* capsule = PyCapsule_New(managed, "dltensor_versioned", capsule_delete_versioned);
        if (!capsule) { dlpack_delete_versioned(managed); throw nb::python_error(); }
        return nb::steal<nb::object>(capsule);
    }
    auto* managed = new HskDLManagedTensor{};
    managed->dl_tensor = dl;
    managed->manager_ctx = owner;
    managed->deleter = dlpack_delete;
    PyObject* capsule = PyCapsule_New(managed, "dltensor", capsule_delete_legacy);
    if (!capsule) { dlpack_delete(managed); throw nb::python_error(); }
    return nb::steal<nb::object>(capsule);
}

nb::object contiguous(nb::handle object, const char* dtype) {
    return nb::module_::import_("numpy").attr("ascontiguousarray")(object, "dtype"_a = dtype);
}

CpuArray cpu_index_array(nb::handle object, nb::object& owner, HskDType& out_dtype) {
    nb::module_ np = nb::module_::import_("numpy");
    nb::object arr_obj = np.attr("asarray")(object);
    const std::string kind = nb::cast<std::string>(arr_obj.attr("dtype").attr("kind"));
    if (kind != "i" && kind != "u") {
        throw nb::type_error("index arrays must be integer");
    }
    const std::string name = nb::cast<std::string>(arr_obj.attr("dtype").attr("name"));
    const bool is_i32 = (name == "int32");
    owner = np.attr("ascontiguousarray")(arr_obj, "dtype"_a = is_i32 ? "int32" : "int64");
    out_dtype = is_i32 ? HSK_I32 : HSK_I64;
    CpuArray result;
    if (!nb::try_cast(owner, result)) throw std::invalid_argument("expected a CPU NumPy array");
    return result;
}

CpuArray cpu_value_array(nb::handle object, nb::object& owner, HskDType& out_dtype,
                         const char* order = "C") {
    nb::module_ np = nb::module_::import_("numpy");
    nb::object arr_obj = np.attr("asarray")(object);
    const std::string name = nb::cast<std::string>(arr_obj.attr("dtype").attr("name"));
    const bool is_f32 = (name == "float32");
    const char* target = is_f32 ? "float32" : "float64";
    owner = std::strcmp(order, "F") == 0
        ? np.attr("asfortranarray")(arr_obj, "dtype"_a = target)
        : np.attr("ascontiguousarray")(arr_obj, "dtype"_a = target);
    out_dtype = is_f32 ? HSK_F32 : HSK_F64;
    CpuArray result;
    if (!nb::try_cast(owner, result)) throw std::invalid_argument("expected a CPU NumPy array");
    return result;
}

CpuArray cpu_f64_array(nb::handle object, nb::object& owner, const char* order = "C") {
    nb::module_ np = nb::module_::import_("numpy");
    owner = std::strcmp(order, "F") == 0
        ? np.attr("asfortranarray")(object, "dtype"_a = "float64")
        : np.attr("ascontiguousarray")(object, "dtype"_a = "float64");
    CpuArray result;
    if (!nb::try_cast(owner, result)) throw std::invalid_argument("expected a CPU NumPy array");
    return result;
}

hsk_cuda::ScalarType scalar_type_of(HskDType dtype) {
    switch (dtype) {
        case HSK_I32: return hsk_cuda::ScalarType::I32;
        case HSK_I64: return hsk_cuda::ScalarType::I64;
        case HSK_F32: return hsk_cuda::ScalarType::F32;
        case HSK_F64: return hsk_cuda::ScalarType::F64;
        default: throw std::invalid_argument("unsupported array dtype");
    }
}

struct DeviceInput {
    nb::object owner;
    void* data = nullptr;
    int ndim = 0;
    std::int64_t shape[HSK_MAX_NDIM]{};
    std::int64_t strides[HSK_MAX_NDIM]{};
    HskDType dtype = HSK_F64;
    int device_id = 0;
    bool read_only = false;
    HskDLManagedTensor* legacy = nullptr;
    HskDLManagedTensorVersioned* versioned = nullptr;

    explicit DeviceInput(nb::handle object, std::int64_t target_stream = HSK_DLPACK_STREAM_DEFAULT,
                         bool require_writable = true) : owner(nb::borrow<nb::object>(object)) {
        if (nb::hasattr(object, "__dlpack__")) {
            nb::object capsule;
            try {
                capsule = object.attr("__dlpack__")("max_version"_a = nb::make_tuple(1, 0),
                                                    "stream"_a = target_stream);
            } catch (const nb::python_error&) {
                if (!PyErr_ExceptionMatches(PyExc_TypeError)) throw;
                PyErr_Clear();
                capsule = object.attr("__dlpack__")("stream"_a = target_stream);
            }
            PyObject* raw = capsule.ptr();
            if (PyCapsule_IsValid(raw, "dltensor_versioned")) {
                auto* managed = static_cast<HskDLManagedTensorVersioned*>(
                    PyCapsule_GetPointer(raw, "dltensor_versioned"));
                if (!managed) throw std::invalid_argument("invalid DLPack versioned capsule");
                auto& tensor = managed->dl_tensor;
                if (tensor.device.device_type != 2) throw HskBufferError("DLPack tensor must reside on CUDA");
                read_only = (managed->flags & kDLPackReadOnly) != 0;
                if (require_writable && read_only) throw nb::value_error("CUDA input is read-only");
                ndim = tensor.ndim;
                device_id = tensor.device.device_id;
                set_dtype(tensor.dtype);
                copy_shape(tensor);
                const std::int64_t total = numel();
                if (total > 0 && tensor.data == nullptr)
                    throw std::invalid_argument("CUDA array pointer must be non-null");
                data = tensor.data ? static_cast<char*>(tensor.data) + tensor.byte_offset : nullptr;
                if (PyCapsule_SetName(raw, "used_dltensor_versioned") != 0) throw nb::python_error();
                versioned = managed;
            } else if (PyCapsule_IsValid(raw, "dltensor")) {
                auto* managed = static_cast<HskDLManagedTensor*>(
                    PyCapsule_GetPointer(raw, "dltensor"));
                if (!managed) throw std::invalid_argument("invalid DLPack capsule");
                auto& tensor = managed->dl_tensor;
                if (tensor.device.device_type != 2) throw HskBufferError("DLPack tensor must reside on CUDA");
                if (require_writable && read_only) throw nb::value_error("CUDA input is read-only");
                ndim = tensor.ndim;
                device_id = tensor.device.device_id;
                set_dtype(tensor.dtype);
                copy_shape(tensor);
                const std::int64_t total = numel();
                if (total > 0 && tensor.data == nullptr)
                    throw std::invalid_argument("CUDA array pointer must be non-null");
                data = tensor.data ? static_cast<char*>(tensor.data) + tensor.byte_offset : nullptr;
                if (PyCapsule_SetName(raw, "used_dltensor") != 0) throw nb::python_error();
                legacy = managed;
            } else {
                throw std::invalid_argument("__dlpack__ must return a dltensor or dltensor_versioned capsule");
            }
        } else if (nb::hasattr(object, "__cuda_array_interface__")) {
            nb::dict interface = nb::cast<nb::dict>(object.attr("__cuda_array_interface__"));
            if (interface.contains("mask") && !interface["mask"].is_none())
                throw nb::value_error("masked CUDA arrays are not supported");
            if (!interface.contains("version") || nb::cast<int>(interface["version"]) < 3)
                throw std::invalid_argument("__cuda_array_interface__ v3 is required");
            nb::tuple data_info = nb::cast<nb::tuple>(interface["data"]);
            if (data_info.size() != 2) throw std::invalid_argument("CUDA array data must be (pointer, read_only)");
            const auto ptr = nb::cast<std::uintptr_t>(data_info[0]);
            read_only = nb::cast<bool>(data_info[1]);
            if (require_writable && read_only) throw nb::value_error("CUDA input is read-only");
            nb::tuple shape_value = nb::cast<nb::tuple>(interface["shape"]);
            ndim = static_cast<int>(shape_value.size());
            if (ndim < 1 || ndim > HSK_MAX_NDIM) throw std::invalid_argument("unsupported CUDA array ndim");
            for (int i = 0; i < ndim; ++i) {
                shape[i] = nb::cast<std::int64_t>(shape_value[i]);
                if (shape[i] < 0) throw std::invalid_argument("CUDA array shape must be non-negative");
            }
            parse_typestr(nb::cast<std::string>(interface["typestr"]));
            if (interface.contains("strides") && !interface["strides"].is_none()) {
                nb::tuple stride_value = nb::cast<nb::tuple>(interface["strides"]);
                if (stride_value.size() != static_cast<std::size_t>(ndim)) throw std::invalid_argument("CUDA strides must match shape");
                const auto itemsize = static_cast<std::int64_t>(hsk_dtype_size(dtype));
                for (int i = 0; i < ndim; ++i) {
                    const auto bytes = nb::cast<std::int64_t>(stride_value[i]);
                    if (bytes < 0 || bytes % itemsize) throw std::invalid_argument("CUDA strides must be non-negative and item-aligned");
                    strides[i] = bytes / itemsize;
                }
            } else {
                strides[ndim - 1] = 1;
                for (int i = ndim - 2; i >= 0; --i) strides[i] = strides[i + 1] * shape[i + 1];
            }
            const std::int64_t total = numel();
            if (total > 0 && !ptr) throw std::invalid_argument("CUDA array pointer must be non-null");
            data = reinterpret_cast<void*>(ptr);
            if (data != nullptr) {
                device_id = hsk_cuda::cuda_pointer_device_id(data);
                if (interface.contains("device_id") && !interface["device_id"].is_none() &&
                    nb::cast<int>(interface["device_id"]) != device_id)
                    throw HskBufferError("CUDA array device_id does not match its pointer");
            } else if (interface.contains("device_id") && !interface["device_id"].is_none()) {
                device_id = nb::cast<int>(interface["device_id"]);
            } else {
                device_id = hsk_cuda::cuda_current_device();
            }
            if (interface.contains("stream") && !interface["stream"].is_none()) {
                const auto producer_id = nb::cast<std::int64_t>(interface["stream"]);
                if (producer_id == 0 || producer_id < HSK_DLPACK_STREAM_NO_SYNC)
                    throw nb::value_error("CUDA array stream must be -1 or a positive integer");
                if (producer_id != HSK_DLPACK_STREAM_NO_SYNC) {
                    void* producer = producer_id == HSK_DLPACK_STREAM_DEFAULT
                        ? reinterpret_cast<void*>(static_cast<std::uintptr_t>(1))
                        : producer_id == HSK_DLPACK_STREAM_PER_THREAD
                            ? reinterpret_cast<void*>(static_cast<std::uintptr_t>(2))
                            : reinterpret_cast<void*>(static_cast<std::uintptr_t>(producer_id));
                    nb::gil_scoped_release release;
                    hsk_cuda::cuda_wait_external_stream(nullptr, producer, device_id);
                }
            }
        } else {
            throw std::invalid_argument("expected a CUDA DLPack or CUDA array interface object");
        }
    }
    DeviceInput(const DeviceInput&) = delete;
    DeviceInput& operator=(const DeviceInput&) = delete;
    DeviceInput(DeviceInput&&) = delete;
    DeviceInput& operator=(DeviceInput&&) = delete;
    ~DeviceInput() {
        if (versioned && versioned->deleter) versioned->deleter(versioned);
        if (legacy && legacy->deleter) legacy->deleter(legacy);
    }
    std::int64_t numel() const {
        std::int64_t total = 1;
        for (int i = 0; i < ndim; ++i) {
            if (shape[i] == 0) return 0;
            if (shape[i] > std::numeric_limits<std::int64_t>::max() / total)
                throw std::length_error("CUDA array element count overflow");
            total *= shape[i];
        }
        return total;
    }
    void set_dtype(HskDLDataType value) {
        if (value.lanes != 1) throw std::invalid_argument("vector DLPack dtypes are unsupported");
        if (value.code == 2 && value.bits == 64) dtype = HSK_F64;
        else if (value.code == 2 && value.bits == 32) dtype = HSK_F32;
        else if (value.code == 0 && value.bits == 32) dtype = HSK_I32;
        else if (value.code == 0 && value.bits == 64) dtype = HSK_I64;
        else throw std::invalid_argument("unsupported CUDA dtype");
    }
    void parse_typestr(const std::string& value) {
        if (value == "<f8" || value == ">f8" || value == "=f8") dtype = HSK_F64;
        else if (value == "<f4" || value == ">f4" || value == "=f4") dtype = HSK_F32;
        else if (value == "<i4" || value == ">i4" || value == "=i4") dtype = HSK_I32;
        else if (value == "<i8" || value == ">i8" || value == "=i8") dtype = HSK_I64;
        else throw std::invalid_argument("unsupported CUDA typestr");
    }
    void copy_shape(const HskDLTensor& tensor) {
        if (ndim < 1 || ndim > HSK_MAX_NDIM || !tensor.shape) throw std::invalid_argument("unsupported DLPack ndim or shape");
        for (int i = 0; i < ndim; ++i) {
            if (tensor.shape[i] < 0) throw std::invalid_argument("DLPack shape must be non-negative");
            shape[i] = tensor.shape[i];
        }
        if (tensor.strides) std::copy(tensor.strides, tensor.strides + ndim, strides);
        else { strides[ndim - 1] = 1; for (int i = ndim - 2; i >= 0; --i) strides[i] = strides[i + 1] * shape[i + 1]; }
    }
};

void require_device_contig_1d(const DeviceInput& a, const char* name) {
    if (a.ndim != 1) throw std::invalid_argument(std::string(name) + " must be 1-D");
    if (a.shape[0] > 1 && a.strides[0] != 1)
        throw std::invalid_argument(std::string(name) + " must be contiguous");
}

struct PreparedF64Input {
    std::unique_ptr<DeviceInput> device_in;
    nb::object host_owner;
    HskDeviceTensor staged{};
    bool has_staged = false;
    const void* host_ptr = nullptr;
    void* device_ptr = nullptr;
    int ndim = 0;
    std::int64_t shape[HSK_MAX_NDIM]{};
    std::int64_t strides[HSK_MAX_NDIM]{};
    int device_id = -1;
    HskDType dtype = HSK_F64;

    PreparedF64Input() = default;
    PreparedF64Input(const PreparedF64Input&) = delete;
    PreparedF64Input& operator=(const PreparedF64Input&) = delete;
    PreparedF64Input(PreparedF64Input&&) = delete;
    PreparedF64Input& operator=(PreparedF64Input&&) = delete;
    ~PreparedF64Input() {
        if (has_staged) hsk_cuda::release_device_tensor(&staged);
    }

    bool is_device() const { return device_in != nullptr; }

    void upload_if_host(int target_device) {
        if (is_device()) {
            device_ptr = device_in->data;
            device_id = device_in->device_id;
            return;
        }
        staged = hsk_cuda::upload_host_to_device(host_ptr, dtype, ndim, shape, strides,
                                                 target_device, nullptr, true);
        has_staged = true;
        device_ptr = staged.data;
        device_id = target_device;
    }
};

bool is_cuda_object(nb::handle object) {
    if (nb::hasattr(object, "__cuda_array_interface__")) return true;
    if (!nb::hasattr(object, "__dlpack_device__")) return false;
    try {
        const auto device = nb::cast<std::pair<int, int>>(object.attr("__dlpack_device__")());
        return device.first == 2;
    } catch (const nb::cast_error&) { return false; }
}

HskDType parse_compute_dtype(const std::string& dtype) {
    if (dtype == "float64" || dtype == "fp64") return HSK_F64;
    if (dtype == "float32" || dtype == "fp32") return HSK_F32;
    throw std::invalid_argument("compute_dtype must be 'float64'/'fp64' or 'float32'/'fp32'");
}

void load_feature_matrix(PreparedF64Input& out, nb::handle obj, const char* name,
                         HskDType compute_dtype = HSK_F64) {
    out.dtype = compute_dtype;
    if (is_cuda_object(obj)) {
        out.device_in = std::make_unique<DeviceInput>(obj, HSK_DLPACK_STREAM_DEFAULT, false);
        const auto& dev = *out.device_in;
        if (dev.dtype != compute_dtype)
            throw std::invalid_argument(std::string(name) + " device dtype must match compute_dtype");
        if (dev.ndim != 2 || dev.shape[0] < 1 || dev.shape[1] < 1)
            throw std::invalid_argument(std::string(name) + " must be a non-empty 2-D array");
        if ((dev.shape[0] > 1 && dev.strides[0] != dev.shape[1]) ||
            (dev.shape[1] > 1 && dev.strides[1] != 1))
            throw std::invalid_argument(std::string(name) + " must be C-contiguous (row-major)");
        out.ndim = 2;
        out.shape[0] = dev.shape[0]; out.shape[1] = dev.shape[1];
        out.strides[0] = dev.strides[0]; out.strides[1] = dev.strides[1];
        out.device_id = dev.device_id;
        out.device_ptr = dev.data;
        return;
    }
    if (compute_dtype == HSK_F32) {
        out.host_owner = nb::module_::import_("numpy").attr("ascontiguousarray")(obj, "dtype"_a = "float32");
        out.dtype = HSK_F32;
    }
    CpuArray arr;
    if (compute_dtype == HSK_F32) {
        if (!nb::try_cast(out.host_owner, arr)) throw std::invalid_argument("expected a CPU NumPy array");
    } else arr = cpu_f64_array(obj, out.host_owner, "C");
    if (arr.ndim() != 2 || arr.shape(0) < 1 || arr.shape(1) < 1)
        throw std::invalid_argument(std::string(name) + " must be a non-empty 2-D array");
    out.ndim = 2;
    out.shape[0] = static_cast<std::int64_t>(arr.shape(0));
    out.shape[1] = static_cast<std::int64_t>(arr.shape(1));
    out.strides[0] = static_cast<std::int64_t>(arr.stride(0));
    out.strides[1] = static_cast<std::int64_t>(arr.stride(1));
    out.host_ptr = arr.data();
}

void load_colmajor_matrix(PreparedF64Input& out, nb::handle obj, const char* name,
                          bool allow_empty_cols = false, HskDType compute_dtype = HSK_F64) {
    out.dtype = compute_dtype;
    if (is_cuda_object(obj)) {
        out.device_in = std::make_unique<DeviceInput>(obj, HSK_DLPACK_STREAM_DEFAULT, false);
        const auto& dev = *out.device_in;
        if (dev.dtype != compute_dtype)
            throw std::invalid_argument(std::string(name) + " device dtype must match compute_dtype");
        if (dev.ndim != 2 || dev.shape[0] < 1 || (!allow_empty_cols && dev.shape[1] < 1))
            throw std::invalid_argument(std::string(name) + " must be a 2-D array");
        if ((dev.shape[0] > 1 && dev.strides[0] != 1) ||
            (dev.shape[1] > 1 && dev.strides[1] != dev.shape[0]))
            throw std::invalid_argument(std::string(name) + " must be F-contiguous (column-major)");
        out.ndim = 2;
        out.shape[0] = dev.shape[0]; out.shape[1] = dev.shape[1];
        out.strides[0] = dev.strides[0]; out.strides[1] = dev.strides[1];
        out.device_id = dev.device_id;
        out.device_ptr = dev.data;
        return;
    }
    if (compute_dtype == HSK_F32) {
        out.host_owner = nb::module_::import_("numpy").attr("asfortranarray")(obj, "dtype"_a = "float32");
        out.dtype = HSK_F32;
    }
    CpuArray arr;
    if (compute_dtype == HSK_F32) {
        if (!nb::try_cast(out.host_owner, arr)) throw std::invalid_argument("expected a CPU NumPy array");
    } else arr = cpu_f64_array(obj, out.host_owner, "F");
    if (arr.ndim() != 2 || arr.shape(0) < 1 || (!allow_empty_cols && arr.shape(1) < 1))
        throw std::invalid_argument(std::string(name) + " must be a 2-D array");
    out.ndim = 2;
    out.shape[0] = static_cast<std::int64_t>(arr.shape(0));
    out.shape[1] = static_cast<std::int64_t>(arr.shape(1));
    out.strides[0] = static_cast<std::int64_t>(arr.stride(0));
    out.strides[1] = static_cast<std::int64_t>(arr.stride(1));
    out.host_ptr = arr.data();
}

void load_vector_f64(PreparedF64Input& out, nb::handle obj, const char* name) {
    if (is_cuda_object(obj)) {
        out.device_in = std::make_unique<DeviceInput>(obj, HSK_DLPACK_STREAM_DEFAULT, false);
        const auto& dev = *out.device_in;
        if (dev.dtype != HSK_F64)
            throw std::invalid_argument(std::string(name) + " device array must be float64");
        require_device_contig_1d(dev, name);
        out.ndim = 1;
        out.shape[0] = dev.shape[0];
        out.strides[0] = dev.strides[0];
        out.device_id = dev.device_id;
        out.device_ptr = dev.data;
        return;
    }
    CpuArray arr = cpu_f64_array(obj, out.host_owner, "C");
    if (arr.ndim() != 1)
        throw std::invalid_argument(std::string(name) + " must be 1-D");
    out.ndim = 1;
    out.shape[0] = static_cast<std::int64_t>(arr.shape(0));
    out.strides[0] = static_cast<std::int64_t>(arr.stride(0));
    out.host_ptr = arr.data();
}

int resolve_common_device(std::initializer_list<const PreparedF64Input*> inputs,
                          const char* msg) {
    int target = -1;
    for (const auto* in : inputs) {
        if (!in || !in->is_device()) continue;
        if (target < 0) target = in->device_id;
        else if (target != in->device_id) throw std::invalid_argument(msg);
    }
    return target >= 0 ? target : hsk_cuda::cuda_current_device();
}


nb::object np_f64(const std::vector<double>& values, const std::vector<std::int64_t>& shape) {
    nb::module_ np = nb::module_::import_("numpy");
    nb::object result = np.attr("empty")(shape, "dtype"_a = "float64", "order"_a = "F");
    auto arr = nb::cast<nb::ndarray<double, nb::device::cpu>>(result);
    if (!values.empty()) std::memcpy(arr.data(), values.data(), values.size() * sizeof(double));
    return result;
}

void update_coo(GpuSketch& sketch, nb::handle rows, nb::handle cols, nb::handle values, double scale) {
    if (is_cuda_object(rows) || is_cuda_object(cols) || is_cuda_object(values)) {
        DeviceInput r(rows, HSK_DLPACK_STREAM_DEFAULT, false);
        DeviceInput c(cols, HSK_DLPACK_STREAM_DEFAULT, false);
        DeviceInput v(values, HSK_DLPACK_STREAM_DEFAULT, false);
        require_device_contig_1d(r, "rows");
        require_device_contig_1d(c, "cols");
        require_device_contig_1d(v, "vals");
        if (r.device_id != c.device_id || r.device_id != v.device_id ||
            r.shape[0] != c.shape[0] || r.shape[0] != v.shape[0])
            throw std::invalid_argument("rows/cols/vals must be 1-D arrays of equal length on the same device");
        if (r.dtype != c.dtype)
            throw std::invalid_argument("rows and cols must share an index dtype");
        if ((r.dtype != HSK_I32 && r.dtype != HSK_I64) || (v.dtype != HSK_F32 && v.dtype != HSK_F64))
            throw std::invalid_argument("COO requires int32/int64 indices and float32/float64 values");
        nb::gil_scoped_release release;
        hsk_cuda::sketch_update_coo_device(sketch.handle, r.data, c.data, v.data,
            static_cast<std::size_t>(v.shape[0]), scalar_type_of(r.dtype),
            scalar_type_of(v.dtype), scale, nullptr, false);
        return;
    }
    nb::object row_owner, col_owner, val_owner;
    HskDType rt = HSK_I64, ct = HSK_I64, vt = HSK_F64;
    CpuArray r = cpu_index_array(rows, row_owner, rt);
    CpuArray c = cpu_index_array(cols, col_owner, ct);
    CpuArray v = cpu_value_array(values, val_owner, vt);
    if (r.ndim() != 1 || c.ndim() != 1 || v.ndim() != 1 || r.shape(0) != c.shape(0) || r.shape(0) != v.shape(0))
        throw std::invalid_argument("rows/cols/vals must be 1-D arrays of equal length");
    if (rt != ct)
        throw std::invalid_argument("rows and cols must share an index dtype");
    nb::gil_scoped_release release;
    hsk_cuda::sketch_update_coo_host(sketch.handle, r.data(), c.data(), v.data(),
        static_cast<std::size_t>(v.shape(0)), scalar_type_of(rt), scalar_type_of(vt), scale, nullptr);
}

void update_csr(GpuSketch& sketch, nb::handle indptr, nb::handle indices, nb::handle values, double scale) {
    if (is_cuda_object(indptr) || is_cuda_object(indices) || is_cuda_object(values)) {
        DeviceInput p(indptr, HSK_DLPACK_STREAM_DEFAULT, false);
        DeviceInput i(indices, HSK_DLPACK_STREAM_DEFAULT, false);
        DeviceInput v(values, HSK_DLPACK_STREAM_DEFAULT, false);
        require_device_contig_1d(p, "indptr");
        require_device_contig_1d(i, "indices");
        require_device_contig_1d(v, "data");
        if (p.device_id != i.device_id || p.device_id != v.device_id)
            throw std::invalid_argument("device CSR arrays must reside on the same device");
        if (p.shape[0] != hsk_cuda::sketch_m(sketch.handle) + 1)
            throw std::invalid_argument("CSR indptr length must equal m + 1");
        if (i.shape[0] != v.shape[0])
            throw std::invalid_argument("CSR indices and data must have equal length");
        if (p.dtype != i.dtype)
            throw std::invalid_argument("indptr and indices must share an index dtype");
        if ((p.dtype != HSK_I32 && p.dtype != HSK_I64) || (v.dtype != HSK_F32 && v.dtype != HSK_F64))
            throw std::invalid_argument("CSR requires int32/int64 indices and float32/float64 values");
        nb::gil_scoped_release release;
        hsk_cuda::sketch_update_csr_device(sketch.handle, p.data, i.data, v.data,
            static_cast<std::size_t>(v.shape[0]), hsk_cuda::sketch_m(sketch.handle), 0,
            scalar_type_of(p.dtype), scalar_type_of(v.dtype), scale, nullptr, false);
        return;
    }
    nb::object p_owner, i_owner, v_owner;
    HskDType pt = HSK_I64, it = HSK_I64, vt = HSK_F64;
    CpuArray p = cpu_index_array(indptr, p_owner, pt);
    CpuArray i = cpu_index_array(indices, i_owner, it);
    CpuArray v = cpu_value_array(values, v_owner, vt);
    if (p.ndim() != 1 || i.ndim() != 1 || v.ndim() != 1)
        throw std::invalid_argument("CSR arrays must be 1-D");
    if (p.shape(0) != hsk_cuda::sketch_m(sketch.handle) + 1)
        throw std::invalid_argument("CSR indptr length must equal m + 1");
    if (i.shape(0) != v.shape(0))
        throw std::invalid_argument("CSR indices and data must have equal length");
    if (pt != it)
        throw std::invalid_argument("indptr and indices must share an index dtype");
    nb::gil_scoped_release release;
    hsk_cuda::sketch_update_csr_host(sketch.handle, p.data(), i.data(), v.data(),
        hsk_cuda::sketch_m(sketch.handle), static_cast<std::size_t>(v.shape(0)),
        scalar_type_of(pt), scalar_type_of(vt), scale, nullptr);
}

void update_dense(GpuSketch& sketch, nb::handle data, std::int64_t row_offset,
                  std::int64_t col_offset, double scale) {
    if (is_cuda_object(data)) {
        DeviceInput input(data, HSK_DLPACK_STREAM_DEFAULT, false);
        if (input.ndim != 2)
            throw std::invalid_argument("update_dense_block: expected a 2-D array");
        if (input.dtype != HSK_F32 && input.dtype != HSK_F64)
            throw std::invalid_argument("update_dense_block: dtype must be float32 or float64");
        if (input.strides[0] < 0 || input.strides[1] < 0)
            throw std::invalid_argument("update_dense_block: device array strides must be non-negative");
        nb::gil_scoped_release release;
        hsk_cuda::sketch_update_dense_device(sketch.handle, input.data, scalar_type_of(input.dtype),
            input.shape[0], input.shape[1], input.strides[0], input.strides[1],
            row_offset, col_offset, scale, nullptr);
        return;
    }
    nb::object owner;
    HskDType vt = HSK_F64;
    CpuArray array = cpu_value_array(data, owner, vt);
    if (array.ndim() != 2) throw std::invalid_argument("update_dense_block: expected a 2-D array");
    nb::gil_scoped_release release;
    hsk_cuda::sketch_update_dense_host(sketch.handle, array.data(), scalar_type_of(vt),
        static_cast<std::int64_t>(array.shape(0)), static_cast<std::int64_t>(array.shape(1)),
        static_cast<std::int64_t>(array.stride(0)), static_cast<std::int64_t>(array.stride(1)),
        row_offset, col_offset, scale, nullptr);
}

std::vector<std::uint8_t> sketch_bytes(const GpuSketch& sketch) {
    nb::gil_scoped_release release;
    return hsk_cuda::sketch_serialize(sketch.handle, nullptr);
}

nb::object tensor_to_numpy(DeviceTensor& tensor) {
    std::vector<std::int64_t> shape(tensor.tensor->shape, tensor.tensor->shape + tensor.tensor->ndim);
    const std::size_t bytes = tensor_numel(*tensor.tensor) * hsk_dtype_size(tensor.tensor->dtype);
    std::vector<std::uint8_t> host(bytes);
    if (bytes) {
        nb::gil_scoped_release release;
        hsk_cuda::copy_device_tensor_to_host(tensor.tensor.get(), host.data(), bytes, nullptr);
    }
    const char* dtype = tensor.tensor->dtype == HSK_F64 ? "float64" :
                        tensor.tensor->dtype == HSK_F32 ? "float32" :
                        tensor.tensor->dtype == HSK_I32 ? "int32" : "int64";
    bool fortran_contiguous = true, c_contiguous = true;
    std::int64_t expected_f = 1, expected_c = 1;
    for (int i = 0; i < tensor.tensor->ndim; ++i) {
        if (shape[i] > 1 && tensor.tensor->strides[i] != expected_f) fortran_contiguous = false;
        if (shape[i] > 1 && tensor.tensor->strides[tensor.tensor->ndim - 1 - i] != expected_c) c_contiguous = false;
        expected_f *= shape[i];
        expected_c *= shape[tensor.tensor->ndim - 1 - i];
    }
    const char* order = fortran_contiguous ? "F" : "C";
    nb::object result = nb::module_::import_("numpy").attr("empty")(shape,
        "dtype"_a = dtype,
        "order"_a = order);
    auto array = nb::cast<nb::ndarray<nb::ro, nb::device::cpu>>(result);
    if (bytes && (fortran_contiguous || c_contiguous)) {
        std::memcpy(const_cast<void*>(array.data()), host.data(), bytes);
    } else if (bytes) {
        const std::size_t itemsize = hsk_dtype_size(tensor.tensor->dtype);
        std::vector<std::int64_t> index(static_cast<std::size_t>(tensor.tensor->ndim), 0);
        auto* target = static_cast<std::uint8_t*>(const_cast<void*>(array.data()));
        for (std::size_t linear = 0; linear < tensor_numel(*tensor.tensor); ++linear) {
            std::size_t source_offset = 0, target_offset = 0;
            for (int axis = 0; axis < tensor.tensor->ndim; ++axis) {
                source_offset += static_cast<std::size_t>(index[axis] * tensor.tensor->strides[axis]);
                target_offset += static_cast<std::size_t>(index[axis] * array.stride(axis));
            }
            std::memcpy(target + target_offset * itemsize, host.data() + source_offset * itemsize, itemsize);
            for (int axis = tensor.tensor->ndim - 1; axis >= 0; --axis) {
                if (++index[axis] < shape[axis]) break;
                index[axis] = 0;
            }
        }
    }
    return result;
}

nb::object emit_tensor(std::unique_ptr<DeviceTensor>& tensor, bool return_device) {
    if (return_device) return nb::cast(std::move(tensor));
    return tensor_to_numpy(*tensor);
}

nb::dict cai_view_f64(const double* ptr, std::int64_t rows, std::int64_t cols) {
    // Fortran-ordered read-only device view (legacy CUDA Array Interface v3 parity).
    nb::dict d;
    d["shape"] = nb::make_tuple(rows, cols);
    d["typestr"] = "<f8";
    d["data"] = nb::make_tuple(reinterpret_cast<std::uintptr_t>(ptr), true);
    d["strides"] = nb::make_tuple(static_cast<std::int64_t>(8), static_cast<std::int64_t>(8) * rows);
    d["version"] = 3;
    return d;
}

nb::dict inspect_bytes_dict(nb::handle b) {
    BufView view(b);
    hsk_cuda::SketchBlobInfo info;
    { nb::gil_scoped_release release; info = hsk_cuda::sketch_inspect_bytes(view.data(), view.size()); }
    nb::dict result;
    result["version"] = info.version;
    result["sketch_family"] = info.family == hsk_cuda::SketchFamily::PureSparseStack ? "sparsestack" : "hybrid";
    result["m"] = info.m; result["n"] = info.n; result["rank"] = info.rank;
    result["oversample"] = info.oversample; result["sketch_rank"] = info.l; result["core_size"] = info.s;
    result["core_factor"] = info.core_factor; result["c_factor"] = info.c_factor;
    result["zeta_omega"] = info.zeta_omega; result["zeta_psi"] = info.zeta_psi;
    result["seed"] = info.seed; result["checksum"] = info.checksum;
    result["blob_size"] = info.blob_bytes;
    result["blob_bytes"] = info.blob_bytes;
    return result;
}

nb::tuple finalize_with_diagnostics(GpuSketch& sketch, int k, nb::object rcond,
                                    bool return_device) {
    double rc = -1.0;
    if (!rcond.is_none()) {
        rc = nb::cast<double>(rcond);
        if (!std::isfinite(rc) || rc < 0.0)
            throw std::invalid_argument("finalize: rcond must be finite and >= 0");
    }
    hsk_cuda::SketchFinalizeResult result;
    {
        nb::gil_scoped_release release;
        result = hsk_cuda::sketch_finalize(sketch.handle, k, nullptr, return_device, rc);
    }
    auto du = std::make_unique<DeviceTensor>(result.svd.U);
    auto ds = std::make_unique<DeviceTensor>(result.svd.S);
    auto dv = std::make_unique<DeviceTensor>(result.svd.V);
    return nb::make_tuple(emit_tensor(du, return_device), emit_tensor(ds, return_device),
                          emit_tensor(dv, return_device), result.residual_frob, result.cond_pq,
                          result.eff_rcond, result.eff_rank);
}

nb::tuple finalize(GpuSketch& sketch, int k, nb::object rcond, bool return_device) {
    nb::tuple diagnostics = finalize_with_diagnostics(sketch, k, rcond, return_device);
    return nb::make_tuple(diagnostics[0], diagnostics[1], diagnostics[2]);
}

// Host copy of an optional warm-start basis (n x r) for the Block Krylov solvers.
struct SeedBasis {
    nb::object owner;
    const double* data = nullptr;
    int cols = 0;
    SeedBasis(nb::handle obj, int n) {
        if (obj.is_none()) return;
        const CpuArray arr = cpu_f64_array(obj, owner, "F");
        if (arr.ndim() != 2 || static_cast<std::int64_t>(arr.shape(0)) != n || arr.shape(1) > arr.shape(0))
            throw std::invalid_argument("seed_v must have n rows and at most n columns");
        data = static_cast<const double*>(arr.data());
        cols = static_cast<int>(arr.shape(1));
        for (std::size_t i = 0; i < arr.size(); ++i)
            if (!std::isfinite(data[i])) throw std::invalid_argument("seed_v has non-finite values");
    }
};

int kernel_code(const std::string& kernel) {
    if (kernel == "rbf") return 0;
    if (kernel == "linear") return 1;
    if (kernel == "cosine") return 2;
    throw std::invalid_argument("kernel must be 'rbf', 'linear', or 'cosine'");
}

nb::tuple nystrom_fit_binding(nb::handle x_obj, const std::string& kernel, double gamma,
                              int rank, int oversample, int power_iters, double shift_eps,
                              std::uint64_t seed, int k_tile, bool return_device,
                              const std::string& compute_dtype_name = "float64") {
    const int kt = kernel_code(kernel);
    if (power_iters < 0 || !std::isfinite(shift_eps) || shift_eps < 0.0)
        throw std::invalid_argument("implicit_nystrom_fit: power_iters >= 0 and finite shift_eps >= 0 required");
    const HskDType compute_dtype = parse_compute_dtype(compute_dtype_name);
    PreparedF64Input x;
    load_feature_matrix(x, x_obj, "X", compute_dtype);
    const int target_device = resolve_common_device({&x}, "nystrom_fit: inputs must reside on the same device");
    x.upload_if_host(target_device);
    HskNystromFactorsDevice result;
    {
        nb::gil_scoped_release release;
        result = hsk_cuda::nystrom_fit(x.device_ptr, static_cast<int>(x.shape[0]),
            static_cast<int>(x.shape[1]), rank, gamma, oversample, power_iters,
            shift_eps, seed, k_tile, kt, nullptr, target_device, compute_dtype);
    }
    auto du = std::make_unique<DeviceTensor>(result.U);
    auto dl = std::make_unique<DeviceTensor>(result.Lambda);
    return nb::make_tuple(emit_tensor(du, return_device), emit_tensor(dl, return_device),
                          result.shift_used);
}

nb::tuple nystrom_pcg_binding(nb::handle x_obj, const std::string& kernel, double gamma, double lam,
                              nb::handle b_obj, nb::object u_obj, nb::object lambda_obj,
                              double tol, int max_iters, int k_tile, bool batched, bool return_device,
                              nb::object x0_obj, nb::object z_obj) {
    const int kt = kernel_code(kernel);
    PreparedF64Input x, b, u, lambda, x0, z;
    load_feature_matrix(x, x_obj, "X");
    const std::int64_t n = x.shape[0];
    load_colmajor_matrix(b, b_obj, "B");
    if (b.shape[0] != n || b.shape[1] < 1)
        throw std::invalid_argument("nystrom_pcg: B must be n x num_rhs");
    const bool has_u = !u_obj.is_none();
    if (has_u) {
        if (lambda_obj.is_none())
            throw std::invalid_argument("Lambda is required when U is provided");
        load_colmajor_matrix(u, u_obj, "U", /*allow_empty_cols=*/true);
        load_vector_f64(lambda, lambda_obj, "Lambda");
        if (u.shape[0] != n || lambda.shape[0] != u.shape[1])
            throw std::invalid_argument("nystrom_pcg: factors do not match X");
    }
    const bool has_x0 = !x0_obj.is_none(), has_z = !z_obj.is_none();
    if (has_x0) {
        load_colmajor_matrix(x0, x0_obj, "x0");
        if (x0.shape[0] != n || x0.shape[1] != b.shape[1])
            throw std::invalid_argument("nystrom_pcg: x0 must have the shape of B");
    }
    if (has_z) {
        load_colmajor_matrix(z, z_obj, "Z");
        if (z.shape[0] != n || z.shape[1] > n)
            throw std::invalid_argument("nystrom_pcg: Z must have n rows and at most n columns");
    }
    const int target_device = resolve_common_device(
        {&x, &b, has_u ? &u : nullptr, has_u ? &lambda : nullptr, has_x0 ? &x0 : nullptr, has_z ? &z : nullptr},
        "nystrom_pcg: inputs must reside on the same device");
    x.upload_if_host(target_device);
    b.upload_if_host(target_device);
    if (has_x0) x0.upload_if_host(target_device);
    if (has_z) z.upload_if_host(target_device);
    const void* x0_ptr = has_x0 ? x0.device_ptr : nullptr;
    const void* z_ptr = has_z ? z.device_ptr : nullptr;
    const int z_cols = has_z ? static_cast<int>(z.shape[1]) : 0;
    HskNystromFactorsDevice factors{};
    const HskNystromFactorsDevice* factors_ptr = nullptr;
    if (has_u) {
        u.upload_if_host(target_device);
        lambda.upload_if_host(target_device);
        factors.U.data = u.device_ptr; factors.U.ndim = 2; factors.U.dtype = HSK_F64;
        factors.U.device_type = HSK_DEVICE_CUDA; factors.U.device_id = target_device;
        factors.U.shape[0] = u.shape[0]; factors.U.shape[1] = u.shape[1];
        factors.U.strides[0] = u.strides[0]; factors.U.strides[1] = u.strides[1];
        factors.Lambda.data = lambda.device_ptr; factors.Lambda.ndim = 1; factors.Lambda.dtype = HSK_F64;
        factors.Lambda.device_type = HSK_DEVICE_CUDA; factors.Lambda.device_id = target_device;
        factors.Lambda.shape[0] = lambda.shape[0]; factors.Lambda.strides[0] = lambda.strides[0];
        factors.n = n; factors.k = u.shape[1];
        factors_ptr = &factors;
    }
    hsk_cuda::PcgAdapterResult result;
    {
        nb::gil_scoped_release release;
        result = batched
            ? hsk_cuda::nystrom_pcg_batched(x.device_ptr, static_cast<int>(n),
                  static_cast<int>(x.shape[1]), b.device_ptr, static_cast<int>(b.shape[1]),
                  gamma, lam, factors_ptr, tol, max_iters, k_tile, kt, nullptr, target_device,
                  x0_ptr, z_ptr, z_cols)
            : hsk_cuda::nystrom_pcg(x.device_ptr, static_cast<int>(n),
                  static_cast<int>(x.shape[1]), b.device_ptr, static_cast<int>(b.shape[1]),
                  gamma, lam, factors_ptr, tol, max_iters, k_tile, kt, nullptr, target_device,
                  x0_ptr, z_ptr, z_cols);
    }
    auto da = std::make_unique<DeviceTensor>(result.result.Alpha);
    return nb::make_tuple(emit_tensor(da, return_device), result.result.iters,
                          result.result.rel_residual, result.col_iters, result.col_rel,
                          result.result.pcg_status, result.status);
}

nb::object kernel_matmul_binding(nb::handle xa_obj, nb::handle omega_obj, nb::object xb_obj,
                                 const std::string& kernel, double gamma, int k_tile, bool return_device,
                                 const std::string& compute_dtype_name = "float64") {
    const int kt = kernel_code(kernel);
    const HskDType compute_dtype = parse_compute_dtype(compute_dtype_name);
    PreparedF64Input xa, xb, omega;
    load_feature_matrix(xa, xa_obj, "X_A", compute_dtype);
    const bool has_xb = !xb_obj.is_none();
    if (has_xb) load_feature_matrix(xb, xb_obj, "X_B", compute_dtype);
    const PreparedF64Input& xb_ref = has_xb ? xb : xa;
    if (xb_ref.shape[1] != xa.shape[1])
        throw std::invalid_argument("kernel_matmul: feature dims differ");
    load_colmajor_matrix(omega, omega_obj, "Omega", false, compute_dtype);
    if (omega.shape[0] != xb_ref.shape[0])
        throw std::invalid_argument("kernel_matmul: Omega rows must equal X_B rows");
    const int target_device = resolve_common_device(
        has_xb ? std::initializer_list<const PreparedF64Input*>{&xa, &xb, &omega}
               : std::initializer_list<const PreparedF64Input*>{&xa, &omega},
        "kernel_matmul: inputs must reside on the same device");
    xa.upload_if_host(target_device);
    if (has_xb) xb.upload_if_host(target_device);
    omega.upload_if_host(target_device);
    const void* xb_ptr = has_xb ? xb.device_ptr : nullptr;  // nullptr triggers symmetric half-work path
    HskDeviceTensor result;
    {
        nb::gil_scoped_release release;
        result = hsk_cuda::kernel_matmul(xa.device_ptr, static_cast<int>(xa.shape[0]),
            xb_ptr, static_cast<int>(xb_ref.shape[0]), static_cast<int>(xa.shape[1]),
            kt, gamma, omega.device_ptr, static_cast<int>(omega.shape[1]),
            nullptr, k_tile, target_device, compute_dtype);
    }
    auto dy = std::make_unique<DeviceTensor>(result);
    return emit_tensor(dy, return_device);
}

nb::tuple rbf_vjp_binding(nb::handle xa_obj, nb::handle omega_obj, nb::handle h_obj,
                          nb::object xb_obj, double gamma, int k_tile,
                          const std::string& compute_dtype_name, bool return_device) {
    const HskDType dtype = parse_compute_dtype(compute_dtype_name);
    PreparedF64Input xa, xb, omega, h;
    load_feature_matrix(xa, xa_obj, "X_A", dtype);
    const bool has_xb = !xb_obj.is_none();
    if (has_xb) load_feature_matrix(xb, xb_obj, "X_B", dtype);
    const PreparedF64Input& xb_ref = has_xb ? xb : xa;
    if (xb_ref.shape[1] != xa.shape[1])
        throw std::invalid_argument("rbf_vjp: feature dims differ");
    load_colmajor_matrix(omega, omega_obj, "Omega", false, dtype);
    load_colmajor_matrix(h, h_obj, "H", false, dtype);
    if (omega.shape[0] != xb_ref.shape[0] || h.shape[0] != xa.shape[0] || h.shape[1] != omega.shape[1])
        throw std::invalid_argument("rbf_vjp: Omega/H shapes do not match X_A/X_B");
    const int device = resolve_common_device(has_xb
        ? std::initializer_list<const PreparedF64Input*>{&xa, &xb, &omega, &h}
        : std::initializer_list<const PreparedF64Input*>{&xa, &omega, &h},
        "rbf_vjp: inputs must reside on the same device");
    xa.upload_if_host(device); if (has_xb) xb.upload_if_host(device);
    omega.upload_if_host(device); h.upload_if_host(device);
    hsk_cuda::RbfVjpResultDevice result;
    {
        nb::gil_scoped_release release;
        result = hsk_cuda::rbf_vjp(xa.device_ptr, static_cast<int>(xa.shape[0]),
            has_xb ? xb.device_ptr : nullptr, static_cast<int>(xb_ref.shape[0]), static_cast<int>(xa.shape[1]),
            gamma, omega.device_ptr, static_cast<int>(omega.shape[1]), h.device_ptr,
            nullptr, k_tile, device, dtype);
    }
    auto da = std::make_unique<DeviceTensor>(result.d_XA);
    auto db = std::make_unique<DeviceTensor>(result.d_XB);
    auto dom = std::make_unique<DeviceTensor>(result.d_Omega);
    return nb::make_tuple(emit_tensor(da, return_device), has_xb ? emit_tensor(db, return_device) : nb::none(),
                          emit_tensor(dom, return_device), result.d_gamma);
}

}  // namespace

NB_MODULE(hsk_cuda, mod) {
    mod.doc() = "CUDA engine for hsk-sdk";
    register_exception_translators();
    mod.def("device_count", [] { nb::gil_scoped_release release; return hsk_cuda::cuda_device_count(); });
    mod.def("inspect_bytes", &inspect_bytes_dict, "buf"_a);

    nb::class_<hsk_cuda_py::GpuSketch>(mod, "GpuStreamingSketch")
        .def(nb::init<int, int, int, int, double, double, std::uint64_t, const std::string&, int, int>(),
             "m"_a, "n"_a, "rank"_a, "oversample"_a = 10, "core_factor"_a = 4.0,
             "c_factor"_a = 8.0, "seed"_a = 0xC0FFEEULL, "sketch_family"_a = "hybrid",
             "zeta_omega"_a = 4, "zeta_psi"_a = 4)
        .def_prop_ro("m", [](const GpuSketch& s) { return hsk_cuda::sketch_m(s.handle); })
        .def_prop_ro("n", [](const GpuSketch& s) { return hsk_cuda::sketch_n(s.handle); })
        .def_prop_ro("rank", [](const GpuSketch& s) { return hsk_cuda::sketch_rank(s.handle); })
        .def_prop_ro("oversample", [](const GpuSketch& s) { return hsk_cuda::sketch_oversample(s.handle); })
        .def_prop_ro("core_factor", [](const GpuSketch& s) { return hsk_cuda::sketch_core_factor(s.handle); })
        .def_prop_ro("c_factor", [](const GpuSketch& s) { return hsk_cuda::sketch_c_factor(s.handle); })
        .def_prop_ro("seed", [](const GpuSketch& s) { return hsk_cuda::sketch_seed(s.handle); })
        .def_prop_ro("sketch_rank", [](const GpuSketch& s) { return hsk_cuda::sketch_l(s.handle); })
        .def_prop_ro("core_size", [](const GpuSketch& s) { return hsk_cuda::sketch_s(s.handle); })
        .def_prop_ro("sketch_family", [](const GpuSketch& s) { return hsk_cuda::sketch_family(s.handle) == hsk_cuda::SketchFamily::PureSparseStack ? "sparsestack" : "hybrid"; })
        .def_prop_ro("zeta_omega", [](const GpuSketch& s) { return hsk_cuda::sketch_zeta_omega(s.handle); })
        .def_prop_ro("zeta_psi", [](const GpuSketch& s) { return hsk_cuda::sketch_zeta_psi(s.handle); })
        .def_prop_ro("blob_size", [](const GpuSketch& s) { return hsk_cuda::sketch_blob_size(s.handle); })
        .def_prop_ro("yt", [](const GpuSketch& s) { std::vector<double> data; { nb::gil_scoped_release release; data = hsk_cuda::sketch_copy_state(s.handle, true, nullptr); } return np_f64(data, {hsk_cuda::sketch_l(s.handle), hsk_cuda::sketch_m(s.handle)}); })
        .def_prop_ro("w", [](const GpuSketch& s) { std::vector<double> data; { nb::gil_scoped_release release; data = hsk_cuda::sketch_copy_state(s.handle, false, nullptr); } return np_f64(data, {hsk_cuda::sketch_s(s.handle), hsk_cuda::sketch_n(s.handle)}); })
        .def_prop_ro("yt_cuda_array_interface", [](const GpuSketch& s) { return cai_view_f64(hsk_cuda::sketch_d_yt(s.handle), hsk_cuda::sketch_l(s.handle), hsk_cuda::sketch_m(s.handle)); })
        .def_prop_ro("w_cuda_array_interface", [](const GpuSketch& s) { return cai_view_f64(hsk_cuda::sketch_d_w(s.handle), hsk_cuda::sketch_s(s.handle), hsk_cuda::sketch_n(s.handle)); })
        .def("clear", [](GpuSketch& s) { nb::gil_scoped_release release; hsk_cuda::sketch_clear(s.handle, nullptr); })
        .def("update_coo", &update_coo, "rows"_a, "cols"_a, "vals"_a, "scale"_a = 1.0)
        .def("update_csr", &update_csr, "indptr"_a, "indices"_a, "data"_a, "scale"_a = 1.0)
        .def("update_dense", [](GpuSketch& s, nb::handle a, double scale) { update_dense(s, a, 0, 0, scale); }, "D"_a, "scale"_a = 1.0)
        .def("update_dense_block", &update_dense, "D"_a, "row_offset"_a = 0, "col_offset"_a = 0, "scale"_a = 1.0)
        .def("merge", [](GpuSketch& s, const GpuSketch& o) { nb::gil_scoped_release release; hsk_cuda::sketch_merge(s.handle, o.handle, nullptr); }, "other"_a)
        .def("serialize", [](const GpuSketch& s) { const auto bytes = sketch_bytes(s); return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size()); })
        .def("load_bytes", [](GpuSketch& s, nb::handle b) { BufView v(b); nb::gil_scoped_release release; hsk_cuda::sketch_load_bytes(s.handle, v.data(), v.size(), nullptr); }, "buf"_a)
        .def("merge_bytes", [](GpuSketch& s, nb::handle b) { BufView v(b); nb::gil_scoped_release release; hsk_cuda::sketch_merge_bytes(s.handle, v.data(), v.size(), nullptr); }, "buf"_a)
        .def("finalize_with_diagnostics", &finalize_with_diagnostics,
             "k"_a, "rcond"_a = nb::none(), "return_device"_a = false)
        .def("finalize", &finalize, "k"_a, "rcond"_a = nb::none(), "return_device"_a = false)
        .def_static("deserialize", [](nb::handle b) {
            BufView v(b);
            hsk_cuda::GpuStreamingSketchHandle* h = nullptr;
            { nb::gil_scoped_release release; h = hsk_cuda::sketch_from_bytes(v.data(), v.size()); }
            return std::make_unique<GpuSketch>(h);
        }, "buf"_a)
        .def_static("inspect_bytes", &inspect_bytes_dict, "buf"_a)
        ;

    nb::class_<hsk_cuda_py::DeviceTensor>(mod, "DeviceTensor")
        .def_prop_ro("shape", [](const DeviceTensor& t) {
            PyObject* raw = PyTuple_New(t.tensor->ndim);
            if (!raw) throw nb::python_error();
            for (int i = 0; i < t.tensor->ndim; ++i)
                PyTuple_SET_ITEM(raw, i, PyLong_FromLongLong(t.tensor->shape[i]));
            return nb::steal<nb::tuple>(raw);
        })
        .def_prop_ro("dtype", [](const DeviceTensor& t) {
            return t.tensor->dtype == HSK_F64 ? "float64" : t.tensor->dtype == HSK_F32 ? "float32" : t.tensor->dtype == HSK_I32 ? "int32" : "int64";
        })
        .def_prop_ro("device_id", [](const DeviceTensor& t) { return t.tensor->device_id; })
        .def("__dlpack_device__", [](const DeviceTensor& t) { return std::make_pair(2, t.tensor->device_id); })
        .def("__dlpack__", &tensor_dlpack, "stream"_a = nb::none(), "max_version"_a = nb::none(),
             "dl_device"_a = nb::none(), "copy"_a = nb::none())
        .def("to_numpy", &tensor_to_numpy)
        .def_prop_ro("__cuda_array_interface__", [](const DeviceTensor& t) {
            nb::dict result;
            result["version"] = 3;
            PyObject* shape_raw = PyTuple_New(t.tensor->ndim);
            PyObject* strides_raw = PyTuple_New(t.tensor->ndim);
            if (!shape_raw || !strides_raw) { Py_XDECREF(shape_raw); Py_XDECREF(strides_raw); throw nb::python_error(); }
            const std::size_t itemsize = hsk_dtype_size(t.tensor->dtype);
            for (int i = 0; i < t.tensor->ndim; ++i) {
                PyTuple_SET_ITEM(shape_raw, i, PyLong_FromLongLong(t.tensor->shape[i]));
                PyTuple_SET_ITEM(strides_raw, i, PyLong_FromLongLong(t.tensor->strides[i] * static_cast<std::int64_t>(itemsize)));
            }
            result["data"] = nb::make_tuple(reinterpret_cast<std::uintptr_t>(t.tensor->data), t.tensor->read_only);
            result["typestr"] = t.tensor->dtype == HSK_F64 ? "<f8" : t.tensor->dtype == HSK_F32 ? "<f4" : t.tensor->dtype == HSK_I32 ? "<i4" : "<i8";
            result["shape"] = nb::steal<nb::tuple>(shape_raw);
            result["strides"] = nb::steal<nb::tuple>(strides_raw);
            hsk_cuda::wait_for_device_tensor(t.tensor.get(),
                reinterpret_cast<void*>(static_cast<std::uintptr_t>(HSK_DLPACK_STREAM_DEFAULT)));
            result["stream"] = HSK_DLPACK_STREAM_DEFAULT;
            return result;
        });

    mod.def("pipelined_block_krylov_stream", [](int m, int n, int tile_rows, nb::callable fill,
            int rank, int oversample, int power_iters, const std::string& method,
            std::uint64_t seed, bool compute_u, bool return_device, nb::object seed_v) {
        const SeedBasis start(seed_v, n);
        if (method != "krylov" && method != "subspace") throw std::invalid_argument("method must be 'krylov' or 'subspace'");
        const bool use_krylov = (method == "krylov");
        hsk_cuda::DenseTileCallback callback = [fill = std::move(fill), n](int tile, int row, int rows, double* dst) {
            nb::gil_scoped_acquire acquire;
            nb::object result = fill(tile, row, rows);
            nb::object owner = nb::module_::import_("numpy").attr("ascontiguousarray")(result, "dtype"_a = "float64");
            auto array = nb::cast<nb::ndarray<double, nb::device::cpu>>(owner);
            if (array.ndim() != 2 || array.shape(0) != rows || array.shape(1) != n)
                throw std::invalid_argument("fill callback returned a tile of the wrong shape");
            const auto* source = array.data();
            for (std::size_t i = 0; i < static_cast<std::size_t>(rows) * static_cast<std::size_t>(n); ++i)
                if (!std::isfinite(source[i])) throw std::invalid_argument("fill callback: non-finite values");
            std::memcpy(dst, source, sizeof(double) * static_cast<std::size_t>(rows) * static_cast<std::size_t>(n));
        };
        HskSvdResultDevice result;
        { nb::gil_scoped_release release; result = hsk_cuda::pipelined_block_krylov_stream(m, n, tile_rows, callback, rank, oversample, power_iters, seed, compute_u, nullptr, use_krylov,
            start.data, start.cols); }
        auto du = std::make_unique<DeviceTensor>(result.U);
        auto ds = std::make_unique<DeviceTensor>(result.S);
        auto dv = std::make_unique<DeviceTensor>(result.V);
        nb::object u = compute_u ? emit_tensor(du, return_device) : nb::none();
        return nb::make_tuple(u, emit_tensor(ds, return_device), emit_tensor(dv, return_device));
    }, "m"_a, "n"_a, "tile_rows"_a, "fill"_a, "rank"_a, "oversample"_a = 10,
       "power_iters"_a = 2, "method"_a = "krylov", "seed"_a = 42,
       "compute_u"_a = true, "return_device"_a = false, "seed_v"_a = nb::none());
    mod.def("pipelined_block_krylov_csr", [](int m, int n, nb::handle indptr, nb::handle indices,
            nb::handle values, int rank, int oversample, int power_iters,
            const std::string& method, std::uint64_t seed, bool compute_u, int tile_rows,
            nb::object col_mean, bool return_device, nb::object seed_v) {
        if (m < 1 || n < 1) throw std::invalid_argument("CSR dimensions must be positive");
        if (method != "krylov" && method != "subspace")
            throw std::invalid_argument("method must be 'krylov' or 'subspace'");
        nb::module_ np = nb::module_::import_("numpy");
        nb::object ip_owner = np.attr("ascontiguousarray")(indptr, "dtype"_a = "int64");
        nb::object ix_owner = np.attr("ascontiguousarray")(indices, "dtype"_a = "int64");
        nb::object val_owner = np.attr("ascontiguousarray")(values, "dtype"_a = "float64");
        auto ip = nb::cast<nb::ndarray<std::int64_t, nb::device::cpu>>(ip_owner);
        auto ix = nb::cast<nb::ndarray<std::int64_t, nb::device::cpu>>(ix_owner);
        auto val = nb::cast<nb::ndarray<double, nb::device::cpu>>(val_owner);
        if (ip.ndim() != 1 || ip.shape(0) != static_cast<std::size_t>(m + 1) ||
            ix.ndim() != 1 || val.ndim() != 1)
            throw std::invalid_argument("CSR arrays must be 1-D with indptr length m + 1");
        const std::int64_t* ip_src = ip.data();
        if (ip_src[0] != 0) throw std::invalid_argument("CSR indptr must start at zero");
        for (int r = 0; r < m; ++r) {
            if (ip_src[r + 1] < ip_src[r])
                throw std::invalid_argument("CSR indptr must be monotonic");
            if (ip_src[r + 1] > std::numeric_limits<std::int32_t>::max())
                throw std::overflow_error("CSR indptr exceeds int32 native staging capacity");
        }
        const std::int64_t nnz64 = ip_src[m];
        if (nnz64 < 0 || nnz64 > static_cast<std::int64_t>(ix.shape(0)) ||
            nnz64 > static_cast<std::int64_t>(val.shape(0)) ||
            nnz64 > std::numeric_limits<std::int32_t>::max())
            throw std::overflow_error("CSR nnz exceeds native staging capacity");
        const std::size_t nnz = static_cast<std::size_t>(nnz64);
        std::vector<std::int32_t> ip32(static_cast<std::size_t>(m) + 1);
        std::vector<std::int32_t> ix32(nnz);
        std::vector<double> val64(nnz);
        for (int r = 0; r <= m; ++r) ip32[static_cast<std::size_t>(r)] = static_cast<std::int32_t>(ip_src[r]);
        for (std::size_t p = 0; p < nnz; ++p) {
            const std::int64_t c = ix.data()[p];
            if (c < 0 || c >= n) throw std::out_of_range("CSR column index outside [0, n)");
            if (!std::isfinite(val.data()[p])) throw std::invalid_argument("CSR values must be finite");
            ix32[p] = static_cast<std::int32_t>(c);
            val64[p] = val.data()[p];
        }
        std::vector<double> mu;
        const double* mu_ptr = nullptr;
        if (!col_mean.is_none()) {
            nb::object mu_owner = np.attr("ascontiguousarray")(col_mean, "dtype"_a = "float64");
            auto mu_arr = nb::cast<nb::ndarray<double, nb::device::cpu>>(mu_owner);
            if (mu_arr.ndim() != 1 || mu_arr.shape(0) != static_cast<std::size_t>(n))
                throw std::invalid_argument("col_mean must be a 1-D vector of length n");
            mu.assign(mu_arr.data(), mu_arr.data() + n);
            for (double x : mu) if (!std::isfinite(x)) throw std::invalid_argument("col_mean must be finite");
            mu_ptr = mu.data();
        }
        const SeedBasis start(seed_v, n);
        const bool use_krylov = method == "krylov";
        HskSvdResultDevice result;
        { nb::gil_scoped_release release;
          result = hsk_cuda::pipelined_block_krylov_csr(
              m, n, ip32.data(), ix32.data(), val64.data(), rank, oversample, power_iters,
              seed, compute_u, tile_rows, nullptr, use_krylov, mu_ptr, start.data, start.cols); }
        auto du = std::make_unique<DeviceTensor>(result.U);
        auto ds = std::make_unique<DeviceTensor>(result.S);
        auto dv = std::make_unique<DeviceTensor>(result.V);
        return nb::make_tuple(compute_u ? emit_tensor(du, return_device) : nb::none(),
                              emit_tensor(ds, return_device), emit_tensor(dv, return_device));
    }, "m"_a, "n"_a, "indptr"_a, "indices"_a, "values"_a, "rank"_a,
       "oversample"_a = 10, "power_iters"_a = 2, "method"_a = "krylov", "seed"_a = 42,
       "compute_u"_a = true, "tile_rows"_a = 4096, "col_mean"_a = nb::none(),
       "return_device"_a = false, "seed_v"_a = nb::none());
    mod.def("nystrom_fit", &nystrom_fit_binding, "X"_a, "kernel"_a = "rbf", "gamma"_a = 0.05,
       "rank"_a = 64, "oversample"_a = 16, "power_iters"_a = 0, "shift_eps"_a = 1e-12,
       "seed"_a = 42, "k_tile"_a = 1024, "return_device"_a = false, "compute_dtype"_a = "float64");
    mod.def("nystrom_pcg", [](nb::handle x, const std::string& kernel, double gamma, double lam,
       nb::handle b, nb::object u, nb::object lambda, double tol, int max_iters, int k_tile, bool return_device,
       nb::object x0, nb::object z) {
        return nystrom_pcg_binding(x, kernel, gamma, lam, b, u, lambda, tol, max_iters, k_tile, false, return_device, x0, z);
    }, "X"_a, "kernel"_a, "gamma"_a, "lam"_a, "B"_a, "U"_a = nb::none(), "Lambda"_a = nb::none(),
       "tol"_a = 1e-8, "max_iters"_a = 200, "k_tile"_a = 1024, "return_device"_a = false,
       "x0"_a = nb::none(), "Z"_a = nb::none());
    mod.def("nystrom_pcg_batched", [](nb::handle x, const std::string& kernel, double gamma, double lam,
       nb::handle b, nb::object u, nb::object lambda, double tol, int max_iters, int k_tile, bool return_device,
       nb::object x0, nb::object z) {
        return nystrom_pcg_binding(x, kernel, gamma, lam, b, u, lambda, tol, max_iters, k_tile, true, return_device, x0, z);
    }, "X"_a, "kernel"_a, "gamma"_a, "lam"_a, "B"_a, "U"_a = nb::none(), "Lambda"_a = nb::none(),
       "tol"_a = 1e-8, "max_iters"_a = 200, "k_tile"_a = 1024, "return_device"_a = false,
       "x0"_a = nb::none(), "Z"_a = nb::none());
    mod.def("kernel_matmul", &kernel_matmul_binding, "X_A"_a, "Omega"_a, "X_B"_a = nb::none(),
       "kernel"_a = "rbf", "gamma"_a = 0.05, "k_tile"_a = 1024, "return_device"_a = false,
       "compute_dtype"_a = "float64");
    mod.def("kernel_predict", [](nb::handle x_test, nb::handle x_train, const std::string& kernel,
       double gamma, nb::handle alpha, int k_tile, bool return_device, const std::string& compute_dtype) {
        return kernel_matmul_binding(x_test, alpha, nb::borrow<nb::object>(x_train), kernel, gamma, k_tile, return_device, compute_dtype);
    }, "X_test"_a, "X_train"_a, "kernel"_a, "gamma"_a, "alpha"_a,
       "k_tile"_a = 1024, "return_device"_a = false, "compute_dtype"_a = "float64");
    mod.def("rbf_vjp", &rbf_vjp_binding, "X_A"_a, "Omega"_a, "H"_a, "X_B"_a = nb::none(),
       "gamma"_a = 0.05, "k_tile"_a = 1024, "compute_dtype"_a = "float64", "return_device"_a = false);
    mod.def("pipelined_block_krylov_dense", [](nb::handle input, int rank, int oversample,
       int power_iters, const std::string& method, std::uint64_t seed, bool compute_u,
       int tile_rows, bool return_device, nb::object seed_v) {
        if (method != "krylov" && method != "subspace") throw std::invalid_argument("method must be 'krylov' or 'subspace'");
        const bool use_krylov = (method == "krylov");
        nb::object owner = nb::module_::import_("numpy").attr("ascontiguousarray")(input, "dtype"_a = "float64");
        auto array = nb::cast<nb::ndarray<double, nb::device::cpu>>(owner);
        if (array.ndim() != 2) throw std::invalid_argument("A must be 2-D");
        const int rows_total = static_cast<int>(array.shape(0)), cols = static_cast<int>(array.shape(1));
        const SeedBasis start(seed_v, cols);
        const double* source = array.data();
        const std::size_t total = static_cast<std::size_t>(rows_total) * static_cast<std::size_t>(cols);
        for (std::size_t i = 0; i < total; ++i)
            if (!std::isfinite(source[i])) throw std::invalid_argument("A: non-finite values");
        hsk_cuda::DenseTileCallback fill = [source, cols](int, int row, int rows, double* dst) {
            std::memcpy(dst, source + static_cast<std::size_t>(row) * cols,
                        sizeof(double) * static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
        };
        HskSvdResultDevice result;
        { nb::gil_scoped_release release; result = hsk_cuda::pipelined_block_krylov_stream(rows_total, cols, tile_rows, fill, rank, oversample, power_iters, seed, compute_u, nullptr, use_krylov,
            start.data, start.cols); }
        auto du = std::make_unique<DeviceTensor>(result.U);
        auto ds = std::make_unique<DeviceTensor>(result.S);
        auto dv = std::make_unique<DeviceTensor>(result.V);
        nb::object u = compute_u ? emit_tensor(du, return_device) : nb::none();
        return nb::make_tuple(u, emit_tensor(ds, return_device), emit_tensor(dv, return_device));
    }, "A"_a, "rank"_a, "oversample"_a = 10, "power_iters"_a = 2, "method"_a = "krylov",
       "seed"_a = 42, "compute_u"_a = true, "tile_rows"_a = 4096, "return_device"_a = false,
       "seed_v"_a = nb::none());

}
