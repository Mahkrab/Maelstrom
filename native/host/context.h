#pragma once

#include "../abi/probe.h"
#include "../abi/solver.h"
#include <cuda.h>
#include <dlfcn.h>

#if CUDA_VERSION < 13000
#error "The CUDA bridge requires CUDA 13 headers; see docs/cuda.md"
#endif

// Resolve the system driver at runtime: CUDA-enabled binaries can still report
// an actionable error on machines without libcuda, rather than failing to load.
#define DRIVER_FUNCTIONS(X) \
    X(cuInit, "cuInit") X(cuDeviceGetCount, "cuDeviceGetCount") \
    X(cuDeviceGet, "cuDeviceGet") X(cuDeviceGetName, "cuDeviceGetName") \
    X(cuDeviceGetAttribute, "cuDeviceGetAttribute") \
    X(cuDeviceTotalMem, "cuDeviceTotalMem_v2") X(cuDriverGetVersion, "cuDriverGetVersion") \
    X(cuCtxCreate, "cuCtxCreate_v4") X(cuCtxDestroy, "cuCtxDestroy_v2") \
    X(cuCtxPushCurrent, "cuCtxPushCurrent_v2") X(cuCtxPopCurrent, "cuCtxPopCurrent_v2") \
    X(cuModuleLoadData, "cuModuleLoadData") X(cuModuleGetFunction, "cuModuleGetFunction") \
    X(cuStreamCreate, "cuStreamCreate") X(cuStreamSynchronize, "cuStreamSynchronize") \
    X(cuMemAlloc, "cuMemAlloc_v2") X(cuMemFree, "cuMemFree_v2") \
    X(cuMemAllocHost, "cuMemAllocHost_v2") X(cuMemHostGetDevicePointer, "cuMemHostGetDevicePointer_v2") \
    X(cuMemcpyHtoD, "cuMemcpyHtoD_v2") X(cuMemcpyDtoH, "cuMemcpyDtoH_v2") \
    X(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2") \
    X(cuMemsetD8Async, "cuMemsetD8Async") \
    X(cuLaunchKernel, "cuLaunchKernel")

struct Driver {
    void *library = nullptr;
#define DECLARE(name, symbol) decltype(&name) name##_fn = nullptr;
    DRIVER_FUNCTIONS(DECLARE)
#undef DECLARE
    Driver() = default;
    Driver(const Driver &) = delete;
    Driver &operator=(const Driver &) = delete;
    ~Driver() { if (library) dlclose(library); }
    Status load() {
        library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!library) return {-1, 1};
#define RESOLVE(name, symbol) \
        name##_fn = reinterpret_cast<decltype(name##_fn)>(dlsym(library, symbol)); \
        if (!name##_fn) return {-2, 1};
        DRIVER_FUNCTIONS(RESOLVE)
#undef RESOLVE
        return {0, 0};
    }
};
#undef DRIVER_FUNCTIONS

// One Rust-owned handle confines these resources to its creating thread.
// The context owns device and cuMemAllocHost allocations until destruction.
struct Resource {
    Driver driver;
    CUcontext context = nullptr;
    CUstream stream = nullptr;
    CUmodule module = nullptr;
    CUfunction kernel = nullptr;
    CUfunction solver = nullptr;
    CUfunction spatial_sort = nullptr;
    CUfunction observe_state = nullptr;
    CUfunction prefix_counts = nullptr;
    CUfunction compact_grid = nullptr;
    CUdeviceptr diagnostic = 0;
    void *host_diagnostic = nullptr;
    void *final_staging = nullptr;
    std::size_t final_capacity = 0;
    bool final_pinning_unavailable = false;
    bool diagnostic_clear = false;
    bool attempt_open = false;
    CUdeviceptr slots[16]{};
    std::size_t capacities[16]{};
    bool spatial_ready = false;
    bool spatial_active = false;
    CUdeviceptr buffer = 0;
    bool poisoned = false;
    bool pending = false;
    ~Resource() {
        // cuCtxDestroy releases the module, stream and context allocations,
        // including cuMemAllocHost storage retained after uncertain completion.
        // No caller may reuse a resource after destruction begins.
        if (context) driver.cuCtxDestroy_fn(context);
    }
};
