// Each handle owns an isolated driver context. Calls push/pop that context so
// independent handles never reset a shared primary context or steal its stream.
#include "probe.h"
#include "solver.h"
#include <cuda.h>
#include <dlfcn.h>
#include <limits>
#include <new>
#include <cmath>
#include <utility>
#include <algorithm>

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
        // Context destruction releases its module, stream and device storage,
        // including mapped host storage retained after uncertain completion.
        if (context) driver.cuCtxDestroy_fn(context);
    }
};

// Stage codes are the C ABI shared with src/cuda/native.rs. A failure before
// context creation publishes no handle. After creation, destruction owns cleanup.
static Status initialise(Resource &r, int ordinal, const char *ptx,
                         int target, DeviceInfo *info) {
    auto &d = r.driver;
    CUresult code;
#define CHECK(call, stage) if ((code = (call)) != CUDA_SUCCESS) return {code, stage}
    CHECK(d.cuInit_fn(0), 2);
    int count = 0;
    CHECK(d.cuDeviceGetCount_fn(&count), 3);
    if (ordinal < 0 || ordinal >= count) return {CUDA_ERROR_INVALID_DEVICE, 3};
    CUdevice device;
    CHECK(d.cuDeviceGet_fn(&device, ordinal), 3);
    CHECK(d.cuDeviceGetName_fn(info->name, sizeof(info->name), device), 3);
    CHECK(d.cuDeviceGetAttribute_fn(&info->major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), 3);
    CHECK(d.cuDeviceGetAttribute_fn(&info->minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), 3);
    std::size_t memory = 0;
    CHECK(d.cuDeviceTotalMem_fn(&memory, device), 3);
    info->memory_bytes = memory;
    CHECK(d.cuDriverGetVersion_fn(&info->driver_version), 3);
    if (info->major * 10 + info->minor < target) return {CUDA_ERROR_NO_BINARY_FOR_GPU, 3};
    CHECK(d.cuCtxCreate_fn(&r.context, nullptr, 0, device), 4);
    // Creation pushes the new context; always restore the previous one, even
    // when module loading or stream creation fails.
    Status status{0, 0};
    if ((code = d.cuModuleLoadData_fn(&r.module, ptx)) != CUDA_SUCCESS) status = {code, 5};
    if (!status.code && (code = d.cuModuleGetFunction_fn(&r.kernel, r.module, "roundtrip")) != CUDA_SUCCESS) status = {code, 5};
    if (!status.code && (code = d.cuModuleGetFunction_fn(&r.solver, r.module, "solver")) != CUDA_SUCCESS) status = {code, 5};
    if (!status.code && (code = d.cuModuleGetFunction_fn(&r.spatial_sort, r.module, "spatial_sort")) != CUDA_SUCCESS) status = {code, 5};
    if (!status.code && (code = d.cuModuleGetFunction_fn(&r.observe_state, r.module, "observe_state")) != CUDA_SUCCESS) status = {code, 5};
    if (!status.code && (code = d.cuModuleGetFunction_fn(&r.prefix_counts, r.module, "prefix_counts")) != CUDA_SUCCESS) status = {code, 5};
    if (!status.code && (code = d.cuModuleGetFunction_fn(&r.compact_grid, r.module, "compact_grid")) != CUDA_SUCCESS) status = {code, 5};
    // Pageable uploads may return before DMA finishes on the legacy stream.
    // This private stream must inherit that dependency before reading the data.
    if (!status.code && (code = d.cuStreamCreate_fn(&r.stream, CU_STREAM_DEFAULT)) != CUDA_SUCCESS) status = {code, 6};
    if (!status.code && (code = d.cuMemAlloc_fn(&r.diagnostic, diagnostic_allocation_bytes)) != CUDA_SUCCESS) status = {code, 7};
    if (!status.code && (code = d.cuMemAllocHost_fn(&r.host_diagnostic, diagnostic_records_bytes)) != CUDA_SUCCESS) status = {code, 7};
    CUdeviceptr mapped = 0;
    if (!status.code && (code = d.cuMemHostGetDevicePointer_fn(&mapped, r.host_diagnostic, 0)) != CUDA_SUCCESS) status = {code, 7};
    if (!status.code && (code = d.cuMemcpyHtoD_fn(r.diagnostic+diagnostic_records_bytes, &mapped, sizeof(mapped))) != CUDA_SUCCESS) status = {code, 8};
    CUcontext previous;
    code = d.cuCtxPopCurrent_fn(&previous);
    if (!status.code && code != CUDA_SUCCESS) status = {code, 13};
    return status;
}

extern "C" Status maelstrom_cuda_open(int ordinal, const char *ptx,
                                      int target, DeviceInfo *info, void **out) {
    *out = nullptr;
    auto *r = new (std::nothrow) Resource;
    if (!r) return {CUDA_ERROR_OUT_OF_MEMORY, 4};
    Status status = r->driver.load();
    if (!status.code) status = initialise(*r, ordinal, ptx, target, info);
    if (status.code) { delete r; return status; }
    *out = r;
    return {0, 0};
}

static Status roundtrip(Resource &r, const Probe *input, Probe *output, std::size_t count) {
    if (r.poisoned) return {-3, 14};
    // Defend the native trust boundary too; the Rust caller checks independently.
    if (count > std::numeric_limits<unsigned int>::max() ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(Probe)) return {-4, 7};
    if (!count) return {0, 0};
    if (!input || !output) return {CUDA_ERROR_INVALID_VALUE, 7};
    auto &d = r.driver;
    auto code = d.cuCtxPushCurrent_fn(r.context);
    if (code != CUDA_SUCCESS) { r.poisoned = true; return {code, 13}; }
    const auto bytes = count * sizeof(Probe);
    Status status{0, 0};
    CUdeviceptr allocation = 0;
    code = d.cuMemAlloc_fn(&allocation, bytes);
    if (code != CUDA_SUCCESS) status = {code, 7};
    else r.buffer = allocation;
    if (!status.code && (code = d.cuMemcpyHtoD_fn(r.buffer, input, bytes)) != CUDA_SUCCESS) status = {code, 8};
    if (!status.code) {
        auto length = static_cast<unsigned int>(count);
        void *args[] = {&r.buffer, &length};
        // 128 lanes are supported by the declared target; the quotient is
        // bounded by u32 input count and fits the device grid-x limit.
        code = d.cuLaunchKernel_fn(r.kernel, static_cast<unsigned int>((count + 127) / 128),
                                   1, 1, 128, 1, 1, 0, r.stream, args, nullptr);
        if (code != CUDA_SUCCESS) status = {code, 9};
    }
    // Submission and completion are distinct errors. Always drain a submitted
    // stream before touching storage, including after an immediate launch error.
    if (!status.code || status.stage == 9) {
        code = d.cuStreamSynchronize_fn(r.stream);
        if (code != CUDA_SUCCESS) { status = {code, 10}; r.poisoned = true; }
    }
    if (!status.code && (code = d.cuMemcpyDtoH_fn(output, r.buffer, bytes)) != CUDA_SUCCESS) status = {code, 11};
    // Only allocation exhaustion is recoverable. Other driver errors may
    // report older asynchronous faults; never reuse uncertain device state.
    if (status.code && !(status.stage == 7 && status.code == CUDA_ERROR_OUT_OF_MEMORY)) r.poisoned = true;
    if (r.buffer && !r.poisoned) {
        code = d.cuMemFree_fn(r.buffer);
        if (code != CUDA_SUCCESS) { status = {code, 12}; r.poisoned = true; }
        else r.buffer = 0;
    }
    CUcontext previous;
    code = d.cuCtxPopCurrent_fn(&previous);
    if (code != CUDA_SUCCESS) { status = {code, 13}; r.poisoned = true; }
    return status;
}

extern "C" Status maelstrom_cuda_roundtrip(void *handle, const Probe *input,
                                           Probe *output, std::size_t count) {
    return roundtrip(*static_cast<Resource *>(handle), input, output, count);
}

extern "C" Status maelstrom_cuda_close(void *handle) {
    auto *r = static_cast<Resource *>(handle);
    // Destroying an isolated context is the final abandonment boundary. No
    // borrowed host storage is outstanding. The mapped diagnostic packet is
    // context-owned and remains valid until destruction quiesces device access.
    const auto code = r->driver.cuCtxDestroy_fn(r->context);
    r->context = nullptr;
    delete r;
    return {code, code == CUDA_SUCCESS ? 0 : 15};
}

// Submission borrows no host storage. Observation drains the private stream;
// storage access drains it before a copy or allocation replacement can run.
// Keep pending set after uncertain completion so only destruction can reclaim
// allocations which might still be in use.
enum class Boundary { Submit, HostAccess, Observe };
static Status complete(Resource &r) {
    if (!r.pending) return {0,0};
    auto code=r.driver.cuStreamSynchronize_fn(r.stream);
    if (code!=CUDA_SUCCESS) return {code,10};
    r.pending=false;
    return {0,0};
}

template<class Operation> static Status solver_call(Resource &r, Boundary boundary,
        Operation operation, std::uint64_t *diagnostic=nullptr,
        unsigned int diagnostic_count=1) {
    if (r.poisoned) return {-3,14};
    auto &d=r.driver;
    auto code=d.cuCtxPushCurrent_fn(r.context);
    if (code!=CUDA_SUCCESS) { r.poisoned=true; return {code,13}; }
    Status status=boundary==Boundary::HostAccess ? complete(r) : Status{0,0};
    if (!status.code) status=operation();
    // Immediate submission failures still drain earlier work. Completion faults
    // take precedence, and an uncertain context is never reused, even for an
    // otherwise recoverable allocation failure.
    if ((boundary==Boundary::Observe || status.code) && status.stage!=10) {
        const auto completion=complete(r);
        if (completion.code) status=completion;
    }
    if (!status.code && diagnostic) {
        // Only read after successful completion. The device mirror has no CPU
        // readers or writers while checked kernels can update it.
        __builtin_memcpy(diagnostic,r.host_diagnostic,diagnostic_count*sizeof(*diagnostic));
    }
    if (status.code && !(status.stage==7 && status.code==CUDA_ERROR_OUT_OF_MEMORY)) r.poisoned=true;
    CUcontext previous;
    code=d.cuCtxPopCurrent_fn(&previous);
    if (code!=CUDA_SUCCESS) { status={code,13}; r.poisoned=true; }
    return status;
}

extern "C" Status maelstrom_cuda_storage(void *handle, unsigned int slot,
                                          void *host, std::size_t bytes, unsigned int action, std::size_t offset=0) {
    auto &r=*static_cast<Resource *>(handle);
    if (r.poisoned) return {-3,14};
    if (slot>=16 || action>2 || bytes>static_cast<std::size_t>(PTRDIFF_MAX) ||
        offset>static_cast<std::size_t>(PTRDIFF_MAX) || (!action && offset) ||
        (action && bytes && !host)) return {CUDA_ERROR_INVALID_VALUE,7};
    if (action && (offset>r.capacities[slot] || bytes>r.capacities[slot]-offset)) return {CUDA_ERROR_INVALID_VALUE,7};
    // Reservations within capacity and empty transfers neither submit work nor
    // expose device data. In particular, a Rust upload's reserve is usually free.
    if ((!action && bytes<=r.capacities[slot]) || (action && !bytes)) return {0,0};
    return solver_call(r,Boundary::HostAccess,[&]() -> Status {
        auto &d=r.driver;
        CUresult code=CUDA_SUCCESS;
        if (!action && bytes>r.capacities[slot]) {
            CUdeviceptr replacement=0;
            code=d.cuMemAlloc_fn(&replacement,bytes);
            if (code!=CUDA_SUCCESS) return {code,7};
            if (r.slots[slot]) {
                code=d.cuMemFree_fn(r.slots[slot]);
                if (code!=CUDA_SUCCESS) return {code,12};
            }
            r.slots[slot]=replacement;
            r.capacities[slot]=bytes;
        } else if (action==1 && bytes) code=d.cuMemcpyHtoD_fn(r.slots[slot]+offset,host,bytes);
        else if (action==2 && bytes) code=d.cuMemcpyDtoH_fn(host,r.slots[slot]+offset,bytes);
        return {code,code==CUDA_SUCCESS ? 0 : (action==1 ? 8 : 11)};
    });
}

// Fixed-count simulations reuse one pinned allocation. Keep the pageable
// path available if pinning is unavailable or the requested state outgrows
// the initial reservation. Both reads complete before returning a borrow.
extern "C" Status maelstrom_cuda_final_vectors(void *handle, std::size_t positions,
                                              std::size_t velocities, const void **out) {
    *out=nullptr;
    auto &r=*static_cast<Resource *>(handle);
    if (r.poisoned) return {-3,14};
    if (!positions || !velocities || positions>r.capacities[2] || velocities>r.capacities[3]
        || velocities>static_cast<std::size_t>(PTRDIFF_MAX)
        || positions>static_cast<std::size_t>(PTRDIFF_MAX)-velocities)
        return {CUDA_ERROR_INVALID_VALUE,7};
    const auto bytes=positions+velocities;
    if (r.final_pinning_unavailable || (r.final_staging && bytes>r.final_capacity))
        return {0,0};
    auto status=solver_call(r,Boundary::Observe,[&]() -> Status {
        auto &driver=r.driver;
        if (!r.final_staging) {
            void *allocation=nullptr;
            const auto code=driver.cuMemAllocHost_fn(&allocation,bytes);
            if (code==CUDA_ERROR_OUT_OF_MEMORY || code==CUDA_ERROR_NOT_SUPPORTED) {
                r.final_pinning_unavailable=true;
                return {0,0};
            }
            if (code!=CUDA_SUCCESS) return {code,7};
            r.final_staging=allocation;
            r.final_capacity=bytes;
        }
        r.pending=true;
        auto code=driver.cuMemcpyDtoHAsync_fn(r.final_staging,r.slots[2],positions,r.stream);
        if (code==CUDA_SUCCESS)
            code=driver.cuMemcpyDtoHAsync_fn(static_cast<char *>(r.final_staging)+positions,
                                             r.slots[3],velocities,r.stream);
        return {code,code==CUDA_SUCCESS ? 0 : 11};
    });
    if (!status.code) *out=r.final_staging;
    return status;
}

enum class Observation { None, State, CountPrefix, Prefix };
static Status solver(Resource &r, SolverSettings settings, unsigned int operation,
        unsigned int threads, std::uint64_t *diagnostic=nullptr, bool grouped=false,
        Observation observation=Observation::None) {
    if (r.poisoned) return {-3,14};
    const bool state=observation==Observation::State;
    const bool prefix=observation==Observation::CountPrefix || observation==Observation::Prefix;
    const bool tiled=settings.neighbour_layout==1;
    const bool grid_build=operation==26;
    const bool reorder=operation==33 || operation==34;
    if (settings.spatial_order==2 && !state &&
        (operation<=1 || operation==11 || (operation>=14 && operation<=17) || operation==24))
        return {CUDA_ERROR_INVALID_VALUE,7};
    if (settings.spatial_order>2 || (reorder && (settings.spatial_order!=2 || state || prefix || grouped || !diagnostic)) ||
        (operation==33 && r.spatial_active) || (operation==34 && !r.spatial_active) ||
        (settings.spatial_order && !state && !grid_build && operation!=2 && operation!=13 && operation!=33 &&
         (!r.spatial_ready || (settings.spatial_order==2)!=r.spatial_active))) return {CUDA_ERROR_INVALID_VALUE,7};
    std::uint64_t index_bytes=static_cast<std::uint64_t>(settings.padded)*64;
    if (settings.grid_cells) {
        if (operation==2 || operation==3 || operation==13) return {CUDA_ERROR_INVALID_VALUE,7};
        // Mirror the Rust admission policy at the native trust boundary. All
        // arithmetic below is u64 and capped before computing buffer addresses.
        std::uint64_t cells=1;
        for (unsigned int axis=0;axis<3;++axis) {
            const auto dimension=settings.grid_dims[axis];
            if (!dimension || dimension>16777216 || settings.grid_min[axis]<-(1LL<<51) || settings.grid_min[axis]>(1LL<<51)) return {CUDA_ERROR_INVALID_VALUE,7};
            cells*=dimension;
            if (cells>16777216) return {CUDA_ERROR_INVALID_VALUE,7};
        }
        if (cells!=settings.grid_cells || cells>std::max<std::uint64_t>(4096,static_cast<std::uint64_t>(settings.count)*8)) return {CUDA_ERROR_INVALID_VALUE,7};
        const auto words=3*cells+1+2*static_cast<std::uint64_t>(settings.count)+(cells+256)/256;
        if (settings.tile_base!=(words+1)/2 || !std::isfinite(settings.width) ||
            !std::isfinite(settings.radius) || settings.radius<=0 || settings.width<settings.radius) return {CUDA_ERROR_INVALID_VALUE,7};
        index_bytes=(settings.tile_base+(static_cast<std::uint64_t>(settings.count)+31)/32+1)*8;
    } else if (grid_build || settings.tile_base) return {CUDA_ERROR_INVALID_VALUE,7};
    if (settings.multiplier_accumulation>1 || settings.neighbour_layout>1 || (observation!=Observation::None && (!diagnostic || grouped)) ||
        (state && operation>1) || (prefix && operation!=4) ||
        (grouped && (!diagnostic || (operation!=5 && operation!=9))) ||
        (operation>17 && operation!=24 && !grid_build && !reorder) || ((operation==2 || (operation==4 && observation!=Observation::Prefix) || operation==12) && (!std::isfinite(settings.width) || settings.width<=0)) ||
        (threads!=32 && threads!=64 && threads!=128 && threads!=256) ||
        settings.padded==0 || (settings.padded&(settings.padded-1)) ||
        settings.count>settings.padded || settings.entries>static_cast<std::uint64_t>(PTRDIFF_MAX)/4 ||
        (operation==3 && (!settings.stride || settings.stride>=settings.span ||
        (settings.stride&(settings.stride-1)) || (settings.span&(settings.span-1)) || settings.span>settings.padded)))
        return {CUDA_ERROR_INVALID_VALUE,7};
    std::uint64_t n=settings.count;
    const auto velocity_bytes=n ? n*12+velocity_observation_bytes : 0;
    std::uint64_t required[16]={n*12,velocity_bytes,n*12,velocity_bytes,n*4,n*4,n*4,n ? std::max<std::uint64_t>(n*12,32) : (prefix ? 32 : 0),n*(grouped && operation==5 ? sizeof(PendingJacobi) : sizeof(Vector)),
        static_cast<std::uint64_t>(settings.planes)*16,static_cast<std::uint64_t>(settings.padded)*64,
        settings.entries*4,n*4,(n+1)*8,settings.spatial_order ? n*12 : 0,settings.spatial_order ? n*12 : 0};
    const bool lookup=operation==2 || operation==3 || operation==13 || grid_build ||
        (operation==4 && observation!=Observation::Prefix) || operation==12 || operation==33;
    const bool needs_tiles=tiled && !state && (n || prefix);
    const auto tile_base=settings.tile_base ? settings.tile_base : static_cast<std::uint64_t>(settings.padded)*4;
    required[10]=lookup && n ? index_bytes : needs_tiles ? (tile_base+(n+31)/32+1)*8 : 0;
    for (unsigned int slot=0;slot<16;++slot) if (required[slot]>r.capacities[slot]) return {CUDA_ERROR_INVALID_VALUE,7};
    if ((diagnostic || grid_build) && !r.diagnostic_clear) return {CUDA_ERROR_INVALID_VALUE,7};
    if (!settings.count && !prefix) {
        // Empty observations still complete an attempt's queued reset, so
        // acceptance and deferred driver errors obey the non-empty contract.
        const auto status=diagnostic ? solver_call(r,Boundary::Observe,[]() -> Status {
            return {0,0};
        }) : Status{0,0};
        if (diagnostic && !status.code) {
            *diagnostic=UINT64_MAX;
            if (state) diagnostic[1]=UINT64_MAX;
        }
        return status;
    }
    const unsigned int passes=grouped ? (operation==5 ? 4 : 2) : 1;
    // Grid build owns slot two; count and neighbour-prefix errors own zero
    // and one. Its completed failure gates both discovery stages without
    // racing their own particle-priority reductions.
    const unsigned int record_count=prefix && settings.grid_cells ? 3 :
        prefix || (state && operation==0) || (operation==12 && settings.spatial_order) ? 2 : passes;
    std::uint64_t records[4]={UINT64_MAX,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    if (diagnostic) r.diagnostic_clear=false;
    const auto status=solver_call(r,diagnostic ? Boundary::Observe : Boundary::Submit,[&]() -> Status {
        SolverBuffers buffers;
        static_assert(offsetof(SolverBuffers,diagnostic)==sizeof(r.slots));
        // CUdeviceptr holds the 64-bit address representation used by embedded PTX.
        __builtin_memcpy(&buffers,r.slots,sizeof(r.slots));
        buffers.diagnostic=nullptr;
        buffers.first_operation=grouped ? operation : 0;
        if (diagnostic) __builtin_memcpy(&buffers.diagnostic,&r.diagnostic,sizeof(r.diagnostic));
        if (grid_build) __builtin_memcpy(&buffers.diagnostic,&r.diagnostic,sizeof(r.diagnostic));
        const bool sort=operation==13;
        unsigned int kernel_operation=sort ? 3 : operation;
        void *args[]={&buffers,&settings,&kernel_operation};
        std::uint64_t count=(operation==2 || sort || kernel_operation==3) ? settings.padded : settings.count;
        CUfunction function=state ? r.observe_state : (sort ? r.spatial_sort : r.solver);
        auto launch=[&]() -> Status {
            // Conservatively mark before submission: even an immediate error
            // must pass through the completion/poisoning boundary.
            r.pending=true;
            auto code=r.driver.cuLaunchKernel_fn(function,static_cast<unsigned int>((count+threads-1)/threads),
                1,1,threads,1,1,0,r.stream,args,nullptr);
            return {code,code==CUDA_SUCCESS ? 0 : 9};
        };
        if (grid_build) {
            function=r.compact_grid;
            // Fixed scan block size is independent of the numerical block policy.
            threads=256;
            for (kernel_operation=27;kernel_operation<=32;++kernel_operation) {
                count=kernel_operation==27 ? settings.grid_cells :
                    (kernel_operation==28 || kernel_operation==32) ? settings.count :
                    kernel_operation==30 ? 256 : static_cast<std::uint64_t>(settings.grid_cells)+1;
                const auto result=launch();
                if (result.code) return result;
            }
            return {0,0};
        }
        if (!sort) {
            for (unsigned int pass=0;observation!=Observation::Prefix && (!prefix || settings.count) && pass<passes;++pass) {
                kernel_operation=operation+pass;
                auto status=launch();
                if (status.code) return status;
                if (kernel_operation==12) {
                    // Fill finishes on this stream before any row is sorted.
                    // Keep both launches inside the same failure/readback boundary.
                    kernel_operation=18;
                    count=static_cast<std::uint64_t>(settings.count)*32;
                    status=launch();
                    if (status.code) return status;
                    if (settings.spatial_order) {
                        // Sorting used stable identities. Convert that ordered
                        // sequence once so repeated numerical passes read slots
                        // directly without another dependent inverse-map load.
                        kernel_operation=37;
                        count=settings.count;
                        status=launch();
                        if (status.code) return status;
                    }
                }
            }
            if (prefix) {
                function=r.prefix_counts;
                settings.stride=observation==Observation::CountPrefix;
                settings.span=static_cast<unsigned int>((static_cast<std::uint64_t>(settings.count)+threads)/threads);
                for (kernel_operation=21;kernel_operation<=(tiled ? 25U : 23U);++kernel_operation) {
                    if (kernel_operation==24) continue;
                    if (kernel_operation==25 && settings.spatial_order) {
                        kernel_operation=36;
                        count=settings.count;
                        const auto status=launch();
                        if (status.code) return status;
                        kernel_operation=25;
                    }
                    count=(kernel_operation==22 || kernel_operation==25) ? threads : static_cast<std::uint64_t>(settings.count)+1;
                    const auto status=launch();
                    if (status.code) return status;
                }
            }
            return {0,0};
        }
        if (settings.padded==1) return {0,0};
        // Choose the tile output buffer so the final merge always lands at the
        // public cell base. No copy-back, extra stream or per-step allocation.
        unsigned int merges=0;
        for (std::uint64_t width=threads;width<settings.padded;width*=2) ++merges;
        settings.stride=merges&1U;
        kernel_operation=19;
        auto status=launch();
        if (status.code) return status;
        for (std::uint64_t width=threads;width<settings.padded;width*=2) {
            settings.span=static_cast<unsigned int>(width);
            kernel_operation=20;
            status=launch();
            if (status.code) return status;
            settings.stride^=1U;
        }
        return {0,0};
    },diagnostic ? records : nullptr,record_count);
    if (diagnostic && !status.code) {
        // Stage order precedes particle/expression order, even when a later
        // stage would fail at an earlier particle. Never select by packet value.
        *diagnostic=UINT64_MAX;
        if (state) {
            diagnostic[0]=records[0];diagnostic[1]=records[1];
            r.diagnostic_clear=records[0]==UINT64_MAX && records[1]==UINT64_MAX;
        } else {
            for (unsigned int pass=0;pass<record_count;++pass)
                if (records[pass]!=UINT64_MAX) { *diagnostic=records[pass];break; }
            r.diagnostic_clear=*diagnostic==UINT64_MAX;
        }
    }
    if (!status.code && reorder && settings.count) {
        // The launch captured its source/destination pointers. Completion has
        // succeeded before either allocation changes its working role.
        std::swap(r.slots[2],r.slots[14]);
        std::swap(r.capacities[2],r.capacities[14]);
        r.spatial_ready=true;
        r.spatial_active=operation==33;
    }
    return status;
}

extern "C" Status maelstrom_cuda_begin_attempt(void *handle) {
    auto &r=*static_cast<Resource *>(handle);
    if (r.poisoned) return {-3,14};
    r.attempt_open=false;
    // A retry predicts every working position from the untouched accepted
    // buffers before rebuilding either permutation. No failed working layout
    // can affect the next attempt's inputs.
    r.spatial_ready=false;
    r.spatial_active=false;
    if (r.diagnostic_clear) { r.attempt_open=true; return {0,0}; }
    // Successful passes leave the sentinel untouched. Reset only for the first
    // attempt or after a numerical failure; never trust that flag after a driver
    // fault. Stream order places the reset before all dependent kernels.
    auto status=solver_call(r,Boundary::Submit,[&]() -> Status {
        // Checked observations complete before every non-poisoned return.
        // Unchecked submissions have no diagnostic pointer, so cannot race
        // this reset after a rejected numerical attempt.
        std::fill_n(static_cast<std::uint64_t *>(r.host_diagnostic),diagnostic_record_count,UINT64_MAX);
        r.pending=true;
        auto code=r.driver.cuMemsetD8Async_fn(r.diagnostic,0xff,diagnostic_records_bytes,r.stream);
        return {code,code==CUDA_SUCCESS ? 0 : 9};
    });
    if (!status.code) { r.diagnostic_clear=true; r.attempt_open=true; }
    return status;
}

// The caller has downloaded and validated final output and passed its last
// cancellation poll. Final downloads drained the stream; promotion only changes
// ownership of allocations. Rejected attempts leave both accepted vectors alone.
extern "C" Status maelstrom_cuda_accept(void *handle) {
    auto &r=*static_cast<Resource *>(handle);
    if (r.poisoned) return {-3,14};
    if (!r.attempt_open || !r.diagnostic_clear || r.pending || r.spatial_active) return {CUDA_ERROR_INVALID_VALUE,7};
    for (unsigned int slot : {0U,1U}) {
        std::swap(r.slots[slot],r.slots[slot+2]);
        std::swap(r.capacities[slot],r.capacities[slot+2]);
    }
    r.attempt_open=false;
    return {0,0};
}

extern "C" Status maelstrom_cuda_solver(void *handle, SolverSettings settings,
                                         unsigned int operation, unsigned int threads) {
    return solver(*static_cast<Resource *>(handle),settings,operation,threads);
}

extern "C" Status maelstrom_cuda_checked_solver(void *handle, SolverSettings settings,
        unsigned int operation, unsigned int threads, std::uint64_t *diagnostic) {
    auto &r=*static_cast<Resource *>(handle);
    if (r.poisoned) return {-3,14};
    if (!diagnostic || operation==2 || operation==3 || operation==13 || (operation>17 && operation!=24 && operation!=33 && operation!=34)) return {CUDA_ERROR_INVALID_VALUE,7};
    return solver(r,settings,operation,threads,diagnostic);
}

extern "C" Status maelstrom_cuda_checked_group(void *handle, SolverSettings settings,
        unsigned int first_operation, unsigned int threads, std::uint64_t *diagnostic) {
    return solver(*static_cast<Resource *>(handle),settings,first_operation,threads,diagnostic,true);
}

extern "C" Status maelstrom_cuda_observe(void *handle, SolverSettings settings,
        unsigned int operation, unsigned int threads, std::uint64_t *records) {
    return solver(*static_cast<Resource *>(handle),settings,operation,threads,records,false,Observation::State);
}

extern "C" Status maelstrom_cuda_prefix(void *handle, SolverSettings settings,
        unsigned int threads, unsigned int count_rows, std::uint64_t *diagnostic) {
    auto &r=*static_cast<Resource *>(handle);
    if (r.poisoned) return {-3,14};
    if (count_rows>1) return {CUDA_ERROR_INVALID_VALUE,7};
    return solver(r,settings,4,threads,diagnostic,false,
        count_rows ? Observation::CountPrefix : Observation::Prefix);
}
