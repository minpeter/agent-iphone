/* Zero-header ONNX Runtime C-ABI bridge for agent-iphone Blood port.
 *
 * Dynamically loads libonnxruntime via dlopen (API versions 23..17) so builds
 * never require /usr/include/onnxruntime headers at compile time while still
 * running full CPU-EP inference when libonnxruntime is installed at runtime.
 */
#define _POSIX_C_SOURCE 200809L

#include <dlfcn.h>
#include <limits.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Minimal ORT C API v17..23 ABI definitions (zero external ORT headers).
 * Slot order matches upstream onnxruntime_c_api.h OrtApi (indices 0..100).
 * ============================================================================ */

typedef struct OrtEnv OrtEnv;
typedef struct OrtStatus OrtStatus;
typedef struct OrtMemoryInfo OrtMemoryInfo;
typedef struct OrtSession OrtSession;
typedef struct OrtValue OrtValue;
typedef struct OrtRunOptions OrtRunOptions;
typedef struct OrtTypeInfo OrtTypeInfo;
typedef struct OrtTensorTypeAndShapeInfo OrtTensorTypeAndShapeInfo;
typedef struct OrtSessionOptions OrtSessionOptions;
typedef struct OrtAllocator OrtAllocator;

typedef OrtStatus *OrtStatusPtr;

enum {
    AIPH_ORT_LOGGING_LEVEL_ERROR = 3,
    AIPH_ORT_ENABLE_ALL = 99,
    AIPH_ORT_ARENA_ALLOCATOR = 1,
    AIPH_ORT_MEM_TYPE_DEFAULT = 0,
    AIPH_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT = 1
};

typedef struct AiphOrtApi {
    void *CreateStatus;                                                 /* 0 */
    void *GetErrorCode;                                                 /* 1 */
    const char *(*GetErrorMessage)(const OrtStatus *status);            /* 2 */
    OrtStatusPtr (*CreateEnv)(int32_t log_level, const char *logid, OrtEnv **out); /* 3 */
    void *CreateEnvWithCustomLogger;                                    /* 4 */
    void *EnableTelemetryEvents;                                        /* 5 */
    void *DisableTelemetryEvents;                                       /* 6 */
    OrtStatusPtr (*CreateSession)(
        const OrtEnv *env,
        const char *model_path,
        const OrtSessionOptions *options,
        OrtSession **out
    );                                                                  /* 7 */
    void *CreateSessionFromArray;                                       /* 8 */
    OrtStatusPtr (*Run)(
        OrtSession *session,
        const OrtRunOptions *run_options,
        const char *const *input_names,
        const OrtValue *const *inputs,
        size_t input_len,
        const char *const *output_names,
        size_t output_names_len,
        OrtValue **outputs
    );                                                                  /* 9 */
    OrtStatusPtr (*CreateSessionOptions)(OrtSessionOptions **options);  /* 10 */
    void *SetOptimizedModelFilePath;                                    /* 11 */
    void *CloneSessionOptions;                                          /* 12 */
    void *SetSessionExecutionMode;                                      /* 13 */
    void *EnableProfiling;                                              /* 14 */
    void *DisableProfiling;                                             /* 15 */
    void *EnableMemPattern;                                             /* 16 */
    void *DisableMemPattern;                                            /* 17 */
    void *EnableCpuMemArena;                                            /* 18 */
    void *DisableCpuMemArena;                                           /* 19 */
    void *SetSessionLogId;                                              /* 20 */
    void *SetSessionLogVerbosityLevel;                                  /* 21 */
    void *SetSessionLogSeverityLevel;                                   /* 22 */
    OrtStatusPtr (*SetSessionGraphOptimizationLevel)(
        OrtSessionOptions *options,
        int32_t graph_optimization_level
    );                                                                  /* 23 */
    OrtStatusPtr (*SetIntraOpNumThreads)(
        OrtSessionOptions *options,
        int32_t intra_op_num_threads
    );                                                                  /* 24 */
    void *SetInterOpNumThreads;                                         /* 25 */
    void *CreateCustomOpDomain;                                         /* 26 */
    void *CustomOpDomain_Add;                                           /* 27 */
    void *AddCustomOpDomain;                                            /* 28 */
    void *RegisterCustomOpsLibrary;                                     /* 29 */
    OrtStatusPtr (*SessionGetInputCount)(const OrtSession *session, size_t *out);  /* 30 */
    OrtStatusPtr (*SessionGetOutputCount)(const OrtSession *session, size_t *out); /* 31 */
    void *SessionGetOverridableInitializerCount;                        /* 32 */
    void *SessionGetInputTypeInfo;                                      /* 33 */
    void *SessionGetOutputTypeInfo;                                     /* 34 */
    void *SessionGetOverridableInitializerTypeInfo;                     /* 35 */
    OrtStatusPtr (*SessionGetInputName)(
        const OrtSession *session,
        size_t index,
        OrtAllocator *allocator,
        char **value
    );                                                                  /* 36 */
    OrtStatusPtr (*SessionGetOutputName)(
        const OrtSession *session,
        size_t index,
        OrtAllocator *allocator,
        char **value
    );                                                                  /* 37 */
    void *SessionGetOverridableInitializerName;                         /* 38 */
    void *CreateRunOptions;                                             /* 39 */
    void *RunOptionsSetRunLogVerbosityLevel;                            /* 40 */
    void *RunOptionsSetRunLogSeverityLevel;                             /* 41 */
    void *RunOptionsSetRunTag;                                          /* 42 */
    void *RunOptionsGetRunLogVerbosityLevel;                            /* 43 */
    void *RunOptionsGetRunLogSeverityLevel;                             /* 44 */
    void *RunOptionsGetRunTag;                                          /* 45 */
    void *RunOptionsSetTerminate;                                       /* 46 */
    void *RunOptionsUnsetTerminate;                                     /* 47 */
    void *CreateTensorAsOrtValue;                                       /* 48 */
    OrtStatusPtr (*CreateTensorWithDataAsOrtValue)(
        const OrtMemoryInfo *info,
        void *p_data,
        size_t p_data_len,
        const int64_t *shape,
        size_t shape_len,
        int32_t type,
        OrtValue **out
    );                                                                  /* 49 */
    void *IsTensor;                                                     /* 50 */
    OrtStatusPtr (*GetTensorMutableData)(OrtValue *value, void **out);  /* 51 */
    void *FillStringTensor;                                             /* 52 */
    void *GetStringTensorDataLength;                                    /* 53 */
    void *GetStringTensorContent;                                       /* 54 */
    void *CastTypeInfoToTensorInfo;                                     /* 55 */
    void *GetOnnxTypeFromTypeInfo;                                      /* 56 */
    void *CreateTensorTypeAndShapeInfo;                                 /* 57 */
    void *SetTensorElementType;                                         /* 58 */
    void *SetDimensions;                                                /* 59 */
    OrtStatusPtr (*GetTensorElementType)(
        const OrtTensorTypeAndShapeInfo *info,
        int32_t *out
    );                                                                  /* 60 */
    void *GetDimensionsCount;                                           /* 61 */
    void *GetDimensions;                                                /* 62 */
    void *GetSymbolicDimensions;                                        /* 63 */
    OrtStatusPtr (*GetTensorShapeElementCount)(
        const OrtTensorTypeAndShapeInfo *info,
        size_t *out
    );                                                                  /* 64 */
    OrtStatusPtr (*GetTensorTypeAndShape)(
        const OrtValue *value,
        OrtTensorTypeAndShapeInfo **out
    );                                                                  /* 65 */
    void *GetTypeInfo;                                                  /* 66 */
    void *GetValueType;                                                 /* 67 */
    void *CreateMemoryInfo;                                             /* 68 */
    OrtStatusPtr (*CreateCpuMemoryInfo)(
        int32_t allocator_type,
        int32_t mem_type,
        OrtMemoryInfo **out
    );                                                                  /* 69 */
    void *CompareMemoryInfo;                                            /* 70 */
    void *MemoryInfoGetName;                                            /* 71 */
    void *MemoryInfoGetId;                                              /* 72 */
    void *MemoryInfoGetMemType;                                         /* 73 */
    void *MemoryInfoGetType;                                            /* 74 */
    void *AllocatorAlloc;                                               /* 75 */
    OrtStatusPtr (*AllocatorFree)(OrtAllocator *ort_allocator, void *p); /* 76 */
    void *AllocatorGetInfo;                                             /* 77 */
    OrtStatusPtr (*GetAllocatorWithDefaultOptions)(OrtAllocator **out); /* 78 */
    void *AddFreeDimensionOverride;                                     /* 79 */
    void *GetValue;                                                     /* 80 */
    void *GetValueCount;                                                /* 81 */
    void *CreateValue;                                                  /* 82 */
    void *CreateOpaqueValue;                                            /* 83 */
    void *GetOpaqueValue;                                               /* 84 */
    void *KernelInfoGetAttribute_float;                                 /* 85 */
    void *KernelInfoGetAttribute_int64;                                 /* 86 */
    void *KernelInfoGetAttribute_string;                                /* 87 */
    void *KernelContext_GetInputCount;                                  /* 88 */
    void *KernelContext_GetOutputCount;                                 /* 89 */
    void *KernelContext_GetInput;                                       /* 90 */
    void *KernelContext_GetOutput;                                      /* 91 */
    void (*ReleaseEnv)(OrtEnv *input);                                  /* 92 */
    void (*ReleaseStatus)(OrtStatus *input);                            /* 93 */
    void (*ReleaseMemoryInfo)(OrtMemoryInfo *input);                    /* 94 */
    void (*ReleaseSession)(OrtSession *input);                          /* 95 */
    void (*ReleaseValue)(OrtValue *input);                              /* 96 */
    void *ReleaseRunOptions;                                            /* 97 */
    void *ReleaseTypeInfo;                                              /* 98 */
    void (*ReleaseTensorTypeAndShapeInfo)(OrtTensorTypeAndShapeInfo *input); /* 99 */
    void (*ReleaseSessionOptions)(OrtSessionOptions *input);            /* 100 */
} AiphOrtApi;

typedef struct AiphOrtApiBase {
    const AiphOrtApi *(*GetApi)(uint32_t version);
    const char *(*GetVersionString)(void);
} AiphOrtApiBase;

typedef const AiphOrtApiBase *(*AiphOrtGetApiBaseFn)(void);

/* ============================================================================
 * Singleton dynamic loader + session handle table (lock-free spinlock, no -lpthread)
 * ============================================================================ */

static atomic_flag g_ort_lock = ATOMIC_FLAG_INIT;
static int g_ort_init_attempted = 0;
static void *g_ort_dl = NULL;
static const AiphOrtApiBase *g_ort_base = NULL;
static const AiphOrtApi *g_ort_api = NULL;
static OrtEnv *g_ort_env = NULL;

#define AIPH_ORT_MAX_SESSIONS 64

typedef struct AiphOrtSessionSlot {
    uint64_t handle;
    OrtSession *session;
} AiphOrtSessionSlot;

static AiphOrtSessionSlot g_sessions[AIPH_ORT_MAX_SESSIONS];
static uint64_t g_next_handle = 1;

static void ort_spin_lock(void) {
    while (atomic_flag_test_and_set_explicit(&g_ort_lock, memory_order_acquire)) {
        /* spin */
    }
}

static void ort_spin_unlock(void) {
    atomic_flag_clear_explicit(&g_ort_lock, memory_order_release);
}

static void ort_release_status(OrtStatusPtr st) {
    if (st != NULL && g_ort_api != NULL && g_ort_api->ReleaseStatus != NULL) {
        g_ort_api->ReleaseStatus(st);
    }
}

static void *ort_try_dlopen_candidates(void) {
    const char *env_override = getenv("AGENT_IPHONE_ORT_DYLIB_PATH");
    if (env_override != NULL && env_override[0] != '\0') {
        void *h = dlopen(env_override, RTLD_LAZY | RTLD_LOCAL);
        if (h != NULL) {
            return h;
        }
    }
    const char *ort_env = getenv("ORT_DYLIB_PATH");
    if (ort_env != NULL && ort_env[0] != '\0') {
        void *h = dlopen(ort_env, RTLD_LAZY | RTLD_LOCAL);
        if (h != NULL) {
            return h;
        }
    }

#if defined(__APPLE__)
    static const char *const kCandidates[] = {
        "libonnxruntime.dylib",
        "/opt/homebrew/lib/libonnxruntime.dylib",
        "/usr/local/lib/libonnxruntime.dylib",
        NULL
    };
#else
    static const char *const kCandidates[] = {
        "libonnxruntime.so.1.23",
        "/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23",
        "/usr/lib/aarch64-linux-gnu/libonnxruntime.so.1.23",
        "libonnxruntime.so",
        "libonnxruntime.so.1",
        "libonnxruntime.so.1.22",
        "libonnxruntime.so.1.21",
        "libonnxruntime.so.1.20",
        "libonnxruntime.so.1.19",
        "libonnxruntime.so.1.18",
        "libonnxruntime.so.1.17",
        NULL
    };
#endif

    for (size_t i = 0; kCandidates[i] != NULL; i++) {
        void *h = dlopen(kCandidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (h != NULL) {
            return h;
        }
    }
    return NULL;
}

static int ort_ensure_loaded(void) {
    ort_spin_lock();
    if (g_ort_init_attempted) {
        int ok = (g_ort_api != NULL && g_ort_base != NULL);
        ort_spin_unlock();
        return ok;
    }
    g_ort_init_attempted = 1;

    void *dl = ort_try_dlopen_candidates();
    if (dl == NULL) {
        ort_spin_unlock();
        return 0;
    }

    void *sym = dlsym(dl, "OrtGetApiBase");
    if (sym == NULL) {
        dlclose(dl);
        ort_spin_unlock();
        return 0;
    }

    AiphOrtGetApiBaseFn get_api_base = NULL;
    memcpy(&get_api_base, &sym, sizeof(get_api_base));
    const AiphOrtApiBase *base = get_api_base();
    if (base == NULL || base->GetApi == NULL) {
        dlclose(dl);
        ort_spin_unlock();
        return 0;
    }

    const AiphOrtApi *api = NULL;
    for (uint32_t ver = 23u; ver >= 17u; ver--) {
        api = base->GetApi(ver);
        if (api != NULL) {
            break;
        }
    }
    if (api == NULL) {
        dlclose(dl);
        ort_spin_unlock();
        return 0;
    }

    g_ort_dl = dl;
    g_ort_base = base;
    g_ort_api = api;
    ort_spin_unlock();
    return 1;
}

static OrtEnv *ort_ensure_env(void) {
    if (!ort_ensure_loaded()) {
        return NULL;
    }
    ort_spin_lock();
    if (g_ort_env != NULL) {
        OrtEnv *e = g_ort_env;
        ort_spin_unlock();
        return e;
    }
    OrtEnv *env = NULL;
    OrtStatusPtr st = g_ort_api->CreateEnv(AIPH_ORT_LOGGING_LEVEL_ERROR, "agent-iphone", &env);
    if (st != NULL) {
        ort_release_status(st);
        ort_spin_unlock();
        return NULL;
    }
    g_ort_env = env;
    ort_spin_unlock();
    return env;
}

static OrtSession *ort_lookup_session(uint64_t handle) {
    if (handle == 0) {
        return NULL;
    }
    ort_spin_lock();
    OrtSession *found = NULL;
    for (size_t i = 0; i < AIPH_ORT_MAX_SESSIONS; i++) {
        if (g_sessions[i].handle == handle) {
            found = g_sessions[i].session;
            break;
        }
    }
    ort_spin_unlock();
    return found;
}

static char *ort_dup_cstr(const uint8_t *buf, size_t len) {
    if (len > 0 && buf == NULL) {
        return NULL;
    }
    for (size_t i = 0; i < len; i++) {
        if (buf[i] == 0) {
            return NULL;
        }
    }
    char *s = (char *)malloc(len + 1u);
    if (s == NULL) {
        return NULL;
    }
    if (len > 0) {
        memcpy(s, buf, len);
    }
    s[len] = '\0';
    return s;
}

/* ============================================================================
 * Exported C-ABI symbols (aiph_ort_*)
 * ============================================================================ */

int32_t aiph_ort_is_available(void) {
    return ort_ensure_loaded() ? 1 : 0;
}

int32_t aiph_ort_version(uint8_t *out_buf, size_t out_cap) {
    if (out_buf == NULL || out_cap == 0) {
        return -1;
    }
    if (!ort_ensure_loaded() || g_ort_base->GetVersionString == NULL) {
        return -2;
    }
    const char *ver = g_ort_base->GetVersionString();
    if (ver == NULL) {
        return -3;
    }
    size_t len = strlen(ver);
    if (len > out_cap || len > (size_t)INT32_MAX) {
        return -4;
    }
    if (len > 0) {
        memcpy(out_buf, ver, len);
    }
    return (int32_t)len;
}

uint64_t aiph_ort_session_open(
    const uint8_t *model_path,
    size_t path_len,
    int32_t intra_threads
) {
    if (model_path == NULL || path_len == 0) {
        return 0;
    }
    OrtEnv *env = ort_ensure_env();
    if (env == NULL) {
        return 0;
    }
    char *path_cstr = ort_dup_cstr(model_path, path_len);
    if (path_cstr == NULL) {
        return 0;
    }

    OrtSessionOptions *opts = NULL;
    OrtSession *session = NULL;
    OrtStatusPtr st = g_ort_api->CreateSessionOptions(&opts);
    if (st != NULL || opts == NULL) {
        ort_release_status(st);
        free(path_cstr);
        return 0;
    }

    if (intra_threads > 0) {
        st = g_ort_api->SetIntraOpNumThreads(opts, intra_threads);
        if (st != NULL) {
            ort_release_status(st);
            g_ort_api->ReleaseSessionOptions(opts);
            free(path_cstr);
            return 0;
        }
    }
    st = g_ort_api->SetSessionGraphOptimizationLevel(opts, AIPH_ORT_ENABLE_ALL);
    if (st != NULL) {
        ort_release_status(st);
        g_ort_api->ReleaseSessionOptions(opts);
        free(path_cstr);
        return 0;
    }

    st = g_ort_api->CreateSession(env, path_cstr, opts, &session);
    g_ort_api->ReleaseSessionOptions(opts);
    free(path_cstr);
    if (st != NULL || session == NULL) {
        ort_release_status(st);
        return 0;
    }

    ort_spin_lock();
    uint64_t handle = 0;
    for (size_t i = 0; i < AIPH_ORT_MAX_SESSIONS; i++) {
        if (g_sessions[i].handle == 0) {
            handle = g_next_handle++;
            if (handle == 0) {
                handle = g_next_handle++;
            }
            g_sessions[i].handle = handle;
            g_sessions[i].session = session;
            break;
        }
    }
    ort_spin_unlock();

    if (handle == 0) {
        g_ort_api->ReleaseSession(session);
        return 0;
    }
    return handle;
}

void aiph_ort_session_close(uint64_t handle) {
    if (handle == 0 || !ort_ensure_loaded()) {
        return;
    }
    OrtSession *session = NULL;
    ort_spin_lock();
    for (size_t i = 0; i < AIPH_ORT_MAX_SESSIONS; i++) {
        if (g_sessions[i].handle == handle) {
            session = g_sessions[i].session;
            g_sessions[i].handle = 0;
            g_sessions[i].session = NULL;
            break;
        }
    }
    ort_spin_unlock();

    if (session != NULL) {
        g_ort_api->ReleaseSession(session);
    }
}

int32_t aiph_ort_session_io_counts(
    uint64_t handle,
    int32_t *in_count,
    int32_t *out_count
) {
    if (in_count == NULL || out_count == NULL) {
        return -1;
    }
    if (!ort_ensure_loaded()) {
        return -2;
    }
    OrtSession *session = ort_lookup_session(handle);
    if (session == NULL) {
        return -3;
    }

    size_t n_in = 0;
    size_t n_out = 0;
    OrtStatusPtr st = g_ort_api->SessionGetInputCount(session, &n_in);
    if (st != NULL) {
        ort_release_status(st);
        return -4;
    }
    st = g_ort_api->SessionGetOutputCount(session, &n_out);
    if (st != NULL) {
        ort_release_status(st);
        return -5;
    }
    if (n_in > (size_t)INT32_MAX || n_out > (size_t)INT32_MAX) {
        return -6;
    }
    *in_count = (int32_t)n_in;
    *out_count = (int32_t)n_out;
    return 0;
}

int32_t aiph_ort_run_f32(
    uint64_t handle,
    const uint8_t *in_name,
    size_t in_name_len,
    const int64_t *in_shape,
    size_t in_dims,
    const float *in_data,
    size_t in_len,
    const uint8_t *out_name,
    size_t out_name_len,
    float *out_data,
    size_t out_cap,
    size_t *out_written
) {
    if (in_shape == NULL || in_dims == 0 || in_data == NULL || out_written == NULL) {
        return -1;
    }
    if (out_cap > 0 && out_data == NULL) {
        return -1;
    }
    if (!ort_ensure_loaded()) {
        return -2;
    }
    OrtSession *session = ort_lookup_session(handle);
    if (session == NULL) {
        return -3;
    }

    /* Validate shape element product matches in_len without overflow. */
    size_t expected_elems = 1;
    for (size_t i = 0; i < in_dims; i++) {
        if (in_shape[i] <= 0) {
            return -1;
        }
        size_t dim = (size_t)in_shape[i];
        if (dim > SIZE_MAX / expected_elems) {
            return -1;
        }
        expected_elems *= dim;
    }
    if (expected_elems != in_len || in_len > SIZE_MAX / sizeof(float)) {
        return -1;
    }

    OrtAllocator *alloc = NULL;
    char *in_name_heap = NULL;
    char *out_name_heap = NULL;
    char *in_name_ort = NULL;
    char *out_name_ort = NULL;
    OrtMemoryInfo *mem_info = NULL;
    OrtValue *in_tensor = NULL;
    OrtValue *out_tensor = NULL;
    OrtTensorTypeAndShapeInfo *shape_info = NULL;
    int32_t rc = -10;
    OrtStatusPtr st = NULL;

    const char *in_cstr = NULL;
    const char *out_cstr = NULL;

    if (in_name_len > 0) {
        in_name_heap = ort_dup_cstr(in_name, in_name_len);
        if (in_name_heap == NULL) {
            rc = -1;
            goto cleanup;
        }
        in_cstr = in_name_heap;
    } else {
        st = g_ort_api->GetAllocatorWithDefaultOptions(&alloc);
        if (st != NULL || alloc == NULL) {
            ort_release_status(st);
            rc = -4;
            goto cleanup;
        }
        st = g_ort_api->SessionGetInputName(session, 0, alloc, &in_name_ort);
        if (st != NULL || in_name_ort == NULL) {
            ort_release_status(st);
            rc = -4;
            goto cleanup;
        }
        in_cstr = in_name_ort;
    }

    if (out_name_len > 0 && !(out_name_len == 2 && out_name[0] == '#' && out_name[1] >= '0' && out_name[1] <= '9')) {
        out_name_heap = ort_dup_cstr(out_name, out_name_len);
        if (out_name_heap == NULL) {
            rc = -1;
            goto cleanup;
        }
        out_cstr = out_name_heap;
    } else {
        size_t out_idx = 0;
        if (out_name_len == 2 && out_name[0] == '#' && out_name[1] >= '0' && out_name[1] <= '9') {
            out_idx = (size_t)(out_name[1] - '0');
        }
        if (alloc == NULL) {
            st = g_ort_api->GetAllocatorWithDefaultOptions(&alloc);
            if (st != NULL || alloc == NULL) {
                ort_release_status(st);
                rc = -4;
                goto cleanup;
            }
        }
        st = g_ort_api->SessionGetOutputName(session, out_idx, alloc, &out_name_ort);
        if (st != NULL || out_name_ort == NULL) {
            ort_release_status(st);
            rc = -4;
            goto cleanup;
        }
        out_cstr = out_name_ort;
    }

    st = g_ort_api->CreateCpuMemoryInfo(
        AIPH_ORT_ARENA_ALLOCATOR,
        AIPH_ORT_MEM_TYPE_DEFAULT,
        &mem_info
    );
    if (st != NULL || mem_info == NULL) {
        ort_release_status(st);
        rc = -5;
        goto cleanup;
    }

    /* CreateTensorWithDataAsOrtValue does not mutate input data for read-only inputs. */
    void *non_const_in = NULL;
    memcpy(&non_const_in, &in_data, sizeof(non_const_in));
    st = g_ort_api->CreateTensorWithDataAsOrtValue(
        mem_info,
        non_const_in,
        in_len * sizeof(float),
        in_shape,
        in_dims,
        AIPH_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &in_tensor
    );
    if (st != NULL || in_tensor == NULL) {
        ort_release_status(st);
        rc = -5;
        goto cleanup;
    }

    const char *in_names[1] = { in_cstr };
    const OrtValue *in_vals[1] = { in_tensor };
    const char *out_names[1] = { out_cstr };
    st = g_ort_api->Run(session, NULL, in_names, in_vals, 1, out_names, 1, &out_tensor);
    if (st != NULL || out_tensor == NULL) {
        ort_release_status(st);
        rc = -6;
        goto cleanup;
    }

    st = g_ort_api->GetTensorTypeAndShape(out_tensor, &shape_info);
    if (st != NULL || shape_info == NULL) {
        ort_release_status(st);
        rc = -7;
        goto cleanup;
    }

    int32_t elem_type = 0;
    st = g_ort_api->GetTensorElementType(shape_info, &elem_type);
    if (st != NULL || elem_type != AIPH_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        ort_release_status(st);
        rc = -7;
        goto cleanup;
    }

    size_t elem_count = 0;
    st = g_ort_api->GetTensorShapeElementCount(shape_info, &elem_count);
    if (st != NULL) {
        ort_release_status(st);
        rc = -7;
        goto cleanup;
    }

    *out_written = elem_count;
    if (elem_count > out_cap) {
        rc = -8;
        goto cleanup;
    }

    if (elem_count > 0) {
        void *raw_out = NULL;
        st = g_ort_api->GetTensorMutableData(out_tensor, &raw_out);
        if (st != NULL || raw_out == NULL) {
            ort_release_status(st);
            rc = -7;
            goto cleanup;
        }
        memcpy(out_data, raw_out, elem_count * sizeof(float));
    }

    rc = 0;

cleanup:
    if (shape_info != NULL) {
        g_ort_api->ReleaseTensorTypeAndShapeInfo(shape_info);
    }
    if (out_tensor != NULL) {
        g_ort_api->ReleaseValue(out_tensor);
    }
    if (in_tensor != NULL) {
        g_ort_api->ReleaseValue(in_tensor);
    }
    if (mem_info != NULL) {
        g_ort_api->ReleaseMemoryInfo(mem_info);
    }
    if (in_name_ort != NULL && alloc != NULL) {
        ort_release_status(g_ort_api->AllocatorFree(alloc, in_name_ort));
    }
    if (out_name_ort != NULL && alloc != NULL) {
        ort_release_status(g_ort_api->AllocatorFree(alloc, out_name_ort));
    }
    free(in_name_heap);
    free(out_name_heap);
    return rc;
}
