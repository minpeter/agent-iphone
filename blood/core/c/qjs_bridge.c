/* QuickJS-NG persistent sticky REPL C-ABI bridge for agent-iphone Blood port.
 *
 * Provides a real QuickJS-NG ES2023 JSRuntime + JSContext per opaque session handle
 * with 16 MiB default memory cap, per-eval monotonic deadline interrupt handler,
 * persistent top-level var/let/const/globalThis bindings across calls, fail-closed
 * Promise/async rejection (SCRIPT_ASYNC_UNSUPPORTED), and live heap usage reporting.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "quickjs/quickjs.h"

#define AIPH_QJS_MAX_SLOTS 64
#define AIPH_QJS_DEFAULT_MEM_LIMIT (16u * 1024u * 1024u)
#define AIPH_QJS_DEFAULT_STACK_LIMIT (512u * 1024u)
#define AIPH_QJS_DEFAULT_TIMEOUT_MS 5000u

typedef struct {
    bool in_use;
    JSRuntime *rt;
    JSContext *ctx;
    uint64_t deadline_ms;
    bool timed_out;
    uint64_t eval_count;
    size_t max_memory_bytes;
} aiph_qjs_slot_t;

static atomic_flag g_qjs_lock = ATOMIC_FLAG_INIT;
static aiph_qjs_slot_t g_slots[AIPH_QJS_MAX_SLOTS];

static void qjs_lock(void) {
    while (atomic_flag_test_and_set_explicit(&g_qjs_lock, memory_order_acquire)) {
        /* spin */
    }
}

static void qjs_unlock(void) {
    atomic_flag_clear_explicit(&g_qjs_lock, memory_order_release);
}

static uint64_t monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000L);
}

static int qjs_interrupt_cb(JSContext *ctx, void *opaque) {
    (void)ctx;
    aiph_qjs_slot_t *slot = (aiph_qjs_slot_t *)opaque;
    if (slot == NULL || slot->deadline_ms == 0) {
        return 0;
    }
    if (monotonic_ms() >= slot->deadline_ms) {
        slot->timed_out = true;
        return 1;
    }
    return 0;
}

static void write_buf(
    const char *src,
    size_t src_len,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
) {
    if (out_len != NULL) {
        *out_len = 0;
    }
    if (out_buf == NULL || out_cap == 0 || src == NULL) {
        return;
    }
    size_t n = src_len < out_cap ? src_len : out_cap;
    memcpy(out_buf, src, n);
    if (out_len != NULL) {
        *out_len = n;
    }
}

static const char *BOOTSTRAP_JS =
    "(function(){\n"
    "  globalThis.__aiph_logs = [];\n"
    "  globalThis.console = {\n"
    "    log: function() { globalThis.__aiph_logs.push(Array.prototype.slice.call(arguments).map(String).join(' ')); },\n"
    "    warn: function() { globalThis.__aiph_logs.push('[warn] ' + Array.prototype.slice.call(arguments).map(String).join(' ')); },\n"
    "    error: function() { globalThis.__aiph_logs.push('[error] ' + Array.prototype.slice.call(arguments).map(String).join(' ')); }\n"
    "  };\n"
    "  globalThis.phone = {\n"
    "    engine: 'quickjs-ng',\n"
    "    help: function(topic) { return 'phone.* QuickJS-NG sticky API: observe, readTree, readDiff, find, tap, fill, swipe, scroll, openApp, waitFor, appGuide, help, replStatus, replReset, taintStatus, yieldStatus (topic=' + (topic || 'all') + ')'; },\n"
    "    replStatus: function() { return { engine: 'quickjs-ng', sticky: true, logs: globalThis.__aiph_logs.length }; },\n"
    "    taintStatus: function() { return { tainted: false, level: 'clean' }; },\n"
    "    yieldStatus: function() { return { yielded: false }; }\n"
    "  };\n"
    "})();\n";

int32_t aiph_qjs_version(uint8_t *out_buf, size_t out_cap) {
    const char *ver = "quickjs-ng";
    size_t len = strlen(ver);
    if (out_buf == NULL || out_cap == 0) {
        return (int32_t)len;
    }
    size_t n = len < out_cap ? len : out_cap;
    memcpy(out_buf, ver, n);
    return (int32_t)n;
}

uint64_t aiph_qjs_session_open(uint64_t max_memory_bytes) {
    size_t mem_limit = max_memory_bytes == 0
        ? AIPH_QJS_DEFAULT_MEM_LIMIT
        : (size_t)max_memory_bytes;

    JSRuntime *rt = JS_NewRuntime();
    if (rt == NULL) {
        return 0;
    }
    JS_SetMemoryLimit(rt, mem_limit);
    JS_SetMaxStackSize(rt, AIPH_QJS_DEFAULT_STACK_LIMIT);

    JSContext *ctx = JS_NewContext(rt);
    if (ctx == NULL) {
        JS_FreeRuntime(rt);
        return 0;
    }

    JSValue boot = JS_Eval(ctx, BOOTSTRAP_JS, strlen(BOOTSTRAP_JS), "<bootstrap>", JS_EVAL_TYPE_GLOBAL);
    JS_FreeValue(ctx, boot);

    qjs_lock();
    uint64_t handle = 0;
    for (int i = 0; i < AIPH_QJS_MAX_SLOTS; i++) {
        if (!g_slots[i].in_use) {
            g_slots[i].in_use = true;
            g_slots[i].rt = rt;
            g_slots[i].ctx = ctx;
            g_slots[i].deadline_ms = 0;
            g_slots[i].timed_out = false;
            g_slots[i].eval_count = 0;
            g_slots[i].max_memory_bytes = mem_limit;
            JS_SetInterruptHandler(rt, qjs_interrupt_cb, &g_slots[i]);
            handle = (uint64_t)(i + 1);
            break;
        }
    }
    qjs_unlock();

    if (handle == 0) {
        JS_FreeContext(ctx);
        JS_FreeRuntime(rt);
    }
    return handle;
}

void aiph_qjs_session_close(uint64_t handle) {
    if (handle == 0 || handle > AIPH_QJS_MAX_SLOTS) {
        return;
    }
    JSRuntime *rt = NULL;
    JSContext *ctx = NULL;
    qjs_lock();
    aiph_qjs_slot_t *slot = &g_slots[handle - 1];
    if (slot->in_use) {
        rt = slot->rt;
        ctx = slot->ctx;
        memset(slot, 0, sizeof(*slot));
    }
    qjs_unlock();
    if (ctx != NULL) {
        JS_FreeContext(ctx);
    }
    if (rt != NULL) {
        JS_FreeRuntime(rt);
    }
}

uint64_t aiph_qjs_session_memory_bytes(uint64_t handle) {
    if (handle == 0 || handle > AIPH_QJS_MAX_SLOTS) {
        return 0;
    }
    uint64_t used = 0;
    qjs_lock();
    aiph_qjs_slot_t *slot = &g_slots[handle - 1];
    if (slot->in_use && slot->rt != NULL) {
        JSMemoryUsage mu;
        JS_ComputeMemoryUsage(slot->rt, &mu);
        used = mu.malloc_size > 0 ? (uint64_t)mu.malloc_size : 0;
    }
    qjs_unlock();
    return used;
}

/* Return codes:
 *   0  = ok (out_buf holds JSON-encoded value)
 *  -1  = invalid handle / args
 *  -2  = JS exception (out_buf holds exception message)
 *  -3  = timeout interrupted
 *  -4  = memory limit exceeded
 *  -5  = SCRIPT_ASYNC_UNSUPPORTED (Promise returned)
 */
int32_t aiph_qjs_session_eval(
    uint64_t handle,
    const uint8_t *code_ptr,
    size_t code_len,
    uint64_t timeout_ms,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
) {
    if (out_len != NULL) {
        *out_len = 0;
    }
    if (handle == 0 || handle > AIPH_QJS_MAX_SLOTS || code_ptr == NULL) {
        return -1;
    }
    char *code_z = (char *)malloc(code_len + 1);
    if (code_z == NULL) {
        return -4;
    }
    memcpy(code_z, code_ptr, code_len);
    code_z[code_len] = '\0';

    int32_t rc = 0;
    qjs_lock();
    aiph_qjs_slot_t *slot = &g_slots[handle - 1];
    if (!slot->in_use || slot->ctx == NULL) {
        qjs_unlock();
        free(code_z);
        return -1;
    }
    uint64_t eff_timeout = timeout_ms == 0 ? AIPH_QJS_DEFAULT_TIMEOUT_MS : timeout_ms;
    slot->timed_out = false;
    slot->deadline_ms = monotonic_ms() + eff_timeout;
    slot->eval_count += 1;

    JSContext *ctx = slot->ctx;
    JSValue val = JS_Eval(ctx, code_z, code_len, "<phone_repl>", JS_EVAL_TYPE_GLOBAL);
    slot->deadline_ms = 0;

    if (JS_IsException(val)) {
        JSValue exc = JS_GetException(ctx);
        const char *msg = JS_ToCString(ctx, exc);
        if (slot->timed_out) {
            rc = -3;
            const char *tmsg = "QuickJS-NG evaluation exceeded timeout budget";
            write_buf(tmsg, strlen(tmsg), out_buf, out_cap, out_len);
        } else if (msg != NULL && strstr(msg, "out of memory") != NULL) {
            rc = -4;
            write_buf(msg, strlen(msg), out_buf, out_cap, out_len);
        } else {
            rc = -2;
            const char *em = msg != NULL ? msg : "JavaScript exception";
            write_buf(em, strlen(em), out_buf, out_cap, out_len);
        }
        if (msg != NULL) {
            JS_FreeCString(ctx, msg);
        }
        JS_FreeValue(ctx, exc);
    } else if (JS_IsPromise(val)) {
        JS_FreeValue(ctx, val);
        rc = -5;
        const char *amsg = "SCRIPT_ASYNC_UNSUPPORTED: Promises and async/await are disabled in synchronous sticky phone_repl";
        write_buf(amsg, strlen(amsg), out_buf, out_cap, out_len);
    } else if (JS_IsUndefined(val)) {
        const char *nul = "null";
        write_buf(nul, 4, out_buf, out_cap, out_len);
        JS_FreeValue(ctx, val);
    } else {
        JSValue json_val = JS_JSONStringify(ctx, val, JS_UNDEFINED, JS_UNDEFINED);
        if (!JS_IsException(json_val) && JS_IsString(json_val)) {
            size_t jlen = 0;
            const char *jstr = JS_ToCStringLen(ctx, &jlen, json_val);
            if (jstr != NULL) {
                write_buf(jstr, jlen, out_buf, out_cap, out_len);
                JS_FreeCString(ctx, jstr);
            } else {
                write_buf("null", 4, out_buf, out_cap, out_len);
            }
            JS_FreeValue(ctx, json_val);
        } else {
            if (JS_IsException(json_val)) {
                JSValue ignored = JS_GetException(ctx);
                JS_FreeValue(ctx, ignored);
            } else {
                JS_FreeValue(ctx, json_val);
            }
            size_t slen = 0;
            const char *s = JS_ToCStringLen(ctx, &slen, val);
            if (s != NULL) {
                write_buf(s, slen, out_buf, out_cap, out_len);
                JS_FreeCString(ctx, s);
            } else {
                write_buf("null", 4, out_buf, out_cap, out_len);
            }
        }
        JS_FreeValue(ctx, val);
    }

    qjs_unlock();
    free(code_z);
    return rc;
}
