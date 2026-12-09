/*
 * hls_launch_audit: a CUPTI injection library that records every kernel a CUDA process runs.
 *
 * Loaded by the CUDA driver at cuInit when CUDA_INJECTION64_PATH names this file; the
 * driver then calls InitializeInjection. The library enables CUPTI's activity records for
 * kernels (host-launched and graph-launched: CONCURRENT_KERNEL; device-launched: CDP_KERNEL),
 * stamps them on CLOCK_MONOTONIC (the clock the HLS driver stamps its requests with), and
 * appends them to $HLS_LAUNCH_AUDIT_DIR/kernels-<pid>.bin as fixed 32-byte records, with
 * metadata lines in meta-<pid>.jsonl. hls/launch_audit/records.py is the reader and states
 * the format.
 *
 * Activity tracing needs no performance-counter permission, so it works in a container
 * without CAP_SYS_ADMIN.
 *
 * Environment:
 *   HLS_LAUNCH_AUDIT_DIR          where to write (required; without it the library does nothing)
 *   HLS_LAUNCH_AUDIT_FLUSH_MS     how often buffers are flushed to disk (default 500)
 *   HLS_LAUNCH_AUDIT_MAX_RECORDS  per-process record cap (default 50,000,000, 1.6 GB)
 */

#define _GNU_SOURCE
#include <cupti.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef HLS_KERNEL_RECORD
#define HLS_KERNEL_RECORD CUpti_ActivityKernel11
#endif

#define BUFFER_BYTES (8u << 20)
#define KIND_KERNEL 1u
#define KIND_CDP 2u

typedef struct {
    uint64_t start_ns;
    uint64_t end_ns;
    uint32_t device;
    uint32_t kind;
    uint32_t graph_id;
    uint32_t pid;
} __attribute__((packed)) hls_record;

_Static_assert(sizeof(hls_record) == 32, "record layout is part of the file format");

static int g_records_fd = -1;
static int g_meta_fd = -1;
static uint32_t g_pid;
static uint64_t g_written;
static uint64_t g_max_records = 50000000ull;
static int g_overflowed;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static volatile int g_stop;

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t CUPTIAPI timestamp_cb(void) { return monotonic_ns(); }

static void write_all(int fd, const void *data, size_t n) {
    const char *p = (const char *)data;
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return;
        }
        p += w;
        n -= (size_t)w;
    }
}

static void meta(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void meta(const char *fmt, ...) {
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line, sizeof line - 1, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n > (int)sizeof line - 2) n = (int)sizeof line - 2;
    line[n++] = '\n';
    write_all(g_meta_fd, line, (size_t)n);
}

static void CUPTIAPI buffer_requested(uint8_t **buffer, size_t *size, size_t *max_records) {
    *buffer = (uint8_t *)aligned_alloc(8, BUFFER_BYTES);
    *size = *buffer ? BUFFER_BYTES : 0;
    *max_records = 0;
}

static void CUPTIAPI buffer_completed(CUcontext ctx, uint32_t stream, uint8_t *buffer, size_t size,
                                      size_t valid) {
    (void)size;
    static hls_record out[4096];
    size_t n = 0;
    CUpti_Activity *rec = NULL;
    pthread_mutex_lock(&g_lock);
    while (cuptiActivityGetNextRecord(buffer, valid, &rec) == CUPTI_SUCCESS) {
        hls_record r = {0};
        if (rec->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || rec->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            const HLS_KERNEL_RECORD *k = (const HLS_KERNEL_RECORD *)rec;
            r.start_ns = k->start;
            r.end_ns = k->end;
            r.device = k->deviceId;
            r.kind = KIND_KERNEL;
            r.graph_id = k->graphId;
        } else if (rec->kind == CUPTI_ACTIVITY_KIND_CDP_KERNEL) {
            const CUpti_ActivityCdpKernel *k = (const CUpti_ActivityCdpKernel *)rec;
            r.start_ns = k->start;
            r.end_ns = k->end;
            r.device = k->deviceId;
            r.kind = KIND_CDP;
        } else {
            continue;
        }
        r.pid = g_pid;
        if (g_written >= g_max_records) {
            if (!g_overflowed) {
                g_overflowed = 1;
                meta("{\"event\":\"overflow\",\"pid\":%u,\"records\":%llu}", g_pid,
                     (unsigned long long)g_written);
            }
            continue;
        }
        out[n++] = r;
        g_written++;
        if (n == sizeof out / sizeof out[0]) {
            write_all(g_records_fd, out, n * sizeof out[0]);
            n = 0;
        }
    }
    if (n) write_all(g_records_fd, out, n * sizeof out[0]);
    size_t dropped = 0;
    if (cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped) == CUPTI_SUCCESS && dropped)
        meta("{\"event\":\"dropped\",\"pid\":%u,\"count\":%zu}", g_pid, dropped);
    pthread_mutex_unlock(&g_lock);
    free(buffer);
}

static void *flusher(void *arg) {
    long ms = (long)(intptr_t)arg;
    struct timespec ts = {ms / 1000, (ms % 1000) * 1000000L};
    while (!g_stop) {
        nanosleep(&ts, NULL);
        cuptiActivityFlushAll(0);
    }
    return NULL;
}

static void on_exit_flush(void) {
    g_stop = 1;
    cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    meta("{\"event\":\"exit\",\"pid\":%u,\"records\":%llu,\"t\":%llu}", g_pid,
         (unsigned long long)g_written, (unsigned long long)monotonic_ns());
}

static int open_out(const char *dir, const char *stem, const char *ext) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s-%u.%s", dir, stem, g_pid, ext);
    return open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
}

#define CHECK(call)                                                                         \
    do {                                                                                    \
        CUptiResult _r = (call);                                                            \
        if (_r != CUPTI_SUCCESS) {                                                          \
            const char *_s = "?";                                                           \
            cuptiGetResultString(_r, &_s);                                                  \
            meta("{\"event\":\"error\",\"pid\":%u,\"call\":\"%s\",\"result\":\"%s\"}", g_pid, \
                 #call, _s);                                                                \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

int InitializeInjection(void) {
    const char *dir = getenv("HLS_LAUNCH_AUDIT_DIR");
    if (!dir || !*dir) return 1;
    g_pid = (uint32_t)getpid();
    const char *cap = getenv("HLS_LAUNCH_AUDIT_MAX_RECORDS");
    if (cap && *cap) g_max_records = strtoull(cap, NULL, 10);
    const char *flush = getenv("HLS_LAUNCH_AUDIT_FLUSH_MS");
    long flush_ms = (flush && *flush) ? strtol(flush, NULL, 10) : 500;
    if (flush_ms <= 0) flush_ms = 500;

    g_meta_fd = open_out(dir, "meta", "jsonl");
    g_records_fd = open_out(dir, "kernels", "bin");
    if (g_meta_fd < 0 || g_records_fd < 0) return 1;

    CHECK(cuptiActivityRegisterTimestampCallback(timestamp_cb));
    CHECK(cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed));
    CHECK(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    /* Device-side launches. Not every driver supports the kind; a refusal is recorded, and a
       server that relies on dynamic parallelism then shows up as unobserved work. */
    if (cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CDP_KERNEL) != CUPTI_SUCCESS)
        meta("{\"event\":\"warning\",\"pid\":%u,\"detail\":\"CDP_KERNEL activity unavailable\"}", g_pid);

    meta("{\"event\":\"init\",\"pid\":%u,\"clock\":\"CLOCK_MONOTONIC\",\"t\":%llu,\"record_bytes\":%zu}",
         g_pid, (unsigned long long)monotonic_ns(), sizeof(hls_record));
    atexit(on_exit_flush);
    pthread_t t;
    if (pthread_create(&t, NULL, flusher, (void *)(intptr_t)flush_ms) == 0) pthread_detach(t);
    return 1;
}
