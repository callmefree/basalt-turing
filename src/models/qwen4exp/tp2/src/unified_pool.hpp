// Unified variable-size byte-ring expert pool core (shared by GPU kernels and CPU tests).
// Active circular doubly-linked list of nodes partitions [lent16, cap16) in 16-byte units,
// ordered strictly by ascending off16 (wrapping once at cap16 -> lent16).
// Free holes have owner == -1 and ref == 0; adjacent non-wrapping free holes are coalesced.
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define UPOOL_HD __host__ __device__ __forceinline__
#else
#define UPOOL_HD inline
#endif

namespace fnx {

struct UnifiedRingView {
    char* base;                // device/host base pointer of the unified pool buffer
    uint32_t cap16;            // total pool capacity in 16-byte units
    int dcap;                  // descriptor array capacity
    uint32_t* off16;           // [dcap] node offset in 16-byte units
    uint32_t* len16;           // [dcap] node length in 16-byte units
    int* next;                 // [dcap] next node in byte-ordered circular ring
    int* prev;                 // [dcap] prev node in byte-ordered circular ring
    int* free_stack;           // [dcap] stack of unused node indices
    int* head;                 // [1] node index at off16 == *lent16
    int* hand;                 // [1] CLOCK hand node index (always an active node)
    int* free_top;             // [1] count of unused nodes on free_stack
    int* lent16;               // [1] lent prefix length in 16-byte units (cast to uint32_t)
    int* owner;                // [dcap] resident expert id (layer*NEXP+e), or -1 if free
    unsigned char* ref;        // [dcap] 0=evictable/free, 1=recent, 2=pinned, 3=unused
    int* slot_of;              // [NL*NEXP] node index, or -1
    const char** ep_gu;        // [NL*NEXP] live gate|up pointer
    const char** ep_dn;        // [NL*NEXP] live down pointer
    const char* const* host_gu;// [NL*NEXP] mapped pinned host gate|up pointer
    const char* const* host_dn;// [NL*NEXP] mapped pinned host down pointer
};

UPOOL_HD int upool_pop(int* free_stack, int* free_top) {
    const int t = *free_top - 1;
    *free_top = t;
    return free_stack[t];
}

UPOOL_HD void upool_push(int* free_stack, int* free_top, unsigned char* ref, int* owner, int s) {
    owner[s] = -1;
    ref[s] = 3;
    free_stack[(*free_top)++] = s;
}

UPOOL_HD void upool_evict_node(UnifiedRingView& r, int s) {
    const int o = r.owner[s];
    if (o >= 0) {
        r.slot_of[o] = -1;
        r.ep_gu[o] = r.host_gu[o];
        r.ep_dn[o] = r.host_dn[o];
        r.owner[s] = -1;
    }
    r.ref[s] = 0;
}

// Merge any adjacent non-wrapping free hole immediately to the right of free node s.
UPOOL_HD void upool_coalesce_right(UnifiedRingView& r, int h, int s) {
    if (r.owner[s] >= 0) return;
    while (r.next[s] != h && r.owner[r.next[s]] < 0) {
        const int nx = r.next[s];
        const int nx2 = r.next[nx];
        r.len16[s] += r.len16[nx];
        r.next[s] = nx2;
        r.prev[nx2] = s;
        if (*r.hand == nx) *r.hand = s;
        upool_push(r.free_stack, r.free_top, r.ref, r.owner, nx);
    }
}

// Allocate a contiguous span of `need16` (= gu16 + dn16) for expert `g` using CLOCK over [lent16, cap16).
// Returns the assigned node index (>= 0) with ref=2, or -1 if exhausted/corrupted.
UPOOL_HD int upool_alloc_one(UnifiedRingView& r, int g, uint32_t gu16, uint32_t dn16) {
    const uint32_t need16 = gu16 + dn16;
    const int h = *r.head;
    int cur = *r.hand;
    int span_start = -1;
    uint32_t span_off = 0, accum = 0;
    const int max_steps = 4 * r.dcap + 64;

    for (int step = 0; step < max_steps; ++step) {
        const unsigned char rf = r.ref[cur];
        const int nx_cur = r.next[cur];
        if (rf == 2) {
            span_start = -1;
            accum = 0;
            cur = nx_cur;
            continue;
        }
        if (rf == 1) {
            r.ref[cur] = 0;
            span_start = -1;
            accum = 0;
            cur = nx_cur;
            continue;
        }
        // rf == 0 (free hole or evictable live expert)
        if (span_start < 0) {
            span_start = cur;
            span_off = r.off16[cur];
            accum = 0;
        }
        accum += r.len16[cur];
        if (accum >= need16) {
            const uint32_t rem16 = accum - need16;
            const int after = r.next[cur];
            // Evict all live experts in [span_start .. cur] and return strict interior nodes to free_stack.
            int x = span_start;
            for (;;) {
                upool_evict_node(r, x);
                if (x == cur) break;
                const int nx = r.next[x];
                if (x != span_start) upool_push(r.free_stack, r.free_top, r.ref, r.owner, x);
                x = nx;
            }
            int next_hand = after;
            if (after == span_start) {
                // Entire ring was a single span (degenerate tiny-ring case); leave no dangling links.
                if (rem16 == 0) {
                    if (cur != span_start) upool_push(r.free_stack, r.free_top, r.ref, r.owner, cur);
                    r.next[span_start] = span_start;
                    r.prev[span_start] = span_start;
                    next_hand = span_start;
                } else {
                    const int hole = (cur != span_start) ? cur : upool_pop(r.free_stack, r.free_top);
                    r.off16[hole] = span_off + need16;
                    r.len16[hole] = rem16;
                    r.owner[hole] = -1;
                    r.ref[hole] = 0;
                    r.next[span_start] = hole;
                    r.prev[hole] = span_start;
                    r.next[hole] = span_start;
                    r.prev[span_start] = hole;
                    next_hand = hole;
                }
            } else if (rem16 == 0) {
                if (cur != span_start) upool_push(r.free_stack, r.free_top, r.ref, r.owner, cur);
                r.next[span_start] = after;
                r.prev[after] = span_start;
                next_hand = after;
            } else if (cur != span_start) {
                // Reuse cur as the remainder hole node (no free_stack pop needed).
                r.off16[cur] = span_off + need16;
                r.len16[cur] = rem16;
                r.owner[cur] = -1;
                r.ref[cur] = 0;
                r.next[span_start] = cur;
                r.prev[cur] = span_start;
                r.next[cur] = after;
                r.prev[after] = cur;
                upool_coalesce_right(r, h, cur);
                next_hand = cur;
            } else if (after != h && r.owner[after] < 0) {
                // Extend existing free right neighbor backward instead of popping a new node.
                r.off16[after] -= rem16;
                r.len16[after] += rem16;
                next_hand = after;
            } else {
                const int hole = upool_pop(r.free_stack, r.free_top);
                r.off16[hole] = span_off + need16;
                r.len16[hole] = rem16;
                r.owner[hole] = -1;
                r.ref[hole] = 0;
                r.next[span_start] = hole;
                r.prev[hole] = span_start;
                r.next[hole] = after;
                r.prev[after] = hole;
                next_hand = hole;
            }
            r.off16[span_start] = span_off;
            r.len16[span_start] = need16;
            r.owner[span_start] = g;
            r.ref[span_start] = 2;
            r.slot_of[g] = span_start;
            char* at = r.base + (size_t) span_off * 16;
            r.ep_gu[g] = at;
            r.ep_dn[g] = at + (size_t) gu16 * 16;
            *r.hand = next_hand;
            return span_start;
        }
        if (nx_cur == h) {
            // Never span across the physical buffer wrap [cap16 -> lent16].
            span_start = -1;
            accum = 0;
        }
        cur = nx_cur;
    }
    return -1;
}

// Lend prefix [from16, to16) (to16 > from16) to the K/V pool. Caller guarantees to16 < cap16.
UPOOL_HD void upool_lend(UnifiedRingView& r, uint32_t to16) {
    int h = *r.head;
    const int tail = r.prev[h];
    while (r.off16[h] < to16) {
        const uint32_t end16 = r.off16[h] + r.len16[h];
        upool_evict_node(r, h);
        if (end16 <= to16) {
            const int nx = r.next[h];
            r.prev[nx] = tail;
            r.next[tail] = nx;
            if (*r.hand == h) *r.hand = nx;
            upool_push(r.free_stack, r.free_top, r.ref, r.owner, h);
            h = nx;
        } else {
            // Straddling node: shrink head in place to a free hole [to16, end16).
            r.off16[h] = to16;
            r.len16[h] = end16 - to16;
            r.owner[h] = -1;
            r.ref[h] = 0;
            *r.head = h;
            upool_coalesce_right(r, h, h);
            break;
        }
    }
    *r.head = h;
    *r.lent16 = (int) to16;
}

// Reclaim prefix [to16, from16) (to16 < from16) back into the active ring as free space.
UPOOL_HD void upool_reclaim(UnifiedRingView& r, uint32_t from16, uint32_t to16) {
    const uint32_t add16 = from16 - to16;
    const int h = *r.head;
    if (r.owner[h] < 0) {
        r.off16[h] = to16;
        r.len16[h] += add16;
    } else {
        const int tail = r.prev[h];
        const int node = upool_pop(r.free_stack, r.free_top);
        r.off16[node] = to16;
        r.len16[node] = add16;
        r.owner[node] = -1;
        r.ref[node] = 0;
        r.next[tail] = node;
        r.prev[node] = tail;
        r.next[node] = h;
        r.prev[h] = node;
        *r.head = node;
    }
    *r.lent16 = (int) to16;
}

}  // namespace fnx
