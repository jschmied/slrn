#pragma once
#include <cstdint>
using Byte = std::uint8_t;
#ifdef __CUDACC__
#define WALK __host__ __device__ inline
#else
#define WALK inline
#endif
// [state, goal (8 for END), length, up to 63 letters] -> [state or 8, HIT, reads].
// code-major chunk table begins after the literal state-major 24-byte record.
struct Lane {
    const Byte *r;
    Byte *out, *trace;
    int x, g, n, j;
    WALK Lane(const Byte* row, Byte* dst, Byte* audit)
        : r(row), out(dst), trace(audit), x(row[0]), g(row[1]), n(row[2]), j(0) {
        out[0] = g == 8 ? x : 8;
        out[1] = out[2] = 0;
    }
    WALK int width(int k) const { return (g == 8 && j+k <= n) ? k : 1; }
    WALK int index(int w) const {
        if (w == 1) return x*3 + r[j+3];
        int code = 0;
        for (int i=0; i<w; ++i) code = 3*code + r[j+3+i];
        return 24 + 8*code + x;
    }
    WALK void advance(const Byte* table, int w, int next) {
        if (trace) {
            // Audit-only expansion of the intermediate END prefix. Keep the
            // actual chunk lookup as the last state, including in audit mode.
            int prev=x;
            for (int i=0; i<w-1; ++i) {
                prev=table[3*prev+r[j+i+3]];
                trace[j+i]=prev;
            }
            trace[j+w-1]=next;
        }
        x=next;
        j+=w;
        out[2]=j;
        if (x==g) {
            out[0]=x;
            out[1]=j;
            n=j;
        } else if (g==8) out[0]=x;
    }
};

WALK void walk(const Byte* table, const Byte* input, Byte* out, Byte* trace, int k) {
    Lane lane(input,out,trace);
    while (lane.j<lane.n) {
        int w=lane.width(k);
        lane.advance(table,w,table[lane.index(w)]);
    }
}
