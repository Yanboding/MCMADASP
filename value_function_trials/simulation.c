// Simulation of the greedy policy, coupled rollouts and least-squares gradients for train.py.
// Trial code: compiled with -march=native on the machine that runs it (needs AVX-512 VNNI).
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define I 18
#define N 20
#define H 56
#define X (H + I)
#define A (N * I)
#define MAXM 2048
#define TAB 65

void set_threads(int n) { omp_set_num_threads(n); }
static int entries[I], offset[I][H];
static float waiting_of_type[I][N];
static float slots[I][H], waiting_cost[N][I], overtime_cost[2 * H], postponing[I], CR, CAP;
static double GAMMA;
static float MOST = 0;
void set_problem(const int *n_entries, const int *offs, const float *sl, const float *wc, const float *oc, const float *pc, float cr, float co,
                 double gamma) {
    for (int i = 0; i < I; i++) {
        entries[i] = n_entries[i];
        for (int j = 0; j < H; j++) {
            offset[i][j] = offs[i * H + j];
            slots[i][j] = sl[i * H + j];
        }
        postponing[i] = pc[i];
    }
    memcpy(waiting_cost, wc, sizeof(waiting_cost));
    memset(overtime_cost, 0, sizeof(overtime_cost));
    memcpy(overtime_cost, oc, H * sizeof(float));
    for (int i = 0; i < I; i++)
        for (int d = 0; d < N; d++) waiting_of_type[i][d] = waiting_cost[d][i];
    CR = cr;
    CAP = cr + co;
    GAMMA = gamma;
    MOST = 0;
    for (int i = 0; i < I; i++)
        for (int j = 0; j < entries[i]; j++)
            if (slots[i][j] > MOST) MOST = slots[i][j];
}
// score of an atomic action = -(kappa * atomic cost + value of the state after it); value = out' relu(W' x + WV' (x - CR)+ + b) + lin' x + lv' (x - CR)+
// D, dl: change of the units and of the linear part by each atomic action (row A: ending the period); Dq, WVq, outq: 16-bit copies for the simulation
typedef struct {
    int M;
    float kappa;
    const float *W, *b, *out, *lin, *D, *dl, *WV, *lv;
    const int16_t *Dq, *WVq, *outq;
    const float *scale;
    float unit;
} Net;

static inline uint64_t next_random(uint64_t *r) {
    uint64_t z = (*r += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
void prepare(int M, const float *W, const float *lin, float *D, float *dl) {
#pragma omp parallel for schedule(static)
    for (int a = 0; a < A; a++) {
        int i = a % I, d = a / I;
        float *row = D + (size_t)a * M;
        for (int h = 0; h < M; h++) row[h] = -W[(size_t)(H + i) * M + h];
        float l = -lin[H + i];
        for (int e = 0; e < entries[i]; e++) {
            int k = d + offset[i][e];
            float s = slots[i][e];
            const float *wk = W + (size_t)k * M;
            for (int h = 0; h < M; h++) row[h] += s * wk[h];
            l += s * lin[k];
        }
        dl[a] = l;
    }
}
static inline void hidden_v(const Net *net, const float *x, float *p) {
    for (int k = 0; k < H; k++)
        if (x[k] > CR) {
            float v = x[k] - CR;
            const float *w = net->WV + (size_t)k * net->M;
            for (int h = 0; h < net->M; h++) p[h] += v * w[h];
        }
}
static inline void hidden(const Net *net, const float *x, float *p) {
    int M = net->M;
    memcpy(p, net->b, M * sizeof(float));
    for (int k = 0; k < X; k++)
        if (x[k] != 0) {
            float v = x[k];
            const float *w = net->W + (size_t)k * M;
            for (int h = 0; h < M; h++) p[h] += v * w[h];
        }
    hidden_v(net, x, p);
}
static inline float relu_dot(const float *p, const float *d, const float *out, int M) {  // M a multiple of 64
    __m512 zero = _mm512_setzero_ps(), t0 = zero, t1 = zero, t2 = zero, t3 = zero;
    for (int h = 0; h < M; h += 64) {
        t0 = _mm512_fmadd_ps(_mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(p + h), _mm512_loadu_ps(d + h)), zero), _mm512_loadu_ps(out + h), t0);
        t1 = _mm512_fmadd_ps(_mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(p + h + 16), _mm512_loadu_ps(d + h + 16)), zero),
                             _mm512_loadu_ps(out + h + 16), t1);
        t2 = _mm512_fmadd_ps(_mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(p + h + 32), _mm512_loadu_ps(d + h + 32)), zero),
                             _mm512_loadu_ps(out + h + 32), t2);
        t3 = _mm512_fmadd_ps(_mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(p + h + 48), _mm512_loadu_ps(d + h + 48)), zero),
                             _mm512_loadu_ps(out + h + 48), t3);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(t0, t1), _mm512_add_ps(t2, t3)));
}
static inline float booking_cost(const float *x, int d, int i) {
    float c = waiting_cost[d][i];
    for (int e = 0; e < entries[i]; e++) {
        int k = d + offset[i][e];
        float load = x[k] + slots[i][e];
        if (load > CAP + 1e-3f) return -1;
        float over = load - CR;
        if (over > 0) c += overtime_cost[k] * (x[k] > CR ? slots[i][e] : over);
    }
    return c;
}
static inline int last_full_day(const float *x) {
    __m512 limit = _mm512_set1_ps(CR - MOST);
    int last = -1;
    for (int k = 0; k < H; k += 16) {
        int m = H - k >= 16 ? 0xffff : (1 << (H - k)) - 1;
        int on = _mm512_mask_cmp_ps_mask(m, _mm512_maskz_loadu_ps(m, x + k), limit, _CMP_GT_OQ);
        if (on) last = k + 31 - __builtin_clz(on);
    }
    return last;
}
static inline void type_costs(const float *x, int i, float *c, int last) {
    float top[N];
    for (int d = 0; d < N; d++) {
        c[d] = waiting_of_type[i][d];
        top[d] = 0;
    }
    for (int e = 0; e < entries[i] && offset[i][e] <= last; e++) {
        const float *l = x + offset[i][e], *o = overtime_cost + offset[i][e];
        float s = slots[i][e];
        for (int d = 0; d < N; d++) {
            float load = l[d] + s, over = load - CR;
            over = over > 0 ? over : 0;
            over = over < s ? over : s;
            c[d] += o[d] * over;
            top[d] = load > top[d] ? load : top[d];
        }
    }
    for (int d = 0; d < N; d++) c[d] = top[d] > CAP + 1e-3f ? -1.0f : c[d];
}
typedef struct {
    int n;
    const float *row[H];
    float slots[H], linear;
    int day[H];
} Extra;
static inline void extra_slots(const Net *net, const float *x, int d, int i, Extra *z) {
    z->n = 0;
    z->linear = 0;
    for (int e = 0; e < entries[i]; e++) {
        int k = d + offset[i][e];
        float s = slots[i][e], over = x[k] + s - CR;
        if (over > 0) {
            over = over < s ? over : s;
            z->row[z->n] = net->WV + (size_t)k * net->M;
            z->day[z->n] = k;
            z->slots[z->n++] = over;
            z->linear += over * net->lv[k];
        }
    }
}
static inline float relu_dot_extra(const float *p, const float *d, const float *out, int M, const Extra *z) {
    if (!z->n) return relu_dot(p, d, out, M);
    __m512 zero = _mm512_setzero_ps(), t0 = zero, t1 = zero;
    for (int h = 0; h < M; h += 32) {
        __m512 a = _mm512_add_ps(_mm512_loadu_ps(p + h), _mm512_loadu_ps(d + h)),
               b = _mm512_add_ps(_mm512_loadu_ps(p + h + 16), _mm512_loadu_ps(d + h + 16));
        for (int j = 0; j < z->n; j++) {
            __m512 v = _mm512_set1_ps(z->slots[j]);
            a = _mm512_fmadd_ps(v, _mm512_loadu_ps(z->row[j] + h), a);
            b = _mm512_fmadd_ps(v, _mm512_loadu_ps(z->row[j] + h + 16), b);
        }
        t0 = _mm512_fmadd_ps(_mm512_max_ps(a, zero), _mm512_loadu_ps(out + h), t0);
        t1 = _mm512_fmadd_ps(_mm512_max_ps(b, zero), _mm512_loadu_ps(out + h + 16), t1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(t0, t1));
}
static inline void advance(const Net *net, const float *x, float *p, int a) {
    int M = net->M;
    const float *d = net->D + (size_t)a * M;
    Extra z;
    extra_slots(net, x, a / I, a % I, &z);
    for (int h = 0; h < M; h++) p[h] += d[h];
    for (int j = 0; j < z.n; j++) {
        float v = z.slots[j];
        const float *w = z.row[j];
        for (int h = 0; h < M; h++) p[h] += v * w[h];
    }
}
static inline int value_choice(const Net *net, const float *x, const float *p, float *cost) {
    int best = -1, M = net->M;
    float value = 1e30f, c[N];
    int last = last_full_day(x);
    for (int i = 0; i < I; i++)
        if (x[H + i] >= 0.5f) {
            type_costs(x, i, c, last);
            for (int d = 0; d < N; d++)
                if (c[d] >= 0) {
                    int a = d * I + i;
                    Extra z;
                    extra_slots(net, x, d, i, &z);
                    float q = net->kappa * c[d] + net->dl[a] + z.linear + relu_dot_extra(p, net->D + (size_t)a * M, net->out, M, &z);
                    if (q < value) {
                        value = q;
                        best = a;
                        *cost = c[d];
                    }
                }
        }
    return best;
}
static inline void book(float *x, int d, int i) {
    for (int e = 0; e < entries[i]; e++) x[d + offset[i][e]] += slots[i][e];
    x[H + i] -= 1;
}
typedef struct {
    int n[N], day[N][H];
    float slots[N][H];
} Over;
static inline void type_costs_over(const float *x, int i, float *c, int last, Over *z) {
    float top[N] = {0};
    memcpy(c, waiting_of_type[i], N * 4);
    memset(z->n, 0, sizeof(z->n));
    __m512 cr = _mm512_set1_ps(CR), zero = _mm512_setzero_ps();
    __mmask16 rest = (1 << (N - 16)) - 1;
    __m512 c0 = _mm512_loadu_ps(c), c1 = _mm512_maskz_loadu_ps(rest, c + 16), t0 = zero, t1 = zero;
    for (int e = 0; e < entries[i] && offset[i][e] <= last; e++) {
        int k = offset[i][e];
        __m512 s = _mm512_set1_ps(slots[i][e]), l0 = _mm512_add_ps(_mm512_loadu_ps(x + k), s),
               l1 = _mm512_add_ps(_mm512_maskz_loadu_ps(rest, x + k + 16), s);
        __m512 o0 = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(l0, cr), zero), s), o1 = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(l1, cr), zero), s);
        t0 = _mm512_max_ps(t0, l0);
        t1 = _mm512_max_ps(t1, l1);
        c0 = _mm512_fmadd_ps(o0, _mm512_loadu_ps(overtime_cost + k), c0);
        c1 = _mm512_fmadd_ps(o1, _mm512_maskz_loadu_ps(rest, overtime_cost + k + 16), c1);
        unsigned bits = _mm512_cmp_ps_mask(o0, zero, _CMP_GT_OQ) | ((unsigned)_mm512_mask_cmp_ps_mask(rest, o1, zero, _CMP_GT_OQ) << 16);
        if (bits) {
            float o[32];
            _mm512_storeu_ps(o, o0);
            _mm512_storeu_ps(o + 16, o1);
            while (bits) {
                int d = __builtin_ctz(bits);
                bits &= bits - 1;
                int j = z->n[d]++;
                z->day[d][j] = d + k;
                z->slots[d][j] = o[d];
            }
        }
    }
    __m512 cap = _mm512_set1_ps(CAP + 1e-3f), no = _mm512_set1_ps(-1);
    c0 = _mm512_mask_mov_ps(c0, _mm512_cmp_ps_mask(t0, cap, _CMP_GT_OQ), no);
    c1 = _mm512_mask_mov_ps(c1, _mm512_cmp_ps_mask(t1, cap, _CMP_GT_OQ), no);
    _mm512_storeu_ps(c, c0);
    _mm512_mask_storeu_ps(c + 16, rest, c1);
    (void)top;
}
void quantize(int M, const float *D, const float *WV, const float *out, const float *scale, float unit, int16_t *Dq, int16_t *WVq, int16_t *outq) {
#define ROUND(z) (int16_t) lrintf(fminf(fmaxf(z, -32767), 32767))
    for (int a = 0; a < A; a++)
        for (int h = 0; h < M; h++) Dq[(size_t)a * M + h] = ROUND(D[(size_t)a * M + h] * scale[h]);
    for (int k = 0; k < H; k++)
        for (int h = 0; h < M; h++) WVq[(size_t)k * M + h] = ROUND(WV[(size_t)k * M + h] * scale[h]);
    for (int h = 0; h < M; h++) outq[h] = ROUND(out[h] / scale[h] * unit);
}
static inline void hidden_blocks(const Net *net, const float *x, float *p) {
    int M = net->M, n = 0;
    const float *row[X + H];
    __m512 v[X + H];
    for (int k = 0; k < X; k++)
        if (x[k] != 0) {
            row[n] = net->W + (size_t)k * M;
            v[n++] = _mm512_set1_ps(x[k]);
        }
    for (int k = 0; k < H; k++)
        if (x[k] > CR) {
            row[n] = net->WV + (size_t)k * M;
            v[n++] = _mm512_set1_ps(x[k] - CR);
        }
    for (int h = 0; h < M; h += 128) {
        __m512 t[8];
        for (int j = 0; j < 8; j++) t[j] = _mm512_loadu_ps(net->b + h + 16 * j);
        for (int r = 0; r < n; r++) {
            const float *w = row[r] + h;
            __m512 u = v[r];
            t[0] = _mm512_fmadd_ps(u, _mm512_loadu_ps(w), t[0]);
            t[1] = _mm512_fmadd_ps(u, _mm512_loadu_ps(w + 16), t[1]);
            t[2] = _mm512_fmadd_ps(u, _mm512_loadu_ps(w + 32), t[2]);
            t[3] = _mm512_fmadd_ps(u, _mm512_loadu_ps(w + 48), t[3]);
            t[4] = _mm512_fmadd_ps(u, _mm512_loadu_ps(w + 64), t[4]);
            t[5] = _mm512_fmadd_ps(u, _mm512_loadu_ps(w + 80), t[5]);
            t[6] = _mm512_fmadd_ps(u, _mm512_loadu_ps(w + 96), t[6]);
            t[7] = _mm512_fmadd_ps(u, _mm512_loadu_ps(w + 112), t[7]);
        }
        for (int j = 0; j < 8; j++) _mm512_store_ps(p + h + 16 * j, t[j]);
    }
}
static inline void add_many(__m512i a, __m512i b, __m512i c, __m512i d, int32_t *v) {
    __m512i ab = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b)),
            cd = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
    __m512i s = _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
    __m256i h = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
    _mm_storeu_si128((__m128i *)v, _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
}
static inline void int_values(const int16_t *p, const int16_t *const *rows, int n, const int16_t *out, int B, int32_t *v) {
    __m512i zero = _mm512_setzero_si512();
    for (int j = 0; j < n; j += 8) {
        const int16_t *const *r = rows + j;
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero, t5 = zero, t6 = zero, t7 = zero;
        for (int b = 0; b < B; b++) {
            __m512i y = _mm512_load_si512(p + 32 * b), o = _mm512_load_si512(out + 32 * b);
#define ONEQ(t, k) t = _mm512_dpwssd_epi32(t, _mm512_max_epi16(_mm512_adds_epi16(y, _mm512_load_si512(r[k] + 32 * b)), zero), o);
            ONEQ(t0, 0) ONEQ(t1, 1) ONEQ(t2, 2) ONEQ(t3, 3) ONEQ(t4, 4) ONEQ(t5, 5) ONEQ(t6, 6) ONEQ(t7, 7)
        }
        add_many(t0, t1, t2, t3, v + j);
        add_many(t4, t5, t6, t7, v + j + 4);
    }
}
static inline void next_day(float *x) {
    memmove(x, x + 1, (H - 1) * sizeof(float));
    x[H - 1] = 0;
}
static inline double postponed(const float *x) {
    double t = 0;
    for (int i = 0; i < I; i++) t += x[H + i] * postponing[i];
    return t;
}
static double finish_period(const Net *net, float *x, long *early) {
    int M = net->M, B = M / 32;
    double total = 0;
    float p[MAXM] __attribute__((aligned(64)));
    int16_t q[MAXM] __attribute__((aligned(64)));
    hidden_blocks(net, x, p);
    for (int b = 0; b < B; b++) {
        __m256i a0 = _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(p + 32 * b), _mm512_loadu_ps(net->scale + 32 * b)))),
                a1 = _mm512_cvtsepi32_epi16(
                    _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(p + 32 * b + 16), _mm512_loadu_ps(net->scale + 32 * b + 16))));
        _mm512_store_si512(q + 32 * b, _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1));
    }
    static const int16_t none[MAXM] __attribute__((aligned(64))) = {0};
    const int16_t *list[A + 16];
    int32_t v[A + 16];
    float paid[A + 16];
    int name[A + 16], more[A];
    static __thread Over over[I];
    float c[I][N];
    float back = 1 / net->unit;
    __m512i zero = _mm512_setzero_si512();
    for (;;) {
        int last = last_full_day(x), best = -1, n = 1, m = 0;
        float value = 1e30f;
        list[0] = none;
        name[0] = -1;
        for (int i = 0; i < I; i++)
            if (x[H + i] >= 0.5f) {
                type_costs_over(x, i, c[i], last, &over[i]);
                for (int d = 0; d < N; d++)
                    if (c[i][d] >= 0) {
                        int a = d * I + i;
                        if (over[i].n[d]) more[m++] = a;
                        else {
                            list[n] = net->Dq + (size_t)a * M;
                            paid[n] = net->kappa * c[i][d] + net->dl[a];
                            name[n++] = a;
                        }
                    }
            }
        if (n == 1 && !m) break;
        list[n] = net->Dq + (size_t)A * M;
        paid[n] = net->kappa * (float)postponed(x) + net->dl[A];
        name[n++] = A;
        for (int j = n; j < ((n + 7) & ~7); j++) list[j] = none;
        int_values(q, list, n, net->outq, B, v);
        int32_t level = v[0];
        for (int j = 1; j < n; j++) {
            float u = paid[j] + back * (float)(int32_t)((uint32_t)v[j] - (uint32_t)level);
            if (u < value) {
                value = u;
                best = name[j];
            }
        }
        for (int j = 0; j < m; j++) {
            int a = more[j], i = a % I, d = a / I;
            const Over *w = &over[i];
            const int16_t *row[4 * H];
            int r = 0;
            float u = net->kappa * c[i][d] + net->dl[a];
            for (int e = 0; e < w->n[d]; e++) {
                int k = w->day[d][e], s = (int)w->slots[d][e];
                u += s * net->lv[k];
                for (int g = 0; g < s; g++) row[r++] = net->WVq + (size_t)k * M;
            }
            const int16_t *base = net->Dq + (size_t)a * M;
            __m512i t0 = zero, t1 = zero;
            for (int b = 0; b < B; b += 2) {
                __m512i y0 = _mm512_adds_epi16(_mm512_load_si512(q + 32 * b), _mm512_load_si512(base + 32 * b)),
                        y1 = _mm512_adds_epi16(_mm512_load_si512(q + 32 * b + 32), _mm512_load_si512(base + 32 * b + 32));
                for (int e = 0; e < r; e++) {
                    y0 = _mm512_adds_epi16(y0, _mm512_load_si512(row[e] + 32 * b));
                    y1 = _mm512_adds_epi16(y1, _mm512_load_si512(row[e] + 32 * b + 32));
                }
                t0 = _mm512_dpwssd_epi32(t0, _mm512_max_epi16(y0, zero), _mm512_load_si512(net->outq + 32 * b));
                t1 = _mm512_dpwssd_epi32(t1, _mm512_max_epi16(y1, zero), _mm512_load_si512(net->outq + 32 * b + 32));
            }
            u += back * (float)(int32_t)((uint32_t)_mm512_reduce_add_epi32(_mm512_add_epi32(t0, t1)) - (uint32_t)level);
            if (u < value) {
                value = u;
                best = a;
            }
        }
        if (best == A) {
            if (early) ++*early;
            break;
        }
        int i = best % I, d = best / I;
        total += c[i][d];
        const int16_t *full = net->Dq + (size_t)best * M;
        for (int b = 0; b < B; b++) {
            __m512i y = _mm512_adds_epi16(_mm512_load_si512(q + 32 * b), _mm512_load_si512(full + 32 * b));
            const Over *w = &over[i];
            for (int e = 0; e < w->n[d]; e++)
                for (int g = 0; g < (int)w->slots[d][e]; g++)
                    y = _mm512_adds_epi16(y, _mm512_load_si512(net->WVq + (size_t)w->day[d][e] * M + 32 * b));
            _mm512_store_si512(q + 32 * b, y);
        }
        book(x, d, i);
    }
    return total + postponed(x);
}
static inline void arrive(float *x, const uint8_t *w) {
    for (int i = 0; i < I; i++) x[H + i] += w[i];
}
void path_costs(const Net *net, int n, const float *states, const int *lengths, const long *at, const uint8_t *arrivals, const double *factors,
                double *costs, long *early) {
    long ended = 0;
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : ended)
    for (int s = 0; s < n; s++) {
        float x[X];
        memcpy(x, states + (size_t)s * X, sizeof(x));
        double t = 0;
        long e = 0;
        for (int j = 0; j < lengths[s]; j++) {
            t += (factors ? factors[at[s] + j] : 1) * finish_period(net, x, &e);
            next_day(x);
            if (j + 1 < lengths[s]) arrive(x, arrivals + (at[s] + j) * I);
        }
        costs[s] = t;
        ended += e;
    }
    *early = ended;
}
long visited_states(const Net *net, int n, const float *states, const int *lengths, const long *at, const uint8_t *arrivals, int interval,
                    const int *start, long capacity, float *out, int *own, int *path, int *period) {
    long written = 0;
    int M = net->M;
#pragma omp parallel for schedule(dynamic, 4)
    for (int s = 0; s < n; s++) {
        float x[X];
        memcpy(x, states + (size_t)s * X, sizeof(x));
        long rank = 0;
        float p[MAXM] __attribute__((aligned(64)));
        for (int j = 0; j < lengths[s]; j++) {
            hidden(net, x, p);
            for (;;) {
                float c_best = 0;
                int best = value_choice(net, x, p, &c_best);
                if (best < 0) break;
                Extra z;
                extra_slots(net, x, best / I, best % I, &z);
                float value = net->kappa * c_best + net->dl[best] + z.linear + relu_dot_extra(p, net->D + (size_t)best * M, net->out, M, &z),
                      end = net->kappa * (float)postponed(x) + net->dl[A] + relu_dot(p, net->D + (size_t)A * M, net->out, M);
                if (end < value) best = A;
                if (rank % interval == start[s]) {
                    long k;
#pragma omp atomic capture
                    k = written++;
                    if (k < capacity) {
                        memcpy(out + k * X, x, sizeof(x));
                        own[k] = best;
                        path[k] = s;
                        period[k] = j;
                    }
                }
                rank++;
                if (best == A) break;
                advance(net, x, p, best);
                book(x, best / I, best % I);
            }
            next_day(x);
            if (j + 1 < lengths[s]) arrive(x, arrivals + (at[s] + j) * I);
        }
    }
    return written;
}
// feasible atomic actions of a state (ending the period last), their atomic costs, and atomic cost + value of the state after them
static int scores(const Net *net, const float *x, int *list, float *cost, float *score) {
    int M = net->M, n = 0, last = last_full_day(x);
    float p[MAXM] __attribute__((aligned(64))), c[N];
    hidden(net, x, p);
    for (int i = 0; i < I; i++) {
        if (x[H + i] < 0.5f) continue;
        type_costs(x, i, c, last);
        for (int d = 0; d < N; d++) {
            if (c[d] < 0) continue;
            int a = d * I + i;
            Extra z;
            extra_slots(net, x, d, i, &z);
            list[n] = a;
            cost[n] = c[d];
            score[n++] = net->kappa * c[d] + net->dl[a] + z.linear + relu_dot_extra(p, net->D + (size_t)a * M, net->out, M, &z);
        }
    }
    list[n] = A;
    cost[n] = (float)postponed(x);
    score[n] = net->kappa * cost[n] + net->dl[A] + relu_dot(p, net->D + (size_t)A * M, net->out, M);
    return n + 1;
}
static int lowest(const float *score, int n) {
    int j = 0;
    for (int q = 1; q < n; q++)
        if (score[q] < score[j]) j = q;
    return j;
}

// atomic actions compared at every state: the greedy one first, ending the period, the `best` next best by score and `rest` others at random; best + rest + 2 places a state, empty places -1
void compared_actions(const Net *net, long S, const float *states, int best, int rest, uint64_t seed, int *action, float *cost) {
    int width = best + rest + 2;
#pragma omp parallel for schedule(dynamic, 64)
    for (long s = 0; s < S; s++) {
        int list[A + 1], n, m = 0, *out = action + s * width;
        float c[A + 1], score[A + 1], *paid = cost + s * width;
        uint64_t r = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(s + 1);
        n = scores(net, states + s * X, list, c, score);
        for (int q = 0; q < width; q++) out[q] = -1;
        for (int q = 0; q < width && n > 0; q++) {
            int j = q < best + 2 ? lowest(score, n) : (int)(next_random(&r) % n);
            if (q == 1)
                for (int k = 0; k < n; k++)
                    if (list[k] == A) j = k;
            out[m] = list[j];
            paid[m++] = c[j];
            n--;
            list[j] = list[n];
            c[j] = c[n];
            score[j] = score[n];
        }
    }
}

// the greedy action of `net` at every state and its atomic cost
void greedy_actions(const Net *net, long S, const float *states, int *action, float *cost) {
#pragma omp parallel for schedule(dynamic, 64)
    for (long s = 0; s < S; s++) {
        int list[A + 1];
        float c[A + 1], score[A + 1];
        int j = lowest(score, scores(net, states + s * X, list, c, score));
        action[s] = list[j];
        cost[s] = c[j];
    }
}

// the state after a listed atomic action and the greedy policy's rest of the period, before the arrivals of the next period; returns the cost
static double rest_of_period(const Net *net, const float *state, int a, float *x) {
    double t;
    memcpy(x, state, X * sizeof(float));
    if (a < A) {
        t = booking_cost(x, a / I, a % I);
        book(x, a / I, a % I);
        t += finish_period(net, x, 0);
    } else t = postponed(x);
    next_day(x);
    return t;
}
void one_period(const Net *net, long S, const float *states, const long *first, const int *action, double *cost, uint8_t *end) {
#pragma omp parallel for schedule(dynamic, 16)
    for (long s = 0; s < S; s++)
        for (long q = first[s]; q < first[s + 1]; q++) {
            float x[X];
            cost[q] = rest_of_period(net, states + s * X, action[q], x);
            for (int k = 0; k < X; k++) end[q * X + k] = (uint8_t)x[k];
        }
}
static int position(float (*z)[X], int n, const float *x) {
    int k = 0;
    while (k < n && memcmp(z[k], x, sizeof(z[0]))) k++;
    return k;
}

// Coupled rollouts of the listed atomic actions of every state on the outcomes of its path (left[s] periods with the current one, arrivals from row at[s] on): the greedy policy after the action until the branches have met or the path ends.
// total: cost of every action. Groups: every later period with at least two different branches and a next period, at most `most` (<= 16) of them at random: state at its start, cost of the period, state at its end, cost from the period on,
// number of actions the branch stands for. Returns the number of rows, or its negative if it exceeds the capacity.
typedef struct {
    long rows;
    int groups, *size;
    uint8_t *x, *z;
    float *cost, *later, *count;
} Part;
long later_periods(const Net *net, long S, const float *states, const long *first, const int *action, const int *left, const long *at,
                   const uint8_t *arrivals, int most, uint64_t seed, double *total, long capacity, uint8_t *x_, uint8_t *z_, float *cost_,
                   float *later_, float *count_, int *size_, long *state_, long *groups_) {
    Part *part = malloc(S * sizeof(Part));
#pragma omp parallel for schedule(dynamic, 1)
    for (long s = 0; s < S; s++) {
        int n = first[s + 1] - first[s], D = 0, *node = malloc(n * sizeof(int));
        long f = first[s], cap = (long)n * (left[s] + 1), m, g = 0;
        uint8_t *Z = malloc(cap * X), *start = malloc(cap * X);
        float *cost = calloc(cap, 4), *count = calloc(cap, 4), (*z)[X] = malloc((n + 1) * sizeof(*z));
        double *later = malloc(cap * 8), *own = malloc(n * 8);
        int *next = malloc(cap * sizeof(int)), *block = malloc((left[s] + 2) * sizeof(int)), blocks = 0;
        uint64_t r = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(s + 1);
        for (int q = 0; q < n; q++) {
            own[q] = rest_of_period(net, states + s * X, action[f + q], z[D]);
            node[q] = position(z, D, z[D]);
            if (node[q] == D) D++;
        }
        for (int j = 0; j < D; j++)
            for (int k = 0; k < X; k++) Z[j * X + k] = (uint8_t)z[j][k];
        m = D;
        for (int p = 1;; p++) {  // nodes g .. g + D - 1: the different branches at the start of period p after the current one
            block[blocks++] = g;
            for (int j = 0; j < D; j++) next[g + j] = -1;
            if (p >= left[s] || D == 1) break;
            const uint8_t *w = arrivals + (at[s] + p - 1) * I;
            int d = 0;
            for (int j = 0; j < D; j++) {
                float x[X];
                memcpy(x, z[j], sizeof(x));
                arrive(x, w);
                for (int k = 0; k < X; k++) start[(g + j) * X + k] = (uint8_t)x[k];
                cost[g + j] = finish_period(net, x, 0);
                next_day(x);
                int k = position(z, d, x);
                if (k == d) memcpy(z[d++], x, sizeof(x));
                next[g + j] = m + k;
            }
            for (int j = 0; j < d; j++)
                for (int k = 0; k < X; k++) Z[(m + j) * X + k] = (uint8_t)z[j][k];
            g = m;
            m += d;
            D = d;
        }
        block[blocks] = m;
        for (long i = m - 1; i >= 0; i--) later[i] = cost[i] + (next[i] >= 0 ? later[next[i]] : 0);
        for (int q = 0; q < n; q++) {
            count[node[q]]++;
            total[f + q] = own[q] + later[node[q]];
        }
        for (long i = 0; i < m; i++)
            if (next[i] >= 0) count[next[i]] += count[i];
        Part u = {0,
                  0,
                  malloc(blocks * sizeof(int)),
                  malloc((size_t)blocks * most * X),
                  malloc((size_t)blocks * most * X),
                  malloc((size_t)blocks * most * 4),
                  malloc((size_t)blocks * most * 4),
                  malloc((size_t)blocks * most * 4)};
        for (int b = 0; b < blocks; b++) {
            int here = block[b + 1] - block[b], pick[A + 1], some = here < most ? here : most;
            if (here < 2 || next[block[b]] < 0) continue;
            for (int j = 0; j < here; j++) pick[j] = j;
            for (int j = 0; j < some; j++) {
                int k = j + (int)(next_random(&r) % (here - j)), t = pick[j];
                pick[j] = pick[k];
                pick[k] = t;
                long i = block[b] + pick[j];
                memcpy(u.x + u.rows * X, start + i * X, X);
                memcpy(u.z + u.rows * X, Z + (size_t)next[i] * X, X);
                u.cost[u.rows] = cost[i];
                u.later[u.rows] = (float)later[i];
                u.count[u.rows++] = count[i];
            }
            u.size[u.groups++] = some;
        }
        part[s] = u;
        free(node);
        free(Z);
        free(start);
        free(cost);
        free(count);
        free(z);
        free(later);
        free(own);
        free(next);
        free(block);
    }
    long rows = 0, groups = 0;
    for (long s = 0; s < S; s++) {
        const Part *u = &part[s];
        if (rows + u->rows <= capacity) {
            memcpy(x_ + rows * X, u->x, u->rows * X);
            memcpy(z_ + rows * X, u->z, u->rows * X);
            memcpy(cost_ + rows, u->cost, u->rows * 4);
            memcpy(later_ + rows, u->later, u->rows * 4);
            memcpy(count_ + rows, u->count, u->rows * 4);
            memcpy(size_ + groups, u->size, u->groups * sizeof(int));
            for (int g = 0; g < u->groups; g++) state_[groups + g] = s;
        }
        rows += u->rows;
        groups += u->groups;
        free(u->size);
        free(u->x);
        free(u->z);
        free(u->cost);
        free(u->later);
        free(u->count);
    }
    free(part);
    *groups_ = groups;
    return rows <= capacity ? rows : -rows;
}

static inline double linear_part(const Net *v, const float *x) {
    double t = 0;
    for (int k = 0; k < X; k++) t += v->lin[k] * x[k];
    for (int k = 0; k < H; k++)
        if (x[k] > CR) t += v->lv[k] * (x[k] - CR);
    return t;
}
// Weighted squares of the residuals within a group and their gradient. Set 0 (rows0): sampled states, atomic cost + value of the state after every compared atomic action against the target.
// Set 1 (rows1): branches of coupled rollouts at the start of a later period, value against the target. A constant of the group is free in both sets.
typedef struct {
    float *D, *W, *V, *b, *out, *dl, *lin, *lv;
} Gradient;
static size_t gradient_size(int M) { return (((size_t)(A + 1 + X + H + 2) * M + A + 1 + X + H) + 31) / 16 * 16; }
static Gradient gradient_at(float *room, int M) {
    Gradient g;
    g.D = room;
    g.W = g.D + (size_t)(A + 1) * M;
    g.V = g.W + (size_t)X * M;
    g.b = g.V + (size_t)H * M;
    g.out = g.b + M;
    g.dl = g.out + M;
    g.lin = g.dl + A + 1;
    g.lv = g.lin + X;
    return g;
}
static inline void add(float *restrict to, float v, const float *restrict from, int M) {
    for (int h = 0; h < M; h++) to[h] += v * from[h];
}
// derivative g of a residual through the units z: added to out, its derivative with respect to the units returned in u
static inline void through_units(const Net *net, const float *restrict z, float g, float *restrict out, float *restrict u) {
    for (int h = 0; h < net->M; h++) {
        float on = z[h] > 0 ? 1.0f : 0.0f;
        out[h] += g * z[h] * on;
        u[h] = g * net->out[h] * on;
    }
}
static void inputs_gradient(const Gradient *G, const float *x, float g, const float *u, int M, int linear) {
    for (int k = 0; k < X; k++)
        if (x[k] != 0) {
            add(G->W + (size_t)k * M, x[k], u, M);
            if (linear) G->lin[k] += g * x[k];
        }
    for (int k = 0; k < H; k++)
        if (x[k] > CR) {
            add(G->V + (size_t)k * M, x[k] - CR, u, M);
            if (linear) G->lv[k] += g * (x[k] - CR);
        }
}
double squares(const Net *net, long B0, const long *rows0, const float *states, const long *first0, const int *action, const float *cost,
               const float *target0, const float *weight0, long B1, const long *rows1, const long *first1, const uint8_t *x1, const float *target1,
               const float *weight1, float *gW, float *gV, float *gb, float *gout, float *glin, float *glv, float *gend, float *glend,
               double *second) {
    static float *room = 0;
    static size_t room_size = 0;
    int M = net->M, threads = omp_get_max_threads();
    size_t one = gradient_size(M);
    double loss0 = 0, loss1 = 0;
    if (one * threads > room_size) {
        free(room);
        room_size = one * threads;
        room = aligned_alloc(64, room_size * 4);
    }
#pragma omp parallel reduction(+ : loss0, loss1)
    {
        Gradient G = gradient_at(room + one * omp_get_thread_num(), M);
        float p[MAXM] __attribute__((aligned(64))), u[MAXM] __attribute__((aligned(64))), sum[MAXM] __attribute__((aligned(64))),
            z[16][MAXM] __attribute__((aligned(64))), y[16][X];
        double r[A + 1];
        Extra extra[A + 1];
        memset(G.D, 0, one * 4);
#pragma omp for schedule(static) nowait
        for (long q = 0; q < B0; q++) {
            long f = first0[rows0[q]], n = first0[rows0[q] + 1] - f;
            const float *x = states + rows0[q] * X;
            double mean = 0, all = 0;
            hidden(net, x, p);
            for (long j = 0; j < n; j++) {
                int a = action[f + j];
                extra[j].n = 0;
                extra[j].linear = 0;
                if (a < A) extra_slots(net, x, a / I, a % I, &extra[j]);
                r[j] = net->kappa * cost[f + j] + net->dl[a] + extra[j].linear + relu_dot_extra(p, net->D + (size_t)a * M, net->out, M, &extra[j]) -
                       target0[f + j];
                mean += weight0[f + j] * r[j];
                all += weight0[f + j];
            }
            mean /= all;
            memset(sum, 0, M * 4);
            for (long j = 0; j < n; j++) {
                int a = action[f + j];
                float g = 2 * weight0[f + j] * (float)(r[j] - mean);
                loss0 += weight0[f + j] * (r[j] - mean) * (r[j] - mean);
                for (int h = 0; h < M; h++) z[0][h] = p[h] + net->D[(size_t)a * M + h];
                for (int c = 0; c < extra[j].n; c++) add(z[0], extra[j].slots[c], extra[j].row[c], M);
                through_units(net, z[0], g, G.out, u);
                add(sum, 1, u, M);
                add(G.D + (size_t)a * M, 1, u, M);
                G.dl[a] += g;
                for (int c = 0; c < extra[j].n; c++) {
                    add(G.V + (size_t)extra[j].day[c] * M, extra[j].slots[c], u, M);
                    G.lv[extra[j].day[c]] += extra[j].slots[c] * g;
                }
            }
            add(G.b, 1, sum, M);
            inputs_gradient(&G, x, 0, sum, M, 0);
        }
#pragma omp for schedule(static)
        for (long q = 0; q < B1; q++) {
            long f = first1[rows1[q]], n = first1[rows1[q] + 1] - f;
            double mean = 0, all = 0;
            for (long j = 0; j < n; j++) {
                for (int k = 0; k < X; k++) y[j][k] = x1[(f + j) * X + k];
                hidden(net, y[j], z[j]);
                float v = 0;
                for (int h = 0; h < M; h++) v += net->out[h] * (z[j][h] > 0 ? z[j][h] : 0);
                r[j] = v + linear_part(net, y[j]) - target1[f + j];
                mean += weight1[f + j] * r[j];
                all += weight1[f + j];
            }
            mean /= all;
            for (long j = 0; j < n; j++) {
                float g = 2 * weight1[f + j] * (float)(r[j] - mean);
                loss1 += weight1[f + j] * (r[j] - mean) * (r[j] - mean);
                through_units(net, z[j], g, G.out, u);
                add(G.b, 1, u, M);
                inputs_gradient(&G, y[j], g, u, M, 1);
            }
        }
// the sum over the threads, in the buffer of thread 0
#pragma omp for schedule(static)
        for (size_t i = 0; i < one; i += 256)
            for (int t = 1; t < threads; t++) {
                const float *from = room + one * t;
                for (size_t h = i; h < i + 256 && h < one; h++) room[h] += from[h];
            }
    }
    // the change of the units by a booking is the sum of the rows of its days minus the row of its type
    Gradient G = gradient_at(room, M);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < I; i++)
        for (int d = 0; d < N; d++) {
            add(G.W + (size_t)(H + i) * M, -1, G.D + (size_t)(d * I + i) * M, M);
            G.lin[H + i] -= G.dl[d * I + i];
        }
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < H; k++)
        for (int i = 0; i < I; i++)
            for (int e = 0; e < entries[i]; e++) {
                int d = k - offset[i][e];
                if (d < 0 || d >= N) continue;
                add(G.W + (size_t)k * M, slots[i][e], G.D + (size_t)(d * I + i) * M, M);
                G.lin[k] += slots[i][e] * G.dl[d * I + i];
            }
    memcpy(gW, G.W, (size_t)X * M * 4);
    memcpy(gV, G.V, (size_t)H * M * 4);
    memcpy(gb, G.b, M * 4);
    memcpy(gout, G.out, M * 4);
    memcpy(glin, G.lin, X * 4);
    memcpy(glv, G.lv, H * 4);
    memcpy(gend, G.D + (size_t)A * M, M * 4);
    *glend = G.dl[A];
    *second = loss1;
    return loss0;
}

static inline void arrival_row(const Net *v, const uint8_t *y, float *t, double *lin) {
    int M = v->M;
    memset(t, 0, M * sizeof(float));
    double l = 0;
    for (int i = 0; i < I; i++)
        if (y[i]) {
            float c = y[i];
            const float *row = v->W + (size_t)(H + i) * M;
            for (int m = 0; m < M; m++) t[m] += c * row[m];
            l += v->lin[H + i] * c;
        }
    *lin = l;
}
void one_period_targets(const Net *value, long B, const long *part, const long *first1, const uint8_t *Znext, const float *cost, int K,
                        const uint8_t *pool, long rows, uint64_t seed, float *target) {
    int M = value->M;
#pragma omp parallel
    {
        float *tab = aligned_alloc(64, (size_t)TAB * M * 4), *h = aligned_alloc(64, M * 4 + 64);
        double lin[TAB];
#pragma omp for schedule(dynamic, 4)
        for (long q = 0; q < B; q++) {
            long g = part[q];
            uint64_t r = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(q + 1);
            for (int k = 0; k < K; k++) arrival_row(value, pool + (next_random(&r) % rows) * I, tab + (size_t)k * M, &lin[k]);
            for (long j = first1[g]; j < first1[g + 1]; j++) {
                float x[X];
                for (int k = 0; k < X; k++) x[k] = Znext[j * X + k];
                hidden_blocks(value, x, h);
                double t = 0;
                for (int k = 0; k < K; k++) t += lin[k] + relu_dot(h, tab + (size_t)k * M, value->out, M);
                target[j] = value->kappa * cost[j] + GAMMA * (linear_part(value, x) + t / K);
            }
        }
        free(tab);
        free(h);
    }
}
// Theorem 2's coupled rollouts with a martingale control variate: at the end of every period the value at the start of the next period (0 if the path ends) minus gamma times its mean over K arrivals of the pool, the same K for all branches of a state.
// The value of state s is that of network value[which[s]] (which[s]: the half of the paths it was not fitted on). plain: cost without the control variate; out: with it; returns the number of simulated periods.
long coupled_costs(const Net *net, const Net *value0, const Net *value1, const int *which, long S, const float *states, const long *first,
                   const int *action, const int *left, const long *at, const uint8_t *arrivals, int K, const uint8_t *pool, long rows, uint64_t seed,
                   double *plain, double *out) {
    long done = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : done)
    for (long s = 0; s < S; s++) {
        const Net *v = which[s] ? value1 : value0;
        int M = v->M, n = first[s + 1] - first[s], D = 0, *branch = malloc(n * sizeof(int));
        long f = first[s];
        float(*z)[X] = malloc((n + 1) * sizeof(*z)), *sample = aligned_alloc(64, (size_t)(K + 1) * M * 4), *h = aligned_alloc(64, M * 4 + 64);
        double *total = calloc(2 * (n + 1), 8), *control = total + n + 1, lin[TAB];
        uint64_t r = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(s + 1);
        for (int q = 0; q < n; q++) {
            plain[f + q] = out[f + q] = rest_of_period(net, states + s * X, action[f + q], z[D]);
            branch[q] = position(z, D, z[D]);
            if (branch[q] == D) D++;
        }
        done += n;
        for (int p = 1; D > 1; p++) {
            int goes_on = p < left[s];
            const uint8_t *w = arrivals + (at[s] + p - 1) * I;
            for (int k = 0; k < K; k++) arrival_row(v, pool + (next_random(&r) % rows) * I, sample + (size_t)k * M, &lin[k]);
            if (goes_on) arrival_row(v, w, sample + (size_t)K * M, &lin[K]);
            for (int j = 0; j < D; j++) {
                hidden_blocks(v, z[j], h);
                double fixed = linear_part(v, z[j]), mean = 0, now = goes_on ? fixed + lin[K] + relu_dot(h, sample + (size_t)K * M, v->out, M) : 0;
                for (int k = 0; k < K; k++) mean += lin[k] + relu_dot(h, sample + (size_t)k * M, v->out, M);
                control[j] = (now - GAMMA * (fixed + mean / K)) / v->kappa;
                total[j] = 0;
                if (goes_on) {
                    arrive(z[j], w);
                    total[j] = finish_period(net, z[j], 0);
                    next_day(z[j]);
                }
            }
            for (int q = 0; q < n; q++) {
                plain[f + q] += total[branch[q]];
                out[f + q] += total[branch[q]] - control[branch[q]];
            }
            if (!goes_on) break;
            done += D;
            int d = 0, to[A + 1];
            for (int j = 0; j < D; j++) {
                to[j] = position(z, d, z[j]);
                if (to[j] == d && d++ < j) memcpy(z[d - 1], z[j], sizeof(z[0]));
            }
            for (int q = 0; q < n; q++) branch[q] = to[branch[q]];
            D = d;
        }
        free(branch);
        free(z);
        free(sample);
        free(h);
        free(total);
    }
    return done;
}
