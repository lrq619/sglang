// Gated delta rule over a varlen batch of short rows (mixed prefill + decode),
// reading and writing the state pool in place. One CTA owns one row's [16, K]
// value slice of one v head. A multi-token row runs the chunked (WY) form on
// chunks of up to kChunk tokens:
//   A[t][s] = beta_t exp(G_t - G_s) <k_t, k_s>          (s < t)
//   u = (I + A)^-1 beta (v - exp(G) <k, h0>)
//   o_t = exp(G_t) <q_t, h0> + sum_{s<=t} exp(G_t - G_s) <q_t, k_s> u_s
//   h = exp(G_last) h0 + sum_s exp(G_last - G_s) u_s k_s^T
// where G is the in-chunk cumulative log decay and q, k are l2-normalized
// (q also scaled). Every product runs on bf16 mma with fp32 accumulation; the
// fp32 state and the fp32 u coefficients enter as bf16 hi + lo pairs.
// One-token rows (decode rows of a mixed batch) run the recurrent step. Grid z
// is a few row groups that stride over the rows, not one slice per row: the
// bucket's padded rows would otherwise queue behind the shared-memory-heavy
// CTAs. Tokens past cu_seqlens[num_seqs] come out zero.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace device::gdn_chunk::ptx {

SGL_DEVICE void mma_m16n8k16_bf16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

SGL_DEVICE void ldmatrix_x2_trans(uint32_t* b, const void* p) {
  const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
}

}  // namespace device::gdn_chunk::ptx

namespace gdn_chunk {

constexpr int kK = 128;        // head_k_dim
constexpr int kV = 128;        // head_v_dim
constexpr int kBV = 16;        // value rows per CTA
constexpr int kThreads = 128;  // the decode step maps 8 threads to each of the 16 value rows
constexpr int kKS = kK + 8;    // bf16 row stride of q/k/state tiles; +8 spreads 32-bit fragment loads over banks

struct Params {
  const bf16_t* __restrict__ mixed;  // [T, 2 * H * K + HV * V]: q | k | v
  const bf16_t* __restrict__ a;      // [T, HV]
  const bf16_t* __restrict__ b;      // [T, HV]
  const void* __restrict__ A_log;    // [HV], TALog
  const void* __restrict__ dt_bias;  // [HV], TBias
  bf16_t* __restrict__ o;            // [T, HV, V]
  fp32_t* __restrict__ pool;         // [slots, HV, V, K]
  const int32_t* __restrict__ slots;     // [max_seqs]; negative means no state
  const int32_t* __restrict__ cu_seqlens;  // [max_seqs + 1]
  const int32_t* __restrict__ num_seqs;    // [1]
  int64_t stride_mixed, stride_a, stride_b, stride_pool;
  int32_t num_tokens, H, HV;
  fp32_t scale;
};

template <int kChunk>
struct SmemLayout {
  static constexpr int kWS = kChunk + 8;
  static constexpr int q = 0;
  static constexpr int k = q + kChunk * kKS * 2;
  static constexpr int h_hi = k + kChunk * kKS * 2;
  static constexpr int h_lo = h_hi + kBV * kKS * 2;
  static constexpr int w_hi = h_lo + kBV * kKS * 2;
  static constexpr int w_lo = w_hi + kBV * kWS * 2;
  static constexpr int h = w_lo + kBV * kWS * 2;
  static constexpr int A = h + kBV * (kK + 4) * 4;
  static constexpr int QK = A + kChunk * (kChunk + 1) * 4;
  static constexpr int R = QK + kChunk * (kChunk + 1) * 4;
  static constexpr int QH = R + kChunk * (kBV + 1) * 4;
  static constexpr int v = QH + kChunk * (kBV + 1) * 4;
  static constexpr int scalars = v + kChunk * kBV * 4;
  static constexpr int bytes = scalars + 6 * kChunk * 4;
};

SGL_DEVICE float softplus(float x) { return x <= 20.f ? log1pf(expf(x)) : x; }

// beta is rounded to bf16 like the triton kernels, which store sigmoid(b) in b's dtype.
SGL_DEVICE float beta_of(float b) { return __bfloat162float(__float2bfloat16(1.f / (1.f + expf(-b)))); }

SGL_DEVICE uint32_t lds32(const bf16_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

template <typename T>
SGL_DEVICE float load_param(const void* p, int i) {
  return static_cast<float>(static_cast<const T*>(p)[i]);
}

// One-token row: 8 consecutive threads own value row c, 16 K elements each.
SGL_DEVICE void decode_step(const Params& p, fp32_t* hp, int slot, int t, float negA, float dtb, int i_h, int i_hv, int v0) {
  const int tid = threadIdx.x, c = tid >> 3, seg = tid & 7;
  const bf16_t* src = p.mixed + t * p.stride_mixed + i_h * kK + seg * 16;
  uint4 qr[2], kr[2];
  qr[0] = *reinterpret_cast<const uint4*>(src);
  qr[1] = *reinterpret_cast<const uint4*>(src + 8);
  kr[0] = *reinterpret_cast<const uint4*>(src + p.H * kK);
  kr[1] = *reinterpret_cast<const uint4*>(src + p.H * kK + 8);
  float h[16];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float4 x = slot >= 0 ? *reinterpret_cast<const float4*>(hp + c * kK + seg * 16 + j * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    h[4 * j] = x.x, h[4 * j + 1] = x.y, h[4 * j + 2] = x.z, h[4 * j + 3] = x.w;
  }
  const float v = __bfloat162float(p.mixed[t * p.stride_mixed + 2 * p.H * kK + i_hv * kV + v0 + c]);
  const float ar = __bfloat162float(p.a[t * p.stride_a + i_hv]);
  const float br = __bfloat162float(p.b[t * p.stride_b + i_hv]);
  float q[16], k[16];
  const auto* q2 = reinterpret_cast<const bf16x2_t*>(qr);
  const auto* k2 = reinterpret_cast<const bf16x2_t*>(kr);
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const float2 x = __bfloat1622float2(q2[e]), y = __bfloat1622float2(k2[e]);
    q[2 * e] = x.x, q[2 * e + 1] = x.y, k[2 * e] = y.x, k[2 * e + 1] = y.y;
  }
  float qq = 0.f, kk = 0.f, kq = 0.f, sk = 0.f, sq = 0.f;
#pragma unroll
  for (int e = 0; e < 16; e++) {
    qq = fmaf(q[e], q[e], qq), kk = fmaf(k[e], k[e], kk), kq = fmaf(q[e], k[e], kq);
    sk = fmaf(h[e], k[e], sk), sq = fmaf(h[e], q[e], sq);
  }
#pragma unroll
  for (int m = 1; m < 8; m <<= 1) {
    qq += __shfl_xor_sync(0xffffffff, qq, m), kk += __shfl_xor_sync(0xffffffff, kk, m);
    kq += __shfl_xor_sync(0xffffffff, kq, m), sk += __shfl_xor_sync(0xffffffff, sk, m);
    sq += __shfl_xor_sync(0xffffffff, sq, m);
  }
  const float rq = p.scale / sqrtf(qq + 1e-6f), rk = 1.f / sqrtf(kk + 1e-6f);
  const float g = expf(negA * softplus(ar + dtb));
  const float u = (v - g * rk * sk) * beta_of(br);
  if (seg == 0) p.o[(int64_t(t) * p.HV + i_hv) * kV + v0 + c] = __float2bfloat16(g * rq * sq + rq * rk * kq * u);
  const float uk = u * rk;
  if (slot < 0) return;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float4 x;
    x.x = fmaf(uk, k[4 * j], h[4 * j] * g), x.y = fmaf(uk, k[4 * j + 1], h[4 * j + 1] * g);
    x.z = fmaf(uk, k[4 * j + 2], h[4 * j + 2] * g), x.w = fmaf(uk, k[4 * j + 3], h[4 * j + 3] * g);
    *reinterpret_cast<float4*>(hp + c * kK + seg * 16 + j * 4) = x;
  }
}

template <int kChunk, typename TALog, typename TBias>
__global__ void __launch_bounds__(kThreads) gdn_chunk_varlen_kernel(const __grid_constant__ Params p) {
  using namespace device::gdn_chunk;
  using L = SmemLayout<kChunk>;
  constexpr int kWS = L::kWS;
  static_assert(kChunk % 16 == 0 && kChunk <= 64, "the gate scan covers at most two tokens per lane");
  const int i_v = blockIdx.x, i_hv = blockIdx.y, r = blockIdx.z;
  const int i_h = i_hv / (p.HV / p.H);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int v0 = i_v * kBV;
  extern __shared__ __align__(16) unsigned char smem[];
  auto qs = reinterpret_cast<bf16_t(*)[kKS]>(smem + L::q);
  auto ks = reinterpret_cast<bf16_t(*)[kKS]>(smem + L::k);
  auto h_hi = reinterpret_cast<bf16_t(*)[kKS]>(smem + L::h_hi);
  auto h_lo = reinterpret_cast<bf16_t(*)[kKS]>(smem + L::h_lo);
  auto w_hi = reinterpret_cast<bf16_t(*)[kWS]>(smem + L::w_hi);
  auto w_lo = reinterpret_cast<bf16_t(*)[kWS]>(smem + L::w_lo);
  auto hs = reinterpret_cast<float(*)[kK + 4]>(smem + L::h);
  auto As = reinterpret_cast<float(*)[kChunk + 1]>(smem + L::A);
  auto QKs = reinterpret_cast<float(*)[kChunk + 1]>(smem + L::QK);
  auto Rs = reinterpret_cast<float(*)[kBV + 1]>(smem + L::R);
  auto QHs = reinterpret_cast<float(*)[kBV + 1]>(smem + L::QH);
  auto vs = reinterpret_cast<float(*)[kBV]>(smem + L::v);
  float* Gc = reinterpret_cast<float*>(smem + L::scalars);
  float* rq = Gc + kChunk;
  float* rk = rq + kChunk;
  float* bt = rk + kChunk;
  float* araw = bt + kChunk;
  float* braw = araw + kChunk;

  // The first row's tables are read alongside num_seqs: z < max_seqs keeps them in bounds.
  int bos = p.cu_seqlens[r], eos = p.cu_seqlens[r + 1], slot = p.slots[r];
  const int n = *p.num_seqs;
  const float negA = -expf(load_param<TALog>(p.A_log, i_hv)), dtb = load_param<TBias>(p.dt_bias, i_hv);
  for (int row = r; row < n; row += gridDim.z) {
    if (row != r) bos = p.cu_seqlens[row], eos = p.cu_seqlens[row + 1], slot = p.slots[row];
    fp32_t* hp = p.pool + slot * p.stride_pool + (int64_t(i_hv) * kV + v0) * kK;
    if (eos - bos <= 1) {
      if (eos - bos == 1) decode_step(p, hp, slot, bos, negA, dtb, i_h, i_hv, v0);
      continue;
    }
    constexpr int kHLoads = kBV * kK / 4 / kThreads;
    float4 hreg[kHLoads];
#pragma unroll
    for (int j = 0; j < kHLoads; j++) {
      const int i = tid + j * kThreads, c = i >> 5, k4 = (i & 31) * 4;
      hreg[j] = slot >= 0 ? *reinterpret_cast<const float4*>(hp + c * kK + k4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    for (int t0 = bos; t0 < eos; t0 += kChunk) {
      const int nt = min(kChunk, eos - t0), ntp = (nt + 15) & ~15;
      // Load phase: every global read of the chunk is issued before the first barrier.
      // Thread i moves 16B chunk (i & 15) of token i >> 5's q (lanes 0-15) or k (lanes 16-31).
      uint4 qk[kChunk / 4];
#pragma unroll
      for (int j = 0; j < kChunk / 4; j++) {
        const int i = tid + j * kThreads, tt = i >> 5, which = (i >> 4) & 1, ch = i & 15;
        qk[j] = make_uint4(0, 0, 0, 0);
        if (tt < nt)
          qk[j] = *reinterpret_cast<const uint4*>(p.mixed + (t0 + tt) * p.stride_mixed + which * p.H * kK + i_h * kK + ch * 8);
      }
      const int vt = tid >> 1, vh = tid & 1;
      uint4 vr = make_uint4(0, 0, 0, 0);
      if (vt < nt)
        vr = *reinterpret_cast<const uint4*>(p.mixed + (t0 + vt) * p.stride_mixed + 2 * p.H * kK + i_hv * kV + v0 + vh * 8);
      float ar = 0.f, br = 0.f;
      if (tid < nt) {
        ar = __bfloat162float(p.a[(t0 + tid) * p.stride_a + i_hv]);
        br = __bfloat162float(p.b[(t0 + tid) * p.stride_b + i_hv]);
      }
      if (t0 == bos) {
#pragma unroll
        for (int j = 0; j < kHLoads; j++) {
          const int i = tid + j * kThreads, c = i >> 5, k4 = (i & 31) * 4;
          *reinterpret_cast<float4*>(&hs[c][k4]) = hreg[j];
        }
      }
#pragma unroll
      for (int j = 0; j < kChunk / 4; j++) {
        const int i = tid + j * kThreads, tt = i >> 5, which = (i >> 4) & 1, ch = i & 15;
        if (tt < ntp) *reinterpret_cast<uint4*>(which ? &ks[tt][ch * 8] : &qs[tt][ch * 8]) = qk[j];
        if (tt >= nt) continue;  // warp-uniform: tt depends on the warp and j only
        const auto* x2 = reinterpret_cast<const bf16x2_t*>(&qk[j]);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 x = __bfloat1622float2(x2[e]);
          ss = fmaf(x.x, x.x, fmaf(x.y, x.y, ss));
        }
#pragma unroll
        for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, m);
        if (ch == 0) {
          if (which) rk[tt] = 1.f / sqrtf(ss + 1e-6f);
          else rq[tt] = p.scale / sqrtf(ss + 1e-6f);
        }
      }
      if (vt < kChunk) {
        const auto* v2 = reinterpret_cast<const bf16x2_t*>(&vr);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float2 x = __bfloat1622float2(v2[j]);
          vs[vt][vh * 8 + 2 * j] = x.x, vs[vt][vh * 8 + 2 * j + 1] = x.y;
        }
      }
      if (tid < kChunk) araw[tid] = ar, braw[tid] = br;
      __syncthreads();

      // State as bf16 hi + lo for the mma; gates and the cumulative log decay on the last warp.
      for (int i = tid; i < kBV * kK / 2; i += kThreads) {
        const int c = i >> 6, k2 = (i & 63) * 2;
        const float x0 = hs[c][k2], x1 = hs[c][k2 + 1];
        const bf16x2_t hi = __floats2bfloat162_rn(x0, x1);
        *reinterpret_cast<bf16x2_t*>(&h_hi[c][k2]) = hi;
        *reinterpret_cast<bf16x2_t*>(&h_lo[c][k2]) = __floats2bfloat162_rn(x0 - __low2float(hi), x1 - __high2float(hi));
      }
      if (warp == kThreads / 32 - 1) {
        float lg[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int tt = lane + 32 * j;
          lg[j] = 0.f;
          if (tt < nt) {
            lg[j] = negA * softplus(araw[tt] + dtb);
            bt[tt] = beta_of(braw[tt]);
          }
        }
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
          const float y0 = __shfl_up_sync(0xffffffff, lg[0], m), y1 = __shfl_up_sync(0xffffffff, lg[1], m);
          if (lane >= m) lg[0] += y0, lg[1] += y1;
        }
        lg[1] += __shfl_sync(0xffffffff, lg[0], 31);
        if (lane < kChunk) Gc[lane] = lg[0];
        if (lane + 32 < kChunk) Gc[lane + 32] = lg[1];
      }
      __syncthreads();

      // mma jobs: (row tile mt, column tile n8 <= 2 mt + 1) of kk^T and qk^T, then (mt, n8 < 2) of k h^T and q h^T.
      // Epilogues apply the gates, so As / QKs / Rs / QHs hold the scaled terms of the formulas above.
      const int row_tiles = ntp / 16;
      const int num_kk = row_tiles * (row_tiles + 1), num_jobs = num_kk + 2 * row_tiles;
      for (int job = warp; job < num_jobs; job += kThreads / 32) {
        const bool is_kk = job < num_kk;
        int mt, n8;
        if (is_kk) {
          mt = 0;
          while ((mt + 1) * (mt + 2) <= job) mt++;
          n8 = job - mt * (mt + 1);
        } else {
          mt = (job - num_kk) >> 1, n8 = (job - num_kk) & 1;
        }
        const int r0 = mt * 16, n0 = n8 * 8;
        float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < kK / 16; kk++) {
          const int k0 = kk * 16 + tq * 2;
          const uint32_t aq[4] = {lds32(&qs[r0 + g][k0]), lds32(&qs[r0 + g + 8][k0]), lds32(&qs[r0 + g][k0 + 8]), lds32(&qs[r0 + g + 8][k0 + 8])};
          const uint32_t ak[4] = {lds32(&ks[r0 + g][k0]), lds32(&ks[r0 + g + 8][k0]), lds32(&ks[r0 + g][k0 + 8]), lds32(&ks[r0 + g + 8][k0 + 8])};
          if (is_kk) {
            const uint32_t bk[2] = {lds32(&ks[n0 + g][k0]), lds32(&ks[n0 + g][k0 + 8])};
            ptx::mma_m16n8k16_bf16(c0, ak, bk);
            ptx::mma_m16n8k16_bf16(c1, aq, bk);
          } else {
            const uint32_t bh[2] = {lds32(&h_hi[n0 + g][k0]), lds32(&h_hi[n0 + g][k0 + 8])};
            const uint32_t bl[2] = {lds32(&h_lo[n0 + g][k0]), lds32(&h_lo[n0 + g][k0 + 8])};
            ptx::mma_m16n8k16_bf16(c0, ak, bh);
            ptx::mma_m16n8k16_bf16(c0, ak, bl);
            ptx::mma_m16n8k16_bf16(c1, aq, bh);
            ptx::mma_m16n8k16_bf16(c1, aq, bl);
          }
        }
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int t = r0 + g + (e >> 1) * 8, s = n0 + tq * 2 + (e & 1);
          if (t >= nt) continue;
          if (is_kk) {
            if (s >= nt) continue;
            const float d = expf(Gc[t] - Gc[s]);
            As[t][s] = s < t ? bt[t] * d * rk[t] * rk[s] * c0[e] : 0.f;
            QKs[t][s] = s <= t ? rq[t] * rk[s] * d * c1[e] : 0.f;
          } else {
            const float eg = expf(Gc[t]);
            Rs[t][s] = bt[t] * (vs[t][s] - eg * rk[t] * c0[e]);
            QHs[t][s] = eg * rq[t] * c1[e];
          }
        }
      }
      __syncthreads();

      // u = (I + A)^-1 R by forward substitution in warp 0: lane (c, half) keeps rows t = 2 j + half of column c.
      if (warp == 0) {
        const int c = lane & 15, half = lane >> 4;
        float rr[kChunk / 2];
#pragma unroll
        for (int j = 0; j < kChunk / 2; j++) rr[j] = 2 * j + half < nt ? Rs[2 * j + half][c] : 0.f;
#pragma unroll
        for (int s = 0; s < kChunk - 1; s++) {
          if (s >= nt - 1) break;
          const float u = __shfl_sync(0xffffffff, rr[s >> 1], c + 16 * (s & 1));
#pragma unroll
          for (int j = 0; j < kChunk / 2; j++)
            if (2 * j + 1 > s && 2 * j + half > s && 2 * j + half < nt) rr[j] -= As[2 * j + half][s] * u;
        }
#pragma unroll
        for (int j = 0; j < kChunk / 2; j++)
          if (2 * j + half < nt) Rs[2 * j + half][c] = rr[j];
      }
      __syncthreads();

      const float g_last = Gc[nt - 1];
      for (int i = tid; i < ntp * kBV; i += kThreads) {
        const int c = i & 15, t = i >> 4;
        if (t < nt) {
          float acc = QHs[t][c];
          for (int s = 0; s <= t; s++) acc = fmaf(QKs[t][s], Rs[s][c], acc);
          p.o[(int64_t(t0 + t) * p.HV + i_hv) * kV + v0 + c] = __float2bfloat16(acc);
        }
        const float w = t < nt ? expf(g_last - Gc[t]) * rk[t] * Rs[t][c] : 0.f;
        const bf16_t wh = __float2bfloat16(w);
        w_hi[c][t] = wh;
        w_lo[c][t] = __float2bfloat16(w - __bfloat162float(wh));
      }
      __syncthreads();

      // h[c][:] = exp(G_last) h[c][:] + sum_s w[c][s] k_s: M = 16 value rows, N = K split over the warps, K-dim = tokens.
      const float e_last = expf(g_last);
      const bool last = t0 + kChunk >= eos;
#pragma unroll
      for (int jn = 0; jn < kK / 8 / (kThreads / 32); jn++) {
        const int n0 = (warp * (kK / 8 / (kThreads / 32)) + jn) * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < kChunk / 16; kk++) {
          if (kk * 16 >= ntp) break;
          const int k0 = kk * 16 + tq * 2;
          const uint32_t ah[4] = {lds32(&w_hi[g][k0]), lds32(&w_hi[g + 8][k0]), lds32(&w_hi[g][k0 + 8]), lds32(&w_hi[g + 8][k0 + 8])};
          const uint32_t al[4] = {lds32(&w_lo[g][k0]), lds32(&w_lo[g + 8][k0]), lds32(&w_lo[g][k0 + 8]), lds32(&w_lo[g + 8][k0 + 8])};
          uint32_t bk[2];
          ptx::ldmatrix_x2_trans(bk, &ks[kk * 16 + (lane & 15)][n0]);
          ptx::mma_m16n8k16_bf16(acc, ah, bk);
          ptx::mma_m16n8k16_bf16(acc, al, bk);
        }
#pragma unroll
        for (int e2 = 0; e2 < 2; e2++) {
          const int c = g + e2 * 8, col = n0 + tq * 2;
          const float2 h2 = make_float2(fmaf(e_last, hs[c][col], acc[2 * e2]), fmaf(e_last, hs[c][col + 1], acc[2 * e2 + 1]));
          if (!last) *reinterpret_cast<float2*>(&hs[c][col]) = h2;
          else if (slot >= 0) *reinterpret_cast<float2*>(hp + c * kK + col) = h2;
        }
      }
      if (!last) __syncthreads();
    }
    __syncthreads();
  }
  const int end = p.cu_seqlens[n];
  if (tid < kBV)
    for (int t = end + r; t < p.num_tokens; t += gridDim.z)
      p.o[(int64_t(t) * p.HV + i_hv) * kV + v0 + tid] = __float2bfloat16(0.f);
}

}  // namespace gdn_chunk

template <int kChunk, typename TALog, typename TBias>
struct GdnChunkVarlenKernel {
  static constexpr auto kernel = gdn_chunk::gdn_chunk_varlen_kernel<kChunk, TALog, TBias>;
  static constexpr int kSmemBytes = gdn_chunk::SmemLayout<kChunk>::bytes;

  static gdn_chunk::Params
  make_params(const tvm::ffi::TensorView mixed,
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView b,
      const tvm::ffi::TensorView A_log,
      const tvm::ffi::TensorView dt_bias,
      const tvm::ffi::TensorView o,
      const tvm::ffi::TensorView pool,
      const tvm::ffi::TensorView slots,
      const tvm::ffi::TensorView cu_seqlens,
      const tvm::ffi::TensorView num_seqs,
      double scale,
      int64_t num_q_heads) {
    using namespace host;
    using gdn_chunk::kK;
    using gdn_chunk::kV;

    auto T_ = SymbolicSize{"num_tokens"};
    auto HV_ = SymbolicSize{"num_v_heads"};
    auto Seqs_ = SymbolicSize{"max_seqs"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, -1})  //
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(mixed);
    TensorMatcher({T_, HV_})  //
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(a)
        .verify(b);
    TensorMatcher({HV_})  //
        .with_dtype<TALog>()
        .with_device(device)
        .verify(A_log);
    TensorMatcher({HV_})  //
        .with_dtype<TBias>()
        .with_device(device)
        .verify(dt_bias);
    TensorMatcher({T_, HV_, kV})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(o);
    TensorMatcher({-1, HV_, kV, kK})  //
        .with_strides({-1, kV * kK, kK, 1})
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(pool);
    TensorMatcher({Seqs_})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(slots);
    TensorMatcher({-1})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(cu_seqlens);
    TensorMatcher({1})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(num_seqs);

    const auto HV = HV_.unwrap();
    const auto max_seqs = Seqs_.unwrap();
    CHECK_HOST(num_q_heads > 0 && HV % num_q_heads == 0) << "num_v_heads " << HV << " num_q_heads " << num_q_heads;
    CHECK_HOST(mixed.size(1) == 2 * num_q_heads * kK + HV * kV) << "mixed last dim " << mixed.size(1);
    CHECK_HOST(cu_seqlens.size(0) >= max_seqs + 1) << "cu_seqlens shorter than slots + 1";
    return gdn_chunk::Params{
        .mixed = static_cast<const bf16_t*>(mixed.data_ptr()),
        .a = static_cast<const bf16_t*>(a.data_ptr()),
        .b = static_cast<const bf16_t*>(b.data_ptr()),
        .A_log = A_log.data_ptr(),
        .dt_bias = dt_bias.data_ptr(),
        .o = static_cast<bf16_t*>(o.data_ptr()),
        .pool = static_cast<fp32_t*>(pool.data_ptr()),
        .slots = static_cast<const int32_t*>(slots.data_ptr()),
        .cu_seqlens = static_cast<const int32_t*>(cu_seqlens.data_ptr()),
        .num_seqs = static_cast<const int32_t*>(num_seqs.data_ptr()),
        .stride_mixed = mixed.stride(0),
        .stride_a = a.stride(0),
        .stride_b = b.stride(0),
        .stride_pool = pool.stride(0),
        .num_tokens = static_cast<int32_t>(T_.unwrap()),
        .H = static_cast<int32_t>(num_q_heads),
        .HV = static_cast<int32_t>(HV),
        .scale = static_cast<fp32_t>(scale),
    };
  }

  /// \brief Grid z is \p num_groups; each CTA strides over the rows.
  static void
  run(const tvm::ffi::TensorView mixed,
            const tvm::ffi::TensorView a,
            const tvm::ffi::TensorView b,
            const tvm::ffi::TensorView A_log,
            const tvm::ffi::TensorView dt_bias,
            const tvm::ffi::TensorView o,
            const tvm::ffi::TensorView pool,
            const tvm::ffi::TensorView slots,
            const tvm::ffi::TensorView cu_seqlens,
            const tvm::ffi::TensorView num_seqs,
            double scale,
            int64_t num_q_heads,
            int64_t num_groups) {
    using namespace host;
    const auto params =
        make_params(mixed, a, b, A_log, dt_bias, o, pool, slots, cu_seqlens, num_seqs, scale, num_q_heads);
    CHECK_HOST(num_groups > 0 && num_groups <= slots.size(0)) << "num_groups " << num_groups;
    const DLDevice dev = mixed.device();
    runtime::set_max_dynamic_smem_per_device<kernel>(dev, kSmemBytes);
    const dim3 grid(gdn_chunk::kV / gdn_chunk::kBV, static_cast<uint32_t>(params.HV), static_cast<uint32_t>(num_groups));
    LaunchKernel(grid, gdn_chunk::kThreads, dev, kSmemBytes)(kernel, params);
  }
};

}  // namespace sglang
