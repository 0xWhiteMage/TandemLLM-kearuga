
// MoEArgs here: [E, 2] pointers (up, down)
template <bool CLAMPED>
__device__ __forceinline__ float relu2_act_f32(float v, float scale, float inv_scale) {
    if constexpr (CLAMPED) {
        if (v <= 0.0f) return 0.0f;
        float th;
        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(v * inv_scale));
        const float r = bfr(scale * th);
        return r * r;
    } else {
        const float r = fmaxf(bfr(v), 0.0f);
        return r * r;
    }
}

template <bool OUT_F32>
__device__ __forceinline__ float relu2_out_f32(float v) {
    if constexpr (OUT_F32) return v;
    return bfr(v);
}

template <int KB, int ST, int WARPS, bool CLAMPED>
__device__ __forceinline__ void up_body(const __nv_bfloat16* __restrict__ Xin, int ldx, int m, int p, int e, int cb,
        MoEArgs a, __nv_bfloat16* __restrict__ A, int H, int I, float scale, float inv_scale, uint32_t* smem) {
    __half* xh = reinterpret_cast<__half*>(smem);                          // [H]
    float* red = reinterpret_cast<float*>(smem + H / 2);                   // [WARPS][128]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    RowGemm<KB, ST, WARPS> rg(a.tr[e * 2], I / 16, cb, H, smem + H / 2 + 8 * 128);
    rg.issue_first();
    const __half* suh = a.su[e * 2];
    for (int blk = warp; blk * 128 < H; blk += WARPS) {
        const int k = blk * 128 + 4 * lane;
        const uint2 xr = *reinterpret_cast<const uint2*>(Xin + (size_t)m * ldx + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
        float v0 = __uint_as_float(xr.x << 16), v1 = __uint_as_float(xr.x & 0xffff0000u);
        float v2 = __uint_as_float(xr.y << 16), v3 = __uint_as_float(xr.y & 0xffff0000u);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
        v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
        __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(xh + k) = o;
    }
    __syncthreads();
    rg.run(xh, red);
    if (warp == 0) {
        float v[4];
        red_rot<WARPS>(red, lane, v[0], v[1], v[2], v[3]);
        const int n = cb * 128 + 4 * lane;
        const __half* svh = a.sv[e * 2];
        const uint2 sv = *reinterpret_cast<const uint2*>(svh + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        const float s[4] = {__low2float(s01), __high2float(s01), __low2float(s23), __high2float(s23)};
        float r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            r[q] = relu2_act_f32<CLAMPED>(v[q] * RSQRT128 * s[q], scale, inv_scale);
        }
        __nv_bfloat162 o01 = __floats2bfloat162_rn(r[0], r[1]);
        __nv_bfloat162 o23 = __floats2bfloat162_rn(r[2], r[3]);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(A + (size_t)p * I + n) = o;
    }
}

// grid (I/128, P); A [P, I] bf16
template <int ST, int WARPS, bool CLAMPED>
__global__ void __launch_bounds__(256) relu2_up_kernel(const __nv_bfloat16* __restrict__ Xin, int ldx,
        const int* __restrict__ IDS, int S, int E, MoEArgs a, __nv_bfloat16* __restrict__ A, int H, int I,
        float scale, float inv_scale) {
    extern __shared__ uint32_t smem[];
    const int p = blockIdx.y, m = p / S, e = IDS[p], cb = blockIdx.x;
    if ((unsigned)e >= (unsigned)E) return;
    switch (a.kb[e * 2]) {
        case 2: up_body<2, ST, WARPS, CLAMPED>(Xin, ldx, m, p, e, cb, a, A, H, I, scale, inv_scale, smem); break;
        case 3: up_body<3, ST, WARPS, CLAMPED>(Xin, ldx, m, p, e, cb, a, A, H, I, scale, inv_scale, smem); break;
        case 4: up_body<4, ST, WARPS, CLAMPED>(Xin, ldx, m, p, e, cb, a, A, H, I, scale, inv_scale, smem); break;
        case 5: up_body<5, ST, WARPS, CLAMPED>(Xin, ldx, m, p, e, cb, a, A, H, I, scale, inv_scale, smem); break;
        case 6: up_body<6, ST, WARPS, CLAMPED>(Xin, ldx, m, p, e, cb, a, A, H, I, scale, inv_scale, smem); break;
        case 7: up_body<7, ST, WARPS, CLAMPED>(Xin, ldx, m, p, e, cb, a, A, H, I, scale, inv_scale, smem); break;
        case 8: up_body<8, ST, WARPS, CLAMPED>(Xin, ldx, m, p, e, cb, a, A, H, I, scale, inv_scale, smem); break;
        case 15: up_body<15, ST, WARPS, CLAMPED>(Xin, ldx, m, p, e, cb, a, A, H, I, scale, inv_scale, smem); break;
        case 25: up_body<25, ST, WARPS, CLAMPED>(Xin, ldx, m, p, e, cb, a, A, H, I, scale, inv_scale, smem); break;
        case 35: up_body<35, ST, WARPS, CLAMPED>(Xin, ldx, m, p, e, cb, a, A, H, I, scale, inv_scale, smem); break;
        default: break;
    }
}

template <int KB, int ST, int WARPS, bool OUT_F32>
__device__ __forceinline__ void down_body(const __nv_bfloat16* __restrict__ A, int p, int e, int cb, MoEArgs a,
        float* __restrict__ YD, int H, int I, uint32_t* smem) {
    __half* xh = reinterpret_cast<__half*>(smem);                          // [I]
    float* red = reinterpret_cast<float*>(smem + I / 2);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    RowGemm<KB, ST, WARPS> rg(a.tr[e * 2 + 1], H / 16, cb, I, smem + I / 2 + 8 * 128);
    rg.issue_first();
    const __half* suh = a.su[e * 2 + 1];
    const __nv_bfloat16* ar = A + (size_t)p * I;
    for (int blk = warp; blk * 128 < I; blk += WARPS) {
        const int k = blk * 128 + 4 * lane;
        const uint2 xr = *reinterpret_cast<const uint2*>(ar + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
        float v0 = bf_lo(xr.x), v1 = bf_hi(xr.x), v2 = bf_lo(xr.y), v3 = bf_hi(xr.y);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
        v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
        __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(xh + k) = o;
    }
    __syncthreads();
    rg.run(xh, red);
    if (warp == 0) {
        float v0, v1, v2, v3;
        red_rot<WARPS>(red, lane, v0, v1, v2, v3);
        const int n = cb * 128 + 4 * lane;
        const __half* svh = a.sv[e * 2 + 1];
        const uint2 sv = *reinterpret_cast<const uint2*>(svh + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        *reinterpret_cast<float4*>(YD + (size_t)p * H + n) = make_float4(
            relu2_out_f32<OUT_F32>(v0 * RSQRT128 * __low2float(s01)),
            relu2_out_f32<OUT_F32>(v1 * RSQRT128 * __high2float(s01)),
            relu2_out_f32<OUT_F32>(v2 * RSQRT128 * __low2float(s23)),
            relu2_out_f32<OUT_F32>(v3 * RSQRT128 * __high2float(s23)));
    }
}

// grid (H/128, P); YD [P, H] fp32
template <int ST, int WARPS, bool OUT_F32>
__global__ void __launch_bounds__(256) relu2_down_kernel(const __nv_bfloat16* __restrict__ A, const int* __restrict__ IDS,
        int E, MoEArgs a, float* __restrict__ YD, int H, int I) {
    extern __shared__ uint32_t smem[];
    const int p = blockIdx.y, e = IDS[p], cb = blockIdx.x;
    if ((unsigned)e >= (unsigned)E) {
        if ((threadIdx.x >> 5) == 0) {
            const int n = cb * 128 + 4 * (threadIdx.x & 31);
            *reinterpret_cast<float4*>(YD + (size_t)p * H + n) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        return;
    }
    switch (a.kb[e * 2 + 1]) {
        case 2: down_body<2, ST, WARPS, OUT_F32>(A, p, e, cb, a, YD, H, I, smem); break;
        case 3: down_body<3, ST, WARPS, OUT_F32>(A, p, e, cb, a, YD, H, I, smem); break;
        case 4: down_body<4, ST, WARPS, OUT_F32>(A, p, e, cb, a, YD, H, I, smem); break;
        case 5: down_body<5, ST, WARPS, OUT_F32>(A, p, e, cb, a, YD, H, I, smem); break;
        case 6: down_body<6, ST, WARPS, OUT_F32>(A, p, e, cb, a, YD, H, I, smem); break;
        case 7: down_body<7, ST, WARPS, OUT_F32>(A, p, e, cb, a, YD, H, I, smem); break;
        case 8: down_body<8, ST, WARPS, OUT_F32>(A, p, e, cb, a, YD, H, I, smem); break;
        case 15: down_body<15, ST, WARPS, OUT_F32>(A, p, e, cb, a, YD, H, I, smem); break;
        case 25: down_body<25, ST, WARPS, OUT_F32>(A, p, e, cb, a, YD, H, I, smem); break;
        case 35: down_body<35, ST, WARPS, OUT_F32>(A, p, e, cb, a, YD, H, I, smem); break;
        default: break;
    }
}

// SPD-125: a verify block's pairs of one expert in groups of up to `gr` (<= MOE_GR).
// Active `gr` controls SMEM footprint (gr=4 -> 46 KiB vs gr=8 -> 78 KiB at 3.5b -> 2x occupancy on GB10!).
template <int KB, int ST, int WARPS, bool CLAMPED>
__device__ __forceinline__ void up_group_body(const __nv_bfloat16* __restrict__ Xin, int ldx, int S, const int* __restrict__ grp,
        int cb, MoEArgs a, __nv_bfloat16* __restrict__ A, int H, int I, float scale, float inv_scale, int gr, uint32_t* smem) {
    const int e = grp[0], R = grp[1];
    __half* xh = reinterpret_cast<__half*>(smem);                          // [gr][H]
    float* red = reinterpret_cast<float*>(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    RowGemmG<KB, ST, WARPS> rg(a.tr[e * 2], I / 16, cb, H, smem + (size_t)gr * H / 2);
    rg.issue_first();
    const __half* suh = a.su[e * 2];
    for (int r = 0; r < R; ++r) {
        const int m = grp[2 + r] / S;
        for (int blk = warp; blk * 128 < H; blk += WARPS) {
            const int k = blk * 128 + 4 * lane;
            const uint2 xr = *reinterpret_cast<const uint2*>(Xin + (size_t)m * ldx + k);
            const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
            float v0 = __uint_as_float(xr.x << 16), v1 = __uint_as_float(xr.x & 0xffff0000u);
            float v2 = __uint_as_float(xr.y << 16), v3 = __uint_as_float(xr.y & 0xffff0000u);
            const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
            v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
            wht128(v0, v1, v2, v3, lane);
            __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
            __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
            uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(xh + (size_t)r * H + k) = o;
        }
    }
    __syncthreads();
    rg.run_rows(xh, H, R, red, gr);
    const int n = cb * 128 + 4 * lane;
    const __half* svh = a.sv[e * 2];
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
    const float s[4] = {__low2float(s01), __high2float(s01), __low2float(s23), __high2float(s23)};
    for (int r = warp; r < R; r += WARPS) {
        float v[4];
        red_rot_row<WARPS>(red, r, lane, v[0], v[1], v[2], v[3], gr);
        float q2[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            q2[q] = relu2_act_f32<CLAMPED>(v[q] * RSQRT128 * s[q], scale, inv_scale);
        }
        __nv_bfloat162 o01 = __floats2bfloat162_rn(q2[0], q2[1]);
        __nv_bfloat162 o23 = __floats2bfloat162_rn(q2[2], q2[3]);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(A + (size_t)grp[2 + r] * I + n) = o;
    }
}

// grid (I/128, P): blockIdx.y -> group y (past NG: nothing); A [P, I] bf16
template <int ST, int WARPS, bool CLAMPED>
__global__ void __launch_bounds__(256) relu2_up_group_kernel(const __nv_bfloat16* __restrict__ Xin, int ldx,
        const int* __restrict__ G, const int* __restrict__ NG, int S, MoEArgs a, __nv_bfloat16* __restrict__ A,
        int H, int I, float scale, float inv_scale, int gr) {
    extern __shared__ uint32_t smem[];
    if ((int)blockIdx.y >= NG[0]) return;
    const int* grp = G + (size_t)blockIdx.y * (2 + MOE_GR);
    const int cb = blockIdx.x;
    switch (a.kb[grp[0] * 2]) {
        case 2: up_group_body<2, ST, WARPS, CLAMPED>(Xin, ldx, S, grp, cb, a, A, H, I, scale, inv_scale, gr, smem); break;
        case 3: up_group_body<3, ST, WARPS, CLAMPED>(Xin, ldx, S, grp, cb, a, A, H, I, scale, inv_scale, gr, smem); break;
        case 4: up_group_body<4, ST, WARPS, CLAMPED>(Xin, ldx, S, grp, cb, a, A, H, I, scale, inv_scale, gr, smem); break;
        case 5: up_group_body<5, ST, WARPS, CLAMPED>(Xin, ldx, S, grp, cb, a, A, H, I, scale, inv_scale, gr, smem); break;
        case 6: up_group_body<6, ST, WARPS, CLAMPED>(Xin, ldx, S, grp, cb, a, A, H, I, scale, inv_scale, gr, smem); break;
        case 7: up_group_body<7, ST, WARPS, CLAMPED>(Xin, ldx, S, grp, cb, a, A, H, I, scale, inv_scale, gr, smem); break;
        case 8: up_group_body<8, ST, WARPS, CLAMPED>(Xin, ldx, S, grp, cb, a, A, H, I, scale, inv_scale, gr, smem); break;
        case 15: up_group_body<15, ST, WARPS, CLAMPED>(Xin, ldx, S, grp, cb, a, A, H, I, scale, inv_scale, gr, smem); break;
        case 25: up_group_body<25, ST, WARPS, CLAMPED>(Xin, ldx, S, grp, cb, a, A, H, I, scale, inv_scale, gr, smem); break;
        case 35: up_group_body<35, ST, WARPS, CLAMPED>(Xin, ldx, S, grp, cb, a, A, H, I, scale, inv_scale, gr, smem); break;
        default: break;
    }
}

template <int KB, int ST, int WARPS, bool OUT_F32>
__device__ __forceinline__ void down_group_body(const __nv_bfloat16* __restrict__ A, const int* __restrict__ grp, int cb,
        MoEArgs a, float* __restrict__ YD, int H, int I, int gr, uint32_t* smem) {
    const int e = grp[0], R = grp[1];
    __half* xh = reinterpret_cast<__half*>(smem);                          // [gr][I]
    float* red = reinterpret_cast<float*>(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    RowGemmG<KB, ST, WARPS> rg(a.tr[e * 2 + 1], H / 16, cb, I, smem + (size_t)gr * I / 2);
    rg.issue_first();
    const __half* suh = a.su[e * 2 + 1];
    for (int r = 0; r < R; ++r) {
        const __nv_bfloat16* ar = A + (size_t)grp[2 + r] * I;
        for (int blk = warp; blk * 128 < I; blk += WARPS) {
            const int k = blk * 128 + 4 * lane;
            const uint2 xr = *reinterpret_cast<const uint2*>(ar + k);
            const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
            float v0 = bf_lo(xr.x), v1 = bf_hi(xr.x), v2 = bf_lo(xr.y), v3 = bf_hi(xr.y);
            const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
            v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
            wht128(v0, v1, v2, v3, lane);
            __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
            __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
            uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(xh + (size_t)r * I + k) = o;
        }
    }
    __syncthreads();
    rg.run_rows(xh, I, R, red, gr);
    const int n = cb * 128 + 4 * lane;
    const __half* svh = a.sv[e * 2 + 1];
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
    for (int r = warp; r < R; r += WARPS) {
        float v0, v1, v2, v3;
        red_rot_row<WARPS>(red, r, lane, v0, v1, v2, v3, gr);
        *reinterpret_cast<float4*>(YD + (size_t)grp[2 + r] * H + n) = make_float4(
            relu2_out_f32<OUT_F32>(v0 * RSQRT128 * __low2float(s01)),
            relu2_out_f32<OUT_F32>(v1 * RSQRT128 * __high2float(s01)),
            relu2_out_f32<OUT_F32>(v2 * RSQRT128 * __low2float(s23)),
            relu2_out_f32<OUT_F32>(v3 * RSQRT128 * __high2float(s23)));
    }
}

// grid (H/128, P): blockIdx.y -> group y; YD [P, H] fp32
template <int ST, int WARPS, bool OUT_F32>
__global__ void __launch_bounds__(256) relu2_down_group_kernel(const __nv_bfloat16* __restrict__ A, const int* __restrict__ G,
        const int* __restrict__ NG, MoEArgs a, float* __restrict__ YD, int H, int I, int gr) {
    extern __shared__ uint32_t smem[];
    if ((int)blockIdx.y >= NG[0]) return;
    const int* grp = G + (size_t)blockIdx.y * (2 + MOE_GR);
    const int cb = blockIdx.x;
    switch (a.kb[grp[0] * 2 + 1]) {
        case 2: down_group_body<2, ST, WARPS, OUT_F32>(A, grp, cb, a, YD, H, I, gr, smem); break;
        case 3: down_group_body<3, ST, WARPS, OUT_F32>(A, grp, cb, a, YD, H, I, gr, smem); break;
        case 4: down_group_body<4, ST, WARPS, OUT_F32>(A, grp, cb, a, YD, H, I, gr, smem); break;
        case 5: down_group_body<5, ST, WARPS, OUT_F32>(A, grp, cb, a, YD, H, I, gr, smem); break;
        case 6: down_group_body<6, ST, WARPS, OUT_F32>(A, grp, cb, a, YD, H, I, gr, smem); break;
        case 7: down_group_body<7, ST, WARPS, OUT_F32>(A, grp, cb, a, YD, H, I, gr, smem); break;
        case 8: down_group_body<8, ST, WARPS, OUT_F32>(A, grp, cb, a, YD, H, I, gr, smem); break;
        case 15: down_group_body<15, ST, WARPS, OUT_F32>(A, grp, cb, a, YD, H, I, gr, smem); break;
        case 25: down_group_body<25, ST, WARPS, OUT_F32>(A, grp, cb, a, YD, H, I, gr, smem); break;
        case 35: down_group_body<35, ST, WARPS, OUT_F32>(A, grp, cb, a, YD, H, I, gr, smem); break;
        default: break;
    }
}

// Group pairs into runs of <= GR valid experts, zeroing `YD[p]` inline ONLY for invalid IDs (e < 0 || e >= E)!
__global__ void __launch_bounds__(256) relu2_groups_checked_kernel(
    const int* __restrict__ IDS, const int* __restrict__ ORDER, int P, int E, int GR,
    int* __restrict__ G, int* __restrict__ NG, float* __restrict__ YD, int H
) {
    __shared__ int sh_has_inv;
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        int ng = 0, cur = -1, has_inv = 0;
        int* g = G;
        for (int i = 0; i < P; ++i) {
            const int p = ORDER ? ORDER[i] : i;
            const int e = IDS[p];
            if ((unsigned)e >= (unsigned)E) {
                has_inv = 1;
                continue;
            }
            if (ng == 0 || e != cur || g[1] == GR) {
                g = G + (size_t)ng * (2 + MOE_GR);
                g[0] = e; g[1] = 0;
                ++ng; cur = e;
            }
            g[2 + g[1]] = p;
            g[1] += 1;
        }
        NG[0] = ng;
        sh_has_inv = has_inv;
    }
    __syncthreads();
    if (sh_has_inv && YD != nullptr) {
        for (int p = 0; p < P; ++p) {
            if ((unsigned)IDS[p] >= (unsigned)E) {
                float* dst = YD + (size_t)p * H;
                for (int c = tid; c < H; c += 256) dst[c] = 0.0f;
            }
        }
    }
}

// Fast 1-CTA shared-memory counting-sort + grouping kernel (E <= 2048): eliminates torch.argsort + serial host/CTA loop.
// Every pair's math in up_group_body/down_group_body is 100% independent of group slot order (0-bit row invariant).
__global__ void __launch_bounds__(256) relu2_groups_fast_kernel(
    const int* __restrict__ IDS, int P, int E, int GR,
    int* __restrict__ G, int* __restrict__ NG, float* __restrict__ YD, int H
) {
    extern __shared__ int smem_i[];
    int* cnt = smem_i;          // [E]
    int* grp_base = smem_i + E; // [E]
    __shared__ int sh_has_inv;
    __shared__ int sh_warp_sum[8];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < E; e += 256) cnt[e] = 0;
    if (tid == 0) sh_has_inv = 0;
    __syncthreads();

    // Pass 1: count valid occurrences per expert
    for (int p = tid; p < P; p += 256) {
        const int e = IDS[p];
        if ((unsigned)e < (unsigned)E) {
            atomicAdd(&cnt[e], 1);
        } else {
            sh_has_inv = 1;
        }
    }
    __syncthreads();

    // Pass 2: tiled 256-thread exclusive prefix sum of group counts + header init + reset cnt[] as fill cursor
    int running = 0;
    for (int base = 0; base < E; base += 256) {
        const int e = base + tid;
        const int c = (e < E) ? cnt[e] : 0;
        const int ng_e = (c > 0) ? ((c + GR - 1) / GR) : 0;

        int v = ng_e;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, v, off);
            if (lane >= off) v += n;
        }
        if (lane == 31) sh_warp_sum[warp] = v;
        __syncthreads();

        if (warp == 0) {
            int wv = (lane < 8) ? sh_warp_sum[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += n;
            }
            if (lane < 8) sh_warp_sum[lane] = wv;
        }
        __syncthreads();

        const int warp_excl = (warp > 0) ? sh_warp_sum[warp - 1] : 0;
        const int excl = running + warp_excl + (v - ng_e);
        if (e < E) {
            grp_base[e] = excl;
            for (int k = 0; k < ng_e; ++k) {
                int* g = G + (size_t)(excl + k) * (2 + MOE_GR);
                g[0] = e;
                const int rem = c - k * GR;
                g[1] = rem < GR ? rem : GR;
            }
            cnt[e] = 0;
        }
        running += sh_warp_sum[7];
        __syncthreads();
    }
    if (tid == 0) NG[0] = running;

    // Pass 3: scatter pair indices into their expert's group slots
    for (int p = tid; p < P; p += 256) {
        const int e = IDS[p];
        if ((unsigned)e < (unsigned)E) {
            const int rk = atomicAdd(&cnt[e], 1);
            const int g_idx = grp_base[e] + (rk / GR);
            const int slot = rk % GR;
            G[(size_t)g_idx * (2 + MOE_GR) + 2 + slot] = p;
        }
    }

    // Pass 4: zero invalid rows in YD only when at least one invalid expert id was present
    if (sh_has_inv && YD != nullptr) {
        for (int p = 0; p < P; ++p) {
            if ((unsigned)IDS[p] >= (unsigned)E) {
                float* dst = YD + (size_t)p * H;
                for (int c = tid; c < H; c += 256) dst[c] = 0.0f;
            }
        }
    }
}

}  // namespace

constexpr int ST = 2, WARPS = 8;

static MoEArgs args_of(const torch::Tensor& tr, const torch::Tensor& kb, const torch::Tensor& su, const torch::Tensor& sv) {
    MoEArgs a;
    a.tr = (const uint32_t* const*)tr.data_ptr();
    a.kb = (const int*)kb.data_ptr();
    a.su = (const __half* const*)su.data_ptr();
    a.sv = (const __half* const*)sv.data_ptr();
    return a;
}

// the input row (fp16), the warps' partial rows, and WARPS x ST x 8 tiles of the widest trellis tile
static size_t smem_of(int kin, int kbmax) {
    return (size_t)(kin / 2 + 8 * 128) * 4 + (size_t)WARPS * ST * 8 * tile_u32(kbmax) * 4;
}

void nh_relu2_up(torch::Tensor x, torch::Tensor ids, torch::Tensor tr, torch::Tensor kb, torch::Tensor su,
                 torch::Tensor sv, torch::Tensor a, int64_t kbmax, double clamp_scale) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = x.size(0), H = x.size(1), P = ids.numel(), I = a.size(1), E = kb.numel() / 2;
    if (P == 0 || M == 0) return;
    const int S = P / M;
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16 [M, X]");
    TORCH_CHECK(ids.dtype() == torch::kInt && P == M * S, "ids int32 [M S]");
    TORCH_CHECK(a.dtype() == torch::kBFloat16 && a.is_contiguous() && a.size(0) == P, "a bf16 [P, I]");
    TORCH_CHECK(H % 128 == 0 && I % 128 == 0, "X, I multiples of 128");
    const size_t smem = smem_of(H, (int)kbmax);
    if (clamp_scale > 0.0) {
        const float sc = (float)clamp_scale, inv = 1.0f / sc;
        cudaFuncSetAttribute(relu2_up_kernel<ST, WARPS, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        relu2_up_kernel<ST, WARPS, true><<<dim3(I / 128, P), dim3(32 * WARPS), smem, st>>>(
            (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const int*)ids.data_ptr(), S, E, args_of(tr, kb, su, sv),
            (__nv_bfloat16*)a.data_ptr(), H, I, sc, inv);
    } else {
        cudaFuncSetAttribute(relu2_up_kernel<ST, WARPS, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        relu2_up_kernel<ST, WARPS, false><<<dim3(I / 128, P), dim3(32 * WARPS), smem, st>>>(
            (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const int*)ids.data_ptr(), S, E, args_of(tr, kb, su, sv),
            (__nv_bfloat16*)a.data_ptr(), H, I, 0.f, 0.f);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nh_relu2_down(torch::Tensor a, torch::Tensor ids, torch::Tensor tr, torch::Tensor kb, torch::Tensor su,
                   torch::Tensor sv, torch::Tensor yd, int64_t kbmax, bool out_f32) {
    const at::cuda::OptionalCUDAGuard guard(a.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = a.size(0), I = a.size(1), H = yd.size(1), E = kb.numel() / 2;
    if (P == 0) return;
    TORCH_CHECK(a.dtype() == torch::kBFloat16 && a.is_contiguous(), "a bf16 [P, I]");
    TORCH_CHECK(yd.dtype() == torch::kFloat && yd.is_contiguous() && yd.size(0) == P && ids.numel() == P, "yd fp32 [P, X]");
    const size_t smem = smem_of(I, (int)kbmax);
    if (out_f32) {
        cudaFuncSetAttribute(relu2_down_kernel<ST, WARPS, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        relu2_down_kernel<ST, WARPS, true><<<dim3(H / 128, P), dim3(32 * WARPS), smem, st>>>(
            (const __nv_bfloat16*)a.data_ptr(), (const int*)ids.data_ptr(), E, args_of(tr, kb, su, sv),
            (float*)yd.data_ptr(), H, I);
    } else {
        cudaFuncSetAttribute(relu2_down_kernel<ST, WARPS, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        relu2_down_kernel<ST, WARPS, false><<<dim3(H / 128, P), dim3(32 * WARPS), smem, st>>>(
            (const __nv_bfloat16*)a.data_ptr(), (const int*)ids.data_ptr(), E, args_of(tr, kb, su, sv),
            (float*)yd.data_ptr(), H, I);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// the group's rows (fp16) and the stages, or RED over both, whichever is larger
static size_t group_smem_of(int kin, int kbmax, int gr) {
    const size_t rows = (size_t)gr * kin * 2 + (size_t)WARPS * ST * 8 * tile_u32(kbmax) * 4;
    const size_t red = (size_t)WARPS * gr * 128 * 4;
    return rows > red ? rows : red;
}

// g [P, 2 + MOE_GR] int32, ng [1] int32: pairs in `order` cut into groups of <= gr (invalid ids zeroed in yd)
void nh_relu2_groups(torch::Tensor ids, torch::Tensor order, torch::Tensor g, torch::Tensor ng,
                     int64_t E, int64_t gr, c10::optional<torch::Tensor> yd) {
    const at::cuda::OptionalCUDAGuard guard(ids.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = ids.numel();
    TORCH_CHECK(gr >= 1 && gr <= MOE_GR, "gr in 1..MOE_GR");
    TORCH_CHECK(ids.dtype() == torch::kInt && order.dtype() == torch::kInt && order.numel() == P, "ids/order int32 [P]");
    TORCH_CHECK(g.dtype() == torch::kInt && g.size(0) >= P && g.size(1) == 2 + MOE_GR && ng.numel() == 1, "groups");
    float* yd_p = (yd.has_value() && yd->defined()) ? (float*)yd->data_ptr() : nullptr;
    const int H = (yd_p != nullptr) ? (int)yd->size(1) : 0;
    relu2_groups_checked_kernel<<<1, 256, 0, st>>>(
        (const int*)ids.data_ptr(), (const int*)order.data_ptr(), P, (int)E, (int)gr,
        (int*)g.data_ptr(), (int*)ng.data_ptr(), yd_p, H);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nh_relu2_groups_fast(torch::Tensor ids, torch::Tensor g, torch::Tensor ng,
                          int64_t E, int64_t gr, c10::optional<torch::Tensor> yd) {
    const at::cuda::OptionalCUDAGuard guard(ids.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = ids.numel();
    TORCH_CHECK(gr >= 1 && gr <= MOE_GR, "gr in 1..MOE_GR");
    TORCH_CHECK(E > 0 && E <= 2048, "fast groups requires 1 <= E <= 2048");
    TORCH_CHECK(ids.dtype() == torch::kInt, "ids int32 [P]");
    TORCH_CHECK(g.dtype() == torch::kInt && g.size(0) >= P && g.size(1) == 2 + MOE_GR && ng.numel() == 1, "groups");
    float* yd_p = (yd.has_value() && yd->defined()) ? (float*)yd->data_ptr() : nullptr;
    const int H = (yd_p != nullptr) ? (int)yd->size(1) : 0;
    const size_t smem = (size_t)(2 * E) * sizeof(int);
    relu2_groups_fast_kernel<<<1, 256, smem, st>>>(
        (const int*)ids.data_ptr(), P, (int)E, (int)gr,
        (int*)g.data_ptr(), (int*)ng.data_ptr(), yd_p, H);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nh_relu2_up_group(torch::Tensor x, torch::Tensor g, torch::Tensor ng, int64_t S, torch::Tensor tr, torch::Tensor kb,
                       torch::Tensor su, torch::Tensor sv, torch::Tensor a, int64_t kbmax, double clamp_scale, int64_t gr) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int H = x.size(1), P = a.size(0), I = a.size(1);
    if (P == 0) return;
    TORCH_CHECK(gr >= 1 && gr <= MOE_GR, "gr in 1..MOE_GR");
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16 [M, X]");
    TORCH_CHECK(a.dtype() == torch::kBFloat16 && a.is_contiguous() && g.size(0) >= P, "a bf16 [P, I]");
    TORCH_CHECK(H % 128 == 0 && I % 128 == 0, "X, I multiples of 128");
    const size_t smem = group_smem_of(H, (int)kbmax, (int)gr);
    TORCH_CHECK(smem <= 96 * 1024, "grouped up shared memory");
    if (clamp_scale > 0.0) {
        const float sc = (float)clamp_scale, inv = 1.0f / sc;
        cudaFuncSetAttribute(relu2_up_group_kernel<ST, WARPS, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        relu2_up_group_kernel<ST, WARPS, true><<<dim3(I / 128, P), dim3(32 * WARPS), smem, st>>>(
            (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const int*)g.data_ptr(), (const int*)ng.data_ptr(), (int)S,
            args_of(tr, kb, su, sv), (__nv_bfloat16*)a.data_ptr(), H, I, sc, inv, (int)gr);
    } else {
        cudaFuncSetAttribute(relu2_up_group_kernel<ST, WARPS, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        relu2_up_group_kernel<ST, WARPS, false><<<dim3(I / 128, P), dim3(32 * WARPS), smem, st>>>(
            (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const int*)g.data_ptr(), (const int*)ng.data_ptr(), (int)S,
            args_of(tr, kb, su, sv), (__nv_bfloat16*)a.data_ptr(), H, I, 0.f, 0.f, (int)gr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nh_relu2_down_group(torch::Tensor a, torch::Tensor g, torch::Tensor ng, torch::Tensor tr, torch::Tensor kb,
                         torch::Tensor su, torch::Tensor sv, torch::Tensor yd, int64_t kbmax, bool out_f32, int64_t gr) {
    const at::cuda::OptionalCUDAGuard guard(a.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = a.size(0), I = a.size(1), H = yd.size(1);
    if (P == 0) return;
    TORCH_CHECK(gr >= 1 && gr <= MOE_GR, "gr in 1..MOE_GR");
    TORCH_CHECK(a.dtype() == torch::kBFloat16 && a.is_contiguous(), "a bf16 [P, I]");
    TORCH_CHECK(yd.dtype() == torch::kFloat && yd.is_contiguous() && yd.size(0) == P, "yd fp32 [P, X]");
    const size_t smem = group_smem_of(I, (int)kbmax, (int)gr);
    TORCH_CHECK(smem <= 96 * 1024, "grouped down shared memory");
    if (out_f32) {
        cudaFuncSetAttribute(relu2_down_group_kernel<ST, WARPS, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        relu2_down_group_kernel<ST, WARPS, true><<<dim3(H / 128, P), dim3(32 * WARPS), smem, st>>>(
            (const __nv_bfloat16*)a.data_ptr(), (const int*)g.data_ptr(), (const int*)ng.data_ptr(), args_of(tr, kb, su, sv),
            (float*)yd.data_ptr(), H, I, (int)gr);
    } else {
        cudaFuncSetAttribute(relu2_down_group_kernel<ST, WARPS, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        relu2_down_group_kernel<ST, WARPS, false><<<dim3(H / 128, P), dim3(32 * WARPS), smem, st>>>(
            (const __nv_bfloat16*)a.data_ptr(), (const int*)g.data_ptr(), (const int*)ng.data_ptr(), args_of(tr, kb, su, sv),
            (float*)yd.data_ptr(), H, I, (int)gr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ size_t relu2_frag_at(int r, int k, int KT) {
    const int rr = r & 15, kk = k & 15;
    const int lane = (rr & 7) * 4 + ((kk & 7) >> 1), reg = (rr >> 3) + 2 * (kk >> 3);
    return (((((size_t)(r >> 4) * KT + (k >> 4)) * 32 + lane) * 4 + reg) << 1) + (kk & 1);
}

__device__ __forceinline__ void relu2_store_frag4(__half* XH, int r, int k, int KT,
                                                  float v0, float v1, float v2, float v3) {
    *reinterpret_cast<__half2*>(XH + relu2_frag_at(r, k, KT)) = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
    *reinterpret_cast<__half2*>(XH + relu2_frag_at(r, k + 2, KT)) = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
}

// Non-gated activation + down-projection input rotation for Tensor-Core grouped prefill:
//   ACT_KIND=1: relu2         a = bf16(relu(bf16(u))^2)
//   ACT_KIND=2: clamped_relu2 a = bf16(bf16(scale * tanh(u / scale))^2) for u > 0 else 0
// Reads Y[r] (`fp32` when IN_F32 else `bf16`), rotates with a.su[EID[i]*2 + 1] into fragment-order XH.
template <int ACT_KIND, bool IN_F32>
__global__ void __launch_bounds__(128) relu2_pair_act_rot_kernel(const void* __restrict__ Yv,
        const int* __restrict__ EID, const int* __restrict__ PROW, MoEArgs a, __half* __restrict__ XH,
        int I, float scale, float inv_scale) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.y * 4 + warp;
    if (blk * 128 >= I) return;
    const int i = blockIdx.x, r = PROW[i];
    const int k = blk * 128 + 4 * lane;
    float uv[4];
    if constexpr (IN_F32) {
        const float4 f = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(Yv) + (size_t)r * I + k);
        uv[0] = f.x; uv[1] = f.y; uv[2] = f.z; uv[3] = f.w;
    } else {
        const uint2 ur = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(Yv) + (size_t)r * I + k);
        uv[0] = __uint_as_float(ur.x << 16);
        uv[1] = __uint_as_float(ur.x & 0xffff0000u);
        uv[2] = __uint_as_float(ur.y << 16);
        uv[3] = __uint_as_float(ur.y & 0xffff0000u);
    }
    const uint2 sr = *reinterpret_cast<const uint2*>(a.su[EID[i] * 2 + 1] + k);
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if constexpr (ACT_KIND == 2) {
            if (uv[q] <= 0.0f) {
                v[q] = 0.0f;
            } else {
                float th;
                asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(uv[q] * inv_scale));
                const float c = bfr(scale * th);
                v[q] = bfr(c * c);
            }
        } else {
            const float c = fmaxf(bfr(uv[q]), 0.0f);
            v[q] = bfr(c * c);
        }
    }
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
    float v0 = v[0] * __low2float(s01), v1 = v[1] * __high2float(s01);
    float v2 = v[2] * __low2float(s23), v3 = v[3] * __high2float(s23);
    wht128(v0, v1, v2, v3, lane);
    relu2_store_frag4(XH, r, k, I / 16, v0, v1, v2, v3);
}

void nh_pair_act_rot(torch::Tensor y, torch::Tensor eid, torch::Tensor prow, torch::Tensor tr, torch::Tensor kb,
                     torch::Tensor su, torch::Tensor sv, torch::Tensor xh, int64_t act_kind, double clamp_scale) {
    const at::cuda::OptionalCUDAGuard guard(y.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int R = y.size(0), I = y.size(1), P = eid.numel();
    TORCH_CHECK((y.dtype() == torch::kFloat || y.dtype() == torch::kBFloat16) && y.is_contiguous() && I % 128 == 0,
                "y fp32/bf16 [R, I]");
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.numel() == (int64_t)R * I, "xh fp16 [R, I]");
    TORCH_CHECK(eid.dtype() == torch::kInt && prow.dtype() == torch::kInt && prow.numel() == P, "eid/prow int32 [P]");
    TORCH_CHECK(act_kind == 1 || (act_kind == 2 && clamp_scale > 0.0), "act_kind 1=relu2, 2=clamped_relu2 (scale>0)");
    if (P == 0) return;
    const dim3 grid(P, (I / 128 + 3) / 4);
    const MoEArgs a = args_of(tr, kb, su, sv);
    const float sc = (float)clamp_scale, inv = (act_kind == 2) ? (1.0f / sc) : 0.0f;
    if (y.dtype() == torch::kFloat) {
        if (act_kind == 2) {
            relu2_pair_act_rot_kernel<2, true><<<grid, 128, 0, st>>>(y.data_ptr(), (const int*)eid.data_ptr(),
                (const int*)prow.data_ptr(), a, (__half*)xh.data_ptr(), I, sc, inv);
        } else {
            relu2_pair_act_rot_kernel<1, true><<<grid, 128, 0, st>>>(y.data_ptr(), (const int*)eid.data_ptr(),
                (const int*)prow.data_ptr(), a, (__half*)xh.data_ptr(), I, 0.f, 0.f);
        }
    } else {
        if (act_kind == 2) {
            relu2_pair_act_rot_kernel<2, false><<<grid, 128, 0, st>>>(y.data_ptr(), (const int*)eid.data_ptr(),
                (const int*)prow.data_ptr(), a, (__half*)xh.data_ptr(), I, sc, inv);
        } else {
            relu2_pair_act_rot_kernel<1, false><<<grid, 128, 0, st>>>(y.data_ptr(), (const int*)eid.data_ptr(),
                (const int*)prow.data_ptr(), a, (__half*)xh.data_ptr(), I, 0.f, 0.f);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
