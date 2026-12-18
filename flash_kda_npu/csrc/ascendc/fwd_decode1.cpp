// Single-token (T=1) recurrent decode for KDA. One AIV block per
// (sequence, head): applies the activated log-decay to the carried state,
// applies the beta-gated delta update and emits the output row.
// State storage is [n_seq, H, V, K] (V-first, as consumed by fwd());
// row-local reductions run over the contiguous K axis.
// Gate semantics mirror the torch decode reference (oracle _kda_post_gate):
// softplus mode g = -exp(A_log) * softplus(x + dt_bias); lower-bound mode
// g = lower_bound * sigmoid(exp(A_log) * (x + dt_bias)). No per-token
// log-decay clamp: a single exp() stays finite in FP32 for any softplus
// output, matching the reference on extreme gates.
// Same-pipe RAW/WAR between vector instructions is not ordered on this
// hardware (see the radix-8 note in fwd_kernel1_pre_gram.cpp), so every
// dependent pair carries an explicit PIPE_V barrier and cross-pipe reads
// go through V_S/V_MTE3 events. The delta term uses the production
// Brcb-broadcast idiom: per-row scalars expand to 8-lane groups, then a
// matrix Mul with src1 rep stride 1 and block stride 0 scales whole rows.
#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t KD = 128;
constexpr int32_t RD = 64;
// WholeReduceSum packs one result per repeat, consecutive floats
// (production RowReduce consumes them with elementwise count-mode ops).

// The raw vector exp instruction on this core carries an argument-
// proportional bias (about -x/512 on the log scale for x < 0 and 3x that
// for x > 0), which poisons both the beta sigmoid and the state decay.
// This helper computes exp with explicit range reduction: r = x*log2(e),
// n = floor(r), and exp(x) = 2^n * exp(r*log2(2) - n*log2(2)) where the
// fractional exponential is a degree-10 Taylor polynomial and 2^n is built
// bit-exactly from the exponent field. Scratch tensors ea/eb (float) and
// n32/sh (int32) must each hold cnt elements. dst may alias src.
__aicore__ inline void ExpAccurate(
    const LocalTensor<float> &dst, const LocalTensor<float> &src,
    const LocalTensor<float> &ea, const LocalTensor<float> &eb,
    const LocalTensor<int32_t> &n32, const LocalTensor<int32_t> &sh,
    int32_t cnt) {
    Muls(ea, src, 1.4426950408889634f, cnt);
    PipeBarrier<PIPE_V>();
    Duplicate(eb, 127.0f, cnt);
    PipeBarrier<PIPE_V>();
    Min(ea, ea, eb, cnt);
    PipeBarrier<PIPE_V>();
    Duplicate(eb, -126.0f, cnt);
    PipeBarrier<PIPE_V>();
    Max(ea, ea, eb, cnt);
    PipeBarrier<PIPE_V>();
    Cast(n32, ea, RoundMode::CAST_FLOOR, cnt);
    PipeBarrier<PIPE_V>();
    Cast(eb, n32, RoundMode::CAST_NONE, cnt);
    PipeBarrier<PIPE_V>();
    Sub(ea, ea, eb, cnt);
    PipeBarrier<PIPE_V>();
    Muls(ea, ea, 0.6931471805599453f, cnt);
    PipeBarrier<PIPE_V>();
    Duplicate(eb, 2.7557319223985893e-07f, cnt);
    PipeBarrier<PIPE_V>();
    Mul(eb, eb, ea, cnt);
    PipeBarrier<PIPE_V>();
    Adds(eb, eb, 2.7557319223985893e-06f, cnt);
    PipeBarrier<PIPE_V>();
    Mul(eb, eb, ea, cnt);
    PipeBarrier<PIPE_V>();
    Adds(eb, eb, 2.4801587301587302e-05f, cnt);
    PipeBarrier<PIPE_V>();
    Mul(eb, eb, ea, cnt);
    PipeBarrier<PIPE_V>();
    Adds(eb, eb, 1.9841269841269841e-04f, cnt);
    PipeBarrier<PIPE_V>();
    Mul(eb, eb, ea, cnt);
    PipeBarrier<PIPE_V>();
    Adds(eb, eb, 1.3888888888888889e-03f, cnt);
    PipeBarrier<PIPE_V>();
    Mul(eb, eb, ea, cnt);
    PipeBarrier<PIPE_V>();
    Adds(eb, eb, 8.3333333333333333e-03f, cnt);
    PipeBarrier<PIPE_V>();
    Mul(eb, eb, ea, cnt);
    PipeBarrier<PIPE_V>();
    Adds(eb, eb, 4.1666666666666667e-02f, cnt);
    PipeBarrier<PIPE_V>();
    Mul(eb, eb, ea, cnt);
    PipeBarrier<PIPE_V>();
    Adds(eb, eb, 1.6666666666666667e-01f, cnt);
    PipeBarrier<PIPE_V>();
    Mul(eb, eb, ea, cnt);
    PipeBarrier<PIPE_V>();
    Adds(eb, eb, 5.0e-01f, cnt);
    PipeBarrier<PIPE_V>();
    Mul(eb, eb, ea, cnt);
    PipeBarrier<PIPE_V>();
    Adds(eb, eb, 1.0e+00f, cnt);
    PipeBarrier<PIPE_V>();
    Mul(eb, eb, ea, cnt);
    PipeBarrier<PIPE_V>();
    Adds(eb, eb, 1.0e+00f, cnt);
    PipeBarrier<PIPE_V>();
    Adds(n32, n32, 127, cnt);
    PipeBarrier<PIPE_V>();
    ShiftLeft(n32, n32, sh, cnt);
    PipeBarrier<PIPE_V>();
    Mul(dst, eb, n32.ReinterpretCast<float>(), cnt);
    PipeBarrier<PIPE_V>();
}

extern "C" __global__ __aicore__ void kda_decode1(
    GM_ADDR pq, GM_ADDR pk, GM_ADDR pv, GM_ADDR pg, GM_ADDR pbeta,
    GM_ADDR pAlog, GM_ADDR pdtb, GM_ADDR pstate, GM_ADDR po,
    int32_t nseq, int32_t heads, float scale, int32_t gateMode,
    float lowerBound) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t b = GetBlockIdx();
    if (b >= nseq * heads) return;
    const int32_t h = b % heads;
    const uint64_t row = uint64_t(b) * KD;
    const uint64_t soff = row * KD;

    TPipe pipe;
    TEventID e2v = pipe.AllocEventID<HardEvent::MTE2_V>();
    TEventID v2s = pipe.AllocEventID<HardEvent::V_S>();
    TEventID v2e3 = pipe.AllocEventID<HardEvent::V_MTE3>();
    TBuf<TPosition::VECCALC> bSt, bP0, bRow, bVi, bVib, bRs, bRs2, bQf, bKf,
        bVf, bGf, bBias, bQb, bKb, bVb, bGb, bOb, bAlog, bBt,
    bExA, bExB, bExN, bExSh;
    pipe.InitBuffer(bSt, KD * KD * 4);
    pipe.InitBuffer(bP0, KD * KD * 4);
    pipe.InitBuffer(bRow, KD * 4);
    pipe.InitBuffer(bVi, KD * 4);
    pipe.InitBuffer(bVib, 8 * KD * 4);
    pipe.InitBuffer(bRs, KD * 4);
    pipe.InitBuffer(bRs2, KD * 4);
    pipe.InitBuffer(bQf, KD * 4);
    pipe.InitBuffer(bKf, KD * 4);
    pipe.InitBuffer(bVf, KD * 4);
    pipe.InitBuffer(bGf, KD * 4);
    pipe.InitBuffer(bBias, KD * 4);
    pipe.InitBuffer(bQb, KD * 2);
    pipe.InitBuffer(bKb, KD * 2);
    pipe.InitBuffer(bVb, KD * 2);
    pipe.InitBuffer(bGb, KD * 2);
    pipe.InitBuffer(bOb, KD * 2);
    pipe.InitBuffer(bAlog, 32);
    pipe.InitBuffer(bBt, 32);
    pipe.InitBuffer(bExA, KD * 4);
    pipe.InitBuffer(bExB, KD * 4);
    pipe.InitBuffer(bExN, KD * 4);
    pipe.InitBuffer(bExSh, KD * 4);
    LocalTensor<float> st = bSt.Get<float>(), p0 = bP0.Get<float>();
    LocalTensor<float> rowv = bRow.Get<float>();
    LocalTensor<float> vi = bVi.Get<float>(), vib = bVib.Get<float>();
    LocalTensor<float> rs = bRs.Get<float>(), rs2 = bRs2.Get<float>();
    LocalTensor<float> qf = bQf.Get<float>(), kf = bKf.Get<float>();
    LocalTensor<float> vf = bVf.Get<float>(), gf = bGf.Get<float>();
    LocalTensor<float> bias = bBias.Get<float>();
    LocalTensor<float> alog = bAlog.Get<float>(), bt = bBt.Get<float>();
    LocalTensor<float> exA = bExA.Get<float>(), exB = bExB.Get<float>();
    LocalTensor<int32_t> exN = bExN.Get<int32_t>();
    LocalTensor<int32_t> exSh = bExSh.Get<int32_t>();
    LocalTensor<bfloat16_t> qb = bQb.Get<bfloat16_t>(), kb = bKb.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> vb = bVb.Get<bfloat16_t>(), gb = bGb.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> ob = bOb.Get<bfloat16_t>();

    GlobalTensor<bfloat16_t> Q, K, V, G, O;
    GlobalTensor<float> Beta, Alog, Bias, St;
    Q.SetGlobalBuffer((__gm__ bfloat16_t *)pq);
    K.SetGlobalBuffer((__gm__ bfloat16_t *)pk);
    V.SetGlobalBuffer((__gm__ bfloat16_t *)pv);
    G.SetGlobalBuffer((__gm__ bfloat16_t *)pg);
    O.SetGlobalBuffer((__gm__ bfloat16_t *)po);
    Beta.SetGlobalBuffer((__gm__ float *)pbeta);
    Alog.SetGlobalBuffer((__gm__ float *)pAlog);
    Bias.SetGlobalBuffer((__gm__ float *)pdtb);
    St.SetGlobalBuffer((__gm__ float *)pstate);

    DataCopy(qb, Q[row], KD);
    DataCopy(kb, K[row], KD);
    DataCopy(vb, V[row], KD);
    DataCopy(gb, G[row], KD);
    DataCopy(bias, Bias[uint64_t(h) * KD], KD);
    const DataCopyPadExtParams<float> padScalar(true, 0, 7, 0);
    DataCopyPad(alog, Alog[h], DataCopyExtParams(1, 4, 0, 0, 0), padScalar);
    DataCopyPad(bt, Beta[b], DataCopyExtParams(1, 4, 0, 0, 0), padScalar);
    DataCopy(st, St[soff], KD * KD);
    SetFlag<HardEvent::MTE2_V>(e2v);
    WaitFlag<HardEvent::MTE2_V>(e2v);
    Duplicate(exSh, 23, KD);
    PipeBarrier<PIPE_V>();

    Cast(qf, qb, RoundMode::CAST_NONE, KD);
    PipeBarrier<PIPE_V>();
    Cast(kf, kb, RoundMode::CAST_NONE, KD);
    PipeBarrier<PIPE_V>();
    Cast(vf, vb, RoundMode::CAST_NONE, KD);
    PipeBarrier<PIPE_V>();
    Cast(gf, gb, RoundMode::CAST_NONE, KD);
    PipeBarrier<PIPE_V>();

    // Gate activation: g = act(x + dt_bias), then gexp = exp(g).
    Add(gf, gf, bias, KD);
    PipeBarrier<PIPE_V>();
    ExpAccurate(alog, alog, exA, exB, exN, exSh, 8);
    PipeBarrier<PIPE_V>();
    // In-kernel beta sigmoid: b = 1 / (1 + exp(-x)).
    Muls(bt, bt, -1.0f, 8);
    PipeBarrier<PIPE_V>();
    ExpAccurate(bt, bt, exA, exB, exN, exSh, 8);
    PipeBarrier<PIPE_V>();
    Adds(bt, bt, 1.0f, 8);
    PipeBarrier<PIPE_V>();
    Duplicate(rowv, 1.0f, 8);
    PipeBarrier<PIPE_V>();
    Div(bt, rowv, bt, 8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(v2s);
    WaitFlag<HardEvent::V_S>(v2s);
    const float aexp = alog.GetValue(0);
    const float bval = bt.GetValue(0);
    if (gateMode == 0) {
        Muls(gf, gf, aexp, KD);
        PipeBarrier<PIPE_V>();
        Muls(gf, gf, -1.0f, KD);
        PipeBarrier<PIPE_V>();
        ExpAccurate(gf, gf, exA, exB, exN, exSh, KD);
        PipeBarrier<PIPE_V>();
        Adds(gf, gf, 1.0f, KD);
        PipeBarrier<PIPE_V>();
        Duplicate(rowv, 1.0f, KD);
        PipeBarrier<PIPE_V>();
        Div(gf, rowv, gf, KD);
        PipeBarrier<PIPE_V>();
        Muls(gf, gf, lowerBound, KD);
    } else {
        Muls(rowv, gf, -1.0f, KD);
        PipeBarrier<PIPE_V>();
        Min(rowv, rowv, gf, KD);
        PipeBarrier<PIPE_V>();
        Sub(gf, gf, rowv, KD);
        PipeBarrier<PIPE_V>();
        Muls(gf, gf, 0.5f, KD);
        PipeBarrier<PIPE_V>();
        ExpAccurate(rowv, rowv, exA, exB, exN, exSh, KD);
        PipeBarrier<PIPE_V>();
        Adds(rowv, rowv, 1.0f, KD);
        PipeBarrier<PIPE_V>();
        Ln(rowv, rowv, KD);
        PipeBarrier<PIPE_V>();
        Add(gf, gf, rowv, KD);
        PipeBarrier<PIPE_V>();
        Muls(gf, gf, -aexp, KD);
    }
    PipeBarrier<PIPE_V>();
    ExpAccurate(gf, gf, exA, exB, exN, exSh, KD);
    PipeBarrier<PIPE_V>();
    // gexp is per-K-channel (g is a key-dim gate): state decays along the
    // K axis, matching the FLA KDA recurrent/chunk semantics.

    // L2-normalize k, and q with the softmax scale folded in.
    Mul(rowv, kf, kf, KD);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(rs, rowv, RD, 1, 1, 1, 8);
    WholeReduceSum(rs2, rowv[RD], RD, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Add(rs, rs, rs2, 1);
    PipeBarrier<PIPE_V>();
    Adds(rs, rs, 1e-12f, 1);
    PipeBarrier<PIPE_V>();
    Rsqrt(rs, rs, 1);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(v2s);
    WaitFlag<HardEvent::V_S>(v2s);
    const float kin = rs.GetValue(0);
    Muls(kf, kf, kin, KD);
    PipeBarrier<PIPE_V>();
    Mul(rowv, qf, qf, KD);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(rs, rowv, RD, 1, 1, 1, 8);
    WholeReduceSum(rs2, rowv[RD], RD, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Add(rs, rs, rs2, 1);
    PipeBarrier<PIPE_V>();
    Adds(rs, rs, 1e-12f, 1);
    PipeBarrier<PIPE_V>();
    Rsqrt(rs, rs, 1);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(v2s);
    WaitFlag<HardEvent::V_S>(v2s);
    const float qin = scale * rs.GetValue(0);
    Muls(qf, qf, qin, KD);
    PipeBarrier<PIPE_V>();

    // Decay the state in place along the K axis: st[v,k] *= gexp[k]. The
    // delta prediction must run against the DECAYED state (FLA semantics:
    // s = s*diag(gexp); t = kn @ s; s += kn (outer) beta*(v - t)).
    Mul(st, st, gf, RD, KD, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    Mul(st[RD], st[RD], gf[RD], RD, KD, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    PipeBarrier<PIPE_V>();

    // Per-row kn dot products against the decayed state (t values),
    // accumulated straight into rs.
    Mul(p0, st, kf, RD, KD, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    Mul(p0[RD], st[RD], kf[RD], RD, KD, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    PipeBarrier<PIPE_V>();
    WholeReduceSum(rs, p0, RD, KD, 1, 1, 16);
    WholeReduceSum(rs2, p0[RD], RD, KD, 1, 1, 16);
    PipeBarrier<PIPE_V>();
    Add(rs, rs, rs2, KD);
    PipeBarrier<PIPE_V>();

    // vi = beta * (v - t), broadcast per row via Brcb; the delta term is
    // built in p0 and added back onto the decayed state.
    Sub(vi, vf, rs, KD);
    PipeBarrier<PIPE_V>();
    Muls(vi, vi, bval, KD);
    PipeBarrier<PIPE_V>();
    Brcb(vib, vi, 16, BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    Mul(p0, kf, vib, RD, KD, BinaryRepeatParams(1, 1, 0, 16, 0, 1));
    Mul(p0[RD], kf[RD], vib, RD, KD, BinaryRepeatParams(1, 1, 0, 16, 0, 1));
    PipeBarrier<PIPE_V>();
    Add(st, st, p0, RD, KD, BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    PipeBarrier<PIPE_V>();
    Add(st[RD], st[RD], p0[RD], RD, KD, BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    PipeBarrier<PIPE_V>();

    // Output row: per-row qn dot products against the updated state.
    Mul(p0, st, qf, RD, KD, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    Mul(p0[RD], st[RD], qf[RD], RD, KD, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    PipeBarrier<PIPE_V>();
    WholeReduceSum(rs, p0, RD, KD, 1, 1, 16);
    WholeReduceSum(rs2, p0[RD], RD, KD, 1, 1, 16);
    PipeBarrier<PIPE_V>();
    Add(rs, rs, rs2, KD);
    PipeBarrier<PIPE_V>();
    Cast(ob, rs, RoundMode::CAST_RINT, KD);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(v2e3);
    WaitFlag<HardEvent::V_MTE3>(v2e3);
    DataCopy(St[soff], st, KD * KD);
    DataCopy(O[row], ob, KD);
    SetFlag<HardEvent::MTE3_V>(v2e3);
    WaitFlag<HardEvent::MTE3_V>(v2e3);
}
