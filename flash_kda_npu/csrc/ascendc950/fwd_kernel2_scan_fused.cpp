// Fully fused solve + recurrence scan. The batched wide solve, the L1
// assembly and the Cube W/U pass are folded into the persistent per-head
// chunk loop: each AIV substitution runs one chunk ahead of the Cube
// stages that consume it, so the unbatched row solves hide under the
// matmul critical path and the W/U GM round trips disappear.
//
// Per chunk the AIC performs the coupling products X22@Lneg21@X11, the
// W = A16@Rk and U = A16@Rv matmuls and the recurrence products; one AIV
// subcore performs the two 32x32 diagonal row solves, both perform the
// residual subtraction and the state update. A16 reaches the Cube
// through L1 slots written by the AIV (double buffered per chunk
// parity), U reaches the AIV through the direct L0C->UB Fixpipe route,
// and W stays in L1 between the two Cube stages. Outputs match the
// split-kernel path: the substitution uses the same SolveRowVF helper
// and rounding as the wide solve, and every downstream operand layout
// is unchanged.
#include "kernel_operator.h"
using namespace AscendC;
namespace kda950sf {
// Same sub-block extraction the L1 assembly kernel uses on its GM tiles.
__aicore__ inline void LoadInverseSub(LocalTensor<bfloat16_t> dst,
                                      LocalTensor<bfloat16_t> src, bool trans) {
    LoadData2DParamsV2 p{};
    p.mStep = 2; p.kStep = 2; p.srcStride = 4; p.dstStride = 2;
    p.ifTranspose = trans;
    LoadData(dst, src, p);
}
constexpr int M = KDA_CHUNK, D = 128, BV = 64, FR = 16, NB = M / FR;
constexpr int S = M / 2, SS = S * S;
constexpr int TILE = M * BV, STATE = BV * D, MAXH = KDA_MAXH;
constexpr int RX_STRIDE = 64 * BV;
static_assert(M == 64, "fused scan requires M64");
static_assert(MAXH <= 4, "head map and UB budget require MAXH <= 4");
constexpr int D13 = 128 * 1024, WORK = 192 * 1024, TX = 208 * 1024;
constexpr int D4 = 224 * 1024, OUT = TX;
// Dedicated upper-half receive window for the state update: the phase-2
// fixpipe used to alias it into rx13_all[(s+1)%4], a cross-head overlap
// that left no protocol hole but is the only UB window written by one
// head's phase-2 fixpipe and read under another head's UPDATE_READY.
constexpr int RX4U = 228 * 1024;
constexpr int EYE = 240 * 1024, ND = EYE + SS * 4, LNX = ND + M * M * 2;
static_assert(RX4U + 2 * RX_STRIDE <= EYE, "rx4 upper window budget");
// Decay rides in the LNX slot: the negated strict band is dead once its
// UbToL1Nz completes, well before the update stage loads decay.
constexpr int DEC = LNX;
static_assert(MAXH * RX_STRIDE * 4 <= WORK - D13, "per-head receive slots");
static_assert(LNX + SS * 2 <= 256 * 1024, "UB capacity");
static_assert(DEC + D * 4 <= LNX + SS * 2, "decay alias budget");
constexpr int LS = 0, LV = 128 * 1024, LX = 192 * 1024;
constexpr int LQ = 272 * 1024, LA = 288 * 1024, LK = 296 * 1024;
constexpr int XS = 312 * 1024, NS = XS + MAXH * 2 * M * M * 2;
constexpr int WP = NS + MAXH * 2 * SS * 2, PR = WP + M * D * 2;
constexpr int RB = PR + SS * 2;
static_assert(RB + M * D * 2 <= 512 * 1024, "L1 capacity");
constexpr int A_ELEMS = 2 * M * D;
constexpr int HOLD_D2 = D * D + 2 * TILE;
static_assert((HOLD_D2 + MAXH * 2 * TILE) * 4 <= 256 * 1024, "L0C capacity");
static_assert(A_ELEMS * 2 <= 64 * 1024, "L0A capacity");
static_assert((D * M + 2 * BV * M) * 2 <= 64 * 1024, "L0B capacity");
constexpr uint16_t STATE_READY = 0, RESID_READY = 4;
// PRODUCTS/UPDATE_READY live on the CV-proven flag ids; SUBST_READY uses
// the last free id (12 collides with UPDATE_READY).
constexpr uint16_t UPDATE_READY = 12, PRODUCTS_READY = 8;
constexpr uint16_t SUBST_READY = 15, UPDATE_FREE = 13;
// U_FREE: credit for the shared UB work slot. Cube's D1 loop writes the
// U tile of head s into work and immediately computes head s+1's tile, so
// head s's AIV consumption (Sub/Cast) must be acknowledged before the next
// overwrite. Both sides walk s in the same order, so one id carries the
// chain exactly like UPDATE_READY. Skipped heads still emit the credit so a
// short sequence cannot stall the chain.
constexpr uint16_t U_FREE = 14;
// Flag ids follow the hardware's proven routing: AIV-sourced sets land
// on ids 0-7/12/13, AIC-sourced sets on ids 8-11. SUBST and PRODUCTS
// are single ids whose set/wait orders match on both sides (both walk
// (chunk, s) in the same order), so the FIFO counter pairs them.
struct Schedule {
    int heads[MAXH], counts[MAXH], bases[MAXH], lengths[MAXH], nh = 0, chunks = 0;
    int64_t starts[MAXH];
    __aicore__ inline Schedule(int blk, int blocks, int bh, int nt, int nh_total, int tokens,
                               GM_ADDR seq_ptr, GM_ADDR map_ptr) {
        const auto seq = reinterpret_cast<__gm__ int64_t*>(seq_ptr);
        const auto map = reinterpret_cast<__gm__ int64_t*>(map_ptr);
        if (map != nullptr) {
            for (int s = 0; s < MAXH; ++s) {
                int h = map[blk * 4 + s];
                if (h >= 0) heads[nh++] = h;
            }
        } else {
            for (int h = blk; h < bh && nh < MAXH; h += blocks) heads[nh++] = h;
        }
        for (int s = 0; s < nh; ++s) {
            int h = heads[s], si = h / nh_total;
            counts[s] = seq == nullptr ? nt : seq[si * 4 + 3];
            bases[s] = seq == nullptr ? h * nt : seq[si * 4 + 2] * nh_total
                                                   + h % nh_total * counts[s];
            lengths[s] = seq == nullptr ? tokens : seq[si * 4 + 1];
            starts[s] = seq == nullptr ? int64_t(si) * tokens : seq[si * 4];
            if (counts[s] > chunks) chunks = counts[s];
        }
    }
};
}

extern "C" __global__ __aicore__ void kda_k2_scan_fused(
    GM_ADDR pL, GM_ADDR pRk, GM_ADDR pRv, GM_ADDR pQg, GM_ADDR pAqk, GM_ADDR pKgT,
    GM_ADDR pDecay, GM_ADDR pOut, GM_ADDR pH0, GM_ADDR pFinal, GM_ADDR pSequences,
    GM_ADDR pHeadMap, GM_ADDR pScratch,
    int32_t BH, int32_t NT, int32_t NV, int32_t NBLK, float scale, int32_t NH,
    int32_t finalBF16, int32_t T) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace kda950sf;
    TPipe pipe;
    if ASCEND_IS_AIC {
        // printf-off
        auto e21 = pipe.AllocEventID<HardEvent::MTE2_MTE1>();
        auto e1m = pipe.AllocEventID<HardEvent::MTE1_M>();
        auto emf = pipe.AllocEventID<HardEvent::M_FIX>();
        auto efm = pipe.AllocEventID<HardEvent::FIX_MTE1>();
        Schedule plan(GetBlockIdx(), NBLK, BH, NT, NH, T, pSequences, pHeadMap);
        if (!plan.nh) return;
        GlobalTensor<bfloat16_t> q, aq, kg, rk, rv;
        q.SetGlobalBuffer((__gm__ bfloat16_t*)pQg);
        aq.SetGlobalBuffer((__gm__ bfloat16_t*)pAqk);
        kg.SetGlobalBuffer((__gm__ bfloat16_t*)pKgT);
        rk.SetGlobalBuffer((__gm__ bfloat16_t*)pRk);
        rv.SetGlobalBuffer((__gm__ bfloat16_t*)pRv);
        // Cube-private products fixpipe straight into L1 at addresses
        // outside the corrupt region: fixpipe targets inside 312-426K
        // collide with concurrent AIV MTE3->L1 traffic (subst writes XS/NS)
        // and corrupt L1/L0A ECC. prlow/x21low land in the free gap at
        // 256-272K, wp at 448K above every AIV region. All verified
        // bit-exact against the CV split path over repeated launch sweeps.
        // The block-split W/U below consumes X21 directly from x21low, so
        // no cube product needs to reach the AIV-co-written xslot frame.
        // Coupling products are double-buffered by chunk parity: coupling
        // for chunk c+1 runs during iteration c, off the critical path of
        // the assembly -> W -> U chain that consumes it.
        static_assert(256 * 1024 + 4 * SS * 2 <= 272 * 1024, "coupling parity gap");
        LocalTensor<bfloat16_t> prlow(TPosition::B1, 256 * 1024, 2 * SS);
        LocalTensor<bfloat16_t> x21low(TPosition::A1, 256 * 1024 + 2 * SS * 2, 2 * SS);
        LocalTensor<bfloat16_t> lv_all(TPosition::A1, LV, MAXH * D * M);
        LocalTensor<bfloat16_t> lx_all(TPosition::B1, LX, MAXH * D * M);
        LocalTensor<bfloat16_t> lq(TPosition::A1, LQ, M * D);
        LocalTensor<bfloat16_t> la(TPosition::A1, LA, M * M);
        LocalTensor<bfloat16_t> lk(TPosition::B1, LK, M * D);
        LocalTensor<bfloat16_t> xs_all(TPosition::A1, XS, MAXH * 2 * M * M);
        LocalTensor<bfloat16_t> ns_all(TPosition::B1, NS, MAXH * 2 * SS);
        LocalTensor<bfloat16_t> wp(TPosition::A1, 448 * 1024, M * D);
        LocalTensor<bfloat16_t> rb(TPosition::B1, RB, M * D);
        LocalTensor<bfloat16_t> ls_all(TPosition::B1, LS, MAXH * 2 * STATE);
        LocalTensor<bfloat16_t> aa(TPosition::A2, 0, A_ELEMS);
        // Private A2 operand for the pipelined coupling passes; sits in the
        // unused upper half of the 64KB A2 window beside the W/U blocks.
        LocalTensor<bfloat16_t> ac(TPosition::A2, A_ELEMS * 2, SS);
        LocalTensor<bfloat16_t> bb(TPosition::B2, 0, 2 * STATE);
        LocalTensor<float> cc(TPosition::CO1, 0, HOLD_D2 + MAXH * 2 * TILE);
        LocalTensor<float> rx13_all(TPosition::VECCALC, D13, 4 * RX_STRIDE);
        LocalTensor<float> work(TPosition::VECCALC, WORK, TILE);
        LocalTensor<float> rx4(TPosition::VECCALC, D4, STATE / 2);
        // Prologue: couple chunk 0 for every head so the main loop can run
        // coupling one chunk ahead of its consumers. Coupling forms the
        // lower-left block of the inverse from the negated strict band and
        // the diagonal inverses (solve_l1 sequence: pass 0 forms Lneg@X11,
        // pass 1 applies X22 to its transpose); products land in the
        // chunk-parity slot of the L1 gap.
#ifndef KDA_SKIP_COUPLE
        for (int s = 0; s < plan.nh; ++s) {
            if (plan.counts[s] <= 0) continue;
            auto xslot = xs_all[s * 2 * M * M];
#ifndef KDA_SKIP_SUBST
            CrossCoreWaitFlag(SUBST_READY);
            PipeBarrier<PIPE_ALL>();
#endif
            kda950::LoadNz<S, S>(ac, ns_all[s * 2 * SS]);
            kda950sf::LoadInverseSub(bb, xslot, true);
            SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
            Mmad(cc, ac, bb, MmadParams(S, S, S, 0, false, true));
            SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
            kda950::L0cToL1Nz<S, S>(prlow, cc);
            PipeBarrier<PIPE_ALL>();
            SetFlag<HardEvent::FIX_MTE1>(efm); WaitFlag<HardEvent::FIX_MTE1>(efm);
            kda950sf::LoadInverseSub(ac, xslot[2 * M * 16 + S * 16], false);
            kda950::LoadTransposeNz<S, S>(bb, prlow);
            SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
            Mmad(cc, ac, bb, MmadParams(S, S, S, 0, false, true));
            SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
            kda950::L0cToL1Nz<S, S>(x21low, cc);
            PipeBarrier<PIPE_ALL>();
            SetFlag<HardEvent::FIX_MTE1>(efm); WaitFlag<HardEvent::FIX_MTE1>(efm);
        }
#endif
        for (int chunk = 0; chunk < plan.chunks; ++chunk) {
            for (int s = 0; s < plan.nh; ++s) {
                if (chunk >= plan.counts[s]) continue;
                int c = plan.bases[s] + chunk;
                uint64_t off = uint64_t(c) * M * D;
                auto xslot = xs_all[(s * 2 + (chunk & 1)) * M * M];
                // Coupling for this chunk finished during the previous
                // iteration (or the prologue); the parity slot holds its
                // pass-2 product (X21).
                auto x21s = x21low[(chunk & 1) * SS];
#ifndef KDA_SKIP_WU
                // Block-split W/U: Xinv is lower block triangular
                // ([X11,0],[X21,X22]), so W = Xinv@Rk and U = Xinv@Rv split
                // into top = [X11|0]@R and bot = [X21|X22]@R. Two S-row
                // Mmads share the full R operand in B2 and never read the
                // full MxM Xinv frame, which eliminates the last cube
                // product -> GM -> L1 relay (the xslot publish). The upper
                // half of the subst frame is already [X11|0] because the
                // AIVs zero-fill the full frame before placing blocks.
                for (int k = 0; k < M / 16; ++k) {
                    for (int m = 0; m < S / 16; ++m) {
                        LoadData(aa[(k * 2 + m) * 256], xslot[k * 1024 + m * 256],
                                 LoadData2dParams(0, 1, 1, 0, 0, false, 0));
                        auto abot = aa[2048 + (k * 2 + m) * 256];
                        if (k < 2)
                            LoadData(abot, x21s[k * 512 + m * 256],
                                     LoadData2dParams(0, 1, 1, 0, 0, false, 0));
                        else
                            LoadData(abot, xslot[2560 + (k - 2) * 1024 + m * 256],
                                     LoadData2dParams(0, 1, 1, 0, 0, false, 0));
                    }
                }
                SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                DataCopy(rb, rk[off], Nd2NzParams(1, M, D, 0, D, M, 1, 0));
                SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                kda950::LoadTransposeNz<M, D>(bb, rb);
                SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                Mmad(cc, aa, bb, MmadParams(S, D, M, 0, false, true));
                SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                kda950::L0cToL1Nz<S, D, M>(wp, cc);
                Mmad(cc[TILE], aa[2048], bb, MmadParams(S, D, M, 0, false, true));
                SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                kda950::L0cToL1Nz<S, D, M>(wp[S * 16], cc[TILE]);
                PipeBarrier<PIPE_ALL>();
                SetFlag<HardEvent::FIX_MTE1>(efm); WaitFlag<HardEvent::FIX_MTE1>(efm);
#endif
                // The previous head's U tile must be consumed from the shared
                // work slot before this head's tile overwrites it.
                if (s > 0) CrossCoreWaitFlag(U_FREE);
#ifndef KDA_SKIP_WU
                for (int iv = 0; iv < 2; ++iv) {
                    // DataCopyParams count 32-byte blocks: a BV bf16 column
                    // slice is BV/16 blocks with (D-BV)/16 row stride.
                    DataCopy(rb, rv[off + iv * BV],
                             DataCopyParams(M, BV / 16, (D - BV) / 16, 0));
                    SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                    kda950::LoadTransposeNz<M, BV>(bb, rb);
                    SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                    Mmad(cc, aa, bb, MmadParams(S, BV, M, 0, false, true));
                    SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                    kda950::L0cToUb<S, BV>(work, cc, iv);
                    Mmad(cc[TILE], aa[2048], bb, MmadParams(S, BV, M, 0, false, true));
                    SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                    kda950::L0cToUb<S, BV>(work[S * BV], cc[TILE], iv);
                }
#endif
                // Software pipeline: couple chunk c+1 into the opposite
                // parity slot here, where the cube would otherwise idle on
                // the AIV state publish below. Coupling is state-independent
                // (reads only the substitution frame of chunk c+1), so its
                // two Mmad+fixpipe passes drop off the assembly -> W -> U
                // critical path of the next iteration.
#ifndef KDA_SKIP_COUPLE
                if (chunk + 1 < plan.counts[s]) {
                    auto xslot1 = xs_all[(s * 2 + ((chunk + 1) & 1)) * M * M];
                    auto prs1 = prlow[((chunk + 1) & 1) * SS];
                    auto x21s1 = x21low[((chunk + 1) & 1) * SS];
#ifndef KDA_SKIP_SUBST
                    CrossCoreWaitFlag(SUBST_READY);
                    PipeBarrier<PIPE_ALL>();
#endif
                    kda950::LoadNz<S, S>(ac, ns_all[(s * 2 + ((chunk + 1) & 1)) * SS]);
                    kda950sf::LoadInverseSub(bb, xslot1, true);
                    SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                    Mmad(cc, ac, bb, MmadParams(S, S, S, 0, false, true));
                    SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                    kda950::L0cToL1Nz<S, S>(prs1, cc);
                    PipeBarrier<PIPE_ALL>();
                    SetFlag<HardEvent::FIX_MTE1>(efm); WaitFlag<HardEvent::FIX_MTE1>(efm);
                    kda950sf::LoadInverseSub(ac, xslot1[2 * M * 16 + S * 16], false);
                    kda950::LoadTransposeNz<S, S>(bb, prs1);
                    SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                    Mmad(cc, ac, bb, MmadParams(S, S, S, 0, false, true));
                    SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                    kda950::L0cToL1Nz<S, S>(x21s1, cc);
                    PipeBarrier<PIPE_ALL>();
                    SetFlag<HardEvent::FIX_MTE1>(efm); WaitFlag<HardEvent::FIX_MTE1>(efm);
                }
#endif
                // D1 = W@S into the shared receive slot; D2 = qg@S is held
                // in L0C until phase two publishes it to the update staging.
                auto rx13 = rx13_all[s * RX_STRIDE];
                CrossCoreWaitFlag(STATE_READY + s);
#ifndef KDA_SKIP_D1
                kda950::LoadAFromNz<M, D>(aa, wp);
                DataCopy(lq, q[off], Nd2NzParams(1, M, D, 0, D, M, 1, 0));
                SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                kda950::LoadAFromNz<M, D>(aa[M * D], lq);
                auto ls = ls_all[s * 2 * STATE];
                for (int iv = 0; iv < 2; ++iv)
                    LoadData(bb[iv * STATE], ls[iv * STATE],
                             LoadData2dParams(0, STATE / 256, 1, 0, 0, false, 0));
                SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                for (int iv = 0; iv < 2; ++iv) {
                    Mmad(cc[iv * TILE], aa, bb[iv * STATE], MmadParams(M, BV, D, 0, false, true));
                    Mmad(cc[HOLD_D2 + (s * 2 + iv) * TILE], aa[M * D], bb[iv * STATE],
                         MmadParams(M, BV, D, 0, false, true));
                }
                SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                for (int iv = 0; iv < 2; ++iv)
                    kda950::L0cToUb<M, BV>(rx13, cc[iv * TILE], iv);
#endif
                CrossCoreSetFlag<2, PIPE_FIX>(PRODUCTS_READY + s);
            }
            for (int s = 0; s < plan.nh; ++s) {
                if (chunk >= plan.counts[s]) continue;
                int c = plan.bases[s] + chunk;
                uint64_t off = uint64_t(c) * M * D;
                auto lv = lv_all[s * D * M];
                auto lx = lx_all[s * D * M];
                auto rx13 = rx13_all[s * RX_STRIDE];
                auto rx4_upper = LocalTensor<float>(TPosition::VECCALC, RX4U, RX_STRIDE);
#ifndef KDA_SKIP_UPD
                PipeBarrier<PIPE_ALL>();
                if constexpr (M == FR) DataCopy(la, aq[uint64_t(c) * M * M], M * M);
                else DataCopy(la, aq[uint64_t(c) * M * M], Nd2NzParams(1, M, M, 0, M, M, 1, 0));
                for (int b = 0; b < NB; ++b)
                    DataCopy(lk[b * FR * D], kg[off + b * FR * D], Nd2NzParams(1, FR, D, 0, D, FR, 1, 0));
                // printf-off
#endif
                CrossCoreWaitFlag(RESID_READY + s);
#ifndef KDA_SKIP_UPD
                SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                kda950::LoadAFromNz<D, M>(aa, lv);
                kda950::LoadAFromNz<M, M>(aa[D * M], la);
                for (int b = 0; b < NB; ++b)
                    LoadDataWithTranspose(bb[b * (D / FR) * 256], lk[b * FR * D],
                                          LoadData2dTransposeParams(0, D / FR, 1, 0, 0));
                for (int iv = 0; iv < 2; ++iv)
                    LoadData(bb[D * M + iv * BV * M], lx[iv * BV * M],
                             LoadData2dParams(0, BV * M / 256, 1, 0, 0, false, 0));
                SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                Mmad(cc, aa, bb, MmadParams(D, D, M, 0, false, true));
                for (int iv = 0; iv < 2; ++iv)
                    Mmad(cc[D * D + iv * TILE], aa[D * M], bb[D * M + iv * BV * M],
                         MmadParams(M, BV, M, 0, false, true));
                SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
#endif
                CrossCoreWaitFlag(UPDATE_FREE);
#ifndef KDA_SKIP_UPD
#ifndef KDA_SKIP_UPDFP
                for (int iv = 0; iv < 2; ++iv) {
#ifndef KDA_SKIP_WRK
                    kda950::L0cToUb<M, BV>(work, cc[HOLD_D2 + (s * 2 + iv) * TILE], iv);
                    kda950::L0cToUb<M, BV>(rx13, cc[D * D + iv * TILE], iv);
#endif
#ifndef KDA_SKIP_RX4
                    kda950::L0cToUb<BV / 2, D, D>(rx4, cc[iv * BV * 16], iv);
                    kda950::L0cToUb<BV / 2, D, D>(rx4_upper, cc[(iv * BV + BV / 2) * 16], iv);
#endif
                }
#endif
#endif
                CrossCoreSetFlag<2, PIPE_FIX>(UPDATE_READY);
            }
            CrossCoreWaitFlag(UPDATE_FREE);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }
    if ASCEND_IS_AIV {
        // printf-off
        auto e2v = pipe.AllocEventID<HardEvent::MTE2_V>();
        auto ev3 = pipe.AllocEventID<HardEvent::V_MTE3>();
        auto e3v = pipe.AllocEventID<HardEvent::MTE3_V>();
        auto evm2 = pipe.AllocEventID<HardEvent::V_MTE2>();
        int ratio = GetTaskRation(), raw = GetBlockIdx();
        int blk = ratio == 0 ? raw : raw / ratio, iv = GetSubBlockIdx();
        // printf-off
        Schedule plan(blk, NBLK, BH, NT, NH, T, pSequences, pHeadMap);
        if (!plan.nh) return;
        GlobalTensor<float> lg, decay, initial, final32;
        GlobalTensor<bfloat16_t> output, final16;
        lg.SetGlobalBuffer((__gm__ float*)pL);
        decay.SetGlobalBuffer((__gm__ float*)pDecay);
        initial.SetGlobalBuffer((__gm__ float*)pH0);
        final32.SetGlobalBuffer((__gm__ float*)pFinal);
        final16.SetGlobalBuffer((__gm__ bfloat16_t*)pFinal);
        output.SetGlobalBuffer((__gm__ bfloat16_t*)pOut);
        LocalTensor<float> states(TPosition::VECCALC, 0, MAXH * STATE);
        LocalTensor<bfloat16_t> tx(TPosition::VECCALC, TX, STATE);
        LocalTensor<float> work(TPosition::VECCALC, WORK, TILE);
        LocalTensor<float> rx13_all(TPosition::VECCALC, D13, 4 * RX_STRIDE);
        LocalTensor<float> rx4(TPosition::VECCALC, D4, STATE / 2);
        LocalTensor<float> dec(TPosition::VECCALC, DEC, D);
        LocalTensor<bfloat16_t> ob(TPosition::VECCALC, OUT, TILE);
        // Substitution staging lives in the TX window while both pipes are
        // idle between the previous update and this chunk's residual.
        LocalTensor<float> lraw(TPosition::VECCALC, TX, 2 * SS);
        LocalTensor<float> af0(TPosition::VECCALC, TX + 2 * SS * 4, SS);
        LocalTensor<float> af1(TPosition::VECCALC, TX + 3 * SS * 4, SS);
        LocalTensor<float> eye(TPosition::VECCALC, EYE, SS);
        LocalTensor<bfloat16_t> nd(TPosition::VECCALC, ND, M * M);
        LocalTensor<bfloat16_t> nx(TPosition::VECCALC, LNX, SS);
        LocalTensor<bfloat16_t> xs_all(TPosition::A1, XS, MAXH * 2 * M * M);
        LocalTensor<bfloat16_t> ns_all(TPosition::B1, NS, MAXH * 2 * SS);
        if (iv == 0) {
            Duplicate(eye, 0.0f, SS);
            PipeBarrier<PIPE_V>();
            for (int i = 0; i < S; ++i) eye.SetValue(i * S + i, 1.0f);
            PipeBarrier<PIPE_V>();
        }
        for (int s = 0; s < plan.nh; ++s) {
            if (pH0 == nullptr) Duplicate(states[s * STATE], 0.0f, STATE);
            else DataCopy(states[s * STATE], initial[uint64_t(plan.heads[s] * 2 + iv) * STATE], STATE);
            PipeBarrier<PIPE_ALL>();
            if (plan.counts[s] == 0) continue;
            auto packed = rx13_all[s * RX_STRIDE].ReinterpretCast<bfloat16_t>();
            Cast(tx, states[s * STATE], RoundMode::CAST_RINT, STATE);
            PipeBarrier<PIPE_V>();
            kda950::PackNzUb<BV, D>(packed, tx);
            SetFlag<HardEvent::V_MTE3>(ev3); WaitFlag<HardEvent::V_MTE3>(ev3);
            LocalTensor<bfloat16_t> state_slot(TPosition::B1, LS + (s * 2 + iv) * STATE * 2, STATE);
            DataCopy(state_slot, packed, STATE);
            CrossCoreSetFlag<2, PIPE_MTE3>(STATE_READY + s);
            PipeBarrier<PIPE_ALL>();
        }
        PipeBarrier<PIPE_ALL>();
        // Substitution for chunk 0 runs before the chunk loop; iterations
        // printf-off
        // substitute chunk c+1 ahead of the Cube stages for chunk c.
#ifndef KDA_SKIP_SUBST
        for (int s = 0; s < plan.nh; ++s) {
            if (plan.counts[s] <= 0) continue;
            if (iv == 0) {
                int c = plan.bases[s];
                auto xslot = xs_all[s * 2 * M * M];
                auto nslot = ns_all[s * 2 * SS];
                // Gather the two diagonal blocks plus the strict lower-left
                // band (staged in af0), matching the wide solve's loads.
                DataCopy(lraw, lg[uint64_t(c) * M * M], DataCopyParams(S, S / 8, (M - S) / 8, 0));
                DataCopy(lraw[SS], lg[uint64_t(c) * M * M + S * M + S],
                         DataCopyParams(S, S / 8, (M - S) / 8, 0));
                DataCopy(af0, lg[uint64_t(c) * M * M + S * M],
                         DataCopyParams(S, S / 8, (M - S) / 8, 0));
                // printf-off
                SetFlag<HardEvent::MTE2_V>(e2v); WaitFlag<HardEvent::MTE2_V>(e2v);
                Muls(lraw, lraw, -1.0f, 2 * SS);
                PipeBarrier<PIPE_V>();
                // Export the negated strict band so the Cube coupling
                // absorbs the sign into its operand (wide-solve contract).
                // printf-off
                Muls(af0, af0, -1.0f, SS);
                PipeBarrier<PIPE_V>();
                Cast(nx, af0, RoundMode::CAST_RINT, SS);
                PipeBarrier<PIPE_V>();
                // printf-off
                for (int r = 0; r < S / 16; ++r)
                            kda950::UbToL1Nz<16, S, S>(nslot[r * 256], nx[r * S]);
                PipeBarrier<PIPE_ALL>();
                // printf-off
                for (int i = 0; i < S; ++i) {
                    kda950::SolveRowVF<S, 1>((__ubuf__ float*)af0.GetPhyAddr(),
                        (__ubuf__ float*)lraw.GetPhyAddr(),
                        (__ubuf__ float*)eye.GetPhyAddr(), i);
                    PipeBarrier<PIPE_V>();
                }
                for (int i = 0; i < S; ++i) {
                    kda950::SolveRowVF<S, 1>((__ubuf__ float*)af1.GetPhyAddr(),
                        (__ubuf__ float*)lraw[SS].GetPhyAddr(),
                        (__ubuf__ float*)eye.GetPhyAddr(), i);
                    PipeBarrier<PIPE_V>();
                }
                // printf-off
                Cast(tx, af0, RoundMode::CAST_RINT, SS);
                PipeBarrier<PIPE_V>();
                Cast(tx[SS], af1, RoundMode::CAST_RINT, SS);
                PipeBarrier<PIPE_V>();
                // Assemble the 64x64 inverse: diagonal blocks at their
                // tile positions, strict upper and lower left as zeros.
                // printf-off
                Duplicate(nd, bfloat16_t(0.0f), M * M);
                PipeBarrier<PIPE_V>();
                for (int half = 0; half < 2; ++half) {
                    DataCopy(nd[half ? S * M + S : 0], tx[half * SS],
                             DataCopyParams(S, S / 16, 0, (M - S) / 16));
                    PipeBarrier<PIPE_V>();
                }
                // printf-off
                for (int r = 0; r < M / 16; ++r) {
                    kda950::UbToL1Nz<16, M, M>(xslot[r * 256], nd[r * M]);
// printf-off
                }
                // printf-off
                PipeBarrier<PIPE_ALL>();
            }
            // printf-off
            CrossCoreSetFlag<2, PIPE_MTE3>(SUBST_READY);
        }
#endif
        for (int chunk = 0; chunk < plan.chunks; ++chunk) {
#ifndef KDA_SKIP_SUBST
            for (int s = 0; s < plan.nh; ++s) {
                if (chunk + 1 >= plan.counts[s]) continue;
                if (iv == 0) {
                        int c = plan.bases[s] + chunk + 1;
                        auto xslot = xs_all[(s * 2 + ((chunk + 1) & 1)) * M * M];
                        auto nslot = ns_all[(s * 2 + ((chunk + 1) & 1)) * SS];
                        // Gather the two diagonal blocks plus the strict lower-left
                        // band (staged in af0), matching the wide solve's loads.
                        DataCopy(lraw, lg[uint64_t(c) * M * M], DataCopyParams(S, S / 8, (M - S) / 8, 0));
                        DataCopy(lraw[SS], lg[uint64_t(c) * M * M + S * M + S],
                                 DataCopyParams(S, S / 8, (M - S) / 8, 0));
                        DataCopy(af0, lg[uint64_t(c) * M * M + S * M],
                                 DataCopyParams(S, S / 8, (M - S) / 8, 0));
                        SetFlag<HardEvent::MTE2_V>(e2v); WaitFlag<HardEvent::MTE2_V>(e2v);
                        Muls(lraw, lraw, -1.0f, 2 * SS);
                        PipeBarrier<PIPE_V>();
                        // Export the negated strict band so the Cube coupling
                        // absorbs the sign into its operand (wide-solve contract).
                        Muls(af0, af0, -1.0f, SS);
                        PipeBarrier<PIPE_V>();
                        Cast(nx, af0, RoundMode::CAST_RINT, SS);
                        PipeBarrier<PIPE_V>();
                        for (int r = 0; r < S / 16; ++r)
                            kda950::UbToL1Nz<16, S, S>(nslot[r * 256], nx[r * S]);
                        PipeBarrier<PIPE_ALL>();
                        for (int i = 0; i < S; ++i) {
                            kda950::SolveRowVF<S, 1>((__ubuf__ float*)af0.GetPhyAddr(),
                                (__ubuf__ float*)lraw.GetPhyAddr(),
                                (__ubuf__ float*)eye.GetPhyAddr(), i);
                            PipeBarrier<PIPE_V>();
                        }
                        for (int i = 0; i < S; ++i) {
                            kda950::SolveRowVF<S, 1>((__ubuf__ float*)af1.GetPhyAddr(),
                                (__ubuf__ float*)lraw[SS].GetPhyAddr(),
                                (__ubuf__ float*)eye.GetPhyAddr(), i);
                            PipeBarrier<PIPE_V>();
                        }
                        Cast(tx, af0, RoundMode::CAST_RINT, SS);
                        PipeBarrier<PIPE_V>();
                        Cast(tx[SS], af1, RoundMode::CAST_RINT, SS);
                        PipeBarrier<PIPE_V>();
                        // Assemble the 64x64 inverse: diagonal blocks at their
                        // tile positions, strict upper and lower left as zeros.
                        Duplicate(nd, bfloat16_t(0.0f), M * M);
                        PipeBarrier<PIPE_V>();
                        for (int half = 0; half < 2; ++half) {
                            DataCopy(nd[half ? S * M + S : 0], tx[half * SS],
                                     DataCopyParams(S, S / 16, 0, (M - S) / 16));
                            PipeBarrier<PIPE_V>();
                        }
                        for (int r = 0; r < M / 16; ++r)
                            kda950::UbToL1Nz<16, M, M>(xslot[r * 256], nd[r * M]);
                        PipeBarrier<PIPE_ALL>();
    // printf-off
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(SUBST_READY);
            }
#endif
            for (int s = 0; s < plan.nh; ++s) {
                if (chunk >= plan.counts[s]) {
                    // Head inactive: work stays untouched, but the next
                    // active head's U overwrite still needs the credit.
                        if (s + 1 < plan.nh && chunk < plan.counts[s + 1])
                        CrossCoreSetFlag<2, PIPE_V>(U_FREE);
                    continue;
                }
                int bh = plan.heads[s], c = plan.bases[s] + chunk;
                auto rx13 = rx13_all[s * RX_STRIDE];
                LocalTensor<bfloat16_t> resid_a(TPosition::A1, LV + (s * D * M + iv * BV * FR) * 2, BV * M);
                LocalTensor<bfloat16_t> resid_b(TPosition::B1, LX + (s * D * M + iv * BV * M) * 2, BV * M);
                // printf-off
                CrossCoreWaitFlag(PRODUCTS_READY + s);
                SetFlag<HardEvent::MTE2_V>(e2v); WaitFlag<HardEvent::MTE2_V>(e2v);
#ifdef KDA_950_RESIDUAL_VF
                kda950::ResidualNzVF<M>((__ubuf__ float*)work.GetPhyAddr(),
                    (__ubuf__ float*)rx13.GetPhyAddr(), (__ubuf__ bfloat16_t*)tx[TILE].GetPhyAddr());
                PipeBarrier<PIPE_V>();
#else
                Sub(work, work, rx13, BV, M, BinaryRepeatParams(1, 1, 1, BV / 8, BV / 8, BV / 8));
                PipeBarrier<PIPE_V>();
                auto vb = rx13.ReinterpretCast<bfloat16_t>();
                Cast(vb, work, RoundMode::CAST_RINT, TILE);
                PipeBarrier<PIPE_V>();
                for (int j = 0; j < BV / FR; ++j) for (int b = 0; b < NB; ++b)
                    DataCopy(tx[(j * NB + b) * 256], vb[b * FR * BV + j * FR],
                             DataCopyParams(FR, 1, BV / FR - 1, 0));
                PipeBarrier<PIPE_V>();
                for (int j = 0; j < BV / FR; ++j) for (int b = 0; b < NB; ++b)
                    AscendC::Transpose(tx[TILE + (b * (BV / FR) + j) * 256],
                                      tx[(j * NB + b) * 256]);
#endif
                // work no longer holds this head's U tile: release the slot
                // for the next head's overwrite once the Cast read drains.
                PipeBarrier<PIPE_V>();
                if (s + 1 < plan.nh && chunk < plan.counts[s + 1])
                    CrossCoreSetFlag<2, PIPE_V>(U_FREE);
                SetFlag<HardEvent::V_MTE3>(ev3); WaitFlag<HardEvent::V_MTE3>(ev3);
                DataCopy(resid_a, tx[TILE], DataCopyParams(NB, BV * FR / 16, 0, BV * FR / 16));
                DataCopy(resid_b, tx[TILE], BV * M);
                // printf-off
                CrossCoreSetFlag<2, PIPE_MTE3>(RESID_READY + s);
                SetFlag<HardEvent::MTE3_V>(e3v); WaitFlag<HardEvent::MTE3_V>(e3v);
                SetFlag<HardEvent::V_MTE2>(evm2); WaitFlag<HardEvent::V_MTE2>(evm2);
            }
            CrossCoreSetFlag<2, PIPE_V>(UPDATE_FREE);
            for (int s = 0; s < plan.nh; ++s) {
                if (chunk >= plan.counts[s]) continue;
                int bh = plan.heads[s], c = plan.bases[s] + chunk;
                auto state = states[s * STATE];
                auto rx13 = rx13_all[s * RX_STRIDE];
                auto rx4_upper = LocalTensor<float>(TPosition::VECCALC, RX4U, RX_STRIDE);
                SetFlag<HardEvent::V_MTE2>(evm2); WaitFlag<HardEvent::V_MTE2>(evm2);
                DataCopy(dec, decay[uint64_t(c) * D], D);
                // printf-off
                CrossCoreWaitFlag(UPDATE_READY);
                SetFlag<HardEvent::MTE2_V>(e2v); WaitFlag<HardEvent::MTE2_V>(e2v);
#ifndef KDA_SKIP_AIVUPD
                Muls(work, work, scale, TILE);
                Add(rx13, rx13, work, TILE);
                Cast(ob, rx13, RoundMode::CAST_RINT, TILE);
                SetFlag<HardEvent::V_MTE3>(ev3); WaitFlag<HardEvent::V_MTE3>(ev3);
                int hh = bh % NH, remaining = plan.lengths[s] - chunk * M;
                int valid = remaining < M ? remaining : M;
                uint64_t token = plan.starts[s] + uint64_t(chunk) * M;
                DataCopy(output[token * NH * D + uint64_t(hh) * D + iv * BV], ob,
                         DataCopyParams(valid, BV / 16, 0, NH * D / 16 - BV / 16));
#ifdef KDA_950_STATE_PACK_VF
                if (chunk + 1 < plan.counts[s]) {
                    auto packed = rx13.ReinterpretCast<bfloat16_t>();
                    kda950::UpdateStatePackVF<true>((__ubuf__ float*)state.GetPhyAddr(),
                        (__ubuf__ float*)dec.GetPhyAddr(), (__ubuf__ float*)rx4.GetPhyAddr(),
                        (__ubuf__ float*)rx4_upper.GetPhyAddr(),
                        (__ubuf__ bfloat16_t*)packed.GetPhyAddr());
                } else
#endif
                {
                kda950::UpdateStateVF((__ubuf__ float*)state.GetPhyAddr(),
                    (__ubuf__ float*)dec.GetPhyAddr(), (__ubuf__ float*)rx4.GetPhyAddr(),
                    (__ubuf__ float*)rx4_upper.GetPhyAddr());
                }
#endif
                PipeBarrier<PIPE_ALL>();
                CrossCoreSetFlag<2, PIPE_V>(UPDATE_FREE);
                SetFlag<HardEvent::MTE3_V>(e3v); WaitFlag<HardEvent::MTE3_V>(e3v);
                if (chunk + 1 < plan.counts[s]) {
                    auto packed = rx13.ReinterpretCast<bfloat16_t>();
#ifndef KDA_950_STATE_PACK_VF
                    Cast(tx, state, RoundMode::CAST_RINT, STATE);
                    PipeBarrier<PIPE_V>();
                    kda950::PackNzUb<BV, D>(packed, tx);
#endif
                    SetFlag<HardEvent::V_MTE3>(ev3); WaitFlag<HardEvent::V_MTE3>(ev3);
                    LocalTensor<bfloat16_t> state_slot(TPosition::B1, LS + (s * 2 + iv) * STATE * 2, STATE);
                    DataCopy(state_slot, packed, STATE);
                    CrossCoreSetFlag<2, PIPE_MTE3>(STATE_READY + s);
                    SetFlag<HardEvent::MTE3_V>(e3v); WaitFlag<HardEvent::MTE3_V>(e3v);
                }
            }
        }
        for (int s = 0; pFinal != nullptr && s < plan.nh; ++s) {
            uint64_t off = uint64_t(plan.heads[s] * 2 + iv) * STATE;
            if (finalBF16) {
                Cast(tx, states[s * STATE], RoundMode::CAST_RINT, STATE);
                PipeBarrier<PIPE_ALL>();
                DataCopy(final16[off], tx, STATE);
                PipeBarrier<PIPE_ALL>();
            } else {
                SetFlag<HardEvent::V_MTE3>(ev3); WaitFlag<HardEvent::V_MTE3>(ev3);
                DataCopy(final32[off], states[s * STATE], STATE);
            }
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }
}
