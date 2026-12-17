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

// Publish a handshake sequence float: UB scalar write, V-drain, then a
// 32 B MTE3 DataCopy so the GM slot never carries a partial value.
template <class Ev>
__aicore__ inline void SeqPublish(GlobalTensor<float>& gsf,
                                  LocalTensor<float>& sequb, int slot,
                                  float val, Ev ev3) {
    sequb.SetValue(0, val);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(ev3); WaitFlag<HardEvent::V_MTE3>(ev3);
    DataCopy(gsf[uint64_t(slot) * 8], sequb, 8);
    PipeBarrier<PIPE_ALL>();
}

// Spin until the peer's sequence float reaches val. GM reads are
// coherent across cores, so no flag budget is spent on the handshake.
__aicore__ inline void SeqWait(GlobalTensor<float>& gsf,
                               LocalTensor<float>& pollub, int slot,
                               float val) {
    for (;;) {
        DataCopy(pollub, gsf[uint64_t(slot) * 8], 8);
        PipeBarrier<PIPE_ALL>();
        if (pollub.GetValue(0) == val) return;
    }
}
constexpr int M = KDA_CHUNK, D = 128, BV = 64, FR = 16, NB = M / FR;
constexpr int S = M / 2, SS = S * S;
constexpr int TILE = M * BV, STATE = BV * D, MAXH = KDA_MAXH;
constexpr int RX_STRIDE = 64 * BV;
static_assert(M == 64, "fused scan requires M64");
static_assert(MAXH <= 4, "head map and UB budget require MAXH <= 4");
constexpr int D13 = 128 * 1024, WORK = 192 * 1024, TX = 208 * 1024;
constexpr int D4 = 224 * 1024, OUT = TX;
constexpr int EYE = 240 * 1024, ND = EYE + SS * 4, LNX = ND + M * M * 2;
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
constexpr int X21 = RB + M * D * 2;
constexpr int N21 = X21 + M * M * 2;
static_assert(N21 + SS * 2 <= 512 * 1024, "L1 capacity");
constexpr int A_ELEMS = 2 * M * D;
constexpr int HOLD_D2 = D * D + 2 * TILE;
static_assert((HOLD_D2 + MAXH * 2 * TILE) * 4 <= 256 * 1024, "L0C capacity");
// The two W/U product tiles sit past the per-head product region. Both iv
// slices must live at DISJOINT L0C addresses: the U Mmad of iv 1 would
// otherwise overwrite cc[0] while iv 0's fixpipe (L0cToUb into subcore 0's
// UB) is still reading it -- torn U data in subcore 0 (iv 0 output wrong,
// iv 1 clean) and concurrent fixpipe-read/Mmad-write on the same L0C lines
// (multi-bit L0C ECC trap).
constexpr int WU_C0 = HOLD_D2 + MAXH * 2 * TILE;
static_assert((WU_C0 + 2 * TILE) * 4 <= 256 * 1024, "L0C capacity for W/U tiles");
static_assert(A_ELEMS * 2 <= 64 * 1024, "L0A capacity");
static_assert((D * M + 2 * BV * M) * 2 <= 64 * 1024, "L0B capacity");
constexpr uint16_t STATE_READY = 0, RESID_READY = 4;
// PRODUCTS/UPDATE_READY live on the CV-proven flag ids; SUBST_READY uses
// the last free id (12 collides with UPDATE_READY).
constexpr uint16_t UPDATE_READY = 12, PRODUCTS_READY = 8;
constexpr uint16_t SUBST_READY = 15, UPDATE_FREE = 13;
// Two-producer publishes (residual frames, state slots) cannot use extra
// flag ids: the cross-core flag space is only 4 bits (0-15) and every id
// is already allocated; ids >= 16 wedge the sync fabric (iv 1 never sees
// the credit, the cube loses SUBST_READY, whole-grid aicore timeout).
// Worse, CrossCore set/wait are PAIR-COLLECTIVE on the AIV: both subcores
// must execute the op or the rendezvous never completes (an iv0-only set
// silently starves the cube's wait). So every CrossCoreSetFlag stays
// uniform across the pair, and write ordering rides on data: iv 0 writes
// its halves and publishes a sequence float to the scratch GM window; iv 1
// polls it, writes its own halves and publishes a second float; only then
// do BOTH subcores raise the cube-visible READY flag. Whichever subcore's
// credit lands first, both halves are already resident in L1, so the
// cube's single wait per period can never read a torn frame.
// Scratch float window: 20 slots of 8 floats (32 B, MTE3-safe granularity)
// = resid A/B, state A/B, subst A. Python zeroes the window before every
// launch, so a stale equal value from a previous launch can never
// satisfy a poll.
// SeqPublish/SeqWait address the GM window in UNITS OF 8 FLOATS
// (gsf[slot * 8], one 32 B MTE3 granule per slot), so SEQ_* below are
// SLOT indices starting at 0 -- never float offsets. The seq window then
// occupies scratch floats [0, 5 * SEQ_GRP * 8) and the per-pair relay
// frames start right after it. (SeqPublish used to be fed float offsets
// with SEQ_BASE = 16384, which landed the handshake floats at scratch
// float 131072 -- half a megabyte past the tensor, trampling foreign GM
// allocations, while Python zeroed a window the kernel never read.)
// Every core pair (cube blk + its two AIV subcores) owns a private slot
// group: the scratch GM buffer is device-global, so slot addresses that
// only carry the local head index s alias across all pairs. Identical
// published values from a foreign pair would release this pair's poll
// before its own data landed, which is exactly the per-launch
// nondeterminism seen on multi-head inputs.
constexpr int SEQ_GRP = 64 * MAXH;
constexpr int SEQ_RESID = 0, SEQ_RESID_B = SEQ_GRP;
constexpr int SEQ_STATE = 2 * SEQ_GRP, SEQ_STATE_B = 3 * SEQ_GRP;
constexpr int SEQ_SUBST = 4 * SEQ_GRP;
constexpr int RELAY_F32 = 5 * SEQ_GRP * 8;
constexpr int RELAY_B16 = RELAY_F32 * 2;
// Per-pair GM relay frame: coupling product, d2 tile, W tile, 8 subst
// inverse frames, 8 n21 frames. Indexed by pair id, never shared.
constexpr int RELAY_UD = 2 * SS + M * D + 8 * M * M + 8 * SS;
constexpr int RELAY_RD = RELAY_UD + 2 * TILE;
constexpr int PAIR_STRIDE = RELAY_RD + 2 * TILE;
#ifndef KDA_BISECT_TSTEP
#define KDA_BISECT_TSTEP 16
#endif
#ifndef KDA_BISECT_BSTRIDE
#define KDA_BISECT_BSTRIDE 2048
#endif
constexpr int SEQUB = LNX + SS * 2;
static_assert(SEQ_SUBST + SEQ_GRP * 8 <= RELAY_F32, "scratch seq window");
static_assert(SEQUB + 64 <= 256 * 1024, "UB capacity");
// U_FREE: credit for the shared UB work slot. Cube's D1 loop writes the
// U tile of head s into work and immediately computes head s+1's tile, so
// head s's AIV consumption (Sub/Cast) must be acknowledged before the next
// overwrite. Both sides walk s in the same order, so one id carries the
// chain exactly like UPDATE_READY. Skipped heads still emit the credit so a
// short sequence cannot stall the chain.
constexpr uint16_t U_FREE = 14;
// Trace marker gate: bisect run only, strip after locating the stall.
#ifdef KDA_BISECT_TRACE2
#define T2C(...) AscendC::printf(__VA_ARGS__)
#else
#define T2C(...)
#endif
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
    GM_ADDR pHeadMap, GM_ADDR pScratch, GM_ADDR pRvT,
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
#ifdef KDA_BISECT_COUPLERD
        auto efm = pipe.AllocEventID<HardEvent::FIX_MTE1>();
#endif
        auto egm = pipe.AllocEventID<HardEvent::FIX_MTE2>();
        Schedule plan(GetBlockIdx(), NBLK, BH, NT, NH, T, pSequences, pHeadMap);
        if (!plan.nh) return;
        GlobalTensor<bfloat16_t> q, aq, kg, rk, rv, rvt, gs;
        q.SetGlobalBuffer((__gm__ bfloat16_t*)pQg);
        aq.SetGlobalBuffer((__gm__ bfloat16_t*)pAqk);
        kg.SetGlobalBuffer((__gm__ bfloat16_t*)pKgT);
        rk.SetGlobalBuffer((__gm__ bfloat16_t*)pRk);
        rv.SetGlobalBuffer((__gm__ bfloat16_t*)pRv);
        // Dedicated cold tensor for the transposed rv: reading it from the
        // scratch (which AIVs write via MTE3 during the scan) reliably
        // tripped the L0A multi-bit ECC race on the next L0A fill.
        rvt.SetGlobalBuffer((__gm__ bfloat16_t*)pRvT);
        // Scratch GM relay for cube products: the L0C->L1 fixpipe corrupts
        // L1/L0A ECC under concurrent AIV MTE3->L1 traffic, so every cube
        // product now routes L0C->GM (fixpipe) ->L1 (MTE2 Nd2Nz).
        gs.SetGlobalBuffer((__gm__ bfloat16_t*)pScratch);
        // Relay frames are per-pair: offset by this cube's pair id so two
        // blocks never share a GM window (see SEQ_GRP note above).
        const uint64_t pbase = uint64_t(RELAY_B16) + uint64_t(GetBlockIdx()) * PAIR_STRIDE;
        auto gpr = gs[pbase];
        auto gxs = gs[pbase + SS];
        auto gwp = gs[pbase + 2 * SS];
        // Subst inverse frame relay: the AIV publishes the 64x64 inverse to
        // GM and the cube pulls it into the private X21 L1 slot. Reading the
        // AIV-co-written xslot from the cube was the last remaining source of
        // L0A multi-bit ECC under concurrent AIV MTE3->L1 traffic.
        auto gx21 = gs[pbase + 2 * SS + M * D];
        auto gns = gs[pbase + 2 * SS + M * D + 2 * M * M];
        LocalTensor<bfloat16_t> lv_all(TPosition::A1, LV, MAXH * D * M);
        LocalTensor<bfloat16_t> lx_all(TPosition::B1, LX, MAXH * D * M);
        LocalTensor<bfloat16_t> lq(TPosition::A1, LQ, M * D);
        LocalTensor<bfloat16_t> la(TPosition::A1, LA, M * M);
        LocalTensor<bfloat16_t> lk(TPosition::B1, LK, M * D);
        LocalTensor<bfloat16_t> xs_all(TPosition::A1, XS, MAXH * 2 * M * M);
        LocalTensor<bfloat16_t> ns_all(TPosition::B1, NS, MAXH * 2 * SS);
        LocalTensor<bfloat16_t> wp(TPosition::A1, WP, M * D);
        LocalTensor<bfloat16_t> pr(TPosition::B1, PR, SS);
        LocalTensor<bfloat16_t> rb(TPosition::B1, RB, M * D);
        LocalTensor<bfloat16_t> x21(TPosition::B1, X21, M * M);
        LocalTensor<bfloat16_t> n21(TPosition::B1, N21, SS);
        LocalTensor<bfloat16_t> ls_all(TPosition::B1, LS, MAXH * 2 * STATE);
        LocalTensor<bfloat16_t> aa(TPosition::A2, 0, A_ELEMS);
        LocalTensor<bfloat16_t> bb(TPosition::B2, 0, 2 * STATE);
        LocalTensor<float> cc(TPosition::CO1, 0, HOLD_D2 + MAXH * 2 * TILE);
        LocalTensor<float> rx13_all(TPosition::VECCALC, D13, 4 * RX_STRIDE);
        LocalTensor<float> work(TPosition::VECCALC, WORK, TILE);
        LocalTensor<float> rx4(TPosition::VECCALC, D4, STATE / 2);
        for (int chunk = 0; chunk < plan.chunks; ++chunk) {
            for (int s = 0; s < plan.nh; ++s) {
                if (chunk >= plan.counts[s]) continue;
                int c = plan.bases[s] + chunk;
                uint64_t off = uint64_t(c) * M * D;
                T2C("C%d d%d.%d\n", GetBlockIdx(), chunk, s);
                auto xslot = xs_all[(s * 2 + (chunk & 1)) * M * M];
                // Coupling: lower-left block of the inverse from the negated
                // strict band and the diagonal inverses (solve_l1 sequence:
                // pass 0 forms Lneg@X11, pass 1 applies X22 to its transpose).
#ifndef KDA_BISECT_NOSUBST
                CrossCoreWaitFlag(SUBST_READY);
                PipeBarrier<PIPE_ALL>();
                DataCopy(x21, gx21[uint64_t(s * 2 + (chunk & 1)) * M * M],
                         Nd2NzParams(1, M, M, 0, M, M, 1, 0));
                DataCopy(n21, gns[uint64_t(s * 2 + (chunk & 1)) * SS],
                         Nd2NzParams(1, S, S, 0, S, S, 1, 0));
                SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                PipeBarrier<PIPE_ALL>();
                T2C("C%d pu%d.%d\n", GetBlockIdx(), chunk, s);
#endif
#ifdef KDA_BISECT_COUPLE
                // Bisect probe B: coupling and W/U matmuls fully disabled;
                // only the SUBST rendezvous remains. D1/D2 consume lq for
                // both operand halves; no L0C product is staged.
#else
#ifdef KDA_BISECT_COUPLERD
                // Bisect probe: coupling operands read from a cube-owned
                // buffer instead of the AIV-written L1 slots. Isolates
                // AIV->AIC L1 visibility from the coupling machinery.
                DataCopy(rb, kg[uint64_t(plan.bases[s] + chunk) * M * D],
                         Nd2NzParams(1, M, D, 0, D, M, 1, 0));
                PipeBarrier<PIPE_ALL>();
                kda950::LoadNz<S, S>(aa, rb);
                kda950sf::LoadInverseSub(bb, rb, true);
                SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                Mmad(cc, aa, bb, MmadParams(S, S, S, 0, false, true));
                SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                kda950::L0cToL1Nz<S, S>(pr, cc);
                PipeBarrier<PIPE_ALL>();
                SetFlag<HardEvent::FIX_MTE1>(efm); WaitFlag<HardEvent::FIX_MTE1>(efm);
                kda950sf::LoadInverseSub(aa, rb[2 * M * 16 + S * 16], false);
                kda950::LoadTransposeNz<S, S>(bb, pr);
                SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                Mmad(cc, aa, bb, MmadParams(S, S, S, 0, false, true));
                SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
#else
#ifndef KDA_BISECT_NOCOUPLEMM
                kda950::LoadNz<S, S>(aa, n21);
                kda950sf::LoadInverseSub(bb, x21, true);
                // printf-off
                SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                Mmad(cc, aa, bb, MmadParams(S, S, S, 0, false, true));
                SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                T2C("C%d m1%d.%d\n", GetBlockIdx(), chunk, s);
                kda950::StoreNd<S, S>(gpr, cc, S);
                SetFlag<HardEvent::FIX_MTE2>(egm); WaitFlag<HardEvent::FIX_MTE2>(egm);
                DataCopy(pr, gpr, Nd2NzParams(1, S, S, 0, S, S, 1, 0));
                SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                kda950sf::LoadInverseSub(aa, x21[2 * M * 16 + S * 16], false);
                kda950::LoadTransposeNz<S, S>(bb, pr);
                SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                Mmad(cc, aa, bb, MmadParams(S, S, S, 0, false, true));
                SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                T2C("C%d m2%d.%d\n", GetBlockIdx(), chunk, s);
#endif
#endif
#endif
#ifndef KDA_BISECT_COUPLE
                kda950::StoreNd<S, S>(gxs, cc, S);
                SetFlag<HardEvent::FIX_MTE2>(egm); WaitFlag<HardEvent::FIX_MTE2>(egm);
                DataCopy(xslot[S * 16], gxs, Nd2NzParams(1, S, S, 0, S, M, 1, 0));
                SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
#endif
                PipeBarrier<PIPE_ALL>();
                // W = A16@Rk into a private L1 slot; U = A16@Rv column
                // slices straight into each subcore's residual staging.
#if !defined(KDA_BISECT_COUPLE) && !defined(KDA_BISECT_NOWU)
#ifdef KDA_BISECT_COUPLERD
                kda950::LoadNz<M, M>(aa, rb);
#else
                kda950::LoadNz<M, M>(aa, x21);
#endif
                // printf-off
                DataCopy(rb, rk[off], Nd2NzParams(1, M, D, 0, D, M, 1, 0));
                SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                kda950::LoadTransposeNz<M, D>(bb, rb);
                SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                Mmad(cc, aa, bb, MmadParams(M, D, M, 0, false, true));
                SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
#ifdef KDA_BISECT_UDUMP
                // W-product probe frame in the unused tail of the dump area.
                kda950::StoreNd<M, D>(gs[uint64_t(RELAY_B16) + uint64_t(44) * PAIR_STRIDE], cc, D);
#endif
                kda950::StoreNd<M, D>(gwp, cc, D);
                SetFlag<HardEvent::FIX_MTE2>(egm); WaitFlag<HardEvent::FIX_MTE2>(egm);
                DataCopy(wp, gwp, Nd2NzParams(1, M, D, 0, D, M, 1, 0));
                SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                T2C("C%d w%d.%d\n", GetBlockIdx(), chunk, s);
                // The previous head's U tile must be consumed from the shared
                // work slot before this head's tile overwrites it.
                if (s > 0) CrossCoreWaitFlag(U_FREE);
                T2C("C%d dw%d.%d\n", GetBlockIdx(), chunk, s);
                // Parity-passing baseline form: each iv slice of rv is a
                // 32-byte-block strided GM copy delivered row-major, and
                // the proven transpose-load builds the B operand.
                for (int iv = 0; iv < 2; ++iv) {
                    // Parity-passing baseline form: a 32-byte-block strided
                    // GM copy delivers the rv column slice row-major, and
                    // the proven transpose-load builds the B operand.
                    DataCopy(rb, rv[off + iv * BV],
                             DataCopyParams(M, BV / 16, (D - BV) / 16, 0));
                    SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                    kda950::LoadTransposeNz<M, BV>(bb, rb);
                    SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
                    Mmad(cc, aa, bb, MmadParams(M, BV, M, 0, false, true));
                    SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
                    kda950::L0cToUb<M, BV>(work, cc, iv);
                }
#endif
                // D1 = W@S into the shared receive slot; D2 = qg@S is held
                // in L0C until phase two publishes it to the update staging.
                auto rx13 = rx13_all[s * RX_STRIDE];
                // printf-off
#if defined(KDA_BISECT_COUPLE) || defined(KDA_BISECT_NOWU)
                DataCopy(lq, q[off], Nd2NzParams(1, M, D, 0, D, M, 1, 0));
                CrossCoreWaitFlag(STATE_READY + s);
                SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                kda950::LoadAFromNz<M, D>(aa, lq);
                kda950::LoadAFromNz<M, D>(aa[M * D], lq);
#else
                kda950::LoadAFromNz<M, D>(aa, wp);
                DataCopy(lq, q[off], Nd2NzParams(1, M, D, 0, D, M, 1, 0));
                CrossCoreWaitFlag(STATE_READY + s);
                SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
                kda950::LoadAFromNz<M, D>(aa[M * D], lq);
#endif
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
                // printf-off
                CrossCoreSetFlag<2, PIPE_FIX>(PRODUCTS_READY + s);
            }
            for (int s = 0; s < plan.nh; ++s) {
                if (chunk >= plan.counts[s]) continue;
                int c = plan.bases[s] + chunk;
                uint64_t off = uint64_t(c) * M * D;
                T2C("C%d p%d.%d\n", GetBlockIdx(), chunk, s);
                auto lv = lv_all[s * D * M];
                auto lx = lx_all[s * D * M];
                auto rx13 = rx13_all[s * RX_STRIDE];
                auto rx4_upper = rx13_all[((s + 1) % 4) * RX_STRIDE];
                PipeBarrier<PIPE_ALL>();
                // Wait for the residual credit BEFORE the MTE2 L1 loads:
                // cube MTE2 L1 writes concurrent with AIV MTE3 L1 writes
                // corrupt L1 (multi-bit ECC on the next L0A fill), so all
                // cube L1 writes to this L1 must stay serialized against
                // AIV resid/state L1 writes.
                CrossCoreWaitFlag(RESID_READY + s);
                if constexpr (M == FR) DataCopy(la, aq[uint64_t(c) * M * M], M * M);
                else DataCopy(la, aq[uint64_t(c) * M * M], Nd2NzParams(1, M, M, 0, M, M, 1, 0));
                for (int b = 0; b < NB; ++b)
                    DataCopy(lk[b * FR * D], kg[off + b * FR * D], Nd2NzParams(1, FR, D, 0, D, FR, 1, 0));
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
                CrossCoreWaitFlag(UPDATE_FREE);
                T2C("C%d pw%d.%d\n", GetBlockIdx(), chunk, s);
                for (int iv = 0; iv < 2; ++iv) {
                    kda950::L0cToUb<M, BV>(work, cc[HOLD_D2 + (s * 2 + iv) * TILE], iv);
                    kda950::L0cToUb<BV / 2, D, D>(rx4, cc[iv * BV * 16], iv);
                    kda950::L0cToUb<BV / 2, D, D>(rx4_upper, cc[(iv * BV + BV / 2) * 16], iv);
                    kda950::L0cToUb<M, BV>(rx13, cc[D * D + iv * TILE], iv);
                }
                // printf-off
                CrossCoreSetFlag<2, PIPE_FIX>(UPDATE_READY);
            }
            CrossCoreWaitFlag(UPDATE_FREE);
            T2C("C%d cw%d\n", GetBlockIdx(), chunk);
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
        // GM relay target for the subst inverse frame (cube reads it from
        // its private X21 L1 slot instead of the co-written xslot).
        GlobalTensor<bfloat16_t> gsa;
        gsa.SetGlobalBuffer((__gm__ bfloat16_t*)pScratch);
        auto gx21 = gsa[uint64_t(RELAY_B16) + uint64_t(blk) * PAIR_STRIDE + 2 * SS + M * D];
        auto gns = gsa[uint64_t(RELAY_B16) + uint64_t(blk) * PAIR_STRIDE + 2 * SS + M * D + 2 * M * M];
        GlobalTensor<float> gsf;
        gsf.SetGlobalBuffer((__gm__ float*)pScratch);
        LocalTensor<float> sequb(TPosition::VECCALC, SEQUB, 8);
        LocalTensor<float> pollub(TPosition::VECCALC, SEQUB + 32, 8);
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
            if (iv == 0) {
                DataCopy(state_slot, packed, STATE);
                SeqPublish(gsf, sequb, SEQ_STATE + blk * MAXH + s, 2999.0f, ev3);
                SeqWait(gsf, pollub, SEQ_STATE_B + blk * MAXH + s, 4999.0f);
            } else {
                SeqWait(gsf, pollub, SEQ_STATE + blk * MAXH + s, 2999.0f);
                DataCopy(state_slot, packed, STATE);
                SeqPublish(gsf, sequb, SEQ_STATE_B + blk * MAXH + s, 4999.0f, ev3);
            }
            CrossCoreSetFlag<2, PIPE_MTE3>(STATE_READY + s);
            PipeBarrier<PIPE_ALL>();
        }
        PipeBarrier<PIPE_ALL>();
        // Substitution for chunk 0 runs before the chunk loop; iterations
        // printf-off
        // substitute chunk c+1 ahead of the Cube stages for chunk c.
#ifndef KDA_BISECT_NOSUBST
        for (int s = 0; s < plan.nh; ++s) {
            if (plan.counts[s] <= 0) continue;
            if (iv == 0) {
                int c = plan.bases[s];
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
                // Publish the negated band to the GM relay for the cube.
                DataCopy(gns[(s * 2) * SS], nx, SS);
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
                // Publish the same frame to the GM relay for the cube.
                DataCopy(gx21[(s * 2) * M * M], nd, M * M);
                // printf-off
                PipeBarrier<PIPE_ALL>();
                // Handshake: iv 0 publishes the frame and floats the seq;
                // iv 1 acknowledges it. Only then do BOTH subcores raise
                // the flag (cross-core sets are pair-collective), so the
                // cube's single wait can never fire before the frame is
                // resident in GM.
                if (iv == 0) {
                    SeqPublish(gsf, sequb, SEQ_SUBST + blk * MAXH + s, 6000.0f, ev3);
                } else {
                    SeqWait(gsf, pollub, SEQ_SUBST + blk * MAXH + s, 6000.0f);
                }
            }
            CrossCoreSetFlag<2, PIPE_MTE3>(SUBST_READY);
        }
#endif
        for (int chunk = 0; chunk < plan.chunks; ++chunk) {
#ifndef KDA_BISECT_NOSUBST
            for (int s = 0; s < plan.nh; ++s) {
                if (chunk + 1 >= plan.counts[s]) continue;
                if (iv == 0) {
                        int c = plan.bases[s] + chunk + 1;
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
                        // Publish the negated band to the GM relay for the cube.
                        DataCopy(gns[(s * 2 + ((chunk + 1) & 1)) * SS], nx, SS);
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
                        // Publish the same frame to the GM relay for the cube.
                        DataCopy(gx21[(s * 2 + ((chunk + 1) & 1)) * M * M], nd, M * M);
                        PipeBarrier<PIPE_ALL>();
                        // Pair-collective handshake (see prologue note).
                        if (iv == 0) {
                            SeqPublish(gsf, sequb, SEQ_SUBST + blk * MAXH + s, 6000.0f + float(chunk + 1), ev3);
                        } else {
                            SeqWait(gsf, pollub, SEQ_SUBST + blk * MAXH + s, 6000.0f + float(chunk + 1));
                        }
    // printf-off
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(SUBST_READY);
            }
#endif
            for (int s = 0; s < plan.nh; ++s) {
                if (chunk >= plan.counts[s]) {
                    // Head inactive: work stays untouched, but the next
                    // active head's U overwrite still needs the credit.
                    T2C("V%d.%d rs%d.%d\n", blk, iv, chunk, s);
                    if (s + 1 < plan.nh && chunk < plan.counts[s + 1])
                        CrossCoreSetFlag<2, PIPE_V>(U_FREE);
                    continue;
                }
                int bh = plan.heads[s], c = plan.bases[s] + chunk;
                auto rx13 = rx13_all[s * RX_STRIDE];
                T2C("V%d.%d r%d.%d\n", blk, iv, chunk, s);
                // printf-off
                LocalTensor<bfloat16_t> resid_a(TPosition::A1, LV + (s * D * M + iv * BV * FR) * 2, BV * M);
                LocalTensor<bfloat16_t> resid_b(TPosition::B1, LX + (s * D * M + iv * BV * M) * 2, BV * M);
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
                T2C("V%d.%d rc%d.%d\n", blk, iv, chunk, s);
                if (s + 1 < plan.nh && chunk < plan.counts[s + 1])
                    CrossCoreSetFlag<2, PIPE_V>(U_FREE);
                SetFlag<HardEvent::V_MTE3>(ev3); WaitFlag<HardEvent::V_MTE3>(ev3);
#ifdef KDA_BISECT_UDUMP
                DataCopy(gsa[uint64_t(RELAY_B16) + uint64_t(blk) * PAIR_STRIDE
                             + RELAY_RD + iv * TILE],
                         tx[TILE], TILE);
                PipeBarrier<PIPE_ALL>();
#endif
                if (iv == 0) {
                    DataCopy(resid_a, tx[TILE], DataCopyParams(NB, BV * FR / 16, 0, BV * FR / 16));
                    DataCopy(resid_b, tx[TILE], BV * M);
                    SeqPublish(gsf, sequb, SEQ_RESID + blk * MAXH + s, 1000.0f + float(chunk), ev3);
                    SeqWait(gsf, pollub, SEQ_RESID_B + blk * MAXH + s, 4000.0f + float(chunk));
                } else {
                    SeqWait(gsf, pollub, SEQ_RESID + blk * MAXH + s, 1000.0f + float(chunk));
                    DataCopy(resid_a, tx[TILE], DataCopyParams(NB, BV * FR / 16, 0, BV * FR / 16));
                    DataCopy(resid_b, tx[TILE], BV * M);
                    SeqPublish(gsf, sequb, SEQ_RESID_B + blk * MAXH + s, 4000.0f + float(chunk), ev3);
                }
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
                auto rx4_upper = rx13_all[((s + 1) % 4) * RX_STRIDE];
                SetFlag<HardEvent::V_MTE2>(evm2); WaitFlag<HardEvent::V_MTE2>(evm2);
                DataCopy(dec, decay[uint64_t(c) * D], D);
                // printf-off
                CrossCoreWaitFlag(UPDATE_READY);
                T2C("V%d.%d u%d.%d\n", blk, iv, chunk, s);
                SetFlag<HardEvent::MTE2_V>(e2v); WaitFlag<HardEvent::MTE2_V>(e2v);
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
                PipeBarrier<PIPE_ALL>();
                CrossCoreSetFlag<2, PIPE_V>(UPDATE_FREE);
                T2C("V%d.%d uf%d.%d\n", blk, iv, chunk, s);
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
                    if (iv == 0) {
                        DataCopy(state_slot, packed, STATE);
                        SeqPublish(gsf, sequb, SEQ_STATE + blk * MAXH + s, 3000.0f + float(chunk), ev3);
                        SeqWait(gsf, pollub, SEQ_STATE_B + blk * MAXH + s, 5000.0f + float(chunk));
                    } else {
                        SeqWait(gsf, pollub, SEQ_STATE + blk * MAXH + s, 3000.0f + float(chunk));
                        DataCopy(state_slot, packed, STATE);
                        SeqPublish(gsf, sequb, SEQ_STATE_B + blk * MAXH + s, 5000.0f + float(chunk), ev3);
                    }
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
