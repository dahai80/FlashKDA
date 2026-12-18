import ast
import logging
import math
import os
import time

import torch
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("vs")

FLAN2610 = os.environ.get("FLAN2610", "") == "1"

D = 128
SCALE = D ** -0.5
KDA_CHUNK = 64
H = 32
KIMI_K3 = "/data/lsa_serve/vllm-workspace/vllm-ascend/vllm_ascend/models/kimi_k3.py"


def extract(name):
    src = open(KIMI_K3).read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise RuntimeError(f"{name} not found")


ns = {"torch": torch}
exec(extract("_kda_post_gate"), ns)
exec(extract("_torch_chunk_kda_v2"), ns)
chunk_fn = ns["_torch_chunk_kda_v2"]
post_gate = ns["_kda_post_gate"]

from flash_kda_npu import fwd as fk_fwd
from fla_npu.ops.ascendc import chunk_kda_fwd as flan_chunk
from fla_npu.ops.ascendc import recurrent_kda as flan_rec

def l2norm_fwd(x):
    xf = x.float()
    return (xf / torch.sqrt((xf * xf).sum(-1, keepdim=True) + 1e-12)).to(x.dtype)


def chunk_indices_from_cu(cu, chunk=KDA_CHUNK):
    idx = []
    for s in range(cu.numel() - 1):
        n_seq_chunks = math.ceil((cu[s + 1] - cu[s]).item() / chunk)
        for c in range(n_seq_chunks):
            idx.extend([s, c])
    return torch.tensor(idx, dtype=torch.int64).npu()


NOKNORM = os.environ.get("FKDA_NOKNORM", "") == "1"

def run_fkda(q, k, v, g, beta_logits, a_log, dt_bias, init, cu, gate_mode=1,
             cu_host=None):
    if NOKNORM:
        qn, kn = q.contiguous(), k.contiguous()
    else:
        qn = F.normalize(q.float(), p=2, dim=-1).bfloat16().contiguous()
        kn = F.normalize(k.float(), p=2, dim=-1).bfloat16().contiguous()
    n_seq = cu.numel() - 1
    o = torch.empty_like(q)
    s = torch.empty(n_seq, H, D, D, dtype=torch.float32, device=q.device)
    kw = {"cu_seqlens_host": cu_host} if cu_host is not None else {}
    fk_fwd(qn, kn, v.contiguous(), g.contiguous(), beta_logits.contiguous(),
           SCALE, o, a_log.contiguous(), dt_bias.contiguous(),
           lower_bound=-5.0, gate_mode=gate_mode,
           initial_state=init, final_state=s, cu_seqlens=cu, **kw)
    torch.npu.synchronize()
    return o, s


def run_flan(q, k, v, g, beta_logits, a_log, dt_bias, init, cu,
             safe_gate=False, lower_bound=-5.0):
    beta = torch.sigmoid(beta_logits.float()).contiguous()
    ci = chunk_indices_from_cu(cu).tolist()
    # FLAN 26.9.1: initial_state V-first, final_state returned V-first.
    # FLAN 26.10.0: both K-first (state_v_first semantics changed).
    if FLAN2610:
        init_in = init.contiguous() if init is not None else None
    else:
        init_in = init.transpose(-1, -2).contiguous() if init is not None else None
    extra = {} if FLAN2610 else {"safe_gate": safe_gate, "lower_bound": lower_bound}
    res = flan_chunk(
        l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()),
        v.contiguous(), g.contiguous(), beta, SCALE, KDA_CHUNK,
        layout="BSND", initial_state=init_in, output_final_state=True,
        cu_seqlens=cu.tolist(), chunk_indices=ci,
        use_gate_in_kernel=True, A_log=a_log.reshape(-1).contiguous(),
        dt_bias=dt_bias.reshape(-1).contiguous(), state_v_first=True,
        **extra)
    torch.npu.synchronize()
    if FLAN2610:
        n_seq = cu.numel() - 1
        s = next(r for r in res
                 if torch.is_tensor(r) and tuple(r.shape) == (n_seq, H, D, D))
    else:
        s = res[1].transpose(-1, -2)
    return res[0], s


def stat(name, a, b_ref):
    a = a.float()
    b = b_ref.float()
    d = (a - b).abs().max().item()
    rel = d / max(b.abs().max().item(), 1e-9)
    nan = torch.isnan(a).sum().item()
    log.info("  %s: max_abs=%.4e rel=%.3e nan=%d refmax=%.3e",
             name, d, rel, nan, b.abs().max().item())
    return d, rel


def compare_case(name, q, k, v, g, beta_logits, a_log, dt_bias, init, cu,
                 dt_bias_scale=1.0, flan_safe=False):
    log.info("== %s ==", name)
    dtb = (dt_bias * dt_bias_scale).contiguous()
    o_ref, s_ref = chunk_fn(q, k, v, g, torch.sigmoid(beta_logits.float()).bfloat16(),
                            init, cu, a_log.view(1, 1, H, 1), dtb, None)
    o_f, s_f = run_fkda(q, k, v, g, beta_logits, a_log, dtb, init, cu)
    stat("flashkda out", o_f, o_ref)
    stat("flashkda state", s_f, s_ref)
    try:
        o_n, s_n = run_flan(q, k, v, g, beta_logits, a_log, dtb, init, cu,
                            safe_gate=flan_safe)
        stat("flan out", o_n, o_ref)
        stat("flan state", s_n, s_ref)
    except Exception as e:
        log.info("  flan FAILED: %s", str(e).splitlines()[-1][:120])


def timed(fn, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / reps * 1000.0


def main():
    torch.npu.set_device(0)
    log.info("device: %s", torch.npu.get_device_name(0))

    d = torch.load("/root/setup/kda_layer1_dump.pt", map_location="cpu",
                   weights_only=False)
    rq = d["q"].npu()
    rk = d["k"].npu()
    rv = d["v"].npu()
    rg = d["g"].npu()
    rbl = d["beta_logits"].npu()
    ra = d["a"].float().npu()
    rbias = d["bias"].float().npu()
    rcu = d["cu"].npu()
    rinit = torch.zeros(1, H, D, D, dtype=torch.float32).npu()

    compare_case("real-dump-T17-softplus", rq, rk, rv, rg, rbl, ra, rbias,
                 rinit, rcu)

    gen = torch.Generator(device="cpu").manual_seed(41)
    t = 192
    q = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    k = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    v = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    g = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    bl = torch.randn(1, t, H, generator=gen).bfloat16().npu()
    a_log = (torch.randn(H, generator=gen) * 0.2).float().npu()
    dt_bias = (torch.randn(H, D, generator=gen) * 0.1).float().npu()
    cu1 = torch.tensor([0, t], dtype=torch.int64).npu()
    init0 = torch.zeros(1, H, D, D, dtype=torch.float32).npu()
    compare_case("synth-T192-softplus", q, k, v, g, bl, a_log, dt_bias,
                 init0, cu1)

    init4 = torch.randn(4, H, D, D, generator=gen).float().npu() * 0.1
    cu4 = torch.tensor([0, 48, 96, 144, t], dtype=torch.int64).npu()
    compare_case("synth-T192-varlen4-softplus", q, k, v, g, bl, a_log,
                 dt_bias, init4, cu4)

    compare_case("extreme-gate-dtbias-x50-T64",
                 q[:, :64].contiguous(), k[:, :64].contiguous(),
                 v[:, :64].contiguous(), g[:, :64].contiguous(),
                 bl[:, :64].contiguous(), a_log, dt_bias, init0,
                 torch.tensor([0, 64], dtype=torch.int64).npu(),
                 dt_bias_scale=50.0)
    compare_case("extreme-gate-dtbias-x50-T64-flan-safe",
                 q[:, :64].contiguous(), k[:, :64].contiguous(),
                 v[:, :64].contiguous(), g[:, :64].contiguous(),
                 bl[:, :64].contiguous(), a_log, dt_bias, init0,
                 torch.tensor([0, 64], dtype=torch.int64).npu(),
                 dt_bias_scale=50.0, flan_safe=True)

    tc = 1149
    qc = torch.randn(1, tc, H, D, generator=gen).bfloat16().npu()
    kc = torch.randn(1, tc, H, D, generator=gen).bfloat16().npu()
    vc = torch.randn(1, tc, H, D, generator=gen).bfloat16().npu()
    gc = torch.randn(1, tc, H, D, generator=gen).bfloat16().npu()
    blc = torch.randn(1, tc, H, generator=gen).bfloat16().npu()
    cuc = torch.tensor([0, tc], dtype=torch.int64).npu()
    o_ref_c, s_ref_c = chunk_fn(qc, kc, vc, gc,
                                torch.sigmoid(blc.float()).bfloat16(),
                                init0, cuc, a_log.view(1, 1, H, 1), dt_bias,
                                None)
    o_fc, s_fc = run_fkda(qc, kc, vc, gc, blc, a_log, dt_bias, init0, cuc)
    stat("chain flashkda out", o_fc, o_ref_c)
    stat("chain flashkda state", s_fc, s_ref_c)
    o_nc, s_nc = run_flan(qc, kc, vc, gc, blc, a_log, dt_bias, init0, cuc)
    stat("chain flan out", o_nc, o_ref_c)
    stat("chain flan state", s_nc, s_ref_c)

    log.info("==== PERF: prefill chunk path (ms/call, bf16, H=32 D=128) ====")
    for t in [512, 2048, 8192, 16384, 32768]:
        qp = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
        kp = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
        vp = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
        gp = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
        blp = torch.randn(1, t, H, generator=gen).bfloat16().npu()
        cup = torch.tensor([0, t], dtype=torch.int64).npu()
        reps = 10 if t <= 8192 else 5
        t_fk = timed(lambda: run_fkda(qp, kp, vp, gp, blp, a_log, dt_bias,
                                      init0, cup, cu_host=(0, t)), reps=reps)
        t_fl = timed(lambda: run_flan(qp, kp, vp, gp, blp, a_log, dt_bias,
                                      init0, cup), reps=reps)
        log.info("T=%6d: flashkda %8.3f ms (%8.0f tok/s) | flan %8.3f ms "
                 "(%8.0f tok/s) | speedup %.2fx",
                 t, t_fk, t / t_fk * 1000, t_fl, t / t_fl * 1000, t_fl / t_fk)

    log.info("==== PERF: decode T=1 with carried state ====")
    s_cache_fl = torch.randn(1, H, D, D, generator=gen).float().npu() * 0.1
    s_cache_fk = s_cache_fl.clone()
    idx = torch.tensor([0], dtype=torch.int64).npu()
    qd = torch.randn(1, 1, H, D, generator=gen).bfloat16().npu()
    kd = torch.randn(1, 1, H, D, generator=gen).bfloat16().npu()
    vd = torch.randn(1, 1, H, D, generator=gen).bfloat16().npu()
    gd = torch.randn(1, 1, H, D, generator=gen).bfloat16().npu()
    bld = torch.randn(1, 1, H, generator=gen).bfloat16().npu()
    cud = torch.tensor([0, 1], dtype=torch.int64).npu()

    o_ref_d, s_ref_d = chunk_fn(qd, kd, vd, gd,
                                torch.sigmoid(bld.float()).bfloat16(),
                                s_cache_fl.contiguous(),
                                cud, a_log.view(1, 1, H, 1), dt_bias, None)
    from flash_kda_npu import ascendc as _ac

    def _dec_fkda():
        st = s_cache_fk.clone()
        o = torch.empty(1, 1, H, D, dtype=torch.bfloat16, device=qd.device)
        _ac.kda_decode1(qd[:, 0], kd[:, 0], vd[:, 0], gd[:, 0],
                        bld[:, 0].float(), a_log, dt_bias, st, o[:, 0],
                        gate_mode=1)
        torch.npu.synchronize()
        return o, st

    od_f, sd_f = _dec_fkda()
    stat("decode flashkda state", sd_f, s_ref_d)
    stat("decode flashkda out", od_f, o_ref_d)

    def rec_call():
        st = s_cache_fl.clone()
        if not FLAN2610:
            st = st.transpose(-1, -2)
        st = st.contiguous()
        out = flan_rec(l2norm_fwd(qd.contiguous()), l2norm_fwd(kd.contiguous()),
                       vd.contiguous(), gd.contiguous(),
                       torch.sigmoid(bld.float()).contiguous(),
                       st,
                       cu_seqlens=(cud if FLAN2610 else cud.tolist()),
                       ssm_state_indices=(torch.tensor([0], dtype=torch.int64).npu()
                                          if FLAN2610 else [0]),
                        A_log=a_log.reshape(-1).contiguous(),
                        dt_bias=dt_bias.contiguous(), layout="BSND",
                        scale=SCALE, output_final_state=False,
                        inplace_final_state=True, state_v_first=True,
                        use_qk_l2norm_in_kernel=False,
                        use_gate_in_kernel=True,
                        use_beta_sigmoid_in_kernel=False,
                        allow_neg_eigval=False, safe_gate=False,
                        lower_bound=-5.0)
        return out, st

    try:
        rec_out, rec_st = rec_call()
        stat("decode flan out", rec_out[0], o_ref_d)
        stat("decode flan state", rec_st, s_ref_d)
        t_rec = timed(rec_call, reps=20)
    except Exception as e:
        log.info("  decode flan FAILED: %s", str(e).splitlines()[-1][:160])
        t_rec = float("nan")
    t_fk_dec = timed(_dec_fkda, reps=20)
    log.info("decode latency: flashkda %.4f ms | flan recurrent %.4f ms",
             t_fk_dec, t_rec)


if __name__ == "__main__":
    main()
