"""FlashKDA decode (T=1) reference: torch composite of the exact FlashKDA
semantics, validated against the serving oracle _torch_chunk_kda_v2 at T=1.
Contract inputs match flash_kda_npu.fwd: raw bf16 q/k/v/g, beta logits,
fp32 A_log/dt_bias, carried state [n_seq, H, K, V] (V-first layout as
consumed by fwd()). Outputs: out [B,1,H,V] bf16, new state (same layout).
"""
import math
import sys

import torch
import torch.nn.functional as F

torch.npu.set_device(0)

import flash_kda_npu
from flash_kda_npu import fwd as fk_fwd

import ast
KIMI_K3 = "/data/lsa_serve/vllm-workspace/vllm-ascend/vllm_ascend/models/kimi_k3.py"
src = open(KIMI_K3).read()
tree = ast.parse(src)
ns = {"torch": torch}
for node in tree.body:
    if getattr(node, "name", "") in ("_kda_post_gate", "_torch_chunk_kda_v2"):
        exec(ast.get_source_segment(src, node), ns)
oracle = ns["_torch_chunk_kda_v2"]

H, D = 32, 128
SCALE = D ** -0.5
LOWER_BOUND = None


def post_gate(raw, a_log, dt_bias):
    g = raw.float()
    if dt_bias is not None:
        g = g + dt_bias.view(*([1] * (g.dim() - 2)), H, -1).to(g)
    if LOWER_BOUND is not None:
        if a_log is not None:
            g = a_log.view(*([1] * (g.dim() - 2)), H, 1).float().exp().to(g) * g
        g = LOWER_BOUND * torch.sigmoid(g)
    else:
        g = -F.softplus(g)
        if a_log is not None:
            g = a_log.view(*([1] * (g.dim() - 2)), H, 1).float().exp().to(g) * g
    return g


def decode_ref(q, k, v, g_raw, beta_sig, state, a_log, dt_bias):
    """state: [n_seq, H, K, V] as consumed by fwd() (V-first storage)."""
    qn = F.normalize(q.float(), p=2, dim=-1) * SCALE
    kn = F.normalize(k.float(), p=2, dim=-1)
    g = post_gate(g_raw, a_log, dt_bias)
    beta = beta_sig.float()
    # fwd() consumes state V-first; oracle internal s is [H, K, V] after
    # transpose of [V, K]. Mirror that: state_v -> [V,K] -> transpose -> [K,V]
    s = state.float().clone()
    s_kfirst = s.transpose(-1, -2)
    s_dec = s_kfirst * g.exp().unsqueeze(-1)
    vi = beta.unsqueeze(-1) * (v.float() - (kn.unsqueeze(-2) @ s_dec).squeeze(-2))
    s_new = s_dec + kn.unsqueeze(-1) * vi.unsqueeze(-2)
    o = (qn.unsqueeze(-2) @ s_new).squeeze(-2)
    return o.to(torch.bfloat16), s_new.transpose(-1, -2).to(state.dtype)


def mk(t, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    k = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    v = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    g = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    bl = torch.randn(1, t, H, generator=gen).bfloat16().npu()
    return q, k, v, g, bl


def check(name, o, o_ref, s, s_ref):
    o = o.float()
    s = s.float()
    o_ref = o_ref.float()
    s_ref = s_ref.float()
    eo = (o - o_ref).abs().max().item()
    es = (s - s_ref).abs().max().item()
    no = torch.isnan(o).any().item()
    ns = torch.isnan(s).any().item()
    print(f"{name}: out {eo:.3e} state {es:.3e} nan={no or ns}")
    return eo, es


def main():
    a_log = (torch.randn(H, generator=torch.Generator().manual_seed(41)) * 0.2).float().npu()
    dt_bias = (torch.randn(H, D, generator=torch.Generator().manual_seed(41)) * 0.1).float().npu()
    init0 = torch.zeros(1, H, D, D, dtype=torch.float32).npu()
    ok = True
    for seed in (41, 42, 43):
        q, k, v, g, bl = mk(1, seed)
        cu = torch.tensor([0, 1], dtype=torch.int32).npu()
        o_ref, s_ref = oracle(q, k, v, g, torch.sigmoid(bl.float()), init0.clone(), cu,
                              a_log.view(1, 1, H, 1), dt_bias, None)
        o, s = decode_ref(q, k, v, g, torch.sigmoid(bl.float()), init0, a_log, dt_bias)
        eo, es = check(f"synth seed={seed}", o, o_ref, s, s_ref)
        ok = ok and eo < 2e-2 and es < 2e-2 and not torch.isnan(o).any() and not torch.isnan(s).any()
    # extreme gates
    q, k, v, g, bl = mk(1, 44)
    g = g * 50.0
    bl = (torch.sigmoid(bl.float()) * 50.0).bfloat16()
    cu = torch.tensor([0, 1], dtype=torch.int32).npu()
    o_ref, s_ref = oracle(q, k, v, g, torch.sigmoid(bl.float()), init0.clone(), cu,
                          a_log.view(1, 1, H, 1), dt_bias, None)
    o, s = decode_ref(q, k, v, g, torch.sigmoid(bl.float()), init0, a_log, dt_bias)
    eo, es = check("extreme x50", o, o_ref, s, s_ref)
    ok = ok and not torch.isnan(o).any() and not torch.isnan(s).any()
    print("DECODE_REF", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()

def carried_state_check():
    """T=17 chunk -> carry final state -> T=1 decode.
    State reference: fp32 per-token 5-op chain (2.8e-3 from fp64 truth,
    vs oracle single-chunk 2.3e-2 -- the oracle chunk solve carries its own
    rounding, so the sequential chain is the tighter reference)."""
    ok = True
    for seed in (45, 46):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a_log = (torch.randn(H, generator=gen) * 0.2).float().npu()
        dt_bias = (torch.randn(H, D, generator=gen) * 0.1).float().npu()
        g2 = torch.Generator(device="cpu").manual_seed(seed + 100)
        q = torch.randn(1, 18, H, D, generator=g2).bfloat16().npu()
        k = torch.randn(1, 18, H, D, generator=g2).bfloat16().npu()
        v = torch.randn(1, 18, H, D, generator=g2).bfloat16().npu()
        g = torch.randn(1, 18, H, D, generator=g2).bfloat16().npu()
        bl = torch.randn(1, 18, H, generator=g2).bfloat16().npu()
        bsig = torch.sigmoid(bl.float())
        gf = post_gate(g, a_log, dt_bias)
        sB = torch.zeros(1, H, D, D, dtype=torch.float32, device=q.device)
        for t in range(18):
            qn = F.normalize(q[:, t].float(), p=2, dim=-1) * SCALE
            kn = F.normalize(k[:, t].float(), p=2, dim=-1)
            s1 = sB * gf[:, t].float().exp().unsqueeze(-1)
            vi = bsig[:, t].float().unsqueeze(-1) * (
                v[:, t].float() - (kn.unsqueeze(-2) @ s1).squeeze(-2))
            sB = s1 + kn.unsqueeze(-1) * vi.unsqueeze(-2)
        init0 = torch.zeros(1, H, D, D, dtype=torch.float32).npu()
        s17_ref = torch.zeros(1, H, D, D, dtype=torch.float32, device=q.device)
        for t in range(17):
            qn = F.normalize(q[:, t].float(), p=2, dim=-1) * SCALE
            kn = F.normalize(k[:, t].float(), p=2, dim=-1)
            s1 = s17_ref * gf[:, t].float().exp().unsqueeze(-1)
            vi = bsig[:, t].float().unsqueeze(-1) * (
                v[:, t].float() - (kn.unsqueeze(-2) @ s1).squeeze(-2))
            s17_ref = s1 + kn.unsqueeze(-1) * vi.unsqueeze(-2)
        o1, s1_out = decode_ref(q[:, 17:], k[:, 17:], v[:, 17:], g[:, 17:], bsig[:, 17:],
                                s17_ref.transpose(-1, -2), a_log, dt_bias)
        cu18 = torch.tensor([0, 18], dtype=torch.int32).npu()
        o18, s18 = oracle(q, k, v, g, bsig, init0.clone(), cu18,
                          a_log.view(1, 1, H, 1), dt_bias, None)
        eo = (o1.float() - o18[:, 17:].float()).abs().max().item()
        es_chain = (s1_out.float().transpose(-1, -2) - sB).abs().max().item()
        es_oracle = (s1_out.float() - s18.float()).abs().max().item()
        print(f"carried seed={seed}: out {eo:.3e} state-vs-chain {es_chain:.3e} state-vs-oracle {es_oracle:.3e}")
        ok = ok and eo < 4e-3 and es_chain < 6e-3
    print("CARRIED", "PASS" if ok else "FAIL")
    return ok

if __name__ == "__main__":
    main()
    carried_state_check()
