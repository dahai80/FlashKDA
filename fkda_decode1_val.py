"""Validate the kda_decode1 AscendC kernel against the torch decode
reference (fkda_decode_ref.py contract): out vs decode_ref and carried
state continuation, plus decode latency A/B vs FLAN recurrent_kda.

Run: python fkda_decode1_val.py
"""
import sys

import torch

torch.npu.set_device(0)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import fkda_decode_ref as ref  # noqa: E402

from flash_kda_npu import ascendc  # noqa: E402

H, D = ref.H, ref.D
SCALE = ref.SCALE


def run_kernel(q, k, v, g, bl, state, gate_mode=1):
    """state: [n, H, V, K] V-first storage, updated in place."""
    n = q.shape[0]
    out = torch.empty(n, 1, H, D, dtype=torch.bfloat16, device=q.device)
    st = state.clone()
    ascendc.kda_decode1(
        q[:, 0], k[:, 0], v[:, 0], g[:, 0], bl[:, 0].float(),
        ref_a_log, ref_dt_bias, st, out[:, 0], gate_mode=gate_mode)
    torch.npu.synchronize()
    return out, st


def mk_batch(n, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(n, 1, H, D, generator=gen).bfloat16().npu()
    k = torch.randn(n, 1, H, D, generator=gen).bfloat16().npu()
    v = torch.randn(n, 1, H, D, generator=gen).bfloat16().npu()
    g = torch.randn(n, 1, H, D, generator=gen).bfloat16().npu()
    bl = torch.randn(n, 1, H, generator=gen).bfloat16().npu()
    st = torch.randn(n, H, D, D, generator=gen).float().npu() * 0.5
    return q, k, v, g, bl, st


ref_a_log = torch.randn(H).float().npu() * 0.5 - 1.0
ref_dt_bias = torch.randn(H, D).float().npu() * 0.5

failures = 0

# 1. Fresh-state decode vs decode_ref (softplus mode).
for seed in (41, 42, 43):
    q, k, v, g, bl, st = mk_batch(4, seed)
    beta_sig = torch.sigmoid(bl.float())
    o_ref, s_ref = ref.decode_ref(q[:, 0], k[:, 0], v[:, 0], g[:, 0],
                                  beta_sig[:, 0], st, ref_a_log, ref_dt_bias)
    o_k, s_k = run_kernel(q, k, v, g, bl, st)
    eo = (o_k.float() - o_ref.float().unsqueeze(1)).abs().max().item()
    es = (s_k - s_ref).abs().max().item()
    ok = eo < 2e-2 and es < 1e-5
    if eo > 2e-2:
        pn = (o_k.float() - o_ref.float().unsqueeze(1)).abs().amax(dim=(-1, -2)).squeeze(-1)
        print("  per-n out diff:", [f"{x:.3e}" for x in pn.tolist()])
        R = o_k.float()[0, 0, 0, :6] / o_ref.float()[0, 0, :6]
        print("  out ratio[0,:6]:", [f"{x:.5f}" for x in R.tolist()])
        print("  o_k[:4]", o_k.float()[0,0,0,:4].tolist(), " o_ref[:4]", o_ref.float()[0,0,:4].tolist())
    failures += 0 if ok else 1
    print(f"fresh seed={seed} out_diff={eo:.3e} state_diff={es:.3e} "
          f"{'PASS' if ok else 'FAIL'}")

# 2. Extreme gate sanity (no clamp in kernel, must stay finite).
q, k, v, g, bl, st = mk_batch(2, 44)
g = g * 50
beta_sig = torch.sigmoid(bl.float())
o_ref, s_ref = ref.decode_ref(q[:, 0], k[:, 0], v[:, 0], g[:, 0],
                              beta_sig[:, 0], st, ref_a_log, ref_dt_bias)
o_k, s_k = run_kernel(q, k, v, g, bl, st)
eo = (o_k.float() - o_ref.float().unsqueeze(1)).abs().max().item()
es = (s_k - s_ref).abs().max().item()
finite = torch.isfinite(o_k.float()).all().item()
ok = eo < 5e-2 and es < 1e-5 and finite
failures += 0 if ok else 1
print(f"extreme x50 out_diff={eo:.3e} state_diff={es:.3e} finite={finite} "
      f"{'PASS' if ok else 'FAIL'}")

# 3. Carried state: 17-step chain then one decode step, state must match
# the fp32 sequential chain exactly (V-first layout in, V-first out).
for seed in (45, 46):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    T = 17
    q17 = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
    k17 = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
    v17 = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
    g17 = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
    bl17 = torch.randn(1, T, H, generator=gen).bfloat16().npu()
    s = torch.zeros(1, H, D, D).float().npu()
    for t in range(T):
        beta_sig = torch.sigmoid(bl17[:, t].float())
        o, s = ref.decode_ref(q17[:, t], k17[:, t], v17[:, t], g17[:, t],
                              beta_sig, s, ref_a_log, ref_dt_bias)
    s17 = s.clone().contiguous()
    q, k, v, g, bl, st0 = mk_batch(1, seed + 100)
    beta_sig = torch.sigmoid(bl.float())
    o_ref, s_ref = ref.decode_ref(q[:, 0], k[:, 0], v[:, 0], g[:, 0],
                                  beta_sig, s17, ref_a_log, ref_dt_bias)
    o_k, s_k = run_kernel(q, k, v, g, bl, s17)
    import torch.nn.functional as _F
    _qn = _F.normalize(q[:, 0].float(), p=2, dim=-1) * SCALE
    _kn = _F.normalize(k[:, 0].float(), p=2, dim=-1)
    _g = ref.post_gate(g[:, 0], ref_a_log, ref_dt_bias)
    _s = s17.clone()
    _skf = _s.transpose(-1, -2)
    _sdec = _skf * _g.exp().unsqueeze(-1)
    _vi = beta_sig.unsqueeze(-1) * (v[:, 0].float() - (_kn.unsqueeze(-2) @ _sdec).squeeze(-2))
    _snew = (_sdec + _kn.unsqueeze(-1) * _vi.unsqueeze(-2)).transpose(-1, -2)
    _o = (_qn.unsqueeze(-2) @ _snew.transpose(-1, -2)).squeeze(-2)
    _d = (s_k - _snew).abs()
    print("  indep state diff:", _d.max().item(),
          " indep out diff:", (o_k.float() - _o.unsqueeze(1)).abs().max().item())
    _ph = _d.amax(dim=(-1, -2)).reshape(-1)
    print("  per-head s diff:", [f"{x:.2e}" for x in _ph.tolist()])
    print("  sref diff:", (s_ref - _snew).abs().max().item(), " s17 absmax:", s17.abs().max().item())
    eo = (o_k.float() - o_ref.float().unsqueeze(1)).abs().max().item()
    es = (s_k - s_ref).abs().max().item()
    ok = eo < 2e-2 and es < 1e-5
    failures += 0 if ok else 1
    print(f"carried seed={seed} out_diff={eo:.3e} state_diff={es:.3e} "
          f"{'PASS' if ok else 'FAIL'}")

print(f"RESULT: {'ALL PASS' if failures == 0 else f'{failures} FAILURES'}")
sys.exit(1 if failures else 0)
