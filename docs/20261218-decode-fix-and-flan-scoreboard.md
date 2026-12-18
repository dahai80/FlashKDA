# Decode semantics fix + FLAN scoreboard (950DT, 2026-12-18)

## Decode kernel semantics fix (commit 5b6fc7d)

`kda_decode1` shipped in 97b923a with two state-update bugs. The serving chunk
oracle `_torch_chunk_kda_v2` (vLLM kimi_k3) used as referee, bit-exact at T=1
and T=5 against an fp32 sequential implementation:

- State decay axis: the KDA gate is a **key-dim** gate, so the state decays
  along K (`s[v,k] *= gexp[k]`), not per-V row.
- Delta prediction must run against the **decayed** state:
  `s = s*diag(gexp); t = kn @ s; s += kn (outer) beta*(v - t)`.

Three-way verification after the fix: fp32 ref vs chunk oracle 3e-8; kernel vs
ref ~1e-7; independent inline ref in the val suite 1.2e-7. Decode accuracy vs
the serving chunk ref: state 1.26e-3 (flan recurrent 2.65e-3), out 2.44e-4
(bf16 floor, equal to flan).

Torch-ref gotcha worth repeating: a 4D gate `g [1,1,H,K]` needs
`.exp().unsqueeze(-1)` to broadcast per-K over a K-first `[1,H,K,V]` state;
`.unsqueeze(-2)` silently lands per-V. A 3D `[1,H,K]` gate is the opposite.

## Prefill fixed-cost findings

At T=8192 the harness leg measured 2.588 ms while a direct
`kda_fwd_ascendc` tight loop measured 2.110 ms (== kernel-only time; the
~1.9 ms/call python enqueue cost of the solve launcher is fully hidden by the
GPU stream). The gap was in the benchmark leg, not the wrapper:

| cost | ms | fix |
|---|---|---|
| final_state `torch.empty(...).npu()` = 8 MB H2D per call | 0.225 | allocate on device (serving already does) |
| `_sequence_offsets` D2H sync (`cu.cpu().tolist()`) | 0.042 | pass `cu_seqlens_host` (shipped in cc50977) |

Serving config check: `KDA_QK_PRENORM=1` in the serve script, so the adapter's
host-side `F.normalize` is the single normalization — no double-norm waste in
production.

## Scoreboard (FKDA_NOKNORM=1 FLAN2610=1, stable across two runs)

| T | flashkda ms | flan ms | speedup |
|---|---|---|---|
| 512 | 0.480 | 1.086 | 2.26x |
| 2048 | 0.860 | 2.780 | 3.23x |
| 8192 | 2.236 | 2.347 | 1.05x |
| 16384 | 4.052 | 4.520 | 1.12x |
| 32768 | 7.770 | 8.586 | 1.10x |
| decode T=1 (carried) | 0.124 | 0.326 | 2.62x (4.5x kernel-only) |

Every row leads. Log: `benchmarks/flashkda_vs_flan_950dt_20261218.log`;
harness: `benchmarks/flashkda_vs_flan_950dt.py`.
