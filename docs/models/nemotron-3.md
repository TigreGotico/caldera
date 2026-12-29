# Nemotron 3

Architecture id `nemotron_h`; a pack's `general.architecture` is `nemotron_h_moe` (`nemotron_h` for a pack without
routed experts). The model measured here is Nemotron Cascade 3 30B-A3B with NVFP4 experts.

## Layers

The pack's `meta.geometry.layer_kinds` gives the order of the layers, each `x + mixer(rms_norm(x))`:

- `M`, Mamba-2: a causal conv of width 4 with SiLU, the selective scan, a gated group norm and `out_proj`.
- `*`, attention: grouped-query heads of 128 values, no positional encoding, an FP16 KV cache.
- `E`, mixture of experts: a sigmoid router with a correction bias picks the top experts; each expert is
  `down(relu(up(x))^2)` without a gate and without a clamp; one shared expert runs beside them.
- `-`, a dense relu^2 MLP.

Cascade 3 30B-A3B: 52 layers, hidden size 2,688, 128 experts top-6.

## Pack

[`Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt`](https://huggingface.co/ojas-consulting/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4-Basalt)
(20 GB). `tools/convert/convert.py` does not convert Nemotron-H checkpoints into this layout.

```sh
bin/caldera serve -m Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt
```

## Speed

One Radeon RX 7600 XT (16 GB, `gfx1102`), Ryzen 5 7600, `--max-context 16640`:

| Measure | tok/s |
| :--- | ---: |
| Writing | 59 to 60 |
| Reading a 15,154-token prompt | 968 |

87 of the 128 experts of a layer have a copy on the card; the rest run on the CPU pool.

## Limits

- One card and one slot: the Mamba-2 state and the conv history belong to one sequence.
- At most 16 experts a token.
- The Mamba-2 state only moves forward, so a request that does not continue the last one reads its prompt from the
  start. Parking a conversation and the prompt cache do not apply.
- Repetition penalties are refused.
- No MTP drafting.
- The latent projection and the dense MLP layer have no pack to test them with.
- A reply at temperature 0 can differ between two identical requests: the CPU pool and the card do not round an NVFP4
  expert to the same bits, and experts move between them as the tier learns which ones are hot.

## Parity

`nemotron_h_ops_parity` checks the conv, the scan, the gated norm, the attention, relu^2, the router, the expert sum
and the gateless NVFP4 experts against double CPU references.
