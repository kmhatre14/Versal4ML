# SIMformer on the VEK280 AI Engines

SIMformer (Yang et al., 2024, [arXiv:2410.14629](https://arxiv.org/abs/2410.14629)) is a
single-layer vanilla transformer encoder. It maps a trajectory of (lon, lat) points to a
128-d embedding, which is then used to approximate trajectory distances (DTW, Hausdorff,
Fréchet).

| Path | What it is |
|---|---|
| `SIMformer/` | Upstream PyTorch reference repo (unmodified) |
| `simformer.py` | QKeras model + hls4ml/AIE conversion (128 tokens, 8 heads) |
| `simformer_tiny.py` | Smallest variant (64 tokens, 2 heads) |
| `aie_vit_ext.py` | `QMatMul` layer and its hls4ml/AIE registration |

### Dimensions at a glance

| Parameter | Reference (paper / PyTorch) | **Implemented (`simformer.py`)** | `simformer_tiny.py` |
|---|---|---|---|
| Input sequence length | ≤ 200 | **128** | 64 |
| d_model | 128 | **128** | 128 |
| Number of heads | 16 | **8** | 2 |
| Head dimension | 8 | **16** | 64 |
| FFN expansion | 2× (256) | **2× (256)** | 2× (256) |
| Encoder layers | 1 | **1** | 1 |
| Attention scale | 1/√8 | **1/4** | 1/8 |

Section 1 describes the reference model. The implemented dimensions are in section 3,
and the reasons for the differences are in section 4.

---

## 1. Reference model (PyTorch)

This is the model as published, **not** the dimensions used on the AIE. Source:
`SIMformer/simformer/model.py`. Defaults come from `SIMformer/main.py`.

### Hyperparameters

| Parameter | Value | Source |
|---|---|---|
| Input sequence length | 10–200 points, padded per batch; max 200 | `max_seq_len = 200` in `model.py` |
| d_model | 128 | `--hidden_dim 128` |
| Number of heads | 16 | `n_heads=16` |
| Head dimension | 8 | 128 / 16 |
| FFN expansion | 2× (d_ff = 256) | `dimfeedforward=2*hidden_dim` in `main.py` |
| Encoder layers | 1 | `num_layers=1` |
| Total parameters | 158,464 | matches the paper's 0.16M (Table 5) |

### Layer-by-layer structure

Shapes are for one trajectory with L = 200. Batched inputs add a leading B dimension.

```
 Input trajectory                          x  [200, 2]   (lon, lat, z-score normalized)
        │
┌───────▼────────────────────────────────────────────────────────────┐
│ 1. POINT EMBEDDING   project_inp = Linear(2 → 128)                 │  [200, 128]
└───────┬────────────────────────────────────────────────────────────┘
        │
┌───────▼────────────────────────────────────────────────────────────┐
│ 2. POSITIONAL ENCODING   + learnable pe [200, 128]  (dropout 0.1)  │  [200, 128]
└───────┬────────────────────────────────────────────────────────────┘
        │  h
╔═══════▼══════════ TRANSFORMER ENCODER LAYER  (×1, post-norm) ═══════╗
║  ┌──────────────────────────────────────────────────────────────┐   ║
║  │ 3. MULTI-HEAD SELF-ATTENTION  (16 heads, head_dim 8)         │   ║
║  │    Q = h·Wq + bq   K = h·Wk + bk   V = h·Wv + bv  [200,128]  │   ║
║  │      (packed as one Linear 128 → 384)                        │   ║
║  │    split heads → Q,K,V            [16, 200, 8]               │   ║
║  │    S = Q·Kᵀ / √8  (+ padding mask) [16, 200, 200]            │   ║
║  │    P = Softmax(S, axis=-1)         [16, 200, 200]            │   ║
║  │    O = P·V                         [16, 200, 8]              │   ║
║  │    merge heads                     [200, 128]                │   ║
║  │    out_proj Linear(128 → 128)      [200, 128]                │   ║
║  └──────────────┬───────────────────────────────────────────────┘   ║
║     h ─────────►(+)  residual  (dropout 0.1 before add)             ║
║                 │                                                   ║
║  ┌──────────────▼───────────────┐                                   ║
║  │ 4. LayerNorm1 (128, eps 1e-5)│                    [200, 128]     ║
║  └──────────────┬───────────────┘                                   ║
║                 │  h1                                               ║
║  ┌──────────────▼───────────────────────────────────────────────┐   ║
║  │ 5. FEED-FORWARD                                              │   ║
║  │    linear1 Linear(128 → 256)       [200, 256]                │   ║
║  │    ReLU                                                      │   ║
║  │    linear2 Linear(256 → 128)       [200, 128]                │   ║
║  └──────────────┬───────────────────────────────────────────────┘   ║
║    h1 ─────────►(+)  residual                                       ║
║                 │                                                   ║
║  ┌──────────────▼───────────────┐                                   ║
║  │ 6. LayerNorm2 (128)          │                    [200, 128]     ║
║  └──────────────┬───────────────┘                                   ║
╚═════════════════╪═══════════════════════════════════════════════════╝
                  │
┌─────────────────▼──────────────────────────────────────────────────┐
│ 7. MASKED MEAN POOLING  sum over valid tokens / #valid tokens      │  [128]
└─────────────────┬──────────────────────────────────────────────────┘
┌─────────────────▼──────────────────────────────────────────────────┐
│ 8. ReLU                                                            │  [128]  → embedding v
└────────────────────────────────────────────────────────────────────┘
```

### Blocks and parameters

| # | Block | Op type | Weights | Params |
|---|---|---|---|---|
| 1 | Point embedding | Dense 2→128 | W [2,128], b [128] | 384 |
| 2 | Positional encoding | Elementwise Add | pe [200,128] | 25,600 |
| 3a | Q/K/V projection | Dense 128→384 (3 × 128→128) | [128,384] + [384] | 49,536 |
| 3b | Q·Kᵀ | MatMul ×16 heads, [200×8]·[8×200] | — | 0 |
| 3c | Scale + Softmax | Mul, Softmax | — | 0 |
| 3d | P·V | MatMul ×16 heads, [200×200]·[200×8] | — | 0 |
| 3e | Output projection | Dense 128→128 | [128,128] + [128] | 16,512 |
| 4 | Residual + LayerNorm1 | Add, LayerNorm | γ, β [128] | 256 |
| 5 | FFN | Dense 128→256, ReLU, Dense 256→128 | two layers | 65,920 |
| 6 | Residual + LayerNorm2 | Add, LayerNorm | γ, β [128] | 256 |
| 7 | Mean pooling | ReduceMean over tokens | — | 0 |
| 8 | Output activation | ReLU | — | 0 |
| | **Total** | | | **158,464** |

### Inputs

`SIMformer.forward(x, padding_masks)` takes two inputs. Both are built by the collate
functions in `SIMformer/simformer/dataloader.py`.

**`x`: trajectory points**

| | |
|---|---|
| Shape | `[B, L, 2]` |
| dtype | float32 |
| L | Longest trajectory in the batch (≤ 200) |
| 2 | (longitude, latitude) per point, in time order |

- **Normalization.** Each point is z-score normalized with per-dataset constants from
  `SIMformer/config.py`. For Porto:
  ```
  x[...,0] = (lon − (−8.6204)) / 0.03429
  x[...,1] = (lat −  41.1647)  / 0.03251
  ```
  Values fall roughly in [-3, 3].
- **Padding.** Shorter trajectories are zero-padded at the end. A padded point (0, 0) is
  the dataset mean, which looks like a valid location, so only the mask identifies it as
  padding.

**`padding_masks`: which points are real**

| | |
|---|---|
| Shape | `[B, L]` |
| dtype | bool |
| Value | `True` = real point, `False` = padding |

For example, a 3-point trajectory in a batch with L = 5 has the mask `[T, T, T, F, F]`.
The mask is used in two places:

- **Attention.** It is passed inverted as `src_key_padding_mask`, so padded keys get −∞
  scores before the softmax.
- **Mean pooling.** Only real points are averaged; the sum is divided by the true length.

Padded rows still pass through the embedding, FFN and LayerNorm, but their outputs are
discarded at pooling.

**Batch size by mode**

| Mode | Input | B |
|---|---|---|
| Train | Anchors `[400, L_a, 2]` and targets `[400, L_t, 2]`, each with its own mask | 20 anchors × 20 samples = 400 |
| Eval / test | Trajectories to encode | 400 |
| Inference (paper, Table 5) | One trajectory | 1 |

### Output

`v`: `[B, 128]`, float32. All values are ≥ 0 because of the final ReLU. Similarity is
computed outside the model, between two such vectors:

| Target distance | Similarity function |
|---|---|
| DTW | cosine |
| Hausdorff, Fréchet | exp(−Chebyshev distance) |

---

## 2. Comparison with Jetformer

| | Jetformer | SIMformer (reference) |
|---|---|---|
| Input tokens | Jet particles | Trajectory points (2 features) |
| Layers | 4 | **1** |
| d_model / heads / head_dim | 128 / 8 / 16 | 128 / **16 / 8** |
| FFN | 2× (256) | 2× (256) |
| seq_len | 128 | **200** |
| Positional encoding | none | **learnable Add** |
| Norm placement | pre-norm | **post-norm** (LayerNorm after each residual Add) |
| Head | class token → classifier | **mean pool → ReLU** (no classifier) |

---

## 3. AIE implementation (`simformer.py`)

### Deviations from the reference

| | Reference | `simformer.py` | Reason |
|---|---|---|---|
| Heads × head_dim | 16 × 8 | **8 × 16** | The backend cannot slice a head narrower than 16 int8 values (see §4.1) |
| Sequence length | ≤ 200 | **128** | 256 tokens (200 padded) does not place (see §4.2) |
| LayerNorm epsilon | 1e-5 | 2⁻¹⁰ | Must be representable in int8 |
| Precision | float32 | int8 (QKeras) | AIE int8 kernels |

A reference checkpoint cannot be reused. Retrain with `--n_heads 8` and trajectories
capped (or resampled) to 128 points.

### Host / AIE split

| PyTorch step | Runs on | Why |
|---|---|---|
| `Linear(2 → 128)` point embedding | host | A 2-wide graph input fails PLIO alignment |
| + learnable positional encoding | host | Constant table |
| `nn.TransformerEncoderLayer` (post-norm) | **AIE** | The Keras model |
| Masked mean pooling | host | A token-axis reduction would collapse the LayerNorm's parallel outputs onto one port (the same reason Jetformer slices the class token on the host) |
| ReLU | host | |

The AIE graph input is `(1, 128, 128)`: points already embedded by the host. The output
is the per-token result of `enc0_ln2`, also `(1, 128, 128)`.

### Implemented layer-by-layer structure

Actual shapes for `simformer.py` (N = 128 tokens, 8 heads × 16, batch 1):

```
 Input trajectory (host)                   x  [128, 2]   (lon, lat, z-score normalized;
        │                                                 longer trajectories resampled)
┌───────▼────────────────────────────────────────────────────────────┐
│ HOST: point embedding  Linear(2 → 128)                             │  [128, 128]
│ HOST: + learnable positional encoding [128, 128]                   │  [128, 128]
└───────┬────────────────────────────────────────────────────────────┘
        │  graph input `inp`  (1, 128, 128), int8 via embed_q
╔═══════▼════════════════ AIE: ENCODER LAYER  (×1, post-norm) ════════╗
║  ┌──────────────────────────────────────────────────────────────┐   ║
║  │ MULTI-HEAD SELF-ATTENTION  (8 heads, head_dim 16)            │   ║
║  │    enc0_attn_q / _k / _v   Dense 128 → 128 each  [128, 128]  │   ║
║  │    split heads → Q,K,V              [8, 128, 16]             │   ║
║  │    enc0_attn_qk  S = Q·Kᵀ · 1/4     [8, 128, 128]            │   ║
║  │    enc0_attn_softmax (HCCS)         [8, 128, 128]            │   ║
║  │    enc0_attn_av  O = P·V            [8, 128, 16]             │   ║
║  │    merge heads                      [128, 128]               │   ║
║  │    enc0_attn_proj  Dense 128 → 128  [128, 128]               │   ║
║  └──────────────┬───────────────────────────────────────────────┘   ║
║     x ─────────►(+)  enc0_res1                        [128, 128]    ║
║  ┌──────────────▼───────────────┐                                   ║
║  │ enc0_ln1  (eps 2⁻¹⁰)          │                    [128, 128]     ║
║  └──────────────┬───────────────┘                                   ║
║  ┌──────────────▼───────────────────────────────────────────────┐   ║
║  │ FEED-FORWARD                                                 │   ║
║  │    enc0_mlp_fc1  Dense 128 → 256    [128, 256]               │   ║
║  │    ReLU                                                      │   ║
║  │    enc0_mlp_fc2  Dense 256 → 128    [128, 128]               │   ║
║  └──────────────┬───────────────────────────────────────────────┘   ║
║     h1 ────────►(+)  enc0_res2                        [128, 128]    ║
║  ┌──────────────▼───────────────┐                                   ║
║  │ enc0_ln2                     │                    [128, 128]     ║
║  └──────────────┬───────────────┘                                   ║
╚═════════════════╪═══════════════════════════════════════════════════╝
                  │  graph output (1, 128, 128)
┌─────────────────▼──────────────────────────────────────────────────┐
│ HOST: mean over valid rows → ReLU                                  │  [128]  → embedding v
└────────────────────────────────────────────────────────────────────┘
```

| Block | Where | Params |
|---|---|---|
| Point embedding (2→128) | host | 384 |
| Positional encoding [128,128] | host | 16,384 |
| Q, K, V projections (3 × 128→128) | AIE | 49,536 |
| Output projection (128→128) | AIE | 16,512 |
| LayerNorm1 + LayerNorm2 | AIE | 512 |
| FFN (128→256→128) | AIE | 65,920 |
| **AIE encoder total** | | **132,480** (matches the Keras summary) |
| **Total incl. host** | | **149,248** |

### Code structure

**Quantizers** (int8, shared with Jetformer)

| Quantizer | Applied to | Range |
|---|---|---|
| `KQ` | weights | [-1, 1) |
| `BQ` | biases | [-4, 4) |
| `AQ` | activations | [-4, 4) |
| `SCQ` | attention scores | [-16, 16) |
| `SQ` | softmax outputs | [0, 1), unsigned |

**`mlp_block`**: `Dense(128→256)` → ReLU → `Dense(256→128)`. This matches PyTorch's
`linear1 → relu → linear2`.

**`multi_head_attention`**:

```
x ─┬─ Dense q → Reshape (N,8,16) → Permute → (8, N, 16)
   ├─ Dense k → ...
   └─ Dense v → ...
QMatMul(q, kᵀ, scale=1/4) → (8, N, N)   # 1/√16 is a power of two: applied as a shift
Softmax(axis=-1)
QMatMul(attn, v) → (8, N, 16)
Permute + Reshape → (N, 128) → Dense proj
```

A `QActivation` after each step re-quantizes the result to int8.

**`encoder_block`**: post-norm, matching `nn.TransformerEncoderLayer`:

```
x = LN1(x + MHA(x))
x = LN2(x + FFN(x))
```

Jetformer applies LayerNorm before each sublayer instead (pre-norm).

**`build_simformer`**: stacks `depth` encoder blocks (1 for SIMformer). There is no
device-side head.

### Configuration constants

| Constant | Value | Notes |
|---|---|---|
| `SEQ_LEN` | 128 | Must be a multiple of 32 for softmax/tiling |
| `SEQ_VALID` | 128 | No padding |
| `EMBED_DIM` | 128 | |
| `NUM_HEADS` | 8 | head_dim 16 |
| `FFN_MULT` | 2 | FFN hidden size 256 |
| `COLUMN_START` | 1 | 37 usable AIE columns instead of 31 |
| `SHARED_BUFFER_NUM_BUFFERS` | 1 | Saves memtile buffer descriptors |

`cols_valid` (the number of unmasked softmax keys) is fixed at compile time. A trajectory
shorter than 128 points will attend to its zero rows, which PyTorch's per-trajectory mask
would prevent. For exact results, feed full 128-point trajectories (resample on the host)
or build one graph per length bucket.

### Host-side inference

- **Pre-processing:** `tokens = traj @ W_emb + b_emb + pos_emb` reproduces `project_inp`
  and `pos_enc`. Longer trajectories are resampled to 128 points, e.g.
  `traj[:, np.linspace(0, len - 1, 128).astype(int)]`.
- **Encoder:** `model.predict(tokens)` (Keras), or `aie_model.predict(...)` (AIE).
- **Post-processing:** mean over the valid rows, then ReLU, gives the 128-d embedding.

`W_emb`, `b_emb` and `pos_emb` are currently random placeholders. Load them from a trained
checkpoint (`project_inp.weight.T`, `project_inp.bias`, `pos_enc.pe[0]`).

### HLS / AIE configuration

- **`INT8`:** `fixed<8,3>`, matching `quantized_bits(8,2)`.
- **`HCCS`:** integer-softmax approximation parameters. `cols × B` must fit in int16, so
  B ≤ 255 at 128 tokens; the script uses 200. Calibrate on real data.
- **`_ln_min_cas_num`:** picks the smallest number of LayerNorm cores whose tile fits in
  one 16 KB bank (1 at 128 tokens). This keeps memtile port usage low.
- **Per-layer settings:**

  | Layers | Settings |
  |---|---|
  | Q/K/V | int8 |
  | Softmax | HCCS; `cols_valid = SEQ_VALID` masks padded keys |
  | Residual Adds | int8; staged on the token axis (`staging_contract='outer'`) |
  | LayerNorms | int8; `cas_num = LN_CAS_NUM`, `cas_length = 1` |

- **Removed from Jetformer:** the `head_ln` rule and its placement pins, because there is
  no classifier head.

---

## 4. Design history

### 4.1 head_dim 8 fails transport (16 heads × 8)

With the reference 16 heads, conversion failed in the transport pass:

```
NotImplementedError: layer39_out: slice range [8, 16) overlaps no producer port on axis 2.
```

The backend forces each Q/K/V projection to emit one head per output port
(`cas_num = H`). An 8-wide int8 port is padded to 16 (one vector), so port *p* covers
padded offsets [16p, 16p + 8), while head *h* is sliced at logical offset 8h. Every head
after the first misses its port. The options were to zero-pad each head to 16, fix the
backend slice mapping, or use 8 heads × 16. The last one was chosen. The paper's
hyperparameter study (Fig. 5) shows 8 heads within about 0.5% of 16 on Porto.

### 4.2 256 tokens does not place (8 heads × 16, 200 padded to 256)

200 points were padded to 256 because at 224 the attn·V split (224 / 4 = 56, aligned to
64) overruns the softmax buffer. At 256 every split divides evenly.

Placement tried a bounded search, then MILP packing, then an exact search capped at
400,000 states. The exact search runs for a long time, which makes the run look stuck,
and then fails:

```
PlacementInfeasibleError: No feasible placement found within search budget (400000 states).
Demand: 34 kernels, 184 cores (106 core-columns incl. keepout) on a 37x8 grid = 296 cores.
```

Per-kernel parallelism from the resolve IR, compared with the 128-token build that placed:

| Block | 256 tokens | Cores | 128 tokens | Cores |
|---|---|---|---|---|
| Q, K, V dense | cas_num=8, cas_length=2 | 3 × 16 = 48 | cas_num=8, cas_length=1 | 3 × 8 = 24 |
| Per head: Q·Kᵀ / softmax / attn·V | 4 / 4 / 4 | 8 × 12 = 96 | 1 / 1 / 1 | 8 × 3 = 24 |
| Output projection | cas_num=2, cas_length=8 | 16 | cas_num=1, cas_length=8 | 8 |
| FFN fc1 + fc2 | 4×2 + 2×4 | 16 | 2×1 + 1×2 | 4 |
| 2 Adds + 2 LayerNorms | cas_num=2 each | 8 | cas_num=1 each | 4 |
| **Total** | 34 kernels | **184** | 34 kernels | **64** |

What drives the core count:

- **Sequence length is the main factor.** A head's score/softmax matrix is N × N int8,
  and each core's share must fit in a 16 KB bank. At N = 256 that is 64 KB, so 4 cores per
  stage. At N = 128 it is 16 KB, so 1 core per stage. Halving N cuts attention memory by
  4×; halving H cuts it by 2×. N also sets the row splits for the LayerNorms, Adds and
  FFN.
- **Heads set the kernel count.** Each head adds 3 kernels, and the backend forces
  Q/K/V to `cas_num = H` and the output projection to `cas_length = H`.
- **Kernel count alone was not the blocker.** Both builds have 34 kernels; only the
  256-token one failed. The larger per-kernel footprint (106 core-columns including
  keepout on a 37-column array) is what exhausted the search.

### 4.3 Result: 128 tokens × 8 heads

Placed, compiled and ran in aiesim (project `proj_aie_Simformer_s128_d128_h8`). PLIO
throughput from `throughput_info.json`:

| Port | Direction | Throughput |
|---|---|---|
| `PLIO_ifm_0` – `PLIO_ifm_2` | in | ~2860 MB/s each |
| `PLIO_ifm_3` | in | ~1251 MB/s |
| `PLIO_ofm_0` | out | ~1167 MB/s |

### 4.4 Smallest variant (`simformer_tiny.py`)

`simformer_tiny.py` uses 64 tokens and 2 heads × 64 (scale ⅛). This is the minimum under
the current backend constraints:

- **Heads:** head_dim must be ≥ 16, and 1/√head_dim must be a power of two (the fused
  matmul scale is shift-only). At d = 128 that allows only 8 × 16 and 2 × 64.
- **Sequence length:** must be a multiple of 32. 64 is the smallest length used in the
  existing templates.

This variant has not been run yet.

---

## 5. Running

```bash
cd /mnt/vault0/vtewari1/aie4ml_advent
source .myvenv/bin/activate          # hls4ml, TensorFlow, QKeras (Python 3.10)
source env_source.sh advent_rigel    # Vitis 2025.2 (v++, aiesimulator), matches xilinx_vek280_base_202520_1
cd transformer/Simformer
python simformer.py
```

`plot_model` needs `pydot` and graphviz. Install them, or comment out the call.

### What each AIE call does

| Call | Runs | Needed for |
|---|---|---|
| `write()` | Backend passes (including placement), then writes the project | Everything else. Always call it: `compile()`/`build()` skip writing if the output directory already exists, so they would build a stale project. |
| `compile()` | `make x86com` | `predict(simulator='x86')` |
| `build(make_target='compile')` | `v++ --target=hw` (AIE compile only) | `predict(simulator='aie')` and the throughput report |
| `build()` | `make all`, which with `target='hardware'` is `make hw`: AIE compile, PL kernels, XSA, host, package | Running on the board (slow; needs `PLATFORM_REPO_PATHS`, `IMAGE`, `ROOTFS`) |
| `predict(x, simulator='aie')` | `make aiesim` | Cycle-accurate outputs |

Recommended sequence for AIE simulation:

```python
aie_model.write()
aie_model.build(make_target='compile')
y_aie = aie_model.predict(tokens, simulator='aie')[:BATCH]
report = read_aie_report(aie_model)
```

For a quick functional check instead, use `compile()` and `predict(..., simulator='x86')`.

`predict()` refuses to run on a model with a PL layer offload. `simformer.py` does not
configure any.
