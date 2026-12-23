## MXFP8 Training on B200 GPUs

MXFP8 training can provide substantial training speedups for models where the majority of GEMMs are sufficiently large. MXFP8 is a microscaling format from the [MX OCP spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) that uses block-based scaling to maintain numerical accuracy while leveraging low-precision tensor cores. On NVIDIA B200 GPUs, MXFP8 training achieves up to **28% speedup** over bfloat16 baseline with minimal accuracy degradation.

> **📖 For a comprehensive case study of using TorchTitan MXFP8 to train dense models at scale**, see our blog post: [Accelerating 2K+ Scale Pre-training up to 1.28x with TorchAO MXFP8 and TorchTitan on Crusoe B200 Cluster](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/)

### Table of Contents

- [Requirements](#requirements)
- [How MXFP8 Works](#how-mxfp8-works)
  - [FSDP-Managed Dense Weights](#fsdp-managed-dense-weights)
- [MXFP8 for Linear Modules](#mxfp8-for-linear-modules)
  - [Input Activation Storage](#input-activation-storage)
  - [Backward Only](#backward-only)
    - [Recompute in MXFP8](#recompute-in-mxfp8)
  - [Usage](#usage)
- [MXFP8 for Grouped GEMMs (MoE)](#mxfp8-for-grouped-gemms-moe)
  - [Usage](#usage-1)
- [Example Python Configuration](#example-python-configuration)
- [Performance](#performance)
  - [Dense Models](#dense-models)
  - [MoE models](#moe-models)
- [Composability](#composability)
- [Known Limitations](#known-limitations)
- [Additional Resources](#additional-resources)

### Requirements

- NVIDIA B200 (SM100 or SM100a)
- PyTorch nightly
- TorchAO 0.18.0 or later, with `nvidia-cutlass-dsl` and `apache-tvm-ffi`

### How MXFP8 Works

MXFP8 differs from standard Float8 training in its scaling approach:

- **Granular scaling factor**: Instead of using a single scale factor per tensor (tensorwise) or per row/column (rowwise), MXFP8 uses a more granular, block-based scaling with a default block size of 1x32 elements. Each block of 32 elements shares a common scale factor. The data dtype is `torch.float8_e4m3fn`, and the scale factor dtype is `torch.float8_e8mfnu`.
- **Native hardware support**: On NVIDIA B200 (Blackwell) GPUs, MXFP8 GEMMs and Grouped GEMMs are accelerated using cuBLAS and CUTLASS kernels exposed via `torch.nn.functional.scaled_mm` and `torch._scaled_grouped_mm`, achieving up to 2x speedup over bfloat16 on common shapes.
- **Dynamic activation quantization**: Linear and Grouped GEMM activations use
  standard 1x32 MXFP8 scaling and are dynamically quantized for each operation.
  Forward scales are computed independently within each token row, so scale
  calculation cannot carry information between causal positions. Linear WGRAD
  can either retain the high-precision input and quantize it columnwise in
  backward, or retain a columnwise MXFP8 operands produced in forward.
  Neither choice affects causal forward outputs.
- **FSDP-managed dense weights**: After FSDP all-gathers a dense `MXFP8Linear`
  weight in BF16, TorchTitan's post-all-gather hook quantizes it with square 32x32
  scale tiles to create FPROP and DGRAD operands. FSDP owns those
  buffers, so their lifetime follows the normal reshard-after-forward and
  reshard-after-backward policies. The temporary BF16 all-gather output is
  released after the independent MXFP8 operands is constructed.

Dense MXFP8 linear layers combine 32x32 square scale tiles for weights with
1x32 tiles for activations. Square weight tiles still introduce quantization
error, but they are orientation-symmetric: FPROP and DGRAD use the same
quantized values and share one cached qdata allocation. This avoids choosing
two independently quantized weight operands for the two GEMM
orientations.

#### FSDP-Managed Dense Weights

The FSDP post-all-gather hook quantizes each unsharded BF16 `MXFP8Linear` weight
and returns independent MXFP8 qdata and scale tensors for FSDP to manage. There is no
separate module-level or autograd-level weight cache. The unsharded tensor
therefore follows the normal FSDP lifecycle:

| `reshard_after_forward` | Behavior |
| --- | --- |
| `False` | Quantize on the first unshard and reuse the MXFP8 operands until FSDP releases them after backward. Pipeline parallelism can reuse them across microbatches. |
| `True` | Reshard after forward. Backward performs another BF16 all-gather and post-all-gather quantization. |

FSDP keeps the storage-free logical tensor stable and allocates, releases, or
refills its inner qdata and scale tensors. The module keeps an ordinary
`nn.Parameter` when FSDP is not used and quantizes it dynamically. FSDP setup
installs the unsharded-tensor wrapper immediately before sharding. This reuses
the existing FSDP state machine instead of introducing another cache lifecycle
in `MXFP8Linear`.

The hook currently constructs both FPROP and DGRAD weight operands on every
actual unshard. This is already optimal when `reshard_after_forward=False`
because the operands are constructed once and reused. With
`reshard_after_forward=True`, phase-specific construction would require FSDP to
expose whether an unshard is serving forward, backward, or checkpoint
recomputation.

### MXFP8 for Linear Modules

Dense weights always use square 32x32 scale tiles, and both local weight
dimensions must be divisible by 32. Activations use standard 1D scaling.

#### Input Activation Storage

Weight-gradient computation needs the linear input during backward.
`MXFP8Linear` supports two ways to retain it:

| Save format | Forward quantization | Saved for WGRAD | Backward work |
| --- | --- | --- | --- |
| `bf16` (default) | Rowwise only | Original BF16 input | Quantize the input columnwise |
| `mxfp8` | Rowwise and columnwise | Columnwise qdata and scales | Reuse the saved MXFP8 operand |

Saving MXFP8 reduces activation storage and avoids a backward quantization pass
only when no other operation retains the same BF16 input. If a preceding
operation already saves its output for backward, as flash attention does, the
BF16 tensor is already available as the linear input. Saving an additional
MXFP8 operands would then increase peak memory. Since this ownership is
model-dependent, `bf16` is the conservative default and audited modules opt in
through `linears_saving_inputs_for_backward_in_mxfp8`.

##### Interaction with activation checkpointing

Without activation checkpointing, the selected operands remains live
from forward until WGRAD. Saving BF16 is preferable when another operation
already retains the same tensor; otherwise, saving MXFP8 can replace that BF16
storage and avoid columnwise quantization during backward.

With full activation checkpointing, neither operands is retained from
the original forward; it is reconstructed during backward recomputation. The
current implementation applies the configured format to both executions. An
MXFP8-selected linear therefore produces rowwise and columnwise operands
during the original forward, discards the columnwise result, and produces it
again during recomputation. Ideally, it would produce only the rowwise operand
in the original forward and produce both operands during recomputation.
`MXFP8Linear` keeps one policy for both executions, because they would otherwise
save different tensors, which the checkpoint rejects.

More granular `torch.remat` policies introduce additional choices about which
operations and tensors are saved or recomputed. The optimal format is therefore
both model-dependent and activation-checkpointing-policy-dependent. The current
model policy deliberately remains fixed across those modes.

The built-in policies currently select:

| Model | Modules saving MXFP8 inputs |
| --- | --- |
| Llama 3 | `attention.qkv_linear.wqkv`, `feed_forward.w2` |
| DeepSeek V3 | `attention.wkv_b`, `feed_forward.w2`, `shared_experts.w2` |
| Flux | None |

All other converted linears save BF16 inputs. Trainer and GraphTrainer share
these model policies.

#### Backward Only

`backward_only=True` converts the selected linears to `MXFP8BackwardLinear`
instead of `MXFP8Linear`:

| | `MXFP8Linear` | `MXFP8BackwardLinear` |
| --- | --- | --- |
| Forward | MXFP8 | BF16, bitwise equal to `Linear` |
| Input and weight gradients | MXFP8 | MXFP8 |
| Weight under FSDP | Quantized after the all-gather and cached until the reshard | Stays BF16, quantized in every backward that computes the input gradient |
| Saved input | BF16 or MXFP8 | BF16 |

Use it when the forward must match a BF16 model. For example, an RL trainer's
logprobs must match those of a generator that serves the model in BF16:

```python
config.trainer = apply_transforms(
    config.trainer,
    [MXFP8LinearTransform(fqns=["feed_forward"], backward_only=True)],
)
```

List only large projections in `fqns`: a small one can run slower than in BF16.
Forward plus backward on one GB300 with CUDA graphs, 4,096 to 40,960 tokens,
against `Linear`:

| Layer (in x out) | Time |
| --- | --- |
| 4,096 x 4,096, 8,192 or 12,288 | 14% to 27% less |
| 4,096 x 1,024 | 13% more to 4% less |
| 1,024 x 1,024 | 17% to 30% more |

These times need CUDA graphs. Without them (`disable_accelerator_graphs=True`, as
in the RL recipes), the layer also pays CPU time to launch more kernels than
`Linear`. Timed alone, a large layer then gains only at large microbatches. Time
against `Linear`, lowest and highest of two runs on a shared host:

| Tokens | 4,096 x 4,096 | 4,096 x 8,192 | 4,096 x 12,288 |
| --- | --- | --- | --- |
| 40,960 | 19% to 20% less | 24% less | 22% less |
| 16,384 | 34% to 85% more | 5% to 13% more | 10% to 14% less |
| 8,192 | 109% to 144% more | 21% to 68% more | 24% to 38% more |
| 4,096 | 177% to 186% more | 107% to 108% more | 110% to 126% more |

The two smaller layers take 126% to 259% more at every size. Measure your trainer
before you turn this on.

##### Recompute in MXFP8

A trainer that recomputes activations to save memory runs each forward twice.
`recompute_in_mxfp8=True` moves the second one to MXFP8:

| | Its output feeds | `backward_only=True` | and `recompute_in_mxfp8=True` |
| --- | --- | --- | --- |
| First forward | The loss | BF16 | BF16 |
| Recomputed forward | Only the backward | BF16 | MXFP8 |
| Input and weight gradients | The layer below and the optimizer | MXFP8 | MXFP8 |

So the logprobs stay the same, bit for bit.

```python
config.trainer.activation_remat = ActivationRematConfig(
    save_regions=["feed_forward.w2.*"]
)
config.trainer = apply_transforms(
    config.trainer,
    [
        MXFP8LinearTransform(
            fqns=["feed_forward"], backward_only=True, recompute_in_mxfp8=True
        ),
        MXFP8LinearTransform(fqns=["attention"], backward_only=True),
    ],
)
```

- **Use it when the trainer must recompute to fit in memory.** The default policy
  saves every dense layer. The option does nothing there.
- **Save `w2`.** When the block ends with `x + w2(...)`, nothing reads the
  recomputed output of `w2`. Saving its regions skips that work, with the same
  gradients and the same memory. The `*` includes the TP reduction after `w2`: if
  only that is replayed, each rank keeps `w2`'s partial output for it. A model with
  a norm after the FFN does read it, so it needs `FullActivationRematConfig`. The
  gradient was not checked on such a model.
- **List only FFN projections.** With attention projections, some tokens get a wrong
  gradient, see the second table.
- **Use CUDA graphs.** Without them, launching the extra kernels takes CPU time. At
  10,240 tokens, the config above then takes 433 ms, and `Linear` 359 ms.

Forward plus backward of one Qwen3-4B microbatch, 34,816 tokens, one GB300, CUDA
graphs, in ms (peak memory is from the same run without CUDA graphs).
`recompute_in_mxfp8` is on for the FFN only:

| What the backward recomputes | Peak memory | `Linear` | `backward_only` | `recompute_in_mxfp8` | `MXFP8Linear` |
| --- | --- | --- | --- | --- | --- |
| All but `w2`, as above | 36 GiB | 920 | 808 | 783 | 714 |
| Everything, `FullActivationRematConfig` | 36 GiB | 954 | 865 | 807 | 747 |
| No dense layer, `DefaultActivationRematConfig` | 104 GiB | 765 | 673 | no effect | 626 |

Cosine similarity of the whole gradient with BF16's, on 60 Qwen3-4B microbatches of
34,816 tokens. The text is source code and the advantages are +1 or -1, so these are
not real rollouts:

| FFN and attention projections in MXFP8 | Median | Lowest | Below 0.95 |
| --- | --- | --- | --- |
| Gradients only | 0.997 | 0.994 | 0 of 60 |
| and the recomputed FFN | 0.996 | 0.984 | 0 of 60 |
| and the recomputed attention output | 0.996 | 0.941 | 1 of 60 |
| and the recomputed query, key and value | 0.994 | -0.401 | 3 of 60 |
| and the first forward (`MXFP8Linear`) | 0.788 | 0.353 | 60 of 60 |

#### Usage

Quantization is applied at config time by model config transforms (see `torchtitan/config/transform/README.md`). Each transform walks the model config tree and swaps config types so that quantized modules are built directly.

To enable MXFP8 training for linear layers, configure it in your recipe function:

```python
from torchtitan.config.transform import apply_transforms, MXFP8LinearTransform

# In your recipe function, after setting the training options:
config = apply_transforms(
    config,
    [
        MXFP8LinearTransform(
            fqns=["double_blocks", "single_blocks"],
            # Add audited single-consumer inputs here. Flux uses BF16 by default.
            linears_saving_inputs_for_backward_in_mxfp8=[],
        ),
    ],
)
```

**Hardware Requirements:**

MXFP8 training requires NVIDIA B200 (SM100) or newer GPUs.

### MXFP8 for Grouped GEMMs (MoE)

For Mixture-of-Experts (MoE) models, MXFP8 can accelerate the expert computation through dynamically quantized grouped GEMMs.

#### Usage

To enable MXFP8 for MoE expert layers, configure it in your recipe function:

```python
from torchtitan.config.transform import (
    apply_transforms,
    MXFP8GroupedLinearTransform,
)

config = apply_transforms(
    config,
    [MXFP8GroupedLinearTransform(recipe_name="mxfp8_rceil")],
)
```

**Combined usage**: You can use MXFP8 for both linear modules and grouped GEMMs simultaneously by specifying both transforms:
  ```python
  from torchtitan.config.transform import (
      MXFP8GroupedLinearTransform,
      MXFP8LinearTransform,
  )

  transforms = [
      MXFP8LinearTransform(
          fqns=["double_blocks", "single_blocks"],
      ),
      MXFP8GroupedLinearTransform(
          recipe_name="mxfp8_rceil",
      ),
  ]
  ```

**Configuration Options:**

* `recipe_name="mxfp8_rceil"`: MXFP8 dynamic quantization with RCEIL rounding mode for scale calculation.

**Important Notes:**

* **Token group alignment**: For MoE training with MXFP8, token group sizes must be multiples of 32 (the MXFP8 block size). The token dispatcher is automatically swapped to a padded variant (`TorchAOTokenDispatcher` or `DeepEPTokenDispatcher`) by `swap_token_dispatcher()` when the transform runs. Expert parallelism (EP) must be enabled.

* **Grouped weight scales**: Grouped linears currently use 1x32 weight scales.
  A fused gate/up projection is stored as `[E, 2, F, D]` and flattened to
  `[E, 2F, D]` without a copy before quantization. Built-in configurations
  align `F` to the 32-element block size; otherwise a backward columnwise block
  can span the gate/up boundary. Square 32x32 grouped-weight scales are future
  work and are not provided by this transform.

* **torch.compile recommendation**: All benchmarks in this document were run with `torch.compile` enabled. We recommend using `torch.compile` for best performance.

### Example Python Configuration

Here's an example configuration for MXFP8 training in a recipe function:

```python
from torchtitan.config.transform import (
    apply_transforms,
    MXFP8GroupedLinearTransform,
    MXFP8LinearTransform,
)

# In your recipe function, after setting the training options:
config = apply_transforms(
    config,
    [
        MXFP8LinearTransform(
            fqns=["double_blocks", "single_blocks"],
        ),
        MXFP8GroupedLinearTransform(
            recipe_name="mxfp8_rceil",
        ),
    ],
)
```

### Performance

#### Dense Models

Single-node training on 8x power limited B200 GPUs, batch size 1, sequence length 8192, steps 100, torch.compile, FSDP2, per-op SAC:

| Scaling Method          | Peak Memory (GB) | Median tokens/s | Speedup over BF16 |
|------------------------|------------------|-----------------|-------------------|
| None (bfloat16)        | 33.71           | 8307.5          | -                 |
| mxfp8_cublas           | 33.88           | 9969.0          | +20.0%            |
| mxfp8_cublas_rceil     | 33.88           | 9642.0          | +16.1%            |
| float8 tensorwise      | 33.38           | 10417.0         | +25.4%            |

- pytorch version: `2.9.0.dev20250815+cu128`
- torchao version: `0.13.0+gite4e681be`
- torchtitan commit: `6fc499f6f5b32151a799188be2208cfb09faed30`

*Source: [TorchAO MX Formats Benchmarks](https://github.com/pytorch/ao/tree/main/torchao/prototype/mx_formats#training-e2e-benchmarks-on-nvidia-b200)*

#### MoE models

512 GPU training on 64 node GB200 cluster:

| Scaling Method          | Median tokens/s | Speedup over BF16 |
|------------------------|-----------------|-------------------|
| None (bfloat16)        | 6169            | -                 |
| mxfp8                  | 7401            | +20.3%            |

Training runs on 64 node GB200 cluster with TorchTitan Llama4 Scout show that MXFP8 MoE training has equivalent convergence to bfloat16 training baseline over 3,000 steps. In fact, it finishes with slightly *lower* loss than bfloat16! This is consistent with our scaling experiments with [MXFP8 training for dense models](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/).

Training and model configurations for this run:
- Model: Llama4 Scout
- Dataset: C4
- Sequence length: 8192
- Local batch size: 10
- Learning rate: 1e-4
- LR scheduler warmup steps: 2000
- Parallelisms (64 nodes of 4 devices each = 256 chips):
    - FSDP=256 (on attention layers, shared experts, dense layer FFNs) and 256/4=64 (on routed experts)
    - EP=16 (on routed experts)
- Activation checkpointing mode: `none` (ideally this should use selective per op AC but there was a bug at the time preventing us from using it).
- `torch.compile` enabled
- `mxfp8` applied to routed experts computation (grouped GEMMs)
- `mxfp8` applied to all linear layers except: `output`, `router.gate`, `attention.wk`, `attention.wv` (Wk and Wv too small to benefit from mxfp8)

#### Dense model convergence

A deterministic 3,000-step comparison on C4 shows that Llama 3 8B with
32x32 MXFP8 weights closely tracks the BF16 baseline over 196.6M tokens. The
lower panel shows the difference between the 50-step mean losses, making the
small numerical divergence visible rather than implying bitwise-identical
training.

![Llama 3 8B BF16 and MXFP8 32x32 training loss on C4](../../../assets/images/mxfp8_32x32_vs_bf16_loss.png)

*Training loss over 3,000 steps; faint lines are per-step values and bold lines
are 50-step moving averages.*

Training and model configurations for this run:

- Model: Llama 3 8B
- Dataset: C4
- Hardware: 4x NVIDIA GB300
- Training: 3,000 steps, 65,536 tokens/step, 196.6M tokens total
- Sequence length: 8192
- Learning rate: 3e-4
- LR scheduler warmup steps: 600
- Parallelism: FSDP=4
- Activation checkpointing: selective
- Seed: 42 with deterministic mode enabled
- `torch.compile` enabled
- MXFP8 weights use 32x32 scaling; BF16 is the baseline

### Composability
For distributed training, MXFP8 is compatible with:
- `torch.compile`
- FSDP2/TP/EP/PP
- Full activation checkpointing

All distributed communication for MXFP8 training is currently done in high precision.

### Known Limitations
- Currently in prototype stage - no BC guarantees.
- Requires torch nightly - important bug fixes have landed since 2.9.1

### Additional Resources

- [Accelerating 2K+ Scale Pre-training up to 1.28x with TorchAO MXFP8 and TorchTitan on Crusoe B200 Cluster](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/) - Blog post on accelerating dense model training with MXFP8
- [TorchAO MX Formats Documentation](https://github.com/pytorch/ao/tree/main/torchao/prototype/mx_formats)
- [TorchAO MoE Training Documentation](https://github.com/pytorch/ao/tree/main/torchao/prototype/moe_training)
