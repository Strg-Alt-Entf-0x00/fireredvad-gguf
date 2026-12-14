# Native converter source formats

The native converter has two safe input paths:

1. Preferred in-app path: provide the official `model.pth.tar` and `cmvn.ark`
   to `convert_firered_vad_checkpoint` or the matching CLI form. The C++ reader
   accepts only stored ZIP entries, protocol-2 tensor metadata, float storage,
   CPU tensors, and a fixed set of inert pickle globals/opcodes. It never
   imports Python, PyTorch, or executes pickle instructions. Other checkpoint
   variants are rejected.
2. Safe interchange path: provide the text manifest and independent,
   little-endian float32 tensor files described below. This path remains useful
   for trusted exporters and synthetic testing.

The direct importer detects Standard VAD, Streaming VAD, and AED from their
tensor manifest. It parses the fixed Kaldi CMVN matrix natively and derives the
80 mean/variance values; unsupported CMVN layouts are rejected.

The UTF-8 manifest starts with `FIREREDVAD_SAFE 1`. It then contains exactly
one `model` record (`vad`, `stream-vad`, or `aed`), exactly one each of
`cmvn_mean` and `cmvn_variance` with 80 finite decimal values, and one `tensor`
record for every source tensor expected by the Python exporter:

```text
FIREREDVAD_SAFE 1
model vad
cmvn_mean 0 0 ... (80 values)
cmvn_variance 1 1 ... (80 positive values)
tensor dfsmn.fc1.0.weight 2 256 80 tensors/dfsmn-fc1-weight.f32
```

Tensor records are `tensor <source-state-dict-name> <rank> <dimensions...>
<relative-file>`. Ranks 1–4 and positive dimensions are required. The payload
must contain exactly the product of those dimensions as contiguous float32
values in little-endian byte order, in the same source/PyTorch order as the
shape. Paths are relative to the manifest and cannot escape its directory.
The source state dictionary must use the exact tensor names and complete tensor
set of the Python exporter (45 tensors for `vad`/`aed`; 37 for `stream-vad`,
which omits lookahead filters), using the original 80→256→128 DFSMN blocks,
128→256 DNN, and mode-specific output shapes. The converter reverses the final
time dimension of lookahead kernels just as the Python exporter does.

Profiles are `fp32`, `int16`, `int8` (symmetric per-tensor), and `int8-ch`
(symmetric per-output-channel). These are the project's custom GGUF profiles:
quantized weights use GGML `I16`/`I8` with matching
`quantization.<tensor>.scale` or `.scales` metadata, and the runtime dequantizes
them to FP32. Generic `Q8_0` is neither produced nor supported by the runtime.
The emitted `general.architecture`, FireRed mode/profile keys, CMVN arrays,
tensor names, and scale metadata match the existing loader.
The output GGUF must not already exist. The converter validates the staged
file before atomically publishing it and preserves existing files on failure.

Example:

```text
fireredvad-convert model.frvad firered-vad-int8-ch.gguf int8-ch
```

Direct official-source conversion:

```text
fireredvad-convert model.pth.tar cmvn.ark firered-vad-int8-ch.gguf int8-ch
```

Embedding applications call `firered::convert_firered_vad_checkpoint` from
`<firered-vad/converter.h>` and then load the resulting GGUF with
`firered_vad_init`. GGML remains the inference dependency; Python and PyTorch
are not runtime dependencies.
