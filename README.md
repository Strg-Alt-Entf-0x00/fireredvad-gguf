# FireRed-VAD (C++ / GGUF) - High-Performance Inference Engine

[![Version](https://img.shields.io/badge/version-1.1.0-blue.svg)](https://github.com/Strg-Alt-Entf-0x00/fireredvad-gguf)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-release--ready-brightgreen.svg)]()

A C++ inference engine for [FireRedTeam/FireRedVAD](https://huggingface.co/FireRedTeam/FireRedVAD). It provides an end-to-end pipeline including native Kaldi Fbank extraction, CMVN normalization, and GGML-based DFSMN graph execution.

The runtime does not require PyTorch, Torchaudio, or Kaldi. On the benchmark system below, it processed audio at **705.1x real time** with eight CPU threads and was **1.36x faster** than the official Python implementation under the same benchmark protocol.

## Key Achievements & Features

- **Measured PyTorch score agreement**: On the pinned 160-clip corpus, aggregate frame metrics closely match the official implementation. Individual frame scores are not bit-identical; full error measurements are published below.
- **CPU inference**: Built on [GGML](https://github.com/ggml-org/ggml), with a reused graph allocator and long-input chunking aligned to the official implementation.
- **Native Audio Processing**: A custom $O(N \log N)$ Radix-2 Cooley-Tukey FFT and Torchaudio-aligned Fbank extractor are implemented in C++.
- **Managed resource lifecycle**: The API provides explicit context ownership and RAII wrappers for C++ callers.

## Pre-converted GGUF Models

We host all pre-converted, quantized models on HuggingFace:
**[Strg-Alt-Entf-0x00/FireRedVAD-GGUF](https://huggingface.co/Strg-Alt-Entf-0x00/FireRedVAD-GGUF)**

Use the included downloaders to retrieve PyTorch weights or pre-converted GGUF
models. The inference library requires GGML but does not require PyTorch or
Torchaudio at runtime.

*Note: Please ensure you are using models uploaded **after August 30, 2026**, as earlier versions contained a transposition error in the FSMN lookahead filters.*

| Model Type | Target Use-Case | Latency / Context | Lookback / Lookahead |
|---|---|---|---|
| **Standard VAD** (`vad`) | Offline batch processing, highest accuracy | High (Bidirectional) | 20 frames / 20 frames |
| **Streaming VAD** (`stream-vad`) | Real-time live audio, low latency | Low (Causal Only) | 40 frames / 0 frames |
| **AED** (`aed`) | Speech/Music/Singing classification | High (Bidirectional) | 20 frames / 20 frames |

### Available Quantizations

| Type | Precision | Model File Size (vs FP32) | Runtime Weight Storage | CPU Inference |
|---|---|---|---|---|
| **FP32** | 32-bit Float | 1x (Base: ~2.3MB) | FP32 | Baseline reference quality |
| **INT16** | 16-bit Integer | ~1/2 | FP32 (dequantized) | No weight-quantization speedup |
| **INT8-CH** | 8-bit Per-Channel | ~1/4 | FP32 (dequantized) | Smaller model download |
| **INT8** | 8-bit Per-Tensor | ~1/4 | FP32 (dequantized) | Smaller model download |

INT8 and INT16 tensors are dequantized to FP32 when loaded because the CPU
inference path does not support matrix multiplication on raw integer tensors.
The reduced file size therefore does not reduce runtime model memory or
guarantee faster CPU inference.

## Reproducible CPU Benchmark

The following measurement compares standard offline VAD using the official Python implementation and the C++ GGUF runtime on the same 160 annotated AVA-Speech clips. It is an implementation-parity and throughput comparison, not a claim that the dataset establishes general-purpose VAD accuracy.

### Measurement record

- **Run time:** 2026-12-16 10:53:40 (UTC+01:00)
- **System:** Windows 11 Pro, build 26200; AMD Ryzen 7 9800X3D, 8 logical CPUs; 31.1 GiB RAM
- **Execution:** CPU only, eight threads for each implementation; 16 kHz mono audio; standard offline VAD; score threshold `0.4`; post-processing disabled
- **Software:** CMake 4.3.2, Visual Studio 18 2026 / MSVC 19.50.35722, GGML 1.2.0; Python 3.13.14, NumPy 2.5.4, SoundFile 0.13.1, PyTorch 2.11.0+cu128 in CPU mode
- **Dataset:** [`nccratliri/vad-human-ava-speech`](https://huggingface.co/datasets/nccratliri/vad-human-ava-speech), revision `fefdf18c196e4b3de0c2cf84652e3983efb8530d`; 158 training clips and 2 test clips, 142,800 seconds of audio
- **Python reference:** [`FireRedTeam/FireRedVAD`](https://github.com/FireRedTeam/FireRedVAD), revision `c30ec49e8cc69642b0ee65362eba11b9d11c6e54`
- **Feature and scoring protocol:** 25 ms windows, 10 ms frame shift, frame scores aligned to window midpoints (first midpoint at 12.5 ms). Only `human_SPEECH` intervals are positive; threshold `0.4` is the upstream default and was not fitted to this dataset. Results are reported both on all aligned frames and after excluding frames within 200 ms of annotated speech boundaries. The 95% confidence intervals are percentile bootstrap intervals over clips (10,000 resamples, fixed seed `20261216`).
- **Long recordings:** Both implementations use the upstream maximum of 30,000 feature frames per inference chunk.
- **Timing:** One untimed warm-up per implementation, then three timed runs per clip. The aggregate wall time is the sum of each clip's median runtime across those three runs. Times include WAV reading and inference, and exclude one-time model loading. C++ inference includes Fbank extraction and GGML execution.

### Frame classification quality

Micro metrics pool all frames in a split; macro F1 gives every clip equal weight. The 95% confidence intervals are percentile bootstrap intervals over clips (10,000 resamples, fixed seed).

| Split | Clips | C++ micro F1 | Python micro F1 | C++ macro F1 (95% CI) | Python macro F1 (95% CI) |
|---|---:|---:|---:|---:|---:|
| All | 160 | 0.8624273 | 0.8624274 | 0.8533913 (0.8456647–0.8610690) | 0.8533914 (0.8456647–0.8610691) |
| Train | 158 | 0.8624466 | 0.8624467 | 0.8533229 | 0.8533230 |
| Test | 2 | 0.8579643 | 0.8579643 | 0.8587959 | 0.8587959 |

Across all clips, strict micro precision / recall / F1 / accuracy / ROC-AUC / average precision were **0.9045939 / 0.8240168 / 0.8624273 / 0.8622299 / 0.9403483 / 0.9509154** for C++, and **0.9045939 / 0.8240169 / 0.8624274 / 0.8622300 / 0.9403483 / 0.9509154** for Python. Excluding the 200 ms boundary collars, micro F1 was **0.8780159** for both implementations.

The test split contains only two clips, so its scores are descriptive and are not a reliable estimate of generalization. The complete-corpus comparison is useful for checking implementation agreement; it does not replace evaluation on a sufficiently large, independently held-out test set.

### Raw frame-score agreement

Across 14,279,680 aligned frames, Pearson correlation was **0.9999999999986**, mean absolute error **1.3136e-7**, root mean square error **7.4847e-7**, and maximum absolute error **0.00012291**. There was **1 threshold-decision disagreement** at `0.4`. A score tolerance of `2e-5` was exceeded on **2,507 frames**; therefore the implementations are highly correlated but are **not numerically identical**, and the tolerance is not met on every frame.

### Throughput

| Implementation | Audio duration | Wall time | Real-time factor | Audio per second |
|---|---:|---:|---:|---:|
| C++ GGUF, 8 CPU threads | 39 h 40 min | 3 min 22.5 s | 0.001418 | 705.1x real time |
| Official Python, 8 CPU threads | 39 h 40 min | 4 min 34.8 s | 0.001925 | 519.6x real time |

On this workload and hardware, the C++ implementation was **1.36x faster** than the official Python implementation (about **26.3% less wall time**), while both were substantially faster than real time. C++ micro F1 was lower by about `8e-8`; this difference is negligible in aggregate, but it does not establish that C++ is more accurate. These timings are specific to the stated system, software versions, model, thread count, and corpus; they should not be generalized to other CPUs.

### Inputs and artifact identifiers

The measurement used the standard FP32 C++ model and official Python checkpoint. SHA-256 identifiers are provided to make the tested inputs and runner auditable:

| Artifact | SHA-256 |
|---|---|
| C++ GGUF model | `82c036e4c758fa436ee88032b7e6f72992517b777b7c2a9f72e676329dc43a3b` |
| Official Python checkpoint | `63f4fb1b00a6b8607c118dd48efc18d5e40d67d99b7bf9aa7a8d61540cf23d71` |
| CMVN statistics | `c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473` |
| C++ benchmark runner | `fd47ddd513cfc18309a321b6c1f7d456b86cbfac76454e0efcde572c9e58943b` |
| Python benchmark script | `00bce8b483aaff4aff5e75cbbd9c0fab91f6e08adba7ef4238ec26974c4d29f9` |

### Reproducing the comparison

Obtain the dataset at the revision above, the official Python source at its pinned revision, the matching `model.pth.tar` and `cmvn.ark`, and a standard FP32 GGUF converted from those same checkpoint files. Install the upstream Python dependencies in a CPU-capable Python environment. Then, from the project root, configure and build the benchmark runner:

```powershell
cmake -S . -B build-benchmark -DCMAKE_BUILD_TYPE=Release -Dfireredvad_BUILD_EXAMPLES=OFF -Dfireredvad_BUILD_BENCHMARK_TOOLS=ON
cmake --build build-benchmark --config Release --target fireredvad-corpus-runner
```

Set the following environment variables to the local dataset root, directory containing the official checkpoint and CMVN files, matching GGUF model, and pinned Python source checkout. The dataset root must contain `train` and `test` directories with annotated mono 16 kHz WAV files. For a Visual Studio multi-configuration build, the runner is normally under `build-benchmark\Release`; adjust this path if using a different generator.

```powershell
$env:AVA_SPEECH_ROOT = 'path\to\ava-speech'
$env:FIREREDVAD_PY_MODEL = 'path\to\official-vad-model'
$env:FIREREDVAD_GGUF_MODEL = 'path\to\firered-vad-fp32.gguf'
$env:FIREREDVAD_REFERENCE_ROOT = 'path\to\pinned-FireRedVAD-source'

python tools-py\fireredvad_corpus_benchmark.py `
  --dataset-root $env:AVA_SPEECH_ROOT `
  --model-dir $env:FIREREDVAD_PY_MODEL `
  --cpp-model $env:FIREREDVAD_GGUF_MODEL `
  --cpp-runner build-benchmark\Release\firered-vad-corpus-runner.exe `
  --reference-source $env:FIREREDVAD_REFERENCE_ROOT `
  --output-dir benchmark-output `
  --split all --threads 8 --repeats 3
```

The script verifies the Python source revision, validates the audio and annotations, and writes frame scores, per-clip timings, and a JSON report to the selected output directory. The published timing is the sum of per-clip medians from three runs. For timing stability, run on an otherwise idle machine; do not compare results across systems without recording the changed hardware and software.

## C++ Integration (CMake)

The library is designed for seamless CMake integration.

For an installed package:

```cmake
find_package(fireredvad CONFIG REQUIRED)
target_link_libraries(your_app fireredvad::vad)
```

The package config finds the installed GGML dependency and exports the public
headers, including the native converter API.

```cmake
include(FetchContent)
FetchContent_Declare(firered_vad
    GIT_REPOSITORY https://github.com/Strg-Alt-Entf-0x00/fireredvad-gguf.git
    GIT_TAG main
)
FetchContent_MakeAvailable(firered_vad)
target_link_libraries(your_app fireredvad::vad)
```

```cpp
#include <fireredvad/firered_vad.h>
#include <vector>
#include <iostream>

int main() {
    // 1. Initialize the RAII-managed engine
    fireredvad::fireredVAD detector("path/to/firered-stream-vad-int8-ch.gguf");
    
    // 2. Load 16kHz Float32 PCM Audio
    std::vector<float> audio_samples(16000, 0.0f);
    
    // 3. Run Inference
    const float speech_prob = detector.detect(audio_samples, 16000);
    if (speech_prob < 0.0f) {
        return 1;
    }
    
    std::cout << "Speech probability: " << speech_prob << std::endl;
    return 0;
}
```

## Build on Windows

The PowerShell build script configures a CPU build by default, compiles the
library and examples, and installs the outputs locally:

```powershell
.\build.ps1
.\build.ps1 -Configuration Debug
.\build.ps1 -Backend CUDA
```

CUDA builds require a compatible CUDA toolkit and GPU-enabled GGML toolchain.

The build script also runs CTest and an external consumer test after
installation. On success it creates a timestamped ZIP in `dist/packages`,
alongside a SHA-256 checksum file. CPU and CUDA packages are built separately
and contain the matching GGML runtime files.

## Tooling & Scripts

The repository includes both a legacy Python exporter and a native C++ GGUF
converter. The native API and CLI can read the official `model.pth.tar` ZIP
checkpoint and `cmvn.ark` directly using a bounded, non-executing reader for
the exact supported PyTorch serialization subset. It does not invoke Python,
import PyTorch, or execute pickle instructions.

For official checkpoints, the importer detects the VAD mode from the tensor
set, reads the supported Kaldi CMVN matrix natively, and derives its 80
mean/variance values; unsupported checkpoint or CMVN layouts are rejected.
Example:

- `fireredvad-convert <model.pth.tar> <cmvn.ark> <output.gguf> <fp32|int16|int8|int8-ch>`
- The safe text interchange remains available: `fireredvad-convert <manifest.frvad> <output.gguf> <profile>`.
- `tools-py/fireredvad_models_converter/fireredvad_convert_models.py`: Legacy Python exporter for trusted PyTorch source archives. It performs FSMN lookahead-filter time reversal for GGML cross-correlation.
- `tools-py/fireredvad_download_models_py.bat`: Fetches the original PyTorch weights.
- `tools-py/fireredvad_download_models_gguf.bat`: Fetches published GGUF models.
- `tools-py/fireredvad_convert_all_models.bat`: Legacy batch exporter for all architectures and quantizations.

### Native converter input formats

The preferred converter input is the official `model.pth.tar` checkpoint
together with its `cmvn.ark` file. The native reader accepts only the supported
stored-ZIP layout, protocol-2 tensor metadata, float storage, CPU tensors, and
a fixed allowlist of inert pickle globals and opcodes. It rejects unsupported
checkpoint variants and never invokes Python, imports PyTorch, or executes
pickle instructions.

The converter also accepts a safe text interchange manifest for trusted
exporters and tests. The manifest is UTF-8 and begins with `FIREREDVAD_SAFE 1`.
It contains exactly one model record (`vad`, `stream-vad`, or `aed`), exactly
one `cmvn_mean` and `cmvn_variance` record with 80 finite values each, and a
`tensor` record for every source tensor expected by that model:

```text
FIREREDVAD_SAFE 1
model vad
cmvn_mean <80 finite decimal values>
cmvn_variance <80 positive finite decimal values>
tensor dfsmn.fc1.0.weight 2 256 80 tensors/dfsmn-fc1-weight.f32
```

The CMVN and tensor values above are schema placeholders, not literal values
for a valid manifest. A tensor record has the form
`tensor <source-state-dict-name> <rank> <dimensions...> <relative-file>`.
Ranks 1 through 4 and positive dimensions are required. The referenced file
must contain exactly the product of its dimensions as contiguous little-endian
float32 values in the original PyTorch tensor order. Paths are relative to the
manifest and cannot escape its directory. The expected tensor names and shapes
are fixed: 45 tensors for `vad` and `aed`, and 37 for `stream-vad` (which omits
lookahead filters). The converter reverses the lookahead-kernel time axis to
match GGML cross-correlation.

Supported output profiles are `fp32`, `int16`, `int8` (symmetric per-tensor),
and `int8-ch` (symmetric per-output-channel). These are project-specific
encodings, not GGML block quantization formats: quantized values use GGML
`I16` or `I8` tensors with matching scale metadata, then are dequantized to
FP32 by this runtime. Generic `Q8_0` is neither produced nor supported.

The converter validates the complete staged GGUF before atomically publishing
it, and it does not overwrite an existing destination. Example commands:

```powershell
fireredvad-convert model.pth.tar cmvn.ark firered-vad-int8-ch.gguf int8-ch
fireredvad-convert model.frvad firered-vad-int8-ch.gguf int8-ch
```

Embedding applications can call
`fireredvad::convert_firered_vad_checkpoint` from
`<fireredvad/converter.h>`, then load the result with `firered_vad_init`.
GGML remains the inference dependency; Python and PyTorch are not runtime
dependencies.

## License

This project is available under the
[PolyForm Noncommercial License 1.0.0](LICENSE). For commercial licensing,
contact the project owner through
[GitHub](https://github.com/Strg-Alt-Entf-0x00).

The root license applies to project-specific contributions. GGML is MIT
licensed, and the optional FireRedVAD model is based on the upstream
Apache-2.0-licensed model. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for third-party terms and notices. The FireRedVAD Apache license is included
there in full; CMake installs that notice with the project license.

## Acknowledgments

- **[FireRedTeam/FireRedVAD](https://github.com/FireRedTeam/FireRedVAD)**: The original creators of the DFSMN architecture and PyTorch implementation.
- **[GGML](https://github.com/ggml-org/ggml)**: The incredible tensor library powering the C++ inference engine.

---
