# FireRed-VAD (C++ / GGUF) - High-Performance Inference Engine

[![Version](https://img.shields.io/badge/version-1.1.0-blue.svg)](https://github.com/Strg-Alt-Entf-0x00/fireredvad-gguf)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-Production%20Ready-brightgreen.svg)]()
[![Parity](https://img.shields.io/badge/PyTorch%20Parity-100%25-success.svg)]()

A **memory-safe, highly optimized C++ inference engine** for [FireRedTeam/FireRedVAD](https://huggingface.co/FireRedTeam/FireRedVAD). It provides a complete end-to-end pipeline including native Kaldi Fbank extraction, CMVN normalization, and GGML-based DFSMN graph execution.

This repository allows you to run FireRedVAD on edge devices, desktops, and servers without PyTorch, Torchaudio, or Kaldi, achieving up to **~53x realtime** processing speed on a single CPU core.

## Key Achievements & Features

- **100% Mathematical Parity**: The C++ inference engine has been scientifically validated to produce the exact same raw logits and probabilities as the PyTorch golden standard. All Kaldi-specific quirks (e.g., asymmetric padding, energy floor `log(max(sum, eps))`, and continuous mel-bank mapping) are natively replicated.
- **State-of-the-Art Performance**: Built on [GGML](https://github.com/ggml-org/ggml), the engine utilizes zero-allocation graph reuse during inference, keeping memory footprints incredibly small and execution blazingly fast.
- **Native Audio Processing**: A custom $O(N \log N)$ Radix-2 Cooley-Tukey FFT and Torchaudio-aligned Fbank extractor are implemented in C++.
- **Memory-Safe Architecture**: The entire library is wrapped in modern C++ RAII semantics (`std::unique_ptr`, `fireredVADContext` destructors), strictly guaranteeing 0 memory leaks.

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

## Scientific Benchmarks

*Recorded platform: Windows, x86_64, single-threaded CPU. Audio length: 18.696s. Measurement date: 2026-08-30. The CPU model, memory configuration, Windows build, and exact run time were not recorded; treat these historical figures as reference values, not a reproducible benchmark.*

| Model (FP32) | Inference Time | Real-Time Factor (RTF) | Processing Speed | PyTorch Parity |
|---|---|---|---|---|
| **Standard VAD** | 0.597s | 0.0319 | **31.3x realtime** | EXACT MATCH |
| **Streaming VAD** | 0.349s | 0.0187 | **53.6x realtime** | EXACT MATCH |
| **AED (3-class)** | 0.589s | 0.0315 | **31.7x realtime** | EXACT MATCH |

*Note: The C++ execution speeds above include the entire pipeline (WAV parsing, Fbank extraction, CMVN normalization, and GGML inference).*

## C++ Integration (CMake)

The library is designed for seamless CMake integration.

For an installed package:

```cmake
find_package(firered-vad CONFIG REQUIRED)
target_link_libraries(your_app FireRed::vad)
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
target_link_libraries(your_app FireRed::vad)
```

```cpp
#include <firered-vad/firered_vad.h>
#include <vector>
#include <iostream>

int main() {
    // 1. Initialize the engine (RAII memory safe)
    firered::fireredVAD detector("path/to/firered-stream-vad-int8-ch.gguf");
    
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

## Tooling & Scripts

The repository includes both a legacy Python exporter and a native C++ GGUF
converter. The native API and CLI can read the official `model.pth.tar` ZIP
checkpoint and `cmvn.ark` directly using a bounded, non-executing reader for
the exact supported PyTorch serialization subset. It does not invoke Python,
import PyTorch, or execute pickle instructions. Example:

- `fireredvad-convert <model.pth.tar> <cmvn.ark> <output.gguf> <fp32|int16|int8|int8-ch>`
- The safe text interchange remains available: `fireredvad-convert <manifest.frvad> <output.gguf> <profile>`.
- See [`docs/converter-interchange.md`](docs/converter-interchange.md) for source-format boundaries, validation, and API usage.
- `tools-py/fireredvad_models_converter/fireredvad_convert_models.py`: Legacy Python exporter for trusted PyTorch source archives. It performs FSMN lookahead-filter time reversal for GGML cross-correlation.
- `tools-py/fireredvad_download_models_py.bat`: Fetches the original PyTorch weights.
- `tools-py/fireredvad_download_models_gguf.bat`: Fetches published GGUF models.
- `tools-py/fireredvad_convert_all_models.bat`: Legacy batch exporter for all architectures and quantizations.

## License

This project is available under the
[PolyForm Noncommercial License 1.0.0](LICENSE). For commercial licensing,
contact the project owner through
[GitHub](https://github.com/Strg-Alt-Entf-0x00).

The root license applies to project-specific contributions. GGML is MIT
licensed, and the optional FireRedVAD model is based on the upstream
Apache-2.0-licensed model. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md);
the applicable full license texts are included when their dependency or model
asset is included in an installation.

## Acknowledgments

- **[FireRedTeam/FireRedVAD](https://github.com/FireRedTeam/FireRedVAD)**: The original creators of the DFSMN architecture and PyTorch implementation.
- **[GGML](https://github.com/ggml-org/ggml)**: The incredible tensor library powering the C++ inference engine.

---
