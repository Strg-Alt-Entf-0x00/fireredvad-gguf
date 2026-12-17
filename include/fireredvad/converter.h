#pragma once

#include <filesystem>
#include <string>

namespace fireredvad {

/// Supported model profiles emitted by the native converter.
enum class fireredVADQuantization {
    FP32,
    BF16,
    INT16,
    INT8,
    INT8Channel,
};

/// Converts a safe FireRedVAD interchange manifest into a runtime-compatible GGUF.
///
/// The interchange format is documented in the repository README. It contains
/// little-endian float32 tensor files and never reads PyTorch archives.
/// On failure, returns false and optionally stores a diagnostic in error.
bool convert_firered_vad(
    const std::filesystem::path& manifest_path,
    const std::filesystem::path& output_path,
    fireredVADQuantization quantization,
    std::string* error = nullptr);

/// Converts the official FireRedVAD PyTorch ZIP checkpoint and Kaldi CMVN
/// archive using a bounded, non-executing reader for the supported checkpoint
/// subset. No Python or PyTorch runtime is used.
bool convert_firered_vad_checkpoint(
    const std::filesystem::path& checkpoint_path,
    const std::filesystem::path& cmvn_path,
    const std::filesystem::path& output_path,
    fireredVADQuantization quantization,
    std::string* error = nullptr);

} // namespace fireredvad

namespace firered = fireredvad;
