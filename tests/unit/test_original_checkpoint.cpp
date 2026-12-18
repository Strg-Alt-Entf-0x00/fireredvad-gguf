#include "fireredvad/converter.h"
#include "fireredvad/firered_vad.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Mode {
    const char* directory;
    const char* output_prefix;
};

struct Profile {
    const char* name;
    firered::fireredVADQuantization value;
};

const std::array<Mode, 3> modes{{
    {"vad", "firered-vad"},
    {"stream-vad", "firered-stream-vad"},
    {"aed", "firered-aed"},
}};

const std::array<Profile, 5> profiles{{
    {"fp32", firered::fireredVADQuantization::FP32},
    {"bf16", firered::fireredVADQuantization::BF16},
    {"int16", firered::fireredVADQuantization::INT16},
    {"int8", firered::fireredVADQuantization::INT8},
    {"int8-ch", firered::fireredVADQuantization::INT8Channel},
}};

std::vector<float> make_audio() {
    std::vector<float> audio(16000);
    for (std::size_t index = 0; index < audio.size(); ++index) {
        const double time = static_cast<double>(index) / 16000.0;
        audio[index] = static_cast<float>(
            0.18 * std::sin(2.0 * 3.14159265358979323846 * 217.0 * time) +
            0.07 * std::sin(2.0 * 3.14159265358979323846 * 881.0 * time));
    }
    return audio;
}

bool compare_inference(const fs::path& converted, const fs::path& reference) {
    firered::fireredVADConfig config;
    config.n_threads = 1;
    firered::fireredVADContext* actual =
        firered::firered_vad_init(converted.string().c_str(), &config);
    if (!actual) {
        std::cerr << "Runtime rejected native checkpoint output " << converted << ": "
                  << (firered::firered_vad_get_error() ?
                      firered::firered_vad_get_error() : "unknown error") << '\n';
        return false;
    }
    firered::fireredVADContext* expected =
        firered::firered_vad_init(reference.string().c_str(), &config);
    if (!expected) {
        std::cerr << "Runtime rejected reference output " << reference << ": "
                  << (firered::firered_vad_get_error() ?
                      firered::firered_vad_get_error() : "unknown error") << '\n';
        firered::firered_vad_free(actual);
        return false;
    }

    const std::vector<float> audio = make_audio();
    std::vector<float> longer_audio = audio;
    longer_audio.insert(longer_audio.end(), audio.begin(), audio.end());
    const std::array<std::vector<float>, 2> inputs{{audio, longer_audio}};
    bool matches = true;
    for (const std::vector<float>& input : inputs) {
        std::vector<float> actual_frames;
        std::vector<float> expected_frames;
        const bool actual_ok = firered::firered_vad_detect_frames(
            actual, input.data(), static_cast<int>(input.size()), 16000, actual_frames);
        const bool expected_ok = firered::firered_vad_detect_frames(
            expected, input.data(), static_cast<int>(input.size()), 16000, expected_frames);
        if (!actual_ok || !expected_ok || actual_frames.size() != expected_frames.size()) {
            std::cerr << "Inference result shape differs for " << converted << '\n';
            matches = false;
            break;
        }
        for (std::size_t index = 0; index < actual_frames.size(); ++index) {
            if (!std::isfinite(actual_frames[index]) ||
                std::abs(actual_frames[index] - expected_frames[index]) > 2.0e-5F) {
                std::cerr << "Native/official converter output differs at frame " << index
                          << " for " << converted << ": " << actual_frames[index]
                          << " vs " << expected_frames[index] << '\n';
                matches = false;
                break;
            }
        }
        if (!matches) break;
    }
    firered::firered_vad_free(expected);
    firered::firered_vad_free(actual);
    return matches;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    firered::fireredVADConfig invalid_config;
    invalid_config.n_threads = 0;
    firered::fireredVADContext* invalid_context =
        firered::firered_vad_init("unused.gguf", &invalid_config);
    const char* invalid_error = firered::firered_vad_get_error();
    if (invalid_context != nullptr || invalid_error == nullptr ||
        std::string(invalid_error) != "Thread count must be greater than zero") {
        if (invalid_context != nullptr) firered::firered_vad_free(invalid_context);
        std::cerr << "Invalid thread count was not rejected.\n";
        return 5;
    }

    const fs::path source_root(argv[1]);
    const fs::path reference_root(argv[2]);
    const fs::path output_root(argv[3]);
    std::error_code ignored;
    fs::remove_all(output_root, ignored);
    fs::create_directories(output_root);

    for (const Mode& mode : modes) {
        const fs::path model_dir = source_root / mode.directory;
        const fs::path checkpoint = model_dir / "model.pth.tar";
        const fs::path cmvn = model_dir / "cmvn.ark";
        for (const Profile& profile : profiles) {
            const std::string filename =
                std::string(mode.output_prefix) + "-" + profile.name + ".gguf";
            const fs::path output = output_root / filename;
            const fs::path reference = reference_root / filename;
            std::string error;
            if (!firered::convert_firered_vad_checkpoint(
                    checkpoint, cmvn, output, profile.value, &error)) {
                std::cerr << "Native conversion failed for " << mode.directory << "/"
                          << profile.name << ": " << error << '\n';
                return 3;
            }
            if (!compare_inference(output, reference)) return 4;
        }
    }

    fs::remove_all(output_root, ignored);
    std::cout << "Native PTH/CMVN conversion matches all official GGUF inference profiles.\n";
    return 0;
}
