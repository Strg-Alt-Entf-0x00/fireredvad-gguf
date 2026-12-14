#include <firered-vad/converter.h>
#include <firered-vad/firered_vad.h>

#include <string>

int main() {
    const firered::fireredVADQuantization profile = firered::fireredVADQuantization::FP32;
    std::string error;
    const bool rejected_missing_input = !firered::convert_firered_vad(
        "missing.frvad", "unused.gguf", profile, &error);
    error.clear();
    const bool rejected_missing_checkpoint = !firered::convert_firered_vad_checkpoint(
        "missing.pth.tar", "missing.ark", "unused.gguf", profile, &error);
    return profile == firered::fireredVADQuantization::FP32 &&
        firered::firered_vad_get_error() == nullptr &&
        rejected_missing_input && rejected_missing_checkpoint && !error.empty() ? 0 : 1;
}
