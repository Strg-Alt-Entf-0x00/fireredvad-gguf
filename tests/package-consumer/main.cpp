#include <fireredvad/converter.h>
#include <fireredvad/firered_vad.h>

#include <string>

int main() {
    const fireredvad::fireredVADQuantization profile = fireredvad::fireredVADQuantization::FP32;
    std::string error;
    const bool rejected_missing_input = !fireredvad::convert_firered_vad(
        "missing.frvad", "unused.gguf", profile, &error);
    error.clear();
    const bool rejected_missing_checkpoint = !fireredvad::convert_firered_vad_checkpoint(
        "missing.pth.tar", "missing.ark", "unused.gguf", profile, &error);
    return profile == fireredvad::fireredVADQuantization::FP32 &&
        fireredvad::firered_vad_get_error() == nullptr &&
        rejected_missing_input && rejected_missing_checkpoint && !error.empty() ? 0 : 1;
}
