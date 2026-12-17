#include "fireredvad/converter.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "Usage:\n"
                     "  fireredvad-convert <model.pth.tar> <cmvn.ark> <output.gguf> "
                     "<fp32|bf16|int16|int8|int8-ch>\n"
                     "  fireredvad-convert <manifest.frvad> <output.gguf> "
                     "<fp32|bf16|int16|int8|int8-ch>\n"
                  << "The native checkpoint reader does not execute pickle or load Python.\n";
        return 0;
    }
    if (argc != 4 && argc != 5) {
        std::cerr << "Use --help to see safe checkpoint and interchange usage.\n";
        return 2;
    }
    const std::string profile = argv[argc - 1];
    fireredvad::fireredVADQuantization quantization;
    if (profile == "fp32") quantization = fireredvad::fireredVADQuantization::FP32;
    else if (profile == "bf16") quantization = fireredvad::fireredVADQuantization::BF16;
    else if (profile == "int16") quantization = fireredvad::fireredVADQuantization::INT16;
    else if (profile == "int8") quantization = fireredvad::fireredVADQuantization::INT8;
    else if (profile == "int8-ch") quantization = fireredvad::fireredVADQuantization::INT8Channel;
    else {
        std::cerr << "Unknown profile: " << profile << '\n';
        return 2;
    }
    std::string error;
    const bool success = argc == 5
        ? fireredvad::convert_firered_vad_checkpoint(
            argv[1], argv[2], argv[3], quantization, &error)
        : fireredvad::convert_firered_vad(argv[1], argv[2], quantization, &error);
    if (!success) {
        std::cerr << "Conversion failed: " << error << '\n';
        return 1;
    }
    return 0;
}
