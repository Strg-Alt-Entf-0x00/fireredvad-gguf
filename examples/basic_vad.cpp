#include <fireredvad/firered_vad.h>

#include <exception>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string modelPath = argc > 1
        ? argv[1]
        : ".models/gguf/firered-vad-fp32.gguf";

    try {
        fireredvad::fireredVAD detector(modelPath);
        const std::vector<float> silence(16000, 0.0f);
        const float probability = detector.detect(silence, 16000);
        if (probability < 0.0f) {
            std::cerr << "VAD inference failed.\n";
            return 1;
        }

        std::cout << "Speech probability for one second of silence: "
                  << probability << '\n';
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Could not run FireRed-VAD: " << error.what() << '\n';
        return 1;
    }
}
