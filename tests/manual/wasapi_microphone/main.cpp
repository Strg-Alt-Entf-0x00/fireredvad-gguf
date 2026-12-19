#include <fireredvad/firered_vad.h>
#include <wasapi/device.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>

namespace {

constexpr std::size_t kWindowSamples = 3200;

class CaptureRing final {
public:
    static constexpr std::size_t capacity = 32'768;

    bool try_write(std::span<const float> samples) noexcept {
        const std::uint64_t write = write_index_.load(std::memory_order_relaxed);
        const std::uint64_t read = read_index_.load(std::memory_order_acquire);
        if (samples.size() > capacity - (write - read)) {
            dropped_packets_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        for (std::size_t i = 0; i < samples.size(); ++i) {
            samples_[(write + i) % capacity] = samples[i];
        }
        write_index_.store(write + samples.size(), std::memory_order_release);
        return true;
    }

    std::size_t read(std::span<float> destination) noexcept {
        const std::uint64_t read = read_index_.load(std::memory_order_relaxed);
        const std::uint64_t write = write_index_.load(std::memory_order_acquire);
        const std::size_t count = std::min<std::size_t>(
            destination.size(), static_cast<std::size_t>(write - read));
        for (std::size_t i = 0; i < count; ++i) {
            destination[i] = samples_[(read + i) % capacity];
        }
        read_index_.store(read + count, std::memory_order_release);
        return count;
    }

    std::uint64_t dropped_packets() const noexcept {
        return dropped_packets_.load(std::memory_order_relaxed);
    }

private:
    std::array<float, capacity> samples_{};
    std::atomic<std::uint64_t> write_index_{0};
    std::atomic<std::uint64_t> read_index_{0};
    std::atomic<std::uint64_t> dropped_packets_{0};
};

void process_audio(
    CaptureRing& ring,
    fireredvad::fireredVADContext* context,
    std::atomic<bool>& capture_overrun,
    std::stop_token stop_token) {
    std::array<float, kWindowSamples> samples{};
    std::size_t buffered = 0;
    std::uint64_t observed_drops = ring.dropped_packets();

    while (!stop_token.stop_requested()) {
        const std::uint64_t current_drops = ring.dropped_packets();
        if (current_drops != observed_drops) {
            capture_overrun.store(true, std::memory_order_release);
            std::cerr << "\nCapture overrun: dropped " << current_drops
                      << " audio packet(s); stopping to avoid scoring a gap.\n";
            return;
        }

        const std::size_t needed = samples.size() - buffered;
        const std::size_t count = ring.read(
            std::span<float>(samples).subspan(buffered, needed));
        if (count == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds{2});
            continue;
        }
        buffered += count;
        if (buffered < samples.size()) {
            continue;
        }

        const float score = fireredvad::firered_vad_detect(
            context,
            samples.data(),
            static_cast<int>(samples.size()),
            16000);
        if (!std::isfinite(score)) {
            throw std::runtime_error("FireRedVAD returned a non-finite score.");
        }
        std::cout << "score=" << score << '\n';
        buffered = 0;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: fireredvad-manual-wasapi-microphone <model.gguf>\n";
        return 2;
    }

    try {
        using ContextPtr = std::unique_ptr<
            fireredvad::fireredVADContext,
            decltype(&fireredvad::firered_vad_free)>;
        ContextPtr context(
            fireredvad::firered_vad_init(argv[1], nullptr),
            &fireredvad::firered_vad_free);
        if (!context) {
            throw std::runtime_error(
                std::string("Could not load FireRedVAD model: ") + argv[1]);
        }

        wasapi::DeviceConfig config;
        config.deviceId = L"default";
        config.deviceType = wasapi::DeviceType::Capture;
        config.sampleRateHz = 16000;
        config.channelCount = 1;
        config.format = wasapi::AudioFormat::Int16;
        config.shareMode = wasapi::ShareMode::Shared;
        config.bufferSizeMs = wasapi::toMs(wasapi::LatencyMode::Low);

        auto device = wasapi::Device::create(config);
        const wasapi::NegotiatedAudioFormat actual_format =
            device->negotiatedAudioFormat();
        if (actual_format.sampleRateHz != 16000 ||
            actual_format.channelCount != 1 ||
            actual_format.format != wasapi::AudioFormat::Int16 ||
            actual_format.needsConversion) {
            throw std::runtime_error(
                "Unsupported negotiated capture format: " +
                std::to_string(actual_format.sampleRateHz) + " Hz, " +
                std::to_string(actual_format.channelCount) +
                " channel(s), " + wasapi::getFormatName(actual_format.format) +
                ". Required: 16 kHz mono Int16.");
        }

        const wasapi::DeviceInfo microphone = device->deviceInfo();
        std::wcout << L"Microphone: " << microphone.name << L'\n'
                   << L"FireRedVAD live manual test: 16 kHz mono, "
                      L"200 ms windows. Speak; press Enter to stop.\n";

        CaptureRing ring;
        std::atomic<bool> capture_overrun{false};
        std::exception_ptr processor_error;
        device->setCallback([&ring](float* buffer, std::uint32_t frames) noexcept {
            static_cast<void>(ring.try_write(
                std::span<const float>(buffer, static_cast<std::size_t>(frames))));
        });

        std::jthread processor(
            [&ring, &context, &capture_overrun, &processor_error](
                std::stop_token stop_token) {
                try {
                    process_audio(
                        ring, context.get(), capture_overrun, stop_token);
                } catch (...) {
                    processor_error = std::current_exception();
                }
            });

        device->start();
        std::cin.get();
        device->stop();
        processor.request_stop();
        processor.join();

        if (processor_error) {
            std::rethrow_exception(processor_error);
        }
        if (capture_overrun.load(std::memory_order_acquire)) {
            return 1;
        }
        std::cout << "Stopped without dropped capture packets.\n";
    } catch (const wasapi::WasapiException& error) {
        std::cerr << "WASAPI error: " << error.what()
                  << " (code " << static_cast<int>(error.code()) << ")\n";
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "Manual microphone test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
