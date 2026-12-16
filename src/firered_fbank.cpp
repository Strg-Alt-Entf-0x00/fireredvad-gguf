// firered_fbank.cpp - Fbank Feature Extraction Implementation
// Minimal but complete Mel-filterbank implementation

#include "firered_fbank.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <thread>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace fireredvad {

FbankExtractor::FbankExtractor(const FbankConfig& config) 
    : config_(config) {
    InitMelBanks();
    InitWindow();
}

FbankExtractor::~FbankExtractor() {
}

float FbankExtractor::HzToMel(float hz) noexcept {
    return 1127.0f * std::log(1.0f + hz / 700.0f);
}

float FbankExtractor::MelToHz(float mel) noexcept {
    return 700.0f * (std::exp(mel / 1127.0f) - 1.0f);
}

void FbankExtractor::InitMelBanks() {
    mel_banks_.resize(config_.num_mel_bins);
    mel_bank_starts_.resize(config_.num_mel_bins);
    mel_bank_ends_.resize(config_.num_mel_bins);
    const float mel_low = HzToMel(config_.low_freq);
    const float high_frequency = config_.high_freq > 0.0f
        ? config_.high_freq
        : config_.sample_rate / 2.0f;
    const float mel_high = HzToMel(high_frequency);
    const float mel_delta = (mel_high - mel_low) / (config_.num_mel_bins + 1);
    float fft_bin_width = static_cast<float>(config_.sample_rate) / config_.num_fft_bins;
    int num_fft_bins_half = config_.num_fft_bins / 2 + 1;

    for (int i = 0; i < config_.num_mel_bins; i++) {
        mel_banks_[i].resize(num_fft_bins_half, 0.0f);
        int first_active_bin = num_fft_bins_half;
        int last_active_bin = 0;
        float left_mel = mel_low + i * mel_delta;
        float center_mel = mel_low + (i + 1) * mel_delta;
        float right_mel = mel_low + (i + 2) * mel_delta;

        for (int j = 0; j < num_fft_bins_half; j++) {
            float freq = j * fft_bin_width;
            float mel = HzToMel(freq);
            float up_slope = (mel - left_mel) / (center_mel - left_mel);
            float down_slope = (right_mel - mel) / (right_mel - center_mel);
            float weight = std::max(0.0f, std::min(up_slope, down_slope));
            mel_banks_[i][j] = weight;
            if (weight > 0.0f) {
                first_active_bin = std::min(first_active_bin, j);
                last_active_bin = j + 1;
            }
        }
        mel_bank_starts_[i] = first_active_bin;
        mel_bank_ends_[i] = last_active_bin;
    }

    // Precompute FFT Twiddle Factors for Radix-2 Cooley-Tukey
    int num_fft_bins = config_.num_fft_bins;
    if ((num_fft_bins & (num_fft_bins - 1)) == 0 && num_fft_bins > 0) { // Is power of 2
        twiddle_real_.resize(num_fft_bins);
        twiddle_imag_.resize(num_fft_bins);
        
        for (int size = 2; size <= num_fft_bins; size *= 2) {
            float tablestep = static_cast<float>(-2.0 * M_PI / size);
            for (int k = 0; k < size / 2; k++) {
                float angle = k * tablestep;
                // Store at index size/2 + k to avoid overlapping sizes
                int idx = size / 2 + k;
                if (idx < num_fft_bins) {
                    twiddle_real_[idx] = std::cos(angle);
                    twiddle_imag_[idx] = std::sin(angle);
                }
            }
        }
    }
}

void FbankExtractor::InitWindow() {
    int frame_length = (config_.frame_length_ms * config_.sample_rate) / 1000;
    window_.resize(frame_length);

    for (int i = 0; i < frame_length; i++) {
        const float hanning = 0.5f - 0.5f * std::cos(
            static_cast<float>(2.0 * M_PI * i / (frame_length - 1)));
        window_[i] = std::pow(hanning, 0.85f);
    }
}

void FbankExtractor::ApplyWindow(float* frame, int frame_length) {
    for (int i = 0; i < frame_length; i++) {
        frame[i] *= window_[i];
    }
}

void FbankExtractor::ComputeFFT(
    const float* frame, 
    int frame_length,
    float* power_spectrum, 
    int fft_bins,
    std::vector<float>& real,
    std::vector<float>& imag
) {
    // Fast O(N log N) Radix-2 Cooley-Tukey FFT implementation
    // fft_bins must be a power of 2 (e.g., 512)
    
    // Check if fft_bins is a power of 2
    if ((fft_bins & (fft_bins - 1)) != 0 || fft_bins == 0) {
        // Fallback to slow DFT if not power of 2 (should not happen with default config)
        int num_bins = fft_bins / 2 + 1;
        for (int k = 0; k < num_bins; k++) {
            float real_part = 0.0f, imag_part = 0.0f;
            for (int n = 0; n < frame_length; n++) {
                float angle = static_cast<float>(-2.0 * M_PI * k * n / fft_bins);
                real_part += frame[n] * std::cos(angle);
                imag_part += frame[n] * std::sin(angle);
            }
            power_spectrum[k] = real_part * real_part + imag_part * imag_part;
        }
        return;
    }

    std::fill(real.begin(), real.end(), 0.0f);
    std::fill(imag.begin(), imag.end(), 0.0f);
    
    // Copy input frame (with zero padding)
    for (int i = 0; i < std::min(frame_length, fft_bins); i++) {
        real[i] = frame[i];
    }

    // Bit-reversal permutation
    int j = 0;
    for (int i = 0; i < fft_bins - 1; i++) {
        if (i < j) {
            std::swap(real[i], real[j]);
            std::swap(imag[i], imag[j]);
        }
        int k = fft_bins >> 1;
        while (k <= j) {
            j -= k;
            k >>= 1;
        }
        j += k;
    }

    // Cooley-Tukey decimation-in-time radix-2 FFT
    for (int size = 2; size <= fft_bins; size *= 2) {
        int halfsize = size / 2;
        for (int i = 0; i < fft_bins; i += size) {
            for (int k = 0; k < halfsize; k++) {
                // Lookup precomputed twiddle factor
                int twiddle_idx = halfsize + k;
                float twiddle_real = twiddle_real_[twiddle_idx];
                float twiddle_imag = twiddle_imag_[twiddle_idx];
                
                int idx_k = i + k;
                int idx_k_half = idx_k + halfsize;
                
                float temp_real = real[idx_k_half] * twiddle_real - imag[idx_k_half] * twiddle_imag;
                float temp_imag = real[idx_k_half] * twiddle_imag + imag[idx_k_half] * twiddle_real;
                
                real[idx_k_half] = real[idx_k] - temp_real;
                imag[idx_k_half] = imag[idx_k] - temp_imag;
                real[idx_k] += temp_real;
                imag[idx_k] += temp_imag;
            }
        }
    }

    // Calculate power spectrum for positive frequencies
    int num_bins = fft_bins / 2 + 1;
    for (int k = 0; k < num_bins; k++) {
        // Power spectrum: |X[k]|^2
        power_spectrum[k] = real[k] * real[k] + imag[k] * imag[k];
    }
}

void FbankExtractor::ApplyMelBanks(
    const float* power_spectrum,
    float* mel_features
) {
    // Apply mel filterbanks to power spectrum
    for (int i = 0; i < config_.num_mel_bins; i++) {
        float sum = 0.0f;
        
        for (int j = mel_bank_starts_[i]; j < mel_bank_ends_[i]; j++) {
            sum += power_spectrum[j] * mel_banks_[i][j];
        }
        
        // Apply energy floor (max(sum, epsilon))
        if (sum < config_.energy_floor) {
            sum = config_.energy_floor;
        }
        
        mel_features[i] = std::log(sum);
    }
}

int FbankExtractor::GetNumFrames(int num_samples) const {
    int frame_length = (config_.frame_length_ms * config_.sample_rate) / 1000;
    int frame_shift = (config_.frame_shift_ms * config_.sample_rate) / 1000;
    
    if (num_samples < frame_length) {
        return 0;
    }
    
    return 1 + (num_samples - frame_length) / frame_shift;
}

std::vector<float> FbankExtractor::ExtractFeatures(
    const float* samples,
    int num_samples
) {
    int frame_length = (config_.frame_length_ms * config_.sample_rate) / 1000;
    int frame_shift = (config_.frame_shift_ms * config_.sample_rate) / 1000;
    int num_frames = GetNumFrames(num_samples);
    
    std::vector<float> features;
    if (num_frames == 0) {
        return features;
    }
    
    // Flat vector: num_frames * num_mel_bins
    features.resize(num_frames * config_.num_mel_bins, 0.0f);

    struct Scratch {
        std::vector<float> frame;
        std::vector<float> power_spectrum;
        std::vector<float> fft_real;
        std::vector<float> fft_imag;
    };

    const int thread_count = config_.dither == 0.0f
        ? std::max(1, std::min(config_.num_threads, num_frames))
        : 1;
    std::vector<Scratch> scratch(thread_count);
    for (Scratch& buffers : scratch) {
        buffers.frame.resize(frame_length);
        buffers.power_spectrum.resize(config_.num_fft_bins / 2 + 1);
        buffers.fft_real.resize(config_.num_fft_bins);
        buffers.fft_imag.resize(config_.num_fft_bins);
    }

    auto process_frames = [&](int first, int last, Scratch& buffers) {
        for (int f = first; f < last; ++f) {
            const int start_sample = f * frame_shift;

            for (int i = 0; i < frame_length; i++) {
                if (start_sample + i < num_samples) {
                    buffers.frame[i] = samples[start_sample + i] * 32768.0f;
                } else {
                    buffers.frame[i] = 0.0f;
                }
            }

            if (config_.dither > 0.0f) {
                for (int i = 0; i < frame_length; i++) {
                    buffers.frame[i] +=
                        config_.dither * ((std::rand() / float(RAND_MAX)) * 2.0f - 1.0f);
                }
            }

            float mean = 0.0f;
            const int valid_samples = std::min(frame_length, num_samples - start_sample);
            if (valid_samples > 0) {
                for (int i = 0; i < valid_samples; i++) {
                    mean += buffers.frame[i];
                }
                mean /= valid_samples;
                for (int i = 0; i < valid_samples; i++) {
                    buffers.frame[i] -= mean;
                }
            }

            constexpr float preemphasis = 0.97f;
            for (int i = frame_length - 1; i > 0; i--) {
                buffers.frame[i] -= preemphasis * buffers.frame[i - 1];
            }
            buffers.frame[0] -= preemphasis * buffers.frame[0];

            ApplyWindow(buffers.frame.data(), frame_length);
            ComputeFFT(
                buffers.frame.data(),
                frame_length,
                buffers.power_spectrum.data(),
                config_.num_fft_bins,
                buffers.fft_real,
                buffers.fft_imag);

            float* frame_features =
                features.data() + static_cast<std::size_t>(f) * config_.num_mel_bins;
            ApplyMelBanks(buffers.power_spectrum.data(), frame_features);
        }
    };

    if (thread_count == 1) {
        process_frames(0, num_frames, scratch[0]);
    } else {
        std::vector<std::jthread> workers;
        workers.reserve(thread_count - 1);
        for (int thread = 1; thread < thread_count; ++thread) {
            const int first = num_frames * thread / thread_count;
            const int last = num_frames * (thread + 1) / thread_count;
            workers.emplace_back([&, thread, first, last] {
                process_frames(first, last, scratch[thread]);
            });
        }
        process_frames(0, num_frames / thread_count, scratch[0]);
        for (std::jthread& worker : workers) {
            worker.join();
        }
    }
    
    return features;
}

} // namespace fireredvad
