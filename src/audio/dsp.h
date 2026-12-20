#pragma once

#include "config/app_config.h"
#include <vector>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <atomic>
#include <string>

namespace mv {

// Simple RBJ Biquad filter for EQ / high-pass / de-esser sidechain
class Biquad {
public:
    void set_highpass(float sr, float freq, float q = 0.7071f);
    void set_lowpass(float sr, float freq, float q = 0.7071f);
    void set_low_shelf(float sr, float freq, float gain_db, float slope = 0.707f);
    void set_peaking(float sr, float freq, float q, float gain_db);
    void set_high_shelf(float sr, float freq, float gain_db, float slope = 0.707f);
    void set_bandpass(float sr, float freq, float q);
    void reset();
    float process(float x);

private:
    float b0_ = 1.0f, b1_ = 0.0f, b2_ = 0.0f, a1_ = 0.0f, a2_ = 0.0f;
    float z1_ = 0.0f, z2_ = 0.0f;
};

// High-quality windowed-sinc / cubic Hermite resampler (non-realtime batch + streaming)
void resample_linear_cubic(const float* in, size_t in_len, int in_sr, int out_sr, std::vector<float>& out);

// Simple, transparent noise suppressor (soft upward expander / spectral-lite gate + HPF)
class InputPreprocessor {
public:
    explicit InputPreprocessor(int sample_rate = 48000);
    void reset();

    // Processes mono buffer in-place, returns peak RMS in dBFS.
    float process(float* samples, size_t count, const VoiceSettings& settings);

private:
    int sr_;
    Biquad hpf_;
    Biquad rumble_cut_;
    float gate_env_ = 0.0f;
    float gate_gain_ = 1.0f;
    float ns_env_ = 0.0f;
};

// Output mastering DSP chain: 3-band EQ, De-Esser, Soft Compressor, Limiter, Output Gain
class OutputPostprocessor {
public:
    explicit OutputPostprocessor(int sample_rate = 48000);
    void reset();

    void process(float* wet, const float* dry, size_t count, const VoiceSettings& settings);

private:
    void update_filters(const VoiceSettings& settings);

    int sr_;
    float last_low_ = -999.0f, last_mid_ = -999.0f, last_air_ = -999.0f;
    Biquad eq_low_;
    Biquad eq_mid_;
    Biquad eq_air_;
    Biquad deess_bp_;
    Biquad warm_lpf_;
    float deess_env_ = 0.0f;
    float comp_env_ = 0.0f;
};

// Lock-free Single-Producer Single-Consumer float ring buffer
class SpscRingBuffer {
public:
    explicit SpscRingBuffer(size_t capacity = 192000);

    size_t capacity() const { return cap_; }
    size_t available_read() const;
    size_t available_write() const;

    size_t push(const float* data, size_t count);
    size_t pop(float* out, size_t count);
    void clear();

private:
    size_t cap_;
    std::vector<float> buf_;
    std::atomic<size_t> head_{0}; // write index
    std::atomic<size_t> tail_{0}; // read index
};

// Minimal PCM16/Float32 mono WAV reader/writer (supports 16/24/32-bit PCM & IEEE float)
bool read_wav_mono(const std::string& path, std::vector<float>& samples_out, int& sr_out, std::string& err_out);
bool write_wav_mono_16(const std::string& path, const float* samples, size_t count, int sr, std::string& err_out);

inline float db_to_lin(float db) { return std::pow(10.0f, db * 0.05f); }
inline float lin_to_db(float lin) { return (lin > 1e-6f) ? (20.0f * std::log10(lin)) : -120.0f; }

} // namespace mv
