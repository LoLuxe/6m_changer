#pragma once

#include "ai/ort_runtime.h"
#include "audio/fft.h"
#include <deque>
#include <string>
#include <vector>

namespace mv {

// Streaming ultra-lightweight neural speech denoiser using GTCRN (Xiaobin-Rong/gtcrn, 535 KB, MIT).
// Operates strictly at 16 kHz mono using 512-pt periodic sqrt-Hann STFT with hop=256 (16 ms frames).
// Runs on CPU Execution Provider (~0.5-1.5 ms per frame, negligible CPU load, zero GPU contention).
class GtcrnDenoiser {
public:
    GtcrnDenoiser();
    ~GtcrnDenoiser();

    bool load(OrtRuntime& ort, const std::string& onnx_path, std::string& err_out);
    void unload();
    void reset();

    bool is_loaded() const { return session_ != nullptr; }

    // Streaming denoiser: pushes new 16 kHz mono samples, returns denoised 16 kHz mono samples
    // blended with dry input according to `strength` (0.0 .. 1.0).
    // Output always has exact same length as input (zero drift).
    bool process_stream(const float* in_16k, size_t n_samples, float strength, std::vector<float>& out_16k, std::string& err_out);

    // Offline batch denoiser (resets state, processes entire buffer cleanly, trims padding).
    bool denoise_batch(const float* in_16k, size_t n_samples, float strength, std::vector<float>& out_16k, std::string& err_out);

private:
    bool run_frame(const float* frame_512, float* out_frame_512, std::string& err_out);

    static constexpr int kNfft = 512;
    static constexpr int kHop = 256;
    static constexpr int kBins = 257;

    OrtRuntime* ort_ = nullptr;
    OrtSession* session_ = nullptr;
    Radix2FFT fft_{kNfft};
    std::vector<float> win_; // periodic sqrt-Hann window [512]

    // Persistent streaming GTCRN caches
    std::vector<float> conv_cache_;  // [2 * 1 * 16 * 16 * 33]
    std::vector<float> tra_cache_;   // [2 * 3 * 1 * 1 * 16]
    std::vector<float> inter_cache_; // [2 * 1 * 33 * 16]

    // Streaming overlap-add ring buffers
    std::vector<float> in_fifo_;
    std::vector<float> ola_buf_;
    std::vector<float> norm_buf_;
    std::deque<float> out_fifo_;
    std::deque<float> dry_delay_; // aligns dry signal by exact kHop=256 (16 ms) STFT latency
};

} // namespace mv
