#pragma once

#include "ai/ort_runtime.h"
#include <string>
#include <vector>

namespace mv {

// Ultra-fast neural F0 pitch extractor using FCPE (gzivdo/fcpe-onnx, 43.6 MB).
// Accepts raw 16 kHz mono audio `[1, N, 1]` and outputs direct 100 Hz F0 in Hz `[1, T, 1]`.
// Runs on CPU Execution Provider (~10-15 ms per 750 ms window, zero GPU contention).
class FcpeExtractor {
public:
    FcpeExtractor() = default;
    ~FcpeExtractor();

    bool load(OrtRuntime& ort, const std::string& onnx_path, std::string& err_out);
    void unload();

    bool is_loaded() const { return session_ != nullptr; }

    // Extracts F0 contour at 100 Hz (10 ms hop). Unvoiced frames = 0.0f.
    bool extract(
        const float* audio_16k,
        size_t num_samples,
        std::vector<float>& f0_out,
        std::string& err_out
    );

private:
    OrtRuntime* ort_ = nullptr;
    OrtSession* session_ = nullptr;
    std::string input_name_ = "audio";
    std::string output_name_ = "f0_hz";
};

} // namespace mv
