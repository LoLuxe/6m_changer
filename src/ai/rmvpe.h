#pragma once

#include "ai/ort_runtime.h"
#include "audio/fft.h"
#include <string>
#include <vector>

namespace mv {

// Neural pitch extractor using RMVPE ONNX model (`input: [1, 128, T]`, `output: [1, T, 360]`).
class RmvpeExtractor {
public:
    RmvpeExtractor();
    ~RmvpeExtractor();

    bool load(OrtRuntime& ort, const std::string& onnx_path, bool use_dml, int adapter_index, std::string& used_desc, std::string& err_out);
    void unload();
    bool is_loaded() const { return session_ != nullptr; }

    // Extracts F0 contour at 100 Hz (10 ms hop for 16 kHz audio).
    bool extract(const float* audio_16k, size_t num_samples, float threshold, std::vector<float>& f0_out, std::string& err_out);

private:
    OrtRuntime* ort_ = nullptr;
    OrtSession* session_ = nullptr;
    MelSpectrogram mel_;
    std::string input_name_ = "input";
    std::string output_name_ = "output";
};

} // namespace mv
