#pragma once

#include "ai/ort_runtime.h"
#include <string>
#include <vector>

namespace mv {

// ContentVec-768 L12 feature extractor (`input_values: [1, N]`, `attention_mask: [1, N]` -> `hidden_states: [1, T, 768]`).
class ContentVecEncoder {
public:
    ContentVecEncoder() = default;
    ~ContentVecEncoder();

    bool load(OrtRuntime& ort, const std::string& onnx_path, bool use_dml, int adapter_index, std::string& used_desc, std::string& err_out);
    void unload();
    bool is_loaded() const { return session_ != nullptr; }

    // Runs ContentVec on 16 kHz mono audio, returning flattened [n_frames_out * 768] features.
    bool encode(const float* audio_16k, size_t num_samples, std::vector<float>& features_out, int& n_frames_out, std::string& err_out);

private:
    OrtRuntime* ort_ = nullptr;
    OrtSession* session_ = nullptr;
    bool has_attention_mask_ = true;
    std::string in_values_name_ = "input_values";
    std::string in_mask_name_ = "attention_mask";
    std::string out_name_ = "hidden_states";
};

} // namespace mv
