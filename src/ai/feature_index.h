#pragma once

#include <string>
#include <vector>
#include <cstdint>

namespace mv {

// Pure C++ compact IVF-Flat feature retriever (.vidx format exported by export_rvc_to_onnx.py).
// Loads FP16 vectors into float32 RAM for fast L2 k-NN blending of ContentVec features.
class FeatureIndex {
public:
    FeatureIndex() = default;

    bool load(const std::string& path, std::string& err_out);
    void clear();

    bool is_loaded() const { return !vectors_.empty() && dim_ > 0; }
    uint32_t dim() const { return dim_; }
    uint32_t total_vectors() const { return total_vectors_; }

    // Retrieves blended features for `n_frames` frames of `[n_frames, 768]`.
    // Writes blended result into `out_features` (same size as `in_features`).
    void apply(
        const float* in_features,
        int n_frames,
        float index_rate,
        float* out_features,
        int nprobe = 8,
        int top_k = 8
    ) const;

private:
    uint32_t dim_ = 0;
    uint32_t n_clusters_ = 0;
    uint32_t total_vectors_ = 0;
    uint32_t default_nprobe_ = 8;

    std::vector<float> centroids_;     // [n_clusters * dim]
    std::vector<uint32_t> offsets_;    // [n_clusters]
    std::vector<uint32_t> sizes_;      // [n_clusters]
    std::vector<float> vectors_;       // [total_vectors * dim]
};

} // namespace mv
