#pragma once

#include "ai/ort_runtime.h"
#include "ai/feature_index.h"
#include "config/app_config.h"
#include <string>
#include <vector>
#include <random>

namespace mv {

// Wraps an exported RVC v2 generator ONNX model (with skip_head + uv_noise) + optional .vidx feature index.
class RvcVoiceModel {
public:
    RvcVoiceModel() = default;
    ~RvcVoiceModel();

    bool load(
        OrtRuntime& ort,
        const VoiceProfile& profile,
        bool use_dml,
        int adapter_index,
        std::string& used_desc,
        std::string& err_out
    );
    void unload();

    bool is_loaded() const { return session_ != nullptr; }
    const VoiceProfile& profile() const { return profile_; }
    const FeatureIndex& index() const { return index_; }
    int sample_rate() const { return profile_.sample_rate; }
    int upp() const { return profile_.sample_rate / 100; } // 400 for 40kHz, 480 for 48kHz

    // Runs generator on aligned 100 Hz inputs (`phone` [T, 768], `pitch` [T], `pitchf` [T]).
    // `skip_head` slices Flow + GeneratorNSF inputs to `[skip_head : T]`, dramatically accelerating real-time chunks!
    bool synthesize(
        const float* phone_100hz,
        const int64_t* pitch_q,
        const float* pitch_f,
        int n_frames_100hz,
        int skip_head,
        int64_t speaker_id,
        std::vector<float>& audio_out,
        std::string& err_out
    );

private:
    OrtRuntime* ort_ = nullptr;
    OrtSession* session_ = nullptr;
    VoiceProfile profile_;
    FeatureIndex index_;
    bool has_skip_head_ = false;
    bool has_uv_noise_ = false;
    std::mt19937 rng_{1337u};
    std::normal_distribution<float> norm_{0.0f, 1.0f};
};

} // namespace mv
