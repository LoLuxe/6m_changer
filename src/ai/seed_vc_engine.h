#pragma once

#include "ai/ort_runtime.h"

#include <cstdint>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace mv {

struct SeedVcFileSpec {
    std::string filename;
    std::string url;
    uint64_t size = 0;
    std::string sha256;
};

struct SeedVcTimings {
    float content_ms = 0.0f;
    float reg_ms = 0.0f;
    float cfm_ms = 0.0f;
    float vocoder_ms = 0.0f;
};

// Native C++20 runtime for Seed-VC v2 ONNX (moonbox-dev/Seed-VC-v2-ONNX/fp16, GPL-3.0).
// Zero Python runtime dependency — runs directly through ONNX Runtime (DirectML GPU or CPU fallback).
class SeedVcEngine {
public:
    static constexpr int kSampleRate = 22050;
    static constexpr int kHop = 256;
    static constexpr int kNfft = 1024;
    static constexpr int kMels = 80;
    static constexpr int kCondDim = 512;
    static constexpr int kStyleDim = 192;

    SeedVcEngine();
    ~SeedVcEngine();

    static const std::vector<SeedVcFileSpec>& required_files();
    static uint64_t total_download_bytes();
    static bool is_installed(const std::string& seed_dir);

    bool load_models(
        OrtRuntime& ort,
        const std::string& seed_dir,
        bool use_dml,
        int adapter_index,
        std::string& used_desc_out,
        std::string& err_out
    );
    void unload();

    bool is_models_loaded() const { return models_loaded_; }
    bool is_ready() const { return models_loaded_ && ref_loaded_; }
    std::string backend_desc() const { return backend_desc_; }
    std::string active_ref_path() const { return ref_path_; }

    bool load_reference_wav(const std::string& wav_path, float max_sec, std::string& err_out);

    // Converts a 16 kHz mono float buffer to 22.05 kHz mono float audio in the cached reference voice.
    // Automatically handles long offline buffers (> 20 s) via 16-frame cosine² overlap crossfade.
    bool convert_block_16k(
        const float* audio_16k,
        size_t num_16k,
        int steps,
        float cfg_intel,
        float cfg_sim,
        std::vector<float>& out_22k,
        SeedVcTimings& timings_out,
        std::string& err_out
    );

private:
    bool parse_npy_mel_basis(const std::wstring& path, std::string& err_out);
    void compute_mel_22k(const float* wav_22k, size_t len, std::vector<float>& out_80_by_t, int& t_out) const;
    void compute_kaldi_fbank_16k(const float* wav_16k, size_t len, std::vector<float>& out_t_by_80, int& t_out) const;
    static std::vector<int64_t> nearest_upsample(const std::vector<int64_t>& tokens, int target_len);

    bool run_content(const float* wav_16k, size_t len, std::vector<int64_t>& tokens_out, std::string& err_out);
    bool run_campplus(const std::vector<float>& feat_t_by_80, int t_frames, std::vector<float>& style_out, std::string& err_out);
    bool run_regulator(const std::vector<int64_t>& tokens, std::vector<float>& cond_l_by_512, std::string& err_out);
    bool run_estimator(
        int batch,
        int L,
        const float* x,
        const float* prompt_x,
        const float* t_vals,
        const float* style,
        const float* cond,
        std::vector<float>& vel_out,
        std::string& err_out
    );
    bool run_vocoder(const float* mel_80_by_t, int t_frames, std::vector<float>& wav_out, std::string& err_out);

    bool convert_single_window_16k(
        const float* audio_16k,
        size_t num_16k,
        int steps,
        float cfg_intel,
        float cfg_sim,
        std::vector<float>& out_22k,
        SeedVcTimings& timings_out,
        std::string& err_out
    );

    OrtRuntime* ort_ = nullptr;
    OrtSession* s_content_ = nullptr;
    OrtSession* s_campplus_ = nullptr;
    OrtSession* s_regulator_ = nullptr;
    OrtSession* s_estimator_ = nullptr;
    OrtSession* s_vocoder_ = nullptr;

    bool models_loaded_ = false;
    bool ref_loaded_ = false;
    std::string backend_desc_;

    std::vector<float> mel_basis_;   // [80 * 513] row-major
    std::vector<float> hann_1024_;   // periodic Hann window
    std::vector<float> povey_400_;   // Kaldi Povey window
    std::vector<float> kaldi_fb_;    // [80 * 256]

    // Cached reference voice tensors
    std::string ref_path_;
    float ref_max_sec_ = 0.0f;
    int ref_tl_ = 0;
    std::vector<float> ref_mel_;         // [80 * ref_tl_]
    std::vector<float> ref_prompt_cond_; // [ref_tl_ * 512]
    std::vector<float> ref_style_;       // [192]

    std::mt19937 rng_{1337u};
    std::normal_distribution<float> norm_{0.0f, 1.0f};
};

} // namespace mv
