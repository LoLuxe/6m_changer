#pragma once

#include "ai/ort_runtime.h"
#include "ai/contentvec.h"
#include "ai/fcpe.h"
#include "ai/rmvpe.h"
#include "ai/gtcrn_denoiser.h"
#include "ai/rvc_model.h"
#include "ai/seed_vc_engine.h"
#include "config/app_config.h"

#include <string>
#include <vector>
#include <mutex>
#include <atomic>

namespace mv {

struct StageTimings {
    float cv_ms = 0.0f;
    float idx_ms = 0.0f;
    float f0_ms = 0.0f;
    float gen_ms = 0.0f;
};

// Orchestrates GTCRN AI Denoiser + ContentVec + FCPE/RMVPE/YIN + FeatureIndex + Formant Shift + RVC Generator (with skip_head!) + RMS Envelope + SOLA.
class VcPipeline {
public:
    VcPipeline();
    ~VcPipeline();

    bool init_runtime(std::string& err_out);
    OrtRuntime& runtime() { return ort_; }

    bool load_base_models(const std::string& base_dir, ComputeBackend backend, int gpu_index, std::string& err_out);
    bool load_voice(const VoiceProfile& profile, ComputeBackend backend, int gpu_index, std::string& err_out);

    // Seed-VC v2 (Studio Flow-Matching DiT zero-shot engine)
    bool load_seed_vc(const std::string& seed_dir, ComputeBackend backend, int gpu_index, std::string& err_out);
    bool load_seed_reference(const std::string& wav_path, float max_sec, std::string& err_out);
    void unload_seed_vc();
    bool has_seed_vc() const;
    bool seed_vc_ready() const;
    std::string seed_backend_desc() const;
    std::string seed_active_ref() const;

    bool is_ready() const { return ready_.load() || seed_ready_.load(); }
    bool is_rvc_ready() const { return ready_.load(); }
    bool has_gtcrn() const { return gtcrn_.is_loaded(); }
    bool has_fcpe() const { return fcpe_.is_loaded(); }
    bool has_rmvpe() const { return rmvpe_.is_loaded(); }
    std::string active_backend() const;
    VoiceProfile active_voice() const;
    StageTimings last_timings() const;

    void reset_stream();

    // Runs GTCRN streaming denoiser on new 16 kHz audio chunk (returns denoised 16 kHz audio of same length).
    bool denoise_16k_stream(const float* in_16k, size_t n_samples, float strength, std::vector<float>& out_16k, float& gtcrn_ms_out, std::string& err_out);

    // Converts a rolling 16 kHz mono buffer (`ctx_16k`, already denoised!) using `skip_head` so ONLY the trailing
    // `chunk_len_48k + crossfade_ms + right_pad` frames run through Flow + HiFi-GAN GeneratorNSF.
    bool process_chunk_16k(
        const float* ctx_16k,
        size_t ctx_total_16k,
        size_t chunk_len_48k,
        size_t right_pad_16k,
        const VoiceSettings& settings,
        float* out_chunk_48k,
        float& inference_ms_out,
        bool& silence_skipped_out,
        std::string& err_out
    );

    // Offline conversion of mono float buffer at arbitrary sample rate -> target model rate
    bool convert_buffer(
        const float* in_samples,
        size_t in_len,
        int in_sr,
        const VoiceSettings& settings,
        std::vector<float>& out_samples,
        int& out_sr,
        float& elapsed_ms_out,
        std::string& err_out
    );

    // Offline WAV conversion
    bool convert_wav_file(
        const std::string& in_wav,
        const std::string& out_wav,
        const VoiceSettings& settings,
        float& elapsed_ms_out,
        std::string& err_out
    );

    // Offline GTCRN-only denoise helper (for self-test verification)
    bool denoise_wav_test(const float* in_16k, size_t n, float strength, std::vector<float>& out_16k, float& ms_out, std::string& err_out);

    // Auto-pitch calibration helper: runs GTCRN + FCPE/YIN and returns median voiced F0 in Hz (0 if no speech).
    float measure_median_f0_16k(const float* audio_16k, size_t n);

private:
    static void median_filter_voiced_f0(std::vector<float>& f0_hz, int radius);
    bool run_rvc_block(
        const float* audio_16k,
        size_t num_16k,
        int skip_head_100hz,
        const VoiceSettings& settings,
        std::vector<float>& out_model_sr,
        StageTimings& timings_out,
        std::string& err_out
    );

    void apply_sola_crossfade(
        const float* new_tail_48k,
        size_t new_len,
        size_t chunk_len,
        size_t fade_len,
        float* out_chunk_48k
    );

    static void apply_rms_envelope(
        const float* in_16k,
        size_t in_len,
        float* out_audio,
        size_t out_len,
        int out_sr,
        float rms_mix_rate
    );

    static void apply_seed_silence_mask(
        const float* in_16k,
        size_t in_len,
        float* out_audio,
        size_t out_len,
        float gate_db
    );

    static void quantize_f0_to_mel(const std::vector<float>& f0_hz, float pitch_shift_semitones, std::vector<int64_t>& pitch_q, std::vector<float>& pitch_f);

    OrtRuntime ort_;
    ContentVecEncoder contentvec_;
    FcpeExtractor fcpe_;
    RmvpeExtractor rmvpe_;
    GtcrnDenoiser gtcrn_;
    RvcVoiceModel voice_;
    SeedVcEngine seed_vc_;

    mutable std::mutex mutex_;
    mutable std::mutex gtcrn_mutex_;
    std::atomic<bool> ready_{false};
    std::atomic<bool> seed_ready_{false};
    std::string backend_desc_ = "Не инициализировано";
    VoiceProfile current_profile_;
    StageTimings last_timings_{};

    std::vector<float> sola_prev_tail_;
    bool sola_initialized_ = false;
    int sola_acc_offset_ = 0;
    int vad_hold_chunks_ = 0;
    bool was_silent_ = true;
};

} // namespace mv
