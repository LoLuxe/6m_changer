#pragma once

#include <string>
#include <vector>
#include <cstdint>

namespace mv {

static constexpr const char* kAppName = "6m changer";
static constexpr const char* kAppVersion = "1.2.0";
static constexpr const char* kGithubRepo = "LoLuxe/6m_changer";

enum class VoiceEngine {
    RvcV2 = 0,     // Fast low-latency RVC v2 (~180 ms, 5 trained RU voices)
    SeedVcV2 = 1   // Studio Flow-Matching DiT zero-shot (most natural non-neural timbre)
};

enum class ComputeBackend {
    Auto = 0,     // Prefer discrete/best DirectML GPU, fall back to CPU
    DirectML = 1, // Force specific DirectML adapter index
    Cpu = 2       // Force CPU execution provider
};

enum class PitchMethod {
    FCPE = 0,  // Ultra-fast high-quality neural pitch extraction (~11 ms CPU)
    RMVPE = 1, // Optional ultra-quality neural pitch extraction (if rmvpe.onnx present)
    YIN = 2    // Lightweight autocorrelation fallback (CPU)
};

struct VoiceProfile {
    std::string id;
    std::string folder_path;
    std::string name;
    std::string description;
    std::string model_path;
    std::string index_path;
    int sample_rate = 40000;
    int default_pitch = 12;
    float default_index_rate = 0.48f;
    float default_protect = 0.35f;
    float target_f0_hz = 230.0f;
    std::string avatar;
    int n_speakers = 1;
};

struct VoiceSettings {
    // Engine selector
    VoiceEngine engine = VoiceEngine::RvcV2;

    // AI core (RVC v2)
    float pitch_semitones = 12.0f;   // -12 .. +24
    float formant_shift = 0.0f;      // -3.0 .. +3.0 semitones (0.0 preserves natural RVC female formants)
    float index_rate = 0.42f;        // 0.0 .. 1.0 (0.38-0.48 sweet spot for natural Russian diction)
    float protect = 0.38f;           // 0.0 .. 0.5 (protects breath & unvoiced consonants)
    float rms_mix_rate = 0.75f;      // 0.0 .. 1.0 (preserves natural consonant loudness without crushing)
    int f0_filter_radius = 3;        // 0 .. 7 (voiced median filter kills micro-cracks & pitch glitches)
    bool warm_mic_filter = true;     // gentle 14.5 kHz studio mic LPF removes synthetic HiFi-GAN fizz
    PitchMethod pitch_method = PitchMethod::FCPE;

    // Seed-VC v2 (Studio Flow-Matching DiT zero-shot)
    int seed_steps = 8;              // 2 .. 30 diffusion Euler steps
    float seed_cfg_sim = 0.70f;      // 0.0 .. 1.5 speaker similarity CFG
    float seed_cfg_intel = 0.70f;    // 0.0 .. 1.5 intelligibility CFG
    float seed_ref_sec = 4.0f;       // 2.0 .. 15.0 reference audio duration
    std::string seed_custom_ref_wav; // optional custom .wav path (empty = bundled studio ref for active voice)

    // Streaming latency vs quality (aligned to 20 ms ContentVec stride)
    int chunk_ms = 240;              // 160 .. 480 (step 20)
    int context_ms = 640;            // 320 .. 1600 (step 20)
    int crossfade_ms = 40;           // 20 .. 60

    // Input preprocessing (GTCRN neural denoiser + Noise Gate)
    bool gtcrn_enabled = true;
    float gtcrn_strength = 0.85f;    // 0.0 .. 1.0
    float input_gain_db = 0.0f;      // -18 .. +18
    float noise_gate_db = -55.0f;    // -70 .. -10
    bool noise_suppress = true;

    // Output postprocessing
    float output_gain_db = 0.0f;     // -18 .. +18
    float eq_low_db = -1.0f;         // -12 .. +12 (low shelf 200 Hz)
    float eq_mid_db = 0.5f;          // -12 .. +12 (peaking 1.8 kHz)
    float eq_air_db = 1.5f;          // -12 .. +12 (high shelf 6.5 kHz)
    float deesser = 0.25f;           // 0.0 .. 1.0
    float compressor = 0.25f;        // 0.0 .. 1.0
    bool limiter = true;
    float dry_wet = 1.0f;            // 0.0 .. 1.0
};

struct AppConfig {
    std::string active_voice_id = "01_evelina_live";
    bool conversion_enabled = true;

    // Audio devices (empty string = system default)
    std::string input_device_name;
    std::string output_device_name;
    std::string monitor_device_name;
    bool monitor_enabled = false;
    float monitor_volume = 0.75f;

    // Compute
    ComputeBackend backend = ComputeBackend::Auto;
    int gpu_adapter_index = -1; // -1 = auto select best hardware GPU

    // Voice & DSP parameters
    VoiceSettings voice;

    // Auto-pitch calibration
    float user_base_f0_hz = 0.0f;
    bool auto_pitch_per_voice = true;

    // Optional updater manifest override (for local testing / custom mirror)
    std::string manifest_url_override;

    // UI state
    bool compact_mode = false;
};

struct Preset {
    std::string filename;
    std::string name;
    std::string description;
    VoiceSettings settings;
};

std::string get_exe_dir();
std::string utf8_from_wide(const std::wstring& w);
std::wstring wide_from_utf8(const std::string& s);

bool load_app_config(const std::string& path, AppConfig& out);
bool save_app_config(const std::string& path, const AppConfig& cfg);

std::vector<VoiceProfile> scan_voices(const std::string& voices_dir);
std::vector<Preset> scan_presets(const std::string& presets_dir);
bool save_preset(const std::string& presets_dir, const Preset& preset);
bool delete_preset(const std::string& presets_dir, const std::string& filename);

} // namespace mv
