#pragma once

#include "ai/vc_pipeline.h"
#include "audio/dsp.h"
#include "audio/fft.h"
#include "config/app_config.h"

#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <functional>

namespace mv {

struct AudioDeviceInfo {
    std::string name;
    int index = -1;
    bool is_default = false;
    bool is_virtual_cable = false;
};

struct VisualTelemetry {
    static constexpr size_t kWavePoints = 256;
    static constexpr size_t kSpecBars = 48;

    float wave_in[kWavePoints]{};
    float wave_out[kWavePoints]{};
    float spec_out[kSpecBars]{};

    float vu_in_db = -120.0f;
    float vu_out_db = -120.0f;
    float peak_in_db = -120.0f;
    float peak_out_db = -120.0f;

    float gtcrn_ms = 0.0f;
    float inference_ms = 0.0f;
    float latency_ms = 0.0f;
    bool silence_skipped = false;
    bool running = false;
    bool recording = false;
    int test_state = 0; // 0=idle, 1=recording, 2=converting, 3=playing, 4=done, 5=error
};

class AudioEngine {
public:
    explicit AudioEngine(VcPipeline& pipeline);
    ~AudioEngine();

    AudioEngine(const AudioEngine&) = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    void refresh_devices();
    const std::vector<AudioDeviceInfo>& input_devices() const { return inputs_; }
    const std::vector<AudioDeviceInfo>& output_devices() const { return outputs_; }
    bool has_virtual_cable() const { return has_virtual_cable_; }
    std::string detected_virtual_cable_name() const { return virtual_cable_name_; }

    bool start(const AppConfig& cfg, std::string& err_out);
    void stop();
    bool is_running() const { return running_.load(); }

    void update_settings(const VoiceSettings& settings, bool conversion_enabled, bool monitor_enabled, float monitor_volume);

    bool start_recording(const std::string& wav_path, std::string& err_out);
    void stop_recording();
    bool is_recording() const { return recording_.load(); }

    // 1-click 4-second record -> GTCRN+RVC+Formant convert -> playback test
    void start_voice_test(const AppConfig& cfg);
    std::string test_message() const;

    // 1-click 3-second auto-pitch calibration -> measures speaker median base F0 in Hz
    void start_pitch_calibration(const AppConfig& cfg, std::function<void(float)> on_done);

    VisualTelemetry get_telemetry() const;

    void on_capture(const float* input, uint32_t frame_count);
    void on_playback_primary(float* output, uint32_t frame_count, uint32_t channels);
    void on_playback_monitor(float* output, uint32_t frame_count, uint32_t channels);

private:
    void worker_loop();
    void push_visual_data(const float* in_chunk, const float* out_chunk, size_t n, float gtcrn_ms, float infer_ms, float lat_ms, bool skipped);

    VcPipeline& pipeline_;

    void* ma_context_ = nullptr;
    void* ma_capture_ = nullptr;
    void* ma_output_ = nullptr;
    void* ma_monitor_ = nullptr;

    std::vector<AudioDeviceInfo> inputs_;
    std::vector<AudioDeviceInfo> outputs_;
    bool has_virtual_cable_ = false;
    std::string virtual_cable_name_;

    SpscRingBuffer in_ring_{192000};
    SpscRingBuffer out_ring_{192000};
    SpscRingBuffer mon_ring_{192000};

    std::atomic<bool> running_{false};
    std::atomic<bool> conversion_enabled_{true};
    std::atomic<bool> monitor_enabled_{false};
    std::atomic<float> monitor_volume_{0.75f};
    std::atomic<bool> prefill_ready_{false};
    float last_sample_primary_ = 0.0f;
    float last_sample_mon_ = 0.0f;

    std::thread worker_;
    mutable std::mutex settings_mutex_;
    VoiceSettings settings_;

    mutable std::mutex telemetry_mutex_;
    VisualTelemetry telemetry_;
    Radix2FFT vis_fft_{512};
    float peak_in_hold_ = -120.0f;
    float peak_out_hold_ = -120.0f;

    std::atomic<bool> recording_{false};
    std::mutex rec_mutex_;
    std::string rec_path_;
    std::vector<float> rec_buffer_;

    // 4-second voice test state
    std::atomic<int> test_state_{0};
    std::thread test_thread_;
    mutable std::mutex test_msg_mutex_;
    std::string test_msg_;
};

} // namespace mv
