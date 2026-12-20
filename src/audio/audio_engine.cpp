#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING
#define MA_NO_DECODING
#define MA_NO_FLAC
#define MA_NO_MP3
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#include "miniaudio.h"

#include "audio/audio_engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>

namespace mv {

static bool looks_like_virtual_cable(const std::string& name) {
    std::string low = name;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return (low.find("cable input") != std::string::npos) ||
           (low.find("vb-audio") != std::string::npos) ||
           (low.find("voicemeeter") != std::string::npos) ||
           (low.find("virtual audio") != std::string::npos) ||
           (low.find("hi-fi cable") != std::string::npos);
}

static void capture_cb(ma_device* dev, void*, const void* pInput, ma_uint32 frame_count) {
    auto* engine = static_cast<AudioEngine*>(dev->pUserData);
    if (engine && pInput) engine->on_capture(static_cast<const float*>(pInput), frame_count);
}

static void output_cb(ma_device* dev, void* pOutput, const void*, ma_uint32 frame_count) {
    auto* engine = static_cast<AudioEngine*>(dev->pUserData);
    if (engine && pOutput) engine->on_playback_primary(static_cast<float*>(pOutput), frame_count, dev->playback.channels);
}

static void monitor_cb(ma_device* dev, void* pOutput, const void*, ma_uint32 frame_count) {
    auto* engine = static_cast<AudioEngine*>(dev->pUserData);
    if (engine && pOutput) engine->on_playback_monitor(static_cast<float*>(pOutput), frame_count, dev->playback.channels);
}

AudioEngine::AudioEngine(VcPipeline& pipeline) : pipeline_(pipeline) {
    auto* ctx = new ma_context();
    if (ma_context_init(nullptr, 0, nullptr, ctx) == MA_SUCCESS) {
        ma_context_ = ctx;
        refresh_devices();
    } else {
        delete ctx;
    }
}

AudioEngine::~AudioEngine() {
    stop();
    stop_recording();
    if (test_thread_.joinable()) test_thread_.join();
    if (ma_context_) {
        auto* ctx = static_cast<ma_context*>(ma_context_);
        ma_context_uninit(ctx);
        delete ctx;
        ma_context_ = nullptr;
    }
}

void AudioEngine::refresh_devices() {
    inputs_.clear();
    outputs_.clear();
    has_virtual_cable_ = false;
    virtual_cable_name_.clear();

    if (!ma_context_) return;
    auto* ctx = static_cast<ma_context*>(ma_context_);
    ma_device_info* pPlay = nullptr;
    ma_uint32 playCount = 0;
    ma_device_info* pCap = nullptr;
    ma_uint32 capCount = 0;
    if (ma_context_get_devices(ctx, &pPlay, &playCount, &pCap, &capCount) != MA_SUCCESS) return;

    for (ma_uint32 i = 0; i < capCount; ++i) {
        AudioDeviceInfo d;
        d.name = pCap[i].name;
        d.index = static_cast<int>(i);
        d.is_default = (pCap[i].isDefault != 0);
        d.is_virtual_cable = looks_like_virtual_cable(d.name);
        inputs_.push_back(std::move(d));
    }
    for (ma_uint32 i = 0; i < playCount; ++i) {
        AudioDeviceInfo d;
        d.name = pPlay[i].name;
        d.index = static_cast<int>(i);
        d.is_default = (pPlay[i].isDefault != 0);
        d.is_virtual_cable = looks_like_virtual_cable(d.name);
        if (d.is_virtual_cable && !has_virtual_cable_) {
            has_virtual_cable_ = true;
            virtual_cable_name_ = d.name;
        }
        outputs_.push_back(std::move(d));
    }
}

void AudioEngine::update_settings(const VoiceSettings& settings, bool conversion_enabled, bool monitor_enabled, float monitor_volume) {
    {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        settings_ = settings;
    }
    conversion_enabled_.store(conversion_enabled);
    monitor_enabled_.store(monitor_enabled);
    monitor_volume_.store(std::clamp(monitor_volume, 0.0f, 1.5f));
}

bool AudioEngine::start(const AppConfig& cfg, std::string& err_out) {
    stop();
    if (!ma_context_) {
        err_out = "Аудиоконтекст WASAPI не инициализирован";
        return false;
    }
    update_settings(cfg.voice, cfg.conversion_enabled, cfg.monitor_enabled, cfg.monitor_volume);

    auto* ctx = static_cast<ma_context*>(ma_context_);
    ma_device_info* pPlay = nullptr;
    ma_uint32 playCount = 0;
    ma_device_info* pCap = nullptr;
    ma_uint32 capCount = 0;
    if (ma_context_get_devices(ctx, &pPlay, &playCount, &pCap, &capCount) != MA_SUCCESS) {
        err_out = "Не удалось получить список аудиоустройств";
        return false;
    }

    auto find_cap = [&](const std::string& name) -> const ma_device_id* {
        if (name.empty()) return nullptr;
        for (ma_uint32 i = 0; i < capCount; ++i) if (name == pCap[i].name) return &pCap[i].id;
        return nullptr;
    };
    auto find_play = [&](const std::string& name) -> const ma_device_id* {
        if (name.empty()) return nullptr;
        for (ma_uint32 i = 0; i < playCount; ++i) if (name == pPlay[i].name) return &pPlay[i].id;
        return nullptr;
    };

    in_ring_.clear();
    out_ring_.clear();
    mon_ring_.clear();
    prefill_ready_.store(false);
    last_sample_primary_ = 0.0f;
    last_sample_mon_ = 0.0f;
    pipeline_.reset_stream();

    ma_device_config cap_cfg = ma_device_config_init(ma_device_type_capture);
    cap_cfg.capture.format = ma_format_f32;
    cap_cfg.capture.channels = 1;
    cap_cfg.capture.pDeviceID = find_cap(cfg.input_device_name);
    cap_cfg.sampleRate = 48000;
    cap_cfg.periodSizeInFrames = 480;
    cap_cfg.dataCallback = capture_cb;
    cap_cfg.pUserData = this;

    auto* cap_dev = new ma_device();
    if (ma_device_init(ctx, &cap_cfg, cap_dev) != MA_SUCCESS) {
        delete cap_dev;
        err_out = "Не удалось открыть микрофон";
        return false;
    }
    ma_capture_ = cap_dev;

    ma_device_config out_cfg = ma_device_config_init(ma_device_type_playback);
    out_cfg.playback.format = ma_format_f32;
    out_cfg.playback.channels = 2;
    out_cfg.playback.pDeviceID = find_play(cfg.output_device_name);
    out_cfg.sampleRate = 48000;
    out_cfg.periodSizeInFrames = 480;
    out_cfg.dataCallback = output_cb;
    out_cfg.pUserData = this;

    auto* out_dev = new ma_device();
    if (ma_device_init(ctx, &out_cfg, out_dev) != MA_SUCCESS) {
        delete out_dev;
        stop();
        err_out = "Не удалось открыть основное устройство вывода";
        return false;
    }
    ma_output_ = out_dev;

    if (cfg.monitor_enabled && cfg.monitor_device_name != cfg.output_device_name) {
        ma_device_config mon_cfg = ma_device_config_init(ma_device_type_playback);
        mon_cfg.playback.format = ma_format_f32;
        mon_cfg.playback.channels = 2;
        mon_cfg.playback.pDeviceID = find_play(cfg.monitor_device_name);
        mon_cfg.sampleRate = 48000;
        mon_cfg.periodSizeInFrames = 480;
        mon_cfg.dataCallback = monitor_cb;
        mon_cfg.pUserData = this;

        auto* mon_dev = new ma_device();
        if (ma_device_init(ctx, &mon_cfg, mon_dev) == MA_SUCCESS) ma_monitor_ = mon_dev;
        else delete mon_dev;
    }

    running_.store(true);
    worker_ = std::thread(&AudioEngine::worker_loop, this);

    ma_device_start(static_cast<ma_device*>(ma_capture_));
    ma_device_start(static_cast<ma_device*>(ma_output_));
    if (ma_monitor_) ma_device_start(static_cast<ma_device*>(ma_monitor_));

    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    telemetry_.running = true;
    return true;
}

void AudioEngine::stop() {
    running_.store(false);
    if (worker_.joinable()) worker_.join();
    auto destroy = [](void*& ptr) {
        if (ptr) {
            auto* dev = static_cast<ma_device*>(ptr);
            ma_device_stop(dev);
            ma_device_uninit(dev);
            delete dev;
            ptr = nullptr;
        }
    };
    destroy(ma_monitor_);
    destroy(ma_output_);
    destroy(ma_capture_);

    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    telemetry_.running = false;
    telemetry_.vu_in_db = -120.0f;
    telemetry_.vu_out_db = -120.0f;
}

void AudioEngine::on_capture(const float* input, uint32_t frame_count) {
    if (!running_.load()) return;
    in_ring_.push(input, frame_count);
}

void AudioEngine::on_playback_primary(float* output, uint32_t frame_count, uint32_t channels) {
    if (channels == 0 || frame_count == 0) return;
    if (!prefill_ready_.load()) {
        std::memset(output, 0, frame_count * channels * sizeof(float));
        return;
    }
    float tmp[2048];
    uint32_t rem = frame_count;
    float* dst = output;
    while (rem > 0) {
        uint32_t n = std::min<uint32_t>(rem, 2048);
        size_t got = out_ring_.pop(tmp, n);
        for (size_t i = 0; i < got; ++i) {
            float v = tmp[i];
            last_sample_primary_ = v;
            for (uint32_t c = 0; c < channels; ++c) dst[i * channels + c] = v;
        }
        // Smooth exponential decay on underflow (eliminates hard pop/click glitches!)
        for (size_t i = got; i < n; ++i) {
            last_sample_primary_ *= 0.96f;
            float v = (std::fabs(last_sample_primary_) < 1e-5f) ? 0.0f : last_sample_primary_;
            for (uint32_t c = 0; c < channels; ++c) dst[i * channels + c] = v;
        }
        dst += n * channels;
        rem -= n;
    }
}

void AudioEngine::on_playback_monitor(float* output, uint32_t frame_count, uint32_t channels) {
    if (channels == 0 || frame_count == 0) return;
    if (!prefill_ready_.load()) {
        std::memset(output, 0, frame_count * channels * sizeof(float));
        return;
    }
    const float vol = monitor_enabled_.load() ? monitor_volume_.load() : 0.0f;
    float tmp[2048];
    uint32_t rem = frame_count;
    float* dst = output;
    while (rem > 0) {
        uint32_t n = std::min<uint32_t>(rem, 2048);
        size_t got = mon_ring_.pop(tmp, n);
        for (size_t i = 0; i < got; ++i) {
            float v = tmp[i] * vol;
            last_sample_mon_ = v;
            for (uint32_t c = 0; c < channels; ++c) dst[i * channels + c] = v;
        }
        for (size_t i = got; i < n; ++i) {
            last_sample_mon_ *= 0.96f;
            float v = (std::fabs(last_sample_mon_) < 1e-5f) ? 0.0f : last_sample_mon_;
            for (uint32_t c = 0; c < channels; ++c) dst[i * channels + c] = v;
        }
        dst += n * channels;
        rem -= n;
    }
}

void AudioEngine::worker_loop() {
    InputPreprocessor pre(48000);
    OutputPostprocessor post(48000);

    // Rolling 16 kHz denoised context buffer (no redundant full-context resampling!)
    std::vector<float> ctx_16k;
    std::vector<float> chunk_48k;
    std::vector<float> chunk_16k;
    std::vector<float> clean_16k;
    std::vector<float> chunk_out_48k;
    size_t queued_chunks = 0;
    constexpr size_t kRightPad16k = 16000 * 60 / 1000; // 60 ms right lookahead pad (exact 3 x 20 ms ContentVec frames)

    while (running_.load()) {
        VoiceSettings s;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            s = settings_;
        }

        // Snap chunk_ms and context_ms to exact 20 ms multiples matching ContentVec stride (320 samples @ 16 kHz)
        const int chunk_ms_aligned = ((std::clamp(s.chunk_ms, 160, 480) + 10) / 20) * 20;
        const int ctx_ms_aligned = ((std::clamp(s.context_ms, 320, 1600) + 10) / 20) * 20;
        s.chunk_ms = chunk_ms_aligned;
        s.context_ms = ctx_ms_aligned;
        const size_t chunk_len_48k = static_cast<size_t>(chunk_ms_aligned) * 48;
        const size_t chunk_len_16k = chunk_len_48k / 3;
        const size_t ctx_keep_16k = static_cast<size_t>(ctx_ms_aligned) * 16;
        const size_t total_16k = ctx_keep_16k + chunk_len_16k + kRightPad16k;
        if (ctx_16k.size() != total_16k) {
            ctx_16k.assign(total_16k, 0.0f);
        }

        if (in_ring_.available_read() < chunk_len_48k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            continue;
        }

        chunk_48k.resize(chunk_len_48k);
        in_ring_.pop(chunk_48k.data(), chunk_len_48k);

        // Keep input queue tight only when severely behind so we never slice silently mid-syllable
        size_t backlog = in_ring_.available_read();
        if (backlog > chunk_len_48k * 4) {
            std::vector<float> drop(backlog - chunk_len_48k);
            in_ring_.pop(drop.data(), drop.size());
            ctx_16k.assign(total_16k, 0.0f);
            pipeline_.reset_stream();
        }

        // Gentle input gain / rumble cut (let GTCRN handle noise cleanly!)
        VoiceSettings pre_s = s;
        pre_s.noise_gate_db = -80.0f;
        pre.process(chunk_48k.data(), chunk_len_48k, pre_s);

        // Resample ONLY the new chunk 48k -> 16k once
        resample_linear_cubic(chunk_48k.data(), chunk_len_48k, 48000, 16000, chunk_16k);

        // Run ultra-lightweight GTCRN neural denoiser on CPU
        float gtcrn_ms = 0.0f;
        std::string gerr;
        if (s.gtcrn_enabled && s.gtcrn_strength > 0.02f && pipeline_.has_gtcrn()) {
            if (!pipeline_.denoise_16k_stream(chunk_16k.data(), chunk_16k.size(), s.gtcrn_strength, clean_16k, gtcrn_ms, gerr)) {
                clean_16k = chunk_16k;
            }
        } else {
            clean_16k = chunk_16k;
        }

        // Shift rolling 16 kHz denoised context buffer and append latest chunk
        size_t shift = std::min(clean_16k.size(), ctx_16k.size());
        std::memmove(ctx_16k.data(), ctx_16k.data() + shift, (ctx_16k.size() - shift) * sizeof(float));
        std::memcpy(ctx_16k.data() + (ctx_16k.size() - shift), clean_16k.data(), shift * sizeof(float));

        chunk_out_48k.assign(chunk_len_48k, 0.0f);
        float infer_ms = 0.0f;
        bool skipped = false;
        std::string err;

        if (conversion_enabled_.load() && pipeline_.is_ready()) {
            pipeline_.process_chunk_16k(ctx_16k.data(), ctx_16k.size(), chunk_len_48k, kRightPad16k, s, chunk_out_48k.data(), infer_ms, skipped, err);
            if (!skipped) {
                post.process(chunk_out_48k.data(), chunk_48k.data(), chunk_len_48k, s);
            }
        } else {
            // Bypass: play denoised clean microphone!
            if (s.gtcrn_enabled && s.gtcrn_strength > 0.02f && pipeline_.has_gtcrn()) {
                std::vector<float> clean_48k;
                resample_linear_cubic(clean_16k.data(), clean_16k.size(), 16000, 48000, clean_48k);
                size_t copy_n = std::min(chunk_len_48k, clean_48k.size());
                std::memcpy(chunk_out_48k.data(), clean_48k.data(), copy_n * sizeof(float));
            } else {
                chunk_out_48k = chunk_48k;
            }
        }

        out_ring_.push(chunk_out_48k.data(), chunk_len_48k);
        if (ma_monitor_) mon_ring_.push(chunk_out_48k.data(), chunk_len_48k);

        // 1-chunk jitter prefill before opening playback gate
        if (++queued_chunks >= 1 && !prefill_ready_.load()) {
            prefill_ready_.store(true);
        }

        if (recording_.load()) {
            std::lock_guard<std::mutex> lock(rec_mutex_);
            rec_buffer_.insert(rec_buffer_.end(), chunk_out_48k.begin(), chunk_out_48k.end());
        }

        float lat_ms = static_cast<float>(s.chunk_ms) + gtcrn_ms + infer_ms;
        push_visual_data(chunk_48k.data(), chunk_out_48k.data(), chunk_len_48k, gtcrn_ms, infer_ms, lat_ms, skipped);
    }
}

void AudioEngine::start_voice_test(const AppConfig& cfg) {
    int cur = test_state_.load();
    if (cur == 1 || cur == 2 || cur == 3) return;
    if (test_thread_.joinable()) test_thread_.join();

    test_state_.store(1);
    {
        std::lock_guard<std::mutex> lock(test_msg_mutex_);
        test_msg_ = "Говорите 4 секунды...";
    }

    // Stop live stream temporarily to prevent feedback/device lock
    const bool was_running = is_running();
    if (was_running) stop();

    test_thread_ = std::thread([this, cfg]() {
        auto set_msg = [&](int st, const std::string& m) {
            test_state_.store(st);
            std::lock_guard<std::mutex> lock(test_msg_mutex_);
            test_msg_ = m;
        };

        if (!ma_context_) { set_msg(5, "WASAPI недоступен"); return; }
        auto* ctx = static_cast<ma_context*>(ma_context_);
        ma_device_info* pPlay = nullptr; ma_uint32 playCount = 0;
        ma_device_info* pCap = nullptr;  ma_uint32 capCount = 0;
        if (ma_context_get_devices(ctx, &pPlay, &playCount, &pCap, &capCount) != MA_SUCCESS) {
            set_msg(5, "Не удалось получить аудиоустройства");
            return;
        }

        auto find_id = [](ma_device_info* list, ma_uint32 cnt, const std::string& name) -> const ma_device_id* {
            if (name.empty()) return nullptr;
            for (ma_uint32 i = 0; i < cnt; ++i) if (name == list[i].name) return &list[i].id;
            return nullptr;
        };

        // 1. Record 4 seconds @ 48 kHz mono
        struct RecCtx { std::vector<float> buf; size_t max_len; } rctx;
        rctx.max_len = 48000 * 4;
        rctx.buf.reserve(rctx.max_len);

        ma_device_config cap_cfg = ma_device_config_init(ma_device_type_capture);
        cap_cfg.capture.format = ma_format_f32;
        cap_cfg.capture.channels = 1;
        cap_cfg.capture.pDeviceID = find_id(pCap, capCount, cfg.input_device_name);
        cap_cfg.sampleRate = 48000;
        cap_cfg.pUserData = &rctx;
        cap_cfg.dataCallback = [](ma_device* d, void*, const void* in, ma_uint32 frames) {
            auto* c = static_cast<RecCtx*>(d->pUserData);
            if (!in || c->buf.size() >= c->max_len) return;
            size_t take = std::min<size_t>(frames, c->max_len - c->buf.size());
            const float* s = static_cast<const float*>(in);
            c->buf.insert(c->buf.end(), s, s + take);
        };

        ma_device cap_dev{};
        if (ma_device_init(ctx, &cap_cfg, &cap_dev) != MA_SUCCESS) {
            set_msg(5, "Не удалось открыть микрофон");
            return;
        }
        ma_device_start(&cap_dev);
        for (int i = 0; i < 40 && rctx.buf.size() < rctx.max_len; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(110));
        }
        ma_device_stop(&cap_dev);
        ma_device_uninit(&cap_dev);

        if (rctx.buf.size() < 8000) {
            set_msg(5, "Микрофон не передал сигнал");
            return;
        }

        // 2. Convert with full GTCRN + RVC v2 + Formant + DSP
        set_msg(2, "Обработка (GTCRN + RVC v2)...");
        std::vector<float> conv;
        int conv_sr = 40000;
        float ms = 0.0f;
        std::string err;
        if (!pipeline_.convert_buffer(rctx.buf.data(), rctx.buf.size(), 48000, cfg.voice, conv, conv_sr, ms, err)) {
            set_msg(5, "Ошибка: " + err);
            return;
        }

        // 3. Play back cleanly to headphones/speakers (prefer monitor device, else default playback!)
        set_msg(3, "Воспроизведение результата...");
        struct PlayCtx { const float* data; size_t len; size_t pos; } pctx{conv.data(), conv.size(), 0};
        ma_device_config play_cfg = ma_device_config_init(ma_device_type_playback);
        play_cfg.playback.format = ma_format_f32;
        play_cfg.playback.channels = 2;
        play_cfg.playback.pDeviceID = !cfg.monitor_device_name.empty() ? find_id(pPlay, playCount, cfg.monitor_device_name) : nullptr;
        play_cfg.sampleRate = static_cast<ma_uint32>(conv_sr);
        play_cfg.pUserData = &pctx;
        play_cfg.dataCallback = [](ma_device* d, void* out, const void*, ma_uint32 frames) {
            auto* c = static_cast<PlayCtx*>(d->pUserData);
            float* dst = static_cast<float*>(out);
            for (ma_uint32 i = 0; i < frames; ++i) {
                float v = (c->pos < c->len) ? c->data[c->pos++] : 0.0f;
                dst[i * 2 + 0] = v;
                dst[i * 2 + 1] = v;
            }
        };

        ma_device play_dev{};
        if (ma_device_init(ctx, &play_cfg, &play_dev) != MA_SUCCESS) {
            set_msg(5, "Не удалось открыть наушники/динамики");
            return;
        }
        ma_device_start(&play_dev);
        while (pctx.pos < pctx.len) {
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        ma_device_stop(&play_dev);
        ma_device_uninit(&play_dev);

        char done[96];
        std::snprintf(done, sizeof(done), "Готово (обработка за %.0f мс)", ms);
        set_msg(4, done);
    });
}

void AudioEngine::start_pitch_calibration(const AppConfig& cfg, std::function<void(float)> on_done) {
    int cur = test_state_.load();
    if (cur == 1 || cur == 2 || cur == 3) return;
    if (test_thread_.joinable()) test_thread_.join();

    test_state_.store(1);
    {
        std::lock_guard<std::mutex> lock(test_msg_mutex_);
        test_msg_ = "Говорите спокойно 3 сек (калибровка)...";
    }
    if (is_running()) stop();

    test_thread_ = std::thread([this, cfg, on_done]() {
        auto set_msg = [&](int st, const std::string& m) {
            test_state_.store(st);
            std::lock_guard<std::mutex> lock(test_msg_mutex_);
            test_msg_ = m;
        };
        if (!ma_context_) { set_msg(5, "WASAPI недоступен"); if (on_done) on_done(0.0f); return; }
        auto* ctx = static_cast<ma_context*>(ma_context_);
        ma_device_info* pPlay = nullptr; ma_uint32 playCount = 0;
        ma_device_info* pCap = nullptr;  ma_uint32 capCount = 0;
        if (ma_context_get_devices(ctx, &pPlay, &playCount, &pCap, &capCount) != MA_SUCCESS) {
            set_msg(5, "Не удалось получить аудиоустройства");
            if (on_done) on_done(0.0f);
            return;
        }
        const ma_device_id* cap_id = nullptr;
        if (!cfg.input_device_name.empty()) {
            for (ma_uint32 i = 0; i < capCount; ++i) {
                if (cfg.input_device_name == pCap[i].name) { cap_id = &pCap[i].id; break; }
            }
        }
        struct RecCtx { std::vector<float> buf; size_t max_len; } rctx;
        rctx.max_len = 48000 * 3;
        rctx.buf.reserve(rctx.max_len);

        ma_device_config cap_cfg = ma_device_config_init(ma_device_type_capture);
        cap_cfg.capture.format = ma_format_f32;
        cap_cfg.capture.channels = 1;
        cap_cfg.capture.pDeviceID = cap_id;
        cap_cfg.sampleRate = 48000;
        cap_cfg.pUserData = &rctx;
        cap_cfg.dataCallback = [](ma_device* d, void*, const void* in, ma_uint32 frames) {
            auto* c = static_cast<RecCtx*>(d->pUserData);
            if (!in || c->buf.size() >= c->max_len) return;
            size_t take = std::min<size_t>(frames, c->max_len - c->buf.size());
            const float* s = static_cast<const float*>(in);
            c->buf.insert(c->buf.end(), s, s + take);
        };
        ma_device cap_dev{};
        if (ma_device_init(ctx, &cap_cfg, &cap_dev) != MA_SUCCESS) {
            set_msg(5, "Не удалось открыть микрофон");
            if (on_done) on_done(0.0f);
            return;
        }
        ma_device_start(&cap_dev);
        for (int i = 0; i < 32 && rctx.buf.size() < rctx.max_len; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(105));
        }
        ma_device_stop(&cap_dev);
        ma_device_uninit(&cap_dev);

        if (rctx.buf.size() < 8000) {
            set_msg(5, "Микрофон не передал сигнал");
            if (on_done) on_done(0.0f);
            return;
        }
        set_msg(2, "Измерение базового тона...");
        std::vector<float> a16;
        resample_linear_cubic(rctx.buf.data(), rctx.buf.size(), 48000, 16000, a16);
        float f0 = pipeline_.measure_median_f0_16k(a16.data(), a16.size());
        if (f0 <= 10.0f) {
            set_msg(5, "Речь не распознана — попробуйте громче");
            if (on_done) on_done(0.0f);
            return;
        }
        char msg[96];
        std::snprintf(msg, sizeof(msg), "Откалибровано: ваша база %.0f Гц", f0);
        set_msg(4, msg);
        if (on_done) on_done(f0);
    });
}

std::string AudioEngine::test_message() const {
    std::lock_guard<std::mutex> lock(test_msg_mutex_);
    return test_msg_;
}

void AudioEngine::push_visual_data(const float* in_chunk, const float* out_chunk, size_t n, float gtcrn_ms, float infer_ms, float lat_ms, bool skipped) {
    if (n == 0) return;
    float in_sq = 0.0f, out_sq = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        in_sq += in_chunk[i] * in_chunk[i];
        out_sq += out_chunk[i] * out_chunk[i];
    }
    float in_db = lin_to_db(std::sqrt(in_sq / static_cast<float>(n)));
    float out_db = lin_to_db(std::sqrt(out_sq / static_cast<float>(n)));

    float fft_in[512]{};
    size_t copy_n = std::min<size_t>(n, 512);
    size_t start = n - copy_n;
    for (size_t i = 0; i < copy_n; ++i) {
        float w = 0.5f - 0.5f * std::cos(2.0f * 3.14159265f * i / static_cast<float>(std::max<size_t>(1, copy_n - 1)));
        fft_in[i] = out_chunk[start + i] * w;
    }
    float mag[257]{};
    vis_fft_.magnitude_rfft(fft_in, mag, 1e-8f);

    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    for (size_t i = 0; i < VisualTelemetry::kWavePoints; ++i) {
        size_t idx = (i * n) / VisualTelemetry::kWavePoints;
        telemetry_.wave_in[i] = in_chunk[idx];
        telemetry_.wave_out[i] = out_chunk[idx];
    }
    for (size_t b = 0; b < VisualTelemetry::kSpecBars; ++b) {
        float f0 = 80.0f * std::pow(125.0f, static_cast<float>(b) / VisualTelemetry::kSpecBars);
        float f1 = 80.0f * std::pow(125.0f, static_cast<float>(b + 1) / VisualTelemetry::kSpecBars);
        int k0 = std::clamp(static_cast<int>(f0 * 512.0f / 48000.0f), 1, 255);
        int k1 = std::clamp(static_cast<int>(std::ceil(f1 * 512.0f / 48000.0f)), k0 + 1, 256);
        float sum = 0.0f;
        for (int k = k0; k < k1; ++k) sum = std::max(sum, mag[k]);
        float db = lin_to_db(sum / 64.0f);
        float norm = std::clamp((db + 65.0f) / 60.0f, 0.0f, 1.0f);
        telemetry_.spec_out[b] = telemetry_.spec_out[b] * 0.58f + norm * 0.42f;
    }

    telemetry_.vu_in_db = telemetry_.vu_in_db * 0.45f + in_db * 0.55f;
    telemetry_.vu_out_db = telemetry_.vu_out_db * 0.45f + out_db * 0.55f;
    peak_in_hold_ = std::max(in_db, peak_in_hold_ - 0.8f);
    peak_out_hold_ = std::max(out_db, peak_out_hold_ - 0.8f);
    telemetry_.peak_in_db = peak_in_hold_;
    telemetry_.peak_out_db = peak_out_hold_;
    telemetry_.gtcrn_ms = gtcrn_ms;
    telemetry_.inference_ms = infer_ms;
    telemetry_.latency_ms = lat_ms;
    telemetry_.silence_skipped = skipped;
    telemetry_.recording = recording_.load();
    telemetry_.test_state = test_state_.load();
}

bool AudioEngine::start_recording(const std::string& wav_path, std::string& err_out) {
    if (wav_path.empty()) { err_out = "Не указан путь для записи WAV"; return false; }
    std::lock_guard<std::mutex> lock(rec_mutex_);
    rec_path_ = wav_path;
    rec_buffer_.clear();
    rec_buffer_.reserve(48000 * 30);
    recording_.store(true);
    return true;
}

void AudioEngine::stop_recording() {
    if (!recording_.exchange(false)) return;
    std::vector<float> snap;
    std::string path;
    {
        std::lock_guard<std::mutex> lock(rec_mutex_);
        snap.swap(rec_buffer_);
        path = rec_path_;
    }
    if (!snap.empty() && !path.empty()) {
        std::string err;
        write_wav_mono_16(path, snap.data(), snap.size(), 48000, err);
    }
}

VisualTelemetry AudioEngine::get_telemetry() const {
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    VisualTelemetry copy = telemetry_;
    copy.test_state = test_state_.load();
    return copy;
}

} // namespace mv
