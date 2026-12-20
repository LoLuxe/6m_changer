#include "ai/vc_pipeline.h"
#include "audio/audio_engine.h"
#include "config/app_config.h"
#include "net/github_updater.h"
#include "ui/webview_host.h"

#include "json.hpp"

#include <windows.h>
#include <windowsx.h>
#include <dwmapi.h>
#include <commdlg.h>
#include <shellapi.h>
#include <objbase.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <chrono>

namespace fs = std::filesystem;

using json = nlohmann::json;

#ifndef DWMWA_USE_IMMERSIVE_DARK_MODE
#define DWMWA_USE_IMMERSIVE_DARK_MODE 20
#endif
#ifndef DWMWA_WINDOW_CORNER_PREFERENCE
#define DWMWA_WINDOW_CORNER_PREFERENCE 33
#endif
#ifndef DWMWCP_ROUND
#define DWMWCP_ROUND 2
#endif

static constexpr UINT WM_TRAYICON = WM_APP + 42;
static constexpr UINT WM_PUSH_STATE = WM_APP + 43;
static constexpr UINT_PTR TIMER_TELEMETRY = 1;
static constexpr UINT_PTR TIMER_SCREENSHOT = 2;

static constexpr UINT ID_TRAY_SHOW = 1001;
static constexpr UINT ID_TRAY_TOGGLE = 1002;
static constexpr UINT ID_TRAY_VOICE1 = 1003;
static constexpr UINT ID_TRAY_VOICE2 = 1004;
static constexpr UINT ID_TRAY_VOICE3 = 1006;
static constexpr UINT ID_TRAY_VOICE4 = 1007;
static constexpr UINT ID_TRAY_VOICE5 = 1008;
static constexpr UINT ID_TRAY_EXIT = 1005;

struct AppState {
    HWND hwnd = nullptr;
    HINSTANCE hinst = nullptr;
    std::string exe_dir;
    std::string config_path;
    std::string voices_dir;
    std::string presets_dir;

    mv::AppConfig cfg;
    mv::VcPipeline pipeline;
    mv::AudioEngine audio{pipeline};
    mv::WebViewHost webview;

    std::vector<mv::VoiceProfile> voices;
    std::vector<mv::Preset> presets;

    std::mutex mu;
    std::string status_text = "Загрузка моделей...";
    std::string error_text;
    std::string wav_in;
    std::string wav_out;
    std::string wav_status;
    std::string rec_status;

    // Updater & remote voice catalog state
    bool update_checking = false;
    bool update_available = false;
    bool update_downloading = false;
    std::string update_status;
    mv::ReleaseManifest manifest;
    std::string dl_voice_id;
    double dl_pct = 0.0;
    double dl_mbps = 0.0;
    std::string dl_msg;

    // Seed-VC v2 download & status
    bool seed_dl_active = false;
    double seed_dl_pct = 0.0;
    double seed_dl_mbps = 0.0;
    std::string seed_dl_msg;

    std::atomic<bool> loading_models{false};
    std::atomic<bool> converting_wav{false};
    std::atomic<bool> net_busy{false};
    std::atomic<bool> cancel_dl{false};
    std::thread load_thread;
    std::thread wav_thread;
    std::thread net_thread;

    bool preview_mode = false;
    bool smoke_ui = false;
    std::string screenshot_path;
    float dpi = 1.0f;

    ~AppState() {
        cancel_dl.store(true);
        audio.stop();
        if (load_thread.joinable()) load_thread.join();
        if (wav_thread.joinable()) wav_thread.join();
        if (net_thread.joinable()) net_thread.join();
        mv::save_app_config(config_path, cfg);
    }
};

static AppState* g_app = nullptr;
static NOTIFYICONDATAW g_nid{};
static bool g_tray_added = false;

static void add_tray_icon(HWND hwnd) {
    if (g_tray_added) return;
    g_nid = {};
    g_nid.cbSize = sizeof(g_nid);
    g_nid.hWnd = hwnd;
    g_nid.uID = 1;
    g_nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
    g_nid.uCallbackMessage = WM_TRAYICON;
    HICON ic = g_app && g_app->hinst ? LoadIconW(g_app->hinst, MAKEINTRESOURCEW(101)) : nullptr;
    g_nid.hIcon = ic ? ic : LoadIconW(nullptr, IDI_APPLICATION);
    wcscpy_s(g_nid.szTip, L"6m changer — AI Voice Changer");
    Shell_NotifyIconW(NIM_ADD, &g_nid);
    g_tray_added = true;
}

static void remove_tray_icon() {
    if (g_tray_added) {
        Shell_NotifyIconW(NIM_DELETE, &g_nid);
        g_tray_added = false;
    }
}

static void compute_target_size(bool compact, float dpi, int& out_w, int& out_h) {
    RECT work{};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    int wa_w = std::max(800, static_cast<int>(work.right - work.left));
    int wa_h = std::max(600, static_cast<int>(work.bottom - work.top));
    if (compact) {
        out_w = static_cast<int>(std::round(400.0f * dpi));
        out_h = static_cast<int>(std::round(225.0f * dpi));
    } else {
        out_w = std::min(static_cast<int>(std::round(1300.0f * dpi)), static_cast<int>(wa_w * 0.94f));
        out_h = std::min(static_cast<int>(std::round(845.0f * dpi)), static_cast<int>(wa_h * 0.93f));
    }
}

static void apply_auto_pitch_for_voice(const std::string& voice_id) {
    if (!g_app || !g_app->cfg.auto_pitch_per_voice || g_app->cfg.user_base_f0_hz < 60.0f) return;
    for (const auto& v : g_app->voices) {
        if (v.id == voice_id && v.target_f0_hz > 100.0f) {
            float semi = 12.0f * std::log2(v.target_f0_hz / g_app->cfg.user_base_f0_hz);
            semi = std::round(semi * 2.0f) * 0.5f;
            g_app->cfg.voice.pitch_semitones = std::clamp(semi, 0.0f, 18.0f);
            g_app->audio.update_settings(g_app->cfg.voice, g_app->cfg.conversion_enabled, g_app->cfg.monitor_enabled, g_app->cfg.monitor_volume);
            break;
        }
    }
}

static std::string resolve_seed_ref_path(const std::string& voice_id) {
    if (!g_app) return {};
    std::error_code ec;
    if (!g_app->cfg.voice.seed_custom_ref_wav.empty() &&
        fs::exists(fs::path(mv::wide_from_utf8(g_app->cfg.voice.seed_custom_ref_wav)), ec)) {
        return g_app->cfg.voice.seed_custom_ref_wav;
    }
    if (!voice_id.empty()) {
        std::string p = g_app->exe_dir + "\\seed_refs\\" + voice_id + ".wav";
        if (fs::exists(fs::path(mv::wide_from_utf8(p)), ec)) return p;
    }
    // Fallback to first bundled ref
    std::string refs_dir = g_app->exe_dir + "\\seed_refs";
    if (fs::exists(fs::path(mv::wide_from_utf8(refs_dir)), ec)) {
        for (const auto& e : fs::directory_iterator(fs::path(mv::wide_from_utf8(refs_dir)), ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == L".wav") {
                return mv::utf8_from_wide(e.path().wstring());
            }
        }
    }
    return {};
}

static std::string seed_ref_display_name() {
    if (!g_app) return {};
    if (!g_app->cfg.voice.seed_custom_ref_wav.empty()) {
        return mv::utf8_from_wide(fs::path(mv::wide_from_utf8(g_app->cfg.voice.seed_custom_ref_wav)).filename().wstring());
    }
    for (const auto& v : g_app->voices) {
        if (v.id == g_app->cfg.active_voice_id) return v.name;
    }
    return g_app->cfg.active_voice_id;
}

static void start_seed_vc_load(bool reload_models) {
    if (!g_app || g_app->loading_models.exchange(true)) return;
    if (g_app->load_thread.joinable()) g_app->load_thread.join();

    const std::string seed_dir = g_app->exe_dir + "\\models\\seed_vc";
    if (!mv::SeedVcEngine::is_installed(seed_dir)) {
        std::lock_guard<std::mutex> lock(g_app->mu);
        g_app->status_text = "Seed-VC v2 не скачан";
        g_app->loading_models.store(false);
        PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
        return;
    }

    auto backend = g_app->cfg.backend;
    int gpu_idx = g_app->cfg.gpu_adapter_index;
    std::string ref_wav = resolve_seed_ref_path(g_app->cfg.active_voice_id);
    float ref_sec = g_app->cfg.voice.seed_ref_sec;

    {
        std::lock_guard<std::mutex> lock(g_app->mu);
        g_app->error_text.clear();
        g_app->status_text = reload_models ? "Загрузка Seed-VC v2 (DiT)..." : "Обновление эталона Seed-VC...";
    }
    PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);

    g_app->load_thread = std::thread([seed_dir, reload_models, backend, gpu_idx, ref_wav, ref_sec]() {
        std::string err;
        if (!g_app->pipeline.runtime().is_ready() && !g_app->pipeline.init_runtime(err)) {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->error_text = err; g_app->status_text = "Ошибка ONNX Runtime";
            g_app->loading_models.store(false);
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
            return;
        }
        if ((reload_models || !g_app->pipeline.has_seed_vc()) &&
            !g_app->pipeline.load_seed_vc(seed_dir, backend, gpu_idx, err)) {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->error_text = err; g_app->status_text = "Ошибка загрузки Seed-VC v2";
            g_app->loading_models.store(false);
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
            return;
        }
        if (!ref_wav.empty() && !g_app->pipeline.load_seed_reference(ref_wav, ref_sec, err)) {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->error_text = err; g_app->status_text = "Ошибка эталона Seed-VC";
            g_app->loading_models.store(false);
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->status_text = "Seed-VC v2 • " + g_app->pipeline.seed_backend_desc();
        }
        g_app->loading_models.store(false);
        PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
    });
}

static void push_state_json() {
    if (!g_app || !g_app->webview.is_ready()) return;
    json j_voices = json::array();
    for (const auto& v : g_app->voices) {
        j_voices.push_back({
            {"id", v.id}, {"name", v.name}, {"description", v.description},
            {"sampleRate", v.sample_rate}, {"targetF0", v.target_f0_hz},
            {"avatar", v.avatar}, {"installed", true}
        });
    }
    json j_remote = json::array();
    json j_upd;
    json j_seed_dl;
    std::string st, err, wi, wo, ws, rs, dl_vid, dl_msg;
    double dl_pct = 0.0, dl_mbps = 0.0;
    {
        std::lock_guard<std::mutex> lock(g_app->mu);
        st = g_app->status_text;
        err = g_app->error_text;
        wi = g_app->wav_in;
        wo = g_app->wav_out;
        ws = g_app->wav_status;
        rs = g_app->rec_status;
        dl_vid = g_app->dl_voice_id;
        dl_pct = g_app->dl_pct;
        dl_mbps = g_app->dl_mbps;
        dl_msg = g_app->dl_msg;
        j_seed_dl = {
            {"active", g_app->seed_dl_active},
            {"pct", g_app->seed_dl_pct},
            {"mbps", g_app->seed_dl_mbps},
            {"msg", g_app->seed_dl_msg}
        };
        j_upd = {
            {"checking", g_app->update_checking},
            {"available", g_app->update_available},
            {"downloading", g_app->update_downloading},
            {"latestVersion", g_app->manifest.version},
            {"changelog", g_app->manifest.changelog},
            {"status", g_app->update_status}
        };
        for (const auto& rv : g_app->manifest.voices) {
            bool inst = false;
            for (const auto& lv : g_app->voices) if (lv.id == rv.id) { inst = true; break; }
            if (!inst) {
                j_remote.push_back({
                    {"id", rv.id}, {"name", rv.name}, {"description", rv.description},
                    {"sampleRate", rv.sample_rate}, {"targetF0", rv.target_f0_hz},
                    {"avatar", rv.avatar}, {"sizeMb", rv.asset.size / (1024.0 * 1024.0)},
                    {"installed", false}
                });
            }
        }
    }
    json j_presets = json::array();
    for (const auto& p : g_app->presets) {
        j_presets.push_back({{"filename", p.filename}, {"name", p.name}, {"description", p.description}});
    }
    json j_in = json::array();
    for (const auto& d : g_app->audio.input_devices()) {
        j_in.push_back({{"name", d.name}, {"virtual", d.is_virtual_cable}});
    }
    json j_out = json::array();
    for (const auto& d : g_app->audio.output_devices()) {
        j_out.push_back({{"name", d.name}, {"virtual", d.is_virtual_cable}});
    }
    json j_gpus = json::array();
    for (const auto& g : g_app->pipeline.runtime().adapters()) {
        j_gpus.push_back({{"index", g.dxgi_index}, {"name", g.name}, {"vramGb", g.vram_bytes / (1024.0 * 1024.0 * 1024.0)}});
    }

    const auto& v = g_app->cfg.voice;
    json msg{
        {"kind", "state"},
        {"data", {
            {"appName", mv::kAppName},
            {"appVersion", mv::kAppVersion},
            {"githubRepo", mv::kGithubRepo},
            {"voice", {
                {"engine", static_cast<int>(v.engine)},
                {"pitch_semitones", v.pitch_semitones},
                {"formant_shift", v.formant_shift},
                {"index_rate", v.index_rate},
                {"protect", v.protect},
                {"rms_mix_rate", v.rms_mix_rate},
                {"f0_filter_radius", v.f0_filter_radius},
                {"warm_mic_filter", v.warm_mic_filter},
                {"pitch_method", static_cast<int>(v.pitch_method)},
                {"seed_steps", v.seed_steps},
                {"seed_cfg_sim", v.seed_cfg_sim},
                {"seed_cfg_intel", v.seed_cfg_intel},
                {"seed_ref_sec", v.seed_ref_sec},
                {"seed_custom_ref_wav", v.seed_custom_ref_wav},
                {"chunk_ms", v.chunk_ms},
                {"context_ms", v.context_ms},
                {"crossfade_ms", v.crossfade_ms},
                {"gtcrn_enabled", v.gtcrn_enabled},
                {"gtcrn_strength", v.gtcrn_strength},
                {"input_gain_db", v.input_gain_db},
                {"noise_gate_db", v.noise_gate_db},
                {"noise_suppress", v.noise_suppress},
                {"output_gain_db", v.output_gain_db},
                {"eq_low_db", v.eq_low_db},
                {"eq_mid_db", v.eq_mid_db},
                {"eq_air_db", v.eq_air_db},
                {"deesser", v.deesser},
                {"compressor", v.compressor},
                {"limiter", v.limiter},
                {"dry_wet", v.dry_wet},
            }},
            {"seedInstalled", mv::SeedVcEngine::is_installed(g_app->exe_dir + "\\models\\seed_vc")},
            {"seedLoaded", g_app->pipeline.seed_vc_ready()},
            {"seedBackend", g_app->pipeline.seed_backend_desc()},
            {"seedRefName", seed_ref_display_name()},
            {"seedDlState", j_seed_dl},
            {"voices", j_voices},
            {"remoteVoices", j_remote},
            {"updateInfo", j_upd},
            {"dlState", {{"voiceId", dl_vid}, {"pct", dl_pct}, {"mbps", dl_mbps}, {"msg", dl_msg}}},
            {"userBaseF0", g_app->cfg.user_base_f0_hz},
            {"autoPitchPerVoice", g_app->cfg.auto_pitch_per_voice},
            {"presets", j_presets},
            {"inputs", j_in},
            {"outputs", j_out},
            {"gpus", j_gpus},
            {"activeVoiceId", g_app->cfg.active_voice_id},
            {"conversionEnabled", g_app->cfg.conversion_enabled},
            {"streaming", g_app->preview_mode ? true : g_app->audio.is_running()},
            {"inputDevice", g_app->cfg.input_device_name},
            {"outputDevice", g_app->cfg.output_device_name},
            {"monitorDevice", g_app->cfg.monitor_device_name},
            {"monitorEnabled", g_app->cfg.monitor_enabled},
            {"monitorVolume", g_app->cfg.monitor_volume},
            {"backend", static_cast<int>(g_app->cfg.backend)},
            {"gpuIndex", g_app->cfg.gpu_adapter_index},
            {"hasVirtualCable", g_app->audio.has_virtual_cable()},
            {"virtualCableName", g_app->audio.detected_virtual_cable_name()},
            {"hasFcpe", g_app->preview_mode ? true : g_app->pipeline.has_fcpe()},
            {"hasRmvpe", g_app->pipeline.has_rmvpe()},
            {"compact", g_app->cfg.compact_mode},
            {"maximized", IsZoomed(g_app->hwnd) != FALSE},
            {"recording", g_app->audio.is_recording()},
            {"statusText", st},
            {"errorText", err},
            {"wavIn", wi},
            {"wavOut", wo},
            {"wavStatus", ws},
            {"recStatus", rs},
            {"testMsg", g_app->audio.test_message().empty() ? "«Тест 4с» — проверка голоса" : g_app->audio.test_message()},
        }}
    };
    g_app->webview.post_json(msg.dump());
}

static void push_telemetry_json() {
    if (!g_app || !g_app->webview.is_ready()) return;
    mv::VisualTelemetry tel = g_app->audio.get_telemetry();
    if (g_app->preview_mode) {
        for (size_t i = 0; i < mv::VisualTelemetry::kWavePoints; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(mv::VisualTelemetry::kWavePoints - 1);
            float env = std::sin(t * 3.14159265f);
            env = env * env * (0.45f + 0.55f * std::sin(t * 17.0f) * std::sin(t * 17.0f));
            tel.wave_in[i] = env * 0.40f * std::sin(t * 38.0f);
            tel.wave_out[i] = env * 0.66f * (0.72f * std::sin(t * 76.0f + 0.3f) + 0.28f * std::sin(t * 152.0f));
        }
        for (size_t b = 0; b < mv::VisualTelemetry::kSpecBars; ++b) {
            float x = static_cast<float>(b) / static_cast<float>(mv::VisualTelemetry::kSpecBars - 1);
            float p1 = std::exp(-std::pow((x - 0.22f) / 0.14f, 2.0f));
            float p2 = 0.72f * std::exp(-std::pow((x - 0.50f) / 0.18f, 2.0f));
            float p3 = 0.42f * std::exp(-std::pow((x - 0.78f) / 0.16f, 2.0f));
            tel.spec_out[b] = std::clamp(0.08f + p1 * 0.78f + p2 * 0.58f + p3 * 0.40f, 0.0f, 1.0f);
        }
        tel.vu_in_db = -18.0f;
        tel.vu_out_db = -13.0f;
        tel.gtcrn_ms = 2.1f;
        tel.inference_ms = 112.4f;
        tel.latency_ms = 354.0f;
    }

    mv::StageTimings tm = g_app->pipeline.last_timings();
    if (g_app->preview_mode) {
        tm = {41.2f, 1.8f, 11.4f, 58.0f};
    }

    json wi = json::array();
    json wo = json::array();
    for (size_t i = 0; i < mv::VisualTelemetry::kWavePoints; i += 2) {
        wi.push_back(tel.wave_in[i]);
        wo.push_back(tel.wave_out[i]);
    }
    json sp = json::array();
    for (size_t b = 0; b < mv::VisualTelemetry::kSpecBars; ++b) sp.push_back(tel.spec_out[b]);

    std::string tm_msg = g_app->audio.test_message();
    json msg{
        {"kind", "telemetry"},
        {"data", {
            {"waveIn", wi}, {"waveOut", wo}, {"spec", sp},
            {"vuIn", tel.vu_in_db}, {"vuOut", tel.vu_out_db},
            {"gtcrn", tel.gtcrn_ms}, {"inf", tel.inference_ms}, {"lat", tel.latency_ms},
            {"cvMs", tm.cv_ms}, {"idxMs", tm.idx_ms}, {"f0Ms", tm.f0_ms}, {"genMs", tm.gen_ms},
            {"testState", tel.test_state},
            {"testMsg", tm_msg.empty() ? "Запишет 4 сек и сразу проиграет" : tm_msg},
        }}
    };
    g_app->webview.post_json(msg.dump());
}

static void start_model_load(const std::string& voice_id, bool reload_base) {
    if (!g_app || g_app->loading_models.exchange(true)) return;
    if (g_app->load_thread.joinable()) g_app->load_thread.join();

    mv::VoiceProfile target;
    bool found = false;
    for (const auto& v : g_app->voices) if (v.id == voice_id) { target = v; found = true; break; }
    if (!found && !g_app->voices.empty()) { target = g_app->voices[0]; found = true; }

    auto backend = g_app->cfg.backend;
    int gpu_idx = g_app->cfg.gpu_adapter_index;
    std::string base_dir = g_app->exe_dir + "\\models\\base";

    {
        std::lock_guard<std::mutex> lock(g_app->mu);
        g_app->error_text.clear();
        g_app->status_text = reload_base ? "Загрузка нейросетей..." : ("Загрузка: " + target.name + "...");
    }
    PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);

    g_app->load_thread = std::thread([target, found, reload_base, backend, gpu_idx, base_dir]() {
        std::string err;
        if (!g_app->pipeline.runtime().is_ready() && !g_app->pipeline.init_runtime(err)) {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->error_text = err; g_app->status_text = "Ошибка ONNX Runtime";
            g_app->loading_models.store(false);
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
            return;
        }
        if (reload_base && !g_app->pipeline.load_base_models(base_dir, backend, gpu_idx, err)) {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->error_text = err; g_app->status_text = "Ошибка базовых моделей";
            g_app->loading_models.store(false);
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
            return;
        }
        if (found) {
            {
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->status_text = "Загрузка: " + target.name + "...";
            }
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
            if (!g_app->pipeline.load_voice(target, backend, gpu_idx, err)) {
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->error_text = err; g_app->status_text = "Ошибка загрузки голоса";
                g_app->loading_models.store(false);
                PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
                return;
            }
        }

        // Only auto-start live audio stream if a virtual cable is selected (prevents laptop speaker feedback howl!)
        if (!g_app->cfg.output_device_name.empty() && g_app->audio.has_virtual_cable() && !g_app->audio.is_running()) {
            std::string aerr;
            if (!g_app->audio.start(g_app->cfg, aerr)) {
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->error_text = aerr;
            }
        }

        {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->status_text = g_app->pipeline.active_backend() + (g_app->pipeline.has_gtcrn() ? " • GTCRN" : "");
        }
        g_app->loading_models.store(false);
        PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
    });
}

static std::string pick_file(HWND hwnd, bool save, const wchar_t* filter, const wchar_t* ext) {
    wchar_t buf[MAX_PATH * 2]{};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hwnd;
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(buf));
    ofn.lpstrDefExt = ext;
    ofn.Flags = OFN_NOCHANGEDIR | (save ? OFN_OVERWRITEPROMPT : (OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST));
    BOOL ok = save ? GetSaveFileNameW(&ofn) : GetOpenFileNameW(&ofn);
    return ok ? mv::utf8_from_wide(buf) : std::string();
}

static void handle_js_message(const std::string& raw_json) {
    if (!g_app) return;
    json j;
    try {
        j = json::parse(raw_json);
        if (j.is_string()) j = json::parse(j.get<std::string>());
    } catch (...) { return; }
    if (!j.is_object()) return;
    std::string type = j.value("type", "");

    if (type == "ui_ready") {
        push_state_json();
        return;
    }
    if (type == "win_drag") {
        ReleaseCapture();
        SendMessageW(g_app->hwnd, WM_NCLBUTTONDOWN, HTCAPTION, 0);
        return;
    }
    if (type == "win_min") { ShowWindow(g_app->hwnd, SW_MINIMIZE); return; }
    if (type == "win_max") {
        ShowWindow(g_app->hwnd, IsZoomed(g_app->hwnd) ? SW_RESTORE : SW_MAXIMIZE);
        push_state_json();
        return;
    }
    if (type == "win_tray") { ShowWindow(g_app->hwnd, SW_HIDE); return; }
    if (type == "win_close") { DestroyWindow(g_app->hwnd); return; }
    if (type == "win_compact") {
        bool c = j.value("compact", false);
        g_app->cfg.compact_mode = c;
        int w = 0, h = 0;
        compute_target_size(c, g_app->dpi, w, h);
        if (IsZoomed(g_app->hwnd)) ShowWindow(g_app->hwnd, SW_RESTORE);
        RECT r{}; GetWindowRect(g_app->hwnd, &r);
        SetWindowPos(g_app->hwnd, c ? HWND_TOPMOST : HWND_NOTOPMOST, r.left, r.top, w, h, SWP_SHOWWINDOW | SWP_FRAMECHANGED);
        mv::save_app_config(g_app->config_path, g_app->cfg);
        push_state_json();
        return;
    }

    if (type == "set_voice") {
        std::string id = j.value("id", "");
        if (!id.empty() && id != g_app->cfg.active_voice_id && !g_app->loading_models.load()) {
            g_app->cfg.active_voice_id = id;
            apply_auto_pitch_for_voice(id);
            mv::save_app_config(g_app->config_path, g_app->cfg);
            if (g_app->cfg.voice.engine == mv::VoiceEngine::SeedVcV2) {
                g_app->cfg.voice.seed_custom_ref_wav.clear();
                start_seed_vc_load(false);
            } else {
                start_model_load(id, false);
            }
        }
        return;
    }
    if (type == "refresh_voices") {
        g_app->voices = mv::scan_voices(g_app->voices_dir);
        push_state_json();
        return;
    }
    if (type == "set_conversion") {
        g_app->cfg.conversion_enabled = j.value("enabled", true);
        g_app->audio.update_settings(g_app->cfg.voice, g_app->cfg.conversion_enabled, g_app->cfg.monitor_enabled, g_app->cfg.monitor_volume);
        mv::save_app_config(g_app->config_path, g_app->cfg);
        push_state_json();
        return;
    }
    if (type == "set_streaming") {
        bool en = j.value("enabled", false);
        if (en) {
            std::string err;
            if (!g_app->audio.start(g_app->cfg, err)) {
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->error_text = err;
            } else {
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->error_text.clear();
            }
        } else {
            g_app->audio.stop();
        }
        push_state_json();
        return;
    }
    if (type == "update_voice_settings" && j.contains("voice") && j["voice"].is_object()) {
        const auto& vj = j["voice"];
        auto& v = g_app->cfg.voice;
        const mv::VoiceEngine prev_engine = v.engine;
        const float prev_ref_sec = v.seed_ref_sec;
        auto gf = [&](const char* k, float def) { return vj.contains(k) && vj[k].is_number() ? vj[k].get<float>() : def; };
        auto gi = [&](const char* k, int def) { return vj.contains(k) && vj[k].is_number() ? vj[k].get<int>() : def; };
        auto gb = [&](const char* k, bool def) { return vj.contains(k) && vj[k].is_boolean() ? vj[k].get<bool>() : def; };
        v.engine = static_cast<mv::VoiceEngine>(std::clamp(gi("engine", static_cast<int>(v.engine)), 0, 1));
        v.pitch_semitones = std::clamp(gf("pitch_semitones", v.pitch_semitones), -12.0f, 24.0f);
        v.formant_shift = std::clamp(gf("formant_shift", v.formant_shift), -3.0f, 3.0f);
        v.index_rate = std::clamp(gf("index_rate", v.index_rate), 0.0f, 1.0f);
        v.protect = std::clamp(gf("protect", v.protect), 0.0f, 0.5f);
        v.rms_mix_rate = std::clamp(gf("rms_mix_rate", v.rms_mix_rate), 0.0f, 1.0f);
        v.f0_filter_radius = std::clamp(gi("f0_filter_radius", v.f0_filter_radius), 0, 7);
        v.warm_mic_filter = gb("warm_mic_filter", v.warm_mic_filter);
        v.pitch_method = static_cast<mv::PitchMethod>(std::clamp(gi("pitch_method", 0), 0, 2));
        v.seed_steps = std::clamp(gi("seed_steps", v.seed_steps), 2, 30);
        v.seed_cfg_sim = std::clamp(gf("seed_cfg_sim", v.seed_cfg_sim), 0.0f, 1.5f);
        v.seed_cfg_intel = std::clamp(gf("seed_cfg_intel", v.seed_cfg_intel), 0.0f, 1.5f);
        v.seed_ref_sec = std::clamp(gf("seed_ref_sec", v.seed_ref_sec), 2.0f, 15.0f);
        if (vj.contains("seed_custom_ref_wav") && vj["seed_custom_ref_wav"].is_string()) {
            v.seed_custom_ref_wav = vj["seed_custom_ref_wav"].get<std::string>();
        }
        v.chunk_ms = std::clamp(gi("chunk_ms", v.chunk_ms), 160, 480);
        v.context_ms = std::clamp(gi("context_ms", v.context_ms), 320, 1600);
        v.crossfade_ms = std::clamp(gi("crossfade_ms", v.crossfade_ms), 20, 60);
        v.gtcrn_enabled = gb("gtcrn_enabled", v.gtcrn_enabled);
        v.gtcrn_strength = std::clamp(gf("gtcrn_strength", v.gtcrn_strength), 0.0f, 1.0f);
        v.input_gain_db = std::clamp(gf("input_gain_db", v.input_gain_db), -18.0f, 18.0f);
        v.noise_gate_db = std::clamp(gf("noise_gate_db", v.noise_gate_db), -70.0f, -10.0f);
        v.noise_suppress = gb("noise_suppress", v.noise_suppress);
        v.output_gain_db = std::clamp(gf("output_gain_db", v.output_gain_db), -18.0f, 18.0f);
        v.eq_low_db = std::clamp(gf("eq_low_db", v.eq_low_db), -12.0f, 12.0f);
        v.eq_mid_db = std::clamp(gf("eq_mid_db", v.eq_mid_db), -12.0f, 12.0f);
        v.eq_air_db = std::clamp(gf("eq_air_db", v.eq_air_db), -12.0f, 12.0f);
        v.deesser = std::clamp(gf("deesser", v.deesser), 0.0f, 1.0f);
        v.compressor = std::clamp(gf("compressor", v.compressor), 0.0f, 1.0f);
        v.limiter = gb("limiter", v.limiter);
        v.dry_wet = std::clamp(gf("dry_wet", v.dry_wet), 0.0f, 1.0f);
        g_app->audio.update_settings(v, g_app->cfg.conversion_enabled, g_app->cfg.monitor_enabled, g_app->cfg.monitor_volume);
        if (v.engine != prev_engine) {
            mv::save_app_config(g_app->config_path, g_app->cfg);
            if (v.engine == mv::VoiceEngine::SeedVcV2 && !g_app->pipeline.seed_vc_ready()) {
                start_seed_vc_load(true);
            } else if (v.engine == mv::VoiceEngine::RvcV2 && !g_app->pipeline.is_rvc_ready()) {
                start_model_load(g_app->cfg.active_voice_id, false);
            } else {
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->status_text = (v.engine == mv::VoiceEngine::SeedVcV2)
                    ? ("Seed-VC v2 • " + g_app->pipeline.seed_backend_desc())
                    : (g_app->pipeline.active_backend() + (g_app->pipeline.has_gtcrn() ? " • GTCRN" : ""));
            }
            push_state_json();
        } else if (v.engine == mv::VoiceEngine::SeedVcV2 && std::fabs(v.seed_ref_sec - prev_ref_sec) > 0.1f && g_app->pipeline.has_seed_vc()) {
            start_seed_vc_load(false);
        }
        return;
    }
    if (type == "update_audio_devices") {
        g_app->cfg.input_device_name = j.value("input", g_app->cfg.input_device_name);
        g_app->cfg.output_device_name = j.value("output", g_app->cfg.output_device_name);
        g_app->cfg.monitor_device_name = j.value("monitor", g_app->cfg.monitor_device_name);
        g_app->cfg.monitor_enabled = j.value("monitorEnabled", g_app->cfg.monitor_enabled);
        g_app->cfg.monitor_volume = j.value("monitorVolume", g_app->cfg.monitor_volume);
        g_app->audio.update_settings(g_app->cfg.voice, g_app->cfg.conversion_enabled, g_app->cfg.monitor_enabled, g_app->cfg.monitor_volume);
        mv::save_app_config(g_app->config_path, g_app->cfg);
        return;
    }
    if (type == "refresh_devices") {
        g_app->audio.refresh_devices();
        push_state_json();
        return;
    }
    if (type == "restart_audio") {
        std::string err;
        if (!g_app->audio.start(g_app->cfg, err)) {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->error_text = err;
        } else {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->error_text.clear();
        }
        mv::save_app_config(g_app->config_path, g_app->cfg);
        push_state_json();
        return;
    }
    if (type == "set_backend") {
        g_app->cfg.backend = static_cast<mv::ComputeBackend>(std::clamp(j.value("backend", 0), 0, 2));
        g_app->cfg.gpu_adapter_index = j.value("gpuIndex", -1);
        mv::save_app_config(g_app->config_path, g_app->cfg);
        push_state_json();
        return;
    }
    if (type == "reload_ai") {
        start_model_load(g_app->cfg.active_voice_id, true);
        return;
    }
    if (type == "open_vbcable") {
        ShellExecuteW(nullptr, L"open", L"https://vb-audio.com/Cable/", nullptr, nullptr, SW_SHOWNORMAL);
        return;
    }
    if (type == "apply_preset") {
        std::string fn = j.value("filename", "");
        for (const auto& p : g_app->presets) {
            if (p.filename == fn) {
                g_app->cfg.voice = p.settings;
                g_app->audio.update_settings(g_app->cfg.voice, g_app->cfg.conversion_enabled, g_app->cfg.monitor_enabled, g_app->cfg.monitor_volume);
                mv::save_app_config(g_app->config_path, g_app->cfg);
                push_state_json();
                break;
            }
        }
        return;
    }
    if (type == "save_preset") {
        mv::Preset p;
        p.name = j.value("name", "Мой пресет");
        p.description = j.value("description", "");
        p.filename = "user_" + std::to_string(g_app->presets.size() + 1) + ".json";
        p.settings = g_app->cfg.voice;
        mv::save_preset(g_app->presets_dir, p);
        g_app->presets = mv::scan_presets(g_app->presets_dir);
        push_state_json();
        return;
    }
    if (type == "delete_preset") {
        mv::delete_preset(g_app->presets_dir, j.value("filename", ""));
        g_app->presets = mv::scan_presets(g_app->presets_dir);
        push_state_json();
        return;
    }
    if (type == "pick_wav_in") {
        std::string p = pick_file(g_app->hwnd, false, L"WAV Files (*.wav)\0*.wav\0All Files\0*.*\0", L"wav");
        if (!p.empty()) {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->wav_in = p;
            if (g_app->wav_out.empty()) g_app->wav_out = p.substr(0, p.find_last_of('.')) + "_female.wav";
        }
        push_state_json();
        return;
    }
    if (type == "pick_wav_out") {
        std::string p = pick_file(g_app->hwnd, true, L"WAV Files (*.wav)\0*.wav\0", L"wav");
        if (!p.empty()) {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->wav_out = p;
        }
        push_state_json();
        return;
    }
    if (type == "convert_wav") {
        std::string in_p = j.value("input", "");
        std::string out_p = j.value("output", "");
        if (in_p.empty() || out_p.empty() || g_app->converting_wav.exchange(true)) return;
        if (g_app->wav_thread.joinable()) g_app->wav_thread.join();
        {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->wav_status = "Обработка (GTCRN + RVC v2)...";
        }
        push_state_json();
        mv::VoiceSettings s = g_app->cfg.voice;
        g_app->wav_thread = std::thread([in_p, out_p, s]() {
            float ms = 0.0f; std::string err;
            bool ok = g_app->pipeline.convert_wav_file(in_p, out_p, s, ms, err);
            {
                std::lock_guard<std::mutex> lock(g_app->mu);
                if (ok) {
                    char b[128]; std::snprintf(b, sizeof(b), "Готово за %.2f с — файл сохранён!", ms / 1000.0f);
                    g_app->wav_status = b;
                } else {
                    g_app->wav_status = "Ошибка: " + err;
                }
            }
            g_app->converting_wav.store(false);
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
        });
        return;
    }
    if (type == "toggle_record") {
        if (!g_app->audio.is_recording()) {
            std::string out = g_app->exe_dir + "\\recording.wav";
            std::string err;
            if (g_app->audio.start_recording(out, err)) {
                std::lock_guard<std::mutex> lock(g_app->mu); g_app->rec_status = "Идёт запись → " + out;
            } else {
                std::lock_guard<std::mutex> lock(g_app->mu); g_app->rec_status = "Ошибка: " + err;
            }
        } else {
            g_app->audio.stop_recording();
            std::lock_guard<std::mutex> lock(g_app->mu); g_app->rec_status = "Запись сохранена!";
        }
        push_state_json();
        return;
    }
    if (type == "start_voice_test") {
        g_app->audio.start_voice_test(g_app->cfg);
        push_state_json();
        return;
    }
    if (type == "calibrate_pitch") {
        g_app->audio.start_pitch_calibration(g_app->cfg, [](float base_f0) {
            if (!g_app || base_f0 <= 10.0f) return;
            g_app->cfg.user_base_f0_hz = base_f0;
            g_app->cfg.auto_pitch_per_voice = true;
            apply_auto_pitch_for_voice(g_app->cfg.active_voice_id);
            mv::save_app_config(g_app->config_path, g_app->cfg);
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
        });
        push_state_json();
        return;
    }
    if (type == "open_github") {
        std::wstring url = L"https://github.com/" + mv::wide_from_utf8(mv::kGithubRepo);
        ShellExecuteW(nullptr, L"open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        return;
    }
    if (type == "pick_seed_ref") {
        std::string p = pick_file(g_app->hwnd, false, L"WAV Audio (*.wav)\0*.wav\0", L"wav");
        if (!p.empty()) {
            g_app->cfg.voice.seed_custom_ref_wav = p;
            mv::save_app_config(g_app->config_path, g_app->cfg);
            if (g_app->pipeline.has_seed_vc()) start_seed_vc_load(false);
            push_state_json();
        }
        return;
    }
    if (type == "clear_seed_ref") {
        g_app->cfg.voice.seed_custom_ref_wav.clear();
        mv::save_app_config(g_app->config_path, g_app->cfg);
        if (g_app->pipeline.has_seed_vc()) start_seed_vc_load(false);
        push_state_json();
        return;
    }
    if (type == "cancel_seed_dl") {
        g_app->cancel_dl.store(true);
        return;
    }
    if (type == "delete_seed_vc") {
        if (g_app->net_busy.load()) return;
        g_app->pipeline.unload_seed_vc();
        std::error_code ec;
        fs::remove_all(fs::path(mv::wide_from_utf8(g_app->exe_dir + "\\models\\seed_vc")), ec);
        if (g_app->cfg.voice.engine == mv::VoiceEngine::SeedVcV2) {
            g_app->cfg.voice.engine = mv::VoiceEngine::RvcV2;
            mv::save_app_config(g_app->config_path, g_app->cfg);
        }
        push_state_json();
        return;
    }
    if (type == "download_seed_vc") {
        if (g_app->net_busy.exchange(true)) return;
        if (g_app->net_thread.joinable()) g_app->net_thread.join();
        g_app->cancel_dl.store(false);
        {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->seed_dl_active = true;
            g_app->seed_dl_pct = 0.0;
            g_app->seed_dl_mbps = 0.0;
            g_app->seed_dl_msg = "Подготовка загрузки Seed-VC v2 (904 МБ)...";
        }
        push_state_json();
        std::string seed_dir = g_app->exe_dir + "\\models\\seed_vc";
        g_app->net_thread = std::thread([seed_dir]() {
            std::error_code ec;
            fs::path root(mv::wide_from_utf8(seed_dir));
            fs::create_directories(root, ec);

            const auto& files = mv::SeedVcEngine::required_files();
            const uint64_t total_all = mv::SeedVcEngine::total_download_bytes();
            uint64_t done_prev = 0;
            std::string err;
            bool ok = true;

            for (size_t i = 0; i < files.size() && ok; ++i) {
                const auto& spec = files[i];
                fs::path dst = root / mv::wide_from_utf8(spec.filename);
                if (fs::exists(dst, ec) && fs::file_size(dst, ec) == spec.size) {
                    std::string hex;
                    if (mv::compute_file_sha256(dst.wstring(), hex, err) && hex == spec.sha256) {
                        done_prev += spec.size;
                        continue;
                    }
                }
                {
                    std::lock_guard<std::mutex> lock(g_app->mu);
                    g_app->seed_dl_msg = "Загрузка " + spec.filename + " (" + std::to_string(i + 1) + "/" + std::to_string(files.size()) + ")...";
                }
                PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);

                fs::path part = dst.wstring() + L".part";
                ok = mv::http_download_file(spec.url, part.wstring(), [done_prev, total_all](uint64_t d, uint64_t, double bps) {
                    if (!g_app) return;
                    std::lock_guard<std::mutex> lock(g_app->mu);
                    g_app->seed_dl_pct = (total_all > 0) ? (100.0 * static_cast<double>(done_prev + d) / static_cast<double>(total_all)) : 0.0;
                    g_app->seed_dl_mbps = bps / (1024.0 * 1024.0);
                    PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
                }, &g_app->cancel_dl, err);
                if (!ok) { fs::remove(part, ec); break; }

                {
                    std::lock_guard<std::mutex> lock(g_app->mu);
                    g_app->seed_dl_msg = "Проверка SHA-256: " + spec.filename + "...";
                }
                PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);

                std::string hex;
                if (!mv::compute_file_sha256(part.wstring(), hex, err) || hex != spec.sha256) {
                    fs::remove(part, ec);
                    err = "Контрольная сумма не совпала для " + spec.filename;
                    ok = false;
                    break;
                }
                fs::remove(dst, ec);
                fs::rename(part, dst, ec);
                done_prev += spec.size;
            }

            {
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->seed_dl_active = false;
                if (ok) {
                    g_app->seed_dl_pct = 100.0;
                    g_app->seed_dl_msg = "Seed-VC v2 установлен!";
                } else {
                    g_app->seed_dl_msg = "Ошибка: " + err;
                }
            }
            g_app->net_busy.store(false);
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
            if (ok && g_app->cfg.voice.engine == mv::VoiceEngine::SeedVcV2) {
                start_seed_vc_load(true);
            }
        });
        return;
    }
    if (type == "check_updates") {
        if (g_app->net_busy.exchange(true)) return;
        if (g_app->net_thread.joinable()) g_app->net_thread.join();
        {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->update_checking = true;
            g_app->update_status = "Проверка релизов на GitHub...";
        }
        push_state_json();
        std::string override_url = g_app->cfg.manifest_url_override;
        g_app->net_thread = std::thread([override_url]() {
            mv::ReleaseManifest mf;
            std::string err;
            bool ok = mv::fetch_release_manifest(mv::kGithubRepo, override_url, mf, err);
            {
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->update_checking = false;
                if (ok) {
                    g_app->manifest = std::move(mf);
                    int cmp = mv::compare_semver(mv::kAppVersion, g_app->manifest.version);
                    g_app->update_available = (cmp < 0);
                    g_app->update_status = g_app->update_available
                        ? ("Доступна версия v" + g_app->manifest.version)
                        : ("Установлена последняя версия (v" + std::string(mv::kAppVersion) + ")");
                } else {
                    g_app->update_status = "Не удалось проверить обновления: " + err;
                }
            }
            g_app->net_busy.store(false);
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
        });
        return;
    }
    if (type == "install_update") {
        if (g_app->net_busy.exchange(true)) return;
        if (g_app->net_thread.joinable()) g_app->net_thread.join();
        mv::ReleaseAsset core;
        std::string ver;
        {
            std::lock_guard<std::mutex> lock(g_app->mu);
            core = g_app->manifest.core;
            ver = g_app->manifest.version;
            g_app->update_downloading = true;
            g_app->dl_pct = 0.0;
            g_app->update_status = "Скачивание v" + ver + "...";
        }
        if (core.url.empty()) {
            std::lock_guard<std::mutex> lock(g_app->mu);
            g_app->update_downloading = false;
            g_app->update_status = "В релизе не найден архив обновления";
            g_app->net_busy.store(false);
            push_state_json();
            return;
        }
        g_app->cancel_dl.store(false);
        push_state_json();
        std::string exe_dir = g_app->exe_dir;
        g_app->net_thread = std::thread([core, ver, exe_dir]() {
            wchar_t tmp[MAX_PATH]{}; GetTempPathW(MAX_PATH, tmp);
            std::wstring zpath = std::wstring(tmp) + L"6mChanger_core_upd.zip";
            std::string err;
            bool ok = mv::http_download_file(core.url, zpath, [](uint64_t d, uint64_t tot, double bps) {
                if (!g_app) return;
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->dl_pct = (tot > 0) ? (100.0 * static_cast<double>(d) / static_cast<double>(tot)) : 0.0;
                g_app->dl_mbps = bps / (1024.0 * 1024.0);
                PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
            }, &g_app->cancel_dl, err);
            if (ok && !core.sha256.empty()) {
                std::string hex;
                if (!mv::compute_file_sha256(zpath, hex, err) || hex != core.sha256) {
                    ok = false; err = "Контрольная сумма SHA-256 не совпала";
                }
            }
            if (ok) {
                ok = mv::launch_self_update(zpath, mv::wide_from_utf8(exe_dir), L"6mChanger.exe", err);
            }
            {
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->update_downloading = false;
                g_app->update_status = ok ? "Перезапуск для установки..." : ("Ошибка обновления: " + err);
            }
            g_app->net_busy.store(false);
            if (ok) PostMessageW(g_app->hwnd, WM_CLOSE, 0, 0);
            else PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
        });
        return;
    }
    if (type == "download_voice") {
        std::string vid = j.value("id", "");
        if (vid.empty() || g_app->net_busy.exchange(true)) return;
        if (g_app->net_thread.joinable()) g_app->net_thread.join();
        mv::RemoteVoiceInfo rvi;
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(g_app->mu);
            for (const auto& x : g_app->manifest.voices) if (x.id == vid) { rvi = x; found = true; break; }
            if (found) {
                g_app->dl_voice_id = vid;
                g_app->dl_pct = 0.0;
                g_app->dl_msg = "Скачивание...";
            }
        }
        if (!found) { g_app->net_busy.store(false); return; }
        g_app->cancel_dl.store(false);
        push_state_json();
        std::string vdir = g_app->voices_dir + "\\" + vid;
        g_app->net_thread = std::thread([rvi, vdir]() {
            wchar_t tmp[MAX_PATH]{}; GetTempPathW(MAX_PATH, tmp);
            std::wstring zpath = std::wstring(tmp) + L"6mChanger_voice_" + mv::wide_from_utf8(rvi.id) + L".zip";
            std::string err;
            bool ok = mv::http_download_file(rvi.asset.url, zpath, [](uint64_t d, uint64_t tot, double bps) {
                if (!g_app) return;
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->dl_pct = (tot > 0) ? (100.0 * static_cast<double>(d) / static_cast<double>(tot)) : 0.0;
                g_app->dl_mbps = bps / (1024.0 * 1024.0);
                PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
            }, &g_app->cancel_dl, err);
            if (ok && !rvi.asset.sha256.empty()) {
                std::string hex;
                if (!mv::compute_file_sha256(zpath, hex, err) || hex != rvi.asset.sha256) {
                    ok = false; err = "SHA-256 не совпала";
                }
            }
            if (ok) {
                { std::lock_guard<std::mutex> lock(g_app->mu); g_app->dl_msg = "Распаковка..."; }
                PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
                ok = mv::extract_zip_to_dir(zpath, mv::wide_from_utf8(vdir), err);
            }
            std::error_code ec; fs::remove(fs::path(zpath), ec);
            if (ok) g_app->voices = mv::scan_voices(g_app->voices_dir);
            {
                std::lock_guard<std::mutex> lock(g_app->mu);
                g_app->dl_voice_id.clear();
                g_app->dl_pct = 0.0;
                g_app->dl_msg.clear();
                if (!ok) g_app->error_text = "Ошибка загрузки голоса: " + err;
            }
            g_app->net_busy.store(false);
            PostMessageW(g_app->hwnd, WM_PUSH_STATE, 0, 0);
        });
        return;
    }
    if (type == "delete_voice") {
        std::string vid = j.value("id", "");
        if (!vid.empty() && vid != g_app->cfg.active_voice_id && g_app->voices.size() > 1) {
            std::error_code ec;
            fs::remove_all(fs::path(mv::wide_from_utf8(g_app->voices_dir + "\\" + vid)), ec);
            g_app->voices = mv::scan_voices(g_app->voices_dir);
            push_state_json();
        }
        return;
    }
}

static void show_tray_menu(HWND hwnd) {
    HMENU menu = CreatePopupMenu();
    AppendMenuW(menu, MF_STRING, ID_TRAY_SHOW, L"Открыть 6m changer");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(menu, MF_STRING, ID_TRAY_TOGGLE, L"Включить / Выключить преобразование");
    const UINT v_ids[5] = {ID_TRAY_VOICE1, ID_TRAY_VOICE2, ID_TRAY_VOICE3, ID_TRAY_VOICE4, ID_TRAY_VOICE5};
    if (g_app) {
        for (size_t i = 0; i < g_app->voices.size() && i < 5; ++i) {
            AppendMenuW(menu, MF_STRING, v_ids[i], mv::wide_from_utf8("Голос " + std::to_string(i + 1) + ": " + g_app->voices[i].name).c_str());
        }
    }
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(menu, MF_STRING, ID_TRAY_EXIT, L"Выход");
    POINT pt; GetCursorPos(&pt);
    SetForegroundWindow(hwnd);
    TrackPopupMenu(menu, TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, nullptr);
    DestroyMenu(menu);
}

static LRESULT WINAPI WndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_NCCALCSIZE:
            if (wParam == TRUE) {
                if (IsZoomed(hWnd)) {
                    auto* p = reinterpret_cast<NCCALCSIZE_PARAMS*>(lParam);
                    HMONITOR mon = MonitorFromRect(&p->rgrc[0], MONITOR_DEFAULTTONEAREST);
                    MONITORINFO mi{}; mi.cbSize = sizeof(mi);
                    if (GetMonitorInfoW(mon, &mi)) p->rgrc[0] = mi.rcWork;
                }
                return 0;
            }
            break;
        case WM_GETMINMAXINFO:
            if (g_app) {
                auto* mmi = reinterpret_cast<MINMAXINFO*>(lParam);
                if (g_app->cfg.compact_mode) {
                    mmi->ptMinTrackSize.x = static_cast<LONG>(std::round(360.0f * g_app->dpi));
                    mmi->ptMinTrackSize.y = static_cast<LONG>(std::round(200.0f * g_app->dpi));
                } else {
                    mmi->ptMinTrackSize.x = static_cast<LONG>(std::round(940.0f * g_app->dpi));
                    mmi->ptMinTrackSize.y = static_cast<LONG>(std::round(640.0f * g_app->dpi));
                }
                return 0;
            }
            break;
        case WM_NCHITTEST:
            if (g_app && !IsZoomed(hWnd) && !g_app->cfg.compact_mode) {
                POINT pt = {GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam)};
                ScreenToClient(hWnd, &pt);
                RECT rc{}; GetClientRect(hWnd, &rc);
                const int b = std::max(6, static_cast<int>(std::round(6.0f * g_app->dpi)));
                bool l = pt.x < b, r = pt.x >= rc.right - b, t = pt.y < b, bt = pt.y >= rc.bottom - b;
                if (t && l) return HTTOPLEFT; if (t && r) return HTTOPRIGHT;
                if (bt && l) return HTBOTTOMLEFT; if (bt && r) return HTBOTTOMRIGHT;
                if (l) return HTLEFT; if (r) return HTRIGHT; if (t) return HTTOP; if (bt) return HTBOTTOM;
            }
            return HTCLIENT;
        case WM_SIZE:
            if (g_app && wParam != SIZE_MINIMIZED) {
                g_app->webview.resize_to_window();
                push_state_json();
            }
            return 0;
        case WM_PUSH_STATE:
            push_state_json();
            return 0;
        case WM_TIMER:
            if (wParam == TIMER_TELEMETRY) push_telemetry_json();
            else if (wParam == TIMER_SCREENSHOT && g_app) {
                KillTimer(hWnd, TIMER_SCREENSHOT);
                if (!g_app->screenshot_path.empty()) {
                    std::wstring wp = mv::wide_from_utf8(g_app->screenshot_path);
                    g_app->webview.capture_png(wp, [hWnd](bool) {
                        PostMessageW(hWnd, WM_CLOSE, 0, 0);
                    });
                } else {
                    DestroyWindow(hWnd);
                }
            }
            return 0;
        case WM_TRAYICON:
            if (lParam == WM_LBUTTONDBLCLK || lParam == WM_LBUTTONUP) { ShowWindow(hWnd, SW_RESTORE); SetForegroundWindow(hWnd); }
            else if (lParam == WM_RBUTTONUP) show_tray_menu(hWnd);
            return 0;
        case WM_COMMAND:
            if (!g_app) break;
            switch (LOWORD(wParam)) {
                case ID_TRAY_SHOW:   ShowWindow(hWnd, SW_RESTORE); SetForegroundWindow(hWnd); break;
                case ID_TRAY_TOGGLE:
                    g_app->cfg.conversion_enabled = !g_app->cfg.conversion_enabled;
                    g_app->audio.update_settings(g_app->cfg.voice, g_app->cfg.conversion_enabled, g_app->cfg.monitor_enabled, g_app->cfg.monitor_volume);
                    push_state_json();
                    break;
                case ID_TRAY_VOICE1: if (g_app->voices.size() > 0) start_model_load(g_app->voices[0].id, false); break;
                case ID_TRAY_VOICE2: if (g_app->voices.size() > 1) start_model_load(g_app->voices[1].id, false); break;
                case ID_TRAY_VOICE3: if (g_app->voices.size() > 2) start_model_load(g_app->voices[2].id, false); break;
                case ID_TRAY_VOICE4: if (g_app->voices.size() > 3) start_model_load(g_app->voices[3].id, false); break;
                case ID_TRAY_VOICE5: if (g_app->voices.size() > 4) start_model_load(g_app->voices[4].id, false); break;
                case ID_TRAY_EXIT:   DestroyWindow(hWnd); break;
            }
            return 0;
        case WM_DESTROY:
            remove_tray_icon();
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

static void attach_console_for_cli() {
    if (!AttachConsole(ATTACH_PARENT_PROCESS)) AllocConsole();
    FILE* fp = nullptr;
    freopen_s(&fp, "CONOUT$", "w", stdout);
    freopen_s(&fp, "CONOUT$", "w", stderr);
}

static int run_self_test(const std::string& exe_dir, const std::string& in_wav, const std::string& out_dir, mv::ComputeBackend backend) {
    std::string log_path = exe_dir + "\\self_test.log";
    FILE* lf = fopen(log_path.c_str(), "w");
    auto logf = [&](const char* fmt, ...) {
        va_list ap;
        va_start(ap, fmt); vprintf(fmt, ap); va_end(ap);
        if (lf) { va_start(ap, fmt); vfprintf(lf, fmt, ap); va_end(ap); fflush(lf); }
    };

    const char* bname = (backend == mv::ComputeBackend::Cpu) ? "CPU" : (backend == mv::ComputeBackend::DirectML ? "DirectML" : "Auto");
    logf("[self-test] 6m changer v%s backend=%s\n", mv::kAppVersion, bname);
    mv::VcPipeline pipe;
    std::string err;
    if (!pipe.init_runtime(err)) { logf("[FAIL] init_runtime: %s\n", err.c_str()); if (lf) fclose(lf); return 1; }

    if (!pipe.load_base_models(exe_dir + "\\models\\base", backend, -1, err)) {
        logf("[FAIL] load_base_models: %s\n", err.c_str()); if (lf) fclose(lf); return 2;
    }
    logf("[ok] base models loaded on: %s | fcpe=%s | rmvpe=%s | gtcrn=%s\n",
         pipe.active_backend().c_str(),
         pipe.has_fcpe() ? "YES" : "NO",
         pipe.has_rmvpe() ? "YES" : "NO",
         pipe.has_gtcrn() ? "YES" : "NO");

    // 1. Test GTCRN noise reduction in C++!
    {
        std::vector<float> noisy(16000 * 2, 0.0f);
        for (size_t i = 0; i < noisy.size(); ++i) {
            float s = (i >= 8000 && i < 24000) ? 0.25f * std::sin(2.0f * 3.14159265f * 220.0f * i / 16000.0f) : 0.0f;
            float n = 0.04f * (static_cast<float>((i * 1103515245u + 12345u) & 0x7FFF) / 16384.0f - 1.0f);
            noisy[i] = s + n;
        }
        std::vector<float> clean; float gms = 0.0f;
        pipe.denoise_wav_test(noisy.data(), noisy.size(), 0.9f, clean, gms, err);
        auto rms_range = [](const std::vector<float>& x, size_t a, size_t b) {
            double s = 0; for (size_t i = a; i < b; ++i) s += x[i] * x[i];
            return 20.0 * std::log10(std::max(std::sqrt(s / std::max<size_t>(1, b - a)), 1e-7));
        };
        logf("[gtcrn] 2s audio denoised in %.1f ms | silence floor: %.1f dB -> %.1f dB (delta=%.1f dB)\n",
             gms, rms_range(noisy, 500, 7000), rms_range(clean, 500, 7000),
             rms_range(clean, 500, 7000) - rms_range(noisy, 500, 7000));
    }

    auto voices = mv::scan_voices(exe_dir + "\\models\\voices");
    logf("[ok] found %zu voices\n", voices.size());
    if (voices.empty()) { logf("[FAIL] need >= 1 voice\n"); if (lf) fclose(lf); return 3; }

    std::error_code ec;
    fs::create_directories(fs::path(mv::wide_from_utf8(out_dir)), ec);

    mv::VoiceSettings s;
    s.pitch_semitones = 12.0f;
    s.formant_shift = 0.0f;
    s.index_rate = 0.42f;
    s.protect = 0.38f;
    s.rms_mix_rate = 0.75f;
    s.f0_filter_radius = 3;
    s.warm_mic_filter = true;
    s.pitch_method = mv::PitchMethod::FCPE;
    s.gtcrn_enabled = true;
    s.gtcrn_strength = 0.85f;
    s.noise_gate_db = -55.0f;
    s.chunk_ms = 240;
    s.context_ms = 640;
    s.crossfade_ms = 40;

    for (size_t i = 0; i < voices.size(); ++i) {
        if (!pipe.load_voice(voices[i], backend, -1, err)) {
            logf("[FAIL] load_voice[%zu]: %s\n", i, err.c_str()); if (lf) fclose(lf); return 4;
        }
        std::string out_wav = out_dir + "\\" + voices[i].id + ".wav";
        float ms = 0.0f;
        if (!pipe.convert_wav_file(in_wav, out_wav, s, ms, err)) {
            logf("[FAIL] convert_wav[%zu]: %s\n", i, err.c_str()); if (lf) fclose(lf); return 5;
        }
        mv::StageTimings off_tm = pipe.last_timings();
        logf("[ok] voice[%zu] '%s' (%d Hz) -> %s (%.1f ms | cv=%.1f idx=%.1f f0=%.1f gen=%.1f)\n",
             i, voices[i].name.c_str(), voices[i].sample_rate, out_wav.c_str(), ms,
             off_tm.cv_ms, off_tm.idx_ms, off_tm.f0_ms, off_tm.gen_ms);

        constexpr size_t kCtx16 = (640 + 240 + 60) * 16;
        constexpr size_t kChunk48 = 240 * 48;
        constexpr size_t kPad16 = 60 * 16;
        std::vector<float> ctx(kCtx16, 0.0f);
        for (size_t k = 0; k < kCtx16; ++k) ctx[k] = 0.22f * std::sin(2.0f * 3.14159265f * 125.0f * k / 16000.0f);
        std::vector<float> out_c(kChunk48, 0.0f);
        float ims = 0.0f; bool sk = false;
        pipe.reset_stream();
        pipe.process_chunk_16k(ctx.data(), ctx.size(), kChunk48, kPad16, s, out_c.data(), ims, sk, err);
        pipe.process_chunk_16k(ctx.data(), ctx.size(), kChunk48, kPad16, s, out_c.data(), ims, sk, err);
        mv::StageTimings rt_tm = pipe.last_timings();
        logf("[bench] voice[%zu] rt-chunk (240ms chunk / 640ms ctx): %.1f ms | cv=%.1f idx=%.1f f0=%.1f gen=%.1f\n",
             i, ims, rt_tm.cv_ms, rt_tm.idx_ms, rt_tm.f0_ms, rt_tm.gen_ms);
    }

    logf("[PASS] self-test completed cleanly.\n");
    if (lf) fclose(lf);
    return 0;
}

static int run_self_test_stream(
    const std::string& exe_dir,
    const std::string& in_wav,
    const std::string& out_wav,
    const std::string& voice_id,
    float pitch_semitones,
    mv::ComputeBackend backend
) {
    FILE* lf = fopen((exe_dir + "\\self_test.log").c_str(), "w");
    auto logf = [&](const char* fmt, ...) {
        va_list ap;
        va_start(ap, fmt);
        vprintf(fmt, ap);
        fflush(stdout);
        va_end(ap);
        if (lf) {
            va_start(ap, fmt);
            vfprintf(lf, fmt, ap);
            fflush(lf);
            va_end(ap);
        }
    };

    const char* bname = (backend == mv::ComputeBackend::Cpu) ? "CPU" : (backend == mv::ComputeBackend::DirectML ? "DirectML" : "Auto");
    logf("[self-test-stream] 6m changer v%s backend=%s voice=%s pitch=%.1f\n",
         mv::kAppVersion, bname, voice_id.empty() ? "(first)" : voice_id.c_str(), pitch_semitones);

    std::vector<float> in_raw;
    int in_sr = 0;
    std::string err;
    if (!mv::read_wav_mono(in_wav, in_raw, in_sr, err)) {
        logf("[FAIL] read_wav_mono: %s\n", err.c_str()); if (lf) fclose(lf); return 1;
    }
    std::vector<float> in_48k;
    mv::resample_linear_cubic(in_raw.data(), in_raw.size(), in_sr, 48000, in_48k);

    mv::VcPipeline pipe;
    if (!pipe.init_runtime(err)) { logf("[FAIL] init_runtime: %s\n", err.c_str()); if (lf) fclose(lf); return 2; }
    if (!pipe.load_base_models(exe_dir + "\\models\\base", backend, -1, err)) {
        logf("[FAIL] load_base_models: %s\n", err.c_str()); if (lf) fclose(lf); return 3;
    }

    auto voices = mv::scan_voices(exe_dir + "\\models\\voices");
    if (voices.empty()) { logf("[FAIL] no voices found\n"); if (lf) fclose(lf); return 4; }
    size_t vi = 0;
    if (!voice_id.empty()) {
        for (size_t i = 0; i < voices.size(); ++i) if (voices[i].id == voice_id) { vi = i; break; }
    }
    if (!pipe.load_voice(voices[vi], backend, -1, err)) {
        logf("[FAIL] load_voice: %s\n", err.c_str()); if (lf) fclose(lf); return 5;
    }

    mv::VoiceSettings s;
    s.pitch_semitones = pitch_semitones;
    s.formant_shift = 0.0f;
    s.index_rate = 0.42f;
    s.protect = 0.38f;
    s.rms_mix_rate = 0.75f;
    s.f0_filter_radius = 3;
    s.warm_mic_filter = true;
    s.pitch_method = mv::PitchMethod::FCPE;
    s.gtcrn_enabled = true;
    s.gtcrn_strength = 0.85f;
    s.noise_gate_db = -55.0f;
    s.chunk_ms = 240;
    s.context_ms = 640;
    s.crossfade_ms = 40;

    const size_t chunk_len_48k = static_cast<size_t>(s.chunk_ms) * 48;
    const size_t chunk_len_16k = chunk_len_48k / 3;
    const size_t ctx_keep_16k = static_cast<size_t>(s.context_ms) * 16;
    constexpr size_t kRightPad16k = 16000 * 60 / 1000; // 60 ms
    const size_t total_16k = ctx_keep_16k + chunk_len_16k + kRightPad16k;

    // Pad tail by one chunk + right lookahead so the final syllable flushes through the rolling buffer
    in_48k.resize(in_48k.size() + chunk_len_48k + kRightPad16k * 3, 0.0f);

    mv::InputPreprocessor pre(48000);
    mv::OutputPostprocessor post(48000);
    pipe.reset_stream();

    std::vector<float> ctx_16k(total_16k, 0.0f);
    std::vector<float> chunk_48k, chunk_16k, clean_16k, chunk_out_48k, full_out;
    full_out.reserve(in_48k.size());

    int n_chunks = 0, n_active = 0;
    float sum_inf = 0.0f, max_inf = 0.0f;
    float sum_cv = 0.0f, sum_idx = 0.0f, sum_f0 = 0.0f, sum_gen = 0.0f;

    for (size_t pos = 0; pos < in_48k.size(); pos += chunk_len_48k) {
        chunk_48k.assign(chunk_len_48k, 0.0f);
        size_t take = std::min(chunk_len_48k, in_48k.size() - pos);
        std::memcpy(chunk_48k.data(), in_48k.data() + pos, take * sizeof(float));

        mv::VoiceSettings pre_s = s;
        pre_s.noise_gate_db = -80.0f;
        pre.process(chunk_48k.data(), chunk_len_48k, pre_s);

        mv::resample_linear_cubic(chunk_48k.data(), chunk_len_48k, 48000, 16000, chunk_16k);
        float gtcrn_ms = 0.0f;
        std::string gerr;
        if (s.gtcrn_enabled && s.gtcrn_strength > 0.02f && pipe.has_gtcrn()) {
            if (!pipe.denoise_16k_stream(chunk_16k.data(), chunk_16k.size(), s.gtcrn_strength, clean_16k, gtcrn_ms, gerr)) {
                clean_16k = chunk_16k;
            }
        } else {
            clean_16k = chunk_16k;
        }

        size_t shift = std::min(clean_16k.size(), ctx_16k.size());
        std::memmove(ctx_16k.data(), ctx_16k.data() + shift, (ctx_16k.size() - shift) * sizeof(float));
        std::memcpy(ctx_16k.data() + (ctx_16k.size() - shift), clean_16k.data(), shift * sizeof(float));

        chunk_out_48k.assign(chunk_len_48k, 0.0f);
        float infer_ms = 0.0f;
        bool skipped = false;
        if (!pipe.process_chunk_16k(ctx_16k.data(), ctx_16k.size(), chunk_len_48k, kRightPad16k, s, chunk_out_48k.data(), infer_ms, skipped, err)) {
            logf("[FAIL] process_chunk_16k at chunk %d: %s\n", n_chunks, err.c_str()); if (lf) fclose(lf); return 6;
        }
        if (!skipped) {
            post.process(chunk_out_48k.data(), chunk_48k.data(), chunk_len_48k, s);
            mv::StageTimings tm = pipe.last_timings();
            sum_inf += infer_ms;
            if (infer_ms > max_inf) max_inf = infer_ms;
            sum_cv += tm.cv_ms; sum_idx += tm.idx_ms; sum_f0 += tm.f0_ms; sum_gen += tm.gen_ms;
            ++n_active;
            logf("  [chunk %2d] active inf=%.1f ms (gt=%.1f cv=%.1f idx=%.1f f0=%.1f gen=%.1f)\n",
                 n_chunks, infer_ms, gtcrn_ms, tm.cv_ms, tm.idx_ms, tm.f0_ms, tm.gen_ms);
        } else {
            logf("  [chunk %2d] silence skipped (gt=%.1f ms)\n", n_chunks, gtcrn_ms);
        }
        full_out.insert(full_out.end(), chunk_out_48k.begin(), chunk_out_48k.end());
        ++n_chunks;
    }

    if (!mv::write_wav_mono_16(out_wav, full_out.data(), full_out.size(), 48000, err)) {
        logf("[FAIL] write_wav_mono_16: %s\n", err.c_str()); if (lf) fclose(lf); return 7;
    }
    if (n_active > 0) {
        logf("[summary] voice=%s chunks=%d active=%d avg_inf=%.1f ms max_inf=%.1f ms (cv=%.1f idx=%.1f f0=%.1f gen=%.1f) -> %s\n",
             voices[vi].id.c_str(), n_chunks, n_active,
             sum_inf / n_active, max_inf,
             sum_cv / n_active, sum_idx / n_active, sum_f0 / n_active, sum_gen / n_active,
             out_wav.c_str());
    }
    logf("[PASS] self-test-stream completed cleanly.\n");
    if (lf) fclose(lf);
    return 0;
}

static int run_self_test_seedvc(
    const std::string& exe_dir,
    const std::string& in_wav,
    const std::string& out_wav,
    const std::string& ref_wav_arg,
    int steps,
    bool stream_mode,
    mv::ComputeBackend backend
) {
    FILE* lf = fopen((exe_dir + "\\self_test.log").c_str(), "w");
    auto logf = [&](const char* fmt, ...) {
        va_list ap;
        va_start(ap, fmt); vprintf(fmt, ap); fflush(stdout); va_end(ap);
        if (lf) { va_start(ap, fmt); vfprintf(lf, fmt, ap); fflush(lf); va_end(ap); }
    };

    const char* bname = (backend == mv::ComputeBackend::Cpu) ? "CPU" : (backend == mv::ComputeBackend::DirectML ? "DirectML" : "Auto");
    const std::string seed_dir = exe_dir + "\\models\\seed_vc";
    const std::string ref_wav = ref_wav_arg.empty() ? (exe_dir + "\\seed_refs\\03_polina_tender.wav") : ref_wav_arg;
    logf("[self-test-seedvc] 6m changer v%s backend=%s steps=%d mode=%s ref=%s\n",
         mv::kAppVersion, bname, steps, stream_mode ? "stream" : "offline", ref_wav.c_str());

    mv::VcPipeline pipe;
    std::string err;
    if (!pipe.init_runtime(err)) { logf("[FAIL] init_runtime: %s\n", err.c_str()); if (lf) fclose(lf); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    if (!pipe.load_seed_vc(seed_dir, backend, -1, err)) { logf("[FAIL] load_seed_vc: %s\n", err.c_str()); if (lf) fclose(lf); return 2; }
    if (!pipe.load_seed_reference(ref_wav, 4.0f, err)) { logf("[FAIL] load_seed_reference: %s\n", err.c_str()); if (lf) fclose(lf); return 3; }
    float load_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    logf("[ok] Seed-VC loaded in %.0f ms | backend=%s\n", load_ms, pipe.seed_backend_desc().c_str());

    mv::VoiceSettings s;
    s.engine = mv::VoiceEngine::SeedVcV2;
    s.seed_steps = steps;
    s.seed_cfg_intel = 0.70f;
    s.seed_cfg_sim = 0.70f;
    s.seed_ref_sec = 4.0f;
    s.gtcrn_enabled = false;
    s.warm_mic_filter = false;
    s.eq_low_db = 0.0f; s.eq_mid_db = 0.0f; s.eq_air_db = 0.0f;
    s.deesser = 0.0f; s.compressor = 0.0f;

    if (!stream_mode) {
        float ms = 0.0f;
        if (!pipe.convert_wav_file(in_wav, out_wav, s, ms, err)) {
            logf("[FAIL] convert_wav_file: %s\n", err.c_str()); if (lf) fclose(lf); return 4;
        }
        mv::StageTimings tm = pipe.last_timings();
        logf("[ok] offline done in %.1f ms (content=%.1f reg=%.1f cfm=%.1f voc=%.1f) -> %s\n",
             ms, tm.cv_ms, tm.idx_ms, tm.f0_ms, tm.gen_ms, out_wav.c_str());
    } else {
        std::vector<float> in_raw;
        int in_sr = 0;
        if (!mv::read_wav_mono(in_wav, in_raw, in_sr, err)) {
            logf("[FAIL] read_wav_mono: %s\n", err.c_str()); if (lf) fclose(lf); return 5;
        }
        std::vector<float> in_48k;
        mv::resample_linear_cubic(in_raw.data(), in_raw.size(), in_sr, 48000, in_48k);
        s.chunk_ms = 360;
        s.context_ms = 640;
        s.crossfade_ms = 40;
        const size_t chunk_len_48k = static_cast<size_t>(s.chunk_ms) * 48;
        const size_t chunk_len_16k = chunk_len_48k / 3;
        const size_t ctx_keep_16k = static_cast<size_t>(s.context_ms) * 16;
        constexpr size_t kRightPad16k = 16000 * 60 / 1000;
        const size_t total_16k = ctx_keep_16k + chunk_len_16k + kRightPad16k;
        in_48k.resize(in_48k.size() + chunk_len_48k + kRightPad16k * 3, 0.0f);

        pipe.reset_stream();
        std::vector<float> ctx_16k(total_16k, 0.0f);
        std::vector<float> chunk_48k, chunk_16k, chunk_out_48k, full_out;
        int n_chunks = 0, n_active = 0;
        float sum_inf = 0.0f;
        for (size_t pos = 0; pos < in_48k.size(); pos += chunk_len_48k) {
            chunk_48k.assign(chunk_len_48k, 0.0f);
            size_t take = std::min(chunk_len_48k, in_48k.size() - pos);
            std::memcpy(chunk_48k.data(), in_48k.data() + pos, take * sizeof(float));
            mv::resample_linear_cubic(chunk_48k.data(), chunk_len_48k, 48000, 16000, chunk_16k);
            size_t shift = std::min(chunk_16k.size(), ctx_16k.size());
            std::memmove(ctx_16k.data(), ctx_16k.data() + shift, (ctx_16k.size() - shift) * sizeof(float));
            std::memcpy(ctx_16k.data() + (ctx_16k.size() - shift), chunk_16k.data(), shift * sizeof(float));
            chunk_out_48k.assign(chunk_len_48k, 0.0f);
            float inf_ms = 0.0f; bool skipped = false;
            if (!pipe.process_chunk_16k(ctx_16k.data(), ctx_16k.size(), chunk_len_48k, kRightPad16k, s, chunk_out_48k.data(), inf_ms, skipped, err)) {
                logf("[FAIL] stream chunk %d: %s\n", n_chunks, err.c_str()); if (lf) fclose(lf); return 6;
            }
            if (!skipped) {
                mv::StageTimings tm = pipe.last_timings();
                sum_inf += inf_ms; ++n_active;
                logf("  [chunk %2d] inf=%.1f ms (content=%.1f reg=%.1f cfm=%.1f voc=%.1f)\n",
                     n_chunks, inf_ms, tm.cv_ms, tm.idx_ms, tm.f0_ms, tm.gen_ms);
            } else {
                logf("  [chunk %2d] silence skipped\n", n_chunks);
            }
            full_out.insert(full_out.end(), chunk_out_48k.begin(), chunk_out_48k.end());
            ++n_chunks;
        }
        if (!mv::write_wav_mono_16(out_wav, full_out.data(), full_out.size(), 48000, err)) {
            logf("[FAIL] write_wav_mono_16: %s\n", err.c_str()); if (lf) fclose(lf); return 7;
        }
        if (n_active > 0) logf("[summary] stream chunks=%d active=%d avg_inf=%.1f ms -> %s\n", n_chunks, n_active, sum_inf / n_active, out_wav.c_str());
    }
    logf("[PASS] self-test-seedvc completed cleanly.\n");
    if (lf) fclose(lf);
    return 0;
}

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);

    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) args.push_back(mv::utf8_from_wide(argv[i]));
    if (argv) LocalFree(argv);

    const std::string exe_dir = mv::get_exe_dir();
    bool force_cpu = false;
    bool force_dml = false;
    bool smoke_ui = false;
    bool do_self_test = false;
    bool do_self_test_stream = false;
    bool do_self_test_seedvc = false;
    bool seed_stream_mode = false;
    bool preview_seedvc = false;
    int st_steps = 12;
    float st_pitch = 12.0f;
    std::string st_in, st_out_dir, st_voice_id;
    std::string screenshot_path;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--cpu") force_cpu = true;
        else if (args[i] == "--dml") force_dml = true;
        else if (args[i] == "--smoke-ui") smoke_ui = true;
        else if (args[i] == "--stream") seed_stream_mode = true;
        else if (args[i] == "--preview-seedvc") preview_seedvc = true;
        else if (args[i] == "--steps" && i + 1 < args.size()) st_steps = std::atoi(args[++i].c_str());
        else if (args[i] == "--screenshot" && i + 1 < args.size()) screenshot_path = args[++i];
        else if (args[i] == "--pitch" && i + 1 < args.size()) st_pitch = static_cast<float>(std::atof(args[++i].c_str()));
        else if (args[i] == "--self-test" && i + 2 < args.size()) {
            do_self_test = true;
            st_in = args[++i];
            st_out_dir = args[++i];
        } else if (args[i] == "--self-test-stream" && i + 2 < args.size()) {
            do_self_test_stream = true;
            st_in = args[++i];
            st_out_dir = args[++i];
            if (i + 1 < args.size() && !args[i + 1].empty() && args[i + 1][0] != '-') {
                st_voice_id = args[++i];
            }
        } else if (args[i] == "--self-test-seedvc" && i + 2 < args.size()) {
            do_self_test_seedvc = true;
            st_in = args[++i];
            st_out_dir = args[++i];
            if (i + 1 < args.size() && !args[i + 1].empty() && args[i + 1][0] != '-') {
                st_voice_id = args[++i];
            }
        }
    }
    if (do_self_test) {
        attach_console_for_cli();
        mv::ComputeBackend b = force_cpu ? mv::ComputeBackend::Cpu : (force_dml ? mv::ComputeBackend::DirectML : mv::ComputeBackend::Auto);
        int rc = run_self_test(exe_dir, st_in, st_out_dir, b);
        CoUninitialize();
        return rc;
    }
    if (do_self_test_stream) {
        attach_console_for_cli();
        mv::ComputeBackend b = force_cpu ? mv::ComputeBackend::Cpu : (force_dml ? mv::ComputeBackend::DirectML : mv::ComputeBackend::Auto);
        int rc = run_self_test_stream(exe_dir, st_in, st_out_dir, st_voice_id, st_pitch, b);
        CoUninitialize();
        return rc;
    }
    if (do_self_test_seedvc) {
        attach_console_for_cli();
        mv::ComputeBackend b = force_cpu ? mv::ComputeBackend::Cpu : (force_dml ? mv::ComputeBackend::DirectML : mv::ComputeBackend::Auto);
        int rc = run_self_test_seedvc(exe_dir, st_in, st_out_dir, st_voice_id, st_steps, seed_stream_mode, b);
        CoUninitialize();
        return rc;
    }

    AppState app;
    g_app = &app;
    app.hinst = hInstance;
    app.exe_dir = exe_dir;
    app.config_path = exe_dir + "\\config.json";
    app.voices_dir = exe_dir + "\\models\\voices";
    app.presets_dir = exe_dir + "\\presets";
    app.smoke_ui = smoke_ui;
    app.screenshot_path = screenshot_path;
    app.preview_mode = !screenshot_path.empty();

    mv::load_app_config(app.config_path, app.cfg);
    if (!screenshot_path.empty()) {
        app.cfg.compact_mode = false;
        if (preview_seedvc) {
            app.cfg.voice.engine = mv::VoiceEngine::SeedVcV2;
            app.status_text = "Seed-VC v2 • DiT • Студийный";
        } else {
            app.status_text = "Auto • FCPE • GTCRN";
        }
    }
    app.voices = mv::scan_voices(app.voices_dir);
    app.presets = mv::scan_presets(app.presets_dir);
    bool found_active = false;
    for (const auto& v : app.voices) if (v.id == app.cfg.active_voice_id) found_active = true;
    if (!found_active && !app.voices.empty()) app.cfg.active_voice_id = app.voices[0].id;
    if (app.cfg.output_device_name.empty() && app.audio.has_virtual_cable()) {
        app.cfg.output_device_name = app.audio.detected_virtual_cable_name();
    }

    HDC hdc = GetDC(nullptr);
    if (hdc) { app.dpi = std::max(1.0f, static_cast<float>(GetDeviceCaps(hdc, LOGPIXELSX)) / 96.0f); ReleaseDC(nullptr, hdc); }

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = CreateSolidBrush(RGB(5, 5, 7));
    wc.hIcon = LoadIconW(hInstance, MAKEINTRESOURCEW(101));
    wc.hIconSm = wc.hIcon;
    wc.lpszClassName = L"6mChangerWV2Class";
    RegisterClassExW(&wc);

    int win_w = 1300, win_h = 845;
    compute_target_size(app.cfg.compact_mode, app.dpi, win_w, win_h);
    RECT work{}; SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    int px = work.left + std::max(0, static_cast<int>((work.right - work.left - win_w) / 2));
    int py = work.top + std::max(0, static_cast<int>((work.bottom - work.top - win_h) / 2));

    app.hwnd = CreateWindowExW(
        0, wc.lpszClassName, L"6m changer",
        WS_POPUP | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU,
        px, py, win_w, win_h, nullptr, nullptr, hInstance, nullptr
    );
    if (!app.hwnd) { g_app = nullptr; CoUninitialize(); return 1; }

    BOOL dark_mode = TRUE;
    DwmSetWindowAttribute(app.hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark_mode, sizeof(dark_mode));
    DWORD corner = DWMWCP_ROUND;
    DwmSetWindowAttribute(app.hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, &corner, sizeof(corner));
    MARGINS m = {1, 1, 1, 1};
    DwmExtendFrameIntoClientArea(app.hwnd, &m);

    ShowWindow(app.hwnd, SW_SHOWDEFAULT);
    UpdateWindow(app.hwnd);
    add_tray_icon(app.hwnd);

    wchar_t local_app[MAX_PATH]{};
    GetEnvironmentVariableW(L"LOCALAPPDATA", local_app, MAX_PATH);
    std::wstring user_data = std::wstring(local_app) + L"\\6m changer\\WebView2";
    std::wstring ui_dir = mv::wide_from_utf8(exe_dir + "\\ui");

    std::string wv_err;
    if (!app.webview.initialize(
            app.hwnd, user_data, ui_dir,
            handle_js_message,
            [&]() {
                push_state_json();
                push_telemetry_json();
                SetTimer(app.hwnd, TIMER_TELEMETRY, 33, nullptr);
                if (!app.screenshot_path.empty()) {
                    SetTimer(app.hwnd, TIMER_SCREENSHOT, 700, nullptr);
                } else if (app.smoke_ui) {
                    SetTimer(app.hwnd, TIMER_SCREENSHOT, 500, nullptr);
                } else {
                    if (app.cfg.voice.engine == mv::VoiceEngine::SeedVcV2 &&
                        mv::SeedVcEngine::is_installed(app.exe_dir + "\\models\\seed_vc")) {
                        start_seed_vc_load(true);
                    } else {
                        start_model_load(app.cfg.active_voice_id, true);
                    }
                }
            },
            wv_err)) {
        MessageBoxW(app.hwnd, mv::wide_from_utf8(wv_err).c_str(), L"MonoVoice — Ошибка WebView2", MB_ICONERROR);
        g_app = nullptr;
        CoUninitialize();
        return 1;
    }

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    KillTimer(app.hwnd, TIMER_TELEMETRY);
    app.webview.shutdown();
    g_app = nullptr;
    UnregisterClassW(wc.lpszClassName, hInstance);
    CoUninitialize();
    return 0;
}
