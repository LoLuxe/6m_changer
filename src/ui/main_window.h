#pragma once

#include "ai/vc_pipeline.h"
#include "audio/audio_engine.h"
#include "config/app_config.h"
#include "ui/theme.h"

#include <windows.h>
#include <string>
#include <vector>
#include <mutex>
#include <atomic>
#include <thread>
#include <functional>

namespace mv {

enum class NavTab {
    Voice = 0,
    Audio = 1,
    Presets = 2,
    FileConvert = 3
};

class MainWindow {
public:
    MainWindow(VcPipeline& pipeline, AudioEngine& audio, AppConfig& cfg, const std::string& exe_dir);
    ~MainWindow();

    void initialize_async();
    void render(const AppFonts& fonts, const ImVec2& display_size);

    // Hit-testing helper for native Win32 WM_NCHITTEST -> HTCAPTION dragging
    bool is_in_titlebar_drag_area(POINT client_pt) const;

    void set_compact_mode_callback(std::function<void(bool)> cb) { on_compact_changed_ = std::move(cb); }
    void set_minimize_to_tray_callback(std::function<void()> cb) { on_minimize_tray_ = std::move(cb); }
    void set_window_minimize_callback(std::function<void()> cb) { on_win_minimize_ = std::move(cb); }
    void set_window_toggle_max_callback(std::function<void()> cb) { on_win_toggle_max_ = std::move(cb); }
    void set_window_close_callback(std::function<void()> cb) { on_win_close_ = std::move(cb); }
    void set_is_maximized_callback(std::function<bool()> cb) { is_maximized_ = std::move(cb); }

    void set_preview_mode(bool enabled) { preview_mode_ = enabled; }

    void select_voice_by_index(size_t idx);
    void toggle_conversion();

private:
    void render_titlebar(const AppFonts& fonts, float width, bool compact);
    void render_sidebar(const AppFonts& fonts, float width, float height);
    void render_compact(const AppFonts& fonts, const ImVec2& display_size);
    void render_voice_tab(const AppFonts& fonts);
    void render_audio_tab(const AppFonts& fonts);
    void render_presets_tab(const AppFonts& fonts);
    void render_file_tab(const AppFonts& fonts);

    VisualTelemetry get_display_telemetry() const;

    void start_model_load(const std::string& voice_id, bool reload_base);
    void restart_audio_stream();
    void save_config_now();
    void start_wav_convert();
    std::string pick_file_dialog(bool save, const wchar_t* filter, const wchar_t* default_ext);

    VcPipeline& pipeline_;
    AudioEngine& audio_;
    AppConfig& cfg_;
    std::string exe_dir_;
    std::string config_path_;
    std::string voices_dir_;
    std::string presets_dir_;

    std::vector<VoiceProfile> voices_;
    std::vector<Preset> presets_;
    NavTab active_tab_ = NavTab::Voice;
    bool advanced_open_ = false;
    bool preview_mode_ = false;

    // Cached titlebar drag rect (client coordinates)
    float titlebar_height_ = 48.0f;
    float titlebar_buttons_left_x_ = 900.0f;

    std::mutex status_mutex_;
    std::string status_text_ = "Инициализация...";
    std::string error_text_;
    std::atomic<bool> loading_models_{false};
    std::thread load_thread_;

    // Presets UI state
    char new_preset_name_[96]{};
    char new_preset_desc_[160]{};

    // File converter UI state
    char wav_in_path_[512]{};
    char wav_out_path_[512]{};
    std::atomic<bool> converting_wav_{false};
    std::string wav_status_;
    std::thread wav_thread_;

    // Live recorder UI state
    std::string rec_status_;

    std::function<void(bool)> on_compact_changed_;
    std::function<void()> on_minimize_tray_;
    std::function<void()> on_win_minimize_;
    std::function<void()> on_win_toggle_max_;
    std::function<void()> on_win_close_;
    std::function<bool()> is_maximized_;
};

} // namespace mv
