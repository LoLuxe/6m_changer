#include "ui/main_window.h"
#include "ui/widgets.h"

#include <commdlg.h>
#include <shellapi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace mv {

MainWindow::MainWindow(VcPipeline& pipeline, AudioEngine& audio, AppConfig& cfg, const std::string& exe_dir)
    : pipeline_(pipeline), audio_(audio), cfg_(cfg), exe_dir_(exe_dir) {
    config_path_ = exe_dir_ + "\\config.json";
    voices_dir_ = exe_dir_ + "\\models\\voices";
    presets_dir_ = exe_dir_ + "\\presets";

    voices_ = scan_voices(voices_dir_);
    presets_ = scan_presets(presets_dir_);

    bool found = false;
    for (const auto& v : voices_) {
        if (v.id == cfg_.active_voice_id) { found = true; break; }
    }
    if (!found && !voices_.empty()) {
        cfg_.active_voice_id = voices_[0].id;
    }

    if (cfg_.output_device_name.empty() && audio_.has_virtual_cable()) {
        cfg_.output_device_name = audio_.detected_virtual_cable_name();
    }
}

MainWindow::~MainWindow() {
    if (load_thread_.joinable()) load_thread_.join();
    if (wav_thread_.joinable()) wav_thread_.join();
    save_config_now();
}

void MainWindow::initialize_async() {
    start_model_load(cfg_.active_voice_id, true);
}

bool MainWindow::is_in_titlebar_drag_area(POINT client_pt) const {
    return client_pt.y >= 0 &&
           static_cast<float>(client_pt.y) <= titlebar_height_ &&
           static_cast<float>(client_pt.x) < titlebar_buttons_left_x_;
}

VisualTelemetry MainWindow::get_display_telemetry() const {
    VisualTelemetry tel = audio_.get_telemetry();
    if (preview_mode_) {
        for (size_t i = 0; i < VisualTelemetry::kWavePoints; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(VisualTelemetry::kWavePoints - 1);
            float env = std::sin(t * 3.14159265f);
            env = env * env * (0.45f + 0.55f * std::sin(t * 17.0f) * std::sin(t * 17.0f));
            tel.wave_in[i] = env * 0.42f * std::sin(t * 38.0f);
            tel.wave_out[i] = env * 0.68f * (0.72f * std::sin(t * 76.0f + 0.3f) + 0.28f * std::sin(t * 152.0f));
        }
        for (size_t b = 0; b < VisualTelemetry::kSpecBars; ++b) {
            float x = static_cast<float>(b) / static_cast<float>(VisualTelemetry::kSpecBars - 1);
            float peak1 = std::exp(-std::pow((x - 0.22f) / 0.14f, 2.0f));
            float peak2 = 0.72f * std::exp(-std::pow((x - 0.50f) / 0.18f, 2.0f));
            float peak3 = 0.40f * std::exp(-std::pow((x - 0.78f) / 0.16f, 2.0f));
            tel.spec_out[b] = std::clamp(0.08f + peak1 * 0.80f + peak2 * 0.60f + peak3 * 0.42f, 0.0f, 1.0f);
        }
        tel.vu_in_db = -19.0f;
        tel.peak_in_db = -12.0f;
        tel.vu_out_db = -14.0f;
        tel.peak_out_db = -7.0f;
        tel.inference_ms = 52.4f;
        tel.latency_ms = 212.0f;
        tel.running = true;
    }
    return tel;
}

void MainWindow::start_model_load(const std::string& voice_id, bool reload_base) {
    if (loading_models_.exchange(true)) return;
    if (load_thread_.joinable()) load_thread_.join();

    VoiceProfile target;
    bool ok_find = false;
    for (const auto& v : voices_) {
        if (v.id == voice_id) { target = v; ok_find = true; break; }
    }
    if (!ok_find && !voices_.empty()) target = voices_[0];

    const ComputeBackend backend = cfg_.backend;
    const int gpu_idx = cfg_.gpu_adapter_index;
    const std::string base_dir = exe_dir_ + "\\models\\base";

    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        error_text_.clear();
        status_text_ = reload_base ? "Загрузка нейросетей..." : ("Загрузка: " + target.name + "...");
    }

    load_thread_ = std::thread([this, target, reload_base, backend, gpu_idx, base_dir, ok_find]() {
        std::string err;
        if (!pipeline_.runtime().is_ready()) {
            if (!pipeline_.init_runtime(err)) {
                std::lock_guard<std::mutex> lock(status_mutex_);
                error_text_ = err;
                status_text_ = "Ошибка ONNX Runtime";
                loading_models_.store(false);
                return;
            }
        }
        if (reload_base) {
            if (!pipeline_.load_base_models(base_dir, backend, gpu_idx, err)) {
                std::lock_guard<std::mutex> lock(status_mutex_);
                error_text_ = err;
                status_text_ = "Ошибка загрузки базовых моделей";
                loading_models_.store(false);
                return;
            }
        }
        if (ok_find) {
            {
                std::lock_guard<std::mutex> lock(status_mutex_);
                status_text_ = "Загрузка: " + target.name + "...";
            }
            if (!pipeline_.load_voice(target, backend, gpu_idx, err)) {
                std::lock_guard<std::mutex> lock(status_mutex_);
                error_text_ = err;
                status_text_ = "Ошибка загрузки голоса";
                loading_models_.store(false);
                return;
            }
        } else {
            std::lock_guard<std::mutex> lock(status_mutex_);
            error_text_ = "В папке models/voices не найдено ни одной модели .onnx";
            status_text_ = "Модели не найдены";
            loading_models_.store(false);
            return;
        }

        if (!audio_.is_running()) {
            std::string aerr;
            if (!audio_.start(cfg_, aerr)) {
                std::lock_guard<std::mutex> lock(status_mutex_);
                error_text_ = aerr;
            }
        }

        {
            std::lock_guard<std::mutex> lock(status_mutex_);
            status_text_ = pipeline_.active_backend();
        }
        loading_models_.store(false);
    });
}

void MainWindow::restart_audio_stream() {
    std::string err;
    if (!audio_.start(cfg_, err)) {
        std::lock_guard<std::mutex> lock(status_mutex_);
        error_text_ = err;
    } else {
        std::lock_guard<std::mutex> lock(status_mutex_);
        error_text_.clear();
    }
    save_config_now();
}

void MainWindow::save_config_now() {
    save_app_config(config_path_, cfg_);
}

void MainWindow::select_voice_by_index(size_t idx) {
    if (idx >= voices_.size() || loading_models_.load()) return;
    if (cfg_.active_voice_id == voices_[idx].id && pipeline_.is_ready()) return;
    cfg_.active_voice_id = voices_[idx].id;
    save_config_now();
    if (!preview_mode_) {
        start_model_load(cfg_.active_voice_id, false);
    }
}

void MainWindow::toggle_conversion() {
    cfg_.conversion_enabled = !cfg_.conversion_enabled;
    audio_.update_settings(cfg_.voice, cfg_.conversion_enabled, cfg_.monitor_enabled, cfg_.monitor_volume);
    save_config_now();
}

std::string MainWindow::pick_file_dialog(bool save, const wchar_t* filter, const wchar_t* default_ext) {
    wchar_t buf[MAX_PATH * 2]{};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(buf));
    ofn.lpstrDefExt = default_ext;
    ofn.Flags = OFN_NOCHANGEDIR | (save ? OFN_OVERWRITEPROMPT : (OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST));
    BOOL ok = save ? GetSaveFileNameW(&ofn) : GetOpenFileNameW(&ofn);
    if (!ok) return {};
    return utf8_from_wide(buf);
}

void MainWindow::start_wav_convert() {
    if (converting_wav_.exchange(true)) return;
    if (wav_thread_.joinable()) wav_thread_.join();

    std::string in_p = wav_in_path_;
    std::string out_p = wav_out_path_;
    VoiceSettings s = cfg_.voice;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        wav_status_ = "Обработка файла...";
    }

    wav_thread_ = std::thread([this, in_p, out_p, s]() {
        float ms = 0.0f;
        std::string err;
        bool ok = pipeline_.convert_wav_file(in_p, out_p, s, ms, err);
        {
            std::lock_guard<std::mutex> lock(status_mutex_);
            if (ok) {
                char b[128];
                std::snprintf(b, sizeof(b), "Готово за %.2f с — файл сохранён.", ms / 1000.0f);
                wav_status_ = b;
            } else {
                wav_status_ = "Ошибка: " + err;
            }
        }
        converting_wav_.store(false);
    });
}

void MainWindow::render(const AppFonts& f, const ImVec2& display_size) {
    if (cfg_.compact_mode) {
        render_compact(f, display_size);
        return;
    }

    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(display_size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 0));
    ImGui::Begin("##RootWindow", nullptr,
        ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollbar);
    ImGui::PopStyleVar(2);

    const float tb_h = f.s(50.0f);
    titlebar_height_ = tb_h;
    render_titlebar(f, display_size.x, false);

    const float body_h = display_size.y - tb_h;
    const float sidebar_w = std::clamp(f.s(306.0f), display_size.x * 0.235f, f.s(332.0f));

    render_sidebar(f, sidebar_w, body_h);
    ImGui::SameLine(0, 0);

    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImColor(Palette::BgCanvas).Value);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(f.s(26), f.s(18)));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(f.s(10), f.s(9)));
    ImGui::BeginChild("##MainCanvas", ImVec2(display_size.x - sidebar_w, body_h), ImGuiChildFlags_AlwaysUseWindowPadding);

    // Optional error or loading banner
    std::string err_copy, status_copy;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        err_copy = error_text_;
        status_copy = status_text_;
    }
    if (!err_copy.empty()) {
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImColor(Palette::BgElevated).Value);
        ImGui::PushStyleColor(ImGuiCol_Border, ImColor(Palette::White).Value);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(f.s(16), f.s(12)));
        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, f.s(12));
        ImGui::BeginChild("##ErrBanner", ImVec2(0, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);
        ImGui::PushFont(f.semibold);
        ImGui::TextWrapped("Внимание: %s", err_copy.c_str());
        ImGui::PopFont();
        ImGui::EndChild();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor(2);
        ImGui::Spacing();
    } else if (loading_models_.load()) {
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImColor(Palette::BgCard).Value);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(f.s(16), f.s(12)));
        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, f.s(12));
        ImGui::BeginChild("##LoadBanner", ImVec2(0, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);
        ImGui::TextColored(ImColor(Palette::TextPrimary), "%s", status_copy.c_str());
        ImGui::EndChild();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor();
        ImGui::Spacing();
    }

    switch (active_tab_) {
        case NavTab::Voice:       render_voice_tab(f); break;
        case NavTab::Audio:       render_audio_tab(f); break;
        case NavTab::Presets:     render_presets_tab(f); break;
        case NavTab::FileConvert: render_file_tab(f); break;
    }

    ImGui::Dummy(ImVec2(0, f.s(12)));
    ImGui::EndChild();
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor();

    // Crisp outer 1px rounded hairline frame when not maximized
    if (!is_maximized_ || !is_maximized_()) {
        ImDrawList* fdl = ImGui::GetForegroundDrawList();
        fdl->AddRect(ImVec2(0.5f, 0.5f), ImVec2(display_size.x - 0.5f, display_size.y - 0.5f),
                     Palette::BorderHover, f.s(10.0f), 0, 1.0f);
    }

    ImGui::End();
}

void MainWindow::render_titlebar(const AppFonts& f, float width, bool compact) {
    const float h = compact ? f.s(44.0f) : f.s(50.0f);
    titlebar_height_ = h;

    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImColor(Palette::BgChrome).Value);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::BeginChild("##TopBar", ImVec2(width, h), false, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 p = ImGui::GetWindowPos();

    // Hairline bottom divider
    dl->AddLine(ImVec2(p.x, p.y + h - 1.0f), ImVec2(p.x + width, p.y + h - 1.0f), Palette::Border, 1.0f);

    // Logo mark + title
    float logo_r = compact ? f.s(10.0f) : f.s(12.0f);
    widgets::draw_logo_mark(dl, ImVec2(p.x + f.s(22) + logo_r * 0.4f, p.y + h * 0.5f), logo_r);
    float text_x = p.x + f.s(22) + logo_r * 1.9f;
    ImFont* tf = compact ? f.bold : f.bold;
    ImVec2 ts = tf->CalcTextSizeA(tf->LegacySize, FLT_MAX, 0.0f, "MonoVoice");
    dl->AddText(tf, tf->LegacySize, ImVec2(text_x, p.y + (h - ts.y) * 0.5f), Palette::White, "MonoVoice");

    if (!compact) {
        // Subtle monochrome badge next to title
        float bx = text_x + ts.x + f.s(12.0f);
        const char* badge = "RVC v2 • ONNX";
        ImVec2 bs = f.small->CalcTextSizeA(f.small->LegacySize, FLT_MAX, 0.0f, badge);
        float bw = bs.x + f.s(16.0f);
        float bh = f.s(22.0f);
        float by = p.y + (h - bh) * 0.5f;
        dl->AddRectFilled(ImVec2(bx, by), ImVec2(bx + bw, by + bh), Palette::BgElevated, bh * 0.5f);
        dl->AddRect(ImVec2(bx, by), ImVec2(bx + bw, by + bh), Palette::Border, bh * 0.5f);
        dl->AddText(f.small, f.small->LegacySize, ImVec2(bx + f.s(8.0f), by + (bh - bs.y) * 0.5f), Palette::TextSecondary, badge);
    }

    // Right-aligned custom vector window buttons
    const float btn_w = f.s(40.0f);
    const float btn_h = f.s(30.0f);
    const float gap = f.s(4.0f);
    const float right_pad = f.s(10.0f);
    const int n_btns = compact ? 2 : 5;
    float total_btns_w = n_btns * btn_w + (n_btns - 1) * gap;
    float bx_start = width - right_pad - total_btns_w;
    titlebar_buttons_left_x_ = bx_start - f.s(6.0f);

    // Live status pill just left of the window buttons (normal mode)
    if (!compact) {
        std::string status_lbl;
        if (preview_mode_) status_lbl = "DirectML • RTX 5070 / GPU";
        else if (loading_models_.load()) status_lbl = "Загрузка моделей...";
        else if (pipeline_.is_ready()) status_lbl = pipeline_.active_backend();
        else status_lbl = "Ожидание...";

        if (status_lbl.size() > 36) status_lbl = status_lbl.substr(0, 33) + "...";
        ImVec2 ss = f.small->CalcTextSizeA(f.small->LegacySize, FLT_MAX, 0.0f, status_lbl.c_str());
        float pill_w = ss.x + f.s(32.0f);
        float pill_h = f.s(26.0f);
        float px = bx_start - pill_w - f.s(16.0f);
        if (px > text_x + ts.x + f.s(140.0f)) {
            float py = p.y + (h - pill_h) * 0.5f;
            dl->AddRectFilled(ImVec2(px, py), ImVec2(px + pill_w, py + pill_h), Palette::BgCard, pill_h * 0.5f);
            dl->AddRect(ImVec2(px, py), ImVec2(px + pill_w, py + pill_h), Palette::Border, pill_h * 0.5f);
            bool active_dot = preview_mode_ || (cfg_.conversion_enabled && pipeline_.is_ready());
            dl->AddCircleFilled(ImVec2(px + f.s(12.0f), py + pill_h * 0.5f), f.s(3.8f),
                                active_dot ? Palette::White : Palette::TextDim, 14);
            dl->AddText(f.small, f.small->LegacySize, ImVec2(px + f.s(22.0f), py + (pill_h - ss.y) * 0.5f),
                        Palette::TextSecondary, status_lbl.c_str());
        }
    }

    float by = (h - btn_h) * 0.5f;
    float cx = bx_start;
    if (compact) {
        ImGui::SetCursorPos(ImVec2(cx, by));
        if (widgets::titlebar_button("##wb_exp", widgets::WinBtnIcon::Expand, f, "Развернуть")) {
            cfg_.compact_mode = false;
            if (on_compact_changed_) on_compact_changed_(false);
            save_config_now();
        }
        cx += btn_w + gap;
        ImGui::SetCursorPos(ImVec2(cx, by));
        if (widgets::titlebar_button("##wb_cls", widgets::WinBtnIcon::Close, f, "Закрыть")) {
            if (on_win_close_) on_win_close_();
        }
    } else {
        ImGui::SetCursorPos(ImVec2(cx, by));
        if (widgets::titlebar_button("##wb_cmp", widgets::WinBtnIcon::Compact, f, "Компактный режим")) {
            cfg_.compact_mode = true;
            if (on_compact_changed_) on_compact_changed_(true);
            save_config_now();
        }
        cx += btn_w + gap;
        ImGui::SetCursorPos(ImVec2(cx, by));
        if (widgets::titlebar_button("##wb_try", widgets::WinBtnIcon::Tray, f, "Свернуть в трей")) {
            if (on_minimize_tray_) on_minimize_tray_();
        }
        cx += btn_w + gap;
        ImGui::SetCursorPos(ImVec2(cx, by));
        if (widgets::titlebar_button("##wb_min", widgets::WinBtnIcon::Minimize, f, "Свернуть")) {
            if (on_win_minimize_) on_win_minimize_();
        }
        cx += btn_w + gap;
        bool maxed = is_maximized_ ? is_maximized_() : false;
        ImGui::SetCursorPos(ImVec2(cx, by));
        if (widgets::titlebar_button("##wb_max", maxed ? widgets::WinBtnIcon::Restore : widgets::WinBtnIcon::Maximize,
                                     f, maxed ? "Восстановить" : "Развернуть")) {
            if (on_win_toggle_max_) on_win_toggle_max_();
        }
        cx += btn_w + gap;
        ImGui::SetCursorPos(ImVec2(cx, by));
        if (widgets::titlebar_button("##wb_cls", widgets::WinBtnIcon::Close, f, "Закрыть")) {
            if (on_win_close_) on_win_close_();
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();
}

void MainWindow::render_sidebar(const AppFonts& f, float width, float height) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImColor(Palette::BgChrome).Value);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(f.s(18), f.s(20)));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(f.s(8), f.s(10)));
    ImGui::BeginChild("##Sidebar", ImVec2(width, height), ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 sp = ImGui::GetWindowPos();
    dl->AddLine(ImVec2(sp.x + width - 1.0f, sp.y), ImVec2(sp.x + width - 1.0f, sp.y + height), Palette::Border, 1.0f);

    // Hero Power Pill
    const char* pwr_lbl = cfg_.conversion_enabled ? "Голос ВКЛ" : "Обход (микрофон)";
    if (widgets::pill_button(pwr_lbl, cfg_.conversion_enabled, f, ImVec2(-1, f.s(46)))) {
        toggle_conversion();
    }

    ImGui::Spacing();
    ImGui::PushFont(f.small);
    ImGui::TextColored(ImColor(Palette::TextDim), "ГОЛОСА (RVC v2)");
    ImGui::PopFont();

    // Voice selector cards
    const char* monograms[2] = {"А", "М"};
    for (size_t i = 0; i < voices_.size(); ++i) {
        const auto& v = voices_[i];
        bool selected = (v.id == cfg_.active_voice_id);
        ImGui::PushID(static_cast<int>(i));

        ImVec2 cp = ImGui::GetCursorScreenPos();
        float cw = ImGui::GetContentRegionAvail().x;
        float ch = f.s(92.0f);
        bool clicked = ImGui::InvisibleButton("##vcard", ImVec2(cw, ch));
        bool hov = ImGui::IsItemHovered();

        ImU32 bg = selected ? Palette::White : (hov ? Palette::BgElevated : Palette::BgCard);
        ImU32 border = selected ? Palette::White : (hov ? Palette::BorderHover : Palette::Border);
        ImU32 name_col = selected ? Palette::Ink : Palette::TextPrimary;
        ImU32 desc_col = selected ? IM_COL32(72, 72, 80, 255) : Palette::TextSecondary;

        dl->AddRectFilled(cp, ImVec2(cp.x + cw, cp.y + ch), bg, f.s(14.0f));
        dl->AddRect(cp, ImVec2(cp.x + cw, cp.y + ch), border, f.s(14.0f), 0, 1.0f);

        // Circular monogram badge
        float mr = f.s(19.0f);
        ImVec2 mc(cp.x + f.s(14.0f) + mr, cp.y + ch * 0.5f);
        dl->AddCircleFilled(mc, mr, selected ? Palette::Ink : Palette::BgElevated, 28);
        if (!selected) dl->AddCircle(mc, mr, Palette::BorderHover, 28, 1.0f);
        const char* mono = (i < 2) ? monograms[i] : "G";
        ImVec2 ms = f.bold->CalcTextSizeA(f.bold->LegacySize, FLT_MAX, 0.0f, mono);
        dl->AddText(f.bold, f.bold->LegacySize, ImVec2(mc.x - ms.x * 0.5f, mc.y - ms.y * 0.5f),
                    selected ? Palette::White : Palette::TextPrimary, mono);

        // Title + wrapped description
        float tx = mc.x + mr + f.s(12.0f);
        float max_tw = (cp.x + cw) - tx - f.s(14.0f);
        std::string short_name = v.name;
        dl->AddText(f.semibold, f.semibold->LegacySize, ImVec2(tx, cp.y + f.s(15.0f)), name_col, short_name.c_str());
        std::string desc = v.description.empty() ? "Локальная модель RVC v2" : v.description;
        dl->AddText(f.small, f.small->LegacySize, ImVec2(tx, cp.y + f.s(40.0f)), desc_col, desc.c_str(), nullptr, max_tw);

        if (selected) {
            widgets::draw_check_badge(dl, ImVec2(cp.x + cw - f.s(18.0f), cp.y + f.s(22.0f)), f.s(9.5f), Palette::Ink, Palette::White);
        }

        if (clicked && !selected && !loading_models_.load()) {
            select_voice_by_index(i);
        }
        ImGui::PopID();
    }

    if (ImGui::Button("+  Обновить папку моделей", ImVec2(-1, f.s(34)))) {
        voices_ = scan_voices(voices_dir_);
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    ImGui::PushFont(f.small);
    ImGui::TextColored(ImColor(Palette::TextDim), "РАЗДЕЛЫ");
    ImGui::PopFont();

    auto nav_item = [&](const char* label, widgets::NavIcon icon, NavTab tab) {
        bool sel = (active_tab_ == tab);
        ImVec2 np = ImGui::GetCursorScreenPos();
        float nw = ImGui::GetContentRegionAvail().x;
        float nh = f.s(42.0f);
        bool clicked = ImGui::InvisibleButton(label, ImVec2(nw, nh));
        bool hov = ImGui::IsItemHovered();

        if (sel) {
            dl->AddRectFilled(np, ImVec2(np.x + nw, np.y + nh), Palette::BgElevated, f.s(11.0f));
            dl->AddRect(np, ImVec2(np.x + nw, np.y + nh), Palette::BorderHover, f.s(11.0f));
        } else if (hov) {
            dl->AddRectFilled(np, ImVec2(np.x + nw, np.y + nh), IM_COL32(28, 28, 33, 255), f.s(11.0f));
        }
        ImU32 ic = sel ? Palette::White : (hov ? Palette::TextPrimary : Palette::TextSecondary);
        widgets::draw_nav_icon(dl, icon, ImVec2(np.x + f.s(22.0f), np.y + nh * 0.5f), f.s(18.0f), ic);
        ImFont* fn = sel ? f.semibold : f.regular;
        ImVec2 ls = fn->CalcTextSizeA(fn->LegacySize, FLT_MAX, 0.0f, label);
        dl->AddText(fn, fn->LegacySize, ImVec2(np.x + f.s(44.0f), np.y + (nh - ls.y) * 0.5f), ic, label);

        if (clicked) active_tab_ = tab;
    };

    nav_item("Голос и тембр", widgets::NavIcon::VoiceWave, NavTab::Voice);
    nav_item("Аудио и Discord", widgets::NavIcon::Audio, NavTab::Audio);
    nav_item("Пресеты", widgets::NavIcon::Presets, NavTab::Presets);
    nav_item("Файл (WAV)", widgets::NavIcon::File, NavTab::FileConvert);

    // Subtle footer tip
    float foot_y = height - f.s(66.0f);
    if (ImGui::GetCursorPosY() < foot_y) ImGui::SetCursorPosY(foot_y);
    ImGui::PushFont(f.small);
    ImGui::TextColored(ImColor(Palette::TextDim), "2× клик по ползунку = сброс");
    ImGui::TextColored(ImColor(Palette::TextDim), "Портативный режим • DirectML");
    ImGui::PopFont();

    ImGui::EndChild();
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor();
}

void MainWindow::render_compact(const AppFonts& f, const ImVec2& display_size) {
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(display_size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 0));
    ImGui::Begin("##CompactRoot", nullptr,
        ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar);
    ImGui::PopStyleVar(2);

    render_titlebar(f, display_size.x, true);

    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImColor(Palette::BgCanvas).Value);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(f.s(18), f.s(16)));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::BeginChild("##CompactBody", ImVec2(display_size.x, display_size.y - f.s(44.0f)), ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);

    VisualTelemetry tel = get_display_telemetry();
    float avail = ImGui::GetContentRegionAvail().x;
    float gap = f.s(10.0f);
    float bw = (avail - gap * 2.0f) / 3.0f;

    if (widgets::pill_button(cfg_.conversion_enabled ? "ВКЛ" : "ВЫКЛ", cfg_.conversion_enabled, f, ImVec2(bw, f.s(40)))) {
        toggle_conversion();
    }
    for (size_t i = 0; i < std::min<size_t>(2, voices_.size()); ++i) {
        ImGui::SameLine(0, gap);
        bool sel = (voices_[i].id == cfg_.active_voice_id);
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), i == 0 ? "Алиса" : "Мита");
        if (widgets::pill_button(lbl, sel, f, ImVec2(bw, f.s(40)))) {
            select_voice_by_index(i);
        }
    }

    ImGui::Spacing();
    widgets::draw_vu_meter("Выход (женский голос)", tel.vu_out_db, tel.peak_out_db, f);

    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();

    ImDrawList* fdl = ImGui::GetForegroundDrawList();
    fdl->AddRect(ImVec2(0.5f, 0.5f), ImVec2(display_size.x - 0.5f, display_size.y - 0.5f),
                 Palette::BorderHover, f.s(10.0f), 0, 1.0f);
    ImGui::End();
}

void MainWindow::render_voice_tab(const AppFonts& f) {
    VisualTelemetry tel = get_display_telemetry();
    bool dirty = false;

    ImGui::PushFont(f.title);
    ImGui::TextColored(ImColor(Palette::White), "Настройка голоса");
    ImGui::PopFont();
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() - f.s(4.0f));
    ImGui::TextColored(ImColor(Palette::TextSecondary), "Реалистичное преобразование тембра и интонации в реальном времени");
    ImGui::Spacing();

    // Card 1: Live Visualizer + VU + Telemetry Pills
    widgets::begin_card("##VisCard", f);
    widgets::draw_visualizer(tel, f, 108.0f);
    ImGui::Dummy(ImVec2(0, f.s(2)));

    float half_w = (ImGui::GetContentRegionAvail().x - f.s(22.0f)) * 0.5f;
    ImGui::BeginGroup();
    widgets::draw_vu_meter("Вход (микрофон)", tel.vu_in_db, tel.peak_in_db, f, half_w);
    ImGui::EndGroup();
    ImGui::SameLine(0, f.s(22.0f));
    ImGui::BeginGroup();
    widgets::draw_vu_meter("Выход (женский голос)", tel.vu_out_db, tel.peak_out_db, f, half_w);
    ImGui::EndGroup();

    ImGui::Spacing();
    char lat_s[32], inf_s[32], sr_s[32];
    std::snprintf(lat_s, sizeof(lat_s), "%.0f мс", tel.latency_ms);
    std::snprintf(inf_s, sizeof(inf_s), "%.1f мс", tel.inference_ms);
    std::snprintf(sr_s, sizeof(sr_s), "%d кГц", pipeline_.active_voice().sample_rate > 0 ? pipeline_.active_voice().sample_rate / 1000 : 40);
    widgets::info_pill("Задержка:", lat_s, f, false);
    ImGui::SameLine(0, f.s(10.0f));
    widgets::info_pill("Инференс:", inf_s, f, false);
    ImGui::SameLine(0, f.s(10.0f));
    widgets::info_pill("Качество:", sr_s, f, false);
    ImGui::SameLine(0, f.s(10.0f));
    widgets::info_pill("Индекс:", "ВКЛ", f, true);
    widgets::end_card();

    ImGui::Spacing();

    // 2-column grid of auto-sized control cards
    const float col_gap = f.s(16.0f);
    const float col_w = (ImGui::GetContentRegionAvail().x - col_gap) * 0.5f;

    // Left Card: Timbre & Pitch
    widgets::begin_card("##TimbreCard", f, col_w);
    ImGui::PushFont(f.bold);
    ImGui::TextColored(ImColor(Palette::White), "Тембр и высота");
    ImGui::PopFont();
    ImGui::Spacing();

    dirty |= widgets::slider_row("pitch", "Высота тона (Pitch)", &cfg_.voice.pitch_semitones, -12.0f, 24.0f, "%+.0f пт", f,
        "Для мужского в женский обычно +10 … +14", 12.0f, true);

    // Quick pitch pills
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(f.s(8), f.s(6)));
    const float quick_p[3] = {10.0f, 12.0f, 14.0f};
    const char* quick_lbl[3] = {"+10 пт", "+12 пт", "+14 пт"};
    for (int i = 0; i < 3; ++i) {
        if (i > 0) ImGui::SameLine();
        bool is_sel = std::fabs(cfg_.voice.pitch_semitones - quick_p[i]) < 0.4f;
        if (widgets::pill_button(quick_lbl[i], is_sel, f, ImVec2(f.s(76), f.s(30)))) {
            cfg_.voice.pitch_semitones = quick_p[i];
            dirty = true;
        }
    }
    ImGui::PopStyleVar();

    ImGui::Dummy(ImVec2(0, f.s(2)));
    dirty |= widgets::slider_row("idx", "Точность тембра (Index)", &cfg_.voice.index_rate, 0.0f, 1.0f, "%.2f", f,
        "Выше = ближе к эталону модели", 0.55f, true);
    dirty |= widgets::slider_row("prot", "Защита согласных (Protect)", &cfg_.voice.protect, 0.0f, 0.5f, "%.2f", f,
        "Чёткие «с / ш / т / к» и дыхание", 0.33f, true);
    widgets::end_card();

    ImGui::SameLine(0, col_gap);

    // Right Card: Cleanliness & Levels
    widgets::begin_card("##CleanCard", f, col_w);
    ImGui::PushFont(f.bold);
    ImGui::TextColored(ImColor(Palette::White), "Чистота и уровни");
    ImGui::PopFont();
    ImGui::Spacing();

    dirty |= widgets::slider_row("gate", "Порог тишины (Gate)", &cfg_.voice.noise_gate_db, -70.0f, -10.0f, "%.0f дБ", f,
        "Отключает шум и нагрузку GPU в паузах", -48.0f, true);
    dirty |= widgets::toggle_row("ns", "Подавление фонового шума", &cfg_.voice.noise_suppress, f, "Режет гул и шипение микрофона");
    dirty |= widgets::slider_row("ingain", "Усиление входа", &cfg_.voice.input_gain_db, -18.0f, 18.0f, "%+.1f дБ", f, nullptr, 0.0f, true);
    dirty |= widgets::slider_row("outgain", "Громкость выхода", &cfg_.voice.output_gain_db, -18.0f, 18.0f, "%+.1f дБ", f, nullptr, 0.0f, true);
    dirty |= widgets::toggle_row("lim", "Лимитер без перегрузки", &cfg_.voice.limiter, f, "Мягко ограничивает пики сигнала");
    widgets::end_card();

    ImGui::Spacing();

    // Expandable Advanced Accordion with custom vector chevron (zero missing glyphs)
    {
        ImVec2 ap = ImGui::GetCursorScreenPos();
        float aw = ImGui::GetContentRegionAvail().x;
        float ah = f.s(44.0f);
        bool clicked = ImGui::InvisibleButton("##adv_acc", ImVec2(aw, ah));
        bool hov = ImGui::IsItemHovered();
        bool act = ImGui::IsItemActive();
        if (clicked) advanced_open_ = !advanced_open_;

        ImDrawList* dl = ImGui::GetWindowDrawList();
        ImU32 bg = act ? Palette::BgHover : (hov ? Palette::BgElevated : Palette::BgCard);
        dl->AddRectFilled(ap, ImVec2(ap.x + aw, ap.y + ah), bg, f.s(14.0f));
        dl->AddRect(ap, ImVec2(ap.x + aw, ap.y + ah), hov ? Palette::BorderHover : Palette::Border, f.s(14.0f));

        // Crisp vector chevron
        ImVec2 cc(ap.x + f.s(24.0f), ap.y + ah * 0.5f);
        float cs = f.s(4.5f);
        if (advanced_open_) {
            dl->AddLine(ImVec2(cc.x - cs, cc.y - cs * 0.45f), ImVec2(cc.x, cc.y + cs * 0.55f), Palette::White, f.s(1.8f));
            dl->AddLine(ImVec2(cc.x, cc.y + cs * 0.55f), ImVec2(cc.x + cs, cc.y - cs * 0.45f), Palette::White, f.s(1.8f));
        } else {
            dl->AddLine(ImVec2(cc.x - cs * 0.45f, cc.y - cs), ImVec2(cc.x + cs * 0.55f, cc.y), Palette::TextSecondary, f.s(1.8f));
            dl->AddLine(ImVec2(cc.x + cs * 0.55f, cc.y), ImVec2(cc.x - cs * 0.45f, cc.y + cs), Palette::TextSecondary, f.s(1.8f));
        }

        const char* acc_txt = "Расширенные настройки (качество, задержка, EQ)";
        ImVec2 ts = f.semibold->CalcTextSizeA(f.semibold->LegacySize, FLT_MAX, 0.0f, acc_txt);
        dl->AddText(f.semibold, f.semibold->LegacySize, ImVec2(ap.x + f.s(42.0f), ap.y + (ah - ts.y) * 0.5f), Palette::TextPrimary, acc_txt);
    }

    if (advanced_open_) {
        ImGui::Spacing();
        widgets::begin_card("##AdvCard", f);
        int pm = static_cast<int>(cfg_.voice.pitch_method);
        const char* pm_items[] = {"RMVPE (нейросеть, лучшее качество)", "YIN (быстрый, ниже задержка)"};
        ImGui::PushFont(f.semibold);
        ImGui::TextColored(ImColor(Palette::TextPrimary), "Алгоритм определения высоты тона");
        ImGui::PopFont();
        if (widgets::segmented_control("pitch_seg", &pm, pm_items, 2, f, 40.0f)) {
            cfg_.voice.pitch_method = (pm == 1) ? PitchMethod::YIN : PitchMethod::RMVPE;
            dirty = true;
        }
        ImGui::Spacing();

        float aw = (ImGui::GetContentRegionAvail().x - f.s(26.0f)) * 0.5f;
        ImGui::BeginGroup();
        ImGui::PushItemWidth(aw);
        float chunk_f = static_cast<float>(cfg_.voice.chunk_ms);
        float ctx_f = static_cast<float>(cfg_.voice.context_ms);
        float fade_f = static_cast<float>(cfg_.voice.crossfade_ms);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::BeginChild("##AdvL", ImVec2(aw, 0), ImGuiChildFlags_AutoResizeY);
        if (widgets::slider_row("chunk", "Размер блока (Chunk)", &chunk_f, 160.0f, 480.0f, "%.0f мс", f, nullptr, 240.0f, true)) {
            cfg_.voice.chunk_ms = static_cast<int>(chunk_f); dirty = true;
        }
        if (widgets::slider_row("ctx", "Контекст анализа", &ctx_f, 500.0f, 1500.0f, "%.0f мс", f, nullptr, 800.0f, true)) {
            cfg_.voice.context_ms = static_cast<int>(ctx_f); dirty = true;
        }
        if (widgets::slider_row("fade", "Склейка SOLA", &fade_f, 20.0f, 60.0f, "%.0f мс", f, nullptr, 40.0f, true)) {
            cfg_.voice.crossfade_ms = static_cast<int>(fade_f); dirty = true;
        }
        dirty |= widgets::slider_row("dw", "Баланс (Dry / Wet)", &cfg_.voice.dry_wet, 0.0f, 1.0f, "%.2f", f, nullptr, 1.0f, true);
        ImGui::EndChild();
        ImGui::SameLine(0, f.s(26.0f));
        ImGui::BeginChild("##AdvR", ImVec2(aw, 0), ImGuiChildFlags_AutoResizeY);
        dirty |= widgets::slider_row("eql", "EQ Низкие (200 Гц)", &cfg_.voice.eq_low_db, -12.0f, 12.0f, "%+.1f дБ", f, nullptr, -2.0f, true);
        dirty |= widgets::slider_row("eqm", "EQ Середина (1.8 кГц)", &cfg_.voice.eq_mid_db, -12.0f, 12.0f, "%+.1f дБ", f, nullptr, 1.0f, true);
        dirty |= widgets::slider_row("eqa", "EQ Воздух (6.5 кГц)", &cfg_.voice.eq_air_db, -12.0f, 12.0f, "%+.1f дБ", f, nullptr, 2.0f, true);
        dirty |= widgets::slider_row("ds", "De-Esser (смягчение «с/ш»)", &cfg_.voice.deesser, 0.0f, 1.0f, "%.2f", f, nullptr, 0.25f, true);
        dirty |= widgets::slider_row("cmp", "Компрессор", &cfg_.voice.compressor, 0.0f, 1.0f, "%.2f", f, nullptr, 0.30f, true);
        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::EndGroup();
        widgets::end_card();
    }

    if (dirty) {
        audio_.update_settings(cfg_.voice, cfg_.conversion_enabled, cfg_.monitor_enabled, cfg_.monitor_volume);
    }
}

void MainWindow::render_audio_tab(const AppFonts& f) {
    ImGui::PushFont(f.title);
    ImGui::TextColored(ImColor(Palette::White), "Аудио и Discord");
    ImGui::PopFont();
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() - f.s(4.0f));
    ImGui::TextColored(ImColor(Palette::TextSecondary), "Микрофон, виртуальный выход для Discord/игр и выбор видеокарты");
    ImGui::Spacing();

    bool need_restart = false;
    auto& ins = audio_.input_devices();
    auto& outs = audio_.output_devices();

    widgets::begin_card("##DevCard", f);
    ImGui::PushFont(f.bold);
    ImGui::TextColored(ImColor(Palette::White), "Аудиоустройства");
    ImGui::PopFont();
    ImGui::Spacing();

    ImGui::SetNextItemWidth(-1);
    ImGui::PushFont(f.semibold);
    ImGui::TextColored(ImColor(Palette::TextSecondary), "Микрофон (ввод)");
    ImGui::PopFont();
    const char* cur_in = cfg_.input_device_name.empty() ? "По умолчанию (системный)" : cfg_.input_device_name.c_str();
    if (ImGui::BeginCombo("##in_dev", cur_in)) {
        if (ImGui::Selectable("По умолчанию (системный)", cfg_.input_device_name.empty())) {
            cfg_.input_device_name.clear(); need_restart = true;
        }
        for (const auto& d : ins) {
            if (ImGui::Selectable(d.name.c_str(), cfg_.input_device_name == d.name)) {
                cfg_.input_device_name = d.name; need_restart = true;
            }
        }
        ImGui::EndCombo();
    }

    ImGui::Spacing();
    ImGui::SetNextItemWidth(-1);
    ImGui::PushFont(f.semibold);
    ImGui::TextColored(ImColor(Palette::TextSecondary), "Основной выход (в Discord / игры)");
    ImGui::PopFont();
    const char* cur_out = cfg_.output_device_name.empty() ? "По умолчанию (системный)" : cfg_.output_device_name.c_str();
    if (ImGui::BeginCombo("##out_dev", cur_out)) {
        if (ImGui::Selectable("По умолчанию (системный)", cfg_.output_device_name.empty())) {
            cfg_.output_device_name.clear(); need_restart = true;
        }
        for (const auto& d : outs) {
            std::string lbl = d.is_virtual_cable ? (d.name + "  [Виртуальный кабель]") : d.name;
            if (ImGui::Selectable(lbl.c_str(), cfg_.output_device_name == d.name)) {
                cfg_.output_device_name = d.name; need_restart = true;
            }
        }
        ImGui::EndCombo();
    }

    ImGui::Spacing();
    if (widgets::toggle_row("mon_en", "Самопрослушка в наушниках", &cfg_.monitor_enabled, f,
                            "Слышать свой женский голос во втором устройстве")) {
        need_restart = true;
    }
    if (cfg_.monitor_enabled) {
        ImGui::SetNextItemWidth(-1);
        const char* cur_mon = cfg_.monitor_device_name.empty() ? "По умолчанию (наушники)" : cfg_.monitor_device_name.c_str();
        if (ImGui::BeginCombo("##mon_dev", cur_mon)) {
            for (const auto& d : outs) {
                if (ImGui::Selectable(d.name.c_str(), cfg_.monitor_device_name == d.name)) {
                    cfg_.monitor_device_name = d.name; need_restart = true;
                }
            }
            ImGui::EndCombo();
        }
        if (widgets::slider_row("mon_vol", "Громкость самопрослушки", &cfg_.monitor_volume, 0.0f, 1.5f, "%.2fx", f, nullptr, 0.75f, true)) {
            audio_.update_settings(cfg_.voice, cfg_.conversion_enabled, cfg_.monitor_enabled, cfg_.monitor_volume);
        }
    }

    ImGui::Spacing();
    if (widgets::pill_button("Обновить устройства", false, f, ImVec2(f.s(200), f.s(38)))) {
        audio_.refresh_devices();
    }
    ImGui::SameLine(0, f.s(12));
    if (widgets::pill_button("Применить и перезапустить", true, f, ImVec2(f.s(240), f.s(38)))) {
        need_restart = true;
    }
    if (need_restart) restart_audio_stream();
    widgets::end_card();

    ImGui::Spacing();

    // Virtual Cable Card
    widgets::begin_card("##CableCard", f);
    ImGui::PushFont(f.bold);
    if (audio_.has_virtual_cable()) {
        ImGui::TextColored(ImColor(Palette::White), "Виртуальный кабель найден: %s", audio_.detected_virtual_cable_name().c_str());
        ImGui::PopFont();
        ImGui::Spacing();
        ImGui::TextWrapped("1. Выберите его как «Основной выход» выше.\n2. В Discord / Telegram / играх выберите микрофон «CABLE Output».");
    } else {
        ImGui::TextColored(ImColor(Palette::White), "Вывод в Discord и игры (VB-Audio Cable)");
        ImGui::PopFont();
        ImGui::Spacing();
        ImGui::TextColored(ImColor(Palette::TextSecondary),
            "Windows не даёт программам без подписанного драйвера ядра создавать виртуальный микрофон.\n"
            "Бесплатный драйвер VB-Cable ставится за 15 секунд:");
        ImGui::Spacing();
        ImGui::TextWrapped("1. Скачайте VB-Cable и запустите VBCABLE_Setup_x64.exe от имени администратора.\n"
                           "2. Нажмите «Обновить устройства» и выберите «CABLE Input» как Основной выход.\n"
                           "3. В Discord / играх выберите микрофон «CABLE Output».");
        ImGui::Spacing();
        if (widgets::pill_button("Открыть vb-audio.com/Cable", true, f, ImVec2(f.s(240), f.s(38)))) {
            ShellExecuteW(nullptr, L"open", L"https://vb-audio.com/Cable/", nullptr, nullptr, SW_SHOWNORMAL);
        }
    }
    widgets::end_card();

    ImGui::Spacing();

    // Compute Backend Card
    widgets::begin_card("##GpuCard", f);
    ImGui::PushFont(f.bold);
    ImGui::TextColored(ImColor(Palette::White), "Вычисления (DirectML / CPU)");
    ImGui::PopFont();
    ImGui::TextColored(ImColor(Palette::TextSecondary), "Работает на NVIDIA RTX 5070, RTX 2060, AMD и Intel Arc без CUDA.");
    ImGui::Spacing();

    int b_idx = static_cast<int>(cfg_.backend);
    const char* b_names[] = {"Авто (GPU -> CPU)", "Выбранная GPU (DirectML)", "Только CPU"};
    if (widgets::segmented_control("backend_seg", &b_idx, b_names, 3, f, 40.0f)) {
        cfg_.backend = static_cast<ComputeBackend>(b_idx);
        save_config_now();
    }

    auto& gpus = pipeline_.runtime().adapters();
    if (cfg_.backend == ComputeBackend::DirectML && !gpus.empty()) {
        ImGui::Spacing();
        ImGui::SetNextItemWidth(-1);
        std::string cur_gpu = "Автовыбор видеокарты";
        for (const auto& g : gpus) {
            if (g.dxgi_index == cfg_.gpu_adapter_index) {
                char buf[256];
                std::snprintf(buf, sizeof(buf), "%s (%.1f ГБ)", g.name.c_str(), g.vram_bytes / (1024.0 * 1024.0 * 1024.0));
                cur_gpu = buf;
            }
        }
        if (ImGui::BeginCombo("##gpu_sel", cur_gpu.c_str())) {
            for (const auto& g : gpus) {
                char buf[256];
                std::snprintf(buf, sizeof(buf), "%s (%.1f ГБ)", g.name.c_str(), g.vram_bytes / (1024.0 * 1024.0 * 1024.0));
                if (ImGui::Selectable(buf, cfg_.gpu_adapter_index == g.dxgi_index)) {
                    cfg_.gpu_adapter_index = g.dxgi_index;
                    save_config_now();
                }
            }
            ImGui::EndCombo();
        }
    }
    ImGui::Spacing();
    if (widgets::pill_button("Перезагрузить движок ИИ", false, f, ImVec2(f.s(235), f.s(38))) && !loading_models_.load()) {
        start_model_load(cfg_.active_voice_id, true);
    }
    widgets::end_card();
}

void MainWindow::render_presets_tab(const AppFonts& f) {
    ImGui::PushFont(f.title);
    ImGui::TextColored(ImColor(Palette::White), "Пресеты");
    ImGui::PopFont();
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() - f.s(4.0f));
    ImGui::TextColored(ImColor(Palette::TextSecondary), "Быстрое переключение профилей голоса (JSON)");
    ImGui::Spacing();

    for (size_t i = 0; i < presets_.size(); ++i) {
        const auto& p = presets_[i];
        char cid[32];
        std::snprintf(cid, sizeof(cid), "##pr_%zu", i);
        widgets::begin_card(cid, f);
        ImGui::BeginGroup();
        ImGui::PushFont(f.bold);
        ImGui::TextColored(ImColor(Palette::White), "%s", p.name.c_str());
        ImGui::PopFont();
        ImGui::TextColored(ImColor(Palette::TextSecondary), "%s", p.description.c_str());
        ImGui::EndGroup();

        float avail = ImGui::GetContentRegionAvail().x;
        ImGui::SameLine(std::max(f.s(120), avail - f.s(210)));
        if (widgets::pill_button("Применить", true, f, ImVec2(f.s(118), f.s(36)))) {
            cfg_.voice = p.settings;
            audio_.update_settings(cfg_.voice, cfg_.conversion_enabled, cfg_.monitor_enabled, cfg_.monitor_volume);
            save_config_now();
        }
        ImGui::SameLine(0, f.s(8));
        if (widgets::pill_button("Удалить", false, f, ImVec2(f.s(84), f.s(36)))) {
            delete_preset(presets_dir_, p.filename);
            presets_ = scan_presets(presets_dir_);
            widgets::end_card();
            break;
        }
        widgets::end_card();
        ImGui::Spacing();
    }

    widgets::begin_card("##NewPreset", f);
    ImGui::PushFont(f.bold);
    ImGui::TextColored(ImColor(Palette::White), "Сохранить текущие настройки");
    ImGui::PopFont();
    ImGui::Spacing();
    ImGui::SetNextItemWidth(-1);
    ImGui::InputTextWithHint("##pname", "Название (например, Ночной чат)", new_preset_name_, sizeof(new_preset_name_));
    ImGui::SetNextItemWidth(-1);
    ImGui::InputTextWithHint("##pdesc", "Краткое описание", new_preset_desc_, sizeof(new_preset_desc_));
    ImGui::Spacing();
    if (widgets::pill_button("Сохранить пресет", true, f, ImVec2(f.s(200), f.s(38))) && new_preset_name_[0] != '\0') {
        Preset np;
        np.name = new_preset_name_;
        np.description = new_preset_desc_;
        np.filename = "user_" + std::to_string(presets_.size() + 1) + ".json";
        np.settings = cfg_.voice;
        save_preset(presets_dir_, np);
        presets_ = scan_presets(presets_dir_);
        new_preset_name_[0] = '\0';
        new_preset_desc_[0] = '\0';
    }
    widgets::end_card();
}

void MainWindow::render_file_tab(const AppFonts& f) {
    ImGui::PushFont(f.title);
    ImGui::TextColored(ImColor(Palette::White), "Обработка файла (WAV)");
    ImGui::PopFont();
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() - f.s(4.0f));
    ImGui::TextColored(ImColor(Palette::TextSecondary), "Офлайн-конвертация записей и живая запись с микрофона");
    ImGui::Spacing();

    widgets::begin_card("##WavCard", f);
    ImGui::PushFont(f.bold);
    ImGui::TextColored(ImColor(Palette::White), "Конвертация WAV");
    ImGui::PopFont();
    ImGui::Spacing();

    float btn_w = f.s(124.0f);
    float inp_w = ImGui::GetContentRegionAvail().x - btn_w - f.s(12.0f);
    ImGui::SetNextItemWidth(inp_w);
    ImGui::InputTextWithHint("##win", "Входной WAV-файл...", wav_in_path_, sizeof(wav_in_path_));
    ImGui::SameLine(0, f.s(12.0f));
    if (widgets::pill_button("Выбрать", false, f, ImVec2(btn_w, f.s(38)))) {
        std::string p = pick_file_dialog(false, L"WAV Files (*.wav)\0*.wav\0All Files\0*.*\0", L"wav");
        if (!p.empty()) {
            std::strncpy(wav_in_path_, p.c_str(), sizeof(wav_in_path_) - 1);
            if (wav_out_path_[0] == '\0') {
                std::string out = p.substr(0, p.find_last_of('.')) + "_female.wav";
                std::strncpy(wav_out_path_, out.c_str(), sizeof(wav_out_path_) - 1);
            }
        }
    }

    ImGui::SetNextItemWidth(inp_w);
    ImGui::InputTextWithHint("##wout", "Куда сохранить результат...", wav_out_path_, sizeof(wav_out_path_));
    ImGui::SameLine(0, f.s(12.0f));
    if (widgets::pill_button("Сохранить", false, f, ImVec2(btn_w, f.s(38)))) {
        std::string p = pick_file_dialog(true, L"WAV Files (*.wav)\0*.wav\0", L"wav");
        if (!p.empty()) std::strncpy(wav_out_path_, p.c_str(), sizeof(wav_out_path_) - 1);
    }

    ImGui::Spacing();
    bool can_run = pipeline_.is_ready() && !converting_wav_.load() && wav_in_path_[0] != '\0' && wav_out_path_[0] != '\0';
    if (!can_run) ImGui::BeginDisabled();
    if (widgets::pill_button(converting_wav_.load() ? "Обработка..." : "Конвертировать файл", true, f, ImVec2(f.s(230), f.s(42)))) {
        start_wav_convert();
    }
    if (!can_run) ImGui::EndDisabled();

    std::string st;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        st = wav_status_;
    }
    if (!st.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(ImColor(Palette::White), "%s", st.c_str());
    }
    widgets::end_card();

    ImGui::Spacing();

    widgets::begin_card("##RecCard", f);
    ImGui::PushFont(f.bold);
    ImGui::TextColored(ImColor(Palette::White), "Живая запись выхода");
    ImGui::PopFont();
    ImGui::Spacing();
    if (!audio_.is_recording()) {
        if (widgets::pill_button("Начать запись в WAV", false, f, ImVec2(f.s(230), f.s(40)))) {
            std::string out = exe_dir_ + "\\recording.wav";
            std::string err;
            if (audio_.start_recording(out, err)) rec_status_ = "Идёт запись -> " + out;
            else rec_status_ = "Ошибка: " + err;
        }
    } else {
        if (widgets::pill_button("Остановить и сохранить", true, f, ImVec2(f.s(230), f.s(40)))) {
            audio_.stop_recording();
            rec_status_ = "Запись сохранена!";
        }
    }
    if (!rec_status_.empty()) {
        ImGui::SameLine(0, f.s(14.0f));
        ImGui::TextColored(ImColor(Palette::TextSecondary), "%s", rec_status_.c_str());
    }
    widgets::end_card();
}

} // namespace mv
