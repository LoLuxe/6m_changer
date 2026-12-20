#pragma once

#include "audio/audio_engine.h"
#include "ui/theme.h"
#include "imgui.h"

namespace mv::widgets {

enum class WinBtnIcon {
    Compact,
    Expand,
    Tray,
    Minimize,
    Maximize,
    Restore,
    Close
};

enum class NavIcon {
    VoiceWave,
    Audio,
    Presets,
    File
};

// Auto-resizing rounded monochrome card (never clips, zero inner scrollbars)
void begin_card(const char* id, const AppFonts& f, float width = 0.0f);
void end_card();

// Crisp custom vector titlebar button (hover elevation; Close turns white pill w/ black X)
bool titlebar_button(const char* id, WinBtnIcon icon, const AppFonts& f, const char* tooltip = nullptr);

// Minimalist line icon drawn with ImDrawList
void draw_nav_icon(ImDrawList* dl, NavIcon icon, ImVec2 center, float size, ImU32 color);
void draw_logo_mark(ImDrawList* dl, ImVec2 center, float radius);
void draw_check_badge(ImDrawList* dl, ImVec2 center, float radius, ImU32 bg, ImU32 fg);

// Spacious rounded slider with value pill, hint, and double-click reset
bool slider_row(
    const char* id,
    const char* label,
    float* value,
    float min_v,
    float max_v,
    const char* fmt,
    const AppFonts& f,
    const char* hint = nullptr,
    float default_val = 0.0f,
    bool has_default = false
);

// Smooth animated monochrome pill toggle switch
bool toggle_row(const char* id, const char* label, bool* value, const AppFonts& f, const char* sublabel = nullptr);

// Modern rounded pill segmented selector
bool segmented_control(const char* id, int* current_idx, const char* const* items, int count, const AppFonts& f, float height = 38.0f);

// High-contrast monochrome rounded pill button
bool pill_button(const char* label, bool primary_white, const AppFonts& f, const ImVec2& size = ImVec2(0, 0));

// Small rounded status / telemetry pill
void info_pill(const char* label, const char* value, const AppFonts& f, bool highlight = false);

// Sleek monochrome visualizer (grid + rounded spectrum bars + gray input wave + glowing white output wave)
void draw_visualizer(const VisualTelemetry& tel, const AppFonts& f, float height = 148.0f);

// Rounded horizontal VU meter with peak tick and monospace dB pill
void draw_vu_meter(const char* label, float level_db, float peak_db, const AppFonts& f, float width = -1.0f);

} // namespace mv::widgets
