#pragma once

#include "imgui.h"

namespace mv {

namespace Palette {
    // Elevated ChatGPT dark monochrome (strictly zero chromatic colors)
    inline constexpr ImU32 BgCanvas     = IM_COL32(11, 11, 12, 255);    // #0B0B0C
    inline constexpr ImU32 BgChrome     = IM_COL32(18, 18, 20, 255);    // #121214 (topbar + sidebar)
    inline constexpr ImU32 BgCard       = IM_COL32(26, 26, 29, 255);    // #1A1A1D
    inline constexpr ImU32 BgElevated   = IM_COL32(34, 34, 38, 255);    // #222226
    inline constexpr ImU32 BgHover      = IM_COL32(43, 43, 49, 255);    // #2B2B31
    inline constexpr ImU32 BgActive     = IM_COL32(52, 52, 59, 255);    // #34343B
    inline constexpr ImU32 Border       = IM_COL32(44, 44, 51, 255);    // #2C2C33
    inline constexpr ImU32 BorderHover  = IM_COL32(71, 71, 82, 255);    // #474752
    inline constexpr ImU32 TextPrimary  = IM_COL32(244, 244, 245, 255); // #F4F4F5
    inline constexpr ImU32 TextSecondary= IM_COL32(161, 161, 170, 255); // #A1A1AA
    inline constexpr ImU32 TextDim      = IM_COL32(113, 113, 122, 255); // #71717A
    inline constexpr ImU32 White        = IM_COL32(255, 255, 255, 255); // #FFFFFF
    inline constexpr ImU32 Ink          = IM_COL32(11, 11, 12, 255);    // #0B0B0C
    inline constexpr ImU32 WaveIn       = IM_COL32(120, 120, 130, 145);
    inline constexpr ImU32 WaveOutGlow  = IM_COL32(255, 255, 255, 48);
    inline constexpr ImU32 WaveOut      = IM_COL32(250, 250, 250, 255);
}

struct AppFonts {
    ImFont* regular = nullptr;
    ImFont* semibold = nullptr;
    ImFont* bold = nullptr;
    ImFont* title = nullptr;
    ImFont* small = nullptr;
    ImFont* mono = nullptr;
    float dpi = 1.0f;

    float s(float px) const { return px * dpi; }
};

void apply_monochrome_theme(float dpi_scale = 1.0f);
AppFonts load_russian_fonts(ImGuiIO& io, float dpi_scale = 1.0f);

} // namespace mv
