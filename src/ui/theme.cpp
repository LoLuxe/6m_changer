#include "ui/theme.h"
#include <windows.h>

namespace mv {

static ImVec4 col(int r, int g, int b, int a = 255) {
    return ImVec4(r / 255.0f, g / 255.0f, b / 255.0f, a / 255.0f);
}

void apply_monochrome_theme(float dpi_scale) {
    ImGuiStyle& st = ImGui::GetStyle();
    st = ImGuiStyle();

    st.WindowPadding = ImVec2(20, 18);
    st.FramePadding = ImVec2(14, 10);
    st.ItemSpacing = ImVec2(12, 10);
    st.ItemInnerSpacing = ImVec2(10, 8);
    st.ScrollbarSize = 8.0f;
    st.GrabMinSize = 14.0f;

    st.WindowRounding = 0.0f;
    st.ChildRounding = 16.0f;
    st.FrameRounding = 11.0f;
    st.PopupRounding = 14.0f;
    st.ScrollbarRounding = 8.0f;
    st.GrabRounding = 8.0f;
    st.TabRounding = 10.0f;

    st.WindowBorderSize = 0.0f;
    st.ChildBorderSize = 1.0f;
    st.FrameBorderSize = 1.0f;
    st.PopupBorderSize = 1.0f;

    ImVec4* c = st.Colors;
    c[ImGuiCol_Text]                 = col(244, 244, 245);
    c[ImGuiCol_TextDisabled]         = col(113, 113, 122);
    c[ImGuiCol_WindowBg]             = col(11, 11, 12);
    c[ImGuiCol_ChildBg]              = col(26, 26, 29);
    c[ImGuiCol_PopupBg]              = col(24, 24, 27);
    c[ImGuiCol_Border]               = col(44, 44, 51);
    c[ImGuiCol_BorderShadow]         = col(0, 0, 0, 0);
    c[ImGuiCol_FrameBg]              = col(18, 18, 20);
    c[ImGuiCol_FrameBgHovered]       = col(34, 34, 38);
    c[ImGuiCol_FrameBgActive]        = col(43, 43, 49);
    c[ImGuiCol_TitleBg]              = col(18, 18, 20);
    c[ImGuiCol_TitleBgActive]        = col(18, 18, 20);
    c[ImGuiCol_MenuBarBg]            = col(18, 18, 20);
    c[ImGuiCol_ScrollbarBg]          = col(0, 0, 0, 0);
    c[ImGuiCol_ScrollbarGrab]        = col(63, 63, 70, 180);
    c[ImGuiCol_ScrollbarGrabHovered] = col(96, 96, 108, 220);
    c[ImGuiCol_ScrollbarGrabActive]  = col(140, 140, 152, 255);
    c[ImGuiCol_CheckMark]            = col(255, 255, 255);
    c[ImGuiCol_SliderGrab]           = col(244, 244, 245);
    c[ImGuiCol_SliderGrabActive]     = col(255, 255, 255);
    c[ImGuiCol_Button]               = col(34, 34, 38);
    c[ImGuiCol_ButtonHovered]        = col(43, 43, 49);
    c[ImGuiCol_ButtonActive]         = col(58, 58, 66);
    c[ImGuiCol_Header]               = col(34, 34, 38);
    c[ImGuiCol_HeaderHovered]        = col(48, 48, 55);
    c[ImGuiCol_HeaderActive]         = col(62, 62, 70);
    c[ImGuiCol_Separator]            = col(44, 44, 51);
    c[ImGuiCol_SeparatorHovered]     = col(90, 90, 100);
    c[ImGuiCol_SeparatorActive]      = col(160, 160, 170);
    c[ImGuiCol_ResizeGrip]           = col(63, 63, 70, 90);
    c[ImGuiCol_ResizeGripHovered]    = col(160, 160, 170, 180);
    c[ImGuiCol_ResizeGripActive]     = col(255, 255, 255, 230);
    c[ImGuiCol_Tab]                  = col(24, 24, 27);
    c[ImGuiCol_TabHovered]           = col(43, 43, 49);
    c[ImGuiCol_TabSelected]          = col(58, 58, 66);
    c[ImGuiCol_PlotLines]            = col(244, 244, 245);
    c[ImGuiCol_PlotHistogram]        = col(244, 244, 245);
    c[ImGuiCol_TextSelectedBg]       = col(255, 255, 255, 55);

    if (dpi_scale > 1.01f) {
        st.ScaleAllSizes(dpi_scale);
    }
}

AppFonts load_russian_fonts(ImGuiIO& io, float dpi_scale) {
    AppFonts f;
    f.dpi = dpi_scale;
    const ImWchar* cyrillic = io.Fonts->GetGlyphRangesCyrillic();

    auto try_load = [&](const char* path, float px) -> ImFont* {
        if (GetFileAttributesA(path) == INVALID_FILE_ATTRIBUTES) return nullptr;
        ImFontConfig cfg;
        cfg.OversampleH = 2;
        cfg.OversampleV = 2;
        return io.Fonts->AddFontFromFileTTF(path, px * dpi_scale, &cfg, cyrillic);
    };

    f.regular  = try_load("C:\\Windows\\Fonts\\segoeui.ttf", 16.0f);
    f.semibold = try_load("C:\\Windows\\Fonts\\segoeuisb.ttf", 16.0f);
    f.bold     = try_load("C:\\Windows\\Fonts\\segoeuib.ttf", 18.0f);
    f.title    = try_load("C:\\Windows\\Fonts\\segoeuib.ttf", 24.0f);
    f.small    = try_load("C:\\Windows\\Fonts\\segoeui.ttf", 13.5f);
    f.mono     = try_load("C:\\Windows\\Fonts\\consola.ttf", 13.5f);

    if (!f.regular)  f.regular  = io.Fonts->AddFontDefault();
    if (!f.semibold) f.semibold = f.bold ? f.bold : f.regular;
    if (!f.bold)     f.bold     = f.regular;
    if (!f.title)    f.title    = f.bold;
    if (!f.small)    f.small    = f.regular;
    if (!f.mono)     f.mono     = f.regular;
    io.FontDefault = f.regular;
    return f;
}

} // namespace mv
