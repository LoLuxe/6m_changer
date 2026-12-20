#include "ui/widgets.h"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <unordered_map>

namespace mv::widgets {

static float smooth_state(ImGuiID id, float target, float speed = 14.0f) {
    static std::unordered_map<ImGuiID, float> states;
    auto it = states.find(id);
    if (it == states.end()) {
        states[id] = target;
        return target;
    }
    float dt = std::min(ImGui::GetIO().DeltaTime, 0.05f);
    it->second += (target - it->second) * std::clamp(dt * speed, 0.0f, 1.0f);
    return it->second;
}

void begin_card(const char* id, const AppFonts& f, float width) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImColor(Palette::BgCard).Value);
    ImGui::PushStyleColor(ImGuiCol_Border, ImColor(Palette::Border).Value);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(f.s(18), f.s(14)));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, f.s(16));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.0f);
    ImGui::BeginChild(
        id,
        ImVec2(width, 0.0f),
        ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding,
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse
    );
}

void end_card() {
    ImGui::EndChild();
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor(2);
}

bool titlebar_button(const char* id, WinBtnIcon icon, const AppFonts& f, const char* tooltip) {
    const float w = f.s(40.0f);
    const float h = f.s(30.0f);
    ImVec2 p = ImGui::GetCursorScreenPos();
    bool clicked = ImGui::InvisibleButton(id, ImVec2(w, h));
    bool hov = ImGui::IsItemHovered();
    bool act = ImGui::IsItemActive();

    if (tooltip && hov) {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(f.s(10), f.s(6)));
        ImGui::PushFont(f.small);
        ImGui::SetTooltip("%s", tooltip);
        ImGui::PopFont();
        ImGui::PopStyleVar();
    }

    float t = smooth_state(ImGui::GetItemID(), hov ? (act ? 1.0f : 0.85f) : 0.0f, 18.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 c(p.x + w * 0.5f, p.y + h * 0.5f);
    float rad = f.s(9.0f);

    if (icon == WinBtnIcon::Close) {
        if (t > 0.02f) {
            ImU32 bg = IM_COL32(255, 255, 255, static_cast<int>(t * (act ? 215.0f : 255.0f)));
            dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), bg, rad);
        }
        int lum = static_cast<int>(190 + (11 - 190) * t);
        ImU32 fg = IM_COL32(lum, lum, lum, 255);
        float d = f.s(4.8f);
        dl->AddLine(ImVec2(c.x - d, c.y - d), ImVec2(c.x + d, c.y + d), fg, f.s(1.6f));
        dl->AddLine(ImVec2(c.x + d, c.y - d), ImVec2(c.x - d, c.y + d), fg, f.s(1.6f));
    } else {
        if (t > 0.02f) {
            ImU32 bg = IM_COL32(46, 46, 54, static_cast<int>(t * 255.0f));
            dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), bg, rad);
        }
        int lum = static_cast<int>(168 + (255 - 168) * t);
        ImU32 fg = IM_COL32(lum, lum, lum, 255);
        float th = f.s(1.5f);

        switch (icon) {
            case WinBtnIcon::Minimize: {
                float hw = f.s(5.5f);
                dl->AddLine(ImVec2(c.x - hw, c.y + f.s(0.5f)), ImVec2(c.x + hw, c.y + f.s(0.5f)), fg, th);
                break;
            }
            case WinBtnIcon::Maximize: {
                float hs = f.s(5.0f);
                dl->AddRect(ImVec2(c.x - hs, c.y - hs), ImVec2(c.x + hs, c.y + hs), fg, f.s(2.0f), 0, th);
                break;
            }
            case WinBtnIcon::Restore: {
                float hs = f.s(4.2f);
                dl->AddRect(ImVec2(c.x - hs + f.s(2.0f), c.y - hs - f.s(2.0f)),
                            ImVec2(c.x + hs + f.s(2.0f), c.y + hs - f.s(2.0f)), fg, f.s(1.5f), 0, th * 0.9f);
                dl->AddRectFilled(ImVec2(c.x - hs - f.s(1.5f), c.y - hs + f.s(1.5f)),
                                  ImVec2(c.x + hs - f.s(1.5f), c.y + hs + f.s(1.5f)), Palette::BgChrome, f.s(1.5f));
                dl->AddRect(ImVec2(c.x - hs - f.s(1.5f), c.y - hs + f.s(1.5f)),
                            ImVec2(c.x + hs - f.s(1.5f), c.y + hs + f.s(1.5f)), fg, f.s(1.5f), 0, th * 0.95f);
                break;
            }
            case WinBtnIcon::Tray: {
                float hw = f.s(5.5f);
                dl->AddLine(ImVec2(c.x, c.y - f.s(5.0f)), ImVec2(c.x, c.y + f.s(1.5f)), fg, th);
                dl->AddLine(ImVec2(c.x - f.s(3.2f), c.y - f.s(1.5f)), ImVec2(c.x, c.y + f.s(1.8f)), fg, th);
                dl->AddLine(ImVec2(c.x + f.s(3.2f), c.y - f.s(1.5f)), ImVec2(c.x, c.y + f.s(1.8f)), fg, th);
                dl->AddLine(ImVec2(c.x - hw, c.y + f.s(4.8f)), ImVec2(c.x + hw, c.y + f.s(4.8f)), fg, th);
                break;
            }
            case WinBtnIcon::Compact: {
                float hs = f.s(5.5f);
                dl->AddRect(ImVec2(c.x - hs, c.y - hs), ImVec2(c.x + hs, c.y + hs), fg, f.s(2.0f), 0, th * 0.95f);
                dl->AddRectFilled(ImVec2(c.x + f.s(0.2f), c.y + f.s(0.2f)),
                                  ImVec2(c.x + hs - f.s(1.4f), c.y + hs - f.s(1.4f)), fg, f.s(1.0f));
                break;
            }
            case WinBtnIcon::Expand: {
                float hs = f.s(5.2f);
                dl->AddLine(ImVec2(c.x - hs, c.y + hs), ImVec2(c.x + hs, c.y - hs), fg, th);
                dl->AddLine(ImVec2(c.x + f.s(0.5f), c.y - hs), ImVec2(c.x + hs, c.y - hs), fg, th);
                dl->AddLine(ImVec2(c.x + hs, c.y - f.s(0.5f)), ImVec2(c.x + hs, c.y - hs), fg, th);
                break;
            }
            case WinBtnIcon::Close: break;
        }
    }
    return clicked;
}

void draw_logo_mark(ImDrawList* dl, ImVec2 center, float radius) {
    dl->AddCircleFilled(center, radius, Palette::White, 32);
    float r = radius;
    float bw = r * 0.14f;
    float bars[3][2] = {{-0.36f, 0.32f}, {0.0f, 0.56f}, {0.36f, 0.38f}};
    for (int i = 0; i < 3; ++i) {
        float x = center.x + bars[i][0] * r;
        float hh = bars[i][1] * r;
        dl->AddRectFilled(ImVec2(x - bw, center.y - hh), ImVec2(x + bw, center.y + hh), Palette::Ink, bw);
    }
}

void draw_check_badge(ImDrawList* dl, ImVec2 center, float radius, ImU32 bg, ImU32 fg) {
    dl->AddCircleFilled(center, radius, bg, 24);
    float t = radius * 0.19f;
    dl->AddLine(ImVec2(center.x - radius * 0.38f, center.y + radius * 0.02f),
                ImVec2(center.x - radius * 0.10f, center.y + radius * 0.32f), fg, t);
    dl->AddLine(ImVec2(center.x - radius * 0.10f, center.y + radius * 0.32f),
                ImVec2(center.x + radius * 0.42f, center.y - radius * 0.28f), fg, t);
}

void draw_nav_icon(ImDrawList* dl, NavIcon icon, ImVec2 c, float s, ImU32 col) {
    float th = std::max(1.4f, s * 0.095f);
    float r = s * 0.45f;
    switch (icon) {
        case NavIcon::VoiceWave: {
            float xs[4] = {-0.75f, -0.25f, 0.25f, 0.75f};
            float hs[4] = {0.35f, 0.85f, 0.6f, 0.4f};
            for (int i = 0; i < 4; ++i) {
                float x = c.x + xs[i] * r;
                float hh = hs[i] * r;
                dl->AddLine(ImVec2(x, c.y - hh), ImVec2(x, c.y + hh), col, th * 1.15f);
            }
            break;
        }
        case NavIcon::Audio: {
            dl->AddRect(ImVec2(c.x - r * 0.42f, c.y - r * 0.85f), ImVec2(c.x + r * 0.42f, c.y + r * 0.15f), col, r * 0.42f, 0, th);
            dl->AddLine(ImVec2(c.x, c.y + r * 0.38f), ImVec2(c.x, c.y + r * 0.82f), col, th);
            dl->AddLine(ImVec2(c.x - r * 0.42f, c.y + r * 0.82f), ImVec2(c.x + r * 0.42f, c.y + r * 0.82f), col, th);
            dl->PathArcTo(ImVec2(c.x, c.y - r * 0.05f), r * 0.72f, 0.2f, 2.94f, 16);
            dl->PathStroke(col, 0, th);
            break;
        }
        case NavIcon::Presets: {
            float ys[3] = {-0.58f, 0.0f, 0.58f};
            float kx[3] = {-0.25f, 0.35f, -0.05f};
            for (int i = 0; i < 3; ++i) {
                float y = c.y + ys[i] * r;
                dl->AddLine(ImVec2(c.x - r * 0.85f, y), ImVec2(c.x + r * 0.85f, y), col, th);
                dl->AddCircleFilled(ImVec2(c.x + kx[i] * r, y), r * 0.24f, col, 12);
            }
            break;
        }
        case NavIcon::File: {
            dl->AddRect(ImVec2(c.x - r * 0.65f, c.y - r * 0.82f), ImVec2(c.x + r * 0.65f, c.y + r * 0.82f), col, r * 0.2f, 0, th);
            dl->AddLine(ImVec2(c.x - r * 0.32f, c.y - r * 0.2f), ImVec2(c.x + r * 0.32f, c.y - r * 0.2f), col, th);
            dl->AddLine(ImVec2(c.x - r * 0.32f, c.y + r * 0.25f), ImVec2(c.x + r * 0.18f, c.y + r * 0.25f), col, th);
            break;
        }
    }
}

bool slider_row(
    const char* id,
    const char* label,
    float* value,
    float min_v,
    float max_v,
    const char* fmt,
    const AppFonts& f,
    const char* hint,
    float default_val,
    bool has_default
) {
    ImGui::PushID(id);
    char val_buf[64];
    std::snprintf(val_buf, sizeof(val_buf), fmt, *value);

    const float avail = ImGui::GetContentRegionAvail().x;
    ImGui::PushFont(f.semibold);
    ImGui::TextColored(ImColor(Palette::TextPrimary), "%s", label);
    ImGui::PopFont();

    // Right-aligned monospace rounded value pill
    ImGui::PushFont(f.mono);
    ImVec2 vs = ImGui::CalcTextSize(val_buf);
    ImGui::PopFont();
    float pill_w = vs.x + f.s(16.0f);
    float pill_h = vs.y + f.s(6.0f);
    ImGui::SameLine(std::max(f.s(20), avail - pill_w));
    ImVec2 pp = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(pp, ImVec2(pp.x + pill_w, pp.y + pill_h), Palette::BgElevated, f.s(7.0f));
    dl->AddRect(pp, ImVec2(pp.x + pill_w, pp.y + pill_h), Palette::Border, f.s(7.0f));
    dl->AddText(f.mono, f.mono->LegacySize, ImVec2(pp.x + f.s(8.0f), pp.y + f.s(3.0f)), Palette::TextPrimary, val_buf);
    ImGui::Dummy(ImVec2(pill_w, pill_h));

    if (hint && hint[0]) {
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() - f.s(4.0f));
        ImGui::PushFont(f.small);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + avail);
        ImGui::TextColored(ImColor(Palette::TextDim), "%s", hint);
        ImGui::PopTextWrapPos();
        ImGui::PopFont();
    }

    ImVec2 p = ImGui::GetCursorScreenPos();
    const float w = avail;
    const float h = f.s(28.0f);
    ImGui::InvisibleButton("##sld", ImVec2(w, h));
    bool changed = false;
    if (has_default && ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0)) {
        *value = std::clamp(default_val, min_v, max_v);
        changed = true;
    } else if (ImGui::IsItemActive() && (ImGui::IsMouseDragging(0) || ImGui::IsMouseClicked(0))) {
        float t = std::clamp((ImGui::GetIO().MousePos.x - p.x) / std::max(1.0f, w), 0.0f, 1.0f);
        float nv = min_v + t * (max_v - min_v);
        if (std::fabs(nv - *value) > 1e-5f) {
            *value = nv;
            changed = true;
        }
    }
    bool hovered = ImGui::IsItemHovered() || ImGui::IsItemActive();
    float ht = smooth_state(ImGui::GetItemID(), hovered ? 1.0f : 0.0f, 16.0f);

    float cy = p.y + h * 0.5f;
    float track_h = f.s(6.0f);
    float t = std::clamp((*value - min_v) / std::max(1e-6f, max_v - min_v), 0.0f, 1.0f);
    float pad_x = f.s(8.0f);
    float knob_x = p.x + pad_x + t * (w - pad_x * 2.0f);

    dl->AddRectFilled(ImVec2(p.x, cy - track_h * 0.5f), ImVec2(p.x + w, cy + track_h * 0.5f), IM_COL32(48, 48, 56, 255), track_h * 0.5f);
    if (knob_x > p.x + f.s(2.0f)) {
        dl->AddRectFilled(ImVec2(p.x, cy - track_h * 0.5f), ImVec2(knob_x, cy + track_h * 0.5f), Palette::White, track_h * 0.5f);
    }
    if (ht > 0.02f) {
        dl->AddCircleFilled(ImVec2(knob_x, cy), f.s(12.0f), IM_COL32(255, 255, 255, static_cast<int>(ht * 36.0f)), 24);
    }
    float kr = f.s(7.5f + 1.2f * ht);
    dl->AddCircleFilled(ImVec2(knob_x, cy), kr, Palette::White, 28);
    dl->AddCircle(ImVec2(knob_x, cy), kr + f.s(1.0f), Palette::BgCard, 28, f.s(1.6f));

    ImGui::PopID();
    return changed;
}

bool toggle_row(const char* id, const char* label, bool* value, const AppFonts& f, const char* sublabel) {
    ImGui::PushID(id);
    const float avail = ImGui::GetContentRegionAvail().x;
    ImVec2 p = ImGui::GetCursorScreenPos();
    const float sw_w = f.s(46.0f);
    const float sw_h = f.s(26.0f);

    ImGui::BeginGroup();
    ImGui::PushFont(f.semibold);
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + std::max(f.s(80), avail - sw_w - f.s(14)));
    ImGui::TextColored(ImColor(Palette::TextPrimary), "%s", label);
    ImGui::PopTextWrapPos();
    ImGui::PopFont();
    if (sublabel && sublabel[0]) {
        ImGui::PushFont(f.small);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + std::max(f.s(80), avail - sw_w - f.s(14)));
        ImGui::TextColored(ImColor(Palette::TextDim), "%s", sublabel);
        ImGui::PopTextWrapPos();
        ImGui::PopFont();
    }
    ImGui::EndGroup();

    float group_h = std::max(sw_h, ImGui::GetItemRectSize().y);
    ImGui::SameLine(std::max(f.s(10), avail - sw_w));
    ImVec2 sp = ImGui::GetCursorScreenPos();
    sp.y = p.y + (group_h - sw_h) * 0.5f;
    ImGui::SetCursorScreenPos(sp);
    bool clicked = ImGui::InvisibleButton("##tog", ImVec2(sw_w, sw_h));
    if (clicked) *value = !*value;

    float anim = smooth_state(ImGui::GetItemID(), *value ? 1.0f : 0.0f, 16.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    int bg_r = static_cast<int>(46 + (255 - 46) * anim);
    int bg_g = static_cast<int>(46 + (255 - 46) * anim);
    int bg_b = static_cast<int>(54 + (255 - 54) * anim);
    int kn_lum = static_cast<int>(210 + (14 - 210) * anim);

    dl->AddRectFilled(sp, ImVec2(sp.x + sw_w, sp.y + sw_h), IM_COL32(bg_r, bg_g, bg_b, 255), sw_h * 0.5f);
    if (anim < 0.9f) {
        dl->AddRect(sp, ImVec2(sp.x + sw_w, sp.y + sw_h), Palette::BorderHover, sw_h * 0.5f);
    }
    float kx = sp.x + sw_h * 0.5f + anim * (sw_w - sw_h);
    dl->AddCircleFilled(ImVec2(kx, sp.y + sw_h * 0.5f), sw_h * 0.35f, IM_COL32(kn_lum, kn_lum, kn_lum, 255), 24);

    ImGui::PopID();
    return clicked;
}

bool segmented_control(const char* id, int* current_idx, const char* const* items, int count, const AppFonts& f, float height) {
    ImGui::PushID(id);
    const float w = ImGui::GetContentRegionAvail().x;
    const float h = f.s(height);
    const float pad = f.s(4.0f);
    ImVec2 p = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), Palette::BgChrome, f.s(12.0f));
    dl->AddRect(p, ImVec2(p.x + w, p.y + h), Palette::Border, f.s(12.0f));

    bool changed = false;
    float seg_w = (w - pad * 2.0f) / std::max(1, count);
    float anim_pos = smooth_state(ImGui::GetID("##seg_anim"), static_cast<float>(*current_idx), 16.0f);

    // Animated white pill background
    ImVec2 pill_min(p.x + pad + anim_pos * seg_w, p.y + pad);
    ImVec2 pill_max(pill_min.x + seg_w, p.y + h - pad);
    dl->AddRectFilled(pill_min, pill_max, Palette::White, f.s(9.0f));

    for (int i = 0; i < count; ++i) {
        ImVec2 bp(p.x + pad + i * seg_w, p.y + pad);
        ImGui::SetCursorScreenPos(bp);
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("##seg_b", ImVec2(seg_w, h - pad * 2.0f))) {
            if (*current_idx != i) {
                *current_idx = i;
                changed = true;
            }
        }
        bool sel = (*current_idx == i);
        bool hov = ImGui::IsItemHovered();
        ImU32 tc = sel ? Palette::Ink : (hov ? Palette::TextPrimary : Palette::TextSecondary);
        ImFont* fn = sel ? f.semibold : f.regular;
        ImVec2 ts = fn->CalcTextSizeA(fn->LegacySize, FLT_MAX, 0.0f, items[i]);
        dl->AddText(fn, fn->LegacySize, ImVec2(bp.x + (seg_w - ts.x) * 0.5f, bp.y + (h - pad * 2.0f - ts.y) * 0.5f), tc, items[i]);
        ImGui::PopID();
    }

    ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + h + f.s(4.0f)));
    ImGui::Dummy(ImVec2(w, 0));
    ImGui::PopID();
    return changed;
}

bool pill_button(const char* label, bool primary_white, const AppFonts& f, const ImVec2& size) {
    ImGui::PushFont(f.semibold);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, f.s(999.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(f.s(18), f.s(10)));
    if (primary_white) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(1.0f, 1.0f, 1.0f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.90f, 0.90f, 0.92f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.80f, 0.80f, 0.84f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.04f, 0.04f, 0.05f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(1.0f, 1.0f, 1.0f, 0.0f));
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.13f, 0.13f, 0.15f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.18f, 0.18f, 0.21f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.24f, 0.24f, 0.28f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.95f, 0.95f, 0.96f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.22f, 0.22f, 0.26f, 1.0f));
    }
    bool clicked = ImGui::Button(label, size);
    ImGui::PopStyleColor(5);
    ImGui::PopStyleVar(2);
    ImGui::PopFont();
    return clicked;
}

void info_pill(const char* label, const char* value, const AppFonts& f, bool highlight) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 p = ImGui::GetCursorScreenPos();
    ImVec2 ls = f.small->CalcTextSizeA(f.small->LegacySize, FLT_MAX, 0.0f, label);
    ImVec2 vs = f.mono->CalcTextSizeA(f.mono->LegacySize, FLT_MAX, 0.0f, value);
    float h = f.s(30.0f);
    float w = ls.x + vs.x + f.s(28.0f);
    ImU32 bg = highlight ? Palette::White : Palette::BgElevated;
    ImU32 lc = highlight ? IM_COL32(75, 75, 82, 255) : Palette::TextDim;
    ImU32 vc = highlight ? Palette::Ink : Palette::TextPrimary;

    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), bg, h * 0.5f);
    if (!highlight) dl->AddRect(p, ImVec2(p.x + w, p.y + h), Palette::Border, h * 0.5f);
    dl->AddText(f.small, f.small->LegacySize, ImVec2(p.x + f.s(11.0f), p.y + (h - ls.y) * 0.5f), lc, label);
    dl->AddText(f.mono, f.mono->LegacySize, ImVec2(p.x + f.s(16.0f) + ls.x, p.y + (h - vs.y) * 0.5f), vc, value);
    ImGui::Dummy(ImVec2(w, h));
}

void draw_visualizer(const VisualTelemetry& tel, const AppFonts& f, float height) {
    ImVec2 p = ImGui::GetCursorScreenPos();
    const float w = ImGui::GetContentRegionAvail().x;
    const float h = f.s(height);
    ImDrawList* dl = ImGui::GetWindowDrawList();

    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), Palette::BgChrome, f.s(14.0f));
    dl->AddRect(p, ImVec2(p.x + w, p.y + h), Palette::Border, f.s(14.0f), 0, 1.0f);

    // Subtle monochrome horizontal grid lines
    const float pad_x = f.s(16.0f);
    const float mid_y = p.y + h * 0.43f;
    for (int g = -1; g <= 1; ++g) {
        float gy = mid_y + g * h * 0.20f;
        dl->AddLine(ImVec2(p.x + pad_x, gy), ImVec2(p.x + w - pad_x, gy),
                    g == 0 ? IM_COL32(46, 46, 54, 255) : IM_COL32(28, 28, 33, 255), 1.0f);
    }

    // Minimalist rounded spectrum bars along bottom
    const float spec_base = p.y + h - f.s(10.0f);
    const float spec_max_h = h * 0.29f;
    const float bar_area_w = w - pad_x * 2.0f;
    const float step = bar_area_w / static_cast<float>(VisualTelemetry::kSpecBars);
    for (size_t b = 0; b < VisualTelemetry::kSpecBars; ++b) {
        float v = std::clamp(tel.spec_out[b], 0.0f, 1.0f);
        float bh = std::max(f.s(3.0f), v * spec_max_h);
        float x0 = p.x + pad_x + b * step + f.s(1.5f);
        float x1 = x0 + std::max(f.s(2.5f), step - f.s(4.0f));
        int lum = 68 + static_cast<int>(180 * v);
        dl->AddRectFilled(ImVec2(x0, spec_base - bh), ImVec2(x1, spec_base), IM_COL32(lum, lum, lum, 165), f.s(2.5f));
    }

    // Input waveform (soft gray) + Output waveform (crisp white + subtle glow pass)
    const float amp = h * 0.30f;
    const float ww = w - pad_x * 2.0f;
    ImVec2 prev_in, prev_out;
    for (size_t i = 0; i < VisualTelemetry::kWavePoints; ++i) {
        float x = p.x + pad_x + (static_cast<float>(i) / static_cast<float>(VisualTelemetry::kWavePoints - 1)) * ww;
        float yi = mid_y - std::clamp(tel.wave_in[i] * 1.35f, -1.0f, 1.0f) * amp;
        float yo = mid_y - std::clamp(tel.wave_out[i] * 1.35f, -1.0f, 1.0f) * amp;
        if (i > 0) {
            dl->AddLine(prev_in, ImVec2(x, yi), Palette::WaveIn, f.s(1.3f));
            dl->AddLine(prev_out, ImVec2(x, yo), Palette::WaveOutGlow, f.s(5.0f));
            dl->AddLine(prev_out, ImVec2(x, yo), Palette::WaveOut, f.s(1.85f));
        }
        prev_in = ImVec2(x, yi);
        prev_out = ImVec2(x, yo);
    }

    const char* leg = "Вход (серый)  •  Выход (белый)";
    ImVec2 ls = f.small->CalcTextSizeA(f.small->LegacySize, FLT_MAX, 0.0f, leg);
    dl->AddText(f.small, f.small->LegacySize, ImVec2(p.x + w - ls.x - f.s(14.0f), p.y + f.s(10.0f)), Palette::TextDim, leg);

    ImGui::Dummy(ImVec2(w, h));
}

void draw_vu_meter(const char* label, float level_db, float peak_db, const AppFonts& f, float width) {
    const float w = (width > 0.0f) ? width : ImGui::GetContentRegionAvail().x;
    char db_txt[32];
    if (level_db <= -90.0f) std::snprintf(db_txt, sizeof(db_txt), "-inf дБ");
    else std::snprintf(db_txt, sizeof(db_txt), "%.0f дБ", level_db);

    ImVec2 p = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    dl->AddText(f.small, f.small->LegacySize, p, Palette::TextSecondary, label);
    ImVec2 ds = f.mono->CalcTextSizeA(f.mono->LegacySize, FLT_MAX, 0.0f, db_txt);
    dl->AddText(f.mono, f.mono->LegacySize, ImVec2(p.x + w - ds.x, p.y), Palette::TextPrimary, db_txt);

    const float bar_y = p.y + f.small->LegacySize + f.s(7.0f);
    const float bar_h = f.s(8.0f);
    dl->AddRectFilled(ImVec2(p.x, bar_y), ImVec2(p.x + w, bar_y + bar_h), IM_COL32(42, 42, 49, 255), bar_h * 0.5f);

    float norm = std::clamp((level_db + 60.0f) / 60.0f, 0.0f, 1.0f);
    float pk_norm = std::clamp((peak_db + 60.0f) / 60.0f, 0.0f, 1.0f);
    if (norm > 0.005f) {
        dl->AddRectFilled(ImVec2(p.x, bar_y), ImVec2(p.x + w * norm, bar_y + bar_h), Palette::White, bar_h * 0.5f);
    }
    if (pk_norm > 0.02f) {
        float px = p.x + w * pk_norm;
        dl->AddRectFilled(ImVec2(px - f.s(1.5f), bar_y - f.s(2.0f)), ImVec2(px + f.s(1.5f), bar_y + bar_h + f.s(2.0f)), Palette::White, f.s(1.0f));
    }

    ImGui::Dummy(ImVec2(w, f.small->LegacySize + bar_h + f.s(10.0f)));
}

} // namespace mv::widgets
