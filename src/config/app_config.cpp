#include "config/app_config.h"

#include <windows.h>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include "json.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace mv {

std::string utf8_from_wide(const std::wstring& w) {
    if (w.empty()) return {};
    int needed = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string out(needed, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), out.data(), needed, nullptr, nullptr);
    return out;
}

std::wstring wide_from_utf8(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring out(needed, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

std::string get_exe_dir() {
    wchar_t buf[MAX_PATH * 4]{};
    DWORD len = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
    if (len == 0) return ".";
    fs::path p(std::wstring(buf, len));
    return utf8_from_wide(p.parent_path().wstring());
}

static void voice_settings_to_json(const VoiceSettings& v, json& j) {
    j = json{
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
        {"dry_wet", v.dry_wet}
    };
}

static void json_to_voice_settings(const json& j, VoiceSettings& v) {
    auto get_f = [&](const char* k, float def) { return j.contains(k) && j[k].is_number() ? j[k].get<float>() : def; };
    auto get_i = [&](const char* k, int def) { return j.contains(k) && j[k].is_number() ? j[k].get<int>() : def; };
    auto get_b = [&](const char* k, bool def) { return j.contains(k) && j[k].is_boolean() ? j[k].get<bool>() : def; };

    int eng = std::clamp(get_i("engine", static_cast<int>(v.engine)), 0, 1);
    v.engine = static_cast<VoiceEngine>(eng);
    v.pitch_semitones = std::clamp(get_f("pitch_semitones", v.pitch_semitones), -12.0f, 24.0f);
    v.formant_shift = std::clamp(get_f("formant_shift", v.formant_shift), -3.0f, 3.0f);
    v.index_rate = std::clamp(get_f("index_rate", v.index_rate), 0.0f, 1.0f);
    v.protect = std::clamp(get_f("protect", v.protect), 0.0f, 0.5f);
    v.rms_mix_rate = std::clamp(get_f("rms_mix_rate", v.rms_mix_rate), 0.0f, 1.0f);
    v.f0_filter_radius = std::clamp(get_i("f0_filter_radius", v.f0_filter_radius), 0, 7);
    v.warm_mic_filter = get_b("warm_mic_filter", v.warm_mic_filter);
    int pm = std::clamp(get_i("pitch_method", 0), 0, 2);
    v.pitch_method = static_cast<PitchMethod>(pm);
    v.seed_steps = std::clamp(get_i("seed_steps", v.seed_steps), 2, 30);
    v.seed_cfg_sim = std::clamp(get_f("seed_cfg_sim", v.seed_cfg_sim), 0.0f, 1.5f);
    v.seed_cfg_intel = std::clamp(get_f("seed_cfg_intel", v.seed_cfg_intel), 0.0f, 1.5f);
    v.seed_ref_sec = std::clamp(get_f("seed_ref_sec", v.seed_ref_sec), 2.0f, 15.0f);
    if (j.contains("seed_custom_ref_wav") && j["seed_custom_ref_wav"].is_string()) {
        v.seed_custom_ref_wav = j["seed_custom_ref_wav"].get<std::string>();
    }
    v.chunk_ms = std::clamp(get_i("chunk_ms", v.chunk_ms), 160, 480);
    v.context_ms = std::clamp(get_i("context_ms", v.context_ms), 320, 1600);
    v.crossfade_ms = std::clamp(get_i("crossfade_ms", v.crossfade_ms), 20, 60);
    v.gtcrn_enabled = get_b("gtcrn_enabled", v.gtcrn_enabled);
    v.gtcrn_strength = std::clamp(get_f("gtcrn_strength", v.gtcrn_strength), 0.0f, 1.0f);
    v.input_gain_db = std::clamp(get_f("input_gain_db", v.input_gain_db), -18.0f, 18.0f);
    v.noise_gate_db = std::clamp(get_f("noise_gate_db", v.noise_gate_db), -70.0f, -10.0f);
    v.noise_suppress = get_b("noise_suppress", v.noise_suppress);
    v.output_gain_db = std::clamp(get_f("output_gain_db", v.output_gain_db), -18.0f, 18.0f);
    v.eq_low_db = std::clamp(get_f("eq_low_db", v.eq_low_db), -12.0f, 12.0f);
    v.eq_mid_db = std::clamp(get_f("eq_mid_db", v.eq_mid_db), -12.0f, 12.0f);
    v.eq_air_db = std::clamp(get_f("eq_air_db", v.eq_air_db), -12.0f, 12.0f);
    v.deesser = std::clamp(get_f("deesser", v.deesser), 0.0f, 1.0f);
    v.compressor = std::clamp(get_f("compressor", v.compressor), 0.0f, 1.0f);
    v.limiter = get_b("limiter", v.limiter);
    v.dry_wet = std::clamp(get_f("dry_wet", v.dry_wet), 0.0f, 1.0f);
}

bool load_app_config(const std::string& path, AppConfig& out) {
    try {
        std::ifstream f(fs::path(wide_from_utf8(path)));
        if (!f.is_open()) return false;
        json j;
        f >> j;
        if (j.contains("active_voice_id") && j["active_voice_id"].is_string())
            out.active_voice_id = j["active_voice_id"].get<std::string>();
        if (j.contains("conversion_enabled") && j["conversion_enabled"].is_boolean())
            out.conversion_enabled = j["conversion_enabled"].get<bool>();
        if (j.contains("input_device_name") && j["input_device_name"].is_string())
            out.input_device_name = j["input_device_name"].get<std::string>();
        if (j.contains("output_device_name") && j["output_device_name"].is_string())
            out.output_device_name = j["output_device_name"].get<std::string>();
        if (j.contains("monitor_device_name") && j["monitor_device_name"].is_string())
            out.monitor_device_name = j["monitor_device_name"].get<std::string>();
        if (j.contains("monitor_enabled") && j["monitor_enabled"].is_boolean())
            out.monitor_enabled = j["monitor_enabled"].get<bool>();
        if (j.contains("monitor_volume") && j["monitor_volume"].is_number())
            out.monitor_volume = std::clamp(j["monitor_volume"].get<float>(), 0.0f, 1.5f);
        if (j.contains("backend") && j["backend"].is_number_integer())
            out.backend = static_cast<ComputeBackend>(std::clamp(j["backend"].get<int>(), 0, 2));
        if (j.contains("gpu_adapter_index") && j["gpu_adapter_index"].is_number_integer())
            out.gpu_adapter_index = j["gpu_adapter_index"].get<int>();
        if (j.contains("compact_mode") && j["compact_mode"].is_boolean())
            out.compact_mode = j["compact_mode"].get<bool>();
        if (j.contains("user_base_f0_hz") && j["user_base_f0_hz"].is_number())
            out.user_base_f0_hz = std::clamp(j["user_base_f0_hz"].get<float>(), 0.0f, 400.0f);
        if (j.contains("auto_pitch_per_voice") && j["auto_pitch_per_voice"].is_boolean())
            out.auto_pitch_per_voice = j["auto_pitch_per_voice"].get<bool>();
        if (j.contains("manifest_url_override") && j["manifest_url_override"].is_string())
            out.manifest_url_override = j["manifest_url_override"].get<std::string>();
        if (j.contains("voice") && j["voice"].is_object())
            json_to_voice_settings(j["voice"], out.voice);
        return true;
    } catch (...) {
        return false;
    }
}

bool save_app_config(const std::string& path, const AppConfig& cfg) {
    try {
        json vj;
        voice_settings_to_json(cfg.voice, vj);
        json j{
            {"active_voice_id", cfg.active_voice_id},
            {"conversion_enabled", cfg.conversion_enabled},
            {"input_device_name", cfg.input_device_name},
            {"output_device_name", cfg.output_device_name},
            {"monitor_device_name", cfg.monitor_device_name},
            {"monitor_enabled", cfg.monitor_enabled},
            {"monitor_volume", cfg.monitor_volume},
            {"backend", static_cast<int>(cfg.backend)},
            {"gpu_adapter_index", cfg.gpu_adapter_index},
            {"compact_mode", cfg.compact_mode},
            {"user_base_f0_hz", cfg.user_base_f0_hz},
            {"auto_pitch_per_voice", cfg.auto_pitch_per_voice},
            {"manifest_url_override", cfg.manifest_url_override},
            {"voice", vj}
        };
        std::ofstream f(fs::path(wide_from_utf8(path)));
        if (!f.is_open()) return false;
        f << j.dump(2);
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<VoiceProfile> scan_voices(const std::string& voices_dir) {
    std::vector<VoiceProfile> result;
    std::error_code ec;
    fs::path root(wide_from_utf8(voices_dir));
    if (!fs::exists(root, ec)) return result;

    std::vector<fs::directory_entry> entries;
    for (const auto& e : fs::directory_iterator(root, ec)) {
        if (e.is_directory(ec)) entries.push_back(e);
    }
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        return a.path().filename().wstring() < b.path().filename().wstring();
    });

    for (const auto& e : entries) {
        fs::path meta_path = e.path() / L"voice.json";
        VoiceProfile vp;
        vp.id = utf8_from_wide(e.path().filename().wstring());
        vp.folder_path = utf8_from_wide(e.path().wstring());
        vp.name = vp.id;
        vp.model_path = utf8_from_wide((e.path() / L"model.onnx").wstring());

        if (fs::exists(meta_path, ec)) {
            try {
                std::ifstream f(meta_path);
                json j;
                f >> j;
                if (j.contains("name") && j["name"].is_string()) vp.name = j["name"].get<std::string>();
                if (j.contains("description") && j["description"].is_string()) vp.description = j["description"].get<std::string>();
                if (j.contains("sample_rate") && j["sample_rate"].is_number_integer()) vp.sample_rate = j["sample_rate"].get<int>();
                if (j.contains("default_pitch") && j["default_pitch"].is_number_integer()) vp.default_pitch = j["default_pitch"].get<int>();
                if (j.contains("default_index_rate") && j["default_index_rate"].is_number()) vp.default_index_rate = j["default_index_rate"].get<float>();
                if (j.contains("default_protect") && j["default_protect"].is_number()) vp.default_protect = j["default_protect"].get<float>();
                if (j.contains("target_f0_hz") && j["target_f0_hz"].is_number()) vp.target_f0_hz = j["target_f0_hz"].get<float>();
                if (j.contains("avatar") && j["avatar"].is_string()) vp.avatar = j["avatar"].get<std::string>();
                if (j.contains("n_speakers") && j["n_speakers"].is_number_integer()) vp.n_speakers = j["n_speakers"].get<int>();
                if (j.contains("model_file") && j["model_file"].is_string()) {
                    vp.model_path = utf8_from_wide((e.path() / wide_from_utf8(j["model_file"].get<std::string>())).wstring());
                }
                if (j.contains("index_file") && j["index_file"].is_string() && !j["index_file"].get<std::string>().empty()) {
                    fs::path ip = e.path() / wide_from_utf8(j["index_file"].get<std::string>());
                    if (fs::exists(ip, ec)) vp.index_path = utf8_from_wide(ip.wstring());
                }
            } catch (...) {
                // fallback to defaults below
            }
        } else {
            // Auto-detect any .onnx and .vidx in folder
            for (const auto& fe : fs::directory_iterator(e.path(), ec)) {
                auto ext = fe.path().extension().wstring();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::towlower);
                if (ext == L".onnx") vp.model_path = utf8_from_wide(fe.path().wstring());
                if (ext == L".vidx") vp.index_path = utf8_from_wide(fe.path().wstring());
            }
        }

        if (fs::exists(fs::path(wide_from_utf8(vp.model_path)), ec)) {
            result.push_back(std::move(vp));
        }
    }
    return result;
}

std::vector<Preset> scan_presets(const std::string& presets_dir) {
    std::vector<Preset> out;
    std::error_code ec;
    fs::path root(wide_from_utf8(presets_dir));
    if (!fs::exists(root, ec)) return out;

    for (const auto& e : fs::directory_iterator(root, ec)) {
        if (!e.is_regular_file(ec)) continue;
        if (e.path().extension() != L".json") continue;
        try {
            std::ifstream f(e.path());
            json j;
            f >> j;
            Preset p;
            p.filename = utf8_from_wide(e.path().filename().wstring());
            p.name = j.value("name", p.filename);
            p.description = j.value("description", "");
            if (j.contains("settings") && j["settings"].is_object()) {
                json_to_voice_settings(j["settings"], p.settings);
            }
            out.push_back(std::move(p));
        } catch (...) {}
    }
    std::sort(out.begin(), out.end(), [](const Preset& a, const Preset& b) {
        return a.filename < b.filename;
    });
    return out;
}

bool save_preset(const std::string& presets_dir, const Preset& preset) {
    try {
        fs::path root(wide_from_utf8(presets_dir));
        fs::create_directories(root);
        json sj;
        voice_settings_to_json(preset.settings, sj);
        json j{
            {"name", preset.name},
            {"description", preset.description},
            {"settings", sj}
        };
        std::string fname = preset.filename.empty() ? "custom.json" : preset.filename;
        if (fname.size() < 5 || fname.substr(fname.size() - 5) != ".json") fname += ".json";
        std::ofstream f(root / wide_from_utf8(fname));
        if (!f.is_open()) return false;
        f << j.dump(2);
        return true;
    } catch (...) {
        return false;
    }
}

bool delete_preset(const std::string& presets_dir, const std::string& filename) {
    std::error_code ec;
    fs::path p = fs::path(wide_from_utf8(presets_dir)) / wide_from_utf8(filename);
    return fs::remove(p, ec);
}

} // namespace mv
