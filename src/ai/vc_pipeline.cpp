#include "ai/vc_pipeline.h"
#include "audio/dsp.h"
#include "audio/fft.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>

namespace mv {

VcPipeline::VcPipeline() = default;
VcPipeline::~VcPipeline() = default;

bool VcPipeline::init_runtime(std::string& err_out) {
    return ort_.initialize(err_out);
}

std::string VcPipeline::active_backend() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return backend_desc_;
}

VoiceProfile VcPipeline::active_voice() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return current_profile_;
}

StageTimings VcPipeline::last_timings() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_timings_;
}

void VcPipeline::reset_stream() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        sola_prev_tail_.clear();
        sola_initialized_ = false;
        sola_acc_offset_ = 0;
        vad_hold_chunks_ = 0;
        was_silent_ = true;
    }
    {
        std::lock_guard<std::mutex> lock(gtcrn_mutex_);
        gtcrn_.reset();
    }
}

static bool resolve_use_dml(const OrtRuntime& ort, ComputeBackend backend) {
    if (backend == ComputeBackend::Cpu) return false;
    // Auto and DirectML both use DirectML on any hardware GPU (RTX 5070, RTX 2060, AMD, Intel Arc).
    // With FCPE + GTCRN on CPU, DirectML runs ContentVec + RVC Gen significantly faster (e.g. 223ms vs 330ms on Arc 130T).
    return ort.has_dml() && !ort.adapters().empty();
}

bool VcPipeline::load_base_models(const std::string& base_dir, ComputeBackend backend, int gpu_index, std::string& err_out) {
    std::lock_guard<std::mutex> lock(mutex_);
    ready_.store(false);

    if (!ort_.is_ready() && !ort_.initialize(err_out)) return false;

    const bool use_dml = resolve_use_dml(ort_, backend);
    const std::string cv_path = base_dir + "\\contentvec_768l12.onnx";
    const std::string fcpe_path = base_dir + "\\fcpe.onnx";
    const std::string rm_path = base_dir + "\\rmvpe.onnx";
    const std::string gt_path = base_dir + "\\gtcrn_simple.onnx";

    std::string cv_desc, rm_desc;
    if (!contentvec_.load(ort_, cv_path, use_dml, gpu_index, cv_desc, err_out)) {
        err_out = "ContentVec: " + err_out;
        return false;
    }

    // Load FCPE fast neural F0 extractor on CPU (43.6 MB, ~11 ms per 750 ms window)
    std::error_code ec;
    const bool has_fcpe_file = std::filesystem::exists(std::filesystem::path(wide_from_utf8(fcpe_path)), ec);
    const bool has_rm_file = std::filesystem::exists(std::filesystem::path(wide_from_utf8(rm_path)), ec);

    if (has_fcpe_file) {
        if (!fcpe_.load(ort_, fcpe_path, err_out)) {
            err_out = "FCPE: " + err_out;
            return false;
        }
    }
    if (has_rm_file) {
        std::string rerr;
        rmvpe_.load(ort_, rm_path, use_dml, gpu_index, rm_desc, rerr);
    }
    if (!fcpe_.is_loaded() && !rmvpe_.is_loaded()) {
        err_out = "Не найден экстрактор тона (fcpe.onnx или rmvpe.onnx)";
        return false;
    }

    // Load ultra-light GTCRN neural denoiser on CPU (2 threads, zero GPU queue contention)
    {
        std::lock_guard<std::mutex> glock(gtcrn_mutex_);
        std::string gerr;
        gtcrn_.load(ort_, gt_path, gerr);
    }

    backend_desc_ = cv_desc;
    ready_.store(voice_.is_loaded());
    return true;
}

bool VcPipeline::load_voice(const VoiceProfile& profile, ComputeBackend backend, int gpu_index, std::string& err_out) {
    std::lock_guard<std::mutex> lock(mutex_);
    ready_.store(false);

    if (!ort_.is_ready() && !ort_.initialize(err_out)) return false;

    const bool use_dml = resolve_use_dml(ort_, backend);
    std::string used_desc;
    if (!voice_.load(ort_, profile, use_dml, gpu_index, used_desc, err_out)) {
        err_out = "Модель голоса (" + profile.name + "): " + err_out;
        return false;
    }
    current_profile_ = profile;
    backend_desc_ = used_desc;
    sola_prev_tail_.clear();
    sola_initialized_ = false;
    sola_acc_offset_ = 0;
    vad_hold_chunks_ = 0;
    was_silent_ = true;
    ready_.store(contentvec_.is_loaded() && (fcpe_.is_loaded() || rmvpe_.is_loaded()) && voice_.is_loaded());
    return true;
}

bool VcPipeline::load_seed_vc(const std::string& seed_dir, ComputeBackend backend, int gpu_index, std::string& err_out) {
    std::lock_guard<std::mutex> lock(mutex_);
    seed_ready_.store(false);
    if (!ort_.is_ready() && !ort_.initialize(err_out)) return false;
    const bool use_dml = resolve_use_dml(ort_, backend);
    std::string used_desc;
    if (!seed_vc_.load_models(ort_, seed_dir, use_dml, gpu_index, used_desc, err_out)) {
        return false;
    }
    sola_prev_tail_.clear();
    sola_initialized_ = false;
    sola_acc_offset_ = 0;
    vad_hold_chunks_ = 0;
    was_silent_ = true;
    seed_ready_.store(seed_vc_.is_ready());
    return true;
}

bool VcPipeline::load_seed_reference(const std::string& wav_path, float max_sec, std::string& err_out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!seed_vc_.load_reference_wav(wav_path, max_sec, err_out)) {
        seed_ready_.store(seed_vc_.is_ready());
        return false;
    }
    seed_ready_.store(seed_vc_.is_ready());
    return true;
}

void VcPipeline::unload_seed_vc() {
    std::lock_guard<std::mutex> lock(mutex_);
    seed_ready_.store(false);
    seed_vc_.unload();
}

bool VcPipeline::has_seed_vc() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return seed_vc_.is_models_loaded();
}

bool VcPipeline::seed_vc_ready() const {
    return seed_ready_.load();
}

std::string VcPipeline::seed_backend_desc() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return seed_vc_.backend_desc();
}

std::string VcPipeline::seed_active_ref() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return seed_vc_.active_ref_path();
}

bool VcPipeline::denoise_16k_stream(const float* in_16k, size_t n_samples, float strength, std::vector<float>& out_16k, float& gtcrn_ms_out, std::string& err_out) {
    auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(gtcrn_mutex_);
    bool ok = gtcrn_.process_stream(in_16k, n_samples, strength, out_16k, err_out);
    auto t1 = std::chrono::steady_clock::now();
    gtcrn_ms_out = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return ok;
}

bool VcPipeline::denoise_wav_test(const float* in_16k, size_t n, float strength, std::vector<float>& out_16k, float& ms_out, std::string& err_out) {
    auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(gtcrn_mutex_);
    bool ok = gtcrn_.denoise_batch(in_16k, n, strength, out_16k, err_out);
    auto t1 = std::chrono::steady_clock::now();
    ms_out = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return ok;
}

void VcPipeline::median_filter_voiced_f0(std::vector<float>& f0_hz, int radius) {
    if (radius <= 0 || f0_hz.size() < 3) return;
    const int n = static_cast<int>(f0_hz.size());
    std::vector<float> filtered = f0_hz;
    std::vector<float> win;
    win.reserve(static_cast<size_t>(radius * 2 + 1));
    for (int i = 0; i < n; ++i) {
        if (f0_hz[i] <= 10.0f) continue; // preserve unvoiced frames untouched
        win.clear();
        int a = std::max(0, i - radius);
        int b = std::min(n - 1, i + radius);
        for (int j = a; j <= b; ++j) {
            if (f0_hz[j] > 10.0f) win.push_back(f0_hz[j]);
        }
        if (win.size() >= 3) {
            size_t mid = win.size() / 2;
            std::nth_element(win.begin(), win.begin() + static_cast<ptrdiff_t>(mid), win.end());
            filtered[i] = win[mid];
        }
    }
    f0_hz.swap(filtered);
}

float VcPipeline::measure_median_f0_16k(const float* audio_16k, size_t n) {
    if (!audio_16k || n < 3200) return 0.0f;
    std::vector<float> clean;
    if (gtcrn_.is_loaded()) {
        std::string gerr;
        std::lock_guard<std::mutex> glock(gtcrn_mutex_);
        if (!gtcrn_.denoise_batch(audio_16k, n, 0.85f, clean, gerr)) {
            clean.assign(audio_16k, audio_16k + n);
        }
    } else {
        clean.assign(audio_16k, audio_16k + n);
    }

    std::vector<float> f0;
    std::string ferr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (fcpe_.is_loaded()) {
            fcpe_.extract(clean.data(), clean.size(), f0, ferr);
        } else if (rmvpe_.is_loaded()) {
            rmvpe_.extract(clean.data(), clean.size(), 0.03f, f0, ferr);
        } else {
            estimate_f0_yin(clean.data(), clean.size(), 16000, 160, 55.0f, 500.0f, f0);
        }
    }
    std::vector<float> voiced;
    voiced.reserve(f0.size());
    for (float v : f0) {
        if (v >= 60.0f && v <= 420.0f) voiced.push_back(v);
    }
    if (voiced.size() < 15) return 0.0f;
    size_t mid = voiced.size() / 2;
    std::nth_element(voiced.begin(), voiced.begin() + static_cast<ptrdiff_t>(mid), voiced.end());
    return voiced[mid];
}

void VcPipeline::quantize_f0_to_mel(
    const std::vector<float>& f0_hz,
    float pitch_shift_semitones,
    std::vector<int64_t>& pitch_q,
    std::vector<float>& pitch_f
) {
    const float mult = std::pow(2.0f, pitch_shift_semitones / 12.0f);
    const float f0_min = 50.0f;
    const float f0_max = 1100.0f;
    const float mel_min = 1127.0f * std::log(1.0f + f0_min / 700.0f);
    const float mel_max = 1127.0f * std::log(1.0f + f0_max / 700.0f);

    pitch_q.resize(f0_hz.size());
    pitch_f.resize(f0_hz.size());

    for (size_t i = 0; i < f0_hz.size(); ++i) {
        float f = f0_hz[i];
        if (f <= 10.0f) {
            pitch_q[i] = 1;
            pitch_f[i] = 0.0f;
            continue;
        }
        f *= mult;
        f = std::clamp(f, f0_min, f0_max);
        pitch_f[i] = f;
        float mel = 1127.0f * std::log(1.0f + f / 700.0f);
        int q = static_cast<int>(std::lrintf((mel - mel_min) * 254.0f / (mel_max - mel_min) + 1.0f));
        pitch_q[i] = std::clamp(q, 1, 255);
    }
}

void VcPipeline::apply_rms_envelope(
    const float* in_16k,
    size_t in_len,
    float* out_audio,
    size_t out_len,
    int out_sr,
    float rms_mix_rate
) {
    const float rate = std::clamp(rms_mix_rate, 0.0f, 1.0f);
    if (!in_16k || in_len < 320 || !out_audio || out_len < 320 || rate >= 0.999f) return;

    // 20 ms window, 10 ms hop matching official Applio/RVC change_rms()
    const size_t hop_in = 160;
    const size_t win_in = 320;
    const size_t n_frames = std::max<size_t>(2, in_len / hop_in);
    const double scale_out = static_cast<double>(out_len) / static_cast<double>(in_len);
    const size_t hop_out = std::max<size_t>(1, static_cast<size_t>(std::llround(hop_in * scale_out)));
    const size_t win_out = std::max<size_t>(2, static_cast<size_t>(std::llround(win_in * scale_out)));

    std::vector<float> gain_frames(n_frames, 1.0f);
    const float exponent = 1.0f - rate;

    for (size_t f = 0; f < n_frames; ++f) {
        size_t i0 = f * hop_in;
        size_t i1 = std::min(in_len, i0 + win_in);
        double sq_in = 0.0;
        for (size_t i = i0; i < i1; ++i) sq_in += in_16k[i] * in_16k[i];
        float rms_in = std::sqrt(static_cast<float>(sq_in / std::max<size_t>(1, i1 - i0)));

        size_t o0 = std::min(out_len - 1, f * hop_out);
        size_t o1 = std::min(out_len, o0 + win_out);
        double sq_out = 0.0;
        for (size_t i = o0; i < o1; ++i) sq_out += out_audio[i] * out_audio[i];
        float rms_out = std::sqrt(static_cast<float>(sq_out / std::max<size_t>(1, o1 - o0)));

        if (rms_in < 1e-4f && rms_out < 1e-4f) {
            gain_frames[f] = 1.0f;
        } else {
            float ratio = (rms_in + 1e-4f) / std::max(rms_out, 1e-3f);
            gain_frames[f] = std::clamp(std::pow(ratio, exponent), 0.35f, 2.0f);
        }
    }

    // Light 3-tap temporal smoothing prevents envelope pumping
    std::vector<float> smooth(n_frames, 1.0f);
    for (size_t f = 0; f < n_frames; ++f) {
        float g0 = gain_frames[(f > 0) ? (f - 1) : 0];
        float g1 = gain_frames[f];
        float g2 = gain_frames[(f + 1 < n_frames) ? (f + 1) : (n_frames - 1)];
        smooth[f] = 0.25f * g0 + 0.50f * g1 + 0.25f * g2;
    }

    const double inv_hop_out = 1.0 / static_cast<double>(std::max<size_t>(1, hop_out));
    for (size_t i = 0; i < out_len; ++i) {
        double pos = static_cast<double>(i) * inv_hop_out;
        size_t f0 = std::min(n_frames - 1, static_cast<size_t>(pos));
        size_t f1 = std::min(n_frames - 1, f0 + 1);
        float frac = static_cast<float>(pos - static_cast<double>(f0));
        float g = smooth[f0] * (1.0f - frac) + smooth[f1] * frac;
        out_audio[i] = std::clamp(out_audio[i] * g, -1.0f, 1.0f);
    }
    (void)out_sr;
}

void VcPipeline::apply_seed_silence_mask(
    const float* in_16k,
    size_t in_len,
    float* out_audio,
    size_t out_len,
    float gate_db
) {
    if (!in_16k || in_len < 320 || !out_audio || out_len < 320) return;

    constexpr size_t kHopIn = 160; // 10 ms @ 16 kHz
    constexpr size_t kWinIn = 320; // 20 ms @ 16 kHz
    constexpr float kHalfPi = 1.5707963267948966f;
    const size_t n_frames = std::max<size_t>(2, (in_len + kHopIn - 1) / kHopIn);
    const double scale_out = static_cast<double>(out_len) / static_cast<double>(in_len);
    const size_t hop_out = std::max<size_t>(1, static_cast<size_t>(std::llround(kHopIn * scale_out)));
    const size_t win_out = std::max<size_t>(2, static_cast<size_t>(std::llround(kWinIn * scale_out)));

    // Gate stays closed (0.0) at/below gate_db so room noise never leaks through Seed-VC;
    // opens smoothly over 10 dB so soft consonants & whispers come through cleanly.
    const float knee_lo = gate_db;
    const float knee_hi = gate_db + 10.0f;

    std::vector<float> rms_in(n_frames, 0.0f);
    std::vector<float> rms_out(n_frames, 0.0f);
    std::vector<float> raw_mask(n_frames, 0.0f);

    for (size_t f = 0; f < n_frames; ++f) {
        size_t i0 = std::min(in_len - 1, f * kHopIn);
        size_t i1 = std::min(in_len, i0 + kWinIn);
        double sq_in = 0.0;
        for (size_t i = i0; i < i1; ++i) sq_in += static_cast<double>(in_16k[i]) * in_16k[i];
        float ri = std::sqrt(static_cast<float>(sq_in / std::max<size_t>(1, i1 - i0)));
        rms_in[f] = ri;

        size_t o0 = std::min(out_len - 1, f * hop_out);
        size_t o1 = std::min(out_len, o0 + win_out);
        double sq_out = 0.0;
        for (size_t i = o0; i < o1; ++i) sq_out += static_cast<double>(out_audio[i]) * out_audio[i];
        rms_out[f] = std::sqrt(static_cast<float>(sq_out / std::max<size_t>(1, o1 - o0)));

        float db = lin_to_db(ri);
        if (db <= knee_lo) {
            raw_mask[f] = 0.0f;
        } else if (db >= knee_hi) {
            raw_mask[f] = 1.0f;
        } else {
            float t = (db - knee_lo) / (knee_hi - knee_lo);
            float s = std::sin(t * kHalfPi);
            raw_mask[f] = s * s;
        }
    }

    // 2-frame (20 ms) lookahead dilation so sharp initial consonants (п/т/к/с/ш) open before arrival.
    std::vector<float> dilated(n_frames, 0.0f);
    for (size_t f = 0; f < n_frames; ++f) {
        float m = raw_mask[f];
        if (f + 1 < n_frames) m = std::max(m, raw_mask[f + 1]);
        if (f + 2 < n_frames) m = std::max(m, raw_mask[f + 2]);
        dilated[f] = m;
    }

    // 14-frame (140 ms) smooth exponential release: no abrupt chops, dead silence between phrases.
    const float release_coeff = std::exp(-1.0f / 4.5f); // ~0.80 per 10 ms frame (~0.044 at 14 frames)
    std::vector<float> gain(n_frames, 0.0f);
    float env = 0.0f;
    for (size_t f = 0; f < n_frames; ++f) {
        if (dilated[f] >= env) {
            env = dilated[f];
        } else {
            env *= release_coeff;
            if (env < 0.002f) env = 0.0f;
            env = std::max(env, dilated[f]);
        }
        float g = env;

        // Per-frame diffusion spike cap: prevent loud hallucinations on quiet frames.
        const float ri = rms_in[f];
        const float ro = rms_out[f];
        if (ri < 0.04f && ro > 1e-4f) {
            const float max_ro = std::max(ri * 4.0f, 0.08f);
            if (ro > max_ro) {
                g = std::min(g, max_ro / ro);
            }
        }
        gain[f] = g;
    }

    // Light backward smoothing on release->attack step to avoid zipper clicks (keeps fast 20 ms lead).
    for (size_t f = n_frames - 1; f > 0; --f) {
        gain[f - 1] = std::max(gain[f - 1], gain[f] * 0.65f);
    }

    const double inv_hop_out = 1.0 / static_cast<double>(std::max<size_t>(1, hop_out));
    for (size_t i = 0; i < out_len; ++i) {
        double pos = static_cast<double>(i) * inv_hop_out;
        size_t f0 = std::min(n_frames - 1, static_cast<size_t>(pos));
        size_t f1 = std::min(n_frames - 1, f0 + 1);
        float frac = static_cast<float>(pos - static_cast<double>(f0));
        float g = gain[f0] * (1.0f - frac) + gain[f1] * frac;
        out_audio[i] = std::clamp(out_audio[i] * g, -1.0f, 1.0f);
    }
}

bool VcPipeline::run_rvc_block(
    const float* audio_16k,
    size_t num_16k,
    int skip_head_100hz,
    const VoiceSettings& settings,
    std::vector<float>& out_model_sr,
    StageTimings& timings_out,
    std::string& err_out
) {
    timings_out = {};
    auto ms_since = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<float, std::milli>(b - a).count();
    };

    // 1. Extract ContentVec 50 Hz features [T_50, 768] with 10 ms (160-sample) reflect padding
    // so frame boundaries align 1:1 with FCPE (100 Hz) with zero 12.5 ms offset.
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> feat_raw;
    int t50 = 0;
    const size_t pad_cv = (num_16k >= 161) ? 160 : (num_16k > 1 ? num_16k - 1 : 0);
    std::vector<float> cv_in;
    const float* cv_ptr = audio_16k;
    size_t cv_len = num_16k;
    if (pad_cv > 0) {
        cv_in.resize(num_16k + 2 * pad_cv);
        for (size_t i = 0; i < pad_cv; ++i) {
            cv_in[i] = audio_16k[pad_cv - i];
        }
        std::memcpy(cv_in.data() + pad_cv, audio_16k, num_16k * sizeof(float));
        for (size_t i = 0; i < pad_cv; ++i) {
            cv_in[pad_cv + num_16k + i] = audio_16k[num_16k - 2 - i];
        }
        cv_ptr = cv_in.data();
        cv_len = cv_in.size();
    }
    if (!contentvec_.encode(cv_ptr, cv_len, feat_raw, t50, err_out) || t50 <= 0) {
        return false;
    }
    auto t1 = std::chrono::steady_clock::now();
    timings_out.cv_ms = ms_since(t0, t1);

    // 2. Apply FAISS .vidx feature retrieval at 50 Hz (only on tail frames when skip_head > 0!)
    std::vector<float> feat_idx = feat_raw;
    if (voice_.index().is_loaded() && settings.index_rate > 0.005f) {
        const bool is_rt = (skip_head_100hz > 0);
        const int nprobe = is_rt ? 4 : 6;
        const int top_k = is_rt ? 6 : 8;
        int start_50 = std::max(0, (skip_head_100hz / 2) - 2);
        if (start_50 > 0 && start_50 < t50) {
            voice_.index().apply(
                feat_raw.data() + static_cast<size_t>(start_50) * 768,
                t50 - start_50,
                settings.index_rate,
                feat_idx.data() + static_cast<size_t>(start_50) * 768,
                nprobe, top_k
            );
        } else {
            voice_.index().apply(feat_raw.data(), t50, settings.index_rate, feat_idx.data(), nprobe, top_k);
        }
    }
    auto t2 = std::chrono::steady_clock::now();
    timings_out.idx_ms = ms_since(t1, t2);

    // 3. Upsample 50 Hz -> 100 Hz by 2x repeat
    int t_len = t50 * 2;
    std::vector<float> phone_100(static_cast<size_t>(t_len) * 768);
    std::vector<float> phone_raw_100(static_cast<size_t>(t_len) * 768);
    for (int i = 0; i < t50; ++i) {
        const float* si = feat_idx.data() + static_cast<size_t>(i) * 768;
        const float* sr = feat_raw.data() + static_cast<size_t>(i) * 768;
        std::memcpy(phone_100.data() + static_cast<size_t>(i * 2) * 768, si, 768 * sizeof(float));
        std::memcpy(phone_100.data() + static_cast<size_t>(i * 2 + 1) * 768, si, 768 * sizeof(float));
        std::memcpy(phone_raw_100.data() + static_cast<size_t>(i * 2) * 768, sr, 768 * sizeof(float));
        std::memcpy(phone_raw_100.data() + static_cast<size_t>(i * 2 + 1) * 768, sr, 768 * sizeof(float));
    }

    // 4. Extract F0 at 100 Hz (FCPE default -> RMVPE if requested & available -> YIN)
    std::vector<float> f0_hz;
    if (settings.pitch_method == PitchMethod::FCPE && fcpe_.is_loaded()) {
        if (!fcpe_.extract(audio_16k, num_16k, f0_hz, err_out)) return false;
    } else if (settings.pitch_method == PitchMethod::RMVPE && rmvpe_.is_loaded()) {
        if (!rmvpe_.extract(audio_16k, num_16k, 0.03f, f0_hz, err_out)) return false;
    } else if (settings.pitch_method == PitchMethod::RMVPE && fcpe_.is_loaded()) {
        // Transparent fallback when rmvpe.onnx isn't installed
        if (!fcpe_.extract(audio_16k, num_16k, f0_hz, err_out)) return false;
    } else {
        estimate_f0_yin(audio_16k, num_16k, 16000, 160, 50.0f, 1100.0f, f0_hz);
    }
    auto t3 = std::chrono::steady_clock::now();
    timings_out.f0_ms = ms_since(t2, t3);

    if (static_cast<int>(f0_hz.size()) < t_len) {
        float last = f0_hz.empty() ? 0.0f : f0_hz.back();
        f0_hz.resize(static_cast<size_t>(t_len), last);
    } else if (static_cast<int>(f0_hz.size()) > t_len) {
        f0_hz.resize(static_cast<size_t>(t_len));
    }

    // 4b. Voiced-only median filter removes micro pitch cracks & octave jumps (official Applio filter_radius=3)
    if (settings.f0_filter_radius > 0) {
        median_filter_voiced_f0(f0_hz, std::clamp(settings.f0_filter_radius, 0, 7));
    }

    // 5. Apply exact RVC Protect on unvoiced frames
    const float protect = std::clamp(settings.protect, 0.0f, 0.5f);
    if (protect < 0.499f) {
        const float keep_orig = 1.0f - protect;
        for (int i = 0; i < t_len; ++i) {
            if (f0_hz[i] <= 10.0f) {
                float* dst = phone_100.data() + static_cast<size_t>(i) * 768;
                const float* orig = phone_raw_100.data() + static_cast<size_t>(i) * 768;
                for (int d = 0; d < 768; ++d) {
                    dst[d] = orig[d] * keep_orig + dst[d] * protect;
                }
            }
        }
    }

    // 6. Optional Formant Shift (default 0.0 preserves natural RVC female vocal tract!)
    const float formant = std::clamp(settings.formant_shift, -3.0f, 3.0f);
    const float formant_ratio = std::pow(2.0f, formant / 12.0f);
    const float effective_pitch = settings.pitch_semitones - formant;

    std::vector<int64_t> pitch_q;
    std::vector<float> pitch_f;
    quantize_f0_to_mel(f0_hz, effective_pitch, pitch_q, pitch_f);

    bool ok = false;
    if (std::fabs(formant) < 0.05f) {
        ok = voice_.synthesize(phone_100.data(), pitch_q.data(), pitch_f.data(), t_len, skip_head_100hz, 0, out_model_sr, err_out);
    } else {
        // Linear interpolation of features & voiced F0 for artifact-free formant shifting
        const int st_len = std::max(8, static_cast<int>(std::llround(static_cast<double>(t_len) * formant_ratio)));
        const int st_skip = std::clamp(static_cast<int>(std::llround(static_cast<double>(skip_head_100hz) * formant_ratio)), 0, st_len - 4);

        std::vector<float> st_phone(static_cast<size_t>(st_len) * 768);
        std::vector<int64_t> st_pitch_q(static_cast<size_t>(st_len));
        std::vector<float> st_pitch_f(static_cast<size_t>(st_len));

        for (int j = 0; j < st_len; ++j) {
            double src_pos = static_cast<double>(j) * static_cast<double>(t_len - 1) / static_cast<double>(std::max(1, st_len - 1));
            int i0 = std::clamp(static_cast<int>(std::floor(src_pos)), 0, t_len - 1);
            int i1 = std::min(t_len - 1, i0 + 1);
            float frac = static_cast<float>(src_pos - static_cast<double>(i0));
            const float* p0 = phone_100.data() + static_cast<size_t>(i0) * 768;
            const float* p1 = phone_100.data() + static_cast<size_t>(i1) * 768;
            float* dst = st_phone.data() + static_cast<size_t>(j) * 768;
            for (int d = 0; d < 768; ++d) {
                dst[d] = p0[d] * (1.0f - frac) + p1[d] * frac;
            }
            if (pitch_f[i0] > 10.0f && pitch_f[i1] > 10.0f) {
                st_pitch_f[j] = pitch_f[i0] * (1.0f - frac) + pitch_f[i1] * frac;
                st_pitch_q[j] = (frac < 0.5f) ? pitch_q[i0] : pitch_q[i1];
            } else {
                int near_i = (frac < 0.5f) ? i0 : i1;
                st_pitch_f[j] = pitch_f[near_i];
                st_pitch_q[j] = pitch_q[near_i];
            }
        }

        std::vector<float> raw_synth;
        ok = voice_.synthesize(st_phone.data(), st_pitch_q.data(), st_pitch_f.data(), st_len, st_skip, 0, raw_synth, err_out);
        if (ok) {
            int virtual_sr = std::max(8000, static_cast<int>(std::llround(static_cast<double>(voice_.sample_rate()) * formant_ratio)));
            resample_linear_cubic(raw_synth.data(), raw_synth.size(), virtual_sr, voice_.sample_rate(), out_model_sr);
        }
    }

    auto t4 = std::chrono::steady_clock::now();
    timings_out.gen_ms = ms_since(t3, t4);

    if (!ok) return false;

    // 7. Apply official RVC RMS volume envelope matching on the active synthesized slice
    const size_t in_slice_start = std::min(num_16k, static_cast<size_t>(std::max(0, skip_head_100hz)) * 160);
    const size_t in_slice_len = num_16k - in_slice_start;
    if (in_slice_len >= 320 && !out_model_sr.empty()) {
        apply_rms_envelope(
            audio_16k + in_slice_start, in_slice_len,
            out_model_sr.data(), out_model_sr.size(),
            voice_.sample_rate(), settings.rms_mix_rate
        );
    }

    return true;
}

void VcPipeline::apply_sola_crossfade(
    const float* new_tail_48k,
    size_t new_len,
    size_t chunk_len,
    size_t fade_len,
    float* out_chunk_48k
) {
    const size_t search_len = 576; // 12 ms @ 48 kHz; symmetric search +/-6 ms
    const int half_search = static_cast<int>(search_len / 2);

    if (new_len < chunk_len + fade_len + 2 * search_len) {
        size_t start = (new_len > chunk_len) ? (new_len - chunk_len) : 0;
        size_t copy_n = std::min(chunk_len, new_len - start);
        std::memset(out_chunk_48k, 0, chunk_len * sizeof(float));
        std::memcpy(out_chunk_48k + (chunk_len - copy_n), new_tail_48k + start, copy_n * sizeof(float));
        sola_prev_tail_.clear();
        sola_initialized_ = false;
        sola_acc_offset_ = 0;
        return;
    }

    // Reserve a search_len (12 ms) cushion at the right edge so SOLA can search symmetrically
    // around nominal_start + sola_acc_offset_ and save the UNPLAYED fade_len tail.
    const size_t nominal_start = new_len - search_len - chunk_len - fade_len;

    if (!sola_initialized_ || sola_prev_tail_.size() != fade_len) {
        std::memcpy(out_chunk_48k, new_tail_48k + nominal_start, chunk_len * sizeof(float));
        sola_prev_tail_.assign(
            new_tail_48k + nominal_start + chunk_len,
            new_tail_48k + nominal_start + chunk_len + fade_len
        );
        sola_acc_offset_ = 0;
        sola_initialized_ = true;
        return;
    }

    const float* prev_ref = sola_prev_tail_.data();
    const int max_pos = static_cast<int>(new_len - chunk_len - fade_len);
    const int center = std::clamp(
        static_cast<int>(nominal_start) + sola_acc_offset_,
        half_search,
        max_pos - half_search
    );
    const int lo = center - half_search;
    const int hi = center + half_search;

    int best_pos = center;
    float best_score = -1e30f;

    for (int pos = lo; pos <= hi; pos += 2) {
        const float* cand = new_tail_48k + pos;
        float dot = 0.0f;
        float energy = 1e-8f;
        for (size_t i = 0; i < fade_len; i += 2) {
            dot += prev_ref[i] * cand[i];
            energy += cand[i] * cand[i];
        }
        float drift_pen = 0.00015f * std::fabs(static_cast<float>(pos - static_cast<int>(nominal_start))) / static_cast<float>(search_len);
        float score = dot / std::sqrt(energy) - drift_pen;
        if (score > best_score) {
            best_score = score;
            best_pos = pos;
        }
    }

    const float* aligned = new_tail_48k + best_pos;
    constexpr float kHalfPi = 1.5707963267948966f;
    for (size_t i = 0; i < fade_len && i < chunk_len; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1, fade_len - 1));
        float w_in = std::sin(t * kHalfPi);
        float w_out = std::cos(t * kHalfPi);
        w_in *= w_in;
        w_out *= w_out;
        out_chunk_48k[i] = prev_ref[i] * w_out + aligned[i] * w_in;
    }
    if (chunk_len > fade_len) {
        std::memcpy(out_chunk_48k + fade_len, aligned + fade_len, (chunk_len - fade_len) * sizeof(float));
    }

    // Save the UNPLAYED trailing fade_len samples immediately following the emitted chunk
    sola_prev_tail_.assign(
        aligned + chunk_len,
        aligned + chunk_len + fade_len
    );
    sola_acc_offset_ = std::clamp(best_pos - static_cast<int>(nominal_start), -half_search, half_search);
}

bool VcPipeline::process_chunk_16k(
    const float* ctx_16k,
    size_t ctx_total_16k,
    size_t chunk_len_48k,
    size_t right_pad_16k,
    const VoiceSettings& settings,
    float* out_chunk_48k,
    float& inference_ms_out,
    bool& silence_skipped_out,
    std::string& err_out
) {
    inference_ms_out = 0.0f;
    silence_skipped_out = false;

    std::lock_guard<std::mutex> lock(mutex_);
    const bool use_seed = (settings.engine == VoiceEngine::SeedVcV2);
    if (use_seed ? !seed_ready_.load() : !ready_.load()) {
        std::memset(out_chunk_48k, 0, chunk_len_48k * sizeof(float));
        return false;
    }

    // Peak 20 ms sub-window VAD with lookahead (includes right_pad_16k) and ~720 ms hangover
    // so quiet word-initial Russian consonants (п/т/к/с/ш) and word endings are never cut off.
    const size_t chunk_16k = chunk_len_48k / 3;
    const size_t tail_start = (ctx_total_16k > chunk_16k + right_pad_16k)
                                ? (ctx_total_16k - chunk_16k - right_pad_16k)
                                : 0;
    float max_win_rms = 0.0f;
    constexpr size_t kVadWin = 320; // 20 ms @ 16 kHz
    constexpr size_t kVadHop = 160; // 10 ms @ 16 kHz
    if (ctx_total_16k > tail_start) {
        size_t pos = tail_start;
        while (pos < ctx_total_16k) {
            size_t end = std::min(ctx_total_16k, pos + kVadWin);
            float sum_sq = 0.0f;
            for (size_t i = pos; i < end; ++i) sum_sq += ctx_16k[i] * ctx_16k[i];
            float w_rms = std::sqrt(sum_sq / static_cast<float>(std::max<size_t>(1, end - pos)));
            if (w_rms > max_win_rms) max_win_rms = w_rms;
            if (end == ctx_total_16k) break;
            pos += kVadHop;
        }
    }
    float rms_db = lin_to_db(max_win_rms);

    const float thresh = use_seed ? settings.noise_gate_db : (settings.noise_gate_db - 10.0f);
    if (rms_db >= thresh) {
        vad_hold_chunks_ = use_seed ? 1 : 3;
    } else if (vad_hold_chunks_ > 0) {
        --vad_hold_chunks_;
    } else {
        std::memset(out_chunk_48k, 0, chunk_len_48k * sizeof(float));
        // Smooth 20 ms cosine fade-out on transition into silence using the unplayed SOLA tail
        if (!was_silent_ && !sola_prev_tail_.empty()) {
            const size_t fade_n = std::min({static_cast<size_t>(960), chunk_len_48k, sola_prev_tail_.size()});
            constexpr float kHalfPi = 1.5707963267948966f;
            for (size_t i = 0; i < fade_n; ++i) {
                float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1, fade_n - 1));
                float w = std::cos(t * kHalfPi);
                out_chunk_48k[i] = sola_prev_tail_[i] * w * w;
            }
        }
        sola_initialized_ = false;
        sola_acc_offset_ = 0;
        sola_prev_tail_.clear();
        was_silent_ = true;
        silence_skipped_out = true;
        return true;
    }

    auto t0 = std::chrono::steady_clock::now();

    std::vector<float> out_model_sr;
    int model_sr = voice_.sample_rate();
    StageTimings tm{};

    if (use_seed) {
        SeedVcTimings stm{};
        if (!seed_vc_.convert_block_16k(
                ctx_16k, ctx_total_16k,
                settings.seed_steps, settings.seed_cfg_intel, settings.seed_cfg_sim,
                out_model_sr, stm, err_out
            )) {
            std::memset(out_chunk_48k, 0, chunk_len_48k * sizeof(float));
            return false;
        }
        apply_seed_silence_mask(ctx_16k, ctx_total_16k, out_model_sr.data(), out_model_sr.size(), settings.noise_gate_db);
        model_sr = SeedVcEngine::kSampleRate;
        tm.cv_ms = stm.content_ms;
        tm.idx_ms = stm.reg_ms;
        tm.f0_ms = stm.cfm_ms;
        tm.gen_ms = stm.vocoder_ms;
    } else {
        // Compute exact skip_head with 120 ms left margin so Flow + HiFi-GAN GeneratorNSF never place
        // zero-padding artifacts on the SOLA seam.
        const int total_frames_100 = static_cast<int>(ctx_total_16k / 160);
        const int chunk_ms_aligned = ((std::clamp(settings.chunk_ms, 160, 480) + 10) / 20) * 20;
        const int need_ms = chunk_ms_aligned + std::clamp(settings.crossfade_ms, 20, 60) + 24 + static_cast<int>(right_pad_16k / 16) + 120;
        const int need_frames_100 = (need_ms + 9) / 10 + 4;
        const int skip_head = std::max(0, total_frames_100 - need_frames_100);

        if (!run_rvc_block(ctx_16k, ctx_total_16k, skip_head, settings, out_model_sr, tm, err_out)) {
            std::memset(out_chunk_48k, 0, chunk_len_48k * sizeof(float));
            return false;
        }
    }
    last_timings_ = tm;

    // Trim right_pad to discard right-edge vocoder artifacts
    if (right_pad_16k > 0) {
        size_t trim = right_pad_16k * static_cast<size_t>(model_sr) / 16000;
        if (out_model_sr.size() > trim + 400) {
            out_model_sr.resize(out_model_sr.size() - trim);
        }
    }

    std::vector<float> out_48k;
    resample_linear_cubic(out_model_sr.data(), out_model_sr.size(), model_sr, 48000, out_48k);

    size_t fade_len = static_cast<size_t>(std::clamp(settings.crossfade_ms, 16, 80)) * 48;
    apply_sola_crossfade(out_48k.data(), out_48k.size(), chunk_len_48k, fade_len, out_chunk_48k);

    // Gentle 3 ms cosine fade-in when resuming from silence (preserves sharp initial plosives П/Т/К)
    if (was_silent_) {
        const size_t fi = std::min<size_t>(144, chunk_len_48k);
        constexpr float kHalfPi = 1.5707963267948966f;
        for (size_t i = 0; i < fi; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1, fi - 1));
            float w = std::sin(t * kHalfPi);
            out_chunk_48k[i] *= (w * w);
        }
        was_silent_ = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    inference_ms_out = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return true;
}

bool VcPipeline::convert_buffer(
    const float* in_samples,
    size_t in_len,
    int in_sr,
    const VoiceSettings& settings,
    std::vector<float>& out_samples,
    int& out_sr,
    float& elapsed_ms_out,
    std::string& err_out
) {
    elapsed_ms_out = 0.0f;
    if (!in_samples || in_len == 0 || in_sr <= 0) {
        err_out = "Пустой входной аудиопоток";
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();

    std::vector<float> audio_16k;
    resample_linear_cubic(in_samples, in_len, in_sr, 16000, audio_16k);

    // Run GTCRN neural denoiser first (clean speech = dramatically better ContentVec & FCPE!)
    if (settings.gtcrn_enabled && settings.gtcrn_strength > 0.02f && gtcrn_.is_loaded()) {
        std::vector<float> clean_16k;
        std::string gerr;
        std::lock_guard<std::mutex> glock(gtcrn_mutex_);
        if (gtcrn_.denoise_batch(audio_16k.data(), audio_16k.size(), settings.gtcrn_strength, clean_16k, gerr)) {
            audio_16k.swap(clean_16k);
        }
    }

    // Apply clean input gain / 48 Hz HPF without gating soft consonants
    if (std::fabs(settings.input_gain_db) > 0.05f || settings.noise_suppress) {
        VoiceSettings pre_s = settings;
        pre_s.noise_gate_db = -80.0f;
        InputPreprocessor pre(16000);
        pre.process(audio_16k.data(), audio_16k.size(), pre_s);
    }

    int target_sr = 40000;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (settings.engine == VoiceEngine::SeedVcV2) {
            if (!seed_ready_.load()) {
                err_out = "Seed-VC v2 не готов (скачайте модели и выберите эталон)";
                return false;
            }
            target_sr = SeedVcEngine::kSampleRate;
            SeedVcTimings stm{};
            if (!seed_vc_.convert_block_16k(
                    audio_16k.data(), audio_16k.size(),
                    settings.seed_steps, settings.seed_cfg_intel, settings.seed_cfg_sim,
                    out_samples, stm, err_out
                )) {
                return false;
            }
            apply_seed_silence_mask(audio_16k.data(), audio_16k.size(), out_samples.data(), out_samples.size(), settings.noise_gate_db);
            last_timings_ = {stm.content_ms, stm.reg_ms, stm.cfm_ms, stm.vocoder_ms};
        } else {
            if (!ready_.load()) {
                err_out = "Пайплайн не готов (модели не загружены)";
                return false;
            }
            target_sr = voice_.sample_rate();

            constexpr size_t kMaxSingle = 16000 * 8;
            StageTimings tm{};
            if (audio_16k.size() <= kMaxSingle) {
                if (!run_rvc_block(audio_16k.data(), audio_16k.size(), 0, settings, out_samples, tm, err_out)) {
                    return false;
                }
                last_timings_ = tm;
            } else {
                const size_t chunk = 16000 * 4;
                const size_t pad = 16000 / 2;
                const size_t out_chunk = chunk * static_cast<size_t>(target_sr) / 16000;
                const size_t fade = static_cast<size_t>(target_sr) / 25;
                out_samples.clear();

                for (size_t pos = 0; pos < audio_16k.size(); pos += chunk) {
                    size_t ws = (pos > pad) ? (pos - pad) : 0;
                    size_t we = std::min(audio_16k.size(), pos + chunk + pad);
                    int sh = static_cast<int>((pos - ws) / 160);
                    std::vector<float> blk;
                    if (!run_rvc_block(audio_16k.data() + ws, we - ws, sh, settings, blk, tm, err_out)) return false;
                    last_timings_ = tm;

                    size_t core_len = std::min(out_chunk, (audio_16k.size() - pos) * static_cast<size_t>(target_sr) / 16000);
                    size_t avail = std::min(core_len, blk.size());
                    if (out_samples.empty() || out_samples.size() < fade) {
                        out_samples.insert(out_samples.end(), blk.begin(), blk.begin() + avail);
                    } else {
                        size_t base = out_samples.size() - fade;
                        for (size_t i = 0; i < fade && i < avail; ++i) {
                            float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1, fade - 1));
                            out_samples[base + i] = out_samples[base + i] * (1.0f - t) + blk[i] * t;
                        }
                        if (avail > fade) out_samples.insert(out_samples.end(), blk.begin() + fade, blk.begin() + avail);
                    }
                }
            }
        }
    }

    std::vector<float> dry_target;
    resample_linear_cubic(in_samples, in_len, in_sr, target_sr, dry_target);
    if (dry_target.size() < out_samples.size()) dry_target.resize(out_samples.size(), 0.0f);

    OutputPostprocessor post(target_sr);
    post.process(out_samples.data(), dry_target.data(), out_samples.size(), settings);

    out_sr = target_sr;
    auto t1 = std::chrono::steady_clock::now();
    elapsed_ms_out = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return true;
}

bool VcPipeline::convert_wav_file(
    const std::string& in_wav,
    const std::string& out_wav,
    const VoiceSettings& settings,
    float& elapsed_ms_out,
    std::string& err_out
) {
    std::vector<float> in_samples;
    int in_sr = 0;
    if (!read_wav_mono(in_wav, in_samples, in_sr, err_out)) return false;

    std::vector<float> out_samples;
    int out_sr = 40000;
    if (!convert_buffer(in_samples.data(), in_samples.size(), in_sr, settings, out_samples, out_sr, elapsed_ms_out, err_out)) {
        return false;
    }
    return write_wav_mono_16(out_wav, out_samples.data(), out_samples.size(), out_sr, err_out);
}

} // namespace mv
