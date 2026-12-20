#include "audio/dsp.h"
#include "config/app_config.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <filesystem>

namespace mv {

static constexpr double kPi = 3.14159265358979323846;

void Biquad::reset() { z1_ = 0.0f; z2_ = 0.0f; }

void Biquad::set_highpass(float sr, float freq, float q) {
    double w0 = 2.0 * kPi * std::clamp(freq, 15.0f, sr * 0.45f) / sr;
    double cw = std::cos(w0), sw = std::sin(w0);
    double alpha = sw / (2.0 * std::max(0.1f, q));
    double a0 = 1.0 + alpha;
    b0_ = static_cast<float>(((1.0 + cw) * 0.5) / a0);
    b1_ = static_cast<float>((-(1.0 + cw)) / a0);
    b2_ = static_cast<float>(((1.0 + cw) * 0.5) / a0);
    a1_ = static_cast<float>((-2.0 * cw) / a0);
    a2_ = static_cast<float>((1.0 - alpha) / a0);
}

void Biquad::set_lowpass(float sr, float freq, float q) {
    double w0 = 2.0 * kPi * std::clamp(freq, 40.0f, sr * 0.45f) / sr;
    double cw = std::cos(w0), sw = std::sin(w0);
    double alpha = sw / (2.0 * std::max(0.1f, q));
    double a0 = 1.0 + alpha;
    b0_ = static_cast<float>(((1.0 - cw) * 0.5) / a0);
    b1_ = static_cast<float>((1.0 - cw) / a0);
    b2_ = static_cast<float>(((1.0 - cw) * 0.5) / a0);
    a1_ = static_cast<float>((-2.0 * cw) / a0);
    a2_ = static_cast<float>((1.0 - alpha) / a0);
}

void Biquad::set_low_shelf(float sr, float freq, float gain_db, float slope) {
    double A = std::pow(10.0, gain_db / 40.0);
    double w0 = 2.0 * kPi * std::clamp(freq, 20.0f, sr * 0.45f) / sr;
    double cw = std::cos(w0), sw = std::sin(w0);
    double alpha = sw / 2.0 * std::sqrt((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0);
    double sq = 2.0 * std::sqrt(A) * alpha;
    double a0 = (A + 1) + (A - 1) * cw + sq;
    b0_ = static_cast<float>((A * ((A + 1) - (A - 1) * cw + sq)) / a0);
    b1_ = static_cast<float>((2 * A * ((A - 1) - (A + 1) * cw)) / a0);
    b2_ = static_cast<float>((A * ((A + 1) - (A - 1) * cw - sq)) / a0);
    a1_ = static_cast<float>((-2 * ((A - 1) + (A + 1) * cw)) / a0);
    a2_ = static_cast<float>(((A + 1) + (A - 1) * cw - sq) / a0);
}

void Biquad::set_high_shelf(float sr, float freq, float gain_db, float slope) {
    double A = std::pow(10.0, gain_db / 40.0);
    double w0 = 2.0 * kPi * std::clamp(freq, 20.0f, sr * 0.45f) / sr;
    double cw = std::cos(w0), sw = std::sin(w0);
    double alpha = sw / 2.0 * std::sqrt((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0);
    double sq = 2.0 * std::sqrt(A) * alpha;
    double a0 = (A + 1) - (A - 1) * cw + sq;
    b0_ = static_cast<float>((A * ((A + 1) + (A - 1) * cw + sq)) / a0);
    b1_ = static_cast<float>((-2 * A * ((A - 1) + (A + 1) * cw)) / a0);
    b2_ = static_cast<float>((A * ((A + 1) + (A - 1) * cw - sq)) / a0);
    a1_ = static_cast<float>((2 * ((A - 1) - (A + 1) * cw)) / a0);
    a2_ = static_cast<float>(((A + 1) - (A - 1) * cw - sq) / a0);
}

void Biquad::set_peaking(float sr, float freq, float q, float gain_db) {
    double A = std::pow(10.0, gain_db / 40.0);
    double w0 = 2.0 * kPi * std::clamp(freq, 20.0f, sr * 0.45f) / sr;
    double cw = std::cos(w0), sw = std::sin(w0);
    double alpha = sw / (2.0 * std::max(0.1f, q));
    double a0 = 1.0 + alpha / A;
    b0_ = static_cast<float>((1.0 + alpha * A) / a0);
    b1_ = static_cast<float>((-2.0 * cw) / a0);
    b2_ = static_cast<float>((1.0 - alpha * A) / a0);
    a1_ = static_cast<float>((-2.0 * cw) / a0);
    a2_ = static_cast<float>((1.0 - alpha / A) / a0);
}

void Biquad::set_bandpass(float sr, float freq, float q) {
    double w0 = 2.0 * kPi * std::clamp(freq, 20.0f, sr * 0.45f) / sr;
    double cw = std::cos(w0), sw = std::sin(w0);
    double alpha = sw / (2.0 * std::max(0.1f, q));
    double a0 = 1.0 + alpha;
    b0_ = static_cast<float>(alpha / a0);
    b1_ = 0.0f;
    b2_ = static_cast<float>(-alpha / a0);
    a1_ = static_cast<float>((-2.0 * cw) / a0);
    a2_ = static_cast<float>((1.0 - alpha) / a0);
}

float Biquad::process(float x) {
    float y = b0_ * x + z1_;
    z1_ = b1_ * x - a1_ * y + z2_;
    z2_ = b2_ * x - a2_ * y;
    return y;
}

void resample_linear_cubic(const float* in, size_t in_len, int in_sr, int out_sr, std::vector<float>& out) {
    if (!in || in_len == 0 || in_sr <= 0 || out_sr <= 0) {
        out.clear();
        return;
    }
    if (in_sr == out_sr) {
        out.assign(in, in + in_len);
        return;
    }
    size_t out_len = static_cast<size_t>(std::llround(static_cast<double>(in_len) * static_cast<double>(out_sr) / static_cast<double>(in_sr)));
    if (out_len == 0) out_len = 1;
    out.resize(out_len);

    double ratio = static_cast<double>(in_sr) / static_cast<double>(out_sr);
    // For significant downsampling (e.g. 48k -> 16k), apply simple 5-tap windowed sinc antialiasing filter
    if (ratio > 1.25) {
        double cutoff = 0.45 / ratio;
        int half = 12;
        for (size_t i = 0; i < out_len; ++i) {
            double center = static_cast<double>(i) * ratio;
            int ic = static_cast<int>(std::floor(center));
            double sum = 0.0;
            double wsum = 0.0;
            for (int k = -half; k <= half; ++k) {
                int idx = ic + k;
                if (idx < 0 || static_cast<size_t>(idx) >= in_len) continue;
                double d = static_cast<double>(idx) - center;
                double x = 2.0 * kPi * cutoff * d;
                double sinc = (std::fabs(x) < 1e-6) ? 1.0 : (std::sin(x) / x);
                double win = 0.54 + 0.46 * std::cos(kPi * d / static_cast<double>(half + 1));
                double w = sinc * win;
                sum += in[idx] * w;
                wsum += w;
            }
            out[i] = (wsum > 1e-9) ? static_cast<float>(sum / wsum) : 0.0f;
        }
        return;
    }

    // Catmull-Rom cubic interpolation for upsampling / mild resampling (e.g. 40k -> 48k)
    for (size_t i = 0; i < out_len; ++i) {
        double pos = static_cast<double>(i) * ratio;
        long long idx = static_cast<long long>(std::floor(pos));
        float t = static_cast<float>(pos - static_cast<double>(idx));
        auto sample_at = [&](long long j) -> float {
            if (j < 0) return in[0];
            if (static_cast<size_t>(j) >= in_len) return in[in_len - 1];
            return in[j];
        };
        float p0 = sample_at(idx - 1);
        float p1 = sample_at(idx);
        float p2 = sample_at(idx + 1);
        float p3 = sample_at(idx + 2);
        float a = -0.5f * p0 + 1.5f * p1 - 1.5f * p2 + 0.5f * p3;
        float b = p0 - 2.5f * p1 + 2.0f * p2 - 0.5f * p3;
        float c = -0.5f * p0 + 0.5f * p2;
        float d = p1;
        out[i] = ((a * t + b) * t + c) * t + d;
    }
}

InputPreprocessor::InputPreprocessor(int sample_rate) : sr_(sample_rate) {
    // Official RVC/Applio-style 48 Hz 4th-order Butterworth HPF:
    // removes DC offset and sub-bass mic thumps while preserving 100% of male F0 (85-150 Hz)!
    hpf_.set_highpass(static_cast<float>(sr_), 48.0f, 0.7071f);
    rumble_cut_.set_highpass(static_cast<float>(sr_), 48.0f, 0.7071f);
}

void InputPreprocessor::reset() {
    hpf_.reset();
    rumble_cut_.reset();
    gate_env_ = 0.0f;
    gate_gain_ = 1.0f;
    ns_env_ = 0.0f;
}

float InputPreprocessor::process(float* samples, size_t count, const VoiceSettings& settings) {
    const float gain = db_to_lin(settings.input_gain_db);
    const bool gate_active = (settings.noise_gate_db > -75.0f);
    const float gate_thresh = db_to_lin(settings.noise_gate_db);
    const float attack = 1.0f - std::exp(-1.0f / (0.004f * sr_));
    const float release = 1.0f - std::exp(-1.0f / (0.160f * sr_));

    float sum_sq = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        float x = samples[i] * gain;
        if (settings.noise_suppress) {
            x = rumble_cut_.process(hpf_.process(x));
        }
        if (gate_active) {
            float ax = std::fabs(x);
            gate_env_ += ((ax > gate_env_) ? attack : release) * (ax - gate_env_);
            float target_g = (gate_env_ >= gate_thresh) ? 1.0f : std::pow(gate_env_ / std::max(gate_thresh, 1e-6f), 2.0f);
            gate_gain_ += ((target_g > gate_gain_) ? 0.02f : 0.0012f) * (target_g - gate_gain_);
            x *= gate_gain_;
        }
        samples[i] = std::clamp(x, -1.0f, 1.0f);
        sum_sq += samples[i] * samples[i];
    }
    float rms = (count > 0) ? std::sqrt(sum_sq / static_cast<float>(count)) : 0.0f;
    return lin_to_db(rms);
}

OutputPostprocessor::OutputPostprocessor(int sample_rate) : sr_(sample_rate) {
    deess_bp_.set_bandpass(static_cast<float>(sr_), 6800.0f, 2.2f);
    // Warm studio condenser mic LPF (14.5 kHz): removes synthetic HiFi-GAN ultra-high fizz
    warm_lpf_.set_lowpass(static_cast<float>(sr_), 14500.0f, 0.7071f);
}

void OutputPostprocessor::reset() {
    eq_low_.reset();
    eq_mid_.reset();
    eq_air_.reset();
    deess_bp_.reset();
    warm_lpf_.reset();
    deess_env_ = 0.0f;
    comp_env_ = 0.0f;
}

void OutputPostprocessor::update_filters(const VoiceSettings& settings) {
    if (std::fabs(settings.eq_low_db - last_low_) > 0.05f) {
        eq_low_.set_low_shelf(static_cast<float>(sr_), 200.0f, settings.eq_low_db);
        last_low_ = settings.eq_low_db;
    }
    if (std::fabs(settings.eq_mid_db - last_mid_) > 0.05f) {
        eq_mid_.set_peaking(static_cast<float>(sr_), 1800.0f, 1.1f, settings.eq_mid_db);
        last_mid_ = settings.eq_mid_db;
    }
    if (std::fabs(settings.eq_air_db - last_air_) > 0.05f) {
        eq_air_.set_high_shelf(static_cast<float>(sr_), 6500.0f, settings.eq_air_db);
        last_air_ = settings.eq_air_db;
    }
}

void OutputPostprocessor::process(float* wet, const float* dry, size_t count, const VoiceSettings& settings) {
    update_filters(settings);
    const float out_gain = db_to_lin(settings.output_gain_db);
    const float mix = std::clamp(settings.dry_wet, 0.0f, 1.0f);
    const float inv_mix = 1.0f - mix;
    const float deess_amt = std::clamp(settings.deesser, 0.0f, 1.0f);
    const float comp_amt = std::clamp(settings.compressor, 0.0f, 1.0f);

    const float deess_att = 1.0f - std::exp(-1.0f / (0.002f * sr_));
    const float deess_rel = 1.0f - std::exp(-1.0f / (0.050f * sr_));
    const float comp_att = 1.0f - std::exp(-1.0f / (0.008f * sr_));
    const float comp_rel = 1.0f - std::exp(-1.0f / (0.120f * sr_));

    for (size_t i = 0; i < count; ++i) {
        float x = wet[i];
        if (settings.warm_mic_filter && sr_ > 32000) {
            x = warm_lpf_.process(x);
        }
        x = eq_low_.process(x);
        x = eq_mid_.process(x);
        x = eq_air_.process(x);

        // Soft dynamic de-esser targeting 6.8 kHz sibilance
        if (deess_amt > 0.01f) {
            float sib = deess_bp_.process(x);
            float as = std::fabs(sib);
            deess_env_ += ((as > deess_env_) ? deess_att : deess_rel) * (as - deess_env_);
            float thresh = 0.08f * (1.0f - 0.55f * deess_amt);
            if (deess_env_ > thresh) {
                float over = (deess_env_ - thresh) / (thresh + 1e-5f);
                float red = std::clamp(over * deess_amt * 0.65f, 0.0f, 0.7f);
                x -= sib * red;
            }
        }

        // Smooth voice compressor
        if (comp_amt > 0.01f) {
            float ax = std::fabs(x);
            comp_env_ += ((ax > comp_env_) ? comp_att : comp_rel) * (ax - comp_env_);
            float thresh = 0.25f - 0.14f * comp_amt;
            if (comp_env_ > thresh) {
                float db_over = lin_to_db(comp_env_ / thresh);
                float ratio = 1.0f + 3.0f * comp_amt;
                float db_gain = -db_over * (1.0f - 1.0f / ratio);
                x *= db_to_lin(db_gain);
            }
            // Subtle makeup gain
            x *= (1.0f + 0.35f * comp_amt);
        }

        if (dry && inv_mix > 0.001f) {
            x = x * mix + dry[i] * inv_mix;
        }
        x *= out_gain;

        // Soft clip limiter
        if (settings.limiter) {
            if (std::fabs(x) > 0.85f) {
                float sign = (x >= 0.0f) ? 1.0f : -1.0f;
                float excess = (std::fabs(x) - 0.85f) / 0.15f;
                x = sign * (0.85f + 0.145f * std::tanh(excess));
            }
        } else {
            x = std::clamp(x, -1.0f, 1.0f);
        }
        wet[i] = x;
    }
}

SpscRingBuffer::SpscRingBuffer(size_t capacity) : cap_(capacity + 1), buf_(capacity + 1, 0.0f) {}

size_t SpscRingBuffer::available_read() const {
    size_t h = head_.load(std::memory_order_acquire);
    size_t t = tail_.load(std::memory_order_relaxed);
    return (h >= t) ? (h - t) : (cap_ - t + h);
}

size_t SpscRingBuffer::available_write() const {
    size_t h = head_.load(std::memory_order_relaxed);
    size_t t = tail_.load(std::memory_order_acquire);
    return (cap_ - 1) - ((h >= t) ? (h - t) : (cap_ - t + h));
}

size_t SpscRingBuffer::push(const float* data, size_t count) {
    size_t avail = available_write();
    size_t n = std::min(count, avail);
    size_t h = head_.load(std::memory_order_relaxed);
    for (size_t i = 0; i < n; ++i) {
        buf_[h] = data[i];
        if (++h == cap_) h = 0;
    }
    head_.store(h, std::memory_order_release);
    return n;
}

size_t SpscRingBuffer::pop(float* out, size_t count) {
    size_t avail = available_read();
    size_t n = std::min(count, avail);
    size_t t = tail_.load(std::memory_order_relaxed);
    for (size_t i = 0; i < n; ++i) {
        out[i] = buf_[t];
        if (++t == cap_) t = 0;
    }
    tail_.store(t, std::memory_order_release);
    return n;
}

void SpscRingBuffer::clear() {
    head_.store(0, std::memory_order_release);
    tail_.store(0, std::memory_order_release);
}

bool read_wav_mono(const std::string& path, std::vector<float>& samples_out, int& sr_out, std::string& err_out) {
    std::ifstream f(std::filesystem::path(wide_from_utf8(path)), std::ios::binary);
    if (!f.is_open()) {
        err_out = "Не удалось открыть WAV: " + path;
        return false;
    }
    char riff[4]{};
    uint32_t riff_size = 0;
    char wave[4]{};
    f.read(riff, 4);
    f.read(reinterpret_cast<char*>(&riff_size), 4);
    f.read(wave, 4);
    if (std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(wave, "WAVE", 4) != 0) {
        err_out = "Файл не является корректным WAV";
        return false;
    }

    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t sr = 0;
    std::vector<uint8_t> data_bytes;

    while (f) {
        char id[4]{};
        uint32_t sz = 0;
        f.read(id, 4);
        f.read(reinterpret_cast<char*>(&sz), 4);
        if (!f) break;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            std::vector<uint8_t> fmt(sz);
            f.read(reinterpret_cast<char*>(fmt.data()), sz);
            if (sz >= 16) {
                std::memcpy(&audio_fmt, fmt.data() + 0, 2);
                std::memcpy(&channels, fmt.data() + 2, 2);
                std::memcpy(&sr, fmt.data() + 4, 4);
                std::memcpy(&bits, fmt.data() + 14, 2);
            }
        } else if (std::memcmp(id, "data", 4) == 0) {
            data_bytes.resize(sz);
            f.read(reinterpret_cast<char*>(data_bytes.data()), sz);
        } else {
            f.seekg(sz, std::ios::cur);
        }
        if (sz & 1) f.seekg(1, std::ios::cur);
    }

    if (channels == 0 || sr == 0 || data_bytes.empty()) {
        err_out = "WAV файл пуст или повреждён";
        return false;
    }

    const size_t bytes_per_sample = bits / 8;
    const size_t frame_bytes = bytes_per_sample * channels;
    const size_t n_frames = data_bytes.size() / frame_bytes;
    samples_out.assign(n_frames, 0.0f);

    for (size_t i = 0; i < n_frames; ++i) {
        float acc = 0.0f;
        for (uint16_t c = 0; c < channels; ++c) {
            const uint8_t* p = data_bytes.data() + i * frame_bytes + c * bytes_per_sample;
            float s = 0.0f;
            if (audio_fmt == 3 && bits == 32) {
                std::memcpy(&s, p, 4);
            } else if (audio_fmt == 1 && bits == 16) {
                int16_t v = 0;
                std::memcpy(&v, p, 2);
                s = static_cast<float>(v) / 32768.0f;
            } else if (audio_fmt == 1 && bits == 24) {
                int32_t v = (static_cast<int32_t>(p[0])) | (static_cast<int32_t>(p[1]) << 8) | (static_cast<int32_t>(static_cast<int8_t>(p[2])) << 16);
                s = static_cast<float>(v) / 8388608.0f;
            } else if (audio_fmt == 1 && bits == 32) {
                int32_t v = 0;
                std::memcpy(&v, p, 4);
                s = static_cast<float>(v) / 2147483648.0f;
            } else if (audio_fmt == 1 && bits == 8) {
                s = (static_cast<float>(p[0]) - 128.0f) / 128.0f;
            } else {
                err_out = "Неподдерживаемый формат WAV (бит=" + std::to_string(bits) + ", fmt=" + std::to_string(audio_fmt) + ")";
                return false;
            }
            acc += s;
        }
        samples_out[i] = acc / static_cast<float>(channels);
    }
    sr_out = static_cast<int>(sr);
    return true;
}

bool write_wav_mono_16(const std::string& path, const float* samples, size_t count, int sr, std::string& err_out) {
    std::ofstream f(std::filesystem::path(wide_from_utf8(path)), std::ios::binary);
    if (!f.is_open()) {
        err_out = "Не удалось создать WAV: " + path;
        return false;
    }
    uint32_t data_size = static_cast<uint32_t>(count * 2);
    uint32_t riff_size = 36 + data_size;
    uint32_t fmt_size = 16;
    uint16_t audio_fmt = 1;
    uint16_t channels = 1;
    uint32_t sample_rate = static_cast<uint32_t>(sr);
    uint32_t byte_rate = sample_rate * 2;
    uint16_t block_align = 2;
    uint16_t bits = 16;

    f.write("RIFF", 4);
    f.write(reinterpret_cast<const char*>(&riff_size), 4);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    f.write(reinterpret_cast<const char*>(&fmt_size), 4);
    f.write(reinterpret_cast<const char*>(&audio_fmt), 2);
    f.write(reinterpret_cast<const char*>(&channels), 2);
    f.write(reinterpret_cast<const char*>(&sample_rate), 4);
    f.write(reinterpret_cast<const char*>(&byte_rate), 4);
    f.write(reinterpret_cast<const char*>(&block_align), 2);
    f.write(reinterpret_cast<const char*>(&bits), 2);
    f.write("data", 4);
    f.write(reinterpret_cast<const char*>(&data_size), 4);

    std::vector<int16_t> pcm(count);
    for (size_t i = 0; i < count; ++i) {
        float v = std::isfinite(samples[i]) ? std::clamp(samples[i], -1.0f, 1.0f) : 0.0f;
        pcm[i] = static_cast<int16_t>(std::lrintf(v * 32767.0f));
    }
    f.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_size));
    return f.good();
}

} // namespace mv
