#include "ai/gtcrn_denoiser.h"
#include "config/app_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>

namespace mv {

static constexpr double kPi = 3.14159265358979323846;

GtcrnDenoiser::GtcrnDenoiser() : win_(kNfft, 0.0f) {
    // Periodic sqrt-Hann window matching official GTCRN STFT/ISTFT
    for (int i = 0; i < kNfft; ++i) {
        double h = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kNfft));
        win_[i] = static_cast<float>(std::sqrt(std::max(0.0, h)));
    }
    reset();
}

GtcrnDenoiser::~GtcrnDenoiser() {
    unload();
}

void GtcrnDenoiser::unload() {
    if (ort_ && session_) {
        ort_->release_session(session_);
        session_ = nullptr;
    }
    ort_ = nullptr;
}

void GtcrnDenoiser::reset() {
    conv_cache_.assign(2 * 1 * 16 * 16 * 33, 0.0f);
    tra_cache_.assign(2 * 3 * 1 * 1 * 16, 0.0f);
    inter_cache_.assign(2 * 1 * 33 * 16, 0.0f);
    in_fifo_.assign(kNfft - kHop, 0.0f); // initial overlap context = 256 zeros
    ola_buf_.assign(kNfft, 0.0f);
    norm_buf_.assign(kNfft, 0.0f);
    out_fifo_.clear();
    dry_delay_.assign(kHop, 0.0f); // exact 1-hop (16 ms) delay matches STFT/ISTFT latency
}

bool GtcrnDenoiser::load(OrtRuntime& ort, const std::string& onnx_path, std::string& err_out) {
    unload();
    std::string used;
    // Always run GTCRN on CPU with 2 threads (535 KB model, ultra-fast, zero GPU queue interference)
    OrtSession* s = ort.create_session(wide_from_utf8(onnx_path), false, -1, used, err_out, 2);
    if (!s) return false;
    ort_ = &ort;
    session_ = s;
    reset();
    return true;
}

bool GtcrnDenoiser::run_frame(const float* frame_512, float* out_frame_512, std::string& err_out) {
    // 1. Forward windowed FFT
    float windowed[kNfft];
    for (int i = 0; i < kNfft; ++i) windowed[i] = frame_512[i] * win_[i];

    std::complex<float> spec[kNfft];
    fft_.forward_real(windowed, spec);

    // Pack [1, 257, 1, 2] (Re, Im)
    float mix_data[kBins * 2];
    for (int k = 0; k < kBins; ++k) {
        mix_data[k * 2 + 0] = spec[k].real();
        mix_data[k * 2 + 1] = spec[k].imag();
    }

    const OrtApi* api = ort_->api();
    std::array<int64_t, 4> mix_sh{1, kBins, 1, 2};
    std::array<int64_t, 5> conv_sh{2, 1, 16, 16, 33};
    std::array<int64_t, 5> tra_sh{2, 3, 1, 1, 16};
    std::array<int64_t, 4> inter_sh{2, 1, 33, 16};

    auto make_f32 = [&](float* ptr, size_t n, const int64_t* dims, size_t nd, OrtValue** out) {
        return api->CreateTensorWithDataAsOrtValue(
            ort_->cpu_mem_info(), ptr, n * sizeof(float), dims, nd,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, out
        );
    };

    OrtValue* t_mix = nullptr;
    OrtValue* t_conv = nullptr;
    OrtValue* t_tra = nullptr;
    OrtValue* t_inter = nullptr;
    auto rel_in = [&]() {
        if (t_mix) api->ReleaseValue(t_mix);
        if (t_conv) api->ReleaseValue(t_conv);
        if (t_tra) api->ReleaseValue(t_tra);
        if (t_inter) api->ReleaseValue(t_inter);
    };

    if (!ort_->check_status(make_f32(mix_data, kBins * 2, mix_sh.data(), 4, &t_mix), err_out) ||
        !ort_->check_status(make_f32(conv_cache_.data(), conv_cache_.size(), conv_sh.data(), 5, &t_conv), err_out) ||
        !ort_->check_status(make_f32(tra_cache_.data(), tra_cache_.size(), tra_sh.data(), 5, &t_tra), err_out) ||
        !ort_->check_status(make_f32(inter_cache_.data(), inter_cache_.size(), inter_sh.data(), 4, &t_inter), err_out)) {
        rel_in();
        return false;
    }

    const char* in_names[] = {"mix", "conv_cache", "tra_cache", "inter_cache"};
    const OrtValue* in_vals[] = {t_mix, t_conv, t_tra, t_inter};
    const char* out_names[] = {"enh", "conv_cache_out", "tra_cache_out", "inter_cache_out"};
    OrtValue* out_vals[4]{};

    OrtStatus* st = api->Run(session_, nullptr, in_names, in_vals, 4, out_names, 4, out_vals);
    rel_in();
    if (!ort_->check_status(st, err_out)) return false;

    float* enh_ptr = nullptr;
    float* co_ptr = nullptr;
    float* tr_ptr = nullptr;
    float* in_ptr = nullptr;
    api->GetTensorMutableData(out_vals[0], reinterpret_cast<void**>(&enh_ptr));
    api->GetTensorMutableData(out_vals[1], reinterpret_cast<void**>(&co_ptr));
    api->GetTensorMutableData(out_vals[2], reinterpret_cast<void**>(&tr_ptr));
    api->GetTensorMutableData(out_vals[3], reinterpret_cast<void**>(&in_ptr));

    // Update persistent streaming caches
    std::memcpy(conv_cache_.data(), co_ptr, conv_cache_.size() * sizeof(float));
    std::memcpy(tra_cache_.data(), tr_ptr, tra_cache_.size() * sizeof(float));
    std::memcpy(inter_cache_.data(), in_ptr, inter_cache_.size() * sizeof(float));

    // Build conjugate-symmetric spectrum & run inverse FFT via conjugate trick:
    // ifft(X) = conj(fft(conj(X))) / N
    float irfft_re[kNfft];
    std::complex<float> full_conj[kNfft];
    for (int k = 0; k < kBins; ++k) {
        float re = enh_ptr[k * 2 + 0];
        float im = enh_ptr[k * 2 + 1];
        full_conj[k] = std::complex<float>(re, -im); // conj
        if (k > 0 && k < kBins - 1) {
            full_conj[kNfft - k] = std::complex<float>(re, im);
        }
    }
    for (int i = 0; i < 4; ++i) api->ReleaseValue(out_vals[i]);

    // Standard in-place iterative Radix-2 FFT on full_conj
    static bool init_tbl = false;
    static size_t bit_rev[kNfft];
    static std::complex<float> tw[kNfft / 2];
    if (!init_tbl) {
        for (size_t i = 0; i < kNfft; ++i) {
            size_t rev = 0;
            for (int b = 0; b < 9; ++b) if (i & (size_t(1) << b)) rev |= size_t(1) << (8 - b);
            bit_rev[i] = rev;
        }
        for (size_t k = 0; k < kNfft / 2; ++k) {
            double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(kNfft);
            tw[k] = std::complex<float>(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
        }
        init_tbl = true;
    }

    std::complex<float> buf[kNfft];
    for (size_t i = 0; i < kNfft; ++i) buf[bit_rev[i]] = full_conj[i];
    for (size_t len = 2; len <= kNfft; len <<= 1) {
        size_t half = len >> 1;
        size_t step = kNfft / len;
        for (size_t i = 0; i < kNfft; i += len) {
            for (size_t j = 0; j < half; ++j) {
                std::complex<float> w = tw[j * step];
                std::complex<float> u = buf[i + j];
                std::complex<float> v = buf[i + j + half] * w;
                buf[i + j] = u + v;
                buf[i + j + half] = u - v;
            }
        }
    }

    const float inv_n = 1.0f / static_cast<float>(kNfft);
    for (int i = 0; i < kNfft; ++i) {
        irfft_re[i] = buf[i].real() * inv_n * win_[i];
        out_frame_512[i] = std::isfinite(irfft_re[i]) ? irfft_re[i] : 0.0f;
    }
    return true;
}

bool GtcrnDenoiser::process_stream(
    const float* in_16k,
    size_t n_samples,
    float strength,
    std::vector<float>& out_16k,
    std::string& err_out
) {
    if (!in_16k || n_samples == 0) {
        out_16k.clear();
        return true;
    }
    if (!is_loaded() || strength <= 0.01f) {
        out_16k.assign(in_16k, in_16k + n_samples);
        return true;
    }

    in_fifo_.insert(in_fifo_.end(), in_16k, in_16k + n_samples);
    for (size_t i = 0; i < n_samples; ++i) {
        dry_delay_.push_back(in_16k[i]);
    }

    float out_frame[kNfft];
    size_t pos = 0;
    while (pos + kNfft <= in_fifo_.size()) {
        if (!run_frame(in_fifo_.data() + pos, out_frame, err_out)) {
            out_16k.assign(in_16k, in_16k + n_samples);
            return false;
        }
        for (int i = 0; i < kNfft; ++i) {
            ola_buf_[i] += out_frame[i];
            norm_buf_[i] += win_[i] * win_[i];
        }
        // Emit first kHop samples
        for (int i = 0; i < kHop; ++i) {
            float d = (norm_buf_[i] > 1e-4f) ? (ola_buf_[i] / norm_buf_[i]) : ola_buf_[i];
            out_fifo_.push_back(std::clamp(d, -1.0f, 1.0f));
        }
        // Shift overlap-add buffers by kHop
        std::memmove(ola_buf_.data(), ola_buf_.data() + kHop, (kNfft - kHop) * sizeof(float));
        std::memset(ola_buf_.data() + (kNfft - kHop), 0, kHop * sizeof(float));
        std::memmove(norm_buf_.data(), norm_buf_.data() + kHop, (kNfft - kHop) * sizeof(float));
        std::memset(norm_buf_.data() + (kNfft - kHop), 0, kHop * sizeof(float));
        pos += kHop;
    }
    if (pos > 0) {
        in_fifo_.erase(in_fifo_.begin(), in_fifo_.begin() + static_cast<ptrdiff_t>(pos));
    }

    out_16k.resize(n_samples);
    const float wet = std::clamp(strength, 0.0f, 1.0f);
    const float dry = 1.0f - wet;
    for (size_t i = 0; i < n_samples; ++i) {
        float dry_s = 0.0f;
        if (!dry_delay_.empty()) {
            dry_s = dry_delay_.front();
            dry_delay_.pop_front();
        } else {
            dry_s = in_16k[i];
        }
        float enh = 0.0f;
        if (!out_fifo_.empty()) {
            enh = out_fifo_.front();
            out_fifo_.pop_front();
        } else {
            enh = dry_s;
        }
        out_16k[i] = enh * wet + dry_s * dry;
    }
    return true;
}

bool GtcrnDenoiser::denoise_batch(
    const float* in_16k,
    size_t n_samples,
    float strength,
    std::vector<float>& out_16k,
    std::string& err_out
) {
    if (!is_loaded() || !in_16k || n_samples == 0 || strength <= 0.01f) {
        out_16k.assign(in_16k, in_16k + n_samples);
        return true;
    }
    reset();
    // Pad tail by kNfft so last frames flush cleanly
    std::vector<float> padded(in_16k, in_16k + n_samples);
    padded.resize(n_samples + kNfft, 0.0f);
    std::vector<float> full_out;
    if (!process_stream(padded.data(), padded.size(), strength, full_out, err_out)) {
        out_16k.assign(in_16k, in_16k + n_samples);
        return false;
    }
    // Compensate 1-hop STFT framing delay
    size_t skip = std::min<size_t>(kHop, full_out.size());
    size_t avail = std::min(n_samples, full_out.size() - skip);
    out_16k.assign(full_out.begin() + skip, full_out.begin() + skip + avail);
    if (out_16k.size() < n_samples) out_16k.resize(n_samples, 0.0f);
    return true;
}

} // namespace mv
