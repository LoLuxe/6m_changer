#include "audio/fft.h"

#include <cmath>
#include <algorithm>
#include <numeric>

namespace mv {

static constexpr double kPi = 3.14159265358979323846;

Radix2FFT::Radix2FFT(size_t n) : n_(n), bit_rev_(n), twiddles_(n / 2), buf_(n) {
    size_t bits = 0;
    while ((size_t(1) << bits) < n_) ++bits;
    for (size_t i = 0; i < n_; ++i) {
        size_t rev = 0;
        for (size_t b = 0; b < bits; ++b) {
            if (i & (size_t(1) << b)) rev |= size_t(1) << (bits - 1 - b);
        }
        bit_rev_[i] = rev;
    }
    for (size_t k = 0; k < n_ / 2; ++k) {
        double angle = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n_);
        twiddles_[k] = std::complex<float>(static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle)));
    }
}

void Radix2FFT::forward_real(const float* in, std::complex<float>* out) const {
    for (size_t i = 0; i < n_; ++i) {
        out[bit_rev_[i]] = std::complex<float>(in[i], 0.0f);
    }
    for (size_t len = 2; len <= n_; len <<= 1) {
        size_t half = len >> 1;
        size_t step = n_ / len;
        for (size_t i = 0; i < n_; i += len) {
            for (size_t j = 0; j < half; ++j) {
                std::complex<float> w = twiddles_[j * step];
                std::complex<float> u = out[i + j];
                std::complex<float> v = out[i + j + half] * w;
                out[i + j] = u + v;
                out[i + j + half] = u - v;
            }
        }
    }
}

void Radix2FFT::magnitude_rfft(const float* in, float* mag_out, float eps) const {
    forward_real(in, buf_.data());
    size_t n_freqs = n_ / 2 + 1;
    for (size_t k = 0; k < n_freqs; ++k) {
        float re = buf_[k].real();
        float im = buf_[k].imag();
        mag_out[k] = std::sqrt(re * re + im * im + eps);
    }
}

// HTK mel scale conversion (required by RMVPE)
static double hz_to_mel_htk(double hz) {
    return 2595.0 * std::log10(1.0 + hz / 700.0);
}

static double mel_to_hz_htk(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

MelSpectrogram::MelSpectrogram(int sr, int n_fft, int hop_length, int n_mels, float fmin, float fmax)
    : sr_(sr),
      n_fft_(n_fft),
      hop_length_(hop_length),
      n_mels_(n_mels),
      n_freqs_(n_fft / 2 + 1),
      fft_(static_cast<size_t>(n_fft)),
      window_(static_cast<size_t>(n_fft)),
      mel_basis_(static_cast<size_t>(n_mels) * static_cast<size_t>(n_freqs_), 0.0f) {

    // Periodic Hann window (matches torch.hann_window(n_fft))
    for (int i = 0; i < n_fft_; ++i) {
        window_[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / static_cast<double>(n_fft_)));
    }

    // Build librosa Slaney-normalized triangular mel filterbank
    std::vector<double> fft_freqs(n_freqs_);
    for (int k = 0; k < n_freqs_; ++k) {
        fft_freqs[k] = static_cast<double>(k) * (static_cast<double>(sr_) / static_cast<double>(n_fft_));
    }

    double min_mel = hz_to_mel_htk(fmin);
    double max_mel = hz_to_mel_htk(fmax);
    std::vector<double> mel_pts(n_mels_ + 2);
    for (int m = 0; m < n_mels_ + 2; ++m) {
        double mel = min_mel + (max_mel - min_mel) * static_cast<double>(m) / static_cast<double>(n_mels_ + 1);
        mel_pts[m] = mel_to_hz_htk(mel);
    }

    for (int m = 0; m < n_mels_; ++m) {
        double f_left = mel_pts[m];
        double f_center = mel_pts[m + 1];
        double f_right = mel_pts[m + 2];
        double enorm = 2.0 / (f_right - f_left);
        float* row = mel_basis_.data() + static_cast<size_t>(m) * n_freqs_;
        for (int k = 0; k < n_freqs_; ++k) {
            double lower = (fft_freqs[k] - f_left) / (f_center - f_left);
            double upper = (f_right - fft_freqs[k]) / (f_right - f_center);
            double w = std::max(0.0, std::min(lower, upper)) * enorm;
            row[k] = static_cast<float>(w);
        }
    }
}

int MelSpectrogram::compute(const float* audio, size_t num_samples, std::vector<float>& out_mel_m_by_t) const {
    if (!audio || num_samples == 0) {
        out_mel_m_by_t.clear();
        return 0;
    }

    // Center reflect padding of n_fft / 2 (matches RMVPE / torch.stft center=True, pad_mode='reflect')
    const int pad = n_fft_ / 2;
    const size_t padded_len = num_samples + static_cast<size_t>(pad * 2);
    std::vector<float> padded(padded_len, 0.0f);

    auto reflect_index = [&](long long idx) -> size_t {
        if (num_samples <= 1) return 0;
        long long n = static_cast<long long>(num_samples);
        while (idx < 0 || idx >= n) {
            if (idx < 0) idx = -idx;
            if (idx >= n) idx = 2 * n - 2 - idx;
        }
        return static_cast<size_t>(idx);
    };

    for (size_t i = 0; i < padded_len; ++i) {
        long long src = static_cast<long long>(i) - pad;
        padded[i] = audio[reflect_index(src)];
    }

    int n_frames = static_cast<int>(1 + (padded_len - static_cast<size_t>(n_fft_)) / static_cast<size_t>(hop_length_));
    if (n_frames < 1) n_frames = 1;

    out_mel_m_by_t.assign(static_cast<size_t>(n_mels_) * static_cast<size_t>(n_frames), 0.0f);

    std::vector<float> frame(static_cast<size_t>(n_fft_));
    std::vector<float> mag(static_cast<size_t>(n_freqs_));

    for (int t = 0; t < n_frames; ++t) {
        size_t off = static_cast<size_t>(t) * static_cast<size_t>(hop_length_);
        for (int i = 0; i < n_fft_; ++i) {
            float s = (off + i < padded_len) ? padded[off + i] : 0.0f;
            frame[i] = s * window_[i];
        }
        fft_.magnitude_rfft(frame.data(), mag.data(), 1e-9f);

        for (int m = 0; m < n_mels_; ++m) {
            const float* wrow = mel_basis_.data() + static_cast<size_t>(m) * n_freqs_;
            float sum = 0.0f;
            for (int k = 0; k < n_freqs_; ++k) {
                sum += wrow[k] * mag[k];
            }
            out_mel_m_by_t[static_cast<size_t>(m) * n_frames + t] = std::log(std::max(sum, 1e-5f));
        }
    }
    return n_frames;
}

void estimate_f0_yin(
    const float* audio,
    size_t num_samples,
    int sr,
    int hop_length,
    float f0_min,
    float f0_max,
    std::vector<float>& f0_out
) {
    if (!audio || num_samples < static_cast<size_t>(hop_length)) {
        f0_out.clear();
        return;
    }

    const int n_frames = static_cast<int>(num_samples / static_cast<size_t>(hop_length)) + 1;
    f0_out.assign(static_cast<size_t>(n_frames), 0.0f);

    const int tau_min = std::max(2, static_cast<int>(sr / f0_max));
    const int tau_max = std::min(1024, static_cast<int>(sr / f0_min));
    const int win = std::max(512, tau_max * 2);

    std::vector<float> diff(static_cast<size_t>(tau_max + 2), 0.0f);
    std::vector<float> cmnd(static_cast<size_t>(tau_max + 2), 1.0f);

    for (int f = 0; f < n_frames; ++f) {
        int center = f * hop_length;
        int start = std::max(0, center - win / 2);
        if (static_cast<size_t>(start + win) > num_samples) {
            start = (num_samples > static_cast<size_t>(win)) ? static_cast<int>(num_samples) - win : 0;
        }
        int avail = static_cast<int>(std::min<size_t>(win, num_samples - static_cast<size_t>(start)));
        int max_t = std::min(tau_max, avail / 2 - 1);
        if (max_t <= tau_min + 2) continue;

        float energy = 0.0f;
        for (int i = 0; i < avail; ++i) {
            float v = audio[start + i];
            energy += v * v;
        }
        if (std::sqrt(energy / static_cast<float>(avail)) < 0.008f) continue;

        int half = avail / 2;
        diff[0] = 0.0f;
        for (int tau = 1; tau <= max_t; ++tau) {
            float sum = 0.0f;
            for (int j = 0; j < half; ++j) {
                float d = audio[start + j] - audio[start + j + tau];
                sum += d * d;
            }
            diff[tau] = sum;
        }

        float running = 0.0f;
        cmnd[0] = 1.0f;
        for (int tau = 1; tau <= max_t; ++tau) {
            running += diff[tau];
            cmnd[tau] = (running > 1e-12f) ? (diff[tau] * tau / running) : 1.0f;
        }

        // First dip below threshold 0.15
        int best_tau = -1;
        for (int tau = tau_min; tau <= max_t - 1; ++tau) {
            if (cmnd[tau] < 0.15f) {
                while (tau + 1 <= max_t && cmnd[tau + 1] < cmnd[tau]) ++tau;
                best_tau = tau;
                break;
            }
        }
        if (best_tau < 0) {
            // Fallback to global minimum if clearly periodic
            float min_v = 1.0f;
            for (int tau = tau_min; tau <= max_t; ++tau) {
                if (cmnd[tau] < min_v) {
                    min_v = cmnd[tau];
                    best_tau = tau;
                }
            }
            if (min_v > 0.30f) best_tau = -1;
        }

        if (best_tau > 0 && best_tau < max_t) {
            float s0 = cmnd[best_tau - 1];
            float s1 = cmnd[best_tau];
            float s2 = cmnd[best_tau + 1];
            float denom = 2.0f * (s0 - 2.0f * s1 + s2);
            float adj = (std::fabs(denom) > 1e-6f) ? ((s0 - s2) / denom) : 0.0f;
            float tau_f = static_cast<float>(best_tau) + std::clamp(adj, -1.0f, 1.0f);
            float f0 = static_cast<float>(sr) / tau_f;
            if (f0 >= f0_min && f0 <= f0_max) f0_out[f] = f0;
        }
    }
}

} // namespace mv
