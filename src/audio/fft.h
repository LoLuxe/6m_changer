#pragma once

#include <vector>
#include <complex>
#include <cstddef>

namespace mv {

// Fast in-place iterative Radix-2 Cooley-Tukey FFT for power-of-two sizes.
class Radix2FFT {
public:
    explicit Radix2FFT(size_t n);

    size_t size() const { return n_; }

    // Forward FFT on real input `in[0..n-1]`, outputs complex spectrum `out[0..n-1]`.
    void forward_real(const float* in, std::complex<float>* out) const;

    // Magnitude of first (n/2 + 1) bins: sqrt(re^2 + im^2 + eps)
    void magnitude_rfft(const float* in, float* mag_out, float eps = 1e-9f) const;

private:
    size_t n_;
    std::vector<size_t> bit_rev_;
    std::vector<std::complex<float>> twiddles_;
    mutable std::vector<std::complex<float>> buf_;
};

// Librosa-compatible Slaney-normalized Mel filterbank + log-mel spectrogram for RMVPE.
// Default parameters match official RMVPE: sr=16000, n_fft=1024, hop=160, n_mels=128, fmin=30, fmax=8000.
class MelSpectrogram {
public:
    MelSpectrogram(
        int sr = 16000,
        int n_fft = 1024,
        int hop_length = 160,
        int n_mels = 128,
        float fmin = 30.0f,
        float fmax = 8000.0f
    );

    int n_mels() const { return n_mels_; }
    int hop_length() const { return hop_length_; }

    // Computes log-mel spectrogram in [n_mels, n_frames] (row-major by mel bin, then time).
    // Returns number of frames `n_frames`.
    int compute(const float* audio, size_t num_samples, std::vector<float>& out_mel_m_by_t) const;

private:
    int sr_;
    int n_fft_;
    int hop_length_;
    int n_mels_;
    int n_freqs_;
    Radix2FFT fft_;
    std::vector<float> window_;     // periodic Hann window [n_fft]
    std::vector<float> mel_basis_;  // [n_mels * n_freqs]
};

// Fast autocorrelation / YIN pitch estimator (optional CPU low-latency fallback).
void estimate_f0_yin(
    const float* audio,
    size_t num_samples,
    int sr,
    int hop_length,
    float f0_min,
    float f0_max,
    std::vector<float>& f0_out
);

} // namespace mv
