#include "ai/seed_vc_engine.h"
#include "audio/dsp.h"
#include "audio/fft.h"
#include "config/app_config.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace mv {

static constexpr double kPi = 3.14159265358979323846;

const std::vector<SeedVcFileSpec>& SeedVcEngine::required_files() {
    static const std::vector<SeedVcFileSpec> kFiles = {
        {
            "mel_basis.npy",
            "https://huggingface.co/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/fp16/mel_basis.npy",
            164288ULL,
            "25597c053ff4b281f7ba2fa913adb777b4d092948647ef177eb9c93d34000360"
        },
        {
            "regulator.onnx",
            "https://huggingface.co/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/fp16/regulator.onnx",
            8411209ULL,
            "5f433f2e28e5b1482715b5d14dbc76df799e30672581feca73bf9863edbd5cbf"
        },
        {
            "campplus.onnx",
            "https://huggingface.co/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/fp16/campplus.onnx",
            14699146ULL,
            "efb8605c69a2053b17a8c811b980f381565f9577604f7df29bdf4c9a8b0c9359"
        },
        {
            "estimator.onnx",
            "https://huggingface.co/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/fp16/estimator.onnx",
            135543998ULL,
            "ba218be8d52a153313240587bebf57c72cef060cc3592675cadf7c26fbddc0d8"
        },
        {
            "vocoder.onnx",
            "https://huggingface.co/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/fp16/vocoder.onnx",
            226714260ULL,
            "aad87ed5b37bef6879d976df175cfd5985774713a8dea4c1c14ebc78fde36f6a"
        },
        {
            "content.onnx",
            "https://huggingface.co/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/fp16/content.onnx",
            519311810ULL,
            "3d97f097f695161888b0c94f3b6a5d73f14a022912a9d5099131585572eefead"
        }
    };
    return kFiles;
}

uint64_t SeedVcEngine::total_download_bytes() {
    uint64_t sum = 0;
    for (const auto& f : required_files()) sum += f.size;
    return sum;
}

bool SeedVcEngine::is_installed(const std::string& seed_dir) {
    std::error_code ec;
    fs::path root(wide_from_utf8(seed_dir));
    if (!fs::exists(root, ec)) return false;
    for (const auto& f : required_files()) {
        fs::path p = root / wide_from_utf8(f.filename);
        if (!fs::exists(p, ec)) return false;
        auto sz = fs::file_size(p, ec);
        if (ec || sz != f.size) return false;
    }
    return true;
}

SeedVcEngine::SeedVcEngine() {
    // Periodic Hann window (N_FFT = 1024) matching modules.audio.mel_spectrogram
    hann_1024_.resize(kNfft);
    for (int i = 0; i < kNfft; ++i) {
        hann_1024_[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kNfft)));
    }

    // Kaldi Povey window (fl = 400): (0.5 - 0.5*cos(2*pi*i/(fl-1)))^0.85
    constexpr int kFl = 400;
    povey_400_.resize(kFl);
    for (int i = 0; i < kFl; ++i) {
        double h = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kFl - 1));
        povey_400_[i] = static_cast<float>(std::pow(std::max(0.0, h), 0.85));
    }

    // Kaldi 80-bin mel filterbank (20 Hz .. 8000 Hz, nfft=512, sr=16000)
    constexpr int kKnfft = 512;
    constexpr int kHalf = kKnfft / 2;
    kaldi_fb_.assign(static_cast<size_t>(kMels) * kHalf, 0.0f);
    auto melf = [](double hz) { return 1127.0 * std::log(1.0 + hz / 700.0); };
    const double m_lo = melf(20.0);
    const double m_hi = melf(8000.0);
    std::vector<double> centers(kMels + 2);
    for (int m = 0; m < kMels + 2; ++m) {
        centers[m] = m_lo + (m_hi - m_lo) * static_cast<double>(m) / static_cast<double>(kMels + 1);
    }
    for (int k = 0; k < kHalf; ++k) {
        double fm = melf(static_cast<double>(k) * 16000.0 / static_cast<double>(kKnfft));
        for (int m = 0; m < kMels; ++m) {
            double l = centers[m], c = centers[m + 1], r = centers[m + 2];
            double w = std::max(0.0, std::min((fm - l) / (c - l), (r - fm) / (r - c)));
            kaldi_fb_[static_cast<size_t>(m) * kHalf + k] = static_cast<float>(w);
        }
    }
}

SeedVcEngine::~SeedVcEngine() {
    unload();
}

void SeedVcEngine::unload() {
    if (ort_) {
        if (s_content_) { ort_->release_session(s_content_); s_content_ = nullptr; }
        if (s_campplus_) { ort_->release_session(s_campplus_); s_campplus_ = nullptr; }
        if (s_regulator_) { ort_->release_session(s_regulator_); s_regulator_ = nullptr; }
        if (s_estimator_) { ort_->release_session(s_estimator_); s_estimator_ = nullptr; }
        if (s_vocoder_) { ort_->release_session(s_vocoder_); s_vocoder_ = nullptr; }
    }
    ort_ = nullptr;
    models_loaded_ = false;
    ref_loaded_ = false;
    ref_path_.clear();
    ref_tl_ = 0;
    ref_mel_.clear();
    ref_prompt_cond_.clear();
    ref_style_.clear();
    backend_desc_.clear();
}

bool SeedVcEngine::parse_npy_mel_basis(const std::wstring& path, std::string& err_out) {
    std::ifstream f(fs::path(path), std::ios::binary);
    if (!f.is_open()) {
        err_out = "Не удалось открыть mel_basis.npy";
        return false;
    }
    uint8_t magic[8]{};
    f.read(reinterpret_cast<char*>(magic), 8);
    if (magic[0] != 0x93 || std::memcmp(magic + 1, "NUMPY", 5) != 0) {
        err_out = "Некорректный заголовок mel_basis.npy";
        return false;
    }
    uint8_t major = magic[6];
    uint32_t hdr_len = 0;
    if (major == 1) {
        uint16_t h16 = 0;
        f.read(reinterpret_cast<char*>(&h16), 2);
        hdr_len = h16;
    } else if (major == 2 || major == 3) {
        f.read(reinterpret_cast<char*>(&hdr_len), 4);
    } else {
        err_out = "Неподдерживаемая версия .npy";
        return false;
    }
    std::string hdr(hdr_len, '\0');
    f.read(hdr.data(), hdr_len);
    if (!f) {
        err_out = "Повреждённый заголовок mel_basis.npy";
        return false;
    }
    if (hdr.find("'fortran_order': True") != std::string::npos) {
        err_out = "mel_basis.npy должен быть в C-порядке";
        return false;
    }
    constexpr size_t kElems = static_cast<size_t>(kMels) * (kNfft / 2 + 1); // 80 * 513 = 41040
    if (hdr.find("<f4") != std::string::npos || hdr.find("float32") != std::string::npos) {
        mel_basis_.resize(kElems);
        f.read(reinterpret_cast<char*>(mel_basis_.data()), static_cast<std::streamsize>(kElems * sizeof(float)));
    } else if (hdr.find("<f8") != std::string::npos || hdr.find("float64") != std::string::npos) {
        std::vector<double> tmp(kElems);
        f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(kElems * sizeof(double)));
        mel_basis_.resize(kElems);
        for (size_t i = 0; i < kElems; ++i) mel_basis_[i] = static_cast<float>(tmp[i]);
    } else {
        err_out = "Неожиданный dtype в mel_basis.npy: " + hdr;
        return false;
    }
    if (!f) {
        err_out = "Неполное чтение данных mel_basis.npy";
        return false;
    }
    return true;
}

bool SeedVcEngine::load_models(
    OrtRuntime& ort,
    const std::string& seed_dir,
    bool use_dml,
    int adapter_index,
    std::string& used_desc_out,
    std::string& err_out
) {
    unload();
    if (!is_installed(seed_dir)) {
        err_out = "Файлы Seed-VC v2 не установлены";
        return false;
    }
    fs::path root(wide_from_utf8(seed_dir));
    if (!parse_npy_mel_basis((root / L"mel_basis.npy").wstring(), err_out)) {
        return false;
    }

    ort_ = &ort;
    std::string d_camp, d_reg, d_cnt, d_est, d_voc;

    // CAM++ runs once per reference voice -> keep on CPU (2 threads) to save GPU VRAM
    s_campplus_ = ort.create_session((root / L"campplus.onnx").wstring(), false, -1, d_camp, err_out, 2);
    if (!s_campplus_) { unload(); err_out = "Seed-VC CAM++: " + err_out; return false; }

    s_regulator_ = ort.create_session((root / L"regulator.onnx").wstring(), use_dml, adapter_index, d_reg, err_out);
    if (!s_regulator_) { unload(); err_out = "Seed-VC Regulator: " + err_out; return false; }

    s_content_ = ort.create_session((root / L"content.onnx").wstring(), use_dml, adapter_index, d_cnt, err_out);
    if (!s_content_) { unload(); err_out = "Seed-VC Content: " + err_out; return false; }

    s_estimator_ = ort.create_session((root / L"estimator.onnx").wstring(), use_dml, adapter_index, d_est, err_out);
    if (!s_estimator_) { unload(); err_out = "Seed-VC Estimator: " + err_out; return false; }

    s_vocoder_ = ort.create_session((root / L"vocoder.onnx").wstring(), use_dml, adapter_index, d_voc, err_out);
    if (!s_vocoder_) { unload(); err_out = "Seed-VC Vocoder: " + err_out; return false; }

    models_loaded_ = true;
    backend_desc_ = d_est;
    used_desc_out = backend_desc_;
    return true;
}

void SeedVcEngine::compute_mel_22k(const float* wav_22k, size_t len, std::vector<float>& out_80_by_t, int& t_out) const {
    constexpr int kPad = (kNfft - kHop) / 2; // 384
    constexpr int kBins = kNfft / 2 + 1;     // 513
    const size_t pad = (len > 1) ? std::min<size_t>(kPad, len - 1) : 0;
    std::vector<float> padded(len + 2 * kPad, 0.0f);
    for (int i = 0; i < kPad; ++i) {
        size_t ridx = (pad > 0) ? std::min(pad, static_cast<size_t>(kPad - i)) : 0;
        padded[i] = (len > 0) ? wav_22k[ridx] : 0.0f;
    }
    if (len > 0) std::memcpy(padded.data() + kPad, wav_22k, len * sizeof(float));
    for (int i = 0; i < kPad; ++i) {
        size_t ridx = (pad > 0 && len > 1) ? (len - 1 - std::min(pad, static_cast<size_t>(i + 1))) : 0;
        padded[kPad + len + i] = (len > 0) ? wav_22k[ridx] : 0.0f;
    }

    if (padded.size() < kNfft) {
        out_80_by_t.clear();
        t_out = 0;
        return;
    }
    const int n_frames = static_cast<int>(1 + (padded.size() - kNfft) / kHop);
    t_out = n_frames;
    out_80_by_t.assign(static_cast<size_t>(kMels) * n_frames, 0.0f);

    Radix2FFT fft(kNfft);
    std::vector<float> frame(kNfft);
    std::vector<float> mag(kBins);
    for (int t = 0; t < n_frames; ++t) {
        size_t off = static_cast<size_t>(t) * kHop;
        for (int i = 0; i < kNfft; ++i) frame[i] = padded[off + i] * hann_1024_[i];
        fft.magnitude_rfft(frame.data(), mag.data(), 1e-9f);
        for (int m = 0; m < kMels; ++m) {
            const float* bm = mel_basis_.data() + static_cast<size_t>(m) * kBins;
            float sum = 0.0f;
            for (int k = 0; k < kBins; ++k) sum += bm[k] * mag[k];
            out_80_by_t[static_cast<size_t>(m) * n_frames + t] = std::log(std::max(sum, 1e-5f));
        }
    }
}

void SeedVcEngine::compute_kaldi_fbank_16k(const float* wav_16k, size_t len, std::vector<float>& out_t_by_80, int& t_out) const {
    constexpr int kFl = 400;
    constexpr int kFs = 160;
    constexpr int kKnfft = 512;
    constexpr int kHalf = kKnfft / 2;
    if (len < kFl) {
        out_t_by_80.clear();
        t_out = 0;
        return;
    }
    const int n_frames = static_cast<int>(1 + (len - kFl) / kFs);
    t_out = n_frames;
    out_t_by_80.assign(static_cast<size_t>(n_frames) * kMels, 0.0f);

    Radix2FFT fft(kKnfft);
    std::vector<float> frame(kKnfft, 0.0f);
    std::vector<float> emph(kFl, 0.0f);
    std::vector<std::complex<float>> spec(kKnfft);
    std::vector<float> power(kHalf, 0.0f);

    for (int t = 0; t < n_frames; ++t) {
        const float* src = wav_16k + static_cast<size_t>(t) * kFs;
        double mean = 0.0;
        for (int i = 0; i < kFl; ++i) mean += src[i];
        mean /= static_cast<double>(kFl);

        float prev = static_cast<float>(src[0] - mean);
        emph[0] = prev - 0.97f * prev;
        for (int i = 1; i < kFl; ++i) {
            float cur = static_cast<float>(src[i] - mean);
            emph[i] = cur - 0.97f * prev;
            prev = cur;
        }
        std::fill(frame.begin(), frame.end(), 0.0f);
        for (int i = 0; i < kFl; ++i) frame[i] = emph[i] * povey_400_[i];
        fft.forward_real(frame.data(), spec.data());
        for (int k = 0; k < kHalf; ++k) {
            float re = spec[k].real();
            float im = spec[k].imag();
            power[k] = re * re + im * im;
        }
        float* row = out_t_by_80.data() + static_cast<size_t>(t) * kMels;
        for (int m = 0; m < kMels; ++m) {
            const float* bm = kaldi_fb_.data() + static_cast<size_t>(m) * kHalf;
            float e = 0.0f;
            for (int k = 0; k < kHalf; ++k) e += power[k] * bm[k];
            row[m] = std::log(std::max(e, FLT_EPSILON));
        }
    }

    // Subtract per-bin mean across time frames (matches pipeline.py: f - f.mean(0, keepdims=True))
    for (int m = 0; m < kMels; ++m) {
        double sum = 0.0;
        for (int t = 0; t < n_frames; ++t) sum += out_t_by_80[static_cast<size_t>(t) * kMels + m];
        float mu = static_cast<float>(sum / static_cast<double>(n_frames));
        for (int t = 0; t < n_frames; ++t) out_t_by_80[static_cast<size_t>(t) * kMels + m] -= mu;
    }
}

std::vector<int64_t> SeedVcEngine::nearest_upsample(const std::vector<int64_t>& tokens, int target_len) {
    std::vector<int64_t> out(std::max(0, target_len), 0);
    if (tokens.empty() || target_len <= 0) return out;
    const float scale = static_cast<float>(tokens.size()) / static_cast<float>(target_len);
    const int64_t max_idx = static_cast<int64_t>(tokens.size() - 1);
    for (int i = 0; i < target_len; ++i) {
        int64_t src = static_cast<int64_t>(std::floor(static_cast<float>(i) * scale));
        out[i] = tokens[std::clamp<int64_t>(src, 0, max_idx)];
    }
    return out;
}

bool SeedVcEngine::run_content(const float* wav_16k, size_t len, std::vector<int64_t>& tokens_out, std::string& err_out) {
    if (!s_content_ || len < 320) {
        err_out = "Content graph unavailable or audio too short";
        return false;
    }
    double sum = 0.0;
    for (size_t i = 0; i < len; ++i) sum += wav_16k[i];
    double mean = sum / static_cast<double>(len);
    double var_sum = 0.0;
    for (size_t i = 0; i < len; ++i) {
        double d = wav_16k[i] - mean;
        var_sum += d * d;
    }
    // Floor std at 0.025 (-32 dBFS) so silence / room noise is never amplified by +50 dB into hallucinated speech tokens.
    double std_val = std::max(std::sqrt(var_sum / static_cast<double>(len)), 0.025);
    float inv_std = static_cast<float>(1.0 / std_val);
    std::vector<float> norm_w(len);
    for (size_t i = 0; i < len; ++i) norm_w[i] = static_cast<float>((wav_16k[i] - mean) * inv_std);

    const OrtApi* api = ort_->api();
    std::array<int64_t, 2> sh{1, static_cast<int64_t>(len)};
    OrtValue* in_t = nullptr;
    OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
        ort_->cpu_mem_info(), norm_w.data(), norm_w.size() * sizeof(float),
        sh.data(), sh.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_t
    );
    if (!ort_->check_status(st, err_out)) return false;

    const char* in_names[] = {"wave"};
    const char* out_names[] = {"tokens"};
    OrtValue* out_t = nullptr;
    st = api->Run(s_content_, nullptr, in_names, &in_t, 1, out_names, 1, &out_t);
    api->ReleaseValue(in_t);
    if (!ort_->check_status(st, err_out)) return false;

    OrtTensorTypeAndShapeInfo* info = nullptr;
    st = api->GetTensorTypeAndShape(out_t, &info);
    if (!ort_->check_status(st, err_out)) { api->ReleaseValue(out_t); return false; }
    size_t nd = 0;
    api->GetDimensionsCount(info, &nd);
    std::vector<int64_t> dims(nd, 0);
    api->GetDimensions(info, dims.data(), nd);
    api->ReleaseTensorTypeAndShapeInfo(info);

    size_t n_tok = 1;
    for (int64_t d : dims) if (d > 0) n_tok *= static_cast<size_t>(d);

    int64_t* ptr = nullptr;
    st = api->GetTensorMutableData(out_t, reinterpret_cast<void**>(&ptr));
    if (!ort_->check_status(st, err_out)) { api->ReleaseValue(out_t); return false; }
    tokens_out.assign(ptr, ptr + n_tok);
    api->ReleaseValue(out_t);
    return !tokens_out.empty();
}

bool SeedVcEngine::run_campplus(const std::vector<float>& feat_t_by_80, int t_frames, std::vector<float>& style_out, std::string& err_out) {
    if (!s_campplus_ || t_frames <= 0) {
        err_out = "CAM++ unavailable or empty fbank";
        return false;
    }
    const OrtApi* api = ort_->api();
    std::array<int64_t, 3> sh{1, t_frames, kMels};
    OrtValue* in_t = nullptr;
    OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
        ort_->cpu_mem_info(), const_cast<float*>(feat_t_by_80.data()),
        feat_t_by_80.size() * sizeof(float), sh.data(), sh.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_t
    );
    if (!ort_->check_status(st, err_out)) return false;

    const char* in_names[] = {"feat"};
    const char* out_names[] = {"style"};
    OrtValue* out_t = nullptr;
    st = api->Run(s_campplus_, nullptr, in_names, &in_t, 1, out_names, 1, &out_t);
    api->ReleaseValue(in_t);
    if (!ort_->check_status(st, err_out)) return false;

    float* ptr = nullptr;
    st = api->GetTensorMutableData(out_t, reinterpret_cast<void**>(&ptr));
    if (!ort_->check_status(st, err_out)) { api->ReleaseValue(out_t); return false; }
    style_out.assign(ptr, ptr + kStyleDim);
    api->ReleaseValue(out_t);
    return true;
}

bool SeedVcEngine::run_regulator(const std::vector<int64_t>& tokens, std::vector<float>& cond_l_by_512, std::string& err_out) {
    if (!s_regulator_ || tokens.empty()) {
        err_out = "Regulator unavailable or empty tokens";
        return false;
    }
    const OrtApi* api = ort_->api();
    const int64_t L = static_cast<int64_t>(tokens.size());
    std::array<int64_t, 2> sh{1, L};
    OrtValue* in_t = nullptr;
    OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
        ort_->cpu_mem_info(), const_cast<int64_t*>(tokens.data()),
        tokens.size() * sizeof(int64_t), sh.data(), sh.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in_t
    );
    if (!ort_->check_status(st, err_out)) return false;

    const char* in_names[] = {"tokens"};
    const char* out_names[] = {"cond"};
    OrtValue* out_t = nullptr;
    st = api->Run(s_regulator_, nullptr, in_names, &in_t, 1, out_names, 1, &out_t);
    api->ReleaseValue(in_t);
    if (!ort_->check_status(st, err_out)) return false;

    float* ptr = nullptr;
    st = api->GetTensorMutableData(out_t, reinterpret_cast<void**>(&ptr));
    if (!ort_->check_status(st, err_out)) { api->ReleaseValue(out_t); return false; }
    cond_l_by_512.assign(ptr, ptr + static_cast<size_t>(L) * kCondDim);
    api->ReleaseValue(out_t);
    return true;
}

bool SeedVcEngine::run_estimator(
    int batch,
    int L,
    const float* x,
    const float* prompt_x,
    const float* t_vals,
    const float* style,
    const float* cond,
    std::vector<float>& vel_out,
    std::string& err_out
) {
    const OrtApi* api = ort_->api();
    auto make_f32 = [&](const float* ptr, size_t cnt, const int64_t* dims, size_t nd, OrtValue** out) {
        return api->CreateTensorWithDataAsOrtValue(
            ort_->cpu_mem_info(), const_cast<float*>(ptr), cnt * sizeof(float),
            dims, nd, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, out
        );
    };

    std::array<int64_t, 3> x_sh{batch, kMels, L};
    std::array<int64_t, 1> t_sh{batch};
    std::array<int64_t, 2> st_sh{batch, kStyleDim};
    std::array<int64_t, 3> c_sh{batch, L, kCondDim};

    OrtValue* vx = nullptr;
    OrtValue* vp = nullptr;
    OrtValue* vt = nullptr;
    OrtValue* vs = nullptr;
    OrtValue* vc = nullptr;
    auto rel = [&]() {
        if (vx) api->ReleaseValue(vx);
        if (vp) api->ReleaseValue(vp);
        if (vt) api->ReleaseValue(vt);
        if (vs) api->ReleaseValue(vs);
        if (vc) api->ReleaseValue(vc);
    };

    const size_t x_cnt = static_cast<size_t>(batch) * kMels * L;
    const size_t s_cnt = static_cast<size_t>(batch) * kStyleDim;
    const size_t c_cnt = static_cast<size_t>(batch) * L * kCondDim;

    if (!ort_->check_status(make_f32(x, x_cnt, x_sh.data(), 3, &vx), err_out) ||
        !ort_->check_status(make_f32(prompt_x, x_cnt, x_sh.data(), 3, &vp), err_out) ||
        !ort_->check_status(make_f32(t_vals, batch, t_sh.data(), 1, &vt), err_out) ||
        !ort_->check_status(make_f32(style, s_cnt, st_sh.data(), 2, &vs), err_out) ||
        !ort_->check_status(make_f32(cond, c_cnt, c_sh.data(), 3, &vc), err_out)) {
        rel();
        return false;
    }

    const char* in_names[] = {"x", "prompt_x", "t", "style", "cond"};
    const OrtValue* in_vals[] = {vx, vp, vt, vs, vc};
    const char* out_names[] = {"velocity"};
    OrtValue* out_t = nullptr;
    OrtStatus* st = api->Run(s_estimator_, nullptr, in_names, in_vals, 5, out_names, 1, &out_t);
    rel();
    if (!ort_->check_status(st, err_out)) return false;

    float* ptr = nullptr;
    st = api->GetTensorMutableData(out_t, reinterpret_cast<void**>(&ptr));
    if (!ort_->check_status(st, err_out)) { api->ReleaseValue(out_t); return false; }
    vel_out.assign(ptr, ptr + x_cnt);
    api->ReleaseValue(out_t);
    return true;
}

bool SeedVcEngine::run_vocoder(const float* mel_80_by_t, int t_frames, std::vector<float>& wav_out, std::string& err_out) {
    if (!s_vocoder_ || t_frames <= 0) {
        err_out = "Vocoder unavailable or empty mel";
        return false;
    }
    const OrtApi* api = ort_->api();
    std::array<int64_t, 3> sh{1, kMels, t_frames};
    OrtValue* in_t = nullptr;
    OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
        ort_->cpu_mem_info(), const_cast<float*>(mel_80_by_t),
        static_cast<size_t>(kMels) * t_frames * sizeof(float),
        sh.data(), sh.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_t
    );
    if (!ort_->check_status(st, err_out)) return false;

    const char* in_names[] = {"mel"};
    const char* out_names[] = {"wav"};
    OrtValue* out_t = nullptr;
    st = api->Run(s_vocoder_, nullptr, in_names, &in_t, 1, out_names, 1, &out_t);
    api->ReleaseValue(in_t);
    if (!ort_->check_status(st, err_out)) return false;

    OrtTensorTypeAndShapeInfo* info = nullptr;
    st = api->GetTensorTypeAndShape(out_t, &info);
    if (!ort_->check_status(st, err_out)) { api->ReleaseValue(out_t); return false; }
    size_t nd = 0;
    api->GetDimensionsCount(info, &nd);
    std::vector<int64_t> dims(nd, 0);
    api->GetDimensions(info, dims.data(), nd);
    api->ReleaseTensorTypeAndShapeInfo(info);

    size_t n_samp = 1;
    for (int64_t d : dims) if (d > 0) n_samp *= static_cast<size_t>(d);

    float* ptr = nullptr;
    st = api->GetTensorMutableData(out_t, reinterpret_cast<void**>(&ptr));
    if (!ort_->check_status(st, err_out)) { api->ReleaseValue(out_t); return false; }
    wav_out.resize(n_samp);
    for (size_t i = 0; i < n_samp; ++i) {
        float v = ptr[i];
        wav_out[i] = std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
    }
    api->ReleaseValue(out_t);
    return true;
}

bool SeedVcEngine::load_reference_wav(const std::string& wav_path, float max_sec, std::string& err_out) {
    if (!models_loaded_) {
        err_out = "Модели Seed-VC v2 ещё не загружены";
        return false;
    }
    const float clamped_sec = std::clamp(max_sec, 2.0f, 20.0f);
    if (ref_loaded_ && ref_path_ == wav_path && std::fabs(ref_max_sec_ - clamped_sec) < 0.05f) {
        return true;
    }

    std::vector<float> raw;
    int sr = 0;
    if (!read_wav_mono(wav_path, raw, sr, err_out)) return false;

    // Trim leading/trailing silence (|x| > 0.012)
    size_t a = 0;
    while (a < raw.size() && std::fabs(raw[a]) <= 0.012f) ++a;
    size_t b = raw.size();
    while (b > a && std::fabs(raw[b - 1]) <= 0.012f) --b;
    if (b - a > static_cast<size_t>(sr / 4)) {
        raw.assign(raw.begin() + static_cast<ptrdiff_t>(a), raw.begin() + static_cast<ptrdiff_t>(b));
    }
    const size_t max_in = static_cast<size_t>(clamped_sec * static_cast<float>(sr));
    if (raw.size() > max_in) raw.resize(max_in);
    if (raw.size() < static_cast<size_t>(sr / 2)) {
        err_out = "Эталонный WAV слишком короткий (< 0.5 сек)";
        return false;
    }

    std::vector<float> ref_22k, ref_16k;
    resample_linear_cubic(raw.data(), raw.size(), sr, kSampleRate, ref_22k);
    resample_linear_cubic(raw.data(), raw.size(), sr, 16000, ref_16k);

    int tl = 0;
    std::vector<float> ref_mel;
    compute_mel_22k(ref_22k.data(), ref_22k.size(), ref_mel, tl);
    if (tl < 8) {
        err_out = "Не удалось построить mel-спектрограмму эталона";
        return false;
    }

    std::vector<int64_t> ref_toks;
    if (!run_content(ref_16k.data(), ref_16k.size(), ref_toks, err_out)) return false;

    int fbank_t = 0;
    std::vector<float> fbank;
    compute_kaldi_fbank_16k(ref_16k.data(), ref_16k.size(), fbank, fbank_t);
    std::vector<float> style;
    if (!run_campplus(fbank, fbank_t, style, err_out)) return false;

    auto ref_up = nearest_upsample(ref_toks, tl);
    std::vector<float> prompt_cond;
    if (!run_regulator(ref_up, prompt_cond, err_out)) return false;

    ref_path_ = wav_path;
    ref_max_sec_ = clamped_sec;
    ref_tl_ = tl;
    ref_mel_.swap(ref_mel);
    ref_prompt_cond_.swap(prompt_cond);
    ref_style_.swap(style);
    ref_loaded_ = true;
    return true;
}

bool SeedVcEngine::convert_single_window_16k(
    const float* audio_16k,
    size_t num_16k,
    int steps,
    float cfg_intel,
    float cfg_sim,
    std::vector<float>& out_22k,
    SeedVcTimings& timings_out,
    std::string& err_out
) {
    timings_out = {};
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<float, std::milli>(b - a).count();
    };

    const int n_steps = std::clamp(steps, 2, 30);
    const float c0 = std::clamp(cfg_intel, 0.0f, 1.5f);
    const float c1 = std::clamp(cfg_sim, 0.0f, 1.5f);

    // 1. ASTRAL discrete content tokens (50 Hz)
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int64_t> src_toks;
    if (!run_content(audio_16k, num_16k, src_toks, err_out)) return false;
    auto t1 = std::chrono::steady_clock::now();
    timings_out.content_ms = ms(t0, t1);

    // Exact mel frame length at 22.05 kHz / hop 256
    const size_t len22 = static_cast<size_t>(std::llround(static_cast<double>(num_16k) * kSampleRate / 16000.0));
    const int src_mel_len = std::max(1, static_cast<int>(len22 / kHop));

    // 2. Regulator upsampled tokens -> [src_mel_len, 512]
    auto src_up = nearest_upsample(src_toks, src_mel_len);
    std::vector<float> src_cond;
    if (!run_regulator(src_up, src_cond, err_out)) return false;
    auto t2 = std::chrono::steady_clock::now();
    timings_out.reg_ms = ms(t1, t2);

    // 3. Conditional Flow Matching (Cosine Euler schedule)
    const int tl = ref_tl_;
    const int L = tl + src_mel_len;
    const size_t x_plane = static_cast<size_t>(kMels) * L;
    const size_t c_plane = static_cast<size_t>(L) * kCondDim;

    std::vector<float> x_cur(x_plane, 0.0f);
    std::vector<float> px_one(x_plane, 0.0f);
    for (int m = 0; m < kMels; ++m) {
        const float* src_row = ref_mel_.data() + static_cast<size_t>(m) * tl;
        float* px_row = px_one.data() + static_cast<size_t>(m) * L;
        std::memcpy(px_row, src_row, static_cast<size_t>(tl) * sizeof(float));
        float* x_row = x_cur.data() + static_cast<size_t>(m) * L;
        for (int j = tl; j < L; ++j) x_row[j] = norm_(rng_);
    }

    std::vector<float> cond_full(c_plane, 0.0f);
    std::memcpy(cond_full.data(), ref_prompt_cond_.data(), ref_prompt_cond_.size() * sizeof(float));
    std::memcpy(cond_full.data() + static_cast<size_t>(tl) * kCondDim, src_cond.data(), src_cond.size() * sizeof(float));

    const bool use_c0 = (c0 > 0.01f);
    const bool use_c1 = (c1 > 0.01f);
    const int B = (use_c0 && use_c1) ? 3 : ((use_c0 || use_c1) ? 2 : 1);

    std::vector<float> x_in(static_cast<size_t>(B) * x_plane, 0.0f);
    std::vector<float> px_in(static_cast<size_t>(B) * x_plane, 0.0f);
    std::vector<float> st_in(static_cast<size_t>(B) * kStyleDim, 0.0f);
    std::vector<float> c_in(static_cast<size_t>(B) * c_plane, 0.0f);
    std::vector<float> t_in(static_cast<size_t>(B), 0.0f);

    // Slot 0: full condition (prompt_x + style + cond)
    std::memcpy(px_in.data(), px_one.data(), x_plane * sizeof(float));
    std::memcpy(st_in.data(), ref_style_.data(), kStyleDim * sizeof(float));
    std::memcpy(c_in.data(), cond_full.data(), c_plane * sizeof(float));
    if (B == 3) {
        // Slot 1: content-only (no prompt_x, no style)
        std::memcpy(c_in.data() + c_plane, cond_full.data(), c_plane * sizeof(float));
        // Slot 2: unconditional (zeros)
    } else if (B == 2 && use_c1) {
        // Slot 1: content-only for similarity CFG
        std::memcpy(c_in.data() + c_plane, cond_full.data(), c_plane * sizeof(float));
    } // else B == 2 && use_c0: Slot 1 is unconditional zeros

    std::vector<float> ts(n_steps + 1);
    for (int k = 0; k <= n_steps; ++k) {
        float u = static_cast<float>(k) / static_cast<float>(n_steps);
        ts[k] = u - (std::cos(static_cast<float>(kPi * 0.5) * u) - 1.0f + u);
    }

    std::vector<float> vel;
    for (int step = 0; step < n_steps; ++step) {
        float t = ts[step];
        float dt = ts[step + 1] - t;
        for (int b = 0; b < B; ++b) {
            std::memcpy(x_in.data() + static_cast<size_t>(b) * x_plane, x_cur.data(), x_plane * sizeof(float));
            t_in[b] = t;
        }
        if (!run_estimator(B, L, x_in.data(), px_in.data(), t_in.data(), st_in.data(), c_in.data(), vel, err_out)) {
            return false;
        }
        const float* v0 = vel.data();
        if (B == 3) {
            const float* v1 = vel.data() + x_plane;
            const float* v2 = vel.data() + 2 * x_plane;
            const float w0 = 1.0f + c0 + c1;
            for (size_t i = 0; i < x_plane; ++i) {
                x_cur[i] += dt * (w0 * v0[i] - c0 * v2[i] - c1 * v1[i]);
            }
        } else if (B == 2 && use_c0) {
            const float* v1 = vel.data() + x_plane;
            const float w0 = 1.0f + c0;
            for (size_t i = 0; i < x_plane; ++i) {
                x_cur[i] += dt * (w0 * v0[i] - c0 * v1[i]);
            }
        } else if (B == 2 && use_c1) {
            const float* v1 = vel.data() + x_plane;
            const float w0 = 1.0f + c1;
            for (size_t i = 0; i < x_plane; ++i) {
                x_cur[i] += dt * (w0 * v0[i] - c1 * v1[i]);
            }
        } else {
            for (size_t i = 0; i < x_plane; ++i) {
                x_cur[i] += dt * v0[i];
            }
        }
        // Keep prompt mel prefix strictly zeroed
        for (int m = 0; m < kMels; ++m) {
            std::memset(x_cur.data() + static_cast<size_t>(m) * L, 0, static_cast<size_t>(tl) * sizeof(float));
        }
    }
    auto t3 = std::chrono::steady_clock::now();
    timings_out.cfm_ms = ms(t2, t3);

    // 4. Slice target mel [80, src_mel_len] and run BigVGAN v2 vocoder
    std::vector<float> mel_out(static_cast<size_t>(kMels) * src_mel_len);
    for (int m = 0; m < kMels; ++m) {
        std::memcpy(
            mel_out.data() + static_cast<size_t>(m) * src_mel_len,
            x_cur.data() + static_cast<size_t>(m) * L + tl,
            static_cast<size_t>(src_mel_len) * sizeof(float)
        );
    }
    // Clamp log-mel range before BigVGAN v2 to prevent low-step Euler CFG overshoots / clipping blasts.
    for (float& v : mel_out) {
        v = std::isfinite(v) ? std::clamp(v, -12.0f, 2.5f) : -11.5f;
    }
    if (!run_vocoder(mel_out.data(), src_mel_len, out_22k, err_out)) return false;
    auto t4 = std::chrono::steady_clock::now();
    timings_out.vocoder_ms = ms(t3, t4);
    return true;
}

bool SeedVcEngine::convert_block_16k(
    const float* audio_16k,
    size_t num_16k,
    int steps,
    float cfg_intel,
    float cfg_sim,
    std::vector<float>& out_22k,
    SeedVcTimings& timings_out,
    std::string& err_out
) {
    if (!is_ready()) {
        err_out = "Seed-VC v2 не готов (не загружены модели или эталон)";
        return false;
    }
    constexpr size_t kMaxWin16k = 16000 * 20;
    if (num_16k <= kMaxWin16k) {
        return convert_single_window_16k(audio_16k, num_16k, steps, cfg_intel, cfg_sim, out_22k, timings_out, err_out);
    }

    // Long offline buffers: 20 s windows with 16-frame (4096-sample @ 22.05 kHz) cosine² overlap crossfade
    constexpr size_t kOvFrames = 16;
    constexpr size_t kOv22k = kOvFrames * kHop; // 4096 samples
    const size_t ov_16k = static_cast<size_t>(std::llround(static_cast<double>(kOv22k) * 16000.0 / kSampleRate));
    const size_t stride_16k = kMaxWin16k - ov_16k;

    out_22k.clear();
    timings_out = {};
    std::vector<float> prev_tail;
    for (size_t pos = 0; pos < num_16k; pos += stride_16k) {
        size_t take = std::min(kMaxWin16k, num_16k - pos);
        bool last = (pos + take >= num_16k);
        std::vector<float> chunk_wav;
        SeedVcTimings tm{};
        if (!convert_single_window_16k(audio_16k + pos, take, steps, cfg_intel, cfg_sim, chunk_wav, tm, err_out)) {
            return false;
        }
        timings_out.content_ms += tm.content_ms;
        timings_out.reg_ms += tm.reg_ms;
        timings_out.cfm_ms += tm.cfm_ms;
        timings_out.vocoder_ms += tm.vocoder_ms;

        if (!prev_tail.empty()) {
            size_t ov = std::min({kOv22k, prev_tail.size(), chunk_wav.size()});
            for (size_t i = 0; i < ov; ++i) {
                float u = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1, ov - 1));
                float w_out = std::cos(u * static_cast<float>(kPi * 0.5));
                float w_in = std::sin(u * static_cast<float>(kPi * 0.5));
                chunk_wav[i] = prev_tail[i] * (w_out * w_out) + chunk_wav[i] * (w_in * w_in);
            }
        }
        if (last || chunk_wav.size() <= kOv22k) {
            out_22k.insert(out_22k.end(), chunk_wav.begin(), chunk_wav.end());
            break;
        }
        out_22k.insert(out_22k.end(), chunk_wav.begin(), chunk_wav.end() - static_cast<ptrdiff_t>(kOv22k));
        prev_tail.assign(chunk_wav.end() - static_cast<ptrdiff_t>(kOv22k), chunk_wav.end());
    }
    return true;
}

} // namespace mv
