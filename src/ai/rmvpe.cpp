#include "ai/rmvpe.h"
#include "config/app_config.h"

#include <algorithm>
#include <cmath>
#include <array>

namespace mv {

RmvpeExtractor::RmvpeExtractor()
    : mel_(16000, 1024, 160, 128, 30.0f, 8000.0f) {}

RmvpeExtractor::~RmvpeExtractor() {
    unload();
}

void RmvpeExtractor::unload() {
    if (ort_ && session_) {
        ort_->release_session(session_);
        session_ = nullptr;
    }
    ort_ = nullptr;
}

bool RmvpeExtractor::load(
    OrtRuntime& ort,
    const std::string& onnx_path,
    bool use_dml,
    int adapter_index,
    std::string& used_desc,
    std::string& err_out
) {
    unload();
    OrtSession* s = ort.create_session(wide_from_utf8(onnx_path), use_dml, adapter_index, used_desc, err_out);
    if (!s) return false;
    ort_ = &ort;
    session_ = s;

    // Query actual tensor names from session metadata
    OrtAllocator* alloc = nullptr;
    if (ort_->api()->GetAllocatorWithDefaultOptions(&alloc) == nullptr && alloc) {
        char* name = nullptr;
        if (ort_->api()->SessionGetInputName(session_, 0, alloc, &name) == nullptr && name) {
            input_name_ = name;
            alloc->Free(alloc, name);
        }
        name = nullptr;
        if (ort_->api()->SessionGetOutputName(session_, 0, alloc, &name) == nullptr && name) {
            output_name_ = name;
            alloc->Free(alloc, name);
        }
    }
    return true;
}

bool RmvpeExtractor::extract(
    const float* audio_16k,
    size_t num_samples,
    float threshold,
    std::vector<float>& f0_out,
    std::string& err_out
) {
    if (!is_loaded()) {
        err_out = "RMVPE не загружен";
        return false;
    }
    if (!audio_16k || num_samples == 0) {
        f0_out.clear();
        return true;
    }

    std::vector<float> mel_raw;
    int n_frames = mel_.compute(audio_16k, num_samples, mel_raw);
    if (n_frames <= 0) {
        f0_out.clear();
        return true;
    }

    // Pad time dimension to multiple of 32 (required by RMVPE U-Net pooling)
    int pad_frames = (32 - (n_frames % 32)) % 32;
    int padded_t = n_frames + pad_frames;
    const int n_mels = 128;
    const float pad_val = std::log(1e-5f);

    std::vector<float> mel_padded(static_cast<size_t>(n_mels) * static_cast<size_t>(padded_t), pad_val);
    for (int m = 0; m < n_mels; ++m) {
        const float* src = mel_raw.data() + static_cast<size_t>(m) * n_frames;
        float* dst = mel_padded.data() + static_cast<size_t>(m) * padded_t;
        std::copy(src, src + n_frames, dst);
    }

    const OrtApi* api = ort_->api();
    std::array<int64_t, 3> in_shape{1, n_mels, padded_t};
    OrtValue* in_tensor = nullptr;
    OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
        ort_->cpu_mem_info(),
        mel_padded.data(),
        mel_padded.size() * sizeof(float),
        in_shape.data(),
        in_shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &in_tensor
    );
    if (!ort_->check_status(st, err_out)) return false;

    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};
    OrtValue* out_tensor = nullptr;

    st = api->Run(session_, nullptr, in_names, &in_tensor, 1, out_names, 1, &out_tensor);
    api->ReleaseValue(in_tensor);
    if (!ort_->check_status(st, err_out)) return false;

    float* out_data = nullptr;
    st = api->GetTensorMutableData(out_tensor, reinterpret_cast<void**>(&out_data));
    if (!ort_->check_status(st, err_out)) {
        api->ReleaseValue(out_tensor);
        return false;
    }

    // Decode [1, padded_t, 360] -> F0 Hz via 9-bin local weighted average around argmax
    constexpr int kBins = 360;
    f0_out.assign(static_cast<size_t>(n_frames), 0.0f);
    for (int t = 0; t < n_frames; ++t) {
        const float* row = out_data + static_cast<size_t>(t) * kBins;
        int center = 0;
        float max_v = row[0];
        for (int b = 1; b < kBins; ++b) {
            if (row[b] > max_v) {
                max_v = row[b];
                center = b;
            }
        }
        if (max_v <= threshold) {
            f0_out[t] = 0.0f;
            continue;
        }
        int start = std::max(0, center - 4);
        int end = std::min(kBins - 1, center + 4);
        double num = 0.0;
        double den = 0.0;
        for (int b = start; b <= end; ++b) {
            double cents = 20.0 * static_cast<double>(b) + 1997.3794084376191;
            double w = static_cast<double>(row[b]);
            num += cents * w;
            den += w;
        }
        double mean_cents = (den > 1e-12) ? (num / den) : (20.0 * center + 1997.3794084376191);
        double f0 = 10.0 * std::pow(2.0, mean_cents / 1200.0);
        f0_out[t] = (f0 > 10.0 && f0 < 1200.0) ? static_cast<float>(f0) : 0.0f;
    }

    api->ReleaseValue(out_tensor);
    return true;
}

} // namespace mv
