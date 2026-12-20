#include "ai/fcpe.h"
#include "config/app_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace mv {

FcpeExtractor::~FcpeExtractor() {
    unload();
}

void FcpeExtractor::unload() {
    if (ort_ && session_) {
        ort_->release_session(session_);
        session_ = nullptr;
    }
    ort_ = nullptr;
}

bool FcpeExtractor::load(OrtRuntime& ort, const std::string& onnx_path, std::string& err_out) {
    unload();
    std::string used;
    // Always run FCPE on CPU with 2 threads: ~11 ms per 750 ms chunk, zero DirectML overhead!
    OrtSession* s = ort.create_session(wide_from_utf8(onnx_path), false, -1, used, err_out, 2);
    if (!s) return false;
    ort_ = &ort;
    session_ = s;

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

bool FcpeExtractor::extract(
    const float* audio_16k,
    size_t num_samples,
    std::vector<float>& f0_out,
    std::string& err_out
) {
    if (!is_loaded()) {
        err_out = "FCPE не загружен";
        return false;
    }
    if (!audio_16k || num_samples == 0) {
        f0_out.clear();
        return true;
    }

    // FCPE internal Pad reflect requires >= 433 samples; pad conservatively to >= 1024 samples.
    const size_t min_len = 1024;
    std::vector<float> padded;
    const float* src = audio_16k;
    size_t n = num_samples;
    if (num_samples < min_len) {
        padded.assign(min_len, 0.0f);
        std::memcpy(padded.data(), audio_16k, num_samples * sizeof(float));
        src = padded.data();
        n = min_len;
    }

    const OrtApi* api = ort_->api();
    std::array<int64_t, 3> in_shape{1, static_cast<int64_t>(n), 1};
    OrtValue* in_tensor = nullptr;
    OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
        ort_->cpu_mem_info(),
        const_cast<float*>(src),
        n * sizeof(float),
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

    OrtTensorTypeAndShapeInfo* info = nullptr;
    st = api->GetTensorTypeAndShape(out_tensor, &info);
    if (!ort_->check_status(st, err_out)) {
        api->ReleaseValue(out_tensor);
        return false;
    }
    size_t nd = 0;
    api->GetDimensionsCount(info, &nd);
    std::vector<int64_t> dims(nd, 0);
    api->GetDimensions(info, dims.data(), nd);
    api->ReleaseTensorTypeAndShapeInfo(info);

    size_t n_frames = 1;
    for (int64_t d : dims) if (d > 0) n_frames *= static_cast<size_t>(d);

    float* out_data = nullptr;
    st = api->GetTensorMutableData(out_tensor, reinterpret_cast<void**>(&out_data));
    if (!ort_->check_status(st, err_out)) {
        api->ReleaseValue(out_tensor);
        return false;
    }

    f0_out.resize(n_frames);
    for (size_t i = 0; i < n_frames; ++i) {
        float f = out_data[i];
        f0_out[i] = (std::isfinite(f) && f >= 40.0f && f <= 1100.0f) ? f : 0.0f;
    }
    api->ReleaseValue(out_tensor);
    return true;
}

} // namespace mv
