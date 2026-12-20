#include "ai/rvc_model.h"

#include <array>
#include <algorithm>
#include <cmath>

namespace mv {

RvcVoiceModel::~RvcVoiceModel() {
    unload();
}

void RvcVoiceModel::unload() {
    if (ort_ && session_) {
        ort_->release_session(session_);
        session_ = nullptr;
    }
    ort_ = nullptr;
    index_.clear();
    has_skip_head_ = false;
    has_uv_noise_ = false;
}

bool RvcVoiceModel::load(
    OrtRuntime& ort,
    const VoiceProfile& profile,
    bool use_dml,
    int adapter_index,
    std::string& used_desc,
    std::string& err_out
) {
    unload();
    OrtSession* s = ort.create_session(wide_from_utf8(profile.model_path), use_dml, adapter_index, used_desc, err_out);
    if (!s) return false;
    ort_ = &ort;
    session_ = s;
    profile_ = profile;

    // Detect optional skip_head & uv_noise inputs so older 6-input custom models also work seamlessly
    size_t n_in = 0;
    ort_->api()->SessionGetInputCount(session_, &n_in);
    OrtAllocator* alloc = nullptr;
    if (ort_->api()->GetAllocatorWithDefaultOptions(&alloc) == nullptr && alloc) {
        for (size_t i = 0; i < n_in; ++i) {
            char* name = nullptr;
            if (ort_->api()->SessionGetInputName(session_, i, alloc, &name) == nullptr && name) {
                if (std::string(name) == "skip_head") has_skip_head_ = true;
                if (std::string(name) == "uv_noise") has_uv_noise_ = true;
                alloc->Free(alloc, name);
            }
        }
    }

    if (!profile.index_path.empty()) {
        std::string idx_err;
        if (!index_.load(profile.index_path, idx_err)) {
            index_.clear();
        }
    }
    return true;
}

bool RvcVoiceModel::synthesize(
    const float* phone_100hz,
    const int64_t* pitch_q,
    const float* pitch_f,
    int n_frames_100hz,
    int skip_head,
    int64_t speaker_id,
    std::vector<float>& audio_out,
    std::string& err_out
) {
    if (!is_loaded()) {
        err_out = "Модель голоса не загружена";
        return false;
    }
    if (n_frames_100hz <= 0) {
        audio_out.clear();
        return true;
    }

    const int64_t T = n_frames_100hz;
    const int64_t sh = has_skip_head_ ? std::clamp<int64_t>(skip_head, 0, std::max<int64_t>(0, T - 4)) : 0;
    const int64_t dec_T = T - sh;
    const int64_t dec_samples = dec_T * static_cast<int64_t>(std::max(1, upp()));

    std::vector<int64_t> phone_len_buf{T};
    std::vector<int64_t> ds_buf{std::clamp<int64_t>(speaker_id, 0, std::max(0, profile_.n_speakers - 1))};
    std::vector<float> rnd_buf(static_cast<size_t>(192) * static_cast<size_t>(T));
    for (float& v : rnd_buf) v = norm_(rng_) * 0.66666f;

    std::vector<int64_t> skip_buf{sh};
    std::vector<float> uv_noise_buf;
    if (has_uv_noise_) {
        uv_noise_buf.resize(static_cast<size_t>(dec_samples));
        for (float& v : uv_noise_buf) v = norm_(rng_);
    }

    const OrtApi* api = ort_->api();
    auto make_f32 = [&](const float* ptr, size_t count, const int64_t* dims, size_t ndim, OrtValue** out) {
        return api->CreateTensorWithDataAsOrtValue(
            ort_->cpu_mem_info(), const_cast<float*>(ptr), count * sizeof(float), dims, ndim,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, out
        );
    };
    auto make_i64 = [&](const int64_t* ptr, size_t count, const int64_t* dims, size_t ndim, OrtValue** out) {
        return api->CreateTensorWithDataAsOrtValue(
            ort_->cpu_mem_info(), const_cast<int64_t*>(ptr), count * sizeof(int64_t), dims, ndim,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, out
        );
    };

    std::array<int64_t, 3> phone_shape{1, T, 768};
    std::array<int64_t, 1> len_shape{1};
    std::array<int64_t, 2> pitch_shape{1, T};
    std::array<int64_t, 1> ds_shape{1};
    std::array<int64_t, 3> rnd_shape{1, 192, T};
    std::array<int64_t, 1> sh_shape{1};
    std::array<int64_t, 3> uv_shape{1, dec_samples, 1};

    std::vector<const char*> in_names;
    std::vector<OrtValue*> in_vals;
    auto rel = [&]() { for (auto* v : in_vals) if (v) api->ReleaseValue(v); };

    OrtValue* t = nullptr;
    if (!ort_->check_status(make_f32(phone_100hz, static_cast<size_t>(T) * 768, phone_shape.data(), 3, &t), err_out)) { rel(); return false; }
    in_names.push_back("phone"); in_vals.push_back(t);

    if (!ort_->check_status(make_i64(phone_len_buf.data(), 1, len_shape.data(), 1, &t), err_out)) { rel(); return false; }
    in_names.push_back("phone_lengths"); in_vals.push_back(t);

    if (!ort_->check_status(make_i64(pitch_q, static_cast<size_t>(T), pitch_shape.data(), 2, &t), err_out)) { rel(); return false; }
    in_names.push_back("pitch"); in_vals.push_back(t);

    if (!ort_->check_status(make_f32(pitch_f, static_cast<size_t>(T), pitch_shape.data(), 2, &t), err_out)) { rel(); return false; }
    in_names.push_back("pitchf"); in_vals.push_back(t);

    if (!ort_->check_status(make_i64(ds_buf.data(), 1, ds_shape.data(), 1, &t), err_out)) { rel(); return false; }
    in_names.push_back("ds"); in_vals.push_back(t);

    if (!ort_->check_status(make_f32(rnd_buf.data(), rnd_buf.size(), rnd_shape.data(), 3, &t), err_out)) { rel(); return false; }
    in_names.push_back("rnd"); in_vals.push_back(t);

    if (has_skip_head_) {
        if (!ort_->check_status(make_i64(skip_buf.data(), 1, sh_shape.data(), 1, &t), err_out)) { rel(); return false; }
        in_names.push_back("skip_head"); in_vals.push_back(t);
    }
    if (has_uv_noise_) {
        if (!ort_->check_status(make_f32(uv_noise_buf.data(), uv_noise_buf.size(), uv_shape.data(), 3, &t), err_out)) { rel(); return false; }
        in_names.push_back("uv_noise"); in_vals.push_back(t);
    }

    const char* out_names[] = {"audio"};
    OrtValue* out_tensor = nullptr;
    OrtStatus* st = api->Run(
        session_, nullptr, in_names.data(),
        const_cast<const OrtValue**>(in_vals.data()), in_vals.size(),
        out_names, 1, &out_tensor
    );
    rel();
    if (!ort_->check_status(st, err_out)) return false;

    OrtTensorTypeAndShapeInfo* info = nullptr;
    st = api->GetTensorTypeAndShape(out_tensor, &info);
    if (!ort_->check_status(st, err_out)) { api->ReleaseValue(out_tensor); return false; }
    size_t nd = 0;
    api->GetDimensionsCount(info, &nd);
    std::vector<int64_t> dims(nd, 0);
    api->GetDimensions(info, dims.data(), nd);
    api->ReleaseTensorTypeAndShapeInfo(info);

    size_t n_samples = 1;
    for (int64_t d : dims) if (d > 0) n_samples *= static_cast<size_t>(d);

    float* out_data = nullptr;
    st = api->GetTensorMutableData(out_tensor, reinterpret_cast<void**>(&out_data));
    if (!ort_->check_status(st, err_out)) { api->ReleaseValue(out_tensor); return false; }

    audio_out.resize(n_samples);
    for (size_t i = 0; i < n_samples; ++i) {
        float v = out_data[i];
        audio_out[i] = std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
    }
    api->ReleaseValue(out_tensor);
    return true;
}

} // namespace mv
