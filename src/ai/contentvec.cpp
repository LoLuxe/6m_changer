#include "ai/contentvec.h"
#include "config/app_config.h"

#include <array>
#include <cstring>

namespace mv {

ContentVecEncoder::~ContentVecEncoder() {
    unload();
}

void ContentVecEncoder::unload() {
    if (ort_ && session_) {
        ort_->release_session(session_);
        session_ = nullptr;
    }
    ort_ = nullptr;
}

bool ContentVecEncoder::load(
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

    const OrtApi* api = ort_->api();
    size_t n_in = 0;
    api->SessionGetInputCount(session_, &n_in);
    has_attention_mask_ = (n_in >= 2);

    OrtAllocator* alloc = nullptr;
    if (api->GetAllocatorWithDefaultOptions(&alloc) == nullptr && alloc) {
        char* name = nullptr;
        if (n_in >= 1 && api->SessionGetInputName(session_, 0, alloc, &name) == nullptr && name) {
            in_values_name_ = name;
            alloc->Free(alloc, name);
        }
        name = nullptr;
        if (n_in >= 2 && api->SessionGetInputName(session_, 1, alloc, &name) == nullptr && name) {
            in_mask_name_ = name;
            alloc->Free(alloc, name);
        }
        name = nullptr;
        if (api->SessionGetOutputName(session_, 0, alloc, &name) == nullptr && name) {
            out_name_ = name;
            alloc->Free(alloc, name);
        }
    }
    return true;
}

bool ContentVecEncoder::encode(
    const float* audio_16k,
    size_t num_samples,
    std::vector<float>& features_out,
    int& n_frames_out,
    std::string& err_out
) {
    if (!is_loaded()) {
        err_out = "ContentVec не загружен";
        return false;
    }
    if (!audio_16k || num_samples < 400) {
        features_out.clear();
        n_frames_out = 0;
        return true;
    }

    const OrtApi* api = ort_->api();
    std::array<int64_t, 2> shape{1, static_cast<int64_t>(num_samples)};

    OrtValue* wav_tensor = nullptr;
    OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
        ort_->cpu_mem_info(),
        const_cast<float*>(audio_16k),
        num_samples * sizeof(float),
        shape.data(),
        shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &wav_tensor
    );
    if (!ort_->check_status(st, err_out)) return false;

    std::vector<int64_t> mask_buf;
    OrtValue* mask_tensor = nullptr;
    OrtValue* out_tensor = nullptr;

    if (has_attention_mask_) {
        mask_buf.assign(num_samples, 1);
        st = api->CreateTensorWithDataAsOrtValue(
            ort_->cpu_mem_info(),
            mask_buf.data(),
            mask_buf.size() * sizeof(int64_t),
            shape.data(),
            shape.size(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
            &mask_tensor
        );
        if (!ort_->check_status(st, err_out)) {
            api->ReleaseValue(wav_tensor);
            return false;
        }
        const char* in_names[] = {in_values_name_.c_str(), in_mask_name_.c_str()};
        const OrtValue* in_vals[] = {wav_tensor, mask_tensor};
        const char* out_names[] = {out_name_.c_str()};
        st = api->Run(session_, nullptr, in_names, in_vals, 2, out_names, 1, &out_tensor);
        api->ReleaseValue(mask_tensor);
    } else {
        const char* in_names[] = {in_values_name_.c_str()};
        const OrtValue* in_vals[] = {wav_tensor};
        const char* out_names[] = {out_name_.c_str()};
        st = api->Run(session_, nullptr, in_names, in_vals, 1, out_names, 1, &out_tensor);
    }
    api->ReleaseValue(wav_tensor);
    if (!ort_->check_status(st, err_out)) return false;

    OrtTensorTypeAndShapeInfo* info = nullptr;
    st = api->GetTensorTypeAndShape(out_tensor, &info);
    if (!ort_->check_status(st, err_out)) {
        api->ReleaseValue(out_tensor);
        return false;
    }

    size_t n_dims = 0;
    api->GetDimensionsCount(info, &n_dims);
    std::vector<int64_t> dims(n_dims, 0);
    api->GetDimensions(info, dims.data(), n_dims);
    api->ReleaseTensorTypeAndShapeInfo(info);

    if (n_dims != 3 || dims[2] != 768) {
        api->ReleaseValue(out_tensor);
        err_out = "Неожиданная форма выхода ContentVec";
        return false;
    }

    n_frames_out = static_cast<int>(dims[1]);
    float* out_data = nullptr;
    st = api->GetTensorMutableData(out_tensor, reinterpret_cast<void**>(&out_data));
    if (!ort_->check_status(st, err_out)) {
        api->ReleaseValue(out_tensor);
        return false;
    }

    size_t elems = static_cast<size_t>(n_frames_out) * 768;
    features_out.assign(out_data, out_data + elems);
    api->ReleaseValue(out_tensor);
    return true;
}

} // namespace mv
