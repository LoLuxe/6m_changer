#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <memory>

#define ORT_API_MANUAL_INIT
#include "onnxruntime_c_api.h"

namespace mv {

struct GpuAdapterInfo {
    int dxgi_index = 0;       // Index passed to OrtSessionOptionsAppendExecutionProvider_DML
    std::string name;         // e.g. "NVIDIA GeForce RTX 5070"
    uint64_t vram_bytes = 0;
    uint32_t vendor_id = 0;   // 0x10DE NVIDIA, 0x1002 AMD, 0x8086 Intel
    bool is_discrete = false; // heuristic: NVIDIA/AMD or VRAM >= 3GB non-UMA
};

using FnOrtAppendDML = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions* options, int device_id);

class OrtRuntime {
public:
    OrtRuntime();
    ~OrtRuntime();

    OrtRuntime(const OrtRuntime&) = delete;
    OrtRuntime& operator=(const OrtRuntime&) = delete;

    // Loads onnxruntime.dll dynamically from exe directory (or PATH) and initializes OrtEnv
    bool initialize(std::string& err_out);

    bool is_ready() const { return api_ != nullptr && env_ != nullptr; }
    bool has_dml() const { return append_dml_ != nullptr; }

    const OrtApi* api() const { return api_; }
    OrtEnv* env() const { return env_; }
    OrtMemoryInfo* cpu_mem_info() const { return cpu_mem_info_; }

    const std::vector<GpuAdapterInfo>& adapters() const { return adapters_; }
    bool has_discrete_gpu() const;
    int pick_best_adapter() const;

    // Creates session options configured for either DirectML GPU or CPU.
    // Returns active backend description via `used_desc`.
    // Optional `cpu_threads > 0` overrides default CPU intra-op thread count.
    OrtSession* create_session(
        const std::wstring& model_path,
        bool use_dml,
        int adapter_index,
        std::string& used_desc,
        std::string& err_out,
        int cpu_threads = 0
    );

    void release_session(OrtSession* sess);

    // Helper: check OrtStatus and return false + message if error
    bool check_status(OrtStatus* status, std::string& err_out) const;

private:
    void enumerate_adapters();

    void* dll_handle_ = nullptr;
    const OrtApi* api_ = nullptr;
    OrtEnv* env_ = nullptr;
    OrtMemoryInfo* cpu_mem_info_ = nullptr;
    FnOrtAppendDML append_dml_ = nullptr;
    std::vector<GpuAdapterInfo> adapters_;
};

} // namespace mv
