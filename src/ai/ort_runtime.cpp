#include "ai/ort_runtime.h"
#include "config/app_config.h"

#include <windows.h>
#include <dxgi1_2.h>
#include <algorithm>
#include <thread>
#include <sstream>

namespace mv {

OrtRuntime::OrtRuntime() = default;

OrtRuntime::~OrtRuntime() {
    if (api_) {
        if (cpu_mem_info_) {
            api_->ReleaseMemoryInfo(cpu_mem_info_);
            cpu_mem_info_ = nullptr;
        }
        if (env_) {
            api_->ReleaseEnv(env_);
            env_ = nullptr;
        }
    }
    if (dll_handle_) {
        FreeLibrary(static_cast<HMODULE>(dll_handle_));
        dll_handle_ = nullptr;
    }
}

bool OrtRuntime::check_status(OrtStatus* status, std::string& err_out) const {
    if (!status) return true;
    const char* msg = api_ ? api_->GetErrorMessage(status) : "ONNX Runtime error";
    err_out = msg ? msg : "ONNX Runtime error";
    if (api_) api_->ReleaseStatus(status);
    return false;
}

bool OrtRuntime::initialize(std::string& err_out) {
    if (is_ready()) return true;

    std::wstring exe_dir = wide_from_utf8(get_exe_dir());
    // Ensure DirectML.dll alongside onnxruntime.dll resolves cleanly
    SetDllDirectoryW(exe_dir.c_str());

    std::wstring ort_dll = exe_dir + L"\\onnxruntime.dll";
    HMODULE hMod = LoadLibraryW(ort_dll.c_str());
    if (!hMod) {
        hMod = LoadLibraryW(L"onnxruntime.dll");
    }
    if (!hMod) {
        err_out = "Не удалось загрузить onnxruntime.dll (код " + std::to_string(GetLastError()) + ")";
        return false;
    }
    dll_handle_ = hMod;

    using FnGetApiBase = const OrtApiBase*(ORT_API_CALL*)(void);
    auto get_base = reinterpret_cast<FnGetApiBase>(GetProcAddress(hMod, "OrtGetApiBase"));
    if (!get_base) {
        err_out = "В onnxruntime.dll не найден символ OrtGetApiBase";
        return false;
    }

    const OrtApiBase* base = get_base();
    if (!base) {
        err_out = "OrtGetApiBase вернул nullptr";
        return false;
    }

    api_ = base->GetApi(ORT_API_VERSION);
    if (!api_) {
        err_out = "Несовместимая версия ONNX Runtime API (" + std::to_string(ORT_API_VERSION) + ")";
        return false;
    }

    append_dml_ = reinterpret_cast<FnOrtAppendDML>(
        GetProcAddress(hMod, "OrtSessionOptionsAppendExecutionProvider_DML")
    );

    OrtStatus* st = api_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "MonoVoice", &env_);
    if (!check_status(st, err_out)) return false;

    st = api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &cpu_mem_info_);
    if (!check_status(st, err_out)) return false;

    enumerate_adapters();
    return true;
}

void OrtRuntime::enumerate_adapters() {
    adapters_.clear();
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) || !factory) {
        return;
    }

    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            // Skip software adapters (WARP / Microsoft Basic Render Driver)
            if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
                GpuAdapterInfo info;
                info.dxgi_index = static_cast<int>(i);
                info.name = utf8_from_wide(desc.Description);
                info.vram_bytes = static_cast<uint64_t>(desc.DedicatedVideoMemory);
                info.vendor_id = desc.VendorId;
                // Discrete GPU heuristic: NVIDIA (always), AMD >= 2GB dedicated VRAM, Intel Arc discrete >= 4GB dedicated VRAM
                // (integrated Intel Arc 130T / Iris reports <= 512MB dedicated VRAM and is faster on CPU due to dynamic shapes)
                constexpr uint64_t k2GB = 2ULL * 1024 * 1024 * 1024;
                constexpr uint64_t k4GB = 4ULL * 1024 * 1024 * 1024;
                if (desc.VendorId == 0x10DE) {
                    info.is_discrete = true;
                } else if (desc.VendorId == 0x1002 && info.vram_bytes >= k2GB) {
                    info.is_discrete = true;
                } else if (desc.VendorId == 0x8086 && info.vram_bytes >= k4GB) {
                    info.is_discrete = true;
                } else {
                    info.is_discrete = false;
                }
                adapters_.push_back(std::move(info));
            }
        }
        adapter->Release();
    }
    factory->Release();
}

bool OrtRuntime::has_discrete_gpu() const {
    for (const auto& a : adapters_) {
        if (a.is_discrete) return true;
    }
    return false;
}

int OrtRuntime::pick_best_adapter() const {
    if (adapters_.empty()) return -1;
    int best_idx = adapters_[0].dxgi_index;
    uint64_t best_score = 0;
    for (const auto& a : adapters_) {
        uint64_t score = a.vram_bytes / (1024 * 1024); // MB
        if (a.vendor_id == 0x10DE) score += 100000;    // Prefer NVIDIA RTX/GTX discrete GPUs
        else if (a.vendor_id == 0x1002) score += 50000;
        else if (a.is_discrete) score += 25000;
        if (score > best_score) {
            best_score = score;
            best_idx = a.dxgi_index;
        }
    }
    return best_idx;
}

OrtSession* OrtRuntime::create_session(
    const std::wstring& model_path,
    bool use_dml,
    int adapter_index,
    std::string& used_desc,
    std::string& err_out,
    int cpu_threads
) {
    if (!is_ready()) {
        err_out = "ONNX Runtime не инициализирован";
        return nullptr;
    }

    auto try_create = [&](bool dml, int dev_idx, std::string& local_err) -> OrtSession* {
        OrtSessionOptions* opts = nullptr;
        if (!check_status(api_->CreateSessionOptions(&opts), local_err)) return nullptr;

        auto cleanup = [&]() {
            if (opts) api_->ReleaseSessionOptions(opts);
        };

        if (dml) {
            if (!append_dml_) {
                local_err = "DirectML EP недоступен в onnxruntime.dll";
                cleanup();
                return nullptr;
            }
            // Mandatory DirectML execution rules: sequential mode + disable mem pattern
            api_->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
            api_->DisableMemPattern(opts);
            api_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_BASIC);
            if (!check_status(append_dml_(opts, dev_idx), local_err)) {
                cleanup();
                return nullptr;
            }
        } else {
            unsigned hw = std::thread::hardware_concurrency();
            int threads = (cpu_threads > 0) ? cpu_threads : std::clamp(static_cast<int>(hw > 2 ? hw / 2 : 2), 2, 8);
            api_->SetIntraOpNumThreads(opts, threads);
            api_->SetInterOpNumThreads(opts, 1);
            api_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
        }

        OrtSession* sess = nullptr;
        OrtStatus* st = api_->CreateSession(env_, model_path.c_str(), opts, &sess);
        cleanup();
        if (!check_status(st, local_err)) {
            return nullptr;
        }
        return sess;
    };

    if (use_dml && has_dml() && !adapters_.empty()) {
        int chosen = (adapter_index >= 0) ? adapter_index : pick_best_adapter();
        std::string gpu_name = "GPU #" + std::to_string(chosen);
        for (const auto& a : adapters_) {
            if (a.dxgi_index == chosen) { gpu_name = a.name; break; }
        }
        std::string dml_err;
        OrtSession* sess = try_create(true, chosen, dml_err);
        if (sess) {
            used_desc = "DirectML (" + gpu_name + ")";
            return sess;
        }
        // Automatic fallback to CPU
        std::string cpu_err;
        sess = try_create(false, 0, cpu_err);
        if (sess) {
            used_desc = "CPU (откат после DML: " + dml_err + ")";
            return sess;
        }
        err_out = "DML: " + dml_err + " | CPU: " + cpu_err;
        return nullptr;
    }

    OrtSession* sess = try_create(false, 0, err_out);
    if (sess) {
        used_desc = "CPU";
    }
    return sess;
}

void OrtRuntime::release_session(OrtSession* sess) {
    if (sess && api_) {
        api_->ReleaseSession(sess);
    }
}

} // namespace mv
