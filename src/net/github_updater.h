#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mv {

struct ReleaseAsset {
    std::string url;
    uint64_t size = 0;
    std::string sha256;
};

struct RemoteVoiceInfo {
    std::string id;
    std::string name;
    std::string description;
    int sample_rate = 40000;
    float target_f0_hz = 230.0f;
    std::string avatar;
    ReleaseAsset asset;
};

struct ReleaseManifest {
    std::string version;
    std::string tag;
    std::string changelog;
    ReleaseAsset core;
    ReleaseAsset base_models;
    std::vector<RemoteVoiceInfo> voices;
};

using DownloadProgressFn = std::function<void(uint64_t done_bytes, uint64_t total_bytes, double bytes_per_sec)>;

// Native WinHTTP GET -> UTF-8 string (supports HTTPS and http://127.0.0.1 for local tests)
bool http_get_string(const std::string& url, std::string& body_out, std::string& err_out);

// Streaming WinHTTP download to disk with live progress + cancellation
bool http_download_file(
    const std::string& url,
    const std::wstring& dst_path,
    DownloadProgressFn on_progress,
    const std::atomic<bool>* cancel_flag,
    std::string& err_out
);

// Hardware-accelerated CNG SHA-256 hex digest of a file
bool compute_file_sha256(const std::wstring& path, std::string& hex_out, std::string& err_out);

// Extracts a .zip archive into dst_dir using built-in Windows tar.exe (zero console flash)
bool extract_zip_to_dir(const std::wstring& zip_path, const std::wstring& dst_dir, std::string& err_out);

// Fetches release manifest from override URL or GitHub releases/latest API (`owner/repo`)
bool fetch_release_manifest(
    const std::string& repo,
    const std::string& override_url,
    ReleaseManifest& out,
    std::string& err_out
);

// Compares dotted semver strings ("1.0.0" vs "1.2.3"): returns -1, 0, or 1
int compare_semver(const std::string& a, const std::string& b);

// Extracts core update zip into %TEMP%\6mChanger_upd and launches detached updater batch that
// waits for current process PID, copies updated files (preserving models/ and config.json), and relaunches exe.
bool launch_self_update(
    const std::wstring& core_zip_path,
    const std::wstring& install_dir,
    const std::wstring& exe_name,
    std::string& err_out
);

} // namespace mv
