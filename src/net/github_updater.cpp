#include "net/github_updater.h"
#include "config/app_config.h"

#include <windows.h>
#include <winhttp.h>
#include <bcrypt.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include "json.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace mv {

struct ParsedUrl {
    bool https = true;
    INTERNET_PORT port = INTERNET_DEFAULT_HTTPS_PORT;
    std::wstring host;
    std::wstring path_and_query;
};

static bool parse_url(const std::string& url, ParsedUrl& out, std::string& err_out) {
    std::wstring wurl = wide_from_utf8(url);
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256]{};
    wchar_t path[2048]{};
    wchar_t extra[1024]{};
    uc.lpszHostName = host;
    uc.dwHostNameLength = static_cast<DWORD>(std::size(host));
    uc.lpszUrlPath = path;
    uc.dwUrlPathLength = static_cast<DWORD>(std::size(path));
    uc.lpszExtraInfo = extra;
    uc.dwExtraInfoLength = static_cast<DWORD>(std::size(extra));

    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        err_out = "Некорректный URL: " + url;
        return false;
    }
    out.https = (uc.nScheme == INTERNET_SCHEME_HTTPS);
    out.port = uc.nPort;
    out.host = host;
    out.path_and_query = std::wstring(path) + std::wstring(extra);
    if (out.path_and_query.empty()) out.path_and_query = L"/";
    return true;
}

static bool open_request(
    const std::string& url,
    HINTERNET& hSess,
    HINTERNET& hConn,
    HINTERNET& hReq,
    uint64_t& content_len,
    std::string& err_out
) {
    hSess = hConn = hReq = nullptr;
    content_len = 0;
    ParsedUrl pu;
    if (!parse_url(url, pu, err_out)) return false;

    hSess = WinHttpOpen(L"6mChanger/1.0.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSess) { err_out = "WinHttpOpen error"; return false; }

    WinHttpSetTimeouts(hSess, 15000, 15000, 30000, 60000);
    DWORD redir = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(hSess, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof(redir));

    hConn = WinHttpConnect(hSess, pu.host.c_str(), pu.port, 0);
    if (!hConn) {
        WinHttpCloseHandle(hSess); hSess = nullptr;
        err_out = "Не удалось подключиться к серверу";
        return false;
    }

    DWORD flags = pu.https ? WINHTTP_FLAG_SECURE : 0;
    hReq = WinHttpOpenRequest(hConn, L"GET", pu.path_and_query.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hReq) {
        WinHttpCloseHandle(hConn); WinHttpCloseHandle(hSess);
        hConn = hSess = nullptr;
        err_out = "WinHttpOpenRequest error";
        return false;
    }

    if (!WinHttpSendRequest(hReq, L"Accept: application/vnd.github+json, */*\r\n", -1, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(hReq, nullptr)) {
        DWORD le = GetLastError();
        WinHttpCloseHandle(hReq); WinHttpCloseHandle(hConn); WinHttpCloseHandle(hSess);
        hReq = hConn = hSess = nullptr;
        err_out = "Ошибка сети (код " + std::to_string(le) + ")";
        return false;
    }

    DWORD status = 0;
    DWORD sz = sizeof(status);
    WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &status, &sz, WINHTTP_NO_HEADER_INDEX);
    if (status < 200 || status >= 300) {
        WinHttpCloseHandle(hReq); WinHttpCloseHandle(hConn); WinHttpCloseHandle(hSess);
        hReq = hConn = hSess = nullptr;
        err_out = "HTTP ошибка " + std::to_string(status);
        return false;
    }

    wchar_t len_buf[64]{};
    DWORD len_sz = sizeof(len_buf);
    if (WinHttpQueryHeaders(hReq, WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_HEADER_NAME_BY_INDEX, len_buf, &len_sz, WINHTTP_NO_HEADER_INDEX)) {
        content_len = _wcstoui64(len_buf, nullptr, 10);
    }
    return true;
}

bool http_get_string(const std::string& url, std::string& body_out, std::string& err_out) {
    body_out.clear();
    HINTERNET hSess = nullptr, hConn = nullptr, hReq = nullptr;
    uint64_t cl = 0;
    if (!open_request(url, hSess, hConn, hReq, cl, err_out)) return false;

    std::vector<char> buf(16384);
    DWORD got = 0;
    while (WinHttpReadData(hReq, buf.data(), static_cast<DWORD>(buf.size()), &got) && got > 0) {
        body_out.append(buf.data(), got);
    }
    WinHttpCloseHandle(hReq);
    WinHttpCloseHandle(hConn);
    WinHttpCloseHandle(hSess);
    return true;
}

bool http_download_file(
    const std::string& url,
    const std::wstring& dst_path,
    DownloadProgressFn on_progress,
    const std::atomic<bool>* cancel_flag,
    std::string& err_out
) {
    fs::create_directories(fs::path(dst_path).parent_path());
    HINTERNET hSess = nullptr, hConn = nullptr, hReq = nullptr;
    uint64_t total = 0;
    if (!open_request(url, hSess, hConn, hReq, total, err_out)) return false;

    std::ofstream out(fs::path(dst_path), std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        WinHttpCloseHandle(hReq); WinHttpCloseHandle(hConn); WinHttpCloseHandle(hSess);
        err_out = "Не удалось создать файл для загрузки";
        return false;
    }

    std::vector<char> buf(65536);
    uint64_t done = 0;
    auto t_start = std::chrono::steady_clock::now();
    auto t_last_cb = t_start;
    bool cancelled = false;
    bool write_ok = true;

    DWORD got = 0;
    while (WinHttpReadData(hReq, buf.data(), static_cast<DWORD>(buf.size()), &got) && got > 0) {
        if (cancel_flag && cancel_flag->load()) { cancelled = true; break; }
        out.write(buf.data(), got);
        if (!out.good()) { write_ok = false; break; }
        done += got;
        if (on_progress) {
            auto now = std::chrono::steady_clock::now();
            double dt_cb = std::chrono::duration<double>(now - t_last_cb).count();
            if (dt_cb >= 0.08 || (total > 0 && done >= total)) {
                double dt_all = std::max(0.001, std::chrono::duration<double>(now - t_start).count());
                on_progress(done, total, static_cast<double>(done) / dt_all);
                t_last_cb = now;
            }
        }
    }
    out.close();
    WinHttpCloseHandle(hReq);
    WinHttpCloseHandle(hConn);
    WinHttpCloseHandle(hSess);

    if (cancelled) {
        std::error_code ec; fs::remove(fs::path(dst_path), ec);
        err_out = "Загрузка отменена";
        return false;
    }
    if (!write_ok) {
        err_out = "Ошибка записи на диск";
        return false;
    }
    if (on_progress) {
        double dt_all = std::max(0.001, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
        on_progress(done, total ? total : done, static_cast<double>(done) / dt_all);
    }
    return done > 0;
}

bool compute_file_sha256(const std::wstring& path, std::string& hex_out, std::string& err_out) {
    hex_out.clear();
    BCRYPT_ALG_HANDLE hAlg = nullptr;
    BCRYPT_HASH_HANDLE hHash = nullptr;
    if (BCryptOpenAlgorithmProvider(&hAlg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) {
        err_out = "BCrypt SHA256 unavailable";
        return false;
    }
    DWORD obj_len = 0, data_len = 0, hash_len = 0;
    BCryptGetProperty(hAlg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&obj_len), sizeof(obj_len), &data_len, 0);
    BCryptGetProperty(hAlg, BCRYPT_HASH_LENGTH, reinterpret_cast<PUCHAR>(&hash_len), sizeof(hash_len), &data_len, 0);

    std::vector<UCHAR> obj(obj_len);
    std::vector<UCHAR> hash(hash_len);
    if (BCryptCreateHash(hAlg, &hHash, obj.data(), obj_len, nullptr, 0, 0) != 0) {
        BCryptCloseAlgorithmProvider(hAlg, 0);
        err_out = "BCryptCreateHash failed";
        return false;
    }

    std::ifstream f(fs::path(path), std::ios::binary);
    if (!f.is_open()) {
        BCryptDestroyHash(hHash); BCryptCloseAlgorithmProvider(hAlg, 0);
        err_out = "Не удалось прочитать файл для SHA-256";
        return false;
    }

    std::vector<char> buf(65536);
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        std::streamsize n = f.gcount();
        if (n > 0) {
            BCryptHashData(hHash, reinterpret_cast<PUCHAR>(buf.data()), static_cast<ULONG>(n), 0);
        }
    }
    BCryptFinishHash(hHash, hash.data(), hash_len, 0);
    BCryptDestroyHash(hHash);
    BCryptCloseAlgorithmProvider(hAlg, 0);

    static constexpr char kHex[] = "0123456789abcdef";
    hex_out.reserve(hash.size() * 2);
    for (UCHAR b : hash) {
        hex_out.push_back(kHex[(b >> 4) & 0xF]);
        hex_out.push_back(kHex[b & 0xF]);
    }
    return true;
}

bool extract_zip_to_dir(const std::wstring& zip_path, const std::wstring& dst_dir, std::string& err_out) {
    std::error_code ec;
    fs::create_directories(fs::path(dst_dir), ec);

    // Built-in Windows 10/11 tar.exe extracts standard ZIPs cleanly and fast with zero PowerShell startup lag
    std::wstring cmd = L"tar.exe -xf \"" + zip_path + L"\" -C \"" + dst_dir + L"\"";
    std::vector<wchar_t> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back(L'\0');

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};

    BOOL ok = CreateProcessW(nullptr, cmd_buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (!ok) {
        // Fallback to PowerShell Expand-Archive
        std::wstring ps = L"powershell.exe -NoProfile -NonInteractive -Command \"Expand-Archive -LiteralPath '" + zip_path + L"' -DestinationPath '" + dst_dir + L"' -Force\"";
        std::vector<wchar_t> ps_buf(ps.begin(), ps.end());
        ps_buf.push_back(L'\0');
        ok = CreateProcessW(nullptr, ps_buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    }
    if (!ok) {
        err_out = "Не удалось запустить распаковку архива";
        return false;
    }

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (exit_code != 0) {
        err_out = "Ошибка распаковки архива (код " + std::to_string(exit_code) + ")";
        return false;
    }
    return true;
}

static ReleaseAsset parse_asset(const json& j) {
    ReleaseAsset a;
    if (!j.is_object()) return a;
    a.url = j.value("url", "");
    a.size = j.value("size", uint64_t{0});
    a.sha256 = j.value("sha256", "");
    std::transform(a.sha256.begin(), a.sha256.end(), a.sha256.begin(), [](unsigned char c) { return static_cast<char>(::tolower(c)); });
    return a;
}

static bool parse_manifest_json(const std::string& body, ReleaseManifest& out, std::string& err_out) {
    try {
        json j = json::parse(body);
        out = {};
        out.version = j.value("version", "0.0.0");
        out.tag = j.value("tag", "");
        out.changelog = j.value("changelog", "");
        if (j.contains("core")) out.core = parse_asset(j["core"]);
        if (j.contains("base_models")) out.base_models = parse_asset(j["base_models"]);
        if (j.contains("voices") && j["voices"].is_array()) {
            for (const auto& vj : j["voices"]) {
                RemoteVoiceInfo rv;
                rv.id = vj.value("id", "");
                rv.name = vj.value("name", rv.id);
                rv.description = vj.value("description", "");
                rv.sample_rate = vj.value("sample_rate", 40000);
                rv.target_f0_hz = vj.value("target_f0_hz", 230.0f);
                rv.avatar = vj.value("avatar", "");
                rv.asset = parse_asset(vj);
                if (!rv.id.empty()) out.voices.push_back(std::move(rv));
            }
        }
        return true;
    } catch (const std::exception& e) {
        err_out = std::string("Ошибка разбора manifest.json: ") + e.what();
        return false;
    }
}

bool fetch_release_manifest(
    const std::string& repo,
    const std::string& override_url,
    ReleaseManifest& out,
    std::string& err_out
) {
    if (!override_url.empty()) {
        std::string body;
        if (!http_get_string(override_url, body, err_out)) return false;
        return parse_manifest_json(body, out, err_out);
    }

    std::string api_url = "https://api.github.com/repos/" + repo + "/releases/latest";
    std::string api_body;
    if (!http_get_string(api_url, api_body, err_out)) {
        // Fallback: try direct latest download URL
        std::string direct = "https://github.com/" + repo + "/releases/latest/download/manifest.json";
        std::string m_body;
        if (!http_get_string(direct, m_body, err_out)) return false;
        return parse_manifest_json(m_body, out, err_out);
    }

    try {
        json rel = json::parse(api_body);
        std::string manifest_url;
        if (rel.contains("assets") && rel["assets"].is_array()) {
            for (const auto& a : rel["assets"]) {
                if (a.value("name", "") == "manifest.json") {
                    manifest_url = a.value("browser_download_url", "");
                    break;
                }
            }
        }
        if (manifest_url.empty()) {
            err_out = "В последнем релизе GitHub не найден manifest.json";
            return false;
        }
        std::string m_body;
        if (!http_get_string(manifest_url, m_body, err_out)) return false;
        return parse_manifest_json(m_body, out, err_out);
    } catch (const std::exception& e) {
        err_out = std::string("Ошибка ответа GitHub API: ") + e.what();
        return false;
    }
}

static std::vector<int> split_semver(const std::string& s) {
    std::string t = s;
    if (!t.empty() && (t[0] == 'v' || t[0] == 'V')) t.erase(t.begin());
    std::vector<int> parts;
    std::stringstream ss(t);
    std::string tok;
    while (std::getline(ss, tok, '.')) {
        try { parts.push_back(std::stoi(tok)); } catch (...) { parts.push_back(0); }
    }
    while (parts.size() < 3) parts.push_back(0);
    return parts;
}

int compare_semver(const std::string& a, const std::string& b) {
    auto pa = split_semver(a);
    auto pb = split_semver(b);
    for (size_t i = 0; i < 3; ++i) {
        if (pa[i] < pb[i]) return -1;
        if (pa[i] > pb[i]) return 1;
    }
    return 0;
}

bool launch_self_update(
    const std::wstring& core_zip_path,
    const std::wstring& install_dir,
    const std::wstring& exe_name,
    std::string& err_out
) {
    wchar_t tmp_buf[MAX_PATH]{};
    GetTempPathW(MAX_PATH, tmp_buf);
    std::wstring upd_dir = std::wstring(tmp_buf) + L"6mChanger_upd";
    std::error_code ec;
    fs::remove_all(fs::path(upd_dir), ec);
    if (!extract_zip_to_dir(core_zip_path, upd_dir, err_out)) return false;

    std::wstring bat_path = std::wstring(tmp_buf) + L"6mChanger_apply.cmd";
    DWORD pid = GetCurrentProcessId();
    std::ofstream f(fs::path(bat_path), std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        err_out = "Не удалось создать скрипт обновления";
        return false;
    }

    std::string s_upd = utf8_from_wide(upd_dir);
    std::string s_dst = utf8_from_wide(install_dir);
    std::string s_exe = utf8_from_wide(exe_name);
    std::string s_zip = utf8_from_wide(core_zip_path);
    f << "@echo off\r\n"
      << "chcp 65001 >nul\r\n"
      << ":wait\r\n"
      << "tasklist /FI \"PID eq " << pid << "\" 2>nul | find \"" << pid << "\" >nul\r\n"
      << "if not errorlevel 1 (\r\n"
      << "  timeout /t 1 /nobreak >nul\r\n"
      << "  goto wait\r\n"
      << ")\r\n"
      << "xcopy /Y /E /Q \"" << s_upd << "\\*\" \"" << s_dst << "\\\" >nul\r\n"
      << "start \"\" \"" << s_dst << "\\" << s_exe << "\"\r\n"
      << "rmdir /S /Q \"" << s_upd << "\" >nul 2>&1\r\n"
      << "del /F /Q \"" << s_zip << "\" >nul 2>&1\r\n"
      << "(goto) 2>nul & del \"%~f0\"\r\n";
    f.close();

    std::wstring cmd = L"cmd.exe /C \"" + bat_path + L"\"";
    std::vector<wchar_t> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back(L'\0');
    STARTUPINFOW si{}; si.cb = sizeof(si); si.dwFlags = STARTF_USESHOWWINDOW; si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, cmd_buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW | DETACHED_PROCESS, nullptr, nullptr, &si, &pi)) {
        err_out = "Не удалось запустить установку обновления";
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

} // namespace mv
