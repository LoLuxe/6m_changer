#include "config/app_config.h"
#include "net/github_updater.h"
#include "ui/webview_host.h"

#include "json.hpp"

#include <windows.h>
#include <windowsx.h>
#include <dwmapi.h>
#include <objbase.h>
#include <shlobj.h>
#include <shellapi.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

#ifndef DWMWA_USE_IMMERSIVE_DARK_MODE
#define DWMWA_USE_IMMERSIVE_DARK_MODE 20
#endif
#ifndef DWMWA_WINDOW_CORNER_PREFERENCE
#define DWMWA_WINDOW_CORNER_PREFERENCE 33
#endif
#ifndef DWMWCP_ROUND
#define DWMWCP_ROUND 2
#endif

static constexpr UINT WM_POST_JS = WM_APP + 77;
static constexpr UINT_PTR TIMER_SHOT = 9;

static std::string default_install_dir() {
    wchar_t buf[MAX_PATH]{};
    GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
    return mv::utf8_from_wide(std::wstring(buf) + L"\\6m changer");
}

static bool extract_rcdata(HINSTANCE hinst, int res_id, const std::wstring& dst_path) {
    HRSRC hr = FindResourceW(hinst, MAKEINTRESOURCEW(res_id), RT_RCDATA);
    if (!hr) return false;
    HGLOBAL hg = LoadResource(hinst, hr);
    if (!hg) return false;
    DWORD sz = SizeofResource(hinst, hr);
    const void* ptr = LockResource(hg);
    if (!ptr || sz == 0) return false;
    fs::create_directories(fs::path(dst_path).parent_path());
    std::ofstream f(fs::path(dst_path), std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    f.write(static_cast<const char*>(ptr), sz);
    return f.good();
}

static void create_shortcut(const std::wstring& target_exe, const std::wstring& work_dir, const std::wstring& lnk_path, const std::wstring& desc) {
    IShellLinkW* sl = nullptr;
    if (FAILED(CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER, IID_IShellLinkW, reinterpret_cast<void**>(&sl))) || !sl) return;
    sl->SetPath(target_exe.c_str());
    sl->SetWorkingDirectory(work_dir.c_str());
    sl->SetDescription(desc.c_str());
    sl->SetIconLocation(target_exe.c_str(), 0);
    IPersistFile* pf = nullptr;
    if (SUCCEEDED(sl->QueryInterface(IID_IPersistFile, reinterpret_cast<void**>(&pf))) && pf) {
        fs::create_directories(fs::path(lnk_path).parent_path());
        pf->Save(lnk_path.c_str(), TRUE);
        pf->Release();
    }
    sl->Release();
}

static void register_uninstall_key(const std::wstring& install_dir, const std::wstring& uninstall_exe, const std::wstring& version) {
    HKEY hk = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\6mChanger", 0, nullptr, 0, KEY_WRITE, nullptr, &hk, nullptr) != ERROR_SUCCESS) return;
    auto set_sz = [&](const wchar_t* name, const std::wstring& val) {
        RegSetValueExW(hk, name, 0, REG_SZ, reinterpret_cast<const BYTE*>(val.c_str()), static_cast<DWORD>((val.size() + 1) * sizeof(wchar_t)));
    };
    set_sz(L"DisplayName", L"6m changer");
    set_sz(L"DisplayVersion", version);
    set_sz(L"Publisher", L"LoLuxe");
    set_sz(L"InstallLocation", install_dir);
    set_sz(L"DisplayIcon", install_dir + L"\\6mChanger.exe,0");
    set_sz(L"UninstallString", L"\"" + uninstall_exe + L"\" --uninstall");
    DWORD no_mod = 1;
    RegSetValueExW(hk, L"NoModify", 0, REG_DWORD, reinterpret_cast<const BYTE*>(&no_mod), sizeof(no_mod));
    RegSetValueExW(hk, L"NoRepair", 0, REG_DWORD, reinterpret_cast<const BYTE*>(&no_mod), sizeof(no_mod));
    RegCloseKey(hk);
}

static void do_uninstall_and_exit(const std::wstring& install_dir) {
    wchar_t desk[MAX_PATH]{}; SHGetFolderPathW(nullptr, CSIDL_DESKTOPDIRECTORY, nullptr, 0, desk);
    wchar_t prog[MAX_PATH]{}; SHGetFolderPathW(nullptr, CSIDL_PROGRAMS, nullptr, 0, prog);
    std::error_code ec;
    fs::remove(fs::path(desk) / L"6m changer.lnk", ec);
    fs::remove(fs::path(prog) / L"6m changer.lnk", ec);
    RegDeleteKeyW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\6mChanger");

    // Self-delete install dir after process exits via detached cmd
    wchar_t tmp[MAX_PATH]{}; GetTempPathW(MAX_PATH, tmp);
    std::wstring bat = std::wstring(tmp) + L"6mChanger_uninstall.cmd";
    DWORD pid = GetCurrentProcessId();
    std::ofstream f(fs::path(bat), std::ios::binary | std::ios::trunc);
    std::string sdir = mv::utf8_from_wide(install_dir);
    f << "@echo off\r\nchcp 65001 >nul\r\n:wait\r\n"
      << "tasklist /FI \"PID eq " << pid << "\" 2>nul | find \"" << pid << "\" >nul\r\n"
      << "if not errorlevel 1 ( timeout /t 1 /nobreak >nul & goto wait )\r\n"
      << "rmdir /S /Q \"" << sdir << "\" >nul 2>&1\r\n"
      << "(goto) 2>nul & del \"%~f0\"\r\n";
    f.close();
    std::wstring cmd = L"cmd.exe /C \"" + bat + L"\"";
    std::vector<wchar_t> cb(cmd.begin(), cmd.end()); cb.push_back(L'\0');
    STARTUPINFOW si{}; si.cb = sizeof(si); si.dwFlags = STARTF_USESHOWWINDOW; si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};
    if (CreateProcessW(nullptr, cb.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW | DETACHED_PROCESS, nullptr, nullptr, &si, &pi)) {
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    }
}

struct SetupState {
    HWND hwnd = nullptr;
    HINSTANCE hinst = nullptr;
    mv::WebViewHost webview;
    std::wstring temp_dir;
    std::string install_dir = default_install_dir();
    std::string manifest_url;
    bool uninstall_mode = false;
    std::string screenshot_path;
    bool auto_install = false;
    int auto_rc = 1;

    std::atomic<bool> installing{false};
    std::atomic<bool> cancel{false};
    std::thread worker;
    std::mutex qmu;
    std::vector<std::string> pending_js;
    mv::ReleaseManifest manifest;

    ~SetupState() {
        cancel.store(true);
        if (worker.joinable()) worker.join();
    }
};

static SetupState* g_st = nullptr;

static void queue_js(const std::string& s) {
    if (!g_st || !g_st->hwnd) return;
    {
        std::lock_guard<std::mutex> lock(g_st->qmu);
        g_st->pending_js.push_back(s);
    }
    PostMessageW(g_st->hwnd, WM_POST_JS, 0, 0);
}

static bool perform_install(
    const std::string& target_dir_u8,
    const std::vector<std::string>& selected_voices,
    bool mk_desktop,
    bool mk_startmenu,
    const std::string& manifest_url,
    const std::atomic<bool>* cancel,
    std::function<void(const std::string&, const std::string&, double, double, const std::string&)> progress,
    std::string& err_out
) {
    progress("Получение списка файлов...", "Подключение к GitHub (LoLuxe/6m_changer)", 2.0, 0.0, "Манифест");
    mv::ReleaseManifest mf;
    if (!mv::fetch_release_manifest(mv::kGithubRepo, manifest_url, mf, err_out)) return false;

    std::wstring dst_dir = mv::wide_from_utf8(target_dir_u8);
    std::error_code ec;
    fs::create_directories(fs::path(dst_dir), ec);

    struct StepItem { std::string label; mv::ReleaseAsset asset; std::wstring extract_to; };
    std::vector<StepItem> items;
    if (!mf.core.url.empty()) items.push_back({"Ядро программы 6m changer", mf.core, dst_dir});
    if (!mf.base_models.url.empty()) items.push_back({"Базовые нейросети (ContentVec + FCPE + GTCRN)", mf.base_models, dst_dir + L"\\models\\base"});
    for (const auto& vid : selected_voices) {
        for (const auto& rv : mf.voices) {
            if (rv.id == vid && !rv.asset.url.empty()) {
                items.push_back({"Голос: " + rv.name, rv.asset, dst_dir + L"\\models\\voices\\" + mv::wide_from_utf8(rv.id)});
                break;
            }
        }
    }
    if (items.empty()) { err_out = "В манифесте отсутствуют файлы для установки"; return false; }

    uint64_t total_all = 0;
    for (const auto& it : items) total_all += (it.asset.size > 0 ? it.asset.size : 1);
    uint64_t done_prev = 0;

    wchar_t tmp[MAX_PATH]{}; GetTempPathW(MAX_PATH, tmp);
    std::wstring dl_dir = std::wstring(tmp) + L"6mChangerSetup_dl";
    fs::create_directories(fs::path(dl_dir), ec);

    for (size_t i = 0; i < items.size(); ++i) {
        if (cancel && cancel->load()) { err_out = "Установка отменена"; return false; }
        const auto& it = items[i];
        std::wstring zpath = dl_dir + L"\\pkg_" + std::to_wstring(i) + L".zip";

        bool ok = mv::http_download_file(it.asset.url, zpath, [&](uint64_t d, uint64_t, double bps) {
            double pct = 5.0 + 82.0 * (static_cast<double>(done_prev + d) / static_cast<double>(std::max<uint64_t>(1, total_all)));
            progress(it.label, "Загрузка компонента...", pct, bps / (1024.0 * 1024.0), "Скачивание");
        }, cancel, err_out);
        if (!ok) return false;

        if (!it.asset.sha256.empty()) {
            progress(it.label, "Проверка целостности файла...", 5.0 + 82.0 * (static_cast<double>(done_prev + it.asset.size) / static_cast<double>(std::max<uint64_t>(1, total_all))), 0.0, "SHA-256...");
            std::string hex;
            if (!mv::compute_file_sha256(zpath, hex, err_out) || hex != it.asset.sha256) {
                err_out = "Ошибка проверки SHA-256 для: " + it.label;
                return false;
            }
        }

        progress(it.label, "Распаковка...", 5.0 + 82.0 * (static_cast<double>(done_prev + it.asset.size) / static_cast<double>(std::max<uint64_t>(1, total_all))), 0.0, "Распаковка");
        if (!mv::extract_zip_to_dir(zpath, it.extract_to, err_out)) return false;
        fs::remove(fs::path(zpath), ec);
        done_prev += (it.asset.size > 0 ? it.asset.size : 1);
    }

    fs::remove_all(fs::path(dl_dir), ec);

    // Copy self as Uninstall.exe & register Windows uninstall entry
    progress("Завершение...", "Создание ярлыков и регистрация", 95.0, 0.0, "Готово");
    wchar_t self_exe[MAX_PATH]{}; GetModuleFileNameW(nullptr, self_exe, MAX_PATH);
    std::wstring uninst_exe = dst_dir + L"\\Uninstall.exe";
    fs::copy_file(fs::path(self_exe), fs::path(uninst_exe), fs::copy_options::overwrite_existing, ec);

    std::wstring app_exe = dst_dir + L"\\6mChanger.exe";
    if (mk_desktop) {
        wchar_t desk[MAX_PATH]{}; SHGetFolderPathW(nullptr, CSIDL_DESKTOPDIRECTORY, nullptr, 0, desk);
        create_shortcut(app_exe, dst_dir, std::wstring(desk) + L"\\6m changer.lnk", L"6m changer — AI Voice Changer");
    }
    if (mk_startmenu) {
        wchar_t prog[MAX_PATH]{}; SHGetFolderPathW(nullptr, CSIDL_PROGRAMS, nullptr, 0, prog);
        create_shortcut(app_exe, dst_dir, std::wstring(prog) + L"\\6m changer.lnk", L"6m changer — AI Voice Changer");
    }
    register_uninstall_key(dst_dir, uninst_exe, mv::wide_from_utf8(mf.version));
    progress("Готово!", "Установка успешно завершена", 100.0, 0.0, "SHA-256 ОК");
    return true;
}

static void handle_js(const std::string& raw) {
    if (!g_st) return;
    json j;
    try {
        j = json::parse(raw);
        if (j.is_string()) j = json::parse(j.get<std::string>());
    } catch (...) { return; }
    if (!j.is_object()) return;
    std::string type = j.value("type", "");

    if (type == "ui_ready") {
        json init{{"kind", "init"}, {"installDir", g_st->install_dir}, {"uninstallMode", g_st->uninstall_mode}};
        queue_js(init.dump());
        // Fetch live manifest sizes quietly in background
        if (!g_st->uninstall_mode && g_st->screenshot_path.empty()) {
            std::string mu = g_st->manifest_url;
            std::thread([mu]() {
                mv::ReleaseManifest mf; std::string err;
                if (mv::fetch_release_manifest(mv::kGithubRepo, mu, mf, err)) {
                    json mvj = json::array();
                    for (const auto& rv : mf.voices) {
                        mvj.push_back({{"id", rv.id}, {"name", rv.name}, {"sampleRate", rv.sample_rate}, {"sizeMb", rv.asset.size / (1024.0 * 1024.0)}});
                    }
                    double bm = (mf.core.size + mf.base_models.size) / (1024.0 * 1024.0);
                    json msg{{"kind", "init"}, {"installDir", g_st->install_dir}, {"manifestVoices", mvj}, {"baseCoreMb", bm}};
                    queue_js(msg.dump());
                }
            }).detach();
        }
        return;
    }
    if (type == "win_drag") { ReleaseCapture(); SendMessageW(g_st->hwnd, WM_NCLBUTTONDOWN, HTCAPTION, 0); return; }
    if (type == "win_min") { ShowWindow(g_st->hwnd, SW_MINIMIZE); return; }
    if (type == "win_close") { DestroyWindow(g_st->hwnd); return; }
    if (type == "open_vbcable") { ShellExecuteW(nullptr, L"open", L"https://vb-audio.com/Cable/", nullptr, nullptr, SW_SHOWNORMAL); return; }
    if (type == "browse_dir") {
        BROWSEINFOW bi{}; bi.hwndOwner = g_st->hwnd; bi.lpszTitle = L"Выберите папку установки 6m changer";
        bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
        PIDLIST_ABSOLUTE pidl = SHBrowseForFolderW(&bi);
        if (pidl) {
            wchar_t path[MAX_PATH]{};
            if (SHGetPathFromIDListW(pidl, path)) {
                g_st->install_dir = mv::utf8_from_wide(path);
                queue_js(json{{"kind", "dir"}, {"dir", g_st->install_dir}}.dump());
            }
            CoTaskMemFree(pidl);
        }
        return;
    }
    if (type == "start_install" && !g_st->installing.exchange(true)) {
        if (g_st->worker.joinable()) g_st->worker.join();
        g_st->install_dir = j.value("dir", g_st->install_dir);
        std::vector<std::string> vs;
        if (j.contains("voices") && j["voices"].is_array()) for (const auto& x : j["voices"]) vs.push_back(x.get<std::string>());
        bool desk = j.value("desktop", true), sm = j.value("startMenu", true);
        std::string dir = g_st->install_dir, mu = g_st->manifest_url;
        g_st->cancel.store(false);
        g_st->worker = std::thread([dir, vs, desk, sm, mu]() {
            std::string err;
            bool ok = perform_install(dir, vs, desk, sm, mu, &g_st->cancel,
                [](const std::string& t, const std::string& d, double pct, double mbps, const std::string& st) {
                    queue_js(json{{"kind", "progress"}, {"title", t}, {"detail", d}, {"pct", pct}, {"mbps", mbps}, {"stage", st}}.dump());
                }, err);
            g_st->installing.store(false);
            if (ok) queue_js(json{{"kind", "done"}}.dump());
            else queue_js(json{{"kind", "error"}, {"msg", err}}.dump());
        });
        return;
    }
    if (type == "cancel_install") { g_st->cancel.store(true); return; }
    if (type == "launch_app") {
        std::wstring exe = mv::wide_from_utf8(g_st->install_dir + "\\6mChanger.exe");
        ShellExecuteW(nullptr, L"open", exe.c_str(), nullptr, mv::wide_from_utf8(g_st->install_dir).c_str(), SW_SHOWNORMAL);
        DestroyWindow(g_st->hwnd);
        return;
    }
    if (type == "confirm_uninstall") {
        do_uninstall_and_exit(mv::wide_from_utf8(mv::get_exe_dir()));
        DestroyWindow(g_st->hwnd);
        return;
    }
}

static LRESULT WINAPI SetupWndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_NCCALCSIZE: if (wParam == TRUE) return 0; break;
        case WM_SIZE: if (g_st && wParam != SIZE_MINIMIZED) g_st->webview.resize_to_window(); return 0;
        case WM_POST_JS:
            if (g_st) {
                std::vector<std::string> batch;
                { std::lock_guard<std::mutex> lock(g_st->qmu); batch.swap(g_st->pending_js); }
                for (const auto& s : batch) g_st->webview.post_json(s);
            }
            return 0;
        case WM_TIMER:
            if (wParam == TIMER_SHOT && g_st) {
                KillTimer(hWnd, TIMER_SHOT);
                g_st->webview.capture_png(mv::wide_from_utf8(g_st->screenshot_path), [hWnd](bool) {
                    PostMessageW(hWnd, WM_CLOSE, 0, 0);
                });
            }
            return 0;
        case WM_DESTROY: PostQuitMessage(0); return 0;
    }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);

    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i) args.push_back(mv::utf8_from_wide(argv[i]));
    if (argv) LocalFree(argv);

    SetupState st;
    g_st = &st;
    st.hinst = hInstance;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--uninstall") st.uninstall_mode = true;
        else if (args[i] == "--screenshot" && i + 1 < args.size()) st.screenshot_path = args[++i];
        else if (args[i] == "--manifest-url" && i + 1 < args.size()) st.manifest_url = args[++i];
        else if (args[i] == "--auto-install" && i + 1 < args.size()) { st.auto_install = true; st.install_dir = args[++i]; }
    }

    // Headless automated end-to-end installer verification mode
    if (st.auto_install) {
        std::string err;
        bool ok = perform_install(st.install_dir, {"01_evelina_live"}, false, false, st.manifest_url, nullptr,
            [](const std::string&, const std::string&, double, double, const std::string&) {}, err);
        g_st = nullptr;
        CoUninitialize();
        return ok ? 0 : 2;
    }

    wchar_t tmp_buf[MAX_PATH]{}; GetTempPathW(MAX_PATH, tmp_buf);
    st.temp_dir = std::wstring(tmp_buf) + L"6mChangerSetup";
    std::wstring ui_dir = st.temp_dir + L"\\ui";

    // Extract embedded WebView2Loader.dll & setup HTML bundle so Setup.exe is 100% single-file standalone!
    extract_rcdata(hInstance, 201, st.temp_dir + L"\\WebView2Loader.dll");
    extract_rcdata(hInstance, 202, ui_dir + L"\\index.html");
    SetDllDirectoryW(st.temp_dir.c_str());

    HDC hdc = GetDC(nullptr);
    float dpi = hdc ? std::max(1.0f, static_cast<float>(GetDeviceCaps(hdc, LOGPIXELSX)) / 96.0f) : 1.0f;
    if (hdc) ReleaseDC(nullptr, hdc);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = SetupWndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = CreateSolidBrush(RGB(4, 4, 6));
    wc.hIcon = LoadIconW(hInstance, MAKEINTRESOURCEW(101));
    wc.hIconSm = wc.hIcon;
    wc.lpszClassName = L"6mChangerSetupClass";
    RegisterClassExW(&wc);

    int ww = static_cast<int>(std::round(780.0f * dpi));
    int wh = static_cast<int>(std::round(560.0f * dpi));
    RECT wa{}; SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    int px = wa.left + std::max(0, static_cast<int>((wa.right - wa.left - ww) / 2));
    int py = wa.top + std::max(0, static_cast<int>((wa.bottom - wa.top - wh) / 2));

    st.hwnd = CreateWindowExW(0, wc.lpszClassName, L"Установка 6m changer", WS_POPUP | WS_MINIMIZEBOX | WS_SYSMENU, px, py, ww, wh, nullptr, nullptr, hInstance, nullptr);
    BOOL dark = TRUE; DwmSetWindowAttribute(st.hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof(dark));
    DWORD rnd = DWMWCP_ROUND; DwmSetWindowAttribute(st.hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, &rnd, sizeof(rnd));
    MARGINS m = {1, 1, 1, 1}; DwmExtendFrameIntoClientArea(st.hwnd, &m);
    ShowWindow(st.hwnd, SW_SHOWDEFAULT);
    UpdateWindow(st.hwnd);

    std::string wverr;
    if (!st.webview.initialize(st.hwnd, st.temp_dir + L"\\WebView2", ui_dir, handle_js, [&]() {
        if (!st.screenshot_path.empty()) SetTimer(st.hwnd, TIMER_SHOT, 600, nullptr);
    }, wverr)) {
        MessageBoxW(st.hwnd, mv::wide_from_utf8(wverr).c_str(), L"Установка 6m changer", MB_ICONERROR);
        g_st = nullptr; CoUninitialize(); return 1;
    }

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    st.webview.shutdown();
    g_st = nullptr;
    UnregisterClassW(wc.lpszClassName, hInstance);
    CoUninitialize();
    return 0;
}
