#pragma once

#include <windows.h>
#include <functional>
#include <string>

namespace mv {

// Minimal pure-Win32 + dynamically loaded WebView2Loader.dll host (zero MSVC .lib required!).
// Compiles cleanly under MinGW-w64 GCC 16.2 and gives true hardware-accelerated HTML5/CSS3/SVG UI.
class WebViewHost {
public:
    WebViewHost();
    ~WebViewHost();

    WebViewHost(const WebViewHost&) = delete;
    WebViewHost& operator=(const WebViewHost&) = delete;

    using MessageCallback = std::function<void(const std::string& json_utf8)>;
    using ReadyCallback = std::function<void()>;

    bool initialize(
        HWND hwnd,
        const std::wstring& user_data_dir,
        const std::wstring& ui_dir,
        MessageCallback on_message,
        ReadyCallback on_ready,
        std::string& err_out
    );

    void resize_to_window();
    void post_json(const std::string& json_utf8);
    void capture_png(const std::wstring& out_path, std::function<void(bool)> on_done);
    bool is_ready() const { return ready_; }

    void shutdown();

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool ready_ = false;
};

} // namespace mv
