#include "ui/webview_host.h"
#include "config/app_config.h"

#include <objbase.h>
#include <shlobj.h>
#include <shlwapi.h>
#include <atomic>
#include <cstring>

// MinGW SAL compatibility shims before WebView2.h
#ifndef __in
#define __in
#endif
#ifndef _In_
#define _In_
#endif
#ifndef _In_opt_
#define _In_opt_
#endif
#ifndef _Out_
#define _Out_
#endif
#ifndef _Outptr_
#define _Outptr_
#endif
#ifndef _COM_Outptr_
#define _COM_Outptr_
#endif
#ifndef __RPC__in
#define __RPC__in
#endif
#ifndef __RPC__out
#define __RPC__out
#endif
#ifndef __RPC__deref_out_opt
#define __RPC__deref_out_opt
#endif

#include "WebView2.h"

namespace mv {

// Minimal IID definitions (avoids linking WebView2LoaderStatic.lib)
static constexpr IID kIID_ICoreWebView2Controller2 = {
    0xc979903e, 0xd4ca, 0x4228, {0x92, 0xeb, 0x47, 0xee, 0x3f, 0xa9, 0x6e, 0xab}
};
static constexpr IID kIID_ICoreWebView2_3 = {
    0xa0d6df20, 0x3b92, 0x416d, {0xaa, 0x0c, 0x43, 0x7a, 0x9c, 0x72, 0x78, 0x57}
};
static constexpr IID kIID_ICoreWebView2Settings3 = {
    0xfdb5ab74, 0xaf33, 0x4854, {0x84, 0xf0, 0x0a, 0x63, 0x1d, 0xeb, 0x5e, 0xba}
};

using FnCreateEnv = HRESULT(STDAPICALLTYPE*)(
    PCWSTR browserExecutableFolder,
    PCWSTR userDataFolder,
    ICoreWebView2EnvironmentOptions* environmentOptions,
    ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler* environmentCreatedHandler
);

// Lightweight COM handler templates (no WRL needed on MinGW!)
template <typename Interface, typename Arg1, typename Arg2, typename Fn>
class TwoArgHandler final : public Interface {
public:
    explicit TwoArgHandler(Fn fn) : fn_(std::move(fn)) {}
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = --refs_;
        if (r == 0) delete this;
        return r;
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == IID_IUnknown) { *ppv = static_cast<Interface*>(this); AddRef(); return S_OK; }
        *ppv = static_cast<Interface*>(this); AddRef(); return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Invoke(Arg1 a, Arg2 b) override { return fn_(a, b); }

private:
    std::atomic<ULONG> refs_{1};
    Fn fn_;
};

struct WebViewHost::Impl {
    HWND hwnd = nullptr;
    HMODULE loader_mod = nullptr;
    ICoreWebView2Environment* env = nullptr;
    ICoreWebView2Controller* controller = nullptr;
    ICoreWebView2* webview = nullptr;
    EventRegistrationToken msg_token{};
    bool has_msg_token = false;
    MessageCallback on_message;
    ReadyCallback on_ready;
    std::wstring ui_dir;
};

WebViewHost::WebViewHost() : impl_(new Impl()) {}

WebViewHost::~WebViewHost() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

void WebViewHost::shutdown() {
    ready_ = false;
    if (!impl_) return;
    if (impl_->webview && impl_->has_msg_token) {
        impl_->webview->remove_WebMessageReceived(impl_->msg_token);
        impl_->has_msg_token = false;
    }
    if (impl_->controller) {
        impl_->controller->Close();
        impl_->controller->Release();
        impl_->controller = nullptr;
    }
    if (impl_->webview) {
        impl_->webview->Release();
        impl_->webview = nullptr;
    }
    if (impl_->env) {
        impl_->env->Release();
        impl_->env = nullptr;
    }
    if (impl_->loader_mod) {
        FreeLibrary(impl_->loader_mod);
        impl_->loader_mod = nullptr;
    }
}

void WebViewHost::resize_to_window() {
    if (!impl_ || !impl_->controller || !impl_->hwnd) return;
    RECT rc{};
    GetClientRect(impl_->hwnd, &rc);
    impl_->controller->put_Bounds(rc);
}

void WebViewHost::post_json(const std::string& json_utf8) {
    if (!ready_ || !impl_ || !impl_->webview) return;
    std::wstring w = wide_from_utf8(json_utf8);
    impl_->webview->PostWebMessageAsJson(w.c_str());
}

void WebViewHost::capture_png(const std::wstring& out_path, std::function<void(bool)> on_done) {
    if (!ready_ || !impl_ || !impl_->webview) {
        if (on_done) on_done(false);
        return;
    }
    IStream* stream = nullptr;
    if (FAILED(SHCreateStreamOnFileEx(out_path.c_str(), STGM_WRITE | STGM_CREATE | STGM_SHARE_EXCLUSIVE, FILE_ATTRIBUTE_NORMAL, TRUE, nullptr, &stream)) || !stream) {
        if (on_done) on_done(false);
        return;
    }
    // Proper 1-arg COM handler for ICoreWebView2CapturePreviewCompletedHandler
    class CapHandler final : public ICoreWebView2CapturePreviewCompletedHandler {
    public:
        CapHandler(IStream* s, std::function<void(bool)> cb) : stream_(s), cb_(std::move(cb)) {}
        ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
        ULONG STDMETHODCALLTYPE Release() override { ULONG r = --refs_; if (r == 0) delete this; return r; }
        HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** ppv) override {
            if (!ppv) return E_POINTER; *ppv = static_cast<ICoreWebView2CapturePreviewCompletedHandler*>(this); AddRef(); return S_OK;
        }
        HRESULT STDMETHODCALLTYPE Invoke(HRESULT hr) override {
            if (stream_) { stream_->Commit(STGC_DEFAULT); stream_->Release(); stream_ = nullptr; }
            if (cb_) cb_(SUCCEEDED(hr));
            return S_OK;
        }
    private:
        std::atomic<ULONG> refs_{1};
        IStream* stream_;
        std::function<void(bool)> cb_;
    };

    auto* ch = new CapHandler(stream, std::move(on_done));
    HRESULT hr = impl_->webview->CapturePreview(COREWEBVIEW2_CAPTURE_PREVIEW_IMAGE_FORMAT_PNG, stream, ch);
    ch->Release();
    if (FAILED(hr)) {
        stream->Release();
    }
}

bool WebViewHost::initialize(
    HWND hwnd,
    const std::wstring& user_data_dir,
    const std::wstring& ui_dir,
    MessageCallback on_message,
    ReadyCallback on_ready,
    std::string& err_out
) {
    impl_->hwnd = hwnd;
    impl_->ui_dir = ui_dir;
    impl_->on_message = std::move(on_message);
    impl_->on_ready = std::move(on_ready);

    std::wstring exe_dir = wide_from_utf8(get_exe_dir());
    std::wstring loader_path = exe_dir + L"\\WebView2Loader.dll";
    impl_->loader_mod = LoadLibraryW(loader_path.c_str());
    if (!impl_->loader_mod) {
        impl_->loader_mod = LoadLibraryW(L"WebView2Loader.dll");
    }
    if (!impl_->loader_mod) {
        err_out = "Не удалось загрузить WebView2Loader.dll";
        return false;
    }

    auto create_env = reinterpret_cast<FnCreateEnv>(
        GetProcAddress(impl_->loader_mod, "CreateCoreWebView2EnvironmentWithOptions")
    );
    if (!create_env) {
        err_out = "В WebView2Loader.dll не найден CreateCoreWebView2EnvironmentWithOptions";
        return false;
    }

    auto* env_handler = new TwoArgHandler<
        ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler,
        HRESULT,
        ICoreWebView2Environment*,
        std::function<HRESULT(HRESULT, ICoreWebView2Environment*)>
    >([this](HRESULT hr, ICoreWebView2Environment* env) -> HRESULT {
        if (FAILED(hr) || !env) return hr;
        impl_->env = env;
        env->AddRef();

        auto* ctrl_handler = new TwoArgHandler<
            ICoreWebView2CreateCoreWebView2ControllerCompletedHandler,
            HRESULT,
            ICoreWebView2Controller*,
            std::function<HRESULT(HRESULT, ICoreWebView2Controller*)>
        >([this](HRESULT chr, ICoreWebView2Controller* ctrl) -> HRESULT {
            if (FAILED(chr) || !ctrl) return chr;
            impl_->controller = ctrl;
            ctrl->AddRef();

            // Set pure dark monochrome background (#09090B) BEFORE navigation -> zero white flash!
            ICoreWebView2Controller2* ctrl2 = nullptr;
            if (SUCCEEDED(ctrl->QueryInterface(kIID_ICoreWebView2Controller2, reinterpret_cast<void**>(&ctrl2))) && ctrl2) {
                COREWEBVIEW2_COLOR bg{255, 9, 9, 11};
                ctrl2->put_DefaultBackgroundColor(bg);
                ctrl2->Release();
            }

            ctrl->get_CoreWebView2(&impl_->webview);
            if (!impl_->webview) return E_FAIL;

            // Lock down browser chrome so it behaves 100% like a native desktop app
            ICoreWebView2Settings* settings = nullptr;
            if (SUCCEEDED(impl_->webview->get_Settings(&settings)) && settings) {
                settings->put_AreDefaultContextMenusEnabled(FALSE);
                settings->put_AreDevToolsEnabled(FALSE);
                settings->put_IsStatusBarEnabled(FALSE);
                settings->put_IsZoomControlEnabled(FALSE);
                settings->put_IsScriptEnabled(TRUE);
                settings->put_IsWebMessageEnabled(TRUE);
                ICoreWebView2Settings3* s3 = nullptr;
                if (SUCCEEDED(settings->QueryInterface(kIID_ICoreWebView2Settings3, reinterpret_cast<void**>(&s3))) && s3) {
                    s3->put_AreBrowserAcceleratorKeysEnabled(FALSE);
                    s3->Release();
                }
                settings->Release();
            }

            // Virtual host mapping for clean local assets
            ICoreWebView2_3* wv3 = nullptr;
            if (SUCCEEDED(impl_->webview->QueryInterface(kIID_ICoreWebView2_3, reinterpret_cast<void**>(&wv3))) && wv3) {
                wv3->SetVirtualHostNameToFolderMapping(
                    L"app.local",
                    impl_->ui_dir.c_str(),
                    COREWEBVIEW2_HOST_RESOURCE_ACCESS_KIND_ALLOW
                );
                wv3->Release();
            }

            // Subscribe JS -> C++ JSON messages
            auto* msg_handler = new TwoArgHandler<
                ICoreWebView2WebMessageReceivedEventHandler,
                ICoreWebView2*,
                ICoreWebView2WebMessageReceivedEventArgs*,
                std::function<HRESULT(ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs*)>
            >([this](ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs* args) -> HRESULT {
                LPWSTR raw = nullptr;
                if (SUCCEEDED(args->get_WebMessageAsJson(&raw)) && raw) {
                    std::string s = utf8_from_wide(raw);
                    CoTaskMemFree(raw);
                    if (impl_->on_message) impl_->on_message(s);
                }
                return S_OK;
            });
            impl_->webview->add_WebMessageReceived(msg_handler, &impl_->msg_token);
            impl_->has_msg_token = true;
            msg_handler->Release();

            auto* nav_handler = new TwoArgHandler<
                ICoreWebView2NavigationCompletedEventHandler,
                ICoreWebView2*,
                ICoreWebView2NavigationCompletedEventArgs*,
                std::function<HRESULT(ICoreWebView2*, ICoreWebView2NavigationCompletedEventArgs*)>
            >([this](ICoreWebView2*, ICoreWebView2NavigationCompletedEventArgs* args) -> HRESULT {
                BOOL ok = FALSE;
                args->get_IsSuccess(&ok);
                if (ok && impl_->on_ready) impl_->on_ready();
                return S_OK;
            });
            EventRegistrationToken nav_tok{};
            impl_->webview->add_NavigationCompleted(nav_handler, &nav_tok);
            nav_handler->Release();

            resize_to_window();
            ctrl->put_IsVisible(TRUE);
            impl_->webview->Navigate(L"https://app.local/index.html");

            ready_ = true;
            return S_OK;
        });

        HRESULT r = env->CreateCoreWebView2Controller(impl_->hwnd, ctrl_handler);
        ctrl_handler->Release();
        return r;
    });

    HRESULT hr = create_env(nullptr, user_data_dir.c_str(), nullptr, env_handler);
    env_handler->Release();
    if (FAILED(hr)) {
        err_out = "Не удалось запустить WebView2 (код " + std::to_string(static_cast<unsigned long>(hr)) + ")";
        return false;
    }
    return true;
}

} // namespace mv
