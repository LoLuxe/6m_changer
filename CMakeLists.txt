cmake_minimum_required(VERSION 3.20)
project(SixMChanger LANGUAGES CXX RC)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(COMMON_INCLUDES
    src
    third_party
    third_party/miniaudio
    third_party/nlohmann
    third_party/onnxruntime/include
    third_party/webview2/include
)

set(COMMON_DEFS
    UNICODE
    _UNICODE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
    _WIN32_WINNT=0x0A00
    WINVER=0x0A00
)

set(COMMON_OPTS
    -O3
    -msse4.2
    -Wall
    -Wno-unused-parameter
    -Wno-missing-field-initializers
)

set(COMMON_LINK_OPTS
    -static
    -static-libgcc
    -static-libstdc++
)

# ===== Main Application: 6mChanger.exe =====
set(APP_SOURCES
    src/main.cpp
    src/config/app_config.cpp
    src/net/github_updater.cpp
    src/ai/ort_runtime.cpp
    src/ai/feature_index.cpp
    src/ai/gtcrn_denoiser.cpp
    src/ai/fcpe.cpp
    src/ai/rmvpe.cpp
    src/ai/contentvec.cpp
    src/ai/rvc_model.cpp
    src/ai/seed_vc_engine.cpp
    src/ai/vc_pipeline.cpp
    src/audio/fft.cpp
    src/audio/dsp.cpp
    src/audio/audio_engine.cpp
    src/ui/webview_host.cpp
    resources/app.rc
)

add_executable(6mChanger WIN32 ${APP_SOURCES})
target_include_directories(6mChanger PRIVATE ${COMMON_INCLUDES})
target_compile_definitions(6mChanger PRIVATE ${COMMON_DEFS})
target_compile_options(6mChanger PRIVATE ${COMMON_OPTS})
target_link_options(6mChanger PRIVATE ${COMMON_LINK_OPTS})
target_link_libraries(6mChanger PRIVATE
    -Wl,-Bstatic stdc++ winpthread -Wl,-Bdynamic
    dxgi dwmapi ole32 oleaut32 shlwapi uuid shell32 gdi32 user32 comdlg32 winmm avrt winhttp bcrypt
)
set_target_properties(6mChanger PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/dist"
)

# ===== Standalone Single-File Installer: 6mChanger_Setup.exe =====
set(SETUP_SOURCES
    installer/setup_main.cpp
    src/config/app_config.cpp
    src/net/github_updater.cpp
    src/ui/webview_host.cpp
    installer/setup.rc
)

add_executable(6mChanger_Setup WIN32 ${SETUP_SOURCES})
target_include_directories(6mChanger_Setup PRIVATE ${COMMON_INCLUDES})
target_compile_definitions(6mChanger_Setup PRIVATE ${COMMON_DEFS})
target_compile_options(6mChanger_Setup PRIVATE ${COMMON_OPTS})
target_link_options(6mChanger_Setup PRIVATE ${COMMON_LINK_OPTS})
target_link_libraries(6mChanger_Setup PRIVATE
    -Wl,-Bstatic stdc++ winpthread -Wl,-Bdynamic
    dwmapi ole32 oleaut32 shlwapi uuid shell32 gdi32 user32 comdlg32 winhttp bcrypt
)
set_target_properties(6mChanger_Setup PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/installer/out"
)
