#pragma once
#include <windows.h>
#include <atomic>

inline DWORD ReadArtifactSetting(const wchar_t* name, DWORD fallback, DWORD maximum) {
    DWORD value = fallback, size = sizeof(value);
    if (RegGetValueW(HKEY_CURRENT_USER, L"SOFTWARE\\HopperRender", name, RRF_RT_REG_DWORD, nullptr, &value, &size) != ERROR_SUCCESS || value > maximum)
        return fallback;
    return value;
}
inline std::atomic<int>& ArtifactMaskLevel() {
    static std::atomic<int> value{static_cast<int>(ReadArtifactSetting(L"ArtifactMaskLevel", 2, 4))};
    return value;
}
inline std::atomic<int>& ArtifactEdgeProtection() {
    static std::atomic<int> value{static_cast<int>(ReadArtifactSetting(L"ArtifactEdgeProtection", 1, 1))};
    return value;
}

inline std::atomic<int>& SubpixelEnabled() {
    static std::atomic<int> value{static_cast<int>(ReadArtifactSetting(L"SubpixelEnabled", 0, 1))};
    return value;
}
inline std::atomic<int>& ImageSharpness() {
    static std::atomic<int> value{static_cast<int>(ReadArtifactSetting(L"ImageSharpness", 0, 3))};
    return value;
}

inline std::atomic<int>& ComparisonMode() {
    static std::atomic<int> value{0}; // Diagnostic mode is not persisted.
    return value;
}

inline std::atomic<int>& EdgeAwareFlow() {
    static std::atomic<int> value{static_cast<int>(ReadArtifactSetting(L"EdgeAwareFlow", 0, 1))};
    return value;
}
