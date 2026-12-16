#pragma once
#include <cstddef>
#include <cstdint>

// Stable C++17 boundary between shared engine code and platform backends.
// No KOS headers or desktop-only types cross this interface.
namespace dc::platform {

struct Framebuffer {
    const std::uint32_t* pixels;
    std::uint16_t width;
    std::uint16_t height;
    std::size_t stride_pixels;
};

class IPlatform {
public:
    virtual ~IPlatform() = default;
    virtual bool init() = 0;
    virtual void shutdown() = 0;
    virtual void present(const Framebuffer& framebuffer) = 0;
    virtual bool poll_input(std::uint32_t& buttons) = 0;
    virtual bool audio_write(const std::int16_t* pcm, std::size_t frames) = 0;
};

IPlatform* create_platform();

} // namespace dc::platform
