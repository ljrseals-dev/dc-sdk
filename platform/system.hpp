#pragma once
#include <cstddef>
#include <cstdint>
namespace dc::system {
enum class Status : std::uint8_t { ok, unavailable, invalid_argument, not_initialized, io_error };
enum class PixelFormat : std::uint8_t { xrgb8888 };
struct VideoMode { std::uint16_t width; std::uint16_t height; std::size_t stride_pixels; PixelFormat format; };
struct VideoFrame { const std::uint32_t* pixels; VideoMode mode; };
struct AudioFormat { std::uint32_t sample_rate; std::uint8_t channels; std::uint16_t frames_per_buffer; };
struct AudioBuffer { const std::int16_t* interleaved_samples; std::size_t frames; AudioFormat format; };
struct InputSnapshot {
    std::uint32_t buttons;
    std::int8_t left_x, left_y, right_x, right_y;
    std::uint8_t left_trigger, right_trigger;
    std::uint64_t sampled_at_us;
};
constexpr bool valid(const VideoMode& m) noexcept {
    return m.width != 0 && m.height != 0 && m.stride_pixels >= m.width;
}
constexpr bool valid(const VideoFrame& f) noexcept {
    return f.pixels != nullptr && valid(f.mode);
}
constexpr bool valid(const AudioFormat& f) noexcept {
    return f.sample_rate != 0 && (f.channels == 1 || f.channels == 2) && f.frames_per_buffer != 0;
}
constexpr bool valid(const AudioBuffer& b) noexcept {
    return b.interleaved_samples != nullptr && b.frames != 0 && valid(b.format);
}
class IClock {
public:
    virtual ~IClock() = default;
    // Must be monotonic for the lifetime of the process.
    virtual std::uint64_t now_us() const noexcept = 0;
};
class IVideo {
public:
    virtual ~IVideo() = default;
    virtual Status initialize(const VideoMode& mode) = 0;
    virtual Status present(const VideoFrame& frame) = 0;
    virtual void shutdown() noexcept = 0;
};
class IAudio {
public:
    virtual ~IAudio() = default;
    virtual Status initialize(const AudioFormat& format) = 0;
    // The implementation consumes or copies samples before returning.
    virtual Status submit(const AudioBuffer& buffer) = 0;
    virtual void shutdown() noexcept = 0;
};
class IInput {
public:
    virtual ~IInput() = default;
    virtual Status initialize() = 0;
    virtual Status poll(InputSnapshot& snapshot) = 0;
    virtual void shutdown() noexcept = 0;
};
struct SystemDevices { IClock* clock; IVideo* video; IAudio* audio; IInput* input; };
} // namespace dc::system
