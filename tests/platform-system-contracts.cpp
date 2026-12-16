#include "platform/system.hpp"
#include <cassert>
#include <cstdint>
#include <type_traits>
namespace {
class FakeClock final : public dc::system::IClock {
public: std::uint64_t now_us() const noexcept override { return 42; }
};
class FakeVideo final : public dc::system::IVideo {
public:
    dc::system::Status initialize(const dc::system::VideoMode& m) override {
        return dc::system::valid(m) ? dc::system::Status::ok : dc::system::Status::invalid_argument;
    }
    dc::system::Status present(const dc::system::VideoFrame& f) override {
        return dc::system::valid(f) ? dc::system::Status::ok : dc::system::Status::invalid_argument;
    }
    void shutdown() noexcept override {}
};
class FakeAudio final : public dc::system::IAudio {
public:
    dc::system::Status initialize(const dc::system::AudioFormat& f) override {
        return dc::system::valid(f) ? dc::system::Status::ok : dc::system::Status::invalid_argument;
    }
    dc::system::Status submit(const dc::system::AudioBuffer& b) override {
        return dc::system::valid(b) ? dc::system::Status::ok : dc::system::Status::invalid_argument;
    }
    void shutdown() noexcept override {}
};
class FakeInput final : public dc::system::IInput {
public:
    dc::system::Status initialize() override { return dc::system::Status::ok; }
    dc::system::Status poll(dc::system::InputSnapshot& s) override {
        s = {}; s.sampled_at_us = 42; return dc::system::Status::ok;
    }
    void shutdown() noexcept override {}
};
static_assert(std::is_abstract<dc::system::IVideo>::value, "video must be a backend contract");
static_assert(std::is_abstract<dc::system::IAudio>::value, "audio must be a backend contract");
static_assert(std::is_abstract<dc::system::IInput>::value, "input must be a backend contract");
static_assert(std::is_abstract<dc::system::IClock>::value, "clock must be a backend contract");
}
int main() {
    using namespace dc::system;
    const VideoMode mode{640, 480, 640, PixelFormat::xrgb8888};
    assert(valid(mode));
    assert(!valid(VideoMode{0, 480, 640, PixelFormat::xrgb8888}));
    assert(!valid(VideoMode{640, 480, 639, PixelFormat::xrgb8888}));
    std::uint32_t pixels[4] = {};
    const VideoFrame frame{pixels, VideoMode{2, 2, 2, PixelFormat::xrgb8888}};
    assert(valid(frame));
    assert(!valid(VideoFrame{nullptr, frame.mode}));
    const AudioFormat format{44100, 2, 512};
    assert(valid(format));
    assert(!valid(AudioFormat{44100, 3, 512}));
    std::int16_t samples[8] = {};
    assert(valid(AudioBuffer{samples, 4, format}));
    assert(!valid(AudioBuffer{nullptr, 4, format}));
    assert(!valid(AudioBuffer{samples, 0, format}));
    FakeClock clock; FakeVideo video; FakeAudio audio; FakeInput input;
    assert(clock.now_us() == 42);
    assert(video.initialize(mode) == Status::ok);
    assert(video.present(frame) == Status::ok);
    assert(audio.initialize(format) == Status::ok);
    assert(audio.submit(AudioBuffer{samples, 4, format}) == Status::ok);
    InputSnapshot snapshot{};
    assert(input.initialize() == Status::ok);
    assert(input.poll(snapshot) == Status::ok);
    assert(snapshot.sampled_at_us == 42);
    input.shutdown(); audio.shutdown(); video.shutdown();
}
