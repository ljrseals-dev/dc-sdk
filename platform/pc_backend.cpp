#include "platform.hpp"

namespace dc::platform {

class PcPlatform final : public IPlatform {
public:
    bool init() override { return true; }
    void shutdown() override {}
    void present(const Framebuffer&) override {}
    bool poll_input(std::uint32_t& buttons) override {
        buttons = 0;
        return true;
    }
    bool audio_write(const std::int16_t*, std::size_t) override {
        return false;
    }
};

IPlatform* create_platform() {
    static PcPlatform platform;
    return &platform;
}

} // namespace dc::platform
