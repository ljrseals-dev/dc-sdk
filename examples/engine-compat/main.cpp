#include "../../platform/platform.hpp"
#include <cstdio>

int main() {
    dc::platform::IPlatform* platform = dc::platform::create_platform();
    if (!platform || !platform->init()) {
        std::printf("platform initialization failed\n");
        return 1;
    }
    const dc::platform::Framebuffer framebuffer{nullptr, 640, 480, 640};
    platform->present(framebuffer);
    std::uint32_t buttons = 0;
    const bool available = platform->poll_input(buttons);
    std::printf("engine-compat scaffold: input=%s buttons=0x%08x\n",
                available ? "available" : "unavailable",
                static_cast<unsigned>(buttons));
    platform->shutdown();
    return 0;
}
