#include "platform.hpp"
#include <kos.h>
#include <dc/maple.h>
#include <dc/maple/controller.h>
#include <dc/pvr.h>

namespace dc::platform {

class DcPlatform final : public IPlatform {
public:
    bool init() override {
        return pvr_init_defaults() == 0;
    }

    void shutdown() override {
        (void)pvr_shutdown();
    }

    // Milestone 1 placeholder: this synchronizes PVR but does not yet
    // translate Framebuffer pixels into PowerVR primitives/textures.
    void present(const Framebuffer&) override {
        pvr_wait_ready();
        pvr_scene_begin();
        pvr_scene_finish();
        pvr_wait_ready();
    }

    bool poll_input(std::uint32_t& buttons) override {
        maple_device_t* device = maple_enum_type(0, MAPLE_FUNC_CONTROLLER);
        if (!device)
            return false;
        const auto* state =
            static_cast<const cont_state_t*>(maple_dev_status(device));
        if (!state)
            return false;
        buttons = state->buttons;
        return true;
    }

    // AICA PCM streaming is not implemented in Milestone 1.
    bool audio_write(const std::int16_t*, std::size_t) override {
        return false;
    }
};

IPlatform* create_platform() {
    static DcPlatform platform;
    return &platform;
}

} // namespace dc::platform
