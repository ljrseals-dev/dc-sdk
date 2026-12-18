# DC-ML-12 perception

Three independent renderers expose occupancy, agent, and objective channels:

- Global view: 64x64, whole world.
- Regional view: 128x128, agent-centered tactical crop.
- Foveal view: 256x256, caller-selectable crop center and fine spatial window.

All outputs are normalized float32 arrays in [0,1]. Out-of-world crop cells are zero padded by clipping the sampled coordinate and masking invalid locations for entities. Invalid environment indices, resolutions, crop radii, and foveal centers are rejected.

The navigation policy uses compact six-feature structured observations by default. The image-like views are optional perception outputs and are not forced into the policy when compact state is sufficient. Progressive global/regional/foveal/joint curriculum scheduling remains future work.
