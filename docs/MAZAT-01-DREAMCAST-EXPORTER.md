# MAZAT-01 Dreamcast exporter (DCA1)

This opt-in Python tool reads a CIF 1.0 manifest and its hash-matched original VRM 1.0 GLB, decodes bounded glTF vertex/index accessors, triangulates triangle lists/strips/fans, performs deterministic triangle sampling and vertex deduplication, requires right-handed Y-up Z-forward CIF coordinates, scales positions using meters_per_unit, and quantizes positions to signed 16.16 fixed point and normals/UVs to compact integer formats, and emits a versioned DCA1 binary package plus JSON report.

Run: python -m tools.mazat_export.export character.vrm character.cif.json --output character.dca

The exporter refuses a CIF/VRM hash mismatch, malformed chunk/accessor bounds, unsupported primitive modes, invalid indices, non-finite geometry, and configured RAM-budget overflow. It never executes imported scripts.

DCA1 stores positions in meters in the CIF right-handed Y-up Z-forward basis; it does not yet perform axis conversion. Unsupported skinning, skeletons, textures, materials, morph targets and animations are explicitly listed in the report.\n\nPARTIAL: texture atlas generation/PVR texture payloads, material conversion, morph baking, animation baking, skeleton remapping, and a KOS runtime loader are not implemented in this increment. They are listed in the report as unsupported where encountered. The VRM remains the preserved source of truth. The default RAM and VRAM budgets are conservative per-export policy values, not a claim about complete console memory availability.

KOS references for subsequent texture implementation: PVR supports ARGB1555, RGB565, ARGB4444, YUV422, bumpmap, and indexed 4/8-bit palette formats; texture width/height constraints and twiddling are described by the KallistiOS PVR texture API. Retail PVR RAM is 8 MiB. Do not infer that the current DCA1 mesh-only package is a complete Dreamcast runtime asset.

## DCA1 v1 binary layout

All integers are little-endian. Offsets are absolute from the beginning of the package.

- Header (16 bytes): magic `DCA1` (4 bytes), version u16 (=1), flags u16 (=0), mesh_count u32, total_file_bytes u32.
- Mesh table (80 bytes per mesh): UTF-8 name in a zero-padded 64-byte field, vertex_count u32, index_count u32, vertex_offset u32, index_offset u32.
- Vertex record (24 bytes): position x/y/z as signed 16.16 meter values (3 × i32), normal x/y/z as signed normalized 1.15 (3 × i16), UV u/v as unsigned normalized 0.16 (2 × u16).
- Index stream: triangle-list indices as u16; index_count must be divisible by three and every index must be less than vertex_count.

The exporter writes only mesh geometry in this first increment. A Dreamcast runtime reader must validate magic/version/flags, total size, table multiplication and offsets, per-mesh counts, stream bounds, triangle counts, and every index before use. No KOS runtime reader is included yet.
