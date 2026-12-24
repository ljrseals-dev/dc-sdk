# DC-ML-12-R6.3 build entry point

The supported entry point for local builds and deployment CI is:

```bash
./scripts/dcml12-build.sh --full
```

The script writes timestamped stage logs under `artifacts/logs/` and a machine-readable summary to `artifacts/build-report.json`. Build products and evidence are kept under `artifacts/`.

## Individual actions

```bash
./scripts/dcml12-build.sh --help
./scripts/dcml12-build.sh --check-dependencies
./scripts/dcml12-build.sh --install-dependencies
./scripts/dcml12-build.sh --bootstrap-toolchain
./scripts/dcml12-build.sh --build-kos
./scripts/dcml12-build.sh --build-original
./scripts/dcml12-build.sh --build-neural
./scripts/dcml12-build.sh --test
./scripts/dcml12-build.sh --sanitize
./scripts/dcml12-build.sh --evaluate
./scripts/dcml12-build.sh --emulate
./scripts/dcml12-build.sh --package
```

Parallelism and offline operation:

```bash
./scripts/dcml12-build.sh --full --jobs 4
./scripts/dcml12-build.sh --full --offline
./scripts/dcml12-build.sh --full --skip-emulator
./scripts/dcml12-build.sh --full --keep-going
```

Offline mode does not bootstrap or download Flycast. A missing offline prerequisite is a blocking result; it is not treated as a successful stage. `--skip-emulator` records emulator acceptance as NOT RUN.

## Host packages

On Ubuntu/Debian, install the build dependencies with:

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake python3 perl autoconf automake libtool-bin bison flex texinfo pkg-config libgmp-dev libmpfr-dev libmpc-dev zlib1g-dev libpng-dev xvfb xauth imagemagick
python3 -m pip install "numpy==2.2.6"
```

On AlmaLinux/Rocky Linux EL9/EL10:

```bash
sudo dnf install -y git make gcc gcc-c++ python3 perl autoconf automake libtool bison flex texinfo pkgconf-pkg-config gmp-devel mpfr-devel libmpc-devel zlib-devel libpng-devel xorg-x11-server-Xvfb xauth
python3 -m pip install "numpy==2.2.6"
```

The installer action asks for explicit confirmation before using sudo. It refuses package installation in offline mode.

## Pinned target inputs

- KallistiOS gitlink: `b98aac9e9c4feccf896642d0986ff2d0e9e3d13a`
- SH-4 target: `sh-elf`
- Stable toolchain profile: GCC 13.2.0, Binutils 2.43, Newlib 4.3.0.20230120
- DNM1 SHA-256: `13f4516ea350fb8bdba290fd867f286d61ca0a62441f33753b8a07f7295a0b8d`
- Flycast v2.7 SHA-256: `5b9f8a636a6acb8446bc78fe96650d8cb8233ac9f8ce69665dab3f39a1cbaae1`

The original trained DNM1 was recovered from the successful R6.1 deployment artifact (workflow run `50272189047`, artifact `dc-ml-12-trained-dnm1-package`) and committed with its original training report, export metadata, C11 navigation result, and checksum provenance. R6.3 copies this exact 1,588-byte file into the build artifacts, independently recalculates SHA-256 and CRC32, and embeds it for the Dreamcast target. It does not retrain, replace, or regenerate the trained weights. A digest mismatch stops the build.

## Evidence boundaries

Host tests and host sanitizers are not SH-4 evidence. A verified SH-4 object is not an application ELF. A linked ELF is not emulator acceptance. Flycast acceptance is not physical Dreamcast acceptance. Physical hardware remains BLOCKED until a real console run with captured serial evidence is completed.

The orchestrator is under active milestone verification. Until its CI run and genuine emulator evidence complete, outputs must be described as WRITTEN, NOT RUN, BLOCKED, or NOT RUN as applicable; do not infer acceptance from source inspection.
