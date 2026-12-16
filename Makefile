# dc-sdk top-level Makefile
KOS_BASE ?= $(CURDIR)/kos
ELF ?= examples/engine-compat/engine-compat.elf
DC_IP ?=
DC_PORT ?= /dev/ttyUSB0
# Upstream dcload-serial documents 57600 as the standard interoperable rate.
# Increase only after confirming the adapter supports the SH-4 generated baud.
DC_BAUD ?= 57600
DC_TOOL_DIR ?= $(CURDIR)/build/dcload/bin

.PHONY: all examples engine-compat verify-tools cdi clean help \
        dc-tools deploy-ip deploy-ser test-deploy \
        zero-host-check zero-build zero-test zero-iso

all: examples engine-compat

examples:
	@echo "==> Building SDK examples"
	@if [ -d examples/hello ]; then $(MAKE) -C examples/hello; \
	else echo "No examples/hello target is present; skipping."; fi

engine-compat:
	@test -f "$(KOS_BASE)/Makefile.rules" || { echo "KOS Makefile.rules not found; run ./setup.sh"; exit 1; }
	$(MAKE) -C examples/engine-compat KOS_BASE="$(KOS_BASE)"

verify-tools:
	@command -v sh-elf-gcc >/dev/null 2>&1 || { echo "missing: sh-elf-gcc"; exit 1; }
	@command -v mkdcdisc >/dev/null 2>&1 || { echo "missing: mkdcdisc"; exit 1; }

cdi: verify-tools engine-compat
	mkdcdisc -e examples/engine-compat/engine-compat.elf -o examples/engine-compat/engine-compat.cdi
	@test -s examples/engine-compat/engine-compat.cdi || { echo "CDI was not produced"; exit 1; }
	@echo "CDI artifact created (not emulator- or hardware-tested)."

# Zero is an independent x86-64 host project. These targets are opt-in and
# deliberately excluded from all, cdi, and the SH-4 toolchain.
zero-host-check:
	@bash toolchain/zero-host/check.sh

zero-build: zero-host-check
	$(MAKE) -C zero

zero-test:
	@bash toolchain/zero-host/check.sh --test
	$(MAKE) -C zero test

zero-iso:
	@bash toolchain/zero-host/check.sh --iso
	$(MAKE) -C zero iso

# Build the official upstream host clients into this checkout; never sudo-install.
dc-tools:
	DC_TOOL_DIR="$(abspath $(DC_TOOL_DIR))" bash toolchain/dcload/build-tools.sh

# A completed dc-tool command is not a test pass: the console must emit
# exactly one TEST_PASS or TEST_FAIL result line.
deploy-ip: dc-tools
	@test -n "$(DC_IP)" || { echo "set DC_IP=<Dreamcast IP>"; exit 2; }
	PATH="$(abspath $(DC_TOOL_DIR)):$$PATH" python3 test-runner/run_on_dc.py --transport ip --ip "$(DC_IP)" --elf "$(ELF)" \
		--manifest build/artifacts/deployment-ip.json --log build/artifacts/deploy-ip.log

deploy-ser: dc-tools
	PATH="$(abspath $(DC_TOOL_DIR)):$$PATH" python3 test-runner/run_on_dc.py --transport serial --port "$(DC_PORT)" --baud "$(DC_BAUD)" --elf "$(ELF)" \
		--manifest build/artifacts/deployment-serial.json --log build/artifacts/deploy-serial.log

test-deploy:
	python3 -m unittest discover -s test-runner -p 'test_*.py'

clean:
	$(MAKE) -C examples/engine-compat KOS_BASE="$(KOS_BASE)" clean
	@if [ -d examples/hello ]; then $(MAKE) -C examples/hello clean; fi

help:
	@echo "make               Build SDK examples and engine compatibility scaffold"
	@echo "make verify-tools  Check Dreamcast compiler and CDI packager"
	@echo "make cdi           Build and package the Dreamcast compatibility scaffold"
	@echo "make dc-tools      Build pinned upstream dc-tool-ip and dc-tool-ser"
	@echo "make deploy-ip DC_IP=<address>  Build tools, deploy and require console TEST_PASS"
	@echo "make deploy-ser DC_PORT=<device> Build tools, deploy and require console TEST_PASS"
	@echo "make test-deploy   Run offline deployment protocol tests"
	@echo "make zero-host-check  Check Zero host prerequisites and submodule pin"
	@echo "make zero-build    Build the independent x86-64 Zero host project"
	@echo "make zero-test     Run Zero's QEMU/KVM verification suite"
	@echo "make zero-iso      Build Zero's optional GRUB ISO (no model bundled)"
	@echo "make clean         Remove Dreamcast example build artifacts"
