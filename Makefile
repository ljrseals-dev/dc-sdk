# dc-sdk top-level Makefile
KOS_BASE ?= $(CURDIR)/kos\nELF ?= examples/engine-compat/engine-compat.elf\nDC_IP ?=\nDC_PORT ?= /dev/ttyUSB0\nDC_BAUD ?= 1500000

.PHONY: all examples engine-compat verify-tools cdi clean help \
        deploy-ip deploy-ser test-deploy \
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

clean:
	$(MAKE) -C examples/engine-compat KOS_BASE="$(KOS_BASE)" clean
	@if [ -d examples/hello ]; then $(MAKE) -C examples/hello clean; fi

help:
	@echo "make               Build Dreamcast examples and engine compatibility scaffold"
	@echo "make verify-tools  Check Dreamcast compiler and CDI packager"
	@echo "make cdi           Build and package the Dreamcast compatibility scaffold"
	@echo "make zero-host-check  Check Zero host prerequisites and submodule pin"
	@echo "make zero-build    Build the independent x86-64 Zero host project"
	@echo "make zero-test     Run Zero's QEMU/KVM verification suite"
	@echo "make zero-iso      Build Zero's optional GRUB ISO (no model bundled)"
	@echo "make deploy-ip DC_IP=<address>  Deploy and require console TEST_PASS"
	@echo "make deploy-ser DC_PORT=<device> Deploy and require console TEST_PASS"
	@echo "make test-deploy   Run offline deployment protocol tests"
	@echo "make clean         Remove Dreamcast example build artifacts"
