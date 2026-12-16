# dc-sdk top-level Makefile
KOS_BASE ?= $(CURDIR)/kos
ELF ?= examples/engine-compat/engine-compat.elf
DC_IP ?=
DC_PORT ?= /dev/ttyUSB0
DC_BAUD ?= 57600
DC_TOOL_DIR ?= $(CURDIR)/build/dcload/bin

.PHONY: all examples engine-compat hardware-smoke verify-tools cdi clean help dc-tools dc-loaders deploy-ip deploy-ser test-deploy zero-host-check zero-build zero-test zero-iso test-platform
all: examples engine-compat

examples:
	@echo "==> Building SDK examples"
	@if [ -d examples/hello ]; then $(MAKE) -C examples/hello; else echo "No examples/hello target is present; skipping."; fi

engine-compat:
	@test -f "$(KOS_BASE)/Makefile.rules" || { echo "KOS Makefile.rules not found; run ./setup.sh"; exit 1; }
	$(MAKE) -C examples/engine-compat KOS_BASE="$(KOS_BASE)"

hardware-smoke:
	@test -f "$(KOS_BASE)/Makefile.rules" || { echo "KOS Makefile.rules not found; load the configured KOS environment"; exit 1; }
	$(MAKE) -C examples/hardware-smoke KOS_BASE="$(KOS_BASE)"

verify-tools:
	@command -v sh-elf-gcc >/dev/null 2>&1 || { echo "missing: sh-elf-gcc"; exit 1; }
	@command -v mkdcdisc >/dev/null 2>&1 || { echo "missing: mkdcdisc"; exit 1; }

cdi: verify-tools engine-compat
	mkdcdisc -e examples/engine-compat/engine-compat.elf -o examples/engine-compat/engine-compat.cdi
	@test -s examples/engine-compat/engine-compat.cdi || { echo "CDI was not produced"; exit 1; }
	@echo "CDI artifact created (not emulator- or hardware-tested)."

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

dc-tools:
	DC_TOOL_DIR="$(abspath $(DC_TOOL_DIR))" bash toolchain/dcload/build-tools.sh
dc-loaders:
	@test -n "$(KOS_BASE)" || { echo "set KOS_BASE to configured KallistiOS"; exit 2; }
	KOS_BASE="$(KOS_BASE)" bash toolchain/dcload/build-loaders.sh

deploy-ip: dc-tools
	@test -n "$(DC_IP)" || { echo "set DC_IP=<Dreamcast IP>"; exit 2; }
	PATH="$(abspath $(DC_TOOL_DIR)):$$PATH" python3 test-runner/run_on_dc.py --transport ip --ip "$(DC_IP)" --elf "$(ELF)" --manifest build/artifacts/deployment-ip.json --log build/artifacts/deploy-ip.log
deploy-ser: dc-tools
	PATH="$(abspath $(DC_TOOL_DIR)):$$PATH" python3 test-runner/run_on_dc.py --transport serial --port "$(DC_PORT)" --baud "$(DC_BAUD)" --elf "$(ELF)" --manifest build/artifacts/deployment-serial.json --log build/artifacts/deploy-serial.log
test-deploy:
	python3 -m unittest discover -s test-runner -p 'test_*.py'

test-platform:
	@mkdir -p build/tests
	$(CXX) -std=c++17 -Wall -Wextra -Werror -pedantic -I. tests/platform-system-contracts.cpp -o build/tests/platform-system-contracts
	build/tests/platform-system-contracts

clean:
	$(MAKE) -C examples/engine-compat KOS_BASE="$(KOS_BASE)" clean
	$(MAKE) -C examples/hardware-smoke KOS_BASE="$(KOS_BASE)" clean
	@if [ -d examples/hello ]; then $(MAKE) -C examples/hello clean; fi

help:
	@echo "make                 Build SDK examples and engine compatibility scaffold"
	@echo "make hardware-smoke  Build the KOS SH-4 hardware smoke-test ELF"
	@echo "make verify-tools    Check Dreamcast compiler and CDI packager"
	@echo "make cdi             Build and package the engine compatibility scaffold"
	@echo "make dc-tools        Build pinned upstream PC-side dc-tool clients"
	@echo "make dc-loaders      Build and package pinned Dreamcast-side dcload loaders"
	@echo "make deploy-ip DC_IP=<address>  Deploy and require console TEST_PASS"
	@echo "make deploy-ser DC_PORT=<device> Deploy and require console TEST_PASS"
	@echo "make test-deploy     Run offline deployment protocol and manifest tests"
	@echo "make test-platform   Compile and run portable C++17 system contract tests"
	@echo "make zero-host-check Check independent Zero host prerequisites"
	@echo "make zero-build      Build the independent x86-64 Zero host project"
	@echo "make zero-test       Run Zero verification suite"
	@echo "make zero-iso        Build the optional Zero GRUB ISO"
	@echo "make clean           Remove Dreamcast example build artifacts"
