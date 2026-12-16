# dc-sdk top-level Makefile
KOS_BASE ?= $(CURDIR)/kos

.PHONY: all examples engine-compat verify-tools cdi clean help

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

clean:
	$(MAKE) -C examples/engine-compat KOS_BASE="$(KOS_BASE)" clean
	@if [ -d examples/hello ]; then $(MAKE) -C examples/hello clean; fi

help:
	@echo "make             Build available examples and the engine compatibility scaffold"
	@echo "make verify-tools Check required compiler and CDI packager"
	@echo "make cdi         Build the scaffold and package a CDI"
	@echo "make clean       Remove generated example artifacts"
