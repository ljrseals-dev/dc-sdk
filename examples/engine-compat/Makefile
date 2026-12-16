TARGET = engine-compat.elf
OBJS = main.o ../../platform/dc_backend.o
KOS_CPPFLAGS += -I../../platform
include $(KOS_BASE)/Makefile.rules

.PHONY: all clean
all: $(TARGET)

clean:
	rm -f $(TARGET) $(OBJS)
