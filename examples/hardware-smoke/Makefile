TARGET = hardware-smoke.elf
OBJS = main.o

include $(KOS_BASE)/Makefile.rules

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(OBJS)
	kos-cc -o $@ $(OBJS)

clean:
	rm -f $(TARGET) $(OBJS)
