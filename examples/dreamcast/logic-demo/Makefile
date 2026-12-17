TARGET = logic-demo.elf
OBJS = main.o ../../../src/ml/logic.o ../../../src/ml/logic_model.o ../../../src/ml/logic_dcm1.o
KOS_CFLAGS += -I../../../include
include $(KOS_BASE)/Makefile.rules

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(OBJS)
	kos-cc -o $@ $(OBJS)

clean:
	rm -f $(TARGET) $(OBJS)
