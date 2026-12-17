TARGET = logic-demo.elf
MAP = logic-demo.map
OBJS = main.o ../../../src/ml/logic.o ../../../src/ml/logic_model.o ../../../src/ml/logic_dcm1.o
CPPFLAGS += -I../../../include
CFLAGS += -fstack-usage
include $(KOS_BASE)/Makefile.rules

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(OBJS)
	kos-cc -o $@ $(OBJS) -Wl,-Map=$(MAP)

clean:
	rm -f $(TARGET) $(MAP) $(OBJS) main.su ../../../src/ml/logic.su ../../../src/ml/logic_model.su ../../../src/ml/logic_dcm1.su
