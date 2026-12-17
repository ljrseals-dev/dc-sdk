TARGET = logic-demo.elf
MAP = logic-demo.map
DEMO_MAX_GATES ?= 256
DEMO_MAX_INPUTS ?= 3
DEMO_MAX_OUTPUTS ?= 32
DEMO_MAX_WORKSPACE ?= 256
DEMO_MAX_MODEL_BYTES ?= 4096
OBJS = main.o ../../../src/ml/logic.o ../../../src/ml/logic_model.o ../../../src/ml/logic_dcm1.o
CPPFLAGS += -I../../../include -DDEMO_MAX_GATES=$(DEMO_MAX_GATES) -DDEMO_MAX_INPUTS=$(DEMO_MAX_INPUTS) -DDEMO_MAX_OUTPUTS=$(DEMO_MAX_OUTPUTS) -DDEMO_MAX_WORKSPACE=$(DEMO_MAX_WORKSPACE) -DDEMO_MAX_MODEL_BYTES=$(DEMO_MAX_MODEL_BYTES)
CFLAGS += -std=c11 -fstack-usage
include $(KOS_BASE)/Makefile.rules

.PHONY: all clean
all: $(TARGET)

model/demo_dcm1.h: model/demo.dcm1
	PYTHONPATH=../../../ python3 -m tools.logic.embed $< --output $@

main.o: model/demo_dcm1.h

$(TARGET): $(OBJS)
	kos-cc -o $@ $(OBJS) -Wl,-Map=$(MAP)

clean:
	rm -f $(TARGET) $(MAP) $(OBJS) main.su ../../../src/ml/logic.su ../../../src/ml/logic_model.su ../../../src/ml/logic_dcm1.su model/demo_dcm1.h
