TARGET = dcml12-neural-demo.elf
MAP = dcml12-neural-demo.map
OBJS = main.o ../../../src/ml/dcml12_nav.o ../../../src/ml/dcml12_model.o ../../../src/ml/dcml12_sha256.o
CPPFLAGS += -I../../../include
CFLAGS += -std=c11 -O2 -fstack-usage -Wall -Wextra

include $(KOS_BASE)/Makefile.rules

.PHONY: all clean
all: $(TARGET)

model/navigation_dnm1.h: model/navigation.dnm1
	PYTHONPATH=../../../ python3 -m tools.dcml12.export.embed $< --output $@

main.o: model/navigation_dnm1.h

$(TARGET): $(OBJS)
	kos-cc -o $@ $(OBJS) -Wl,-Map=$(MAP)

clean:
	rm -f $(TARGET) $(MAP) $(OBJS) main.su ../../../src/ml/dcml12_nav.su ../../../src/ml/dcml12_model.su model/navigation_dnm1.h
