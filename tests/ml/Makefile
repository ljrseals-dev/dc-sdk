CXX ?= c++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror -pedantic
ROOT := ../..
ML_SOURCES := $(ROOT)/src/ml/operators.cpp $(ROOT)/src/ml/model.cpp $(ROOT)/src/ml/quantized.cpp
.PHONY: all test clean
all: test_reference test_model test_quantized test_memory
test_reference: test_reference.cpp $(ML_SOURCES)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test_model: test_model.cpp $(ML_SOURCES)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test_quantized: test_quantized.cpp $(ROOT)/src/ml/quantized.cpp
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test_memory: test_memory.cpp $(ROOT)/src/ml/memory.cpp
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test: all
	./test_reference
	./test_model
	./test_quantized
	./test_memory
clean:
	rm -f test_reference test_model test_quantized test_memory
