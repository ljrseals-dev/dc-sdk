CXX ?= c++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror -pedantic
ROOT := ../..
ML_SOURCES := $(ROOT)/src/ml/operators.cpp $(ROOT)/src/ml/model.cpp $(ROOT)/src/ml/checkpoint.cpp $(ROOT)/src/ml/inference.cpp $(ROOT)/src/ml/aetherion.cpp
CONTAINER_SOURCE := $(ROOT)/src/ml/container.cpp
.PHONY: all test benchmark clean
all: test_reference test_model test_container test_checkpoint test_inference test_architecture
test_architecture: test_architecture.cpp $(ML_SOURCES) $(CONTAINER_SOURCE)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test_reference: test_reference.cpp $(ML_SOURCES) $(CONTAINER_SOURCE)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test_model: test_model.cpp $(ML_SOURCES) $(CONTAINER_SOURCE)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test_container: test_container.cpp $(CONTAINER_SOURCE)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test_checkpoint: test_checkpoint.cpp $(ML_SOURCES) $(CONTAINER_SOURCE)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test_inference: test_inference.cpp $(ML_SOURCES) $(CONTAINER_SOURCE)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
benchmark_inference: benchmark_inference.cpp $(ML_SOURCES) $(CONTAINER_SOURCE)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
benchmark: benchmark_inference
	./benchmark_inference
test: all
	./test_reference
	./test_model
	./test_container
	./test_checkpoint
	./test_inference
	./test_architecture
clean:
	rm -f test_reference test_model test_container test_checkpoint test_inference test_architecture benchmark_inference
