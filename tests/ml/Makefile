CXX ?= c++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror -pedantic
ROOT := ../..
ML_SOURCES := $(ROOT)/src/ml/operators.cpp $(ROOT)/src/ml/model.cpp
CONTAINER_SOURCE := $(ROOT)/src/ml/container.cpp
.PHONY: all test clean
all: test_reference test_model test_container
test_reference: test_reference.cpp $(ML_SOURCES)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test_model: test_model.cpp $(ML_SOURCES)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test_container: test_container.cpp $(CONTAINER_SOURCE)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test: all
	./test_reference
	./test_model
	./test_container
clean:
	rm -f test_reference test_model test_container
