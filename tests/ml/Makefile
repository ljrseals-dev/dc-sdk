CXX ?= c++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror -pedantic
ROOT := ../..
.PHONY: all test clean
all: test_reference
test_reference: test_reference.cpp $(ROOT)/src/ml/operators.cpp
	$(CXX) $(CXXFLAGS) -I$(ROOT)/include $^ -o $@
test: test_reference
	./test_reference
clean:
	rm -f test_reference
