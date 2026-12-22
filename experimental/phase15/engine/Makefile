CXX ?= g++
PORTABLE ?= 0
ifeq ($(PORTABLE),1)
ARCH_FLAGS ?= -mtune=generic
else
ARCH_FLAGS ?= -march=native
endif
CXXFLAGS ?= -O3 -std=c++17 $(ARCH_FLAGS) -fno-math-errno -Wall -Wextra -pthread

TARGET = nz15
SRC = uci.cpp
HEADERS = board.hpp nnue.hpp search.hpp

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

clean:
	rm -f $(TARGET)

.PHONY: all clean
