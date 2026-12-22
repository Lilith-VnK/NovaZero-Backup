CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -fno-math-errno -Wall -Wextra -pthread

TARGET = nz12
SRC = uci.cpp
HEADERS = board.hpp nnue.hpp search.hpp

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

clean:
	rm -f $(TARGET)

.PHONY: all clean
