CXX ?= g++
CXXFLAGS ?= -O3 -march=native -mavx2 -mfma -fopenmp -fPIC -std=c++17 -Wall -Wextra
LDFLAGS ?= -shared -fopenmp

all: libnovazero.so

libnovazero.so: api.cpp board.hpp nnue.hpp search.hpp mcts.hpp
	$(CXX) $(CXXFLAGS) -DNZ_FEATS=40961 -DNZ_POLICY=1858 -o $@ api.cpp $(LDFLAGS)

clean:
	rm -f libnovazero.so
