CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic
OMPFLAGS ?= -fopenmp

SRC := dem_solver.cpp
TARGET := dem_solver

.PHONY: all clean serial free-fall constant-velocity bounce dt-sweep

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(SRC) -o $(TARGET)

serial: $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)_serial

free-fall: $(TARGET)
	./$(TARGET) --mode free-fall

constant-velocity: $(TARGET)
	./$(TARGET) --mode constant-velocity

bounce: $(TARGET)
	./$(TARGET) --mode bounce

dt-sweep: $(TARGET)
	./$(TARGET) --mode free-fall-dt-sweep

clean:
	rm -f $(TARGET) $(TARGET)_serial
