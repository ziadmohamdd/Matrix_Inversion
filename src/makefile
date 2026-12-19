# Run from the repo root:  make -C src
# Binaries are written to build/.

CC     = gcc
MPICC  = mpicc
CFLAGS = -O2 -Wall
BUILD  = ../build

.PHONY: all sequential parallel clean

all: sequential parallel
sequential: $(BUILD)/sequential
parallel: $(BUILD)/parallel

$(BUILD)/sequential: sequential.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< -lm

$(BUILD)/parallel: parallel.c | $(BUILD)
	$(MPICC) $(CFLAGS) -fopenmp -o $@ $< -lm

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
