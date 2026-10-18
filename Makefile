# DNAscent_fast -- streaming rewrite of DNAscent detect.
# Links against the libraries of an existing DNAscent build (symlinked; see README).
CXX = g++
CC = gcc
NVCC = nvcc
# -ffp-contract=off: no FMA contraction, so floating-point results match the original build bit for bit
# -fno-math-errno: libm calls no longer set errno (nothing reads it); lets sqrt be inlined and loops vectorise, same results
# ARCH: CPU target. native = this machine; x86-64-v3 = any x86 CPU with AVX2 (Intel 2013+, AMD 2015+), for a cluster
ARCH ?= native
# CUDA_ARCHS: GPU generations to compile for (80 = A100, 86 = A40/RTX 30xx, 89 = L40/RTX 40xx, 90 = H100, 120 = RTX 50xx)
CUDA_ARCHS ?= 120
# BUILD: object directory (one per variant), OUT: binary
BUILD ?= build/$(ARCH)
OUT ?= bin/DNAscent
OPT = -O3 -march=$(ARCH) -ffp-contract=off -fno-math-errno -g
CXXFLAGS = $(OPT) -std=c++17 -Wall -pthread
CFLAGS = $(OPT) -std=c99 -Wall
# strict FP32 on the GPU too: no FMA contraction, no fast math (sm_120 = RTX 50xx; add -gencode lines for other GPUs)
# + PTX of the last architecture, compiled by the driver on newer GPUs
NVCCFLAGS = -O3 -std=c++17 --fmad=false $(foreach a,$(CUDA_ARCHS),-gencode arch=compute_$(a),code=sm_$(a)) \
	-gencode arch=compute_$(lastword $(CUDA_ARCHS)),code=compute_$(lastword $(CUDA_ARCHS)) -Xcompiler -Wall

POD5 = third_party/pod5-file-format
CPPFLAGS = -Isrc -Ithird_party/htslib -Itensorflow/include -I$(POD5)/c++ -I$(POD5)/build/c++

LIBS = third_party/htslib/libhts.a \
	-Wl,--disable-new-dtags -Wl,--allow-shlib-undefined -Wl,-rpath,'$$ORIGIN/../tensorflow/lib' -Ltensorflow/lib -ltensorflow -ltensorflow_framework \
	-L$(POD5)/build/Release/lib -lpod5_format -L$(POD5)/build/third_party/libs -larrow -ljemalloc_pic -lzstd \
	-lcublas -lcudart_static \
	-lrt -ldl -llzma -lbz2 -lm -lz -lcurl -lcrypto

OBJ = $(addprefix $(BUILD)/,main.o index.o preprocess.o cnn.o gpunet.o scrappie/event_detection.o scrappie/scrappie_common.o)

$(OUT): $(OBJ)
	$(CXX) -o $@ $(CXXFLAGS) $(OBJ) $(LIBS)

$(BUILD)/%.o: src/%.cpp src/core.h src/cnn.h src/gpunet.h
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(CPPFLAGS) $<

$(BUILD)/gpunet.o: src/gpunet.cu src/gpunet.h src/core.h
	@mkdir -p $(dir $@)
	$(NVCC) -c -o $@ $(NVCCFLAGS) $(CPPFLAGS) $<

$(BUILD)/scrappie/%.o: src/scrappie/%.c
	@mkdir -p $(dir $@)
	$(CC) -c -o $@ $(CFLAGS) $(CPPFLAGS) $<

clean:
	rm -rf build $(OUT)
