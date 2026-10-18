# DNAscent_fast -- streaming rewrite of DNAscent detect.
# Links against the libraries of an existing DNAscent build (symlinked; see README).
#
#   make                                   this machine (native CPU, GPU code for CUDA_ARCHS)
#   make ARCH=x86-64-v3 CUDA_ARCHS="80 86 89 90 120" OUT=bin/DNAscent_portable    one binary for a cluster
#   make GPU=0                             CPU only (no CUDA needed), e.g. macOS or CPU nodes
#   make TF=1                              also link TensorFlow (DF_CPU_TF=1 then runs the original CPU model, for comparisons)

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Darwin)
CXX = clang++
CC = clang
GPU ?= 0
else
CXX = g++
CC = gcc
GPU ?= 1
endif
NVCC = nvcc
TF ?= 0

# ARCH: CPU target. native = this machine; x86-64-v3 = any x86 CPU with AVX2 (Intel 2013+, AMD 2015+), for a cluster
# (AVX-512 kernels are still used at run time on CPUs that have it)
ARCH ?= native
ifeq ($(UNAME_M),x86_64)
CPUFLAG = -march=$(ARCH)
else
CPUFLAG = -mcpu=$(ARCH)
endif
# CUDA_ARCHS: GPU generations to compile for (80 = A100, 86 = A40/RTX 30xx, 89 = L40/RTX 40xx, 90 = H100, 120 = RTX 50xx)
CUDA_ARCHS ?= 120
# BUILD: object directory (one per variant), OUT: binary
BUILD ?= build/$(ARCH)$(if $(filter 0,$(GPU)),-cpu)$(if $(filter 1,$(TF)),-tf)
OUT ?= bin/DNAscent

# -ffp-contract=off: no FMA contraction, so floating-point results match the original build bit for bit
# -fno-math-errno: libm calls no longer set errno (nothing reads it); lets sqrt be inlined and loops vectorise, same results
OPT = -O3 $(CPUFLAG) -ffp-contract=off -fno-math-errno -g
DEFS = $(if $(filter 1,$(GPU)),-DDF_WITH_CUDA) $(if $(filter 1,$(TF)),-DDF_WITH_TF)
CXXFLAGS = $(OPT) -std=c++17 -Wall -pthread $(DEFS)
CFLAGS = $(OPT) -std=c99 -Wall
# strict FP32 on the GPU too: no FMA contraction, no fast math; + PTX of the last architecture, compiled by the driver on newer GPUs
NVCCFLAGS = -O3 -std=c++17 --fmad=false $(foreach a,$(CUDA_ARCHS),-gencode arch=compute_$(a),code=sm_$(a)) \
	-gencode arch=compute_$(lastword $(CUDA_ARCHS)),code=compute_$(lastword $(CUDA_ARCHS)) -Xcompiler -Wall
# the CPU network's arithmetic may use FMA (it is compared to TensorFlow within ~1e-5, not bit for bit)
CPUNET_FLAGS = -O3 -ffp-contract=fast -fno-math-errno -g -std=c++17 -Wall -pthread

POD5 = third_party/pod5-file-format
CPPFLAGS = -Isrc -Ithird_party/htslib -I$(POD5)/c++ -I$(POD5)/build/c++ $(if $(filter 1,$(TF)),-Itensorflow/include)

LIBS = third_party/htslib/libhts.a \
	-L$(POD5)/build/Release/lib -lpod5_format -L$(POD5)/build/third_party/libs -larrow -ljemalloc_pic -lzstd
ifeq ($(TF),1)
LIBS += -Wl,--disable-new-dtags -Wl,--allow-shlib-undefined -Wl,-rpath,'$$ORIGIN/../tensorflow/lib' -Ltensorflow/lib -ltensorflow -ltensorflow_framework
endif
ifeq ($(GPU),1)
LIBS += -lcublas -lcudart_static -lrt
endif
LIBS += -ldl -llzma -lbz2 -lm -lz -lcurl -lcrypto

OBJ = $(addprefix $(BUILD)/,main.o index.o preprocess.o cpunet.o cpunet_generic.o scrappie/event_detection.o scrappie/scrappie_common.o)
ifeq ($(GPU),1)
OBJ += $(BUILD)/gpunet.o
endif
ifeq ($(TF),1)
OBJ += $(BUILD)/cnn.o
endif
# CPU network: on x86, also compiled for AVX2 (x86-64-v3) and AVX-512 (x86-64-v4), picked at run time
ifeq ($(UNAME_M),x86_64)
OBJ += $(BUILD)/cpunet_v3.o $(BUILD)/cpunet_v4.o
CPUNET_DEFS = -DDF_CPUNET_X86
GENERIC_CPU = -march=x86-64
else
GENERIC_CPU = $(CPUFLAG)
endif

HEADERS = src/core.h src/cpunet.h src/weights.h

$(OUT): $(OBJ)
	@mkdir -p $(dir $@)
	$(CXX) -o $@ $(CXXFLAGS) $(OBJ) $(LIBS)

$(BUILD)/%.o: src/%.cpp $(HEADERS) src/gpunet.h src/cnn.h
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CXXFLAGS) $(CPUNET_DEFS) $(CPPFLAGS) $<

$(BUILD)/cpunet_generic.o: src/cpunet_impl.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CPUNET_FLAGS) $(GENERIC_CPU) -DCPUNET_NS=cpunet_generic $(CPPFLAGS) $<

$(BUILD)/cpunet_v3.o: src/cpunet_impl.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CPUNET_FLAGS) -march=x86-64-v3 -DCPUNET_NS=cpunet_v3 $(CPPFLAGS) $<

$(BUILD)/cpunet_v4.o: src/cpunet_impl.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) -c -o $@ $(CPUNET_FLAGS) -march=x86-64-v4 -DCPUNET_NS=cpunet_v4 $(CPPFLAGS) $<

$(BUILD)/gpunet.o: src/gpunet.cu src/gpunet.h src/core.h src/weights.h
	@mkdir -p $(dir $@)
	$(NVCC) -c -o $@ $(NVCCFLAGS) $(CPPFLAGS) $<

$(BUILD)/scrappie/%.o: src/scrappie/%.c
	@mkdir -p $(dir $@)
	$(CC) -c -o $@ $(CFLAGS) $(CPPFLAGS) $<

clean:
	rm -rf build $(OUT)
