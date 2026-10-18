# DNAscent_fast -- streaming rewrite of DNAscent detect.
# Links against the libraries of an existing DNAscent build (symlinked; see README).
CXX = g++
CC = gcc
NVCC = nvcc
# -ffp-contract=off: no FMA contraction, so floating-point results match the original build bit for bit
# -fno-math-errno: libm calls no longer set errno (nothing reads it); lets sqrt be inlined and loops vectorise, same results
OPT = -O3 -march=native -ffp-contract=off -fno-math-errno -g
CXXFLAGS = $(OPT) -std=c++17 -Wall -pthread
CFLAGS = $(OPT) -std=c99 -Wall
# strict FP32 on the GPU too: no FMA contraction, no fast math (sm_120 = RTX 50xx; add -gencode lines for other GPUs)
NVCCFLAGS = -O3 -std=c++17 --fmad=false -gencode arch=compute_120,code=sm_120 -Xcompiler -Wall

POD5 = third_party/pod5-file-format
CPPFLAGS = -Isrc -Ithird_party/htslib -Itensorflow/include -I$(POD5)/c++ -I$(POD5)/build/c++

LIBS = third_party/htslib/libhts.a \
	-Wl,--disable-new-dtags -Wl,--allow-shlib-undefined -Wl,-rpath,'$$ORIGIN/../tensorflow/lib' -Ltensorflow/lib -ltensorflow -ltensorflow_framework \
	-L$(POD5)/build/Release/lib -lpod5_format -L$(POD5)/build/third_party/libs -larrow -ljemalloc_pic -lzstd \
	-lcublas -lcudart_static \
	-lrt -ldl -llzma -lbz2 -lm -lz -lcurl -lcrypto

OBJ = src/main.o src/index.o src/preprocess.o src/cnn.o src/gpunet.o src/scrappie/event_detection.o src/scrappie/scrappie_common.o

bin/DNAscent: $(OBJ)
	$(CXX) -o $@ $(CXXFLAGS) $(OBJ) $(LIBS)

src/%.o: src/%.cpp src/core.h src/cnn.h src/gpunet.h
	$(CXX) -c -o $@ $(CXXFLAGS) $(CPPFLAGS) $<

src/gpunet.o: src/gpunet.cu src/gpunet.h src/core.h
	$(NVCC) -c -o $@ $(NVCCFLAGS) $(CPPFLAGS) $<

src/scrappie/%.o: src/scrappie/%.c
	$(CC) -c -o $@ $(CFLAGS) $(CPPFLAGS) $<

clean:
	rm -f $(OBJ) bin/DNAscent
