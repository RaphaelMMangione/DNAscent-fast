#!/bin/bash
# builds prep_hash for the native and portable objects and checks that every CPU code path gives bit-identical tensors
# usage: tools/check_paths.sh <bam> <index> <ref> <reference prep_hash output>
set -e
cd "$(dirname "$0")/.."
for A in native x86-64-v3; do
	g++ -O2 -march=$A -std=c++17 -pthread -Isrc -Ithird_party/htslib -Ithird_party/pod5-file-format/c++ -Ithird_party/pod5-file-format/build/c++ -o build/prep_hash_$A tools/prep_hash.cpp build/$A/preprocess.o build/$A/index.o build/$A/scrappie/event_detection.o build/$A/scrappie/scrappie_common.o third_party/htslib/libhts.a -Lthird_party/pod5-file-format/build/Release/lib -lpod5_format -Lthird_party/pod5-file-format/build/third_party/libs -larrow -ljemalloc_pic -lzstd -lrt -ldl -llzma -lbz2 -lm -lz -lcurl -lcrypto
done
export DF_ROOT=$PWD
T=$(mktemp -d)
for A in native x86-64-v3; do for e in 0 1; do
	DF_NO_AVX512=$e build/prep_hash_$A "$1" "$2" "$3" 48 > $T/h
	if cmp -s $T/h "$4"; then echo "$A DF_NO_AVX512=$e: identical"; else echo "$A DF_NO_AVX512=$e: DIFFERENT"; fi
done; done
rm -rf $T
