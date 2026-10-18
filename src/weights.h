//----------------------------------------------------------
// DNAscent_fast: reader for the CNN weights file (DFW1, written by tools/export_weights.py from the
// SavedModel dnn_models/detect_model_BrdUEdU_DNAr10_4_1). Shared by the GPU and CPU networks.
// Format: "DFW1", uint32 count, then per tensor: uint32 name length, name, uint32 ndims, int64 dims, float32 data.
//----------------------------------------------------------

#ifndef DF_WEIGHTS_H
#define DF_WEIGHTS_H

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace df {

struct HostTensor { std::vector<int64_t> dims; std::vector<float> data; };

inline std::map<std::string, HostTensor> readWeights(const std::string &path){
	std::ifstream f(path, std::ios::binary);
	if (not f) throw std::runtime_error("cannot open CNN weights " + path);
	char magic[4]; f.read(magic, 4);
	if (std::memcmp(magic, "DFW1", 4) != 0) throw std::runtime_error("not a DFW1 weights file: " + path);
	uint32_t n; f.read((char *) &n, 4);
	std::map<std::string, HostTensor> m;
	for (uint32_t i = 0; i < n; i++){
		uint32_t len; f.read((char *) &len, 4);
		std::string name(len, 0); f.read(&name[0], len);
		uint32_t nd; f.read((char *) &nd, 4);
		HostTensor t; t.dims.resize(nd); f.read((char *) t.dims.data(), nd * 8);
		size_t cnt = 1; for (auto d : t.dims) cnt *= d;
		t.data.resize(cnt); f.read((char *) t.data.data(), cnt * 4);
		if (not f) throw std::runtime_error("truncated weights file " + path);
		m[name] = std::move(t);
	}
	return m;
}

inline const HostTensor &getWeight(const std::map<std::string, HostTensor> &w, const std::string &name, const std::vector<int64_t> &dims){
	auto it = w.find(name);
	if (it == w.end()) throw std::runtime_error("CNN weights: missing " + name);
	if (it->second.dims != dims) throw std::runtime_error("CNN weights: unexpected shape for " + name);
	return it->second;
}

}

#endif
