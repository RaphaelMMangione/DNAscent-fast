//----------------------------------------------------------
// DNAscent_fast: the detect CNN (R10.4.1 BrdU/EdU) in CUDA + cuBLAS.
//
// Same network and weights as dnn_models/detect_model_BrdUEdU_DNAr10_4_1 (exported by
// tools/export_weights.py), computed in strict FP32. Many reads run in one pass: they are
// concatenated along the position axis with GAP zero positions between them, and every
// convolution input is re-zeroed on those gaps, which is exactly each read's own 'same'
// zero padding. One GpuNet = one CUDA stream + its buffers; use several for overlap.
//----------------------------------------------------------

#ifndef DF_GPUNET_H
#define DF_GPUNET_H

#include <string>
#include <vector>
#include <cstdint>
#include "core.h"

namespace df {

class GpuNet {
public:
	static constexpr unsigned GAP = 8;  //largest half kernel (17 / 2)
	static constexpr size_t RADIUS = 124;      //receptive radius: conv1 1 + blocks 6 x (2 + 2 + 4 + 4 + 8) + conv2-4 3
	//longer reads are computed in windows of this many positions (DF_GPU_WINDOW, default 65536)
	static size_t window();

	GpuNet(const std::string &weightsPath, int device);
	~GpuNet();
	GpuNet(const GpuNet &) = delete;
	GpuNet &operator=(const GpuNet &) = delete;

	//runs the CNN on the jobs (one pass) and writes each job's formatted output
	void runJobs(std::vector<Job *> &jobs);

	//positions one pass of these jobs occupies, gaps included (long reads count as one window)
	static size_t span(const std::vector<Job *> &jobs);

private:
	struct Impl;
	Impl *d;
};

}

#endif
