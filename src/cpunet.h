//----------------------------------------------------------
// DNAscent_fast: the detect CNN on the CPU, without TensorFlow.
//
// Same network and weights as the GPU version (gpunet.cu), in FP32. One call runs one read on
// the calling thread. Long reads are computed in windows: an output position depends only on
// the positions within RADIUS of it, so each window is extended by RADIUS on both sides and
// only its centre is kept, which gives the same values as the whole read at once while the
// memory stays bounded (DF_CPU_WINDOW positions, default 8192).
// The implementation (cpunet_impl.cpp) is compiled once per x86 vector width (AVX2, AVX-512)
// and the version is picked at run time; other CPUs (e.g. Apple Silicon) get one build.
//----------------------------------------------------------

#ifndef DF_CPUNET_H
#define DF_CPUNET_H

#include <map>
#include <memory>
#include <string>
#include "core.h"
#include "weights.h"

namespace df {

struct CpuNetImpl {
	virtual ~CpuNetImpl() {}
	//probabilities for the job's N positions (N x 3: thymidine, BrdU, EdU), row-major
	virtual void forward(const Job &job, float *out) = 0;
	virtual const char *name() const = 0;
	virtual void report() const {}   //per-layer times with DF_CPUNET_PROF=1
};

class CpuNet {
public:
	explicit CpuNet(const std::string &weightsPath);
	//runs the CNN on one job and writes its formatted output; thread-safe (per-thread buffers)
	void run(Job &job);
	const char *name() const { return impl->name(); }
	void report() const { impl->report(); }
private:
	std::unique_ptr<CpuNetImpl> impl;
};

//one factory per compiled variant (cpunet_impl.cpp)
namespace cpunet_v3 { CpuNetImpl *make(const std::map<std::string, HostTensor> &w); }
namespace cpunet_v4 { CpuNetImpl *make(const std::map<std::string, HostTensor> &w); }
namespace cpunet_generic { CpuNetImpl *make(const std::map<std::string, HostTensor> &w); }

}

#endif
