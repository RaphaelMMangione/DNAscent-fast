//----------------------------------------------------------
// DNAscent_fast: CPU network front end: loads the weights once and picks the implementation
// compiled for the widest vectors this CPU has (see cpunet.h).
//----------------------------------------------------------

#include "cpunet.h"
#include <cstdlib>
#include <vector>

namespace df {

CpuNet::CpuNet(const std::string &weightsPath){
	auto w = readWeights(weightsPath);
	//DF_CPU_ISA=generic|avx2|avx512 forces a version (tests)
	std::string want = getenv("DF_CPU_ISA") ? getenv("DF_CPU_ISA") : "";
#if defined(__x86_64__) && defined(DF_CPUNET_X86)
	bool v4 = __builtin_cpu_supports("avx512f") and __builtin_cpu_supports("avx512vl") and __builtin_cpu_supports("avx512bw")
	          and __builtin_cpu_supports("avx512dq") and __builtin_cpu_supports("avx512cd");
	bool v3 = __builtin_cpu_supports("avx2") and __builtin_cpu_supports("fma") and __builtin_cpu_supports("bmi2");
	if (want == "generic") impl.reset(cpunet_generic::make(w));
	else if (want == "avx2" and v3) impl.reset(cpunet_v3::make(w));
	else if (v4 and want != "avx2") impl.reset(cpunet_v4::make(w));
	else if (v3) impl.reset(cpunet_v3::make(w));
	else impl.reset(cpunet_generic::make(w));
#else
	impl.reset(cpunet_generic::make(w));
#endif
}

void CpuNet::run(Job &job){
	thread_local std::vector<float> out;
	out.resize(job.N * 3);
	impl->forward(job, out.data());
	formatOutput(job, out.data());
	if (out.capacity() > (1u << 22)) std::vector<float>().swap(out);   //don't keep a long read's output buffer
}

}
