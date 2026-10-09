//----------------------------------------------------------
// DNAscent_fast: TensorFlow C API wrapper for the DNAscent detect models.
// Session configurations are the ones DNAscent's tensor.cpp uses (serialized
// ConfigProto bytes), with intra_op=1 for the CPU session.
//----------------------------------------------------------

#include "cnn.h"
#include <cstring>
#include <iostream>
#include <algorithm>

namespace df {

static void freeBuffer(void *data, size_t, void *){ free(data); }

Model loadModel(const std::string &dir, const char *in1, const char *in2, const char *in3, Device dev, int gpuId, unsigned threads){

	Model m;
	m.graph = TF_NewGraph();
	TF_Status *status = TF_NewStatus();
	TF_SessionOptions *opts = TF_NewSessionOptions();

	uint8_t t = (uint8_t) std::min(255u, std::max(1u, threads));
	std::vector<uint8_t> cfg;
	if (dev == Device::CPU){
		//device_count {CPU: t} device_count {GPU: 0} intra_op 1 inter_op t allow_soft_placement
		//inter_op = -1: every op runs in the calling thread, so each preprocessing worker runs its own
		//read's CNN with no extra pool threads competing for cores (DF_CPU_POOL=1 restores a pool of t)
		if (getenv("DF_CPU_POOL") and atoi(getenv("DF_CPU_POOL")))
			cfg = {0xa, 0x7, 0xa, 0x3, 'C', 'P', 'U', 0x10, t, 0xa, 0x7, 0xa, 0x3, 'G', 'P', 'U', 0x10, 0x0, 0x10, 0x1, 0x28, t, 0x38, 0x1};
		else
			cfg = {0xa, 0x7, 0xa, 0x3, 'C', 'P', 'U', 0x10, t, 0xa, 0x7, 0xa, 0x3, 'G', 'P', 'U', 0x10, 0x0, 0x10, 0x1,
			       0x28, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0x38, 0x1};
	}
	else{
		//device_count {CPU: t} device_count {GPU: 1} intra_op 1 inter_op t
		//gpu_options {per_process_gpu_memory_fraction: 0.3, visible_device_list: "<id>"} allow_soft_placement
		//use_per_session_threads: by default every session shares one process-wide inter-op pool, so GPU
		//runs would queue behind the CPU sessions' CNN ops; a small private pool keeps the GPU fed
		const char *gi = getenv("DF_GPU_INTER");
		uint8_t gt = (uint8_t) std::max(1, gi ? atoi(gi) : 8);
		cfg = {0xa, 0x7, 0xa, 0x3, 'C', 'P', 'U', 0x10, t, 0xa, 0x7, 0xa, 0x3, 'G', 'P', 'U', 0x10, 0x1, 0x10, 0x1, 0x28, gt,
		       0x32, 0x0c, 0x09, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0xd3, 0x3f, 0x2a, 0x1, (uint8_t) ('0' + gpuId), 0x38, 0x1, 0x48, 0x1};
	}
	TF_SetConfig(opts, cfg.data(), cfg.size(), status);
	if (TF_GetCode(status) != TF_OK){ std::cerr << "TF config failed: " << TF_Message(status) << std::endl; exit(1); }

	const char *tags = "serve";
	m.session = TF_LoadSessionFromSavedModel(opts, nullptr, dir.c_str(), &tags, 1, m.graph, nullptr, status);
	if (TF_GetCode(status) != TF_OK){ std::cerr << "TF load failed (" << dir << "): " << TF_Message(status) << std::endl; exit(1); }

	const char *names[3] = {in1, in2, in3};
	for (int i = 0; i < 3; i++){
		TF_Operation *op = TF_GraphOperationByName(m.graph, names[i]);
		if (not op){ std::cerr << "bad input name " << names[i] << std::endl; exit(1); }
		m.inputs[i] = {op, 0};
	}
	TF_Operation *out = TF_GraphOperationByName(m.graph, "StatefulPartitionedCall");
	if (not out){ std::cerr << "bad output name" << std::endl; exit(1); }
	m.output = {out, 0};

	TF_DeleteSessionOptions(opts);
	TF_DeleteStatus(status);
	return m;
}

void runJobs(Model &m, std::vector<Job *> &jobs){

	const size_t B = jobs.size();
	size_t maxN = 0;
	for (Job *j : jobs) maxN = std::max(maxN, j->N);

	//zero padding to (B, maxN): the batched model masks it
	size_t seqBytes = B * maxN * sizeof(float);
	size_t sigBytes = B * maxN * RAWDEPTH * sizeof(float);
	float *core = (float *) calloc(B * maxN, sizeof(float));
	float *res = (float *) calloc(B * maxN, sizeof(float));
	float *sig = (float *) calloc(B * maxN * RAWDEPTH, sizeof(float));
	for (size_t b = 0; b < B; b++){
		Job &j = *jobs[b];
		std::copy(j.core.begin(), j.core.end(), core + b * maxN);
		std::copy(j.residual.begin(), j.residual.end(), res + b * maxN);
		std::copy(j.signal.begin(), j.signal.end(), sig + b * maxN * RAWDEPTH);
	}

	int64_t seqDims[2] = {(int64_t) B, (int64_t) maxN};
	int64_t sigDims[4] = {(int64_t) B, (int64_t) maxN, RAWDEPTH, 1};
	TF_Tensor *in[3] = {
		TF_NewTensor(TF_FLOAT, seqDims, 2, core, seqBytes, freeBuffer, nullptr),
		TF_NewTensor(TF_FLOAT, seqDims, 2, res, seqBytes, freeBuffer, nullptr),
		TF_NewTensor(TF_FLOAT, sigDims, 4, sig, sigBytes, freeBuffer, nullptr)};
	TF_Tensor *out = nullptr;

	TF_Status *status = TF_NewStatus();
	TF_SessionRun(m.session, nullptr, m.inputs, in, 3, &m.output, &out, 1, nullptr, 0, nullptr, status);
	if (TF_GetCode(status) != TF_OK){ std::cerr << "TF_SessionRun failed: " << TF_Message(status) << std::endl; exit(1); }
	TF_DeleteStatus(status);

	if (TF_TensorType(out) != TF_FLOAT or TF_TensorByteSize(out) != B * maxN * 3 * sizeof(float)){
		std::cerr << "unexpected CNN output tensor" << std::endl;
		exit(1);
	}
	const float *o = (const float *) TF_TensorData(out);
	for (size_t b = 0; b < B; b++) formatOutput(*jobs[b], o + b * maxN * 3);

	TF_DeleteTensor(out);
	for (auto *t : in) TF_DeleteTensor(t);
}

}
