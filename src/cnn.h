//----------------------------------------------------------
// DNAscent_fast: TensorFlow C API wrapper for the DNAscent detect models.
//----------------------------------------------------------

#ifndef DF_CNN_H
#define DF_CNN_H

#include <string>
#include <vector>
#include "tensorflow/c/c_api.h"
#include "core.h"

namespace df {

struct Model {
	TF_Graph *graph = nullptr;
	TF_Session *session = nullptr;
	TF_Output inputs[3];
	TF_Output output;
};

enum class Device { CPU, GPU };

//device: CPU, or GPU with the given device id. threads sizes TF's inter-op pool.
Model loadModel(const std::string &dir, const char *in1, const char *in2, const char *in3, Device dev, int gpuId, unsigned threads);

//runs the model on jobs (padded to the longest when there are several) and writes each job's
//formatted output; the model's graph decides whether more than one job is allowed
void runJobs(Model &m, std::vector<Job *> &jobs);

}

#endif
