//compare GpuNet with the TF outputs stored by bench_cnn dump; time it
#include "core.h"
#include "gpunet.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <sstream>
#include <unistd.h>
using namespace df;
struct Rec { std::vector<float> core, res, sig, out; };
int main(int argc, char **argv){
	FILE *f = fopen(argv[1], "rb"); std::vector<Rec> recs;
	int64_t N;
	while (fread(&N, 8, 1, f) == 1){
		Rec r; r.core.resize(N); r.res.resize(N); r.sig.resize(N * RAWDEPTH); r.out.resize(N * 3);
		fread(r.core.data(), 4, N, f); fread(r.res.data(), 4, N, f); fread(r.sig.data(), 4, N * RAWDEPTH, f); fread(r.out.data(), 4, N * 3, f);
		recs.push_back(std::move(r));
	}
	//weights: argv[2], default models/detect_BrdUEdU_r10_4_1.dfw (run from the project root)
	GpuNet net(argc > 2 ? argv[2] : "models/detect_BrdUEdU_r10_4_1.dfw", 0);
	auto makeJobs = [&](){
		std::vector<Job *> jobs;
		for (auto &r : recs){
			Job *j = new Job; j->N = r.core.size(); j->readID = "r"; j->contig = "c"; j->strand = "fwd";
			j->core = r.core; j->residual = r.res; j->signal = r.sig;
			j->refCoords.resize(j->N); for (size_t i = 0; i < j->N; i++) j->refCoords[i] = i;
			j->kmers.assign(j->N * K, 'T');  //every position printed
			jobs.push_back(j);
		}
		return jobs;
	};
	auto jobs = makeJobs();
	net.runJobs(jobs);
	double maxd = 0; size_t npos = 0;
	for (size_t k = 0; k < jobs.size(); k++){
		std::istringstream in(jobs[k]->output); std::string line; std::getline(in, line);
		unsigned p; float edu, brdu;
		while (in >> p >> edu >> brdu){ std::string km; in >> km; maxd = std::max(maxd, (double) std::max(std::fabs(edu - recs[k].out[p * 3 + 2]), std::fabs(brdu - recs[k].out[p * 3 + 1]))); npos++; }
		delete jobs[k];
	}
	printf("%zu reads, %zu positions: max |GpuNet - TF| = %.2e (outputs printed with 6 decimals)\n", recs.size(), npos, maxd);
	//timing
	for (int rep = 0; rep < 3; rep++){
		auto js = makeJobs();
		auto t0 = std::chrono::steady_clock::now(); net.runJobs(js);
		double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		printf("  pass: %.1f ms, %.3f us/pos (incl. host concat + formatting)\n", t * 1e3, t / npos * 1e6);
		for (auto *j : js) delete j;
	}
	fflush(stdout); _exit(0);
}
