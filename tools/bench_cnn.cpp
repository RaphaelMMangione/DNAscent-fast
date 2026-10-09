//GPU cost of the detect models by shape, via the same TF C library as DNAscent_fast
#include "core.h"
#include "cnn.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <thread>
#include <atomic>
#include <unistd.h>
#include <climits>
using namespace df;
static std::mt19937 rng(1);
static Job *mk(size_t N){
	Job *j = new Job; j->N = N; j->readID = "r"; j->contig = "c"; j->strand = "fwd";
	std::uniform_int_distribution<int> c(1, 255), r(1, 256); std::normal_distribution<float> s(0, 1);
	j->core.resize(N); j->residual.resize(N); j->signal.resize(N * RAWDEPTH); j->refCoords.resize(N); j->kmers.assign(N * K, 'A');
	for (size_t i = 0; i < N; i++){ j->core[i] = c(rng); j->residual[i] = r(rng); j->refCoords[i] = i; }
	//like real reads: 1..20 samples per position, zero-padded on the right
	std::uniform_int_distribution<int> ns(4, 20);
	for (size_t i = 0; i < N; i++){ int k = ns(rng); for (int d = 0; d < (int) RAWDEPTH; d++) j->signal[i * RAWDEPTH + d] = d < k ? s(rng) : 0.0f; }
	return j;
}
static std::vector<Job *> copies(std::vector<Job *> &src){ std::vector<Job *> v; for (Job *j : src) v.push_back(new Job(*j)); return v; }
static double timeRun(Model &m, std::vector<Job *> &tmpl, int reps){
	auto w = copies(tmpl); runJobs(m, w); for (auto *j : w) delete j;  //warm-up for this shape
	double t = 0;
	for (int r = 0; r < reps; r++){
		auto v = copies(tmpl);
		auto t0 = std::chrono::steady_clock::now(); runJobs(m, v);
		t += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		for (auto *j : v) delete j;
	}
	return t / reps;
}
int main(int argc, char **argv){
	setenv("TF_CPP_MIN_LOG_LEVEL", "2", 0); setenv("TF_CUDNN_USE_AUTOTUNE", "0", 0);
	//project root (models, pore model, SavedModels): $DF_ROOT, or the current directory
	const std::string root = getenv("DF_ROOT") ? getenv("DF_ROOT") : ".";
	std::string mode = argc > 1 ? argv[1] : "shapes";
	Model single = loadModel(root + "/dnn_models/detect_model_BrdUEdU_DNAr10_4_1/", "serving_default_input_1", "serving_default_input_2", "serving_default_input_3", Device::GPU, 0, 8);
	Model batched = loadModel(root + "/dnn_models/detect_model_BrdUEdU_DNAr10_4_1_batched_gpu/", "serve_input_1", "serve_input_2", "serve_input_3", Device::GPU, 0, 8);
	if (mode == "shapes"){
		for (size_t N : {100, 300, 1000, 3000, 10000, 30000}){
			std::vector<Job *> v{mk(N)};
			double t = timeRun(single, v, 5);
			printf("single  B=1  N=%6zu  %8.2f ms  %6.2f us/pos\n", N, t * 1e3, t / N * 1e6); fflush(stdout);
		}
		for (auto bn : std::vector<std::pair<int,int>>{{1,300},{16,300},{64,300},{256,300},{1024,300},{16,1000},{64,1000},{4,3000},{1,3000},{1,10000}}){
			std::vector<Job *> v; for (int b = 0; b < bn.first; b++) v.push_back(mk(bn.second));
			double t = timeRun(batched, v, 5);
			printf("batched B=%-4d N=%6d  %8.2f ms  %6.2f us/pos\n", bn.first, bn.second, t * 1e3, t / (bn.first * bn.second) * 1e6); fflush(stdout);
		}
	}
	else if (mode == "trace"){
		//per-op GPU timings for one run: RunOptions{trace_level: FULL_TRACE}, RunMetadata written to a file
		int N = atoi(argv[2]), B = atoi(argv[3]);
		Model &m = (B == 0) ? single : batched; if (B == 0) B = 1;
		std::vector<Job *> tmpl; for (int b = 0; b < B; b++) tmpl.push_back(mk(N));
		timeRun(m, tmpl, 2);
		size_t maxN = N;
		std::vector<float> core(B * maxN), res(B * maxN), sig(B * maxN * RAWDEPTH);
		for (int b = 0; b < B; b++){ std::copy(tmpl[b]->core.begin(), tmpl[b]->core.end(), core.begin() + b * maxN); std::copy(tmpl[b]->residual.begin(), tmpl[b]->residual.end(), res.begin() + b * maxN); std::copy(tmpl[b]->signal.begin(), tmpl[b]->signal.end(), sig.begin() + b * maxN * RAWDEPTH); }
		int64_t sd[2] = {B, (int64_t) maxN}, gd[4] = {B, (int64_t) maxN, RAWDEPTH, 1};
		auto nf = [](void *, size_t, void *){};
		TF_Tensor *in[3] = {TF_NewTensor(TF_FLOAT, sd, 2, core.data(), core.size() * 4, nf, nullptr), TF_NewTensor(TF_FLOAT, sd, 2, res.data(), res.size() * 4, nf, nullptr), TF_NewTensor(TF_FLOAT, gd, 4, sig.data(), sig.size() * 4, nf, nullptr)};
		const char opt[] = {0x08, 0x03};
		TF_Buffer *ro = TF_NewBufferFromString(opt, 2), *md = TF_NewBuffer();
		TF_Tensor *out = nullptr; TF_Status *st = TF_NewStatus();
		TF_SessionRun(m.session, ro, m.inputs, in, 3, &m.output, &out, 1, nullptr, 0, md, st);
		if (TF_GetCode(st) != TF_OK){ fprintf(stderr, "%s\n", TF_Message(st)); return 1; }
		FILE *f = fopen(argv[4], "wb"); fwrite(md->data, 1, md->length, f); fclose(f);
		printf("trace written (%zu bytes)\n", md->length); fflush(stdout);
	}
	else if (mode == "dump"){
		//dump <bam> <index> <ref> <out.bin> <maxReads> [model: single|cpu]: real tensors + TF outputs
		//record: int64 N, float core[N], res[N], sig[N*20], out[N*3]
		g_pore.load(root + "/pore_models/r10.4.1_400bps.nucleotide.9mer.model");
		Index index; index.load(argv[3]); Reference ref; ref.load(argv[4]);
		pod5Init();
		std::string which = argc > 7 ? argv[7] : "single";
		Model cpu;
		if (which == "cpu") cpu = loadModel(root + "/dnn_models/detect_model_BrdUEdU_DNAr10_4_1/", "serving_default_input_1", "serving_default_input_2", "serving_default_input_3", Device::CPU, 0, 8);
		Model &m = which == "cpu" ? cpu : single;
		htsFile *bam = sam_open(argv[2], "r"); bam_hdr_t *hdr = sam_hdr_read(bam); bam1_t *rec = bam_init1();
		FILE *f = fopen(argv[5], "wb"); int maxReads = atoi(argv[6]), n = 0;
		while (n < maxReads and sam_read1(bam, hdr, rec) >= 0){
			if (rec->core.flag & 0x904) continue;
			Job job; if (preprocess(rec, hdr, index, ref, job).status != PrepStatus::OK) continue;
			int64_t N = job.N, sd[2] = {1, N}, gd[4] = {1, N, RAWDEPTH, 1};
			auto nf = [](void *, size_t, void *){};
			TF_Tensor *in[3] = {TF_NewTensor(TF_FLOAT, sd, 2, job.core.data(), N * 4, nf, nullptr), TF_NewTensor(TF_FLOAT, sd, 2, job.residual.data(), N * 4, nf, nullptr), TF_NewTensor(TF_FLOAT, gd, 4, job.signal.data(), N * RAWDEPTH * 4, nf, nullptr)};
			TF_Tensor *out = nullptr; TF_Status *st = TF_NewStatus();
			TF_SessionRun(m.session, nullptr, m.inputs, in, 3, &m.output, &out, 1, nullptr, 0, nullptr, st);
			if (TF_GetCode(st) != TF_OK){ fprintf(stderr, "%s\n", TF_Message(st)); return 1; }
			fwrite(&N, 8, 1, f); fwrite(job.core.data(), 4, N, f); fwrite(job.residual.data(), 4, N, f); fwrite(job.signal.data(), 4, N * RAWDEPTH, f); fwrite(TF_TensorData(out), 4, N * 3, f);
			n++;
		}
		fclose(f); printf("dumped %d reads\n", n); fflush(stdout);
	}
	else if (mode == "conc"){
		//throughput with several threads running concurrently
		int N = atoi(argv[2]), B = atoi(argv[3]);
		Model &m = (B == 0) ? single : batched; if (B == 0) B = 1;
		std::vector<Job *> tmpl; for (int b = 0; b < B; b++) tmpl.push_back(mk(N));
		timeRun(m, tmpl, 1);
		for (int T : {1, 2, 4, 8, 16}){
			std::atomic<long> pos(0);
			auto t0 = std::chrono::steady_clock::now();
			std::vector<std::thread> th;
			for (int k = 0; k < T; k++) th.emplace_back([&](){
				while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(4)){ auto v = copies(tmpl); runJobs(m, v); for (auto *j : v) delete j; pos += (long) N * B; }
			});
			for (auto &x : th) x.join();
			double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
			printf("conc N=%d B=%d threads=%2d  %.2f us/pos (%.0f pos/s)\n", N, B, T, el / pos * 1e6, pos / el); fflush(stdout);
		}
	}
	_exit(0);
}
