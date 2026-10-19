//----------------------------------------------------------
// DNAscent_fast: streaming `detect`.
//
//   reader (BAM) -> work queue -> T preprocessing workers --+--> CPU CNN (TensorFlow, inline) --+--> writer
//                                                           +--> GPU queue -> GPU passes -------+
//
// With --GPU, every read's CNN runs on the GPU(s) with the CUDA network (gpunet.cu): one
// pass takes many reads concatenated, so short and long reads cost the same per position.
// The GPU queue is bounded in positions, which paces preprocessing to the GPU. Without
// --GPU, each worker runs the TensorFlow model of the read it has just preprocessed.
//----------------------------------------------------------

#include "core.h"
#ifdef DF_WITH_TF
#include "cnn.h"
#endif
#ifdef DF_WITH_CUDA
#include "gpunet.h"
#endif
#include "cpunet.h"
#include "htslib/bgzf.h"
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <atomic>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <ctime>
#include <cstring>
#include <algorithm>
#include <memory>
#include <unistd.h>
#include <limits.h>
#include <sys/resource.h>
#include <sys/stat.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

using namespace df;

static const char *help =
"DNAscent_fast detect: streaming rewrite of DNAscent detect (same models, same calls).\n"
"  -b,--bam         alignment BAM\n"
"  -r,--reference   reference fasta\n"
"  -i,--index       DNAscent index\n"
"  -o,--output      output file (.detect, or .detect.gz for compressed output)\n"
"  -t,--threads     preprocessing threads (default 1)\n"
"  --GPU            GPU device(s), e.g. 0 or 0,1 (default: CPU only)\n"
"  --batch          ignored (accepted for command-line compatibility)\n"
"  -q,--quality     minimum mapping quality (default 20)\n"
"  -l,--length      minimum reference span in bp (default 1000)\n"
"  --prep-memory    GB of memory the threads share for very long reads (default: a quarter of the memory\n"
"                   available to the job; reads that need more wait for each other)\n"
"  --pod5-cache     GB of pod5 files read together (default: 60% of the memory available to the job). When the\n"
"                   pod5 files are larger, reads are processed group of files by group, one pass over the BAM\n"
"                   per group, so the files being read stay in the page cache. 0: one pass, no grouping\n"
"  --read-coords    also write, on each '>' line, the part of the read in the alignment: readStart readEnd\n"
"                   (on the read as sequenced, 0-based, end excluded); tells apart two alignments of one read\n"
"                   at the same place on the same strand\n";

struct Args {
	std::string bam, ref, index, out;
	unsigned threads = 1;
	std::vector<int> gpus;
	int batch = 16;
	int minQ = 20, minL = 1000;
	double prepMemoryGB = 0;   //0: default
	double pod5CacheGB = -1;   //-1: default, 0: no grouping
	bool readCoords = false;
};

static Args parseArgs(int argc, char **argv){
	Args a;
	for (int i = 2; i < argc; i++){
		std::string f = argv[i];
		auto val = [&]() -> std::string { if (i + 1 >= argc){ std::cerr << "missing value for " << f << std::endl; exit(1); } return argv[++i]; };
		if (f == "-b" or f == "--bam") a.bam = val();
		else if (f == "-r" or f == "--reference") a.ref = val();
		else if (f == "-i" or f == "--index") a.index = val();
		else if (f == "-o" or f == "--output") a.out = val();
		else if (f == "-t" or f == "--threads") a.threads = std::stoi(val());
		else if (f == "-q" or f == "--quality") a.minQ = std::stoi(val());
		else if (f == "-l" or f == "--length") a.minL = std::stoi(val());
		else if (f == "--batch") a.batch = std::stoi(val());
		else if (f == "--prep-memory") a.prepMemoryGB = std::stod(val());
		else if (f == "--pod5-cache") a.pod5CacheGB = std::stod(val());
		else if (f == "--read-coords") a.readCoords = true;
		else if (f == "--GPU"){
			std::stringstream ss(val());
			std::string g;
			while (std::getline(ss, g, ',')) a.gpus.push_back(std::stoi(g));
		}
		else if (f == "-h" or f == "--help"){ std::cout << help; exit(0); }
		else { std::cerr << "unknown option " << f << std::endl << help; exit(1); }
	}
	if (a.bam.empty() or a.ref.empty() or a.index.empty() or a.out.empty()){ std::cerr << help; exit(1); }
	auto endsWith = [&](const std::string &x){ return a.out.size() >= x.size() and a.out.compare(a.out.size() - x.size(), x.size(), x) == 0; };
	if (not endsWith(".detect") and not endsWith(".detect.gz")){
		std::cerr << "the output file must end in .detect or .detect.gz" << std::endl;
		exit(1);
	}
	a.batch = std::max(1, a.batch);
	return a;
}

//output file: plain text, or BGZF (gzip-compatible: zcat/pigz -dc read it) compressed on several threads
class Output {
	std::ofstream plain;
	BGZF *gz = nullptr;
public:
	bool open(const std::string &path, int threads){
		if (path.size() > 3 and path.compare(path.size() - 3, 3, ".gz") == 0){
			gz = bgzf_open(path.c_str(), "w6");
			if (gz and threads > 1) bgzf_mt(gz, threads, 256);
			return gz != nullptr;
		}
		plain.open(path);
		return plain.is_open();
	}
	void write(const std::string &s){
		if (gz){
			if (bgzf_write(gz, s.data(), s.size()) < 0){ std::cerr << std::endl << "Error: cannot write the output file" << std::endl; std::_Exit(1); }
		}
		else plain << s;
	}
	void close(){
		if (gz){ if (bgzf_close(gz) < 0){ std::cerr << "Error: cannot close the output file" << std::endl; std::_Exit(1); } gz = nullptr; }
		else plain.close();
	}
};

static std::string exeDir(){
	char buf[PATH_MAX];
#ifdef __APPLE__
	uint32_t size = sizeof(buf);
	char raw[PATH_MAX];
	if (_NSGetExecutablePath(raw, &size) != 0 or not realpath(raw, buf)) return ".";
#else
	ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
	if (n <= 0) return ".";
	buf[n] = 0;
#endif
	std::string p(buf);
	p = p.substr(0, p.rfind('/'));          //bin
	return p.substr(0, p.rfind('/'));       //project root
}

//memory this process may use: physical memory, or the cgroup limit when lower (SLURM jobs)
static size_t memoryLimit(){
	size_t phys = (size_t) sysconf(_SC_PHYS_PAGES) * (size_t) sysconf(_SC_PAGESIZE);
	for (const char *f : {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"}){
		std::ifstream in(f);
		std::string v;
		if (in >> v and not v.empty() and isdigit((unsigned char) v[0])){
			unsigned long long lim = std::stoull(v);
			if (lim > 0 and lim < phys) phys = lim;
		}
	}
	return phys;
}

static int envInt(const char *name, int dflt){ const char *v = getenv(name); return v ? atoi(v) : dflt; }

//the original's read filter (htsInterface.cpp countRecords/getRefEnd)
static bool passesFilter(bam1_t *r, int minQ, int minL){
	int span = 0;
	const uint32_t *cig = bam_get_cigar(r);
	for (unsigned i = 0; i < r->core.n_cigar; i++){
		int op = bam_cigar_op(cig[i]);
		if (op == BAM_CMATCH or op == BAM_CEQUAL or op == BAM_CDIFF or op == BAM_CDEL or op == BAM_CREF_SKIP) span += bam_cigar_oplen(cig[i]);
	}
	return r->core.qual >= minQ and span >= minL and r->core.l_qseq != 0;
}

//simple bounded/unbounded blocking queue
template<class T> class Queue {
	std::mutex m;
	std::condition_variable cvPop, cvPush;
	std::deque<T> q;
	size_t cap;
	bool closed = false;
public:
	explicit Queue(size_t cap = SIZE_MAX) : cap(cap) {}
	void push(T v){
		std::unique_lock<std::mutex> l(m);
		cvPush.wait(l, [&]{ return q.size() < cap; });
		q.push_back(std::move(v));
		cvPop.notify_one();
	}
	bool pop(T &v){
		std::unique_lock<std::mutex> l(m);
		cvPop.wait(l, [&]{ return not q.empty() or closed; });
		if (q.empty()) return false;
		v = std::move(q.front()); q.pop_front();
		cvPush.notify_one();
		return true;
	}
	void close(){ std::lock_guard<std::mutex> l(m); closed = true; cvPop.notify_all(); }
};

//GPU work queue, bounded in positions so preprocessing never runs far ahead of the GPU
class GpuQueue {
	std::mutex m;
	std::condition_variable cvPop, cvPush;
	std::deque<Job *> q;
	size_t queued = 0;  //positions
	const size_t capacity;
	bool closed = false;
public:
	explicit GpuQueue(size_t capacity) : capacity(capacity) {}
	void push(Job *j){
		std::unique_lock<std::mutex> l(m);
		//a read longer than the whole capacity still goes in once the queue is empty
		cvPush.wait(l, [&]{ return queued == 0 or queued + j->N <= capacity; });
		q.push_back(j); queued += j->N;
		cvPop.notify_one();
	}
	//waits for a job, then for up to `linger` until `positions` are queued; takes jobs up to
	//`positions` (at least one). Returns false only once the queue is closed and empty.
	bool popBatch(std::vector<Job *> &out, size_t positions, std::chrono::microseconds linger){
		std::unique_lock<std::mutex> l(m);
		while (true){
			cvPop.wait(l, [&]{ return not q.empty() or closed; });
			if (q.empty()) return false;
			if (queued < positions and not closed) cvPop.wait_for(l, linger, [&]{ return queued >= positions or closed; });
			//another dispatcher may have emptied the queue while this one lingered
			if (not q.empty()) break;
		}
		size_t taken = 0;
		while (not q.empty() and (out.empty() or taken + q.front()->N <= positions)){
			taken += q.front()->N; queued -= q.front()->N;
			out.push_back(q.front()); q.pop_front();
		}
		cvPush.notify_all();
		return true;
	}
	void close(){ std::lock_guard<std::mutex> l(m); closed = true; cvPop.notify_all(); }
};

int main(int argc, char **argv){

#ifdef DF_WITH_TF
	//full-precision math as in DNAscent's main(): TF32 (GPU) and oneDNN (CPU) kernels change the CNN
	//outputs by up to ~0.03. Both are read before main() runs, so re-exec with them set.
	const char *onednn = getenv("TF_ENABLE_ONEDNN_OPTS"), *tf32 = getenv("NVIDIA_TF32_OVERRIDE");
	if (not onednn or std::string(onednn) != "0" or not tf32 or std::string(tf32) != "0"){
		setenv("TF_ENABLE_ONEDNN_OPTS", "0", 1);
		setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
		char self[PATH_MAX];
		ssize_t len = readlink("/proc/self/exe", self, sizeof(self) - 1);
		if (len != -1){ self[len] = 0; execv(self, argv); }
	}
#endif

	if (argc >= 2 and std::string(argv[1]) == "index") return indexMain(argc, argv);
	if (argc < 2 or std::string(argv[1]) != "detect"){ std::cerr << "usage: DNAscent_fast detect [options]  or  DNAscent_fast index -f <pod5 directory> -o <index>\n" << help; return 1; }
	Args args = parseArgs(argc, argv);

	//each worker keeps the pod5 files it reads open (one file descriptor each). Terminals usually allow only 1024
	//open files (soft limit) although much more is permitted (hard limit): raise the soft limit to the hard one,
	//then cap the number of open pod5 files per thread so that the total always fits. The cap is 8: every open
	//reader costs ~12 MB of memory plus page tables for its mapping, and with a coordinate-sorted BAM each thread
	//touches every pod5 file, so 256 per thread (v1.1) reached 48 x 159 readers and ~95 GB on a whole run (OOM);
	//8 per thread gave the same speed on a 593k-read test.
	{
		struct rlimit rl;
		if (getrlimit(RLIMIT_NOFILE, &rl) == 0){
			if (rl.rlim_cur < rl.rlim_max){
				rl.rlim_cur = rl.rlim_max;
				setrlimit(RLIMIT_NOFILE, &rl);
				getrlimit(RLIMIT_NOFILE, &rl);
			}
			const unsigned long long avail = rl.rlim_cur == RLIM_INFINITY ? (1ull << 20) : (unsigned long long) rl.rlim_cur;
			const unsigned long long reserve = 256;  //BAM, reference, outputs, CUDA, TensorFlow
			const unsigned threads = std::max(1u, args.threads);
			unsigned long long per = avail > reserve ? (avail - reserve) / threads : 1;
			unsigned cap = (unsigned) std::min<unsigned long long>(8, std::max<unsigned long long>(1, per));
			if (envInt("DF_POD5_PER_THREAD", 0) > 0) cap = std::min<unsigned>(cap, envInt("DF_POD5_PER_THREAD", 0));
			setPod5ReadersPerThread(cap);
		}
	}
	const std::string root = exeDir();
	const bool useGPU = not args.gpus.empty();
	setReadCoords(args.readCoords);
	setPrepMemory(args.prepMemoryGB > 0 ? (size_t) (args.prepMemoryGB * (1ull << 30)) : memoryLimit() / 4);

#ifndef DF_WITH_CUDA
	if (useGPU){ std::cerr << "this DNAscent_fast was built without GPU support (GPU=0): run it without --GPU" << std::endl; return 1; }
#endif
#ifdef DF_WITH_TF
	//without --GPU, TensorFlow (DF_CPU_TF=1) must not touch the GPUs
	if (not useGPU) setenv("CUDA_VISIBLE_DEVICES", "", 1);
	setenv("TF_CPP_MIN_LOG_LEVEL", envInt("DF_TF_LOG", 0) ? "0" : "2", 0);
#endif

	auto tStart = std::chrono::steady_clock::now();
	//phase timestamps for DF_STATS
	const bool stats = envInt("DF_STATS", 0);
	auto mark = [&](const char *what){
		if (stats) fprintf(stderr, "TIME %6.2f s  %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count(), what);
	};
	g_pore.load(root + "/pore_models/r10.4.1_400bps.nucleotide.9mer.model");
	Index index;
	std::cout << "Loading DNAscent index... " << std::flush;
	index.load(args.index);
	std::cout << "ok." << std::endl;
	mark("index loaded");
	Reference reference;
	std::cout << "Importing reference... " << std::flush;
	reference.load(args.ref);
	std::cout << "ok." << std::endl;

	//CNN: CUDA network on each GPU (several streams per GPU), or the TensorFlow model on the CPU
#ifdef DF_WITH_CUDA
	std::vector<std::unique_ptr<GpuNet>> gpuNets;
	const int streamsPerGpu = std::max(1, envInt("DF_GPU_STREAMS", 2));
	for (int g : args.gpus)
		for (int s = 0; s < streamsPerGpu; s++) gpuNets.emplace_back(new GpuNet(root + "/models/detect_BrdUEdU_r10_4_1.dfw", g));
#else
	struct NoGpu { void runJobs(std::vector<Job *> &){} };
	std::vector<std::unique_ptr<NoGpu>> gpuNets;
#endif
	mark("reference loaded");
	//without --GPU: our CPU network (in a TF=1 build, DF_CPU_TF=1 runs the TensorFlow model instead, for comparisons)
#ifdef DF_WITH_TF
	const bool cpuTF = envInt("DF_CPU_TF", 0);
	Model cpuModel;
#else
	const bool cpuTF = false;
#endif
	std::unique_ptr<CpuNet> cpuNet;
	if (not useGPU){
#ifdef DF_WITH_TF
		if (cpuTF) cpuModel = loadModel(root + "/dnn_models/detect_model_BrdUEdU_DNAr10_4_1/", "serving_default_input_1", "serving_default_input_2", "serving_default_input_3", Device::CPU, 0, args.threads);
#endif
		if (not cpuTF){
			cpuNet.reset(new CpuNet(root + "/models/detect_BrdUEdU_r10_4_1.dfw"));
			if (stats) fprintf(stderr, "CPU network: %s\n", cpuNet->name());
		}
	}

	mark("CNN ready");
	//output + log
	Output out;
	if (not out.open(args.out, std::max(1, envInt("DF_GZ_THREADS", 4)))){ std::cerr << "cannot open " << args.out << std::endl; return 1; }
	{
		auto t = std::time(nullptr);
		auto tm = *std::localtime(&t);
		std::ostringstream oss;
		oss << std::put_time(&tm, "%d/%m/%Y %H:%M:%S");
		std::ostringstream h;
		h << "#Alignment " << args.bam << "\n#Genome " << args.ref << "\n#Index " << args.index << "\n#Threads " << args.threads
		  << "\n#Compute " << (useGPU ? "GPU" : "CPU") << "\n#Mode CNN\n#MappingQuality " << args.minQ << "\n#MappingLength " << args.minL
		  << "\n#SystemStartTime " << oss.str() << "\n#Software " << root << "\n#Version 4.2.1-fast\n#Commit DNAscent_fast\n"
		  //column names: one '>' line per alignment (space-separated), then one tab-separated line per thymidine
		  //(probabilities of EdU and BrdU, 9-mer on the read's strand)
		  << "#Columns >readID contig refStart refEnd strand" << (args.readCoords ? " readStart readEnd" : "") << "\n"
		  << "#Columns refPosition\tprobEdU\tprobBrdU\t9mer\n";
		out.write(h.str());
	}
	std::string logName = args.out.substr(0, args.out.rfind(".detect")) + ".detect.log";
	std::ofstream logfile(logName);
	std::mutex logMtx;

	htsFile *bam = sam_open(args.bam.c_str(), "r");
	if (not bam){ std::cerr << "cannot open " << args.bam << std::endl; return 1; }
	bam_hdr_t *hdr = sam_hdr_read(bam);

	//progress: total counted in the background (the original pre-scans the whole BAM first)
	std::atomic<long> total(-1), done(0), failed(0);
	std::thread counter([&](){
		htsFile *f = sam_open(args.bam.c_str(), "r");
		bam_hdr_t *h = sam_hdr_read(f);
		bam1_t *r = bam_init1();
		long n = 0;
		while (sam_read1(f, h, r) >= 0) if (passesFilter(r, args.minQ, args.minL)) n++;
		bam_destroy1(r); bam_hdr_destroy(h); hts_close(f);
		total = n;
	});

	pod5Init();

	//pod5 groups: reads are processed group of pod5 files by group, each group small enough for the page cache, so
	//the pod5 files are read from memory instead of at random from disk (whole run: one pass per group over the BAM).
	//--pod5-cache GB (default: 60% of the memory available to the job); 0 = no grouping.
	int nGroups = 1;
	std::vector<uint16_t> fileGroup(index.files.size(), 0);
	{
		const double cacheGB = args.pod5CacheGB >= 0 ? args.pod5CacheGB : 0.6 * memoryLimit() / (1ull << 30);
		const unsigned long long cache = (unsigned long long) (cacheGB * (1ull << 30));
		unsigned long long total = 0, inGroup = 0;
		std::vector<unsigned long long> sizes(index.files.size(), 0);
		for (size_t f = 0; f < index.files.size(); f++){ struct stat st; if (stat(index.files[f].c_str(), &st) == 0) sizes[f] = st.st_size; total += sizes[f]; }
		if (cache > 0 and total > cache){
			int g = 0;
			for (size_t f = 0; f < index.files.size(); f++){   //files in index order (sorted by name), greedy
				if (inGroup > 0 and inGroup + sizes[f] > cache){ g++; inGroup = 0; }
				fileGroup[f] = (uint16_t) std::min(g, 0xfffe);
				inGroup += sizes[f];
			}
			nGroups = std::min(g, 0xfffe) + 1;
		}
		std::cout << "pod5 files: " << index.files.size() << ", " << std::fixed << std::setprecision(0) << total / 1e9 << " GB";
		if (nGroups > 1) std::cout << ", read in " << nGroups << " groups of at most " << cacheGB << " GB (--pod5-cache)";
		std::cout << std::defaultfloat << std::endl;
	}
	const bool noShare = envInt("DF_NO_SHARE", 0);

	//GPU pass size and queue bound, in positions (a pass needs ~5 kB of GPU memory per position)
	const size_t gpuBatch = std::max(1, envInt("DF_GPU_BATCH", 262144));
	//work items: the consecutive alignments of one read (one item per alignment with a coordinate-sorted BAM)
	Queue<std::vector<bam1_t *>> work(std::max(64u, 8 * args.threads));
	Queue<Job *> written;
	GpuQueue gpuQueue(4 * gpuBatch * std::max<size_t>(1, gpuNets.size()));

	std::atomic<long> nCpu(0), nGpu(0);
	//time accounting (seconds summed over threads) and positions, for the end-of-run summary
	std::atomic<double> tPrep(0), tCpuCnn(0), tGpuRun(0), tWaitWork(0), tWaitGpuQueue(0), tWaitPop(0), tPush(0);
	std::atomic<long long> posCpu(0), posGpu(0);
	auto addTime = [](std::atomic<double> &a, double v){ double o = a.load(); while (not a.compare_exchange_weak(o, o + v)); };
	auto secsSince = [](std::chrono::steady_clock::time_point t0){ return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

	//writer
	std::thread writer([&](){
		Job *j;
		auto last = std::chrono::steady_clock::now();
		while (written.pop(j)){
			out.write(j->output);
			delete j;
			done++;
			auto now = std::chrono::steady_clock::now();
			if (now - last > std::chrono::milliseconds(500)){
				last = now;
				long t = total;
				double el = std::chrono::duration<double>(now - tStart).count();
				std::cout << "\r" << done << "/" << (t < 0 ? std::string("?") : std::to_string(t)) << " reads  failed: " << failed
				          << "  " << std::fixed << std::setprecision(0) << done / el << " reads/s   " << std::flush;
			}
		}
	});

	//GPU dispatchers: one per GpuNet (stream); while one pass runs on the GPU, the others gather
	//their next batch or format their outputs
	std::vector<std::thread> dispatchers;
	const auto linger = std::chrono::microseconds(1000 * envInt("DF_GPU_LINGER_MS", 5));
	std::atomic<long> gpuPasses(0);
	for (auto &net : gpuNets){
		dispatchers.emplace_back([&, n = net.get()](){
			std::vector<Job *> batch;
			auto td0 = std::chrono::steady_clock::now(); double myRun = 0; int myPasses = 0;
			while (true){
				batch.clear();
				auto tp0 = std::chrono::steady_clock::now();
				if (not gpuQueue.popBatch(batch, gpuBatch, linger)) break;
				addTime(tWaitPop, secsSince(tp0));
				auto tr0 = std::chrono::steady_clock::now();
				n->runJobs(batch);
				addTime(tGpuRun, secsSince(tr0)); myRun += secsSince(tr0); myPasses++;
				auto tw0 = std::chrono::steady_clock::now();
				for (Job *j : batch){ posGpu += j->N; written.push(j); }
				addTime(tPush, secsSince(tw0));
				nGpu += batch.size();
				gpuPasses++;
			}
			if (stats) fprintf(stderr, "DISPATCHER started %.2f s, ran %.2f s in %d passes, ended %.2f s\n", std::chrono::duration<double>(td0 - tStart).count(), myRun, myPasses, secsSince(tStart));
		});
	}

	//preprocessing workers
	std::vector<std::thread> workers;
	for (unsigned w = 0; w < args.threads; w++){
		workers.emplace_back([&](){
			//lower priority than the GPU dispatchers and TF's GPU threads, so a saturated CPU
			//never delays feeding the GPU
#ifdef __linux__
			setpriority(PRIO_PROCESS, (id_t) syscall(SYS_gettid), envInt("DF_WORKER_NICE", 5));
#endif
			std::vector<bam1_t *> item;
			std::vector<Job *> one(1);
			while (true){
				auto tw0 = std::chrono::steady_clock::now();
				if (not work.pop(item)) break;
				addTime(tWaitWork, secsSince(tw0));
				//the alignments of one read in a row: the read's signal and events are computed once (DF_NO_SHARE=1: every time)
				size_t maxBases = 0;
				for (bam1_t *r : item) maxBases = std::max<size_t>(maxBases, r->core.l_qseq);
				for (size_t k = 0; k < item.size(); k++){
				bam1_t *rec = item[k];
				setPrepContext(k + 1 < item.size() and not noShare, maxBases);
				Job *job = new Job;
				auto tp0 = std::chrono::steady_clock::now();
				PrepResult pr = preprocess(rec, hdr, index, reference, *job);
				addTime(tPrep, secsSince(tp0));
				bam_destroy1(rec);
				if (pr.status != PrepStatus::OK){
					if (not pr.message.empty()){ std::lock_guard<std::mutex> l(logMtx); logfile << pr.message << "\n"; }
					if (pr.status == PrepStatus::FAILED) failed++;
					job->output.clear();
					written.push(job);  //counted as processed, writes nothing
					continue;
				}
				if (useGPU){
					auto tq0 = std::chrono::steady_clock::now();
					gpuQueue.push(job);
					addTime(tWaitGpuQueue, secsSince(tq0));
				}
				else{
					one[0] = job;
					auto tc0 = std::chrono::steady_clock::now();
					if (cpuNet) cpuNet->run(*job);
#ifdef DF_WITH_TF
					else runJobs(cpuModel, one);
#endif
					addTime(tCpuCnn, secsSince(tc0));
					posCpu += job->N;
					nCpu++;
					written.push(job);
				}
				}
			}
		});
	}

	//reader: one pass over the BAM per group of pod5 files (see pod5Groups); in each pass, only the alignments of reads
	//in that group's files go to the workers, so the pod5 files being read fit in the page cache. Consecutive alignments
	//of the same read form one work item.
	{
		std::vector<uint16_t> recGroup;   //per BAM record, from the first pass: its group, or NONE (filtered out)
		const uint16_t NONE = 0xffff;
		for (int g = 0; g < nGroups; g++){
			htsFile *in = bam;
			if (g > 0){
				in = sam_open(args.bam.c_str(), "r");
				if (not in){ std::cerr << "cannot open " << args.bam << std::endl; std::_Exit(1); }
				bam_hdr_t *h = sam_hdr_read(in);
				bam_hdr_destroy(h);
			}
			hts_set_threads(in, std::max(1, envInt("DF_BAM_THREADS", 8)));
			auto tg0 = std::chrono::steady_clock::now();
			size_t idx = 0, pushed = 0;
			std::vector<bam1_t *> cur;
			bam1_t *rec = bam_init1();
			while (sam_read1(in, hdr, rec) >= 0){
				uint16_t grp;
				if (g == 0){
					grp = NONE;
					if (passesFilter(rec, args.minQ, args.minL)){
						grp = 0;
						if (nGroups > 1){   //the read's pod5 file (its parent's for a split read); a read missing from the index goes to the first pass
							std::string fetch = bam_get_qname(rec);
							if (uint8_t *pi = bam_aux_get(rec, "pi")){ std::string pv = bam_aux2Z(pi); if (not pv.empty()) fetch = pv; }
							if (const IndexEntry *e = index.find(fetch)) grp = fileGroup[e->fileId];
						}
					}
					if (nGroups > 1) recGroup.push_back(grp);
				}
				else grp = recGroup[idx];
				idx++;
				if (grp != g) continue;
				if (not cur.empty() and strcmp(bam_get_qname(cur.back()), bam_get_qname(rec)) != 0){ work.push(std::move(cur)); cur.clear(); }
				cur.push_back(rec); rec = bam_init1(); pushed++;
			}
			if (not cur.empty()) work.push(std::move(cur));
			bam_destroy1(rec);
			if (g > 0) hts_close(in);
			if (stats) fprintf(stderr, "GROUP %d/%d: %zu alignments queued, BAM pass %.1f s\n", g + 1, nGroups, pushed, secsSince(tg0));
		}
	}
	work.close();
	mark("BAM read");
	for (auto &t : workers) t.join();
	mark("preprocessing done");
	gpuQueue.close();
	for (auto &t : dispatchers) t.join();
	mark("GPU done");
	written.close();
	writer.join();
	counter.join();
	mark("output written");

	double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
	std::cout << "\r" << done << "/" << total << " reads  failed: " << failed << "  " << std::fixed << std::setprecision(1) << el << " s            " << std::endl;

	if (envInt("DF_STATS", 0))
		fprintf(stderr, "STATS workers waiting: for reads %.1f thread-s, on the full GPU queue %.1f thread-s | dispatchers: waiting for jobs %.2f s, pushing output %.2f s\n", tWaitWork.load(), tWaitGpuQueue.load(), tWaitPop.load(), tPush.load()),
		fprintf(stderr, "STATS prep %.1f thread-s | cpu cnn %ld reads, %.1f thread-s, %lld pos (%.2f us/pos) | gpu %ld reads in %ld passes, %.1f s summed over streams, %lld pos (%.3f us/pos)\n",
		        tPrep.load(), (long) nCpu, tCpuCnn.load(), (long long) posCpu, posCpu ? 1e6 * tCpuCnn.load() / posCpu : 0.0,
		        (long) nGpu, (long) gpuPasses, tGpuRun.load(), (long long) posGpu, posGpu ? 1e6 * tGpuRun.load() / posGpu : 0.0);
	printPrepProfile();
	if (cpuNet) cpuNet->report();
	out.close();
	logfile.close();
	pod5Terminate();
	bam_hdr_destroy(hdr);
	hts_close(bam);
	//TF sessions are left to process exit (closing them races TF's own teardown)
	_exit(0);
}
