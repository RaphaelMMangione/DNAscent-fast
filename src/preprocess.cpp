//----------------------------------------------------------
// DNAscent_fast: per-read preprocessing (signal -> CNN input tensors).
// Derived from DNAscent (Boemo group), GPL-3.0. Each numbered step below names
// the original function it reproduces; floating-point expressions keep the
// original operand types and evaluation order so results are bit-identical.
//----------------------------------------------------------

#include "core.h"
#include "pod5_format/c_api.h"
#include "scrappie/event_detection.h"
#include <deque>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <map>
#include <cstring>
#include <iostream>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <optional>
#include <charconv>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace df {

PoreModel g_pore;

//---------------------------------------------------------------- loaders

void PoreModel::load(const std::string &path){

	std::ifstream file(path);
	if (not file.is_open()) throw std::runtime_error("cannot open pore model " + path);

	//same parse as import_poreModel_staticStdv: key = text before the first tab, mean = atof(rest)
	std::map<std::string, double> byKmer;
	std::string line;
	while (std::getline(file, line)){
		if (line[0] == '#') continue;
		size_t tab = line.find('\t');
		std::string key = line.substr(0, tab);
		line.erase(0, tab + 1);
		byKmer[key] = atof(line.c_str());
	}
	mean.assign(1u << (2 * K), 0.0);
	for (auto &kv : byKmer) mean[kmerIndex(kv.first.c_str(), K)] = kv.second;
}

void Reference::load(const std::string &path){

	std::ifstream file(path);
	if (not file.is_open()) throw std::runtime_error("cannot open reference " + path);

	std::string line, name, seq;
	auto flush = [&](){
		if (not name.empty()){
			std::transform(seq.begin(), seq.end(), seq.begin(), ::toupper);
			contigs[name] = std::move(seq);
		}
		seq.clear();
	};
	while (std::getline(file, line)){
		if (not line.empty() and line.back() == '\r') line.pop_back();
		if (not line.empty() and line[0] == '>'){
			flush();
			size_t end = line.find_first_of(" \t", 1);
			name = line.substr(1, end == std::string::npos ? std::string::npos : end - 1);
		}
		else seq += line;
	}
	flush();
}

std::string reverseComplement(const std::string &s){

	std::string out(s.size(), 'N');
	for (size_t i = 0; i < s.size(); i++){
		char c = s[s.size() - 1 - i], r;
		switch (c){
			case 'A': r = 'T'; break;  case 'T': r = 'A'; break;
			case 'G': r = 'C'; break;  case 'C': r = 'G'; break;
			case 'U': r = 'A'; break;  case 'Y': r = 'R'; break;
			case 'R': r = 'Y'; break;  case 'K': r = 'M'; break;
			case 'M': r = 'K'; break;  case 'B': r = 'V'; break;
			case 'D': r = 'H'; break;  case 'H': r = 'D'; break;
			case 'V': r = 'B'; break;  case 'N': r = 'N'; break;
			case 'W': r = 'W'; break;  case 'S': r = 'S'; break;
			default:
				std::cerr << "Exiting with error.  Invalid character " << c << " passed to reverse complement function - must be IUPAC character." << std::endl;
				exit(EXIT_FAILURE);
		}
		out[i] = r;
	}
	return out;
}

//---------------------------------------------------------------- log-space helpers (probability.cpp)

struct NegativeLog : public std::exception {
	const char *what() const throw() override { return "Negative value passed to natural log function."; }
};

static inline double eln(double x){
	if (x == 0.0) return NAN;
	else if (x > 0.0) return log(x);
	throw NegativeLog();
}
static inline double eexp(double x){ return std::isnan(x) ? 0.0 : exp(x); }
static inline double lnSum(double a, double b){
	if (std::isnan(a) || std::isnan(b)){
		if (std::isnan(a) && std::isnan(b)) return NAN;
		return std::isnan(a) ? b : a;
	}
	if (a > b) return a + eln(1.0 + eexp(b - a));
	return b + eln(1.0 + eexp(a - b));
}
static inline double lnProd(double a, double b){
	if (std::isnan(a) || std::isnan(b)) return NAN;
	return a + b;
}
//lnGreaterThan: NaN behaves as log(0)
static inline bool lnGT(double a, double b){
	if (std::isnan(a)) return false;
	if (std::isnan(b)) return true;
	return a > b;
}
static inline double normalPDF(double mu, double sigma, double x){
	return ( 1.0/sqrt( 2.0*pow( sigma, 2.0 )*M_PI ) )*exp( -pow( x - mu , 2.0 )/( 2.0*pow( sigma, 2.0 ) ) );
}

//---------------------------------------------------------------- per-read working state

namespace {

struct Pod5Cache {
	std::unordered_map<uint32_t, Pod5FileReader_t *> readers;
	std::deque<uint32_t> order;  //opening order, oldest first
	void closeAll(){
		for (auto &kv : readers) pod5_close_and_free_reader(kv.second);
		readers.clear(); order.clear();
	}
};
thread_local Pod5Cache tl_pod5;
//open pod5 files kept per worker thread; each costs one file descriptor (set from the open-file limit in main)
unsigned pod5ReadersPerThread = 8;

struct Scratch {
	std::vector<int16_t> samples;
	std::vector<double> raw;
	std::vector<double> evMean;
	std::vector<size_t> evRawBegin, evRawEnd;
	std::vector<unsigned> ranksQuery, ranksRef;
	std::vector<float> bands;
	std::vector<double> xRev, muQuery;
	std::vector<uint8_t> trace;
	std::vector<std::pair<int,int>> bandLL;
	std::vector<std::pair<int,int>> eventAlignment;  //(event, kmer)
	std::vector<double> cleanedSignals, signalBuffer;
	std::vector<unsigned> cleanedRanks;
	std::vector<double> slopes, tsx, tsy, intercepts;
	std::vector<uint32_t> radixHist;
	std::vector<uint64_t> radixCand;
	std::vector<int> queryToRef;
	//viterbi
	std::vector<double> I_prev, M_prev, D_prev, I_curr, M_curr, D_curr;
	std::vector<uint8_t> btI, btM, btD;
	std::vector<unsigned> vKmerIdx;
	std::vector<double> vMu, vMatch;
	std::vector<std::pair<char,int>> states;
	std::vector<double> snipMeans;
	std::vector<int> snipEvents;
	//aligned positions, indexed by reference index
	std::vector<uint16_t> apCount;
	std::vector<float> apSamples;
	std::vector<unsigned> apQuery, apCoord, apKmerPos;
};
thread_local Scratch tl;

//Scratch buffers grow to the largest read a thread has seen; in v1.1 they never shrank, so on a whole run each of
//the 48 threads ended up holding GB-sized banded-alignment/Viterbi buffers for its longest read until the run was
//OOM-killed. After each read, buffers above DF_SCRATCH_KEEP_MB (default 64 MB) are released.
const size_t scratchKeepBytes = (size_t) (getenv("DF_SCRATCH_KEEP_MB") ? atol(getenv("DF_SCRATCH_KEEP_MB")) : 64) << 20;
template<class T> void releaseIfLarge(std::vector<T> &v){ if (v.capacity() * sizeof(T) > scratchKeepBytes) std::vector<T>().swap(v); }
//Memory gate for very long reads: preprocessing needs ~170 bytes per signal sample (a 1.7 Mb read: ~4 GB), mostly the banded
//alignment; supplementary alignments are hard-clipped but still use the read's whole signal.
//A read needing more than GATE_MIN reserves that amount from a budget shared by all threads before it starts,
//and gives it back once its buffers are released, so long reads wait for each other instead of all allocating
//at once (v1.2 reached 94 GB on 40 such reads with 48 threads). A read larger than the whole budget runs alone.
class MemoryGate {
	std::mutex m;
	std::condition_variable cv;
	size_t capacity = (size_t) 32 << 30, used = 0;
public:
	void setCapacity(size_t c){ std::lock_guard<std::mutex> l(m); capacity = std::max<size_t>(c, 1); }
	size_t acquire(size_t n){
		std::unique_lock<std::mutex> l(m);
		n = std::min(n, capacity);
		cv.wait(l, [&]{ return used == 0 or used + n <= capacity; });
		used += n;
		return n;
	}
	void release(size_t n){ { std::lock_guard<std::mutex> l(m); used -= n; } cv.notify_all(); }
} gate;
const size_t GATE_MIN = (size_t) 64 << 20;
thread_local size_t tlGateHeld = 0;

//Signal kept between consecutive alignments of the same read (see setPrepContext): the pod5 signal and its events
//depend only on the read, so the next alignment reuses them. Valid while tlKeepSignal was set by the previous call.
struct SignalKey {
	bool valid = false;
	uint32_t fileId = 0, batch = 0, row = 0;
	int length = 0, trim = 0, start = 0;
	bool split = false;
	size_t etn = 0;
	bool same(const SignalKey &o) const {
		return valid and o.valid and o.fileId == fileId and o.batch == batch and o.row == row and o.length == length and o.trim == trim and o.start == start and o.split == split;
	}
};
thread_local SignalKey tlSig;
std::atomic<long> signalReused(0);
thread_local bool tlKeepSignal = false;
thread_local size_t tlItemMaxBases = 0;

struct ScratchTrim { ~ScratchTrim(){
	if (not tlKeepSignal){   //the read's signal and events are no longer needed (else kept for its next alignment)
		releaseIfLarge(tl.samples);
		releaseIfLarge(tl.raw);
		releaseIfLarge(tl.evMean);
		releaseIfLarge(tl.evRawBegin);
		releaseIfLarge(tl.evRawEnd);
		tlSig.valid = false;
	}
	releaseIfLarge(tl.ranksQuery);
	releaseIfLarge(tl.ranksRef);
	releaseIfLarge(tl.bands);
	releaseIfLarge(tl.xRev);
	releaseIfLarge(tl.muQuery);
	releaseIfLarge(tl.trace);
	releaseIfLarge(tl.bandLL);
	releaseIfLarge(tl.eventAlignment);
	releaseIfLarge(tl.cleanedSignals);
	releaseIfLarge(tl.signalBuffer);
	releaseIfLarge(tl.cleanedRanks);
	releaseIfLarge(tl.slopes);
	releaseIfLarge(tl.tsx);
	releaseIfLarge(tl.tsy);
	releaseIfLarge(tl.intercepts);
	releaseIfLarge(tl.radixHist);
	releaseIfLarge(tl.radixCand);
	releaseIfLarge(tl.queryToRef);
	releaseIfLarge(tl.I_prev);
	releaseIfLarge(tl.M_prev);
	releaseIfLarge(tl.D_prev);
	releaseIfLarge(tl.I_curr);
	releaseIfLarge(tl.M_curr);
	releaseIfLarge(tl.D_curr);
	releaseIfLarge(tl.btI);
	releaseIfLarge(tl.btM);
	releaseIfLarge(tl.btD);
	releaseIfLarge(tl.vKmerIdx);
	releaseIfLarge(tl.vMu);
	releaseIfLarge(tl.vMatch);
	releaseIfLarge(tl.states);
	releaseIfLarge(tl.snipMeans);
	releaseIfLarge(tl.snipEvents);
	releaseIfLarge(tl.apCount);
	releaseIfLarge(tl.apSamples);
	releaseIfLarge(tl.apQuery);
	releaseIfLarge(tl.apCoord);
	releaseIfLarge(tl.apKmerPos);
	if (tlGateHeld and not tlKeepSignal){ gate.release(tlGateHeld); tlGateHeld = 0; }   //after the buffers above are freed
} };

struct Scalings { double shift, scale, eventsPerBase = 0.0; };

//optional per-stage thread time (DF_PREP_PROF=1), summed over threads
enum Stage { ST_SIGNAL, ST_EVENTS, ST_SCALING, ST_BANDED, ST_THEILSEN, ST_VITERBI, ST_EVENTALIGN, ST_TENSORS, ST_N };
const char *stageNames[ST_N] = {"signal", "events", "ranks+quantiles", "banded", "theil-sen", "viterbi", "eventalign (rest)", "tensors"};
const bool prepProf = getenv("DF_PREP_PROF") and atoi(getenv("DF_PREP_PROF"));
std::atomic<long long> stageNs[ST_N];
thread_local long long tlViterbiNs = 0;
struct StageTimer {
	Stage st; std::chrono::steady_clock::time_point t0;
	explicit StageTimer(Stage s) : st(s) { if (prepProf) t0 = std::chrono::steady_clock::now(); }
	~StageTimer(){
		if (not prepProf) return;
		long long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
		stageNs[st] += ns;
		if (st == ST_VITERBI) tlViterbiNs += ns;
	}
};

struct ReadData {
	std::string basecall, refSeq;
	CoordMap refToQuery;
	int refStart, refEnd;
	bool isReverse;
	Scalings sc;
};

}

void pod5Init(){ pod5_init(); }
void setPrepMemory(size_t bytes){ gate.setCapacity(bytes); }
void setPrepContext(bool keepSignal, size_t itemMaxBases){ tlKeepSignal = keepSignal; tlItemMaxBases = itemMaxBases; }
static bool gReadCoords = false;
void setReadCoords(bool on){ gReadCoords = on; }
void setPod5ReadersPerThread(unsigned n){ pod5ReadersPerThread = std::max(1u, n); }
void pod5Terminate(){ pod5_terminate(); }

//---------------------------------------------------------------- 1. CIGAR (parseCigar)

static void parseCigar(bam1_t *record, CoordMap &ref2query, std::vector<int> &query2ref, int &refStart, int &refEnd){

	refStart = record->core.pos;
	int queryPosition = 0, refPosition = 0;
	const uint32_t *cigar = bam_get_cigar(record);
	int n = record->core.n_cigar;
	query2ref.assign(record->core.l_qseq + 1, -1);

	auto setQ = [&](int q, int j){
		if (q >= (int) query2ref.size()) query2ref.resize(q + 1, -1);
		query2ref[q] = j;
	};
	for (int c = 0; c < n; c++){
		int i = bam_is_rev(record) ? n - 1 - c : c;
		const int op = bam_cigar_op(cigar[i]);
		const int ol = bam_cigar_oplen(cigar[i]);
		if (op == BAM_CMATCH or op == BAM_CEQUAL or op == BAM_CDIFF){
			for (int j = refPosition; j < refPosition + ol; j++){ ref2query.set(j, queryPosition); setQ(queryPosition, j); queryPosition++; }
			refPosition += ol;
		}
		else if (op == BAM_CDEL or op == BAM_CREF_SKIP){
			for (int j = refPosition; j < refPosition + ol; j++){ ref2query.set(j, queryPosition); setQ(queryPosition, j); }
			refPosition += ol;
		}
		else if (op == BAM_CSOFT_CLIP or op == BAM_CINS){
			for (int j = refPosition; j < refPosition + ol; j++){ ref2query.set(j, queryPosition); setQ(queryPosition, j); queryPosition++; }
		}
	}
	refEnd = refStart + refPosition;
}

static std::string querySequence(bam1_t *record){

	std::string seq(record->core.l_qseq, 'N');
	uint8_t *s = bam_get_seq(record);
	for (int i = 0; i < record->core.l_qseq; i++){
		switch (bam_seqi(s, i)){
			case 1: seq[i] = 'A'; break; case 2: seq[i] = 'C'; break;
			case 4: seq[i] = 'G'; break; case 8: seq[i] = 'T'; break;
			case 15: seq[i] = 'N'; break;
			default: throw std::runtime_error("bad base in BAM sequence");
		}
	}
	return seq;
}

//---------------------------------------------------------------- 2. signal (pod5_getSignal)

static void loadSignal(const Index &index, const IndexEntry &ie, int signalLength, int signalTrim, int signalStartCoord, bool split, size_t basecallLen, size_t refLen){

	Pod5FileReader_t *file;
	auto it = tl_pod5.readers.find(ie.fileId);
	if (it != tl_pod5.readers.end()) file = it->second;
	else{
		while (not tl_pod5.order.empty() and tl_pod5.readers.size() >= pod5ReadersPerThread){
			pod5_close_and_free_reader(tl_pod5.readers[tl_pod5.order.front()]);
			tl_pod5.readers.erase(tl_pod5.order.front());
			tl_pod5.order.pop_front();
		}
		const std::string &path = index.files[ie.fileId];
		file = pod5_open_file(path.c_str());
		if (not file){
			//out of file descriptors: free this thread's and retry once
			tl_pod5.closeAll();
			file = pod5_open_file(path.c_str());
		}
		if (not file){
			//never skip reads silently because a pod5 file cannot be opened: stop the run
			std::string err = pod5_get_error_string();
			std::cerr << std::endl << "Error: cannot open pod5 file " << path << ": " << err << std::endl;
			if (err.find("Too many open files") != std::string::npos)
				std::cerr << "The limit on open files is too low; run 'ulimit -n 65536' in this terminal and restart." << std::endl;
			std::cerr << "Stopping: no read was skipped because of this error, but the output is incomplete." << std::endl;
			std::_Exit(1);
		}
		tl_pod5.readers[ie.fileId] = file;
		tl_pod5.order.push_back(ie.fileId);
	}

	Pod5ReadRecordBatch_t *batch = nullptr;
	if (pod5_get_read_batch(&batch, file, ie.batch) != POD5_OK) throw std::runtime_error("pod5: failed to get batch");
	uint16_t version = 0;
	ReadBatchRowInfo_t rd;
	if (pod5_get_read_batch_row_info_data(batch, ie.row, READ_BATCH_ROW_INFO_VERSION, &rd, &version) != POD5_OK){
		pod5_free_read_batch(batch);
		throw std::runtime_error("pod5: failed to get read row");
	}
	size_t count = 0;
	pod5_get_read_complete_sample_count(file, batch, ie.row, &count);
	//working memory of this read's preprocessing, reserved before anything large is allocated: per signal sample 10 bytes
	//(int16 + double) and ~0.25 events (~60 bytes with the event table, ~570 bytes of banded alignment); per base of the
	//(possibly hard-clipped) sequence, banded alignment; per reference position, the samples kept for the CNN. The whole
	//signal is used even by a hard-clipped supplementary alignment.
	{
		size_t need = count * 170 + std::max(basecallLen, tlItemMaxBases) * 600 + refLen * (RAWDEPTH * sizeof(float) + 16);
		if (need > GATE_MIN and not tlGateHeld) tlGateHeld = gate.acquire(need);
	}
	tl.samples.resize(count);
	pod5_get_read_complete_signal(file, batch, ie.row, count, tl.samples.data());
	pod5_free_read_batch(batch);

	if (count == 0) throw std::runtime_error("empty signal in pod5 file");

	//pA conversion in float, as the original, stored as double
	size_t b = 0, e = count;
	if (signalLength > 0){
		if (split){ b = signalStartCoord + signalTrim; e = signalStartCoord + signalLength; }
		else { b = signalTrim; e = signalLength; }
		e = std::min(e, count);
		b = std::min(b, e);
	}
	float off = (float) rd.calibration_offset, scale = (float) rd.calibration_scale;
	tl.raw.resize(e - b);
	for (size_t i = b; i < e; i++) tl.raw[i - b] = ((float) tl.samples[i] + off) * scale;
}

//---------------------------------------------------------------- 3. events (normaliseEvents, first half)

static size_t detectEvents(){

	event_table et = detect_events(tl.raw.data(), tl.raw.size(), event_detection_defaults);
	size_t etn = et.n;

	tl.evMean.clear(); tl.evRawBegin.clear(); tl.evRawEnd.clear();
	unsigned int rawStart = 0;
	double mean = 0.;
	for (unsigned int i = 0; i < et.n; i++){
		if (et.event[i].mean > 0.){
			if (i > 0){
				size_t endIncl = std::min((size_t) (et.event[i].start - 1), tl.raw.size() - 1);
				tl.evMean.push_back(mean);
				tl.evRawBegin.push_back(rawStart);
				tl.evRawEnd.push_back(rawStart <= endIncl ? endIncl + 1 : rawStart);
				mean = et.event[i].mean;
				rawStart = et.event[i].start;
			}
		}
	}
	free(et.event);
	return etn;
}

//---------------------------------------------------------------- 4. quantile scaling (estimateScaling_quantiles)

static std::vector<double> quantileMedians(std::vector<double> data, int nq){
	std::sort(data.begin(), data.end());
	std::vector<double> out;
	unsigned int n = data.size() / nq;
	for (int i = 0; i < nq; i++) out.push_back(data[(i*n + (i+1)*n)/2]);
	return out;
}

static Scalings quantileScaling(){

	std::vector<double> modelMeans;
	modelMeans.reserve(tl.ranksRef.size());
	for (unsigned r : tl.ranksRef) modelMeans.push_back(g_pore.mean[r]);

	std::vector<double> sq = quantileMedians(tl.evMean, 10);
	std::vector<double> mq = quantileMedians(modelMeans, 10);

	//linear_regression(x = model quantiles, y = signal quantiles)
	double sum_x = 0., sum_x2 = 0., sum_y = 0., sum_xy = 0.;
	int n = sq.size();
	for (int i = 0; i < n; i++){
		sum_x = sum_x + mq[i];
		sum_x2 = sum_x2 + mq[i]*mq[i];
		sum_y = sum_y + sq[i];
		sum_xy = sum_xy + mq[i]*sq[i];
	}
	double slope = (n * sum_xy - sum_x * sum_y)/(n * sum_x2 - sum_x * sum_x);
	double intercept = (sum_y - slope * sum_x)/n;
	Scalings s;
	s.shift = intercept;
	s.scale = slope;
	return s;
}

//---------------------------------------------------------------- 5. adaptive banded alignment (nanopolish, via DNAscent)

struct BandConsts { double sigma, emitConst, step, stay, skip; };

#if defined(__x86_64__)
//CPU features, read once: one binary uses AVX-512 where the node has it and AVX2 elsewhere
//DF_NO_AVX512=1 forces the AVX2 path (tests)
static const bool cpuHasAvx512 = __builtin_cpu_supports("avx512f") and __builtin_cpu_supports("avx512vl") and __builtin_cpu_supports("avx512bw")
                                  and not (getenv("DF_NO_AVX512") and atoi(getenv("DF_NO_AVX512")));
static const bool cpuHasAvx2 = __builtin_cpu_supports("avx2");

//Banded-alignment cells [offset, max_offset) of one band, several at a time; returns the first cell not done.
//Every lane does the scalar loop's operations, in the same order and types (results are bit-identical).
__attribute__((target("avx512f,avx512vl,avx512bw")))
static int bandFillAvx512(const BandConsts &bc, const double *xr, const double *mq, const float *prev, const float *prev2, float *cur, uint8_t *ctr,
                          int offset, int max_offset, int dU, int dL, int dD){
	const uint8_t FROM_U = 1, FROM_L = 2;
	const __m512d vSigma = _mm512_set1_pd(bc.sigma), vC = _mm512_set1_pd(bc.emitConst);
	const __m512d vStep = _mm512_set1_pd(bc.step), vStay = _mm512_set1_pd(bc.stay), vSkip = _mm512_set1_pd(bc.skip);
	const __m256 vHalf = _mm256_set1_ps(-0.5f);
	const __m256i vU = _mm256_set1_epi32(FROM_U), vL = _mm256_set1_epi32(FROM_L);
	for (; offset + 8 <= max_offset; offset += 8){
		__m512d x = _mm512_loadu_pd(xr + offset), mu = _mm512_loadu_pd(mq + offset);
		__m256 a = _mm512_cvtpd_ps(_mm512_div_pd(_mm512_sub_pd(x, mu), vSigma));
		__m256 sq = _mm256_mul_ps(_mm256_mul_ps(vHalf, a), a);
		__m512d em = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_add_pd(vC, _mm512_cvtps_pd(sq))));
		__m256 up = _mm256_loadu_ps(prev + offset + dU);
		__m256 left = _mm256_loadu_ps(prev + offset + dL);
		__m256 diag = _mm256_loadu_ps(prev2 + offset + dD);
		__m256 sd = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_cvtps_pd(diag), vStep), em));
		__m256 su = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_add_pd(_mm512_cvtps_pd(up), vStay), em));
		__m256 sl = _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(left), vSkip));
		__m256 mx = sd;
		__m256i from = _mm256_setzero_si256();  //FROM_D
		mx = _mm256_blendv_ps(mx, su, _mm256_cmp_ps(su, mx, _CMP_GT_OQ));
		from = _mm256_blendv_epi8(from, vU, _mm256_castps_si256(_mm256_cmp_ps(mx, su, _CMP_EQ_OQ)));
		mx = _mm256_blendv_ps(mx, sl, _mm256_cmp_ps(sl, mx, _CMP_GT_OQ));
		from = _mm256_blendv_epi8(from, vL, _mm256_castps_si256(_mm256_cmp_ps(mx, sl, _CMP_EQ_OQ)));
		_mm256_storeu_ps(cur + offset, mx);
		_mm_storel_epi64((__m128i *) (ctr + offset), _mm256_cvtepi32_epi8(from));
	}
	return offset;
}

//the same, 4 cells at a time with AVX2
__attribute__((target("avx2")))
static int bandFillAvx2(const BandConsts &bc, const double *xr, const double *mq, const float *prev, const float *prev2, float *cur, uint8_t *ctr,
                        int offset, int max_offset, int dU, int dL, int dD){
	const __m256d vSigma = _mm256_set1_pd(bc.sigma), vC = _mm256_set1_pd(bc.emitConst);
	const __m256d vStep = _mm256_set1_pd(bc.step), vStay = _mm256_set1_pd(bc.stay), vSkip = _mm256_set1_pd(bc.skip);
	const __m128 vHalf = _mm_set1_ps(-0.5f);
	const __m128i vU = _mm_set1_epi32(1), vL = _mm_set1_epi32(2);
	for (; offset + 4 <= max_offset; offset += 4){
		__m256d x = _mm256_loadu_pd(xr + offset), mu = _mm256_loadu_pd(mq + offset);
		__m128 a = _mm256_cvtpd_ps(_mm256_div_pd(_mm256_sub_pd(x, mu), vSigma));
		__m128 sq = _mm_mul_ps(_mm_mul_ps(vHalf, a), a);
		__m256d em = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd(vC, _mm256_cvtps_pd(sq))));
		__m128 up = _mm_loadu_ps(prev + offset + dU);
		__m128 left = _mm_loadu_ps(prev + offset + dL);
		__m128 diag = _mm_loadu_ps(prev2 + offset + dD);
		__m128 sd = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_cvtps_pd(diag), vStep), em));
		__m128 su = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_add_pd(_mm256_cvtps_pd(up), vStay), em));
		__m128 sl = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_cvtps_pd(left), vSkip));
		__m128 mx = sd;
		__m128i from = _mm_setzero_si128();  //FROM_D
		mx = _mm_blendv_ps(mx, su, _mm_cmp_ps(su, mx, _CMP_GT_OQ));
		from = _mm_blendv_epi8(from, vU, _mm_castps_si128(_mm_cmp_ps(mx, su, _CMP_EQ_OQ)));
		mx = _mm_blendv_ps(mx, sl, _mm_cmp_ps(sl, mx, _CMP_GT_OQ));
		from = _mm_blendv_epi8(from, vL, _mm_castps_si128(_mm_cmp_ps(mx, sl, _CMP_EQ_OQ)));
		_mm_storeu_ps(cur + offset, mx);
		__m128i b = _mm_packus_epi16(_mm_packs_epi32(from, from), _mm_setzero_si128());   //4 x int32 (0..2) -> 4 bytes
		int32_t four = _mm_cvtsi128_si32(b);
		memcpy(ctr + offset, &four, 4);
	}
	return offset;
}
#endif

static bool bandedAlign(ReadData &rd, const std::vector<int> &queryToRef){

	const size_t n_events = tl.evMean.size();
	const size_t n_kmers = rd.basecall.size() - K + 1;
	const uint8_t FROM_D = 0, FROM_U = 1, FROM_L = 2;
	const double min_average_log_emission = -6.0;
	const int max_gap_threshold = 5;
	const int bandwidth = 100;
	const int half_bandwidth = bandwidth / 2;

	double events_per_kmer = (double)n_events / n_kmers;
	double p_stay = 1 - (1 / (events_per_kmer + 1));
	double epsilon = 1e-30;
	double lp_skip = log(epsilon);
	double lp_stay = log(p_stay);
	double lp_step = log(1.0 - exp(lp_skip) - exp(lp_stay));
	double lp_trim = log(0.01);

	size_t n_rows = n_events + 1, n_cols = n_kmers + 1, n_bands = n_rows + n_cols;

	//each band is stored with PAD cells of -INFINITY on both sides: a neighbour outside the band
	//(the original's offset range checks) then reads -INFINITY without a branch
	const int PAD = 8, BS = bandwidth + 2 * PAD;
	tl.bands.assign(n_bands * BS, -INFINITY);
	tl.trace.assign(n_bands * bandwidth, 0);
	tl.bandLL.resize(n_bands);
	float *bands = tl.bands.data() + PAD;  //bands[band * BS + offset], offset in [-PAD, bandwidth + PAD)
	uint8_t *trace = tl.trace.data();
	auto &LL = tl.bandLL;  //(event_idx, kmer_idx) of each band's lower-left cell

	//logProbabilityMatch: x per event and mu per kmer are the same doubles the original computes
	const double shift = rd.sc.shift, scale = rd.sc.scale;
	const double sigma = g_pore.sigma;
	const double lnSigma = eln(sigma);
	static const float log_inv_sqrt_2pi = log(0.3989422804014327);
	auto emission = [&](unsigned kmerRank, size_t ev) -> float {
		double mu = g_pore.mean[kmerRank];
		double x = (tl.evMean[ev] - shift)/scale;
		float a = (x - mu) / sigma;
		double thymProb = log_inv_sqrt_2pi - lnSigma + (-0.5f * a * a);
		return thymProb;
	};

	//per-read tables for the vectorised fill: scaled event means in reverse order (the event index
	//decreases along a band) and each query k-mer's model mean; same doubles as emission()
	tl.xRev.resize(n_events);
	for (size_t e = 0; e < n_events; e++) tl.xRev[n_events - 1 - e] = (tl.evMean[e] - shift)/scale;
	tl.muQuery.resize(n_kmers);
	for (size_t k = 0; k < n_kmers; k++) tl.muQuery[k] = g_pore.mean[tl.ranksQuery[k]];
	const double emitConst = log_inv_sqrt_2pi - lnSigma;  //first two terms of emission(), same evaluation order

	LL[0] = {half_bandwidth - 1, -1 - half_bandwidth};
	LL[1] = {LL[0].first + 1, LL[0].second};
	int start_cell_offset = -1 - LL[0].second;
	bands[0 * BS + start_cell_offset] = 0.0f;
	int first_trim_offset = LL[1].first - 0;
	bands[1 * BS + first_trim_offset] = lp_trim;
	trace[1 * bandwidth + first_trim_offset] = FROM_U;

	const unsigned *kq = tl.ranksQuery.data();

	for (size_t band_idx = 2; band_idx < n_bands; ++band_idx){

		float *prev = bands + (band_idx - 1) * BS;
		float *prev2 = bands + (band_idx - 2) * BS;
		float *cur = bands + band_idx * BS;
		uint8_t *ctr = trace + band_idx * bandwidth;

		float ll = prev[0];
		float ur = prev[bandwidth - 1];
		bool ll_ob = ll == -INFINITY;
		bool ur_ob = ur == -INFINITY;
		bool right;
		if (ll_ob && ur_ob) right = band_idx % 2 == 1;
		else right = ll < ur;

		if (right) LL[band_idx] = {LL[band_idx - 1].first, LL[band_idx - 1].second + 1};
		else LL[band_idx] = {LL[band_idx - 1].first + 1, LL[band_idx - 1].second};

		const int llE = LL[band_idx].first, llK = LL[band_idx].second;

		int trim_offset = -1 - llK;
		if (trim_offset >= 0 && trim_offset < bandwidth){
			int event_idx = llE - trim_offset;
			if (event_idx >= 0 && event_idx < (int) n_events){
				cur[trim_offset] = lp_trim * (event_idx + 1);
				ctr[trim_offset] = FROM_U;
			}
			else cur[trim_offset] = -INFINITY;
		}

		int kmer_min_offset = 0 - llK;
		int kmer_max_offset = (int) n_kmers - llK;
		int event_min_offset = llE - ((int) n_events - 1);
		int event_max_offset = llE - (-1);

		int min_offset = std::max(kmer_min_offset, event_min_offset);
		min_offset = std::max(min_offset, 0);
		int max_offset = std::min(kmer_max_offset, event_max_offset);
		max_offset = std::min(max_offset, bandwidth);

		const int pE = LL[band_idx - 1].first, pK = LL[band_idx - 1].second;
		const int p2K = LL[band_idx - 2].second;

		//neighbours are at a fixed shift along the band (|shift| <= 1, within PAD)
		const int dU = pE - llE + 1, dL = llK - 1 - pK, dD = llK - 1 - p2K;
		int offset = min_offset;
		//vectorised cells (AVX-512 or AVX2, chosen at run time), then the scalar loop for the rest
		{
			BandConsts bc{sigma, emitConst, lp_step, lp_stay, lp_skip};
			const double *xr = tl.xRev.data() + (n_events - 1 - llE);
			const double *mq = tl.muQuery.data() + llK;
#if defined(__x86_64__)
			if (cpuHasAvx512) offset = bandFillAvx512(bc, xr, mq, prev, prev2, cur, ctr, offset, max_offset, dU, dL, dD);
			else if (cpuHasAvx2) offset = bandFillAvx2(bc, xr, mq, prev, prev2, cur, ctr, offset, max_offset, dU, dL, dD);
#endif
		}
		for (; offset < max_offset; ++offset){
			int event_idx = llE - offset;
			int kmer_idx = llK + offset;
			unsigned kmer_rank = kq[kmer_idx];

			float up = prev[offset + dU];
			float left = prev[offset + dL];
			float diag = prev2[offset + dD];

			float lp_emission = emission(kmer_rank, event_idx);

			float score_d = diag + lp_step + lp_emission;
			float score_u = up + lp_stay + lp_emission;
			float score_l = left + lp_skip;

			float max_score = score_d;
			uint8_t from = FROM_D;
			max_score = score_u > max_score ? score_u : max_score;
			from = max_score == score_u ? FROM_U : from;
			max_score = score_l > max_score ? score_l : max_score;
			from = max_score == score_l ? FROM_L : from;

			cur[offset] = max_score;
			ctr[offset] = from;
		}
	}

	//backtrack
	double sum_emission = 0.;
	double n_aligned_events = 0;
	float max_score = -INFINITY;
	int curr_event_idx = 0;
	int curr_kmer_idx = n_kmers - 1;

	for (unsigned int event_idx = 0; event_idx < n_events; ++event_idx){
		unsigned int band_idx = (event_idx + 1) + (curr_kmer_idx + 1);
		int offset = LL[band_idx].first - event_idx;
		if (offset >= 0 && offset < bandwidth){
			float s = bands[band_idx * BS + offset] + (n_events - event_idx) * lp_trim;
			if (s > max_score){
				max_score = s;
				curr_event_idx = event_idx;
			}
		}
	}

	auto &ea = tl.eventAlignment;
	ea.clear();
	tl.signalBuffer.clear(); tl.cleanedRanks.clear(); tl.cleanedSignals.clear();
	int curr_gap = 0, max_gap = 0;

	while (curr_kmer_idx >= 0 && curr_event_idx >= 0){

		ea.push_back({curr_event_idx, curr_kmer_idx});

		unsigned kmer_rank = kq[curr_kmer_idx];
		float logProbability = emission(kmer_rank, curr_event_idx);
		sum_emission += logProbability;
		n_aligned_events += 1;

		int band_idx = (curr_event_idx + 1) + (curr_kmer_idx + 1);
		int offset = LL[band_idx].first - curr_event_idx;
		uint8_t from = trace[band_idx * bandwidth + offset];

		if (from == FROM_D){
			tl.signalBuffer.push_back(tl.evMean[curr_event_idx]);
			if (tl.signalBuffer.size() > 0 and curr_kmer_idx < (int) queryToRef.size() and queryToRef[curr_kmer_idx] >= 0){
				unsigned posOnRef = queryToRef[curr_kmer_idx];
				if (posOnRef < tl.ranksRef.size()){
					tl.cleanedRanks.push_back(tl.ranksRef[posOnRef]);
					double total = 0.0;
					for (double v : tl.signalBuffer) total += v;
					tl.cleanedSignals.push_back(total / (double) tl.signalBuffer.size());
				}
			}
			tl.signalBuffer.clear();
			curr_kmer_idx -= 1;
			curr_event_idx -= 1;
			curr_gap = 0;
		}
		else if (from == FROM_U){
			tl.signalBuffer.push_back(tl.evMean[curr_event_idx]);
			curr_event_idx -= 1;
			curr_gap = 0;
		}
		else{
			curr_kmer_idx -= 1;
			curr_gap += 1;
			max_gap = std::max(curr_gap, max_gap);
		}
	}
	std::reverse(ea.begin(), ea.end());

	if (ea.empty()) return false;
	double avg_log_emission = sum_emission / n_aligned_events;
	bool spanned = ea.front().second == 0 && ea.back().second == (int) n_kmers - 1;
	if (avg_log_emission < min_average_log_emission || !spanned || max_gap > max_gap_threshold) return false;
	if (tl.cleanedSignals.size() < 100 or tl.cleanedRanks.size() < 100) return false;
	return true;
}

//---------------------------------------------------------------- 6. Theil-Sen refinement (estimateScaling_theilSen)

//the original's median: std::sort, then the middle element (estimateScaling_theilSen). With NaNs
//the comparison is not a strict weak order and the sorted order depends on the algorithm, so the
//original call is kept for that case. A NaN median gives NaN scalings: the original then aborts the
//whole run (uncaught NegativeLog in Viterbi); here the read fails QC instead.
static double sortedMiddleOriginal(std::vector<double> &v, size_t k){
	std::sort(v.begin(), v.end());
	return v[k];
}
static double nthElement(std::vector<double> &v, size_t k){
	std::nth_element(v.begin(), v.begin() + k, v.end());
	return v[k];
}

//k-th smallest of NaN-free data: the element std::sort puts at rank k, found by a radix select on
//the order-preserving integer image of the doubles (one histogram pass over the top 16 bits, then
//nth_element on the one bucket that holds rank k). -0.0 sorts before +0.0 here while std::sort
//treats them as equal; the two compare equal, so every use of the result is unaffected.
static double kthSmallest(const std::vector<double> &v, size_t k){
	const size_t n = v.size();
	if (n < 4096){
		std::vector<double> c(v);
		return nthElement(c, k);
	}
	auto key = [](double d){ uint64_t b; std::memcpy(&b, &d, 8); return (b >> 63) ? ~b : (b | 0x8000000000000000ULL); };
	auto &hist = tl.radixHist;
	hist.assign(1 << 16, 0);
	for (size_t i = 0; i < n; i++) hist[key(v[i]) >> 48]++;
	size_t bucket = 0, below = 0;
	while (below + hist[bucket] <= k) below += hist[bucket++];
	auto &cand = tl.radixCand;
	cand.clear();
	for (size_t i = 0; i < n; i++){ uint64_t kk = key(v[i]); if ((kk >> 48) == bucket) cand.push_back(kk); }
	std::nth_element(cand.begin(), cand.begin() + (k - below), cand.end());
	uint64_t kk = cand[k - below];
	uint64_t b = (kk >> 63) ? (kk & 0x7fffffffffffffffULL) : ~kk;
	double d; std::memcpy(&d, &b, 8);
	return d;
}

static Scalings theilSen(Scalings s){

	std::vector<double> &signals = tl.cleanedSignals;
	std::vector<unsigned> &ranks = tl.cleanedRanks;
	size_t maxPoints = 1000, trimSize = 50, minLength = 100;

	if (ranks.size() < minLength) return s;
	if (ranks.size() < 1000) trimSize = 5;

	size_t effectiveSize = signals.size() - 2*trimSize;
	size_t skipInterval = 1;
	size_t numPoints = effectiveSize;
	if (effectiveSize > maxPoints){
		skipInterval = effectiveSize/maxPoints;
		numPoints = maxPoints;
	}

	auto &x = tl.tsx; auto &y = tl.tsy;
	x.clear(); y.clear();
	size_t i = trimSize;
	for (size_t j = 0; j < numPoints; j++){
		x.push_back( (signals[i]-s.shift)/s.scale );
		y.push_back( g_pore.mean[ranks[i]] );
		i += skipInterval;
	}

	//all pairwise slopes, in the original order
	auto &slopes = tl.slopes;
	const size_t np = x.size();
	slopes.resize(np * (np - 1) / 2);
	bool anyNaN = false;
	{
		double *out = slopes.data();
		for (size_t a = 0; a < np; a++){
			const double xa = x[a], ya = y[a];
			const size_t m = np - a - 1;
			const double *xb = x.data() + a + 1, *yb = y.data() + a + 1;
			bool nan = false;
			for (size_t j = 0; j < m; j++){
				double dy = ya - yb[j];
				double dx = xa - xb[j];
				double sl = dy /dx;
				out[j] = sl;
				nan |= sl != sl;
			}
			anyNaN |= nan;
			out += m;
		}
	}
	double slope_median = anyNaN ? sortedMiddleOriginal(slopes, slopes.size() / 2) : kthSmallest(slopes, slopes.size() / 2);

	auto &intercepts = tl.intercepts;
	intercepts.clear();
	for (size_t a = 0; a < x.size(); a++) intercepts.push_back( y[a] - slope_median*x[a] );
	//at most 1000 values: the original's sort, which stays exact even with NaNs
	double intercept_median = sortedMiddleOriginal(intercepts, intercepts.size() / 2);

	Scalings p;
	if (slope_median == 0.){ p.shift = -1.; p.scale = -1.; return p; }
	double scale_correlation = 1. / slope_median;
	double shift_correlation = -intercept_median / slope_median;
	p.shift = s.shift + (shift_correlation * s.scale);
	p.scale = s.scale * scale_correlation;
	return p;
}

//---------------------------------------------------------------- 7. Viterbi (builtinViterbi)

struct HMMConsts {
	double externalD2D, externalD2M1, externalI2M1, externalM12D, internalM12I, internalI2I;
	double internalM12M1, externalM12M1, externalM12M1orD, externalOrInternalM12M1;
};

static HMMConsts hmmConsts(double eventsPerBase){
	HMMConsts h;
	h.externalD2D = eln(0.3);
	h.externalD2M1 = eln(0.7);
	h.externalI2M1 = eln(0.999);
	h.externalM12D = eln(0.0025);
	h.internalM12I = eln(0.001);
	h.internalI2I = eln(0.001);
	h.internalM12M1 = eln(1. - (1./eventsPerBase));
	h.externalM12M1 = eln(1.0 - h.externalM12D - h.internalM12I - h.internalM12M1);
	h.externalM12M1orD = lnSum( h.externalM12M1, h.externalM12D );
	h.externalOrInternalM12M1 = lnSum( h.externalM12M1, h.internalM12M1 );
	return h;
}

//first-maximum selection with NaN = log(0), as lnVecMax/lnArgMax
#define PICK2(a,b) do{ best = (a); arg = 0; if (lnGT((b), best)){ best = (b); arg = 1; } }while(0)
#define PICK3(a,b,c) do{ PICK2(a,b); if (lnGT((c), best)){ best = (c); arg = 2; } }while(0)
#define PICK4(a,b,c,d) do{ PICK3(a,b,c); if (lnGT((d), best)){ best = (d); arg = 3; } }while(0)

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512vl,avx512bw")))
static inline void pickAvx512(__m512d &bst, __m512i &ag, __m512d b, int64_t code){
	__mmask8 m = _mm512_cmp_pd_mask(b, b, _CMP_ORD_Q) & (_mm512_cmp_pd_mask(bst, bst, _CMP_UNORD_Q) | _mm512_cmp_pd_mask(b, bst, _CMP_GT_OQ));
	bst = _mm512_mask_blend_pd(m, bst, b);
	ag = _mm512_mask_blend_epi64(m, ag, _mm512_set1_epi64(code));
}
__attribute__((target("avx2")))
static inline void pickAvx2(__m256d &bst, __m256d &ag, __m256d b, double code){
	__m256d m = _mm256_and_pd(_mm256_cmp_pd(b, b, _CMP_ORD_Q), _mm256_or_pd(_mm256_cmp_pd(bst, bst, _CMP_UNORD_Q), _mm256_cmp_pd(b, bst, _CMP_GT_OQ)));
	bst = _mm256_blendv_pd(bst, b, m);
	ag = _mm256_blendv_pd(ag, _mm256_set1_pd(code), m);
}
__attribute__((target("avx2")))
static inline void store4Avx2(uint8_t *dst, __m256d ag){   //argmax codes 0..3 held as doubles -> 4 bytes
	__m128i v = _mm256_cvtpd_epi32(ag);
	v = _mm_packus_epi16(_mm_packs_epi32(v, v), _mm_setzero_si128());
	int32_t four = _mm_cvtsi128_si32(v);
	memcpy(dst, &four, 4);
}

//Viterbi states [i, n) of one column for I and M, several at a time; returns the first state not done.
//lnGT(b, best) = !isnan(b) && (isnan(best) || b > best), first maximum kept: same result as the scalar PICK2/PICK4.
__attribute__((target("avx512f,avx512vl,avx512bw")))
static size_t viterbiColAvx512(const HMMConsts &h, double insProb, const double *match, const double *I_prev, const double *M_prev, const double *D_prev,
                               double *I_curr, double *M_curr, uint8_t *bI, uint8_t *bM, size_t i, size_t n){
	const __m512d cI2I = _mm512_set1_pd(h.internalI2I), cM12I = _mm512_set1_pd(h.internalM12I), cIns = _mm512_set1_pd(insProb);
	const __m512d cI2M1 = _mm512_set1_pd(h.externalI2M1), cExtM = _mm512_set1_pd(h.externalM12M1);
	const __m512d cIntM = _mm512_set1_pd(h.internalM12M1), cD2M1 = _mm512_set1_pd(h.externalD2M1);
	auto pick = pickAvx512;
	for (; i + 8 <= n; i += 8){
		__m512d mp = _mm512_loadu_pd(match + i);
		__m512d Ip = _mm512_loadu_pd(&I_prev[i]), Mp = _mm512_loadu_pd(&M_prev[i]);
		__m512d Ip1 = _mm512_loadu_pd(&I_prev[i-1]), Mp1 = _mm512_loadu_pd(&M_prev[i-1]), Dp1 = _mm512_loadu_pd(&D_prev[i-1]);

		__m512d bst = _mm512_add_pd(_mm512_add_pd(Ip, cI2I), cIns);
		__m512i ag = _mm512_setzero_si512();
		pick(bst, ag, _mm512_add_pd(_mm512_add_pd(Mp, cM12I), cIns), 1);
		_mm512_storeu_pd(&I_curr[i], bst);
		_mm_storel_epi64((__m128i *) (bI + i), _mm512_cvtepi64_epi8(ag));

		bst = _mm512_add_pd(_mm512_add_pd(Ip1, cI2M1), mp);
		ag = _mm512_setzero_si512();
		pick(bst, ag, _mm512_add_pd(_mm512_add_pd(Mp1, cExtM), mp), 1);
		pick(bst, ag, _mm512_add_pd(_mm512_add_pd(Mp, cIntM), mp), 2);
		pick(bst, ag, _mm512_add_pd(_mm512_add_pd(Dp1, cD2M1), mp), 3);
		_mm512_storeu_pd(&M_curr[i], bst);
		_mm_storel_epi64((__m128i *) (bM + i), _mm512_cvtepi64_epi8(ag));
	}
	return i;
}

//the same, 4 states at a time with AVX2
__attribute__((target("avx2")))
static size_t viterbiColAvx2(const HMMConsts &h, double insProb, const double *match, const double *I_prev, const double *M_prev, const double *D_prev,
                             double *I_curr, double *M_curr, uint8_t *bI, uint8_t *bM, size_t i, size_t n){
	const __m256d cI2I = _mm256_set1_pd(h.internalI2I), cM12I = _mm256_set1_pd(h.internalM12I), cIns = _mm256_set1_pd(insProb);
	const __m256d cI2M1 = _mm256_set1_pd(h.externalI2M1), cExtM = _mm256_set1_pd(h.externalM12M1);
	const __m256d cIntM = _mm256_set1_pd(h.internalM12M1), cD2M1 = _mm256_set1_pd(h.externalD2M1);
	auto pick = pickAvx2;
	auto store4 = store4Avx2;
	for (; i + 4 <= n; i += 4){
		__m256d mp = _mm256_loadu_pd(match + i);
		__m256d Ip = _mm256_loadu_pd(&I_prev[i]), Mp = _mm256_loadu_pd(&M_prev[i]);
		__m256d Ip1 = _mm256_loadu_pd(&I_prev[i-1]), Mp1 = _mm256_loadu_pd(&M_prev[i-1]), Dp1 = _mm256_loadu_pd(&D_prev[i-1]);

		__m256d bst = _mm256_add_pd(_mm256_add_pd(Ip, cI2I), cIns);
		__m256d ag = _mm256_setzero_pd();
		pick(bst, ag, _mm256_add_pd(_mm256_add_pd(Mp, cM12I), cIns), 1.0);
		_mm256_storeu_pd(&I_curr[i], bst);
		store4(bI + i, ag);

		bst = _mm256_add_pd(_mm256_add_pd(Ip1, cI2M1), mp);
		ag = _mm256_setzero_pd();
		pick(bst, ag, _mm256_add_pd(_mm256_add_pd(Mp1, cExtM), mp), 1.0);
		pick(bst, ag, _mm256_add_pd(_mm256_add_pd(Mp, cIntM), mp), 2.0);
		pick(bst, ag, _mm256_add_pd(_mm256_add_pd(Dp1, cD2M1), mp), 3.0);
		_mm256_storeu_pd(&M_curr[i], bst);
		store4(bM + i, ag);
	}
	return i;
}
#endif

//fills tl.states with (label, position) in path order
static void viterbi(const std::vector<double> &obs, const char *seq, size_t seqLen, const Scalings &sc, const HMMConsts &h){

	const size_t n = seqLen - K + 1;
	const size_t T = obs.size();
	const size_t W = T + 1;  //columns

	tl.vMu.resize(n);
	for (size_t i = 0; i < n; i++) tl.vMu[i] = g_pore.mean[kmerIndex(seq + i, K)];
	const double sigma = g_pore.sigma;

	//normalPDF's constant factors, with the same operations (pow(s, 2.0) is compiled as s*s)
	const double pdfNorm = 1.0/sqrt( 2.0*pow( sigma, 2.0 )*M_PI );
	const double pdfDenom = 2.0*pow( sigma, 2.0 );

	auto &I_prev = tl.I_prev, &M_prev = tl.M_prev, &D_prev = tl.D_prev;
	auto &I_curr = tl.I_curr, &M_curr = tl.M_curr, &D_curr = tl.D_curr;
	I_prev.assign(n, NAN); M_prev.assign(n, NAN); D_prev.assign(n, NAN);
	//every *_curr entry and every backtrace entry of columns >= 1 is written before it is read
	I_curr.resize(n); M_curr.resize(n); D_curr.resize(n);
	//backtraces are column-major (bt[col * n + i]) so a column is written contiguously
	tl.btI.resize(n * W); tl.btM.resize(n * W); tl.btD.resize(n * W);
	uint8_t *btI = tl.btI.data(), *btM = tl.btM.data(), *btD = tl.btD.data();
	tl.vMatch.resize(n);
	double *match = tl.vMatch.data();

	double start_curr = NAN, start_prev = 0.0;
	const double insProb = 0.0;
	double best; int arg;

	D_prev[0] = lnProd(start_prev, h.externalM12D);
	for (size_t i = 1; i < n; i++) D_prev[i] = D_prev[i-1] + h.externalD2D;

	for (size_t t = 0; t < T; t++){

		const size_t col = t + 1;
		const double x = (obs[t] - sc.shift)/sc.scale;
		uint8_t *bI = btI + col * n, *bM = btM + col * n, *bD = btD + col * n;

		//eln(normalPDF(mu_i, sigma, x)) for the column, same operations as normalPDF
		for (size_t i = 0; i < n; i++) match[i] = eln( pdfNorm*exp( -pow( x - tl.vMu[i], 2.0 )/pdfDenom ) );

		double matchProb = match[0];

		PICK3(I_prev[0] + h.internalI2I + insProb, M_prev[0] + h.internalM12I + insProb, start_prev + h.internalM12I + insProb);
		I_curr[0] = best; bI[0] = arg;

		PICK2(M_prev[0] + h.internalM12M1 + matchProb, start_prev + h.externalOrInternalM12M1 + matchProb);
		M_curr[0] = best; bM[0] = arg;

		D_curr[0] = lnProd(NAN, h.externalM12D);

		size_t i = 1;
#if defined(__x86_64__)
		//several states at a time (AVX-512 or AVX2, chosen at run time), then the scalar loop for the rest
		if (cpuHasAvx512) i = viterbiColAvx512(h, insProb, match, I_prev.data(), M_prev.data(), D_prev.data(), I_curr.data(), M_curr.data(), bI, bM, i, n);
		else if (cpuHasAvx2) i = viterbiColAvx2(h, insProb, match, I_prev.data(), M_prev.data(), D_prev.data(), I_curr.data(), M_curr.data(), bI, bM, i, n);
#endif
		for (; i < n; i++){

			matchProb = match[i];

			PICK2(I_prev[i] + h.internalI2I + insProb, M_prev[i] + h.internalM12I + insProb);
			I_curr[i] = best; bI[i] = arg;

			PICK4(I_prev[i-1] + h.externalI2M1 + matchProb,
			      M_prev[i-1] + h.externalM12M1 + matchProb,
			      M_prev[i] + h.internalM12M1 + matchProb,
			      D_prev[i-1] + h.externalD2M1 + matchProb);
			M_curr[i] = best; bM[i] = arg;
		}
		for (size_t i = 1; i < n; i++){
			PICK2(M_curr[i-1] + h.externalM12D, D_curr[i-1] + h.externalD2D);
			D_curr[i] = best; bD[i] = arg;
		}
		std::swap(I_prev, I_curr); std::swap(M_prev, M_curr); std::swap(D_prev, D_curr);
		start_prev = start_curr;
	}
	//after the loop the original reads *_curr, which it had copied into *_prev
	PICK3(D_prev[n-1], M_prev[n-1] + h.externalM12M1orD, I_prev[n-1] + h.externalI2M1);

	//state: type ('D','M','I'), index; -1 = start
	char type = arg == 0 ? 'D' : (arg == 1 ? 'M' : 'I');
	long idx = n - 1;
	size_t c = T;
	auto &states = tl.states;
	states.clear();
	while (idx != -1){
		states.push_back({type, (int) idx});
		char nt; long ni; size_t nc;
		if (c == 0){
			//column 0: deletions chain back to the start; any other state's backtrace entry is
			//the original's zero-initialised default, i.e. state 0 (= D_0) at column 0
			if (type == 'D'){ nt = 'D'; ni = idx == 0 ? -1 : idx - 1; nc = 0; }
			else { nt = 'D'; ni = 0; nc = 0; }
		}
		else if (type == 'I'){
			uint8_t a = btI[c * n + idx];
			nc = c - 1;
			if (a == 0){ nt = 'I'; ni = idx; }
			else if (a == 1){ nt = 'M'; ni = idx; }
			else { nt = 'D'; ni = -1; }
		}
		else if (type == 'M'){
			uint8_t a = btM[c * n + idx];
			nc = c - 1;
			if (idx == 0){
				if (a == 0){ nt = 'M'; ni = 0; } else { nt = 'D'; ni = -1; }
			}
			else{
				if (a == 0){ nt = 'I'; ni = idx - 1; }
				else if (a == 1){ nt = 'M'; ni = idx - 1; }
				else if (a == 2){ nt = 'M'; ni = idx; }
				else { nt = 'D'; ni = idx - 1; }
			}
		}
		else{
			nc = c;
			if (idx == 0){ nt = 'D'; ni = -1; }
			else{
				uint8_t a = btD[c * n + idx];
				ni = idx - 1;
				nt = a == 0 ? 'M' : 'D';
			}
		}
		type = nt; idx = ni; c = nc;
	}
	std::reverse(states.begin(), states.end());
}

//---------------------------------------------------------------- 8. event alignment (eventalign)

static bool referenceDefined(const char *s, size_t len){
	for (size_t i = 0; i < len; i++){
		char c = s[i];
		if (c != 'A' and c != 'T' and c != 'G' and c != 'C') return false;
	}
	return true;
}

//returns false if the read fails QC (insertion rate)
static bool eventalign(ReadData &rd){

	const std::string &refSeq = rd.refSeq;
	const size_t refLen = refSeq.size();
	const unsigned k = K;
	const unsigned totalWindowLength = WINDOW_ALIGN;
	HMMConsts h = hmmConsts(rd.sc.eventsPerBase);

	tl.apCount.assign(refLen, 0);
	tl.apSamples.resize(refLen * RAWDEPTH);
	tl.apQuery.resize(refLen); tl.apCoord.resize(refLen); tl.apKmerPos.resize(refLen);

	auto &ea = tl.eventAlignment;
	int readHead = 0, runningInsertions = 0;
	unsigned int reference_index = 0;

	while (reference_index < refLen - k + 1){

		double insRate = (runningInsertions) / double(readHead+1);
		if (insRate > 0.2) return false;

		unsigned int basesToEnd = refLen - reference_index;
		unsigned int windowLength = std::min(basesToEnd, totalWindowLength);

		if (basesToEnd > 1.5*totalWindowLength){
			const char *bs = refSeq.data() + reference_index;
			size_t bsLen = std::min((size_t) (1.5*windowLength), refLen - reference_index);
			if (not referenceDefined(bs, bsLen)){
				reference_index += windowLength;
				continue;
			}
			for (unsigned int i = windowLength; i < 1.5*windowLength - k - 1; i++){
				double m = g_pore.mean[kmerIndex(bs + i, k)];
				double mBack = g_pore.mean[kmerIndex(bs + i - 1, k)];
				double mFront = g_pore.mean[kmerIndex(bs + i + 1, k)];
				double gap1 = std::abs(m - mFront);
				double gap2 = std::abs(m - mBack);
				if (gap1 > 0.75 and gap2 > 0.75){
					windowLength = i + k;
					break;
				}
			}
		}

		const char *snippet = refSeq.data() + reference_index;
		if (not referenceDefined(snippet, windowLength)){
			reference_index += windowLength;
			continue;
		}

		//events aligned inside this window
		auto &means = tl.snipMeans; auto &evs = tl.snipEvents;
		means.clear(); evs.clear();
		bool firstMatch = true;
		for (unsigned int j = readHead; j < ea.size(); j++){
			unsigned lo = rd.refToQuery[reference_index];
			unsigned hi = rd.refToQuery[reference_index + windowLength - k + 1];
			if (lo <= (unsigned) ea[j].second and (unsigned) ea[j].second < hi){
				if (firstMatch){ readHead = j; firstMatch = false; }
				double event_mean = tl.evMean[ea[j].first];
				if (0. < event_mean and event_mean < 250.){
					means.push_back(event_mean);
					evs.push_back(ea[j].first);
				}
			}
			if ((unsigned) ea[j].second >= hi) break;
		}

		int querySpan = rd.refToQuery[reference_index + windowLength - k + 1] - rd.refToQuery[reference_index];
		(void) querySpan;

		if (means.size() < 2){
			reference_index += windowLength;
			continue;
		}

		int reference_coord;
		if (rd.isReverse) reference_coord = rd.refEnd - reference_index - k/2;
		else reference_coord = rd.refStart + reference_index + k/2;

		{ StageTimer stv(ST_VITERBI); viterbi(means, snippet, windowLength, rd.sc, h); }
		auto &states = tl.states;

		size_t lastM_ev = 0, lastM_ref = 0, evIdx = 0;
		for (auto &s : states){
			if (s.first == 'M'){ lastM_ev = evIdx; lastM_ref = s.second; }
			if (s.first != 'D') evIdx++;
		}

		evIdx = 0;
		for (auto &s : states){
			char label = s.first;
			int pos = s.second;
			if (label == 'D') continue;

			unsigned int event_coord;
			if (rd.isReverse) event_coord = reference_coord - pos - 1;
			else event_coord = reference_coord + pos;

			unsigned int event_indexRef = reference_index + pos + k/2;
			unsigned event_indexQuery = rd.refToQuery.at(event_indexRef);

			if (label == 'M'){
				if (evIdx >= evs.size()) throw std::out_of_range("vector::_M_range_check");
				int e = evs[evIdx];
				for (size_t ri = tl.evRawBegin[e]; ri < tl.evRawEnd[e]; ri++){
					double scaledEvent = (tl.raw[ri] - rd.sc.shift) / rd.sc.scale;
					uint16_t &cnt = tl.apCount[event_indexRef];
					if (cnt == 0){
						tl.apQuery[event_indexRef] = event_indexQuery;
						tl.apCoord[event_indexRef] = event_coord;
						tl.apKmerPos[event_indexRef] = reference_index + pos;
					}
					if (cnt < RAWDEPTH) tl.apSamples[event_indexRef * RAWDEPTH + cnt] = scaledEvent;
					if (cnt < 65535) cnt++;
				}
			}
			else if (label == 'I' and evIdx < lastM_ev){
				runningInsertions++;
			}
			evIdx++;
		}

		readHead += lastM_ev + 1;
		reference_index += lastM_ref + 1;
	}
	return true;
}

//---------------------------------------------------------------- driver

PrepResult preprocess(bam1_t *record, bam_hdr_t *hdr, const Index &index, const Reference &ref, Job &job){

	ScratchTrim trimOnReturn;  //release oversized scratch buffers whatever the exit path

	ReadData rd;
	job.readID = bam_get_qname(record);

	int signalLength = -1, signalTrim = 0, signalStartCoord = 0;
	std::string fetchID = job.readID;
	if (uint8_t *t = bam_aux_get(record, "ns")) signalLength = bam_aux2i(t);
	if (uint8_t *t = bam_aux_get(record, "ts")) signalTrim = bam_aux2i(t);
	if (uint8_t *pi = bam_aux_get(record, "pi")){
		if (uint8_t *sp = bam_aux_get(record, "sp")) signalStartCoord = bam_aux2i(sp);
		std::string p = bam_aux2Z(pi);
		if (p.size() > 0) fetchID = p;
	}

	std::vector<int> &queryToRef = tl.queryToRef;
	parseCigar(record, rd.refToQuery, queryToRef, rd.refStart, rd.refEnd);
	job.refStart = rd.refStart; job.refEnd = rd.refEnd;
	job.contig = hdr->target_name[record->core.tid];

	//part of the read in this alignment, on the original read (as sequenced): clips (soft or hard) before the first
	//base on the read and after it, bases on the read (M I = X); a reverse alignment starts after the right clip
	{
		const uint32_t *cig = bam_get_cigar(record);
		int clipL = 0, clipR = 0, onRead = 0;
		for (uint32_t i = 0; i < record->core.n_cigar; i++){
			int op = bam_cigar_op(cig[i]), len = bam_cigar_oplen(cig[i]);
			if (op == BAM_CSOFT_CLIP or op == BAM_CHARD_CLIP){ if (onRead == 0) clipL += len; else clipR += len; }
			else if (op == BAM_CMATCH or op == BAM_CINS or op == BAM_CEQUAL or op == BAM_CDIFF) onRead += len;
		}
		job.readStart = bam_is_rev(record) ? clipR : clipL;
		job.readEnd = job.readStart + onRead;
	}

	//same order of checks as the original read constructor: contig first, then index
	auto contig = ref.contigs.find(job.contig);
	if (contig == ref.contigs.end()){
		std::cerr << std::endl << "Error: contig '" << job.contig << "' found in BAM file but not in the reference genome." << std::endl;
		std::cerr << "Please check that the reference genome passed with -r matches the one used for alignment." << std::endl;
		exit(1);
	}
	const IndexEntry *ie = index.find(fetchID);
	if (not ie) return {PrepStatus::MISSING, "ReadID " + job.readID + " missing from index. Skipping."};
	rd.refSeq = contig->second.substr(rd.refStart, rd.refEnd - rd.refStart);
	rd.basecall = querySequence(record);
	rd.isReverse = bam_is_rev(record);
	if (rd.isReverse){
		rd.basecall = reverseComplement(rd.basecall);
		rd.refSeq = reverseComplement(rd.refSeq);
	}
	job.isReverse = rd.isReverse;
	job.strand = rd.isReverse ? "rev" : "fwd";

	try{
		SignalKey key;
		key.valid = true; key.fileId = ie->fileId; key.batch = ie->batch; key.row = ie->row;
		key.length = signalLength; key.trim = signalTrim; key.start = signalStartCoord; key.split = fetchID != job.readID;
		size_t etn;
		if (key.same(tlSig)){ etn = tlSig.etn; signalReused++; }   //same read as the previous alignment on this thread: signal and events reused
		else{
			tlSig.valid = false;
			{ StageTimer st(ST_SIGNAL); loadSignal(index, *ie, signalLength, signalTrim, signalStartCoord, key.split, rd.basecall.size(), rd.refSeq.size()); }
			{ StageTimer st(ST_EVENTS); etn = detectEvents(); }
			key.etn = etn;
			tlSig = key;
		}
		if (etn == 0) return {PrepStatus::FAILED, ""};

		std::optional<StageTimer> stq(std::in_place, ST_SCALING);
		size_t nq = rd.basecall.size() - K + 1;
		tl.ranksQuery.resize(nq);
		for (size_t i = 0; i < nq; i++) tl.ranksQuery[i] = kmerIndex(rd.basecall.data() + i, K);
		size_t nr = rd.refSeq.size() - K + 1;
		tl.ranksRef.resize(nr);
		for (size_t i = 0; i < nr; i++) tl.ranksRef[i] = kmerIndex(rd.refSeq.data() + i, K);

		rd.sc = quantileScaling();
		stq.reset();
		{ StageTimer st(ST_BANDED); if (not bandedAlign(rd, queryToRef)) return {PrepStatus::FAILED, ""}; }
		{ StageTimer st(ST_THEILSEN); rd.sc = theilSen(rd.sc); }
		if (rd.sc.shift == -1.) return {PrepStatus::FAILED, ""};
		rd.sc.eventsPerBase = (double) etn / (double) (rd.basecall.size() - K);
		//DF_DEBUG_READ=<read id>: print the scaling of one read (to compare with the original on problem reads)
		static const char *dbg = getenv("DF_DEBUG_READ");
		if (dbg and job.readID == dbg)
			fprintf(stderr, "DEBUG %s: events %zu, basecall %zu, eventsPerBase %.17g, shift %.17g, scale %.17g, cleaned %zu\n",
			        dbg, etn, rd.basecall.size(), rd.sc.eventsPerBase, rd.sc.shift, rd.sc.scale, tl.cleanedSignals.size());

		long long v0 = tlViterbiNs;
		auto ta = std::chrono::steady_clock::now();
		bool ok = eventalign(rd);
		if (prepProf) stageNs[ST_EVENTALIGN] += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ta).count() - (tlViterbiNs - v0);
		if (not ok) return {PrepStatus::FAILED, ""};
	}
	catch (std::exception &e){
		return {PrepStatus::FAILED, "ReadID " + job.readID + " failed QC (" + e.what() + "). Skipping."};
	}

	//aligned positions -> CNN tensors, ascending reference index (= the original's map order for both strands)
	StageTimer stt(ST_TENSORS);
	const size_t refLen = rd.refSeq.size();
	size_t N = 0;
	for (size_t i = 0; i < refLen; i++) if (tl.apCount[i]) N++;
	if (N == 0) return {PrepStatus::FAILED, ""};

	job.N = N;
	job.core.resize(N); job.residual.resize(N);
	job.signal.assign(N * RAWDEPTH, 0.f);
	job.refCoords.resize(N);
	job.kmers.resize(N * K);
	size_t p = 0;
	for (size_t i = 0; i < refLen; i++){
		if (not tl.apCount[i]) continue;
		const char *km = rd.refSeq.data() + tl.apKmerPos[i];
		job.core[p] = kmerIndex(km + 2, 5) + 1;
		char res[4] = {km[0], km[1], km[7], km[8]};
		job.residual[p] = kmerIndex(res, 4) + 1;
		unsigned c = std::min<unsigned>(tl.apCount[i], RAWDEPTH);
		std::copy(tl.apSamples.begin() + i * RAWDEPTH, tl.apSamples.begin() + i * RAWDEPTH + c, job.signal.begin() + p * RAWDEPTH);
		job.refCoords[p] = tl.apCoord[i];
		std::copy(km, km + K, job.kmers.begin() + p * K);
		p++;
	}
	return {PrepStatus::OK, ""};
}

void printPrepProfile(){
	if (not prepProf) return;
	double tot = 0; for (auto &x : stageNs) tot += x.load();
	fprintf(stderr, "PREP thread-s:");
	for (int i = 0; i < ST_N; i++) fprintf(stderr, " %s %.1f (%.0f%%) |", stageNames[i], stageNs[i] / 1e9, 100.0 * stageNs[i] / tot);
	fprintf(stderr, " signal reused for %ld alignments\n", signalReused.load());
}

//appends std::to_string(x) for a float x, i.e. printf("%f", (double) x): the exact binary value
//rounded half-to-even to 6 decimals. A float in [0, 2^24) is m * 2^-k exactly (m < 2^24), so
//x * 10^6 = m * 10^6 / 2^k is rounded with integer arithmetic. Other values (negative, NaN,
//huge) go through std::to_string. Checked against std::to_string on every float in [0, 1].
void appendFixed6(std::string &s, float x){
	uint32_t bits; std::memcpy(&bits, &x, 4);
	const int exp = (bits >> 23) & 0xff;
	if ((bits >> 31) or exp >= 127 + 24){ s += std::to_string(x); return; }
	uint64_t m = bits & 0x7fffff;
	int k;
	if (exp == 0) k = 149;  //subnormal: m * 2^-149
	else { m |= 0x800000; k = 150 - exp; }  //m * 2^(exp - 150)
	uint64_t q;
	if (k > 63) q = 0;  //x < 2^-39: rounds to 0
	else if (k <= 0) q = (m << -k) * 1000000;
	else {
		uint64_t n = m * 1000000;  //< 2^44
		q = n >> k;
		uint64_t r = n & ((1ULL << k) - 1), half = 1ULL << (k - 1);
		if (r > half or (r == half and (q & 1))) q++;
	}
	char buf[32];
	auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), q / 1000000);
	(void) ec;
	*end++ = '.';
	uint64_t f = q % 1000000;
	for (int i = 5; i >= 0; i--){ end[i] = (char) ('0' + f % 10); f /= 10; }
	s.append(buf, end + 6 - buf);
}

void formatOutput(Job &job, const float *out){

	std::string &s = job.output;
	s.clear();
	s += ">" + job.readID + " " + job.contig + " " + std::to_string(job.refStart) + " " + std::to_string(job.refEnd) + " " + job.strand;
	if (gReadCoords) s += " " + std::to_string(job.readStart) + " " + std::to_string(job.readEnd);
	s += "\n";

	//thymidine positions, in reference order on the forward strand and reversed on the reverse strand
	char num[16];
	auto line = [&](size_t p){
		const char *km = job.kmers.data() + p * K;
		auto [end, ec] = std::to_chars(num, num + sizeof(num), job.refCoords[p]);
		(void) ec;
		s.append(num, end - num); s += '\t';
		appendFixed6(s, out[p*3 + 2]); s += '\t';
		appendFixed6(s, out[p*3 + 1]); s += '\t';
		if (job.isReverse) s += reverseComplement(std::string(km, K));
		else s.append(km, K);
		s += '\n';
	};
	s.reserve(s.size() + job.N / 3 * 40);
	if (job.isReverse){ for (size_t p = job.N; p-- > 0;) if (job.kmers[p * K + 4] == 'T') line(p); }
	else { for (size_t p = 0; p < job.N; p++) if (job.kmers[p * K + 4] == 'T') line(p); }

	//tensors are no longer needed
	std::vector<float>().swap(job.core); std::vector<float>().swap(job.residual); std::vector<float>().swap(job.signal);
	std::vector<unsigned>().swap(job.refCoords); std::vector<char>().swap(job.kmers);
}

}
