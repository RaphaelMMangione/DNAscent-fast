//----------------------------------------------------------
// DNAscent_fast: streaming rewrite of `DNAscent detect`.
// Derived from DNAscent (Boemo group, University of Cambridge/Oxford), GPL-3.0.
// The numerical steps (event detection, scaling, banded alignment, Theil-Sen,
// Viterbi event alignment) reproduce the original operation-for-operation;
// only the data structures and the scheduling around them are new.
//----------------------------------------------------------

#ifndef DF_CORE_H
#define DF_CORE_H

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include "htslib/sam.h"

namespace df {

constexpr unsigned K = 9;            //k-mer length (R10.4.1 DNA)
constexpr unsigned HALF_K = K / 2;
constexpr unsigned RAWDEPTH = 20;    //raw samples per position fed to the CNN
constexpr unsigned WINDOW_ALIGN = 50;

//pore model: index -> mean (stdv is a fixed 0.14 for the static model)
struct PoreModel {
	std::vector<double> mean;  //4^9 entries
	double sigma = 0.14;
	void load(const std::string &path);
};
extern PoreModel g_pore;

//original kmer2index: A=0 T=1 G=2 C=3, anything else 0, last base least significant
inline unsigned baseCode(char c){
	switch (c){ case 'T': return 1; case 'G': return 2; case 'C': return 3; default: return 0; }
}
inline unsigned kmerIndex(const char *s, unsigned len){
	unsigned r = 0;
	for (unsigned i = 0; i < len; i++) r = r * 4 + baseCode(s[i]);
	return r;
}

std::string reverseComplement(const std::string &s);

//std::map<unsigned,unsigned> replacement that keeps the original's operator[] semantics
//(reading a missing key inserts 0) and .at() semantics (missing key throws)
struct CoordMap {
	std::vector<unsigned> val;
	std::vector<uint8_t> present;
	void set(size_t i, unsigned v){
		if (i >= val.size()){ val.resize(i + 1, 0); present.resize(i + 1, 0); }
		val[i] = v; present[i] = 1;
	}
	unsigned operator[](size_t i){
		if (i >= val.size()){ val.resize(i + 1, 0); present.resize(i + 1, 0); }
		present[i] = 1;
		return val[i];
	}
	unsigned at(size_t i) const {
		if (i >= val.size() or not present[i]) throw std::out_of_range("CoordMap::at");
		return val[i];
	}
	bool has(size_t i) const { return i < val.size() and present[i]; }
};

struct IndexEntry {
	uint32_t fileId;
	uint32_t batch;
	uint32_t row;
};

//read ID -> pod5 file/batch/row. UUID read IDs are kept as two 64-bit numbers in a sorted array (~32 bytes per read,
//so a whole run's index fits in memory), other IDs in a hash map.
struct Index {
	std::vector<std::string> files;
	void load(const std::string &path);
	const IndexEntry *find(const std::string &readID) const;   //nullptr if missing
	size_t size() const;
	struct UuidEntry { uint64_t hi, lo; IndexEntry e; };
private:
	std::vector<UuidEntry> uuids;
	std::unordered_map<std::string, IndexEntry> other;
};

//`DNAscent_fast index`
int indexMain(int argc, char **argv);

//everything the CNN needs for one read, plus what is needed to format its output
struct Job {
	std::string readID, contig, strand;
	int refStart = 0, refEnd = 0;
	int readStart = 0, readEnd = 0;     //part of the read in this alignment (original read orientation, 0-based, end excluded)
	bool isReverse = false;
	size_t N = 0;                       //positions
	std::vector<float> core, residual;  //N each
	std::vector<float> signal;          //N * RAWDEPTH
	std::vector<unsigned> refCoords;    //N
	std::vector<char> kmers;            //N * K, strand orientation
	std::string output;                 //formatted .detect block, filled after the CNN
};

enum class PrepStatus { OK, MISSING, FAILED };

struct PrepResult {
	PrepStatus status;
	std::string message;  //for the log file
};

struct Reference {
	std::unordered_map<std::string, std::string> contigs;
	void load(const std::string &path);
};

//preprocess one BAM record into a Job; thread-safe (per-thread scratch buffers)
PrepResult preprocess(bam1_t *record, bam_hdr_t *hdr, const Index &index, const Reference &ref, Job &job);

//format the .detect block for a job given the CNN output (N x 3, row-major)
void formatOutput(Job &job, const float *out);

//appends std::to_string(x) (printf "%f") for a float, without printf
void appendFixed6(std::string &s, float x);

//per-stage preprocessing time, printed to stderr when DF_PREP_PROF=1
void printPrepProfile();

void pod5Init();
//memory budget shared by the threads for very long reads (see MemoryGate in preprocess.cpp)
void setPrepMemory(size_t bytes);
//before each preprocess() call of a worker: keepSignal = another alignment of the same read follows on this thread
//(its signal and events are then kept and reused); itemMaxBases = longest sequence among the read's alignments
void setPrepContext(bool keepSignal, size_t itemMaxBases);
//--read-coords: write readStart readEnd at the end of each '>' line
void setReadCoords(bool on);
//maximum number of pod5 files kept open by each worker thread
void setPod5ReadersPerThread(unsigned n);
void pod5Terminate();

}

#endif
