//Preprocesses every read of a BAM and prints one line per read: status, N and an FNV-1a hash of all
//tensors (core, residual, signal, refCoords, kmers). Two builds whose outputs are identical give
//bit-identical preprocessing. usage: prep_hash <bam> <index> <ref> [threads]   (reads filtered as with -q 0 -l 100)
#include "core.h"
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <atomic>
#include <mutex>
#include <vector>
#include <unistd.h>
#include <limits.h>
using namespace df;
static uint64_t fnv(uint64_t h, const void *p, size_t n){ const uint8_t *b = (const uint8_t *) p; for (size_t i = 0; i < n; i++){ h ^= b[i]; h *= 1099511628211ULL; } return h; }
int main(int argc, char **argv){
	//pore model under $DF_ROOT (default: current directory = project root)
	g_pore.load(std::string(getenv("DF_ROOT") ? getenv("DF_ROOT") : ".") + "/pore_models/r10.4.1_400bps.nucleotide.9mer.model");
	Index index; index.load(argv[2]); Reference ref; ref.load(argv[3]); pod5Init();
	int T = argc > 4 ? atoi(argv[4]) : 48;
	htsFile *bam = sam_open(argv[1], "r"); bam_hdr_t *hdr = sam_hdr_read(bam);
	std::vector<bam1_t *> recs; bam1_t *r = bam_init1();
	//main.cpp's filter with -q 0 -l 100
	auto pass = [](bam1_t *r){
		int span = 0; const uint32_t *cig = bam_get_cigar(r);
		for (unsigned i = 0; i < r->core.n_cigar; i++){ int op = bam_cigar_op(cig[i]); if (op == BAM_CMATCH or op == BAM_CEQUAL or op == BAM_CDIFF or op == BAM_CDEL or op == BAM_CREF_SKIP) span += bam_cigar_oplen(cig[i]); }
		return r->core.qual >= 0 and span >= 100 and r->core.l_qseq != 0;
	};
	while (sam_read1(bam, hdr, r) >= 0){ if (pass(r)){ recs.push_back(r); r = bam_init1(); } }
	std::vector<std::string> out(recs.size());
	std::atomic<size_t> next(0);
	std::vector<std::thread> th;
	for (int t = 0; t < T; t++) th.emplace_back([&](){
		size_t i;
		while ((i = next++) < recs.size()){
			Job j; PrepResult pr = preprocess(recs[i], hdr, index, ref, j);
			uint64_t h = 1469598103934665603ULL;
			h = fnv(h, j.core.data(), j.N * 4); h = fnv(h, j.residual.data(), j.N * 4); h = fnv(h, j.signal.data(), j.signal.size() * 4);
			h = fnv(h, j.refCoords.data(), j.N * 4); h = fnv(h, j.kmers.data(), j.kmers.size());
			char line[256]; snprintf(line, sizeof line, "%zu %d %zu %016llx", i, (int) pr.status, j.N, (unsigned long long) h);
			out[i] = line;
		}
	});
	for (auto &t : th) t.join();
	for (auto &l : out) puts(l.c_str());
	fflush(stdout); _exit(0);
}
