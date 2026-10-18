//----------------------------------------------------------
// DNAscent_fast index: same index file as `DNAscent index -f <dir>` (pod5 only), built on several threads.
// Output lines: readID \t batch \t row \t path, files in the original's order: the directory tree walked
// recursively, each directory sorted with sub-directories first, then by name (tinydir_open_sorted).
// Also the in-memory index used by detect (Index::load / Index::find).
//----------------------------------------------------------

#include "core.h"
#include "pod5_format/c_api.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sys/stat.h>

namespace df {

//---------------------------------------------------------------- in-memory index

//read IDs are UUIDs (36 characters, 32 hex digits); stored as two 64-bit numbers
static bool parseUuid(const char *s, size_t len, uint64_t &hi, uint64_t &lo){
	if (len != 36) return false;
	hi = lo = 0; int k = 0;
	for (size_t i = 0; i < len; i++){
		char c = s[i];
		if (i == 8 or i == 13 or i == 18 or i == 23){ if (c != '-') return false; continue; }
		int v;
		if (c >= '0' and c <= '9') v = c - '0';
		else if (c >= 'a' and c <= 'f') v = c - 'a' + 10;
		else return false;   //upper case is not what pod5 writes: keep such IDs as text so they still match exactly
		if (k < 16) hi = (hi << 4) | v; else lo = (lo << 4) | v;
		k++;
	}
	return true;
}

//one thread's share of the index file: entries with file numbers local to the chunk
struct IndexChunk {
	std::vector<std::string> files;
	std::vector<Index::UuidEntry> uuids;
	std::vector<std::pair<std::string, IndexEntry>> other;
};

//lines [b, e) of the index file: readID \t batch \t row \t path (lines with fewer fields are skipped, as the original)
static void parseChunk(const char *b, const char *e, IndexChunk &c){
	std::string lastFile;
	uint32_t lastId = 0;
	std::unordered_map<std::string, uint32_t> ids;
	auto number = [](const char *x, const char *y) -> uint32_t { std::string t(x, y); return (uint32_t) std::stoul(t); };
	c.uuids.reserve((e - b) / 100);
	for (const char *p = b; p < e;){
		const char *nl = (const char *) memchr(p, '\n', e - p);
		if (not nl) nl = e;
		const char *t1 = (const char *) memchr(p, '\t', nl - p);
		const char *t2 = t1 ? (const char *) memchr(t1 + 1, '\t', nl - t1 - 1) : nullptr;
		const char *t3 = t2 ? (const char *) memchr(t2 + 1, '\t', nl - t2 - 1) : nullptr;
		if (t3){
			size_t n = nl - t3 - 1;
			if (c.files.empty() or lastFile.size() != n or memcmp(lastFile.data(), t3 + 1, n) != 0){   //lines come grouped by file
				lastFile.assign(t3 + 1, n);
				auto it = ids.find(lastFile);
				if (it == ids.end()){ lastId = c.files.size(); c.files.push_back(lastFile); ids.emplace(lastFile, lastId); }
				else lastId = it->second;
			}
			IndexEntry ie{lastId, number(t1 + 1, t2), number(t2 + 1, t3)};
			uint64_t hi, lo;
			if (parseUuid(p, t1 - p, hi, lo)) c.uuids.push_back({hi, lo, ie});
			else c.other.push_back({std::string(p, t1), ie});
		}
		p = nl + 1;
	}
	std::stable_sort(c.uuids.begin(), c.uuids.end(), [](const Index::UuidEntry &x, const Index::UuidEntry &y){ return x.hi < y.hi or (x.hi == y.hi and x.lo < y.lo); });
}

void Index::load(const std::string &path){

	int fd = open(path.c_str(), O_RDONLY);
	if (fd < 0) throw std::runtime_error("cannot open index " + path);
	struct stat st;
	fstat(fd, &st);
	const size_t bytes = st.st_size;
	auto t0 = std::chrono::steady_clock::now();
	auto secs = [&]{ return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
	const char *data = bytes ? (const char *) mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
	if (bytes and data == MAP_FAILED){ close(fd); throw std::runtime_error("cannot read index " + path); }

	//a whole run's index has >100 M lines: split at line starts and parse on several threads
	unsigned T = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
	if (bytes < (64u << 20)) T = 1;
	std::vector<size_t> cut(T + 1, bytes);
	cut[0] = 0;
	for (unsigned i = 1; i < T; i++){
		size_t c = bytes * i / T;
		const char *nl = (const char *) memchr(data + c, '\n', bytes - c);
		cut[i] = nl ? nl - data + 1 : bytes;
		if (cut[i] < cut[i - 1]) cut[i] = cut[i - 1];
	}
	std::vector<IndexChunk> chunks(T);
	{
		std::vector<std::thread> pool;
		for (unsigned i = 0; i < T; i++) pool.emplace_back([&, i]{ parseChunk(data + cut[i], data + cut[i + 1], chunks[i]); });
		for (auto &t : pool) t.join();
	}
	if (bytes) munmap((void *) data, bytes);
	close(fd);
	if (getenv("DF_STATS")) fprintf(stderr, "INDEX parsed in %.1f s\n", secs());

	//global file numbers, in order of first appearance
	std::unordered_map<std::string, uint32_t> fileIds;
	for (auto &c : chunks){
		std::vector<uint32_t> map(c.files.size());
		for (size_t f = 0; f < c.files.size(); f++){
			auto it = fileIds.find(c.files[f]);
			if (it == fileIds.end()){ map[f] = files.size(); fileIds.emplace(c.files[f], files.size()); files.push_back(c.files[f]); }
			else map[f] = it->second;
		}
		for (auto &u : c.uuids) u.e.fileId = map[u.e.fileId];
		for (auto &o : c.other){ o.second.fileId = map[o.second.fileId]; other[o.first] = o.second; }   //later lines win, as the original's map
	}

	//merge the sorted chunks pairwise (std::merge is stable: on equal IDs the earlier chunk comes first)
	auto less = [](const UuidEntry &x, const UuidEntry &y){ return x.hi < y.hi or (x.hi == y.hi and x.lo < y.lo); };
	std::vector<std::vector<UuidEntry>> runs;
	for (auto &c : chunks) runs.push_back(std::move(c.uuids));
	while (runs.size() > 1){
		std::vector<std::vector<UuidEntry>> next((runs.size() + 1) / 2);
		std::vector<std::thread> pool;
		for (size_t i = 0; i + 1 < runs.size(); i += 2)
			pool.emplace_back([&, i]{
				std::vector<UuidEntry> &a = runs[i], &b = runs[i + 1], &m = next[i / 2];
				m.resize(a.size() + b.size());
				std::merge(a.begin(), a.end(), b.begin(), b.end(), m.begin(), less);
				std::vector<UuidEntry>().swap(a); std::vector<UuidEntry>().swap(b);
			});
		if (runs.size() % 2) next.back() = std::move(runs.back());
		for (auto &t : pool) t.join();
		runs.swap(next);
	}
	if (not runs.empty()) uuids = std::move(runs[0]);

	//a read ID listed twice: the original keeps the last line (map assignment)
	size_t w = 0;
	for (size_t r = 0; r < uuids.size(); r++){
		if (w > 0 and uuids[w - 1].hi == uuids[r].hi and uuids[w - 1].lo == uuids[r].lo) uuids[w - 1] = uuids[r];
		else uuids[w++] = uuids[r];
	}
	uuids.resize(w);
	uuids.shrink_to_fit();
	if (getenv("DF_STATS")) fprintf(stderr, "INDEX %zu reads, sorted at %.1f s\n", size(), secs());
}

const IndexEntry *Index::find(const std::string &id) const {
	uint64_t hi, lo;
	if (parseUuid(id.data(), id.size(), hi, lo)){
		auto it = std::lower_bound(uuids.begin(), uuids.end(), std::make_pair(hi, lo), [](const UuidEntry &a, const std::pair<uint64_t, uint64_t> &k){
			return a.hi < k.first or (a.hi == k.first and a.lo < k.second); });
		if (it != uuids.end() and it->hi == hi and it->lo == lo) return &it->e;
		return nullptr;
	}
	auto it = other.find(id);
	return it == other.end() ? nullptr : &it->second;
}

size_t Index::size() const { return uuids.size() + other.size(); }

//---------------------------------------------------------------- index command

static const char *indexHelp =
"DNAscent_fast index: builds the index file for detect (same file as DNAscent index, pod5 files only).\n"
"  -f,--files    directory with the pod5 files (searched recursively)\n"
"  -o,--output   output file (default index.dnascent)\n"
"  -t,--threads  threads (default 8)\n";

//the original's directory walk (readDirectory with tinydir_open_sorted): sub-directories first, then files, each by name
static void walk(std::string path, std::vector<std::string> &out){
	DIR *d = opendir(path.c_str());
	if (not d){ perror(("Error opening directory: " + path).c_str()); return; }
	std::vector<std::pair<bool, std::string>> entries;   //(is a file, name): directories sort first
	while (dirent *e = readdir(d)){
		std::string n = e->d_name;
		if (n == "." or n == "..") continue;
		struct stat st;
		bool isDir = stat((path + "/" + n).c_str(), &st) == 0 and S_ISDIR(st.st_mode);
		entries.push_back({not isDir, n});
	}
	closedir(d);
	std::sort(entries.begin(), entries.end(), [](const std::pair<bool, std::string> &a, const std::pair<bool, std::string> &b){
		if (a.first != b.first) return a.first < b.first;
		return strcmp(a.second.c_str(), b.second.c_str()) < 0; });
	while (not path.empty() and path.back() == '/') path.pop_back();
	for (auto &e : entries){
		if (not e.first) walk(path + "/" + e.second, out);
		else{
			size_t dot = e.second.rfind('.');
			std::string ext = (dot == std::string::npos or dot == 0) ? "" : e.second.substr(dot + 1);
			if (ext == "pod5") out.push_back(path + "/" + e.second);
			else if (ext == "fast5"){
				std::cerr << "fast5 files are not supported by DNAscent_fast index (use DNAscent index): " << path + "/" + e.second << std::endl;
				exit(1);
			}
		}
	}
}

//the lines of one pod5 file (pod5_extract_readIDs)
static std::string indexLines(const std::string &path){
	Pod5FileReader_t *file = pod5_open_file(path.c_str());
	if (not file){ std::cerr << std::endl << "Error: cannot open " << path << ": " << pod5_get_error_string() << std::endl; exit(1); }
	std::string out;
	size_t batchCount = 0;
	if (pod5_get_read_batch_count(&batchCount, file) != POD5_OK){ std::cerr << "Failed to query batch count: " << pod5_get_error_string() << std::endl; exit(1); }
	for (size_t b = 0; b < batchCount; b++){
		Pod5ReadRecordBatch_t *batch = nullptr;
		if (pod5_get_read_batch(&batch, file, b) != POD5_OK){ std::cerr << "Failed to get batch: " << pod5_get_error_string() << std::endl; exit(1); }
		size_t rows = 0;
		if (pod5_get_read_batch_row_count(&rows, batch) != POD5_OK){ std::cerr << "Failed to get batch row count" << std::endl; exit(1); }
		for (size_t r = 0; r < rows; r++){
			uint16_t version = 0;
			ReadBatchRowInfo_t rd;
			if (pod5_get_read_batch_row_info_data(batch, r, READ_BATCH_ROW_INFO_VERSION, &rd, &version) != POD5_OK){ std::cerr << "Failed to get read " << r << std::endl; exit(1); }
			char id[37];
			pod5_format_read_id(rd.read_id, id);
			out += id; out += '\t'; out += std::to_string(b); out += '\t'; out += std::to_string(r); out += '\t'; out += path; out += '\n';
		}
		pod5_free_read_batch(batch);
	}
	pod5_close_and_free_reader(file);
	return out;
}

int indexMain(int argc, char **argv){

	std::string dir, outPath = "index.dnascent";
	unsigned threads = 8;
	for (int i = 2; i < argc; i++){
		std::string f = argv[i];
		auto val = [&]() -> std::string { if (i + 1 >= argc){ std::cerr << "missing value for " << f << std::endl; exit(1); } return argv[++i]; };
		if (f == "-f" or f == "--files") dir = val();
		else if (f == "-o" or f == "--output") outPath = val();
		else if (f == "-t" or f == "--threads") threads = std::max(1, std::stoi(val()));
		else if (f == "-h" or f == "--help"){ std::cout << indexHelp; return 0; }
		else { std::cerr << "unknown option " << f << std::endl << indexHelp; return 1; }
	}
	if (dir.empty()){ std::cerr << indexHelp; return 1; }
	while (dir.size() > 1 and dir.back() == '/') dir.pop_back();

	std::vector<std::string> paths;
	walk(dir, paths);
	if (paths.empty()){ std::cerr << "no pod5 file found in " << dir << std::endl; return 1; }
	std::ofstream out(outPath);
	if (not out.is_open()){ std::cerr << "cannot open " << outPath << std::endl; return 1; }

	//files are read in parallel and written in order
	pod5_init();
	std::vector<std::string> blocks(paths.size());
	std::vector<char> ready(paths.size(), 0);
	std::mutex m;
	std::condition_variable cv;
	std::atomic<size_t> next(0);
	std::vector<std::thread> pool;
	for (unsigned t = 0; t < std::min<size_t>(threads, paths.size()); t++)
		pool.emplace_back([&](){
			for (size_t i; (i = next++) < paths.size();){
				std::string s = indexLines(paths[i]);
				std::lock_guard<std::mutex> l(m);
				blocks[i] = std::move(s); ready[i] = 1; cv.notify_all();
			}
		});
	for (size_t i = 0; i < paths.size(); i++){
		std::unique_lock<std::mutex> l(m);
		cv.wait(l, [&]{ return ready[i] != 0; });
		std::string s = std::move(blocks[i]);
		l.unlock();
		out << s;
		std::cout << "\r" << i + 1 << "/" << paths.size() << " pod5 files" << std::flush;
	}
	for (auto &t : pool) t.join();
	out.close();
	pod5_terminate();
	std::cout << std::endl;
	return out.fail() ? 1 : 0;
}

}
