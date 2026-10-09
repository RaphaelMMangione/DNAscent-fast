//exhaustive check: appendFixed6(x) == std::to_string(x) for every float in [0, 1] (plus some outside)
#include "core.h"
#include <cstdio>
#include <cstring>
#include <thread>
#include <atomic>
#include <vector>
int main(){
	const uint32_t hi = 0x3f800000;  //1.0f
	std::atomic<uint64_t> bad(0);
	std::vector<std::thread> th;
	const int T = 48;
	for (int t = 0; t < T; t++) th.emplace_back([&, t](){
		std::string a, b;
		for (uint64_t u = t; u <= hi + 4096; u += T){
			float x; uint32_t v = (uint32_t) u; std::memcpy(&x, &v, 4);
			a.clear(); df::appendFixed6(a, x); b = std::to_string(x);
			if (a != b and bad++ < 10) fprintf(stderr, "mismatch %08x: %s vs %s\n", v, a.c_str(), b.c_str());
		}
	});
	for (auto &x : th) x.join();
	printf("%llu mismatches over %u floats\n", (unsigned long long) bad.load(), hi + 4097);
	return bad != 0;
}
