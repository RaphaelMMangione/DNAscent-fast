//----------------------------------------------------------
// DNAscent_fast: the detect CNN in CUDA + cuBLAS (see gpunet.h).
//
// Activations are position-major (L x C, channels contiguous). A Conv1D of width k is k
// accumulated SGEMMs over row-shifted views of its input; buffers keep GAP zero rows before
// and after the L positions so the shifted views never leave the allocation. TensorFlow's
// weight layouts are used as they are: a (Cin, Cout) row-major kernel slice is the
// column-major Cout x Cin matrix cuBLAS needs.
//
// Numerics follow the Keras layers: BiasAdd then inference BatchNormalization as
// x * (gamma * rsqrt(var + eps)) + (beta - mean * that), GRU with reset_after and gates
// [z, r, h], masked GRU steps (all-zero samples) keep the previous state.
//----------------------------------------------------------

#include "gpunet.h"
#include "weights.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <algorithm>
#include <chrono>

namespace df {

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess){ fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS){ fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int) s_, __FILE__, __LINE__); exit(1); } } while (0)

static constexpr int GRU_UNITS = 16;
static constexpr int GRU_GATES = 3 * GRU_UNITS;
static constexpr int EMB_CORE = 32, EMB_RES = 16;
static constexpr int CONCAT = EMB_CORE + EMB_RES + GRU_UNITS;  //64
static constexpr int MAXC = 256;
static constexpr float BN_EPS = 1e-3f;

//GRU weights in constant memory: every thread of a warp reads the same element
struct GruWeights {
	float k1[GRU_GATES], r1[GRU_UNITS * GRU_GATES], b1[2 * GRU_GATES];
	float k2[GRU_UNITS * GRU_GATES], r2[GRU_UNITS * GRU_GATES], b2[2 * GRU_GATES];
	float dense[64 * 3], denseBias[3];
};
__constant__ GruWeights c_gru;

//----------------------------------------------------------
// kernels

__device__ __forceinline__ float sigmoidf_(float x){ return 1.0f / (1.0f + expf(-x)); }

//one Keras GRU step (reset_after=True), input of size IN
template<int IN>
__device__ __forceinline__ void gruStep(const float *x, float *h, const float *k, const float *r, const float *b){
	float mx[GRU_GATES], mh[GRU_GATES];
	#pragma unroll
	for (int g = 0; g < GRU_GATES; g++){
		float a = 0.0f;
		#pragma unroll
		for (int i = 0; i < IN; i++) a += x[i] * k[i * GRU_GATES + g];
		mx[g] = a + b[g];
		float c = 0.0f;
		#pragma unroll
		for (int i = 0; i < GRU_UNITS; i++) c += h[i] * r[i * GRU_GATES + g];
		mh[g] = c + b[GRU_GATES + g];
	}
	#pragma unroll
	for (int u = 0; u < GRU_UNITS; u++){
		float z = sigmoidf_(mx[u] + mh[u]);
		float rr = sigmoidf_(mx[GRU_UNITS + u] + mh[GRU_UNITS + u]);
		float hh = tanhf(mx[2 * GRU_UNITS + u] + rr * mh[2 * GRU_UNITS + u]);
		h[u] = z * h[u] + (1.0f - z) * hh;
	}
}

//per position: both GRUs over the RAWDEPTH samples + the two embeddings -> 64-channel row
__global__ void kGruEmbed(const float *sig, const float *core, const float *res, const uint8_t *valid, int L,
                          const float *embCore, const float *embRes, float *out){
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	if (p >= L + (int) GpuNet::GAP) return;
	float *o = out + (size_t) p * CONCAT;
	if (p >= L or not valid[p]){
		for (int c = 0; c < CONCAT; c++) o[c] = 0.0f;
		return;
	}
	float h1[GRU_UNITS], h2[GRU_UNITS];
	#pragma unroll
	for (int u = 0; u < GRU_UNITS; u++){ h1[u] = 0.0f; h2[u] = 0.0f; }
	const float *s = sig + (size_t) p * RAWDEPTH;
	for (int t = 0; t < (int) RAWDEPTH; t++){
		float x = s[t];
		if (x == 0.0f) continue;  //Masking(0): the step is skipped by both GRUs
		gruStep<1>(&x, h1, c_gru.k1, c_gru.r1, c_gru.b1);
		gruStep<GRU_UNITS>(h1, h2, c_gru.k2, c_gru.r2, c_gru.b2);
	}
	//embedding_lookup of Cast<int32>(input); an out-of-range index gives zeros, as TF's GPU gather
	int ic = (int) core[p], ir = (int) res[p];
	for (int c = 0; c < EMB_CORE; c++) o[c] = (ic >= 0 and ic < 1025) ? embCore[ic * EMB_CORE + c] : 0.0f;
	for (int c = 0; c < EMB_RES; c++) o[EMB_CORE + c] = (ir >= 0 and ir < 257) ? embRes[ir * EMB_RES + c] : 0.0f;
	for (int u = 0; u < GRU_UNITS; u++) o[EMB_CORE + EMB_RES + u] = h2[u];
}

//depthwise conv ('same', zero padding from the margins/gaps): out[p,c] = sum_j in[p-h+j, c] * w[j, c]
__global__ void kDepthwise(const float *in, const float *w, int k, int C, int L, float *out){
	size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (size_t) L * C) return;
	int c = i % C; long p = i / C;
	int h = k / 2;
	const float *src = in + (p - h) * C + c;
	float a = 0.0f;
	for (int j = 0; j < k; j++) a += src[(long) j * C] * w[j * C + c];
	out[i] = a;
}

//(x + bias) * s + t, then tanh, then zero on gaps; also zeroes the GAP rows after L (a conv input's tail margin)
__global__ void kBiasBnTanh(const float *x, const float *bias, const float *s, const float *t, const uint8_t *valid,
                            int C, int L, float *out){
	size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (size_t) (L + GpuNet::GAP) * C) return;
	int c = i % C; size_t p = i / C;
	if (p >= (size_t) L or not valid[p]){ out[i] = 0.0f; return; }
	out[i] = tanhf((x[i] + bias[c]) * s[c] + t[c]);
}

//residual block output: tanh(bn(a + biasA) + bn(b + biasB)), zero on gaps and tail margin
__global__ void kAddTanh(const float *a, const float *ba, const float *sa, const float *ta,
                         const float *b, const float *bb, const float *sb, const float *tb,
                         const uint8_t *valid, int C, int L, float *out){
	size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (size_t) (L + GpuNet::GAP) * C) return;
	int c = i % C; size_t p = i / C;
	if (p >= (size_t) L or not valid[p]){ out[i] = 0.0f; return; }
	float u = (a[i] + ba[c]) * sa[c] + ta[c];
	float v = (b[i] + bb[c]) * sb[c] + tb[c];
	out[i] = tanhf(u + v);
}

//conv4 bias, TimeDistributed Dense(3), softmax
__global__ void kDenseSoftmax(const float *x, const float *bias4, int L, float *out){
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	if (p >= L) return;
	const float *r = x + (size_t) p * 64;
	float z[3];
	for (int k = 0; k < 3; k++){
		float a = 0.0f;
		for (int c = 0; c < 64; c++) a += (r[c] + bias4[c]) * c_gru.dense[c * 3 + k];
		z[k] = a + c_gru.denseBias[k];
	}
	float m = fmaxf(z[0], fmaxf(z[1], z[2]));
	float e0 = expf(z[0] - m), e1 = expf(z[1] - m), e2 = expf(z[2] - m);
	float sum = e0 + e1 + e2;
	out[p * 3 + 0] = e0 / sum; out[p * 3 + 1] = e1 / sum; out[p * 3 + 2] = e2 / sum;
}

//----------------------------------------------------------
// weights (read with weights.h)

struct Conv { int k = 0, cin = 0, cout = 0; float *w = nullptr, *bias = nullptr; };
struct Sep { int k = 0, cin = 0, cout = 0; float *dw = nullptr, *pw = nullptr, *bias = nullptr; };
struct BN { float *s = nullptr, *t = nullptr; };
struct Block { Sep sep[6]; BN bn[6]; Conv branch1; BN bn1; };

//optional per-category GPU time (DF_GPUNET_PROF=1): CUDA events between kernel groups
enum Cat { C_GRU, C_CONVK, C_POINTWISE, C_DEPTHWISE, C_ELEMENTWISE, C_DENSE, C_N };
static const char *catNames[C_N] = {"gru+embed", "conv k>1 gemms", "pointwise gemms", "depthwise", "bn/tanh/add", "dense"};

struct GpuNet::Impl {
	int device;
	bool prof = false;
	std::vector<std::pair<int, cudaEvent_t>> marks;  //category of the work that ends at each event
	double catMs[C_N] = {0};
	void mark(int cat){
		if (not prof) return;
		cudaEvent_t e; CUDA_CHECK(cudaEventCreate(&e)); CUDA_CHECK(cudaEventRecord(e, stream));
		marks.push_back({cat, e});
	}
	void collect(){
		if (not prof) return;
		for (size_t i = 1; i < marks.size(); i++){ float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, marks[i - 1].second, marks[i].second)); catMs[marks[i].first] += ms; }
		for (auto &m : marks) cudaEventDestroy(m.second);
		marks.clear();
	}
	cudaStream_t stream;
	cublasHandle_t blas;
	std::vector<void *> allocs;

	Conv conv1, conv2, conv3, conv4;
	BN bnConv1, bnConv2, bnConv3;
	Block blocks[5];
	float *embCore = nullptr, *embRes = nullptr;

	//activation buffers, each (GAP + cap + GAP) x MAXC floats; data pointers start after the leading margin
	size_t cap = 0;
	float *buf[5] = {nullptr};
	float *dSig = nullptr, *dCore = nullptr, *dRes = nullptr, *dOut = nullptr;
	uint8_t *dValid = nullptr;
	//pinned host staging
	float *hSig = nullptr, *hCore = nullptr, *hRes = nullptr, *hOut = nullptr;
	uint8_t *hValid = nullptr;

	float *upload(const std::vector<float> &v){
		float *p; CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(float)));
		CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
		allocs.push_back(p);
		return p;
	}
	static const HostTensor &get(std::map<std::string, HostTensor> &w, const std::string &name, std::vector<int64_t> dims){ return getWeight(w, name, dims); }
	Conv conv(std::map<std::string, HostTensor> &w, const std::string &name, int k, int cin, int cout){
		Conv c; c.k = k; c.cin = cin; c.cout = cout;
		c.w = upload(get(w, name + ".kernel", {k, cin, cout}).data);
		c.bias = upload(get(w, name + ".bias", {cout}).data);
		return c;
	}
	Sep sep(std::map<std::string, HostTensor> &w, const std::string &name, int k, int cin, int cout){
		Sep s; s.k = k; s.cin = cin; s.cout = cout;
		s.dw = upload(get(w, name + ".depthwise", {k, cin, 1}).data);
		s.pw = upload(get(w, name + ".pointwise", {1, cin, cout}).data);
		s.bias = upload(get(w, name + ".bias", {cout}).data);
		return s;
	}
	BN bn(std::map<std::string, HostTensor> &w, const std::string &name, int c){
		auto &g = get(w, name + ".gamma", {c}).data, &b = get(w, name + ".beta", {c}).data;
		auto &m = get(w, name + ".moving_mean", {c}).data, &v = get(w, name + ".moving_variance", {c}).data;
		std::vector<float> s(c), t(c);
		for (int i = 0; i < c; i++){
			float inv = (1.0f / std::sqrt(v[i] + BN_EPS)) * g[i];
			s[i] = inv; t[i] = b[i] - m[i] * inv;
		}
		BN r; r.s = upload(s); r.t = upload(t);
		return r;
	}

	void reserve(size_t L){
		if (L <= cap) return;
		size_t newCap = std::max(L, cap * 3 / 2);
		for (float *&b : buf) if (b) CUDA_CHECK(cudaFree(b - GAP * MAXC));
		for (void *p : {(void *) dSig, (void *) dCore, (void *) dRes, (void *) dOut, (void *) dValid}) if (p) CUDA_CHECK(cudaFree(p));
		for (void *p : {(void *) hSig, (void *) hCore, (void *) hRes, (void *) hOut, (void *) hValid}) if (p) CUDA_CHECK(cudaFreeHost(p));
		size_t rows = newCap + 2 * GAP;
		for (float *&b : buf){
			float *p; CUDA_CHECK(cudaMalloc(&p, rows * MAXC * sizeof(float)));
			CUDA_CHECK(cudaMemset(p, 0, rows * MAXC * sizeof(float)));
			b = p + GAP * MAXC;
		}
		CUDA_CHECK(cudaMalloc(&dSig, newCap * RAWDEPTH * sizeof(float)));
		CUDA_CHECK(cudaMalloc(&dCore, newCap * sizeof(float)));
		CUDA_CHECK(cudaMalloc(&dRes, newCap * sizeof(float)));
		CUDA_CHECK(cudaMalloc(&dOut, newCap * 3 * sizeof(float)));
		CUDA_CHECK(cudaMalloc(&dValid, (newCap + GAP) * sizeof(uint8_t)));
		CUDA_CHECK(cudaMallocHost(&hSig, newCap * RAWDEPTH * sizeof(float)));
		CUDA_CHECK(cudaMallocHost(&hCore, newCap * sizeof(float)));
		CUDA_CHECK(cudaMallocHost(&hRes, newCap * sizeof(float)));
		CUDA_CHECK(cudaMallocHost(&hOut, newCap * 3 * sizeof(float)));
		CUDA_CHECK(cudaMallocHost(&hValid, newCap * sizeof(uint8_t)));
		cap = newCap;
	}

	//out (L x cout) = sum_j in(rows shifted by j - k/2) . W_j ; in has cin channels
	void convGemm(const float *in, int cin, const float *w, int k, int cout, int L, float *out){
		const float one = 1.0f, zero = 0.0f;
		int h = k / 2;
		for (int j = 0; j < k; j++){
			CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, cout, L, cin, &one,
			                         w + (size_t) j * cin * cout, cout, in + (long) (j - h) * cin, cin,
			                         j == 0 ? &zero : &one, out, cout));
		}
	}
	static unsigned nblk(size_t n, unsigned t){ return (unsigned) ((n + t - 1) / t); }
	void biasBnTanh(const float *x, const float *bias, const BN &b, int C, int L, float *out){
		size_t n = (size_t) (L + GAP) * C;
		kBiasBnTanh<<<nblk(n, 256), 256, 0, stream>>>(x, bias, b.s, b.t, dValid, C, L, out);
	}

	void forward(int L){
		float *A = buf[0], *X = buf[1], *T = buf[2], *Y = buf[3], *Z = buf[4];
		auto gemm = [&](const float *in, const Conv &c, float *out){ convGemm(in, c.cin, c.w, c.k, c.cout, L, out); mark(c.k > 1 ? C_CONVK : C_POINTWISE); };
		mark(C_N);
		kGruEmbed<<<nblk(L + GAP, 128), 128, 0, stream>>>(dSig, dCore, dRes, dValid, L, embCore, embRes, X);
		mark(C_GRU);
		gemm(X, conv1, Y);
		biasBnTanh(Y, conv1.bias, bnConv1, conv1.cout, L, A); mark(C_ELEMENTWISE);
		for (Block &bl : blocks){
			const float *x = A;
			for (int i = 0; i < 6; i++){
				Sep &s = bl.sep[i];
				size_t n = (size_t) L * s.cin;
				kDepthwise<<<nblk(n, 256), 256, 0, stream>>>(x, s.dw, s.k, s.cin, L, T); mark(C_DEPTHWISE);
				convGemm(T, s.cin, s.pw, 1, s.cout, L, Y); mark(C_POINTWISE);
				if (i < 5){ biasBnTanh(Y, s.bias, bl.bn[i], s.cout, L, X); x = X; mark(C_ELEMENTWISE); }
			}
			gemm(A, bl.branch1, Z);
			int C = bl.branch1.cout;
			size_t n = (size_t) (L + GAP) * C;
			kAddTanh<<<nblk(n, 256), 256, 0, stream>>>(Y, bl.sep[5].bias, bl.bn[5].s, bl.bn[5].t, Z, bl.branch1.bias, bl.bn1.s, bl.bn1.t, dValid, C, L, A);
			mark(C_ELEMENTWISE);
		}
		gemm(A, conv2, Y);
		biasBnTanh(Y, conv2.bias, bnConv2, conv2.cout, L, X); mark(C_ELEMENTWISE);
		gemm(X, conv3, Y);
		biasBnTanh(Y, conv3.bias, bnConv3, conv3.cout, L, X); mark(C_ELEMENTWISE);
		gemm(X, conv4, Y);
		kDenseSoftmax<<<nblk(L, 128), 128, 0, stream>>>(Y, conv4.bias, L, dOut);
		mark(C_DENSE);
		CUDA_CHECK(cudaGetLastError());
	}
};

GpuNet::GpuNet(const std::string &weightsPath, int device) : d(new Impl){
	d->device = device;
	CUDA_CHECK(cudaSetDevice(device));
	CUDA_CHECK(cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking));
	CUBLAS_CHECK(cublasCreate(&d->blas));
	CUBLAS_CHECK(cublasSetStream(d->blas, d->stream));
	//strict FP32: no TF32 tensor cores, no reduced-precision reductions
	CUBLAS_CHECK(cublasSetMathMode(d->blas, CUBLAS_PEDANTIC_MATH));

	auto w = readWeights(weightsPath);
	d->conv1 = d->conv(w, "conv1", 3, CONCAT, 64);
	d->bnConv1 = d->bn(w, "bn_conv1", 64);
	struct Spec { int stage, cin, cout, k; } specs[5] = {{2, 64, 64, 5}, {3, 64, 64, 5}, {4, 64, 128, 9}, {5, 128, 128, 9}, {6, 128, 256, 17}};
	for (int b = 0; b < 5; b++){
		const Spec &s = specs[b];
		std::string pre = "res" + std::to_string(s.stage) + "a_branch", bnPre = "bn" + std::to_string(s.stage) + "a_branch";
		for (int i = 0; i < 6; i++){
			std::string suffix = "2" + std::string(1, (char) ('a' + i));
			d->blocks[b].sep[i] = d->sep(w, pre + suffix, s.k, i == 0 ? s.cin : s.cout, s.cout);
			d->blocks[b].bn[i] = d->bn(w, bnPre + suffix, s.cout);
		}
		d->blocks[b].branch1 = d->conv(w, pre + "1", s.k, s.cin, s.cout);
		d->blocks[b].bn1 = d->bn(w, bnPre + "1", s.cout);
	}
	d->conv2 = d->conv(w, "conv2", 3, 256, 256);
	d->bnConv2 = d->bn(w, "bn_conv2", 256);
	d->conv3 = d->conv(w, "conv3", 3, 256, 128);
	d->bnConv3 = d->bn(w, "bn_conv3", 128);
	d->conv4 = d->conv(w, "conv4", 3, 128, 64);
	d->embCore = d->upload(Impl::get(w, "emb.core_residual", {1025, EMB_CORE}).data);
	d->embRes = d->upload(Impl::get(w, "emb.embedding_residual", {257, EMB_RES}).data);

	GruWeights g;
	auto cp = [&](float *dst, const std::string &name, std::vector<int64_t> dims){ auto &t = Impl::get(w, name, dims).data; std::copy(t.begin(), t.end(), dst); };
	cp(g.k1, "gru1.kernel", {1, GRU_GATES}); cp(g.r1, "gru1.recurrent", {GRU_UNITS, GRU_GATES}); cp(g.b1, "gru1.bias", {2, GRU_GATES});
	cp(g.k2, "gru2.kernel", {GRU_UNITS, GRU_GATES}); cp(g.r2, "gru2.recurrent", {GRU_UNITS, GRU_GATES}); cp(g.b2, "gru2.bias", {2, GRU_GATES});
	cp(g.dense, "dense.kernel", {64, 3}); cp(g.denseBias, "dense.bias", {3});
	CUDA_CHECK(cudaMemcpyToSymbol(c_gru, &g, sizeof(g)));
	d->reserve(1 << 16);
	d->prof = getenv("DF_GPUNET_PROF") and atoi(getenv("DF_GPUNET_PROF"));
}

GpuNet::~GpuNet(){
	cudaSetDevice(d->device);
	if (d->prof){
		fprintf(stderr, "GPUNET ms:");
		for (int c = 0; c < C_N; c++) fprintf(stderr, " %s %.0f |", catNames[c], d->catMs[c]);
		fprintf(stderr, "\n");
	}
	for (float *b : d->buf) if (b) cudaFree(b - GAP * MAXC);
	for (void *p : {(void *) d->dSig, (void *) d->dCore, (void *) d->dRes, (void *) d->dOut, (void *) d->dValid}) if (p) cudaFree(p);
	for (void *p : {(void *) d->hSig, (void *) d->hCore, (void *) d->hRes, (void *) d->hOut, (void *) d->hValid}) if (p) cudaFreeHost(p);
	for (void *p : d->allocs) cudaFree(p);
	cublasDestroy(d->blas);
	cudaStreamDestroy(d->stream);
	delete d;
}

size_t GpuNet::window(){
	static const size_t w = std::max<size_t>(1024, getenv("DF_GPU_WINDOW") ? (size_t) atol(getenv("DF_GPU_WINDOW")) : 65536);
	return w;
}

size_t GpuNet::span(const std::vector<Job *> &jobs){
	size_t L = GAP;
	for (const Job *j : jobs) L += std::min(j->N, window() + 2 * RADIUS) + GAP;
	return L;
}

//A read longer than window() positions is computed in windows of that many positions, each extended by RADIUS positions
//on both sides (an output depends only on the positions within RADIUS of it) and placed in a pass as if it were a
//read; only each window's centre is kept. This gives the values of the whole read at once while a pass, and so the
//GPU memory, stays bounded (a 1.8 Mb read alone would need ~9 GB).
namespace {
struct Segment { Job *job; size_t b, f, s, e; float *dst; };   //computes [b, f), keeps [s, e) into dst
}

void GpuNet::runJobs(std::vector<Job *> &jobs){
	auto t0 = std::chrono::steady_clock::now();
	CUDA_CHECK(cudaSetDevice(d->device));
	static const bool timing = getenv("DF_GPUNET_TIMING") and atoi(getenv("DF_GPUNET_TIMING"));

	//segments: whole reads, or windows of long reads (their output is gathered in a host buffer)
	std::vector<Segment> segs;
	std::vector<std::vector<float>> longOut(jobs.size());
	for (size_t i = 0; i < jobs.size(); i++){
		Job *j = jobs[i];
		if (j->N <= window() + 2 * RADIUS){ segs.push_back({j, 0, j->N, 0, j->N, nullptr}); continue; }
		longOut[i].resize(j->N * 3);
		for (size_t s0 = 0; s0 < j->N; s0 += window()){
			size_t e0 = std::min(j->N, s0 + window());
			segs.push_back({j, s0 >= RADIUS ? s0 - RADIUS : 0, std::min(j->N, e0 + RADIUS), s0, e0, longOut[i].data()});
		}
	}

	//passes: as many segments as fit in the larger of the usual pass and one window
	const size_t passCap = std::max(span(jobs), window() + 2 * RADIUS + 2 * GAP);
	auto zeroGap = [&](size_t at){
		std::memset(d->hValid + at, 0, GAP);
		std::memset(d->hCore + at, 0, GAP * sizeof(float));
		std::memset(d->hRes + at, 0, GAP * sizeof(float));
		std::memset(d->hSig + at * RAWDEPTH, 0, GAP * RAWDEPTH * sizeof(float));
	};
	double concatMs = 0, gpuMs = 0;
	for (size_t first = 0; first < segs.size();){
		size_t L = GAP, last = first;
		while (last < segs.size() and (last == first or L + (segs[last].f - segs[last].b) + GAP <= passCap)){ L += segs[last].f - segs[last].b + GAP; last++; }
		d->reserve(L);

		//concatenate: GAP zero positions before, between and after the segments (only the gaps are zeroed,
		//every segment position is copied)
		auto tc = std::chrono::steady_clock::now();
		std::vector<size_t> offs; offs.reserve(last - first);
		zeroGap(0);
		size_t o = GAP;
		for (size_t k = first; k < last; k++){
			const Segment &g = segs[k];
			const size_t n = g.f - g.b;
			offs.push_back(o);
			std::memcpy(d->hCore + o, g.job->core.data() + g.b, n * sizeof(float));
			std::memcpy(d->hRes + o, g.job->residual.data() + g.b, n * sizeof(float));
			std::memcpy(d->hSig + o * RAWDEPTH, g.job->signal.data() + g.b * RAWDEPTH, n * RAWDEPTH * sizeof(float));
			std::memset(d->hValid + o, 1, n);
			o += n;
			zeroGap(o);
			o += GAP;
		}
		auto t1 = std::chrono::steady_clock::now();
		concatMs += std::chrono::duration<double, std::milli>(t1 - tc).count();
		cudaStream_t s = d->stream;
		CUDA_CHECK(cudaMemcpyAsync(d->dSig, d->hSig, L * RAWDEPTH * sizeof(float), cudaMemcpyHostToDevice, s));
		CUDA_CHECK(cudaMemcpyAsync(d->dCore, d->hCore, L * sizeof(float), cudaMemcpyHostToDevice, s));
		CUDA_CHECK(cudaMemcpyAsync(d->dRes, d->hRes, L * sizeof(float), cudaMemcpyHostToDevice, s));
		CUDA_CHECK(cudaMemcpyAsync(d->dValid, d->hValid, L, cudaMemcpyHostToDevice, s));
		d->forward((int) L);
		CUDA_CHECK(cudaMemcpyAsync(d->hOut, d->dOut, L * 3 * sizeof(float), cudaMemcpyDeviceToHost, s));
		CUDA_CHECK(cudaStreamSynchronize(s));
		d->collect();
		gpuMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

		for (size_t k = first; k < last; k++){
			const Segment &g = segs[k];
			const float *res = d->hOut + offs[k - first] * 3;
			if (g.dst) std::memcpy(g.dst + g.s * 3, res + (g.s - g.b) * 3, (g.e - g.s) * 3 * sizeof(float));
			else formatOutput(*g.job, res);
		}
		first = last;
	}
	auto t2 = std::chrono::steady_clock::now();
	for (size_t i = 0; i < jobs.size(); i++) if (not longOut[i].empty()) formatOutput(*jobs[i], longOut[i].data());
	if (timing){
		auto t3 = std::chrono::steady_clock::now();
		fprintf(stderr, "gpunet: %zu reads, %zu segments: concat %.2f ms, gpu %.2f ms, format %.2f ms\n", jobs.size(), segs.size(), concatMs, gpuMs,
		        std::chrono::duration<double, std::milli>(t3 - t0).count() - concatMs - gpuMs);
	}
	(void) t2;
}

}
