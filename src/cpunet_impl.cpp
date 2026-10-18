//----------------------------------------------------------
// DNAscent_fast: CPU implementation of the detect CNN (see cpunet.h). Compiled once per vector
// width with CPUNET_NS = cpunet_v3 (x86-64-v3, AVX2 + FMA), cpunet_v4 (x86-64-v4, AVX-512) or
// cpunet_generic (any other CPU). Same layers and numerics as gpunet.cu:
//   GRU(16) x 2 over the 20 samples of a position (Masking(0): zero samples are skipped),
//   embeddings, conv1, 5 residual blocks of 6 separable convolutions + a conv shortcut,
//   conv2-4, Dense(3) + softmax. Conv1D 'same' with zero padding; inference BatchNormalization
//   as (x + bias) * s + t with s = gamma / sqrt(var + eps), t = beta - mean * s.
// Activations are position-major (rows of C floats). Vector code uses the compiler's vector
// extensions (GCC and Clang), so the same source gives AVX2, AVX-512 or NEON code.
//----------------------------------------------------------

#include "cpunet.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <atomic>
#include <chrono>
#include <cstdio>

#ifndef CPUNET_NS
#define CPUNET_NS cpunet_generic
#endif

namespace df {
namespace CPUNET_NS {

#if defined(__AVX512F__)
constexpr int V = 16;     //floats per vector
constexpr int RB = 8;     //rows (positions) per GEMM tile; a tile is RB x 2 vectors of output channels
#elif defined(__AVX2__)
constexpr int V = 8;
constexpr int RB = 6;
#elif defined(__aarch64__)
constexpr int V = 4;
constexpr int RB = 8;
#else
constexpr int V = 4;
constexpr int RB = 4;
#endif

typedef float vf __attribute__((vector_size(V * 4)));
typedef int32_t vi __attribute__((vector_size(V * 4)));

//vector op scalar broadcasts the scalar (one instruction)
static inline vf splat(float x){ vf z = {}; return z + x; }
static inline vi splati(int32_t x){ vi z = {}; return z + x; }
static inline vf load(const float *p){ vf v; std::memcpy(&v, p, sizeof v); return v; }
static inline void store(float *p, vf v){ std::memcpy(p, &v, sizeof v); }
static inline vi asInt(vf v){ vi r; std::memcpy(&r, &v, sizeof r); return r; }
static inline vf asFloat(vi v){ vf r; std::memcpy(&r, &v, sizeof r); return r; }
static inline vf select(vi mask, vf a, vf b){ return asFloat((mask & asInt(a)) | (~mask & asInt(b))); }   //mask ? a : b

//expf, Cephes polynomial (relative error ~1e-7), on [-87.3, 88.3]
static inline vf vexp(vf x){
	x = select(x > splat(88.3762626647949f), splat(88.3762626647949f), x);
	x = select(x < splat(-87.3365447505531f), splat(-87.3365447505531f), x);
	vf fx = x * splat(1.44269504088896341f) + splat(0.5f);
	vi n = __builtin_convertvector(fx, vi);                         //truncation, then floor:
	n = n - ((__builtin_convertvector(n, vf) > fx) & splati(1));    //(comparisons give -1/0)
	vf fn = __builtin_convertvector(n, vf);
	x = x - fn * splat(0.693359375f) - fn * splat(-2.12194440e-4f);
	vf z = x * x;
	vf y = splat(1.9875691500E-4f);
	y = y * x + splat(1.3981999507E-3f);
	y = y * x + splat(8.3334519073E-3f);
	y = y * x + splat(4.1665795894E-2f);
	y = y * x + splat(1.6666665459E-1f);
	y = y * x + splat(5.0000001201E-1f);
	y = y * z + x + splat(1.0f);
	return y * asFloat((n + splati(127)) << 23);
}

//tanhf, Cephes (polynomial below 0.625, 1 - 2 / (exp(2|x|) + 1) above)
static inline vf vtanh(vf x){
	vf ax = asFloat(asInt(x) & splati(0x7fffffff));
	vf z = x * x;
	vf p = splat(-5.70498872745E-3f);
	p = p * z + splat(2.06390887954E-2f);
	p = p * z + splat(-5.37397155531E-2f);
	p = p * z + splat(1.33314422036E-1f);
	p = p * z + splat(-3.33332819422E-1f);
	vf small = p * z * x + x;
	vf e = vexp(splat(2.0f) * select(ax > splat(9.0f), splat(9.0f), ax));   //tanh(9) = 1 in float
	vf big = splat(1.0f) - splat(2.0f) / (e + splat(1.0f));
	big = asFloat(asInt(big) | (asInt(x) & splati((int32_t) 0x80000000)));  //sign of x
	return select(ax < splat(0.625f), small, big);
}

static inline vf vsigmoid(vf x){ return splat(1.0f) / (splat(1.0f) + vexp(-x)); }

static constexpr int GRU_UNITS = 16, GRU_GATES = 48, EMB_CORE = 32, EMB_RES = 16, CONCAT = 64, MAXC = 256;
static constexpr int PAD = 8;           //largest half kernel (17 / 2): zero rows before and after a conv input
static constexpr int RADIUS = 124;      //receptive radius: conv1 1 + blocks 6 x (2 + 2 + 4 + 4 + 8) + conv2-4 3
static constexpr float BN_EPS = 1e-3f;

struct Conv { int k = 0, cin = 0, cout = 0; std::vector<float> w, bias; };               //w: k x cin x cout
struct Sep { int k = 0, cin = 0, cout = 0; std::vector<float> dw, pw, bias; };           //dw: k x cin, pw: cin x cout
struct BN { std::vector<float> s, t; };
struct Block { Sep sep[6]; BN bn[6]; Conv branch1; BN bn1; };

//per-thread activation buffers: (PAD + rows + PAD) x MAXC floats each
struct Buffers {
	size_t rows = 0;
	std::vector<float> mem[5];
	float *buf[5] = {nullptr};
	std::vector<float> out;
	void reserve(size_t L){
		if (L <= rows) return;
		for (int i = 0; i < 5; i++){
			mem[i].assign((L + 2 * PAD) * MAXC, 0.0f);
			buf[i] = mem[i].data() + PAD * MAXC;
		}
		rows = L;
	}
	void release(){ for (int i = 0; i < 5; i++){ std::vector<float>().swap(mem[i]); buf[i] = nullptr; } rows = 0; }
};
static thread_local Buffers tb;

//optional per-layer-type thread time (DF_CPUNET_PROF=1), printed at exit
enum Cat { C_GRU, C_CONVK, C_POINTWISE, C_DEPTHWISE, C_ELEMENTWISE, C_DENSE, C_N };
static const char *catNames[C_N] = {"gru+embed", "conv k>1", "pointwise", "depthwise", "bn/tanh/add", "dense"};
static std::atomic<long long> catNs[C_N];
static const bool prof = getenv("DF_CPUNET_PROF") and atoi(getenv("DF_CPUNET_PROF"));
static void printProfile(){ if (not prof) return; fprintf(stderr, "CPUNET thread-s:"); for (int i = 0; i < C_N; i++) fprintf(stderr, " %s %.1f |", catNames[i], catNs[i] / 1e9); fprintf(stderr, "\n"); }
struct Tick {
	std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
	void operator()(int cat){ if (not prof) return; auto n = std::chrono::steady_clock::now(); catNs[cat] += std::chrono::duration_cast<std::chrono::nanoseconds>(n - t).count(); t = n; }
};

class Net : public CpuNetImpl {
public:
	explicit Net(const std::map<std::string, HostTensor> &w);
	void forward(const Job &job, float *out) override;
	const char *name() const override;
	void report() const override { printProfile(); }
private:
	Conv conv1, conv2, conv3, conv4;
	BN bnConv1, bnConv2, bnConv3;
	Block blocks[5];
	std::vector<float> embCore, embRes;
	std::vector<float> k1, r1, b1, k2, r2, b2, dense, denseBias;
	size_t window;

	void window_forward(const Job &job, size_t b, size_t e, float *out);   //positions [b, e) of the job
	void gruEmbed(const Job &job, size_t b, size_t L, float *X);
	static void conv(const float *in, int cin, const float *w, int k, int cout, int L, float *out);
	static void depthwise(const float *in, const float *w, int k, int C, int L, float *out);
	static void biasBnTanh(float *x, const float *bias, const BN &bn, int C, int L, float *out);
	static void zeroTail(float *x, int C, int L){ std::memset(x + (size_t) L * C, 0, (size_t) PAD * C * sizeof(float)); }
};

static Conv makeConv(const std::map<std::string, HostTensor> &w, const std::string &name, int k, int cin, int cout){
	Conv c; c.k = k; c.cin = cin; c.cout = cout;
	c.w = getWeight(w, name + ".kernel", {k, cin, cout}).data;
	c.bias = getWeight(w, name + ".bias", {cout}).data;
	return c;
}
static Sep makeSep(const std::map<std::string, HostTensor> &w, const std::string &name, int k, int cin, int cout){
	Sep s; s.k = k; s.cin = cin; s.cout = cout;
	s.dw = getWeight(w, name + ".depthwise", {k, cin, 1}).data;
	s.pw = getWeight(w, name + ".pointwise", {1, cin, cout}).data;
	s.bias = getWeight(w, name + ".bias", {cout}).data;
	return s;
}
static BN makeBn(const std::map<std::string, HostTensor> &w, const std::string &name, int c){
	auto &g = getWeight(w, name + ".gamma", {c}).data, &b = getWeight(w, name + ".beta", {c}).data;
	auto &m = getWeight(w, name + ".moving_mean", {c}).data, &v = getWeight(w, name + ".moving_variance", {c}).data;
	BN r; r.s.resize(c); r.t.resize(c);
	for (int i = 0; i < c; i++){
		float inv = (1.0f / std::sqrt(v[i] + BN_EPS)) * g[i];
		r.s[i] = inv; r.t[i] = b[i] - m[i] * inv;
	}
	return r;
}

Net::Net(const std::map<std::string, HostTensor> &w){
	conv1 = makeConv(w, "conv1", 3, CONCAT, 64);
	bnConv1 = makeBn(w, "bn_conv1", 64);
	struct Spec { int stage, cin, cout, k; } specs[5] = {{2, 64, 64, 5}, {3, 64, 64, 5}, {4, 64, 128, 9}, {5, 128, 128, 9}, {6, 128, 256, 17}};
	for (int b = 0; b < 5; b++){
		const Spec &s = specs[b];
		std::string pre = "res" + std::to_string(s.stage) + "a_branch", bnPre = "bn" + std::to_string(s.stage) + "a_branch";
		for (int i = 0; i < 6; i++){
			std::string suffix = "2" + std::string(1, (char) ('a' + i));
			blocks[b].sep[i] = makeSep(w, pre + suffix, s.k, i == 0 ? s.cin : s.cout, s.cout);
			blocks[b].bn[i] = makeBn(w, bnPre + suffix, s.cout);
		}
		blocks[b].branch1 = makeConv(w, pre + "1", s.k, s.cin, s.cout);
		blocks[b].bn1 = makeBn(w, bnPre + "1", s.cout);
	}
	conv2 = makeConv(w, "conv2", 3, 256, 256);
	bnConv2 = makeBn(w, "bn_conv2", 256);
	conv3 = makeConv(w, "conv3", 3, 256, 128);
	bnConv3 = makeBn(w, "bn_conv3", 128);
	conv4 = makeConv(w, "conv4", 3, 128, 64);
	embCore = getWeight(w, "emb.core_residual", {1025, EMB_CORE}).data;
	embRes = getWeight(w, "emb.embedding_residual", {257, EMB_RES}).data;
	k1 = getWeight(w, "gru1.kernel", {1, GRU_GATES}).data; r1 = getWeight(w, "gru1.recurrent", {GRU_UNITS, GRU_GATES}).data;
	b1 = getWeight(w, "gru1.bias", {2, GRU_GATES}).data;
	k2 = getWeight(w, "gru2.kernel", {GRU_UNITS, GRU_GATES}).data; r2 = getWeight(w, "gru2.recurrent", {GRU_UNITS, GRU_GATES}).data;
	b2 = getWeight(w, "gru2.bias", {2, GRU_GATES}).data;
	dense = getWeight(w, "dense.kernel", {64, 3}).data; denseBias = getWeight(w, "dense.bias", {3}).data;
	const char *wv = getenv("DF_CPU_WINDOW");
	window = std::max<size_t>(1024, wv ? (size_t) atol(wv) : 8192);
}

const char *Net::name() const {
#if defined(__AVX512F__)
	return "CPU (AVX-512)";
#elif defined(__AVX2__)
	return "CPU (AVX2)";
#elif defined(__aarch64__)
	return "CPU (NEON)";
#else
	return "CPU";
#endif
}

//out (L x cout) = sum_j in(rows shifted by j - k/2) . W_j, cout a multiple of 2V; in has PAD zero rows on both sides
void Net::conv(const float *in, int cin, const float *w, int k, int cout, int L, float *out){
	const int h = k / 2;
	for (int co = 0; co < cout; co += 2 * V){
		int p = 0;
		for (; p + RB <= L; p += RB){
			vf acc0[RB], acc1[RB];
			for (int r = 0; r < RB; r++){ acc0[r] = splat(0.0f); acc1[r] = splat(0.0f); }
			for (int j = 0; j < k; j++){
				const float *src = in + (long) (p + j - h) * cin;
				const float *wj = w + (size_t) j * cin * cout + co;
				for (int ci = 0; ci < cin; ci++){
					vf w0 = load(wj + (size_t) ci * cout), w1 = load(wj + (size_t) ci * cout + V);
					for (int r = 0; r < RB; r++){
						vf a = splat(src[(long) r * cin + ci]);
						acc0[r] += a * w0; acc1[r] += a * w1;
					}
				}
			}
			for (int r = 0; r < RB; r++){ store(out + (size_t) (p + r) * cout + co, acc0[r]); store(out + (size_t) (p + r) * cout + co + V, acc1[r]); }
		}
		for (; p < L; p++){
			vf acc0 = splat(0.0f), acc1 = splat(0.0f);
			for (int j = 0; j < k; j++){
				const float *src = in + (long) (p + j - h) * cin;
				const float *wj = w + (size_t) j * cin * cout + co;
				for (int ci = 0; ci < cin; ci++){
					vf a = splat(src[ci]);
					acc0 += a * load(wj + (size_t) ci * cout); acc1 += a * load(wj + (size_t) ci * cout + V);
				}
			}
			store(out + (size_t) p * cout + co, acc0); store(out + (size_t) p * cout + co + V, acc1);
		}
	}
}

//depthwise conv ('same'): out[p, c] = sum_j in[p - h + j, c] * w[j, c]
void Net::depthwise(const float *in, const float *w, int k, int C, int L, float *out){
	const int h = k / 2;
	for (int p = 0; p < L; p++){
		const float *src = in + (long) (p - h) * C;
		float *o = out + (size_t) p * C;
		for (int c = 0; c < C; c += V){
			vf a = splat(0.0f);
			for (int j = 0; j < k; j++) a += load(src + (long) j * C + c) * load(w + j * C + c);
			store(o + c, a);
		}
	}
}

//tanh((x + bias) * s + t), and PAD zero rows after the L positions (next conv's tail padding)
void Net::biasBnTanh(float *x, const float *bias, const BN &bn, int C, int L, float *out){
	for (int p = 0; p < L; p++){
		const float *xi = x + (size_t) p * C;
		float *o = out + (size_t) p * C;
		for (int c = 0; c < C; c += V) store(o + c, vtanh((load(xi + c) + load(bias + c)) * load(bn.s.data() + c) + load(bn.t.data() + c)));
	}
	zeroTail(out, C, L);
}

//both GRUs over the RAWDEPTH samples of each position (V positions at a time, one per lane) + the embeddings -> 64-channel rows
void Net::gruEmbed(const Job &job, size_t b, size_t L, float *X){
	for (size_t p0 = 0; p0 < L; p0 += V){
		const int n = (int) std::min<size_t>(V, L - p0);
		vf h1[GRU_UNITS], h2[GRU_UNITS];
		for (int u = 0; u < GRU_UNITS; u++){ h1[u] = splat(0.0f); h2[u] = splat(0.0f); }
		for (int t = 0; t < (int) RAWDEPTH; t++){
			vf x = splat(0.0f);
			for (int l = 0; l < n; l++) x[l] = job.signal[(b + p0 + l) * RAWDEPTH + t];
			vi keep = x == splat(0.0f);   //Masking(0): a zero sample leaves both states unchanged
			if (n == V){ bool all = true; for (int l = 0; l < V; l++) all = all and keep[l]; if (all) continue; }
			//GRU 1 (input size 1)
			vf mx[GRU_GATES], mh[GRU_GATES];
			for (int g = 0; g < GRU_GATES; g++){
				mx[g] = x * splat(k1[g]) + splat(b1[g]);
				vf c = splat(0.0f);
				for (int i = 0; i < GRU_UNITS; i++) c += h1[i] * splat(r1[i * GRU_GATES + g]);
				mh[g] = c + splat(b1[GRU_GATES + g]);
			}
			vf n1[GRU_UNITS];
			for (int u = 0; u < GRU_UNITS; u++){
				vf z = vsigmoid(mx[u] + mh[u]);
				vf r = vsigmoid(mx[GRU_UNITS + u] + mh[GRU_UNITS + u]);
				vf hh = vtanh(mx[2 * GRU_UNITS + u] + r * mh[2 * GRU_UNITS + u]);
				n1[u] = select(keep, h1[u], z * h1[u] + (splat(1.0f) - z) * hh);
			}
			for (int u = 0; u < GRU_UNITS; u++) h1[u] = n1[u];
			//GRU 2 (input = GRU 1's state)
			for (int g = 0; g < GRU_GATES; g++){
				vf a = splat(0.0f);
				for (int i = 0; i < GRU_UNITS; i++) a += h1[i] * splat(k2[i * GRU_GATES + g]);
				mx[g] = a + splat(b2[g]);
				vf c = splat(0.0f);
				for (int i = 0; i < GRU_UNITS; i++) c += h2[i] * splat(r2[i * GRU_GATES + g]);
				mh[g] = c + splat(b2[GRU_GATES + g]);
			}
			for (int u = 0; u < GRU_UNITS; u++){
				vf z = vsigmoid(mx[u] + mh[u]);
				vf r = vsigmoid(mx[GRU_UNITS + u] + mh[GRU_UNITS + u]);
				vf hh = vtanh(mx[2 * GRU_UNITS + u] + r * mh[2 * GRU_UNITS + u]);
				h2[u] = select(keep, h2[u], z * h2[u] + (splat(1.0f) - z) * hh);
			}
		}
		for (int l = 0; l < n; l++){
			size_t p = b + p0 + l;
			float *o = X + (p0 + l) * CONCAT;
			//embedding_lookup of Cast<int32>(input); an out-of-range index gives zeros, as the GPU version
			int ic = (int) job.core[p], ir = (int) job.residual[p];
			for (int c = 0; c < EMB_CORE; c++) o[c] = (ic >= 0 and ic < 1025) ? embCore[ic * EMB_CORE + c] : 0.0f;
			for (int c = 0; c < EMB_RES; c++) o[EMB_CORE + c] = (ir >= 0 and ir < 257) ? embRes[ir * EMB_RES + c] : 0.0f;
			for (int u = 0; u < GRU_UNITS; u++) o[EMB_CORE + EMB_RES + u] = h2[u][l];
		}
	}
	zeroTail(X, CONCAT, (int) L);
}

void Net::window_forward(const Job &job, size_t b, size_t e, float *out){
	const int L = (int) (e - b);
	tb.reserve(L);
	float *A = tb.buf[0], *X = tb.buf[1], *T = tb.buf[2], *Y = tb.buf[3], *Z = tb.buf[4];
	//leading pad rows: zero (they may hold values of a previous, wider layer)
	for (int i = 0; i < 5; i++) std::memset(tb.buf[i] - PAD * MAXC, 0, PAD * MAXC * sizeof(float));

	Tick tk;
	gruEmbed(job, b, L, X); tk(C_GRU);
	conv(X, CONCAT, conv1.w.data(), 3, 64, L, Y); tk(C_CONVK);
	biasBnTanh(Y, conv1.bias.data(), bnConv1, 64, L, A); tk(C_ELEMENTWISE);
	for (Block &bl : blocks){
		const float *x = A;
		for (int i = 0; i < 6; i++){
			Sep &s = bl.sep[i];
			std::memset(T - PAD * s.cin, 0, PAD * s.cin * sizeof(float));   //depthwise input pads are x's; T is the pointwise input
			depthwise(x, s.dw.data(), s.k, s.cin, L, T); tk(C_DEPTHWISE);
			conv(T, s.cin, s.pw.data(), 1, s.cout, L, Y); tk(C_POINTWISE);
			if (i < 5){ biasBnTanh(Y, s.bias.data(), bl.bn[i], s.cout, L, X); x = X; tk(C_ELEMENTWISE); }
		}
		conv(A, bl.branch1.cin, bl.branch1.w.data(), bl.branch1.k, bl.branch1.cout, L, Z); tk(C_CONVK);
		const int C = bl.branch1.cout;
		const float *ba = bl.sep[5].bias.data(), *sa = bl.bn[5].s.data(), *ta = bl.bn[5].t.data();
		const float *bb = bl.branch1.bias.data(), *sb = bl.bn1.s.data(), *tbn = bl.bn1.t.data();
		for (int p = 0; p < L; p++){
			const float *ya = Y + (size_t) p * C, *zb = Z + (size_t) p * C;
			float *o = A + (size_t) p * C;
			for (int c = 0; c < C; c += V){
				vf u = (load(ya + c) + load(ba + c)) * load(sa + c) + load(ta + c);
				vf v = (load(zb + c) + load(bb + c)) * load(sb + c) + load(tbn + c);
				store(o + c, vtanh(u + v));
			}
		}
		zeroTail(A, C, L);
		//the pad rows before A now must be zero for C channels (A was written with a different C before)
		std::memset(A - PAD * MAXC, 0, PAD * MAXC * sizeof(float));
		tk(C_ELEMENTWISE);
	}
	conv(A, 256, conv2.w.data(), 3, 256, L, Y); tk(C_CONVK);
	biasBnTanh(Y, conv2.bias.data(), bnConv2, 256, L, X); tk(C_ELEMENTWISE);
	conv(X, 256, conv3.w.data(), 3, 128, L, Y); tk(C_CONVK);
	biasBnTanh(Y, conv3.bias.data(), bnConv3, 128, L, X); tk(C_ELEMENTWISE);
	conv(X, 128, conv4.w.data(), 3, 64, L, Y); tk(C_CONVK);
	//conv4 bias, Dense(3), softmax (same operations as the GPU kernel)
	for (int p = 0; p < L; p++){
		const float *r = Y + (size_t) p * 64;
		float z[3];
		for (int k = 0; k < 3; k++){
			float a = 0.0f;
			for (int c = 0; c < 64; c++) a += (r[c] + conv4.bias[c]) * dense[c * 3 + k];
			z[k] = a + denseBias[k];
		}
		float m = std::max(z[0], std::max(z[1], z[2]));
		float e0 = std::exp(z[0] - m), e1 = std::exp(z[1] - m), e2 = std::exp(z[2] - m);
		float sum = e0 + e1 + e2;
		out[p * 3 + 0] = e0 / sum; out[p * 3 + 1] = e1 / sum; out[p * 3 + 2] = e2 / sum;
	}
	tk(C_DENSE);
}

void Net::forward(const Job &job, float *out){
	const size_t N = job.N;
	if (N <= window){ window_forward(job, 0, N, out); return; }
	//long read: windows of `window` positions, each computed with RADIUS extra positions on both sides
	std::vector<float> tmp;
	for (size_t s = 0; s < N; s += window){
		size_t e = std::min(N, s + window);
		size_t b = s >= (size_t) RADIUS ? s - RADIUS : 0, f = std::min(N, e + RADIUS);
		tmp.resize((f - b) * 3);
		window_forward(job, b, f, tmp.data());
		std::memcpy(out + s * 3, tmp.data() + (s - b) * 3, (e - s) * 3 * sizeof(float));
	}
	tb.release();   //don't keep window-sized buffers per thread after a long read
}

CpuNetImpl *make(const std::map<std::string, HostTensor> &w){ return new Net(w); }

}
}
