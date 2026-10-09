# DNAscent_fast

**A GPU-accelerated, streaming rewrite of `DNAscent detect` for BrdU/EdU detection in Oxford Nanopore R10.4.1 reads.**
Same trained model, same algorithm, same `.detect` output, and **17–25× faster** on real data.

![Runtime of the original DNAscent and DNAscent_fast on four datasets](docs/figures/runtime.svg)

| | |
|---|---|
| **Speed** | 17–25× faster than the production DNAscent build on the same machine; a million short reads in about a minute instead of 19 minutes |
| **Same results** | BrdU/EdU probabilities within 0.00001 of the original at every position; >90% of values written identically |
| **Drop-in** | same command line, same options, same `.detect` format, so downstream scripts are unchanged |
| **More robust** | reads that crash the original are skipped and logged instead of stopping the run |

## Contents

- [How it works](#how-it-works)
- [Validation](#validation)
- [Building](#building)
- [Usage](#usage)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Credits and license](#credits-and-license)

## How it works

`DNAscent detect` prepares each read on the CPU (signal, event detection, alignment of events to bases), then runs a neural network
that gives, for every thymidine, the probability of being a BrdU or an EdU. DNAscent_fast keeps every step and every learned weight,
and changes how the work is executed:

| | Original DNAscent | DNAscent_fast |
|---|---|---|
| Neural network | TensorFlow 2.4, which cannot use recent GPUs (RTX 50xx), so it runs on the CPU | re-implemented in CUDA + cuBLAS (strict FP32) with the original weights; hundreds of reads per GPU pass |
| Scheduling | batches of reads; every core waits for the slowest read of its batch | continuous pipeline: reader → workers → GPU → writer |
| Alignment (banded + Viterbi) | one cell at a time | 8 independent cells at a time (AVX-512), bit-identical |
| Error handling | one bad read aborts the whole run | the read is skipped and logged |

![Batch processing in the original versus streaming in DNAscent_fast](docs/figures/diagram_batches_vs_streaming.svg)

To fill the GPU, reads are placed end to end with 8 neutral positions between them, reset to zero at every layer. This is exactly
each read's own zero padding, so batching changes nothing in the results.

![Reads concatenated for one GPU pass](docs/figures/diagram_reads_concatenated.svg)

A step-by-step explanation for non-programmers, with diagrams, is in **[docs/how_it_works.md](docs/how_it_works.md)**.

## Validation

### Datasets

Four datasets of *S. cerevisiae* DNA sequenced on R10.4.1 PromethION flow cells, chosen to cover short and long reads, with and without
BrdU. Each is a random sample of a real sequencing run.

| Dataset | Description | Sample | Reads analysed | Median read length |
|---|---|---|---:|---:|
| **A** | Short reads, BrdU-labelled. Molecules are cut into short fragments before alignment. | 1,998,065 alignments (6% of one run part) | 931,455 | 161 bp |
| **B** | Long reads, BrdU-labelled (gap-filling labelling assay), W303 background. | 5,884 alignments from two pod5 files | 4,133 | 6.1 kb |
| **C** | Long reads, **no BrdU**: unlabelled control from a DNA-methylation experiment. | 29,849 alignments | 19,105 | 1.7 kb |
| **D** | Short reads, BrdU-labelled, independent experiment (used during development). | 100,000 alignments | 86,676 | 164 bp |

![Read length distribution of the four datasets](docs/figures/read_lengths.svg)

Settings were those used in production for each type of data: `-l 100 -q 0` for short reads, `-l 250` for long reads. The original ran
with the production command (`-t 96 --GPU 0`, or `-t 48` for D) and DNAscent_fast with `-t 48 --GPU 0` (one GPU).

**Test machine:** AMD Ryzen Threadripper 7960X (24 cores / 48 threads), 2× NVIDIA RTX 5090, 128 GB RAM, Ubuntu.

### Speed

| Dataset | Original | DNAscent_fast | Speed-up |
|---|---:|---:|---:|
| A · 1,000,000 short reads | 1,125 s | 64.0 s | **17.6×** |
| B · long reads, BrdU | 197 s | 8.0 s | **24.7×** |
| C · long reads, no BrdU | 279 s | 11.8 s | **23.6×** |
| D · 100,000 short reads | 111 s | 6.6 s | **16.8×** |

Times include start-up. Loading a large DNAscent index is a fixed cost (about 52 s for the original and 11.5 s for DNAscent_fast with a
19-million-read index). Extrapolated to a full run of ~16 million short reads, this is ~4.9 h → ~14 min.

### Agreement with the original

Both versions report the **same reads, the same positions and the same k-mers**. For every thymidine we compared the probabilities
written by both programs (6 decimals in the `.detect` file):

![Distribution of the difference in BrdU probability per position](docs/figures/agreement.svg)

| Dataset | Thymidines | Largest BrdU difference | Identical values | BrdU calls at 0.6 | Calls that differ | Reads with a different BrdU score* |
|---|---:|---:|---:|---:|---:|---:|
| A | 52.7 M | 0.000009 | 90.9% | 3,069,823 | 2 | 2 / 929,626 |
| B | 13.4 M | 0.000009 | 92.8% | 1,319,539 | 1 | 1 / 4,132 |
| C | 23.2 M | 0.000011 | 93.2% | 1,381,361 | 5 | 5 / 19,092 |
| D | 5.4 M | 0.000009 | 80.2% | 396,090 | 0 | 0 / 86,545 |

\* fraction of Ts with P(BrdU) ≥ 0.6 per read, as computed by the downstream analysis script.

The differences come only from the order of floating-point additions (TensorFlow itself shows differences of this size between its CPU
and GPU code). A call can only change for a probability sitting exactly on the threshold: every such position reads 0.600000 in one version
and 0.599999 in the other, i.e. a few positions per ten million.

![BrdU probability distributions, original versus DNAscent_fast](docs/figures/brdu_distributions.svg)

![Per-read BrdU score, original versus DNAscent_fast](docs/figures/per_read_scores.svg)

The preprocessing (steps before the neural network) was additionally checked to be **bit-identical** before and after every
optimisation, using a fingerprint of the network inputs of every read.

### Robustness

The original stops the whole run on some reads (in our data, in a highly repetitive region with very deep coverage), which forced runs
to be restarted manually after the offending read. We reproduced two such crashes, a segmentation fault and an uncaught
"Negative value passed to natural log function". In both cases a single read causes it; in the second, the original's signal-rescaling
step produces an invalid value (NaN) for that read. DNAscent_fast computes the same invalid value, rejects that one read, lists it in
`<output>.detect.log`, and finishes the run. On all reads the original processed before crashing, the two versions agree within 0.000005.

### Two users on one server

![Runtime with one or two simultaneous runs](docs/figures/concurrency.svg)

The CPU (preprocessing) is the limiting resource once the network runs on the GPU. Two people can run at the same time with `-t 24` each,
one per GPU (`--GPU 0` and `--GPU 1`): each run takes ~1.7× longer than alone with `-t 48`, and the server processes ~17% more reads per hour
in total.

## Building

Requirements: Linux, g++ (C++17), CUDA 12.8 (nvcc, cuBLAS) and an NVIDIA GPU. The `Makefile` targets compute capability 12.0 (RTX 50xx); add
`-gencode` lines for other GPUs. The build links against libraries and models from an existing DNAscent build:

| Link | Content |
|---|---|
| `tensorflow/` | TensorFlow C library (used only for the CPU-only mode) |
| `dnn_models/` | DNAscent SavedModels (`detect_model_BrdUEdU_DNAr10_4_1`) |
| `pore_models/` | DNAscent pore models (`r10.4.1_400bps.nucleotide.9mer.model`) |
| `third_party/htslib`, `third_party/pod5-file-format` | built htslib and pod5 C++ libraries |

```bash
ln -s <dnascent_build>/tensorflow tensorflow
ln -s <dnascent_build>/dnn_models dnn_models
ln -s <dnascent_build>/pore_models pore_models
mkdir -p third_party bin
ln -s <dnascent_build>/htslib third_party/htslib
ln -s <dnascent_build>/pod5-file-format third_party/pod5-file-format
make
```

`-ffp-contract=off` and `--fmad=false` keep floating-point results identical to the original; do not remove them.
The network weights (`models/detect_BrdUEdU_r10_4_1.dfw`) were exported from the DNAscent SavedModel with
`tools/export_weights.py <saved_model_dir> <out.dfw>`.

## Usage

```bash
bin/DNAscent detect -b alignment.bam -r reference.fa -i index.dnascent -o output.detect -t 48 --GPU 0 -l 100 -q 0
```

| Option | Meaning |
|---|---|
| `-b` | alignment BAM |
| `-r` | reference FASTA |
| `-i` | DNAscent index (built with the original `DNAscent index -f <pod5 folder>`) |
| `-o` | output, must end in `.detect`; skipped and failed reads are listed in `<output>.detect.log` |
| `-t` | worker threads (number of hardware threads of the machine; half of it when two runs share it) |
| `--GPU` | GPU(s) to use: `0`, `1` or `0,1`. Without `--GPU`, the network runs on the CPU (TensorFlow), ~2× faster than the original |
| `-q`, `-l` | minimum mapping quality (default 20) and minimum mapped length (default 1000 bp) |
| `--batch` | accepted for compatibility, ignored |

Reads are written in completion order rather than input order. The `.detect` header reports `#Version 4.2.1-fast`.

Diagnostics (environment variables): `DF_STATS=1` prints a timeline and where threads wait; `DF_PREP_PROF=1` prints preprocessing
time per step; `DF_GPUNET_PROF=1` prints GPU time per layer type; `DF_DEBUG_READ=<read id>` prints the scaling of one read.

## Repository layout

| Path | Content |
|---|---|
| `src/main.cpp` | streaming pipeline and command line |
| `src/preprocess.cpp` | per-read preprocessing, reproducing the original operation for operation |
| `src/gpunet.cu`, `src/gpunet.h` | the detect CNN in CUDA + cuBLAS |
| `src/cnn.cpp`, `src/cnn.h` | TensorFlow C API wrapper (CPU-only mode) |
| `src/scrappie/` | event detection (scrappie, as in DNAscent) |
| `models/` | exported network weights |
| `tools/export_weights.py` | weight export from the DNAscent SavedModel |
| `tools/prep_hash.cpp`, `tools/cmp_full.py`, `tools/test_fixed6.cpp` | validation: preprocessing fingerprints, `.detect` comparison, exhaustive check of the number formatting |
| `tools/bench_cnn.cpp`, `tools/check_gpunet.cpp`, `tools/prototype_pytorch/` | network benchmarks, GPU network versus TensorFlow, reference PyTorch re-implementation |
| `docs/` | [how it works](docs/how_it_works.md) and figures |

## Limitations

- Only the R10.4.1 BrdU/EdU `detect` model is supported, with `.detect` output. Other DNAscent commands (`index`, `forkSense`, …)
  remain in the original.
- The GPU code requires an NVIDIA GPU and is built for compute capability 12.0 by default.
- Probabilities match the original to ~1e-5, not bit for bit (the preprocessing is bit-identical; the network's summation order differs).

## Credits and license

DNAscent is developed by the [Boemo Group](https://www.boemogroup.org/) ([MBoemo/DNAscent](https://github.com/MBoemo/DNAscent)).
DNAscent_fast reuses its trained model, pore model and preprocessing algorithms, and is distributed under the same license, **GPL-3.0**
(see `LICENSE`). Event detection comes from scrappie (Oxford Nanopore Technologies), as in DNAscent.
