# How DNAscent_fast works

A plain-language explanation of what `DNAscent detect` does, why the original was slow, and what DNAscent_fast changes.
No programming background is needed.

## A few words used below

| Term | Meaning |
|---|---|
| **pA** | picoampere, a unit of electric current. A nanopore measures a tiny current (around a hundred pA) thousands of times per second while DNA slides through it; the level depends on which bases are in the pore. |
| **k-mer** | a short stretch of bases (here 9, e.g. `ATGTTCTGT`). The current mostly depends on the 9-mer inside the pore. |
| **CPU core** | the processor contains several cores (24 on the test server), each able to work on one read at a time. |
| **GPU** | graphics card: thousands of small calculators working in parallel, excellent at very repetitive calculations. |
| **thread** | one line of work given to a core (`-t 48` asks for 48 of them). |

## 1. What DNAscent detect does

For each read, DNAscent starts from the raw current recorded by the sequencer (pod5 file) and from the alignment of the read to
the genome (BAM file). For every thymidine (T) of the read, it answers one question: *is it a normal T, a BrdU or an EdU?*

![The six steps of DNAscent detect](figures/diagram_pipeline_steps.svg)

1. **Read the current.** The pod5 file stores the raw measurements of the read; they are converted into pA.
2. **Cut into events.** As the DNA moves through the pore one base at a time, the current stays at one level, then jumps to another.
   Each stretch at a roughly constant level is an *event*, i.e. one step of the DNA.
3. **Align events and bases.** A reference table (the *pore model*) gives the current each 9-mer normally produces. DNAscent matches
   the observed events to the expected levels of the read's sequence, to know which events belong to which base.
4. **Prepare the network inputs.** For each base: the 9-mer centred on it and the current measurements assigned to it (up to 20).
5. **Neural network.** A program that has *learned* to recognise patterns from examples, rather than following hand-written rules.
   The DNAscent authors trained it on reads where they knew which Ts were BrdU, EdU or normal. For each position, it looks at the current
   around it and gives three probabilities that add up to 1: normal T, BrdU, EdU. This is by far the heaviest step: about 3.5 million
   arithmetic operations per position.
6. **Write** the BrdU and EdU probabilities of every T to the `.detect` file.

## 2. What was slow

**The graphics card was not used.** The production build of DNAscent relies on TensorFlow 2.4, which cannot drive recent GPUs such as
the RTX 5090. Even with `--GPU 0`, the network ran on the processor.

![The old build could not use the GPU](figures/diagram_old_gpu_unused.svg)

**Reads were processed in batches, with idle cores.** The original reads a batch of reads from the BAM (16 per thread, 768 with
`-t 48`), shares them out among the cores, and waits until *every* read of the batch is finished before reading the next batch. Reads
have very different lengths, so most cores sit idle while one finishes a long read, and all of them wait while the next batch is read.
Below, 8 reads on 4 cores; block length is the time each read takes.

![Batch processing versus streaming](figures/diagram_batches_vs_streaming.svg)

**Even on a compatible GPU, TensorFlow wasted the card.** With a recent TensorFlow, one call to the network for a 1,000-base read takes
13 ms, of which only 2 ms are real computing on the GPU. The rest is overhead: about 1,300 small tasks organised one by one.

![TensorFlow overhead](figures/diagram_tensorflow_overhead.svg)

**The alignment table was filled one cell at a time.** Step 3 builds a table: each row is an event of the current, each column a base
of the read, and each **cell** scores how well "this event comes from this base" fits, given the best way of reaching it. The best path
through the table is the alignment. Only a band of 100 cells around the expected path is computed, and each cell needs the cells above,
on the left and up-left.

![The alignment table](figures/diagram_alignment_table.svg)

## 3. What DNAscent_fast does differently

**The neural network is rewritten for the GPU** (CUDA + cuBLAS, strict 32-bit floating point), without TensorFlow. It is *not* a new
network: it uses exactly the layers and the learned weights of the DNAscent model, exported from its files. To give the GPU large loads,
hundreds of reads are placed end to end, separated by 8 empty positions that are reset to zero at every stage of the network. The
network's window (up to 8 positions on each side) therefore never sees the neighbouring read, and the result is exactly the same as if
each read went through alone.

![Reads concatenated with neutral separators](figures/diagram_reads_concatenated.svg)

**An assembly line instead of batches.** One thread reads the BAM in the background, workers prepare reads (steps 1–4) and pick up a
new read as soon as they are free, the GPU computes the network for ready reads in large passes (step 5), and one thread writes the output
(step 6), in the same format as before.

**Alignment cells computed 8 at a time.** Cells on the same diagonal line of the alignment table do not depend on one another, so they are
computed 8 at a time with the processor's vector instructions (AVX-512), with exactly the same operations, in the same order.

![Eight independent cells computed together](figures/diagram_alignment_8_cells.svg)

Other preprocessing steps were lightened the same way, without changing a single result: constant calculations moved out of loops,
a faster median in the signal-rescaling step, and faster number formatting for the output file.

## 4. How we know the results are the same

- **Same reads, same positions, same k-mers** as the original, on every dataset tested.
- **Bit-identical preprocessing** (steps 1–4) before and after every optimisation, checked by a fingerprint of each read's network inputs.
- **BrdU/EdU probabilities** differ by at most ~0.00001 at any position, and more than 90% of the values are written exactly the same.
  The difference comes only from the order in which numbers are added inside the computer; TensorFlow itself shows differences of this
  size between its own CPU and GPU calculations.
- **Robustness:** reads that make the original crash (it has no error handling around a single read) are skipped and logged in
  `<output>.detect.log`, instead of stopping the whole run.
