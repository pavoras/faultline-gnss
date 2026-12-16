# T021 execution supplement

The frozen definition of P remains at the commit in D025. The T021 code
uses separate implementations of the station and network stages, ring
medians, seasonal scaling, detection, ranking, edges, box distances and
earthquake attribution. A change to this implementation requires review
before registration. This supplement alone does not register a run.

The inputs file records the SHA256 of each executed script, the cache
module, the preflight code, this supplement and the sample comparison in
`experiments/T021_global/equivalence.json`. The usual checks on the frozen
paths, committed code, registration and remote branch still apply.

Before the confirmation run, the global run, each resume, and each
registered stage B tile or shifted invocation, compare the frozen and
accelerated calculations on the recorded data. The inputs command runs the
same comparison before it writes the inputs file. Use the six station
series through the exclusive limit in the sample, all station lags, both
neighbourhood sizes at lag 7, the short 86-station ring slice, the six
extended boxes and the recorded pre-lock earthquake. Compare the
production detection limit and a separate 50-detection stress case. The
latter is confined to preflight. Compare the ordered bytes of the outputs,
including the serialized tile result, and their recorded reference
digests. Refuse on any discrepancy. The preflight reads no cache records.

The cache directory is specific to source and runtime versions. Each hit
must pass its checksum. Recompute a seeded sample of hits, by default 1%
with seed 2101, independently of scientific draws. Record the scope,
rate, seed, root, hits, misses and successful checks. Any disagreement
stops the run. Injected records are never published. Registered stage B
uses the same accelerated commands for every tile and injection.

The cache directory is keyed by the implementation files, the frozen
scripts, every source module and the Python, numpy, scipy and zlib
versions. It is not keyed by the BLAS library or the CPU. A registered run
and its cache are therefore valid on one machine only: stage A, stage B
and every resume run on the same machine with the same libraries, and a
cache directory is never copied to or reused on another machine.
