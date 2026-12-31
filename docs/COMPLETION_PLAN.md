# Completion plan

## Production runtime

- [x] Declare Native Q4 as the only NEW_1 production engine.
- [x] Remove the llama.cpp server and launcher from the runtime manifest and packaging path.
- [x] Remove automatic model fallback and make profile/checksum mismatch a hard load error.
- [x] Require Native Q4 arguments in the daemon and HTTP bridge.
- [x] Keep llama.cpp only as an explicit CPU reference benchmark with a separate build configuration.
- [ ] Restore the missing `src/model/qwen35_weights.cpp` from the source archive and confirm it is present on `main`.
- [ ] Complete a clean Windows Native Q4-only build and replace the old embedded server/daemon binaries.
- [ ] Import the rebuilt package and perform one targeted real-model generation check.

## Performance qualification

Preserve existing valid kernel-correctness and matched benchmark history. The previous local Workspace comparison is not accepted as a Native Q4 measurement because the old runtime could silently fall back. Do not repeat the full historical test matrix. After the native-only package is rebuilt, run a targeted startup/generation check, then a matched CPU-reference comparison with identical prompt token IDs, model revision, context, worker count, and phase-specific timings.

GPU acceleration remains deferred until Native Q4 CPU is qualified on the target machine.
