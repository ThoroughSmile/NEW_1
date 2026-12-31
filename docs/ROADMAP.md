# Roadmap

## Current priority: Native Q4 CPU

- Native Q4 is the only production inference route.
- Preserve strict model-profile, checksum, and tokenizer-mapping checks.
- Stop loading on any mismatch. Never retry or silently switch to another engine.
- Keep pinned llama.cpp solely as a separately selected CPU benchmark baseline.
- Restore missing source and rebuild the Native Q4-only Windows runtime package before collecting new target-machine performance results.
- Preserve test history and avoid repeating completed benchmarks without new evidence.

## Deferred: GPU acceleration

No alternate inference backend is being introduced while CPU qualification remains incomplete. Existing NEW_1 Vulkan F32 diagnostics are not a full-model execution path. Any future GPU runtime must be separately selected and must fail clearly if its requested device/backend is unavailable.

## Acceptance

The production package contains only NEW_1 executables, Native Q4 dependencies, license, and the Native Q4 model asset declaration. Workspace displays the active execution engine. A mismatched model fails before any process is launched.
