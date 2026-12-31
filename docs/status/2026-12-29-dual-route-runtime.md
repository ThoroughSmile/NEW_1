# NEW_1 Dual-Route Runtime Compatibility Status — 29 December 2026

## What was wrong

The generic Workspace package declared GGUF model support, but the daemon unconditionally called NEW_1's Qwen3.5-specific model metadata loader. The optional native Q4 graph and its model asset are designed for one exact Qwen3.5 0.8B architecture and tensor layout. Other GGUF models could be selected in Workspace but were not supported by that daemon path.

## Intended runtime architecture

- Native Qwen3.5 0.8B Q4 remains the optimized specialized path.
- The same package now includes a pinned upstream llama.cpp CPU server as a general GGUF fallback.
- Workspace inspects the selected GGUF before model switching. Only a complete match to the native Q4 metadata contract selects the specialized daemon and downloads the Q4 asset. Other valid GGUF architectures or sizes use the packaged llama.cpp server.
- No model-name registration list is introduced. Actual support breadth is determined by the pinned llama.cpp version's GGUF support.

## Integrity and safety boundaries

The native C++ architecture/tensor checks remain strict. The Workspace metadata preflight is bounded and checks the complete metadata used by the native loader. The general fallback uses a package-contained executable whose size and SHA-256 are covered by the same immutable Workspace manifest.

## Verification state

The CMake option, Windows packaging script, package-builder manifest, and Workspace dual-route contract have been prepared on the current branch. They are **not yet release-qualified**. The required gates are:
1. NEW_1 Windows build of both inference routes, all selected CTests, package-builder tests, packaged-server tests, and source archive SHA verification.
2. Workspace backend CI on Windows and Ubuntu, frontend build, and Windows installer build.
3. Real-model Workspace acceptance for native Qwen3.5 0.8B, at least one non-native GGUF through llama.cpp fallback, API chat streaming, unload, and provider recovery.

No claim of universal model support is made: GGUF architecture/quantization coverage depends on upstream llama.cpp. No performance comparison is being repeated by this integration change.
