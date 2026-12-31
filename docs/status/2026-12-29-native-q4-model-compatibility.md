# NEW_1 Runtime Compatibility Status — 29 December 2026

## Incident

The production Workspace load path selected a Qwen3.5 GGUF whose metadata declared an embedding length of 2560. The optional native Q4 backend is specifically built around the Qwen3.5 0.8B checkpoint and requires embedding length 1024, a 24-block decoder trunk, and feed-forward width 3584. Its C++ configuration and tensor-schema checks correctly rejected the incompatible file, but the Workspace manifest had advertised only the generic GGUF extension. The rejection therefore happened after the daemon had been started.

## Correction

- The generated Workspace manifest now includes an explicit model_profile only when the native-Q4 backend is compiled into the package. Generic llama.cpp-only packages remain unrestricted by this profile.
- Workspace reads GGUF v2/v3 metadata with bounded counts, string lengths, array sizes, and file-range checks. It validates architecture, embedding length, effective decoder block count (accounting for optional NextN/MTP), and feed-forward width before native assets are downloaded or any server process is created.
- The engine's strict C++ shape checks remain unchanged. No expected dimensions or tensor shapes were weakened.
- The package version advances from 0.1.0-preview.12 to 0.1.0-preview.13; this avoids Workspace retaining the prior immutable installation directory under the same engine/version key.

## Regression coverage

Workspace backend tests exercise:
- A valid Qwen3.5 0.8B metadata profile with one optional MTP block.
- The reported 4B embedding-length mismatch (2560 vs 1024), with assertions that neither asset download nor process creation occurs.
- An unrelated GGUF architecture.
- Truncated GGUF metadata.
- Existing generic custom-engine manifests without a model profile.

NEW_1 package-builder tests verify that the native-Q4 package declares the supported profile and that a generic build does not. The Windows package workflow verifies those exact profile fields after the real native build.

## Release acceptance

The Workspace Windows installer workflow downloads the pinned Qwen3.5 0.8B Q4_K_M GGUF by SHA-256, imports the current NEW_1 Code ZIP through the production Workspace HTTP route, selects the native provider, loads the real model using the pinned native-Q4 asset, streams a generation, unloads it, switches back to bundled llama.cpp, and verifies fallback recovery. This is the required functional gate; mocked package tests alone are insufficient.

## Verification state

**Pending hosted CI at commit time.** Preview.13 is not considered ready for download until:
1. NEW_1's Windows package/build/CTest/packaged-server workflow passes and commits the verified package manifest and payload to main.
2. Workspace's Windows and Ubuntu backend test suites pass.
3. Workspace's Windows installer workflow passes the pinned real-model import/load/stream/unload/fallback acceptance.

No performance benchmark was repeated or changed by this compatibility correction. The pinned llama.cpp baseline and prior NEW_1 performance results remain untouched.
