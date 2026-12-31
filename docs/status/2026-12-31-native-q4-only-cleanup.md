# 2026-12-31 — Native Q4-only runtime cleanup

## Approved contract

NEW_1 has one production execution engine: `new1-native-q4-cpu`. The previous dual-route package could select a bundled llama.cpp server when the Native Q4 profile did not match. That made performance-test provenance ambiguous.

The source changes remove the llama.cpp execution route from the daemon and HTTP server; require Native Q4 model-directory and weights at startup; make Native Q4 mandatory in production CMake builds; and keep llama.cpp only as an explicit CPU benchmark baseline in a separate build directory. Workspace rejects fallback-bearing NEW_1 manifests and displays the active execution engine.

The runtime manifest no longer declares a fallback or references a bundled llama server. The packaging script only assembles Native Q4 runtime files and refuses a build configured with the reference benchmark option.

## Verification and blocker

Focused Native Q4-only Python server/package tests were prepared. The earlier local pass results from the first cleanup draft were 21 server tests and 5 package tests; the replacement tests in this commit are narrower. A new full C++ build was not completed.

The current GitHub `main` tree is missing `src/model/qwen35_weights.cpp` while CMake references it. This pre-existing missing source prevents certifying a clean Windows runtime rebuild. The embedded Windows server/daemon executables therefore have not yet been rebuilt from the native-only source in this change.

No performance benchmark was run during cleanup. Old local Workspace speed comparisons are not valid Native Q4 measurements because the previous package could silently fall back. Do not repeat the full historical matrix. Once the missing source and binary rebuild are fixed, do one targeted Native Q4 startup/generation check and record the active engine identity.

GPU work remains deferred.
