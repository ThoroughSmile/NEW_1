# Retired dual-route runtime design

This document records a runtime design introduced in December 2026 and now retired.

The old dual-route package selected the native Qwen3.5 path for a matching model and launched a bundled llama.cpp server for other models. Model-profile failures could silently route execution to a different engine, making performance-test provenance unclear.

The replacement contract has one production execution engine: `new1-native-q4-cpu`. The Native Q4 model profile and checksum checks are hard load requirements, the daemon and HTTP bridge require Native Q4 model arguments, and the Workspace package contains no fallback fields. The llama.cpp server binary and launcher have been removed from the runtime manifest and package builder.

Pinned llama.cpp source remains only for an explicitly selected CPU reference benchmark in a separate build directory. It is not a production runtime dependency and must never be reintroduced as an automatic fallback.
