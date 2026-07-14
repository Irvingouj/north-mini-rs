# north-mini-rs

Research-grade Rust/CUDA MoE inference engine prototype for Cohere North Mini Code.

The implementation path is deliberately incremental:

1. CPU-only tiny decoder with greedy sampling
2. CUDA kernels and dense transformer GPU execution
3. MoE routing and dispatch prototype
4. Partial North Mini Code runtime with reference-logit checks and benchmarks

Correctness comes first; profiling and optimization follow. GEMM will use vendor libraries rather than custom kernels.
