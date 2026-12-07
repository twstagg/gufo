# Qwen3-Embedding-0.6B benchmarks

Pending. The runner forward is not in this draft, so no Strix Halo numbers are
claimed here. The workload will match the reranker shape: `gufo serve
embedding` over HTTP on the official BF16 weights at `97b0c614`, timed round
trip with tokens/s, against the sentence-transformers float32 reference in
[QUALITY.md](QUALITY.md).
