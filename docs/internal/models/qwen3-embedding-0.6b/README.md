# Qwen3-Embedding-0.6B implementation notes

Developer detail behind the [public model page](../../../models/qwen3-embedding-0.6b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

Supported target: `Qwen/Qwen3-Embedding-0.6B` revision `97b0c614`, the
single-file BF16 `model.safetensors` with its tokenizer and
sentence-transformers files (`models.lock.json`). The probe claims a directory
whose `config.json` names `Qwen3ForCausalLM`, that holds `model.safetensors`,
and whose `1_Pooling/config.json`, `config_sentence_transformers.json`,
README or directory name marks it as the embedding model; a plain Qwen3
language model and the matching reranker template are not claimed. Resolve
then refuses any shape other than 28 layers, hidden 1,024, 16 query and 8 KV
heads of 128, intermediate 3,072 and tied embeddings.

## Origin

Model definition mirrors `src/models/qwen3_reranker`: same manifest shape,
same host layout (`config`, `probe`, `extension`, `provider`, `runner`), same
28-layer Qwen3 backbone. The pooling contract follows the official
checkpoint: last-token pooling with L2 normalisation.

## Serving

`provider.cpp` registers the embedding provider; on a build without HIP,
`extension.cpp` registers probe and resolve only, so `gufo diagnose` and the
probe work without a GPU.

The runner takes the whole request in one call. It joins each input's text
parts, applies the `Instruct`/`Query` template for queries when the request
selects `prompt_name: query`, encodes to 8,192 tokens, reads the last-token
hidden state and returns the L2-normalized vector. The HIP forward follows
the reranker backbone and is not in this draft.

## Numerical contract

Pending: last-token hidden state against the sentence-transformers float32
reference, cosine agreement and top-1 retrieval on the golden sets. The byte
gate and tolerance policy will follow `qwen3-reranker` once the forward
lands.

## Tests

| Target | What it checks |
| --- | --- |
| `qwen3_embedding_probe_test` | Probe and resolve on synthetic model directories (CPU, CTest `qwen3_embedding.probe`) |
