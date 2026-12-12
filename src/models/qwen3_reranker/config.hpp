// Model configuration (host only; no GPU code).
#pragma once

#include <string>

namespace gufo::models::qwen3_reranker {

struct ModelConfig {
  int layers{28};
  int hidden{1024};
  int heads{16};
  int kv_heads{8};
  int head_dim{128};
  int inter{3072};
  int vocab{151669};
  float eps{1e-6F};
  double rope_theta{1e6};
  bool tied{true};
};

// File name of the served Q8_0 artifact inside a model directory: the pinned
// ggml-org GGUF (see extension.json and models.lock.json). A directory holds
// either this (quantized install set, tokenizer from the same GGUF) or the
// official BF16 model.safetensors plus the tokenizer files; the loader
// prefers the safetensors file when both are present.
inline constexpr char kQ8GgufFile[] = "qwen3-reranker-0.6b-q8_0.gguf";

// Reads <dir>/config.json when present, otherwise the single .gguf file in
// <dir> (quantized install set). Returns false with *err when neither
// carries the shape.
bool ReadModelConfig(const std::string& dir, ModelConfig* cfg,
                     std::string* err);
// True when the config is a shape this engine runs (today:
// Qwen3-Reranker-0.6B).
bool SupportedShape(const ModelConfig& cfg, std::string* why);

// The single .gguf file in <dir>. False when there is not exactly one.
// Shared with the probe: a quantized directory holds only the GGUF.
bool FindSingleGguf(const std::string& dir, std::string* path,
                    std::string* err);
// Shape from GGUF metadata (qwen3.block_count, embedding_length, ...; vocab
// from tokenizer.ggml.tokens).
bool ReadModelConfigFromGguf(const std::string& gguf_path, ModelConfig* cfg,
                             std::string* err);

}  // namespace gufo::models::qwen3_reranker
