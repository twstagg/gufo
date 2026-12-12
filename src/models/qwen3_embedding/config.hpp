// Model configuration (host only; no GPU code).
#pragma once

#include <string>

namespace gufo::models::qwen3_embedding {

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

// Reads <dir>/config.json when present, otherwise the single .gguf file in
// <dir> (quantized install set). Returns false with *err when neither
// carries the shape.
bool ReadModelConfig(const std::string& dir, ModelConfig* cfg,
                     std::string* err);
// True when the config is a shape this engine runs (today:
// Qwen3-Embedding-0.6B).
bool SupportedShape(const ModelConfig& cfg, std::string* why);

// The single .gguf file in <dir>. False when there is not exactly one.
bool FindSingleGguf(const std::string& dir, std::string* path,
                    std::string* err);
// Shape from GGUF metadata (qwen3.block_count, embedding_length, ...; vocab
// from tokenizer.ggml.tokens). The file must be the official Qwen3-Embedding
// GGUF; anything else fails validation in SupportedShape.
bool ReadModelConfigFromGguf(const std::string& gguf_path, ModelConfig* cfg,
                             std::string* err);

}  // namespace gufo::models::qwen3_embedding
