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
// either this or the official BF16 model.safetensors, plus the tokenizer
// files; the loader prefers the safetensors file when both are present.
inline constexpr char kQ8GgufFile[] = "qwen3-reranker-0.6b-q8_0.gguf";

// Reads <dir>/config.json. Returns false with *err when the file is absent or
// unreadable.
bool ReadModelConfig(const std::string& dir, ModelConfig* cfg,
                     std::string* err);
// True when the config is a shape this engine runs (today:
// Qwen3-Reranker-0.6B).
bool SupportedShape(const ModelConfig& cfg, std::string* why);

}  // namespace gufo::models::qwen3_reranker
