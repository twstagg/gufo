#pragma once

#include <gufo/ext/embeddings.hpp>
#include <memory>
#include <string>

namespace gufo::models::qwen3_embedding {

// Creates the runner (loads weights and tokenizer onto the GPU). Returns null
// with *error on failure. The full HIP runner reuses the Qwen3-Reranker
// backbone with last-token pooling; this draft registers the provider and its
// probe so the model resolves, and the runner follows.
std::unique_ptr<gufo::ext::EmbeddingRunner> CreateRunner(
    const gufo::ext::EmbeddingRunnerOptions& options, std::string* error);

}  // namespace gufo::models::qwen3_embedding
