#include "src/models/qwen3_embedding/runner.hpp"

namespace gufo::models::qwen3_embedding {

std::unique_ptr<gufo::ext::EmbeddingRunner> CreateRunner(
    const gufo::ext::EmbeddingRunnerOptions& /*options*/, std::string* error) {
  if (error != nullptr) {
    *error =
        "qwen3-embedding runner is not implemented in this draft; the probe "
        "and model definition resolve, the HIP forward (last-token pooling, "
        "L2 normalisation) follows the Qwen3-Reranker backbone";
  }
  return nullptr;
}

}  // namespace gufo::models::qwen3_embedding
