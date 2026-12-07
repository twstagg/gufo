# Qwen3-Embedding-0.6B model extension.

# Host-only: configuration and probe. No HIP, so diagnostics and probes work on
# machines without a GPU.
gufo_extension_target(
  NAME gufo_qwen3_embedding
  SOURCES
    config.cpp
    probe.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo::qwen_family
)
if(TARGET gufo_qwen3_embedding)
  target_include_directories(gufo_qwen3_embedding PUBLIC ${PROJECT_SOURCE_DIR})
endif()

# The runner stub and provider registration (HIP-gated; the full forward with
# last-token pooling follows in the engine commit).
gufo_extension_target(
  NAME gufo_qwen3_embedding_hip
  SOURCES
    runner.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_embedding
    gufo_core
    gufo_ext_hip
    hip::host
)

gufo_extension_target(
  NAME qwen3_embedding_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding
)

if(TARGET qwen3_embedding_probe_test)
  add_test(NAME qwen3_embedding.probe COMMAND qwen3_embedding_probe_test)
  set_tests_properties(qwen3_embedding.probe PROPERTIES LABELS qwen3-embedding)
endif()
