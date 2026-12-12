# Fill-in-middle text generation contracts

Additive: `gufo/ext/text.hpp` adds fill-in-middle prompt preparation to
`TextModelRunner`:

- `RenderAndTokenizeInfill(prefix, suffix)`,
  `PrepareInfillPrompt(prefix, suffix)`,
  `CountInfillPromptTokens(prefix, suffix)`,
  `RenderInfillPrompt(prefix, suffix)`.

The prefix and suffix reach rendering together; callers must not concatenate
them beforehand, or the model reads the suffix as already-generated context
rather than as a constraint. The default reports unsupported, so a runner
without an infill branch refuses with a clear reason instead of inventing
token ids. Qwen runners render `<|fim_prefix|>` plus prefix plus
`<|fim_suffix|>` plus suffix plus `<|fim_middle|>`, using the checkpoint's
own special tokens and refusing when the checkpoint does not declare them.

Migration: none. Existing runners keep compiling and must be rebuilt against
the new header; only runners that implement infill change behavior.
