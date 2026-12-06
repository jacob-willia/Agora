#pragma once

#include "llama.h"
#include "chat.h"
#include "mtmd.h"
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace agora::chat {

// Snapshot of the state a recurrent/hybrid model cannot roll back (e.g. Qwen3.5's linear attention)
// after the first n_tokens of a slot's ledger. The attention KV itself is trimmed normally.
struct StateCheckpoint {
    size_t n_tokens = 0;
    std::vector<uint8_t> data;
};

struct ChatHandle {
    llama_model * model   = nullptr;
    llama_context * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    common_chat_templates_ptr chat_templates;
    std::string path;
    int32_t n_ctx = 0;
    bool gpu_offload = false;  // mirrors the GPU layer setting; the mmproj follows it
    std::atomic<bool> cancelled{false};
    // Two KV cache slots share the context: the active slot's sequence and token ledger, and a
    // parked one, so a side request such as title generation does not evict the conversation.
    std::vector<llama_token> decoded_tokens;
    std::vector<llama_token> parked_tokens;
    llama_seq_id active_seq = 0;
    // Recurrent/hybrid models only: per-slot checkpoints (ascending n_tokens), swapped with the
    // ledgers, and the positions the running prefill should checkpoint at.
    bool uses_checkpoints = false;
    std::vector<StateCheckpoint> checkpoints;
    std::vector<StateCheckpoint> parked_checkpoints;
    std::vector<size_t> checkpoint_targets;
    // Disk copy of a cold-read prompt (system prompt + tools), restored on the next load. Empty: off.
    std::string prompt_cache_path;
    mtmd_context * mtmd_ctx = nullptr;  // multimodal context (for vision models)
};

} // namespace agora::chat
