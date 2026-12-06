#pragma once

#include "llama.h"
#include "chat.h"
#include "mtmd.h"
#include <atomic>
#include <string>
#include <vector>

namespace agora::chat {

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
    // Disk copy of a cold-read prompt (system prompt + tools), restored on the next load. Empty: off.
    std::string prompt_cache_path;
    mtmd_context * mtmd_ctx = nullptr;  // multimodal context (for vision models)
};

} // namespace agora::chat
