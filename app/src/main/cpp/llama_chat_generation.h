#pragma once

#include "llama_chat_handle.h"
#include "llama_chat_template.h"
#include "sampling.h"
#include <cstddef>

namespace agora::chat {

static constexpr int32_t CALLBACK_TOKEN_BATCH = 4;
static constexpr size_t CALLBACK_BYTE_BATCH = 64;

void clear_text_cache(ChatHandle * handle);

size_t prepare_text_cache(
    ChatHandle * handle,
    const std::vector<llama_token> & prompt_tokens
);

// Decodes tokens at the end of the active slot. Does not update the token ledger.
int32_t decode_in_active_slot(
    ChatHandle * handle,
    const llama_token * tokens,
    int32_t n_tokens
);

bool evict_parked_slot(ChatHandle * handle);

// Prefill chunk length from `offset`, ending early at a planned checkpoint position.
int32_t prefill_chunk_size(ChatHandle * handle, size_t offset, size_t prompt_size, int32_t n_batch);

// Call after each prefill chunk joins the ledger: snapshots recurrent state at planned positions.
void checkpoint_after_chunk(ChatHandle * handle);

// Prompts whose cold read processed at least this many tokens are saved to the disk cache.
static constexpr int32_t PROMPT_CACHE_MIN_TOKENS = 256;

// Loads the disk prompt cache into slot 0 of a fresh context. Returns the restored token count.
size_t restore_prompt_cache(ChatHandle * handle);

// Atomically writes the active slot's KV state and tokens to the disk prompt cache.
bool persist_prompt_cache(ChatHandle * handle);

bool token_to_piece(
    const llama_vocab * vocab,
    llama_token token,
    std::string & piece
);

common_sampler * init_chat_sampler(
    ChatHandle * handle,
    TemplateSamplingMetadata & metadata,
    float temperature,
    float top_p,
    float frequency_penalty,
    float presence_penalty,
    std::string & error
);

bool is_preserved_token(
    const TemplateSamplingMetadata & metadata,
    llama_token token
);

} // namespace agora::chat
