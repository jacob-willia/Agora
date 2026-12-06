#include "llama_chat_generation.h"
#include <algorithm>
#include <cstdio>
#include <utility>

namespace agora::chat {

static constexpr int32_t PENALTY_LAST_N = 64;

// Below this many shared tokens a request is unrelated to a slot (chat-template boilerplate).
static constexpr size_t MIN_SHARED_PREFIX = 64;

void clear_text_cache(ChatHandle * handle) {
    if (handle->ctx) {
        llama_memory_clear(llama_get_memory(handle->ctx), true);
    }
    handle->decoded_tokens.clear();
    handle->parked_tokens.clear();
    handle->active_seq = 0;
}

static size_t shared_prefix(
    const std::vector<llama_token> & cached,
    const std::vector<llama_token> & prompt_tokens
) {
    size_t shared = 0;
    const size_t comparable = std::min(cached.size(), prompt_tokens.size());
    while (shared < comparable && cached[shared] == prompt_tokens[shared]) shared++;
    return shared;
}

bool evict_parked_slot(ChatHandle * handle) {
    if (handle->parked_tokens.empty()) return false;
    llama_memory_seq_rm(llama_get_memory(handle->ctx), 1 - handle->active_seq, -1, -1);
    handle->parked_tokens.clear();
    return true;
}

size_t prepare_text_cache(
    ChatHandle * handle,
    const std::vector<llama_token> & prompt_tokens
) {
    // Serve the request from the slot sharing the longest prefix. A request unrelated to both
    // goes to the parked (least recently used) slot so the latest conversation survives.
    const size_t active_shared = shared_prefix(handle->decoded_tokens, prompt_tokens);
    const size_t parked_shared = shared_prefix(handle->parked_tokens, prompt_tokens);
    if (parked_shared > active_shared ||
        (active_shared < MIN_SHARED_PREFIX && parked_shared < MIN_SHARED_PREFIX &&
         !handle->decoded_tokens.empty())) {
        std::swap(handle->decoded_tokens, handle->parked_tokens);
        handle->active_seq = 1 - handle->active_seq;
    }
    size_t retained_prefix = 0;
    const size_t comparable = std::min(
        handle->decoded_tokens.size(), prompt_tokens.size()
    );
    while (retained_prefix < comparable &&
           handle->decoded_tokens[retained_prefix] == prompt_tokens[retained_prefix]) {
        retained_prefix++;
    }

    // Sampling needs logits from this request, so an exact prompt match must replay one token.
    if (retained_prefix == prompt_tokens.size() && retained_prefix > 0) {
        retained_prefix--;
    }

    llama_memory_t memory = llama_get_memory(handle->ctx);
    const llama_seq_id seq = handle->active_seq;
    const bool removed = llama_memory_seq_rm(
        memory, seq, static_cast<llama_pos>(retained_prefix), -1
    );
    const llama_pos pos_min = llama_memory_seq_pos_min(memory, seq);
    const llama_pos pos_max = llama_memory_seq_pos_max(memory, seq);
    const bool memory_matches = retained_prefix == 0
        ? pos_max == -1
        : pos_min == 0 && pos_max + 1 == static_cast<llama_pos>(retained_prefix);
    if (!removed || !memory_matches) {
        clear_text_cache(handle);
        return 0;
    }
    handle->decoded_tokens.resize(retained_prefix);
    return retained_prefix;
}

size_t restore_prompt_cache(ChatHandle * handle) {
    if (handle->prompt_cache_path.empty()) return 0;
    FILE * probe = std::fopen(handle->prompt_cache_path.c_str(), "rb");
    if (!probe) return 0;
    std::fclose(probe);
    std::vector<llama_token> tokens(static_cast<size_t>(llama_n_ctx(handle->ctx)));
    size_t n_tokens = 0;
    const size_t read = llama_state_seq_load_file(
        handle->ctx, handle->prompt_cache_path.c_str(), 0,
        tokens.data(), tokens.size(), &n_tokens
    );
    // A stale, foreign or damaged file is rejected by llama.cpp: start cold and drop it.
    if (read == 0 || n_tokens == 0 ||
        llama_memory_seq_pos_max(llama_get_memory(handle->ctx), 0) + 1 !=
            static_cast<llama_pos>(n_tokens)) {
        clear_text_cache(handle);
        std::remove(handle->prompt_cache_path.c_str());
        return 0;
    }
    tokens.resize(n_tokens);
    handle->decoded_tokens = std::move(tokens);
    handle->active_seq = 0;
    return n_tokens;
}

bool persist_prompt_cache(ChatHandle * handle) {
    if (handle->prompt_cache_path.empty() || handle->decoded_tokens.empty()) return false;
    const std::string partial = handle->prompt_cache_path + ".partial";
    const size_t written = llama_state_seq_save_file(
        handle->ctx, partial.c_str(), handle->active_seq,
        handle->decoded_tokens.data(), handle->decoded_tokens.size()
    );
    if (written == 0 || std::rename(partial.c_str(), handle->prompt_cache_path.c_str()) != 0) {
        std::remove(partial.c_str());
        return false;
    }
    return true;
}

int32_t decode_in_active_slot(
    ChatHandle * handle,
    const llama_token * tokens,
    int32_t n_tokens
) {
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    const llama_pos start = static_cast<llama_pos>(handle->decoded_tokens.size());
    for (int32_t i = 0; i < n_tokens; i++) {
        batch.token[i] = tokens[i];
        batch.pos[i] = start + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = handle->active_seq;
        batch.logits[i] = i == n_tokens - 1;
    }
    batch.n_tokens = n_tokens;
    int32_t result = llama_decode(handle->ctx, batch);
    // 1 = no KV room: the parked slot is only a cache, so give its cells to the active request.
    if (result == 1 && evict_parked_slot(handle)) result = llama_decode(handle->ctx, batch);
    llama_batch_free(batch);
    return result;
}

bool token_to_piece(
    const llama_vocab * vocab,
    llama_token token,
    std::string & piece
) {
    char inline_buffer[256];
    int32_t length = llama_token_to_piece(
        vocab, token, inline_buffer, sizeof(inline_buffer), 0, true
    );
    if (length >= 0) {
        piece.assign(inline_buffer, static_cast<size_t>(length));
        return true;
    }
    std::vector<char> dynamic_buffer(static_cast<size_t>(-length));
    length = llama_token_to_piece(
        vocab, token, dynamic_buffer.data(), dynamic_buffer.size(), 0, true
    );
    if (length < 0) return false;
    piece.assign(dynamic_buffer.data(), static_cast<size_t>(length));
    return true;
}

common_sampler * init_chat_sampler(
    ChatHandle * handle,
    TemplateSamplingMetadata & metadata,
    float temperature,
    float top_p,
    float frequency_penalty,
    float presence_penalty,
    std::string & error
) {
    common_params_sampling params;
    params.samplers = {
        COMMON_SAMPLER_TYPE_PENALTIES,
        COMMON_SAMPLER_TYPE_MIN_P,
        COMMON_SAMPLER_TYPE_TOP_P,
        COMMON_SAMPLER_TYPE_TEMPERATURE,
    };
    params.penalty_last_n = PENALTY_LAST_N;
    params.penalty_repeat = 1.0f;
    params.penalty_freq = frequency_penalty;
    params.penalty_present = presence_penalty;
    params.min_p = 0.05f;
    params.min_keep = 1;
    params.top_p = top_p;
    params.temp = temperature;
    if (!metadata.grammar.empty()) {
        params.grammar = { COMMON_GRAMMAR_TYPE_TOOL_CALLS, metadata.grammar };
    }
    params.grammar_lazy = metadata.grammar_lazy;
    params.generation_prompt = metadata.generation_prompt;
    for (const auto & value : metadata.preserved_tokens) {
        const auto tokens = common_tokenize(handle->vocab, value, false, true);
        if (tokens.size() == 1) {
            params.preserved_tokens.insert(tokens.front());
            metadata.preserved_token_ids.insert(tokens.front());
        }
    }
    for (const auto & source : metadata.grammar_triggers) {
        common_grammar_trigger trigger = source;
        switch (trigger.type) {
            case COMMON_GRAMMAR_TRIGGER_TYPE_WORD: {
                const auto tokens = common_tokenize(handle->vocab, trigger.value, false, true);
                if (tokens.size() == 1) {
                    if (metadata.preserved_token_ids.find(tokens.front()) ==
                        metadata.preserved_token_ids.end()) {
                        error = "Grammar trigger word is not a preserved token";
                        return nullptr;
                    }
                    trigger.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                    trigger.token = tokens.front();
                }
                break;
            }
            case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                if (metadata.preserved_token_ids.find(trigger.token) ==
                    metadata.preserved_token_ids.end()) {
                    error = "Grammar trigger token is not preserved";
                    return nullptr;
                }
                break;
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                break;
            default:
                error = "Unknown grammar trigger type";
                return nullptr;
        }
        params.grammar_triggers.push_back(std::move(trigger));
    }
    if (params.grammar_lazy && params.grammar_triggers.empty()) {
        error = "Lazy grammar requires at least one trigger";
        return nullptr;
    }
    try {
        common_sampler * sampler = common_sampler_init(handle->model, params);
        if (!sampler) error = "Unable to initialize chat sampler";
        return sampler;
    } catch (const std::exception & exception) {
        error = exception.what();
        return nullptr;
    }
}

bool is_preserved_token(
    const TemplateSamplingMetadata & metadata,
    llama_token token
) {
    return metadata.preserved_token_ids.find(token) != metadata.preserved_token_ids.end();
}

} // namespace agora::chat
