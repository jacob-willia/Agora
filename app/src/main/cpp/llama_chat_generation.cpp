#include "llama_chat_generation.h"
#include <algorithm>
#include <cstdio>
#include <new>
#include <string>
#include <utility>

namespace agora::chat {

static constexpr int32_t PENALTY_LAST_N = 64;

// Below this many shared tokens a request is unrelated to a slot (chat-template boilerplate).
static constexpr size_t MIN_SHARED_PREFIX = 64;

// Recurrent/hybrid checkpoints, after llama.cpp's server: one a few tokens before each prompt's end
// (the next turn diverges at the re-rendered generation prompt), one where the last request
// diverged (the end of the shared system prompt), at most a few per slot (~50 MiB each for 4B).
static constexpr size_t CHECKPOINT_TAIL = 4;
static constexpr size_t MIN_CHECKPOINT_GAP = 64;
static constexpr size_t MAX_CHECKPOINTS_PER_SLOT = 3;

void clear_text_cache(ChatHandle * handle) {
    if (handle->ctx) {
        llama_memory_clear(llama_get_memory(handle->ctx), true);
    }
    handle->decoded_tokens.clear();
    handle->parked_tokens.clear();
    handle->checkpoints.clear();
    handle->parked_checkpoints.clear();
    handle->checkpoint_targets.clear();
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
    handle->parked_checkpoints.clear();
    return true;
}

static bool save_checkpoint(ChatHandle * handle) {
    const llama_seq_id seq = handle->active_seq;
    const size_t size = llama_state_seq_get_size_ext(
        handle->ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
    );
    if (size == 0) return false;
    StateCheckpoint checkpoint;
    checkpoint.n_tokens = handle->decoded_tokens.size();
    try {
        checkpoint.data.resize(size);
    } catch (const std::bad_alloc &) {
        return false;
    }
    if (llama_state_seq_get_data_ext(handle->ctx, checkpoint.data.data(), size, seq,
                                     LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != size) {
        return false;
    }
    auto & checkpoints = handle->checkpoints;
    // Over the cap, keep the earliest (shared system prompt) and drop the oldest turn after it.
    if (checkpoints.size() >= MAX_CHECKPOINTS_PER_SLOT) {
        checkpoints.erase(checkpoints.begin() + (checkpoints.size() > 1 ? 1 : 0));
    }
    checkpoints.push_back(std::move(checkpoint));
    return true;
}

// Rolls the active slot's unrewindable state back to the newest checkpoint within `limit` tokens.
// Returns the checkpoint's token count, or 0 when none applies.
static size_t restore_checkpoint(ChatHandle * handle, size_t limit) {
    auto & checkpoints = handle->checkpoints;
    for (auto it = checkpoints.rbegin(); it != checkpoints.rend(); ++it) {
        if (it->n_tokens == 0 || it->n_tokens > limit) continue;
        const size_t read = llama_state_seq_set_data_ext(
            handle->ctx, it->data.data(), it->data.size(), handle->active_seq,
            LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
        );
        return read == it->data.size() ? it->n_tokens : 0;
    }
    return 0;
}

static void plan_checkpoints(ChatHandle * handle, size_t retained, size_t diverged, size_t prompt_size) {
    handle->checkpoint_targets.clear();
    if (!handle->uses_checkpoints) return;
    size_t last = handle->checkpoints.empty() ? 0 : handle->checkpoints.back().n_tokens;
    last = std::max(last, retained);
    for (size_t target : { diverged, prompt_size >= CHECKPOINT_TAIL ? prompt_size - CHECKPOINT_TAIL : 0 }) {
        if (target < MIN_SHARED_PREFIX || target <= retained || target >= prompt_size) continue;
        if (target < last + MIN_CHECKPOINT_GAP) continue;
        handle->checkpoint_targets.push_back(target);
        last = target;
    }
}

int32_t prefill_chunk_size(ChatHandle * handle, size_t offset, size_t prompt_size, int32_t n_batch) {
    size_t chunk = std::min(static_cast<size_t>(n_batch), prompt_size - offset);
    for (size_t target : handle->checkpoint_targets) {
        if (target > offset && target < offset + chunk) {
            chunk = target - offset;
            break;
        }
    }
    return static_cast<int32_t>(chunk);
}

void checkpoint_after_chunk(ChatHandle * handle) {
    const size_t n_tokens = handle->decoded_tokens.size();
    for (size_t target : handle->checkpoint_targets) {
        if (target == n_tokens) {
            save_checkpoint(handle);
            return;
        }
    }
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
        std::swap(handle->checkpoints, handle->parked_checkpoints);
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
    const size_t diverged = retained_prefix;

    // Sampling needs logits from this request, so an exact prompt match must replay one token.
    if (retained_prefix == prompt_tokens.size() && retained_prefix > 0) {
        retained_prefix--;
    }

    llama_memory_t memory = llama_get_memory(handle->ctx);
    const llama_seq_id seq = handle->active_seq;
    bool removed = llama_memory_seq_rm(
        memory, seq, static_cast<llama_pos>(retained_prefix), -1
    );
    // Recurrent state cannot be cut mid-sequence: roll it back to a checkpoint, then trim the rest.
    if (!removed && handle->uses_checkpoints) {
        retained_prefix = restore_checkpoint(handle, retained_prefix);
        removed = retained_prefix > 0 && llama_memory_seq_rm(
            memory, seq, static_cast<llama_pos>(retained_prefix), -1
        );
    }
    // A recurrent cell only records its last position, so pos_min is meaningless there.
    const llama_pos pos_min = llama_memory_seq_pos_min(memory, seq);
    const llama_pos pos_max = llama_memory_seq_pos_max(memory, seq);
    const bool memory_matches = retained_prefix == 0
        ? pos_max == -1
        : (handle->uses_checkpoints || pos_min == 0) &&
              pos_max + 1 == static_cast<llama_pos>(retained_prefix);
    if (!removed || !memory_matches) {
        clear_text_cache(handle);
        plan_checkpoints(handle, 0, diverged, prompt_tokens.size());
        return 0;
    }
    handle->decoded_tokens.resize(retained_prefix);
    auto & checkpoints = handle->checkpoints;
    while (!checkpoints.empty() && checkpoints.back().n_tokens > retained_prefix) {
        checkpoints.pop_back();
    }
    plan_checkpoints(handle, retained_prefix, diverged, prompt_tokens.size());
    return retained_prefix;
}

// Checkpoint sidecar: magic, version, count, then per checkpoint its token count, a hash of the
// tokens it covers (so it can only ever match the ledger it was taken on) and the state bytes.
static constexpr uint32_t CHECKPOINT_FILE_MAGIC = 0x4b434741;  // "AGCK"
static constexpr uint32_t CHECKPOINT_FILE_VERSION = 1;

static std::string checkpoint_file_path(const ChatHandle * handle) {
    return handle->prompt_cache_path + ".ckpt";
}

static uint64_t hash_tokens(const std::vector<llama_token> & tokens, size_t n_tokens) {
    uint64_t hash = 1469598103934665603ULL;
    const auto * bytes = reinterpret_cast<const unsigned char *>(tokens.data());
    for (size_t i = 0; i < n_tokens * sizeof(llama_token); i++) {
        hash = (hash ^ bytes[i]) * 1099511628211ULL;
    }
    return hash;
}

template <typename T>
static bool read_value(FILE * file, T & value) {
    return std::fread(&value, sizeof(T), 1, file) == 1;
}

template <typename T>
static bool write_value(FILE * file, const T & value) {
    return std::fwrite(&value, sizeof(T), 1, file) == 1;
}

static void restore_checkpoint_file(ChatHandle * handle) {
    const std::string path = checkpoint_file_path(handle);
    FILE * file = std::fopen(path.c_str(), "rb");
    if (!file) return;
    std::vector<StateCheckpoint> loaded;
    uint32_t magic = 0, version = 0, count = 0;
    bool ok = read_value(file, magic) && read_value(file, version) && read_value(file, count) &&
        magic == CHECKPOINT_FILE_MAGIC && version == CHECKPOINT_FILE_VERSION &&
        count <= MAX_CHECKPOINTS_PER_SLOT;
    for (uint32_t i = 0; ok && i < count; i++) {
        uint64_t n_tokens = 0, hash = 0, size = 0;
        ok = read_value(file, n_tokens) && read_value(file, hash) && read_value(file, size) &&
            n_tokens > 0 && n_tokens <= handle->decoded_tokens.size() &&
            (loaded.empty() || n_tokens > loaded.back().n_tokens) &&
            hash == hash_tokens(handle->decoded_tokens, n_tokens) && size > 0 && size < (1ULL << 32);
        if (!ok) break;
        StateCheckpoint checkpoint;
        checkpoint.n_tokens = n_tokens;
        try {
            checkpoint.data.resize(size);
        } catch (const std::bad_alloc &) {
            ok = false;
            break;
        }
        ok = std::fread(checkpoint.data.data(), 1, size, file) == size;
        if (ok) loaded.push_back(std::move(checkpoint));
    }
    std::fclose(file);
    if (ok) {
        handle->checkpoints = std::move(loaded);
    } else {
        std::remove(path.c_str());
    }
}

static bool persist_checkpoint_file(const ChatHandle * handle) {
    const std::string path = checkpoint_file_path(handle);
    const std::vector<StateCheckpoint> & checkpoints = handle->checkpoints;
    if (checkpoints.empty()) {
        std::remove(path.c_str());
        return true;
    }
    const std::string partial = path + ".partial";
    FILE * file = std::fopen(partial.c_str(), "wb");
    if (!file) return false;
    bool ok = write_value(file, CHECKPOINT_FILE_MAGIC) &&
        write_value(file, CHECKPOINT_FILE_VERSION) &&
        write_value(file, static_cast<uint32_t>(checkpoints.size()));
    for (const auto & checkpoint : checkpoints) {
        if (!ok) break;
        ok = write_value(file, static_cast<uint64_t>(checkpoint.n_tokens)) &&
            write_value(file, hash_tokens(handle->decoded_tokens, checkpoint.n_tokens)) &&
            write_value(file, static_cast<uint64_t>(checkpoint.data.size())) &&
            std::fwrite(checkpoint.data.data(), 1, checkpoint.data.size(), file) ==
                checkpoint.data.size();
    }
    ok = std::fclose(file) == 0 && ok;
    if (!ok || std::rename(partial.c_str(), path.c_str()) != 0) {
        std::remove(partial.c_str());
        std::remove(path.c_str());
        return false;
    }
    return true;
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
        std::remove(checkpoint_file_path(handle).c_str());
        return 0;
    }
    tokens.resize(n_tokens);
    handle->decoded_tokens = std::move(tokens);
    handle->active_seq = 0;
    if (handle->uses_checkpoints) restore_checkpoint_file(handle);
    return n_tokens;
}

bool persist_prompt_cache(ChatHandle * handle) {
    if (handle->prompt_cache_path.empty() || handle->decoded_tokens.empty()) return false;
    // Checkpoints are written first: either file may be from an older save, the hashes decide.
    if (handle->uses_checkpoints) {
        persist_checkpoint_file(handle);
    } else {
        std::remove(checkpoint_file_path(handle).c_str());
    }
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
