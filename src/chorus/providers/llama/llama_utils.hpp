#pragma once

#include "llama.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace Chorus {
namespace LlamaUtils {
namespace detail {
template <typename Reader> inline std::string read_string(Reader&& reader) {
    std::array<char, 256> buffer{};
    int32_t length = reader(buffer.data(), buffer.size());
    if (length < 0)
        return {};
    if (static_cast<std::size_t>(length) < buffer.size())
        return std::string(buffer.data(), static_cast<std::size_t>(length));

    std::string result(static_cast<std::size_t>(length) + 1, '\0');
    length = reader(result.data(), result.size());
    if (length < 0 || static_cast<std::size_t>(length) >= result.size())
        return {};
    result.resize(static_cast<std::size_t>(length));
    return result;
}
} // namespace detail

inline std::string model_metadata(const llama_model* model, const char* key) {
    return detail::read_string([model, key](char* buffer, std::size_t size) {
        return llama_model_meta_val_str(model, key, buffer, size);
    });
}

inline std::string model_description(const llama_model* model) {
    return detail::read_string([model](char* buffer, std::size_t size) {
        return llama_model_desc(model, buffer, size);
    });
}

/*
 * Appends one token of one sequence to a batch.
 *
 * Returns:
 *  - `true`: the batch holds the token at `pos`, with logits when `logits` is set.
 *  - `false`: the batch is full, or the token or `seq_id` is outside the context's range.
 */
inline bool batch_add_seq(llama_batch_ext* batch, llama_token token, llama_seq_id seq_id, llama_pos pos, bool logits) {
    const int32_t entry = llama_batch_ext_add_token(batch, seq_id, token);
    return entry >= 0 && llama_batch_ext_set_pos(batch, entry, &pos) &&
           llama_batch_ext_set_output_logits(batch, entry, logits);
}

inline std::optional<std::vector<llama_token>>
tokenize_vocabulary(const llama_vocab* vocab, const std::string& text, bool add_special, bool parse_special = false) {
    if (!vocab || text.size() > static_cast<size_t>(INT32_MAX) - 2)
        return std::nullopt;
    const auto length = static_cast<int32_t>(text.size());
    // Tokens rarely outnumber bytes, so one pass usually suffices; llama.cpp reports the exact size when they do.
    std::vector<llama_token> tokens(text.size() + 2);
    int32_t count = llama_tokenize(
        vocab, text.data(), length, tokens.data(), static_cast<int32_t>(tokens.size()), add_special, parse_special
    );
    if (count < 0 && count != INT32_MIN) {
        tokens.resize(static_cast<size_t>(-count));
        count = llama_tokenize(vocab, text.data(), length, tokens.data(), -count, add_special, parse_special);
    }
    if (count < 0 || static_cast<size_t>(count) > tokens.size())
        return std::nullopt;
    tokens.resize(static_cast<size_t>(count));
    return tokens;
}

/*
 * Tokenizes provider input with optional control-token parsing.
 *
 * `parse_special` remains `false` for raw user prompts so special-token text
 * stays literal. Rendered chat prompts contain control tokens such as
 * `<start_of_turn>`, so callers pass `true` to map them to token IDs.
 */
inline std::vector<llama_token>
tokenize(llama_context* ctx, const std::string& text, bool add_special, bool parse_special = false) {
    return tokenize_vocabulary(llama_model_get_vocab(llama_get_model(ctx)), text, add_special, parse_special)
        .value_or(std::vector<llama_token>{});
}

inline std::string token_to_piece(llama_context* ctx, llama_token token) {
    const llama_model* model = llama_get_model(ctx);
    const llama_vocab* vocab = llama_model_get_vocab(model);

    char buf[256];
    int n = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, true);
    if (n >= 0)
        return std::string(buf, n);

    // A negative result reports the required buffer size.
    std::string piece(static_cast<size_t>(-n), '\0');
    n = llama_token_to_piece(vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, true);
    if (n < 0)
        return "";
    piece.resize(static_cast<size_t>(n));
    return piece;
}

} // namespace LlamaUtils
} // namespace Chorus
