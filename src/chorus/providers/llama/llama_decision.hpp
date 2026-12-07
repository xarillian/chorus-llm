#pragma once

#include "chorus/core/common.hpp"

#include <llama.h>

#include <cstddef>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <variant>
#include <vector>

class common_json;
struct common_chat_template;

namespace Chorus {

enum class LlamaDecisionKind { Choice, Score, Noul };

/// A question with its options in the order the model scores them.
struct LlamaDecisionQuestion {
    std::string id;
    LlamaDecisionKind kind = LlamaDecisionKind::Choice;
    std::vector<DecisionOption> options;
};

/*
 * Every question of a request in one prompt, read from pool spans in one micro-batch.
 *
 * Each question and option is one pool span. `Chorus::LlamaSpanPrompt::spans` holds the
 * span id of every token, 0 outside any span, and span k has the `::llama_pool_span_type`
 * at `span_types[k - 1]`. Option spans come in the order of the options, counted across
 * questions.
 */
struct LlamaSpanPrompt {
    std::vector<llama_token> tokens;
    std::vector<int32_t> spans;
    std::vector<int32_t> span_types;
};

/// One question's prompt, answered by the logits of its option labels at its last token.
struct LlamaLabelPrompt {
    std::vector<llama_token> tokens;
    std::vector<llama_token> labels;
};

/// One decision request laid out for the model's head.
struct LlamaDecisionPrompt {
    std::vector<LlamaDecisionQuestion> questions;
    size_t option_count = 0;
    std::variant<LlamaSpanPrompt, std::vector<LlamaLabelPrompt>> layout;

    /// The tokens the model reads for the request, counting each question prompt in full.
    size_t token_count() const;
};

/// Whether the model's GGUF declares a decision head of any type.
bool llama_model_declares_decisions(const llama_model* model);

/*
 * Serves the TypeSafe System One requests of a typed decision model.
 *
 * Ports llama.cpp's `server_decision_context` for the decision types Chorus
 * serves, so answers match llama-server's `/v1/systemone` for the same model
 * and request. Clef reads every question in one prompt and decides them jointly
 * from pool spans; pplx-decider gives each question its own prompt and reads the
 * logits of the option labels. Methods are const and safe to call concurrently.
 */
class LlamaDecisionModel {
  public:
    /*
     * Reads the decision metadata and `systemone` template of a loaded model.
     *
     * Returns:
     *  - `Chorus::LlamaDecisionModel`: a decision model Chorus serves.
     *  - `Chorus::InitializationFailure`: an unserved decision type or invalid metadata.
     *
     * Errors:
     *  - `Chorus::ChorusError::UnsupportedFeature`: the decision type is neither clef nor pplx-decider; the message
     * names it.
     *  - `Chorus::ChorusError::ModelLoad`: the template or decision metadata is missing or invalid.
     */
    static std::variant<LlamaDecisionModel, InitializationFailure> load(const llama_model* model);

    /// Whether every question goes in one prompt read from pool spans, rather than one prompt each.
    bool joint() const { return _joint; }

    /*
     * Renders and tokenizes `query` in the layout of this model's head.
     *
     * Errors:
     *  - `Chorus::ChorusError::InvalidRequest`: the query breaks a rule of this model or holds invalid JSON.
     *  - `Chorus::ChorusError::Unknown`: the model's template produced an unexpected layout.
     */
    std::variant<LlamaDecisionPrompt, RequestRejection> prepare(const DecisionQuery& query) const;

    /*
     * Turns the head's raw scores, one per option in question order, into calibrated answers.
     *
     * Errors:
     *  - `Chorus::ChorusError::Decode`: the head could not evaluate the prompt.
     */
    std::variant<DecisionResult, RequestRejection>
    answer(const LlamaDecisionPrompt& prompt, std::span<const float> scores) const;

  private:
    LlamaDecisionModel() = default;

    LlamaDecisionQuestion lay_out(const DecisionQuestion& question) const;
    LlamaSpanPrompt prepare_joint(
        const common_json& state,
        std::span<const DecisionQuestion> sources,
        std::span<const LlamaDecisionQuestion> questions
    ) const;
    std::vector<LlamaLabelPrompt> prepare_per_question(
        const common_json& state,
        std::span<const DecisionQuestion> sources,
        std::span<const LlamaDecisionQuestion> questions
    ) const;
    float temperature(const LlamaDecisionQuestion& question) const;

    bool _joint = false;
    bool _sorts_choices = false;
    bool _noul_true_first = false;
    size_t _max_options = 0;
    std::vector<llama_token> _labels; // one per option position, read at the last token of a question prompt
    std::vector<std::string> _label_texts;
    const llama_vocab* _vocab = nullptr;
    std::shared_ptr<const common_chat_template> _template;
    std::map<std::string, float> _temperatures;       // "<kind>" or "<kind>.<option count bucket>"
    std::map<size_t, std::vector<float>> _score_bias; // added to score logits, by level count
};

} // namespace Chorus
