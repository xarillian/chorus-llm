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
 * One decision request laid out for a single micro-batch.
 *
 * `Chorus::LlamaDecisionPrompt::order` holds a `::llama_decision_order` per token,
 * marking the spans the decision head reads. Row i of the embeddings output is
 * then the score of option i, counting options across questions in order.
 */
struct LlamaDecisionPrompt {
    std::vector<llama_token> tokens;
    std::vector<int32_t> order;
    std::vector<LlamaDecisionQuestion> questions;
    size_t option_count = 0;
};

/// Whether the model's GGUF declares a decision head of any type.
bool llama_model_declares_decisions(const llama_model* model);

/*
 * Serves the TypeSafe System One requests of a typed decision model.
 *
 * Ports llama.cpp's `server_decision_context` for the decision types Chorus
 * serves, so answers match llama-server's `/v1/systemone` for the same model
 * and request. Only clef is served; it reads every question in one prompt and
 * decides them jointly. Methods are const and safe to call concurrently.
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
     *  - `Chorus::ChorusError::UnsupportedFeature`: the decision type is not clef; the message names it.
     *  - `Chorus::ChorusError::ModelLoad`: the template or decision metadata is missing or invalid.
     */
    static std::variant<LlamaDecisionModel, InitializationFailure> load(const llama_model* model);

    /*
     * Renders and tokenizes `query` with its decision spans marked.
     *
     * Errors:
     *  - `Chorus::ChorusError::InvalidRequest`: the query breaks a rule of this model or holds invalid JSON.
     *  - `Chorus::ChorusError::Unknown`: the model's template produced an unexpected layout.
     */
    std::variant<LlamaDecisionPrompt, RequestRejection> prepare(const DecisionQuery& query) const;

    /*
     * Turns the head's raw scores, one per option, into calibrated answers.
     *
     * Errors:
     *  - `Chorus::ChorusError::Decode`: the head could not evaluate the prompt.
     */
    std::variant<DecisionResult, RequestRejection>
    answer(const LlamaDecisionPrompt& prompt, std::span<const float> scores) const;

  private:
    LlamaDecisionModel() = default;

    float temperature(const LlamaDecisionQuestion& question) const;

    const llama_vocab* _vocab = nullptr;
    std::shared_ptr<const common_chat_template> _template;
    std::map<std::string, float> _temperatures;      // "<kind>" or "<kind>.<option count bucket>"
    std::map<size_t, std::vector<float>> _score_bias; // added to score logits, by level count
};

} // namespace Chorus
