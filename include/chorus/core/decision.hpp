#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace Chorus {

/*
 * One typed question about a state, answered by a decision model without generating tokens.
 *
 * The vocabulary follows the TypeSafe System One API. State, instructions and
 * descriptions are arbitrary JSON the model reads verbatim, so each is held as
 * serialized JSON text; an absent description is `std::nullopt`, never `"null"`.
 */
struct DecisionOption {
    std::string key;
    std::optional<std::string> description_json;
};

/// Pick one option. Keys are unique and keep the caller's order.
struct ChoiceCriteria {
    std::vector<DecisionOption> options;
};

/// Rate on an ordered scale, one entry per level from lowest to highest.
struct ScoreCriteria {
    std::vector<std::optional<std::string>> level_descriptions_json;
};

/// Judge a proposition true or false. Descriptions are keyed by outcome as the caller wrote them.
struct NoulCriteria {
    std::vector<DecisionOption> outcome_descriptions;
};

using DecisionCriteria = std::variant<ChoiceCriteria, ScoreCriteria, NoulCriteria>;

struct DecisionQuestion {
    std::string id;
    std::optional<std::string> instructions_json;
    DecisionCriteria criteria;
};

/// The questions a decision model answers jointly about one state.
struct DecisionQuery {
    std::string state_json;
    std::vector<DecisionQuestion> questions;
};

struct OptionProbability {
    std::string key;
    double probability = 0.0;
};

struct ChoiceAnswer {
    std::string choice;
    std::vector<OptionProbability> probabilities;
    double confidence = 0.0;
};

/*
 * `Chorus::ScoreAnswer::score` is the expected level index. The legend echoes the
 * level descriptions as the provider presents them, indexed like the levels.
 */
struct ScoreAnswer {
    double score = 0.0;
    std::vector<std::optional<std::string>> legend_json;
    std::vector<double> level_probabilities;
    double confidence = 0.0;
};

/// The probability that the proposition is true.
struct NoulAnswer {
    double noul = 0.0;
};

struct DecisionAnswer {
    std::string question_id;
    std::variant<ChoiceAnswer, ScoreAnswer, NoulAnswer> answer;
};

/// Answers in question order, and the prompt tokens the model read to reach them.
struct DecisionResult {
    std::vector<DecisionAnswer> answers;
    int64_t input_tokens = 0;
};

} // namespace Chorus
