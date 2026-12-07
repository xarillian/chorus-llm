#include "chorus/providers/llama/llama_decision.hpp"
#include "chorus/providers/llama/llama_utils.hpp"

#include "chat.h"
#include "common.h"
#include "jinja/runtime.h"
#include "json.h"
#include "llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace Chorus {
namespace {

using json = common_json;

// The template writes these between the pieces of the prompt and at the start of each question or option span.
constexpr std::string_view kClefMarker = "<<clef:";
constexpr std::string_view kClefSeparator = "<<clef:sep>>";
constexpr std::string_view kClefQuestion = "<<clef:question>>";
constexpr std::string_view kClefOption = "<<clef:option>>";

constexpr size_t kMaxOptions = 255;
constexpr size_t kMaxLabels = 255;
constexpr size_t kMinScoreLevels = 2;
constexpr size_t kMaxScoreLevels = 10;

const char* kind_name(LlamaDecisionKind kind) {
    switch (kind) {
    case LlamaDecisionKind::Choice:
        return "choice";
    case LlamaDecisionKind::Score:
        return "score";
    case LlamaDecisionKind::Noul:
        return "noul";
    }
    return "";
}

llama_pool_span_type question_span(LlamaDecisionKind kind) {
    switch (kind) {
    case LlamaDecisionKind::Noul:
        return LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL;
    case LlamaDecisionKind::Choice:
        return LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE;
    case LlamaDecisionKind::Score:
        return LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE;
    }
    return LLAMA_POOL_SPAN_TYPE_DEFAULT;
}

json parse_json(const std::optional<std::string>& text) {
    return text ? json::parse(*text) : json();
}

json replace_text(const json& value, const std::string& search, const std::string& replacement) {
    if (value.is_string()) {
        std::string text = value.get<std::string>();
        string_replace_all(text, search, replacement);
        return text;
    }
    if (value.is_array()) {
        json out = json::array();
        for (const auto& item : value)
            out.push_back(replace_text(item, search, replacement));
        return out;
    }
    if (value.is_object()) {
        json out = json::object();
        for (const auto& [key, item] : value.items())
            out[key] = replace_text(item, search, replacement);
        return out;
    }
    return value;
}

json sort_keys(const json& value) {
    if (value.is_array()) {
        json out = json::array();
        for (const auto& item : value)
            out.push_back(sort_keys(item));
        return out;
    }
    if (value.is_object()) {
        std::map<std::string, json> sorted;
        for (const auto& [key, item] : value.items())
            sorted[key] = sort_keys(item);
        json out = json::object();
        for (const auto& [key, item] : sorted)
            out[key] = item;
        return out;
    }
    return value;
}

json template_question(
    const DecisionQuestion& source, const LlamaDecisionQuestion& question, std::span<const std::string> labels = {}
) {
    json options = json::array();
    for (size_t i = 0; i < question.options.size(); ++i) {
        const auto& option = question.options[i];
        json entry{{"key", option.key}, {"description", parse_json(option.description_json)}};
        if (!labels.empty())
            entry["label"] = labels[i];
        options.push_back(entry);
    }
    return json{
        {"id", question.id},
        {"type", kind_name(question.kind)},
        {"instructions", parse_json(source.instructions_json)},
        {"options", options},
    };
}

std::string render(const common_chat_template& source, const json& input) {
    jinja::context context(source.source());
    jinja::global_from_json(context, input, false);
    jinja::runtime runtime(context);
    const jinja::value results = runtime.execute(source.prog);
    return jinja::runtime::gather_string_parts(results)->as_string().str();
}

// Label codes run A..Z then AA..ZZ, keeping those the vocabulary spells as one token.
void read_labels(const llama_vocab* vocab, std::vector<llama_token>& labels, std::vector<std::string>& texts) {
    std::vector<std::string> codes;
    for (char a = 'A'; a <= 'Z'; ++a)
        codes.emplace_back(1, a);
    for (char a = 'A'; a <= 'Z'; ++a)
        for (char b = 'A'; b <= 'Z'; ++b)
            codes.push_back(std::string{a, b});
    for (const auto& code : codes) {
        const auto tokens = common_tokenize(vocab, code, false, false);
        if (tokens.size() == 1 && labels.size() < kMaxLabels) {
            labels.push_back(tokens[0]);
            texts.push_back(code);
        }
    }
}

double choice_confidence(const std::vector<double>& probabilities) {
    if (probabilities.size() < 2)
        return 1.0;
    const double uniform = 1.0 / static_cast<double>(probabilities.size());
    const double best = *std::ranges::max_element(probabilities);
    return std::max(0.0, (best - uniform) / (1.0 - uniform));
}

// Mean distance to the mode, relative to that of a uniform distribution around its center.
double score_confidence(const std::vector<double>& probabilities) {
    if (probabilities.size() < 2)
        return 1.0;
    const size_t n = probabilities.size();
    const auto mode = static_cast<double>(std::ranges::max_element(probabilities) - probabilities.begin());
    double distance = 0.0;
    double uniform_distance = 0.0;
    for (size_t i = 0; i < n; ++i) {
        distance += probabilities[i] * std::fabs(static_cast<double>(i) - mode);
        uniform_distance +=
            std::fabs(static_cast<double>(i) - static_cast<double>(n - 1) / 2.0) / static_cast<double>(n);
    }
    return std::max(0.0, 1.0 - distance / uniform_distance);
}

decltype(DecisionAnswer::answer)
typed_answer(const LlamaDecisionQuestion& question, const std::vector<double>& probabilities) {
    switch (question.kind) {
    case LlamaDecisionKind::Choice: {
        ChoiceAnswer answer;
        answer.choice = question.options[std::ranges::max_element(probabilities) - probabilities.begin()].key;
        for (size_t i = 0; i < probabilities.size(); ++i)
            answer.probabilities.push_back({question.options[i].key, probabilities[i]});
        answer.confidence = choice_confidence(probabilities);
        return answer;
    }
    case LlamaDecisionKind::Score: {
        ScoreAnswer answer;
        for (size_t level = 0; level < probabilities.size(); ++level) {
            answer.score += static_cast<double>(level) * probabilities[level];
            answer.legend_json.push_back(question.options[level].description_json);
        }
        answer.level_probabilities = probabilities;
        answer.confidence = score_confidence(probabilities);
        return answer;
    }
    case LlamaDecisionKind::Noul: {
        const auto truth = std::ranges::find(question.options, "true", &DecisionOption::key) - question.options.begin();
        return NoulAnswer{probabilities[static_cast<size_t>(truth)]};
    }
    }
    return NoulAnswer{};
}

std::string metadata_key(const llama_model* model, int32_t index) {
    return LlamaUtils::detail::read_string([model, index](char* buffer, size_t size) {
        return llama_model_meta_key_by_index(model, index, buffer, size);
    });
}

std::string metadata_value(const llama_model* model, int32_t index) {
    return LlamaUtils::detail::read_string([model, index](char* buffer, size_t size) {
        return llama_model_meta_val_str_by_index(model, index, buffer, size);
    });
}

} // namespace

bool llama_model_declares_decisions(const llama_model* model) {
    return common_get_decision_type(model) != COMMON_DECISION_TYPE_NONE;
}

std::variant<LlamaDecisionModel, InitializationFailure> LlamaDecisionModel::load(const llama_model* model) {
    const std::string prefix = LlamaUtils::model_metadata(model, "general.architecture") + ".decision.";
    const common_decision_type type = common_get_decision_type(model);
    if (type != COMMON_DECISION_TYPE_CLEF && type != COMMON_DECISION_TYPE_PPLX_DECIDER)
        return InitializationFailure{
            ChorusError::UnsupportedFeature,
            "Decision model type '" + LlamaUtils::model_metadata(model, (prefix + "type").c_str()) +
                "' is not supported; Chorus serves clef and pplx-decider decision models."
        };
    const char* source = llama_model_chat_template(model, "systemone");
    if (!source)
        return InitializationFailure{ChorusError::ModelLoad, "The decision model has no \"systemone\" chat template."};

    LlamaDecisionModel decisions;
    decisions._vocab = llama_model_get_vocab(model);
    if (type == COMMON_DECISION_TYPE_CLEF) {
        decisions._joint = true;
        decisions._sorts_choices = true;
        decisions._noul_true_first = true;
        decisions._max_options = kMaxOptions;
    } else {
        read_labels(decisions._vocab, decisions._labels, decisions._label_texts);
        decisions._max_options = decisions._labels.size();
    }
    try {
        decisions._template = std::make_shared<const common_chat_template>(source, "", "");
    } catch (const std::exception& error) {
        return InitializationFailure{
            ChorusError::ModelLoad, std::string("The \"systemone\" chat template is invalid: ") + error.what()
        };
    }

    const std::string temperature_prefix = prefix + "temperature.";
    const std::string bias_prefix = prefix + "score_bias.";
    for (int32_t index = 0; index < llama_model_meta_count(model); ++index) {
        const std::string key = metadata_key(model, index);
        if (key.starts_with(temperature_prefix)) {
            const float temperature = std::strtof(metadata_value(model, index).c_str(), nullptr);
            if (!(temperature > 0.0f))
                return InitializationFailure{ChorusError::ModelLoad, "Invalid decision temperature '" + key + "'."};
            decisions._temperatures[key.substr(temperature_prefix.size())] = temperature;
        } else if (key.starts_with(bias_prefix)) {
            // "<level count>.<level>" -> offset
            const auto parts = string_split<std::string>(key.substr(bias_prefix.size()), '.');
            const size_t levels = parts.size() == 2 ? std::strtoul(parts[0].c_str(), nullptr, 10) : 0;
            const size_t level = parts.size() == 2 ? std::strtoul(parts[1].c_str(), nullptr, 10) : 0;
            if (levels < 2 || levels > kMaxOptions || level >= levels)
                return InitializationFailure{ChorusError::ModelLoad, "Invalid decision score bias '" + key + "'."};
            auto& bias = decisions._score_bias[levels];
            bias.resize(levels, 0.0f);
            bias[level] = std::strtof(metadata_value(model, index).c_str(), nullptr);
        }
    }
    return decisions;
}

size_t LlamaDecisionPrompt::token_count() const {
    if (const auto* joint = std::get_if<LlamaSpanPrompt>(&layout))
        return joint->tokens.size();
    size_t count = 0;
    for (const auto& question : std::get<std::vector<LlamaLabelPrompt>>(layout))
        count += question.tokens.size();
    return count;
}

/*
 * Lays out the options of a question in the order the model scores them.
 *
 * A score has levels "0" to "n-1". Clef sorts choices by key and asks a noul as
 * [true, false]; label models keep the caller's choice order and ask [false, true].
 *
 * Raises:
 *  - `std::invalid_argument`: the question breaks one of the model's rules.
 */
LlamaDecisionQuestion LlamaDecisionModel::lay_out(const DecisionQuestion& question) const {
    const auto problem = [&question](const std::string& message) {
        return std::invalid_argument("questions." + question.id + ": " + message);
    };
    if (!question.instructions_json)
        throw problem("\"instructions\" must be provided");
    LlamaDecisionQuestion out{question.id};
    if (const auto* choice = std::get_if<ChoiceCriteria>(&question.criteria)) {
        out.options = choice->options;
        if (_sorts_choices)
            std::ranges::sort(out.options, {}, &DecisionOption::key);
    } else if (const auto* score = std::get_if<ScoreCriteria>(&question.criteria)) {
        out.kind = LlamaDecisionKind::Score;
        const auto& levels = score->level_descriptions_json;
        if (levels.size() < kMinScoreLevels || levels.size() > kMaxScoreLevels)
            throw problem("\"criteria\" must be an array of 2 to 10 levels");
        for (size_t level = 0; level < levels.size(); ++level)
            out.options.push_back({std::to_string(level), levels[level]});
    } else {
        out.kind = LlamaDecisionKind::Noul;
        const auto& described = std::get<NoulCriteria>(question.criteria).outcome_descriptions;
        for (const char* outcome : {"false", "true"}) {
            const auto found = std::ranges::find(described, outcome, &DecisionOption::key);
            out.options.push_back({outcome, found == described.end() ? std::nullopt : found->description_json});
        }
        if (_noul_true_first)
            std::swap(out.options[0], out.options[1]);
    }
    if (out.options.size() > _max_options)
        throw problem(
            "too many options (" + std::to_string(out.options.size()) + "), this model supports at most " +
            std::to_string(_max_options)
        );
    return out;
}

std::variant<LlamaDecisionPrompt, RequestRejection> LlamaDecisionModel::prepare(const DecisionQuery& query) const {
    try {
        const json state = json::parse(query.state_json);
        if (state.is_null())
            throw std::invalid_argument("\"state\" must be provided");

        LlamaDecisionPrompt prompt;
        for (const auto& source : query.questions) {
            auto question = lay_out(source);
            prompt.option_count += question.options.size();
            prompt.questions.push_back(std::move(question));
        }
        if (_joint)
            prompt.layout = prepare_joint(state, query.questions, prompt.questions);
        else
            prompt.layout = prepare_per_question(state, query.questions, prompt.questions);
        return prompt;
    } catch (const common_json_error& error) {
        return RequestRejection{ChorusError::InvalidRequest, std::string("Decision JSON is invalid: ") + error.what()};
    } catch (const std::invalid_argument& error) {
        return RequestRejection{ChorusError::InvalidRequest, error.what()};
    } catch (const std::exception& error) {
        return RequestRejection{ChorusError::Unknown, std::string("Decision prompt failed: ") + error.what()};
    }
}

LlamaSpanPrompt LlamaDecisionModel::prepare_joint(
    const json& state, std::span<const DecisionQuestion> sources, std::span<const LlamaDecisionQuestion> questions
) const {
    json listed = json::array();
    for (size_t i = 0; i < questions.size(); ++i)
        listed.push_back(template_question(sources[i], questions[i]));

    // The template reads raw JSON values with sorted keys, and no marker in the input.
    json input =
        replace_text(sort_keys(json{{"state", state}, {"questions", listed}}), std::string(kClefMarker), "<<clef ");
    input["images"] = json::array();
    input["sep"] = kClefSeparator;
    input["mark_question"] = kClefQuestion;
    input["mark_option"] = kClefOption;
    const std::string rendered = render(*_template, input);

    // The model was trained on the pieces tokenized one by one.
    LlamaSpanPrompt prompt;
    size_t question_index = 0;
    size_t marked_options = 0;
    size_t option_count = 0;
    for (const auto& question : questions)
        option_count += question.options.size();
    for (std::string piece : string_split(rendered, std::string(kClefSeparator))) {
        llama_pool_span_type type = LLAMA_POOL_SPAN_TYPE_DEFAULT;
        if (piece.starts_with(kClefQuestion)) {
            piece.erase(0, kClefQuestion.size());
            if (question_index >= questions.size())
                throw std::runtime_error("unexpected layout of the decision prompt");
            type = question_span(questions[question_index++].kind);
        } else if (piece.starts_with(kClefOption)) {
            piece.erase(0, kClefOption.size());
            type = LLAMA_POOL_SPAN_TYPE_DECISION_OPTION;
            ++marked_options;
        }
        const auto tokens = common_tokenize(_vocab, piece, false, true);
        if (type != LLAMA_POOL_SPAN_TYPE_DEFAULT && tokens.empty())
            throw std::invalid_argument("the instructions and the options of a question must not be empty");
        prompt.tokens.insert(prompt.tokens.end(), tokens.begin(), tokens.end());
        int32_t span = 0;
        if (type != LLAMA_POOL_SPAN_TYPE_DEFAULT) {
            prompt.span_types.push_back(type);
            span = static_cast<int32_t>(prompt.span_types.size());
        }
        prompt.spans.resize(prompt.tokens.size(), span);
    }
    if (question_index != questions.size() || marked_options != option_count)
        throw std::runtime_error("unexpected layout of the decision prompt");
    return prompt;
}

std::vector<LlamaLabelPrompt> LlamaDecisionModel::prepare_per_question(
    const json& state, std::span<const DecisionQuestion> sources, std::span<const LlamaDecisionQuestion> questions
) const {
    std::vector<LlamaLabelPrompt> prompts;
    for (size_t i = 0; i < questions.size(); ++i) {
        json input = template_question(sources[i], questions[i], _label_texts);
        input["state"] = state;
        input["images"] = json::array();
        const size_t count = questions[i].options.size();
        prompts.push_back(
            {common_tokenize(_vocab, render(*_template, input), false, true),
             std::vector<llama_token>(_labels.begin(), _labels.begin() + static_cast<std::ptrdiff_t>(count))}
        );
    }
    return prompts;
}

std::variant<DecisionResult, RequestRejection>
LlamaDecisionModel::answer(const LlamaDecisionPrompt& prompt, std::span<const float> scores) const {
    if (scores.size() != prompt.option_count)
        return RequestRejection{ChorusError::Decode, "The decision head returned the wrong number of scores."};
    DecisionResult result;
    result.input_tokens = static_cast<int64_t>(prompt.token_count());
    size_t offset = 0;
    for (const auto& question : prompt.questions) {
        const size_t count = question.options.size();
        const auto raw = scores.subspan(offset, count);
        offset += count;
        // A joint head returns NaN when it cannot use the decision spans, and +inf would make the softmax NaN.
        if (std::ranges::any_of(raw, [](float score) { return std::isnan(score) || score == INFINITY; }))
            return RequestRejection{ChorusError::Decode, "The model could not evaluate the decision."};

        std::vector<double> logits(raw.begin(), raw.end());
        if (const auto bias = _score_bias.find(count);
            question.kind == LlamaDecisionKind::Score && bias != _score_bias.end())
            for (size_t i = 0; i < count; ++i)
                logits[i] += bias->second[i];
        const double peak = *std::ranges::max_element(logits);
        const double scale = temperature(question);
        std::vector<double> probabilities(count);
        double sum = 0.0;
        for (size_t i = 0; i < count; ++i) {
            probabilities[i] = std::exp((logits[i] - peak) / scale);
            sum += probabilities[i];
        }
        for (double& probability : probabilities)
            probability /= sum;
        result.answers.push_back({question.id, typed_answer(question, probabilities)});
    }
    return result;
}

// The temperature can depend on the option count; the buckets are the ones it was fitted on.
float LlamaDecisionModel::temperature(const LlamaDecisionQuestion& question) const {
    const size_t n = question.options.size();
    const std::string kind = kind_name(question.kind);
    const std::string bucket = n <= 2 ? "2" : n <= 5 ? "3_5" : n <= 10 ? "6_10" : "11";
    for (const auto& name : {kind + "." + bucket, kind}) {
        if (const auto found = _temperatures.find(name); found != _temperatures.end())
            return found->second;
    }
    return 1.0f;
}

} // namespace Chorus
