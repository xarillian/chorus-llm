#include "chorus_c/chorus_c_internal.hpp"

#include <nlohmann/json.hpp>

#include <string>
#include <utility>
#include <variant>

namespace chorus_c {
namespace {

using Json = nlohmann::ordered_json;

struct BodyProblem {
    Chorus::ChorusError error;
    std::string message;
};

std::optional<std::string> optional_json(const Json& value) {
    if (value.is_null())
        return std::nullopt;
    return value.dump();
}

std::vector<Chorus::DecisionOption> keyed_options(const Json& criteria) {
    std::vector<Chorus::DecisionOption> options;
    for (const auto& [key, description] : criteria.items())
        options.push_back({key, optional_json(description)});
    return options;
}

Chorus::DecisionCriteria read_criteria(const std::string& id, const std::string& type, const Json& criteria) {
    const auto problem = [&id](const std::string& message) {
        return BodyProblem{Chorus::ChorusError::InvalidRequest, "questions." + id + ": " + message};
    };
    if (type == "choice") {
        if (!criteria.is_object() || criteria.empty())
            throw problem("\"criteria\" must be a non-empty object");
        return Chorus::ChoiceCriteria{keyed_options(criteria)};
    }
    if (type == "score") {
        if (!criteria.is_array())
            throw problem("\"criteria\" must be an array of levels");
        Chorus::ScoreCriteria score;
        for (const auto& level : criteria)
            score.level_descriptions_json.push_back(optional_json(level));
        return score;
    }
    if (type == "noul") {
        if (!criteria.is_null() && !criteria.is_object())
            throw problem("\"criteria\" must be an object");
        return Chorus::NoulCriteria{
            criteria.is_object() ? keyed_options(criteria) : std::vector<Chorus::DecisionOption>{}
        };
    }
    throw problem("\"type\" must be one of: choice, score, noul");
}

bool has_entries(const Json& body, const char* key) {
    return body.contains(key) && !body.at(key).is_null() && !body.at(key).empty();
}

bool is_media_part(const Json& part) {
    if (!part.is_object() || !part.contains("type") || !part.at("type").is_string())
        return false;
    const auto type = part.at("type").get<std::string>();
    return type == "image_url" || type == "input_audio";
}

// Media in chat-message state would otherwise reach the model as inert JSON text.
bool state_carries_media(const Json& state) {
    const Json& messages = state.is_object() && state.contains("messages") ? state.at("messages") : state;
    if (!messages.is_array())
        return false;
    for (const auto& message : messages) {
        if (!message.is_object() || !message.contains("content") || !message.at("content").is_array())
            continue;
        for (const auto& part : message.at("content"))
            if (is_media_part(part))
                return true;
    }
    return false;
}

Chorus::DecisionQuery read_query(const Json& body) {
    if (!body.is_object())
        throw BodyProblem{Chorus::ChorusError::InvalidRequest, "The decision request must be a JSON object."};
    for (const char* key : {"files", "images", "videos"})
        if (has_entries(body, key))
            throw BodyProblem{
                Chorus::ChorusError::UnsupportedFeature,
                std::string("\"") + key + "\" is not supported; Chorus decisions read text only."
            };
    if (!body.contains("state"))
        throw BodyProblem{Chorus::ChorusError::InvalidRequest, "\"state\" must be provided"};
    if (state_carries_media(body.at("state")))
        throw BodyProblem{
            Chorus::ChorusError::UnsupportedFeature,
            "Image and audio message parts are not supported; Chorus decisions read text only."
        };
    if (!body.contains("questions") || !body.at("questions").is_object() || body.at("questions").empty())
        throw BodyProblem{Chorus::ChorusError::InvalidRequest, "\"questions\" must be a non-empty object"};

    Chorus::DecisionQuery query;
    query.state_json = body.at("state").dump();
    for (const auto& [id, question] : body.at("questions").items()) {
        if (!question.is_object())
            throw BodyProblem{Chorus::ChorusError::InvalidRequest, "questions." + id + ": must be an object"};
        const Json type = question.contains("type") ? question.at("type") : Json();
        const Json criteria = question.contains("criteria") ? question.at("criteria") : Json();
        const Json instructions = question.contains("instructions") ? question.at("instructions") : Json();
        query.questions.push_back(
            {id,
             optional_json(instructions),
             read_criteria(id, type.is_string() ? type.get<std::string>() : "", criteria)}
        );
    }
    return query;
}

Json description_value(const std::optional<std::string>& description) {
    return description ? Json::parse(*description) : Json();
}

Json answer_json(const Chorus::ChoiceAnswer& answer) {
    Json probabilities = Json::object();
    for (const auto& option : answer.probabilities)
        probabilities[option.key] = option.probability;
    return {
        {"type", "choice"},
        {"choice", answer.choice},
        {"probabilities", std::move(probabilities)},
        {"confidence", answer.confidence}
    };
}

Json answer_json(const Chorus::ScoreAnswer& answer) {
    Json legend = Json::object();
    Json probabilities = Json::object();
    for (size_t level = 0; level < answer.level_probabilities.size(); ++level) {
        const auto key = std::to_string(level);
        legend[key] = level < answer.legend_json.size() ? description_value(answer.legend_json[level]) : Json();
        probabilities[key] = answer.level_probabilities[level];
    }
    return {
        {"type", "score"},
        {"score", answer.score},
        {"legend", std::move(legend)},
        {"probabilities", std::move(probabilities)},
        {"confidence", answer.confidence}
    };
}

Json answer_json(const Chorus::NoulAnswer& answer) {
    return {{"type", "noul"}, {"noul", answer.noul}};
}

} // namespace

std::variant<Chorus::DecisionRequest, Chorus::RequestRejection>
to_cpp_decision_request(const chorus_decision_request& request, Chorus::ExecutionMode execution) {
    try {
        Chorus::DecisionRequest output;
        output.query = read_query(Json::parse(request.request_json));
        output.priority = request.priority;
        output.execution = execution;
        return output;
    } catch (const Json::parse_error& error) {
        return Chorus::RequestRejection{
            Chorus::ChorusError::InvalidRequest, std::string("The decision request is not valid JSON: ") + error.what()
        };
    } catch (const BodyProblem& problem) {
        return Chorus::RequestRejection{problem.error, problem.message};
    }
}

std::string decision_result_json(const Chorus::DecisionResult& result) {
    Json answers = Json::object();
    for (const auto& answer : result.answers)
        answers[answer.question_id] = std::visit([](const auto& typed) { return answer_json(typed); }, answer.answer);
    return Json{
        {"answers", std::move(answers)}, {"usage", {{"input_tokens", result.input_tokens}, {"output_tokens", 0}}}
    }.dump();
}

} // namespace chorus_c
