#include "chorus_c/chorus_c.h"
#include "gtest_utils.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>

namespace {

using Json = nlohmann::ordered_json;

struct RuntimeDeleter {
    void operator()(chorus_runtime* runtime) const { chorus_runtime_free(runtime); }
};
struct OptionsDeleter {
    void operator()(chorus_options* options) const { chorus_options_free(options); }
};
using RuntimePtr = std::unique_ptr<chorus_runtime, RuntimeDeleter>;
using OptionsPtr = std::unique_ptr<chorus_options, OptionsDeleter>;

constexpr const char* kTinyClef = "tests/models/tiny-clef-for-testing-Q4_0.gguf";
constexpr const char* kTinyPplx = "tests/models/tiny-pplx-decider-v1-27b-for-testing-Q4_0.gguf";

struct Outcome {
    chorus_event_kind kind = CHORUS_EVENT_ERROR;
    chorus_error error = CHORUS_OK;
    std::string text;
};

Outcome next_terminal(chorus_runtime* runtime, int64_t id) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline) {
        size_t count = 0;
        const auto* events = chorus_poll(runtime, &count);
        for (size_t i = 0; i < count; ++i)
            if (events[i].request_id == id || events[i].load_id == id)
                if (events[i].kind != CHORUS_EVENT_MODEL_LOAD_PROGRESS)
                    return {events[i].kind, events[i].error, events[i].text ? events[i].text : ""};
        chorus_wait(runtime, 100'000);
    }
    ADD_FAILURE() << "no terminal event for " << id;
    return {};
}

Outcome load(chorus_runtime* runtime, chorus_provider provider, const char* path, const chorus_options* options) {
    chorus_load_result result{};
    EXPECT_EQ(chorus_load(runtime, provider, path, options, CHORUS_LOG_OFF, &result), CHORUS_OK);
    EXPECT_EQ(result.error, CHORUS_OK);
    return next_terminal(runtime, result.load_id);
}

RuntimePtr loaded(chorus_provider provider, const char* path = nullptr, const chorus_options* options = nullptr) {
    RuntimePtr runtime(chorus_runtime_new());
    EXPECT_EQ(load(runtime.get(), provider, path, options).kind, CHORUS_EVENT_MODEL_LOADED);
    return runtime;
}

chorus_submit_result submit_decision(chorus_runtime* runtime, const std::string& body) {
    const chorus_decision_request request{body.c_str(), 0, CHORUS_EXECUTION_SHARED};
    chorus_submit_result result{};
    EXPECT_EQ(chorus_decide(runtime, &request, &result), CHORUS_OK);
    return result;
}

Outcome decide(chorus_runtime* runtime, const std::string& body) {
    const auto submitted = submit_decision(runtime, body);
    EXPECT_EQ(submitted.error, CHORUS_OK) << (submitted.message ? submitted.message : "");
    return next_terminal(runtime, submitted.request_id);
}

Json answers_of(chorus_runtime* runtime, const std::string& body) {
    const auto outcome = decide(runtime, body);
    EXPECT_EQ(outcome.kind, CHORUS_EVENT_DECISION) << outcome.text;
    return outcome.kind == CHORUS_EVENT_DECISION ? Json::parse(outcome.text) : Json();
}

// Expected numbers are llama-server's on one machine's CPU. Other instruction sets round differently,
// and over prompts of a thousand tokens or more the answers drift by a few 1e-4. Everything else, keys
// and their order included, agrees exactly.
constexpr double kTolerance = 1e-4;
constexpr double kLongPromptTolerance = 1e-3;

void expect_same_answers(
    const Json& actual, const Json& expected, double tolerance = kTolerance, const std::string& path = ""
) {
    if (expected.is_number()) {
        ASSERT_TRUE(actual.is_number()) << path;
        EXPECT_NEAR(actual.get<double>(), expected.get<double>(), tolerance) << path;
        return;
    }
    if (!expected.is_object()) {
        EXPECT_EQ(actual, expected) << path;
        return;
    }
    ASSERT_TRUE(actual.is_object()) << path;
    ASSERT_EQ(actual.size(), expected.size()) << path;
    auto actual_item = actual.begin();
    for (const auto& [key, value] : expected.items()) {
        EXPECT_EQ(actual_item.key(), key) << path;
        expect_same_answers(actual_item.value(), value, tolerance, path + "." + key);
        ++actual_item;
    }
}

std::filesystem::path decision_type_renamed(const std::string& type) {
    std::ifstream source(kTinyClef, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
    const std::string key = "clef.decision.type";
    const size_t at = bytes.find(key);
    EXPECT_NE(at, std::string::npos);
    // GGUF writes a string value as a u32 type tag and a u64 length before the text.
    const size_t value = at + key.size() + 4 + 8;
    EXPECT_EQ(bytes.substr(value, 4), "clef");
    bytes.replace(value, type.size(), type);
    const auto path = std::filesystem::temp_directory_path() / ("chorus-decision-" + type + ".gguf");
    std::ofstream(path, std::ios::binary) << bytes;
    return path;
}

TEST(ChorusCDecision, Echo_answers_a_joint_request_and_ignores_keys_it_does_not_know) {
    const auto runtime = loaded(CHORUS_PROVIDER_ECHO);
    chorus_capabilities capabilities{};
    ASSERT_TRUE(chorus_get_capabilities(runtime.get(), &capabilities));
    ASSERT_TRUE(capabilities.decisions);

    const auto answers = answers_of(runtime.get(), R"json({
        "model": "anything", "stream": false,
        "state": "The door is open.",
        "questions": {
            "action": {"type": "choice", "instructions": "What next?", "weight": 3,
                       "criteria": {"close": null, "leave": "Do nothing"}},
            "open": {"type": "noul", "instructions": "Is the door open?"}
        }
    })json");

    expect_same_answers(answers, Json::parse(R"json({
        "answers": {
            "action": {"type": "choice", "choice": "close",
                       "probabilities": {"close": 0.5, "leave": 0.5}, "confidence": 0.0},
            "open": {"type": "noul", "noul": 0.5}
        },
        "usage": {"input_tokens": 0, "output_tokens": 0}
    })json"));
}

TEST(ChorusCDecision, Media_and_malformed_bodies_are_refused_at_submission) {
    const auto runtime = loaded(CHORUS_PROVIDER_ECHO);
    const auto refusal = [&](const std::string& body) { return submit_decision(runtime.get(), body); };
    const std::string question = R"json("questions": {"q": {"type": "noul", "instructions": "Yes?"}})json";

    EXPECT_EQ(
        refusal(R"json({"state": "s", "images": ["data:image/png;base64,AA=="], )json" + question + "}").error,
        CHORUS_ERR_UNSUPPORTED_FEATURE
    );
    EXPECT_EQ(
        refusal(
            R"json({"state": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}], )json" +
            question + "}"
        )
            .error,
        CHORUS_ERR_UNSUPPORTED_FEATURE
    );
    EXPECT_EQ(refusal("not json").error, CHORUS_ERR_INVALID_REQUEST);
    EXPECT_EQ(refusal(R"json({"state": "s", "questions": {}})json").error, CHORUS_ERR_INVALID_REQUEST);
    EXPECT_EQ(
        refusal(R"json({"state": "s", "questions": {"q": {"type": "rank"}}})json").error, CHORUS_ERR_INVALID_REQUEST
    );
    EXPECT_EQ(refusal("not json").request_id, -1);
}

class ChorusCDecisionModelTest : public ChorusModelTest {};

// Expected answers are llama-server's /v1/systemone responses on CPU (`--device none`) for the same model and requests.
TEST_F(ChorusCDecisionModelTest, Choice_answers_like_llama_server_with_options_in_key_order) {
    const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyClef);
    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"state":"The customer says the package arrived crushed and asks for their money back.","questions":{"intent":{"type":"choice","instructions":"What does the customer want?","criteria":{"replacement":"Send a new item","refund":"Return the money","apology":null}}}})json"
        ),
        Json::parse(
            R"json({"answers":{"intent":{"type":"choice","choice":"refund","probabilities":{"apology":0.29899435766632143,"refund":0.506021983870733,"replacement":0.19498365846294552},"confidence":0.2590329758060996}},"usage":{"input_tokens":245,"output_tokens":0}})json"
        )
    );
}

TEST_F(ChorusCDecisionModelTest, Score_answers_like_llama_server_and_echoes_its_legend) {
    const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyClef);
    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"state":{"ticket":{"priority":"high","body":"Server is down for every user"},"channel":"pager"},"questions":{"urgency":{"type":"score","instructions":"How urgent is this ticket?","criteria":["Not urgent","Somewhat urgent","Urgent",{"label":"Critical","note":"page on-call"},"Outage"]}}})json"
        ),
        Json::parse(
            R"json({"answers":{"urgency":{"type":"score","score":1.2959771253869168,"legend":{"0":"Not urgent","1":"Somewhat urgent","2":"Urgent","3":{"label":"Critical","note":"page on-call"},"4":"Outage"},"probabilities":{"0":0.38703755966018333,"1":0.20412297353325315,"2":0.22383609861363257,"3":0.09583151814532594,"4":0.08917185004760517},"confidence":0}},"usage":{"input_tokens":334,"output_tokens":0}})json"
        )
    );
}

TEST_F(ChorusCDecisionModelTest, Noul_answers_like_llama_server) {
    const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyClef);
    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"state":"The meeting moved from Tuesday to Thursday.","questions":{"moved":{"type":"noul","instructions":"Did the meeting move?"}}})json"
        ),
        Json::parse(
            R"json({"answers":{"moved":{"type":"noul","noul":0.7465132001804594}},"usage":{"input_tokens":228,"output_tokens":0}})json"
        )
    );
}

TEST_F(ChorusCDecisionModelTest, Joint_questions_answer_like_llama_server_in_one_pass) {
    const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyClef);
    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"model":"ignored","state":[{"role":"user","content":"I love the new update but the app crashes on login."}],"questions":{"sentiment":{"type":"choice","instructions":"Overall sentiment","criteria":{"positive":null,"negative":null,"mixed":"Both praise and complaint"}},"bug":{"type":"noul","instructions":{"question":"Is a bug reported?"},"criteria":{"true":"A defect is described","false":"No defect"}},"severity":{"type":"score","instructions":"How severe is the reported problem?","criteria":["none","minor","major"]}}})json"
        ),
        Json::parse(
            R"json({"answers":{"sentiment":{"type":"choice","choice":"mixed","probabilities":{"mixed":0.5181956678747858,"negative":0.2359501027648899,"positive":0.24585422936032425},"confidence":0.27729350181217866},"bug":{"type":"noul","noul":0.48939236744542636},"severity":{"type":"score","score":1.1691366824820053,"legend":{"0":"none","1":"minor","2":"major"},"probabilities":{"0":0.2510678559801198,"1":0.3287276055577553,"2":0.42020453846212497},"confidence":0}},"usage":{"input_tokens":486,"output_tokens":0}})json"
        )
    );
}

TEST_F(ChorusCDecisionModelTest, A_prompt_longer_than_any_before_still_answers_like_llama_server) {
    const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyClef);
    const auto short_answer = Json::parse(
        R"json({"answers":{"moved":{"type":"noul","noul":0.7465132001804594}},"usage":{"input_tokens":228,"output_tokens":0}})json"
    );

    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"state":"The meeting moved from Tuesday to Thursday.","questions":{"moved":{"type":"noul","instructions":"Did the meeting move?"}}})json"
        ),
        short_answer
    );
    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"state":"Entry 1: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 2: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 3: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 4: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 5: the courier scanned the parcel at depot 4 and noted a dented corner. Entry 6: the courier scanned the parcel at depot 5 and noted a dented corner. Entry 7: the courier scanned the parcel at depot 6 and noted a dented corner. Entry 8: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 9: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 10: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 11: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 12: the courier scanned the parcel at depot 4 and noted a dented corner. Entry 13: the courier scanned the parcel at depot 5 and noted a dented corner. Entry 14: the courier scanned the parcel at depot 6 and noted a dented corner. Entry 15: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 16: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 17: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 18: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 19: the courier scanned the parcel at depot 4 and noted a dented corner. Entry 20: the courier scanned the parcel at depot 5 and noted a dented corner. Entry 21: the courier scanned the parcel at depot 6 and noted a dented corner. Entry 22: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 23: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 24: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 25: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 26: the courier scanned the parcel at depot 4 and noted a dented corner. Entry 27: the courier scanned the parcel at depot 5 and noted a dented corner. Entry 28: the courier scanned the parcel at depot 6 and noted a dented corner. Entry 29: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 30: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 31: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 32: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 33: the courier scanned the parcel at depot 4 and noted a dented corner. Entry 34: the courier scanned the parcel at depot 5 and noted a dented corner. Entry 35: the courier scanned the parcel at depot 6 and noted a dented corner. Entry 36: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 37: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 38: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 39: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 40: the courier scanned the parcel at depot 4 and noted a dented corner.","questions":{"damaged":{"type":"noul","instructions":"Was the parcel damaged?"},"action":{"type":"choice","instructions":"What should support do?","criteria":{"refund":"Return the money","replace":"Send a new item","wait":null}}}})json"
        ),
        Json::parse(
            R"json({"answers":{"damaged":{"type":"noul","noul":0.7403250828235163},"action":{"type":"choice","choice":"wait","probabilities":{"refund":0.2432695442442619,"replace":0.2634258091783408,"wait":0.4933046465773973},"confidence":0.23995696986609596}},"usage":{"input_tokens":1611,"output_tokens":0}})json"
        ),
        kLongPromptTolerance
    );
    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"state":"The meeting moved from Tuesday to Thursday.","questions":{"moved":{"type":"noul","instructions":"Did the meeting move?"}}})json"
        ),
        short_answer
    );
}

TEST_F(ChorusCDecisionModelTest, Label_model_answers_single_questions_like_llama_server_with_choices_in_caller_order) {
    const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyPplx);
    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"state":"The customer says the package arrived crushed and asks for their money back.","questions":{"intent":{"type":"choice","instructions":"What does the customer want?","criteria":{"replacement":"Send a new item","refund":"Return the money","apology":null}}}})json"
        ),
        Json::parse(
            R"json({"answers":{"intent":{"type":"choice","choice":"refund","probabilities":{"replacement":0.32211548759885156,"refund":0.3425200190422219,"apology":0.3353644933589265},"confidence":0.013780028563332878}},"usage":{"input_tokens":160,"output_tokens":0}})json"
        )
    );
    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"state":{"ticket":{"priority":"high","body":"Server is down for every user"},"channel":"pager"},"questions":{"urgency":{"type":"score","instructions":"How urgent is this ticket?","criteria":["Not urgent","Somewhat urgent","Urgent",{"label":"Critical","note":"page on-call"},"Outage"]}}})json"
        ),
        Json::parse(
            R"json({"answers":{"urgency":{"type":"score","score":2.001725215320883,"legend":{"0":"Not urgent","1":"Somewhat urgent","2":"Urgent","3":{"label":"Critical","note":"page on-call"},"4":"Outage"},"probabilities":{"0":0.19514504117007414,"1":0.20208956267279413,"2":0.20392746265505007,"3":0.20357100667033776,"4":0.19526692683174382},"confidence":0.011262912211026932}},"usage":{"input_tokens":204,"output_tokens":0}})json"
        )
    );
    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"state":"The meeting moved from Tuesday to Thursday.","questions":{"moved":{"type":"noul","instructions":"Did the meeting move?"}}})json"
        ),
        Json::parse(
            R"json({"answers":{"moved":{"type":"noul","noul":0.5104629979002061}},"usage":{"input_tokens":129,"output_tokens":0}})json"
        )
    );
}

TEST_F(ChorusCDecisionModelTest, Label_model_answers_several_questions_like_llama_server_in_turn_or_side_by_side) {
    for (const int64_t side_by_side : {1, 2}) {
        OptionsPtr options(chorus_options_new());
        ASSERT_EQ(chorus_options_set_int(options.get(), "max_concurrent_requests", side_by_side), CHORUS_OK);
        const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyPplx, options.get());
        expect_same_answers(
            answers_of(
                runtime.get(),
                R"json({"model":"ignored","state":[{"role":"user","content":"I love the new update but the app crashes on login."}],"questions":{"sentiment":{"type":"choice","instructions":"Overall sentiment","criteria":{"positive":null,"negative":null,"mixed":"Both praise and complaint"}},"bug":{"type":"noul","instructions":{"question":"Is a bug reported?"},"criteria":{"true":"A defect is described","false":"No defect"}},"severity":{"type":"score","instructions":"How severe is the reported problem?","criteria":["none","minor","major"]}}})json"
            ),
            Json::parse(
                R"json({"answers":{"sentiment":{"type":"choice","choice":"mixed","probabilities":{"positive":0.32453202377745105,"negative":0.3373978360745953,"mixed":0.3380701401479538},"confidence":0.007105210221930696},"bug":{"type":"noul","noul":0.5074161804210868},"severity":{"type":"score","score":1.009338157684636,"legend":{"0":"none","1":"minor","2":"major"},"probabilities":{"0":0.32593842656799804,"1":0.3387849891793678,"2":0.3352765842526341},"confidence":0.008177483769051697}},"usage":{"input_tokens":472,"output_tokens":0}})json"
            )
        );
    }
}

TEST_F(ChorusCDecisionModelTest, Label_model_shares_a_prefix_longer_than_a_micro_batch_and_answers_like_llama_server) {
    const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyPplx);
    expect_same_answers(
        answers_of(
            runtime.get(),
            R"json({"state":"Entry 1: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 2: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 3: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 4: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 5: the courier scanned the parcel at depot 4 and noted a dented corner. Entry 6: the courier scanned the parcel at depot 5 and noted a dented corner. Entry 7: the courier scanned the parcel at depot 6 and noted a dented corner. Entry 8: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 9: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 10: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 11: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 12: the courier scanned the parcel at depot 4 and noted a dented corner. Entry 13: the courier scanned the parcel at depot 5 and noted a dented corner. Entry 14: the courier scanned the parcel at depot 6 and noted a dented corner. Entry 15: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 16: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 17: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 18: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 19: the courier scanned the parcel at depot 4 and noted a dented corner. Entry 20: the courier scanned the parcel at depot 5 and noted a dented corner. Entry 21: the courier scanned the parcel at depot 6 and noted a dented corner. Entry 22: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 23: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 24: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 25: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 26: the courier scanned the parcel at depot 4 and noted a dented corner. Entry 27: the courier scanned the parcel at depot 5 and noted a dented corner. Entry 28: the courier scanned the parcel at depot 6 and noted a dented corner. Entry 29: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 30: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 31: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 32: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 33: the courier scanned the parcel at depot 4 and noted a dented corner. Entry 34: the courier scanned the parcel at depot 5 and noted a dented corner. Entry 35: the courier scanned the parcel at depot 6 and noted a dented corner. Entry 36: the courier scanned the parcel at depot 0 and noted a dented corner. Entry 37: the courier scanned the parcel at depot 1 and noted a dented corner. Entry 38: the courier scanned the parcel at depot 2 and noted a dented corner. Entry 39: the courier scanned the parcel at depot 3 and noted a dented corner. Entry 40: the courier scanned the parcel at depot 4 and noted a dented corner.","questions":{"damaged":{"type":"noul","instructions":"Was the parcel damaged?"},"action":{"type":"choice","instructions":"What should support do?","criteria":{"refund":"Return the money","replace":"Send a new item","wait":null}}}})json"
        ),
        Json::parse(
            R"json({"answers":{"damaged":{"type":"noul","noul":0.5020291624983396},"action":{"type":"choice","choice":"wait","probabilities":{"refund":0.3288944430466217,"replace":0.3326010661119811,"wait":0.3385044908413973},"confidence":0.0077567362620959415}},"usage":{"input_tokens":2784,"output_tokens":0}})json"
        ),
        kLongPromptTolerance
    );
}

TEST_F(ChorusCDecisionModelTest, Label_model_frees_finished_questions_before_the_next_side_by_side_group) {
    OptionsPtr options(chorus_options_new());
    ASSERT_EQ(chorus_options_set_int(options.get(), "max_concurrent_requests", 2), CHORUS_OK);
    ASSERT_EQ(chorus_options_set_int(options.get(), "context_size", 2048), CHORUS_OK);
    const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyPplx, options.get());
    std::string state;
    for (int entry = 1; entry <= 40; ++entry)
        state += std::string(entry > 1 ? " " : "") + "Entry " + std::to_string(entry) +
                 ": the courier scanned the parcel at depot " + std::to_string((entry - 1) % 7) + ".";
    const auto details = [](int words) {
        std::string text;
        for (int word = 0; word < words; ++word)
            text += std::string(word > 0 ? " " : "") + "detail" + std::to_string(word % 9);
        return text;
    };
    // The prompts share about 995 tokens and end in 25, 750 and 870 of their own: the first two fit
    // the context side by side, and the third fits only once the second has left it.
    Json body{{"state", state}, {"questions", Json::object()}};
    body["questions"]["damaged"] = {{"type", "noul"}, {"instructions", "Damaged?"}};
    body["questions"]["action"] = {
        {"type", "choice"},
        {"instructions", "What should support do about the parcel?"},
        {"criteria", {{"refund", details(120)}, {"replace", details(120)}}}
    };
    body["questions"]["owner"] = {
        {"type", "choice"},
        {"instructions", "Which team should own the follow-up?"},
        {"criteria", {{"courier", details(140)}, {"depot", details(140)}}}
    };

    expect_same_answers(
        answers_of(runtime.get(), body.dump()),
        Json::parse(
            R"json({"answers":{"damaged":{"type":"noul","noul":0.49602408189411},"action":{"type":"choice","choice":"refund","probabilities":{"refund":0.5015412188390733,"replace":0.4984587811609267},"confidence":0.0030824376781466434},"owner":{"type":"choice","choice":"courier","probabilities":{"courier":0.501790409647976,"depot":0.498209590352024},"confidence":0.003580819295952109}},"usage":{"input_tokens":4631,"output_tokens":0}})json"
        ),
        kLongPromptTolerance
    );
}

TEST_F(ChorusCDecisionModelTest, Decision_model_refuses_generation) {
    const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyClef);
    chorus_request* request = chorus_request_new();
    ASSERT_EQ(chorus_request_set_prompt(request, "Hello"), CHORUS_OK);
    chorus_submit_result submitted{};
    ASSERT_EQ(chorus_generate(runtime.get(), request, &submitted), CHORUS_OK);
    chorus_request_free(request);

    const auto error =
        submitted.error != CHORUS_OK ? submitted.error : next_terminal(runtime.get(), submitted.request_id).error;
    EXPECT_EQ(error, CHORUS_ERR_UNSUPPORTED_FEATURE);
}

TEST_F(ChorusCDecisionModelTest, Prompt_beyond_one_micro_batch_is_refused_naming_both_sizes) {
    OptionsPtr options(chorus_options_new());
    ASSERT_EQ(chorus_options_set_int(options.get(), "n_ubatch", 128), CHORUS_OK);
    const auto runtime = loaded(CHORUS_PROVIDER_LLAMA, kTinyClef, options.get());

    const auto outcome = decide(
        runtime.get(),
        R"json({"state":"The meeting moved from Tuesday to Thursday.","questions":{"moved":{"type":"noul","instructions":"Did the meeting move?"}}})json"
    );

    EXPECT_EQ(outcome.kind, CHORUS_EVENT_ERROR);
    EXPECT_EQ(outcome.error, CHORUS_ERR_INVALID_REQUEST);
    EXPECT_NE(outcome.text.find("228"), std::string::npos) << outcome.text;
    EXPECT_NE(outcome.text.find("128"), std::string::npos) << outcome.text;
}

TEST_F(ChorusCDecisionModelTest, Unsupported_decision_type_fails_to_load_naming_it) {
    const auto path = decision_type_renamed("laya");
    RuntimePtr runtime(chorus_runtime_new());

    const auto outcome = load(runtime.get(), CHORUS_PROVIDER_LLAMA, path.string().c_str(), nullptr);
    std::filesystem::remove(path);

    EXPECT_EQ(outcome.kind, CHORUS_EVENT_MODEL_LOAD_FAILED);
    EXPECT_EQ(outcome.error, CHORUS_ERR_UNSUPPORTED_FEATURE);
    EXPECT_NE(outcome.text.find("laya"), std::string::npos) << outcome.text;
}

} // namespace
