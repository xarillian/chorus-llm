#include "chorus_c/chorus_c.h"
#include "gtest_utils.hpp"
#include "process_test.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

namespace {

using Json = nlohmann::ordered_json;
using Lines = std::vector<std::string>;

constexpr const char* kTinyClef = "tests/models/tiny-clef-for-testing-Q4_0.gguf";
constexpr const char* kTinyPplx = "tests/models/tiny-pplx-decider-v1-27b-for-testing-Q4_0.gguf";

const std::string kChoice =
    R"json({"state":"The customer says the package arrived crushed and asks for their money back.","questions":{"intent":{"type":"choice","instructions":"What does the customer want?","criteria":{"replacement":"Send a new item","refund":"Return the money","apology":null}}}})json";
const std::string kScore =
    R"json({"model":"ignored","state":{"ticket":{"priority":"high","body":"Server is down for every user"}},"questions":{"urgency":{"type":"score","instructions":"How urgent is this ticket?","criteria":["Not urgent","Urgent","Outage"]}}})json";
const std::string kNoul =
    R"json({"state":"The meeting moved from Tuesday to Thursday.","questions":{"moved":{"type":"noul","instructions":"Did the meeting move?"}}})json";

struct Run {
    int exit_code = -1;
    Lines stdout_lines;
    std::string stderr_text;
};

std::string in_double_quotes(const std::string& text) {
    return "\"" + text + "\"";
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

Lines lines_of(const std::string& text) {
    Lines lines;
    std::istringstream stream(text);
    for (std::string line; std::getline(stream, line);)
        lines.push_back(line);
    return lines;
}

int exit_code_of(int status) {
#if defined(_WIN32)
    return status;
#else
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

Run run_chorus_decide(const Lines& arguments, const Lines& input) {
    const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto scratch = std::filesystem::temp_directory_path() / ("chorus-decide-" + std::string(test->name()));
    std::filesystem::create_directories(scratch);
    {
        std::ofstream stdin_file(scratch / "stdin.jsonl", std::ios::binary);
        for (const auto& line : input)
            stdin_file << line << '\n';
    }

    auto executable = std::filesystem::path(process_test_executable_path()).parent_path() / "chorus-decide-test";
#if defined(_WIN32)
    executable += ".exe";
#endif
    std::string command = in_double_quotes(executable.string());
    for (const auto& argument : arguments)
        command += " " + in_double_quotes(argument);
    command += " < " + in_double_quotes((scratch / "stdin.jsonl").string());
    command += " > " + in_double_quotes((scratch / "stdout.jsonl").string());
    command += " 2> " + in_double_quotes((scratch / "stderr.txt").string());
#if defined(_WIN32)
    // cmd.exe strips the outer pair of quotes from a command that starts with one.
    command = in_double_quotes(command);
#endif

    Run run;
    // NOLINTNEXTLINE(bugprone-command-processor): the shell only redirects files this test owns.
    run.exit_code = exit_code_of(std::system(command.c_str()));
    run.stdout_lines = lines_of(read_file(scratch / "stdout.jsonl"));
    run.stderr_text = read_file(scratch / "stderr.txt");
    std::filesystem::remove_all(scratch);
    return run;
}

struct RuntimeDeleter {
    void operator()(chorus_runtime* runtime) const { chorus_runtime_free(runtime); }
};
using RuntimePtr = std::unique_ptr<chorus_runtime, RuntimeDeleter>;

std::string next_terminal_text(chorus_runtime* runtime, int64_t id) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline) {
        size_t count = 0;
        const auto* events = chorus_poll(runtime, &count);
        for (size_t i = 0; i < count; ++i)
            if ((events[i].request_id == id || events[i].load_id == id) &&
                events[i].kind != CHORUS_EVENT_MODEL_LOAD_PROGRESS)
                return events[i].text ? events[i].text : "";
        chorus_wait(runtime, 100'000);
    }
    ADD_FAILURE() << "no terminal event for " << id;
    return "";
}

/// What one runtime in this process answers through the C ABI, one request at a time.
Lines c_abi_answers(const char* model, const Lines& requests) {
    RuntimePtr runtime(chorus_runtime_new());
    chorus_load_result loaded{};
    EXPECT_EQ(chorus_load(runtime.get(), CHORUS_PROVIDER_LLAMA, model, nullptr, CHORUS_LOG_OFF, &loaded), CHORUS_OK);
    next_terminal_text(runtime.get(), loaded.load_id);

    Lines answers;
    for (const auto& body : requests) {
        const chorus_decision_request request{body.c_str(), 0, CHORUS_EXECUTION_SHARED};
        chorus_submit_result submitted{};
        EXPECT_EQ(chorus_decide(runtime.get(), &request, &submitted), CHORUS_OK);
        answers.push_back(next_terminal_text(runtime.get(), submitted.request_id));
    }
    return answers;
}

Json error_of(const std::string& line) {
    const auto parsed = Json::parse(line);
    EXPECT_TRUE(parsed.contains("error")) << line;
    return parsed.value("error", Json::object());
}

TEST(ChorusDecide, A_missing_model_exits_with_failure_naming_it_and_writes_nothing_to_stdout) {
    const auto run = run_chorus_decide({"tests/models/no-such-model.gguf"}, {kNoul});

    EXPECT_NE(run.exit_code, 0);
    EXPECT_TRUE(run.stdout_lines.empty());
    EXPECT_NE(run.stderr_text.find("no-such-model.gguf"), std::string::npos) << run.stderr_text;
}

class ChorusDecideModelTest : public ChorusModelTest {};

TEST_F(ChorusDecideModelTest, Each_request_line_gets_the_C_ABI_answer_in_input_order) {
    const Lines requests = {kChoice, kScore, kNoul, kChoice};
    for (const char* model : {kTinyClef, kTinyPplx}) {
        const auto run = run_chorus_decide({model}, requests);

        EXPECT_EQ(run.exit_code, 0) << model << ": " << run.stderr_text;
        EXPECT_EQ(run.stdout_lines, c_abi_answers(model, requests)) << model;
        EXPECT_EQ(run.stderr_text, "") << model;
    }
}

TEST_F(ChorusDecideModelTest, A_malformed_line_gets_an_error_line_and_the_next_request_still_answers) {
    const auto run = run_chorus_decide({kTinyClef}, {kChoice, "not json", R"json({"state":"s"})json", kNoul});

    EXPECT_EQ(run.exit_code, 0) << run.stderr_text;
    ASSERT_EQ(run.stdout_lines.size(), 4U);
    const auto answers = c_abi_answers(kTinyClef, {kChoice, kNoul});
    EXPECT_EQ(run.stdout_lines[0], answers[0]);
    EXPECT_EQ(error_of(run.stdout_lines[1]).value("code", ""), "InvalidRequest");
    EXPECT_EQ(error_of(run.stdout_lines[2]).value("code", ""), "InvalidRequest");
    EXPECT_EQ(run.stdout_lines[3], answers[1]);
}

TEST_F(ChorusDecideModelTest, A_prompt_beyond_the_context_size_fails_as_its_own_error_line) {
    const auto run = run_chorus_decide({"--context-size", "128", kTinyClef}, {kNoul, kNoul});

    EXPECT_EQ(run.exit_code, 0) << run.stderr_text;
    ASSERT_EQ(run.stdout_lines.size(), 2U);
    for (const auto& line : run.stdout_lines) {
        const auto error = error_of(line);
        EXPECT_EQ(error.value("code", ""), "InvalidRequest");
        EXPECT_NE(error.value("message", "").find("128"), std::string::npos) << line;
    }
}

TEST_F(ChorusDecideModelTest, A_prompt_past_the_default_limit_answers_once_the_context_size_holds_it) {
    std::string long_state;
    for (int i = 0; i < 300; ++i)
        long_state += "The courier left the parcel at the side door again. ";
    const std::string request = Json{
        {"state", long_state},
        {"questions", {{"moved", {{"type", "noul"}, {"instructions", "Was the parcel delivered?"}}}}}
    }.dump();

    const auto at_default = run_chorus_decide({kTinyPplx}, {request});
    const auto widened = run_chorus_decide({"--context-size", "8192", kTinyPplx}, {request});

    ASSERT_EQ(at_default.stdout_lines.size(), 1U);
    EXPECT_NE(error_of(at_default.stdout_lines[0]).value("message", "").find("4096"), std::string::npos)
        << at_default.stdout_lines[0];
    ASSERT_EQ(widened.stdout_lines.size(), 1U);
    const auto answer = Json::parse(widened.stdout_lines[0]);
    ASSERT_TRUE(answer.contains("answers")) << widened.stdout_lines[0];
    EXPECT_GT(answer["usage"].value("input_tokens", 0), 4096) << widened.stdout_lines[0];
}

} // namespace
