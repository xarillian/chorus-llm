#include "chorus_c/chorus_c.h"

#include <nlohmann/json.hpp>

#include <charconv>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

namespace {

constexpr std::string_view kUsage = R"(usage: chorus-decide [--context-size N] [--verbose] <model.gguf>

Loads a System One decision model once, then answers JSON Lines from stdin.
Each input line is one request body: {"state": ..., "questions": {...}}.
Each input line gets exactly one stdout line, in input order:
  {"answers": {...}, "usage": {...}}            the request was answered
  {"error": {"code": "...", "message": "..."}}  the request was rejected or failed
At end of input it exits 0. A model that fails to load exits 1 with the reason on stderr.

options:
  --context-size N  context window in tokens; longer prompts fail (default 4096)
  --verbose         write runtime logs to stderr
  -h, --help        show this text
)";

enum ExitCode : int { Success = 0, LoadFailed = 1, UsageError = 2 };

// Logs never wake a wait, so verbose logs still reach stderr while a long request runs.
constexpr uint64_t kWaitMicroseconds = 1'000'000;

struct Invocation {
    std::string model_path;
    std::optional<int64_t> context_size;
    bool verbose = false;
};

struct RuntimeDeleter {
    void operator()(chorus_runtime* runtime) const { chorus_runtime_free(runtime); }
};
struct OptionsDeleter {
    void operator()(chorus_options* options) const { chorus_options_free(options); }
};
using RuntimePtr = std::unique_ptr<chorus_runtime, RuntimeDeleter>;
using OptionsPtr = std::unique_ptr<chorus_options, OptionsDeleter>;

/// A polled event copied out of runtime storage, which the next poll reuses.
struct Outcome {
    chorus_event_kind kind;
    chorus_error error;
    std::string text;
};

ExitCode usage_error(std::string_view problem) {
    std::cerr << "chorus-decide: " << problem << "\n\n" << kUsage;
    return UsageError;
}

std::optional<int64_t> parse_integer(std::string_view text) {
    int64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || end != text.data() + text.size())
        return std::nullopt;
    return value;
}

std::variant<Invocation, ExitCode> read_invocation(int argc, char** argv) {
    Invocation invocation;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument = argv[i];
        if (argument == "-h" || argument == "--help") {
            std::cout << kUsage;
            return Success;
        }
        if (argument == "--verbose") {
            invocation.verbose = true;
        } else if (argument == "--context-size") {
            if (++i == argc)
                return usage_error("--context-size needs a value");
            invocation.context_size = parse_integer(argv[i]);
            if (!invocation.context_size)
                return usage_error("--context-size must be an integer");
        } else if (argument.starts_with("-") || !invocation.model_path.empty()) {
            return usage_error("unexpected argument '" + std::string(argument) + "'");
        } else {
            invocation.model_path = argument;
        }
    }
    if (invocation.model_path.empty())
        return usage_error("a model path is required");
    return invocation;
}

const char* log_level_name(chorus_log_level level) {
    switch (level) {
    case CHORUS_LOG_DEBUG:
        return "debug";
    case CHORUS_LOG_INFO:
        return "info";
    case CHORUS_LOG_WARN:
        return "warn";
    case CHORUS_LOG_ERROR:
        return "error";
    case CHORUS_LOG_FATAL:
        return "fatal";
    case CHORUS_LOG_OFF:
        break;
    }
    return "log";
}

void forward_logs(chorus_runtime* runtime) {
    size_t count = 0;
    const chorus_log_record* records = chorus_poll_logs(runtime, &count);
    for (size_t i = 0; i < count; ++i)
        std::cerr << "chorus-decide: " << log_level_name(records[i].level) << ": " << records[i].message << '\n';
}

template <typename Matches> Outcome await_event(chorus_runtime* runtime, Matches matches) {
    while (true) {
        forward_logs(runtime);
        size_t count = 0;
        const chorus_event* events = chorus_poll(runtime, &count);
        for (size_t i = 0; i < count; ++i)
            if (matches(events[i]))
                return {events[i].kind, events[i].error, events[i].text ? events[i].text : ""};
        chorus_wait(runtime, kWaitMicroseconds);
    }
}

std::string message_or_empty(const char* message) {
    return message ? message : "";
}

/*
 * Loads the model and waits until it can answer.
 *
 * Returns:
 *  - `std::nullopt`: the model is loaded.
 *  - `std::string`: why the model could not be loaded.
 */
std::optional<std::string> load_model(chorus_runtime* runtime, const Invocation& invocation) {
    const OptionsPtr options(chorus_options_new());
    if (!options)
        return "out of memory";
    if (invocation.context_size)
        chorus_options_set_int(options.get(), "context_size", *invocation.context_size);

    const chorus_log_level log_level = invocation.verbose ? CHORUS_LOG_INFO : CHORUS_LOG_OFF;
    const char* path = invocation.model_path.c_str();
    chorus_load_result admitted{};
    if (chorus_load(runtime, CHORUS_PROVIDER_LLAMA, path, options.get(), log_level, &admitted) != CHORUS_OK)
        return message_or_empty(chorus_last_error_message(runtime));
    if (admitted.error != CHORUS_OK)
        return message_or_empty(admitted.message);

    const auto loaded = await_event(runtime, [id = admitted.load_id](const chorus_event& event) {
        return event.load_id == id &&
               (event.kind == CHORUS_EVENT_MODEL_LOADED || event.kind == CHORUS_EVENT_MODEL_LOAD_FAILED);
    });
    if (loaded.kind == CHORUS_EVENT_MODEL_LOADED)
        return std::nullopt;
    return loaded.text;
}

std::string error_line(chorus_error error, const std::string& message) {
    const nlohmann::ordered_json line = {{"error", {{"code", chorus_error_name(error)}, {"message", message}}}};
    // Messages may quote the caller's bytes, which need not be valid UTF-8.
    return line.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
}

std::string answer(chorus_runtime* runtime, const std::string& body) {
    const chorus_decision_request request{body.c_str(), 0, CHORUS_EXECUTION_SHARED};
    chorus_submit_result submitted{};
    if (const chorus_error error = chorus_decide(runtime, &request, &submitted); error != CHORUS_OK)
        return error_line(error, message_or_empty(chorus_last_error_message(runtime)));
    if (submitted.error != CHORUS_OK)
        return error_line(submitted.error, message_or_empty(submitted.message));

    const auto outcome = await_event(runtime, [id = submitted.request_id](const chorus_event& event) {
        return event.request_id == id && (event.kind == CHORUS_EVENT_DECISION || event.kind == CHORUS_EVENT_ERROR);
    });
    if (outcome.kind == CHORUS_EVENT_DECISION)
        return outcome.text;
    return error_line(outcome.error, outcome.text);
}

// JSON Lines end in a bare newline on every platform, but Windows text mode would write \r\n.
void write_bare_newlines() {
#if defined(_WIN32)
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

void answer_each_line(chorus_runtime* runtime) {
    std::string body;
    while (std::getline(std::cin, body))
        std::cout << answer(runtime, body) << '\n' << std::flush;
}

} // namespace

int main(int argc, char** argv) {
    const auto read = read_invocation(argc, argv);
    if (const auto* exit_code = std::get_if<ExitCode>(&read))
        return *exit_code;
    const auto& invocation = std::get<Invocation>(read);

    const RuntimePtr runtime(chorus_runtime_new());
    if (!runtime) {
        std::cerr << "chorus-decide: out of memory\n";
        return LoadFailed;
    }
    if (const auto failure = load_model(runtime.get(), invocation)) {
        std::cerr << "chorus-decide: " << invocation.model_path << ": " << *failure << '\n';
        return LoadFailed;
    }
    write_bare_newlines();
    answer_each_line(runtime.get());
    return Success;
}
