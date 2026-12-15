#include "command.hpp"
#include <exception>
#include <iostream>
#include <string_view>
#ifdef _WIN32
#include <string>
#include <vector>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

static int run_autotune_main(int argc, char **argv) {
    try {
        if (argc < 2) {
            const char *help_argv[] = {argv[0], "--help", nullptr};
            return qwenedge::autotune_command(2, const_cast<char **>(help_argv), 1);
        }
        const std::string_view first(argv[1]);
        if (first == "version" && argc == 2) {
            std::cout << "qwenedge-autotune 0.1.0 (硬件感知调优)\n";
            return 0;
        }
        return qwenedge::autotune_command(argc, argv, 1);
    } catch (const std::exception &e) {
        std::cerr << "硬件感知调优失败: " << e.what() << '\n';
        return 1;
    }
}

#ifdef _WIN32
int wmain(int argc, wchar_t **wide) {
    std::vector<std::string> args;
    args.reserve(argc);
    for (int i = 0; i < argc; ++i) {
        int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide[i], -1, nullptr, 0, nullptr, nullptr);
        if (n <= 0) return 2;
        auto &arg = args.emplace_back(n, '\0');
        if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide[i], -1, arg.data(), n, nullptr, nullptr))
            return 2;
        arg.pop_back();
    }
    std::vector<char *> argv;
    for (auto &arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    const auto previous_cp = GetConsoleOutputCP();
    if (previous_cp) SetConsoleOutputCP(CP_UTF8);
    const int result = run_autotune_main(argc, argv.data());
    if (previous_cp) SetConsoleOutputCP(previous_cp);
    return result;
}
#else
int main(int argc, char **argv) { return run_autotune_main(argc, argv); }
#endif
