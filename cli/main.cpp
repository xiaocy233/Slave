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

static int run(int argc, char **argv) {
    try {
        if (argc >= 2) {
            const std::string_view command(argv[1]);
            if (command == "generate" || command == "inspect")
                return slave::gguf_command(argc, argv);
            if (command == "autotune" || command == "tune" || command == "硬件感知调优")
                return slave::autotune_command(argc, argv, 2);
            if (command == "version" && argc == 2) {
                std::cout << "slave 0.1.0 native single-sequence inference\n";
                return 0;
            }
        }
        std::cerr << "Usage: slave-cli version | inspect MODEL | autotune --model MODEL [--output FILE.json] | generate --model MODEL --prompt TEXT [--draft FILE]\n";
        return 2;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

#ifdef _WIN32
int wmain(int argc, wchar_t ** wide) {
    std::vector<std::string> args;
    args.reserve(argc);
    for (int i = 0; i < argc; ++i) {
        int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide[i], -1, nullptr, 0, nullptr, nullptr);
        if (n <= 0) return 2;
        auto & arg = args.emplace_back(n, '\0');
        if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide[i], -1, arg.data(), n, nullptr, nullptr)) return 2;
        arg.pop_back();
    }
    std::vector<char *> argv;
    for (auto & arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    const auto previous_cp = GetConsoleOutputCP();
    if (previous_cp) SetConsoleOutputCP(CP_UTF8);
    const int result = run(argc, argv.data());
    if (previous_cp) SetConsoleOutputCP(previous_cp);
    return result;
}
#else
int main(int argc, char ** argv) { return run(argc, argv); }
#endif
