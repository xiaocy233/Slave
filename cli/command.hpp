#pragma once

namespace slave {
int gguf_command(int argc, char **argv);
int autotune_command(int argc, char **argv, int first_arg = 2);
}
