<img width="156" height="180" alt="nitro-logo" src="https://github.com/user-attachments/assets/fccca453-6043-4932-8419-3e1862ae53a4" />

# Nitro

[![Python build](https://github.com/arshavirm/nitropy/actions/workflows/python-build.yml/badge.svg)](https://github.com/arshavirm/nitropy/actions/workflows/python-build.yml)
[![Upload Python Package](https://github.com/arshavirm/nitropy/actions/workflows/python-publish.yml/badge.svg)](https://github.com/arshavirm/nitropy/actions/workflows/python-publish.yml)

Nitro is a C-like programming language built around explicit types and direct control over data. This repository, **nitropy**, contains a Python implementation of the Nitro compiler using [llvmlite](https://llvmlite.readthedocs.io/). It is an approachable implementation of the language and its compiler pipeline; more performance-focused implementations may follow.

Learn more about the language at **[nitro.arshavirm.com](https://nitro.arshavirm.com)**.

## What it supports

The compiler currently handles core Nitro programs, including:

- Integer, floating-point, boolean, character, string, and null values.
- Fixed-width signed and unsigned integers, `f32`, `f64`, `bool`, `void`, `isize`, and `usize` types.
- Typed variables, arrays, pointers, pointer dereferencing, and address-of expressions.
- Typed functions, function pointers, calls, and return values.
- Generic functions, structs, and unions with concrete variants specialized on use.
- File modules, nested modules, private-by-default symbols, exports, and imports.
- `expose` and `foreign` declarations for stable external variable and function symbols.
- `const`, `volatile`, `once`, and explicit memory alignment on variables, plus `inline` function optimization requests.
- Arithmetic, comparison, logical, and bit-shift operators.
- `if`, `else if`, and `else` branching; ordered `match`/`case` selection with fallback branches; `while`, `loop`, and scoped nested blocks.
- `break` and `continue` control flow inside loops.
- Equal-size reinterpret casts, including pointer and array types.
- Inline assembly blocks with LLVM operand constraints and templates.
- Compile-time values (`$size`, `$module`, `$target`, `$include`, `$env`) and conditional definitions, warnings, and errors.
- Custom arithmetic directives for user-defined types.
- Single-line (`//`) and multiline (`/* ... */`) comments.
- Named `entry` blocks, selected by the compiler when compiling a program.
- LLVM IR output and native object-file generation.

Nitro is actively evolving. The Python implementation supports project builds, target toolchains, pre/post-build scripts, library packages, and cached incremental rebuilds alongside direct LLVM IR and object-file compilation.

## Requirements

- Python 3.10 or newer
- `llvmlite` and `colorama` (installed automatically with Nitro)

## Install

Install the published package from PyPI:

```console
python -m pip install nitro-python
```

To install directly from the source repository instead:

```console
git clone https://github.com/arshavirm/nitropy.git
cd nitropy
python -m pip install .
```

For development, install the source in editable mode:

```console
python -m pip install -e .
```

## Quick start

Create a file named `hello.nitro`:

```nitro
entry hello {
    i32 answer = 6 * 7;
}
```

Compile the selected entry to LLVM IR:

```console
nitro --entry hello hello.nitro
```

The compiler prints the generated LLVM IR to the terminal. To emit a native object file instead:

```console
nitro --entry hello --emit-object hello.nitro
```

This writes `hello.o` next to the source file. The compiler emits the object file; linking it into an executable is a separate step.

## Python API

The package offers one-shot helpers and a reusable `Compiler` facade. Use the facade to apply the same target and compile-time environment to several inputs:

```python
from nitro_python import Compiler, CompilerOptions

compiler = Compiler(CompilerOptions(
    module_name="app",
    target_triple="x86_64-pc-linux-gnu",
    env={"BUILD_NUMBER": ("u32", "17")},
))
module = compiler.compile_source(
    'entry start { u32 build = $env("BUILD_NUMBER"); }',
    entry_name="start",
)
compiler.verify(module)
object_bytes = compiler.emit_object(module, optimization=2)
```

For direct access to individual stages, the package also exposes the existing one-shot helpers:

```python
from nitro_python import compile_source, compile_module, verify_module

module = compile_source(
    "entry hello { i32 answer = 6 * 7; }",
    module_name="hello.nitro",
    entry_name="hello",
)
verify_module(module)
object_bytes = compile_module(module, optimization=2)
```

Use `compile_sources()` for a mapping of module names to source text, or `compile_programs()` when the source files have already been parsed. `compile_module()` accepts an optional LLVM target triple and optimization level from 0 through 3.

## Project builds

Create a Nitro project with a `nitro_build` TOML configuration, a `src/` source tree, and a `.build/` output directory:

```console
nitro new hello-nitro
cd hello-nitro
nitro build
```

`nitro build` selects a target-specific toolchain profile and links the configured entry point. See available profiles with `nitro toolchain list`; choose one with `nitro build --toolchain NAME`, or override the target with `--target TRIPLE`. Custom TOML profiles can live in a project `toolchains/` directory or the user's Nitro toolchain directory, so project manifests do not need compiler or linker recipes. Remove generated files with `nitro clean`, and run named commands from the project's `[commands]` table with `nitro run NAME`. The project schema and toolchain profile format are documented in the [project system guide](https://nitro.arshavirm.com/project-system/).

Bundled profiles cover GNU and musl Linux (including ARM, RISC-V, and Android
targets), macOS, GNU and MSVC Windows, bare-metal ARM, WASI/WebAssembly,
FreeBSD, NetBSD, OpenBSD, DragonFly BSD, Solaris, and Haiku. Profiles provide
the LLVM compiler and linker command templates; platform SDKs and runtime
libraries still need to be installed separately when a target requires them.

## CMake integration

The Python package installs a CMake package configuration. Add the directory
reported by `nitro cmake-dir` to `CMAKE_PREFIX_PATH`, then use `find_package`:

```cmake
find_package(Nitro CONFIG REQUIRED)

nitro_add_library(nitro_core
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/core.nitro)
target_link_libraries(my_c_app PRIVATE nitro_core)
```

`nitro_add_library` emits a static library object that can be linked with C or
C++ targets. To build a standalone Nitro entry point, use
`nitro_add_executable(app ENTRY main SOURCES src/main.nitro)`. Pass
`TARGET_TRIPLE` when the CMake toolchain target differs from the host target.
For an existing Nitro project, pass its directory with `PROJECT` (or
`PROJECT_DIR`) and CMake will invoke `nitro build` using that project's
`nitro_build` manifest:

```cmake
nitro_add_executable(app PROJECT ${CMAKE_CURRENT_SOURCE_DIR}/nitro_app)
```

## Command-line options

```text
nitro [OPTIONS] SOURCE [SOURCE ...]
```

| Option | Description |
| --- | --- |
| `--entry NAME` | Select the named `entry` block to compile. Required when any loaded module declares entries. |
| `-c`, `--emit-object` | Write one native object file (`.o`) for the compiled module set instead of printing LLVM IR. |
| `-o FILE`, `--output FILE` | Set the native object output path with `-c`, or write LLVM IR to the specified file without `-c`; also sets the LLVM module name from the output file stem. |
| `-O0` through `-O3`, `-O` | Set optimization level. `-O` is equivalent to `-O2`; the default is `-O0`. |
| `--opt-level LEVEL` | Set optimization level from 0 through 3. |
| `--target TRIPLE` | Choose the LLVM target triple used for native object generation. |
| `--env NAME=TYPE:VALUE` | Set a typed value for `$env`; may be repeated. |
| `-l`, `--library` | Compile in library mode, ignoring all declared entry blocks. |
| `--color auto\|always\|never` | Control colored status and error messages. The default is `auto`. |
| `-v`, `--verbose` | Show compilation progress. |
| `-q`, `--quiet` | Suppress successful output and show errors only. |
| `--version` | Print the compiler version. |
| `-h`, `--help` | Show all available options. |

Examples:

```console
nitro --help
nitro --version
nitro --entry hello --verbose hello.nitro
nitro -c -O2 --target x86_64-pc-cygwin --entry hello -o hello.o hello.nitro
nitro -c -O3 -l -o libhello.o hello.nitro
```

Compiler errors are written to standard error. Lexer and parser diagnostics include the source file, line, and column; code generation diagnostics include the affected module or symbol when available.

Each `entry` is a named, no-return program entry point. Since Nitro has no required C library `main`, choose the entry to compile with `--entry NAME`. Entry blocks are not callable from Nitro code.

## Modules

Each `.nitro` file is a module named after its file stem. Module names must begin with an ASCII letter or `_` and may then contain ASCII letters, digits, and `_`. Declarations are private to their module unless marked with `export`.

For example, `test1.nitro` can expose a value:

```nitro
f32 pi_private = 3.14;
export f32 pi_public = 3.14;
```

Another source file can import the module or a specific exported member:

```nitro
import test1;
import test1.pi_public;

entry app {
    f32 a = test1.pi_public;
    f32 b = pi_public;
}
```

Compiling `test2.nitro` automatically finds `test1.nitro` beside it and includes the imported module in the output:

```console
nitro --entry app test2.nitro
```

Nested modules use the same dotted member syntax, such as `Mylib.A.y`. Export nested modules with `export module Name { ... }` when other file modules need to access them. Nitro mangles module and member symbols as needed; entry point names remain unmangled for linking.

## License

Nitro is distributed under the MIT License. See [LICENSE](LICENSE) for details.
