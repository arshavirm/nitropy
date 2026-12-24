# Nitro

Nitro is a C-like programming language built around explicit types and direct control over data. This repository, **nitropy**, contains a Python implementation of the Nitro compiler using [llvmlite](https://llvmlite.readthedocs.io/). It is an approachable implementation of the language and its compiler pipeline; more performance-focused implementations may follow.

Learn more about the language at **[nitro.arshavirm.com](https://nitro.arshavirm.com)**.

## What it supports

The compiler currently handles core Nitro programs, including:

- Integer, floating-point, boolean, character, string, and null values.
- Fixed-width signed and unsigned integers, `f32`, `f64`, `bool`, `void`, `isize`, and `usize` types.
- Typed variables, arrays, pointers, pointer dereferencing, and address-of expressions.
- `const`, `volatile`, and explicit memory alignment on variables.
- Arithmetic, comparison, logical, and bit-shift operators.
- Equal-size reinterpret casts, including pointer and array types.
- Single-line (`//`) and multiline (`/* ... */`) comments.
- Named `entry` blocks, selected by the compiler when compiling a program.
- LLVM IR output and native object-file generation.

Nitro is actively evolving. The compiler currently focuses on the language features above and does not link object files into standalone executables.

## Requirements

- Python 3.10 or newer
- `llvmlite` (installed automatically with Nitro)

## Install from the repository

Clone the implementation and install it with pip:

```console
git clone https://github.com/arshavirm/nitropy.git
cd nitropy
python -m pip install .
```

For development, use an editable install:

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

## Command-line options

```text
nitro [OPTIONS] SOURCE [SOURCE ...]
```

| Option | Description |
| --- | --- |
| `--entry NAME` | Select the named `entry` block to compile. Required when the source declares entries. |
| `-c`, `--emit-object` | Write a native object file (`.o`) for each source instead of printing LLVM IR. |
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
nitro --entry hello --color never --emit-object hello.nitro
```

Each `entry` is a named, no-return program entry point. Since Nitro has no required C library `main`, choose the entry to compile with `--entry NAME`. Entry blocks are not callable from Nitro code.

## License

Nitro is distributed under the MIT License. See [LICENSE](LICENSE) for details.
