"""End-to-end checks for Nitro parsing, IR generation, and object emission."""

from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

from nitro_python import CodegenError, compile_module, compile_source, verify_module
from nitro_python.Backend import default_target_triple
from nitro_python.project import build_project, create_project, load_project
from nitro_python.toolchains import load_toolchain, resolve_toolchain


class CompilerWorkflowTests(unittest.TestCase):
    def compile_entry(self, source: str):
        module = compile_source(source, module_name="smoke", entry_name="start")
        verify_module(module)
        return module

    def test_arithmetic_precedence_generates_verified_entry(self) -> None:
        module = self.compile_entry("entry start { i32 answer = 2 + 3 * 5; }")

        ir_text = str(module)
        self.assertIn('define void @"start"()', ir_text)
        self.assertIn("mul i32 3, 5", ir_text)
        self.assertIn("add i32 2", ir_text)

    def test_volatile_declaration_emits_volatile_store(self) -> None:
        module = self.compile_entry("entry start { volatile i32 value = 7; }")

        self.assertIn("store volatile i32 7", str(module))

    def test_library_mode_does_not_emit_entry_function(self) -> None:
        from nitro_python import compile_sources

        module = compile_sources(
            {"smoke": "entry start { i32 value = 1; }"},
            module_name="smoke_library",
            library_mode=True,
        )
        verify_module(module)

        self.assertNotIn('define void @"start"()', str(module))

    def test_native_object_emission_returns_bytes(self) -> None:
        module = self.compile_entry("entry start { i32 value = 4; }")

        object_code = compile_module(module)

        self.assertIsInstance(object_code, bytes)
        self.assertGreater(len(object_code), 0)

    def test_missing_entry_reports_available_entries(self) -> None:
        with self.assertRaisesRegex(CodegenError, "available entries: start"):
            compile_source("entry start { }", module_name="smoke", entry_name="missing")

    def test_target_toolchain_profiles_resolve(self) -> None:
        profile = resolve_toolchain("x86_64-pc-windows-msvc")

        self.assertEqual(profile.name, "windows-msvc")
        self.assertTrue(profile.supports("x86_64-pc-windows-msvc19.42.0"))
        self.assertIn("{target}", " ".join(profile.compile_args))

    def test_custom_toolchain_profile_loads_and_matches_target(self) -> None:
        profile_text = """[toolchain]
name = "test-profile"
targets = ["test-none-example"]
compiler = "test-compiler"
linker = "test-linker"
object_suffix = ".obj"
executable_suffix = ".exe"
compile_args = ["-target", "{target}", "{input}", "-o", "{object}"]
link_args = ["{object}", "-out:{output}", "-entry:{entry}"]
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test-profile.toml"
            path.write_text(profile_text, encoding="utf-8")

            profile = load_toolchain(path)
            selected = resolve_toolchain("test-none-example", selection=str(path))

        self.assertEqual(profile.name, "test-profile")
        self.assertEqual(selected.targets, ("test-none-example",))

    def test_project_build_uses_target_toolchain(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = create_project("toolchain-smoke", Path(directory))
            config = load_project(root)

            output = build_project(config)
            profile = resolve_toolchain(config.target or default_target_triple())

            self.assertTrue(output.is_file())
            object_path = root / ".build" / f"toolchain-smoke{profile.object_suffix}"
            self.assertTrue(object_path.is_file())


if __name__ == "__main__":
    unittest.main()
