"""End-to-end checks for Nitro parsing, IR generation, and object emission."""

from __future__ import annotations

import unittest
import tempfile
import json
import sys
import hashlib
import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from nitro_python import CodegenError, compile_module, compile_source, verify_module
from nitro_python.Backend import default_target_triple
from nitro_python.project import (
    ProjectError,
    build_project,
    create_project,
    load_project,
)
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

    def test_generic_variant_called_from_function_is_emitted(self) -> None:
        module = self.compile_entry(
            "func<A> A identity(A value) { return value; }\n"
            "func i32 invoke(i32 value) { return identity<i32>(value); }\n"
            "entry start { i32 result = invoke(4); }"
        )

        ir_text = str(module)
        self.assertIn("call i32", ir_text)
        self.assertEqual(ir_text.count("define internal i32"), 2)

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

    def _mock_toolchain_project(self, parent: Path, name: str = "cached-build"):
        root = create_project(name, parent)
        log = root / "toolchain.log"
        driver = root / "mock_tool.py"
        driver.write_text(
            "import pathlib, sys\n"
            "stage, source, output = sys.argv[1:4]\n"
            "log = sys.argv[-1]\n"
            "pathlib.Path(log).open('a', encoding='utf-8').write(stage + '\\n')\n"
            "pathlib.Path(output).write_bytes(pathlib.Path(source).read_bytes() if stage == 'compile' else b'executable')\n",
            encoding="utf-8",
        )
        profile = root / "toolchains" / "test-profile.toml"
        profile.parent.mkdir()
        profile.write_text(
            "[toolchain]\n"
            'name = "test-profile"\n'
            'targets = ["nitro-test-target"]\n'
            f"compiler = {json.dumps(sys.executable)}\n"
            f"linker = {json.dumps(sys.executable)}\n"
            'object_suffix = ".obj"\n'
            'executable_suffix = ".exe"\n'
            f'compile_args = [{json.dumps(str(driver))}, "compile", "{{input}}", "{{object}}", {json.dumps(str(log))}]\n'
            f'link_args = [{json.dumps(str(driver))}, "link", "{{object}}", "{{output}}", {json.dumps(str(log))}]\n',
            encoding="utf-8",
        )
        config_path = root / "nitro_build"
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                '# target = "x86_64-pc-windows-msvc"',
                'target = "nitro-test-target"',
            ),
            encoding="utf-8",
        )
        return root, log, profile

    def test_project_incremental_cache_skips_compile_and_link(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, log, _ = self._mock_toolchain_project(Path(directory))
            config = load_project(root)

            first = build_project(config)
            second = build_project(config)

            self.assertEqual(first, second)
            self.assertEqual(
                log.read_text(encoding="utf-8").splitlines(), ["compile", "link"]
            )

    def test_project_parallel_source_hashing_preserves_incremental_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, log, _ = self._mock_toolchain_project(
                Path(directory), "parallel-hash-cache"
            )
            for index in range(8):
                (root / "src" / f"extra_{index}.nitro").write_text(
                    f"i32 value_{index} = {index};\n", encoding="utf-8"
                )

            config = load_project(root)
            first = build_project(config)
            second = build_project(config)

            self.assertEqual(first, second)
            self.assertEqual(
                log.read_text(encoding="utf-8").splitlines(), ["compile", "link"]
            )

    def test_source_change_recompiles_and_relinks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, log, _ = self._mock_toolchain_project(Path(directory))
            config = load_project(root)
            build_project(config)
            source = root / "src" / "main.nitro"
            source.write_text("entry main { i32 answer = 9; }\n", encoding="utf-8")

            build_project(config)

            self.assertEqual(
                log.read_text(encoding="utf-8").splitlines(),
                ["compile", "link", "compile", "link"],
            )

    def test_link_configuration_change_only_relinks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, log, profile = self._mock_toolchain_project(Path(directory))
            config = load_project(root)
            build_project(config)
            profile.write_text(
                profile.read_text(encoding="utf-8").replace(
                    '"{output}"', '"{output}", "changed-link-option"'
                ),
                encoding="utf-8",
            )

            build_project(config)

            self.assertEqual(
                log.read_text(encoding="utf-8").splitlines(),
                ["compile", "link", "link"],
            )

    def test_local_library_package_is_found_by_import(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root = create_project("consumer", workspace)
            package = create_project("mathlib", workspace)
            package_config = package / "nitro_build"
            package_config.write_text(
                package_config.read_text(encoding="utf-8").replace(
                    "library = false", "library = true"
                ),
                encoding="utf-8",
            )
            (package / "src" / "mathlib.nitro").write_text(
                "export func i32 twice(i32 value) { return value * 2; }\n",
                encoding="utf-8",
            )
            (root / "src" / "main.nitro").write_text(
                "import mathlib;\nentry main { i32 answer = mathlib.twice(3); }\n",
                encoding="utf-8",
            )
            manifest = root / "nitro_build"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    "packages = {}",
                    f'packages = {{ mathlib = {{ path = "../mathlib" }} }}',
                ),
                encoding="utf-8",
            )

            output = build_project(load_project(root))

            self.assertTrue(output.is_file())
            self.assertFalse((root / "src" / "mathlib").exists())

    def test_url_library_package_downloads_to_build_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive_buffer = io.BytesIO()
            package_manifest = (
                '[project]\nname = "remote-math"\nsource_dir = "src"\n'
                "[options]\nlibrary = true\noptimization = 0\n"
                "[dependencies]\nsubprojects = []\npackages = []\n"
            ).encode("utf-8")
            package_source = (
                "export func i32 twice(i32 value) { return value * 2; }\n"
            ).encode("utf-8")
            with zipfile.ZipFile(archive_buffer, "w") as archive:
                archive.writestr("remote-math/nitro_build", package_manifest)
                archive.writestr("remote-math/src/mathlib.nitro", package_source)
            archive_bytes = archive_buffer.getvalue()

            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(archive_bytes)))
                    self.end_headers()
                    self.wfile.write(archive_bytes)

                def log_message(self, *args):
                    pass

            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(server_thread.join, 2)
            self.addCleanup(server.shutdown)

            root, _, _ = self._mock_toolchain_project(
                Path(directory), "remote-consumer"
            )
            (root / "src" / "main.nitro").write_text(
                "import mathlib;\nentry main { i32 answer = mathlib.twice(3); }\n",
                encoding="utf-8",
            )
            url = f"http://127.0.0.1:{server.server_address[1]}/remote-math.zip"
            manifest = root / "nitro_build"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    "packages = {}",
                    "packages = { remote_math = { url = "
                    + json.dumps(url)
                    + ", sha256 = "
                    + json.dumps(hashlib.sha256(archive_bytes).hexdigest())
                    + " } }",
                ),
                encoding="utf-8",
            )

            output = build_project(load_project(root))

            self.assertTrue(output.is_file())
            cached_manifests = tuple(
                (root / ".build" / "packages").rglob("nitro_build")
            )
            self.assertEqual(len(cached_manifests), 1)
            self.assertFalse((root / "src" / "mathlib.nitro").exists())

    def test_changed_imported_package_module_rebuilds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root, log, _ = self._mock_toolchain_project(workspace, "package-consumer")
            package = create_project("package-lib", workspace)
            package_config = package / "nitro_build"
            package_config.write_text(
                package_config.read_text(encoding="utf-8").replace(
                    "library = false", "library = true"
                ),
                encoding="utf-8",
            )
            package_source = package / "src" / "mathlib.nitro"
            package_source.write_text(
                "export func i32 answer() { return 41; }\n", encoding="utf-8"
            )
            unused_package_source = package / "src" / "unused.nitro"
            unused_package_source.write_text("i32 unused = 0;\n", encoding="utf-8")
            (root / "src" / "main.nitro").write_text(
                "import mathlib;\nentry main { i32 value = mathlib.answer(); }\n",
                encoding="utf-8",
            )
            manifest = root / "nitro_build"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    "packages = {}",
                    'packages = { mathlib = { path = "../package-lib" } }',
                ),
                encoding="utf-8",
            )
            config = load_project(root)
            build_project(config)
            unused_package_source.write_text("i32 unused = 1;\n", encoding="utf-8")
            build_project(config)
            package_source.write_text(
                "export func i32 answer() { return 42; }\n", encoding="utf-8"
            )

            build_project(config)

            self.assertEqual(
                log.read_text(encoding="utf-8").splitlines(),
                ["compile", "link", "compile", "link"],
            )

    def test_pre_and_post_build_scripts_run_even_when_cached(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, _, _ = self._mock_toolchain_project(Path(directory))
            events = root / "hooks.log"
            hook = root / "hook.py"
            hook.write_text(
                "import pathlib, sys\n"
                "pathlib.Path(sys.argv[1]).open('a', encoding='utf-8').write(sys.argv[2] + '\\n')\n"
                "if len(sys.argv) > 3: pathlib.Path(sys.argv[3]).write_text('i32 generated = 1;\\n', encoding='utf-8')\n",
                encoding="utf-8",
            )
            manifest = root / "nitro_build"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    "pre_build = []\npost_build = []\n",
                    f"pre_build = {json.dumps([sys.executable, str(hook), str(events), 'pre', str(root / 'src' / 'generated.nitro')])}\n"
                    f"post_build = {json.dumps([sys.executable, str(hook), str(events), 'post'])}\n",
                ),
                encoding="utf-8",
            )
            config = load_project(root)

            build_project(config)
            build_project(config)

            self.assertEqual(
                events.read_text(encoding="utf-8").splitlines(),
                ["pre", "post", "pre", "post"],
            )

    def test_failed_pre_build_script_stops_compilation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, log, _ = self._mock_toolchain_project(Path(directory))
            manifest = root / "nitro_build"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    "pre_build = []",
                    f"pre_build = {json.dumps([sys.executable, '-c', 'raise SystemExit(7)'])}",
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ProjectError, "pre-build script.*exit code 7"):
                build_project(load_project(root))
            self.assertFalse(log.exists())


if __name__ == "__main__":
    unittest.main()
