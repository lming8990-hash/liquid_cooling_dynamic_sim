import codecs
import os
from pathlib import Path
import shutil
import subprocess
import unittest


class SetupScriptTests(unittest.TestCase):
    def test_powershell_scripts_are_utf8_with_bom(self) -> None:
        project_root = Path(__file__).resolve().parents[1]

        for script_name in ("setup.ps1", "run_app.ps1"):
            with self.subTest(script_name=script_name):
                script_path = project_root / script_name
                self.assertTrue(
                    script_path.read_bytes().startswith(codecs.BOM_UTF8),
                    f"{script_name} must be UTF-8 with BOM for Windows PowerShell 5.1",
                )

    def test_each_native_python_stage_has_an_adjacent_throwing_exit_check(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "setup.ps1"
        lines = script_path.read_text(encoding="utf-8-sig").splitlines()
        native_stages = {
            "venv": "-m venv",
            "pip upgrade": "-m pip install --upgrade pip",
            "editable install": "-m pip install -e",
            "pytest": "-m pytest",
        }
        invocation_indices = [
            index
            for index, line in enumerate(lines)
            if line.strip().startswith("& ")
            and any(command in line for command in native_stages.values())
        ]

        self.assertEqual(len(invocation_indices), 5)
        for index in invocation_indices:
            invocation = lines[index].strip()
            stage = next(name for name, command in native_stages.items() if command in invocation)
            self.assertEqual(
                lines[index + 1].strip(),
                "if ($LASTEXITCODE -ne 0) {",
                f"{stage} invocation must be followed immediately by an exit-code check",
            )
            self.assertTrue(
                any(line.strip().startswith("throw ") for line in lines[index + 2 : index + 5]),
                f"{stage} exit-code check must throw",
            )

        pytest_index = next(index for index, line in enumerate(lines) if "-m pytest" in line)
        success_index = next(index for index, line in enumerate(lines) if "环境与测试已完成" in line)
        self.assertGreater(success_index, pytest_index)

    def test_venv_python_is_verified_after_creation_before_install(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "setup.ps1"
        lines = script_path.read_text(encoding="utf-8-sig").splitlines()
        venv_invocations = [
            index for index, line in enumerate(lines) if line.strip().startswith("& ") and "-m venv" in line
        ]
        venv_checks = [
            index
            for index, line in enumerate(lines)
            if "Test-Path -LiteralPath $VenvPython" in line and line.strip().startswith("if (-not")
        ]
        pip_upgrade_index = next(
            index for index, line in enumerate(lines) if "-m pip install --upgrade pip" in line
        )

        self.assertGreaterEqual(len(venv_checks), 2)
        post_creation_check = venv_checks[-1]
        self.assertGreater(post_creation_check, max(venv_invocations))
        self.assertLess(post_creation_check, pip_upgrade_index)
        self.assertTrue(
            any(line.strip().startswith("throw ") for line in lines[post_creation_check + 1 : post_creation_check + 4])
        )

    def test_windows_powershell_51_parser_reports_no_errors(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows PowerShell 5.1 is only available on Windows")
        powershell = shutil.which("powershell.exe")
        if powershell is None:
            self.skipTest("powershell.exe is unavailable")
        project_root = Path(__file__).resolve().parents[1]

        for script_name in ("setup.ps1", "run_app.ps1"):
            with self.subTest(script_name=script_name):
                script_path = project_root / script_name
                literal_path = str(script_path).replace("'", "''")
                parser_probe = (
                    "$tokens = $null; $errors = $null; "
                    f"[System.Management.Automation.Language.Parser]::ParseFile('{literal_path}', "
                    "[ref]$tokens, [ref]$errors) | Out-Null; "
                    "[Console]::Out.Write($errors.Count); "
                    "if ($errors.Count -ne 0) { exit 1 }"
                )

                completed = subprocess.run(
                    [powershell, "-NoProfile", "-NonInteractive", "-Command", parser_probe],
                    check=False,
                    capture_output=True,
                )

                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(completed.stdout.strip(), b"0")

    def test_run_app_uses_venv_python_pythonpath_and_streamlit_contract(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "run_app.ps1"
        script = script_path.read_text(encoding="utf-8-sig")

        self.assertIn('Join-Path $ProjectRoot ".venv\\Scripts\\python.exe"', script)
        self.assertIn('$env:PYTHONPATH = Join-Path $ProjectRoot "src"', script)
        self.assertIn("& $VenvPython -m streamlit run", script)
        self.assertIn('(Join-Path $ProjectRoot "app.py")', script)
        self.assertIn("--server.port $Port", script)
        self.assertIn("--server.headless true", script)
        self.assertIn("--browser.gatherUsageStats false", script)


if __name__ == "__main__":
    unittest.main()
