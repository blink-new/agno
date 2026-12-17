"""Unit tests for BlinkVMTools class."""

import base64
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from agno.tools.function import ToolResult


class FakeCommandExitException(Exception):
    def __init__(self, stdout: str, stderr: str, exit_code: int):
        super().__init__(f"command exited with code {exit_code}")
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code


# Mock the blinkvm module before importing BlinkVMTools. patch.dict restores sys.modules afterwards, so keep a
# reference to the imported module and patch its attributes directly.
with patch.dict("sys.modules", {"blinkvm": Mock()}):
    sys.modules["blinkvm"].Sandbox = Mock()
    sys.modules["blinkvm"].CommandExitException = FakeCommandExitException

    import agno.tools.blinkvm as blinkvm_tools
    from agno.tools.blinkvm import BlinkVMTools

TEST_API_KEY = "test_api_key"


@pytest.fixture
def sandbox_class():
    """Patch the SDK's Sandbox class; no network calls are made."""
    with patch.object(blinkvm_tools, "Sandbox") as mock_sandbox_class:
        sandbox = MagicMock()
        sandbox.sandbox_id = "sbx-test-123"
        mock_sandbox_class.create.return_value = sandbox
        mock_sandbox_class.connect.return_value = sandbox
        yield mock_sandbox_class


@pytest.fixture
def tools(sandbox_class):
    with patch.dict("os.environ", {"BLINK_SANDBOX_API_KEY": TEST_API_KEY}, clear=True):
        yield BlinkVMTools()


def make_execution(results=None, stdout=None, error=None):
    return SimpleNamespace(
        results=results or [],
        logs=SimpleNamespace(stdout=stdout or [], stderr=[]),
        error=error,
    )


def make_result(text=None, png=None):
    formats = [name for name, value in (("text", text), ("png", png)) if value]
    return SimpleNamespace(text=text, png=png, formats=lambda: formats)


def test_init_without_api_key():
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="BLINK_SANDBOX_API_KEY not set"):
            BlinkVMTools()


def test_init_does_not_create_sandbox(sandbox_class):
    tools = BlinkVMTools(api_key=TEST_API_KEY)
    assert tools.api_key == TEST_API_KEY
    sandbox_class.create.assert_not_called()


def test_include_and_exclude_tools(sandbox_class):
    tools = BlinkVMTools(api_key=TEST_API_KEY, include_tools=["run_python_code", "run_command"])
    assert set(tools.functions) == {"run_python_code", "run_command"}

    tools = BlinkVMTools(api_key=TEST_API_KEY, exclude_tools=["run_server", "get_public_url"])
    assert "run_server" not in tools.functions
    assert "get_public_url" not in tools.functions
    assert "run_python_code" in tools.functions


def test_sandbox_created_once_with_options(sandbox_class):
    tools = BlinkVMTools(
        api_key=TEST_API_KEY,
        api_url="https://api.example.test",
        timeout=120,
        sandbox_options={"envs": {"A": "1"}},
    )
    tools.sandbox.run_code.return_value = make_execution()
    tools.run_python_code("1")
    tools.run_python_code("2")

    sandbox_class.create.assert_called_once_with(
        template="code-interpreter-v1",
        timeout=120,
        api_key=TEST_API_KEY,
        api_url="https://api.example.test",
        envs={"A": "1"},
    )
    assert tools.sandbox_id == "sbx-test-123"


def test_attach_to_existing_sandbox(sandbox_class):
    tools = BlinkVMTools(api_key=TEST_API_KEY, sandbox_id="sbx-existing", timeout=60)
    assert tools.sandbox is sandbox_class.connect.return_value
    sandbox_class.connect.assert_called_once_with("sbx-existing", timeout=60, api_key=TEST_API_KEY)
    sandbox_class.create.assert_not_called()


def test_run_python_code(tools):
    tools.sandbox.run_code.return_value = make_execution(results=[make_result(text="42")], stdout=["hi\n"])

    result = json.loads(tools.run_python_code("x = true\nprint('hi')\n41 + 1"))

    tools.sandbox.run_code.assert_called_once_with("x = True\nprint('hi')\n41 + 1")
    assert "Result 1: 42" in result
    assert "hi" in result[0]


def test_run_python_code_error(tools):
    error = SimpleNamespace(name="ZeroDivisionError", value="division by zero", traceback="tb")
    tools.sandbox.run_code.return_value = make_execution(error=error)

    assert tools.run_python_code("1/0") == "Error: ZeroDivisionError\ndivision by zero\ntb"


def test_run_python_code_exception(tools):
    tools.sandbox.run_code.side_effect = RuntimeError("boom")

    result = json.loads(tools.run_python_code("1"))
    assert result["status"] == "error"
    assert "boom" in result["message"]


def test_download_png_result(tools, tmp_path):
    png = base64.b64encode(b"\x89PNG fake").decode()
    tools.sandbox.run_code.return_value = make_execution(results=[make_result(png=png)])
    tools.run_python_code("plot()")

    output = tmp_path / "out.png"
    result = tools.download_png_result(agent=Mock(), result_index=0, output_path=str(output))

    assert isinstance(result, ToolResult)
    assert result.images is not None and len(result.images) == 1
    assert output.read_bytes() == b"\x89PNG fake"


def test_download_png_result_without_execution(tools):
    assert tools.download_png_result(agent=Mock()).content == "No code has been executed yet"


def test_run_command(tools):
    tools.sandbox.commands.run.return_value = SimpleNamespace(exit_code=0, stdout="out\n", stderr="")

    result = json.loads(tools.run_command("ls", cwd="/tmp", timeout=5))

    tools.sandbox.commands.run.assert_called_once_with("ls", cwd="/tmp", timeout=5)
    assert result == {"exit_code": 0, "stdout": "out\n", "stderr": ""}


def test_run_command_nonzero_exit(tools):
    tools.sandbox.commands.run.side_effect = FakeCommandExitException("", "bad\n", 4)

    result = json.loads(tools.run_command("exit 4"))

    assert result == {"exit_code": 4, "stdout": "", "stderr": "bad\n"}


def test_file_operations(tools, tmp_path):
    files = tools.sandbox.files
    files.write.return_value = SimpleNamespace(path="/home/user/a.txt")
    assert tools.write_file_content("/home/user/a.txt", "abc") == "/home/user/a.txt"
    files.write.assert_called_with("/home/user/a.txt", "abc")

    files.read.return_value = b"abc"
    assert tools.read_file_content("/home/user/a.txt") == "abc"
    files.read.assert_called_with("/home/user/a.txt", format="bytes")

    files.read.return_value = b"\xff\x00"
    assert "binary data (2 bytes)" in tools.read_file_content("/home/user/b.bin")

    files.list.return_value = [
        SimpleNamespace(name="a.txt", type=SimpleNamespace(value="file"), size=3),
        SimpleNamespace(name="sub", type=SimpleNamespace(value="dir"), size=4096),
    ]
    listing = tools.list_files("/home/user")
    assert "- a.txt (File, 3 bytes)" in listing
    assert "- sub (Directory, 4096 bytes)" in listing

    assert tools.delete_file("/home/user/a.txt") == "Deleted: /home/user/a.txt"
    files.remove.assert_called_once_with("/home/user/a.txt")

    local = tmp_path / "up.txt"
    local.write_text("up")
    files.write.return_value = SimpleNamespace(path="/home/user/up.txt")
    assert tools.upload_file(str(local)) == "/home/user/up.txt"
    files.write.assert_called_with("/home/user/up.txt", b"up")

    files.read.return_value = b"down"
    destination = tmp_path / "down.txt"
    assert tools.download_file_from_sandbox("/home/user/x", str(destination)) == str(destination)
    assert destination.read_bytes() == b"down"


def test_get_public_url(tools):
    tools.sandbox.ports.preview_url.return_value = "https://signed.example.test/?odr_preview=t"

    assert tools.get_public_url(8000) == "https://signed.example.test/?odr_preview=t"
    tools.sandbox.ports.preview_url.assert_called_once_with(8000)


def test_run_server_waits_for_port(tools):
    tools.sandbox.ports.fetch.side_effect = [RuntimeError("not yet"), SimpleNamespace(status_code=200)]
    tools.sandbox.ports.preview_url.return_value = "https://signed.example.test/"

    with patch.object(blinkvm_tools.time, "sleep"):
        result = tools.run_server("python3 -m http.server 8000", 8000)

    tools.sandbox.commands.run.assert_called_once_with("python3 -m http.server 8000", background=True)
    assert result == "https://signed.example.test/"


def test_run_server_times_out(tools):
    tools.sandbox.ports.fetch.side_effect = RuntimeError("not listening")

    result = json.loads(tools.run_server("sleep 100", 8000, wait_seconds=0))

    assert result["status"] == "error"
    assert "did not answer on port 8000" in result["message"]


def test_sandbox_management(tools, sandbox_class):
    sandbox = tools.sandbox
    assert tools.set_sandbox_timeout(600) == "600"
    sandbox.set_timeout.assert_called_once_with(600)

    sandbox.get_info.return_value = SimpleNamespace(
        sandbox_id="sbx-test-123",
        template_id="code-interpreter-v1",
        state=SimpleNamespace(value="running"),
        end_at="2026-01-01 00:00:00",
    )
    status = json.loads(tools.get_sandbox_status())
    assert status["sandbox_id"] == "sbx-test-123"
    assert status["state"] == "running"

    assert json.loads(tools.shutdown_sandbox())["status"] == "success"
    sandbox.kill.assert_called_once()
    assert tools.sandbox_id is None

    # A later call creates a fresh sandbox
    _ = tools.sandbox
    assert sandbox_class.create.call_count == 2


def test_shutdown_without_sandbox(tools, sandbox_class):
    assert json.loads(tools.shutdown_sandbox())["message"] == "No sandbox is running"
    sandbox_class.create.assert_not_called()
