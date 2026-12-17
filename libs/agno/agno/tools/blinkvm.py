import base64
import json
import tempfile
import time
from os import fdopen, getenv
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4

from agno.agent import Agent
from agno.media import Image
from agno.team.team import Team
from agno.tools import Toolkit
from agno.tools.function import ToolResult
from agno.utils.code_execution import prepare_python_code
from agno.utils.log import log_debug, log_info, logger

try:
    from blinkvm import CommandExitException, Sandbox
except ImportError:
    raise ImportError("`blinkvm` not installed. Please install using `pip install blinkvm`")

DEFAULT_TEMPLATE = "code-interpreter-v1"


class BlinkVMTools(Toolkit):
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        template: Optional[str] = DEFAULT_TEMPLATE,
        timeout: int = 300,
        sandbox_id: Optional[str] = None,
        sandbox_options: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        """Initialize the BlinkVM toolkit for running code, commands and files in a BlinkVM sandbox.

        The sandbox is created on the first tool call and reused by every later call, so files, installed
        packages and kernel state carry over. Call `shutdown_sandbox` (or let `timeout` expire) to delete it.

        Args:
            api_key: BlinkVM API key (defaults to the BLINK_SANDBOX_API_KEY environment variable)
            api_url: BlinkVM API URL (defaults to BLINK_SANDBOX_URL, then the hosted API)
            template: Template to create the sandbox from. The default, `code-interpreter-v1`, has the
                kernel that `run_python_code` needs.
            timeout: Seconds before BlinkVM deletes the sandbox (default: 5 minutes)
            sandbox_id: Attach to an existing sandbox instead of creating one
            sandbox_options: Additional options passed to `blinkvm.Sandbox.create` (e.g. envs, metadata)
        """
        self.api_key = api_key or getenv("BLINK_SANDBOX_API_KEY")
        if not self.api_key:
            raise ValueError(
                "BLINK_SANDBOX_API_KEY not set. Please set the BLINK_SANDBOX_API_KEY environment variable."
            )

        self.api_url = api_url or getenv("BLINK_SANDBOX_URL")
        self.template = template
        self.timeout = timeout
        self.sandbox_id = sandbox_id
        self.sandbox_options = sandbox_options or {}

        self._sandbox: Optional[Sandbox] = None
        # Last code execution, for download_png_result
        self.last_execution: Optional[Any] = None

        tools: List[Any] = [
            # Code execution
            self.run_python_code,
            # Command execution
            self.run_command,
            # Files
            self.upload_file,
            self.download_file_from_sandbox,
            self.download_png_result,
            self.list_files,
            self.read_file_content,
            self.write_file_content,
            self.delete_file,
            # Ports
            self.get_public_url,
            self.run_server,
            # Sandbox management
            self.set_sandbox_timeout,
            self.get_sandbox_status,
            self.shutdown_sandbox,
        ]

        super().__init__(name="blinkvm_tools", tools=tools, **kwargs)

    def _connection_options(self) -> Dict[str, Any]:
        options: Dict[str, Any] = {"api_key": self.api_key}
        if self.api_url:
            options["api_url"] = self.api_url
        return options

    @property
    def sandbox(self) -> Sandbox:
        """The toolkit's sandbox, created (or attached) on first use."""
        if self._sandbox is None:
            if self.sandbox_id:
                # blinkvm attaches `connect` to Sandbox at import time, so type checkers don't see it
                connect = Sandbox.connect  # type: ignore[attr-defined,unused-ignore]
                self._sandbox = connect(self.sandbox_id, timeout=self.timeout, **self._connection_options())
                log_debug(f"Attached to BlinkVM sandbox {self.sandbox_id}")
            else:
                self._sandbox = Sandbox.create(
                    template=self.template, timeout=self.timeout, **self._connection_options(), **self.sandbox_options
                )
                self.sandbox_id = self._sandbox.sandbox_id
                log_info(f"Created BlinkVM sandbox {self.sandbox_id}")
        return self._sandbox

    # Code Execution
    def run_python_code(self, code: str) -> str:
        """Run Python code in the BlinkVM sandbox's Python kernel. Variables and imports persist between calls.

        Args:
            code (str): Python code to execute

        Returns:
            str: Logs and results of the code, or the error it raised
        """
        try:
            execution = self.sandbox.run_code(prepare_python_code(code))
            self.last_execution = execution

            if execution.error:
                return f"Error: {execution.error.name}\n{execution.error.value}\n{execution.error.traceback}"

            results = []
            if execution.logs.stdout or execution.logs.stderr:
                results.append(f"Logs:\nstdout: {execution.logs.stdout}\nstderr: {execution.logs.stderr}")
            for i, result in enumerate(execution.results):
                if result.text:
                    results.append(f"Result {i + 1}: {result.text}")
                elif result.png:
                    results.append(f"Result {i + 1}: Generated PNG image (use download_png_result to save)")
                else:
                    results.append(f"Result {i + 1}: Output available in formats {result.formats()}")

            return json.dumps(results) if results else "Code executed successfully with no output."
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error executing code: {str(e)}"})

    # Command Execution
    def run_command(self, command: str, cwd: Optional[str] = None, timeout: Optional[int] = None) -> str:
        """Run a shell command in the sandbox and wait for it to finish.

        Args:
            command (str): Shell command to execute
            cwd (str, optional): Working directory (defaults to the sandbox user's home directory)
            timeout (int, optional): Seconds to wait for the command (default: 60)

        Returns:
            str: JSON with the exit code, stdout and stderr, or an error message
        """
        try:
            run_kwargs: Dict[str, Any] = {}
            if cwd:
                run_kwargs["cwd"] = cwd
            if timeout is not None:
                run_kwargs["timeout"] = timeout
            try:
                result = self.sandbox.commands.run(command, **run_kwargs)
            except CommandExitException as e:
                # A non-zero exit is a normal outcome the agent should see
                result = e
            return json.dumps({"exit_code": result.exit_code, "stdout": result.stdout, "stderr": result.stderr})
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error executing command: {str(e)}"})

    # Files
    def upload_file(self, file_path: str, sandbox_path: Optional[str] = None) -> str:
        """Upload a local file to the sandbox.

        Args:
            file_path (str): Path to the file on the local system
            sandbox_path (str, optional): Destination path in the sandbox. Defaults to /home/user/<file name>.

        Returns:
            str: Path to the file in the sandbox or error message
        """
        try:
            destination = sandbox_path or f"/home/user/{Path(file_path).name}"
            info = self.sandbox.files.write(destination, Path(file_path).read_bytes())
            return info.path
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error uploading file: {str(e)}"})

    def download_file_from_sandbox(self, sandbox_path: str, local_path: Optional[str] = None) -> str:
        """Download a file from the sandbox to the local system.

        Args:
            sandbox_path (str): Path to the file in the sandbox
            local_path (str, optional): Destination path on the local system. Defaults to the same file name.

        Returns:
            str: Path to the downloaded file or error message
        """
        try:
            destination = local_path or Path(sandbox_path).name
            Path(destination).write_bytes(self.sandbox.files.read(sandbox_path, format="bytes"))
            return destination
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error downloading file: {str(e)}"})

    def download_png_result(
        self, agent: Union[Agent, Team], result_index: int = 0, output_path: Optional[str] = None
    ) -> ToolResult:
        """Add a PNG image result (e.g. a matplotlib chart) from the last code execution as an image artifact.

        Args:
            result_index (int): Index of the result to use (default: 0, the first result)
            output_path (str, optional): Also save the PNG to this local path

        Returns:
            ToolResult: Contains the PNG image or error message.
        """
        if not self.last_execution:
            return ToolResult(content="No code has been executed yet")
        try:
            results = self.last_execution.results
            if result_index >= len(results):
                return ToolResult(
                    content=f"Result index {result_index} is out of range. Only {len(results)} results available."
                )
            result = results[result_index]
            if not result.png:
                return ToolResult(content=f"Result at index {result_index} is not a PNG image")

            png_data = base64.b64decode(result.png)
            if output_path:
                Path(output_path).write_bytes(png_data)

            fd, temp_path = tempfile.mkstemp(suffix=".png")
            with fdopen(fd, "wb") as tmp:
                tmp.write(png_data)

            image_id = str(uuid4())
            image = Image(
                id=image_id, filepath=temp_path, original_prompt=f"Generated from code execution result {result_index}"
            )
            content = f"Image added as artifact with ID {image_id}"
            if output_path:
                content += f" and saved to {output_path}"
            return ToolResult(content=content, images=[image])
        except Exception as e:
            return ToolResult(content=f"Error processing PNG: {str(e)}")

    def list_files(self, directory_path: str = "/home/user") -> str:
        """List files and directories in a sandbox directory.

        Args:
            directory_path (str): Directory to list (default: /home/user)

        Returns:
            str: List of files and directories or error message
        """
        try:
            entries = self.sandbox.files.list(directory_path)
            if not entries:
                return f"No files found in {directory_path}"
            lines = [f"Contents of {directory_path}:"]
            for entry in entries:
                kind = "Directory" if getattr(entry.type, "value", entry.type) == "dir" else "File"
                lines.append(f"- {entry.name} ({kind}, {entry.size} bytes)")
            return "\n".join(lines)
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error listing files: {str(e)}"})

    def read_file_content(self, file_path: str, encoding: str = "utf-8") -> str:
        """Read a text file from the sandbox.

        Args:
            file_path (str): Path to the file in the sandbox
            encoding (str): Text encoding (default: utf-8)

        Returns:
            str: File content or error message
        """
        try:
            data = self.sandbox.files.read(file_path, format="bytes")
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                return f"File contains binary data ({len(data)} bytes). Use download_file_from_sandbox to save it."
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error reading file: {str(e)}"})

    def write_file_content(self, file_path: str, content: str) -> str:
        """Write text to a file in the sandbox, creating parent directories as needed.

        Args:
            file_path (str): Path to the file in the sandbox
            content (str): Text content to write

        Returns:
            str: Path of the written file or error message
        """
        try:
            info = self.sandbox.files.write(file_path, content)
            return info.path
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error writing file: {str(e)}"})

    def delete_file(self, file_path: str) -> str:
        """Delete a file or directory in the sandbox.

        Args:
            file_path (str): Path to delete

        Returns:
            str: Success message or error message
        """
        try:
            self.sandbox.files.remove(file_path)
            return f"Deleted: {file_path}"
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error deleting file: {str(e)}"})

    # Ports
    def get_public_url(self, port: int) -> str:
        """Get a signed URL that opens a port of the sandbox from anywhere (valid for one hour).

        Args:
            port (int): Port number the service listens on in the sandbox

        Returns:
            str: URL or error message
        """
        try:
            return self.sandbox.ports.preview_url(port)
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error getting public URL: {str(e)}"})

    def run_server(self, command: str, port: int, wait_seconds: int = 15) -> str:
        """Start a server in the background and return a signed URL for its port once it answers.

        Args:
            command (str): Command that starts the server (it must listen on 0.0.0.0 or localhost at `port`)
            port (int): Port the server listens on
            wait_seconds (int): Seconds to wait for the server to answer (default: 15)

        Returns:
            str: URL of the server or error message
        """
        try:
            self.sandbox.commands.run(command, background=True)
            deadline = time.monotonic() + wait_seconds
            while True:
                try:
                    if self.sandbox.ports.fetch(port, "/").status_code < 502:
                        break
                except Exception as e:
                    log_debug(f"Port {port} not answering yet: {e}")
                if time.monotonic() >= deadline:
                    return json.dumps(
                        {"status": "error", "message": f"Server did not answer on port {port} within {wait_seconds}s"}
                    )
                time.sleep(0.5)
            return self.sandbox.ports.preview_url(port)
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error starting server: {str(e)}"})

    # Sandbox Management
    def set_sandbox_timeout(self, timeout: int) -> str:
        """Set how many seconds from now the sandbox keeps running before BlinkVM deletes it.

        Args:
            timeout (int): New timeout in seconds

        Returns:
            str: The new timeout or error message
        """
        try:
            self.sandbox.set_timeout(timeout)
            return str(timeout)
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error updating sandbox timeout: {str(e)}"})

    def get_sandbox_status(self) -> str:
        """Get the sandbox's id, template, state and end time.

        Returns:
            str: JSON with the sandbox status or error message
        """
        try:
            info = self.sandbox.get_info()
            return json.dumps(
                {
                    "sandbox_id": info.sandbox_id,
                    "template_id": info.template_id,
                    "state": getattr(info.state, "value", info.state),
                    "end_at": str(info.end_at),
                }
            )
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error getting sandbox status: {str(e)}"})

    def shutdown_sandbox(self) -> str:
        """Delete the sandbox now. A later tool call creates a new one.

        Returns:
            str: Success message or error message
        """
        if self._sandbox is None:
            return json.dumps({"status": "success", "message": "No sandbox is running"})
        try:
            self._sandbox.kill()
            logger.debug(f"Killed BlinkVM sandbox {self._sandbox.sandbox_id}")
            self._sandbox = None
            self.sandbox_id = None
            return json.dumps({"status": "success", "message": "Sandbox shut down successfully"})
        except Exception as e:
            return json.dumps({"status": "error", "message": f"Error shutting down sandbox: {str(e)}"})
