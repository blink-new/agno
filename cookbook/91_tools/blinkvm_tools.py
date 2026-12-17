"""
Agent with BlinkVM tools

This example shows how to use Agno's BlinkVM integration to run Agent-generated code and shell commands
in a BlinkVM sandbox (each sandbox is its own Linux microVM).

1. Get a BlinkVM API key: https://blinkvm.dev
2. Set the API key as an environment variable:
    export BLINK_SANDBOX_API_KEY=<your_api_key>
3. Install the dependencies:
    uv pip install agno openai blinkvm

The sandbox is created on the first tool call, reused by later calls, and deleted by
shutdown_sandbox or when its timeout expires.
"""

from agno.agent import Agent
from agno.tools.blinkvm import BlinkVMTools

# ---------------------------------------------------------------------------
# Create Agent
# ---------------------------------------------------------------------------

# Only code execution and files, no servers or public URLs
basic_blinkvm_tools = BlinkVMTools(
    timeout=600,
    include_tools=[
        "run_python_code",
        "list_files",
        "read_file_content",
        "write_file_content",
    ],
)

# All BlinkVM tools (default)
blinkvm_tools = BlinkVMTools(timeout=600)

agent = Agent(
    name="Coding Agent with BlinkVM tools",
    tools=[blinkvm_tools],
    markdown=True,
    instructions=[
        "You are an expert at writing and executing code in a BlinkVM sandbox.",
        "ALWAYS execute the code you write with run_python_code or run_command and show the real output.",
        "Variables and files persist between calls, so build on earlier results.",
        "Install missing packages with run_command('pip install ...').",
        "To share a web app, start it with run_server and give the user the URL it returns.",
        "Call shutdown_sandbox when the task is finished.",
    ],
)

# ---------------------------------------------------------------------------
# Run Agent
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    agent.print_response(
        "Write Python code to generate the first 10 Fibonacci numbers and calculate their sum and average"
    )
    # agent.print_response("Write a small FastAPI app that returns 'hello', run it on port 8000 and give me its URL")
