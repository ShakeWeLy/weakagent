import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest

from weakagent.config import settings
from weakagent.tools import ToolCollection
from weakagent.tools.files import (
    GrepTool,
    ListFilesTool,
    PatchFileTool,
    ReadFileTool,
    WriteFileTool,
)


@pytest.fixture
def invoke_tool(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "PROJECT_ROOT", tmp_path)
    tools = ToolCollection(
        ReadFileTool(), GrepTool(), ListFilesTool(), PatchFileTool(), WriteFileTool()
    )

    def invoke(name, **arguments):
        return asyncio.run(tools.execute(name=name, tool_input=arguments))

    return invoke


def test_read_returns_requested_lines(invoke_tool):
    Path("sample.py").write_text("first\nsecond\nthird\n", encoding="utf-8")

    result = invoke_tool("read", file_path="sample.py", offset=1, limit=1)

    assert result.success
    assert "Lines 2-2 of 3" in result.output
    assert "second" in result.output
    assert "first" not in result.output
    assert "third" not in result.output


def test_grep_returns_matching_file_and_line(invoke_tool):
    Path("src").mkdir()
    Path("src/sample.py").write_text("first\nMARKER\n", encoding="utf-8")
    Path("src/noise.txt").write_text("marker\n", encoding="utf-8")

    result = invoke_tool(
        "grep", pattern="marker", file_path=".", recursive=True,
        case_sensitive=False, file_extensions=[".py"], max_results=1,
    )

    assert result.success
    assert "src/sample.py:2: MARKER" in result.output
    assert "noise.txt" not in result.output


def test_list_files_filters_by_extension(invoke_tool):
    Path("src").mkdir()
    Path("src/sample.py").touch()
    Path("src/noise.txt").touch()

    result = invoke_tool(
        "list_files", directory_path=".", recursive=True,
        file_extensions=[".py"], include_directories=False, show_details=False,
    )

    assert result.success
    assert "sample.py" in result.output
    assert "noise.txt" not in result.output


def test_patch_rejects_ambiguous_and_empty_matches(invoke_tool):
    path = Path("sample.py")
    original = "old\nold\n"
    path.write_text(original, encoding="utf-8")

    for old_text, replace_all in (("old", False), ("", True)):
        result = invoke_tool(
            "patch_file", file_path=str(path), old_text=old_text,
            new_text="new", replace_all=replace_all,
        )

        assert not result.success
        assert path.read_text(encoding="utf-8") == original


def test_patch_accepts_text_copied_from_read_and_preserves_crlf(invoke_tool):
    path = Path("sample.py")
    path.write_bytes(b"first\r\nsecond\r\nthird\r\n")
    read_result = invoke_tool("read", file_path=str(path), offset=1, limit=2)
    _, _, lines = read_result.output.partition("\n\n")

    result = invoke_tool(
        "patch_file", file_path=str(path), old_text=lines, new_text="edited\nthird",
    )

    assert result.success
    assert path.read_bytes() == b"first\r\nedited\r\nthird\r\n"


def test_write_creates_parent_directories_and_can_replace_content(invoke_tool):
    path = Path("src/sample.py")

    for content in ("initial\n", "updated\n"):
        result = invoke_tool("write_file", file_path=str(path), content=content)

        assert result.success
        assert path.read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    ("name", "operation", "arguments"),
    [
        ("read", "read_text", {"file_path": "sample.py"}),
        ("list_files", "iterdir", {"directory_path": "."}),
        ("patch_file", "read_bytes", {"file_path": "sample.py", "old_text": "old", "new_text": "new"}),
        ("write_file", "write_text", {"file_path": "sample.py", "content": "new"}),
    ],
)
def test_file_tools_handle_mocked_io_errors(invoke_tool, name, operation, arguments):
    Path("sample.py").write_text("old", encoding="utf-8")

    with patch.object(Path, operation, side_effect=OSError("mocked I/O failure")) as mock_operation:
        result = invoke_tool(name, **arguments)

    mock_operation.assert_called_once()
    assert not result.success
    assert "mocked I/O failure" in result.error


def test_grep_skips_unreadable_files(invoke_tool):
    Path("sample.py").touch()

    with patch("builtins.open", side_effect=PermissionError("mocked read failure")) as open_file:
        result = invoke_tool("grep", pattern="marker", file_path="sample.py")

    open_file.assert_called_once()
    assert not result.success
    assert "No matching content" in result.error
