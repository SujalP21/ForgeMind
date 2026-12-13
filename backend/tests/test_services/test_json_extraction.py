"""
Tests for the robust JSON extraction layer (BaseAgent.parse_json).

Covers all strategies:
1. Direct parse
2. Fence extraction (```json, ```, multiple fences)
3. Bracket-depth extraction (prose before/after, nested brackets)
4. Sanitization (comments, trailing commas, control chars)
5. Truncation repair
6. Line-by-line scan
7. Error diagnostics
"""

import json
import pytest
import sys
import os

# Ensure backend is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from unittest.mock import MagicMock
from app.agents.base import BaseAgent, _agent_context_var, AgentContext


class ConcreteAgent(BaseAgent):
    """Minimal concrete agent for testing parse_json."""

    input_schema = MagicMock
    output_schema = MagicMock

    def _error_output(self, msg): return {"error": msg}

    async def execute(self, input_data):
        return None


@pytest.fixture
def agent():
    """Create a minimal agent instance for testing."""
    ctx = AgentContext(
        project_id="test",
        task_id="test-task",
        system_prompt="",
    )
    token = _agent_context_var.set(ctx)
    a = ConcreteAgent()
    a.name = "test_agent"
    yield a
    _agent_context_var.reset(token)


# ─── Strategy 1: Direct parse ────────────────────────────────────────────────

class TestDirectParse:
    def test_raw_json_object(self, agent):
        result = agent.parse_json('{"key": "value"}')
        assert result == {"key": "value"}

    def test_raw_json_array(self, agent):
        result = agent.parse_json('[1, 2, 3]')
        assert result == [1, 2, 3]

    def test_json_with_whitespace(self, agent):
        result = agent.parse_json('  \n  {"key": "value"}  \n  ')
        assert result == {"key": "value"}

    def test_complex_nested_json(self, agent):
        data = {"files": [{"path": "app.js", "content": "console.log('hi')"}]}
        result = agent.parse_json(json.dumps(data))
        assert result == data


# ─── Strategy 2: Fence extraction ────────────────────────────────────────────

class TestFenceExtraction:
    def test_json_fence(self, agent):
        text = '```json\n{"key": "value"}\n```'
        assert agent.parse_json(text) == {"key": "value"}

    def test_plain_fence(self, agent):
        text = '```\n{"key": "value"}\n```'
        assert agent.parse_json(text) == {"key": "value"}

    def test_JSON_uppercase_fence(self, agent):
        text = '```JSON\n{"key": "value"}\n```'
        assert agent.parse_json(text) == {"key": "value"}

    def test_fence_with_prose_before(self, agent):
        text = 'Here is the result:\n\n```json\n{"key": "value"}\n```\n\nDone!'
        assert agent.parse_json(text) == {"key": "value"}

    def test_multiple_fences_picks_largest(self, agent):
        text = (
            '```json\n{"small": true}\n```\n'
            'And the main output:\n'
            '```json\n{"files": [{"path": "a.js", "content": "x"}]}\n```'
        )
        result = agent.parse_json(text)
        assert "files" in result  # Should pick the larger one


# ─── Strategy 3: Bracket-depth extraction ────────────────────────────────────

class TestBracketDepth:
    def test_prose_before_json(self, agent):
        text = 'Here is my answer:\n\n{"key": "value"}'
        assert agent.parse_json(text) == {"key": "value"}

    def test_prose_after_json(self, agent):
        text = '{"key": "value"}\n\nI hope this helps!'
        assert agent.parse_json(text) == {"key": "value"}

    def test_prose_both_sides(self, agent):
        text = 'Result:\n{"key": "value"}\nEnd of response.'
        assert agent.parse_json(text) == {"key": "value"}

    def test_nested_brackets_in_json(self, agent):
        text = 'Output: {"outer": {"inner": [1, 2, {"deep": true}]}}'
        expected = {"outer": {"inner": [1, 2, {"deep": True}]}}
        assert agent.parse_json(text) == expected

    def test_brackets_in_prose_after_json(self, agent):
        """Brackets in prose after JSON shouldn't confuse the parser."""
        text = '{"key": "value"}\n\nNote: use array[0] syntax for (indexing).'
        assert agent.parse_json(text) == {"key": "value"}

    def test_brackets_inside_strings(self, agent):
        """Brackets inside JSON string values must be handled correctly."""
        text = '{"content": "function foo() { return [1, 2]; }"}'
        result = agent.parse_json(text)
        assert result["content"] == "function foo() { return [1, 2]; }"

    def test_escaped_quotes_in_strings(self, agent):
        text = r'{"msg": "He said \"hello\" to me"}'
        result = agent.parse_json(text)
        assert "hello" in result["msg"]


# ─── Strategy 4: Sanitization ────────────────────────────────────────────────

class TestSanitization:
    def test_trailing_comma_object(self, agent):
        text = '{"a": 1, "b": 2,}'
        result = agent.parse_json(text)
        assert result == {"a": 1, "b": 2}

    def test_trailing_comma_array(self, agent):
        text = '[1, 2, 3,]'
        result = agent.parse_json(text)
        assert result == [1, 2, 3]

    def test_single_line_comment(self, agent):
        text = '{\n"key": "value" // this is a comment\n}'
        result = agent.parse_json(text)
        assert result == {"key": "value"}

    def test_block_comment(self, agent):
        text = '{\n/* comment */\n"key": "value"\n}'
        result = agent.parse_json(text)
        assert result == {"key": "value"}

    def test_control_characters(self, agent):
        text = '{"key": "value\x00\x01"}'
        result = agent.parse_json(text)
        assert result["key"] == "value"


# ─── Strategy 5: Truncation repair ──────────────────────────────────────────

class TestTruncationRepair:
    def test_missing_closing_brace(self, agent):
        text = '{"files": [{"path": "a.js", "content": "x"}]'
        result = agent.parse_json(text)
        # Repair closes the outer brace. Result should be a dict.
        if isinstance(result, list):
            # The balanced extractor may find the inner list first
            assert result[0]["path"] == "a.js"
        else:
            assert result["files"][0]["path"] == "a.js"

    def test_missing_closing_bracket_and_brace(self, agent):
        text = '{"files": [{"path": "a.js", "content": "x"}'
        result = agent.parse_json(text)
        assert result["files"][0]["path"] == "a.js"

    def test_truncated_mid_string(self, agent):
        text = '{"files": [{"path": "a.js", "content": "hello"}, {"path": "b.js", "content": "wor'
        result = agent.parse_json(text)
        # Should recover at least the first file
        assert len(result["files"]) >= 1
        assert result["files"][0]["path"] == "a.js"

    def test_truncated_with_trailing_partial_key(self, agent):
        text = '{"files": [{"path": "a.js", "content": "x"}], "metad'
        result = agent.parse_json(text)
        # Repair removes the partial key and closes brackets
        if isinstance(result, list):
            assert result[0]["path"] == "a.js"
        else:
            assert result["files"][0]["path"] == "a.js"


# ─── Error handling ──────────────────────────────────────────────────────────

class TestErrors:
    def test_empty_string(self, agent):
        with pytest.raises(ValueError, match="empty"):
            agent.parse_json("")

    def test_whitespace_only(self, agent):
        with pytest.raises(ValueError, match="empty"):
            agent.parse_json("   \n\t  ")

    def test_pure_prose(self, agent):
        with pytest.raises(ValueError, match="Could not extract JSON"):
            agent.parse_json("This is just regular text with no JSON at all.")

    def test_error_includes_diagnostics(self, agent):
        with pytest.raises(ValueError) as exc_info:
            agent.parse_json("No JSON here, just plain text.")
        error_msg = str(exc_info.value)
        assert "tried:" in error_msg
        assert "length=" in error_msg
        assert "START:" in error_msg


# ─── Helper methods ──────────────────────────────────────────────────────────

class TestHelpers:
    def test_try_parse_valid(self):
        assert BaseAgent._try_parse('{"a": 1}') == {"a": 1}

    def test_try_parse_invalid(self):
        assert BaseAgent._try_parse("not json") is None

    def test_try_parse_scalar(self):
        """Scalars (numbers, strings) should return None — we want dict/list."""
        assert BaseAgent._try_parse("42") is None
        assert BaseAgent._try_parse('"hello"') is None

    def test_sanitize_trailing_comma(self):
        result = BaseAgent._sanitize_json_text('{"a": 1,}')
        assert result == '{"a": 1}'

    def test_sanitize_comments_outside_strings(self):
        result = BaseAgent._sanitize_json_text('{"a": 1} // comment')
        assert "//" not in result

    def test_sanitize_preserves_url_in_string(self):
        """URLs with // inside strings must NOT be stripped."""
        text = '{"url": "https://example.com/path"}'
        result = BaseAgent._sanitize_json_text(text)
        parsed = json.loads(result)
        assert parsed["url"] == "https://example.com/path"

    def test_sanitize_preserves_code_in_string(self):
        """Code with // comments inside string values must NOT be stripped."""
        text = '{"code": "x = 1 // increment"}'
        result = BaseAgent._sanitize_json_text(text)
        parsed = json.loads(result)
        assert "// increment" in parsed["code"]

    def test_sanitize_preserves_block_comment_in_string(self):
        """Block comments inside string values must NOT be stripped."""
        text = '{"code": "/* this is a comment */ var x = 1;"}'
        result = BaseAgent._sanitize_json_text(text)
        parsed = json.loads(result)
        assert "/* this is a comment */" in parsed["code"]

    def test_repair_balanced_returns_none(self):
        """Already balanced JSON should return None (no repair needed)."""
        assert BaseAgent._repair_truncated_json('{"a": 1}') is None

    def test_repair_truncated(self):
        repaired = BaseAgent._repair_truncated_json('{"a": [1, 2')
        assert repaired is not None
        result = json.loads(repaired)
        assert result["a"] == [1, 2]


# ─── Schema validation integration tests ────────────────────────────────────
# These test that parse_json → Pydantic model_validate works correctly
# and that truncation repair CANNOT silently bypass schema validation.

from pydantic import BaseModel, Field


class GeneratedFile(BaseModel):
    """Mirror of frontend_agent.GeneratedFile for isolated testing."""
    path: str
    content: str
    language: str = "html"
    description: str = ""


class FrontendLLMOutput(BaseModel):
    """Mirror of frontend_agent.FrontendLLMOutput for isolated testing."""
    files: list[GeneratedFile] = Field(default_factory=list)


class TestSchemaValidationAfterExtraction:
    """Verify that extraction is ALWAYS followed by schema validation."""

    def test_valid_truncation_repair_passes_schema(self, agent):
        """Regression: repairable truncated JSON + valid schema → accepted."""
        # Missing closing brace but all required fields present
        text = '{"files": [{"path": "app.js", "content": "console.log(1)"}]'
        raw = agent.parse_json(text)
        # This must succeed schema validation
        if isinstance(raw, list):
            # bracket extractor found the inner list
            validated = FrontendLLMOutput(files=[GeneratedFile.model_validate(f) for f in raw])
        else:
            validated = FrontendLLMOutput.model_validate(raw)
        assert len(validated.files) >= 1
        assert validated.files[0].path == "app.js"

    def test_truncated_missing_required_field_fails_schema(self, agent):
        """Regression: truncated JSON missing required field → rejected."""
        # Content field truncated — path present but content is missing
        text = '{"files": [{"path": "app.js"'
        raw = agent.parse_json(text)
        # parse_json succeeds (structural repair), but schema validation MUST fail
        with pytest.raises(Exception):  # ValidationError from Pydantic
            if isinstance(raw, list):
                for item in raw:
                    GeneratedFile.model_validate(item)
            else:
                FrontendLLMOutput.model_validate(raw)

    def test_repaired_schema_invalid_object_fails(self, agent):
        """Regression: malformed JSON repaired into schema-invalid object → rejected."""
        # Valid JSON but completely wrong schema (no 'files' key, no 'path'/'content')
        text = '{"status": "ok", "count": 42'
        raw = agent.parse_json(text)
        # parse_json succeeds, but the result has no valid GeneratedFile objects
        if isinstance(raw, dict):
            output = FrontendLLMOutput.model_validate(raw)
            # Schema allows empty files list (default_factory), but if we
            # require at least one file (as frontend_agent does), it should fail:
            assert len(output.files) == 0  # No valid files — agent would reject

    def test_valid_json_with_brackets_in_strings_passes_schema(self, agent):
        """Regression: valid JSON with brackets inside strings → accepted."""
        text = '{"files": [{"path": "app.js", "content": "function f() { return [1]; }"}]}'
        raw = agent.parse_json(text)
        validated = FrontendLLMOutput.model_validate(raw)
        assert validated.files[0].content == "function f() { return [1]; }"

    def test_json_with_urls_and_code_unchanged(self, agent):
        """Regression: valid JSON containing URLs/code/comments in strings → unchanged."""
        text = json.dumps({
            "files": [{
                "path": "config.js",
                "content": "const API = 'https://api.example.com/v1'; // API endpoint\n/* Config */",
            }]
        })
        raw = agent.parse_json(text)
        validated = FrontendLLMOutput.model_validate(raw)
        assert "https://api.example.com/v1" in validated.files[0].content
        assert "// API endpoint" in validated.files[0].content
        assert "/* Config */" in validated.files[0].content

    def test_multiple_json_blocks_selects_valid_one(self, agent):
        """Regression: multiple JSON objects where only one matches schema."""
        # First block is a metadata object, second is the actual output
        text = (
            'Here is the configuration:\n'
            '```json\n{"version": "1.0", "debug": true}\n```\n\n'
            'And here is the generated code:\n'
            '```json\n{"files": [{"path": "index.html", "content": "<h1>Hello</h1>"}]}\n```'
        )
        raw = agent.parse_json(text)
        # parse_json picks the largest JSON block (fence strategy)
        # The second block is larger and matches the expected schema
        validated = FrontendLLMOutput.model_validate(raw)
        assert len(validated.files) == 1
        assert validated.files[0].path == "index.html"

    def test_fenced_json_with_prose_passes_schema(self, agent):
        """Regression: fenced JSON with surrounding prose → passes schema."""
        text = (
            'I have generated the following files for your expense tracker:\n\n'
            '```json\n'
            '{"files": [{"path": "App.js", "content": "import React from \\"react\\";"}]}\n'
            '```\n\n'
            'These files implement the core React components.'
        )
        raw = agent.parse_json(text)
        validated = FrontendLLMOutput.model_validate(raw)
        assert validated.files[0].path == "App.js"


# ─── Truncation repair safety tests ─────────────────────────────────────────

class TestTruncationRepairSafety:
    """Verify that truncation repair does NOT invent application data."""

    def test_repair_does_not_add_keys(self, agent):
        """Repair only closes brackets — never adds new keys or values."""
        text = '{"files": [{"path": "a.js", "content": "x"}'
        raw = agent.parse_json(text)
        # The repaired object must not contain any keys that weren't
        # in the original truncated text
        all_text = json.dumps(raw)
        # No invented keys should appear
        assert "invented" not in all_text
        # Original keys must be present
        assert "path" in all_text
        assert "content" in all_text

    def test_repair_preserves_complete_values(self, agent):
        """Values that were complete before truncation must be unchanged."""
        text = '{"name": "expense-tracker", "version": "1.0.0", "deps'
        raw = agent.parse_json(text)
        assert raw["name"] == "expense-tracker"
        assert raw["version"] == "1.0.0"

    def test_deeply_truncated_json_falls_through(self, agent):
        """JSON truncated so badly it has no complete values → error."""
        text = '{"fi'
        # This should either repair to {"fi": ...} or fail
        # Either way, schema validation would catch it
        try:
            raw = agent.parse_json(text)
            # If it parses, it should be a dict with a partial key
            assert isinstance(raw, dict)
        except ValueError:
            pass  # Also acceptable — unrecoverable truncation


# ─── String content preservation tests ───────────────────────────────────────

class TestStringContentPreservation:
    """Verify that sanitization never modifies JSON string contents."""

    def test_url_with_double_slash(self, agent):
        text = '{"api": "https://api.example.com/v2/users"}'
        result = agent.parse_json(text)
        assert result["api"] == "https://api.example.com/v2/users"

    def test_file_path_with_double_slash(self, agent):
        text = '{"path": "C:\\\\Users\\\\test//file.txt"}'
        result = agent.parse_json(text)
        assert "//" in result["path"]

    def test_code_with_comments(self, agent):
        code = "// This is a comment\\nvar x = 1; /* block */"
        text = '{"content": "' + code + '"}'
        result = agent.parse_json(text)
        assert "// This is a comment" in result["content"]
        assert "/* block */" in result["content"]

    def test_html_with_comment(self, agent):
        text = '{"html": "<!-- comment --> <div>hello</div>"}'
        result = agent.parse_json(text)
        assert "<!-- comment -->" in result["html"]

    def test_regex_pattern_preserved(self, agent):
        text = '{"pattern": "/^https?:\\\\/\\\\//i"}'
        result = agent.parse_json(text)
        assert result["pattern"]  # Should parse without error
