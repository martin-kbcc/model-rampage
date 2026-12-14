from __future__ import annotations

from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, SystemPromptPart, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.main import create_gateway_app


def _stub_commercial_advisor_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    sys_texts = [
        p.content
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, SystemPromptPart)
    ]
    joined_sys = "\n".join(sys_texts)
    assert "STRICT ZERO-JARGON RULES" in joined_sys
    assert "NEVER mention internal AI model names" in joined_sys

    raw_reply = (
        "<think>Internal model thought that commercial users should never see.</think>\n"
        "**What You Can Solve:** You can automatically count pallets and boxes across all 300 warehouse photos at once.\n\n"
        "**How to Prepare Your File(s):**\n"
        "- Compress your `.jpg` or `.png` warehouse photos into a single `.zip` folder.\n"
        "- Upload that `.zip` folder in the Workbench or Bulk Processing tab.\n\n"
        "WORKBENCH_PROMPT: Count every wooden pallet and cardboard box across all photos in this ZIP folder and list any photos with fewer than 5 pallets."
    )
    return ModelResponse(parts=[TextPart(content=raw_reply)])


def test_commercial_solution_advisor_strips_think_tags_and_extracts_workbench_prompt() -> None:
    gateway = create_gateway_app(custom_model=FunctionModel(_stub_commercial_advisor_llm))
    client = TestClient(gateway)

    resp = client.post(
        "/v1/advisor/chat",
        json={
            "message": "I manage a warehouse and have 300 photos of incoming pallets. Can I count boxes automatically?",
            "history": [],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "<think>" not in body["reply"]
    assert "WORKBENCH_PROMPT" not in body["reply"]
    assert "count pallets and boxes" in body["reply"]
    assert body["suggested_workbench_prompt"] == (
        "Count every wooden pallet and cardboard box across all photos in this ZIP folder and list any photos with fewer than 5 pallets."
    )
    print("\n[Commercial Solutions Advisor] Zero-Jargon Guard + <think> Stripping + 1-Click Workbench Prompt PASSED!")
