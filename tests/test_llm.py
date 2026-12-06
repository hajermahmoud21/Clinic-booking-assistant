"""Tests for the Ollama client, with the HTTP call replaced by a fake."""

import httpx

from clinic_assistant.llm import OllamaChatModel


def test_ollama_request_sends_messages_and_tools_and_reads_tool_calls(monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(url=url, body=json)
        message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "list_services", "arguments": {}}}],
        }
        return httpx.Response(200, json={"message": message}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    model = OllamaChatModel(base_url="http://ollama:11434/", model="qwen2.5:7b")
    tools = [{"type": "function", "function": {"name": "list_services"}}]

    reply = model.chat([{"role": "user", "content": "Hola"}], tools)

    assert sent["url"] == "http://ollama:11434/api/chat"
    assert sent["body"]["model"] == "qwen2.5:7b"
    assert sent["body"]["stream"] is False
    assert sent["body"]["tools"] == tools
    assert reply.tool_calls[0].name == "list_services"
