import { afterEach, describe, expect, it, vi } from "vitest";
import { setAiTestOverrides } from "./model";
import { getAssistantModel, setAssistantTestModel } from "./assistant-model";

afterEach(() => {
  setAiTestOverrides({});
  setAssistantTestModel(null);
  vi.unstubAllGlobals();
});

describe("OpenAI-compatible assistant client", () => {
  it("sends reasoning_effort with the tools only when OPENAI_REASONING_EFFORT is set", async () => {
    const bodies: Record<string, unknown>[] = [];
    vi.stubGlobal("fetch", async (_url: string, init: { body: string }) => {
      bodies.push(JSON.parse(init.body));
      return new Response(JSON.stringify({ choices: [{ message: { content: "ok" }, finish_reason: "stop" }] }), { status: 200 });
    });
    const ask = () =>
      getAssistantModel()!({ model: "claude-haiku-5-5", system: "s", messages: [{ role: "user", content: "hi" }], tools: [], maxTokens: 10, timeoutMs: 1000 });
    const base = { OPENAI_BASE_URL: "https://llm.example/v1", OPENAI_API_KEY: "k" };
    setAiTestOverrides({ env: base });
    await ask();
    setAiTestOverrides({ env: { ...base, OPENAI_REASONING_EFFORT: "none" } });
    await ask();
    expect(bodies[0]).not.toHaveProperty("reasoning_effort");
    expect(bodies[1]).toMatchObject({ reasoning_effort: "none" });
  });
  it("translates assistant tool turns to and from Chat Completions format", async () => {
    setAiTestOverrides({
      env: {
        OPENAI_BASE_URL: "https://llm.example/v1",
        OPENAI_API_KEY: "openai-test",
        OPENAI_MODEL: "my-model",
      },
    });
    let request:
      { url: string; init: { body: string; headers: Record<string, string> } } | undefined;
    vi.stubGlobal(
      "fetch",
      async (url: string, init: { body: string; headers: Record<string, string> }) => {
        request = { url, init };
        return new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: "Checking that now.",
                  tool_calls: [
                    {
                      id: "call-1",
                      function: {
                        name: "reviews_list",
                        arguments: JSON.stringify({ workspaceId: "ws-1" }),
                      },
                    },
                  ],
                },
                finish_reason: "tool_calls",
              },
            ],
            usage: { prompt_tokens: 12, completion_tokens: 8 },
          }),
          { status: 200 },
        );
      },
    );

    const model = getAssistantModel()!;
    const response = await model({
      model: "claude-haiku-5-5",
      system: "system prompt",
      messages: [
        { role: "user", content: "list reviews" },
        {
          role: "assistant",
          content: [
            {
              type: "tool_use",
              id: "old-call",
              name: "reviews_list",
              input: { workspaceId: "ws-1" },
            },
          ],
        },
        {
          role: "user",
          content: [{ type: "tool_result", tool_use_id: "old-call", content: "[]" }],
        },
      ],
      tools: [
        { name: "reviews_list", description: "List reviews", input_schema: { type: "object" } },
      ],
      maxTokens: 10,
      timeoutMs: 1_000,
    });

    expect(request?.url).toBe("https://llm.example/v1/chat/completions");
    expect(request?.init.headers.authorization).toBe("Bearer openai-test");
    const body = JSON.parse(request!.init.body);
    expect(body.model).toBe("my-model");
    expect(body.tools[0]).toMatchObject({
      type: "function",
      function: { name: "reviews_list", parameters: { type: "object" } },
    });
    expect(body.messages).toContainEqual({ role: "tool", tool_call_id: "old-call", content: "[]" });
    expect(response).toMatchObject({ stopReason: "tool_use", inputTokens: 12, outputTokens: 8 });
    expect(response.content).toEqual([
      { type: "text", text: "Checking that now." },
      { type: "tool_use", id: "call-1", name: "reviews_list", input: { workspaceId: "ws-1" } },
    ]);
  });
});
