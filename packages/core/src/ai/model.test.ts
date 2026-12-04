import { afterEach, describe, expect, it, vi } from "vitest";
import { aiIsOn, getAiModel, setAiTestOverrides } from "./model";

afterEach(() => {
  setAiTestOverrides({});
  vi.unstubAllGlobals();
});
const REQ = { model: "m", system: "s", user: "u", maxTokens: 100 } as never;

describe("AI_API_MODE=mock (e2e only)", () => {
  it("answers fixed text with small token counts when both mock flags are set outside production", async () => {
    const m = getAiModel({
      AI_API_MODE: "mock",
      GOOGLE_BUSINESS_API_MODE: "mock",
      NODE_ENV: "development",
    });
    expect(m).not.toBeNull();
    const r = await m!(REQ);
    expect(r.text).toBe(
      "Thank you for your review. We are glad you visited and hope to see you again.",
    );
    expect(r.inputTokens).toBeGreaterThan(0);
    expect(r.inputTokens).toBeLessThan(5000);
    expect(r.outputTokens).toBeGreaterThan(0);
  });

  it("is null without the Google mock flag (no key, no mock)", () => {
    expect(getAiModel({ AI_API_MODE: "mock", NODE_ENV: "development" })).toBeNull();
  });

  it("is null in production even when both mock flags are set: production runs live Google, so the mock is unreachable there", () => {
    expect(
      getAiModel({ AI_API_MODE: "mock", GOOGLE_BUSINESS_API_MODE: "mock", NODE_ENV: "production" }),
    ).toBeNull();
  });

  it("canary: a real key still gives a model and no flags give none", () => {
    expect(getAiModel({ ANTHROPIC_API_KEY: "k" })).not.toBeNull();
    expect(getAiModel({})).toBeNull();
  });

  it("aiIsOn ignores the mock, so no other page shows AI buttons in e2e", () => {
    expect(
      aiIsOn({ AI_API_MODE: "mock", GOOGLE_BUSINESS_API_MODE: "mock", NODE_ENV: "development" }),
    ).toBe(false);
  });

  it("uses an OpenAI-compatible chat endpoint when OPENAI_BASE_URL and OPENAI_API_KEY are set", async () => {
    let request: { url: string; init: RequestInit } | undefined;
    vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
      request = { url, init };
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: " draft " } }],
          usage: { prompt_tokens: 9, completion_tokens: 4 },
        }),
        { status: 200 },
      );
    });

    const model = getAiModel({
      OPENAI_BASE_URL: "https://llm.example/v1/",
      OPENAI_API_KEY: "compatible-key",
      OPENAI_MODEL: "custom-model",
      ANTHROPIC_API_KEY: "anthropic-key",
    });
    expect(model).not.toBeNull();
    expect(
      aiIsOn({ OPENAI_BASE_URL: "https://llm.example/v1", OPENAI_API_KEY: "compatible-key" }),
    ).toBe(true);
    expect(await model!(REQ)).toEqual({ text: "draft", inputTokens: 9, outputTokens: 4 });
    expect(request?.url).toBe("https://llm.example/v1/chat/completions");
    expect((request?.init.headers as Record<string, string>).authorization).toBe(
      "Bearer compatible-key",
    );
    expect(JSON.parse(String(request?.init.body))).toMatchObject({
      model: "custom-model",
      messages: [
        { role: "system", content: "s" },
        { role: "user", content: "u" },
      ],
    });
  });

  it("retries with max_completion_tokens when the provider rejects max_tokens", async () => {
    const bodies: Record<string, unknown>[] = [];
    vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
      const body = JSON.parse(String(init.body)) as Record<string, unknown>;
      bodies.push(body);
      if (bodies.length === 1) {
        return new Response(
          JSON.stringify({
            error: { code: "unsupported_parameter", param: "max_tokens", message: "Use max_completion_tokens instead." },
          }),
          { status: 400 },
        );
      }
      return new Response(
        JSON.stringify({ choices: [{ message: { content: "OK" } }], usage: { prompt_tokens: 2, completion_tokens: 1 } }),
        { status: 200 },
      );
    });

    const model = getAiModel({
      OPENAI_BASE_URL: "https://llm.example/openai/v1",
      OPENAI_API_KEY: "compatible-key",
      OPENAI_MODEL: "gpt-6-luna",
    });
    expect(
          await model!({ model: "claude-haiku-5-5", system: "s", user: "u", maxTokens: 16 }),
        ).toMatchObject({ text: "OK" });
    expect(bodies[0]).toHaveProperty("max_tokens", 16);
    expect(bodies[1]).toHaveProperty("max_completion_tokens", 16);
    expect(bodies[1]).not.toHaveProperty("max_tokens");
  });

  it("requires OPENAI_API_KEY when OPENAI_BASE_URL is set rather than falling back to Anthropic", () => {
    expect(
      getAiModel({ OPENAI_BASE_URL: "https://llm.example/v1", ANTHROPIC_API_KEY: "anthropic-key" }),
    ).toBeNull();
    expect(
      aiIsOn({ OPENAI_BASE_URL: "https://llm.example/v1", ANTHROPIC_API_KEY: "anthropic-key" }),
    ).toBe(false);
  });
});
