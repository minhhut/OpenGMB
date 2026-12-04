import { AI_DEFAULTS, type AiModelId } from "../config/ai-models";
import { CoreError } from "../errors";
import { aiEnv, openAiChatUrl } from "./model";

/** Internal assistant block format; provider adapters translate tool_use/tool_result for their API. */
export type ChatBlock = { type: string; [k: string]: unknown };
export type ChatMessage = { role: "user" | "assistant"; content: string | ChatBlock[] };
export type ChatTool = { name: string; description: string; input_schema: Record<string, unknown> };

export type ChatRequest = {
  model: AiModelId;
  system: string;
  messages: ChatMessage[];
  tools: ChatTool[];
  maxTokens: number;
  /** Per-call timeout, ms. */
  timeoutMs: number;
};
export type ChatResponse = {
  /** Normalized assistant blocks, translated back into the provider's format on the next call. */
  content: ChatBlock[];
  stopReason: string | null;
  inputTokens: number;
  outputTokens: number;
};
export type AiChatModel = (req: ChatRequest) => Promise<ChatResponse>;

let testModel: AiChatModel | null = null;
/** Tests only: a fake chat model. Pass null to restore. */
export function setAssistantTestModel(m: AiChatModel | null): void {
  testModel = m;
}

/** The chat model, or null when the configured provider has no key. Never logs or returns the key. */
export function getAssistantModel(
  env: Record<string, string | undefined> = aiEnv(),
): AiChatModel | null {
  if (testModel) return testModel;
  const openAiBaseUrl = env.OPENAI_BASE_URL?.trim();
  if (openAiBaseUrl) {
    const key = env.OPENAI_API_KEY?.trim();
    return key
      ? (req) => callOpenAiCompatibleChat(openAiBaseUrl, key, env.OPENAI_MODEL?.trim(), req)
      : null;
  }
  const key = env.ANTHROPIC_API_KEY?.trim();
  return key ? (req) => callAnthropicChat(key, req) : null;
}

/** OpenAI Chat Completions-compatible API with function tools. Errors carry the HTTP status only, never the body. */
async function callOpenAiCompatibleChat(
  baseUrl: string,
  key: string,
  model: string | undefined,
  req: ChatRequest,
): Promise<ChatResponse> {
  let res: Response;
  try {
    res = await fetch(openAiChatUrl(baseUrl), {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify({
        model: model || AI_DEFAULTS.openAiModel,
        max_tokens: req.maxTokens,
        messages: toOpenAiMessages(req),
        tools: req.tools.map((tool) => ({
          type: "function",
          function: {
            name: tool.name,
            description: tool.description,
            parameters: tool.input_schema,
          },
        })),
        tool_choice: "auto",
      }),
      signal: AbortSignal.timeout(req.timeoutMs),
    });
  } catch {
    throw new CoreError("CONFLICT", "The AI service could not be reached. Try again.");
  }
  if (!res.ok) {
    throw new CoreError("CONFLICT", `The AI service answered with an error (HTTP ${res.status}).`);
  }
  const body = (await res.json()) as {
    choices?: {
      message?: {
        content?: string | null;
        tool_calls?: { id?: string; function?: { name?: string; arguments?: string } }[];
      };
      finish_reason?: string | null;
    }[];
    usage?: { prompt_tokens?: number; completion_tokens?: number };
  };
  const choice = body.choices?.[0];
  const message = choice?.message;
  const content: ChatBlock[] = [];
  if (message?.content) content.push({ type: "text", text: message.content });
  for (const [index, call] of (message?.tool_calls ?? []).entries()) {
    let input: unknown = {};
    try {
      input = JSON.parse(call.function?.arguments || "{}");
    } catch {
      input = {};
    }
    content.push({
      type: "tool_use",
      id: call.id || `tool-${index}`,
      name: call.function?.name || "",
      input,
    });
  }
  const finishReason = choice?.finish_reason ?? null;
  return {
    content,
    stopReason: finishReason === "tool_calls" ? "tool_use" : finishReason,
    inputTokens: body.usage?.prompt_tokens ?? 0,
    outputTokens: body.usage?.completion_tokens ?? 0,
  };
}

function toOpenAiMessages(req: ChatRequest): Record<string, unknown>[] {
  const messages: Record<string, unknown>[] = [{ role: "system", content: req.system }];
  for (const message of req.messages) {
    if (typeof message.content === "string") {
      messages.push({ role: message.role, content: message.content });
      continue;
    }
    if (message.role === "assistant") {
      const text = message.content
        .filter((block) => block.type === "text")
        .map((block) => String(block.text ?? ""))
        .join("");
      const toolCalls = message.content
        .filter((block) => block.type === "tool_use")
        .map((block) => ({
          id: String(block.id ?? ""),
          type: "function",
          function: {
            name: String(block.name ?? ""),
            arguments: JSON.stringify(block.input ?? {}),
          },
        }));
      messages.push({
        role: "assistant",
        ...(text ? { content: text } : {}),
        ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
      });
      continue;
    }
    const text = message.content
      .filter((block) => block.type === "text")
      .map((block) => String(block.text ?? ""))
      .join("");
    if (text) messages.push({ role: "user", content: text });
    for (const block of message.content.filter((item) => item.type === "tool_result")) {
      messages.push({
        role: "tool",
        tool_call_id: String(block.tool_use_id ?? ""),
        content: String(block.content ?? ""),
      });
    }
  }
  return messages;
}

/** Anthropic Messages API with tools. Errors carry the HTTP status only, never the body. */
async function callAnthropicChat(key: string, req: ChatRequest): Promise<ChatResponse> {
  let res: Response;
  try {
    res = await fetch(AI_DEFAULTS.apiUrl, {
      method: "POST",
      headers: {
        "x-api-key": key,
        "anthropic-version": AI_DEFAULTS.anthropicVersion,
        "content-type": "application/json",
      },
      body: JSON.stringify({
        model: req.model,
        max_tokens: req.maxTokens,
        system: req.system,
        messages: req.messages,
        tools: req.tools,
        tool_choice: { type: "auto" },
        output_config: { effort: "low" },
      }),
      signal: AbortSignal.timeout(req.timeoutMs),
    });
  } catch {
    throw new CoreError("CONFLICT", "The AI service could not be reached. Try again.");
  }
  if (!res.ok) {
    throw new CoreError("CONFLICT", `The AI service answered with an error (HTTP ${res.status}).`);
  }
  const body = (await res.json()) as {
    content?: ChatBlock[];
    stop_reason?: string | null;
    usage?: { input_tokens?: number; output_tokens?: number };
  };
  return {
    content: body.content ?? [],
    stopReason: body.stop_reason ?? null,
    inputTokens: body.usage?.input_tokens ?? 0,
    outputTokens: body.usage?.output_tokens ?? 0,
  };
}
