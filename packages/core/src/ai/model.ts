import { AI_DEFAULTS, type AiModelId } from "../config/ai-models";
import { CoreError } from "../errors";
import { integrationEnv } from "../integrations";

export type AiRequest = {
  model: AiModelId;
  system: string;
  user: string;
  maxTokens: number;
};
export type AiResponse = { text: string; inputTokens: number; outputTokens: number };
export type AiModel = (req: AiRequest) => Promise<AiResponse>;

export const AI_NOT_SET_UP = "AI is not set up on this server";

type Env = Record<string, string | undefined>;
let override: { model?: AiModel; env?: Env } = {};
/** Tests only: a fake model and/or an injected env (cap, key). Pass {} to restore. */
export function setAiTestOverrides(o: { model?: AiModel; env?: Env }): void {
  override = o;
}
/** The env the AI code reads: injected in tests, otherwise process.env with in-app integration keys filled in. */
export function aiEnv(): Env {
  return override.env ?? integrationEnv();
}

/**
 * The model to call, or null when this server has no key. Never logs or returns the key; prompts and
 * outputs are never logged or placed in error messages.
 */
export function getAiModel(env: Env = aiEnv()): AiModel | null {
  if (override.model) return override.model;
  const openAiBaseUrl = env.OPENAI_BASE_URL?.trim();
  if (openAiBaseUrl) {
    const key = env.OPENAI_API_KEY?.trim();
    return key
      ? (req) => callOpenAiCompatible(openAiBaseUrl, key, env.OPENAI_MODEL?.trim(), req)
      : null;
  }
  const key = env.ANTHROPIC_API_KEY?.trim();
  if (!key) return mockModelAllowed(env) ? mockModel : null;
  return (req) => callAnthropic(key, req);
}

/**
 * ON2, e2e only: canned text for the first-draft click. Needs AI_API_MODE=mock AND the Google mock, and never
 * outside a non-production NODE_ENV. Production runs live Google, so this can never be active there.
 */
function mockModelAllowed(env: Env): boolean {
  return (
    env.AI_API_MODE === "mock" &&
    env.GOOGLE_BUSINESS_API_MODE === "mock" &&
    env.NODE_ENV !== "production"
  );
}
const mockModel: AiModel = async () => ({
  text: "Thank you for your review. We are glad you visited and hope to see you again.",
  inputTokens: 100,
  outputTokens: 30,
});

export function aiIsOn(env: Env = aiEnv()): boolean {
  return env.OPENAI_BASE_URL?.trim()
    ? Boolean(env.OPENAI_API_KEY?.trim())
    : Boolean(env.ANTHROPIC_API_KEY?.trim());
}

/** OpenAI Chat Completions-compatible endpoint over fetch. Errors carry the HTTP status only, never the body. */
async function callOpenAiCompatible(
  baseUrl: string,
  key: string,
  model: string | undefined,
  req: AiRequest,
): Promise<AiResponse> {
  let res: Response;
  try {
    res = await postOpenAiChat(
      baseUrl,
      key,
      {
        model: model || AI_DEFAULTS.openAiModel,
        max_tokens: req.maxTokens,
        messages: [
          { role: "system", content: req.system },
          { role: "user", content: req.user },
        ],
      },
      AI_DEFAULTS.requestTimeoutMs,
    );
  } catch {
    throw new CoreError("CONFLICT", "The AI service could not be reached. Try again.");
  }
  if (!res.ok) {
    throw new CoreError("CONFLICT", `The AI service answered with an error (HTTP ${res.status}).`);
  }
  const body = (await res.json()) as {
    choices?: { message?: { content?: string | null } }[];
    usage?: { prompt_tokens?: number; completion_tokens?: number };
  };
  return {
    text: body.choices?.[0]?.message?.content?.trim() ?? "",
    inputTokens: body.usage?.prompt_tokens ?? 0,
    outputTokens: body.usage?.completion_tokens ?? 0,
  };
}

export function openAiChatUrl(baseUrl: string): string {
  const base = baseUrl.replace(/\/+$/, "");
  return base.endsWith("/chat/completions") ? base : `${base}/chat/completions`;
}

/** Retry only when a provider explicitly requires the newer Chat Completions token-limit field. */
export async function postOpenAiChat(
  baseUrl: string,
  key: string,
  body: Record<string, unknown>,
  timeoutMs: number,
): Promise<Response> {
  const send = (payload: Record<string, unknown>) =>
    fetch(openAiChatUrl(baseUrl), {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(timeoutMs),
    });
  const response = await send(body);
  if (response.status !== 400 || !Object.hasOwn(body, "max_tokens")) return response;
  const payload = (await response.clone().json().catch(() => null)) as
    | { error?: { code?: string; param?: string } }
    | null;
  if (payload?.error?.code !== "unsupported_parameter" || payload.error.param !== "max_tokens") {
    return response;
  }
  const { max_tokens, ...rest } = body;
  return send({ ...rest, max_completion_tokens: max_tokens });
}

/** Anthropic Messages API over fetch. Errors carry the HTTP status only, never the body. */
async function callAnthropic(key: string, req: AiRequest): Promise<AiResponse> {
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
        messages: [{ role: "user", content: req.user }],
        output_config: { effort: "low" },
      }),
      signal: AbortSignal.timeout(AI_DEFAULTS.requestTimeoutMs),
    });
  } catch {
    throw new CoreError("CONFLICT", "The AI service could not be reached. Try again.");
  }
  if (!res.ok) {
    throw new CoreError("CONFLICT", `The AI service answered with an error (HTTP ${res.status}).`);
  }
  const body = (await res.json()) as {
    content?: { type: string; text?: string }[];
    usage?: { input_tokens?: number; output_tokens?: number };
  };
  const inputTokens = body.usage?.input_tokens ?? 0;
  const outputTokens = body.usage?.output_tokens ?? 0;
  // A refusal has no text: it is metered, then the empty draft is blocked by the guardrails (U.empty).
  const text = (body.content ?? [])
    .filter((b) => b.type === "text")
    .map((b) => b.text ?? "")
    .join("")
    .trim();
  return { text, inputTokens, outputTokens };
}
