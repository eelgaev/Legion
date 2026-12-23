// Pure helper: the chat request body chat.js sends. Tested by node --test tests/web_cvec.test.mjs.
import { customBody, requestOptions, systemMessage } from "./settings.js";

// `vector` is cvec.js's {value} for a model with a control vector, null for any other: those
// never get the field, nor does a vector that is always on (its value is undefined).
export function requestBody({ model, messages, thinking, vector, settings }) {
  const system = systemMessage(settings); // the system prompt is not stored in the conversation
  return {
    model,
    messages: system ? [system, ...messages] : messages,
    reasoning_effort: thinking ? "high" : "none",
    ...(vector?.value !== undefined ? { control_vector: vector.value } : {}),
    ...requestOptions(settings), // sampling from the settings dialog; invalid values are omitted
    ...customBody(settings), // custom JSON merges last, so it wins over everything
  };
}
