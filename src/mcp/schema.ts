import catalog from "./tools.json";

type Schema = {
  type?: string;
  enum?: unknown[];
  anyOf?: Schema[];
  minimum?: number;
  maximum?: number;
  minLength?: number;
  maxLength?: number;
  properties?: Record<string, Schema>;
  required?: string[];
  items?: Schema;
  minItems?: number;
  maxItems?: number;
};
export type Args = Record<string, any>;
export const tools = catalog as unknown as Array<{
  name: string;
  inputSchema: Schema;
  annotations: { readOnlyHint: boolean };
}>;

export function requireThat(test: unknown, msg: string): asserts test {
  if (!test) throw Error(msg);
}
// The exact schema subset in tools.json. Closed objects at every depth.
// Reject unknown schema types instead of passing unchecked IPC payloads.
function check(s: Schema, x: unknown, path: string): void {
  const fail = "Invalid argument " + path;
  if (s.anyOf) {
    for (const v of s.anyOf) {
      try {
        check(v, x, path);
        return;
      } catch {
        /* try the next variant */
      }
    }
    throw Error(fail);
  }
  if (s.enum) requireThat(s.enum.includes(x), fail);
  switch (s.type) {
    case "object": {
      requireThat(x !== null && typeof x === "object" && !Array.isArray(x), fail);
      const props = s.properties!;
      for (const name of s.required ?? [])
        requireThat(Object.hasOwn(x, name), "Missing " + path + "." + name);
      for (const [k, v] of Object.entries(x)) {
        requireThat(Object.hasOwn(props, k), "Unexpected field " + path + "." + k);
        check(props[k], v, path + "." + k);
      }
      return;
    }
    case "array":
      requireThat(Array.isArray(x) && x.length >= (s.minItems ?? 0) && x.length <= (s.maxItems ?? 0), fail);
      x.forEach((v, i) => check(s.items!, v, path + "[" + i + "]"));
      return;
    case "integer":
    case "number":
      requireThat(
        typeof x === "number" &&
          Number.isFinite(x) &&
          (s.type !== "integer" || Number.isInteger(x)) &&
          x >= (s.minimum ?? -Infinity) &&
          x <= (s.maximum ?? Infinity),
        fail,
      );
      return;
    case "string":
      requireThat(
        typeof x === "string" &&
          x.trim().length >= (s.minLength ?? 0) &&
          x.length <= (s.maxLength ?? 512) &&
          !/[\u0000-\u001f\u007f]/.test(x),
        fail,
      );
      return;
    case "boolean":
      requireThat(typeof x === "boolean", fail);
      return;
    case "null":
      requireThat(x === null, fail);
      return;
    default:
      throw Error("Unsupported schema");
  }
}
export function validate(name: string, args: Args) {
  const tool = tools.find((t) => t.name === name);
  requireThat(tool, "Unknown Studio tool");
  check(tool.inputSchema, args, name);
  return tool.annotations.readOnlyHint;
}
