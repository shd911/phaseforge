import {allowExtra} from "../mcp/clients";
import { For, Show, onMount, onCleanup, createSignal } from "solid-js";
import Modal from "./Modal";
import { access, setAccess, busy } from "../mcp/model";
import { openMcp, showMcp, startBridge, info, activity, setInfo } from "../mcp/bridge";
import { clients,grant,type Role } from "../mcp/clients";
import { tools } from "../mcp/schema";
import { L } from "../lib/i18n";

function label(mode: string) {
  return mode === "off" ? L("Выкл", "Off") : mode === "edit" ? L("Правки", "Edit") : L("Чтение", "Read");
}
export function McpButton() {
  return (
    <button
      class="tb-btn mcp-badge"
      classList={{ "mcp-edit": access() === "edit" || !!info()?.error }}
      title={L("Подключение Codex и других клиентов", "Connect Codex and other clients")}
      onClick={() => openMcp(true)}
    >
      MCP · {info()?.error ? "!" : busy() ? "…" : label(access())}
    </button>
  );
}
export default function McpDialog() {
  onMount(() => {
    const ready = startBridge().catch((e) => {
      setInfo({ error: String(e) });
      return () => {};
    });
    onCleanup(() => {
      void ready.then((stop) => stop());
    });
  });
  const [copied, setCopied] = createSignal("");
  const command = () => info()?.command ?? "";
  const cli = () => "codex mcp add phaseforge -- '" + command().replaceAll("'", "'\\''") + "' --mcp";
  const config = () =>
    JSON.stringify({ mcpServers: { phaseforge: { command: command(), args: ["--mcp"] } } }, null, 2);
  async function copy(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(text);
    } catch {
      const area = document.createElement("textarea");
      area.value = text;
      document.body.append(area);
      area.select();
      if (document.execCommand("copy")) setCopied(text);
      area.remove();
    }
  }
  const close = () => {
    setCopied("");
    openMcp(false);
  };
  return (
    <Show when={showMcp()}>
      <Modal
        overlayClass="pn-overlay"
        dialogClass="pn-dialog studio-review mcp-dialog"
        titleId="mcp-title"
        onEscape={close}
      >
        <div class="studio-line">
          <div class="pn-title" id="mcp-title">
            {L("Доступ к Studio", "Studio access")} · MCP
          </div>
          <span>
            {tools.length} {L("команды", "tools")} · stdio
          </span>
        </div>
        <div class="studio-scroll">
          <Show when={info()?.error}>
            <div class="studio-warning">{info()?.error}</div>
          </Show>
          <div class="studio-actions">
            <For each={["off", "read", "edit"] as const}>
              {(m) => (
                <button
                  class="tb-btn"
                  aria-pressed={access() === m}
                  classList={{ active: access() === m }}
                  onClick={() => setAccess(m)}
                >
                  {label(m)}
                </button>
              )}
            </For>
          </div>
          <p>
            {L(
              "При включённом доступе локальные клиенты видят текущий проект и несохранённые изменения. Сетевой порт не открывается. «Выкл» запоминается, правки действуют до выхода из Studio.",
              "When enabled, local clients see the live project, including unsaved changes. No TCP port. Off persists, editing resets on restart.",
            )}
          </p>
          <For each={clients()}>{c=><div class="studio-line">
            <label>{c.label} · {c.id} <select value={c.role} disabled={access()==="off"} onChange={e=>grant(c.id,e.currentTarget.value as Role)}>
              <option value="blocked">{L("Отозвать доступ","Revoke access")}</option>
              <option value="observer">{L("Наблюдатель","Observer")}</option>
              <option value="engineer" disabled={access()!=="edit"}>{L("Инженер","Engineer")}</option>
              <option value="operator" disabled={access()!=="edit"}>{L("Оператор","Operator")}</option>
            </select></label>
            <label><input type="checkbox" checked={!!c.files} disabled={access()==="off"||c.role==="blocked"} onChange={e=>allowExtra(c.id,"files",e.currentTarget.checked)}/>{L("Содержимое файлов проекта","Project file contents")}</label>
            <Show when={c.role==="operator"}><label><input type="checkbox" checked={!!c.signal} disabled={access()!=="edit"} onChange={e=>allowExtra(c.id,"signal",e.currentTarget.checked)}/>{L("Запуск сигнала","Start signal")}</label>
            <label><input type="checkbox" checked={!!c.volume} onChange={e=>allowExtra(c.id,"volume",e.currentTarget.checked)}/>{L("Общая громкость","Master volume")}</label></Show>
          </div>}</For>
          <Show when={access() === "edit"}>
            <div class="studio-warning">
              {L(
                "Назначьте роль конкретному процессу. Инженер может изменять проект. Оператор дополнительно запрашивает действия с оборудованием. Studio попросит отдельное подтверждение.",
                "Assign a role per process. Engineers can edit the project. Operators may also request hardware actions with separate confirmation.",
              )}
            </div>
          </Show>
          <Show when={command()}>
            <For
              each={[
                { name: "Codex CLI", text: cli() },
                { name: L("Другие клиенты", "Other clients"), text: config() },
              ]}
            >
              {(item) => (
                <div>
                  <div class="studio-line">
                    <strong>{item.name}</strong>
                    <button class="tb-btn tb-btn-sm" onClick={() => copy(item.text)}>
                      {copied() === item.text ? "✓" : L("Копировать", "Copy")}
                    </button>
                  </div>
                  <pre>{item.text}</pre>
                </div>
              )}
            </For>
          </Show>
          <details>
            <summary>
              {L("Последние вызовы", "Recent requests")} · {activity().length}
            </summary>
            <For each={activity()}>{(line) => <p>{line}</p>}</For>
          </details>
        </div>
        <div class="studio-foot">
          <span>{busy() || L("Проверка связи через studio_status", "Use studio_status to test")}</span>
          <button class="dlg-btn dlg-btn-primary" onClick={close}>
            {L("Готово", "Done")}
          </button>
        </div>
      </Modal>
    </Show>
  );
}
