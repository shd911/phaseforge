import { createMemo, Show } from "solid-js";
import { ask } from "@tauri-apps/plugin-dialog";
import { complementIssues, geometryStamp, repairComplements, repairMessage } from "../stores/bands";
import { L } from "../lib/i18n";
import { showToast } from "../lib/toast";

export default function ComplementWarning() {
  const issues = createMemo(complementIssues);
  async function review() {
    const stamp = geometryStamp();
    if (await ask(repairMessage(), {title: "PhaseForge Studio · 1 − H", kind: "warning"}))
      if (!repairComplements(stamp)) showToast(L("Проект изменился. Проверьте заново.", "Project changed. Review again."), "warn");
  }
  return <Show when={issues().length > 0}>
    <div role="alert" style={{ padding:"6px 14px", background:"#493411", color:"#ffe9be" }}>
      {L("Несовместимые секции 1 − H", "Incompatible 1 − H sections")} ({issues().length}) · {issues()[0]?.reason}{" "}
      <button type="button" onClick={review}>{L("Проверить и исправить…","Review and repair…")}</button>
    </div>
  </Show>;
}
