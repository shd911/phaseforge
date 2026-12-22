import { createMemo, For, Show } from "solid-js";
import { L } from "../lib/i18n";
import { levelName } from "../lib/peq-changes";
import type { BandState } from "../stores/bands";
import { peqChanges } from "../stores/peq-optimize";

export default function PeqChangeList(props: { band: BandState; named?: boolean; expanded?: boolean }) {
  const changes = createMemo(() => peqChanges(props.band));
  return (
    <Show when={changes()[0]}>
      {(first) => (
        <details class="peq-changes" data-severity={first().level} open={props.expanded}>
          <summary>
            <Show when={props.named}>{props.band.name} · </Show>
            {levelName(first().level)} · {first().label}
            {changes().length > 1 ? " +" + (changes().length - 1) : ""}
          </summary>
          <div class="peq-diff">
            <div class="peq-diff-head">
              <span>{L("При подборе", "At fit")}</span>
              <span>{L("Сейчас", "Now")}</span>
            </div>
            <For each={changes()}>
              {(x) => (
                <div class="peq-diff-row" data-severity={x.level}>
                  <strong>{x.label}</strong>
                  <span>{x.before}</span>
                  <span>{x.after}</span>
                </div>
              )}
            </For>
          </div>
        </details>
      )}
    </Show>
  );
}
