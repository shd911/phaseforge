import { L } from "./i18n";
import { orderToSlope } from "./slope";
import type { FilterConfig, PeqOptimizedTarget as Fit, ShelfConfig } from "./types";

const priority = { critical: 3, review: 2, notice: 1 };
export type PeqSeverity = keyof typeof priority;
export type PeqChange = {
  level: PeqSeverity;
  field: string;
  label: string;
  before: string;
  after: string;
  reason: string;
};

export function levelName(s: PeqSeverity) {
  return s === "critical"
    ? L("Исходные данные", "Input changed")
    : s === "review"
      ? L("Проверить подбор", "Review fit")
      : L("К сведению", "Advisory");
}
export function describeChanges(changes: PeqChange[]) {
  return changes.length
    ? "PEQ · " +
        levelName(changes[0].level) +
        "\n" +
        changes.map((x) => x.label + " · " + x.before + " → " + x.after).join("\n")
    : "";
}

// Compare typed quantities, never JSON key order. Allow one round trip through
// Rust's float parser. Round only for display, after checking equality.
function equal(a: number, b: number) {
  return a === b || Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(a), Math.abs(b));
}
const number = (v: number) => Number(v.toPrecision(12)).toString();
const hz = (v: number) => number(v) + L(" Гц", " Hz");
const flag = (v: boolean) => (v ? L("вкл", "on") : L("выкл", "off"));
const none = () => L("нет", "none");
function shelf(a: ShelfConfig | null) {
  return !a ? none() : hz(a.freq_hz) + " · " + number(a.gain_db) + " dB · Q " + number(a.q);
}
function sameShelf(a: ShelfConfig | null, b: ShelfConfig | null) {
  return a && b ? equal(a.freq_hz, b.freq_hz) && equal(a.gain_db, b.gain_db) && equal(a.q, b.q) : !a && !b;
}
function section(x: FilterConfig | null) {
  if (!x) return none();
  const kind =
    x.filter_type === "Gaussian"
      ? "Gaussian M " + number(x.shape ?? 1)
      : x.filter_type +
        " " +
        orderToSlope(x.filter_type, x.order) +
        L(" дБ/окт", " dB/oct") +
        (x.filter_type === "Custom" ? " Q " + number(x.q ?? 0.707) : "");
  return [
    hz(x.freq_hz),
    kind,
    x.linear_phase ? L("лин. фаза", "linear") : L("мин. фаза", "minimum"),
    x.subsonic_protect ? L("защита НЧ", "subsonic") : "",
    x.complementary ? "1−H" : "",
  ]
    .filter(Boolean)
    .join(" · ");
}

export function comparePeqFit(old: Fit, now: Fit, currentLevel: number): PeqChange[] {
  const result: PeqChange[] = [];
  const push = (
    level: PeqSeverity,
    field: string,
    label: string,
    before: string,
    after: string,
    reason = label,
  ) => {
    result.push({ level, field, label, before, after, reason });
  };
  const scalar = (
    level: PeqSeverity,
    field: string,
    label: string,
    a: number,
    b: number,
    unit = "",
    reason = label,
  ) => {
    if (!equal(a, b)) push(level, field, label, number(a) + unit, number(b) + unit, reason);
  };
  if (old.measurement_key !== undefined && old.measurement_key !== now.measurement_key) {
    const desc = (s: Fit) =>
      s.measurement_key ? [s.fit?.measurement_name, s.measurement_key].filter(Boolean).join(" · ") : none();
    push(
      "critical",
      "measurement",
      L("Замер", "Measurement"),
      desc(old),
      desc(now),
      L("замер заменён", "measurement replaced"),
    );
  }
  if (old.sample_rate != null && now.sample_rate != null)
    scalar(
      "critical",
      "sample_rate",
      L("Частота экспорта", "Export rate"),
      old.sample_rate,
      now.sample_rate,
      L(" Гц", " Hz"),
    );
  function filter(a: FilterConfig | null, b: FilterConfig | null, key: string, label: string) {
    if (!a && !b) return;
    const amplitude =
      !a ||
      !b ||
      a.filter_type !== b.filter_type ||
      !equal(a.freq_hz, b.freq_hz) ||
      (a.filter_type === "Gaussian" ? !equal(a.shape ?? 1, b.shape ?? 1) : a.order !== b.order) ||
      (a.filter_type === "Custom" && !equal(a.q ?? 0.707, b.q ?? 0.707)) ||
      !!a.complementary !== !!b.complementary ||
      !!a.subsonic_protect !== !!b.subsonic_protect;
    const phase = a?.linear_phase !== b?.linear_phase;
    if (amplitude || phase)
      push(
        amplitude || a?.complementary || b?.complementary || a?.nested?.length || b?.nested?.length
          ? "review"
          : "notice",
        key,
        label,
        section(a),
        section(b),
        L("кроссовер изменён", "crossover changed"),
      );
    const x = a?.nested ?? [],
      y = b?.nested ?? [];
    for (let i = 0; i < Math.max(x.length, y.length); i++)
      filter(
        x[i] ?? null,
        y[i] ?? null,
        key + ".nested." + i,
        label + L(" · влож. ", " · nested ") + (i + 1),
      );
  }
  filter(old.high_pass, now.high_pass, "hp", L("ФВЧ", "High-pass"));
  filter(old.low_pass, now.low_pass, "lp", L("ФНЧ", "Low-pass"));
  const a = old.shaping,
    b = now.shaping;
  if (a && b) {
    scalar(
      "review",
      "tilt",
      L("Наклон", "Tilt"),
      a.tilt_db_per_octave,
      b.tilt_db_per_octave,
      L(" дБ/окт", " dB/oct"),
      L("наклон цели изменён", "target tilt changed"),
    );
    scalar(
      a.tilt_db_per_octave || b.tilt_db_per_octave ? "review" : "notice",
      "pivot",
      L("Опора наклона", "Tilt reference"),
      a.tilt_ref_freq,
      b.tilt_ref_freq,
      L(" Гц", " Hz"),
    );
    for (const k of ["low_shelf", "high_shelf"] as const)
      if (!sameShelf(a[k], b[k]))
        push(
          "review",
          k,
          k === "low_shelf" ? L("НЧ-полка", "Low shelf") : L("ВЧ-полка", "High shelf"),
          shelf(a[k]),
          shelf(b[k]),
        );
  }
  if (old.reference_level_db != null)
    scalar(
      "review",
      "level",
      L("Уровень", "Level"),
      old.reference_level_db,
      currentLevel,
      " dB",
      L("уровень цели изменён", "target level changed"),
    );
  const zones = (s: Fit) =>
    [...(s.exclusion_zones ?? [])].sort((x, y) => x.startHz - y.startHz || x.endHz - y.endHz);
  const prev = zones(old),
    next = zones(now);
  const zoneText = (v: typeof prev) =>
    v.map((z) => number(z.startHz) + "–" + hz(z.endHz)).join(", ") || none();
  if (
    prev.length !== next.length ||
    prev.some((z, i) => !equal(z.startHz, next[i].startHz) || !equal(z.endHz, next[i].endHz))
  )
    push("review", "exclusions", L("Исключения", "Exclusions"), zoneText(prev), zoneText(next));
  const x = old.fit,
    y = now.fit;
  if (x && y) {
    const mode = (v: boolean) => (v ? "Hybrid" : "Standard");
    if (x.hybrid !== y.hybrid) push("review", "hybrid", L("Режим", "Mode"), mode(x.hybrid), mode(y.hybrid));
    if (x.smooth !== y.smooth)
      push("review", "smooth", L("Сглаживание", "Smoothing"), flag(x.smooth), flag(y.smooth));
    const range = (v: typeof x.range) => (v ? number(v[0]) + "–" + hz(v[1]) : L("Авто", "Auto"));
    if (range(x.range) !== range(y.range))
      push("review", "range", L("Диапазон", "Range"), range(x.range), range(y.range));
    scalar("review", "floor", L("Порог", "Floor"), x.floor, y.floor, " dB");
    scalar("review", "boost_floor", L("Подъём до", "Boost floor"), x.boost_floor, y.boost_floor, " dB");
    scalar("notice", "max_filters", L("Лимит фильтров", "Max filters"), x.max_filters, y.max_filters);
    scalar("notice", "tolerance", L("Допуск", "Tolerance"), x.tolerance, y.tolerance, " dB");
    scalar(
      "notice",
      "regularization",
      L("Регуляризация", "Regularization"),
      x.regularization,
      y.regularization,
    );
    scalar("notice", "taps", L("Длина FIR", "FIR length"), x.taps, y.taps);
  }
  return result.sort((a, b) => priority[b.level] - priority[a.level]);
}
