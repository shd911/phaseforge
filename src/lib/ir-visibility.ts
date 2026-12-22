/** IR and Step are independent master switches. Include hidden series
 * when turning a group back on, without changing Σ membership. */
export function irGroupToggle(
  entries: readonly {label: string; visible: boolean}[], suffix: "IR" | "Step",
) {
  const indices: number[] = [];
  entries.forEach((e, i) => { if (e.label.endsWith(" " + suffix)) indices.push(i); });
  return { indices, visible: !indices.some(i => entries[i].visible) };
}
