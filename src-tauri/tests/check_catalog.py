"""Require successful responses through the chosen transport for the whole Studio catalog."""
import json
import re
from pathlib import Path
import sys

tools = json.loads((Path(__file__).resolve().parents[2] / "src/mcp/tools.json").read_text())
expected = {tool["name"] for tool in tools}
seen = set()
disk = 0
errors = set()
rates = set()
# Vitest on GitHub Actions emits ANSI SGR around numeric WAV metadata.
# Keep the same strict numeric and catalog checks for both log formats.
sgr = re.compile(r"\x1b\[[0-9;]*m")
for raw in Path(sys.argv[1]).read_text().splitlines():
    line = sgr.sub("", raw)
    if "PF_CASE [" in line:
        name, status, *_ = json.JSONDecoder().raw_decode(line.split("PF_CASE ", 1)[1])[0]
        if status == "ok":
            seen.add(name)
        elif status == "error":
            errors.add(name)
    if "PF_DISK export_fir_wav" in line:
        disk += 1
        rates.add(int(line.split("PF_DISK export_fir_wav ",1)[1].split()[1]))
for name in ("crossover_edit", "crossover_repair", "bands_edit", "project_save", "preview_apply"):
    if name not in errors:
        raise SystemExit(f"Missing explicit refusal: {name}")
if seen != expected or disk != 8 or rates != {48000, 96000}:
    raise SystemExit(f"Missing {sorted(expected - seen)}, unexpected {sorted(seen - expected)}, WAV {disk}")
print(f"{len(seen)} commands verified, {disk} WAVs")
