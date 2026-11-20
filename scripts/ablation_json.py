"""docs/ablation_log.md -> docs/ablation_log.json (one record per table row, with its section).
Keep the .md as the source; rerun this after every edit so future sessions can load results programmatically."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEC = {"✅": "kept", "❌": "dropped", "⏳": "pending", "➖": "no effect"}


def main():
    md = (ROOT / "docs" / "ablation_log.md").read_text(encoding="utf-8").splitlines()
    out, section, head = [], None, None
    for line in md:
        if line.startswith("#"):
            section, head = line.lstrip("#").strip(), None
            continue
        if not line.startswith("|"):
            head = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if head is None:
            head = [re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_") or "id" for c in cells]
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        rec = dict(zip(head, cells), section=section)
        text = " ".join(cells)
        rec["status"] = next((v for k, v in DEC.items() if k in text), "info")
        out.append(rec)
    p = ROOT / "docs" / "ablation_log.json"
    p.write_text(json.dumps({"source": "docs/ablation_log.md", "score": "lower is better; 1.0 = host reference",
                             "best_public": "v22fm 0.723", "records": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(out), "records ->", p)


if __name__ == "__main__":
    main()
