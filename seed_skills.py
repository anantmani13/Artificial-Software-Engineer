"""Seed Pinecone skill memory with verified HTML apps from outputs/."""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.config import OUTPUTS_DIR
from src.vector_store import PineconeSkillStore, SkillDocument


def seed_from_outputs(outputs_dir: Path | None = None) -> int:
    root = outputs_dir or OUTPUTS_DIR
    store = PineconeSkillStore()
    count = 0

    for html_file in sorted(root.glob("*/index.html")):
        slug = html_file.parent.name
        title = slug.replace("-", " ").title()
        html_code = html_file.read_text(encoding="utf-8")
        doc_id = hashlib.sha1(slug.encode("utf-8")).hexdigest()[:16]

        doc = SkillDocument(
            id=doc_id,
            title=title,
            request=f"Build a {title.lower()}",
            snippet=html_code[:3800],
            tags=[slug],
        )
        store.add_skill(doc)
        print(f"  [seeded] {slug} -> id={doc_id} ({len(html_code)} bytes)")
        count += 1

    print(f"\nDone! Seeded {count} skill(s) into Pinecone index '{store.index_name}'.")
    return count


if __name__ == "__main__":
    seed_from_outputs()
