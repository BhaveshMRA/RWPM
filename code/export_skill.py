"""export_skill - write a skill of the release as a folder with its SKILL.md, e.g. to query find_relatives.

    python export_skill.py <content hash or prefix> [--out demo] [--db path/to/agent_skills_release.db]

With --db, the file is written byte for byte from the GitSkills database (find_relatives then reports
that this exact file occurs in the release). Without it, the SKILL.md is rebuilt from the work folder of a
full-pipeline run (front-matter name and description plus body), which is enough for find_relatives.
The folder is named like the skill's own folder, because find_relatives uses the folder name as a feature.
"""
import argparse
import sqlite3
from pathlib import Path

from common import WORK

ap = argparse.ArgumentParser()
ap.add_argument("sha", help="content hash (file_sha) of the skill, or a unique prefix of it")
ap.add_argument("--out", default="demo")
ap.add_argument("--db", help="GitSkills database, to export the exact original file")
args = ap.parse_args()

con = sqlite3.connect(f"file:{WORK / 'full_skills.db'}?mode=ro", uri=True)
rows = con.execute("SELECT sha, name, description, body, dirname, repo FROM skills WHERE sha LIKE ?", (args.sha + "%",)).fetchall()
if len(rows) != 1:
    raise SystemExit(f"{len(rows)} skills match '{args.sha}'; give a longer prefix")
sha, name, description, body, dirname, repo = rows[0]
folder = Path(args.out) / (dirname or name or sha[:12])
folder.mkdir(parents=True, exist_ok=True)
if args.db:
    raw = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True).execute(
        "SELECT content FROM artifacts WHERE file_sha = ? AND content IS NOT NULL LIMIT 1", (sha,)).fetchone()
    if raw is None:
        raise SystemExit(f"{sha} has no content in {args.db}")
    (folder / "SKILL.md").write_bytes(raw[0].encode("utf-8"))
else:
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}", encoding="utf-8")
print(f"{folder / 'SKILL.md'}  ({name}, from {repo}{', exact file' if args.db else ', rebuilt'})")
