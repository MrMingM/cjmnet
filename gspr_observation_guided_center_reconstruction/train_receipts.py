"""Compact, streamed audit of actual student frames and paired teacher files."""
import gzip
import json
import os


def recorded(loader, directory):
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / "samples.jsonl.gz"
    partial = directory / "samples.partial"
    with gzip.open(partial, "wt", encoding="utf-8") as stream:
        for step, batch in enumerate(loader, 1):
            _, _, audit, sides, _ = batch
            records = [
                {
                    k: s[k]
                    for k in (
                        "frame",
                        "requested",
                        "attempts",
                        "rosters",
                        "conditions",
                        "ids",
                        "fallback",
                        "files",
                        "student_trace",
                        "pair_hash",
                    )
                }
                for s in sides
            ]
            stream.write(
                json.dumps(
                    dict(step=step, student_sha=audit["batch"], samples=records),
                    ensure_ascii=True,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            yield batch
    os.replace(partial, dest)
