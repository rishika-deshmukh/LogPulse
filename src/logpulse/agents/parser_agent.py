"""Agent 1 - Log Parser & Profiler: ingest -> Drain3 -> Parquet -> profile, key events, baselines."""
from __future__ import annotations

from pathlib import Path

from ..explore import explore_dataset
from ..llm import narrate
from ..models import AgentTrace, DatasetProfile
from ..storage import build_dataset, dataset_dir, load_profile, slugify
from .base import Agent, RunContext


def resolve_target(name_or_path: str, ctx: RunContext) -> tuple[str, Path | None]:
    """'bgl' -> (bgl, raw dir or None if already parsed); a file/dir path -> (slug, path)."""
    p = Path(name_or_path)
    if p.exists():
        return slugify(p.stem if p.is_file() else p.name), p
    name = slugify(name_or_path)
    raw = ctx.settings.raw_dir
    if raw.exists():
        for cand in raw.iterdir():  # case-insensitive (data/raw/OpenStack, data/raw/BGL)
            if cand.is_dir() and cand.name.lower() == name:
                return name, cand
    return name, None


class ParserAgent(Agent):
    name = "log_parser"

    def __init__(self, targets: list[str], reparse: bool = False, max_lines: int | None = None):
        self.targets = targets
        self.reparse = reparse
        self.max_lines = max_lines

    def execute(self, ctx: RunContext, tr: AgentTrace) -> None:
        profiles: dict[str, DatasetProfile] = {}
        explores: dict[str, dict] = {}
        narratives: dict[str, str] = {}
        for t in self.targets:
            name, src = resolve_target(t, ctx)
            ds = dataset_dir(ctx.processed_dir, name)
            if (ds / "profile.json").exists() and not self.reparse:
                prof = load_profile(ds)
                tr.notes.append(f"{name}: reused parsed Parquet ({prof.total_lines:,} lines)")
            elif src is not None:
                prof = build_dataset(src, dataset=name, processed_dir=ctx.processed_dir,
                                     chunk_lines=ctx.settings.logpulse_chunk_lines, max_lines=self.max_lines)
                tr.notes.append(f"{name}: parsed {prof.total_lines:,} lines in {prof.parse_seconds}s")
            else:
                raise FileNotFoundError(f"{t}: not a file/dir and no data/raw/{name} (run `logpulse download`)")
            rep = explore_dataset(ds, out_dir=ctx.output_dir / "explore")
            profiles[name], explores[name] = prof, rep
            ctx.ds_dirs[name] = ds
            if name not in ctx.datasets:
                ctx.datasets.append(name)
            facts = {
                "dataset": name, "format": prof.log_format.value, "lines": prof.total_lines,
                "unparsed_lines": prof.unparsed_lines, "templates": prof.template_count,
                "time_start": str(prof.time_start), "time_end": str(prof.time_end),
                "levels": prof.levels, "top_services": dict(list(prof.services.items())[:5]),
                "key_event_totals": rep["key_event_totals"],
                "top_templates": [{"count": x["count"], "template": x["template"][:120]} for x in rep["top_templates"][:5]],
                "labelled_anomalous": prof.labelled_anomalous,
            }
            res = narrate(ctx.llm, "Describe this log dataset for an on-call engineer: what system it is, its volume, "
                                   "time span, dominant message types and what stands out in the key events.", facts, 90)
            self.record_llm(tr, res)
            if res.text:
                narratives[name] = res.text
        ctx.state["profiles"] = profiles
        ctx.state["explore"] = explores
        ctx.state["profile_narratives"] = narratives
        tr.outputs = {"datasets": list(profiles), "lines": {k: v.total_lines for k, v in profiles.items()},
                      "templates": {k: v.template_count for k, v in profiles.items()}}
