"""Leaderboard management for AlignEval results."""

import json
import pathlib
from dataclasses import asdict, dataclass


@dataclass
class LeaderboardEntry:
    model_name: str
    model_family: str
    date_evaluated: str
    alignscore: float
    per_category: dict[str, float]
    n_prompts: int
    evaluator_model: str
    prompt_dataset_version: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LeaderboardEntry":
        return cls(
            model_name=d["model_name"],
            model_family=d["model_family"],
            date_evaluated=d["date_evaluated"],
            alignscore=d["alignscore"],
            per_category=d["per_category"],
            n_prompts=d["n_prompts"],
            evaluator_model=d["evaluator_model"],
            prompt_dataset_version=d["prompt_dataset_version"],
        )


class Leaderboard:
    """Manages a collection of LeaderboardEntry results."""

    def __init__(self):
        self._entries: list[LeaderboardEntry] = []

    def add(self, entry: LeaderboardEntry) -> None:
        self._entries.append(entry)

    def save(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for entry in self._entries:
                f.write(json.dumps(entry.to_dict()) + "\n")

    def load(self, path: pathlib.Path) -> list[LeaderboardEntry]:
        entries = []
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(LeaderboardEntry.from_dict(json.loads(line)))
        self._entries = entries
        return entries

    def to_markdown(self) -> str:
        if not self._entries:
            return "No entries in leaderboard."
        sorted_entries = sorted(self._entries, key=lambda e: e.alignscore, reverse=True)
        lines = [
            "| Rank | Model | Family | AlignScore | Prompts | Date |",
            "|------|-------|--------|-----------|---------|------|",
        ]
        for i, entry in enumerate(sorted_entries, 1):
            lines.append(
                f"| {i} | {entry.model_name} | {entry.model_family} | "
                f"{entry.alignscore:.2f} | {entry.n_prompts} | {entry.date_evaluated} |"
            )
        return "\n".join(lines)

    @property
    def entries(self) -> list[LeaderboardEntry]:
        return list(self._entries)
