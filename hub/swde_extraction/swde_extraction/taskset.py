import gzip
import json
from pathlib import Path

import verifiers.v1 as vf

from swde_extraction.grader import score

DATA = Path(__file__).parent / "data"
PROMPT = (
    "Extract the following fields from the web page text below.\n"
    "Fields: {fields}\n\n"
    "Return only a JSON object with exactly these keys. Each value is a list of strings copied exactly as they appear in the page. "
    "Use an empty list when a field is not on the page.\n\n"
    "PAGE ({vertical}):\n{context}"
)


class SWDEData(vf.TaskData):
    vertical: str
    site: str
    schema_fields: list[str]
    gold: dict[str, list[str]]
    strict: bool = True


class SWDETask(vf.Task[SWDEData]):
    def _score(self, trace: vf.Trace) -> dict:
        return score(trace.last_reply or "", self.data.gold, self.data.schema_fields, strict=self.data.strict)

    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=1.0)
    async def extraction(self, trace: vf.Trace) -> float:
        return self._score(trace)["reward"]

    @vf.metric
    async def exact(self, trace: vf.Trace) -> float:
        return self._score(trace)["exact"]

    @vf.metric
    async def format_ok(self, trace: vf.Trace) -> float:
        return self._score(trace)["format_ok"]


class SWDEConfig(vf.TasksetConfig):
    split: str = "val"
    strict: bool = True
    verticals: list[str] = []


class SWDETaskset(vf.Taskset[SWDETask, SWDEConfig]):
    def load(self) -> list[SWDETask]:
        rows = map(json.loads, gzip.open(DATA / f"{self.config.split}.jsonl.gz", "rt"))
        return [
            SWDETask(
                SWDEData(
                    id=r["id"],
                    prompt=PROMPT.format(fields=", ".join(r["schema"]), vertical=r["vertical"], context=r["context"]),
                    vertical=r["vertical"],
                    site=r["site"],
                    schema_fields=r["schema"],
                    gold=r["gold"],
                    strict=self.config.strict,
                ),
                self.config.task,
            )
            for r in rows
            if not self.config.verticals or r["vertical"] in self.config.verticals
        ]
