"""Replica layouts for validation bank v2 (docs/superpowers/specs/2026-11-04-validation-bank-v2-design.md).

A replica = a fully observed training recording (`source`) masked like a real test day (`like`): same forecast nows
(+ `shift` minutes), the listed cameras hidden, test-like missing gaps. A and B are the original two replicas.
Short pieces (S1-S4) are pooled as one "short" source day when scoring.
"""
from dataclasses import dataclass

FRI, SAT = "20260918_1100", "20260919_1100"


@dataclass(frozen=True)
class Layout:
    tag: str
    source: str
    like: str
    hidden: tuple
    shift: int = 0
    seed: int = 0
    short: bool = False


LAYOUTS = [
    Layout("A", "20260911_1100", FRI, ("cam_B", "cam_G")),
    Layout("B", "20260912_1100", SAT, ("cam_D",)),
    Layout("C", "20260911_1100", SAT, ("cam_D",)),
    Layout("D", "20260912_1100", FRI, ("cam_B", "cam_G")),
    Layout("E", "20260911_1100", FRI, ("cam_B", "cam_G"), shift=15),
    Layout("F", "20260912_1100", SAT, ("cam_D",), shift=15),
    Layout("S1", "20260904_1105", FRI, ("cam_B",), short=True),
    Layout("S2", "20260905_0426", FRI, ("cam_G",), short=True),
    Layout("S3", "20260905_1124", FRI, ("cam_D",), short=True),
    Layout("S4", "20260905_1900", FRI, ("cam_B",), short=True),
]
BY_TAG = {l.tag: l for l in LAYOUTS}
