"""Implicit satisfaction signals of a voice conversation, computed from the log alone.

Length is one signal among several (Oguz: the longest conversation is not always the best).
Turn-taking signals are the ones speech RL work rewards (pauses, backchannels, interruptions),
so the same numbers can later be rewards for the AI characters.
Names, per person:
    duration_s            session length
    talk_share            this person's speech time / all speech time
    balance               1 - |share_a - share_b|, same for both people
    overlap_s             seconds both spoke at once
    backchannels          short (< 1 s) utterances made while the other was speaking
    interruptions         longer utterances started while the other was speaking
    response_gap_s        mean silence before this person took the turn
    utterances            number of utterances
    ended_session         1 if this person hung up
"""

from __future__ import annotations

from circles.contracts import EventKind, SatisfactionSignal, SignalSource
from circles.interactions import SessionRecord

BACKCHANNEL_MAX_S = 1.0


def _utterances(rec: SessionRecord) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {p.person_id: [] for p in rec.session.participants}
    for e in rec.events:
        if e.kind == EventKind.UTTERANCE and e.speaker_id in out:
            out[e.speaker_id].append((e.payload["start_s"], e.payload["end_s"]))
    return out


def _during(t: float, spans: list[tuple[float, float]]) -> bool:
    return any(s < t < e for s, e in spans)


def implicit_signals(rec: SessionRecord) -> list[SatisfactionSignal]:
    sid = rec.session.session_id
    utt = _utterances(rec)
    people = list(utt)
    end_evt = next((e for e in rec.events if e.kind == EventKind.SESSION_END), None)
    times = [e for spans in utt.values() for _, e in spans]
    duration = max(times, default=0.0)
    talk = {p: sum(e - s for s, e in utt[p]) for p in people}
    total = sum(talk.values()) or 1.0
    shares = {p: talk[p] / total for p in people}
    balance = 1.0 - abs(shares[people[0]] - shares[people[1]]) if len(people) == 2 else 1.0
    out = []

    def add(p, name, v):
        out.append(SatisfactionSignal(sid, p, name, float(v), SignalSource.IMPLICIT))

    for p in people:
        others = [span for q in people if q != p for span in utt[q]]
        overlap = sum(max(0.0, min(e, oe) - max(s, os_)) for s, e in utt[p] for os_, oe in others)
        bc = sum(1 for s, e in utt[p] if _during(s, others) and e - s < BACKCHANNEL_MAX_S)
        intr = sum(1 for s, e in utt[p] if _during(s, others) and e - s >= BACKCHANNEL_MAX_S)
        gaps = []
        for s, _ in utt[p]:
            prev = [oe for _, oe in others if oe <= s]
            if prev and not _during(s, others):
                gaps.append(s - max(prev))
        add(p, "duration_s", duration)
        add(p, "talk_share", shares[p])
        add(p, "balance", balance)
        add(p, "overlap_s", overlap)
        add(p, "backchannels", bc)
        add(p, "interruptions", intr)
        add(p, "response_gap_s", sum(gaps) / len(gaps) if gaps else 0.0)
        add(p, "utterances", len(utt[p]))
        add(p, "ended_session", 1.0 if end_evt and end_evt.payload.get("ended_by") == p else 0.0)
    return out
