import asyncio
import json

import numpy as np
import pytest

import audio.convo_audio  # noqa: F401  (puts the contracts on the path)
from audio.convo_audio import FRAME_SAMPLES
from audio.convo_audio.adapters import AdapterRegistry, adapter_vector, finetune_config
from audio.convo_audio.audio import from_bytes, read_wav, to_bytes
from audio.convo_audio.backends import MockBackend, Voice, get_backend
from audio.convo_audio.demo import run
from audio.convo_audio.engine import AudioEngine
from audio.convo_audio.intent import HashingEncoder, IntentTracker
from circles.contracts import Modality, Participant, ParticipantKind, Session
from circles.interactions import read_sessions


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    return root, run(root)


def test_demo_logs_shared_format(demo):
    root, out = demo
    rec = next(read_sessions(root / "logs"))
    assert rec.session.modality == Modality.AUDIO
    kinds = [e.kind.value for e in rec.events]
    assert kinds[0] == "session_start" and kinds[-1] == "session_end"
    assert [e.seq for e in rec.events] == list(range(1, len(rec.events) + 1))
    for e in rec.events:  # platform rule: no inline audio, only blob references
        assert "audio" not in e.payload
        if e.kind.value in ("utterance", "media_chunk"):
            assert e.payload["blob_uri"].startswith("blob://")
    speakers = {u[0] for u in out["utterances"]}
    assert speakers == {"person_alice", "agent_guide"}


def test_signals_capture_turn_taking(demo):
    _, out = demo
    s = out["signals"]
    assert s["person_alice.backchannels"] >= 1
    assert abs(s["person_alice.talk_share"] + s["agent_guide.talk_share"] - 1) < 1e-6
    assert s["person_alice.ended_session"] == 1 and s["agent_guide.ended_session"] == 0
    assert 0 <= s["person_alice.balance"] <= 1


def test_export_swaps_channels_and_matches_moshi_finetune(demo):
    root, out = demo
    assert out["exported"] == {"person_alice": 1, "agent_guide": 1}
    a = json.loads((root / "train/person_alice/manifest.jsonl").read_text().splitlines()[0])
    g = json.loads((root / "train/agent_guide/manifest.jsonl").read_text().splitlines()[0])
    wa, _ = read_wav(a["path"])
    wg, _ = read_wav(g["path"])
    assert wa.shape[1] == 2 and wa.shape == wg.shape
    assert np.allclose(wa[:, 0], wg[:, 1]) and np.allclose(wa[:, 1], wg[:, 0])
    al = json.loads((root / "train/agent_guide" / (a["path"].split("/")[-1][:-4] + ".json"))
                    .read_text())["alignments"]
    word, (s, e), who = al[0]
    assert isinstance(word, str) and s < e and who == "SPEAKER_MAIN"


def test_export_requires_consent(tmp_path):
    root = tmp_path
    run(root)
    # rewrite the session line without consent and re-export
    f = next((root / "logs").glob("*/*.jsonl"))
    lines = f.read_text().splitlines()
    first = json.loads(lines[0])
    first["data"]["meta"]["consent"] = {}
    f.write_text("\n".join([json.dumps(first)] + lines[1:]) + "\n")
    from audio.convo_audio.dataset import export_moshi_finetune
    counts = export_moshi_finetune(root / "logs", root / "blobs", root / "train2")
    assert counts == {"agent_guide": 1}


def test_engine_stream_bytes_roundtrip():
    s = Session([Participant("h"), Participant("a", ParticipantKind.AGENT)], Modality.AUDIO)
    eng = AudioEngine(MockBackend())

    async def go():
        await eng.open(s, "a", Voice("v", role_prompt="hi"))

        async def frames():
            for i in range(30):
                amp = 0.1 if i < 10 else 0.0
                yield to_bytes(amp * np.ones(FRAME_SAMPLES, np.float32))

        return [from_bytes(b) async for b in eng.stream(frames())]

    out = asyncio.run(go())
    assert len(out) == 30 and all(len(x) == FRAME_SAMPLES for x in out)
    loud = [np.sqrt(np.mean(x ** 2)) > 0.02 for x in out]
    assert not any(loud[:10]) and any(loud[10:])  # listens first, then answers


def test_intent_decays_toward_recent_topic():
    tr = IntentTracker(HashingEncoder(), half_life_s=10)
    enc = tr.encoder
    tr.update("p", "football match tonight", ts=0)
    tr.update("p", "cooking pasta recipe", ts=100)
    v = np.array(tr.current("p").vector)
    assert v @ enc.encode("cooking pasta recipe") > v @ enc.encode("football match tonight")
    assert tr.current("p").is_fresh(at=100 + 60)


def test_adapter_registry_versions_and_vectors(tmp_path):
    reg = AdapterRegistry(tmp_path)
    rng = np.random.default_rng(1)
    b1 = {"l0.B": rng.standard_normal((64, 4)), "l1.B": rng.standard_normal((64, 4))}
    e1 = reg.register("p", "file://a1", "base", 4, b1)
    e2 = reg.register("p", "file://a2", "base", 4, {k: v + 0.01 for k, v in b1.items()})
    assert (e1.version, e2.version) == (1, 2) and reg.latest("p").adapter_uri == "file://a2"
    assert e1.kind == "lora" and e1.modality == "audio" and len(e1.vector) == 128
    near = np.corrcoef(e1.vector, e2.vector)[0, 1]
    far = np.corrcoef(e1.vector, adapter_vector(
        {k: rng.standard_normal(v.shape) for k, v in b1.items()}))[0, 1]
    assert near > 0.99 and abs(far) < 0.5


def test_finetune_config_has_required_keys():
    y = finetune_config("p", "/m.jsonl", "/run", rank=8)
    for key in ("train_data: '/m.jsonl'", "rank: 8", "save_adapters: true", "run_dir: '/run'",
                "full_finetuning: false"):
        assert key in y


def test_unknown_backend():
    with pytest.raises(ValueError):
        get_backend("nope")
