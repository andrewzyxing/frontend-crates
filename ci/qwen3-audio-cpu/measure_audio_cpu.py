"""Compare two release probes on one CPU, plus a pinned Python Whisper reference."""
import array
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import wave

BASE, HEAD, WORK = map(Path, sys.argv[1:4])
WORK.mkdir(exist_ok=True)
SAMPLES = {"short": 16_000, "full": 480_000, "golden": 16_001}


def wav_path(name):
    return WORK / f"{name}.wav"


def make_wav(name, count):
    if name == "golden":
        signal = array.array("h", ((i % 251) * 16 - 2000 for i in range(count)))
    else:
        # Seeded broadband PCM exercises all mel bins over the full clip.
        signal = array.array("h")
        state = 42
        for _ in range(count):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            signal.append((state >> 16) - 32768)
    with wave.open(str(wav_path(name)), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(signal.tobytes())


def floats(data):
    values = array.array("f")
    values.frombytes(data)
    return values


def delta(measured, expected):
    assert len(measured) == len(expected)
    diffs = [abs(x - y) for x, y in zip(measured, expected)]
    assert all(map(math.isfinite, diffs))
    return {"max_abs": max(diffs), "rms": math.sqrt(math.fsum(x * x for x in diffs) / len(diffs))}


def check_tolerance(result, max_abs, rms):
    assert result["max_abs"] <= max_abs and result["rms"] <= rms, result


def dump(name, binary, variant):
    prefix = WORK / f"{variant}-{name}"
    token_count = int(subprocess.check_output([binary, "dump", wav_path(name), prefix], text=True))
    mask = prefix.with_suffix(".mask").read_bytes()
    frames = (SAMPLES[name] + 159) // 160
    expected_tokens = (frames // 100) * 13 + ((frames % 100) + 7) // 8
    assert token_count == expected_tokens
    assert mask == struct.pack("<q", 1) * frames + struct.pack("<q", 0) * (3000 - frames)
    return floats(prefix.with_suffix(".f32le").read_bytes()), hashlib.sha256(mask).hexdigest()


def compare():
    record = json.loads((WORK / "reference.json").read_text())
    golden_head = floats((WORK / "reference.f32le").read_bytes())
    kept = record["stored_frames"]
    assert len(golden_head) == 128 * kept
    assert record["samples"] == SAMPLES["golden"]
    golden = array.array("f")
    for mel in range(128):
        golden.extend(golden_head[mel * kept : (mel + 1) * kept])
        golden.extend([record["padding_value"]] * (3000 - kept))
    results = {}
    for name in SAMPLES:
        values = {}
        for variant, binary in [("base", BASE), ("head", HEAD)]:
            values[variant], mask = dump(name, binary, variant)
            if name == "golden":
                assert mask == record["mask_sha256"]
                error = delta(values[variant], golden)
                results[f"{variant}_vs_python_golden"] = error
                check_tolerance(error, record["max_abs_error"], record["rms_error"])
        error = delta(values["head"], values["base"])
        results[f"{name}_head_vs_base"] = error
        check_tolerance(error, record["max_abs_error"], record["rms_error"])
    return results


def measure():
    results = {}
    for name in ["short", "full"]:
        runs = {"base": [], "head": []}
        # Six paired blocks, switching the first revision every block.
        for block in range(6):
            variants = [("base", BASE), ("head", HEAD)]
            if block % 2 == 1:
                variants.reverse()
            for variant, binary in variants:
                lines = subprocess.check_output([binary, "measure", wav_path(name)], text=True)
                samples = [int(value) / 1e6 for value in lines.splitlines()]
                assert len(samples) == 5 and all(t > 0 for t in samples)
                runs[variant].extend(samples)
        medians = {variant: statistics.median(raw) for variant, raw in runs.items()}
        results[name] = {
            "samples_ms": runs,
            "median_ms": medians,
            "speedup": medians["base"] / medians["head"],
            "latency_reduction_percent": 100 * (1 - medians["head"] / medians["base"]),
        }
    return results


assert sys.byteorder == "little"
cpus = os.sched_getaffinity(0)
cpu = min(cpus)
os.sched_setaffinity(0, {cpu})
for name, count in SAMPLES.items():
    make_wav(name, count)
report = {"cpu": cpu, "parity": compare(), "timings": measure()}
(WORK / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2), flush=True)
