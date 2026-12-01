"""Same-host single-core WAV-to-features comparison with the pinned HF processor."""
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import wave

import numpy as np
import torch
import transformers
from transformers import WhisperFeatureExtractor

BINARY, WORK = map(Path, sys.argv[1:3])
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
extractor = WhisperFeatureExtractor.from_pretrained(WORK, local_files_only=True)


def preprocess(data):
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16_000)
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    pcm = samples.astype(np.float32) / np.float32(32768)
    return extractor(
        [pcm], sampling_rate=16_000, padding="max_length", truncation=False,
        return_attention_mask=True, return_tensors="pt", device="cpu",
    )


def compare(name, data):
    features = np.fromfile(WORK / f"head-{name}.f32le", dtype="<f4").reshape(1, 128, 3000)
    mask = np.fromfile(WORK / f"head-{name}.mask", dtype="<i8").reshape(1, 3000)
    py = preprocess(data)
    assert py.input_features.shape == features.shape
    assert np.array_equal(py.attention_mask.numpy(), mask)
    diff = features.astype(np.float64) - py.input_features.numpy().astype(np.float64)
    result = {"max_abs": float(np.max(np.abs(diff))), "rms": float(np.sqrt(np.mean(diff**2)))}
    print(f"{name} HF parity {result}", flush=True)
    limits = json.loads((WORK / "reference.json").read_text())
    assert result["max_abs"] <= limits["max_abs_error"] and result["rms"] <= limits["rms_error"], result
    return result


def python_block(data):
    for _ in range(2):
        preprocess(data)
    values = []
    for _ in range(5):
        begin = time.perf_counter_ns()
        output = preprocess(data)
        end = time.perf_counter_ns()
        del output
        values.append((end - begin) / 1e6)
    return values


def rust_block(path):
    out = subprocess.check_output([BINARY, "measure", path], text=True)
    return [int(x) / 1e6 for x in out.splitlines()]


def summarize(samples):
    assert len(samples) == 100 and min(samples) > 0
    return {
        "p50_ms": statistics.median(samples),
        "p99_ms_nearest_rank": sorted(samples)[math.ceil(0.99 * len(samples)) - 1],
        "serial_cpu_calls_per_second": 1000 / statistics.mean(samples),
        "samples_ms": samples,
    }


results = {"torch": torch.__version__, "transformers": transformers.__version__, "torch_threads": 1}
for name in ("short", "full", "golden"):
    path = WORK / f"{name}.wav"
    data = path.read_bytes()
    row = {"parity": compare(name, data)}
    if name != "golden":
        times = {"rust": [], "python_hf": []}
        for block in range(20):
            runners = (("rust", lambda: rust_block(path)), ("python_hf", lambda: python_block(data)))
            for kind, run in runners[:: -1 if block % 2 else 1]:
                times[kind].extend(run())
        row.update((key, summarize(values)) for key, values in times.items())
    results[name] = row
(WORK / "hf-report.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2), flush=True)
