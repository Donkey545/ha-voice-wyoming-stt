# ha-voice-wyoming-stt

Wyoming speech-to-text for Home Assistant Assist, running NVIDIA Parakeet TDT
0.6B v2 (fp32) through ONNX Runtime on the CPU.

- Image: `ghcr.io/tboby/wyoming-onnx-asr:latest` (see pinning warning below)
- Model: `nemo-parakeet-tdt-0.6b-v2`, English
- Runtime: ONNX Runtime 1.22.1, CPU execution provider, 6 threads
- Endpoint: `tcp://<host>:10300`
- Weights: host `/home/dlopriore/parak`, mounted at `/data`

This project has no patch. It captures the deployment exactly as it runs and the
measurements behind the engine choice. Numbers live in
[docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

## Why Parakeet instead of Whisper

Measured on this host (Ryzen 5 PRO 5650GE, 6C/12T, AVX2, no AVX-512):

- Parakeet fp32 transcribes a 5.6 s clip in 0.432 s (13.0x realtime), and longer
  clips near 16x.
- whisper-base ONNX was 1.5x slower.
- faster-whisper small.en int8 was 3.4x slower.
- fp16 was 1.9x slower and used more memory (no AVX-512-FP16; 894 cast nodes).
- int8 dynamic was only 2-4% faster, and its 2.5x RSS saving is not worth the
  quantization fragility (`per_channel=True` silently corrupts the model, `Conv`
  quantization refuses to load).

Nothing beat Parakeet. Keep fp32.

## Deploy

The compose file models the running container `optimistic_bouman`:

```bash
cd /home/dlopriore/git/ha-voice-wyoming-stt
docker compose up -d
```

Equivalent plain `docker run`:

```bash
docker run -d --restart unless-stopped -p 10300:10300 \
  -v /home/dlopriore/parak:/data --name wyoming-onnx-asr \
  ghcr.io/tboby/wyoming-onnx-asr:latest \
  --uri tcp://*:10300 --model-en nemo-parakeet-tdt-0.6b-v2
```

> **Pin the image in production.** The tag `:latest` is unpinned and can move.
> The digest recorded from this host was
> `sha256:5c1b759f878e4e3aeaa3848b72412170cc78fc697cbc7ada2c41833f18731215`.
> Verify and rewrite it with:
>
> ```bash
> docker inspect --format '{{index .RepoDigests 0}}' ghcr.io/tboby/wyoming-onnx-asr:latest
> ```
>
> Then use `ghcr.io/tboby/wyoming-onnx-asr@sha256:...` in `compose.yaml`.
> Back up `/home/dlopriore/parak` along with this repository; the image does not
> contain the model weights.

Point the Home Assistant Wyoming integration at `<host>:10300`.

## Benchmark it

Wyoming framing is: one JSON header line ending in `\n`, then optional
`data_length` bytes of JSON data, then optional `payload_length` bytes of binary
payload (PCM for audio chunks).

Speech-to-text flow:

```text
-> transcribe            (optional; model/language selection)
-> audio-start           {"rate":16000,"width":2,"channels":1}
-> audio-chunk ...       payload = raw little-endian PCM
-> audio-stop
<- transcript            {"type":"transcript","data":{"text":"..."}}
```

Streaming servers may emit `transcript-start` / `transcript-chunk` before the
final `transcript`; wait for `transcript` for a simple benchmark.

The script below sends a 16 kHz mono WAV and reports latency from `audio-stop`
to the final transcript (this includes the wrapper's ~90-100 ms temp-WAV
round-trip, unlike the model-only numbers in MEASUREMENTS.md):

```bash
python3 - <<'PY'
import json, socket, time, wave

HOST, PORT = "127.0.0.1", 10300
WAV = "clip.wav"

def read_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf

def read_event(sock):
    line = b""
    while not line.endswith(b"\n"):
        chunk = sock.recv(1)
        if not chunk:
            raise EOFError
        line += chunk
    hdr = json.loads(line)
    data = {}
    if hdr.get("data_length"):
        data = json.loads(read_exact(sock, hdr["data_length"]))
    payload = read_exact(sock, hdr["payload_length"]) if hdr.get("payload_length") else None
    return hdr["type"], data, payload

def send_event(sock, typ, data=None, payload=None):
    hdr = {"type": typ}
    data_bytes = json.dumps(data).encode() if data else b""
    if data_bytes:
        hdr["data_length"] = len(data_bytes)
    if payload:
        hdr["payload_length"] = len(payload)
    sock.sendall(json.dumps(hdr).encode() + b"\n" + data_bytes + (payload or b""))

with wave.open(WAV, "rb") as w:
    rate, width, channels = w.getframerate(), w.getsampwidth(), w.getnchannels()
    pcm = w.readframes(w.getnframes())
assert width == 2 and channels == 1, "use 16-bit mono PCM"

sock = socket.create_connection((HOST, PORT), timeout=120)
send_event(sock, "transcribe")
send_event(sock, "audio-start", {"rate": rate, "width": width, "channels": channels})
for off in range(0, len(pcm), 4096):
    send_event(sock, "audio-chunk",
               {"rate": rate, "width": width, "channels": channels},
               pcm[off:off + 4096])

t0 = time.perf_counter()
send_event(sock, "audio-stop")

while True:
    typ, data, _ = read_event(sock)
    if typ == "transcript":
        dt = time.perf_counter() - t0
        print("transcript: %r" % data.get("text"))
        print("latency: %.3f s (%.1fx realtime)" % (dt, (len(pcm) / (rate * width)) / dt))
        break
    if typ == "error":
        raise SystemExit(data)
sock.close()
PY
```

Reference results on this host: 5.6 s clip -> 0.432 s (13.0x); 2.825 s ->
292 ms (9.67x); 9.2 s -> 0.587 s; 16.8 s -> 1.013 s.
