# STT engine measurements: Parakeet TDT 0.6B v2

Host: AMD Ryzen 5 PRO 5650GE (6C/12T, Zen 3), 64 GB DDR4-3200, AVX2/FMA3,
no AVX-512. Deployment: `ghcr.io/tboby/wyoming-onnx-asr`, model
`nemo-parakeet-tdt-0.6b-v2`, fp32, ONNX Runtime 1.22.1 CPU execution provider,
6 intra-op threads.

These numbers exist so the engine choice is not re-litigated. Nothing tested
beat Parakeet on this CPU; fp32 is the right precision.

## Throughput

| Clip length | Latency | Speed |
|-------------|---------|-------|
| 5.6 s | 0.432 s | 13.0x realtime |
| 2.825 s | 292 ms | 9.67x realtime |
| 9.2 s | 0.587 s | ~15.7x realtime |
| 16.8 s | 1.013 s | ~16.6x realtime |

Short clips are dominated by fixed overhead; longer clips settle near 16x.
The encoder accounts for **73%** of total inference time.

Production adds **~90-100 ms** of overhead per request for the temp-WAV
round-trip that the Wyoming wrapper performs before invoking the model. That
overhead is in the wrapper, not in Parakeet.

## What lost, and by how much

| Alternative | Result vs Parakeet fp32 |
|-------------|-------------------------|
| whisper-base ONNX | 1.5x slower |
| faster-whisper small.en int8 | 3.4x slower |
| 12 threads (hyperthreads) | 2.2x slower |
| fp16 | 1.9x slower |
| int8 dynamic | only 2-4% faster |

### fp16

fp16 produced 894 cast nodes; the CPU has no AVX-512-FP16, so casts dominate.
RSS grew from 2.5 GB to 4.0 GB. Net: 1.9x slower and more memory. Discard.

### int8 dynamic

Only 2-4% faster, but 2.5x less RSS (999 MB vs 2548 MB). Tempting for memory,
not worth it for speed. Quantization caveats found the hard way:

- `per_channel=True` **silently destroys the model** (garbage output, no load
  error);
- quantizing `Conv` produces a model that **fails to load**;
- the only combination that works is `per_channel=False`, restricted to
  `MatMul,Gemm`.

Even then the gain is noise. Keep fp32.

### Thread count

6 threads (one per physical core) is fastest. 12 threads oversubscribes the
6 physical cores and is 2.2x slower.

## Conclusion

Keep Parakeet TDT 0.6B v2, fp32, ONNX Runtime CPU EP, 6 threads. There is no
meaningful performance left on the table for this host without a different
accelerator.
