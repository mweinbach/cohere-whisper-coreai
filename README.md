<img src="assets/icon.svg" width="64" height="64" alt="">

# cohere-whisper-coreai

Native Apple Core AI (`.aimodel`) conversion, op fusion, mixed-bit LUT compression, and zero-dependency **Swift Package + custom Metal runtime** (`CohereTranscribeCoreAI` & `cohere-transcribe`) for **Cohere Transcribe 2.0** (`CohereLabs/cohere-transcribe-2.0`, 2B) and **Cohere Transcribe 2.0 Nano** (`CohereLabs/cohere-transcribe-2.0-nano`, 450M).

## Pre-Converted Core AI Models (Hugging Face)

Download any bundle directly — each repository is ready to load with `CohereTranscriber(bundleURL:)` or `cohere-transcribe --bundle`:

| Model | Compression | Size | Hugging Face |
| --- | --- | ---: | --- |
| **Cohere Transcribe 2.0 Nano** (450M) | Mixed 4/6-bit LUT (`lut_mixed`) | **291 MB** | [`mweinbach1/cohere-transcribe-2.0-nano-coreai-lut-mixed`](https://huggingface.co/mweinbach1/cohere-transcribe-2.0-nano-coreai-lut-mixed) |
| **Cohere Transcribe 2.0 Nano** (450M) | Fused FP16 (+ FP32 align) | 939 MB | [`mweinbach1/cohere-transcribe-2.0-nano-coreai`](https://huggingface.co/mweinbach1/cohere-transcribe-2.0-nano-coreai) |
| **Cohere Transcribe 2.0** (2B) | Mixed 4/6-bit LUT (`lut_mixed`) | **1,183 MB** | [`mweinbach1/cohere-transcribe-2.0-coreai-lut-mixed`](https://huggingface.co/mweinbach1/cohere-transcribe-2.0-coreai-lut-mixed) |
| **Cohere Transcribe 2.0** (2B) | Fused FP16 (+ FP32 align) | 4,337 MB | [`mweinbach1/cohere-transcribe-2.0-coreai`](https://huggingface.co/mweinbach1/cohere-transcribe-2.0-coreai) |

```bash
# Example: download Nano LUT bundle (291 MB)
hf download mweinbach1/cohere-transcribe-2.0-nano-coreai-lut-mixed \
  --local-dir exports/cohere-transcribe-2.0-nano-lut_mixed
```

## Performance (Apple M3 Ultra, macOS 27.2)

Steady-state end-to-end throughput on 10.02 s English audio (including `AVFoundation` audio + `Accelerate` mel spectrogram + Core AI GPU encode + ring-pipelined Metal decode) and 56-case all-14-languages verification (16.3 min of audio across `ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh` × `verbatim`/`clean`):

| Bundle | Size | Python Core AI | **Swift + Metal Runtime** | **Swift + 10 ms Timestamps** | Decode Throughput | Cached Load | 14-Lang (56 cases) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `cohere-transcribe-2.0-nano` (FP16) | 939 MB | 77.2× RT (130 ms) | **198.7× RT (50.4 ms)** | **185.4× RT (54.1 ms)** | **1,036 tok/s** | 0.27 s | **56/56 exact** (0.3 ms mean TS) |
| `cohere-transcribe-2.0-nano-lut_mixed` | **291 MB** | 75.8× RT (132 ms) | **191.7× RT (52.3 ms)** | **178.5× RT (56.1 ms)** | **1,041 tok/s** | **0.25 s** | 174.7× RT agg |
| `cohere-transcribe-2.0` (2B FP16) | 4,337 MB | 36.0× RT (278 ms) | **68.0× RT (147.4 ms)** | **66.2× RT (151.4 ms)** | **511 tok/s** | 0.90 s | **53/56 exact** (0.4 ms mean TS) |
| `cohere-transcribe-2.0-lut_mixed` | **1,183 MB** | 35.3× RT (284 ms) | **64.9× RT (154.3 ms)** | **63.1× RT (158.7 ms)** | **511 tok/s** | **0.31 s** | 59.3× RT agg |

## Custom Swift + Core AI + Metal Architecture

Zero Python, zero PyTorch, and zero external Swift package dependencies at runtime:

- **Stateful In-Place KV Cache + Composite FlashAttention (`SDPA`)**: Decoder updates `key_cache`/`value_cache` in-place via `coreai.slice_update`, fetches only the populated `0..seq_len` prefix, runs externalized Core AI `rms_norm`, `rope`, and `scaled_dot_product_attention`, and computes only the last token's LM head (`[1, 1, 16384]`).
- **Ring-Pipelined GPU Decode (`ComputeStream` + Metal Kernels)**: Shares a single `MTLCommandQueue` between Core AI's `ComputeStream` and custom Metal compute kernels (`argmax_fp16_step` and `compact_cross_kv_fp16`). Keeping `pipelineDepth = 2` steps continuously in flight eliminates CPU↔GPU sync bubbles (3.3× faster decode than Python, >1,000 tok/s on Nano).
- **Bucketed Static-Fusion Encoder & Alignment**: Pads mel frames to a 7-bucket ladder (`[512, 1024, 1536, 2048, 2560, 3072, 4096]`) with `expectFrequentReshapes = false` for full MPSGraph static fusion (~14 ms Nano / ~74 ms 2B) and zero per-clip recompilation, then compacts valid `cross_k`/`cross_v` frames on GPU in ~2 µs for the dynamic decoder (`expectFrequentReshapes = true`).
- **Pre-Allocated `MTLBuffer` Pool & Specialization Cache**: Unified-memory `storageModeShared` buffers are allocated once and reused across transcriptions; `AIModel.specialize(..., cache: .default)` brings repeat cold-start load times down to `0.25–0.31 s`.
- **Native Apple Silicon Front-End & Forced Aligner**:
  - `AudioLoader`: `AVFoundation` audio decoding/resampling (WAV/FLAC/M4A/MP3/CAF -> 16 kHz mono) + energy-based >35 s long-audio chunking.
  - `CohereMelExtractor`: `Accelerate` (`vDSP` radix-2 FFT + `vDSP_mmul` Slaney 128-mel filterbank + `vImage` FP16 conversion) matching Hugging Face `CohereAsrFeatureExtractor` at **110.45 dB PSNR** in **0.59 ms**.
  - `CohereBPETokenizer` / `CohereProcessor`: Pure Swift SentencePiece/BPE loader from `tokenizer.json` with `<0xXX>` byte fallback, real-time UTF-8 streaming delta emitter, and alignment normalizer.
  - `WordTimestampAligner`: Pure Swift 80 ms CTC Viterbi forced aligner + 10 ms dynamic-programming word-boundary refiner (**~1.2 ms** on CPU, 0.3–0.4 ms mean diff vs PyTorch/torchaudio).

## Swift Package Usage

Requires macOS 27+ (Xcode 27 / Command Line Tools 27.2 SDK, Swift 6.0+).

### Swift Package Manager Dependency

Add to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/mweinbach/cohere-whisper-coreai.git", from: "0.1.0")
]
```

### Build & Test

```bash
swift build -c release
swift test
```

### CLI (`cohere-transcribe`)

```bash
# Fast transcription with 10 ms word timestamps (Nano LUT, 291 MB, ~179x RT)
.build/release/cohere-transcribe \
  --bundle exports/cohere-transcribe-2.0-nano-lut_mixed \
  --audio models/cohere-transcribe-2.0-nano/tests/audio/en_us-1671__row_000110.wav \
  --language en \
  --timestamps

# Real-time GPU token streaming
.build/release/cohere-transcribe \
  --bundle exports/cohere-transcribe-2.0-nano \
  --audio models/cohere-transcribe-2.0-nano/tests/audio/en_us-1671__row_000110.wav \
  --language en \
  --stream

# Standalone 10 ms forced alignment (skips decoder completely)
.build/release/cohere-transcribe \
  --bundle exports/cohere-transcribe-2.0-nano \
  --audio models/cohere-transcribe-2.0-nano/tests/audio/en_us-1671__row_000110.wav \
  --language en \
  --align-text "Congress began funding the Obscenity Initiative in fiscal 2005 and specified that the FBI must devote 10 agents to adult pornography."

# Steady-state benchmark & 14-language verification against HF samples.json
.build/release/cohere-transcribe \
  --bundle exports/cohere-transcribe-2.0-nano \
  --verify-samples models/cohere-transcribe-2.0-nano/tests/samples.json \
  --timestamps
```

### Swift Library API (`CohereTranscribeCoreAI`)

```swift
import CohereTranscribeCoreAI
import Foundation

let transcriber = try await CohereTranscriber(
    bundleURL: URL(fileURLWithPath: "exports/cohere-transcribe-2.0-nano-lut_mixed"),
    configuration: RuntimeConfiguration(
        computeBackend: .gpu,
        pipelineDepth: 2,
        enableEncoderBucketing: true
    )
)

// Transcribe with 10 ms word timestamps and real-time token streaming
let result = try await transcriber.transcribe(
    audioURL: URL(fileURLWithPath: "speech.wav"),
    language: "en",          // or nil for automatic language detection
    mode: .verbatim,         // or .clean
    returnTimestamps: true,
    onTokenText: { delta in print(delta, terminator: "") }
)
print(result.text)
for word in result.words {
    print(String(format: "[%.2f - %.2f] %@", word.start, word.end, word.text))
}
```

## Exporting Core AI Bundles (Python)

```bash
# Full conversion + mixed 4/6-bit LUT palettization
.venv/bin/python -m cohere_coreai.convert --models all --compression lut_mixed --overwrite

# Upgrade only decoder.aimodel to stateful KV + composite SDPA in existing bundles
.venv/bin/python -m cohere_coreai.convert --models all --compression lut_mixed --decoder-only

# Verify Core AI tensor PSNR & Python reference parity
.venv/bin/python -m cohere_coreai.verify --models all --compression lut_mixed
```
