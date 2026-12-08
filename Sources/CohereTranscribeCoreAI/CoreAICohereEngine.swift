import CoreAI
import Foundation
import Metal
import Synchronization

/// Thread-safe one-shot async signal backed by `Synchronization.Mutex` for zero-polling
/// Metal command buffer completion waiting in Swift 6 strict concurrency.
private final class StepSignal: @unchecked Sendable {
    private struct State {
        var done = false
        var error: (any Error)? = nil
        var continuation: CheckedContinuation<Void, any Error>? = nil
    }

    private let state = Mutex(State())

    func complete(error: (any Error)? = nil) {
        let cont: CheckedContinuation<Void, any Error>? = state.withLock { s in
            if s.done { return nil }
            s.done = true
            s.error = error
            let c = s.continuation
            s.continuation = nil
            return c
        }
        if let cont {
            if let error {
                cont.resume(throwing: error)
            } else {
                cont.resume()
            }
        }
    }

    func wait() async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, any Error>) in
            let immediate: (Bool, (any Error)?) = state.withLock { s in
                if s.done {
                    return (true, s.error)
                }
                s.continuation = cont
                return (false, nil)
            }
            if immediate.0 {
                if let err = immediate.1 {
                    cont.resume(throwing: err)
                } else {
                    cont.resume()
                }
            }
        }
    }
}

/// Thread-safe monotonic timestamp box filled by Metal completion handlers without stalling the GPU.
private final class TimestampBox: @unchecked Sendable {
    private let value = Mutex<CFAbsoluteTime>(0)
    func recordNow() {
        let now = CFAbsoluteTimeGetCurrent()
        value.withLock { $0 = now }
    }
    func read() -> CFAbsoluteTime {
        value.withLock { $0 }
    }
}

/// Custom Core AI + Metal execution engine for Cohere Transcribe 2.0 bundles.
///
/// Key architectural optimizations:
/// - **Pre-allocated shared `MTLBuffer` pool**: zero allocations per audio clip or decode step.
/// - **Shared `MTLCommandQueue` + `ComputeStream`**: encodes Core AI graphs and custom Metal
///   `argmax_fp16_step` / `compact_cross_kv_fp16` kernels into the same FIFO GPU queue.
/// - **Bucketed encoder & alignment execution** (`expectFrequentReshapes = false`): zero MPS
///   recompilation stalls across variable-length audio while preserving full static MPS fusion.
/// - **Stateful in-place KV cache + composite FlashAttention (`SDPA`) decoder**
///   (`expectFrequentReshapes = true`): eliminates per-step KV copies and recompiles.
/// - **Ring-pipelined GPU autoregressive decode**: keeps `pipelineDepth` steps continuously in flight
///   on the GPU with zero CPU↔GPU synchronization bubbles between consecutive tokens.
@available(macOS 27.0, iOS 27.0, *)
final class CoreAICohereEngine: @unchecked Sendable {
    struct ChunkRunResult: Sendable {
        let tokenIDs: [Int32]
        let alignmentLogits: WordTimestampAligner.ChunkAlignmentLogits?
        let encodeSeconds: Double
        let decodeSeconds: Double
        let alignModelSeconds: Double
    }

    let metadata: BundleMetadata
    let configuration: RuntimeConfiguration

    private let device: any MTLDevice
    private let commandQueue: any MTLCommandQueue
    private let stream: ComputeStream
    private let kernels: MetalDecodeKernels

    private let encoderModel: AIModel
    private let decoderModel: AIModel
    private let alignmentModel: AIModel?
    private let encoderFn: InferenceFunction
    private let decoderFn: InferenceFunction
    private let alignmentFn: InferenceFunction?

    private let isStatefulDecoder: Bool
    private let numDecLayers: Int
    private let numDecHeads: Int
    private let numKVHeads: Int
    private let headDim: Int
    private let encHiddenSize: Int
    private let vocabSize: Int
    private let ctcVocabSize: Int
    private let maxEncFrames: Int
    private let maxMelFrames: Int
    private let maxDecLen: Int
    private let eosTokenID: Int32
    private let scalarType: NDArray.ScalarType
    private let elemBytes: Int

    // Pre-allocated shared MTLBuffer pool (reused across all clips)
    private let melBuf: any MTLBuffer
    private let melMaskBuf: any MTLBuffer
    private let crossKRawBuf: any MTLBuffer
    private let crossVRawBuf: any MTLBuffer
    private let crossKCompactBuf: any MTLBuffer
    private let crossVCompactBuf: any MTLBuffer
    private let encMaskBuf: any MTLBuffer
    private let tsHiddenBuf: any MTLBuffer
    private let wbHiddenBuf: any MTLBuffer

    private let keyCacheBuf: any MTLBuffer
    private let valueCacheBuf: any MTLBuffer
    private let legacyAltKeyCacheBuf: (any MTLBuffer)?
    private let legacyAltValueCacheBuf: (any MTLBuffer)?
    private let legacySelfMaskBuf: (any MTLBuffer)?

    private let promptIdsBuf: any MTLBuffer
    private let nextTokenIdBuf: any MTLBuffer
    private let positionIdsBuf: any MTLBuffer
    private let logitsBuf: any MTLBuffer
    private let tokenHistoryBuf: any MTLBuffer

    // Lazily allocated only if timestamps/alignment are requested
    private var wtLogitsBuf: (any MTLBuffer)?
    private var wbLogitsBuf: (any MTLBuffer)?

    init(
        bundleURL: URL,
        metadata: BundleMetadata,
        configuration: RuntimeConfiguration,
        loadAlignmentModel: Bool = true
    ) async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw CohereTranscribeError.metalUnavailable("No default Metal GPU device available")
        }
        guard let queue = device.makeCommandQueue() else {
            throw CohereTranscribeError.metalUnavailable("Failed to create Metal command queue")
        }

        self.metadata = metadata
        self.configuration = configuration
        self.device = device
        self.commandQueue = queue
        self.stream = ComputeStream(commandQueue: queue)
        self.kernels = try MetalDecodeKernels(device: device)

        let cfg = metadata.config
        self.numDecLayers = cfg.decoder.numHiddenLayers
        self.numDecHeads = cfg.decoder.numAttentionHeads
        self.numKVHeads = cfg.decoder.numKeyValueHeads
        self.headDim = cfg.decoder.headDim
        self.encHiddenSize = cfg.encoder.hiddenSize
        self.vocabSize = cfg.vocabSize
        self.ctcVocabSize = cfg.alignmentHead.vocabSize
        self.maxEncFrames = cfg.maxEncoderFrames
        self.maxMelFrames = cfg.maxEncoderFrames * cfg.encoder.subsamplingFactor
        self.maxDecLen = cfg.maxDecoderLength
        self.eosTokenID = Int32(cfg.eosTokenID)

        switch metadata.dtype {
        case "float16":
            self.scalarType = .float16
            self.elemBytes = 2
        case "bfloat16":
            self.scalarType = .bfloat16
            self.elemBytes = 2
        case "float32":
            self.scalarType = .float32
            self.elemBytes = 4
        default:
            throw CohereTranscribeError.invalidMetadata("Unsupported model dtype: \(metadata.dtype)")
        }

        let encURL = bundleURL.appendingPathComponent(metadata.assets.encoder)
        let decURL = bundleURL.appendingPathComponent(metadata.assets.decoder)
        let alnURL = bundleURL.appendingPathComponent(metadata.assets.alignment)
        for url in [encURL, decURL] {
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw CohereTranscribeError.missingFile(url.path)
            }
        }

        // Load & specialize Core AI models:
        // - Encoder & Alignment use static-shape fusion (`expectFrequentReshapes = false`) paired
        //   with our 6-bucket mel ladder for peak GPU throughput with zero per-clip recompiles.
        // - Decoder uses `expectFrequentReshapes = true` for zero recompiles across growing seq_len
        //   and arbitrary valid encoder frame counts.
        let encOpts = configuration.computeBackend.specializationOptions(
            expectFrequentReshapes: !configuration.enableEncoderBucketing
        )
        let decOpts = configuration.computeBackend.specializationOptions(
            expectFrequentReshapes: true
        )

        func loadModel(_ url: URL, options: SpecializationOptions) async throws -> AIModel {
            if configuration.useSpecializationCache {
                return try await AIModel.specialize(
                    contentsOf: url,
                    options: options,
                    cache: .default,
                    cachePolicy: .default
                )
            } else {
                return try await AIModel(contentsOf: url, options: options)
            }
        }

        async let encTask = loadModel(encURL, options: encOpts)
        async let decTask = loadModel(decURL, options: decOpts)
        async let alnTask: AIModel? = {
            if loadAlignmentModel && FileManager.default.fileExists(atPath: alnURL.path) {
                return try await loadModel(alnURL, options: encOpts)
            }
            return nil
        }()

        self.encoderModel = try await encTask
        self.decoderModel = try await decTask
        self.alignmentModel = try await alnTask

        guard let encFn = try encoderModel.loadFunction(named: "main") else {
            throw CohereTranscribeError.coreAIError("Missing 'main' function in encoder.aimodel")
        }
        guard let decFn = try decoderModel.loadFunction(named: "main") else {
            throw CohereTranscribeError.coreAIError("Missing 'main' function in decoder.aimodel")
        }
        self.encoderFn = encFn
        self.decoderFn = decFn
        if let alignmentModel {
            self.alignmentFn = try alignmentModel.loadFunction(named: "main")
        } else {
            self.alignmentFn = nil
        }

        // Self-describing stateful KV cache detection from the loaded InferenceFunctionDescriptor
        let stateNames = Set(decFn.descriptor.stateNames)
        self.isStatefulDecoder = stateNames.contains("key_cache") && stateNames.contains("value_cache")

        // Helper for shared unified-memory MTLBuffer allocation
        func makeBuf(_ byteCount: Int, label: String) throws -> any MTLBuffer {
            let aligned = max(256, byteCount)
            guard let buf = device.makeBuffer(length: aligned, options: .storageModeShared) else {
                throw CohereTranscribeError.metalUnavailable("Failed to allocate \(aligned)-byte MTLBuffer '\(label)'")
            }
            buf.label = label
            return buf
        }

        let numMels = cfg.encoder.numMelBins
        self.melBuf = try makeBuf(maxMelFrames * numMels * elemBytes, label: "mel_features")
        self.melMaskBuf = try makeBuf(maxMelFrames * 4, label: "mel_mask")

        let crossBytes = numDecLayers * numDecHeads * maxEncFrames * headDim * elemBytes
        self.crossKRawBuf = try makeBuf(crossBytes, label: "cross_k_raw")
        self.crossVRawBuf = try makeBuf(crossBytes, label: "cross_v_raw")
        self.crossKCompactBuf = try makeBuf(crossBytes, label: "cross_k_compact")
        self.crossVCompactBuf = try makeBuf(crossBytes, label: "cross_v_compact")
        self.encMaskBuf = try makeBuf(maxEncFrames * 4, label: "enc_mask")

        let hiddenBytes = maxEncFrames * encHiddenSize * elemBytes
        self.tsHiddenBuf = try makeBuf(hiddenBytes, label: "ts_hidden")
        self.wbHiddenBuf = try makeBuf(hiddenBytes, label: "wb_hidden")

        let kvBytes = numDecLayers * numKVHeads * maxDecLen * headDim * elemBytes
        self.keyCacheBuf = try makeBuf(kvBytes, label: "key_cache")
        self.valueCacheBuf = try makeBuf(kvBytes, label: "value_cache")

        if !self.isStatefulDecoder {
            self.legacyAltKeyCacheBuf = try makeBuf(kvBytes, label: "key_cache_alt")
            self.legacyAltValueCacheBuf = try makeBuf(kvBytes, label: "value_cache_alt")
            self.legacySelfMaskBuf = try makeBuf(32 * maxDecLen * elemBytes, label: "self_attn_mask")
        } else {
            self.legacyAltKeyCacheBuf = nil
            self.legacyAltValueCacheBuf = nil
            self.legacySelfMaskBuf = nil
        }

        self.promptIdsBuf = try makeBuf(64 * 4, label: "prompt_ids")
        self.nextTokenIdBuf = try makeBuf(4, label: "next_token_id")
        self.positionIdsBuf = try makeBuf(maxDecLen * 4, label: "position_ids")
        // Static [0, 1, ..., maxDecLen - 1] buffer — populated ONCE and sliced via AsyncValue shape!
        let posPtr = positionIdsBuf.contents().bindMemory(to: Int32.self, capacity: maxDecLen)
        for i in 0..<maxDecLen {
            posPtr[i] = Int32(i)
        }

        self.logitsBuf = try makeBuf(vocabSize * elemBytes, label: "logits")
        self.tokenHistoryBuf = try makeBuf(maxDecLen * 4, label: "token_history")
    }

    private func ensureAlignmentBuffers() throws -> (any MTLBuffer, any MTLBuffer) {
        if let wt = wtLogitsBuf, let wb = wbLogitsBuf {
            return (wt, wb)
        }
        let wtBytes = maxEncFrames * ctcVocabSize * MemoryLayout<Float>.size
        let wbBytes = maxMelFrames * 2 * MemoryLayout<Float>.size
        guard let wt = device.makeBuffer(length: wtBytes, options: .storageModeShared),
              let wb = device.makeBuffer(length: wbBytes, options: .storageModeShared)
        else {
            throw CohereTranscribeError.metalUnavailable("Failed to allocate alignment output buffers")
        }
        wt.label = "word_timestamp_logits"
        wb.label = "word_boundary_logits"
        self.wtLogitsBuf = wt
        self.wbLogitsBuf = wb
        return (wt, wb)
    }

    /// Pre-warms MPS/CoreAI compiled GPU specializations for the requested encoder mel buckets
    /// and decoder prefill/decode paths so subsequent transcriptions hit 0 ms compilation overhead.
    func warmUp(buckets: [Int], includeAlignment: Bool = false) async throws {
        let numMels = metadata.config.encoder.numMelBins
        let activeBuckets = buckets.filter { $0 >= metadata.config.minMelFrames && $0 <= maxMelFrames }
        guard !activeBuckets.isEmpty else { return }

        // Zero-fill mel & set mask = 1
        memset(melBuf.contents(), 0, activeBuckets.last! * numMels * elemBytes)
        let maskPtr = melMaskBuf.contents().bindMemory(to: Int32.self, capacity: activeBuckets.last!)
        for i in 0..<activeBuckets.last! { maskPtr[i] = 1 }

        for tMel in activeBuckets {
            let tEnc = tMel / metadata.config.encoder.subsamplingFactor
            try encodeEncoder(tMel: tMel, tEnc: tEnc)
            if includeAlignment, alignmentFn != nil {
                let (wtBuf, wbBuf) = try ensureAlignmentBuffers()
                try encodeAlignment(tMel: tMel, tEnc: tEnc, wtBuf: wtBuf, wbBuf: wbBuf)
            }
            await stream.currentWorkCompleted()
        }

        // Warm up decoder prefill (6 tokens) + 2 decode steps on first bucket
        let promptPtr = promptIdsBuf.contents().bindMemory(to: Int32.self, capacity: 6)
        promptPtr[0] = Int32(metadata.config.decoderStartTokenID)
        for i in 1..<6 { promptPtr[i] = 4 }
        let warmTEnc = activeBuckets[0] / metadata.config.encoder.subsamplingFactor
        if isStatefulDecoder {
            try encodeStatefulDecoderStep(
                inputIDsBuffer: promptIdsBuf,
                queryLen: 6,
                seqLen: 6,
                crossKBuffer: crossKRawBuf,
                crossVBuffer: crossVRawBuf,
                tEnc: warmTEnc
            )
            try kernels.enqueueArgmax(
                on: commandQueue,
                logitsBuffer: logitsBuf,
                nextTokenBuffer: nextTokenIdBuf,
                historyBuffer: tokenHistoryBuf,
                vocabSize: vocabSize,
                historySlot: 0
            )
            try encodeStatefulDecoderStep(
                inputIDsBuffer: nextTokenIdBuf,
                queryLen: 1,
                seqLen: 7,
                crossKBuffer: crossKRawBuf,
                crossVBuffer: crossVRawBuf,
                tEnc: warmTEnc
            )
            try kernels.enqueueArgmax(
                on: commandQueue,
                logitsBuffer: logitsBuf,
                nextTokenBuffer: nextTokenIdBuf,
                historyBuffer: tokenHistoryBuf,
                vocabSize: vocabSize,
                historySlot: 1
            )
            await stream.currentWorkCompleted()
        }
    }

    /// Runs encoder -> (optional cross-KV compaction) -> ring-pipelined GPU decoder -> (optional alignment)
    /// for a single extracted mel chunk.
    func transcribeChunk(
        features: CohereMelExtractor.ExtractedFeatures,
        promptIDs: [Int32],
        returnTimestamps: Bool,
        maxNewTokens: Int?,
        onToken: (@Sendable (Int32) -> Void)? = nil
    ) async throws -> ChunkRunResult {
        let tMel = features.paddedFrames
        let tEncPadded = features.paddedEncoderFrames
        let tEncValid = features.validEncoderFrames
        let numMels = metadata.config.encoder.numMelBins

        // 1. Copy mel features (FP32 -> FP16 via Accelerate vImage) & mask directly into shared MTLBuffers
        copyMelToBuffer(features: features, numMels: numMels)

        // Write prompt IDs into promptIdsBuf
        let promptLen = promptIDs.count
        let pPtr = promptIdsBuf.contents().bindMemory(to: Int32.self, capacity: promptLen)
        for i in 0..<promptLen { pPtr[i] = promptIDs[i] }

        // 2. Encode Encoder on GPU (zero CPU wait before submitting decoder!)
        let tEncStart = CFAbsoluteTimeGetCurrent()
        try encodeEncoder(tMel: tMel, tEnc: tEncPadded)

        // Compact cross_k / cross_v on GPU (~2 us) if bucket padding added extra encoder frames
        let decCrossK: any MTLBuffer
        let decCrossV: any MTLBuffer
        if tEncValid < tEncPadded {
            try kernels.enqueueCompactCrossKV(
                on: commandQueue,
                srcK: crossKRawBuf,
                srcV: crossVRawBuf,
                dstK: crossKCompactBuf,
                dstV: crossVCompactBuf,
                numLayers: numDecLayers,
                numHeads: numDecHeads,
                srcTEnc: tEncPadded,
                dstTEnc: tEncValid,
                headDim: headDim
            )
            decCrossK = crossKCompactBuf
            decCrossV = crossVCompactBuf
        } else {
            decCrossK = crossKRawBuf
            decCrossV = crossVRawBuf
        }

        // Zero-stall GPU marker for exact encoder wall time
        let encEndBox = TimestampBox()
        if let markCB = commandQueue.makeCommandBuffer() {
            markCB.addCompletedHandler { _ in encEndBox.recordNow() }
            markCB.commit()
        }

        // 3. Ring-pipelined GPU autoregressive decode
        let maxTotal = min(
            maxDecLen,
            maxNewTokens.map { promptLen + $0 } ?? maxDecLen
        )
        let maxGenerate = max(0, maxTotal - promptLen)

        var generated = promptIDs
        generated.reserveCapacity(promptLen + min(maxGenerate, 128))

        if maxGenerate > 0 {
            if isStatefulDecoder {
                let newTokens = try await runStatefulPipelinedDecode(
                    promptLen: promptLen,
                    maxGenerate: maxGenerate,
                    crossKBuffer: decCrossK,
                    crossVBuffer: decCrossV,
                    tEnc: tEncValid,
                    onToken: onToken
                )
                generated.append(contentsOf: newTokens)
            } else {
                let newTokens = try await runLegacyDecode(
                    promptLen: promptLen,
                    maxGenerate: maxGenerate,
                    tEnc: tEncPadded,
                    onToken: onToken
                )
                generated.append(contentsOf: newTokens)
            }
        }
        let tDecEnd = CFAbsoluteTimeGetCurrent()

        // 4. Optional alignment subgraph (80 ms CTC + 10 ms word boundary heads in FP32)
        var alignLogits: WordTimestampAligner.ChunkAlignmentLogits? = nil
        var alignModelSec = 0.0
        if returnTimestamps {
            guard alignmentFn != nil else {
                throw CohereTranscribeError.coreAIError("Alignment model not loaded in bundle")
            }
            let tAln0 = CFAbsoluteTimeGetCurrent()
            let (wtBuf, wbBuf) = try ensureAlignmentBuffers()
            try encodeAlignment(tMel: tMel, tEnc: tEncPadded, wtBuf: wtBuf, wbBuf: wbBuf)
            await stream.currentWorkCompleted()
            alignModelSec = CFAbsoluteTimeGetCurrent() - tAln0

            alignLogits = extractAlignmentLogitsCopy(
                wtBuf: wtBuf,
                wbBuf: wbBuf,
                validEncFrames: tEncValid,
                validMelFrames: features.validFrames
            )
        } else {
            // Ensure any speculative in-flight tail steps after EOS are completely drained
            // before returning and potentially reusing buffers on the next clip.
            await stream.currentWorkCompleted()
        }

        let encEnd = encEndBox.read()
        let encSec = encEnd > tEncStart ? (encEnd - tEncStart) : 0.0
        let decSec = encEnd > tEncStart ? max(0.0, tDecEnd - encEnd) : (tDecEnd - tEncStart)

        return ChunkRunResult(
            tokenIDs: generated,
            alignmentLogits: alignLogits,
            encodeSeconds: encSec,
            decodeSeconds: decSec,
            alignModelSeconds: alignModelSec
        )
    }

    /// Runs ONLY `encoder.aimodel` + `alignment.aimodel` for standalone forced alignment (no decoder!).
    func runAlignmentOnlyChunk(
        features: CohereMelExtractor.ExtractedFeatures
    ) async throws -> (logits: WordTimestampAligner.ChunkAlignmentLogits, encodeSeconds: Double, alignSeconds: Double) {
        guard alignmentFn != nil else {
            throw CohereTranscribeError.coreAIError("Alignment model not loaded in bundle")
        }
        let tMel = features.paddedFrames
        let tEncPadded = features.paddedEncoderFrames
        let tEncValid = features.validEncoderFrames
        let numMels = metadata.config.encoder.numMelBins

        copyMelToBuffer(features: features, numMels: numMels)
        let (wtBuf, wbBuf) = try ensureAlignmentBuffers()

        let t0 = CFAbsoluteTimeGetCurrent()
        try encodeEncoder(tMel: tMel, tEnc: tEncPadded)
        let encEndBox = TimestampBox()
        if let markCB = commandQueue.makeCommandBuffer() {
            markCB.addCompletedHandler { _ in encEndBox.recordNow() }
            markCB.commit()
        }
        try encodeAlignment(tMel: tMel, tEnc: tEncPadded, wtBuf: wtBuf, wbBuf: wbBuf)
        await stream.currentWorkCompleted()
        let tEnd = CFAbsoluteTimeGetCurrent()

        let encEnd = encEndBox.read()
        let encSec = encEnd > t0 ? (encEnd - t0) : 0.0
        let alnSec = encEnd > t0 ? max(0.0, tEnd - encEnd) : (tEnd - t0)

        let copied = extractAlignmentLogitsCopy(
            wtBuf: wtBuf,
            wbBuf: wbBuf,
            validEncFrames: tEncValid,
            validMelFrames: features.validFrames
        )
        return (copied, encSec, alnSec)
    }

    // MARK: - Ring-Pipelined Stateful GPU Decode

    private func runStatefulPipelinedDecode(
        promptLen: Int,
        maxGenerate: Int,
        crossKBuffer: any MTLBuffer,
        crossVBuffer: any MTLBuffer,
        tEnc: Int,
        onToken: (@Sendable (Int32) -> Void)?
    ) async throws -> [Int32] {
        let depth = configuration.pipelineDepth
        let historyPtr = tokenHistoryBuf.contents().bindMemory(to: Int32.self, capacity: maxDecLen)

        var signals: [StepSignal] = []
        signals.reserveCapacity(maxGenerate)

        func submitStep(_ stepIdx: Int) throws {
            let signal = StepSignal()
            signals.append(signal)

            if stepIdx == 0 {
                try encodeStatefulDecoderStep(
                    inputIDsBuffer: promptIdsBuf,
                    queryLen: promptLen,
                    seqLen: promptLen,
                    crossKBuffer: crossKBuffer,
                    crossVBuffer: crossVBuffer,
                    tEnc: tEnc
                )
            } else {
                try encodeStatefulDecoderStep(
                    inputIDsBuffer: nextTokenIdBuf,
                    queryLen: 1,
                    seqLen: promptLen + stepIdx,
                    crossKBuffer: crossKBuffer,
                    crossVBuffer: crossVBuffer,
                    tEnc: tEnc
                )
            }

            try kernels.enqueueArgmax(
                on: commandQueue,
                logitsBuffer: logitsBuf,
                nextTokenBuffer: nextTokenIdBuf,
                historyBuffer: tokenHistoryBuf,
                vocabSize: vocabSize,
                historySlot: stepIdx
            ) { cb in
                if let err = cb.error {
                    signal.complete(error: CohereTranscribeError.coreAIError("Metal decode error: \(err)"))
                } else if cb.status == .error {
                    signal.complete(error: CohereTranscribeError.coreAIError("Metal command buffer failed"))
                } else {
                    signal.complete(error: nil)
                }
            }
        }

        var submitted = 0
        var completed = 0
        var produced: [Int32] = []
        produced.reserveCapacity(min(maxGenerate, 128))

        // Fill initial pipeline window (prefill + first `depth - 1` steps!)
        let initialWindow = min(depth, maxGenerate)
        while submitted < initialWindow {
            try submitStep(submitted)
            submitted += 1
        }

        // Sliding window: as each step completes, inspect token; stop immediately on EOS,
        // otherwise keep the GPU queue fed `depth` steps ahead!
        while completed < maxGenerate {
            try await signals[completed].wait()
            let token = historyPtr[completed]
            completed += 1
            produced.append(token)
            onToken?(token)

            if token == eosTokenID {
                break
            }

            if submitted < maxGenerate {
                try submitStep(submitted)
                submitted += 1
            }
        }

        return produced
    }

    // MARK: - Core AI Encoding Primitives

    private func encodeEncoder(tMel: Int, tEnc: Int) throws {
        let numMels = metadata.config.encoder.numMelBins
        let melVal = InferenceFunction.AsyncValue(
            unsafeBuffer: melBuf,
            scalarType: scalarType,
            shape: [1, tMel, numMels]
        )
        let maskVal = InferenceFunction.AsyncValue(
            unsafeBuffer: melMaskBuf,
            scalarType: .int32,
            shape: [1, tMel]
        )

        var ckOut = InferenceFunction.AsyncMutableValue(
            unsafeBuffer: crossKRawBuf,
            scalarType: scalarType,
            shape: [numDecLayers, 1, numDecHeads, tEnc, headDim]
        )
        var cvOut = InferenceFunction.AsyncMutableValue(
            unsafeBuffer: crossVRawBuf,
            scalarType: scalarType,
            shape: [numDecLayers, 1, numDecHeads, tEnc, headDim]
        )
        var emOut = InferenceFunction.AsyncMutableValue(
            unsafeBuffer: encMaskBuf,
            scalarType: .int32,
            shape: [1, tEnc]
        )
        var tsOut = InferenceFunction.AsyncMutableValue(
            unsafeBuffer: tsHiddenBuf,
            scalarType: scalarType,
            shape: [1, tEnc, encHiddenSize]
        )
        var wbOut = InferenceFunction.AsyncMutableValue(
            unsafeBuffer: wbHiddenBuf,
            scalarType: scalarType,
            shape: [1, tEnc, encHiddenSize]
        )

        var outputs = InferenceFunction.AsyncMutableViews()
        outputs.insert(&ckOut, for: "cross_k")
        outputs.insert(&cvOut, for: "cross_v")
        outputs.insert(&emOut, for: "encoder_attention_mask")
        outputs.insert(&tsOut, for: "timestamp_hidden_states")
        outputs.insert(&wbOut, for: "boundary_hidden_states")

        _ = try encoderFn.encode(
            inputs: [
                "input_features": melVal,
                "attention_mask": maskVal,
            ],
            outputViews: outputs,
            to: stream
        )
    }

    private func encodeStatefulDecoderStep(
        inputIDsBuffer: any MTLBuffer,
        queryLen: Int,
        seqLen: Int,
        crossKBuffer: any MTLBuffer,
        crossVBuffer: any MTLBuffer,
        tEnc: Int
    ) throws {
        let idsVal = InferenceFunction.AsyncValue(
            unsafeBuffer: inputIDsBuffer,
            scalarType: .int32,
            shape: [1, queryLen]
        )
        let posVal = InferenceFunction.AsyncValue(
            unsafeBuffer: positionIdsBuf,
            scalarType: .int32,
            shape: [1, seqLen]
        )
        let ckVal = InferenceFunction.AsyncValue(
            unsafeBuffer: crossKBuffer,
            scalarType: scalarType,
            shape: [numDecLayers, 1, numDecHeads, tEnc, headDim]
        )
        let cvVal = InferenceFunction.AsyncValue(
            unsafeBuffer: crossVBuffer,
            scalarType: scalarType,
            shape: [numDecLayers, 1, numDecHeads, tEnc, headDim]
        )

        var kState = InferenceFunction.AsyncMutableValue(
            unsafeBuffer: keyCacheBuf,
            scalarType: scalarType,
            shape: [numDecLayers, 1, numKVHeads, maxDecLen, headDim]
        )
        var vState = InferenceFunction.AsyncMutableValue(
            unsafeBuffer: valueCacheBuf,
            scalarType: scalarType,
            shape: [numDecLayers, 1, numKVHeads, maxDecLen, headDim]
        )
        var states = InferenceFunction.AsyncMutableViews()
        states.insert(&kState, for: "key_cache")
        states.insert(&vState, for: "value_cache")

        var logitsOut = InferenceFunction.AsyncMutableValue(
            unsafeBuffer: logitsBuf,
            scalarType: scalarType,
            shape: [1, 1, vocabSize]
        )
        var outputs = InferenceFunction.AsyncMutableViews()
        outputs.insert(&logitsOut, for: "logits")

        _ = try decoderFn.encode(
            inputs: [
                "decoder_input_ids": idsVal,
                "position_ids": posVal,
                "cross_k": ckVal,
                "cross_v": cvVal,
            ],
            states: states,
            outputViews: outputs,
            to: stream
        )
    }

    private func encodeAlignment(
        tMel: Int,
        tEnc: Int,
        wtBuf: any MTLBuffer,
        wbBuf: any MTLBuffer
    ) throws {
        guard let alignmentFn else {
            throw CohereTranscribeError.coreAIError("Alignment model not loaded")
        }
        let numMels = metadata.config.encoder.numMelBins
        let tsVal = InferenceFunction.AsyncValue(
            unsafeBuffer: tsHiddenBuf,
            scalarType: scalarType,
            shape: [1, tEnc, encHiddenSize]
        )
        let wbVal = InferenceFunction.AsyncValue(
            unsafeBuffer: wbHiddenBuf,
            scalarType: scalarType,
            shape: [1, tEnc, encHiddenSize]
        )
        let melVal = InferenceFunction.AsyncValue(
            unsafeBuffer: melBuf,
            scalarType: scalarType,
            shape: [1, tMel, numMels]
        )
        let maskVal = InferenceFunction.AsyncValue(
            unsafeBuffer: melMaskBuf,
            scalarType: .int32,
            shape: [1, tMel]
        )

        var wtOut = InferenceFunction.AsyncMutableValue(
            unsafeBuffer: wtBuf,
            scalarType: .float32,
            shape: [1, tEnc, ctcVocabSize]
        )
        var wbOut = InferenceFunction.AsyncMutableValue(
            unsafeBuffer: wbBuf,
            scalarType: .float32,
            shape: [1, tMel, 2]
        )
        var outputs = InferenceFunction.AsyncMutableViews()
        outputs.insert(&wtOut, for: "word_timestamp_logits")
        outputs.insert(&wbOut, for: "word_boundary_logits")

        _ = try alignmentFn.encode(
            inputs: [
                "timestamp_hidden_states": tsVal,
                "boundary_hidden_states": wbVal,
                "input_features": melVal,
                "attention_mask": maskVal,
            ],
            outputViews: outputs,
            to: stream
        )
    }

    // MARK: - Legacy Non-Stateful Decoder Fallback (v0.2 explicit past_k/v bundles)

    private func runLegacyDecode(
        promptLen: Int,
        maxGenerate: Int,
        tEnc: Int,
        onToken: (@Sendable (Int32) -> Void)?
    ) async throws -> [Int32] {
        guard let altK = legacyAltKeyCacheBuf,
              let altV = legacyAltValueCacheBuf,
              let selfMaskBuf = legacySelfMaskBuf
        else {
            throw CohereTranscribeError.coreAIError("Legacy KV buffers not initialized")
        }

        let kvBytes = numDecLayers * numKVHeads * maxDecLen * headDim * elemBytes
        memset(keyCacheBuf.contents(), 0, kvBytes)
        memset(valueCacheBuf.contents(), 0, kvBytes)

        // Prefill self_attn_mask: lower triangular FP16 (0.0 valid, -inf masked)
        let maskPtr = selfMaskBuf.contents().bindMemory(to: Float16.self, capacity: promptLen * maxDecLen)
        for r in 0..<promptLen {
            for c in 0..<maxDecLen {
                maskPtr[r * maxDecLen + c] = (c <= r) ? 0.0 : -.infinity
            }
        }

        let ckVal = InferenceFunction.AsyncValue(
            unsafeBuffer: crossKRawBuf,
            scalarType: scalarType,
            shape: [numDecLayers, 1, numDecHeads, tEnc, headDim]
        )
        let cvVal = InferenceFunction.AsyncValue(
            unsafeBuffer: crossVRawBuf,
            scalarType: scalarType,
            shape: [numDecLayers, 1, numDecHeads, tEnc, headDim]
        )
        let emVal = InferenceFunction.AsyncValue(
            unsafeBuffer: encMaskBuf,
            scalarType: .int32,
            shape: [1, tEnc]
        )

        var produced: [Int32] = []
        produced.reserveCapacity(min(maxGenerate, 128))
        var flip = false

        // Prefill (logits shape [1, promptLen, vocabSize] -> read last row)
        guard let preLogitsBuf = device.makeBuffer(length: promptLen * vocabSize * elemBytes, options: .storageModeShared) else {
            throw CohereTranscribeError.metalUnavailable("Failed to allocate prefill logits buffer")
        }
        do {
            let idsVal = InferenceFunction.AsyncValue(unsafeBuffer: promptIdsBuf, scalarType: .int32, shape: [1, promptLen])
            let posVal = InferenceFunction.AsyncValue(unsafeBuffer: positionIdsBuf, scalarType: .int32, shape: [1, promptLen])
            let smVal = InferenceFunction.AsyncValue(unsafeBuffer: selfMaskBuf, scalarType: scalarType, shape: [1, 1, promptLen, maxDecLen])
            let pkVal = InferenceFunction.AsyncValue(unsafeBuffer: keyCacheBuf, scalarType: scalarType, shape: [numDecLayers, 1, numKVHeads, maxDecLen, headDim])
            let pvVal = InferenceFunction.AsyncValue(unsafeBuffer: valueCacheBuf, scalarType: scalarType, shape: [numDecLayers, 1, numKVHeads, maxDecLen, headDim])

            var outL = InferenceFunction.AsyncMutableValue(unsafeBuffer: preLogitsBuf, scalarType: scalarType, shape: [1, promptLen, vocabSize])
            var outK = InferenceFunction.AsyncMutableValue(unsafeBuffer: altK, scalarType: scalarType, shape: [numDecLayers, 1, numKVHeads, maxDecLen, headDim])
            var outV = InferenceFunction.AsyncMutableValue(unsafeBuffer: altV, scalarType: scalarType, shape: [numDecLayers, 1, numKVHeads, maxDecLen, headDim])
            var outs = InferenceFunction.AsyncMutableViews()
            outs.insert(&outL, for: "logits")
            outs.insert(&outK, for: "present_k")
            outs.insert(&outV, for: "present_v")
            _ = try decoderFn.encode(
                inputs: [
                    "decoder_input_ids": idsVal,
                    "position_ids": posVal,
                    "self_attn_mask": smVal,
                    "past_k": pkVal,
                    "past_v": pvVal,
                    "cross_k": ckVal,
                    "cross_v": cvVal,
                    "encoder_attention_mask": emVal,
                ],
                outputViews: outs,
                to: stream
            )
            await stream.currentWorkCompleted()
        }

        let prePtr = preLogitsBuf.contents().bindMemory(to: Float16.self, capacity: promptLen * vocabSize)
        var nextTok = argmaxFP16CPU(prePtr.advanced(by: (promptLen - 1) * vocabSize), count: vocabSize)
        produced.append(nextTok)
        onToken?(nextTok)
        flip = true

        // Prepare single-row step mask
        for c in 0..<maxDecLen {
            maskPtr[c] = (c < promptLen) ? 0.0 : -.infinity
        }
        let idPtr = nextTokenIdBuf.contents().bindMemory(to: Int32.self, capacity: 1)

        var step = 1
        while nextTok != eosTokenID && step < maxGenerate {
            let curPos = promptLen + step - 1
            maskPtr[curPos] = 0.0
            idPtr[0] = nextTok

            let inK = InferenceFunction.AsyncValue(
                unsafeBuffer: flip ? altK : keyCacheBuf,
                scalarType: scalarType,
                shape: [numDecLayers, 1, numKVHeads, maxDecLen, headDim]
            )
            let inV = InferenceFunction.AsyncValue(
                unsafeBuffer: flip ? altV : valueCacheBuf,
                scalarType: scalarType,
                shape: [numDecLayers, 1, numKVHeads, maxDecLen, headDim]
            )
            var outK = InferenceFunction.AsyncMutableValue(
                unsafeBuffer: flip ? keyCacheBuf : altK,
                scalarType: scalarType,
                shape: [numDecLayers, 1, numKVHeads, maxDecLen, headDim]
            )
            var outV = InferenceFunction.AsyncMutableValue(
                unsafeBuffer: flip ? valueCacheBuf : altV,
                scalarType: scalarType,
                shape: [numDecLayers, 1, numKVHeads, maxDecLen, headDim]
            )
            var outL = InferenceFunction.AsyncMutableValue(
                unsafeBuffer: logitsBuf,
                scalarType: scalarType,
                shape: [1, 1, vocabSize]
            )
            var outs = InferenceFunction.AsyncMutableViews()
            outs.insert(&outL, for: "logits")
            outs.insert(&outK, for: "present_k")
            outs.insert(&outV, for: "present_v")

            let idsVal = InferenceFunction.AsyncValue(unsafeBuffer: nextTokenIdBuf, scalarType: .int32, shape: [1, 1])
            let posVal = InferenceFunction.AsyncValue(
                unsafeBuffer: positionIdsBuf,
                byteOffset: curPos * 4,
                scalarType: .int32,
                shape: [1, 1]
            )
            let smVal = InferenceFunction.AsyncValue(unsafeBuffer: selfMaskBuf, scalarType: scalarType, shape: [1, 1, 1, maxDecLen])

            _ = try decoderFn.encode(
                inputs: [
                    "decoder_input_ids": idsVal,
                    "position_ids": posVal,
                    "self_attn_mask": smVal,
                    "past_k": inK,
                    "past_v": inV,
                    "cross_k": ckVal,
                    "cross_v": cvVal,
                    "encoder_attention_mask": emVal,
                ],
                outputViews: outs,
                to: stream
            )
            await stream.currentWorkCompleted()

            let lPtr = logitsBuf.contents().bindMemory(to: Float16.self, capacity: vocabSize)
            nextTok = argmaxFP16CPU(lPtr, count: vocabSize)
            produced.append(nextTok)
            onToken?(nextTok)
            flip.toggle()
            step += 1
        }

        return produced
    }

    // MARK: - Buffer Copy Helpers

    private func copyMelToBuffer(features: CohereMelExtractor.ExtractedFeatures, numMels: Int) {
        let totalElems = features.paddedFrames * numMels
        if scalarType == .float16 {
            CohereMelExtractor.copyToFloat16Buffer(
                features.features,
                destination: melBuf.contents(),
                count: totalElems
            )
        } else {
            features.features.withUnsafeBytes { raw in
                melBuf.contents().copyMemory(from: raw.baseAddress!, byteCount: totalElems * 4)
            }
        }
        features.attentionMask.withUnsafeBytes { raw in
            melMaskBuf.contents().copyMemory(from: raw.baseAddress!, byteCount: features.paddedFrames * 4)
        }
    }

    private func extractAlignmentLogitsCopy(
        wtBuf: any MTLBuffer,
        wbBuf: any MTLBuffer,
        validEncFrames: Int,
        validMelFrames: Int
    ) -> WordTimestampAligner.ChunkAlignmentLogits {
        let wtCount = validEncFrames * ctcVocabSize
        let wbCount = validMelFrames * 2
        let wtPtr = wtBuf.contents().bindMemory(to: Float.self, capacity: wtCount)
        let wbPtr = wbBuf.contents().bindMemory(to: Float.self, capacity: wbCount)
        return WordTimestampAligner.ChunkAlignmentLogits(
            wordTimestampLogits: Array(UnsafeBufferPointer(start: wtPtr, count: wtCount)),
            validEncFrames: validEncFrames,
            ctcVocabSize: ctcVocabSize,
            wordBoundaryLogits: Array(UnsafeBufferPointer(start: wbPtr, count: wbCount)),
            validMelFrames: validMelFrames
        )
    }

    private func argmaxFP16CPU(_ ptr: UnsafePointer<Float16>, count: Int) -> Int32 {
        var bestVal = -Float.infinity
        var bestIdx = 0
        for i in 0..<count {
            let v = Float(ptr[i])
            if v > bestVal {
                bestVal = v
                bestIdx = i
            }
        }
        return Int32(bestIdx)
    }
}
