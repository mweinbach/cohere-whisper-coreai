import Foundation
import Synchronization

/// Thread-safe incremental UTF-8/SentencePiece delta decoder for real-time token streaming.
/// Handles multi-byte `<0xXX>` byte-fallback sequences and SentencePiece `▁` leading spaces cleanly.
private final class StreamDeltaEmitter: @unchecked Sendable {
    private struct State {
        var tokenIDs: [Int32] = []
        var emittedUTF8Count: Int = 0
    }

    private let tokenizer: CohereBPETokenizer
    private let eosID: Int32
    private let onDelta: @Sendable (String) -> Void
    private let state = Mutex(State())

    init(
        tokenizer: CohereBPETokenizer,
        eosID: Int32,
        onDelta: @escaping @Sendable (String) -> Void
    ) {
        self.tokenizer = tokenizer
        self.eosID = eosID
        self.onDelta = onDelta
    }

    func push(_ tokenID: Int32) {
        if tokenID == eosID || tokenizer.specialTokenIDs.contains(tokenID) {
            return
        }
        let delta: String? = state.withLock { s in
            s.tokenIDs.append(tokenID)
            let full = tokenizer.decode(s.tokenIDs, skipSpecialTokens: true, stripWhitespace: false)
            // Avoid flushing an incomplete trailing UTF-8 replacement character while a multi-byte
            // `<0xXX>` sequence is still mid-flight.
            if full.hasSuffix("\u{FFFD}") {
                return nil
            }
            let utf8 = full.utf8
            guard utf8.count > s.emittedUTF8Count else { return nil }
            let startIdx = utf8.index(utf8.startIndex, offsetBy: s.emittedUTF8Count)
            let piece = String(full[startIdx...])
            s.emittedUTF8Count = utf8.count
            return piece
        }
        if let delta, !delta.isEmpty {
            onDelta(delta)
        }
    }
}

/// High-level, thread-safe Swift actor powering Cohere Transcribe 2.0 (2B and 450M Nano)
/// natively on Apple Silicon via Core AI + Metal, with zero Python or PyTorch dependencies.
@available(macOS 27.0, iOS 27.0, *)
public actor CohereTranscriber {
    public nonisolated let bundleURL: URL
    public nonisolated let metadata: BundleMetadata
    public nonisolated let processor: CohereProcessor
    public nonisolated let melExtractor: CohereMelExtractor
    public nonisolated let configuration: RuntimeConfiguration

    private let engine: CoreAICohereEngine

    /// Loads an exported Cohere Transcribe 2.0 Core AI bundle directory (containing `metadata.json`,
    /// `encoder.aimodel`, `decoder.aimodel`, `alignment.aimodel`, and `processor/`).
    public init(
        bundleURL: URL,
        configuration: RuntimeConfiguration = RuntimeConfiguration(),
        loadAlignmentModel: Bool = true
    ) async throws {
        self.bundleURL = bundleURL
        self.configuration = configuration
        self.metadata = try BundleMetadata.load(from: bundleURL)

        let processorURL = bundleURL.appendingPathComponent(metadata.processorDir)
        self.processor = try CohereProcessor(processorDir: processorURL)

        let fe = processor.config.featureExtractor
        self.melExtractor = CohereMelExtractor(
            numMelBins: fe.featureSize,
            samplingRate: fe.samplingRate,
            nFFT: fe.nFFT,
            winLength: fe.winLength,
            hopLength: fe.hopLength,
            preemphasis: Float(fe.preemphasis),
            dither: configuration.applyDither ? Float(fe.dither) : 0.0,
            subsamplingFactor: metadata.config.encoder.subsamplingFactor,
            minMelFrames: metadata.config.minMelFrames
        )

        self.engine = try await CoreAICohereEngine(
            bundleURL: bundleURL,
            metadata: metadata,
            configuration: configuration,
            loadAlignmentModel: loadAlignmentModel
        )
    }

    /// Pre-warms GPU specializations for the configured encoder bucket sizes (or a custom subset)
    /// and the decoder so subsequent calls execute with zero MPS compilation latency.
    public func warmUp(buckets: [Int]? = nil, includeAlignment: Bool = false) async throws {
        let targetBuckets = buckets ?? configuration.encoderMelBuckets
        try await engine.warmUp(buckets: targetBuckets, includeAlignment: includeAlignment)
    }

    /// Transcribes an audio file (WAV, FLAC, M4A, MP3, CAF, AIFF, etc.) on Apple Silicon.
    public func transcribe(
        audioURL: URL,
        language: String? = nil,
        mode: TranscriptMode = .verbatim,
        returnTimestamps: Bool = false,
        maxNewTokens: Int? = nil,
        onTokenText: (@Sendable (String) -> Void)? = nil
    ) async throws -> TranscriptionResult {
        let samples = try AudioLoader.loadMono16kHz(from: audioURL)
        return try await transcribe(
            samples: samples,
            language: language,
            mode: mode,
            returnTimestamps: returnTimestamps,
            maxNewTokens: maxNewTokens,
            onTokenText: onTokenText
        )
    }

    /// Transcribes 16 kHz mono `Float32` PCM samples (in `[-1, 1]`).
    /// Audio longer than 30 seconds is automatically split at quiet energy boundaries and reassembled.
    public func transcribe(
        samples: [Float],
        language: String? = nil,
        mode: TranscriptMode = .verbatim,
        returnTimestamps: Bool = false,
        maxNewTokens: Int? = nil,
        onTokenText: (@Sendable (String) -> Void)? = nil
    ) async throws -> TranscriptionResult {
        let tTotal0 = CFAbsoluteTimeGetCurrent()
        let sr = processor.config.featureExtractor.samplingRate
        let audioDuration = Double(samples.count) / Double(sr)

        let promptIDs = try processor.buildPromptIDs(language: language, mode: mode)
        let audioChunks = AudioLoader.splitAudioChunksEnergy(
            samples,
            samplingRate: sr,
            maxAudioClipSeconds: processor.config.featureExtractor.maxAudioClipS,
            overlapChunkSeconds: processor.config.featureExtractor.overlapChunkSecond
        )

        let buckets: [Int]? = configuration.enableEncoderBucketing ? configuration.encoderMelBuckets : nil
        let maxMelFrames = metadata.config.maxEncoderFrames * metadata.config.encoder.subsamplingFactor

        var allTokenIDs: [[Int32]] = []
        var chunkTexts: [String] = []
        var chunkLogits: [WordTimestampAligner.ChunkAlignmentLogits] = []

        var feSec = 0.0
        var encSec = 0.0
        var decSec = 0.0
        var alnModelSec = 0.0
        var totalGenTokens = 0

        let tok = processor.tokenizer
        let eosID = Int32(metadata.config.eosTokenID)

        for slice in audioChunks {
            let tFE0 = CFAbsoluteTimeGetCurrent()
            let extracted = melExtractor.extract(
                waveform: slice,
                buckets: buckets,
                maxMelFrames: maxMelFrames
            )
            feSec += CFAbsoluteTimeGetCurrent() - tFE0

            let tokenCallback: (@Sendable (Int32) -> Void)?
            if let onTokenText {
                let emitter = StreamDeltaEmitter(
                    tokenizer: tok,
                    eosID: eosID,
                    onDelta: onTokenText
                )
                tokenCallback = { tokID in
                    emitter.push(tokID)
                }
            } else {
                tokenCallback = nil
            }

            let runOut = try await engine.transcribeChunk(
                features: extracted,
                promptIDs: promptIDs,
                returnTimestamps: returnTimestamps,
                maxNewTokens: maxNewTokens,
                onToken: tokenCallback
            )

            encSec += runOut.encodeSeconds
            decSec += runOut.decodeSeconds
            alnModelSec += runOut.alignModelSeconds
            totalGenTokens += max(0, runOut.tokenIDs.count - promptIDs.count)

            allTokenIDs.append(runOut.tokenIDs)
            chunkTexts.append(tok.decode(runOut.tokenIDs, skipSpecialTokens: true, stripWhitespace: true))
            if let logits = runOut.alignmentLogits {
                chunkLogits.append(logits)
            }
        }

        let finalText = processor.joinChunkTexts(chunkTexts, language: language)

        var words: [TimedWord] = []
        var unaligned: [UnalignedWord] = []
        var alignErr: String? = nil
        var alnPostSec = 0.0

        if returnTimestamps {
            let tPost0 = CFAbsoluteTimeGetCurrent()
            let aligned = WordTimestampAligner.alignPerChunk(
                chunkTexts: chunkTexts,
                chunkLogits: chunkLogits,
                language: language,
                processor: processor
            )
            alnPostSec = CFAbsoluteTimeGetCurrent() - tPost0
            words = aligned.words
            unaligned = aligned.unalignedWords
            alignErr = aligned.alignmentError
        }

        let totalSec = CFAbsoluteTimeGetCurrent() - tTotal0
        let metrics = TranscriptionMetrics(
            audioDurationSeconds: audioDuration,
            featureExtractionSeconds: feSec,
            encodeSeconds: encSec,
            decodeSeconds: decSec,
            alignModelSeconds: alnModelSec,
            alignPostprocessSeconds: alnPostSec,
            totalSeconds: totalSec,
            generatedTokenCount: totalGenTokens,
            chunkCount: audioChunks.count
        )

        return TranscriptionResult(
            text: finalText,
            tokenIDs: allTokenIDs,
            words: words,
            unalignedWords: unaligned,
            alignmentError: alignErr,
            metrics: metrics
        )
    }

    /// Standalone forced alignment: aligns a known transcript to an audio file at 10 ms resolution
    /// WITHOUT running the autoregressive decoder.
    public func align(
        audioURL: URL,
        transcript: String,
        language: String? = nil
    ) async throws -> AlignmentResult {
        let samples = try AudioLoader.loadMono16kHz(from: audioURL)
        return try await align(samples: samples, transcript: transcript, language: language)
    }

    /// Standalone forced alignment on 16 kHz mono `Float32` PCM samples.
    public func align(
        samples: [Float],
        transcript: String,
        language: String? = nil
    ) async throws -> AlignmentResult {
        let tTotal0 = CFAbsoluteTimeGetCurrent()
        let sr = processor.config.featureExtractor.samplingRate
        let audioDuration = Double(samples.count) / Double(sr)

        let audioChunks = AudioLoader.splitAudioChunksEnergy(
            samples,
            samplingRate: sr,
            maxAudioClipSeconds: processor.config.featureExtractor.maxAudioClipS,
            overlapChunkSeconds: processor.config.featureExtractor.overlapChunkSecond
        )

        let buckets: [Int]? = configuration.enableEncoderBucketing ? configuration.encoderMelBuckets : nil
        let maxMelFrames = metadata.config.maxEncoderFrames * metadata.config.encoder.subsamplingFactor

        var chunkLogits: [WordTimestampAligner.ChunkAlignmentLogits] = []
        var feSec = 0.0
        var encSec = 0.0
        var alnModelSec = 0.0

        for slice in audioChunks {
            let tFE0 = CFAbsoluteTimeGetCurrent()
            let extracted = melExtractor.extract(
                waveform: slice,
                buckets: buckets,
                maxMelFrames: maxMelFrames
            )
            feSec += CFAbsoluteTimeGetCurrent() - tFE0

            let (logits, eSec, aSec) = try await engine.runAlignmentOnlyChunk(features: extracted)
            encSec += eSec
            alnModelSec += aSec
            chunkLogits.append(logits)
        }

        let tPost0 = CFAbsoluteTimeGetCurrent()
        let aligned = WordTimestampAligner.alignAcrossChunks(
            text: transcript,
            chunkLogits: chunkLogits,
            language: language,
            processor: processor
        )
        let alnPostSec = CFAbsoluteTimeGetCurrent() - tPost0
        let totalSec = CFAbsoluteTimeGetCurrent() - tTotal0

        let metrics = TranscriptionMetrics(
            audioDurationSeconds: audioDuration,
            featureExtractionSeconds: feSec,
            encodeSeconds: encSec,
            decodeSeconds: decSecZero,
            alignModelSeconds: alnModelSec,
            alignPostprocessSeconds: alnPostSec,
            totalSeconds: totalSec,
            generatedTokenCount: 0,
            chunkCount: audioChunks.count
        )

        return AlignmentResult(
            text: transcript,
            words: aligned.words,
            unalignedWords: aligned.unalignedWords,
            alignmentError: aligned.alignmentError,
            metrics: metrics
        )
    }

    private var decSecZero: Double { 0.0 }
}
