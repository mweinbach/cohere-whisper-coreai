import Foundation

#if canImport(CoreAI)
import CoreAI
#endif

/// Supported Cohere Transcribe 2.0 transcription styles.
public enum TranscriptMode: String, Sendable, CaseIterable, Codable {
    case verbatim
    case clean
}

/// Preferred compute backend for Core AI specialization.
public enum ComputeBackend: String, Sendable, CaseIterable {
    case gpu
    case cpu
    case neuralEngine = "neural_engine"
    case automatic = "default"

    #if canImport(CoreAI)
    @available(macOS 27.0, iOS 27.0, *)
    func specializationOptions(expectFrequentReshapes: Bool) -> SpecializationOptions {
        var opts: SpecializationOptions
        switch self {
        case .gpu:
            opts = SpecializationOptions(preferredComputeUnitKind: .gpu)
        case .cpu:
            opts = .cpuOnly
        case .neuralEngine:
            opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        case .automatic:
            opts = .default
        }
        opts.expectFrequentReshapes = expectFrequentReshapes
        return opts
    }
    #endif
}

/// Configuration for the custom Core AI + Metal Cohere Transcribe runtime.
public struct RuntimeConfiguration: Sendable {
    /// Preferred compute backend (default: `.gpu`).
    public var computeBackend: ComputeBackend

    /// Number of autoregressive decoder steps kept in flight on the Metal command queue.
    /// Higher values eliminate CPU↔GPU synchronization bubbles; `1` minimizes single-token tail waste.
    public var pipelineDepth: Int

    /// Whether to pad encoder mel frames up to fixed bucket sizes (`[512, 1024, 1536, 2048, 3072, 4096]`)
    /// so MPSGraph specializations are reused with zero recompile stalls across variable-length audio clips.
    public var enableEncoderBucketing: Bool

    /// Bucket ladder in mel frames (must all be multiples of 8, <= 4096).
    public var encoderMelBuckets: [Int]

    /// Whether to use the on-disk Core AI specialization cache (`AIModel.specialize`).
    public var useSpecializationCache: Bool

    /// Whether to apply deterministic seeded dither (1e-5) before mel extraction to match Hugging Face exactly.
    public var applyDither: Bool

    public init(
        computeBackend: ComputeBackend = .gpu,
        pipelineDepth: Int = 2,
        enableEncoderBucketing: Bool = true,
        encoderMelBuckets: [Int] = [512, 1024, 1536, 2048, 2560, 3072, 4096],
        useSpecializationCache: Bool = true,
        applyDither: Bool = false
    ) {
        self.computeBackend = computeBackend
        self.pipelineDepth = max(1, min(16, pipelineDepth))
        self.enableEncoderBucketing = enableEncoderBucketing
        self.encoderMelBuckets = encoderMelBuckets
        self.useSpecializationCache = useSpecializationCache
        self.applyDither = applyDither
    }
}

/// A single word or CJK token with start and end timestamps in seconds (10 ms resolution).
public struct TimedWord: Sendable, Equatable, Codable {
    public let text: String
    public let start: Double
    public let end: Double

    public init(text: String, start: Double, end: Double) {
        self.text = text
        self.start = start
        self.end = end
    }
}

/// A word that could not be aligned to the audio frames.
public struct UnalignedWord: Sendable, Equatable, Codable {
    public let text: String
    public let index: Int

    public init(text: String, index: Int) {
        self.text = text
        self.index = index
    }
}

/// Detailed timing breakdown of a transcription or alignment run.
public struct TranscriptionMetrics: Sendable, Equatable, Codable {
    public let audioDurationSeconds: Double
    public let featureExtractionSeconds: Double
    public let encodeSeconds: Double
    public let decodeSeconds: Double
    public let alignModelSeconds: Double
    public let alignPostprocessSeconds: Double
    public let totalSeconds: Double
    public let generatedTokenCount: Int
    public let chunkCount: Int

    /// Real-time factor multiplier (`audioDurationSeconds / totalSeconds`).
    public var realTimeFactorX: Double {
        totalSeconds > 0 ? audioDurationSeconds / totalSeconds : 0
    }

    /// Generated tokens per second during decoding.
    public var decodeTokensPerSecond: Double {
        decodeSeconds > 0 ? Double(generatedTokenCount) / decodeSeconds : 0
    }
}

/// Output returned by `CohereTranscriber.transcribe(...)`.
public struct TranscriptionResult: Sendable, Equatable {
    public let text: String
    public let tokenIDs: [[Int32]]
    public let words: [TimedWord]
    public let unalignedWords: [UnalignedWord]
    public let alignmentError: String?
    public let metrics: TranscriptionMetrics

    public init(
        text: String,
        tokenIDs: [[Int32]],
        words: [TimedWord] = [],
        unalignedWords: [UnalignedWord] = [],
        alignmentError: String? = nil,
        metrics: TranscriptionMetrics
    ) {
        self.text = text
        self.tokenIDs = tokenIDs
        self.words = words
        self.unalignedWords = unalignedWords
        self.alignmentError = alignmentError
        self.metrics = metrics
    }
}

/// Output returned by standalone forced alignment `CohereTranscriber.align(...)`.
public struct AlignmentResult: Sendable, Equatable {
    public let text: String
    public let words: [TimedWord]
    public let unalignedWords: [UnalignedWord]
    public let alignmentError: String?
    public let metrics: TranscriptionMetrics
}

/// Errors thrown by `CohereTranscribeCoreAI`.
public enum CohereTranscribeError: Error, LocalizedError, Sendable {
    case missingFile(String)
    case invalidMetadata(String)
    case unsupportedLanguage(String)
    case unsupportedAudioFormat(String)
    case metalUnavailable(String)
    case coreAIError(String)
    case audioLoadFailed(String)

    public var errorDescription: String? {
        switch self {
        case .missingFile(let p): return "Missing required bundle file: \(p)"
        case .invalidMetadata(let m): return "Invalid bundle metadata: \(m)"
        case .unsupportedLanguage(let l): return "Unsupported language code: \(l)"
        case .unsupportedAudioFormat(let m): return "Unsupported audio format: \(m)"
        case .metalUnavailable(let m): return "Metal initialization error: \(m)"
        case .coreAIError(let m): return "Core AI runtime error: \(m)"
        case .audioLoadFailed(let m): return "Failed to load audio: \(m)"
        }
    }
}

// MARK: - Bundle Metadata & Processor Config Decoding

public struct BundleMetadata: Codable, Sendable {
    public struct Assets: Codable, Sendable {
        public let encoder: String
        public let decoder: String
        public let alignment: String
    }

    public struct EncoderConfig: Codable, Sendable {
        public let numMelBins: Int
        public let hiddenSize: Int
        public let numHiddenLayers: Int
        public let numAttentionHeads: Int
        public let subsamplingFactor: Int

        enum CodingKeys: String, CodingKey {
            case numMelBins = "num_mel_bins"
            case hiddenSize = "hidden_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case subsamplingFactor = "subsampling_factor"
        }
    }

    public struct DecoderConfig: Codable, Sendable {
        public let hiddenSize: Int
        public let numHiddenLayers: Int
        public let numAttentionHeads: Int
        public let numKeyValueHeads: Int
        public let headDim: Int

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case headDim = "head_dim"
        }
    }

    public struct AlignmentHeadConfig: Codable, Sendable {
        public let wordTimestampLayer: Int
        public let wordBoundaryLayer: Int
        public let vocabSize: Int
        public let hiddenSize: Int

        enum CodingKeys: String, CodingKey {
            case wordTimestampLayer = "word_timestamp_layer"
            case wordBoundaryLayer = "word_boundary_layer"
            case vocabSize = "vocab_size"
            case hiddenSize = "hidden_size"
        }
    }

    public struct ModelConfig: Codable, Sendable {
        public let architecture: String
        public let vocabSize: Int
        public let bosTokenID: Int
        public let eosTokenID: Int
        public let padTokenID: Int
        public let decoderStartTokenID: Int
        public let maxDecoderLength: Int
        public let maxEncoderFrames: Int
        public let melFramesMultiple: Int
        public let minMelFrames: Int
        public let encoder: EncoderConfig
        public let decoder: DecoderConfig
        public let alignmentHead: AlignmentHeadConfig

        enum CodingKeys: String, CodingKey {
            case architecture
            case vocabSize = "vocab_size"
            case bosTokenID = "bos_token_id"
            case eosTokenID = "eos_token_id"
            case padTokenID = "pad_token_id"
            case decoderStartTokenID = "decoder_start_token_id"
            case maxDecoderLength = "max_decoder_length"
            case maxEncoderFrames = "max_encoder_frames"
            case melFramesMultiple = "mel_frames_multiple"
            case minMelFrames = "min_mel_frames"
            case encoder
            case decoder
            case alignmentHead = "alignment_head"
        }
    }

    public let metadataVersion: String
    public let name: String
    public let decoderFormat: String?
    public let dtype: String
    public let compression: String
    public let assets: Assets
    public let processorDir: String
    public let config: ModelConfig

    enum CodingKeys: String, CodingKey {
        case metadataVersion = "metadata_version"
        case name
        case decoderFormat = "decoder_format"
        case dtype
        case compression
        case assets
        case processorDir = "processor_dir"
        case config
    }

    public static func load(from bundleURL: URL) throws -> BundleMetadata {
        let url = bundleURL.appendingPathComponent("metadata.json")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw CohereTranscribeError.missingFile(url.path)
        }
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(BundleMetadata.self, from: data)
    }
}

public struct ProcessorConfig: Codable, Sendable {
    public struct FeatureExtractorConfig: Codable, Sendable {
        public let featureSize: Int
        public let samplingRate: Int
        public let nFFT: Int
        public let winLength: Int
        public let hopLength: Int
        public let preemphasis: Double
        public let dither: Double
        public let maxAudioClipS: Double
        public let overlapChunkSecond: Double

        enum CodingKeys: String, CodingKey {
            case featureSize = "feature_size"
            case samplingRate = "sampling_rate"
            case nFFT = "n_fft"
            case winLength = "win_length"
            case hopLength = "hop_length"
            case preemphasis
            case dither
            case maxAudioClipS = "max_audio_clip_s"
            case overlapChunkSecond = "overlap_chunk_second"
        }
    }

    public struct PromptSlot: Codable, Sendable {
        public let values: [String]
        public let `default`: String?
        public let auto: String?
    }

    public let featureExtractor: FeatureExtractorConfig
    public let subsamplingFactor: Int
    public let wordBoundaryWindowFrames: Int
    public let wordBoundaryPenalty: Double
    public let wordBoundaryMinDurationFrames: Int
    public let promptTemplate: [String]
    public let promptSlots: [String: PromptSlot]

    enum CodingKeys: String, CodingKey {
        case featureExtractor = "feature_extractor"
        case subsamplingFactor = "subsampling_factor"
        case wordBoundaryWindowFrames = "word_boundary_window_frames"
        case wordBoundaryPenalty = "word_boundary_penalty"
        case wordBoundaryMinDurationFrames = "word_boundary_min_duration_frames"
        case promptTemplate = "prompt_template"
        case promptSlots = "prompt_slots"
    }

    public static func load(from processorDir: URL) throws -> ProcessorConfig {
        let url = processorDir.appendingPathComponent("processor_config.json")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw CohereTranscribeError.missingFile(url.path)
        }
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(ProcessorConfig.self, from: data)
    }
}
