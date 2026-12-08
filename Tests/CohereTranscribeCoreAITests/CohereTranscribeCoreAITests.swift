import Foundation
import Testing
@testable import CohereTranscribeCoreAI

@Suite("CohereTranscribeCoreAI Tests")
struct CohereTranscribeCoreAITests {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    @Test("Mel spectrogram produces expected shapes and finite normalized values")
    func testMelExtractorShapeAndStats() {
        let extractor = CohereMelExtractor()
        // 2.0 seconds of 440 Hz sine wave at 16 kHz
        let n = 32_000
        let pcm = (0..<n).map { i in sinf(2.0 * Float.pi * 440.0 * Float(i) / 16_000.0) * 0.2 }
        let out = extractor.extract(waveform: pcm[...], buckets: [512, 1024, 1536, 2048, 2560, 3072, 4096])

        #expect(out.validFrames == 200)
        #expect(out.validEncoderFrames == 25)
        #expect(out.paddedFrames == 512)
        #expect(out.paddedEncoderFrames == 64)
        #expect(out.features.count == 512 * 128)
        #expect(out.attentionMask.count == 512)
        #expect(out.attentionMask[0] == 1)
        #expect(out.attentionMask[199] == 1)
        #expect(out.attentionMask[200] == 0)
        #expect(out.features.allSatisfy { $0.isFinite })

        // Verify per-bin mean is ~0 over valid frames
        for bin in 0..<128 {
            var sum: Double = 0
            for t in 0..<200 {
                sum += Double(out.features[t * 128 + bin])
            }
            #expect(abs(sum / 200.0) < 1e-4)
        }
        // Verify padded frames are strictly 0
        for idx in (200 * 128)..<(512 * 128) {
            #expect(out.features[idx] == 0.0)
        }
    }

    @Test("Prompt builder, BPE decode, and alignment normalizer match HF behavior")
    func testTokenizerAndProcessor() throws {
        let procDir = Self.repoRoot.appendingPathComponent("exports/cohere-transcribe-2.0-nano/processor")
        guard FileManager.default.fileExists(atPath: procDir.path) else {
            return
        }
        let proc = try CohereProcessor(processorDir: procDir)
        let prompt = try proc.buildPromptIDs(language: "en", mode: .verbatim)
        #expect(prompt.count == 6)
        #expect(prompt[0] == proc.tokenizer.tokenID(for: "▁"))
        #expect(prompt[5] == proc.tokenizer.tokenID(for: "<|en|>"))

        let autoPrompt = try proc.buildPromptIDs(language: nil, mode: .clean)
        #expect(autoPrompt[4] == proc.tokenizer.tokenID(for: "<|clean|>"))
        #expect(autoPrompt[5] == proc.tokenizer.tokenID(for: "<|unklang|>"))

        // Alignment normalizer keeps decimal points between digits, drops punctuation, folds ß -> ss
        #expect(CohereBPETokenizer.normalizeForAlignment("Hello, world! 3.14.") == "▁Hello▁world▁3.14")
        #expect(CohereBPETokenizer.unicodeNFKCAndCasefold("Straße") == "strasse")
        #expect(CohereProcessor.isChineseOrJapaneseScript("ロスビー数とは"))
        #expect(!CohereProcessor.isChineseOrJapaneseScript("Hello world"))
    }

    @Test("Word boundary DP places monotonic boundaries within windows")
    func testWordBoundaryDP() {
        let T = 100
        var startScores = [Double](repeating: -2.0, count: T)
        var endScores = [Double](repeating: -2.0, count: T)
        startScores[10] = -0.01
        endScores[28] = -0.01
        startScores[35] = -0.01
        endScores[60] = -0.01

        let placed = WordTimestampAligner.placeWordBoundaries(
            startScores: startScores,
            endScores: endScores,
            anchors: [(12.0, 26.0), (34.0, 58.0)],
            window: 48.0,
            penalty: 0.05,
            minDuration: 6
        )
        #expect(placed != nil)
        if let placed {
            #expect(placed.count == 2)
            #expect(placed[0].0 == 10 && placed[0].1 == 28)
            #expect(placed[1].0 == 35 && placed[1].1 == 60)
        }
    }

    @available(macOS 27.0, *)
    @Test("End-to-end Core AI Nano transcription, streaming, and standalone alignment")
    func testEndToEndNanoTranscriptionStreamingAndAlignment() async throws {
        let bundleURL = Self.repoRoot.appendingPathComponent("exports/cohere-transcribe-2.0-nano")
        let wavURL = Self.repoRoot.appendingPathComponent(
            "models/cohere-transcribe-2.0-nano/tests/audio/en_us-1671__row_000110.wav"
        )
        guard FileManager.default.fileExists(atPath: bundleURL.path),
              FileManager.default.fileExists(atPath: wavURL.path)
        else {
            return
        }

        let expected =
            "Congress began funding the Obscenity Initiative in fiscal 2005 and specified that the FBI must devote 10 agents to adult pornography."

        let transcriber = try await CohereTranscriber(bundleURL: bundleURL)

        let streamed = StreamCollector()
        let result = try await transcriber.transcribe(
            audioURL: wavURL,
            language: "en",
            mode: .verbatim,
            returnTimestamps: true,
            onTokenText: { piece in streamed.append(piece) }
        )
        #expect(result.text == expected)
        #expect(streamed.joined().trimmingCharacters(in: .whitespacesAndNewlines) == expected)
        #expect(result.words.count == 21)
        #expect(result.unalignedWords.isEmpty)
        #expect(result.alignmentError == nil)
        for i in 0..<result.words.count {
            #expect(result.words[i].end > result.words[i].start)
            if i > 0 {
                #expect(result.words[i].start >= result.words[i - 1].end)
            }
        }

        // Verify standalone forced alignment produces identical word spans
        let aligned = try await transcriber.align(
            audioURL: wavURL,
            transcript: expected,
            language: "en"
        )
        #expect(aligned.words == result.words)
    }
}

private final class StreamCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var chunks: [String] = []
    func append(_ s: String) {
        lock.lock()
        chunks.append(s)
        lock.unlock()
    }
    func joined() -> String {
        lock.lock()
        defer { lock.unlock() }
        return chunks.joined()
    }
}
