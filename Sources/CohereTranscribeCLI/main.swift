import CohereTranscribeCoreAI
import Foundation

@available(macOS 27.0, *)
@main
struct CohereTranscribeCLI {
    struct CLIOptions {
        var bundlePath: String = ""
        var audioPath: String?
        var language: String?
        var mode: TranscriptMode = .verbatim
        var timestamps: Bool = false
        var stream: Bool = false
        var alignText: String?
        var computeUnit: ComputeBackend = .gpu
        var pipelineDepth: Int = 2
        var enableBucketing: Bool = true
        var noCache: Bool = false
        var warmUp: Bool = false
        var benchmarkRuns: Int = 0
        var verifySamplesPath: String?
        var verifyLanguages: Set<String>?
        var jsonOutput: Bool = false
    }

    static func printUsage() {
        let usage = """
        cohere-transcribe — Native Apple Core AI + Metal CLI for Cohere Transcribe 2.0

        Usage:
          cohere-transcribe --bundle <bundle_dir> --audio <file.wav> [options]
          cohere-transcribe --bundle <bundle_dir> --verify-samples <samples.json> [options]

        Options:
          --bundle <dir>            Path to exported Core AI bundle directory (required)
          --audio <file>            Audio file to transcribe or align (wav/flac/m4a/mp3/caf)
          --language <code>         Language code (ar,de,el,en,es,fr,it,ja,ko,nl,pl,pt,vi,zh) or omit for auto
          --mode <verbatim|clean>   Transcript style (default: verbatim)
          --timestamps              Compute 10 ms word-level timestamps via alignment.aimodel
          --align-text <text>       Run standalone forced alignment for known transcript text
          --stream                  Stream decoded tokens to stdout as they arrive from GPU
          --compute-unit <unit>     gpu (default), cpu, neural_engine, default
          --pipeline-depth <K>      GPU decode steps in flight (1..16, default: 2)
          --no-buckets              Disable encoder mel-frame bucketing
          --no-cache                Disable Core AI on-disk specialization cache
          --warmup                  Pre-warm GPU specializations before timing
          --benchmark <N>           Run N steady-state timed iterations after warmup
          --verify-samples <json>   Verify multilingual accuracy & timestamps against HF tests/samples.json
          --verify-langs <csv>      Filter --verify-samples to comma-separated languages (e.g. ar,de,en,es,fr,ja)
          --json                    Emit structured JSON output
          -h, --help                Show this help message
        """
        print(usage)
    }

    static func parseArgs(_ args: [String]) throws -> CLIOptions {
        var opts = CLIOptions()
        var i = 1
        while i < args.count {
            let arg = args[i]
            func nextVal(_ flag: String) throws -> String {
                i += 1
                guard i < args.count else {
                    throw NSError(domain: "CLI", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing value for \(flag)"])
                }
                return args[i]
            }

            switch arg {
            case "-h", "--help":
                printUsage()
                exit(0)
            case "--bundle":
                opts.bundlePath = try nextVal(arg)
            case "--audio":
                opts.audioPath = try nextVal(arg)
            case "--language":
                let val = try nextVal(arg)
                opts.language = (val.lowercased() == "auto" || val.isEmpty) ? nil : val
            case "--mode":
                let val = try nextVal(arg)
                guard let m = TranscriptMode(rawValue: val) else {
                    throw NSError(domain: "CLI", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid --mode \(val)"])
                }
                opts.mode = m
            case "--timestamps":
                opts.timestamps = true
            case "--stream":
                opts.stream = true
            case "--align-text":
                opts.alignText = try nextVal(arg)
            case "--compute-unit":
                let val = try nextVal(arg)
                guard let cu = ComputeBackend(rawValue: val) else {
                    throw NSError(domain: "CLI", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid --compute-unit \(val)"])
                }
                opts.computeUnit = cu
            case "--pipeline-depth":
                opts.pipelineDepth = Int(try nextVal(arg)) ?? 2
            case "--no-buckets":
                opts.enableBucketing = false
            case "--no-cache":
                opts.noCache = true
            case "--warmup":
                opts.warmUp = true
            case "--benchmark":
                opts.benchmarkRuns = Int(try nextVal(arg)) ?? 5
            case "--verify-samples":
                opts.verifySamplesPath = try nextVal(arg)
            case "--verify-langs":
                let csv = try nextVal(arg)
                opts.verifyLanguages = Set(csv.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces).lowercased() })
            case "--json":
                opts.jsonOutput = true
            default:
                throw NSError(domain: "CLI", code: 1, userInfo: [NSLocalizedDescriptionKey: "Unknown argument: \(arg)"])
            }
            i += 1
        }
        return opts
    }

    static func main() async {
        do {
            let opts = try parseArgs(CommandLine.arguments)
            guard !opts.bundlePath.isEmpty else {
                printUsage()
                exit(1)
            }

            let config = RuntimeConfiguration(
                computeBackend: opts.computeUnit,
                pipelineDepth: opts.pipelineDepth,
                enableEncoderBucketing: opts.enableBucketing,
                useSpecializationCache: !opts.noCache
            )

            let tLoad0 = CFAbsoluteTimeGetCurrent()
            let transcriber = try await CohereTranscriber(
                bundleURL: URL(fileURLWithPath: opts.bundlePath),
                configuration: config,
                loadAlignmentModel: opts.timestamps || opts.alignText != nil || opts.verifySamplesPath != nil
            )
            let loadSec = CFAbsoluteTimeGetCurrent() - tLoad0

            if opts.warmUp {
                try await transcriber.warmUp(includeAlignment: opts.timestamps || opts.verifySamplesPath != nil)
            }

            if let samplesPath = opts.verifySamplesPath {
                try await runVerifySamples(
                    transcriber: transcriber,
                    samplesPath: samplesPath,
                    languageFilter: opts.verifyLanguages,
                    returnTimestamps: opts.timestamps,
                    loadSec: loadSec
                )
                return
            }

            guard let audioPath = opts.audioPath else {
                fputs("Error: specify either --audio <file> or --verify-samples <samples.json>\n", stderr)
                exit(1)
            }
            let audioURL = URL(fileURLWithPath: audioPath)

            if let alignText = opts.alignText {
                let res = try await transcriber.align(
                    audioURL: audioURL,
                    transcript: alignText,
                    language: opts.language
                )
                printAlignment(res, loadSec: loadSec, json: opts.jsonOutput)
                return
            }

            if opts.benchmarkRuns > 0 {
                let samples = try AudioLoader.loadMono16kHz(from: audioURL)
                // Warmup pass
                _ = try await transcriber.transcribe(
                    samples: samples,
                    language: opts.language,
                    mode: opts.mode,
                    returnTimestamps: opts.timestamps
                )

                var totals: [Double] = []
                var fes: [Double] = []
                var encs: [Double] = []
                var decs: [Double] = []
                var alnM: [Double] = []
                var alnP: [Double] = []
                var lastRes: TranscriptionResult?

                for _ in 0..<opts.benchmarkRuns {
                    let res = try await transcriber.transcribe(
                        samples: samples,
                        language: opts.language,
                        mode: opts.mode,
                        returnTimestamps: opts.timestamps
                    )
                    let m = res.metrics
                    totals.append(m.totalSeconds * 1000.0)
                    fes.append(m.featureExtractionSeconds * 1000.0)
                    encs.append(m.encodeSeconds * 1000.0)
                    decs.append(m.decodeSeconds * 1000.0)
                    alnM.append(m.alignModelSeconds * 1000.0)
                    alnP.append(m.alignPostprocessSeconds * 1000.0)
                    lastRes = res
                }

                if let res = lastRes {
                    let meanTot = totals.reduce(0, +) / Double(totals.count)
                    let meanFE = fes.reduce(0, +) / Double(fes.count)
                    let meanEnc = encs.reduce(0, +) / Double(encs.count)
                    let meanDec = decs.reduce(0, +) / Double(decs.count)
                    let meanAM = alnM.reduce(0, +) / Double(alnM.count)
                    let meanAP = alnP.reduce(0, +) / Double(alnP.count)
                    let durS = res.metrics.audioDurationSeconds
                    let rtfx = durS / (meanTot / 1000.0)
                    let tokPerSec = Double(res.metrics.generatedTokenCount) / (meanDec / 1000.0)

                    print("Bundle:       \(transcriber.metadata.name) (load: \(String(format: "%.2f", loadSec))s, depth=\(opts.pipelineDepth), buckets=\(opts.enableBucketing))")
                    print("Audio:        \(audioURL.lastPathComponent) (\(String(format: "%.2f", durS))s)")
                    print("Transcript:   \(res.text)")
                    print(String(
                        format: "Steady (%dx): total=%.2f ms (%.1fx RT) | mel=%.2f ms | enc=%.2f ms | dec=%.2f ms (%d tok, %.0f tok/s) | aln=%.2f+%.2f ms",
                        opts.benchmarkRuns, meanTot, rtfx, meanFE, meanEnc, meanDec,
                        res.metrics.generatedTokenCount, tokPerSec, meanAM, meanAP
                    ))
                }
                return
            }

            var streamCallback: (@Sendable (String) -> Void)? = nil
            if opts.stream {
                streamCallback = { piece in
                    FileHandle.standardOutput.write(Data(piece.utf8))
                }
            }

            let result = try await transcriber.transcribe(
                audioURL: audioURL,
                language: opts.language,
                mode: opts.mode,
                returnTimestamps: opts.timestamps,
                onTokenText: streamCallback
            )
            if opts.stream {
                print("")
            }
            printTranscription(result, bundleName: transcriber.metadata.name, loadSec: loadSec, json: opts.jsonOutput)
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    static func printTranscription(_ res: TranscriptionResult, bundleName: String, loadSec: Double, json: Bool) {
        if json {
            let payload: [String: Any] = [
                "bundle": bundleName,
                "text": res.text,
                "words": res.words.map { ["text": $0.text, "start": $0.start, "end": $0.end] },
                "metrics": [
                    "audio_s": res.metrics.audioDurationSeconds,
                    "total_ms": res.metrics.totalSeconds * 1000.0,
                    "mel_ms": res.metrics.featureExtractionSeconds * 1000.0,
                    "encode_ms": res.metrics.encodeSeconds * 1000.0,
                    "decode_ms": res.metrics.decodeSeconds * 1000.0,
                    "align_model_ms": res.metrics.alignModelSeconds * 1000.0,
                    "align_post_ms": res.metrics.alignPostprocessSeconds * 1000.0,
                    "rtfx": res.metrics.realTimeFactorX,
                    "decode_tok_s": res.metrics.decodeTokensPerSecond,
                    "generated_tokens": res.metrics.generatedTokenCount,
                ],
            ]
            if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys]),
               let str = String(data: data, encoding: .utf8)
            {
                print(str)
            }
            return
        }

        print("Transcript: \(res.text)")
        if !res.words.isEmpty {
            print("Words (\(res.words.count)):")
            for w in res.words {
                print(String(format: "  [%6.2f - %6.2f] %@", w.start, w.end, w.text))
            }
        }
        let m = res.metrics
        print(String(
            format: "Timing: total=%.2f ms (%.1fx RT on %.2fs audio) | mel=%.2f ms | enc=%.2f ms | dec=%.2f ms (%d tok, %.0f tok/s) | aln=%.2f+%.2f ms | load=%.2fs",
            m.totalSeconds * 1000.0, m.realTimeFactorX, m.audioDurationSeconds,
            m.featureExtractionSeconds * 1000.0, m.encodeSeconds * 1000.0,
            m.decodeSeconds * 1000.0, m.generatedTokenCount, m.decodeTokensPerSecond,
            m.alignModelSeconds * 1000.0, m.alignPostprocessSeconds * 1000.0, loadSec
        ))
    }

    static func printAlignment(_ res: AlignmentResult, loadSec: Double, json: Bool) {
        if json {
            let payload: [String: Any] = [
                "text": res.text,
                "words": res.words.map { ["text": $0.text, "start": $0.start, "end": $0.end] },
                "unaligned_words": res.unalignedWords.map { ["text": $0.text, "index": $0.index] },
                "alignment_error": res.alignmentError as Any,
            ]
            if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys]),
               let str = String(data: data, encoding: .utf8)
            {
                print(str)
            }
            return
        }
        for w in res.words {
            print(String(format: "  [%6.2f - %6.2f] %@", w.start, w.end, w.text))
        }
        let m = res.metrics
        print(String(
            format: "Align timing: total=%.2f ms (%.1fx RT) | mel=%.2f ms | enc=%.2f ms | aln=%.2f+%.2f ms | load=%.2fs",
            m.totalSeconds * 1000.0, m.realTimeFactorX,
            m.featureExtractionSeconds * 1000.0, m.encodeSeconds * 1000.0,
            m.alignModelSeconds * 1000.0, m.alignPostprocessSeconds * 1000.0, loadSec
        ))
    }

    // MARK: - Multilingual Ground-Truth Verification Suite

    private struct SampleTask {
        let sampleID: String
        let audioRelPath: String
        let language: String
        let mode: TranscriptMode
        let expectedText: String
        let nemoText: String?
        let expectedWords: [TimedWord]
    }

    static func runVerifySamples(
        transcriber: CohereTranscriber,
        samplesPath: String,
        languageFilter: Set<String>?,
        returnTimestamps: Bool,
        loadSec: Double
    ) async throws {
        let samplesURL = URL(fileURLWithPath: samplesPath)
        let testsDir = samplesURL.deletingLastPathComponent()
        let data = try Data(contentsOf: samplesURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rawSamples = root["samples"] as? [[String: Any]]
        else {
            throw NSError(domain: "CLI", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid samples.json structure"])
        }

        var tasks: [SampleTask] = []
        for entry in rawSamples {
            guard let lang = entry["language"] as? String,
                  let audioRel = entry["audio"] as? String,
                  let outputs = entry["outputs"] as? [String: Any]
            else { continue }
            if let filter = languageFilter, !filter.contains(lang.lowercased()) {
                continue
            }
            let sampleID = (entry["sample_id"] as? String) ?? audioRel
            for mode in [TranscriptMode.verbatim, TranscriptMode.clean] {
                guard let modeObj = outputs[mode.rawValue] as? [String: Any],
                      let transcript = modeObj["transcript"] as? String
                else { continue }
                let nemoText = modeObj["nemo_transcript"] as? String
                var words: [TimedWord] = []
                if let rawWords = modeObj["words"] as? [[Any]] {
                    for w in rawWords where w.count >= 3 {
                        if let t = w[0] as? String,
                           let s = (w[1] as? NSNumber)?.doubleValue,
                           let e = (w[2] as? NSNumber)?.doubleValue
                        {
                            words.append(TimedWord(text: t, start: s, end: e))
                        }
                    }
                }
                tasks.append(
                    SampleTask(
                        sampleID: sampleID,
                        audioRelPath: audioRel,
                        language: lang,
                        mode: mode,
                        expectedText: transcript,
                        nemoText: nemoText,
                        expectedWords: words
                    )
                )
            }
        }

        // Preload audio once per unique file and warm up encountered encoder buckets
        var pcmCache: [String: [Float]] = [:]
        var neededBuckets = Set<Int>()
        for t in tasks {
            if pcmCache[t.audioRelPath] == nil {
                let wavURL = testsDir.appendingPathComponent(t.audioRelPath)
                let pcm = try AudioLoader.loadMono16kHz(from: wavURL)
                pcmCache[t.audioRelPath] = pcm
                let fe = transcriber.melExtractor.extract(
                    waveform: pcm[...],
                    buckets: transcriber.configuration.enableEncoderBucketing ? transcriber.configuration.encoderMelBuckets : nil
                )
                neededBuckets.insert(fe.paddedFrames)
            }
        }
        try await transcriber.warmUp(buckets: neededBuckets.sorted(), includeAlignment: returnTimestamps)

        var exactMatches = 0
        var wordCountMatches = 0
        var wordCountTotal = 0
        var maxTsDiffMs = 0.0
        var sumTsDiffMs = 0.0
        var tsWordChecks = 0
        var totalAudioS = 0.0
        var totalWallS = 0.0
        var totalEncMs = 0.0
        var totalDecMs = 0.0
        var totalAlnMs = 0.0
        var totalTokens = 0

        print("Verifying \(tasks.count) test cases on \(transcriber.metadata.name) (load=\(String(format: "%.2f", loadSec))s, depth=\(transcriber.configuration.pipelineDepth), buckets=\(transcriber.configuration.enableEncoderBucketing))...")
        for t in tasks {
            let pcm = pcmCache[t.audioRelPath]!
            let res = try await transcriber.transcribe(
                samples: pcm,
                language: t.language,
                mode: t.mode,
                returnTimestamps: returnTimestamps
            )
            let ok = (res.text == t.expectedText) || (t.nemoText != nil && res.text == t.nemoText)
            if ok { exactMatches += 1 }

            var clipMaxDiffMs = 0.0
            var wcStr = ""
            if returnTimestamps && !t.expectedWords.isEmpty {
                wordCountTotal += 1
                if res.words.count == t.expectedWords.count {
                    wordCountMatches += 1
                    for (got, ref) in zip(res.words, t.expectedWords) {
                        let d = max(abs(got.start - ref.start), abs(got.end - ref.end)) * 1000.0
                        if d > clipMaxDiffMs { clipMaxDiffMs = d }
                        if d > maxTsDiffMs { maxTsDiffMs = d }
                        sumTsDiffMs += d
                        tsWordChecks += 1
                    }
                    wcStr = String(format: " | tsMax=%3.0fms (%d w)", clipMaxDiffMs, res.words.count)
                } else {
                    wcStr = " | words=\(res.words.count)/\(t.expectedWords.count)"
                }
            }

            let m = res.metrics
            totalAudioS += m.audioDurationSeconds
            totalWallS += m.totalSeconds
            totalEncMs += m.encodeSeconds * 1000.0
            totalDecMs += m.decodeSeconds * 1000.0
            totalAlnMs += (m.alignModelSeconds + m.alignPostprocessSeconds) * 1000.0
            totalTokens += m.generatedTokenCount

            let status = ok ? "OK  " : "DIFF"
            print(String(
                format: "  [%@] %@/%-8@ %5.1fms (%5.1fx RT | enc=%4.1f dec=%4.1f %3d tok)%@",
                status, t.language, t.mode.rawValue,
                m.totalSeconds * 1000.0, m.realTimeFactorX,
                m.encodeSeconds * 1000.0, m.decodeSeconds * 1000.0, m.generatedTokenCount,
                wcStr
            ))
            if !ok {
                print("    REF: \(t.expectedText)")
                print("    GOT: \(res.text)")
            }
        }

        let aggRTFx = totalAudioS / max(totalWallS, 1e-9)
        let aggTokPerSec = Double(totalTokens) / max(totalDecMs / 1000.0, 1e-9)
        let meanTsMs = tsWordChecks > 0 ? (sumTsDiffMs / Double(tsWordChecks)) : 0.0
        let tsSummary = returnTimestamps
            ? String(format: " | wordsExact=%d/%d | tsMean=%.1fms tsMax=%.0fms (%d words)", wordCountMatches, wordCountTotal, meanTsMs, maxTsDiffMs, tsWordChecks)
            : ""
        print(String(
            format: "SUMMARY [%@]: %d/%d exact | %.1fx RT (%.1fs audio in %.2fs | enc=%.1fms dec=%.1fms aln=%.1fms avg | %.0f tok/s)%@",
            transcriber.metadata.name,
            exactMatches, tasks.count,
            aggRTFx,
            totalAudioS, totalWallS,
            totalEncMs / Double(tasks.count), totalDecMs / Double(tasks.count), totalAlnMs / Double(tasks.count),
            aggTokPerSec,
            tsSummary
        ))
    }
}
