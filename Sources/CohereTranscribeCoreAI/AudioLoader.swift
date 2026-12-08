import Accelerate
import AVFoundation
import Foundation

/// Native Apple `AVFoundation` audio loader and energy-based long-audio chunker matching
/// `CohereAsrFeatureExtractor`.
public enum AudioLoader {
    public static let targetSampleRate: Double = 16_000.0

    /// Loads any audio file supported by `AVFoundation` (WAV, FLAC, M4A, MP3, CAF, AIFF, etc.),
    /// mixes down to mono (averaging channels), and resamples to 16 kHz `Float32` PCM in `[-1, 1]`.
    public static func loadMono16kHz(from url: URL) throws -> [Float] {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw CohereTranscribeError.missingFile(url.path)
        }

        let audioFile: AVAudioFile
        do {
            audioFile = try AVAudioFile(forReading: url)
        } catch {
            throw CohereTranscribeError.audioLoadFailed("Unable to open \(url.lastPathComponent): \(error)")
        }

        let srcFormat = audioFile.processingFormat
        let srcFrames = AVAudioFrameCount(audioFile.length)
        if srcFrames == 0 {
            return []
        }

        // Fast path: already 16 kHz Float32 non-interleaved (standard PCM WAV)
        if abs(srcFormat.sampleRate - targetSampleRate) < 1e-3,
           srcFormat.commonFormat == .pcmFormatFloat32,
           !srcFormat.isInterleaved
        {
            guard let buffer = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: srcFrames) else {
                throw CohereTranscribeError.audioLoadFailed("Failed to allocate PCM buffer")
            }
            try audioFile.read(into: buffer)
            let count = Int(buffer.frameLength)
            let chCount = Int(srcFormat.channelCount)
            guard let channels = buffer.floatChannelData else {
                throw CohereTranscribeError.audioLoadFailed("Missing float channel data")
            }
            if chCount == 1 {
                return Array(UnsafeBufferPointer(start: channels[0], count: count))
            }
            var mono = [Float](repeating: 0, count: count)
            let scale = 1.0 / Float(chCount)
            for c in 0..<chCount {
                var s = scale
                vDSP_vsma(channels[c], 1, &s, mono, 1, &mono, 1, vDSP_Length(count))
            }
            return mono
        }

        // General path: resample & downmix via AVAudioConverter
        guard let dstFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: targetSampleRate,
            channels: 1,
            interleaved: false
        ), let converter = AVAudioConverter(from: srcFormat, to: dstFormat) else {
            throw CohereTranscribeError.unsupportedAudioFormat(
                "Cannot create AVAudioConverter from \(srcFormat) to 16 kHz mono Float32"
            )
        }

        let ratio = targetSampleRate / srcFormat.sampleRate
        let estimatedOutFrames = AVAudioFrameCount(ceil(Double(srcFrames) * ratio)) + 1024
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: dstFormat, frameCapacity: estimatedOutFrames) else {
            throw CohereTranscribeError.audioLoadFailed("Failed to allocate output PCM buffer")
        }

        // Read full source into memory once, then feed converter cleanly
        guard let srcBuffer = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: srcFrames) else {
            throw CohereTranscribeError.audioLoadFailed("Failed to allocate source PCM buffer")
        }
        try audioFile.read(into: srcBuffer)

        // Ensure multi-channel averages instead of dropping channels
        let readCompleted = ManagedAtomicBool(false)
        var convError: NSError?
        var collected: [Float] = []
        collected.reserveCapacity(Int(estimatedOutFrames))

        while true {
            outBuffer.frameLength = 0
            let status = converter.convert(to: outBuffer, error: &convError) { _, outStatus in
                if readCompleted.exchange(true) {
                    outStatus.pointee = .endOfStream
                    return nil
                }
                outStatus.pointee = .haveData
                return srcBuffer
            }
            if let convError {
                throw CohereTranscribeError.audioLoadFailed("Audio conversion failed: \(convError)")
            }
            let produced = Int(outBuffer.frameLength)
            if produced > 0, let ptr = outBuffer.floatChannelData?[0] {
                collected.append(contentsOf: UnsafeBufferPointer(start: ptr, count: produced))
            }
            if status == .endOfStream || status == .error || produced == 0 {
                break
            }
        }
        return collected
    }

    /// Splits audio longer than `maxAudioClipSeconds - overlapChunkSeconds` at quiet energy
    /// boundaries, mirroring `CohereAsrFeatureExtractor._split_audio_chunks_energy`.
    public static func splitAudioChunksEnergy(
        _ waveform: [Float],
        samplingRate: Int = 16_000,
        maxAudioClipSeconds: Double = 35.0,
        overlapChunkSeconds: Double = 5.0,
        minEnergyWindowSamples: Int = 1_600
    ) -> [ArraySlice<Float>] {
        let fastPathThresholdS = max(0.0, maxAudioClipSeconds - overlapChunkSeconds)
        let durationS = Double(waveform.count) / Double(samplingRate)
        if durationS <= fastPathThresholdS {
            return [waveform[...]]
        }

        let chunkSize = max(1, Int((maxAudioClipSeconds * Double(samplingRate)).rounded()))
        let boundaryContextSize = max(1, Int((overlapChunkSeconds * Double(samplingRate)).rounded()))
        let totalSamples = waveform.count
        if totalSamples <= chunkSize {
            return [waveform[...]]
        }

        var slices: [ArraySlice<Float>] = []
        var idx = 0
        while idx < totalSamples {
            if idx + chunkSize >= totalSamples {
                slices.append(waveform[idx..<totalSamples])
                break
            }
            let searchStart = max(idx, idx + chunkSize - boundaryContextSize)
            let searchEnd = min(idx + chunkSize, totalSamples)
            let rawSplit: Int
            if searchEnd <= searchStart {
                rawSplit = idx + chunkSize
            } else {
                rawSplit = findSplitPointEnergy(
                    waveform: waveform,
                    startIdx: searchStart,
                    endIdx: searchEnd,
                    windowSamples: minEnergyWindowSamples
                )
            }
            let splitPoint = max(idx + 1, min(rawSplit, totalSamples))
            if splitPoint > idx {
                slices.append(waveform[idx..<splitPoint])
            }
            idx = splitPoint
        }
        return slices
    }

    private static func findSplitPointEnergy(
        waveform: [Float],
        startIdx: Int,
        endIdx: Int,
        windowSamples: Int
    ) -> Int {
        let segLen = endIdx - startIdx
        if segLen <= windowSamples {
            return (startIdx + endIdx) / 2
        }
        var minEnergy = Float.infinity
        var quietestIdx = startIdx
        let upper = segLen - windowSamples
        waveform.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            var i = 0
            while i < upper {
                var meanSq: Float = 0
                vDSP_measqv(base.advanced(by: startIdx + i), 1, &meanSq, vDSP_Length(windowSamples))
                let energy = sqrtf(meanSq)
                if energy < minEnergy {
                    minEnergy = energy
                    quietestIdx = startIdx + i
                }
                i += windowSamples
            }
        }
        return quietestIdx
    }
}

/// Tiny lock-free helper for Swift 6 Sendable capture inside `AVAudioConverter` input block.
private final class ManagedAtomicBool: @unchecked Sendable {
    private var value: Bool
    init(_ initial: Bool) { self.value = initial }
    func exchange(_ newValue: Bool) -> Bool {
        let old = value
        value = newValue
        return old
    }
}
