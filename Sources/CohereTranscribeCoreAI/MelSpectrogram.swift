import Accelerate
import Foundation

/// High-speed `Accelerate` (`vDSP` + `BLAS`) implementation of Hugging Face's
/// `CohereAsrFeatureExtractor` (16 kHz, 128 Slaney log-mel bins, preemphasis 0.97,
/// symmetric Hann window `win=400`, `n_fft=512`, `hop=160`, Bessel-corrected per-bin normalization).
public final class CohereMelExtractor: @unchecked Sendable {
    public struct ExtractedFeatures: Sendable {
        /// Row-major `(paddedFrames, numMelBins)` normalized log-mel features in `Float32`.
        public let features: [Float]
        /// Valid frame mask of length `paddedFrames` (`1` for valid frames `0..<validFrames`, `0` for padding).
        public let attentionMask: [Int32]
        /// Number of valid spectrogram frames (`audioSamples / hopLength`).
        public let validFrames: Int
        /// Number of valid encoder frames (`ceil(validFrames / subsamplingFactor)`).
        public let validEncoderFrames: Int
        /// Total right-padded mel frame count sent to the encoder (multiple of 8 or bucket size).
        public let paddedFrames: Int
        /// Total encoder frame count (`paddedFrames / subsamplingFactor`).
        public let paddedEncoderFrames: Int
    }

    public let numMelBins: Int
    public let samplingRate: Int
    public let nFFT: Int
    public let winLength: Int
    public let hopLength: Int
    public let preemphasis: Float
    public let dither: Float
    public let subsamplingFactor: Int
    public let minMelFrames: Int

    private let numFreqBins: Int
    private let log2N: vDSP_Length
    private let fftSetup: FFTSetup
    /// Full `nFFT`-length centered symmetric Hann window (`56` zeros + `400` Hann + `56` zeros).
    private let centeredWindow: [Float]
    /// Row-major `(numFreqBins, numMelBins)` transposed Slaney mel filterbank matrix for zero-transpose `vDSP_mmul`.
    private let melFilterbankT: [Float]

    private static let logZeroGuard: Float = 1.0 / 16_777_216.0  // 2^-24
    private static let normEpsilon: Float = 1e-5

    public init(
        numMelBins: Int = 128,
        samplingRate: Int = 16_000,
        nFFT: Int = 512,
        winLength: Int = 400,
        hopLength: Int = 160,
        preemphasis: Float = 0.97,
        dither: Float = 0.0,
        subsamplingFactor: Int = 8,
        minMelFrames: Int = 16
    ) {
        self.numMelBins = numMelBins
        self.samplingRate = samplingRate
        self.nFFT = nFFT
        self.winLength = winLength
        self.hopLength = hopLength
        self.preemphasis = preemphasis
        self.dither = dither
        self.subsamplingFactor = subsamplingFactor
        self.minMelFrames = minMelFrames
        self.numFreqBins = nFFT / 2 + 1
        self.log2N = vDSP_Length(round(log2(Double(nFFT))))

        guard let setup = vDSP_create_fftsetup(self.log2N, FFTRadix(kFFTRadix2)) else {
            fatalError("Failed to create vDSP FFTSetup for nFFT=\(nFFT)")
        }
        self.fftSetup = setup

        // Centered symmetric Hann window matching `torch.hann_window(win_length, periodic=False)`
        // zero-padded symmetrically to `n_fft`.
        var window = [Float](repeating: 0, count: nFFT)
        let padLeft = (nFFT - winLength) / 2
        let denom = Double(winLength - 1)
        for n in 0..<winLength {
            window[padLeft + n] = Float(0.5 - 0.5 * cos(2.0 * Double.pi * Double(n) / denom))
        }
        self.centeredWindow = window

        self.melFilterbankT = Self.makeSlaneyMelFilterbankTransposed(
            numFreqBins: self.numFreqBins,
            numMelBins: numMelBins,
            samplingRate: Double(samplingRate),
            minFrequency: 0.0,
            maxFrequency: Double(samplingRate) / 2.0
        )
    }

    deinit {
        vDSP_destroy_fftsetup(fftSetup)
    }

    /// Computes normalized log-mel features for a single audio chunk and pads right to either
    /// the next encoder bucket (when `buckets` is non-empty) or the next multiple of `subsamplingFactor`.
    public func extract(
        waveform: ArraySlice<Float>,
        buckets: [Int]? = nil,
        maxMelFrames: Int = 4096
    ) -> ExtractedFeatures {
        // Ensure minimum 100 ms (1600 samples -> 10 valid frames -> 2 valid encoder frames)
        // so validEncoderFrames >= 2 always satisfies the Core AI decoder's `enc_frames >= 2` constraint.
        let minSamples = max(hopLength * 2, 1600)
        var samples: [Float]
        if waveform.count < minSamples {
            samples = Array(waveform) + [Float](repeating: 0, count: minSamples - waveform.count)
        } else {
            samples = Array(waveform)
        }
        let nSamples = samples.count

        // 1. Optional deterministic dither (seeded by waveform length)
        if dither > 0 {
            var rng = SplitMix64(seed: UInt64(nSamples))
            for i in stride(from: 0, to: nSamples, by: 2) {
                let u1 = max(1e-12, rng.nextUniform())
                let u2 = rng.nextUniform()
                let r = sqrt(-2.0 * log(u1))
                let theta = 2.0 * Double.pi * u2
                samples[i] += dither * Float(r * cos(theta))
                if i + 1 < nSamples {
                    samples[i + 1] += dither * Float(r * sin(theta))
                }
            }
        }

        // 2. Preemphasis: y[0] = x[0], y[t] = x[t] - preemphasis * x[t-1]
        // Center-pad with nFFT/2 zeros on both sides directly while applying preemphasis!
        let padHalf = nFFT / 2
        var padded = [Float](repeating: 0, count: nSamples + nFFT)
        if preemphasis != 0 {
            padded[padHalf] = samples[0]
            var negPre = -preemphasis
            samples.withUnsafeBufferPointer { sBuf in
                padded.withUnsafeMutableBufferPointer { pBuf in
                    vDSP_vsma(
                        sBuf.baseAddress!, 1,
                        &negPre,
                        sBuf.baseAddress!.advanced(by: 1), 1,
                        pBuf.baseAddress!.advanced(by: padHalf + 1), 1,
                        vDSP_Length(nSamples - 1)
                    )
                }
            }
        } else {
            samples.withUnsafeBufferPointer { sBuf in
                padded.withUnsafeMutableBufferPointer { pBuf in
                    pBuf.baseAddress!.advanced(by: padHalf).update(from: sBuf.baseAddress!, count: nSamples)
                }
            }
        }

        // 3. Valid frame count matching HF:
        //    features_lengths = (audio_lengths + n_fft//2 * 2 - n_fft) // hop_length = nSamples // hopLength
        let validFrames = min(maxMelFrames, max(2, nSamples / hopLength))
        let validEncoderFrames = max(2, (validFrames + subsamplingFactor - 1) / subsamplingFactor)
        let minRequiredPadded = max(minMelFrames, validEncoderFrames * subsamplingFactor)

        let paddedFrames: Int
        if let buckets, !buckets.isEmpty,
           let chosen = buckets.first(where: { $0 >= minRequiredPadded && $0 <= maxMelFrames })
        {
            paddedFrames = chosen
        } else {
            paddedFrames = min(maxMelFrames, minRequiredPadded)
        }
        let paddedEncoderFrames = paddedFrames / subsamplingFactor

        // 4. Batched STFT power spectrum: row-major (validFrames, numFreqBins)
        // We store powerSpectra as (validFrames, numFreqBins) so BLAS computes:
        //   melSpec (validFrames, numMelBins) = powerSpectra (validFrames, numFreqBins) * melFilterbank^T (numFreqBins, numMelBins)
        // directly in the target (T, 128) memory layout — ZERO transpose!
        var powerSpectra = [Float](repeating: 0, count: validFrames * numFreqBins)
        let halfN = nFFT / 2
        var windowed = [Float](repeating: 0, count: nFFT)
        var realBuf = [Float](repeating: 0, count: halfN)
        var imagBuf = [Float](repeating: 0, count: halfN)

        padded.withUnsafeBufferPointer { padPtr in
            centeredWindow.withUnsafeBufferPointer { winPtr in
                powerSpectra.withUnsafeMutableBufferPointer { powPtr in
                    realBuf.withUnsafeMutableBufferPointer { rBuf in
                        imagBuf.withUnsafeMutableBufferPointer { iBuf in
                            var split = DSPSplitComplex(realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
                            let pBase = padPtr.baseAddress!
                            let wBase = winPtr.baseAddress!
                            let outBase = powPtr.baseAddress!

                            for frame in 0..<validFrames {
                                let start = frame * hopLength
                                vDSP_vmul(pBase.advanced(by: start), 1, wBase, 1, &windowed, 1, vDSP_Length(nFFT))

                                windowed.withUnsafeBytes { rawBytes in
                                    let complexPtr = rawBytes.bindMemory(to: DSPComplex.self).baseAddress!
                                    vDSP_ctoz(complexPtr, 2, &split, 1, vDSP_Length(halfN))
                                }

                                vDSP_fft_zrip(fftSetup, &split, 1, log2N, FFTDirection(kFFTDirection_Forward))

                                // vDSP real FFT is scaled by 2x -> power is scaled by 4x -> multiply by 0.25.
                                let rowOut = outBase.advanced(by: frame * numFreqBins)
                                let dc = split.realp[0]
                                let nyq = split.imagp[0]
                                rowOut[0] = 0.25 * dc * dc
                                rowOut[halfN] = 0.25 * nyq * nyq

                                // Bins 1..255 via vectorized squared magnitude
                                var innerSplit = DSPSplitComplex(
                                    realp: split.realp.advanced(by: 1),
                                    imagp: split.imagp.advanced(by: 1)
                                )
                                vDSP_zvmags(&innerSplit, 1, rowOut.advanced(by: 1), 1, vDSP_Length(halfN - 1))
                                var quarter: Float = 0.25
                                vDSP_vsmul(
                                    rowOut.advanced(by: 1), 1,
                                    &quarter,
                                    rowOut.advanced(by: 1), 1,
                                    vDSP_Length(halfN - 1)
                                )
                            }
                        }
                    }
                }
            }
        }

        // 5. Mel projection via Accelerate vDSP_mmul directly into (paddedFrames, numMelBins) buffer:
        //    C (validFrames x numMelBins) = A (validFrames x numFreqBins) * B (numFreqBins x numMelBins)
        var melFeatures = [Float](repeating: 0, count: paddedFrames * numMelBins)
        powerSpectra.withUnsafeBufferPointer { aPtr in
            melFilterbankT.withUnsafeBufferPointer { bPtr in
                melFeatures.withUnsafeMutableBufferPointer { cPtr in
                    vDSP_mmul(
                        aPtr.baseAddress!, 1,
                        bPtr.baseAddress!, 1,
                        cPtr.baseAddress!, 1,
                        vDSP_Length(validFrames),
                        vDSP_Length(numMelBins),
                        vDSP_Length(numFreqBins)
                    )
                }
            }
        }

        // 6. Log compression: log(mel + 2^-24) over the valid region (validFrames * numMelBins)
        let validElemCount = validFrames * numMelBins
        var guardVal = Self.logZeroGuard
        var count32 = Int32(validElemCount)
        melFeatures.withUnsafeMutableBufferPointer { mPtr in
            vDSP_vsadd(mPtr.baseAddress!, 1, &guardVal, mPtr.baseAddress!, 1, vDSP_Length(validElemCount))
            vvlogf(mPtr.baseAddress!, mPtr.baseAddress!, &count32)
        }

        // 7. Per-mel-bin mean and Bessel-corrected std normalization across validFrames
        let invN = 1.0 / Float(validFrames)
        let invNm1 = validFrames > 1 ? (1.0 / Float(validFrames - 1)) : 1.0
        var mean = [Float](repeating: 0, count: numMelBins)
        var variance = [Float](repeating: 0, count: numMelBins)

        melFeatures.withUnsafeMutableBufferPointer { mPtr in
            let base = mPtr.baseAddress!
            // Pass 1: accumulate column sums
            for t in 0..<validFrames {
                let row = base.advanced(by: t * numMelBins)
                vDSP_vadd(mean, 1, row, 1, &mean, 1, vDSP_Length(numMelBins))
            }
            var sInvN = invN
            vDSP_vsmul(mean, 1, &sInvN, &mean, 1, vDSP_Length(numMelBins))

            // Pass 2: subtract mean in-place and accumulate squared deviations
            var negMean = [Float](repeating: 0, count: numMelBins)
            vDSP_vneg(mean, 1, &negMean, 1, vDSP_Length(numMelBins))
            var tmpSq = [Float](repeating: 0, count: numMelBins)
            for t in 0..<validFrames {
                let row = base.advanced(by: t * numMelBins)
                vDSP_vadd(row, 1, negMean, 1, row, 1, vDSP_Length(numMelBins))
                vDSP_vsq(row, 1, &tmpSq, 1, vDSP_Length(numMelBins))
                vDSP_vadd(variance, 1, tmpSq, 1, &variance, 1, vDSP_Length(numMelBins))
            }

            // invStd = 1 / (sqrt(variance / (N - 1)) + 1e-5)
            var invStd = [Float](repeating: 0, count: numMelBins)
            for b in 0..<numMelBins {
                let std = sqrtf(max(0.0, variance[b] * invNm1))
                invStd[b] = 1.0 / (std + Self.normEpsilon)
            }

            // Pass 3: multiply centered valid rows by invStd
            for t in 0..<validFrames {
                let row = base.advanced(by: t * numMelBins)
                vDSP_vmul(row, 1, invStd, 1, row, 1, vDSP_Length(numMelBins))
            }
        }

        // 8. Attention mask: 1 for validFrames, 0 for padding
        var mask = [Int32](repeating: 0, count: paddedFrames)
        for t in 0..<validFrames {
            mask[t] = 1
        }

        return ExtractedFeatures(
            features: melFeatures,
            attentionMask: mask,
            validFrames: validFrames,
            validEncoderFrames: validEncoderFrames,
            paddedFrames: paddedFrames,
            paddedEncoderFrames: paddedEncoderFrames
        )
    }

    /// Writes `Float32` mel features directly into a `Float16` Metal buffer using hardware-accelerated `vImage`.
    public static func copyToFloat16Buffer(
        _ features: [Float],
        destination: UnsafeMutableRawPointer,
        count: Int
    ) {
        features.withUnsafeBufferPointer { srcBuf in
            var src = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: srcBuf.baseAddress!),
                height: 1,
                width: vImagePixelCount(count),
                rowBytes: count * MemoryLayout<Float>.size
            )
            var dst = vImage_Buffer(
                data: destination,
                height: 1,
                width: vImagePixelCount(count),
                rowBytes: count * MemoryLayout<UInt16>.size
            )
            vImageConvert_PlanarFtoPlanar16F(&src, &dst, vImage_Flags(kvImageNoFlags))
        }
    }

    // MARK: - Slaney Mel Filterbank (exact match to librosa / transformers.audio_utils)

    private static func hzToSlaneyMel(_ freq: Double) -> Double {
        let fSp = 200.0 / 3.0
        let minLogHz = 1000.0
        let minLogMel = minLogHz / fSp
        let logstep = log(6.4) / 27.0
        if freq >= minLogHz {
            return minLogMel + log(freq / minLogHz) / logstep
        }
        return freq / fSp
    }

    private static func slaneyMelToHz(_ mel: Double) -> Double {
        let fSp = 200.0 / 3.0
        let minLogHz = 1000.0
        let minLogMel = minLogHz / fSp
        let logstep = log(6.4) / 27.0
        if mel >= minLogMel {
            return minLogHz * exp(logstep * (mel - minLogMel))
        }
        return fSp * mel
    }

    private static func makeSlaneyMelFilterbankTransposed(
        numFreqBins: Int,
        numMelBins: Int,
        samplingRate: Double,
        minFrequency: Double,
        maxFrequency: Double
    ) -> [Float] {
        let melMin = hzToSlaneyMel(minFrequency)
        let melMax = hzToSlaneyMel(maxFrequency)
        let nEdges = numMelBins + 2

        var filterFreqs = [Double](repeating: 0, count: nEdges)
        for i in 0..<nEdges {
            let mel = melMin + (melMax - melMin) * Double(i) / Double(nEdges - 1)
            filterFreqs[i] = slaneyMelToHz(mel)
        }

        var fftFreqs = [Double](repeating: 0, count: numFreqBins)
        let nyquist = samplingRate / 2.0
        for k in 0..<numFreqBins {
            fftFreqs[k] = nyquist * Double(k) / Double(numFreqBins - 1)
        }

        // Row-major (numFreqBins, numMelBins) for direct `vDSP_mmul(powerSpectra, melFilterbankT)`
        var bankT = [Float](repeating: 0, count: numFreqBins * numMelBins)
        for m in 0..<numMelBins {
            let fLeft = filterFreqs[m]
            let fCenter = filterFreqs[m + 1]
            let fRight = filterFreqs[m + 2]
            let dLeft = fCenter - fLeft
            let dRight = fRight - fCenter
            let enorm = 2.0 / (fRight - fLeft)

            for k in 0..<numFreqBins {
                let f = fftFreqs[k]
                let lower = (f - fLeft) / dLeft
                let upper = (fRight - f) / dRight
                let w = max(0.0, min(lower, upper)) * enorm
                bankT[k * numMelBins + m] = Float(w)
            }
        }
        return bankT
    }
}

private struct SplitMix64 {
    private var state: UInt64
    init(seed: UInt64) { self.state = seed &+ 0x9E37_79B9_7F4A_7C15 }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func nextUniform() -> Double {
        Double(next() >> 11) * (1.0 / Double(1 << 53))
    }
}
