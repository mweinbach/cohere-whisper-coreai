import Accelerate
import Foundation

/// Pure Swift 80 ms CTC Viterbi forced aligner + 10 ms dynamic-programming word-boundary refiner,
/// matching Hugging Face `CohereAsrV2Processor.align_word_timestamps` without PyTorch or torchaudio.
public enum WordTimestampAligner {
    /// Raw alignment logits for a single audio chunk returned by `alignment.aimodel`.
    public struct ChunkAlignmentLogits: Sendable {
        /// Row-major `(validEncFrames, ctcVocabSize)` float32 logits from the 80 ms CTC head.
        public let wordTimestampLogits: [Float]
        public let validEncFrames: Int
        public let ctcVocabSize: Int

        /// Row-major `(validMelFrames, 2)` float32 logits `[startLogit, endLogit]` from the 10 ms boundary head.
        public let wordBoundaryLogits: [Float]
        public let validMelFrames: Int

        public init(
            wordTimestampLogits: [Float],
            validEncFrames: Int,
            ctcVocabSize: Int,
            wordBoundaryLogits: [Float],
            validMelFrames: Int
        ) {
            self.wordTimestampLogits = wordTimestampLogits
            self.validEncFrames = validEncFrames
            self.ctcVocabSize = ctcVocabSize
            self.wordBoundaryLogits = wordBoundaryLogits
            self.validMelFrames = validMelFrames
        }
    }

    public struct Output: Sendable {
        public let words: [TimedWord]
        public let unalignedWords: [UnalignedWord]
        public let alignmentError: String?
    }

    /// Aligns one transcript per audio chunk (e.g. from transcription) and merges chunk offsets.
    public static func alignPerChunk(
        chunkTexts: [String],
        chunkLogits: [ChunkAlignmentLogits],
        language: String?,
        processor: CohereProcessor
    ) -> Output {
        precondition(chunkTexts.count == chunkLogits.count)
        let hopDuration = Double(processor.config.featureExtractor.hopLength)
            / Double(processor.config.featureExtractor.samplingRate)

        var allWords: [TimedWord] = []
        var allUnaligned: [UnalignedWord] = []
        var errors: [String] = []
        var timeOffset = 0.0

        for i in 0..<chunkTexts.count {
            let rowOut = alignSingleChunk(
                text: chunkTexts[i],
                logits: chunkLogits[i],
                language: language,
                processor: processor
            )
            let baseIndex = allWords.count + allUnaligned.count
            for w in rowOut.words {
                allWords.append(
                    TimedWord(
                        text: w.text,
                        start: round10ms(timeOffset + w.start),
                        end: round10ms(timeOffset + w.end)
                    )
                )
            }
            for u in rowOut.unalignedWords {
                allUnaligned.append(UnalignedWord(text: u.text, index: baseIndex + u.index))
            }
            if let err = rowOut.alignmentError {
                errors.append(err)
            }
            timeOffset += Double(chunkLogits[i].validMelFrames) * hopDuration
        }

        return Output(
            words: allWords,
            unalignedWords: allUnaligned,
            alignmentError: errors.isEmpty ? nil : errors.joined(separator: " ")
        )
    }

    /// Aligns a single whole-audio transcript across 1 or more audio chunks (standalone forced alignment).
    public static func alignAcrossChunks(
        text: String,
        chunkLogits: [ChunkAlignmentLogits],
        language: String?,
        processor: CohereProcessor
    ) -> Output {
        if chunkLogits.count == 1 {
            return alignSingleChunk(
                text: text,
                logits: chunkLogits[0],
                language: language,
                processor: processor
            )
        }

        let subsampling = processor.config.subsamplingFactor
        let blankID = Int(processor.alignmentBlankID)
        let (words, labels, _) = buildAlignmentTargets(text: text, language: language, processor: processor)
        if labels.isEmpty {
            return Output(words: [], unalignedWords: [], alignmentError: nil)
        }

        let numFramesPerChunk = chunkLogits.map { $0.validEncFrames }
        let melLengths = chunkLogits.map { $0.validMelFrames }
        let spans = alignLabelsAcrossChunks(
            labels: labels,
            chunkLogits: chunkLogits,
            blankID: blankID
        )

        var keptWords: [(String, [Int])] = []
        var keptLabels = 0
        for (w, wLabels) in words {
            if keptLabels + wLabels.count > spans.count { break }
            keptWords.append((w, wLabels))
            keptLabels += wLabels.count
        }
        let timedCount = keptWords.reduce(0) { $0 + ($1.1.isEmpty ? 0 : 1) }
        let unaligned = unalignedWordList(words: words, firstIndex: timedCount)

        let specSpans = toSpectrogramSpans(
            spans: Array(spans.prefix(keptLabels)),
            melLengths: melLengths,
            encFrames: numFramesPerChunk,
            subsampling: subsampling
        )
        let (timed, boundaryErr) = refineWordTimestamps(
            words: keptWords,
            labelSpans: specSpans,
            chunkLogits: chunkLogits,
            processor: processor
        )

        var err = boundaryErr
        if !unaligned.isEmpty {
            let leftover = "The last \(unaligned.count) words of the text could not be aligned; it may not match the audio."
            err = err.map { "\(leftover) \($0)" } ?? leftover
        }

        return Output(words: timed, unalignedWords: unaligned, alignmentError: err)
    }

    // MARK: - Single Chunk Alignment

    private static func alignSingleChunk(
        text: String,
        logits: ChunkAlignmentLogits,
        language: String?,
        processor: CohereProcessor
    ) -> Output {
        let subsampling = processor.config.subsamplingFactor
        let blankID = Int(processor.alignmentBlankID)
        let (words, labels, repeats) = buildAlignmentTargets(text: text, language: language, processor: processor)
        if labels.isEmpty {
            return Output(words: [], unalignedWords: [], alignmentError: nil)
        }

        let numFrames = logits.validEncFrames
        let minNeeded = labels.count + repeats
        let split: Int
        if numFrames >= minNeeded {
            split = 1
        } else if numFrames * 2 >= minNeeded {
            split = 2
        } else {
            let err = "\(numFrames) frames are too few for \(labels.count) CTC labels with \(repeats) adjacent repeats, even with each frame split in two."
            return Output(
                words: [],
                unalignedWords: unalignedWordList(words: words, firstIndex: 0),
                alignmentError: err
            )
        }

        // Compute log-softmax ONLY over the needed active classes + blank for maximum speed!
        // Note: log_softmax denominator is computed across ALL `ctcVocabSize` classes (exact!).
        let logProbs = computeSelectedLogSoftmax(
            logits: logits.wordTimestampLogits,
            numFrames: numFrames,
            vocabSize: logits.ctcVocabSize,
            targets: labels,
            blankID: blankID,
            repeatFactor: split
        )
        let frameLabels = ctcViterbiForcedAlign(
            logProbs: logProbs.data,
            numFrames: logProbs.numFrames,
            numClasses: logProbs.numClasses,
            remappedTargets: logProbs.remappedTargets,
            blankClassIdx: logProbs.blankClassIdx
        )
        let rawSpans = mergeCTCSpans(frameLabels: frameLabels, blankClassIdx: logProbs.blankClassIdx)
        let step = subsampling / split
        let labelSpans = rawSpans.map { ($0.0 * step, $0.1 * step) }

        let (timed, err) = refineWordTimestamps(
            words: words,
            labelSpans: labelSpans,
            chunkLogits: [logits],
            processor: processor
        )
        return Output(words: timed, unalignedWords: [], alignmentError: err)
    }

    // MARK: - Multi-Chunk Sliding Window Alignment

    private static func alignLabelsAcrossChunks(
        labels: [Int],
        chunkLogits: [ChunkAlignmentLogits],
        blankID: Int
    ) -> [(Int, Int)] {
        let numChunks = chunkLogits.count
        let numFrames = chunkLogits.map { $0.validEncFrames }
        var spans: [(Int, Int)] = []
        var firstChunk = 0
        var firstLabel = 0

        for cut in 1...numChunks {
            if firstLabel >= labels.count { break }
            let stopChunk = min(cut + 2, numChunks)
            let reachesEnd = (stopChunk == numChunks)
            let windowFrames = (firstChunk..<stopChunk).reduce(0) { $0 + numFrames[$1] }
            let endLabel = reachesEnd ? labels.count : min(labels.count, firstLabel + windowFrames)
            let pieceLabels = Array(labels[firstLabel..<endLabel])
            if pieceLabels.isEmpty { break }

            var pieceRepeats = 0
            if pieceLabels.count > 1 {
                for i in 0..<(pieceLabels.count - 1) where pieceLabels[i] == pieceLabels[i + 1] {
                    pieceRepeats += 1
                }
            }

            // Build unique class table for this window (sorted, blank at end)
            var uniqueSet = Set<Int>(pieceLabels)
            uniqueSet.remove(blankID)
            var classes = uniqueSet.sorted()
            let blankClassIdx = classes.count
            classes.append(blankID)
            var classToIdx = [Int: Int](minimumCapacity: classes.count)
            for (idx, c) in classes.enumerated() { classToIdx[c] = idx }
            let remapped = pieceLabels.map { classToIdx[$0]! }

            // Gather log-probs for window chunks
            let numClasses = classes.count
            let extraFree = (!reachesEnd || windowFrames < pieceLabels.count + pieceRepeats)
                ? (pieceLabels.count + pieceRepeats)
                : 0
            let totalFrames = windowFrames + extraFree
            var winLP = [Float](repeating: 0, count: totalFrames * numClasses)

            var frameCursor = 0
            for cIdx in firstChunk..<stopChunk {
                let chunk = chunkLogits[cIdx]
                fillLogSoftmaxRows(
                    logits: chunk.wordTimestampLogits,
                    numFrames: chunk.validEncFrames,
                    vocabSize: chunk.ctcVocabSize,
                    classes: classes,
                    destination: &winLP,
                    dstStartFrame: frameCursor
                )
                frameCursor += chunk.validEncFrames
            }
            // Free frames stay 0.0 (probability 1.0) so unaligned tail labels land on them

            let frameLabels = ctcViterbiForcedAlign(
                logProbs: winLP,
                numFrames: totalFrames,
                numClasses: numClasses,
                remappedTargets: remapped,
                blankClassIdx: blankClassIdx
            )

            let endFrame = (firstChunk..<cut).reduce(0) { $0 + numFrames[$1] }
            if cut < numChunks {
                if !(frameLabels[endFrame - 1] == blankClassIdx && frameLabels[endFrame] == blankClassIdx) {
                    continue
                }
            }

            let globalOffset = (0..<firstChunk).reduce(0) { $0 + numFrames[$1] }
            let kept = mergeCTCSpans(
                frameLabels: Array(frameLabels.prefix(endFrame)),
                blankClassIdx: blankClassIdx
            )
            for s in kept {
                spans.append((s.0 + globalOffset, s.1 + globalOffset))
            }
            firstChunk = cut
            firstLabel += kept.count
        }
        return spans
    }

    // MARK: - Word Target Mapping (exact port of `_split_words` + `_map_to_ctc_labels`)

    private static func buildAlignmentTargets(
        text: String,
        language: String?,
        processor: CohereProcessor
    ) -> (words: [(String, [Int])], labels: [Int], repeats: Int) {
        let noSpace = processor.isNoSpaceLanguage(language: language, text: text)
        let splitWords = splitTextIntoWords(text: text, noSpace: noSpace, tokenizer: processor.tokenizer)
        let blankID = processor.alignmentBlankID

        var words: [(String, [Int])] = []
        words.reserveCapacity(splitWords.count)
        var labels: [Int] = []

        for word in splitWords {
            let folded = CohereBPETokenizer.unicodeNFKCAndCasefold(word)
            let rawIDs = processor.alignmentTokenizer.encode(folded)
            let filtered = rawIDs.filter { $0 != blankID }.map { Int($0) }
            words.append((word, filtered))
            labels.append(contentsOf: filtered)
        }

        var repeats = 0
        if labels.count > 1 {
            for i in 0..<(labels.count - 1) where labels[i] == labels[i + 1] {
                repeats += 1
            }
        }
        return (words, labels, repeats)
    }

    private static func splitTextIntoWords(
        text: String,
        noSpace: Bool,
        tokenizer: CohereBPETokenizer
    ) -> [String] {
        if noSpace {
            let pieces = tokenizer.tokenizePieces(text)
            return pieces.map { tokenizer.tokenPieceToString($0) }
        }
        // Exact port of Metaspace(replacement="▁", prepend_scheme="never", split=True)
        // on main tokenizer's normalized string (NFKC + prepend "▁" + " " -> "▁")
        let normalized = CohereBPETokenizer.normalizeMain(text)
        var words: [String] = []
        var current = ""
        for ch in normalized {
            if ch == "▁" {
                if !current.isEmpty {
                    words.append(tokenizer.tokenPieceToString(current))
                }
                current = "▁"
            } else {
                current.append(ch)
            }
        }
        if !current.isEmpty {
            words.append(tokenizer.tokenPieceToString(current))
        }
        return words
    }

    // MARK: - Log-Softmax + Exact Viterbi CTC Forced Alignment

    private struct CompactLogProbs {
        let data: [Float]
        let numFrames: Int
        let numClasses: Int
        let remappedTargets: [Int]
        let blankClassIdx: Int
    }

    private static func computeSelectedLogSoftmax(
        logits: [Float],
        numFrames: Int,
        vocabSize: Int,
        targets: [Int],
        blankID: Int,
        repeatFactor: Int
    ) -> CompactLogProbs {
        var uniqueSet = Set<Int>(targets)
        uniqueSet.remove(blankID)
        var classes = uniqueSet.sorted()
        let blankClassIdx = classes.count
        classes.append(blankID)

        var classToIdx = [Int: Int](minimumCapacity: classes.count)
        for (idx, c) in classes.enumerated() { classToIdx[c] = idx }
        let remapped = targets.map { classToIdx[$0]! }

        let numClasses = classes.count
        var baseLP = [Float](repeating: 0, count: numFrames * numClasses)
        fillLogSoftmaxRows(
            logits: logits,
            numFrames: numFrames,
            vocabSize: vocabSize,
            classes: classes,
            destination: &baseLP,
            dstStartFrame: 0
        )

        if repeatFactor == 1 {
            return CompactLogProbs(
                data: baseLP,
                numFrames: numFrames,
                numClasses: numClasses,
                remappedTargets: remapped,
                blankClassIdx: blankClassIdx
            )
        }

        // repeat_interleave(split, dim=0)
        var expanded = [Float](repeating: 0, count: numFrames * repeatFactor * numClasses)
        baseLP.withUnsafeBufferPointer { src in
            expanded.withUnsafeMutableBufferPointer { dst in
                for t in 0..<numFrames {
                    let srcRow = src.baseAddress!.advanced(by: t * numClasses)
                    for r in 0..<repeatFactor {
                        let dstRow = dst.baseAddress!.advanced(by: (t * repeatFactor + r) * numClasses)
                        dstRow.update(from: srcRow, count: numClasses)
                    }
                }
            }
        }
        return CompactLogProbs(
            data: expanded,
            numFrames: numFrames * repeatFactor,
            numClasses: numClasses,
            remappedTargets: remapped,
            blankClassIdx: blankClassIdx
        )
    }

    /// Computes exact log-softmax denominator over all `vocabSize` logits per frame using vDSP/vvexpf,
    /// and writes only the `classes` columns into `destination`.
    private static func fillLogSoftmaxRows(
        logits: [Float],
        numFrames: Int,
        vocabSize: Int,
        classes: [Int],
        destination: inout [Float],
        dstStartFrame: Int
    ) {
        let numClasses = classes.count
        var scratch = [Float](repeating: 0, count: vocabSize)
        var vCount = Int32(vocabSize)

        logits.withUnsafeBufferPointer { lBuf in
            let lBase = lBuf.baseAddress!
            destination.withUnsafeMutableBufferPointer { dBuf in
                let dBase = dBuf.baseAddress!
                for t in 0..<numFrames {
                    let row = lBase.advanced(by: t * vocabSize)
                    var maxVal: Float = 0
                    vDSP_maxv(row, 1, &maxVal, vDSP_Length(vocabSize))
                    var negMax = -maxVal
                    scratch.withUnsafeMutableBufferPointer { sBuf in
                        vDSP_vsadd(row, 1, &negMax, sBuf.baseAddress!, 1, vDSP_Length(vocabSize))
                        vvexpf(sBuf.baseAddress!, sBuf.baseAddress!, &vCount)
                        var sumExp: Float = 0
                        vDSP_sve(sBuf.baseAddress!, 1, &sumExp, vDSP_Length(vocabSize))
                        let lse = maxVal + logf(sumExp)

                        let dstRow = dBase.advanced(by: (dstStartFrame + t) * numClasses)
                        for (cIdx, vocabIdx) in classes.enumerated() {
                            dstRow[cIdx] = row[vocabIdx] - lse
                        }
                    }
                }
            }
        }
    }

    /// Exact Viterbi CTC forced alignment matching `torchaudio.functional.forced_align`.
    private static func ctcViterbiForcedAlign(
        logProbs: [Float],
        numFrames T: Int,
        numClasses C: Int,
        remappedTargets targets: [Int],
        blankClassIdx blank: Int
    ) -> [Int] {
        let L = targets.count
        let S = 2 * L + 1
        let negInf: Float = -Float.greatestFiniteMagnitude / 4.0

        var prev = [Float](repeating: negInf, count: S)
        var curr = [Float](repeating: negInf, count: S)
        // Backpointer stores state offset: 0 = stayed at s, 1 = came from s-1, 2 = came from s-2
        var backptr = [UInt8](repeating: 0, count: T * S)

        // t = 0
        prev[0] = logProbs[blank]
        if L > 0 {
            prev[1] = logProbs[targets[0]]
        }

        // Precompute class index & skip-eligibility for each state s in 0..<S
        var stateClass = [Int](repeating: blank, count: S)
        var canSkip = [Bool](repeating: false, count: S)
        for i in 0..<L {
            let s = 2 * i + 1
            stateClass[s] = targets[i]
            if i > 0 && targets[i] != targets[i - 1] {
                canSkip[s] = true
            }
        }

        // Forward Viterbi DP (with active band bounds for O(T * S) minimal work)
        for t in 1..<T {
            let rowOff = t * C
            let bpOff = t * S

            // Reset curr
            for s in 0..<S { curr[s] = negInf }

            // State 0 (leading blank) can only stay from state 0
            curr[0] = prev[0] + logProbs[rowOff + blank]
            backptr[bpOff] = 0

            for s in 1..<S {
                var best = prev[s]
                var move: UInt8 = 0

                let from1 = prev[s - 1]
                if from1 > best {
                    best = from1
                    move = 1
                }
                if canSkip[s] {
                    let from2 = prev[s - 2]
                    if from2 > best {
                        best = from2
                        move = 2
                    }
                }
                if best > negInf * 0.5 {
                    curr[s] = best + logProbs[rowOff + stateClass[s]]
                }
                backptr[bpOff + s] = move
            }
            swap(&prev, &curr)
        }

        // Termination: best of state S-1 (trailing blank) and state S-2 (last target)
        var s = (S >= 2 && prev[S - 2] > prev[S - 1]) ? (S - 2) : (S - 1)
        var path = [Int](repeating: blank, count: T)
        for t in stride(from: T - 1, through: 0, by: -1) {
            path[t] = stateClass[s]
            let move = Int(backptr[t * S + s])
            s -= move
        }
        return path
    }

    /// Merges frame-level CTC labels into half-open `[start, end)` token spans matching `torchaudio.functional.merge_tokens`.
    private static func mergeCTCSpans(frameLabels: [Int], blankClassIdx: Int) -> [(Int, Int)] {
        var spans: [(Int, Int)] = []
        var i = 0
        let n = frameLabels.count
        while i < n {
            let tok = frameLabels[i]
            if tok == blankClassIdx {
                i += 1
                continue
            }
            var j = i + 1
            while j < n && frameLabels[j] == tok {
                j += 1
            }
            spans.append((i, j))
            i = j
        }
        return spans
    }

    // MARK: - 10 ms Word Boundary DP Refinement (exact port of `_place_word_boundaries` + `_time_words`)

    private static func refineWordTimestamps(
        words: [(String, [Int])],
        labelSpans: [(Int, Int)],
        chunkLogits: [ChunkAlignmentLogits],
        processor: CohereProcessor
    ) -> ([TimedWord], String?) {
        let hopDuration = Double(processor.config.featureExtractor.hopLength)
            / Double(processor.config.featureExtractor.samplingRate)
        let totalMelFrames = chunkLogits.reduce(0) { $0 + $1.validMelFrames }

        var spanCursor = 0
        var wordSpans: [(String, Int, Int)] = []
        wordSpans.reserveCapacity(words.count)
        for (word, wLabels) in words {
            if wLabels.isEmpty { continue }
            let first = labelSpans[spanCursor]
            let last = labelSpans[spanCursor + wLabels.count - 1]
            spanCursor += wLabels.count
            wordSpans.append((word, first.0, last.1))
        }

        let ctcTimed = wordSpans.map { (w, s, e) in
            TimedWord(
                text: w,
                start: round10ms(Double(s) * hopDuration),
                end: round10ms(Double(min(e, totalMelFrames)) * hopDuration)
            )
        }
        if wordSpans.isEmpty || totalMelFrames == 0 {
            return (ctcTimed, nil)
        }

        // Gather 10 ms logsigmoid scores across chunks + repeated final position
        var startScores = [Double](repeating: 0, count: totalMelFrames + 1)
        var endScores = [Double](repeating: 0, count: totalMelFrames + 1)
        var pos = 0
        for chunk in chunkLogits {
            for t in 0..<chunk.validMelFrames {
                let sLogit = Double(chunk.wordBoundaryLogits[2 * t])
                let eLogit = Double(chunk.wordBoundaryLogits[2 * t + 1])
                startScores[pos] = logSigmoid(sLogit)
                endScores[pos] = logSigmoid(eLogit)
                pos += 1
            }
        }
        startScores[totalMelFrames] = startScores[totalMelFrames - 1]
        endScores[totalMelFrames] = endScores[totalMelFrames - 1]

        let anchors = wordSpans.map { (Double($0.1), Double($0.2)) }
        let window = Double(processor.config.wordBoundaryWindowFrames)
        let penalty = processor.config.wordBoundaryPenalty
        let minDur = processor.config.wordBoundaryMinDurationFrames

        guard let placed = placeWordBoundaries(
            startScores: startScores,
            endScores: endScores,
            anchors: anchors,
            window: window,
            penalty: penalty,
            minDuration: minDur
        ) else {
            let err = "Infeasible word boundary placement: \(wordSpans.count) words in \(totalMelFrames) spectrogram frames with min_duration=\(minDur) and window=\(Int(window)); keeping CTC times."
            return (ctcTimed, err)
        }

        var refined: [TimedWord] = []
        refined.reserveCapacity(wordSpans.count)
        for i in 0..<wordSpans.count {
            let (sFrame, eFrame) = placed[i]
            refined.append(
                TimedWord(
                    text: wordSpans[i].0,
                    start: round10ms(Double(sFrame) * hopDuration),
                    end: round10ms(Double(eFrame) * hopDuration)
                )
            )
        }
        return (refined, nil)
    }

    /// Exact port of `CohereAsrV2Processor._place_word_boundaries`.
    public static func placeWordBoundaries(
        startScores: [Double],
        endScores: [Double],
        anchors: [(Double, Double)],
        window: Double,
        penalty: Double,
        minDuration: Int
    ) -> [(Int, Int)]? {
        if anchors.isEmpty { return [] }
        let numPositions = startScores.count
        let unreachable = -1e18

        var prevStart = 0
        var prevValues: [Double]? = nil
        var prevBest: [Double] = []
        var prevBestIndex: [Int] = []
        var backpointers: [(Int, [Int])?] = []
        backpointers.reserveCapacity(2 * anchors.count)

        for boundary in 0..<(2 * anchors.count) {
            let isEnd = (boundary % 2 == 1)
            let anchor = isEnd ? anchors[boundary / 2].1 : anchors[boundary / 2].0
            let low = max(0, Int(floor(anchor - window)))
            let high = min(numPositions - 1, Int(ceil(anchor + window)))
            if low > high { return nil }

            let count = high - low + 1
            let baseScores = isEnd ? endScores : startScores
            var values = [Double](repeating: unreachable, count: count)

            if let pv = prevValues {
                let gap = isEnd ? minDuration : 0
                let prevMaxPos = prevStart + pv.count - 1
                var bp = [Int](repeating: 0, count: count)
                var maxVal = unreachable
                for i in 0..<count {
                    let p = low + i
                    let score = baseScores[p] - penalty * abs(Double(p) - anchor)
                    let latest = min(p - gap, prevMaxPos) - prevStart
                    if latest >= 0 {
                        let bestPrev = prevBest[latest]
                        if bestPrev > unreachable * 0.5 {
                            let v = score + bestPrev
                            values[i] = v
                            bp[i] = prevBestIndex[latest]
                            if v > maxVal { maxVal = v }
                        }
                    }
                }
                if maxVal < unreachable * 0.5 { return nil }
                backpointers.append((prevStart, bp))
            } else {
                var maxVal = unreachable
                for i in 0..<count {
                    let p = low + i
                    let v = baseScores[p] - penalty * abs(Double(p) - anchor)
                    values[i] = v
                    if v > maxVal { maxVal = v }
                }
                if maxVal < unreachable * 0.5 { return nil }
                backpointers.append(nil)
            }

            prevStart = low
            prevValues = values
            prevBest = [Double](repeating: unreachable, count: count)
            prevBestIndex = [Int](repeating: 0, count: count)

            var runMax = values[0]
            var runIdx = 0
            prevBest[0] = runMax
            prevBestIndex[0] = 0
            for i in 1..<count {
                // Among equal running maxima, pick the latest position (`>=`) matching HF!
                if values[i] >= runMax {
                    runMax = values[i]
                    runIdx = i
                }
                prevBest[i] = runMax
                prevBestIndex[i] = runIdx
            }
        }

        guard let finalValues = prevValues else { return nil }
        var bestIdx = 0
        var bestScore = finalValues[0]
        for i in 1..<finalValues.count where finalValues[i] > bestScore {
            bestScore = finalValues[i]
            bestIdx = i
        }

        var position = prevStart + bestIdx
        var path = [Int](repeating: 0, count: 2 * anchors.count)
        path[2 * anchors.count - 1] = position
        var windowStart = prevStart
        for boundary in stride(from: 2 * anchors.count - 1, through: 1, by: -1) {
            guard let (start, indices) = backpointers[boundary] else { return nil }
            position = start + indices[position - windowStart]
            windowStart = start
            path[boundary - 1] = position
        }

        var result: [(Int, Int)] = []
        result.reserveCapacity(anchors.count)
        for w in 0..<anchors.count {
            result.append((path[2 * w], path[2 * w + 1]))
        }
        return result
    }

    private static func toSpectrogramSpans(
        spans: [(Int, Int)],
        melLengths: [Int],
        encFrames: [Int],
        subsampling: Int
    ) -> [(Int, Int)] {
        var frameStarts: [Int] = []
        var chunkEnds: [Int] = []
        var melOffset = 0
        for (len, cnt) in zip(melLengths, encFrames) {
            let cEnd = melOffset + len
            for f in 0..<cnt {
                frameStarts.append(melOffset + f * subsampling)
                chunkEnds.append(cEnd)
            }
            melOffset = cEnd
        }
        return spans.map { (s, e) in
            (frameStarts[s], min(frameStarts[e - 1] + subsampling, chunkEnds[e - 1]))
        }
    }

    private static func unalignedWordList(words: [(String, [Int])], firstIndex: Int) -> [UnalignedWord] {
        var idx = 0
        var out: [UnalignedWord] = []
        for (w, labels) in words {
            if labels.isEmpty { continue }
            if idx >= firstIndex {
                out.append(UnalignedWord(text: w, index: idx))
            }
            idx += 1
        }
        return out
    }

    @inline(__always)
    private static func logSigmoid(_ x: Double) -> Double {
        // Numerically stable log(1 / (1 + exp(-x)))
        if x >= 0 {
            return -log1p(exp(-x))
        } else {
            return x - log1p(exp(x))
        }
    }

    @inline(__always)
    private static func round10ms(_ seconds: Double) -> Double {
        (seconds * 100.0).rounded() / 100.0
    }
}
