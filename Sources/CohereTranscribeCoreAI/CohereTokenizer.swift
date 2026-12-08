import Foundation

/// Pure Swift BPE tokenizer loaded directly from Hugging Face `tokenizer.json`,
/// with full SentencePiece metaspace handling, `<0xXX>` byte fallback, prompt construction,
/// and Cohere Transcribe 2.0 alignment normalization. Zero external dependencies.
public final class CohereBPETokenizer: @unchecked Sendable {
    private struct MergePair: Hashable {
        let left: String
        let right: String
    }

    public let vocabSize: Int
    public let idToToken: [String]
    public let tokenToID: [String: Int32]
    public let specialTokenIDs: Set<Int32>
    public let byteFallback: Bool
    public let unkTokenID: Int32

    private let mergeRanks: [MergePair: Int]
    private let byteTokenIDs: [Int32]  // 256 entries for <0x00>..<0xFF>, or -1 if absent
    private let isAlignmentTokenizer: Bool

    public init(
        tokenizerJSONURL: URL,
        tokenizerConfigURL: URL? = nil,
        isAlignmentTokenizer: Bool = false
    ) throws {
        guard FileManager.default.fileExists(atPath: tokenizerJSONURL.path) else {
            throw CohereTranscribeError.missingFile(tokenizerJSONURL.path)
        }
        let data = try Data(contentsOf: tokenizerJSONURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let vocabDict = model["vocab"] as? [String: Any]
        else {
            throw CohereTranscribeError.invalidMetadata("Invalid tokenizer.json at \(tokenizerJSONURL.path)")
        }

        var maxID = -1
        for (_, rawID) in vocabDict {
            if let num = rawID as? Int, num > maxID {
                maxID = num
            }
        }
        let size = maxID + 1
        var i2t = [String](repeating: "", count: size)
        var t2i = [String: Int32](minimumCapacity: size)
        for (tok, rawID) in vocabDict {
            if let id = rawID as? Int, id >= 0 && id < size {
                i2t[id] = tok
                t2i[tok] = Int32(id)
            }
        }

        // Also register added_tokens
        var specials = Set<Int32>()
        if let addedTokens = root["added_tokens"] as? [[String: Any]] {
            for entry in addedTokens {
                if let id = entry["id"] as? Int, let content = entry["content"] as? String {
                    if id >= 0 && id < i2t.count {
                        i2t[id] = content
                    }
                    t2i[content] = Int32(id)
                    if let isSpecial = entry["special"] as? Bool, isSpecial {
                        specials.insert(Int32(id))
                    }
                }
            }
        }

        // Load extra_special_tokens / bos / eos / pad / unk from tokenizer_config.json when present
        if let cfgURL = tokenizerConfigURL, FileManager.default.fileExists(atPath: cfgURL.path) {
            let cfgData = try Data(contentsOf: cfgURL)
            if let cfgObj = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any] {
                if let extras = cfgObj["extra_special_tokens"] as? [String] {
                    for tok in extras {
                        if let id = t2i[tok] { specials.insert(id) }
                    }
                }
                for key in ["bos_token", "eos_token", "pad_token", "unk_token"] {
                    if let tok = cfgObj[key] as? String, let id = t2i[tok] {
                        specials.insert(id)
                    }
                }
            }
        }

        // Parse BPE merges (supports both [["a", "b"], ...] and ["a b", ...] JSON schemas)
        var ranks: [MergePair: Int] = [:]
        if let mergesArr = model["merges"] as? [Any] {
            ranks.reserveCapacity(mergesArr.count)
            for (rank, entry) in mergesArr.enumerated() {
                if let pair = entry as? [String], pair.count == 2 {
                    ranks[MergePair(left: pair[0], right: pair[1])] = rank
                } else if let str = entry as? String {
                    if let sp = str.firstIndex(of: " ") {
                        let left = String(str[..<sp])
                        let right = String(str[str.index(after: sp)...])
                        ranks[MergePair(left: left, right: right)] = rank
                    }
                }
            }
        }

        // Precompute <0x00>..<0xFF> byte fallback lookup table
        var byteIDs = [Int32](repeating: -1, count: 256)
        let hexDigits = Array("0123456789ABCDEF")
        for b in 0..<256 {
            let key = "<0x\(hexDigits[b >> 4])\(hexDigits[b & 0xF])>"
            if let id = t2i[key] {
                byteIDs[b] = id
            }
        }

        self.vocabSize = size
        self.idToToken = i2t
        self.tokenToID = t2i
        self.specialTokenIDs = specials
        self.byteFallback = (model["byte_fallback"] as? Bool) ?? true
        let unkTok = (model["unk_token"] as? String) ?? "<unk>"
        self.unkTokenID = t2i[unkTok] ?? 0
        self.mergeRanks = ranks
        self.byteTokenIDs = byteIDs
        self.isAlignmentTokenizer = isAlignmentTokenizer
    }

    /// Converts a token string directly to its vocabulary ID.
    @inline(__always)
    public func tokenID(for token: String) -> Int32? {
        tokenToID[token]
    }

    /// Decodes a sequence of token IDs into text (skipping special tokens, handling `<0xXX>` byte
    /// fallback, replacing `▁` with space, and trimming leading/trailing whitespace matching `CohereAsrV2Processor.decode`).
    public func decode(_ ids: [Int32], skipSpecialTokens: Bool = true, stripWhitespace: Bool = true) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)

        for id in ids {
            if skipSpecialTokens && specialTokenIDs.contains(id) {
                continue
            }
            let idx = Int(id)
            guard idx >= 0 && idx < idToToken.count else { continue }
            let piece = idToToken[idx]
            if let byteVal = Self.parseByteFallbackToken(piece) {
                bytes.append(byteVal)
            } else {
                for scalar in piece.unicodeScalars {
                    if scalar == "\u{2581}" {  // '▁'
                        bytes.append(0x20)
                    } else {
                        for u in scalar.utf8 {
                            bytes.append(u)
                        }
                    }
                }
            }
        }

        var decoded = String(decoding: bytes, as: UTF8.self)
        if decoded.hasPrefix(" ") {
            decoded.removeFirst()
        }
        if stripWhitespace {
            decoded = decoded.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return decoded
    }

    /// Converts a single token piece (e.g. from `tokenize`) to its display string, matching
    /// `tokenizer.convert_tokens_to_string([piece])`.
    public func tokenPieceToString(_ piece: String) -> String {
        if let byteVal = Self.parseByteFallbackToken(piece) {
            return String(decoding: [byteVal], as: UTF8.self)
        }
        var s = piece.replacingOccurrences(of: "▁", with: " ")
        if s.hasPrefix(" ") {
            s.removeFirst()
        }
        return s
    }

    /// Encodes a string into BPE token IDs using either the main tokenizer's or alignment
    /// tokenizer's exact normalizer + SentencePiece metaspace + byte fallback.
    public func encode(_ text: String) -> [Int32] {
        let pieces = tokenizePieces(text)
        var out: [Int32] = []
        out.reserveCapacity(pieces.count)
        for p in pieces {
            if let id = tokenToID[p] {
                out.append(id)
            } else if byteFallback {
                for byte in p.utf8 {
                    let bID = byteTokenIDs[Int(byte)]
                    out.append(bID >= 0 ? bID : unkTokenID)
                }
            } else {
                out.append(unkTokenID)
            }
        }
        return out
    }

    /// Tokenizes a string into BPE string pieces (including leading `▁` markers).
    public func tokenizePieces(_ text: String) -> [String] {
        let normalized: String
        if isAlignmentTokenizer {
            normalized = Self.normalizeForAlignment(text)
        } else {
            normalized = Self.normalizeMain(text)
        }
        if normalized.isEmpty {
            return []
        }

        // Convert to initial symbol list (individual characters, or <0xXX> byte fallback for unknown chars)
        var symbols: [String] = []
        symbols.reserveCapacity(normalized.count)
        for ch in normalized {
            let s = String(ch)
            if tokenToID[s] != nil {
                symbols.append(s)
            } else if byteFallback {
                for byte in s.utf8 {
                    let bID = byteTokenIDs[Int(byte)]
                    if bID >= 0 {
                        symbols.append(idToToken[Int(bID)])
                    } else {
                        symbols.append(s)
                    }
                }
            } else {
                symbols.append(s)
            }
        }

        if symbols.count <= 1 {
            return symbols
        }

        // Standard greedy BPE merge loop by lowest merge rank
        while symbols.count > 1 {
            var bestRank = Int.max
            var bestPair = MergePair(left: "", right: "")
            for i in 0..<(symbols.count - 1) {
                let pair = MergePair(left: symbols[i], right: symbols[i + 1])
                if let rank = mergeRanks[pair], rank < bestRank {
                    bestRank = rank
                    bestPair = pair
                }
            }
            if bestRank == Int.max {
                break
            }

            let merged = bestPair.left + bestPair.right
            var next: [String] = []
            next.reserveCapacity(symbols.count)
            var i = 0
            while i < symbols.count {
                if i + 1 < symbols.count && symbols[i] == bestPair.left && symbols[i + 1] == bestPair.right {
                    next.append(merged)
                    i += 2
                } else {
                    next.append(symbols[i])
                    i += 1
                }
            }
            symbols = next
        }
        return symbols
    }

    // MARK: - Normalization Helpers

    /// Main tokenizer normalizer: NFKC compatibility normalization + prepend `▁` + replace spaces with `▁`.
    public static func normalizeMain(_ text: String) -> String {
        if text.isEmpty { return "" }
        let nfkc = text.precomposedStringWithCompatibilityMapping
        // Prepend '▁' and replace ' ' with '▁'
        return "▁" + nfkc.replacingOccurrences(of: " ", with: "▁")
    }

    /// Unicode casefold matching Python's `unicodedata.normalize("NFKC", word).casefold()`.
    public static func unicodeNFKCAndCasefold(_ text: String) -> String {
        let nfkc = text.precomposedStringWithCompatibilityMapping
        var out = ""
        out.reserveCapacity(nfkc.count)
        for scalar in nfkc.unicodeScalars {
            // Handle full Unicode casefold expansions that differ from simple lowercase
            switch scalar.value {
            case 0x00DF, 0x1E9E:  // ß, ẞ -> ss
                out.append("ss")
            case 0x0130:  // İ -> i + combining dot above
                out.append("i\u{0307}")
            case 0x0149:  // ŉ -> ʼn
                out.append("\u{02BC}n")
            case 0x01F0:  // ǰ -> j + caron
                out.append("j\u{030C}")
            case 0x0390:  // ΐ
                out.append("\u{03B9}\u{0308}\u{0301}")
            case 0x03B0:  // ΰ
                out.append("\u{03C5}\u{0308}\u{0301}")
            case 0x03C2:  // final sigma ς -> σ
                out.append("\u{03C3}")
            case 0x0587:  // և -> եւ
                out.append("\u{0565}\u{0582}")
            case 0xFB00: out.append("ff")
            case 0xFB01: out.append("fi")
            case 0xFB02: out.append("fl")
            case 0xFB03: out.append("ffi")
            case 0xFB04: out.append("ffl")
            case 0xFB05, 0xFB06: out.append("st")
            default:
                out.append(String(scalar).lowercased())
            }
        }
        return out
    }

    /// Exact port of `alignment_tokenizer/tokenizer.json`'s 7-stage normalizer sequence:
    ///   0. Collapse `[\s\x1C-\x1F]+` -> `" "`
    ///   1. Replace Arabic decimal `\u{066B}` between decimal/other digits -> `"."`
    ///   2. Drop control (`C`), punctuation (`P`), symbol (`S`) scalars EXCEPT `"."` between digits
    ///   3. Strip leading/trailing whitespace
    ///   4. NFKC
    ///   5. Prepend `"▁"` (if non-empty)
    ///   6. Replace `" "` -> `"▁"`
    public static func normalizeForAlignment(_ text: String) -> String {
        // Stage 0: collapse whitespace + 0x1C..0x1F to single ASCII space
        var stage0: [Unicode.Scalar] = []
        stage0.reserveCapacity(text.unicodeScalars.count)
        var inSpace = false
        for s in text.unicodeScalars {
            let isWs = s.properties.isWhitespace || (s.value >= 0x1C && s.value <= 0x1F)
            if isWs {
                if !inSpace {
                    stage0.append(" ")
                    inSpace = true
                }
            } else {
                stage0.append(s)
                inSpace = false
            }
        }

        // Helper for `\p{Nd}` or `\p{No}`
        @inline(__always)
        func isAlignDigit(_ s: Unicode.Scalar) -> Bool {
            let cat = s.properties.generalCategory
            return cat == .decimalNumber || cat == .otherNumber
        }

        // Stage 1: Arabic decimal separator U+066B between digits -> '.'
        var stage1 = stage0
        for i in 0..<stage1.count {
            if stage1[i].value == 0x066B,
               i > 0, i + 1 < stage1.count,
               isAlignDigit(stage1[i - 1]), isAlignDigit(stage1[i + 1])
            {
                stage1[i] = "."
            }
        }

        // Stage 2: strip C/P/S except '.' flanked on both sides by Nd/No digits
        var stage2 = String.UnicodeScalarView()
        stage2.reserveCapacity(stage1.count)
        for i in 0..<stage1.count {
            let s = stage1[i]
            if s == "." {
                if i > 0, i + 1 < stage1.count,
                   isAlignDigit(stage1[i - 1]), isAlignDigit(stage1[i + 1])
                {
                    stage2.append(s)
                }
                continue
            }
            let cat = s.properties.generalCategory
            switch cat {
            case .control, .format, .surrogate, .privateUse, .unassigned,
                 .connectorPunctuation, .dashPunctuation, .openPunctuation,
                 .closePunctuation, .initialPunctuation, .finalPunctuation, .otherPunctuation,
                 .mathSymbol, .currencySymbol, .modifierSymbol, .otherSymbol:
                continue
            default:
                stage2.append(s)
            }
        }

        // Stage 3: strip leading/trailing whitespace
        let trimmed = String(stage2).trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return ""
        }

        // Stage 4: NFKC (SentencePiece precompiled normalizer)
        let nfkc = trimmed.precomposedStringWithCompatibilityMapping
        // Collapse any spaces introduced by NFKC compatibility decomposition and trim
        let cleaned = nfkc
            .split(whereSeparator: { $0.isWhitespace })
            .joined(separator: " ")
        if cleaned.isEmpty {
            return ""
        }

        // Stage 5 & 6: prepend '▁' and replace ' ' -> '▁'
        return "▁" + cleaned.replacingOccurrences(of: " ", with: "▁")
    }

    @inline(__always)
    private static func parseByteFallbackToken(_ piece: String) -> UInt8? {
        let utf8 = piece.utf8
        guard utf8.count == 6 else { return nil }
        var it = utf8.makeIterator()
        guard it.next() == 0x3C,  // '<'
              it.next() == 0x30,  // '0'
              it.next() == 0x78,  // 'x'
              let hi = it.next(),
              let lo = it.next(),
              it.next() == 0x3E   // '>'
        else { return nil }
        guard let h = hexVal(hi), let l = hexVal(lo) else { return nil }
        return (h << 4) | l
    }

    @inline(__always)
    private static func hexVal(_ byte: UInt8) -> UInt8? {
        switch byte {
        case 0x30...0x39: return byte - 0x30
        case 0x41...0x46: return byte - 0x41 + 10
        case 0x61...0x66: return byte - 0x61 + 10
        default: return nil
        }
    }
}

/// High-level Cohere Transcribe 2.0 prompt builder, decoder, and script utility.
public final class CohereProcessor: Sendable {
    public static let supportedLanguages: Set<String> = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"
    ]
    public static let noSpaceLanguages: Set<String> = ["ja", "zh"]

    public let config: ProcessorConfig
    public let tokenizer: CohereBPETokenizer
    public let alignmentTokenizer: CohereBPETokenizer
    public let alignmentBlankID: Int32

    public init(processorDir: URL) throws {
        self.config = try ProcessorConfig.load(from: processorDir)
        self.tokenizer = try CohereBPETokenizer(
            tokenizerJSONURL: processorDir.appendingPathComponent("tokenizer.json"),
            tokenizerConfigURL: processorDir.appendingPathComponent("tokenizer_config.json"),
            isAlignmentTokenizer: false
        )
        let alignDir = processorDir.appendingPathComponent("alignment_tokenizer")
        self.alignmentTokenizer = try CohereBPETokenizer(
            tokenizerJSONURL: alignDir.appendingPathComponent("tokenizer.json"),
            tokenizerConfigURL: alignDir.appendingPathComponent("tokenizer_config.json"),
            isAlignmentTokenizer: true
        )
        guard let blankID = self.alignmentTokenizer.tokenID(for: "▁") else {
            throw CohereTranscribeError.invalidMetadata("Missing blank token '▁' in alignment_tokenizer")
        }
        self.alignmentBlankID = blankID
    }

    /// Builds the 6-token Cohere Transcribe 2.0 decoder prompt IDs:
    /// `["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{mode}|>", "<|{lang}|>"]`.
    public func buildPromptIDs(language: String?, mode: TranscriptMode = .verbatim) throws -> [Int32] {
        let langSlot: String
        if let language {
            let lowered = language.lowercased()
            guard Self.supportedLanguages.contains(lowered) else {
                throw CohereTranscribeError.unsupportedLanguage(language)
            }
            langSlot = lowered
        } else {
            langSlot = config.promptSlots["language"]?.auto ?? "unklang"
        }

        var ids: [Int32] = []
        ids.reserveCapacity(config.promptTemplate.count)
        for tpl in config.promptTemplate {
            let resolved = tpl
                .replacingOccurrences(of: "{transcript_mode}", with: mode.rawValue)
                .replacingOccurrences(of: "{language}", with: langSlot)
            guard let id = tokenizer.tokenID(for: resolved) else {
                throw CohereTranscribeError.invalidMetadata("Prompt token '\(resolved)' missing from tokenizer vocab")
            }
            ids.append(id)
        }
        return ids
    }

    /// Joins per-chunk decoded texts with `""` for Chinese/Japanese and `" "` for all other languages.
    public func joinChunkTexts(_ chunkTexts: [String], language: String?) -> String {
        let nonEmpty = chunkTexts.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        if nonEmpty.isEmpty { return "" }
        let joinedNoSpace = nonEmpty.joined()
        let noSpace = isNoSpaceLanguage(language: language, text: joinedNoSpace)
        return noSpace ? joinedNoSpace : nonEmpty.joined(separator: " ")
    }

    public func isNoSpaceLanguage(language: String?, text: String) -> Bool {
        if let lang = language?.lowercased() {
            return Self.noSpaceLanguages.contains(lang)
        }
        return Self.isChineseOrJapaneseScript(text)
    }

    /// Exact port of `CohereAsrV2Processor._is_chinese_or_japanese_script`.
    public static func isChineseOrJapaneseScript(_ text: String) -> Bool {
        var totalLetters = 0
        var cjkLetters = 0
        for scalar in text.unicodeScalars {
            let cat = scalar.properties.generalCategory
            let isLetter: Bool
            switch cat {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
                isLetter = true
            default:
                isLetter = false
            }
            if isLetter {
                totalLetters += 1
                if isChineseOrJapaneseScalar(scalar.value) {
                    cjkLetters += 1
                }
            }
        }
        return 2 * cjkLetters > totalLetters
    }

    @inline(__always)
    private static func isChineseOrJapaneseScalar(_ cp: UInt32) -> Bool {
        (0x4E00...0x9FFF).contains(cp) ||
        (0x3400...0x4DBF).contains(cp) ||
        (0x20000...0x2A6DF).contains(cp) ||
        (0x2A700...0x2B73F).contains(cp) ||
        (0x2B740...0x2B81F).contains(cp) ||
        (0x2B820...0x2CEAF).contains(cp) ||
        (0xF900...0xFAFF).contains(cp) ||
        (0x2F800...0x2FA1F).contains(cp) ||
        (0x3040...0x30FF).contains(cp) ||
        (0x31F0...0x31FF).contains(cp) ||
        (0xFF66...0xFF9F).contains(cp)
    }
}
