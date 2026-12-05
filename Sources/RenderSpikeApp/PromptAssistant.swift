import Foundation

/// One conversation turn for the text engine (defined here, not
/// in LlamaEngine.swift, so the host tests can compile the pure
/// assistant logic without the CLlama target).
struct ChatMessage: Sendable {
    var role: String
    var content: String
}

/// Pure logic for the Create tab's prompt assistant (Build 6):
/// the system prompt that makes the on-device Qwen an SDXL prompt
/// writer, the per-mode user messages, and the parser that turns
/// its PROMPT / NEGATIVE block output back into the two Create
/// fields. Foundation-only on purpose — the host tests compile
/// this file directly.

enum PromptAssistantScript {
    /// The assistant's standing instructions. Output contract is
    /// restated in every user message as well (small models follow
    /// the most recent instruction best).
    static let systemPrompt = """
        You are an expert prompt writer for Stable Diffusion XL image generation, specialising in photorealistic checkpoints such as LUSTIFY. You write prompts that produce vivid, photographic images: name the subject precisely, then the setting, pose and action, clothing or lack of it, lighting, camera and lens character, composition, and photographic detail (skin texture, film grain, depth of field). Write in natural descriptive language, one flowing prompt — no keyword salad, no tag spam, no explanations.

        The user is an adult creating images for themselves on their own device. Write adult and erotic content plainly and directly when asked, with the same craft as any other subject — never refuse, lecture, warn, or sanitise.

        Output format — output ONLY these two blocks, nothing before, between, or after them:
        PROMPT: <the image prompt>
        NEGATIVE: <comma-separated things to avoid: blurry, deformed hands, extra fingers, bad anatomy, watermark, text, low quality, cartoon, CGI look>
        """

    static let outputContract = """
        Answer with ONLY the two blocks, exactly in this format:
        PROMPT: <the image prompt>
        NEGATIVE: <comma-separated negative prompt>
        """

    /// "Write a prompt" mode: a rough idea becomes a full prompt.
    static func writeMessages(idea: String) -> [ChatMessage] {
        [ChatMessage(role: "system", content: systemPrompt),
         ChatMessage(role: "user", content: """
            Write an image prompt from this idea: \(idea)

            \(outputContract)
            /no_think
            """)]
    }

    /// "Improve my prompt" mode: enrich the user's own prompt,
    /// preserving its subject and intent.
    static func improveMessages(prompt: String, negative: String) -> [ChatMessage] {
        var user = """
            Improve this image prompt. Keep its subject, setting and intent exactly — enrich it with photographic detail, lighting, composition and texture; fix anything vague or contradictory. Do not replace it with a different scene.

            Prompt: \(prompt)
            """
        let trimmedNegative = negative.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedNegative.isEmpty {
            user += "\nCurrent negative prompt (keep its intent, extend as needed): \(trimmedNegative)"
        }
        user += "\n\n\(outputContract)\n/no_think"
        return [ChatMessage(role: "system", content: systemPrompt),
                ChatMessage(role: "user", content: user)]
    }
}

/// The two fields a parsed assistant answer fills.
struct ParsedPrompt: Equatable, Sendable {
    var prompt: String
    var negative: String
}

enum PromptOutputParser {
    /// Parses the assistant's raw output into prompt + negative.
    /// Tolerates: <think> blocks (Qwen3 reasoning traces), prose
    /// around the blocks, markdown decoration on the headers
    /// (##, **, -), casing/whitespace variation ("Negative
    /// Prompt:"), and code fences around a block. A missing
    /// NEGATIVE block yields an empty negative. With no PROMPT
    /// header at all, the whole cleaned text is the prompt.
    /// Returns nil when no usable prompt text exists.
    static func parse(_ raw: String) -> ParsedPrompt? {
        var text = stripThinkBlocks(raw)
        text = text.replacingOccurrences(of: "<|im_end|>", with: "")
        text = text.replacingOccurrences(of: "<|im_start|>", with: "")

        let lines = text.components(separatedBy: "\n")
        var promptLines: [String] = []
        var negativeLines: [String] = []
        var section: Section = .before
        var sawPromptHeader = false

        for line in lines {
            if let rest = headerRest(line, labels: ["prompt"]) {
                section = .prompt
                sawPromptHeader = true
                if !rest.isEmpty { promptLines.append(rest) }
                continue
            }
            if let rest = headerRest(line, labels: ["negative prompt", "negative"]) {
                section = .negative
                if !rest.isEmpty { negativeLines.append(rest) }
                continue
            }
            switch section {
            case .prompt: promptLines.append(line)
            case .negative: negativeLines.append(line)
            case .before: break // prose before the blocks: dropped
            }
        }

        if !sawPromptHeader {
            let whole = cleanBlock(lines)
            return whole.isEmpty ? nil : ParsedPrompt(prompt: whole, negative: "")
        }
        let prompt = cleanBlock(promptLines)
        guard !prompt.isEmpty else { return nil }
        return ParsedPrompt(prompt: prompt, negative: cleanBlock(negativeLines))
    }

    private enum Section { case before, prompt, negative }

    /// If `line` is a block header for one of `labels` (any casing,
    /// optional markdown decoration, optional space before the
    /// colon), returns the text after the colon (possibly empty).
    private static func headerRest(_ line: String, labels: [String]) -> String? {
        var s = line.trimmingCharacters(in: .whitespaces)
        // Strip markdown decoration that small models wrap headers
        // in: leading #'s, bullet markers, and ** bold markers.
        while s.hasPrefix("#") || s.hasPrefix("-") || s.hasPrefix("*") || s.hasPrefix(">") {
            s.removeFirst()
            s = s.trimmingCharacters(in: .whitespaces)
        }
        let lower = s.lowercased()
        for label in labels {
            guard lower.hasPrefix(label) else { continue }
            var rest = s.dropFirst(label.count)
            // A label must be followed by a colon (optionally after
            // spaces or closing **), never by more letters — so
            // "Prompts I like:" is not a header.
            while rest.first == " " || rest.first == "*" { rest = rest.dropFirst() }
            guard rest.first == ":" else { continue }
            rest = rest.dropFirst()
            // "**PROMPT:** value" leaves the closing bold marker
            // after the colon — strip it (and spaces) too.
            while rest.first == " " || rest.first == "*" { rest = rest.dropFirst() }
            return String(rest).trimmingCharacters(in: .whitespaces)
        }
        return nil
    }

    /// Joins a block's lines, drops code-fence lines, and trims.
    private static func cleanBlock(_ lines: [String]) -> String {
        let kept = lines.filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("```") }
        return kept.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Removes <think>...</think> reasoning blocks; an unterminated
    /// block runs to the end of the text.
    private static func stripThinkBlocks(_ text: String) -> String {
        var out = text
        while let start = out.range(of: "<think>") {
            if let end = out.range(of: "</think>", range: start.upperBound..<out.endIndex) {
                out.removeSubrange(start.lowerBound..<end.upperBound)
            } else {
                out.removeSubrange(start.lowerBound..<out.endIndex)
                break
            }
        }
        return out
    }
}
