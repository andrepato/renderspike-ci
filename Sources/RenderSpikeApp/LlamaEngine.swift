import Foundation
import CLlama

// MARK: - C callbacks
//
// C function pointers can only be formed from global functions or
// closure literals that capture nothing, so these live at file scope
// (the proven Perotta/PersonaSpike pattern). `userData` is an
// unretained `TokenSink` / `LoadProgressBox`.

private func rsTokenHandler(_ piece: UnsafePointer<CChar>?, _ pieceLen: Int, _ userData: UnsafeMutableRawPointer?) -> Bool {
    guard let userData else { return false }
    let sink = Unmanaged<TokenSink>.fromOpaque(userData).takeUnretainedValue()
    guard let piece, pieceLen > 0 else { return !sink.isCancelled }
    return sink.append(piece, count: pieceLen)
}

/// llama.cpp/ggml log lines (filtered to warnings/errors by the C
/// trampoline) land in the app run log — without this, ggml's own
/// errors go only to stderr and are lost on device.
private func rsGGMLLogHandler(_ level: Int32, _ text: UnsafePointer<CChar>?) {
    guard let text else { return }
    let line = String(cString: text).trimmingCharacters(in: .whitespacesAndNewlines)
    if !line.isEmpty { RunLog.shared.append(kind: "ggml", summary: "[\(level)] \(line)") }
}

/// Load-stage breadcrumbs from inside llama_wrapper_init, so a death
/// inside the load path is bracketed to one sub-stage.
private func rsLoadStageHandler(_ stage: Int32, _ userData: UnsafeMutableRawPointer?) {
    let name: String
    switch Int(stage) {
    case LLAMA_WRAPPER_STAGE_INIT_BEGIN: name = "INIT BEGIN"
    case LLAMA_WRAPPER_STAGE_MODEL_LOADED: name = "MODEL LOADED"
    case LLAMA_WRAPPER_STAGE_CTX_BEGIN: name = "CTX BEGIN"
    case LLAMA_WRAPPER_STAGE_CTX_CREATED: name = "CTX CREATED"
    case LLAMA_WRAPPER_STAGE_INIT_DONE: name = "INIT DONE"
    default: name = "STAGE \(stage)"
    }
    RunLog.shared.append(kind: "llm-load", summary: "stage \(name), avail \(os_proc_available_memory()) bytes")
}

private final class LoadProgressBox: @unchecked Sendable {
    private let lock = NSLock()
    private var lastQuartile = 0
    func note(_ progress: Float) {
        let quartile = Int(progress * 4)
        let crossed: Int = lock.withLock {
            guard quartile > lastQuartile else { return -1 }
            lastQuartile = quartile
            return quartile
        }
        if crossed >= 0 {
            RunLog.shared.append(kind: "llm-load", summary: "tensors \(crossed * 25)%")
        }
    }
}

private func rsLoadProgressHandler(_ progress: Float, _ userData: UnsafeMutableRawPointer?) {
    guard let userData else { return }
    Unmanaged<LoadProgressBox>.fromOpaque(userData).takeUnretainedValue().note(progress)
}

/// Accumulates generated token pieces; stops generation early if
/// the model starts writing the next turn's header itself.
private final class TokenSink: @unchecked Sendable {
    private let lock = NSLock()
    private var bytes: [UInt8] = []
    private var cancelled = false
    var onUpdate: (@Sendable (String) -> Void)?
    /// Called (outside the lock) at token 1 and every 100 tokens
    /// with the running count; return false to stop (low-memory
    /// abort, so a tight device stops cleanly instead of being
    /// jetsam-killed).
    var onBreadcrumb: (@Sendable (Int) -> Bool)?

    private(set) var tokenCount: Int = 0

    var isCancelled: Bool { lock.withLock { cancelled } }
    func cancel() { lock.withLock { cancelled = true } }

    /// Returns false to tell the C side to stop.
    func append(_ piece: UnsafePointer<CChar>, count: Int) -> Bool {
        lock.lock()
        if cancelled { lock.unlock(); return false }
        piece.withMemoryRebound(to: UInt8.self, capacity: count) { p in
            bytes.append(contentsOf: UnsafeBufferPointer(start: p, count: count))
        }
        tokenCount += 1
        let count1 = tokenCount
        let snapshot = Self.decodeCompleteUTF8(bytes)
        // The chat template ends the assistant turn with EOS, which
        // the wrapper honours; this is a belt-and-braces stop in
        // case the model emits the next turn's header as plain text.
        var stop = snapshot.contains("<|im_start|>")
        lock.unlock()
        if count1 == 1 || count1 % 100 == 0 {
            if let onBreadcrumb, !onBreadcrumb(count1) { stop = true }
        }
        if !stop { onUpdate?(snapshot) }
        return !stop
    }

    func snapshot() -> String {
        lock.withLock { Self.decodeCompleteUTF8(bytes) }
    }

    /// Decodes UTF-8, dropping a trailing incomplete multi-byte
    /// sequence (a character may be split across two token pieces).
    static func decodeCompleteUTF8(_ bytes: [UInt8]) -> String {
        var end = bytes.count
        var i = end - 1
        var continuation = 0
        while i >= 0 && continuation < 4 {
            let b = bytes[i]
            if b & 0b1100_0000 == 0b1000_0000 { // continuation byte
                continuation += 1
                i -= 1
                continue
            }
            let needed = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1
            if end - i < needed { end = i }
            break
        }
        if end < 0 { end = 0 }
        return String(decoding: bytes[0..<end], as: UTF8.self)
    }
}

/// The result of one generation: full text + wrapper result code
/// (>= 0 tokens generated, < 0 a LLAMA_WRAPPER_ERR_* code).
struct GenerationOutcome: Sendable {
    var text: String
    var code: Int32
    var endReason: String = "NONE"
    var nGenerated: Int32 = 0
    var genMs: Double = 0

    static func endReasonName(_ raw: Int32) -> String {
        switch raw {
        case 1: return "EOG"
        case 2: return "MAX_TOKENS"
        case 3: return "CTX_FULL"
        case 4: return "CALLBACK"
        case 5: return "ABORTED"
        case 6: return "DECODE_ERROR"
        default: return "NONE"
        }
    }
}

/// Minimal streaming chat engine over the vendored llama.cpp
/// wrapper (CLlama, byte-identical from PersonaSpike). All wrapper
/// calls are serialised on one queue; `abort()` is the one call
/// that is safe from any thread.
final class LlamaEngine: @unchecked Sendable {
    static let shared = LlamaEngine()

    private let queue = DispatchQueue(label: "renderspike.inference")
    private let handleLock = NSLock()
    private var handle: OpaquePointer?
    private var activeSink: TokenSink?

    var isLoaded: Bool { handleLock.withLock { handle != nil } }

    var usesMetal: Bool {
        handleLock.withLock { handle.map { llama_wrapper_uses_metal($0) } ?? false }
    }

    /// Loads the GGUF at `path`. Blocking — call from a background
    /// thread. `ubatch` caps the micro-batch (the logits term alone
    /// is n_ubatch × n_vocab × 4 B; the assistant's prompts are
    /// short, so 256 halves that buffer vs the 512 default at no
    /// practical cost).
    func load(path: String, contextSize: Int32 = 8192, ubatch: Int32 = 256) -> Bool {
        queue.sync {
            if handle != nil { return true }
            llama_wrapper_set_log_callback(rsGGMLLogHandler)
            llama_wrapper_set_ubatch(ubatch)
            llama_wrapper_set_gpu_layers(-1)
            let progressBox = LoadProgressBox()
            llama_wrapper_set_stage_callback(rsLoadStageHandler, nil)
            llama_wrapper_set_load_progress(rsLoadProgressHandler,
                                            Unmanaged.passUnretained(progressBox).toOpaque())
            let loaded: OpaquePointer? = path.withCString { llama_wrapper_init($0, contextSize) }
            llama_wrapper_set_load_progress(nil, nil)
            llama_wrapper_set_stage_callback(nil, nil)
            handleLock.withLock { handle = loaded }
            if loaded != nil {
                RunLog.shared.append(kind: "llm-load",
                                     summary: "loaded \(URL(fileURLWithPath: path).lastPathComponent), metal=\(llama_wrapper_uses_metal(loaded!)), kvQ8=\(llama_wrapper_kv_is_q8(loaded!)), ctx=\(llama_wrapper_n_ctx(loaded!))")
            }
            return loaded != nil
        }
    }

    func unload() {
        queue.sync {
            if let h = handleLock.withLock({ handle }) {
                llama_wrapper_free(h)
                handleLock.withLock { handle = nil }
                RunLog.shared.append(kind: "llm-load", summary: "unloaded")
            }
        }
    }

    func abort() {
        // Hold the lock across the call — request_abort only sets
        // an atomic flag, and reading the handle under the lock
        // then calling outside it would race a concurrent unload().
        handleLock.withLock {
            if let h = handle { llama_wrapper_request_abort(h) }
        }
        handleLock.withLock { activeSink }?.cancel()
    }

    /// Formats `messages` (system first) with the model's chat
    /// template and generates up to `maxTokens`, streaming text
    /// snapshots to `onPiece`. Blocking — call from a background
    /// thread.
    func generate(messages: [ChatMessage],
                  maxTokens: Int32 = 700,
                  onPiece: @escaping @Sendable (String) -> Void) -> GenerationOutcome {
        queue.sync {
            guard let h = handleLock.withLock({ handle }) else {
                return GenerationOutcome(text: "", code: -10)
            }
            guard let prompt = Self.formatChat(handle: h, messages: messages) else {
                return GenerationOutcome(text: "", code: -12)
            }
            let sink = TokenSink()
            sink.onUpdate = onPiece
            sink.onBreadcrumb = { count in
                let avail = os_proc_available_memory()
                if avail < 192 * 1024 * 1024 {
                    RunLog.shared.append(kind: "llm-gen", summary: "low memory at token \(count) — stopping cleanly")
                    return false
                }
                return true
            }
            handleLock.withLock { activeSink = sink }
            defer { handleLock.withLock { activeSink = nil } }
            let code: Int32 = withExtendedLifetime(sink) {
                prompt.withCString { cPrompt in
                    llama_wrapper_generate(
                        h, cPrompt, maxTokens, rsTokenHandler,
                        Unmanaged.passUnretained(sink).toOpaque())
                }
            }
            let perf = llama_wrapper_last_perf(h)
            var outcome = GenerationOutcome(text: sink.snapshot(), code: code)
            outcome.endReason = GenerationOutcome.endReasonName(perf.end_reason)
            outcome.nGenerated = perf.n_generated
            outcome.genMs = perf.gen_ms
            return outcome
        }
    }

    /// Formats turns with the model's chat template (ChatML
    /// fallback) — the proven Perotta/PersonaSpike implementation.
    private static func formatChat(handle: OpaquePointer,
                                   messages: [ChatMessage]) -> String? {
        let rolePtrs = messages.map { strdup($0.role) }
        let contentPtrs = messages.map { strdup($0.content) }
        defer {
            rolePtrs.forEach { free($0) }
            contentPtrs.forEach { free($0) }
        }
        let roles: [UnsafePointer<CChar>?] = rolePtrs.map { $0.map { UnsafePointer($0) } }
        let contents: [UnsafePointer<CChar>?] = contentPtrs.map { $0.map { UnsafePointer($0) } }

        let textBytes = messages.reduce(0) { $0 + $1.role.utf8.count + $1.content.utf8.count }
        var capacity = Int32(clamping: textBytes * 2 + 1024)
        for _ in 0..<2 {
            var buf = [CChar](repeating: 0, count: Int(capacity))
            let n = llama_wrapper_format_chat(handle, roles, contents, messages.count, &buf, capacity)
            if n < 0 { break }
            if n < capacity {
                return String(decoding: buf[0..<Int(n)].map { UInt8(bitPattern: $0) }, as: UTF8.self)
            }
            capacity = n + 1
        }
        // Fall back to hand-rolled ChatML (Qwen's template family).
        var prompt = ""
        for m in messages {
            prompt += "<|im_start|>\(m.role)\n\(m.content)<|im_end|>\n"
        }
        return prompt + "<|im_start|>assistant\n"
    }

    static func describeError(_ code: Int32) -> String {
        switch code {
        case -10: return "invalid arguments passed to the model (internal error)"
        case -11: return "the model context has no memory (internal error)"
        case -12, -14: return "couldn't tokenize the conversation"
        case -13: return "ran out of memory while preparing the prompt"
        case -15: return "the request is too long for this model's context"
        case -16: return "the model failed while reading the request (decode error)"
        case -17: return "the model failed while generating (decode error)"
        case -18: return "stopped"
        default: return "model error \(code)"
        }
    }
}
