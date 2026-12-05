import SwiftUI

/// Owns the prompt assistant's engine lifetime (Build 6). The
/// image/video job starters call `unload()` before they run: the
/// LLM and the diffusion engine are NEVER resident together (an
/// 8B GGUF beside an SDXL UNet would blow the iPad's per-process
/// memory budget even with the increased-memory entitlement).
final class PromptAssistantRuntime: @unchecked Sendable {
    static let shared = PromptAssistantRuntime()

    /// Fired after a job-driven unload, so the Create section can
    /// flip its status line to "Unloaded for generation".
    var onUnload: (@Sendable () -> Void)?

    var isLoaded: Bool { LlamaEngine.shared.isLoaded }

    func unload() {
        let wasLoaded = LlamaEngine.shared.isLoaded
        LlamaEngine.shared.unload()
        if wasLoaded { onUnload?() }
    }
}

@MainActor
final class PromptAssistantModel: ObservableObject {
    enum Status: Equatable {
        case needsModel
        case notLoaded
        case loading
        case ready
        case writing
        case unloadedForGeneration
        case failed(String)
    }

    @Published var status: Status = .notLoaded
    @Published var output: String = ""
    @Published var parsed: ParsedPrompt?

    private var generationTask: Task<Void, Never>?

    init() {
        refreshAvailability()
        PromptAssistantRuntime.shared.onUnload = { [weak self] in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if self.status == .ready || self.status == .notLoaded {
                    self.status = .unloadedForGeneration
                }
            }
        }
    }

    var statusLine: String {
        switch status {
        case .needsModel: return "Not downloaded yet"
        case .notLoaded: return "Prompt model not loaded — it loads when you ask"
        case .loading: return "Loading prompt model…"
        case .ready: return "Prompt model ready"
        case .writing: return "Writing…"
        case .unloadedForGeneration: return "Unloaded for generation — it reloads when you ask again"
        case .failed(let message): return message
        }
    }

    var isBusy: Bool { status == .loading || status == .writing }

    func refreshAvailability() {
        if !ModelCatalog.promptAssistantReady() {
            status = .needsModel
        } else if status == .needsModel {
            status = PromptAssistantRuntime.shared.isLoaded ? .ready : .notLoaded
        }
    }

    func write(idea: String) {
        let trimmed = idea.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        run(messages: PromptAssistantScript.writeMessages(idea: trimmed))
    }

    func improve(prompt: String, negative: String) {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        run(messages: PromptAssistantScript.improveMessages(prompt: trimmed, negative: negative))
    }

    func cancel() {
        LlamaEngine.shared.abort()
    }

    private func run(messages: [ChatMessage]) {
        guard ModelCatalog.promptAssistantReady() else {
            status = .needsModel
            return
        }
        generationTask?.cancel()
        output = ""
        parsed = nil
        let path = ModelCatalog.url(forFile: ModelCatalog.promptAssistantSpec.fileName).path
        let needsLoad = !PromptAssistantRuntime.shared.isLoaded
        status = needsLoad ? .loading : .writing
        generationTask = Task.detached(priority: .userInitiated) { [weak self] in
            if needsLoad {
                guard LlamaEngine.shared.load(path: path) else {
                    await MainActor.run { [weak self] in
                        self?.status = .failed("The prompt model failed to load — see the run log.")
                    }
                    return
                }
                await MainActor.run { [weak self] in
                    if self?.status == .loading { self?.status = .writing }
                }
            }
            let outcome = LlamaEngine.shared.generate(messages: messages, maxTokens: 700) { [weak self] snapshot in
                Task { @MainActor [weak self] in self?.output = snapshot }
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                if outcome.code < 0 {
                    self.status = .failed("Prompt assistant: \(LlamaEngine.describeError(outcome.code))")
                    RunLog.shared.append(kind: "prompt-assistant-failed",
                                         summary: "code=\(outcome.code) end=\(outcome.endReason)")
                } else {
                    self.output = outcome.text
                    self.parsed = PromptOutputParser.parse(outcome.text)
                    if self.parsed == nil {
                        self.status = .failed("The assistant's answer had no usable prompt in it — try again.")
                    } else {
                        self.status = .ready
                    }
                    RunLog.shared.append(kind: "prompt-assistant",
                                         summary: "generated \(outcome.nGenerated) tokens in \(String(format: "%.1f", outcome.genMs / 1000))s, end=\(outcome.endReason), parsed=\(self.parsed != nil)")
                }
            }
        }
    }
}

/// The Create tab's "Prompt assistant" section. Simple by design:
/// one idea field, two buttons, the streamed answer, one button
/// to use it.
struct PromptAssistantSection: View {
    @Binding var prompt: String
    @Binding var negativePrompt: String
    @StateObject private var assistant = PromptAssistantModel()
    @State private var idea = ""
    @State private var justUsed = false

    var body: some View {
        Section("Prompt assistant") {
            if assistant.status == .needsModel {
                Text("The prompt assistant writes prompts for you — from a rough idea, or by improving yours. Its model (\(ModelCatalog.promptAssistant.name), \(ModelCatalog.humanBytes(ModelCatalog.promptAssistantSpec.size))) isn't downloaded yet: get it in the Models tab.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            } else {
                TextField("Rough idea — e.g. a lighthouse keeper in a storm, oil painting",
                          text: $idea, axis: .vertical)
                    .lineLimit(2...4)
                HStack {
                    Button {
                        assistant.write(idea: idea)
                    } label: {
                        Label("Write a prompt", systemImage: "sparkles")
                    }
                    .disabled(idea.trimmingCharacters(in: .whitespaces).isEmpty || assistant.isBusy)
                    Spacer()
                    Button {
                        assistant.improve(prompt: prompt, negative: negativePrompt)
                    } label: {
                        Label("Improve my prompt", systemImage: "wand.and.stars")
                    }
                    .disabled(prompt.trimmingCharacters(in: .whitespaces).isEmpty || assistant.isBusy)
                }
                HStack(spacing: 6) {
                    if assistant.isBusy { ProgressView().controlSize(.small) }
                    Text(assistant.statusLine)
                        .font(.caption)
                        .foregroundStyle(assistant.status == .ready ? .green : .secondary)
                    Spacer()
                    if assistant.status == .writing {
                        Button("Stop") { assistant.cancel() }
                            .font(.caption)
                    }
                }
                if !assistant.output.isEmpty {
                    ScrollView {
                        Text(assistant.output)
                            .font(.footnote)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: 180)
                    if let parsed = assistant.parsed {
                        Button {
                            prompt = parsed.prompt
                            negativePrompt = parsed.negative
                            justUsed = true
                        } label: {
                            Label("Use this prompt", systemImage: "text.badge.checkmark")
                                .frame(maxWidth: .infinity)
                        }
                        if justUsed {
                            Text("Filled into the prompt fields above.")
                                .font(.caption).foregroundStyle(.green)
                        }
                    }
                }
            }
        }
        .onAppear { assistant.refreshAvailability() }
        .onChange(of: prompt) { _, _ in justUsed = false }
    }
}
