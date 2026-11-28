import SwiftUI

struct ContentView: View {
    var body: some View {
        TabView {
            ModelsView()
                .tabItem { Label("Models", systemImage: "shippingbox") }
            CreateView()
                .tabItem { Label("Create", systemImage: "wand.and.stars") }
            VideoView()
                .tabItem { Label("Video", systemImage: "film") }
            GalleryView()
                .tabItem { Label("Gallery", systemImage: "photo.on.rectangle.angled") }
        }
    }
}

/// Shared plain-language warning banner (Low Power Mode, thermal,
/// low storage) shown above the action areas.
struct WarningsBanner: View {
    @State private var warnings: [String] = []

    var body: some View {
        Group {
            if !warnings.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(warnings, id: \.self) { warning in
                        Label(warning, systemImage: "exclamationmark.triangle")
                            .font(.footnote)
                            .foregroundStyle(.orange)
                    }
                }
                .padding(10)
                .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            }
        }
        .onAppear { warnings = PreflightWarnings.current() }
    }
}

/// Elapsed-time label that ticks while a job runs.
struct ElapsedLabel: View {
    let startedAt: Date
    var body: some View {
        TimelineView(.periodic(from: startedAt, by: 1)) { context in
            let elapsed = max(0, context.date.timeIntervalSince(startedAt))
            Text(String(format: "Elapsed %d:%02d", Int(elapsed) / 60, Int(elapsed) % 60))
                .font(.footnote.monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }
}
