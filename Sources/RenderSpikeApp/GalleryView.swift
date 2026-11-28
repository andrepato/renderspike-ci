import SwiftUI
import AVKit
import UIKit

struct GalleryView: View {
    @EnvironmentObject private var appModel: AppModel
    private let columns = [GridItem(.adaptive(minimum: 110), spacing: 8)]

    var body: some View {
        NavigationStack {
            Group {
                if appModel.gallery.isEmpty {
                    ContentUnavailableView("Nothing generated yet",
                                           systemImage: "photo.on.rectangle.angled",
                                           description: Text("Images and videos you generate appear here, with their full settings."))
                } else {
                    ScrollView {
                        LazyVGrid(columns: columns, spacing: 8) {
                            ForEach(appModel.gallery) { record in
                                NavigationLink {
                                    GalleryDetailView(record: record)
                                } label: {
                                    GalleryThumbnail(record: record)
                                }
                            }
                        }
                        .padding(8)
                    }
                }
            }
            .navigationTitle("Gallery")
            .toolbar {
                Button {
                    appModel.refreshGallery()
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
            }
        }
    }
}

private struct GalleryThumbnail: View {
    let record: GenerationRecord
    @State private var image: UIImage?

    var body: some View {
        ZStack(alignment: .bottomLeading) {
            Group {
                if let image {
                    Image(uiImage: image)
                        .resizable().scaledToFill()
                } else {
                    Rectangle().fill(Color.secondary.opacity(0.15))
                        .overlay {
                            Image(systemName: record.kind == "video" ? "film" : "photo")
                                .foregroundStyle(.secondary)
                        }
                }
            }
            .frame(width: 110, height: 110)
            .clipped()
            if record.kind == "video" {
                Label("Video", systemImage: "play.circle.fill")
                    .font(.caption2)
                    .padding(4)
                    .background(.black.opacity(0.55), in: Capsule())
                    .foregroundStyle(.white)
                    .padding(4)
            }
        }
        .task {
            image = await Self.thumbnail(for: record)
        }
    }

    static func thumbnail(for record: GenerationRecord) async -> UIImage? {
        if record.kind == "image" {
            return UIImage(contentsOfFile: record.fileURL.path)
        }
        let asset = AVURLAsset(url: record.fileURL)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 330, height: 330)
        if let cg = try? await generator.image(at: CMTime(seconds: 0.1, preferredTimescale: 30)).image {
            return UIImage(cgImage: cg)
        }
        return nil
    }
}

struct GalleryDetailView: View {
    @EnvironmentObject private var appModel: AppModel
    let record: GenerationRecord
    @State private var showDeleteConfirm = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                if record.kind == "video" {
                    VideoPlayer(player: AVPlayer(url: record.fileURL))
                        .frame(height: 420)
                } else if let image = UIImage(contentsOfFile: record.fileURL.path) {
                    Image(uiImage: image)
                        .resizable().scaledToFit()
                }
                VStack(alignment: .leading, spacing: 4) {
                    meta("Created", record.createdAt.formatted(date: .abbreviated, time: .standard))
                    meta("Model", record.modelName)
                    if let lora = record.loraName { meta("LoRA", lora) }
                    meta("Prompt", record.prompt.isEmpty ? "—" : record.prompt)
                    if !record.negativePrompt.isEmpty { meta("Negative", record.negativePrompt) }
                    meta("Seed", "\(record.seed)")
                    meta("Steps", "\(record.steps)")
                    meta("CFG", String(format: "%.1f", record.cfg))
                    meta("Sampler", record.sampler)
                    meta("Size", "\(record.width) × \(record.height)")
                    meta("Wall time", String(format: "%.1f s", record.wallSeconds))
                    if !record.note.isEmpty { meta("Note", record.note) }
                }
                .font(.footnote)
                HStack {
                    ShareLink(item: record.fileURL) {
                        Label("Share", systemImage: "square.and.arrow.up")
                    }
                    Spacer()
                    Button(role: .destructive) {
                        showDeleteConfirm = true
                    } label: {
                        Label("Delete", systemImage: "trash")
                    }
                }
            }
            .padding()
        }
        .navigationTitle(record.fileName)
        .navigationBarTitleDisplayMode(.inline)
        .confirmationDialog("Delete this item?", isPresented: $showDeleteConfirm) {
            Button("Delete", role: .destructive) {
                GalleryStore.shared.delete(record)
                appModel.refreshGallery()
                dismiss()
            }
            Button("Cancel", role: .cancel) {}
        }
    }

    private func meta(_ label: String, _ value: String) -> some View {
        HStack(alignment: .top) {
            Text(label).foregroundStyle(.secondary).frame(width: 76, alignment: .leading)
            Text(value).textSelection(.enabled)
        }
    }
}
