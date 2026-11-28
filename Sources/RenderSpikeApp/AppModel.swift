import Foundation
import SwiftUI

/// Shared UI state: a mirror of the Downloader's per-file states
/// (updated through its @Sendable callback, hopped to the main
/// actor) and the gallery contents.
@MainActor
final class AppModel: ObservableObject {
    @Published var downloadStates: [String: Downloader.State] = [:]
    @Published var gallery: [GenerationRecord] = []
    @Published var importedLoRAs: [URL] = []

    init() {
        Downloader.shared.onStateChange = { [weak self] state in
            Task { @MainActor [weak self] in
                self?.downloadStates[state.fileName] = state
            }
        }
        for state in Downloader.shared.allStates() {
            downloadStates[state.fileName] = state
        }
        refreshGallery()
        refreshLoRAs()
    }

    func refreshGallery() {
        gallery = GalleryStore.shared.items()
    }

    func refreshLoRAs() {
        importedLoRAs = ModelCatalog.importedLoRAs()
    }

    func downloadState(for spec: ModelFileSpec) -> Downloader.State? {
        downloadStates[spec.fileName]
    }
}
