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
    /// Build 3: the active transfer regime for the Models tab
    /// indicator ("Fast mode — app open" vs "Background mode").
    @Published var transferRegime: Downloader.TransferRegime = Downloader.shared.currentRegime

    init() {
        Downloader.shared.onStateChange = { [weak self] state in
            Task { @MainActor [weak self] in
                self?.downloadStates[state.fileName] = state
            }
        }
        Downloader.shared.onRegimeChange = { [weak self] regime in
            Task { @MainActor [weak self] in
                self?.transferRegime = regime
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
