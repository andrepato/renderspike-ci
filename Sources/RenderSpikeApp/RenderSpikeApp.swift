import SwiftUI
import UIKit

final class AppDelegate: NSObject, UIApplicationDelegate {
    /// Background download sessions relaunch the app when transfers
    /// finish; hand the completion handler to the Downloader so it
    /// is called only after the delegate events are drained.
    func application(_ application: UIApplication,
                     handleEventsForBackgroundURLSession identifier: String,
                     completionHandler: @escaping () -> Void) {
        if identifier == Downloader.sessionIdentifier {
            Downloader.shared.setBackgroundCompletionHandler(completionHandler)
        } else {
            completionHandler()
        }
    }
}

@main
struct RenderSpikeApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
        }
    }
}
