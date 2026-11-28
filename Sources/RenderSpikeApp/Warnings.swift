import Foundation

/// Pre-run condition warnings, in plain language (preflight skill):
/// conditions that slow or kill long on-device work are named
/// BEFORE the user starts, with what to change.
enum PreflightWarnings {
    static func current() -> [String] {
        var warnings: [String] = []
        let info = ProcessInfo.processInfo
        if info.isLowPowerModeEnabled {
            warnings.append("Low Power Mode is on — generation and downloads will run slower and may be paused by the system. Turn it off in Settings → Battery for long runs.")
        }
        switch info.thermalState {
        case .serious:
            warnings.append("The device is warm — long generations may throttle. Let it cool or remove the case.")
        case .critical:
            warnings.append("The device is very hot — generation is likely to be throttled or stopped by the system. Let it cool down first.")
        default:
            break
        }
        let free = ModelCatalog.freeDiskBytes()
        if free >= 0, free < 2 * 1024 * 1024 * 1024 {
            warnings.append("Only \(ModelCatalog.humanBytes(free)) of storage is free — model downloads need several GB each. Free up space before downloading.")
        }
        return warnings
    }
}
