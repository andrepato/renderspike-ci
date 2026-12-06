import Foundation

// Build 13 — the Video tab's Generate gating, extracted as pure
// logic so it is host-testable and so the UI can SAY why the
// button is disabled.
//
// Bug (André, 2026-12-06, Build 12): "i select and image butt he
// generate button remains grayed out". The Build 12 button was
// disabled by `!wanReady || selectedStill == nil || motionPrompt
// .isEmpty` (VideoView) with no on-screen explanation of any of
// the three conditions. The motion prompt is @State — empty after
// every app relaunch — so after the TestFlight update André
// selected a still, faced a silently grey button, and had no way
// to know the prompt field was the blocker (on 2026-12-05 the
// same tab worked because he had typed a prompt in that session).
//
// Fix: the gate is now exactly "a still is selected AND the Wan
// set is present with every role file verified". An empty motion
// prompt no longer gates — it is a legitimate image-to-video run
// (the engine receives the prompt verbatim; the negative prompt
// has always been empty). Every unmet requirement is returned as
// a plain-language blocker line that the view renders under the
// button: no silent dead controls (André's standing rule).
enum VideoGate {
    /// One Wan role file's readiness, as the view computes it
    /// from the catalogue + ModelCatalog.status.
    struct RoleState: Equatable {
        var role: String       // catalogue role: checkpoint / vae / textEncoder
        var fileName: String
        var status: ModelCatalog.FileStatus

        var verified: Bool { status == .verified }
    }

    static func roleLabel(_ role: String) -> String {
        switch role {
        case "checkpoint": return "Wan checkpoint"
        case "vae": return "Wan VAE"
        case "textEncoder": return "Wan text encoder"
        default: return role
        }
    }

    /// Why Generate must stay disabled, in display order. An
    /// empty result means the button is enabled.
    static func blockers(stillSelected: Bool, setPresent: Bool, roles: [RoleState]) -> [String] {
        var out: [String] = []
        if !setPresent {
            out.append("The Wan video model set is missing from the catalogue.")
        }
        if !stillSelected {
            out.append("No starting still selected — tap one above first.")
        }
        for role in roles where !role.verified {
            let state = role.status == .missing ? "not downloaded" : "downloaded but not verified"
            out.append("\(roleLabel(role.role)) (\(role.fileName)) is \(state) — get it in the Models tab.")
        }
        return out
    }

    static func canGenerate(stillSelected: Bool, setPresent: Bool, roles: [RoleState]) -> Bool {
        blockers(stillSelected: stillSelected, setPresent: setPresent, roles: roles).isEmpty
    }
}
