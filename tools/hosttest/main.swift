import Foundation

// Host tests for RenderSpike's pure logic (ModelCatalog): storage
// preflight shortfall maths + catalogue integrity. Run with:
//   swiftc Sources/RenderSpikeApp/ModelCatalog.swift tools/host-test-main.swift -o /tmp/rs-host-test && /tmp/rs-host-test
// Exits non-zero on the first failed expectation.

var failures = 0
func expect(_ condition: Bool, _ label: String) {
    if condition {
        print("PASS \(label)")
    } else {
        print("FAIL \(label)")
        failures += 1
    }
}

// MARK: - Shortfall maths (exact shortfall, never a vague refusal)

expect(ModelCatalog.shortfall(needed: 100, free: 1000, margin: 10) == nil,
       "fits with headroom -> nil")
expect(ModelCatalog.shortfall(needed: 100, free: 50, margin: 10) == 60,
       "shortfall is exact: 100 + 10 - 50 = 60")
expect(ModelCatalog.shortfall(needed: 0, free: 600_000_000) == nil,
       "zero needed fits when free > default margin")
expect(ModelCatalog.shortfall(needed: 1_000_000_000, free: -1) == nil,
       "unknown capacity -> nil (per-file checks still apply)")
expect(ModelCatalog.shortfall(needed: 7_105_348_188, free: 7_000_000_000) != nil,
       "Juggernaut-sized download refused on a 7.0 GB-free device")

// MARK: - Catalogue integrity

let ids = ModelCatalog.entries.map(\.id)
expect(Set(ids).count == ids.count, "entry ids unique")

for entry in ModelCatalog.entries {
    for file in entry.files {
        if file.urlString != nil {
            expect(file.size > 0, "\(file.fileName): downloadable file has a publisher size")
            expect(file.sha256?.count == 64, "\(file.fileName): downloadable file has a SHA-256")
            expect(URL(string: file.urlString!) != nil, "\(file.fileName): URL parses")
        }
    }
}

let wan = ModelCatalog.entry(id: "wan22-ti2v-5b")
expect(wan?.files.count == 3, "Wan set has exactly 3 files")
expect(wan?.files.contains { $0.role == "vae" } == true, "Wan set includes a VAE")
expect(wan?.files.contains { $0.role == "textEncoder" } == true, "Wan set includes a text encoder")
let wanTotal = wan?.totalBytes ?? 0
expect(wanTotal > 8_000_000_000 && wanTotal < 10_000_000_000,
       "Wan set total is ~8.9 GB (got \(wanTotal))")

let lustify = ModelCatalog.entry(id: "lustify-apex-v8")
expect(lustify?.files.first?.urlString == nil,
       "LUSTIFY is Files-import only (no verified mirror)")

expect(ModelCatalog.file(named: "Wan2.2-TI2V-5B-Q5_K_M.gguf") != nil,
       "file lookup by publisher file name works")
expect(ModelCatalog.entry(containingFile: "wan2.2_vae.safetensors")?.id == "wan22-ti2v-5b",
       "entry lookup by file works")

print(failures == 0 ? "ALL PASS" : "\(failures) FAILURES")
exit(failures == 0 ? 0 : 1)
