import Foundation

/// Append-only run log (Documents/run-log.jsonl). Every generation,
/// verification and failure lands here with its wall time and
/// settings, so a sizing or quality claim rests on measured runs
/// rather than estimates (preflight skill). Writes are serialised
/// on a private queue; the file is small (one line per event).
final class RunLog: @unchecked Sendable {
    static let shared = RunLog()

    struct Entry: Codable, Sendable {
        var at: Date
        var kind: String
        var summary: String
    }

    private let queue = DispatchQueue(label: "renderspike.runlog")
    private var fileURL: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("run-log.jsonl")
    }

    func append(kind: String, summary: String) {
        queue.async { [self] in
            let entry = Entry(at: Date(), kind: kind, summary: summary)
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            guard let data = try? encoder.encode(entry) else { return }
            var line = data
            line.append(contentsOf: "\n".utf8)
            if let handle = try? FileHandle(forWritingTo: fileURL) {
                defer { try? handle.close() }
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: line)
            } else {
                try? line.write(to: fileURL, options: [.atomic])
            }
        }
    }

    func recent(limit: Int = 100) -> [Entry] {
        queue.sync {
            guard let data = try? Data(contentsOf: fileURL),
                  let text = String(data: data, encoding: .utf8) else { return [] }
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            let entries = text.split(separator: "\n").suffix(limit).compactMap {
                try? decoder.decode(Entry.self, from: Data($0.utf8))
            }
            return Array(entries.reversed())
        }
    }
}
