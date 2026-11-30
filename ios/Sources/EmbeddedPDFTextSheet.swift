import Observation
import SwiftUI
import UIKit

/// Snapshot the document and selection together, so a later import cannot relabel the result.
struct EmbeddedPDFTextRequest: Identifiable {
    let id = UUID()
    let pdf: PdfDocument
    let pages: [Int]
    let filename: String
    var stem: String { (filename as NSString).deletingPathExtension }
}

@MainActor
@Observable
final class EmbeddedPDFTextRun {
    struct Page: Identifiable {
        enum Content {
            case text(String)
            case empty
            case unreadable(String)
        }

        let id: Int
        let content: Content

        var body: String {
            switch content {
            case .text(let value): value
            case .empty: "No embedded text. Use Recognize to read a scan."
            case .unreadable(let reason): "Could not extract text: \(reason)"
            }
        }
    }

    private(set) var pages: [Page] = []
    private(set) var finished = false
    private(set) var exportText: String?
    private(set) var historyNotice: String?

    func extract(_ request: EmbeddedPDFTextRequest, history: RecognitionHistoryStore) async {
        guard !finished else { return }
        let started = Date()
        for number in request.pages.dropFirst(pages.count) {
            guard !Task.isCancelled else { return }
            let content: Page.Content
            do {
                let text = try await request.pdf.embeddedText(on: number)
                content = text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? .empty : .text(text)
            } catch {
                content = .unreadable(error.localizedDescription)
            }
            guard !Task.isCancelled else { return }
            pages.append(Page(id: number, content: content))
        }
        guard !Task.isCancelled else { return }
        finished = true
        let readable = pages.filter { if case .text = $0.content { true } else { false } }.count
        guard readable > 0 else { return }

        let text: String
        if pages.count == 1 {
            text = pages[0].body
        } else {
            // Keep the source numbers and account for every selected page in a shared result.
            text = pages.map { "Page \($0.id)\n\n\($0.body)" }.joined(separator: "\n\n")
        }
        exportText = text
        do {
            _ = try history.record(.init(
                text: text,
                sourceName: request.stem,
                modelName: "PDF embedded text",
                pageCount: readable,
                seconds: Date().timeIntervalSince(started),
                fileExtension: "txt"
            ))
        } catch {
            historyNotice = "This result could not be saved to recent results. You can still export it here."
        }
    }
}

struct EmbeddedPDFTextSheet: View {
    let request: EmbeddedPDFTextRequest
    let history: RecognitionHistoryStore

    @Environment(\.dismiss) private var dismiss
    @State private var run = EmbeddedPDFTextRun()
    @State private var copied = false

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Text(request.filename).font(.headline)
                    if !run.finished {
                        ProgressView(
                            "Read \(run.pages.count) of \(request.pages.count) pages",
                            value: Double(run.pages.count), total: Double(request.pages.count)
                        )
                    }
                    if let text = run.exportText {
                        let filename = "\(request.stem).txt"
                        ShareLink(
                            item: TranscriptionFile(text: text, filename: filename),
                            preview: SharePreview(filename)
                        ) {
                            Label("Export text", systemImage: "square.and.arrow.up")
                        }
                        Button {
                            UIPasteboard.general.string = text
                            copied = true
                        } label: {
                            Label(copied ? "Copied" : "Copy text", systemImage: copied ? "checkmark" : "doc.on.doc")
                        }
                    }
                    if let notice = run.historyNotice { Text(notice) }
                }
                ForEach(run.pages) { page in
                    Section("Page \(page.id)") {
                        Text(verbatim: page.body).textSelection(.enabled)
                    }
                }
            }
            .navigationTitle("Embedded PDF text")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(run.finished ? "Done" : "Cancel") { dismiss() }
                }
            }
        }
        .task { await run.extract(request, history: history) }
    }
}
