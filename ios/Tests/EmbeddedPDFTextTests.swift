import XCTest
@testable import FrankenOCR

@MainActor
final class EmbeddedPDFTextTests: XCTestCase {
    private func fixture() throws -> PdfDocument {
        let url = try XCTUnwrap(Bundle(for: EmbeddedPDFTextTests.self)
            .url(forResource: "embedded-text", withExtension: "pdf"))
        return try XCTUnwrap(PdfDocument(data: Data(contentsOf: url)))
    }

    private func history() -> RecognitionHistoryStore {
        RecognitionHistoryStore(directory: FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString))
    }

    func testSelectionPreservesUnicodeAndAccountsForEveryPageInExportAndHistory() async throws {
        let pdf = try fixture()
        let store = history()
        let run = EmbeddedPDFTextRun()
        // An unavailable page between two valid pages exercises per-page recovery.
        let request = EmbeddedPDFTextRequest(pdf: pdf, pages: [2, 3, 1], filename: "Report.pdf")
        await run.extract(request, history: store)

        XCTAssertEqual(run.pages.map(\.id), [2, 3, 1])
        guard run.pages.count == 3 else { return }
        guard case .empty = run.pages[0].content, case .unreadable = run.pages[1].content else {
            return XCTFail("An empty page and a failed page must remain distinguishable")
        }
        XCTAssertEqual(run.pages[2].body, "Café")
        let text = try XCTUnwrap(run.exportText)
        XCTAssertTrue(text.hasSuffix("Page 1\n\nCafé"))
        XCTAssertTrue(text.contains("Page 2\n\nNo embedded text"))
        XCTAssertTrue(text.contains("Page 3\n\nCould not extract text"))
        let entry = try XCTUnwrap(store.entries.first)
        XCTAssertEqual(store.text(for: entry), text)
        XCTAssertEqual(entry.modelName, "PDF embedded text")
        XCTAssertEqual(entry.pageCount, 1)
        XCTAssertTrue(entry.fileName.hasSuffix(".txt"))
        await run.extract(request, history: store)
        XCTAssertEqual(store.entries.count, 1)
    }

    func testSinglePageExportIsVerbatimAndEmptyPageProducesNoHistory() async throws {
        let pdf = try fixture()
        let store = history()
        let empty = EmbeddedPDFTextRun()
        await empty.extract(.init(pdf: pdf, pages: [2], filename: "Blank.pdf"), history: store)
        XCTAssertTrue(empty.finished)
        XCTAssertNil(empty.exportText)
        XCTAssertTrue(store.entries.isEmpty)

        let single = EmbeddedPDFTextRun()
        await single.extract(.init(pdf: pdf, pages: [1], filename: "Text.pdf"), history: store)
        XCTAssertEqual(single.exportText, "Café")
    }

    func testPageRangeRejectsNegativePagesBeforeCallingTheNativeBridge() throws {
        let model = LabModel(history: history())
        model.pdf = try fixture()
        model.pageSelection = "-1"
        XCTAssertThrowsError(try model.selectedPages())
    }
}
