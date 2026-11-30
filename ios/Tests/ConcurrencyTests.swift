import XCTest
@testable import FrankenOCR

final class ConcurrencyTests: XCTestCase {
    private func onePixelPNG() throws -> Data {
        try XCTUnwrap(Data(base64Encoded:
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        ))
    }

    func testLifecycleFenceRejectsAnUnloadThatArrivesAfterANewerLoad() {
        var fence = EngineLifecycleFence()

        XCTAssertTrue(fence.accept(41))
        XCTAssertTrue(fence.accept(42))
        XCTAssertFalse(fence.accept(41))
        XCTAssertEqual(fence.latestToken, 42)
    }

    @MainActor
    func testWholeDocumentOwnsTheNativeStopFlagUntilItsSessionFinishes() throws {
        let first = try NativeRecognitionSession.begin()
        defer { first.finish() }
        XCTAssertThrowsError(try NativeRecognitionSession.begin())
        first.cancel()
        // Requesting a stop cannot admit another window until native work exits.
        XCTAssertThrowsError(try NativeRecognitionSession.begin())
        first.finish()
        let second = try NativeRecognitionSession.begin()
        defer { second.finish() }
        first.finish()
        XCTAssertThrowsError(try NativeRecognitionSession.begin())
    }

    @MainActor
    func testCancelledForwardDoesNotOpenTheNextPage() async {
        let engine = Engine()
        let pending = Task { try await engine.recognize(imageData: Data()) }
        pending.cancel()
        do {
            _ = try await pending.value
            XCTFail("A stopped page entered recognition")
        } catch is CancellationError {
            // Cancellation wins even over the missing model.
        } catch {
            XCTFail("Unexpected page error: \(error)")
        }
    }

    func testEndingADocumentKeepsFinishedPagesAndExplainsUnfinishedRows() {
        var pages = (1...4).map { PageOutcome(id: $0) }
        pages[0].state = .done(characters: 4, seconds: 0.5)
        pages[0].text = "read"
        pages[1].state = .skipped(reason: "invalid image")
        pages[2].state = .running
        for i in pages.indices { pages[i].stopIfUnfinished(reason: "cancelled") }
        XCTAssertTrue(pages.allSatisfy(\.isTerminal))
        XCTAssertEqual(pages[0].text, "read")
        guard case .done = pages[0].state,
              case .skipped("invalid image") = pages[1].state,
              case .skipped("cancelled") = pages[2].state,
              case .skipped("not started — cancelled") = pages[3].state
        else { return XCTFail("The page ledger lost the reason a page was left unread") }
    }

    func testCrossPageEnvelopePreservesRequestedSourcePageIdentity() throws {
        let json = #"""
        {
          "model_id": "unlimited-ocr",
          "output": "<PAGE>one<PAGE>five",
          "pages": [
            {"source_page": 1, "output": "one"},
            {"source_page": 5, "output": "five"}
          ]
        }
        """#

        let result = try CrossPageRecognition(json: json, expectedSourcePages: [1, 5])

        XCTAssertEqual(result.modelID, "unlimited-ocr")
        XCTAssertEqual(
            result.pages,
            [
                .init(sourcePage: 1, output: "one"),
                .init(sourcePage: 5, output: "five")
            ]
        )
    }

    func testCrossPageEnvelopeRefusesMissingOrReorderedPages() {
        let json = #"""
        {
          "model_id": "unlimited-ocr",
          "output": "<PAGE>five<PAGE>one",
          "pages": [
            {"source_page": 5, "output": "five"},
            {"source_page": 1, "output": "one"}
          ]
        }
        """#

        XCTAssertThrowsError(
            try CrossPageRecognition(json: json, expectedSourcePages: [1, 5])
        )
    }

    func testImageBatchPlanPreservesSelectionOrderAndNames() throws {
        let png = try onePixelPNG()
        let plan = try ImageBatchPlan.make(files: [
            (data: png, name: "quarter-front.png"),
            (data: png, name: "quarter-back.png")
        ])

        XCTAssertEqual(plan.map(\.name), ["quarter-front.png", "quarter-back.png"])
        XCTAssertEqual(plan.map(\.data), [png, png])
    }

    func testImageBatchPlanRefusesMixedPDFWithoutReturningAPartialBatch() throws {
        let png = try onePixelPNG()
        XCTAssertThrowsError(try ImageBatchPlan.make(files: [
            (data: png, name: "page.png"),
            (data: Data("%PDF-1.7".utf8), name: "book.pdf")
        ])) { error in
            XCTAssertTrue(error.localizedDescription.contains("book.pdf is a PDF"))
        }
    }

    func testImageBatchPlanEnforcesTheAppleDeviceBound() throws {
        let png = try onePixelPNG()
        let files = (0...ImageBatchPlan.maximumImages).map {
            (data: png, name: "image-\($0).png")
        }

        XCTAssertThrowsError(try ImageBatchPlan.make(files: files)) { error in
            XCTAssertTrue(error.localizedDescription.contains("bounded to 32 files"))
        }
    }

    func testEveryModelMapsToAValidBundledWebPlaygroundSample() throws {
        let expected = [
            "unlimited-ocr": "sample-doc",
            "got-ocr2": "sample-table",
            "smolvlm2": "sample-photo",
            "onechart": "sample-doc",
            "tromr": "sample-staff",
        ]

        XCTAssertEqual(ModelCatalog.all.count, expected.count)
        for spec in ModelCatalog.all {
            XCTAssertEqual(spec.sampleResourceName, expected[spec.id])
            let url = try XCTUnwrap(Bundle.main.url(
                forResource: spec.sampleResourceName,
                withExtension: "png"
            ), "Missing bundled specimen for \(spec.id)")
            let data = try Data(contentsOf: url)
            XCTAssertTrue(data.starts(with: [0x89, 0x50, 0x4E, 0x47]))
            XCTAssertGreaterThan(data.count, 1_000)
            XCTAssertLessThan(data.count, 1_000_000)
        }
    }

    func testShareSelectionAcceptsOnePDFOrTheFullImageBatchBound() throws {
        XCTAssertNoThrow(try FrankenOCRSharedStore.validateStagedSelection(
            itemCount: 1,
            pdfCount: 1
        ))
        XCTAssertNoThrow(try FrankenOCRSharedStore.validateStagedSelection(
            itemCount: FrankenOCRSharedStore.maximumStagedDocuments,
            pdfCount: 0
        ))
    }

    func testShareSelectionRefusesMixedPDFsAndOversizeBatches() {
        XCTAssertThrowsError(try FrankenOCRSharedStore.validateStagedSelection(
            itemCount: 2,
            pdfCount: 1
        ))
        XCTAssertThrowsError(try FrankenOCRSharedStore.validateStagedSelection(
            itemCount: FrankenOCRSharedStore.maximumStagedDocuments + 1,
            pdfCount: 0
        ))
    }

    func testCancelledShareMatchesOnlyItsOwnPublishedSelection() throws {
        let first = FrankenOCRSharedStore.StagedDocument(
            storedName: "first.png",
            displayName: "Front.png"
        )
        let second = FrankenOCRSharedStore.StagedDocument(
            storedName: "second.png",
            displayName: "Back.png"
        )
        let encoded = try JSONEncoder().encode([first, second])

        XCTAssertTrue(FrankenOCRSharedStore.publishedSelection(
            encoded,
            matches: [first, second]
        ))
        XCTAssertFalse(FrankenOCRSharedStore.publishedSelection(
            encoded,
            matches: [second, first]
        ))
        XCTAssertFalse(FrankenOCRSharedStore.publishedSelection(nil, matches: [first, second]))
    }

    func testHtmlExportEmbedsExtractedFigureBytesWithoutANetworkDependency() throws {
        let png = try onePixelPNG()
        let html = HtmlExport.document(
            provenance: .init(
                title: "figure-test",
                modelName: "Unlimited-OCR",
                characters: 4,
                seconds: 1,
                pageSummary: nil
            ),
            sections: [
                .pageWithFigures(
                    number: nil,
                    markdown: "text\n\n![](images/0.jpg)",
                    figures: [
                        .init(title: "Figure 1", bbox: [1, 2, 3, 4], pngData: png)
                    ]
                )
            ]
        )

        XCTAssertTrue(html.contains("data:image/png;base64,\(png.base64EncodedString())"))
        XCTAssertTrue(html.contains("source pixels [1, 2, 3, 4]"))
        XCTAssertTrue(html.contains("see extracted crop below"))
        XCTAssertFalse(html.contains("not extracted"))
        XCTAssertFalse(html.contains("src=\"http"))
    }

    #if !targetEnvironment(macCatalyst)
    func testLiveTextAccumulatorAcceptsARealLineWithoutAChangedItemID() {
        let lineID = UUID()
        let batch = LiveCameraBatch(
            lines: [
                .init(
                    id: lineID,
                    text: "Recognized by Apple Vision",
                    confidence: 0.41,
                    box: CGRect(x: 0.2, y: 0.3, width: 0.5, height: 0.08)
                )
            ],
            animatedLineIDs: []
        )
        var accumulator = LiveTextAccumulator()

        let accepted = accumulator.ingest(batch)

        XCTAssertEqual(accepted.map(\.id), [lineID])
        XCTAssertEqual(accumulator.text, "Recognized by Apple Vision")
    }

    func testLiveTextAccumulatorDeduplicatesStationaryScannerUpdates() {
        let lineID = UUID()
        let line = LiveCameraBatch.Line(
            id: lineID,
            text: "Stationary paragraph",
            confidence: 0.82,
            box: CGRect(x: 0.1, y: 0.2, width: 0.7, height: 0.1)
        )
        var accumulator = LiveTextAccumulator()

        XCTAssertEqual(accumulator.ingest(.init(lines: [line], animatedLineIDs: [lineID])).count, 1)
        XCTAssertTrue(accumulator.ingest(.init(lines: [line], animatedLineIDs: [])).isEmpty)
        XCTAssertEqual(accumulator.text, "Stationary paragraph")
    }

    func testLiveTextAccumulatorReplacesASettlingTranscriptAndCanClear() {
        let lineID = UUID()
        var accumulator = LiveTextAccumulator()
        let partial = LiveCameraBatch.Line(
            id: lineID,
            text: "Franken",
            confidence: 0.40,
            box: CGRect(x: 0.2, y: 0.4, width: 0.2, height: 0.08)
        )
        let settled = LiveCameraBatch.Line(
            id: lineID,
            text: "FrankenOCR is alive",
            confidence: 0.87,
            box: CGRect(x: 0.2, y: 0.4, width: 0.5, height: 0.08)
        )

        _ = accumulator.ingest(.init(lines: [partial], animatedLineIDs: [lineID]))
        let replacements = accumulator.ingest(.init(lines: [settled], animatedLineIDs: [lineID]))

        XCTAssertEqual(replacements.map(\.text), ["FrankenOCR is alive"])
        XCTAssertEqual(accumulator.text, "FrankenOCR is alive")
        accumulator.clear()
        XCTAssertTrue(accumulator.text.isEmpty)
    }
    #endif
}
