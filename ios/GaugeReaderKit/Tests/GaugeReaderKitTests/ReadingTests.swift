import CoreGraphics
import XCTest
@testable import GaugeReaderKit

private struct ReadingVector: Decodable {
    let name: String
    let kpts: [[Double]]
    let spec: GaugeSpec
    let expected: Double
}

func loadResource<T: Decodable>(_ name: String, as type: T.Type) throws -> T {
    let url = try XCTUnwrap(Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Resources"))
    return try JSONDecoder().decode(T.self, from: Data(contentsOf: url))
}

final class ReadingTests: XCTestCase {
    func testSharedVectorsMatchPython() throws {
        let cases = try loadResource("reading_vectors", as: [ReadingVector].self)
        XCTAssertGreaterThanOrEqual(cases.count, 13)
        for c in cases {
            let pts = c.kpts.map { CGPoint(x: $0[0], y: $0[1]) }
            XCTAssertEqual(computeReading(pts, spec: c.spec), c.expected, accuracy: 1e-6, c.name)
        }
    }

    func testSpecsFromModelMetadata() throws {
        let json = #"[{"name": "thermometer_0_100c", "min_value": 0.0, "max_value": 100.0, "unit": "°C", "direction": "cw"}]"#
        let specs = try GaugeSpec.fromModelMetadata(json)
        XCTAssertEqual(specs, [GaugeSpec(name: "thermometer_0_100c", minValue: 0, maxValue: 100, unit: "°C", direction: .cw)])
    }
}
