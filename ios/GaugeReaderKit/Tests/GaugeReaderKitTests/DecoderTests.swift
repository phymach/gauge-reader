import CoreGraphics
import XCTest
@testable import GaugeReaderKit

private struct ExpectedReading: Decodable {
    let gauge: String
    let value: Double?
    let reason: String?
    let confidence: Double
    let bbox_xyxy: [Double]
    let keypoints: [[Double]]
}

private struct DecoderVector: Decodable {
    let name: String
    let input_size: Int
    let image_size: [Double]
    let channels: Int
    let anchors: Int
    let raw: [Float]
    let expected: [ExpectedReading]
}

private let specs = [GaugeSpec(name: "thermometer_0_100c", minValue: 0, maxValue: 100, unit: "°C", direction: .cw)]

final class DecoderTests: XCTestCase {
    func testDecoderVectorsMatchPython() throws {
        let cases = try loadResource("decoder_vectors", as: [DecoderVector].self)
        XCTAssertEqual(cases.count, 7)
        for c in cases {
            let dets = decodeRaw(c.raw, channels: c.channels, anchors: c.anchors,
                                 numClasses: specs.count, confThreshold: 0.25)
            let got = makeReadings(dets, specs: specs,
                                   imageSize: CGSize(width: c.image_size[0], height: c.image_size[1]),
                                   inputSize: CGFloat(c.input_size))
            XCTAssertEqual(got.count, c.expected.count, c.name)
            for (g, e) in zip(got, c.expected) {
                XCTAssertEqual(g.gauge, e.gauge, c.name)
                XCTAssertEqual(g.reason, e.reason, c.name)
                XCTAssertEqual(g.confidence, e.confidence, accuracy: 1e-4, c.name)
                if let ev = e.value {
                    XCTAssertEqual(try XCTUnwrap(g.value, c.name), ev, accuracy: 0.01, c.name)
                } else {
                    XCTAssertNil(g.value, c.name)
                }
                let b = [g.box.minX, g.box.minY, g.box.maxX, g.box.maxY]
                for (x, y) in zip(b, e.bbox_xyxy) { XCTAssertEqual(Double(x), y, accuracy: 0.5, c.name) }
                for (k, ek) in zip(g.keypoints, e.keypoints) {
                    XCTAssertEqual(Double(k.point.x), ek[0], accuracy: 0.5, c.name)
                    XCTAssertEqual(Double(k.point.y), ek[1], accuracy: 0.5, c.name)
                }
            }
        }
    }

    func testUnletterboxLandscape() {
        // 1920x1080 into 320: scale 1/6, pad y = (320 - 180) / 2 = 70
        let p = unletterbox(CGPoint(x: 160, y: 160), inputSize: 320, imageSize: CGSize(width: 1920, height: 1080))
        XCTAssertEqual(p.x, 960, accuracy: 1e-6)
        XCTAssertEqual(p.y, 540, accuracy: 1e-6)
    }
}

final class LayoutGuardTests: XCTestCase {
    func testMismatchedLayoutReturnsEmptyInsteadOfCrashing() {
        // 2-class model output (4 + 2 + 12 = 18 channels) decoded with 1-class metadata
        let data = [Float](repeating: 0.9, count: 18 * 4)
        XCTAssertTrue(decodeRaw(data, channels: 18, anchors: 4, numClasses: 1, confThreshold: 0.25).isEmpty)
    }

    func testExpectedChannels() {
        XCTAssertEqual(expectedChannels(numClasses: 1), 17)
    }
}
