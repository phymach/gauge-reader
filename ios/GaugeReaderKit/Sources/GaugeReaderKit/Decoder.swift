import CoreGraphics
import CoreML
import Foundation

public struct Keypoint: Sendable {
    public var point: CGPoint
    public var visibility: Float
}

/// One detection after NMS, in model-input pixel coordinates.
public struct Detection: Sendable {
    public var box: CGRect
    public var score: Float
    public var classIndex: Int
    public var keypoints: [Keypoint]
}

public struct GaugeReadingResult: Sendable {
    public var gauge: String
    public var value: Double?
    public var unit: String
    public var confidence: Double
    public var box: CGRect           // image coordinates
    public var keypoints: [Keypoint] // image coordinates: center, tip, min, max
    public var reason: String?
}

private func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
    let i = a.intersection(b)
    if i.isNull { return 0 }
    let inter = i.width * i.height
    return inter / (a.width * a.height + b.width * b.height - inter + 1e-9)
}

/// Output channels for a model with `numClasses` classes: box (4) + class scores + 4 keypoints x (x, y, vis).
public func expectedChannels(numClasses: Int) -> Int { 4 + numClasses + 12 }

/// Decode the raw (1, C, A) output, flattened row-major as C x A. Mirrors coreml_meta.decode_raw.
/// Returns [] when the layout does not match `numClasses` (wrong model or stale metadata).
public func decodeRaw(_ data: [Float], channels: Int, anchors: Int, numClasses: Int,
                      confThreshold: Float, iouThreshold: Float = 0.45) -> [Detection] {
    guard channels == expectedChannels(numClasses: numClasses), data.count >= channels * anchors else { return [] }
    @inline(__always) func v(_ c: Int, _ a: Int) -> Float { data[c * anchors + a] }

    var cands: [Detection] = []
    for a in 0..<anchors {
        var best: Float = -1
        var cls = 0
        for k in 0..<numClasses where v(4 + k, a) > best {
            best = v(4 + k, a)
            cls = k
        }
        if best < confThreshold { continue }
        let cx = CGFloat(v(0, a)), cy = CGFloat(v(1, a)), w = CGFloat(v(2, a)), h = CGFloat(v(3, a))
        let base = 4 + numClasses
        let kps = (0..<4).map { i in
            Keypoint(point: CGPoint(x: CGFloat(v(base + 3 * i, a)), y: CGFloat(v(base + 3 * i + 1, a))),
                     visibility: v(base + 3 * i + 2, a))
        }
        cands.append(Detection(box: CGRect(x: cx - w / 2, y: cy - h / 2, width: w, height: h),
                               score: best, classIndex: cls, keypoints: kps))
    }
    // stable sort by score descending (ties keep anchor order, as numpy's stable argsort)
    let order = cands.enumerated().sorted { l, r in
        l.element.score != r.element.score ? l.element.score > r.element.score : l.offset < r.offset
    }.map(\.element)
    var keep: [Detection] = []
    for d in order where !keep.contains(where: {
        $0.classIndex == d.classIndex && iou($0.box, d.box) > CGFloat(iouThreshold)
    }) {
        keep.append(d)
    }
    return keep
}

/// Read an MLMultiArray of shape (1, C, A) (Float32/Float16/Double, any strides) into a C x A array.
public func flatten(_ m: MLMultiArray) -> (data: [Float], channels: Int, anchors: Int) {
    let shape = m.shape.map(\.intValue)
    guard shape.count >= 2 else { return ([], 0, 0) }
    let strides = m.strides.map(\.intValue)
    let c = shape[shape.count - 2], a = shape[shape.count - 1]
    let sc = strides[strides.count - 2], sa = strides[strides.count - 1]
    var out = [Float](repeating: 0, count: c * a)
    switch m.dataType {
    case .float32:
        let p = m.dataPointer.bindMemory(to: Float.self, capacity: m.count)
        for i in 0..<c { for j in 0..<a { out[i * a + j] = p[i * sc + j * sa] } }
    case .double:
        let p = m.dataPointer.bindMemory(to: Double.self, capacity: m.count)
        for i in 0..<c { for j in 0..<a { out[i * a + j] = Float(p[i * sc + j * sa]) } }
    default:  // float16 and others: slower generic path, indexed by full key
        let lead = [NSNumber](repeating: 0, count: shape.count - 2)
        for i in 0..<c {
            for j in 0..<a { out[i * a + j] = m[lead + [NSNumber(value: i), NSNumber(value: j)]].floatValue }
        }
    }
    return (out, c, a)
}

/// Map a point from the model input (Vision .scaleFit letterbox, centered) back to the image.
public func unletterbox(_ p: CGPoint, inputSize: CGFloat, imageSize: CGSize) -> CGPoint {
    let scale = min(inputSize / imageSize.width, inputSize / imageSize.height)
    let padX = (inputSize - imageSize.width * scale) / 2
    let padY = (inputSize - imageSize.height * scale) / 2
    return CGPoint(x: (p.x - padX) / scale, y: (p.y - padY) / scale)
}

/// Detections -> readings in image coordinates, left to right. Mirrors infer.readings_from_arrays.
public func makeReadings(_ dets: [Detection], specs: [GaugeSpec], imageSize: CGSize, inputSize: CGFloat,
                         confThreshold: Float = 0.25, keypointThreshold: Float = 0.5) -> [GaugeReadingResult] {
    var out: [GaugeReadingResult] = []
    for d in dets where d.score >= confThreshold && d.classIndex < specs.count {
        let spec = specs[d.classIndex]
        let p0 = unletterbox(CGPoint(x: d.box.minX, y: d.box.minY), inputSize: inputSize, imageSize: imageSize)
        let p1 = unletterbox(CGPoint(x: d.box.maxX, y: d.box.maxY), inputSize: inputSize, imageSize: imageSize)
        let kps = d.keypoints.map {
            Keypoint(point: unletterbox($0.point, inputSize: inputSize, imageSize: imageSize), visibility: $0.visibility)
        }
        let low = kps.indices.filter { kps[$0].visibility < keypointThreshold }
        let minVis = kps.map(\.visibility).min() ?? 0
        out.append(GaugeReadingResult(
            gauge: spec.name,
            value: low.isEmpty ? computeReading(kps.map(\.point), spec: spec) : nil,
            unit: spec.unit,
            confidence: Double(min(d.score, minVis)),
            box: CGRect(x: p0.x, y: p0.y, width: p1.x - p0.x, height: p1.y - p0.y),
            keypoints: kps,
            reason: low.first.map { "low_keypoint_confidence:\(keypointNames[$0])" }
        ))
    }
    return out.sorted { $0.box.minX < $1.box.minX }
}
