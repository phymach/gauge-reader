import CoreML
import CoreVideo
import Foundation
import ImageIO
import Vision

public enum GaugeReaderError: Error {
    case missingMetadata(String)
    case noImageInput
    case unexpectedOutput
    /// The model's output channels do not match the gauges listed in its metadata.
    case layoutMismatch(expected: Int, got: Int)
}

/// Runs the exported GaugeReader.mlpackage on camera frames and returns readings.
///
///     let reader = try GaugeReader(model: ThermometerModel(configuration: .init()).model)
///     let results = try reader.read(pixelBuffer: buffer, orientation: .right)
///
/// Call `read` from one serial queue (e.g. the camera's video output queue): the Vision request is reused.
public final class GaugeReader {
    public let specs: [GaugeSpec]
    public let inputSize: CGFloat
    public var confThreshold: Float = 0.25
    public var keypointThreshold: Float = 0.5
    private let request: VNCoreMLRequest

    public init(model: MLModel) throws {
        let meta = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String] ?? [:]
        guard let gaugesJSON = meta["gauges"] else { throw GaugeReaderError.missingMetadata("gauges") }
        specs = try GaugeSpec.fromModelMetadata(gaugesJSON)
        guard let input = model.modelDescription.inputDescriptionsByName.values.first(where: { $0.type == .image }),
              let constraint = input.imageConstraint else { throw GaugeReaderError.noImageInput }
        inputSize = CGFloat(constraint.pixelsWide)
        if let out = model.modelDescription.outputDescriptionsByName.values.first?.multiArrayConstraint {
            let shape = out.shape.map(\.intValue)
            let expected = expectedChannels(numClasses: specs.count)
            if shape.count >= 2, shape[shape.count - 2] != expected {
                throw GaugeReaderError.layoutMismatch(expected: expected, got: shape[shape.count - 2])
            }
        }
        request = VNCoreMLRequest(model: try VNCoreMLModel(for: model))
        request.imageCropAndScaleOption = .scaleFit  // letterbox; unletterbox() undoes it
    }

    /// - Parameter orientation: orientation of the buffer relative to upright (e.g. `.right` for
    ///   the back camera in portrait). Result coordinates are in the upright image.
    public func read(pixelBuffer: CVPixelBuffer, orientation: CGImagePropertyOrientation = .up) throws -> [GaugeReadingResult] {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation)
        try handler.perform([request])
        guard let obs = request.results?.first as? VNCoreMLFeatureValueObservation,
              let array = obs.featureValue.multiArrayValue else { throw GaugeReaderError.unexpectedOutput }

        let w = CGFloat(CVPixelBufferGetWidth(pixelBuffer)), h = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        let rotated: Set<CGImagePropertyOrientation> = [.left, .leftMirrored, .right, .rightMirrored]
        let imageSize = rotated.contains(orientation) ? CGSize(width: h, height: w) : CGSize(width: w, height: h)

        let (data, channels, anchors) = flatten(array)
        guard channels == expectedChannels(numClasses: specs.count) else {
            throw GaugeReaderError.layoutMismatch(expected: expectedChannels(numClasses: specs.count), got: channels)
        }
        let dets = decodeRaw(data, channels: channels, anchors: anchors, numClasses: specs.count,
                             confThreshold: confThreshold)
        return makeReadings(dets, specs: specs, imageSize: imageSize, inputSize: inputSize,
                            confThreshold: confThreshold, keypointThreshold: keypointThreshold)
    }
}
