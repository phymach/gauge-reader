import CoreGraphics
import Foundation

public let keypointNames = ["center", "tip", "min", "max"]

/// Angle in degrees [0, 360) in image coordinates (y down, so increasing = clockwise on screen).
func angleDegrees(from c: CGPoint, to p: CGPoint) -> Double {
    let a = atan2(Double(p.y - c.y), Double(p.x - c.x)) * 180 / .pi
    let m = a.truncatingRemainder(dividingBy: 360)
    return m < 0 ? m + 360 : m
}

func sweep(from a: Double, to b: Double, direction: GaugeSpec.Direction) -> Double {
    var d = (b - a).truncatingRemainder(dividingBy: 360)
    if d < 0 { d += 360 }
    if direction == .ccw { d = d == 0 ? 0 : 360 - d }
    return d
}

/// Same algorithm as gauge_reader.reading.compute_reading.
/// kpts: center, tip, min, max in image coordinates.
public func computeReading(_ kpts: [CGPoint], spec: GaugeSpec) -> Double {
    let c = kpts[0]
    let aMin = angleDegrees(from: c, to: kpts[2])
    let sMax = sweep(from: aMin, to: angleDegrees(from: c, to: kpts[3]), direction: spec.direction)
    let sTip = sweep(from: aMin, to: angleDegrees(from: c, to: kpts[1]), direction: spec.direction)
    if sMax <= 0 { return spec.minValue }
    if sTip > sMax {  // tip in the blank gap: clamp to the nearer end
        let gap = 360 - sMax
        return (sTip - sMax) < gap / 2 ? spec.maxValue : spec.minValue
    }
    return spec.minValue + (sTip / sMax) * (spec.maxValue - spec.minValue)
}
