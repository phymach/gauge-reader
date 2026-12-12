import Foundation

/// Value range of one gauge type. Mirrors gauge_reader.config.GaugeSpec;
/// the list is embedded in the model's metadata under "gauges".
public struct GaugeSpec: Codable, Equatable, Sendable {
    public enum Direction: String, Codable, Sendable { case cw, ccw }

    public let name: String
    public let minValue: Double
    public let maxValue: Double
    public let unit: String
    public let direction: Direction

    public init(name: String, minValue: Double, maxValue: Double, unit: String, direction: Direction = .cw) {
        self.name = name
        self.minValue = minValue
        self.maxValue = maxValue
        self.unit = unit
        self.direction = direction
    }

    enum CodingKeys: String, CodingKey {
        case name, unit, direction
        case minValue = "min_value"
        case maxValue = "max_value"
    }

    /// Parse the JSON stored in the model's user-defined metadata ("gauges"); order = class index.
    public static func fromModelMetadata(_ json: String) throws -> [GaugeSpec] {
        try JSONDecoder().decode([GaugeSpec].self, from: Data(json.utf8))
    }
}
