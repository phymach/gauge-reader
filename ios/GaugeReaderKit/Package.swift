// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "GaugeReaderKit",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [.library(name: "GaugeReaderKit", targets: ["GaugeReaderKit"])],
    targets: [
        .target(name: "GaugeReaderKit"),
        .testTarget(
            name: "GaugeReaderKitTests",
            dependencies: ["GaugeReaderKit"],
            resources: [.copy("Resources")]
        ),
    ]
)
