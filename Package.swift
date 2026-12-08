// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "CohereTranscribeCoreAI",
    platforms: [
        .macOS("27.0"),
        .iOS("27.0"),
    ],
    products: [
        .library(
            name: "CohereTranscribeCoreAI",
            targets: ["CohereTranscribeCoreAI"]
        ),
        .executable(
            name: "cohere-transcribe",
            targets: ["CohereTranscribeCLI"]
        ),
    ],
    targets: [
        .target(
            name: "CohereTranscribeCoreAI",
            swiftSettings: [
                .enableExperimentalFeature("Lifetimes"),
            ],
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreAI"),
                .linkedFramework("Metal"),
            ]
        ),
        .executableTarget(
            name: "CohereTranscribeCLI",
            dependencies: ["CohereTranscribeCoreAI"],
            swiftSettings: [
                .enableExperimentalFeature("Lifetimes"),
            ]
        ),
        .testTarget(
            name: "CohereTranscribeCoreAITests",
            dependencies: ["CohereTranscribeCoreAI"],
            swiftSettings: [
                .enableExperimentalFeature("Lifetimes"),
            ]
        ),
    ]
)
