// HeatmapRenderer.swift
// GPU Compute Benchmark
//
// Generates a false-colour heatmap showing "GPU workload intensity"
// as a per-pixel overlay on the filtered image.
//
// WHAT THE HEATMAP SHOWS:
//   The heatmap measures how much each pixel changed during the blur.
//   Areas with strong edges or high-frequency texture change a lot
//   (the blur averages very different neighbours) — these are rendered
//   "hot" (yellow → red).  Flat, uniform areas barely change — these
//   appear "cold" (blue).  This is a proxy for GPU thread "effort":
//   pixels in high-contrast regions require more meaningful arithmetic
//   work from the GPU's perspective.
//
// COLOUR SCALE:
//   intensity 0.00 → 0.25 : blue  → cyan
//   intensity 0.25 → 0.50 : cyan  → green
//   intensity 0.50 → 0.75 : green → yellow
//   intensity 0.75 → 1.00 : yellow→ red
//
// The delta is amplified (×6) before mapping so subtle blur differences
// become visible — without amplification most pixels would appear blue
// since a 5-radius blur is a relatively gentle effect.

import UIKit
import CoreGraphics

enum HeatmapRenderer {

    /// Builds a heatmap UIImage the same size as the inputs.
    /// Both images must have the same pixel dimensions.
    /// - Returns: A semi-transparent RGBA image, or nil on failure.
    static func render(original: UIImage, filtered: UIImage) -> UIImage? {
        guard
            let origCG = original.cgImage,
            let filtCG = filtered.cgImage,
            origCG.width == filtCG.width,
            origCG.height == filtCG.height
        else { return nil }

        let width       = origCG.width
        let height      = origCG.height
        let bpp         = 4
        let bytesPerRow = width * bpp
        let colorSpace  = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo  = CGImageAlphaInfo.premultipliedLast.rawValue

        // ── Decode both images into raw pixel arrays ──────────────────────
        var origPixels = [UInt8](repeating: 0, count: height * bytesPerRow)
        var filtPixels = [UInt8](repeating: 0, count: height * bytesPerRow)
        var heatPixels = [UInt8](repeating: 0, count: height * bytesPerRow)

        guard
            let origCtx = CGContext(data: &origPixels, width: width,
                                    height: height, bitsPerComponent: 8,
                                    bytesPerRow: bytesPerRow,
                                    space: colorSpace, bitmapInfo: bitmapInfo),
            let filtCtx = CGContext(data: &filtPixels, width: width,
                                    height: height, bitsPerComponent: 8,
                                    bytesPerRow: bytesPerRow,
                                    space: colorSpace, bitmapInfo: bitmapInfo)
        else { return nil }

        origCtx.draw(origCG, in: CGRect(x: 0, y: 0, width: width, height: height))
        filtCtx.draw(filtCG, in: CGRect(x: 0, y: 0, width: width, height: height))

        // ── Compute per-pixel delta → heat colour ─────────────────────────
        let pixelCount = width * height
        for i in 0 ..< pixelCount {
            let off = i * bpp

            let dr = abs(Int(origPixels[off    ]) - Int(filtPixels[off    ]))
            let dg = abs(Int(origPixels[off + 1]) - Int(filtPixels[off + 1]))
            let db = abs(Int(origPixels[off + 2]) - Int(filtPixels[off + 2]))

            // Average channel delta, normalised to [0, 1].
            let raw = Float(dr + dg + db) / (3.0 * 255.0)

            // Amplify so subtle differences become visible in the overlay.
            let intensity = min(1.0, raw * 6.0)

            let (r, g, b) = heatColor(intensity)
            heatPixels[off    ] = r
            heatPixels[off + 1] = g
            heatPixels[off + 2] = b
            heatPixels[off + 3] = 190   // ~75 % opacity overlay
        }

        // ── Build output UIImage ──────────────────────────────────────────
        guard
            let heatCtx = CGContext(data: &heatPixels, width: width,
                                    height: height, bitsPerComponent: 8,
                                    bytesPerRow: bytesPerRow,
                                    space: colorSpace, bitmapInfo: bitmapInfo),
            let heatCGImage = heatCtx.makeImage()
        else { return nil }

        return UIImage(cgImage: heatCGImage)
    }

    // ── Private helper ────────────────────────────────────────────────────

    /// Maps a normalised intensity [0, 1] to an RGB heat colour.
    private static func heatColor(_ t: Float) -> (UInt8, UInt8, UInt8) {
        let r: Float
        let g: Float
        let b: Float

        switch t {
        case ..<0.25:
            let s = t / 0.25
            (r, g, b) = (0, s, 1)                   // blue → cyan
        case 0.25 ..< 0.5:
            let s = (t - 0.25) / 0.25
            (r, g, b) = (0, 1, 1 - s)               // cyan → green
        case 0.5 ..< 0.75:
            let s = (t - 0.5) / 0.25
            (r, g, b) = (s, 1, 0)                   // green → yellow
        default:
            let s = min((t - 0.75) / 0.25, 1)
            (r, g, b) = (1, 1 - s, 0)               // yellow → red
        }

        return (UInt8(r * 255), UInt8(g * 255), UInt8(b * 255))
    }
}
