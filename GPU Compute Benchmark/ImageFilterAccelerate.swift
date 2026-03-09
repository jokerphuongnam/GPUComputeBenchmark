// ImageFilterAccelerate.swift
// GPU Compute Benchmark
//
// ACCELERATE APPROACH — vImage Box Convolve
//
// Apple's Accelerate framework exposes hand-tuned SIMD routines that
// process multiple pixels simultaneously using the CPU's vector units
// (NEON on ARM / AVX on x86). vImageBoxConvolve_ARGB8888 internally
// uses a sliding-window algorithm so each pixel is visited only once
// per pass — O(n) in the kernel radius — and it can exploit all
// available CPU cores via Grand Central Dispatch.
//
// WHY IS THIS FASTER THAN THE CPU LOOP?
//   • SIMD lanes: processes 8–16 bytes per instruction.
//   • Optimised memory access pattern (horizontal then vertical pass).
//   • Multi-core: Accelerate can spread work across P-cores / E-cores.
//   • No Swift overhead: the hot path is compiled native C/assembly.

import UIKit
import Accelerate

enum ImageFilterAccelerate {

    /// Applies a box blur using vImage (Accelerate framework).
    /// - Parameters:
    ///   - image: Source UIImage.
    ///   - radius: Half-width of the blur kernel (kernel = 2*radius+1).
    /// - Returns: Blurred UIImage, or the original on failure.
    static func applyBlur(image: UIImage, radius: Int = 5) -> UIImage {
        guard let cgImage = image.cgImage else { return image }

        let width        = cgImage.width
        let height       = cgImage.height
        let bytesPerRow  = width * 4
        let colorSpace   = CGColorSpaceCreateDeviceRGB()

        // vImage works with BGRA (little-endian ARGB) buffers.
        let bitmapInfo   = CGBitmapInfo(rawValue:
            CGImageAlphaInfo.premultipliedFirst.rawValue |
            CGBitmapInfo.byteOrder32Little.rawValue
        )

        // ── Allocate source & destination pixel buffers ──────────────────
        guard
            let srcData = calloc(height, bytesPerRow),
            let dstData = calloc(height, bytesPerRow)
        else { return image }

        defer {
            free(srcData)
            free(dstData)
        }

        // Draw image into srcData.
        guard let ctx = CGContext(
            data: srcData,
            width: width, height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else { return image }

        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        // ── Set up vImage_Buffer descriptors ─────────────────────────────
        var srcBuf = vImage_Buffer(
            data: srcData,
            height: vImagePixelCount(height),
            width:  vImagePixelCount(width),
            rowBytes: bytesPerRow
        )
        var dstBuf = vImage_Buffer(
            data: dstData,
            height: vImagePixelCount(height),
            width:  vImagePixelCount(width),
            rowBytes: bytesPerRow
        )

        // Kernel size must be odd.
        let kernelSize = UInt32(radius * 2 + 1)

        // ── Run the box convolve ─────────────────────────────────────────
        // kvImageEdgeExtend replicates border pixels instead of leaving
        // a dark halo — matches the CPU implementation's clamp behaviour.
        let err = vImageBoxConvolve_ARGB8888(
            &srcBuf, &dstBuf,
            nil,            // temporary buffer (nil = let vImage allocate)
            0, 0,           // srcOffsetToROI_X/Y
            kernelSize, kernelSize,
            nil,            // background colour (unused with edge extend)
            vImage_Flags(kvImageEdgeExtend)
        )
        guard err == kvImageNoError else { return image }

        // ── Reconstruct UIImage ──────────────────────────────────────────
        guard let outCtx = CGContext(
            data: dstData,
            width: width, height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ), let outCGImage = outCtx.makeImage()
        else { return image }

        return UIImage(cgImage: outCGImage,
                       scale: image.scale,
                       orientation: image.imageOrientation)
    }
}
