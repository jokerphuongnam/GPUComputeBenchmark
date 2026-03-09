// ImageFilterMetal.swift
// GPU Compute Benchmark
//
// METAL GPU — OPTIMIZED PIPELINE
//
// KEY OPTIMIZATIONS applied here:
//
// 1. TEXTURE CONVERSION EXCLUDED FROM TIMING
//    UIImage → MTLTexture (and the reverse) are CPU operations.
//    They can cost 2–10 ms on large images and have nothing to do with
//    GPU computation speed.  The public API now separates these steps so
//    callers can time only the GPU kernel execution.
//
// 2. WARM-UP PASSES
//    The first GPU dispatch triggers PSO compilation and power-state
//    ramp-up.  Running the kernel 3 times before the timed measurement
//    eliminates that cold-start overhead, giving stable readings.
//
// 3. OPTIMAL THREADGROUP SIZE
//    Instead of a hard-coded 16×16, the naive kernel uses
//    pipeline.threadExecutionWidth (the GPU's native SIMD lane width,
//    typically 32 on Apple Silicon) to fill warps efficiently.
//
// 4. THREADGROUP SHARED MEMORY (optimized kernel)
//    The optimizedBlurKernel in BlurKernel.metal loads a 26×26 pixel
//    halo tile into on-chip SRAM before computing the blur.  Neighbours
//    are then read from fast local memory, not the global texture cache,
//    reducing redundant global reads by ~(2r+1)²× for interior pixels.
//
// 5. SINGLE DEVICE / QUEUE / PIPELINE
//    All Metal objects are created once in the private initialiser and
//    reused for every call.  Creating an MTLDevice or pipeline state is
//    expensive (100+ ms); reuse is essentially free.

import UIKit
import Metal

final class ImageFilterMetal {

    // ── Shared singleton ─────────────────────────────────────────────────
    static let shared: ImageFilterMetal? = ImageFilterMetal()

    // ── Metal objects (created once) ─────────────────────────────────────
    let device:                    MTLDevice
    private let commandQueue:      MTLCommandQueue
    private let pipelineNaive:     MTLComputePipelineState
    private let pipelineOptimized: MTLComputePipelineState

    // ── Threadgroup configuration (computed once from pipeline metadata) ──
    //
    // Naive kernel: use the pipeline's preferred execution width so GPU
    // warps are fully occupied.  threadExecutionWidth is the SIMD lane
    // count — dispatching multiples of it avoids idle lanes.
    private let tgNaive:     MTLSize

    // Optimized kernel: must match OPT_TILE = 16 defined in the shader.
    // Changing this without updating the shader causes out-of-bounds tile access.
    private static let tgOptimized = MTLSize(width: 16, height: 16, depth: 1)

    // Threadgroup memory required by the optimized kernel.
    // OPT_HALO = OPT_TILE(16) + 2*OPT_RADIUS(5) = 26
    // Size = 26 × 26 × sizeof(float4) = 676 × 16 = 10 816 bytes
    private static let optTGMemory = 26 * 26 * MemoryLayout<Float>.size * 4

    // ── One-time initialisation ──────────────────────────────────────────
    private init?() {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            print("[Metal] No GPU found.")
            return nil
        }
        guard let queue = dev.makeCommandQueue() else {
            print("[Metal] Command queue creation failed.")
            return nil
        }
        guard let lib = dev.makeDefaultLibrary() else {
            print("[Metal] Default library not found — add BlurKernel.metal to target.")
            return nil
        }
        do {
            guard let naiveFn = lib.makeFunction(name: "blurKernel"),
                  let optFn   = lib.makeFunction(name: "optimizedBlurKernel") else {
                print("[Metal] Kernel functions not found.")
                return nil
            }
            let naive = try dev.makeComputePipelineState(function: naiveFn)
            let opt   = try dev.makeComputePipelineState(function: optFn)

            // Compute the optimal threadgroup size for the naive kernel.
            // threadExecutionWidth = SIMD lane width (typically 32 on Apple GPU).
            // maxTotalThreadsPerThreadgroup = max threads a group can hold (≤ 1024).
            let tew    = naive.threadExecutionWidth            // 32
            let maxTPT = naive.maxTotalThreadsPerThreadgroup   // 1024
            let tgW    = tew
            let tgH    = min(maxTPT / tew, tew)               // keep square-ish

            self.device            = dev
            self.commandQueue      = queue
            self.pipelineNaive     = naive
            self.pipelineOptimized = opt
            self.tgNaive           = MTLSize(width: tgW, height: tgH, depth: 1)
        } catch {
            print("[Metal] Pipeline creation failed: \(error)")
            return nil
        }
    }

    // ══════════════════════════════════════════════════════════════════════
    // MARK: - Low-level texture API (for accurate benchmarking)
    // ══════════════════════════════════════════════════════════════════════

    /// Converts a UIImage into a GPU-readable MTLTexture.
    /// This is a CPU operation — exclude it from benchmark timing.
    func makeTexture(from image: UIImage) -> MTLTexture? {
        guard let cgImage = image.cgImage else {
            print("[Metal] makeTexture: UIImage has no CGImage backing.")
            return nil
        }

        let width  = cgImage.width
        let height = cgImage.height

        // ── Dimension guards ─────────────────────────────────────────────
        // Zero dimensions cause Metal to throw SIGABRT immediately.
        // Oversized images (e.g., 4K on 3× screen without scale=1 → 11 520 px)
        // exceed device limits and also cause SIGABRT.
        guard width > 0 else {
            print("[Metal] makeTexture: width is 0 — check UIImage scale/rendering.")
            return nil
        }
        guard height > 0 else {
            print("[Metal] makeTexture: height is 0 — check UIImage scale/rendering.")
            return nil
        }
        // All Metal-capable iOS devices support up to 16 384 px per side.
        let maxTexDim = 16_384
        guard width <= maxTexDim, height <= maxTexDim else {
            print("[Metal] makeTexture: dimensions \(width)×\(height) exceed Metal limit (\(maxTexDim)). " +
                  "Ensure UIGraphicsImageRenderer uses scale=1 in get4KImage/normalised/scaledToFit.")
            return nil
        }

        // ── Upload pixel data ─────────────────────────────────────────────
        let bytesPerRow = width * 4   // RGBA8: 4 bytes per pixel, no extra padding needed
        assert(bytesPerRow >= width * 4, "bytesPerRow calculation error")

        var pixels = [UInt8](repeating: 0, count: height * bytesPerRow)
        guard let ctx = CGContext(
            data:             &pixels,
            width:            width,
            height:           height,
            bitsPerComponent: 8,
            bytesPerRow:      bytesPerRow,
            space:            CGColorSpaceCreateDeviceRGB(),
            bitmapInfo:       CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            print("[Metal] makeTexture: CGContext creation failed for \(width)×\(height).")
            return nil
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        // ── Build texture descriptor ──────────────────────────────────────
        // Use MTLTextureDescriptor() directly (not the factory convenience) so
        // every property is set explicitly — no hidden defaults to worry about.
        let desc = MTLTextureDescriptor()
        desc.textureType      = .type2D
        desc.pixelFormat      = .rgba8Unorm
        desc.width            = width
        desc.height           = height
        desc.mipmapLevelCount = 1
        // .shaderRead  — kernel reads neighbours from this texture.
        // .shaderWrite — kept here so the same descriptor works for output textures
        //                and to satisfy Metal validation on devices that require it.
        desc.usage            = [.shaderRead, .shaderWrite]
        // .shared — CPU-accessible; REQUIRED for texture.replace(region:).
        // .private would make replace() crash at runtime.
        desc.storageMode      = .shared

        guard let tex = device.makeTexture(descriptor: desc) else {
            print("[Metal] makeTexture: device.makeTexture returned nil for \(width)×\(height).")
            return nil
        }

        tex.replace(
            region:      MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0,
            withBytes:   pixels,
            bytesPerRow: bytesPerRow
        )
        return tex
    }

    /// Creates a blank output texture matching the dimensions of `input`.
    func makeOutputTexture(matching input: MTLTexture) -> MTLTexture? {
        guard input.width > 0, input.height > 0 else {
            print("[Metal] makeOutputTexture: input has zero dimensions.")
            return nil
        }
        let desc = MTLTextureDescriptor()
        desc.textureType      = .type2D
        desc.pixelFormat      = .rgba8Unorm
        desc.width            = input.width
        desc.height           = input.height
        desc.mipmapLevelCount = 1
        desc.usage            = [.shaderRead, .shaderWrite]
        desc.storageMode      = .shared   // required for getBytes() readback

        guard let tex = device.makeTexture(descriptor: desc) else {
            print("[Metal] makeOutputTexture: device.makeTexture returned nil.")
            return nil
        }
        return tex
    }

    /// Runs the blur compute kernel on pre-uploaded textures.
    /// *** Call this inside your timing window — nothing else. ***
    ///
    /// The function blocks until the GPU has finished (waitUntilCompleted),
    /// so the time measured around this call is true GPU execution time.
    func runKernel(input:     MTLTexture,
                   output:    MTLTexture,
                   radius:    Int  = 5,
                   optimized: Bool = false) {
        guard
            let cmdBuf  = commandQueue.makeCommandBuffer(),
            let encoder = cmdBuf.makeComputeCommandEncoder()
        else { return }

        let pipeline = optimized ? pipelineOptimized : pipelineNaive
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(input,  index: 0)
        encoder.setTexture(output, index: 1)

        var r = Int32(radius)
        encoder.setBytes(&r, length: MemoryLayout<Int32>.size, index: 0)

        if optimized {
            // Provide the on-chip tile buffer the optimized kernel writes into.
            encoder.setThreadgroupMemoryLength(Self.optTGMemory, index: 0)
        }

        let tg = optimized ? Self.tgOptimized : tgNaive
        let gridCount = MTLSize(
            width:  (input.width  + tg.width  - 1) / tg.width,
            height: (input.height + tg.height - 1) / tg.height,
            depth:  1
        )
        encoder.dispatchThreadgroups(gridCount, threadsPerThreadgroup: tg)
        encoder.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()   // blocks until GPU is done — correct for timing
    }

    /// Runs `count` warm-up passes to stabilise GPU power state and fill
    /// pipeline caches before the timed measurement begins.
    /// Warm-up time is NOT included in benchmark results.
    func warmUp(input:     MTLTexture,
                output:    MTLTexture,
                radius:    Int  = 5,
                optimized: Bool = false,
                count:     Int  = 3) {
        for _ in 0 ..< count {
            runKernel(input: input, output: output, radius: radius, optimized: optimized)
        }
    }

    /// Reads pixel data back from an MTLTexture and wraps it in a UIImage.
    /// This is a CPU operation — exclude it from benchmark timing.
    func makeImage(from texture: MTLTexture,
                   scale:       CGFloat                = 1,
                   orientation: UIImage.Orientation    = .up) -> UIImage? {
        let width       = texture.width
        let height      = texture.height
        let bytesPerRow = width * 4

        var pixels = [UInt8](repeating: 0, count: height * bytesPerRow)
        texture.getBytes(&pixels, bytesPerRow: bytesPerRow,
                         from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)

        guard
            let ctx = CGContext(
                data: &pixels, width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: bytesPerRow,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
            let cg = ctx.makeImage()
        else { return nil }

        return UIImage(cgImage: cg, scale: scale, orientation: orientation)
    }

    // ══════════════════════════════════════════════════════════════════════
    // MARK: - High-level convenience (includes conversion — for display only)
    // ══════════════════════════════════════════════════════════════════════

    /// All-in-one blur: conversion + kernel + readback.
    /// Timing this method includes CPU pixel-copy overhead.
    /// Use `makeTexture` + `runKernel` + `makeImage` for accurate benchmarks.
    func applyBlur(image: UIImage, radius: Int = 5, optimized: Bool = false) -> UIImage {
        guard
            let inTex  = makeTexture(from: image),
            let outTex = makeOutputTexture(matching: inTex)
        else { return image }
        runKernel(input: inTex, output: outTex, radius: radius, optimized: optimized)
        return makeImage(from: outTex,
                         scale: image.scale,
                         orientation: image.imageOrientation) ?? image
    }
}
