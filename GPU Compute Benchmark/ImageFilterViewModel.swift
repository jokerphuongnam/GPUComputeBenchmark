// ImageFilterViewModel.swift
// GPU Compute Benchmark
//
// Central state machine for the benchmark app.
// All @Published mutations happen on the MainActor so SwiftUI views
// always see consistent state without explicit DispatchQueue calls.
//
// BENCHMARKING ACCURACY:
//   Metal filter timing is split into three phases:
//     1. makeTexture(from:)   — CPU upload,   NOT timed
//     2. warmUp(...)          — GPU warm-up,  NOT timed
//     3. runKernel(...)       — GPU compute,  TIMED ← only this
//     4. makeImage(from:)     — CPU readback, NOT timed
//   This ensures the reported Metal time reflects only GPU work.
//
//   CPU and Accelerate filters are single-threaded CPU operations, so
//   measuring the entire function call is correct for those.

import SwiftUI
import PhotosUI
import Foundation
import Combine

// ── Benchmark result model ────────────────────────────────────────────────────

struct BenchmarkResult: Identifiable {
    enum Method: String, CaseIterable {
        case cpu        = "CPU Loop"
        case accelerate = "Accelerate"
        case metal      = "Metal GPU"
    }

    let id     = UUID()
    let method: Method
    var timeMS: Double
}

// ── ViewModel ─────────────────────────────────────────────────────────────────

@MainActor
final class ImageFilterViewModel: ObservableObject {

    // ── Core image state ──────────────────────────────────────────────────
    @Published var displayedImage: UIImage?
    @Published var heatmapImage:   UIImage?
    @Published var isProcessing    = false

    // ── Single-run benchmark results ──────────────────────────────────────
    @Published var results:           [BenchmarkResult.Method: Double] = [:]
    @Published var speedupAccelerate: Double? = nil
    @Published var speedupMetal:      Double? = nil

    // ── Stress-test state ─────────────────────────────────────────────────
    @Published var stressResults:  [BenchmarkResult.Method: StressTestResult] = [:]
    @Published var isStressTesting = false

    // ── Feature toggles ───────────────────────────────────────────────────
    @Published var use4KMode = false {
        didSet { refreshBenchmarkImage() }
    }
    @Published var showHeatmap = false {
        didSet { if !showHeatmap { heatmapImage = nil } }
    }
    @Published var metalOptimizationMode = false

    // ── FPS monitor ───────────────────────────────────────────────────────
    let fpsMonitor = FPSMonitor()

    // ── Convenience flags for the UI ──────────────────────────────────────
    var hasImage:         Bool { benchmarkImage != nil }
    var hasFilterResult:  Bool { !results.isEmpty }

    // ── Private state ─────────────────────────────────────────────────────
    private(set) var filteredImage: UIImage?   // last filter output (for heatmap)

    private var originalImage:  UIImage?       // user-selected, ≤800 px
    private var benchmarkImage: UIImage?       // what is actually filtered
    private var synthetic4K:    UIImage?       // cached 4K test image

    private let metalFilter = ImageFilterMetal.shared

    // ── Init ──────────────────────────────────────────────────────────────

    init() { fpsMonitor.start() }

    // ══════════════════════════════════════════════════════════════════════
    // MARK: - Image loading
    // ══════════════════════════════════════════════════════════════════════

    func load(item: PhotosPickerItem?) async {
        guard let item else { return }
        guard let data  = try? await item.loadTransferable(type: Data.self),
              let image = UIImage(data: data) else { return }

        let scaled     = image.normalised().scaledToFit(maxDimension: 800)
        originalImage  = scaled
        displayedImage = scaled
        filteredImage  = nil
        heatmapImage   = nil
        clearResults()
        refreshBenchmarkImage()
    }

    // ══════════════════════════════════════════════════════════════════════
    // MARK: - 4K synthetic image
    // ══════════════════════════════════════════════════════════════════════

    private func get4KImage() -> UIImage {
        if let cached = synthetic4K { return cached }

        // ⚠️  MUST use scale = 1.
        // UIGraphicsImageRenderer defaults to UIScreen.main.scale (2× or 3×).
        // Without this, a 3× device would produce an 11 520×6 480 pixel image —
        // far exceeding typical Metal texture limits and causing SIGABRT.
        let size = CGSize(width: 3840, height: 2160)
        let fmt  = UIGraphicsImageRendererFormat()
        fmt.scale = 1          // 1 pt == 1 px; pixel dimensions == CGSize dimensions
        let renderer = UIGraphicsImageRenderer(size: size, format: fmt)
        let img = renderer.image { ctx in
            let cg = ctx.cgContext
            let cs = CGColorSpaceCreateDeviceRGB()

            let stops: [CGFloat] = [0, 0.17, 0.33, 0.5, 0.67, 0.83, 1]
            let colors = stops.map {
                UIColor(hue: $0, saturation: 0.9, brightness: 1.0, alpha: 1).cgColor
            }
            if let gradient = CGGradient(colorsSpace: cs,
                                          colors: colors as CFArray,
                                          locations: stops) {
                cg.drawLinearGradient(gradient,
                                      start: .zero,
                                      end: CGPoint(x: size.width, y: size.height),
                                      options: [])
            }
            for i in 0 ..< 30 {
                let r  = CGFloat(180 + i * 15)
                let cx = CGFloat(i % 6) * (size.width / 5)
                let cy = CGFloat(i / 6) * (size.height / 5)
                cg.setFillColor(UIColor(hue: CGFloat(i) / 30,
                                        saturation: 0.7,
                                        brightness: 0.9,
                                        alpha: 0.35).cgColor)
                cg.fillEllipse(in: CGRect(x: cx - r, y: cy - r, width: r*2, height: r*2))
            }
        }
        synthetic4K = img
        return img
    }

    private func refreshBenchmarkImage() {
        if use4KMode {
            Task.detached(priority: .userInitiated) {
                let img = await self.get4KImage()
                await MainActor.run {
                    self.benchmarkImage = img
                    self.displayedImage = img
                    self.filteredImage  = nil
                    self.heatmapImage   = nil
                    self.clearResults()
                }
            }
        } else {
            benchmarkImage = originalImage
            if filteredImage == nil { displayedImage = originalImage }
        }
    }

    // ══════════════════════════════════════════════════════════════════════
    // MARK: - Single-run filters
    // ══════════════════════════════════════════════════════════════════════

    func runCPUFilter() {
        guard let src = benchmarkImage, !isProcessing else { return }
        isProcessing = true
        let heat      = showHeatmap
        let origSnap  = originalImage ?? src

        Task.detached(priority: .userInitiated) {
            // CPU loop — entire function call is the correct thing to time.
            let start  = CFAbsoluteTimeGetCurrent()
            let result = ImageFilterCPU.applyBlur(image: src, radius: 5)
            let ms     = (CFAbsoluteTimeGetCurrent() - start) * 1_000

            let heatImg = heat ? HeatmapRenderer.render(original: origSnap, filtered: result) : nil

            await MainActor.run {
                self.displayedImage = result
                self.filteredImage  = result
                self.heatmapImage   = heatImg
                self.results[.cpu]  = ms
                self.recalcSpeedups()
                self.isProcessing   = false
            }
        }
    }

    func runAccelerateFilter() {
        guard let src = benchmarkImage, !isProcessing else { return }
        isProcessing = true
        let heat      = showHeatmap
        let origSnap  = originalImage ?? src

        Task.detached(priority: .userInitiated) {
            // Accelerate — entire call (setup + vImage convolve) is timed.
            let start  = CFAbsoluteTimeGetCurrent()
            let result = ImageFilterAccelerate.applyBlur(image: src, radius: 5)
            let ms     = (CFAbsoluteTimeGetCurrent() - start) * 1_000

            let heatImg = heat ? HeatmapRenderer.render(original: origSnap, filtered: result) : nil

            await MainActor.run {
                self.displayedImage       = result
                self.filteredImage        = result
                self.heatmapImage         = heatImg
                self.results[.accelerate] = ms
                self.recalcSpeedups()
                self.isProcessing         = false
            }
        }
    }

    func runMetalFilter() {
        guard let src = benchmarkImage, !isProcessing else { return }
        guard let metal = metalFilter else {
            print("[ViewModel] Metal not available."); return
        }
        isProcessing = true
        let optimized = metalOptimizationMode
        let heat      = showHeatmap
        let origSnap  = originalImage ?? src

        Task.detached(priority: .userInitiated) {
            // ── Phase 1: Upload image to GPU texture (NOT TIMED) ────────────
            guard let inTex  = metal.makeTexture(from: src),
                  let outTex = metal.makeOutputTexture(matching: inTex) else {
                await MainActor.run { self.isProcessing = false }
                return
            }

            // ── Phase 2: GPU warm-up — 3 passes to stabilise pipeline (NOT TIMED) ──
            // Eliminates first-dispatch JIT latency and GPU power-state ramp-up.
            metal.warmUp(input: inTex, output: outTex, radius: 5, optimized: optimized)

            // ── Phase 3: Timed GPU kernel execution ─────────────────────────
            let start = CFAbsoluteTimeGetCurrent()
            metal.runKernel(input: inTex, output: outTex, radius: 5, optimized: optimized)
            let ms = (CFAbsoluteTimeGetCurrent() - start) * 1_000
            // waitUntilCompleted inside runKernel guarantees GPU is done before we stop the clock.

            // ── Phase 4: Readback texture → UIImage for display (NOT TIMED) ─
            let result = metal.makeImage(from: outTex,
                                          scale: src.scale,
                                          orientation: src.imageOrientation) ?? src

            let heatImg = heat ? HeatmapRenderer.render(original: origSnap, filtered: result) : nil

            await MainActor.run {
                self.displayedImage  = result
                self.filteredImage   = result
                self.heatmapImage    = heatImg
                self.results[.metal] = ms
                self.recalcSpeedups()
                self.isProcessing    = false
            }
        }
    }

    func reset() {
        guard !isProcessing, !isStressTesting else { return }
        displayedImage = use4KMode ? synthetic4K : originalImage
        filteredImage  = nil
        heatmapImage   = nil
    }

    // ══════════════════════════════════════════════════════════════════════
    // MARK: - Stress test (multi-run)
    // ══════════════════════════════════════════════════════════════════════

    func runStressTest() {
        guard let src = benchmarkImage,
              !isProcessing, !isStressTesting else { return }

        isStressTesting = true
        stressResults   = [:]

        let is4K      = use4KMode
        let optimized = metalOptimizationMode
        let metal     = metalFilter

        Task.detached(priority: .userInitiated) {
            for method in BenchmarkResult.Method.allCases {
                let n    = BenchmarkRunner.iterationCount(for: method, is4K: is4K)
                let stat = BenchmarkRunner.run(
                    image:       src,
                    method:      method,
                    iterations:  n,
                    metalFilter: metal,
                    optimized:   optimized
                )
                await MainActor.run { self.stressResults[method] = stat }
            }
            await MainActor.run { self.isStressTesting = false }
        }
    }

    // ══════════════════════════════════════════════════════════════════════
    // MARK: - Helpers
    // ══════════════════════════════════════════════════════════════════════

    private func clearResults() {
        results           = [:]
        speedupAccelerate = nil
        speedupMetal      = nil
        stressResults     = [:]
    }

    private func recalcSpeedups() {
        guard let cpuMS = results[.cpu], cpuMS > 0 else {
            speedupAccelerate = nil; speedupMetal = nil; return
        }
        if let acc   = results[.accelerate], acc   > 0 { speedupAccelerate = cpuMS / acc   }
        if let metal = results[.metal],      metal > 0 { speedupMetal      = cpuMS / metal }
    }
}

// ── UIImage utilities ─────────────────────────────────────────────────────────

extension UIImage {

    // MARK: - Pixel-safe renderer format
    //
    // ⚠️  Always use scale = 1 for any rendering that feeds Metal.
    //
    // UIGraphicsImageRenderer defaults to UIScreen.main.scale (2× or 3×).
    // Without an explicit scale = 1:
    //   • A 3 840×2 160-pt canvas on a 3× device → 11 520×6 480 pixels
    //   • Metal SIGABRT: texture exceeds device size limit / allocation fails
    //   • A "800 pt" image → 2 400 px texture (3× bigger than intended)
    //
    // Setting scale = 1 means 1 point == 1 pixel, so dimensions stay exact.
    private static let pixelRendererFormat: UIGraphicsImageRendererFormat = {
        let f = UIGraphicsImageRendererFormat()
        f.scale = 1
        return f
    }()

    /// Returns a copy with `.up` orientation (corrects EXIF rotation).
    /// Renders at the image's true pixel dimensions to avoid scale inflation.
    func normalised() -> UIImage {
        guard imageOrientation != .up else { return self }
        // Use pixel dimensions (not point dimensions × screen scale).
        let pw = CGFloat(cgImage?.width  ?? Int(size.width  * scale))
        let ph = CGFloat(cgImage?.height ?? Int(size.height * scale))
        let r  = UIGraphicsImageRenderer(size: CGSize(width: pw, height: ph),
                                          format: UIImage.pixelRendererFormat)
        return r.image { _ in draw(in: CGRect(x: 0, y: 0, width: pw, height: ph)) }
    }

    /// Scales so the longest side ≤ `maxDimension` pixels, preserving aspect ratio.
    /// Output image has scale = 1 so its `.size` equals its pixel dimensions.
    func scaledToFit(maxDimension: CGFloat) -> UIImage {
        // Operate in pixel space — cgImage.width/height are always pixel counts.
        let pw      = CGFloat(cgImage?.width  ?? Int(size.width  * scale))
        let ph      = CGFloat(cgImage?.height ?? Int(size.height * scale))
        let longest = max(pw, ph)
        guard longest > maxDimension else { return self }
        let s  = maxDimension / longest
        let nw = (pw * s).rounded()
        let nh = (ph * s).rounded()
        let r  = UIGraphicsImageRenderer(size: CGSize(width: nw, height: nh),
                                          format: UIImage.pixelRendererFormat)
        return r.image { _ in draw(in: CGRect(x: 0, y: 0, width: nw, height: nh)) }
    }
}
