// BenchmarkRunner.swift
// GPU Compute Benchmark
//
// Stress-test infrastructure: runs a filter N times and collects
// aggregate timing statistics (avg / min / max).
//
// ACCURACY NOTES:
//   CPU / Accelerate — the entire `applyBlur` call is timed because those
//   are pure CPU operations with no conversion split.
//
//   Metal — texture conversion and warm-up are separated from the timed
//   region for accurate GPU-only measurements:
//     • makeTexture()        — CPU upload, done once, not timed
//     • warmUp()             — 3 GPU passes, not timed
//     • runKernel()          — *** timed loop starts here ***
//     • makeImage() (once)   — CPU readback, not timed
//
//   This ensures Metal's reported time is comparable to the kernel-only
//   time shown in the single-run benchmark.

import UIKit

// ── Result model ──────────────────────────────────────────────────────────────

struct StressTestResult {
    let method:     BenchmarkResult.Method
    let averageMS:  Double
    let minMS:      Double
    let maxMS:      Double
    let iterations: Int
}

// ── Runner ────────────────────────────────────────────────────────────────────

enum BenchmarkRunner {

    /// Suggested iteration counts — tuned so total wall time stays reasonable.
    ///   CPU  ×  5 @ ~150 ms → ~0.75 s  (4K: × 3 @ ~2 s → ~6 s)
    ///   Acc  × 50 @  ~20 ms → ~1.0  s
    ///   Metal× 50 @   ~3 ms → ~0.15 s
    static func iterationCount(for method: BenchmarkResult.Method,
                               is4K: Bool) -> Int {
        switch method {
        case .cpu:        return is4K ? 3 : 5
        case .accelerate: return 50
        case .metal:      return 50
        }
    }

    /// Runs the requested filter N times and returns aggregate stats.
    /// For Metal, conversion overhead and warm-up are excluded from timing.
    static func run(
        image:       UIImage,
        method:      BenchmarkResult.Method,
        iterations:  Int,
        metalFilter: ImageFilterMetal?,
        optimized:   Bool = false
    ) -> StressTestResult {
        switch method {
        case .cpu:
            return runCPU(image: image, iterations: iterations)
        case .accelerate:
            return runAccelerate(image: image, iterations: iterations)
        case .metal:
            return runMetal(image: image, metal: metalFilter,
                            optimized: optimized, iterations: iterations)
        }
    }

    // ── CPU ───────────────────────────────────────────────────────────────

    private static func runCPU(image: UIImage, iterations: Int) -> StressTestResult {
        var times = [Double]()
        times.reserveCapacity(iterations)
        for _ in 0 ..< iterations {
            autoreleasepool {
                let t = CFAbsoluteTimeGetCurrent()
                _ = ImageFilterCPU.applyBlur(image: image, radius: 5)
                times.append((CFAbsoluteTimeGetCurrent() - t) * 1_000)
            }
        }
        return aggregate(method: .cpu, times: times)
    }

    // ── Accelerate ────────────────────────────────────────────────────────

    private static func runAccelerate(image: UIImage, iterations: Int) -> StressTestResult {
        var times = [Double]()
        times.reserveCapacity(iterations)
        for _ in 0 ..< iterations {
            autoreleasepool {
                let t = CFAbsoluteTimeGetCurrent()
                _ = ImageFilterAccelerate.applyBlur(image: image, radius: 5)
                times.append((CFAbsoluteTimeGetCurrent() - t) * 1_000)
            }
        }
        return aggregate(method: .accelerate, times: times)
    }

    // ── Metal (texture pre-loaded, warm-up excluded) ──────────────────────

    private static func runMetal(image:     UIImage,
                                  metal:     ImageFilterMetal?,
                                  optimized: Bool,
                                  iterations: Int) -> StressTestResult {
        guard let metal else {
            // Metal unavailable — return zero stats.
            return StressTestResult(method: .metal, averageMS: 0,
                                    minMS: 0, maxMS: 0, iterations: 0)
        }

        // ── Pre-load texture once (NOT TIMED) ─────────────────────────────
        guard let inTex  = metal.makeTexture(from: image),
              let outTex = metal.makeOutputTexture(matching: inTex) else {
            return StressTestResult(method: .metal, averageMS: 0,
                                    minMS: 0, maxMS: 0, iterations: 0)
        }

        // ── Warm-up (NOT TIMED) ───────────────────────────────────────────
        // Stabilises GPU power state and fills Metal's internal pipeline
        // caches before we start measuring.
        metal.warmUp(input: inTex, output: outTex,
                     radius: 5, optimized: optimized, count: 3)

        // ── Timed loop — GPU kernel only ──────────────────────────────────
        var times = [Double]()
        times.reserveCapacity(iterations)
        for _ in 0 ..< iterations {
            let t = CFAbsoluteTimeGetCurrent()
            metal.runKernel(input: inTex, output: outTex,
                            radius: 5, optimized: optimized)
            times.append((CFAbsoluteTimeGetCurrent() - t) * 1_000)
        }

        return aggregate(method: .metal, times: times)
    }

    // ── Shared aggregation ────────────────────────────────────────────────

    private static func aggregate(method: BenchmarkResult.Method,
                                   times:  [Double]) -> StressTestResult {
        guard !times.isEmpty else {
            return StressTestResult(method: method, averageMS: 0,
                                    minMS: 0, maxMS: 0, iterations: 0)
        }
        let avg = times.reduce(0, +) / Double(times.count)
        return StressTestResult(method:    method,
                                averageMS: avg,
                                minMS:     times.min()!,
                                maxMS:     times.max()!,
                                iterations: times.count)
    }
}
