// FPSMonitor.swift
// GPU Compute Benchmark
//
// Measures display refresh rate using CADisplayLink.
//
// CADisplayLink fires a callback every time the screen is about to be
// redrawn — typically at 60 Hz, 90 Hz, or 120 Hz depending on the
// device's ProMotion display. By counting callbacks over a fixed
// interval we get an accurate picture of how many frames the GPU
// compositor is actually delivering to the display.
//
// This differs from GPU kernel throughput: the FPS counter measures
// the full render pipeline (Metal → Core Animation → display),
// while the benchmark timers measure only the compute kernel.

import Foundation
import QuartzCore
import Combine

final class FPSMonitor: ObservableObject {

    // ── Published state ───────────────────────────────────────────────────
    @Published private(set) var fps: Int = 0
    @Published private(set) var isRunning: Bool = false

    // ── Private tracking ──────────────────────────────────────────────────
    private var displayLink:    CADisplayLink?
    private var frameCount:     Int = 0
    private var lastTimestamp:  CFTimeInterval = 0

    // ── Lifecycle ─────────────────────────────────────────────────────────

    func start() {
        guard displayLink == nil else { return }
        frameCount    = 0
        lastTimestamp = 0
        let link = CADisplayLink(target: self, selector: #selector(tick(_:)))
        // .common mode ensures the link fires even while the user scrolls.
        link.add(to: .main, forMode: .common)
        displayLink = link
        isRunning   = true
    }

    func stop() {
        displayLink?.invalidate()
        displayLink   = nil
        frameCount    = 0
        lastTimestamp = 0
        isRunning     = false
    }

    // ── CADisplayLink callback (always called on the main thread) ─────────

    @objc private func tick(_ link: CADisplayLink) {
        // Skip the very first frame to establish a baseline timestamp.
        if lastTimestamp == 0 {
            lastTimestamp = link.timestamp
            return
        }

        frameCount += 1
        let elapsed = link.timestamp - lastTimestamp

        // Update the published value every ~0.4 s for a readable but
        // responsive counter (not jittering on every frame).
        if elapsed >= 0.4 {
            fps           = Int((Double(frameCount) / elapsed).rounded())
            frameCount    = 0
            lastTimestamp = link.timestamp
        }
    }

    deinit { displayLink?.invalidate() }
}
