<div align="center">

# GPUComputeBench

**A hands-on iOS benchmark that puts CPU, Accelerate, and Metal GPU head-to-head on image blur.**

[![Swift](https://img.shields.io/badge/Swift-5.9+-FA7343?logo=swift&logoColor=white)](https://swift.org)
[![iOS](https://img.shields.io/badge/iOS-17.0+-000000?logo=apple&logoColor=white)](https://developer.apple.com/ios/)
[![Metal](https://img.shields.io/badge/Metal-GPU_Compute-A2845E?logo=apple&logoColor=white)](https://developer.apple.com/metal/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Xcode](https://img.shields.io/badge/Xcode-15.0+-1575F9?logo=xcode&logoColor=white)](https://developer.apple.com/xcode/)
[![Platform](https://img.shields.io/badge/Platform-iPhone_%7C_iPad-lightgrey?logo=apple)](https://developer.apple.com)

</div>

---

## Demo

GPUComputeBench compares CPU, Accelerate, and Metal GPU performance when applying an image blur filter — showing in real time how parallel GPU workloads can outperform even optimised CPU code by orders of magnitude.

<div align="center">

<img src="assets/demo.gif" width="320" alt="GPUComputeBench demo — launch, filter, chart"/>

*App launch → CPU filter → Accelerate → Metal GPU → performance chart*

</div>

Pick a photo (or use the built-in 4K synthetic image), tap a filter button, and instantly see execution time, a live bar chart, and speedup badges comparing every method against the CPU baseline. Toggle **GPU Heatmap** for a false-colour overlay of per-pixel blur intensity, or run the **Stress Benchmark** for avg / min / max statistics across dozens of iterations.

> **Note:** The demo above is a representative mock-up. Replace `assets/demo.gif` with a screen recording exported from your device or the iOS Simulator for a live capture.

---

## Screenshots

<div align="center">

| CPU Filter | Accelerate Filter | Metal GPU + Heatmap | Performance Chart |
|:---:|:---:|:---:|:---:|
| <img src="assets/cpu.png" width="160" alt="CPU filter result"/> | <img src="assets/accelerate.png" width="160" alt="Accelerate filter result"/> | <img src="assets/metal.png" width="160" alt="Metal GPU with heatmap"/> | <img src="assets/chart.png" width="160" alt="In-app bar chart"/> |
| Separable parallel blur · Swift + `SIMD4<Float>` + `concurrentPerform` | `vImageBoxConvolve_ARGB8888` · NEON SIMD assembly | Metal compute shader + false-colour GPU heatmap overlay | Swift Charts bar chart with speedup badges |

> Screenshots above are representative mock-ups generated from actual benchmark data. Replace with real device captures once the app is running.

</div>

---

## Benchmark Comparison

<div align="center">

<img src="assets/benchmark-chart.png" width="780" alt="Benchmark chart: CPU vs Accelerate vs Metal GPU at 800×600 and 4K"/>

</div>

> GPU kernel time only — texture upload, warm-up, and CPU readback are excluded so all three methods are compared on equal footing.

| Method | Typical Time (800×600) | Typical Time (4K 3840×2160) | vs CPU |
|:---|:---:|:---:|:---:|
| CPU (separable + parallel) | ~80–200 ms | ~2–6 s | 1× |
| Accelerate (vImage) | ~5–20 ms | ~50–150 ms | ~10–15× |
| Metal GPU (naive kernel) | ~1–5 ms | ~10–30 ms | ~40–80× |
| Metal GPU (optimized kernel) | ~0.5–3 ms | ~5–20 ms | ~60–120× |

**Why is GPU compute so much faster for blur?**

A blur filter is an [embarrassingly parallel](https://en.wikipedia.org/wiki/Embarrassingly_parallel) workload — every output pixel is computed independently from its neighbours. An Apple GPU dispatches thousands of shader threads simultaneously, each computing one output pixel. The CPU, even with multi-core `concurrentPerform` and SIMD vector lanes, is bottlenecked by memory bandwidth at large resolutions.

The **Metal optimized kernel** goes further: threads in each 16×16 threadgroup cooperatively load a shared memory tile (on-chip SRAM, ~32 KB) before computing, eliminating redundant global texture reads by up to (2r+1)² for interior pixels.

---

## Performance Chart

The app visualises execution time differences using an animated **Swift Charts** bar chart rendered directly in the UI after each benchmark run. Each bar is colour-coded by method — red (CPU), blue (Accelerate), green (Metal GPU) — and annotated with its exact millisecond value.

<div align="center">

<img src="assets/chart.png" width="320" alt="In-app performance chart and speedup badges"/>

</div>

After running at least two methods, **speedup badges** appear showing the calculated ×CPU ratio — e.g. "Accelerate 11.7× faster" and "Metal GPU 56.0× faster".

---

## Features

- **Photo picker** — load any image from your library via `PhotosPicker`
- **Three blur implementations** — CPU (separable parallel), Accelerate (vImage), Metal GPU compute
- **Metal Optimization Mode** — A/B comparison between a naive GPU kernel and an optimized threadgroup shared-memory kernel
- **4K benchmark mode** — generates a synthetic 3840×2160 gradient image for heavy workloads
- **Accurate timing** — GPU kernel measured in isolation; texture upload, warm-up, and readback phases excluded
- **Stress test** — multi-iteration runs (×5 CPU, ×50 GPU) with avg / min / max statistics
- **Swift Charts bar chart** — animated, colour-coded, annotated with exact ms values
- **Speedup badges** — live Accelerate×CPU and Metal×CPU ratio display
- **GPU heatmap overlay** — false-colour per-pixel delta (blue → cold, red → hot) blended over the filtered image
- **Live FPS badge** — real-time display refresh rate via `CADisplayLink`, colour-coded green / orange / red
- **SwiftUI interface** — fully reactive, `@MainActor`-safe state machine

---

## Benchmark Methods

### CPU — Separable Parallel Blur

A two-pass separable box blur implemented in Swift. Rather than a naive O(N·k²) 2D loop, the filter applies an independent horizontal pass followed by a vertical pass, reducing arithmetic to O(N·k). Both passes use `DispatchQueue.concurrentPerform` to distribute rows across all CPU cores, and `SIMD4<Float>` to accumulate all four RGBA channels in a single vector instruction.

### Accelerate — vImage Box Convolve

Uses Apple's `vImageBoxConvolve_ARGB8888` from the Accelerate framework. The hot path runs in hand-tuned NEON SIMD assembly, applies a sliding-window O(N) algorithm, and can spread work across P-cores and E-cores via Grand Central Dispatch. No Swift overhead in the critical path.

### Metal GPU — Compute Shader

Two Metal compute kernels in [`BlurKernel.metal`](GPU%20Compute%20Benchmark/BlurKernel.metal) for A/B comparison:

| Kernel | Strategy |
|:---|:---|
| `blurKernel` (naive) | Each thread reads all (2r+1)² neighbours directly from the global texture. Threadgroup size is tuned to `pipeline.threadExecutionWidth` to fill GPU warps efficiently. |
| `optimizedBlurKernel` | Threads in a 16×16 group cooperatively load a `(16 + 2×radius)²` halo tile into on-chip threadgroup memory (SRAM, ~32 KB). All blur reads then come from fast local memory, cutting redundant global texture traffic by up to (2r+1)². |

Metal timing is split into four phases — **only phase 3 is measured**:

```
Phase 1 — makeTexture(from:)    CPU pixel upload      ✗ not timed
Phase 2 — warmUp(...)           3× GPU warm-up passes ✗ not timed
Phase 3 — runKernel(...)        GPU compute kernel    ✓ TIMED
Phase 4 — makeImage(from:)      CPU pixel readback    ✗ not timed
```

---

## Project Structure

```
GPUComputeBench/
│
├── GPU Compute Benchmark/
│   │
│   ├── GPU_Compute_BenchmarkApp.swift   App entry point (@main)
│   │
│   ├── View
│   │   └── ContentView.swift            Root SwiftUI view — image preview,
│   │                                    performance table, bar chart,
│   │                                    speedup badges, stress results,
│   │                                    settings panel, filter buttons,
│   │                                    FPS badge, photo picker
│   │
│   ├── ViewModel
│   │   └── ImageFilterViewModel.swift   @MainActor state machine;
│   │                                    BenchmarkResult + StressTestResult models;
│   │                                    4K synthetic image generator
│   │
│   ├── CPU
│   │   └── ImageFilterCPU.swift         Separable parallel blur
│   │                                    (SIMD4<Float> + concurrentPerform)
│   │
│   ├── Accelerate
│   │   └── ImageFilterAccelerate.swift  vImageBoxConvolve_ARGB8888
│   │
│   ├── Metal
│   │   ├── ImageFilterMetal.swift       MTLDevice / pipeline singleton;
│   │   │                                makeTexture · warmUp · runKernel
│   │   │                                · makeImage (split API for timing)
│   │   └── BlurKernel.metal             blurKernel (naive) +
│   │                                    optimizedBlurKernel (threadgroup SRAM)
│   │
│   └── Utilities
│       ├── BenchmarkRunner.swift        Stress-test loop; avg / min / max
│       ├── HeatmapRenderer.swift        Per-pixel Δ → false-colour overlay
│       └── FPSMonitor.swift             CADisplayLink FPS counter
│
└── GPU Compute Benchmark.xcodeproj
```

---

## Technologies Used

| Technology | Role |
|:---|:---|
| **SwiftUI** | Declarative UI, reactive state binding via `@Published` / `@StateObject` |
| **Metal** | GPU compute pipeline, PSO management, texture upload / dispatch / readback |
| **Accelerate / vImage** | SIMD-optimized CPU image processing (`vImageBoxConvolve_ARGB8888`) |
| **Swift Charts** | Animated, annotated bar chart for per-method execution times |
| **PhotosUI** | `PhotosPicker` for image selection |
| **Core Graphics** | Raw pixel buffer encode / decode for CPU and Accelerate filters |
| **Combine / CADisplayLink** | Reactive FPS monitoring via `ObservableObject` |

---

## Requirements

| Requirement | Minimum |
|:---|:---:|
| iOS | 17.0+ |
| Xcode | 15.0+ |
| Swift | 5.9+ |
| Device | Any Metal-capable iPhone or iPad |

> **Real device strongly recommended.** The iOS Simulator does not emulate a GPU; Metal falls back to software rendering and timing results will not reflect actual hardware performance.

---

## How to Run

1. **Clone the repository**

   ```bash
   git clone https://github.com/your-username/GPUComputeBench.git
   cd GPUComputeBench
   ```

2. **Open in Xcode**

   ```bash
   open "GPU Compute Benchmark.xcodeproj"
   ```

3. **Select a real iOS device** as the run destination for accurate Metal timing.

4. **Build and run** — `⌘R`

5. **Pick an image** using the photo button (top-right of the navigation bar).

6. **Tap a filter button** — CPU Filter, Accelerate, or Metal GPU — to run the blur and record its execution time.

7. **Explore the advanced options:**

   | Toggle / Button | What it does |
   |:---|:---|
   | **4K Mode** | Generates a synthetic 3840×2160 image for heavy-load benchmarks |
   | **Show GPU Heatmap** | Overlays a false-colour intensity map after any filter run |
   | **Metal Optimization Mode** | Switches the Metal kernel from naive to threadgroup shared-memory |
   | **Run Stress Benchmark** | Runs CPU ×5 (×3 in 4K), Accelerate ×50, Metal ×50 and reports avg/min/max |

---

## Learning Goals

This project is designed to help iOS and Swift developers understand:

- **CPU vs GPU compute trade-offs** — when thread-level parallelism helps and where memory bandwidth is the bottleneck
- **Metal compute pipelines** — pipeline state objects, threadgroup sizing, command encoding, and `waitUntilCompleted` synchronisation
- **Threadgroup (shared) memory optimisation** — how on-chip SRAM eliminates redundant global texture reads
- **Accurate GPU benchmarking** — why separating upload, warm-up, kernel, and readback phases matters for fair measurement
- **Separable blur algorithm** — reducing O(N·k²) to O(N·k) with two independent 1D passes
- **Accelerate framework** — using Apple's SIMD-tuned vImage routines as a high-performance CPU baseline
- **SwiftUI + Metal integration** — bridging a reactive declarative UI with Metal's imperative GPU API

---

## Future Improvements

- [ ] Gaussian blur kernel (vs current box blur) for a fairer perceptual comparison
- [ ] Metal Performance Shaders (MPS) as a fourth benchmark method
- [ ] Sub-millisecond GPU timing via `MTLCommandBuffer` GPU timestamps
- [ ] Export benchmark results as a shareable CSV or image
- [ ] Multi-radius sweep — benchmark across radius values 1–20 automatically
- [ ] Side-by-side original vs filtered comparison view
- [ ] iPad multi-column layout

---

## Contributing

Contributions are welcome! If you have ideas for new benchmark methods, UI improvements, or accuracy enhancements, feel free to open an issue or submit a pull request.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

Please keep pull requests focused on a single change and include a brief description of the motivation.

---

## License

This project is released under the [MIT License](LICENSE).

```
MIT License

Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

<div align="center">

Built with SwiftUI · Metal · Accelerate &nbsp;|&nbsp; Running on Apple Silicon

</div>
