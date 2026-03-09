// ContentView.swift
// GPU Compute Benchmark
//
// Full benchmark UI: image preview with heatmap overlay, FPS badge,
// benchmark table, Swift Charts bar chart, speedup badges,
// controls (toggles + stress test), and filter action buttons.

import SwiftUI
import PhotosUI
import Charts

// ── Method styling ────────────────────────────────────────────────────────────

extension BenchmarkResult.Method {
    var color: Color {
        switch self {
        case .cpu:        return .red
        case .accelerate: return .blue
        case .metal:      return .green
        }
    }
    var systemImage: String {
        switch self {
        case .cpu:        return "cpu"
        case .accelerate: return "bolt.fill"
        case .metal:      return "flame.fill"
        }
    }
}

// ── Root view ─────────────────────────────────────────────────────────────────

struct ContentView: View {

    @StateObject private var vm = ImageFilterViewModel()
    @State private var pickerItem: PhotosPickerItem?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 18) {
                    imageSection
                    performancePanel
                    if !vm.results.isEmpty  { chartSection }
                    if hasSpeedups          { speedupSection }
                    if !vm.stressResults.isEmpty { stressSection }
                    controlsSection
                    filterButtonsSection
                }
                .padding(.horizontal)
                .padding(.bottom, 24)
            }
            .navigationTitle("GPU Compute Bench")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarLeading)  { fpsBadgeView }
                ToolbarItem(placement: .navigationBarTrailing) { photoPickerButton }
            }
        }
        .onChange(of: pickerItem) { _, item in
            Task { await vm.load(item: item) }
        }
    }

    // ── MARK: Image preview ───────────────────────────────────────────────

    private var imageSection: some View {
        ZStack {
            // Background card
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color(.secondarySystemBackground))

            if let img = vm.displayedImage {
                // Filtered / original image
                Image(uiImage: img)
                    .resizable()
                    .scaledToFit()
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .transition(.opacity)

                // Heatmap overlay — blended on top when toggle is on
                if vm.showHeatmap, let heat = vm.heatmapImage {
                    Image(uiImage: heat)
                        .resizable()
                        .scaledToFit()
                        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                        .blendMode(.screen)
                        .transition(.opacity)
                        .overlay(alignment: .bottomLeading) {
                            Label("GPU Heatmap", systemImage: "waveform.path.ecg")
                                .font(.caption2.weight(.semibold))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(.ultraThinMaterial, in: Capsule())
                                .padding(10)
                        }
                }
            } else {
                // Empty state
                VStack(spacing: 10) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.system(size: 48))
                        .foregroundStyle(.quaternary)
                    Text(vm.use4KMode
                         ? "4K benchmark image will generate on first run"
                         : "Tap  to select a photo")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal)
                }
            }

            // Busy spinner
            if vm.isProcessing || vm.isStressTesting {
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .fill(.ultraThinMaterial)
                VStack(spacing: 8) {
                    ProgressView().controlSize(.large)
                    Text(vm.isStressTesting ? "Stress test running…" : "Processing…")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .frame(height: 260)
        .animation(.easeInOut(duration: 0.2), value: vm.displayedImage != nil)
        .animation(.easeInOut(duration: 0.2), value: vm.heatmapImage != nil)
        .animation(.easeInOut(duration: 0.2), value: vm.isProcessing)
    }

    // ── MARK: Performance panel (table) ───────────────────────────────────

    private var performancePanel: some View {
        Card {
            VStack(spacing: 0) {
                // Header
                HStack {
                    Text("Method")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text("Time (ms)")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color(.tertiarySystemBackground))

                Divider()

                ForEach(BenchmarkResult.Method.allCases, id: \.self) { method in
                    BenchmarkRow(method: method, timeMS: vm.results[method])
                    if method != BenchmarkResult.Method.allCases.last {
                        Divider().padding(.leading, 40)
                    }
                }
            }
        }
    }

    // ── MARK: Bar chart ───────────────────────────────────────────────────

    private var chartSection: some View {
        Card {
            VStack(alignment: .leading, spacing: 10) {
                Label("Performance Chart", systemImage: "chart.bar.fill")
                    .font(.headline)

                Chart {
                    ForEach(BenchmarkResult.Method.allCases, id: \.self) { method in
                        if let ms = vm.results[method] {
                            BarMark(
                                x: .value("Method", method.rawValue),
                                y: .value("ms", ms)
                            )
                            .foregroundStyle(method.color.gradient)
                            .cornerRadius(6)
                            .annotation(position: .top) {
                                Text(String(format: "%.1f", ms))
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                }
                .chartYAxisLabel("Execution time (ms)")
                .frame(height: 180)
                .animation(.spring(duration: 0.45), value: vm.results.count)
            }
        }
    }

    // ── MARK: Speedup badges ──────────────────────────────────────────────

    private var hasSpeedups: Bool {
        vm.speedupAccelerate != nil || vm.speedupMetal != nil
    }

    private var speedupSection: some View {
        Card {
            VStack(alignment: .leading, spacing: 10) {
                Label("Speedup vs CPU", systemImage: "gauge.with.needle")
                    .font(.headline)

                HStack(spacing: 12) {
                    if let s = vm.speedupAccelerate {
                        SpeedupBadge(label: "Accelerate", value: s, color: .blue)
                    }
                    if let s = vm.speedupMetal {
                        SpeedupBadge(label: "Metal GPU", value: s, color: .green)
                    }
                    Spacer()
                }
            }
        }
        .transition(.move(edge: .bottom).combined(with: .opacity))
        .animation(.spring(duration: 0.4), value: hasSpeedups)
    }

    // ── MARK: Stress test results ─────────────────────────────────────────

    private var stressSection: some View {
        Card {
            VStack(alignment: .leading, spacing: 10) {
                Label("Stress Test Results", systemImage: "repeat.circle.fill")
                    .font(.headline)

                ForEach(BenchmarkResult.Method.allCases, id: \.self) { method in
                    if let stat = vm.stressResults[method] {
                        StressRow(stat: stat)
                        if method != BenchmarkResult.Method.allCases.last {
                            Divider()
                        }
                    }
                }
            }
        }
        .transition(.move(edge: .bottom).combined(with: .opacity))
        .animation(.spring(duration: 0.4), value: vm.stressResults.count)
    }

    // ── MARK: Controls ────────────────────────────────────────────────────

    private var controlsSection: some View {
        Card {
            VStack(alignment: .leading, spacing: 14) {
                Label("Settings", systemImage: "slider.horizontal.3")
                    .font(.headline)

                Divider()

                // Feature 2 — 4K mode
                Toggle(isOn: $vm.use4KMode) {
                    HStack(spacing: 8) {
                        Image(systemName: "4k.tv.fill")
                            .foregroundStyle(.purple)
                            .frame(width: 24)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("4K Benchmark Image")
                                .font(.subheadline.weight(.medium))
                            Text("3840×2160 synthetic gradient")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .tint(.purple)
                .disabled(vm.isProcessing || vm.isStressTesting)

                Divider()

                // Feature 3 — Heatmap
                Toggle(isOn: $vm.showHeatmap) {
                    HStack(spacing: 8) {
                        Image(systemName: "thermometer.medium")
                            .foregroundStyle(.orange)
                            .frame(width: 24)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Show GPU Heatmap")
                                .font(.subheadline.weight(.medium))
                            Text("Filter response intensity overlay")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .tint(.orange)
                .disabled(!vm.hasFilterResult)

                Divider()

                // Feature 4 — Metal optimisation
                Toggle(isOn: $vm.metalOptimizationMode) {
                    HStack(spacing: 8) {
                        Image(systemName: "memorychip.fill")
                            .foregroundStyle(.green)
                            .frame(width: 24)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Metal Optimization Mode")
                                .font(.subheadline.weight(.medium))
                            Text("Threadgroup shared memory kernel")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .tint(.green)
                .disabled(vm.isProcessing || vm.isStressTesting)

                Divider()

                // Feature 5 — Stress test
                Button {
                    vm.runStressTest()
                } label: {
                    HStack {
                        Image(systemName: "repeat.circle.fill")
                        Text("Run Stress Benchmark")
                        Spacer()
                        Text("CPU ×\(BenchmarkRunner.iterationCount(for: .cpu, is4K: vm.use4KMode))  "
                           + "GPU ×50")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .tint(.indigo)
                .disabled(!vm.hasImage || vm.isProcessing || vm.isStressTesting)
            }
        }
    }

    // ── MARK: Filter buttons ──────────────────────────────────────────────

    private var filterButtonsSection: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                ActionButton(
                    title: "CPU Filter", icon: "cpu",
                    color: .red,
                    disabled: !vm.hasImage || vm.isProcessing || vm.isStressTesting
                ) { vm.runCPUFilter() }

                ActionButton(
                    title: "Accelerate", icon: "bolt.fill",
                    color: .blue,
                    disabled: !vm.hasImage || vm.isProcessing || vm.isStressTesting
                ) { vm.runAccelerateFilter() }
            }

            HStack(spacing: 10) {
                ActionButton(
                    title: vm.metalOptimizationMode ? "Metal (Opt)" : "Metal GPU",
                    icon: "flame.fill",
                    color: .green,
                    disabled: !vm.hasImage || vm.isProcessing || vm.isStressTesting
                ) { vm.runMetalFilter() }

                Button {
                    vm.reset()
                } label: {
                    Label("Reset", systemImage: "arrow.counterclockwise")
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 4)
                }
                .buttonStyle(.bordered)
                .tint(.secondary)
                .disabled(!vm.hasImage || vm.isProcessing || vm.isStressTesting)
            }
        }
    }

    // ── MARK: Toolbar items ───────────────────────────────────────────────

    private var fpsBadgeView: some View {
        HStack(spacing: 4) {
            Image(systemName: "display")
                .font(.caption2)
            Text("\(vm.fpsMonitor.fps) FPS")
                .font(.caption.monospacedDigit().weight(.semibold))
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(fpsBadgeColor.opacity(0.15), in: Capsule())
        .foregroundStyle(fpsBadgeColor)
    }

    private var fpsBadgeColor: Color {
        let fps = vm.fpsMonitor.fps
        if fps >= 55 { return .green }
        if fps >= 40 { return .orange }
        return .red
    }

    private var photoPickerButton: some View {
        PhotosPicker(selection: $pickerItem, matching: .images) {
            Image(systemName: "photo.badge.plus")
                .symbolRenderingMode(.hierarchical)
                .font(.title3)
        }
        .disabled(vm.isProcessing || vm.isStressTesting)
    }
}

// ── Reusable sub-components ───────────────────────────────────────────────────

// Generic card container
private struct Card<Content: View>: View {
    @ViewBuilder let content: () -> Content
    var body: some View {
        content()
            .padding(14)
            .background(Color(.secondarySystemBackground))
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .stroke(Color(.separator), lineWidth: 0.5)
            )
    }
}

// Single benchmark result row
private struct BenchmarkRow: View {
    let method: BenchmarkResult.Method
    let timeMS: Double?

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: method.systemImage)
                .foregroundStyle(method.color)
                .frame(width: 22)
            Text(method.rawValue)
                .font(.subheadline)
            Spacer()
            if let ms = timeMS {
                Text(String(format: "%.1f ms", ms))
                    .font(.subheadline.monospacedDigit().weight(.semibold))
                    .foregroundStyle(method.color)
                    .contentTransition(.numericText(value: ms))
                    .animation(.spring(duration: 0.3), value: ms)
            } else {
                Text("—")
                    .font(.subheadline.monospacedDigit())
                    .foregroundStyle(.quaternary)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 11)
    }
}

// Speedup ratio badge
private struct SpeedupBadge: View {
    let label: String
    let value: Double
    let color: Color

    var body: some View {
        VStack(spacing: 3) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(String(format: "%.1fx", value))
                .font(.title3.weight(.bold).monospacedDigit())
                .foregroundStyle(color)
            Text("faster")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(color.opacity(0.1))
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(color.opacity(0.25), lineWidth: 1)
        )
    }
}

// Stress test result row
private struct StressRow: View {
    let stat: StressTestResult

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: stat.method.systemImage)
                .foregroundStyle(stat.method.color)
                .frame(width: 22)

            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(stat.method.rawValue)
                        .font(.subheadline.weight(.medium))
                    Spacer()
                    Text("×\(stat.iterations)")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                HStack(spacing: 16) {
                    StatCell(label: "avg", value: stat.averageMS, color: stat.method.color)
                    StatCell(label: "min", value: stat.minMS,     color: .secondary)
                    StatCell(label: "max", value: stat.maxMS,     color: .secondary)
                }
            }
        }
        .padding(.vertical, 6)
    }
}

private struct StatCell: View {
    let label: String
    let value: Double
    let color: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label.uppercased())
                .font(.caption2)
                .foregroundStyle(.tertiary)
            Text(String(format: "%.1f ms", value))
                .font(.caption.monospacedDigit().weight(.semibold))
                .foregroundStyle(color)
        }
    }
}

// Filter action button
private struct ActionButton: View {
    let title:    String
    let icon:     String
    let color:    Color
    let disabled: Bool
    let action:   () -> Void

    var body: some View {
        Button(action: action) {
            Label(title, systemImage: icon)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 4)
        }
        .buttonStyle(.borderedProminent)
        .tint(color)
        .disabled(disabled)
    }
}

// ── Preview ───────────────────────────────────────────────────────────────────

#Preview {
    ContentView()
}
