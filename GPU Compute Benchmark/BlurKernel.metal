// BlurKernel.metal
// GPU Compute Benchmark
//
// Contains two blur kernels for A/B performance comparison:
//
//   blurKernel          — naive version: each thread reads directly from
//                         the global texture for every neighbour sample.
//
//   optimizedBlurKernel — optimized version: threads in a threadgroup
//                         cooperatively load a tile of the texture into
//                         fast threadgroup (shared) memory first, then
//                         read neighbours from that local cache.
//
// WHY THREADGROUP MEMORY IS FASTER:
//   In the naive kernel, a 11×11 blur window means each thread makes
//   121 texture reads from global GPU memory.  Neighbouring threads
//   read overlapping regions, so the same texel can be fetched dozens
//   of times from the texture cache.  In the optimized kernel the entire
//   tile — including the halo border needed for edge pixels — is loaded
//   once into threadgroup memory (L1-speed on-chip SRAM, ~32 KB).
//   Subsequent reads come from this ultra-fast local store instead of
//   the texture unit, reducing global bandwidth by roughly (2r+1)²× / 1×
//   for interior pixels.

#include <metal_stdlib>
using namespace metal;

// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 1 — Naive box blur (reads every neighbour from global texture)
// ─────────────────────────────────────────────────────────────────────────────
//
// Parameters (all bound from Swift):
//   inTexture  [[texture(0)]]  — read-only source
//   outTexture [[texture(1)]]  — write-only destination
//   radius     [[buffer(0)]]   — half-width of blur window (dynamic)
//   gid                        — this thread's pixel position in the grid

kernel void blurKernel(
    texture2d<float, access::read>  inTexture  [[texture(0)]],
    texture2d<float, access::write> outTexture [[texture(1)]],
    constant int&                   radius     [[buffer(0)]],
    uint2                           gid        [[thread_position_in_grid]])
{
    const uint texWidth  = inTexture.get_width();
    const uint texHeight = inTexture.get_height();

    // Threads at the grid boundary (from rounded-up dispatch) must exit.
    if (gid.x >= texWidth || gid.y >= texHeight) return;

    float4 colorSum = float4(0.0);
    int    count    = 0;

    // Sample every pixel in the (2*radius+1)² window.
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            // Edge-extend: clamp neighbours to texture boundary.
            int sx = clamp(int(gid.x) + dx, 0, int(texWidth)  - 1);
            int sy = clamp(int(gid.y) + dy, 0, int(texHeight) - 1);
            colorSum += inTexture.read(uint2(sx, sy));
            count    += 1;
        }
    }

    outTexture.write(colorSum / float(count), gid);
}

// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 2 — Optimized box blur using threadgroup (shared) memory
// ─────────────────────────────────────────────────────────────────────────────
//
// The threadgroup is 16×16 threads.  Each group loads a (16 + 2×RADIUS)²
// tile — including the surrounding halo — into threadgroup memory once.
// All 256 threads then read their blur neighbourhood from that local tile
// instead of the global texture, cutting redundant global loads.
//
// Threadgroup memory layout (1-D pointer passed via [[threadgroup(0)]]):
//   float4 tile[ OPT_HALO × OPT_HALO ]
//   Size = 26 × 26 × 16 bytes = 10 816 bytes  (well within the 32 KB limit)
//
// Swift side must call:
//   encoder.setThreadgroupMemoryLength(26 * 26 * 16, index: 0)
//
// Parameters:
//   radius     [[buffer(0)]]   — ignored at runtime (kernel uses OPT_RADIUS)
//   lid                        — position within the 16×16 threadgroup
//   tgid                       — which 16×16 block in the grid
//   tile       [[threadgroup(0)]] — on-chip shared memory tile

#define OPT_TILE   16                          // threadgroup side length
#define OPT_RADIUS  5                          // hardcoded for compile-time sizing
#define OPT_HALO   (OPT_TILE + 2 * OPT_RADIUS) // = 26

kernel void optimizedBlurKernel(
    texture2d<float, access::read>  inTexture  [[texture(0)]],
    texture2d<float, access::write> outTexture [[texture(1)]],
    constant int&                   radius     [[buffer(0)]],   // kept for API parity
    uint2 gid   [[thread_position_in_grid]],
    uint2 lid   [[thread_position_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    threadgroup float4*             tile       [[threadgroup(0)]])
{
    const int texWidth  = int(inTexture.get_width());
    const int texHeight = int(inTexture.get_height());

    // Top-left corner of this threadgroup's halo region in texture space.
    const int originX = int(tgid.x) * OPT_TILE - OPT_RADIUS;
    const int originY = int(tgid.y) * OPT_TILE - OPT_RADIUS;

    // ── Phase 1: cooperatively load the halo tile into shared memory ─────
    //
    // The tile has OPT_HALO² = 676 pixels.
    // The threadgroup has OPT_TILE² = 256 threads.
    // Each thread loads ceil(676/256) ≈ 3 pixels using a strided loop.
    //
    // This is the key optimisation: each global texture read happens
    // exactly once, then all threads reuse the values from on-chip SRAM.

    const int threadIdx   = int(lid.y) * OPT_TILE + int(lid.x);
    const int totalPixels = OPT_HALO * OPT_HALO;                 // 676

    for (int i = threadIdx; i < totalPixels; i += OPT_TILE * OPT_TILE) {
        int tx = i % OPT_HALO;
        int ty = i / OPT_HALO;
        // Map tile coordinates back to texture coordinates; clamp to bounds.
        int sx = clamp(originX + tx, 0, texWidth  - 1);
        int sy = clamp(originY + ty, 0, texHeight - 1);
        tile[ty * OPT_HALO + tx] = inTexture.read(uint2(sx, sy));
    }

    // ── Barrier: all threads must finish writing before anyone reads ──────
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Threads outside the image have already populated the halo; exit now.
    if (gid.x >= uint(texWidth) || gid.y >= uint(texHeight)) return;

    // ── Phase 2: compute blur from fast threadgroup memory ────────────────
    //
    // lid.x / lid.y is the thread's position inside the 16×16 tile.
    // Adding OPT_RADIUS offsets it into the interior of the halo so
    // even the first thread (lid = 0,0) can read OPT_RADIUS pixels to
    // its left and above from the tile without going out of bounds.

    float4 colorSum = float4(0.0);
    int    count    = 0;

    for (int dy = -OPT_RADIUS; dy <= OPT_RADIUS; dy++) {
        for (int dx = -OPT_RADIUS; dx <= OPT_RADIUS; dx++) {
            int tx = int(lid.x) + OPT_RADIUS + dx;   // always in [0, OPT_HALO)
            int ty = int(lid.y) + OPT_RADIUS + dy;
            colorSum += tile[ty * OPT_HALO + tx];
            count    += 1;
        }
    }

    outTexture.write(colorSum / float(count), gid);
}
