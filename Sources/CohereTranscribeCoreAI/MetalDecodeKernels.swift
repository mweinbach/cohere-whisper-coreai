import Foundation
import Metal

/// Embedded Metal compute kernels executed on the same `MTLCommandQueue` as Core AI's `ComputeStream`.
///
/// Running `argmax` and cross-KV compaction directly on GPU eliminates CPU↔GPU round-trip stalls
/// between autoregressive decoder steps and enables ring-pipelined multi-step execution.
final class MetalDecodeKernels: @unchecked Sendable {
    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    // Parallel 256-thread reduction argmax over FP16 logits [vocabSize].
    // Writes the winning token ID directly into both `nextTokenId[0]` (consumed by the very next
    // Core AI decoder step on GPU) and `tokenHistory[historySlot]` (read asynchronously by CPU).
    kernel void argmax_fp16_step(
        device const half* logits [[buffer(0)]],
        device int* nextTokenId [[buffer(1)]],
        device int* tokenHistory [[buffer(2)]],
        constant uint& vocabSize [[buffer(3)]],
        constant uint& historySlot [[buffer(4)]],
        uint tid [[thread_position_in_threadgroup]],
        uint tgSize [[threads_per_threadgroup]]
    ) {
        float localBestVal = -INFINITY;
        uint localBestIdx = 0;

        for (uint i = tid; i < vocabSize; i += tgSize) {
            float v = float(logits[i]);
            if (v > localBestVal) {
                localBestVal = v;
                localBestIdx = i;
            }
        }

        threadgroup float sharedVal[256];
        threadgroup uint sharedIdx[256];
        sharedVal[tid] = localBestVal;
        sharedIdx[tid] = localBestIdx;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = tgSize >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float otherVal = sharedVal[tid + stride];
                uint otherIdx = sharedIdx[tid + stride];
                if (otherVal > sharedVal[tid] || (otherVal == sharedVal[tid] && otherIdx < sharedIdx[tid])) {
                    sharedVal[tid] = otherVal;
                    sharedIdx[tid] = otherIdx;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0) {
            int winner = int(sharedIdx[0]);
            nextTokenId[0] = winner;
            tokenHistory[historySlot] = winner;
        }
    }

    // Compacts bucket-padded encoder cross_k and cross_v tensors from
    //   [L, 1, H, srcTEnc, D] -> contiguous [L, 1, H, dstTEnc, D]
    // in a single fused GPU pass (~2 us on Apple Silicon).
    kernel void compact_cross_kv_fp16(
        device const half4* srcK [[buffer(0)]],
        device const half4* srcV [[buffer(1)]],
        device half4* dstK [[buffer(2)]],
        device half4* dstV [[buffer(3)]],
        constant uint& numSlices [[buffer(4)]],   // L * H
        constant uint& srcTEnc [[buffer(5)]],
        constant uint& dstTEnc [[buffer(6)]],
        constant uint& headDim4 [[buffer(7)]],    // D / 4
        uint3 gid [[thread_position_in_grid]]
    ) {
        uint d4 = gid.x;
        uint t = gid.y;
        uint lh = gid.z;
        if (d4 >= headDim4 || t >= dstTEnc || lh >= numSlices) {
            return;
        }
        uint srcIdx = ((lh * srcTEnc) + t) * headDim4 + d4;
        uint dstIdx = ((lh * dstTEnc) + t) * headDim4 + d4;
        dstK[dstIdx] = srcK[srcIdx];
        dstV[dstIdx] = srcV[srcIdx];
    }
    """

    let device: any MTLDevice
    let argmaxPipeline: any MTLComputePipelineState
    let compactCrossKVPipeline: any MTLComputePipelineState

    init(device: any MTLDevice) throws {
        self.device = device
        let library: any MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        } catch {
            throw CohereTranscribeError.metalUnavailable("Failed to compile Metal kernels: \(error)")
        }

        guard let argmaxFn = library.makeFunction(name: "argmax_fp16_step"),
              let compactFn = library.makeFunction(name: "compact_cross_kv_fp16")
        else {
            throw CohereTranscribeError.metalUnavailable("Failed to locate Metal kernel entrypoints")
        }

        do {
            self.argmaxPipeline = try device.makeComputePipelineState(function: argmaxFn)
            self.compactCrossKVPipeline = try device.makeComputePipelineState(function: compactFn)
        } catch {
            throw CohereTranscribeError.metalUnavailable("Failed to build Metal compute pipelines: \(error)")
        }
    }

    /// Encodes `argmax_fp16_step` into a new command buffer on `queue`, attaches an optional
    /// completion handler, and commits it immediately in queue FIFO order.
    @discardableResult
    func enqueueArgmax(
        on queue: any MTLCommandQueue,
        logitsBuffer: any MTLBuffer,
        nextTokenBuffer: any MTLBuffer,
        historyBuffer: any MTLBuffer,
        vocabSize: Int,
        historySlot: Int,
        onCompleted: (@Sendable (any MTLCommandBuffer) -> Void)? = nil
    ) throws -> any MTLCommandBuffer {
        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            throw CohereTranscribeError.metalUnavailable("Failed to create Metal command buffer/encoder for argmax")
        }

        var vSize = UInt32(vocabSize)
        var slot = UInt32(historySlot)
        enc.setComputePipelineState(argmaxPipeline)
        enc.setBuffer(logitsBuffer, offset: 0, index: 0)
        enc.setBuffer(nextTokenBuffer, offset: 0, index: 1)
        enc.setBuffer(historyBuffer, offset: 0, index: 2)
        enc.setBytes(&vSize, length: MemoryLayout<UInt32>.size, index: 3)
        enc.setBytes(&slot, length: MemoryLayout<UInt32>.size, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.endEncoding()

        if let onCompleted {
            cb.addCompletedHandler(onCompleted)
        }
        cb.commit()
        return cb
    }

    /// Compacts bucket-padded `cross_k` and `cross_v` `[L, 1, H, srcTEnc, D]` to `[L, 1, H, dstTEnc, D]`.
    func enqueueCompactCrossKV(
        on queue: any MTLCommandQueue,
        srcK: any MTLBuffer,
        srcV: any MTLBuffer,
        dstK: any MTLBuffer,
        dstV: any MTLBuffer,
        numLayers: Int,
        numHeads: Int,
        srcTEnc: Int,
        dstTEnc: Int,
        headDim: Int
    ) throws {
        precondition(headDim % 4 == 0)
        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            throw CohereTranscribeError.metalUnavailable("Failed to create Metal encoder for cross-KV compaction")
        }

        var numSlices = UInt32(numLayers * numHeads)
        var srcT = UInt32(srcTEnc)
        var dstT = UInt32(dstTEnc)
        var d4 = UInt32(headDim / 4)

        enc.setComputePipelineState(compactCrossKVPipeline)
        enc.setBuffer(srcK, offset: 0, index: 0)
        enc.setBuffer(srcV, offset: 0, index: 1)
        enc.setBuffer(dstK, offset: 0, index: 2)
        enc.setBuffer(dstV, offset: 0, index: 3)
        enc.setBytes(&numSlices, length: MemoryLayout<UInt32>.size, index: 4)
        enc.setBytes(&srcT, length: MemoryLayout<UInt32>.size, index: 5)
        enc.setBytes(&dstT, length: MemoryLayout<UInt32>.size, index: 6)
        enc.setBytes(&d4, length: MemoryLayout<UInt32>.size, index: 7)

        let grid = MTLSize(width: Int(d4), height: dstTEnc, depth: Int(numSlices))
        let tg = MTLSize(width: min(32, Int(d4)), height: min(8, dstTEnc), depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cb.commit()
    }
}
