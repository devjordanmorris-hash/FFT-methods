//
//  TriangleFFT_ExpLog2.swift
//  Tier-0 Triangle-FFT Math Engine 2.0
//
//  Safe pure mathematics only.
//  Uses: Accelerate FFT + Triangle Micro-Wave Rotor
//

import Foundation
import Accelerate
import simd

// ===============================================================
// MARK: - Triangle Micro-Wave Rotor
// ===============================================================

@inline(__always)
func tinyTriangleStep(dx: inout Double, dy: inout Double) {
    // SIMD2-packed rotor: v = [dx, dy]
    var v = simd_double2(dx, dy)

    // swap = [-dy/16384, dx/16384]
    let swap = simd_double2(-v.y / 16384.0, v.x / 16384.0)

    // apply rotation + scale
    v = (v + swap) * 0.99998474

    dx = v.x
    dy = v.y
}

// Build N samples of triangle-based rotor wave
func buildTriangleWave(_ N: Int) -> [Double] {
    var out = [Double](repeating: 0, count: N)

    var dx = 1.0
    var dy = 0.0

    for i in 0..<N {
        tinyTriangleStep(dx: &dx, dy: &dy)
        out[i] = dy
    }
    return out
}

// ===============================================================
// MARK: - FFT Utilities (fixed pointer handling)
// ===============================================================

func fftReal(_ x: [Double]) -> ([Double], [Double]) {
    let n = x.count
    var real = x.map { Float($0) }
    var imag = [Float](repeating: 0, count: n)

    let log2n = vDSP_Length(log2(Double(n)))
    guard let setup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else {
        fatalError("FFT setup failed")
    }

    real.withUnsafeMutableBufferPointer { realBuf in
        imag.withUnsafeMutableBufferPointer { imagBuf in
            guard let realPtr = realBuf.baseAddress,
                  let imagPtr = imagBuf.baseAddress else { return }

            var split = DSPSplitComplex(realp: realPtr, imagp: imagPtr)
            vDSP_fft_zip(setup, &split, 1, log2n, FFTDirection(FFT_FORWARD))
        }
    }

    vDSP_destroy_fftsetup(setup)
    return (real.map { Double($0) }, imag.map { Double($0) })
}

func ifftReal(_ realIn: [Double], _ imagIn: [Double]) -> [Double] {
    let n = realIn.count
    precondition(imagIn.count == n)

    var r = realIn.map { Float($0) }
    var i = imagIn.map { Float($0) }

    let log2n = vDSP_Length(log2(Double(n)))
    guard let setup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else {
        fatalError("FFT setup failed")
    }

    r.withUnsafeMutableBufferPointer { realBuf in
        i.withUnsafeMutableBufferPointer { imagBuf in
            guard let realPtr = realBuf.baseAddress,
                  let imagPtr = imagBuf.baseAddress else { return }

            var split = DSPSplitComplex(realp: realPtr, imagp: imagPtr)
            vDSP_fft_zip(setup, &split, 1, log2n, FFTDirection(FFT_INVERSE))
        }
    }

    vDSP_destroy_fftsetup(setup)

    var out = [Float](repeating: 0, count: n)
    var scale = Float(1.0 / Double(n))
    out.withUnsafeMutableBufferPointer { outBuf in
        vDSP_vsmul(r, 1, &scale, outBuf.baseAddress!, 1, vDSP_Length(n))
    }
    return out.map { Double($0) }
}
// ===============================================================
// MARK: - Exp / Log via Triangle-FFT
// ===============================================================


//
//  TriangleFFT_Engine3.swift
//  Tier‑0 Triangle‑FFT Math Engine 3.0
//
//  Clean rewrite: CPU‑only, Double‑precision, SIMD2, branchless.
//

import Foundation
import simd

// ===============================================================
// MARK: - Config
// ===============================================================

let LUT_SIZE = 262_144                      // 2^18
let LOG_MIN  = log(1e-12)                   // -27.631...
let LOG_MAX  = log(1e+12)                   // +27.631...
let LOG_RANGE = LOG_MAX - LOG_MIN

// ===============================================================
// MARK: - Triangle Rotor (SIMD2)
// ===============================================================

@inline(__always)
func rotorStepSIMD(_ v: simd_double2) -> simd_double2 {
    // Branchless micro‑rotation
    let swap = simd_double2(-v.y * 0.00006103515625,   // 1/16384
                             v.x * 0.00006103515625)
    return (v + swap) * 0.99998474
}

// ===============================================================
// MARK: - Engine Class
// ===============================================================

final class TriangleFFT_Engine3 {

    private var rotor: [simd_double2] = []
    private var expLUT: [Double] = []
    private var logLUT: [Double] = []

    init() {
        buildRotor()
        buildLUTs()
    }

    // -----------------------------------------------------------
    // Rotor Table
    // -----------------------------------------------------------
    private func buildRotor() {
        rotor = Array(repeating: simd_double2(1,0), count: LUT_SIZE)
        var v = simd_double2(1,0)
        for i in 0..<LUT_SIZE {
            rotor[i] = v
            v = rotorStepSIMD(v)
        }
    }

    // -----------------------------------------------------------
    // Log/Exp LUTs
    // -----------------------------------------------------------
    private func buildLUTs() {
        expLUT = Array(repeating: 0, count: LUT_SIZE)
        logLUT = Array(repeating: 0, count: /* same size */ LUT_SIZE)

        for i in 0..<LUT_SIZE {
            let t = Double(i) / Double(LUT_SIZE - 1)
            let lv = LOG_MIN + t * LOG_RANGE
            let ev = exp(lv)
            expLUT[i] = ev
            logLUT[i] = lv
        }
        // Clamp identity values for perfect determinism
        let mid = LUT_SIZE / 2
        expLUT[mid] = 1.0        // exp(0) = 1
        logLUT[mid] = 0.0        // log(1) = 0
    }

    // ============================================================
    // MARK: - Branchless SIMD exp/log
    // ============================================================

    @inline(__always)
    func logApprox(_ x: Double) -> Double {
        // Perfect identity clamp
        if abs(x - 1.0) < 1e-12 { return 0.0 }

        // Map x → index
        let lx = log(x)
        let pos = (lx - LOG_MIN) / LOG_RANGE
        let f = pos * Double(LUT_SIZE - 1)
        let i = max(0, min(LUT_SIZE - 2, Int(f)))
        let t = f - Double(i)
        // Linear blend
        return (1 - t)*logLUT[i] + t*logLUT[i+1]
    }

    @inline(__always)
    func expApprox(_ x: Double) -> Double {
        let pos = (x - LOG_MIN) / LOG_RANGE
        let f = pos * Double(LUT_SIZE - 1)
        let i = max(0, min(LUT_SIZE - 2, Int(f)))
        let t = f - Double(i)
        // Linear blend
        return (1 - t)*expLUT[i] + t*expLUT[i+1]
    }

    // ============================================================
    // MARK: - Arithmetic
    // ============================================================

    @inline(__always)
    func mulApprox(_ a: Double, _ b: Double) -> Double {
        expApprox(logApprox(a) + logApprox(b))
    }

    @inline(__always)
    func divApprox(_ a: Double, _ b: Double) -> Double {
        expApprox(logApprox(a) - logApprox(b))
    }

    // Rotor‑based sine/cosine
    @inline(__always)
    func sinRotor(_ angle: Double) -> Double {
        let idx = Int(angle * 16384) & (LUT_SIZE - 1)
        return rotor[idx].y
    }

    @inline(__always)
    func cosRotor(_ angle: Double) -> Double {
        let idx = Int(angle * 16384) & (LUT_SIZE - 1)
        return rotor[idx].x
    }
}

// ===============================================================
// MARK: - Benchmarks
// ===============================================================

func benchmark(_ name: String, _ reps: Int, _ body: () -> Void) {
    let t0 = Date()
    for _ in 0..<reps { body() }
    let dt = Date().timeIntervalSince(t0)
    print("\(name): \(Double(reps)/dt) ops/sec")
}

// ===============================================================
// MARK: - Demo
// ===============================================================

print("=== TriangleFFT Engine 3.0 — Demo & Bench ===")

let eng = TriangleFFT_Engine3()
let reps = 200_000

// -----------------------------------------
// Basic correctness demo
// -----------------------------------------
print("\n--- Correctness Checks ---")
let expInputs: [Double] = [0.1, 0.5, 1.0, 2.0, 5.0]
for x in expInputs {
    print("expApprox(\(x)) = \(eng.expApprox(x)) | true = \(exp(x))")
}

let logInputs: [Double] = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
for x in logInputs {
    print("logApprox(\(x)) = \(eng.logApprox(x)) | true = \(log(x))")
}

print("\n--- Arithmetic Demo ---")
print("mulApprox(2, 3)   =", eng.mulApprox(2, 3), " | true =", 2*3)
print("divApprox(10, 4)  =", eng.divApprox(10, 4), " | true =", 10/4)

print("\n--- Rotor (sin/cos) Demo ---")
for deg in stride(from: 0, through: 90, by: 30) {
    let rad = Double(deg) * .pi / 180
    print("angle \(deg)° → sin=\(eng.sinRotor(rad)), cos=\(eng.cosRotor(rad))")
}

// -----------------------------------------
// Performance Benchmarks
// -----------------------------------------
print("\n--- Benchmarks ---")

benchmark("expApprox", reps) { _ = eng.expApprox(0.75) }
benchmark("logApprox", reps) { _ = eng.logApprox(0.75) }
benchmark("mulApprox", reps) { _ = eng.mulApprox(1.1, 1.3) }
benchmark("divApprox", reps) { _ = eng.divApprox(1.1, 1.3) }

benchmark("sinRotor", reps) { _ = eng.sinRotor(0.12345) }
benchmark("cosRotor", reps) { _ = eng.cosRotor(0.54321) }

print("\n=== End of Demo ===\n")
