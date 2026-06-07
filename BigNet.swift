// BigNet.swift — Swift 4.1.3 Windows, no imports
// Three networks: Addition, Comparison, Even/Odd
// 100,000 samples each, minimal clean output

// MARK: - LCG Random

var lcgState: UInt64 = 1442695040888963407

func lcgNext() -> UInt64 {
    lcgState = lcgState &* 6364136223846793005 &+ 1442695040888963407
    return lcgState
}

func lcgDouble() -> Double {
    return Double(lcgNext() >> 33) / Double(0x7FFFFFFF)
}

func lcgInt(_ n: Int) -> Int {
    return Int(lcgNext() >> 33) % n
}

func lcgWeight() -> Double {
    return lcgDouble() * 2.0 - 1.0
}

// MARK: - Math (no import needed)

func sigmoid(_ x: Double) -> Double {
    return 1.0 / (1.0 + _exp(-x))
}

func sigmoidD(_ y: Double) -> Double { return y * (1.0 - y) }
func relu(_ x: Double) -> Double     { return x > 0 ? x : 0.01 * x }
func reluD(_ x: Double) -> Double    { return x > 0 ? 1.0 : 0.01 }

func clamp(_ x: Double) -> Double {
    return x < -1.0 ? -1.0 : (x > 1.0 ? 1.0 : x)
}

// MARK: - Net

class Net {
    let iSize, hSize: Int
    let lr: Double
    let linear: Bool

    var w1: [[Double]], b1: [Double]
    var w2: [[Double]], b2: [Double]
    var w3: [Double],   b3: Double

    init(_ inputs: Int, _ hidden: Int, _ lr: Double, linear: Bool = false) {
        iSize = inputs; hSize = hidden; self.lr = lr; self.linear = linear
        w1 = (0..<inputs).map { _ in (0..<hidden).map { _ in lcgWeight() * 0.5 } }
        b1 = [Double](repeating: 0, count: hidden)
        w2 = (0..<hidden).map { _ in (0..<hidden).map { _ in lcgWeight() * 0.5 } }
        b2 = [Double](repeating: 0, count: hidden)
        w3 = (0..<hidden).map { _ in lcgWeight() * 0.5 }
        b3 = 0
    }

    func forward(_ x: [Double]) -> ([Double], [Double], Double) {
        var h1 = [Double](repeating: 0, count: hSize)
        for h in 0..<hSize {
            var s = b1[h]
            for i in 0..<iSize { s += x[i] * w1[i][h] }
            h1[h] = relu(s)
        }
        var h2 = [Double](repeating: 0, count: hSize)
        for h in 0..<hSize {
            var s = b2[h]
            for i in 0..<hSize { s += h1[i] * w2[i][h] }
            h2[h] = relu(s)
        }
        var o = b3
        for h in 0..<hSize { o += h2[h] * w3[h] }
        return (h1, h2, linear ? o : sigmoid(o))
    }

    func predict(_ x: [Double]) -> Double { let (_,_,o) = forward(x); return o }

    func train(_ x: [Double], _ target: Double) {
        let (h1, h2, o) = forward(x)
        let od = linear ? clamp(target - o) : (target - o) * sigmoidD(o)

        var d2 = [Double](repeating: 0, count: hSize)
        for h in 0..<hSize { d2[h] = od * w3[h] * reluD(h2[h]) }

        var d1 = [Double](repeating: 0, count: hSize)
        for i in 0..<hSize {
            var e = 0.0
            for h in 0..<hSize { e += d2[h] * w2[i][h] }
            d1[i] = e * reluD(h1[i])
        }

        for h in 0..<hSize { w3[h] += lr * od * h2[h] }
        b3 += lr * od

        for i in 0..<hSize {
            for h in 0..<hSize { w2[i][h] += lr * d2[h] * h1[i] }
            b2[i] += lr * d2[i]
        }
        for i in 0..<iSize {
            for h in 0..<hSize { w1[i][h] += lr * d1[h] * x[i] }
        }
        for h in 0..<hSize { b1[h] += lr * d1[h] }
    }
}

// MARK: - Formatting

func pad(_ s: String, _ width: Int) -> String {
    var out = s
    while out.count < width { out = " " + out }
    return out
}

func fmtD(_ v: Double, _ decimals: Int = 4) -> String {
    let neg = v < 0
    let a   = neg ? -v : v
    let i   = Int(a)
    let f   = Int((a - Double(i)) * _exp(Double(decimals) * 2.302585092994046))
    // _exp(ln10 * decimals) = 10^decimals
    var fs  = "\(f)"
    while fs.count < decimals { fs = "0" + fs }
    return (neg ? "-" : "") + "\(i).\(fs)"
}

func pct(_ correct: Int, _ total: Int) -> String {
    let p = Double(correct * 100) / Double(total)
    return fmtD(p, 2) + "%"
}

// MARK: - 1. ADDITION
// a, b in [0,1] → predict (a+b)/2 (normalised)

print("")
print("ADDITION   100,000 samples   a,b in [0,1] -> (a+b)/2")
print("")

let addNet = Net(2, 16, 0.001, linear: true)
for _ in 0..<100000 {
    let a = lcgDouble(), b = lcgDouble()
    addNet.train([a, b], (a + b) / 2.0)
}

print("         a         b    target  predicted    error")
var addMSE = 0.0
for _ in 0..<12 {
    let a = lcgDouble(), b = lcgDouble()
    let t = (a + b) / 2.0
    let p = addNet.predict([a, b])
    let e = t - p
    addMSE += e * e
    print("  \(pad(fmtD(a),8))  \(pad(fmtD(b),8))  \(pad(fmtD(t),8))   \(pad(fmtD(p),8))  \(pad(fmtD(e),8))")
}
print("")
print("  MSE  \(fmtD(addMSE / 12.0, 6))")

// MARK: - 2. COMPARISON
// a, b in [0,1] → 1 if a > b else 0

print("")
print("")
print("COMPARISON   100,000 samples   a,b in [0,1] -> a > b?")
print("")

let cmpNet = Net(2, 8, 0.01)
for _ in 0..<100000 {
    let a = lcgDouble(), b = lcgDouble()
    cmpNet.train([a, b], a > b ? 1.0 : 0.0)
}

var cmpBulk = 0
for _ in 0..<1000 {
    let a = lcgDouble(), b = lcgDouble()
    if (cmpNet.predict([a, b]) >= 0.5 ? 1 : 0) == (a > b ? 1 : 0) { cmpBulk += 1 }
}

print("         a         b    target  predicted  correct")
for _ in 0..<12 {
    let a = lcgDouble(), b = lcgDouble()
    let t = a > b ? 1 : 0
    let p = cmpNet.predict([a, b])
    let g = p >= 0.5 ? 1 : 0
    let ok = g == t ? "yes" : "no"
    print("  \(pad(fmtD(a),8))  \(pad(fmtD(b),8))       \(t)   \(pad(fmtD(p),8))      \(ok)")
}
print("")
print("  accuracy  \(pct(cmpBulk, 1000))  over 1,000 samples")

// MARK: - 3. EVEN / ODD
// n in [0,99] → 1 if even else 0

print("")
print("")
print("EVEN / ODD   100,000 samples   n in [0,99] -> even?")
print("")

let eoNet = Net(1, 16, 0.01)
for _ in 0..<100000 {
    let n = lcgInt(100)
    eoNet.train([Double(n) / 99.0], n % 2 == 0 ? 1.0 : 0.0)
}

var eoBulk = 0
for n in 0..<100 {
    if (eoNet.predict([Double(n) / 99.0]) >= 0.5 ? 1 : 0) == (n % 2 == 0 ? 1 : 0) { eoBulk += 1 }
}

print("     n    target  predicted  correct")
for _ in 0..<12 {
    let n = lcgInt(100)
    let t = n % 2 == 0 ? 1 : 0
    let p = eoNet.predict([Double(n) / 99.0])
    let g = p >= 0.5 ? 1 : 0
    let ok = g == t ? "yes" : "no"
    print("  \(pad("\(n)", 4))       \(t)   \(pad(fmtD(p),8))      \(ok)")
}
print("")
print("  accuracy  \(pct(eoBulk, 100))  over all 100 integers")
print("")
