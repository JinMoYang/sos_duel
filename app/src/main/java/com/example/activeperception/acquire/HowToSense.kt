package com.example.activeperception.acquire

import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * How-to-Sense: the next base cell by computation, in place of Duel's gain rule and shutter
 * moves (top-down proposed, Actdiff revision/PROPOSED_TOPDOWN_2026-10-26.md; study s137z).
 * From this frame's base picture, every lattice cell's brightness, clipping and blur is
 * computed on a 16 x 12 grid, the detector's tolerance curve turns them into a chance of
 * detection, and the object map weights the grid. The base moves only when the best cell
 * beats the current one by more than the curve's standard error. Pure Kotlin so the JVM
 * tests run exactly the phone's code.
 *
 * Blur = image speed x shutter / car size (car lengths moved during the exposure). The speed
 * comes from one of two sources, and the curve must be the one built with the same source
 * (ToleranceCurveSosCf, -Dsos.speed): [Flow] (LK between consecutive base pictures; the
 * 2026-10-26 app, assets/tolerance_curve.txt) or [gyroSpeeds] (gyro rotation + [TRANS_PER_S];
 * 2026-10-28, assets/tolerance_curve_gyro.txt). LK read 0.4-0.8x the gyro's speed in the dark
 * and 1.3-1.8x in dim light, which put the curve's errors where the light changed; the gyro
 * does not depend on the picture.
 *
 * Picture = the detector input without its letterbox rows: [W] x [H], 8-bit sRGB. Lattice
 * cell c = gain index * 5 + shutter index over [Duel.ISOS] x [Duel.SHUTTERS_US].
 */
object HowToSense {
    const val GX = 16
    const val GY = 12
    /** Grid cell side, picture px. */
    const val CS = 40
    const val W = GX * CS
    const val H = GY * CS
    const val N = GX * GY
    /** Shutter denominators of [Duel.SHUTTERS_US] (1/240 ... 1/15 s), exact. */
    val DENS = intArrayOf(240, 120, 60, 30, 15)
    /** Linear level from which a pixel counts as clipped. */
    const val CLIP = 0.98
    /** Typical car size before the map holds any detection, px. */
    const val FIRST_SIZE = 60.0
    /** Pyramid levels of the speed flow (half-res picture). Measured 2026-10-26 on the Duel main
     *  runs (consecutive 1600 / 1/240 base pictures ~130 ms apart, cells under the output cars)
     *  against the gyro: in turns (yaw 0.9-1.6 rad/s, ~470-520 px/s of rotation) 3 levels read
     *  ~260 px/s (they lose the content), 5 levels ~420-430 px/s. A purely periodic texture can
     *  trap the coarse levels; real scenes did not. */
    const val FLOW_LEVELS = 5

    /** Focal length in picture px, gyro-checked 2026-10-26 (yaw x f against LK in turns). */
    const val F_PX = 425.0
    /** The blur the gyro does not see, box lengths per second, added to its rotation (2026-10-28):
     *  2.6 fitted on sos_cf_v1's bright straights (LK minus rotation) predicted sos_cf_slow (half
     *  the Limo speed) and sos_cf2 (another day) best; scaling it with the Limo speed, or each
     *  record's own LK value (cf2: 1.46), predicted worse. So it is not the Limo's speed. */
    const val TRANS_PER_S = 2.6

    /**
     * Per grid cell, image speed (picture px/s) for the "gyro" speed source: the rotation [w]
     * (rad/s, phone axes, the mean over the base frame's exposure) moves the picture by
     * f |w_xy| and turns it about the centre by |w_z| r at the cell's centre, plus
     * [TRANS_PER_S] car lengths per second ([size]: the map's typical long side), so that
     * [choose]'s blur is shutter x (rotation / size + [TRANS_PER_S]) as in the curve built by
     * ToleranceCurveSosCf with -Dsos.speed=hybrid.
     */
    fun gyroSpeeds(w: DoubleArray, size: DoubleArray): DoubleArray = DoubleArray(N) { k ->
        val cx = (k % GX + 0.5) * CS - W / 2.0; val cy = (k / GX + 0.5) * CS - H / 2.0
        sqrt(F_PX * F_PX * (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2] * (cx * cx + cy * cy)) + TRANS_PER_S * size[k]
    }

    /** Inverse sRGB of each 8-bit level. */
    private val LIN = DoubleArray(256) {
        val x = it / 255.0
        if (x <= 0.04045) x / 12.92 else ((x + 0.055) / 1.055).pow(2.4)
    }

    fun cell(g: Int, s: Int) = g * 5 + s

    /** Cell [c]'s exposure, ISO over shutter denominator; ratios of it scale brightness. */
    fun exposure(c: Int) = Duel.ISOS[c / 5].toDouble() / DENS[c % 5]

    /** Linear picture: the channel mean of the inverse sRGB of [argb] ([W] x [H], packed ARGB). */
    fun picture(argb: IntArray): DoubleArray {
        require(argb.size == W * H)
        return DoubleArray(W * H) { p ->
            val v = argb[p]
            (LIN[(v shr 16) and 0xFF] + LIN[(v shr 8) and 0xFF] + LIN[v and 0xFF]) / 3.0
        }
    }

    /** [picture]'s rows [rows] into [out], straight from the detector's float input [rgb] (r, g, b
     *  in 0..1 per pixel, [W] x [H]): each channel is quantized to 8 bits as the packed-ARGB path
     *  does, so the values are [picture]'s. Disjoint row ranges can be filled on separate threads. */
    fun pictureRows(rgb: FloatArray, out: DoubleArray, rows: IntRange) {
        for (y in rows) for (x in 0 until W) {
            val p = y * W + x
            val r = (rgb[3 * p] * 255f).toInt().coerceIn(0, 255)
            val g = (rgb[3 * p + 1] * 255f).toInt().coerceIn(0, 255)
            val b = (rgb[3 * p + 2] * 255f).toInt().coerceIn(0, 255)
            out[p] = (LIN[r] + LIN[g] + LIN[b]) / 3.0
        }
    }

    /** Per lattice cell and grid cell: mean of min(L r, 1), and the share of pixels with
     *  L r >= [CLIP], where r = the lattice cell's exposure over the base's. */
    class Stats(val bright: Array<DoubleArray>, val clip: Array<DoubleArray>)

    /** [cells] limits the work to those grid cells (the others stay 0): [choose] reads only
     *  the cells the map weights, so passing them changes nothing but the time. */
    fun stats(pic: DoubleArray, base: Int, cells: BooleanArray? = null): Stats {
        val byRatio = HashMap<Double, Array<DoubleArray>>()
        val per = Array(25) { c -> byRatio.getOrPut(exposure(c) / exposure(base)) { gridOf(pic, exposure(c) / exposure(base), cells) } }
        return Stats(Array(25) { per[it][0] }, Array(25) { per[it][1] })
    }

    /** [stats] of picture rows [rows] only, as sums not yet divided by a grid cell's pixels: rows
     *  split into bands of whole grid rows can run on separate threads; [mergeStats] adds them up.
     *  [pic] needs only those rows filled. */
    fun statsSums(pic: DoubleArray, base: Int, rows: IntRange): Stats {
        val byRatio = HashMap<Double, Array<DoubleArray>>()
        val per = Array(25) { c ->
            byRatio.getOrPut(exposure(c) / exposure(base)) {
                val r = exposure(c) / exposure(base)
                val b = DoubleArray(N); val s = DoubleArray(N)
                for (y in rows) {
                    val row = (y / CS) * GX
                    for (x in 0 until W) {
                        val v = pic[y * W + x] * r
                        val k = row + x / CS
                        b[k] += min(v, 1.0)
                        if (v >= CLIP) s[k] += 1.0
                    }
                }
                arrayOf(b, s)
            }
        }
        return Stats(Array(25) { per[it][0] }, Array(25) { per[it][1] })
    }

    /** [stats] from the [statsSums] of disjoint row bands covering the picture. */
    fun mergeStats(parts: List<Stats>): Stats {
        val n = (CS * CS).toDouble()
        return Stats(Array(25) { c -> DoubleArray(N) { k -> parts.sumOf { it.bright[c][k] } / n } },
            Array(25) { c -> DoubleArray(N) { k -> parts.sumOf { it.clip[c][k] } / n } })
    }

    private fun gridOf(pic: DoubleArray, r: Double, cells: BooleanArray?): Array<DoubleArray> {
        val b = DoubleArray(N)
        val s = DoubleArray(N)
        if (cells == null) {
            for (y in 0 until H) {
                val row = (y / CS) * GX
                for (x in 0 until W) {
                    val v = pic[y * W + x] * r
                    val k = row + x / CS
                    b[k] += min(v, 1.0)
                    if (v >= CLIP) s[k] += 1.0
                }
            }
        } else {
            for (k in 0 until N) {
                if (!cells[k]) continue
                val x0 = (k % GX) * CS; val y0 = (k / GX) * CS
                for (y in y0 until y0 + CS) for (x in x0 until x0 + CS) {
                    val v = pic[y * W + x] * r
                    b[k] += min(v, 1.0)
                    if (v >= CLIP) s[k] += 1.0
                }
            }
        }
        val n = (CS * CS).toDouble()
        for (k in 0 until N) { b[k] /= n; s[k] /= n }
        return arrayOf(b, s)
    }

    /**
     * Speed per grid cell, picture px per second, between the previous base picture [prev] and
     * this one [cur] taken [dtSec] apart. [prev] is first scaled by [gain] (this base's exposure
     * over the previous one's) and clipped at 1, so both show the same brightness; both are then
     * halved (2 x 2 means) and divided by the mean of [cur]. In each grid cell up to [pts]
     * corners are tracked (pyramidal LK) and the median displacement is taken. Only cells with
     * [need] are measured (the others stay NaN); a needed cell with no tracked point takes the
     * median of the measured cells (0 if none). Returns the speeds and how many were measured.
     */
    fun speed(prev: DoubleArray, gain: Double, cur: DoubleArray, dtSec: Double,
              need: BooleanArray, pts: Int = 4, levels: Int = FLOW_LEVELS): Pair<DoubleArray, Int> {
        val fl = Flow(prev, gain, cur, dtSec, pts, levels)
        return fillSpeeds(DoubleArray(N) { if (need[it]) fl.cellSpeed(it) else Double.NaN }, need)
    }

    /** The speed flow between two base pictures (see [speed]): the pyramids are built once and
     *  each grid cell is measured on its own, so cells can be measured in any order, on any
     *  thread (the pyramids are only read), and [fillSpeeds] gives [speed]'s result. */
    class Flow(prev: DoubleArray, gain: Double, cur: DoubleArray, private val dtSec: Double,
               private val pts: Int = 4, levels: Int = FLOW_LEVELS) {
        private val pa: List<SparseFlow.Img>
        private val pb: List<SparseFlow.Img>
        init {
            val hw = W / 2; val hh = H / 2
            fun half(p: DoubleArray, g: Double): FloatArray = FloatArray(hw * hh) { i ->
                val x = 2 * (i % hw); val y = 2 * (i / hw)
                (0.25 * (min(p[y * W + x] * g, 1.0) + min(p[y * W + x + 1] * g, 1.0) +
                    min(p[(y + 1) * W + x] * g, 1.0) + min(p[(y + 1) * W + x + 1] * g, 1.0))).toFloat()
            }
            val a = half(prev, gain); val b = half(cur, 1.0)
            val m = b.average().toFloat().coerceAtLeast(1e-6f)
            for (i in a.indices) { a[i] /= m; b[i] /= m }
            pa = SparseFlow.pyramid(SparseFlow.Img(hw, hh, a), levels)
            pb = SparseFlow.pyramid(SparseFlow.Img(hw, hh, b), levels)
        }

        /** Grid cell [k]'s speed, px/s; NaN when no point could be tracked. */
        fun cellSpeed(k: Int): Double {
            val hc = CS / 2
            val x0 = (k % GX) * hc; val y0 = (k / GX) * hc
            val p = SparseFlow.corners(pb[0], x0.toDouble(), y0.toDouble(), (x0 + hc - 1).toDouble(), (y0 + hc - 1).toDouble(), pts)
            val mags = SparseFlow.track(pa, pb, p).filterNotNull().map { 2.0 * hypot(it[0], it[1]) }
            return if (mags.isEmpty()) Double.NaN else median(mags) / dtSec
        }
    }

    /** [speed]'s result from per-cell speeds [raw] (NaN = untracked) that cover every [need]
     *  cell: needed cells keep theirs, untracked needed cells take the median of the tracked
     *  ones (0 if none), all others are NaN. Returns the speeds and how many were tracked. */
    fun fillSpeeds(raw: DoubleArray, need: BooleanArray): Pair<DoubleArray, Int> {
        val v = DoubleArray(N) { if (need[it]) raw[it] else Double.NaN }
        val measured = (0 until N).count { need[it] && !v[it].isNaN() }
        val fill = if (measured > 0) median((0 until N).filter { need[it] && !v[it].isNaN() }.map { v[it] }) else 0.0
        for (k in 0 until N) if (need[k] && v[k].isNaN()) v[k] = fill
        return v to measured
    }

    /** Most grid cells the speed flow tracks per frame. The flow is the choice's cost (measured
     *  2026-10-26 on the phone: ~540 ms a frame with all 192 cells); the map only grows during a
     *  run, so without a cap it would come back to nearly every cell. */
    const val MAX_FLOW_CELLS = 32

    /** The cells whose speed is tracked: while the map is empty (uniform weights) an even 4 x 4
     *  sample of the grid; otherwise the [max] heaviest cells of the map. */
    fun flowCells(w: DoubleArray, max: Int = MAX_FLOW_CELLS): BooleanArray {
        val out = BooleanArray(N)
        if (w.all { it == w[0] }) {
            for (gy in 1 until GY step 3) for (gx in 2 until GX step 4) out[gy * GX + gx] = true
            return out
        }
        (0 until N).filter { w[it] > 0.0 }.sortedByDescending { w[it] }.take(max).forEach { out[it] = true }
        return out
    }

    /** Speed for every cell the map weights: tracked on [flowCells], every other weighted cell
     *  takes the median of the tracked ones (0 if none). Returns the speeds (NaN where the weight
     *  is 0), how many cells were tracked successfully, and how many were tried. */
    fun speedForMap(prev: DoubleArray, gain: Double, cur: DoubleArray, dtSec: Double,
                    w: DoubleArray): Triple<DoubleArray, Int, Int> {
        val fl = Flow(prev, gain, cur, dtSec)
        val sel = flowCells(w)
        return speedForMap(DoubleArray(N) { if (sel[it]) fl.cellSpeed(it) else Double.NaN }, w)
    }

    /** [speedForMap] from per-cell speeds [raw] ([Flow.cellSpeed], NaN = untracked) measured
     *  at least on [flowCells] of [w]; cells beyond those are ignored. */
    fun speedForMap(raw: DoubleArray, w: DoubleArray): Triple<DoubleArray, Int, Int> {
        val sel = flowCells(w)
        val (v, measured) = fillSpeeds(raw, sel)
        val got = (0 until N).filter { sel[it] && !v[it].isNaN() }.map { v[it] }
        val fill = if (got.isNotEmpty()) median(got) else 0.0
        for (k in 0 until N) if (w[k] > 0.0 && v[k].isNaN()) v[k] = fill
        return Triple(v, measured, sel.count { it })
    }

    /** Where cars were detected so far: per grid cell the covered area (in cell units) of every
     *  detection added, and the long sides of the boxes that touch it. */
    class ObjectMap {
        private val cover = DoubleArray(N)
        private val sides = Array(N) { ArrayList<Double>() }
        private val all = ArrayList<Double>()

        val total: Double get() = cover.sum()

        /** One detection, [x0, y0, x1, y1] in picture px. */
        fun add(b: DoubleArray) {
            val side = max(b[2] - b[0], b[3] - b[1])
            all.add(side)
            for (y in max(floor(b[1] / CS).toInt(), 0) until min(floor(b[3] / CS).toInt() + 1, GY)) {
                for (x in max(floor(b[0] / CS).toInt(), 0) until min(floor(b[2] / CS).toInt() + 1, GX)) {
                    val k = y * GX + x
                    cover[k] += max(0.0, min(b[2], (x + 1.0) * CS) - max(b[0], x * CS.toDouble())) *
                        max(0.0, min(b[3], (y + 1.0) * CS) - max(b[1], y * CS.toDouble())) / (CS * CS)
                    sides[k].add(side)
                }
            }
        }

        /** Grid weights summing to 1; uniform while the map is empty. */
        fun weights(): DoubleArray {
            val s = cover.sum()
            return if (s > 0) DoubleArray(N) { cover[it] / s } else DoubleArray(N) { 1.0 / N }
        }

        /** Typical car size per grid cell: median long side of the boxes touching it, else of
         *  all boxes, else [FIRST_SIZE]. */
        fun sizes(): DoubleArray {
            val med = if (all.isEmpty()) FIRST_SIZE else median(all)
            return DoubleArray(N) { if (sides[it].isEmpty()) med else median(sides[it]) }
        }
    }

    /**
     * The detector's tolerance curve (study s137l / s137z, measured without labels): chance of
     * detection per blur bin x brightness bin for boxes with little clipping, its variance, and
     * a factor per clipped-share bin. Each axis is given by its bins' lower edges; a value falls
     * in the last bin whose lower edge is <= it (the first bin below the first edge).
     *
     * Text format, one key per line followed by its numbers; '#' starts a comment line:
     *   blur_lo      NB lower edges (blur = speed x shutter / car size)
     *   bright_lo    ND lower edges (mean of min(L r, 1))
     *   clip_lo      NS lower edges (share of pixels with L r >= 0.98)
     *   p            NB x ND chances, blur-major
     *   var          NB x ND variances of p, blur-major
     *   clip_factor  NS factors
     */
    class Curve(
        val blurLo: DoubleArray, val brightLo: DoubleArray, val clipLo: DoubleArray,
        val p: DoubleArray, val v: DoubleArray, val clipFactor: DoubleArray, val note: String
    ) {
        init {
            require(p.size == blurLo.size * brightLo.size && v.size == p.size)
            require(clipFactor.size == clipLo.size)
        }

        val bins get() = p.size

        /** Flat index (blur-major) of the curve bin for [blur] and [bright]. */
        fun bin(blur: Double, bright: Double) = binOf(blurLo, blur) * brightLo.size + binOf(brightLo, bright)

        fun factor(clip: Double) = clipFactor[binOf(clipLo, clip)]

        companion object {
            fun binOf(lo: DoubleArray, x: Double): Int = max(lo.count { it <= x } - 1, 0)

            fun parse(text: String): Curve {
                val kv = HashMap<String, DoubleArray>()
                val notes = ArrayList<String>()
                for (line in text.lines()) {
                    val t = line.trim()
                    if (t.isEmpty()) continue
                    if (t.startsWith("#")) { notes += t.removePrefix("#").trim(); continue }
                    val parts = t.split(Regex("\\s+"))
                    kv[parts[0]] = DoubleArray(parts.size - 1) { parts[it + 1].toDouble() }
                }
                fun need(k: String) = requireNotNull(kv[k]) { "tolerance curve: '$k' missing" }
                return Curve(need("blur_lo"), need("bright_lo"), need("clip_lo"), need("p"),
                    need("var"), need("clip_factor"), notes.joinToString(" "))
            }
        }
    }

    /** E per lattice cell, the best cell, the move threshold, and the base for the next frame. */
    class Choice(val e: DoubleArray, val best: Int, val threshold: Double, val next: Int)

    /**
     * E_c = sum over grid cells of weight x curve(blur, brightness) x clip factor, with
     * blur = speed x shutter_c / car size. The base moves to the best cell only when E_best -
     * E_cur exceeds sqrt(sum over curve bins of (Wb_best - Wb_cur)^2 var), where Wb_c sums
     * weight x clip factor per curve bin. Grid cells of zero weight add nothing and are skipped.
     * [blurDen]: per shutter index, the denominator the blur is taken over (an image made of
     * tracking-summed reads blurs as one read; default: its own shutter).
     */
    fun choose(curve: Curve, st: Stats, speed: DoubleArray, w: DoubleArray, size: DoubleArray, cur: Int,
               blurDen: IntArray = DENS): Choice {
        val e = DoubleArray(25)
        val wb = Array(25) { DoubleArray(curve.bins) }
        for (c in 0 until 25) {
            val sh = 1.0 / blurDen[c % 5]
            for (k in 0 until N) {
                if (w[k] == 0.0) continue
                val i = curve.bin(speed[k] * sh / size[k], st.bright[c][k])
                val f = curve.factor(st.clip[c][k])
                e[c] += w[k] * curve.p[i] * f
                wb[c][i] += w[k] * f
            }
        }
        var best = 0
        for (c in 1 until 25) if (e[c] > e[best]) best = c
        var t = 0.0
        for (i in 0 until curve.bins) { val d = wb[best][i] - wb[cur][i]; t += d * d * curve.v[i] }
        val thr = sqrt(t)
        return Choice(e, best, thr, if (best != cur && e[best] - e[cur] > thr) best else cur)
    }

    // ---- second picture (app request 2026-11-26 section 2) ----

    /** How a second picture is made from reads already taken at the key setting. */
    enum class SecondPath(val tag: String) {
        /** The key read itself at another digital ratio (k = 1). */
        DIGITAL("digital"),
        /** k reads with no gap between exposures (1/60, 1/30) added as they are. */
        GAPFREE_SUM("gapfree_sum"),
        /** k reads with gaps (1/240, 1/120), the older ones moved onto the key, then added. */
        ALIGNED_SUM("aligned_sum"),
        /** Another read at the key's cell, detected on its own and merged by NMS. */
        OTHER_READ("other_read")
    }

    /** One candidate: lattice [cell] (the key's own for [SecondPath.OTHER_READ]), [k] reads, the
     *  three sums of its value (a = sum W P_key, m = sum W max(P_c - P_key, 0), i = sum W (1 - P_key)
     *  P_c), the [lambda] it was valued at, its value [em] = a + lambda m + (1 - lambda) i, and
     *  whether the reads at hand reach it. */
    class SecondCand(val cell: Int, val k: Int, val path: SecondPath, val a: Double, val m: Double, val i: Double,
                     val lambda: Double, val em: Double, val feasible: Boolean)

    /** [best]: the largest Em of all candidates; [pick]: the largest the reads at hand reach
     *  (null when none does); [note]: why they differ. */
    class SecondChoice(val cands: List<SecondCand>, val best: SecondCand?, val pick: SecondCand?, val note: String)

    /**
     * The second picture's cell (request 2026-11-26 section 2). Candidates: every cell the key read
     * and the reads before it at its setting reach (shutter the key's or up to [maxSteps] steps
     * longer: sums of k = 1, 2, 4 reads; any ISO; not the key's cell), and one other read at the
     * key's cell.
     *
     * P per grid cell = curve(blur, brightness) x clip factor, as [choose], where for candidate c
     *  - brightness: c's ([Stats.bright] of c, computed from the key picture);
     *  - blur: k = 1, the key read's shutter; a gap-free sum, k x the key's (c's own shutter); an
     *    aligned sum, one key read's plus [alignedExtraBlur] (car lengths);
     *  - clipped share: c's ([Stats.clip]), plus [rawSat] (the key read's RAW pixels at the white
     *    level) when c's exposure is below the key's by more than [CLIP]: those pixels sit at 1 in
     *    the key picture, so c's share no longer counts them, but no picture made from this read can
     *    bring them back (saturation inheritance). Pixels clipped only by the key's digital gain do
     *    come back and are not added.
     * The other read has P_c = P_key. Em = A + lambda M + (1 - lambda) I; k = 1 digital is always
     * valued at lambda = 1 (the key read's own noise). [readsAvail] = consecutive reads at the key's
     * setting up to and including the key; [otherRead] = another read at the key's cell exists.
     * Pick: the largest Em among reachable candidates; ties go to the larger k, then the ISO nearer
     * the key's, then the lower ISO.
     */
    fun second(curve: Curve, st: Stats, speed: DoubleArray, w: DoubleArray, size: DoubleArray, key: Int,
               rawSat: DoubleArray, gapFree: Boolean, readsAvail: Int, otherRead: Boolean,
               lambda: Double = 1.0, alignedExtraBlur: Double = 0.0, maxSteps: Int = 2): SecondChoice {
        val sk = key % 5
        fun p(blur: Double, bright: Double, clip: Double) = curve.p[curve.bin(blur, bright)] * curve.factor(clip)
        val pKey = DoubleArray(N) { x ->
            if (w[x] == 0.0) 0.0 else p(speed[x] / DENS[sk] / size[x], st.bright[key][x], st.clip[key][x])
        }
        val cands = ArrayList<SecondCand>()
        fun add(cell: Int, k: Int, path: SecondPath, pc: (Int) -> Double, feasible: Boolean) {
            var a = 0.0; var m = 0.0; var i = 0.0
            for (x in 0 until N) {
                if (w[x] == 0.0) continue
                val pk = pKey[x]; val q = pc(x)
                a += w[x] * pk; m += w[x] * max(q - pk, 0.0); i += w[x] * (1 - pk) * q
            }
            val lam = if (path == SecondPath.DIGITAL) 1.0 else lambda
            cands += SecondCand(cell, k, path, a, m, i, lam, a + lam * m + (1 - lam) * i, feasible)
        }
        for (c in 0 until 25) {
            val steps = c % 5 - sk
            if (c == key || steps < 0 || steps > maxSteps) continue
            val k = 1 shl steps
            val path = if (steps == 0) SecondPath.DIGITAL else if (gapFree) SecondPath.GAPFREE_SUM else SecondPath.ALIGNED_SUM
            val inherit = exposure(c) / exposure(key) < CLIP
            add(c, k, path, { x ->
                val blur = when (path) {
                    SecondPath.GAPFREE_SUM -> speed[x] / DENS[c % 5] / size[x]
                    SecondPath.ALIGNED_SUM -> speed[x] / DENS[sk] / size[x] + alignedExtraBlur
                    else -> speed[x] / DENS[sk] / size[x]
                }
                val clip = if (inherit) min(1.0, st.clip[c][x] + rawSat[x]) else st.clip[c][x]
                p(blur, st.bright[c][x], clip)
            }, k <= readsAvail)
        }
        add(key, 1, SecondPath.OTHER_READ, { x -> pKey[x] }, otherRead)
        val best = pickSecond(cands, key) { true }
        val pick = pickSecond(cands, key) { it.feasible }
        val note = when {
            best == null -> "no candidate"
            pick == null -> "no candidate the reads at hand reach"
            pick !== best -> "best ${Duel.ISOS[best.cell / 5]} x 1/${DENS[best.cell % 5]} (${best.path.tag}) needs " +
                "${best.k} reads, $readsAvail at hand" + if (best.path == SecondPath.OTHER_READ) " (no other read)" else ""
            else -> ""
        }
        return SecondChoice(cands, best, pick, note)
    }

    /** The candidate of [cands] that [ok] allows with the largest Em; ties go to the larger k, then
     *  the ISO nearer the key's ([key]), then the lower ISO. Null when [ok] allows none. */
    fun pickSecond(cands: List<SecondCand>, key: Int, ok: (SecondCand) -> Boolean): SecondCand? {
        fun better(x: SecondCand, y: SecondCand?): Boolean {
            if (y == null) return true
            if (x.em > y.em + 1e-12) return true
            if (x.em < y.em - 1e-12) return false
            if (x.k != y.k) return x.k > y.k
            val dx = kotlin.math.abs(x.cell / 5 - key / 5); val dy = kotlin.math.abs(y.cell / 5 - key / 5)
            if (dx != dy) return dx < dy
            return x.cell / 5 < y.cell / 5
        }
        var out: SecondCand? = null
        for (c in cands) if (ok(c) && better(c, out)) out = c
        return out
    }

    /**
     * The key read's RAW-saturated share per grid cell, from [bins] ([binsX] x [binsY] pairs of
     * saturated / all pixels over the un-oriented sensor of [sensorW] x [sensorH] pixels). Each bin
     * is placed by its centre: rotated by [orientation] (clockwise, as the formation does), divided
     * by 4 (each 4 x 4 sensor block is one picture pixel before scaling), times [scale], plus
     * [padX] / [padY] (the letterbox); the picture's grid starts at row [top] of the letterbox.
     */
    fun rawSatCells(bins: IntArray, binsX: Int, binsY: Int, sensorW: Int, sensorH: Int, orientation: Int,
                    scale: Double, padX: Double, padY: Double, top: Int): DoubleArray {
        val sat = DoubleArray(N); val all = DoubleArray(N)
        val deg = (orientation % 360 + 360) % 360
        for (by in 0 until binsY) for (bx in 0 until binsX) {
            val b = by * binsX + bx
            if (bins[2 * b + 1] == 0) continue
            val sx = (bx + 0.5) * sensorW / binsX; val sy = (by + 0.5) * sensorH / binsY
            val (ox, oy) = when (deg) {
                90 -> Pair(sensorH - sy, sx)
                180 -> Pair(sensorW - sx, sensorH - sy)
                270 -> Pair(sy, sensorW - sx)
                else -> Pair(sx, sy)
            }
            val px = ox / 4.0 * scale + padX; val py = oy / 4.0 * scale + padY - top
            val gx = floor(px / CS).toInt(); val gy = floor(py / CS).toInt()
            if (gx !in 0 until GX || gy !in 0 until GY) continue
            sat[gy * GX + gx] += bins[2 * b].toDouble(); all[gy * GX + gx] += bins[2 * b + 1].toDouble()
        }
        return DoubleArray(N) { if (all[it] > 0) sat[it] / all[it] else 0.0 }
    }

    fun median(v: List<Double>): Double {
        val s = v.sorted(); val m = s.size
        return if (m % 2 == 1) s[m / 2] else 0.5 * (s[m / 2 - 1] + s[m / 2])
    }
}
