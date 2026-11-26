package com.example.activeperception.acquire

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The second picture's choice (app request 2026-11-26 section 2): saturation inheritance, the
 *  value's three sums and lambda, what the reads at hand reach, and the RAW saturation grid. */
class HowToSenseSecondTest {
    private val n = HowToSense.N
    private fun flat(level: Int) = IntArray(HowToSense.W * HowToSense.H) { (0xFF shl 24) or (level shl 16) or (level shl 8) or level }
    private val w = DoubleArray(n) { 1.0 / n }
    private val size = DoubleArray(n) { 60.0 }
    private val still = DoubleArray(n)

    /** One blur bin; brightness bins dark / good / over; clipped half or more: factor [hiClip]. */
    private fun curve(hiClip: Double) = HowToSense.Curve.parse("""
        blur_lo 0
        bright_lo 0 0.1 0.9
        clip_lo 0 0.5
        p 0.1 0.8 0.2
        var 0 0 0
        clip_factor 1 $hiClip
    """.trimIndent())

    @Test fun rawSaturatedPixelsStayClippedWhenTheIsoIsLowered() {
        val pic = HowToSense.picture(flat(255))                 // every pixel at 1 in the key picture
        val key = HowToSense.cell(4, 0)                         // ISO 1600, 1/240
        val st = HowToSense.stats(pic, key)
        val c = curve(0.0)
        // Clipped only by the key's digital gain: lowering the ISO brings the pixels back.
        val digitalOnly = HowToSense.second(c, st, still, w, size, key, DoubleArray(n), gapFree = false,
            readsAvail = 1, otherRead = false)
        val pick = digitalOnly.pick
        assertNotNull(pick)
        assertEquals(HowToSense.SecondPath.DIGITAL, pick!!.path)
        assertEquals(HowToSense.cell(3, 0), pick.cell)          // the nearest lower ISO among equals
        assertTrue(pick.m > 0.5)
        // Saturated in the RAW: no lower ISO brings them back, so no candidate gains.
        val rawSat = HowToSense.second(c, st, still, w, size, key, DoubleArray(n) { 1.0 }, gapFree = false,
            readsAvail = 1, otherRead = false)
        for (x in rawSat.cands) if (x.path == HowToSense.SecondPath.DIGITAL) assertEquals(0.0, x.m, 1e-12)
    }

    @Test fun valueIsASumOfThreeTermsAndDigitalStaysAtLambdaOne() {
        val pic = HowToSense.picture(flat(60))
        val key = HowToSense.cell(1, 1)                         // ISO 200, 1/120
        val st = HowToSense.stats(pic, key)
        val c = curve(1.0)
        val lam = 0.3
        val ch = HowToSense.second(c, st, still, w, size, key, DoubleArray(n), gapFree = false,
            readsAvail = 4, otherRead = true, lambda = lam)
        for (x in ch.cands) {
            val l = if (x.path == HowToSense.SecondPath.DIGITAL) 1.0 else lam
            assertEquals(l, x.lambda, 0.0)
            assertEquals(x.a + l * x.m + (1 - l) * x.i, x.em, 1e-12)
        }
        val other = ch.cands.single { it.path == HowToSense.SecondPath.OTHER_READ }
        assertEquals(0.0, other.m, 0.0)                          // P_c = P_key
        assertEquals(other.i, other.a * (1 - other.a), 1e-12)    // uniform P_key: sum W (1 - P) P
        // Longer shutters with gaps are aligned sums of 2 and 4 reads.
        assertTrue(ch.cands.any { it.path == HowToSense.SecondPath.ALIGNED_SUM && it.k == 2 })
        assertTrue(ch.cands.any { it.path == HowToSense.SecondPath.ALIGNED_SUM && it.k == 4 })
    }

    @Test fun onlyTheReadsAtHandAreReachable() {
        val pic = HowToSense.picture(flat(12))                  // dark: more light is better
        val key = HowToSense.cell(0, 2)                         // ISO 100, 1/60
        val st = HowToSense.stats(pic, key)
        val c = curve(1.0)
        val ch = HowToSense.second(c, st, still, w, size, key, DoubleArray(n), gapFree = true,
            readsAvail = 2, otherRead = true)
        assertTrue(ch.cands.filter { it.k == 4 }.all { !it.feasible })
        assertTrue(ch.cands.filter { it.k > 1 }.all { it.path == HowToSense.SecondPath.GAPFREE_SUM })
        val pick = ch.pick!!
        assertTrue(pick.feasible)
        assertTrue(pick.k <= 2)
        assertFalse(pick.cell == key && pick.path != HowToSense.SecondPath.OTHER_READ)
    }

    @Test fun bandedStatsEqualTheWholePicture() {
        val pic = DoubleArray(HowToSense.W * HowToSense.H) { ((it * 7919) % 1000) / 1000.0 }
        val base = HowToSense.cell(2, 1)
        val whole = HowToSense.stats(pic, base)
        val band = HowToSense.H / 4
        val split = HowToSense.mergeStats((0 until 4).map { HowToSense.statsSums(pic, base, it * band until (it + 1) * band) })
        for (c in 0 until 25) for (k in 0 until n) {
            assertEquals(whole.bright[c][k], split.bright[c][k], 1e-12)
            assertEquals(whole.clip[c][k], split.clip[c][k], 1e-12)
        }
    }

    @Test fun rawSaturationLandsOnThePictureGrid() {
        val bx = 64; val by = 48
        val bins = IntArray(2 * bx * by) { if (it % 2 == 1) 1000 else 0 }
        bins[0] = 100                                           // bin (0, 0): 100 of 1000 saturated
        val scale = 640.0 / 1020
        val cells = HowToSense.rawSatCells(bins, bx, by, 4080, 3060, 0, scale, 0.0, 80.0, 80)
        // Grid cell 0 (40 px) spans 255 sensor px: 4 x 4 bins of 63.75 px.
        assertEquals(100.0 / 16000, cells[0], 1e-12)
        assertEquals(0.0, cells[1], 0.0)
    }
}
