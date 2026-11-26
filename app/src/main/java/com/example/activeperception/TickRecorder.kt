package com.example.activeperception

import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.example.activeperception.acquire.RawFrame
import org.json.JSONArray
import org.json.JSONObject

/**
 * Tick record (app request 2026-11-26 §3): on a clock of its own, every [periodNs] from the run's
 * start, whatever the method does,
 *  (a) the newest read that has reached the app at that instant, formed as the methods form their
 *      output pictures (one read, its own digital ratio, the same native fill and 640 letterbox) and
 *      saved as a JPEG, with its sensor timestamp and setting;
 *  (b) the newest output decided by that instant: every box (class, conf, xyxy in the output's own
 *      box space), its time and the sensor timestamp of the read it used.
 * When (a)'s read is (b)'s read, the tick points at the output's own picture instead of saving a
 * second one (same_read). A tick whose read is the previous tick's points at that tick's picture.
 *
 * The method is not touched: the newest read comes from the capture layer ([TickSource]), the
 * outputs are handed in by the controller ([publish]). Reads are decoded once and shared with the
 * method (a read the method takes later is not decoded again). (b) is settled [lagNs] after the
 * tick so that an output decided just before it but logged just after is not missed.
 *
 * ticks.jsonl, one line per tick; pictures img/tick_NNNNNN.jpg.
 */
class TickRecorder(
    private val logger: MeasurementLogger,
    private val former: ParallelRawCandidateSource,
    private val startNs: Long,
    private val periodNs: Long,
    private val source: () -> TickSource?,
    private val jpegQuality: Int = 95,
    private val lagNs: Long = 300_000_000L
) {
    /** One read for the tick: [frame] decodes it (once, shared) or returns null when it is gone. */
    class TickRead(val ts: Long, val isoNominal: Int, val isoAnalog: Int, val expUs: Long, val ratio: Double,
                   val key: String, private val get: () -> RawFrame?) {
        fun frame(): RawFrame? = get()
    }

    fun interface TickSource { fun newest(): TickRead? }

    /** One output as the tick record sees it. */
    class Out(val frame: Int, val tNs: Long, val readTs: Long, val dets: JSONArray, val img: String, val note: String = "")

    private val outs = ArrayDeque<Out>()
    private val outLock = Any()

    /** An output, at the moment it is decided ([Out.tNs] on [SystemClock.elapsedRealtimeNanos]). */
    fun publish(o: Out) {
        synchronized(outLock) {
            outs.addLast(o)
            while (outs.size > 256) outs.removeFirst()
        }
    }

    private class Pending(val n: Int, val tNs: Long, val read: TickRead?, var bmp: Bitmap?, val photoNote: String,
                          val sameAsPrevTick: Int, val formMs: Double, val decodeMs: Double)

    private val pending = ArrayDeque<Pending>()
    @Volatile private var running = true
    private var lastReadTs = Long.MIN_VALUE
    private var lastTickWithPhoto = -1
    private val pathByTick = HashMap<Int, String>()
    var ticks = 0; private set
    var missing = 0; private set
    var sameRead = 0; private set
    var saved = 0; private set

    private val thread = Thread({ loop() }, "sos-tick")

    fun start() { thread.start() }

    fun stop() {
        running = false
        thread.interrupt()
        runCatching { thread.join(3000) }
        // Settle every tick still waiting: all outputs up to now are in.
        synchronized(pending) { while (pending.isNotEmpty()) settle(pending.removeFirst()) }
    }

    private fun loop() {
        var n = 0
        try {
            while (running) {
                val t = startNs + n * periodNs
                val lead = t - SystemClock.elapsedRealtimeNanos()
                if (lead > 0) Thread.sleep(lead / 1_000_000, (lead % 1_000_000).toInt())
                val now = SystemClock.elapsedRealtimeNanos()
                if (now - t > periodNs) {
                    // Too late to say which read was newest at t: count it missing, keep the clock.
                    synchronized(pending) { pending.addLast(Pending(n, t, null, null, "tick thread late", -1, 0.0, 0.0)) }
                    n++
                    continue
                }
                val r = runCatching { source()?.newest() }.getOrNull()
                var bmp: Bitmap? = null
                var note = ""
                var same = -1
                var decMs = 0.0; var formMs = 0.0
                if (r == null) note = "no read"
                else if (r.ts == lastReadTs && lastTickWithPhoto >= 0) same = lastTickWithPhoto
                else {
                    val t0 = System.nanoTime()
                    val fr = runCatching { r.frame() }.getOrNull()
                    decMs = (System.nanoTime() - t0) / 1e6
                    if (fr == null) note = "read released before the tick could decode it"
                    else {
                        val t1 = System.nanoTime()
                        bmp = runCatching {
                            val tensor = former.formLanesTensor(listOf(listOf(fr)), doubleArrayOf(r.ratio))
                            former.selectedTensorBitmap(tensor, 0)
                        }.onFailure { Log.w(TAG, "tick picture failed", it) }.getOrNull()
                        formMs = (System.nanoTime() - t1) / 1e6
                        if (bmp == null) note = "forming failed"
                    }
                }
                if (r != null && (bmp != null || same >= 0)) {
                    if (bmp != null) { lastReadTs = r.ts; lastTickWithPhoto = n }
                }
                synchronized(pending) { pending.addLast(Pending(n, t, r, bmp, note, same, formMs, decMs)) }
                // Settle ticks old enough that their outputs are surely in.
                val settleBefore = SystemClock.elapsedRealtimeNanos() - lagNs
                synchronized(pending) {
                    while (pending.isNotEmpty() && pending.first().tNs <= settleBefore) settle(pending.removeFirst())
                }
                n++
            }
        } catch (_: InterruptedException) {
        } catch (e: Throwable) {
            Log.e(TAG, "tick record stopped", e)
        }
    }

    private fun settle(p: Pending) {
        ticks++
        val out = synchronized(outLock) { outs.lastOrNull { it.tNs <= p.tNs } }
        val r = p.read
        val sameAsOut = r != null && out != null && out.readTs == r.ts
        var path: String? = null
        var note = p.photoNote
        when {
            sameAsOut -> { path = out!!.img.ifEmpty { null }; sameRead++; p.bmp = null; if (path != null) pathByTick[p.n] = path }
            p.sameAsPrevTick >= 0 -> { path = pathByTick[p.sameAsPrevTick]; if (path == null) note = "previous tick's picture missing" }
            p.bmp != null -> {
                path = logger.saveJpegAsync("tick_%06d".format(p.n), p.bmp!!, jpegQuality)
                saved++
                pathByTick[p.n] = path
            }
        }
        if (path == null) missing++
        // Keep the lookup small: ticks older than a few seconds are never referenced again.
        if (pathByTick.size > 200) pathByTick.keys.filter { it < p.n - 100 }.forEach { pathByTick.remove(it) }
        val o = JSONObject().put("tick", p.n).put("t_tick_ns", p.tNs)
            .put("read", if (r == null) JSONObject.NULL else JSONObject().put("sensor_ts", r.ts).put("iso", r.isoNominal)
                .put("iso_analog", r.isoAnalog).put("exposure_us", r.expUs).put("digital_ratio", r.ratio).put("key", r.key))
            .put("photo", path ?: JSONObject.NULL)
            .put("photo_note", if (path == null) note.ifEmpty { "no picture" } else JSONObject.NULL)
            .put("same_read_as_output", sameAsOut)
            .put("same_read_as_tick", if (p.sameAsPrevTick >= 0) p.sameAsPrevTick else JSONObject.NULL)
            .put("decode_ms", Math.round(p.decodeMs * 10) / 10.0).put("form_ms", Math.round(p.formMs * 10) / 10.0)
            .put("output", if (out == null) JSONObject.NULL else JSONObject().put("frame", out.frame)
                .put("t_output_ns", out.tNs).put("read_ts", out.readTs).put("img", out.img)
                .put("note", out.note).put("dets", out.dets))
        logger.jsonl("ticks", o)
    }

    fun summary(): JSONObject = JSONObject().put("ticks", ticks).put("missing_photo", missing)
        .put("same_read_as_output", sameRead).put("saved_pictures", saved)

    companion object {
        private const val TAG = "TickRecorder"
    }
}
