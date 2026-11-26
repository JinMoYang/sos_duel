package com.example.activeperception

import android.util.Log
import okhttp3.Call
import okhttp3.Callback
import okhttp3.ConnectionPool
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * Async cloud offload: JPEG-encode a frame, POST it to the lab GPU detect server, and log
 * the round-trip plus staleness when the reply lands. Never blocks the capture loop.
 *
 * Writes three files into the run dir: `offload_log.csv` (one row per attempt),
 * `cloud_dets.jsonl` (raw boxes/confs per OK response, for offline accuracy + trigger-policy
 * ablation), and `offload_meta.json` (the config the CSV rows omit).
 *
 * OkHttp callbacks run on its dispatcher pool, so both file appends are lock-guarded.
 */
class OffloadClient(
    private val serverUrl: String,        // e.g. "http://147.46.244.63:8000"
    logDir: File,                         // same run dir as frames.csv
    private val regime: String,           // network regime label; server applies the delay
    private val currentFrame: () -> Int   // live frame id, for staleness
) {
    private val client = OkHttpClient.Builder()
        // 10 s (was 2 s, 2026-11-27): the lab server stalled for seconds and 2 s connects failed.
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(20, TimeUnit.SECONDS)
        .connectionPool(ConnectionPool(8, 5, TimeUnit.MINUTES))
        // At most 32 requests on the wire; the rest wait in OkHttp's queue. Each request's
        // holder (its tag) gets the moment its headers start going out (t_wire_ns).
        .dispatcher(okhttp3.Dispatcher().apply { maxRequests = 32; maxRequestsPerHost = 32 })
        .eventListener(object : okhttp3.EventListener() {
            override fun requestHeadersStart(call: Call) {
                call.request().tag(LongArray::class.java)?.let { if (it[0] == 0L) it[0] = android.os.SystemClock.elapsedRealtimeNanos() }
            }
        })
        .build()
    private val octet = "application/octet-stream".toMediaType()

    private val inFlight = AtomicInteger(0)
    /** Backpressure cap on outstanding requests (32 from 2026-11-27: every output is sent and
     *  recorded; a 1-5 s Wi-Fi stall on the Limo filled the old cap of 8 and dropped 4.6% of the
     *  outputs, now they wait and go late, with their own sent / received times; drops are logged). */
    var maxInFlight = 200

    private val logFile = File(logDir, "offload_log.csv")
    private val logLock = Any()
    private val detsFile = File(logDir, "cloud_dets.jsonl")
    private val detsLock = Any()
    private val metaFile = File(logDir, "offload_meta.json")

    init {
        // injected_ms = server-applied artificial delay for the regime; regime = the label
        // echoed back by the server, which may differ from the one requested.
        if (!logFile.exists()) logFile.writeText(
            "sent_epoch_ms,recv_epoch_ms,frame_id,current_frame,staleness," +
            "bytes,roundtrip_ms,server_ms,infer_ms,injected_ms,regime,n_cloud_det,ok," +
            "method,read_ts_ns,t_output_ns,t_queued_ns,t_sent_ns,t_recv_ns,net_ms,t_wire_ns\n")
        if (!detsFile.exists()) detsFile.createNewFile()
        writeMeta()
    }

    private fun writeMeta() {
        val meta = JSONObject()
            .put("server_url", serverUrl)
            .put("regime", regime)
            .put("max_in_flight", maxInFlight)
            .put("jpeg_quality", JPEG_QUALITY)
            .put("connect_timeout_s", 10)
            .put("read_timeout_s", 20)
            .put("connection_pool_max", 8)
            .put("use", "record only (2026-11-27): the reply never changes the method's output or timing")
            .put("queue", "up to $maxInFlight outstanding, at most 32 on the wire; t_sent_ns = handed to the " +
                "client, t_wire_ns = its headers started going out (after any wait in the queue)")
            .put("clock", "t_*_ns on SystemClock.elapsedRealtimeNanos, the clock of frames.csv, ticks.jsonl and " +
                "the sensor timestamps (read_ts_ns); t_output_ns the output's decided time, t_queued_ns when the " +
                "picture was handed over for JPEG encoding, t_sent_ns when the request was enqueued, t_recv_ns when " +
                "the reply arrived; net_ms = roundtrip_ms - server_ms (the network share, for post-hoc latency models)")
            .put("picture", "the output's 640 letterbox detector input (as img/), JPEG quality $JPEG_QUALITY; " +
                "SoS: its key picture")
        metaFile.writeText(meta.toString(2))
    }

    /** What the sent picture is: the output's method, its read's sensor time, the output's decided
     *  time and when the picture was handed over (all elapsedRealtimeNanos). */
    class SendMeta(val method: String, val readTs: Long, val tOutputNs: Long, val tQueuedNs: Long)

    data class CloudResult(
        val frameId: Int, val boxes: List<FloatArray>, val confs: List<Float>,
        val serverMs: Double, val roundtripMs: Double, val staleness: Int
    )

    /** Prime the keep-alive connection (call once, off the UI thread). */
    fun warmConnection() {
        try {
            client.newCall(Request.Builder().url("$serverUrl/health").build())
                .execute().use { /* ignore */ }
        } catch (_: IOException) { Log.w("Offload", "server not reachable at $serverUrl") }
    }

    /**
     * Fire-and-forget offload. Returns false if dropped by backpressure.
     * [onResult] runs on a background thread ~k frames later; the CSV row is logged either way.
     */
    fun offload(frameId: Int, jpeg: ByteArray, onResult: ((CloudResult) -> Unit)? = null,
                meta: SendMeta? = null): Boolean {
        val wire = LongArray(1)
        fun tail(tSent: Long, tRecv: Long, net: Double) = listOf(meta?.method ?: "", meta?.readTs ?: -1L,
            meta?.tOutputNs ?: -1L, meta?.tQueuedNs ?: -1L, tSent, tRecv, if (net.isNaN()) "" else "%.2f".format(net),
            if (wire[0] > 0L) wire[0] else "")
        if (inFlight.get() >= maxInFlight) {
            val now = android.os.SystemClock.elapsedRealtimeNanos()
            logRow(System.currentTimeMillis(), 0, frameId, currentFrame(), -1,
                   jpeg.size, 0.0, 0.0, 0.0, 0.0, regime, 0, "dropped", tail(now, -1L, Double.NaN))
            return false
        }
        inFlight.incrementAndGet()
        val sentMs = System.currentTimeMillis()
        val tSend = System.nanoTime()
        val tSentNs = android.os.SystemClock.elapsedRealtimeNanos()
        val req = Request.Builder()
            .url("$serverUrl/detect")
            .header("X-Frame-Id", frameId.toString())
            .header("X-Regime", regime)
            .tag(LongArray::class.java, wire)
            .post(jpeg.toRequestBody(octet))
            .build()
        client.newCall(req).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                inFlight.decrementAndGet()
                logRow(sentMs, System.currentTimeMillis(), frameId, currentFrame(), -1,
                       jpeg.size, 0.0, 0.0, 0.0, 0.0, regime, 0, "fail",
                       tail(tSentNs, android.os.SystemClock.elapsedRealtimeNanos(), Double.NaN))
            }
            override fun onResponse(call: Call, response: Response) {
                // The decrement MUST be in a finally. Anything thrown while parsing the body
                // (non-JSON error page, malformed box array) would otherwise leak a permit;
                // after maxInFlight such responses the backpressure check refuses every later
                // frame and offload stops for the rest of the run, silently.
                try {
                    response.use { resp ->
                        val tRecv = System.nanoTime()
                        val tRecvNs = android.os.SystemClock.elapsedRealtimeNanos()
                        val rtMs = (tRecv - tSend) / 1e6
                        val recvMs = System.currentTimeMillis()
                        val j = JSONObject(resp.body?.string() ?: "{}")
                        val ba = j.optJSONArray("boxes"); val ca = j.optJSONArray("confs")
                        val cla = j.optJSONArray("classes") ?: j.optJSONArray("class_ids")
                        val boxes = ArrayList<FloatArray>(); val confs = ArrayList<Float>()
                        if (ba != null) for (i in 0 until ba.length()) {
                            val b = ba.getJSONArray(i)
                            boxes.add(floatArrayOf(b.getDouble(0).toFloat(), b.getDouble(1).toFloat(),
                                                   b.getDouble(2).toFloat(), b.getDouble(3).toFloat()))
                            confs.add(ca?.getDouble(i)?.toFloat() ?: 0f)
                        }
                        val cur = currentFrame()
                        val staleness = cur - frameId
                        val srv = j.optDouble("server_ms", 0.0)
                        val injected = j.optDouble("injected_ms", 0.0)
                        // Logged separately from the requested regime so the two can be
                        // cross-checked offline.
                        val regimeEcho = j.optString("regime", "")
                        logRow(sentMs, recvMs, frameId, cur, staleness,
                               jpeg.size, rtMs, srv, j.optDouble("infer_ms", 0.0),
                               injected, regimeEcho.ifBlank { regime }, boxes.size, "ok",
                               tail(tSentNs, tRecvNs, rtMs - srv))
                        // Raw JSONArrays pass straight through to preserve the server's
                        // coordinate space and class-id encoding.
                        val rec = JSONObject()
                            .put("frame_id", frameId)
                            .put("sent_ms", sentMs)
                            .put("recv_ms", recvMs)
                            .put("staleness", staleness)
                            .put("server_ms", srv)
                            .put("roundtrip_ms", rtMs)
                            .put("injected_ms", injected)
                            .put("regime", regimeEcho.ifBlank { regime })
                            .put("method", meta?.method ?: "").put("read_ts_ns", meta?.readTs ?: -1L)
                            .put("t_output_ns", meta?.tOutputNs ?: -1L).put("t_queued_ns", meta?.tQueuedNs ?: -1L)
                            .put("t_sent_ns", tSentNs).put("t_recv_ns", tRecvNs).put("net_ms", rtMs - srv)
                            .put("t_wire_ns", if (wire[0] > 0L) wire[0] else org.json.JSONObject.NULL)
                            .put("bytes", jpeg.size)
                            .put("boxes", ba ?: JSONArray())
                            .put("confs", ca ?: JSONArray())
                            .put("class_ids", cla ?: JSONArray())
                        appendDetsLine(rec.toString())
                        onResult?.invoke(CloudResult(frameId, boxes, confs, srv, rtMs, staleness))
                    }
                } catch (e: Exception) {
                    // Reached the server but the reply was unusable. Distinct from "fail"
                    // (transport error) so the two are separable in offload_log.csv.
                    Log.w("Offload", "bad response for frame $frameId: ${e.message}")
                    logRow(sentMs, System.currentTimeMillis(), frameId, currentFrame(), -1,
                           jpeg.size, 0.0, 0.0, 0.0, 0.0, regime, 0, "bad_response",
                           tail(tSentNs, android.os.SystemClock.elapsedRealtimeNanos(), Double.NaN))
                } finally {
                    inFlight.decrementAndGet()
                }
            }
        })
        return true
    }

    private fun logRow(sent: Long, recv: Long, fid: Int, cur: Int, stale: Int,
                       bytes: Int, rt: Double, srv: Double, inf: Double,
                       injected: Double, regimeStr: String, ndet: Int, ok: String,
                       extra: List<Any> = emptyList()) {
        synchronized(logLock) {
            logFile.appendText(
                "$sent,$recv,$fid,$cur,$stale,$bytes,${"%.2f".format(rt)}," +
                "${"%.2f".format(srv)},${"%.2f".format(inf)},${"%.2f".format(injected)}," +
                "$regimeStr,$ndet,$ok${if (extra.isEmpty()) "" else "," + extra.joinToString(",")}\n")
        }
    }

    private fun appendDetsLine(jsonLine: String) {
        synchronized(detsLock) { detsFile.appendText("$jsonLine\n") }
    }

    companion object {
        /** Applied by the caller when encoding; kept here so it is also recorded in
         *  offload_meta.json from a single source. */
        const val JPEG_QUALITY = 85
    }
}
