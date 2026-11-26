package com.example.activeperception

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Paint
import android.os.Build
import android.os.SystemClock
import com.example.activeperception.acquire.StepResult
import com.example.activeperception.acquire.plan as acquirePlan
import com.example.activeperception.acquire.CandidateSource
import com.example.activeperception.acquire.Detection
import com.example.activeperception.acquire.Detector
import com.example.activeperception.acquire.Grid
import com.example.activeperception.acquire.CrossExposureRouter
import com.example.activeperception.acquire.RoutingDecision
import com.example.activeperception.acquire.RawFrame
import com.example.activeperception.acquire.BurstAlign
import com.example.activeperception.acquire.CarPrior
import com.example.activeperception.acquire.NaeFeatures
import com.example.activeperception.acquire.NaeSnap
import com.example.activeperception.acquire.NaeTrainer
import com.example.activeperception.acquire.NelderMead
import com.example.activeperception.acquire.NeuralAeNet
import com.example.activeperception.acquire.RegimeClassifier
import com.example.activeperception.acquire.ShinMetric
import com.example.activeperception.acquire.Signal
import com.example.activeperception.acquire.V3Cause as V
import com.example.activeperception.acquire.Duel
import com.example.activeperception.acquire.HowToSense
import com.example.activeperception.acquire.SparseFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future

/**
 * Tie-break used by Proposed when sum_conf is 0 on every candidate.
 *
 * ENTROPY        Shannon entropy of the luminance histogram. Brightness-biased: in dim
 *                scenes it picks the brightest cell regardless of blur.
 * LAPLACIAN_VAR  Variance of the 5-point Laplacian. Penalizes blur, but Lap² still scales
 *                with absolute brightness.
 * TENENGRAD_NORM Σ|∇I|² / Σ I² via Sobel. Brightness-invariant since both sums scale
 *                identically, and blur still costs gradient per unit brightness.
 * CRETE_ROFFET   Crete et al. 2007 perceptual blur metric.
 * SAFE_CELL      No image metric at all. With no detection anywhere the SNR is too low for
 *                a metric to discriminate, so pick by brightness target on the motion-safe
 *                shutter row instead.
 */
enum class FallbackMetric { ENTROPY, LAPLACIAN_VAR, TENENGRAD_NORM, CRETE_ROFFET, SAFE_CELL }

/** Budget probe ([MeasurementController.runBudgetProbe]): reads per queued burst, outputs per
 *  pattern, newest reads kept for the analysis thread, and the lane patterns tried. */
private const val BUDGET_BURST = 6
private const val BUDGET_OUTPUTS = 12
private const val BUDGET_RING = 8
private val BUDGET_PATTERNS = listOf(listOf(1), listOf(2), listOf(4), listOf(6), listOf(1, 1), listOf(2, 1),
    listOf(2, 2), listOf(3, 3), listOf(1, 1, 1), listOf(2, 2, 2), listOf(1, 1, 1, 1), List(6) { 1 })
private typealias BudgetRead = Pair<RawFrame, RawSensorCapturer.RawMeta>

/** Switch probe ([MeasurementController.runSwitchProbe]): a request queue, [b] reads a request and
 *  [q] requests queued; q = 0: one request at a time, sent 20-60 ms after the previous read is in
 *  hand (the camera's own latency, nothing ahead). Still-capture template (runAddl's) unless
 *  [preview] (the parallel stream's). */
private data class SwitchMode(val b: Int, val q: Int, val preview: Boolean = false, val repeat: Boolean = false,
                               val suffix: String = "",
                               /** The two exposures alternated, and the time between switches. */
                               val exposures: List<Int> = listOf(4167, 8333), val switchMs: Int = 400,
                               /** > 0: the parallel stream the baselines use ([RawSensorCapturer.startParallel])
                                *  at this depth, instead of a queue of ours. */
                               val parallel: Int = 0,
                               /** With [parallel]: the stream on the repeating request instead of the legacy queue. */
                               val parallelRepeating: Boolean = false,
                               /** Repeating at exposures[0]; instead of switching, one request at
                                *  exposures[1] is sent alongside every switchMs (a probe read). */
                               val insert: Boolean = false) {
    val name: String get() = when {
        parallel > 0 -> if (parallelRepeating) "parallel_rep" else "parallel$parallel"
        insert -> "repeat_insert"
        repeat -> "repeat"
        q == 0 -> "alone"
        else -> "b${b}_q$q"
    } + (if (preview) "_preview" else "") + suffix
}
/** Repeating request ([repeat]): no queue of ours; the camera reads at the last setting until a
 *  new one replaces it ([RawSensorCapturer.setRepeating]). (3, 3) is runAddl's queue. Runs on
 *  2026-10-31: switch_probe1 tried alone, (1, 1-4, 6), (3, 1-3); switch_probe2/3 compared the
 *  repeating request with (1, 4) and (3, 3); switch_probe4 the repeating request at long
 *  exposures, the baselines' legacy stream (depth 3, and 5) and a probe read sent into a
 *  repeating stream; this one the baselines' stream on the repeating request (parallel_rep).
 *  Each mode runs SWITCH_MODE_MS. */
private val SWITCH_MODES = listOf(
    SwitchMode(1, 0, parallel = 1, parallelRepeating = true),
    SwitchMode(1, 0, parallel = 1, parallelRepeating = true, exposures = listOf(16667, 33333), switchMs = 500,
        suffix = "_60_30"),
    SwitchMode(1, 0, repeat = true))
private const val SWITCH_MODE_MS = 10_000L

/** Additional-exposure check ([MeasurementController.runAddl]): reads per queued burst, bursts
 *  queued (a new key setting reaches the sensor within about ADDL_BURST x ADDL_QUEUED reads),
 *  newest reads kept, and the output period. */
private const val ADDL_BURST = 3
private const val ADDL_QUEUED = 3
private const val ADDL_RING = 10
private const val ADDL_PERIOD_MS = 100L
/** SoS (deadline first, app request 2026-11-26), recorded in its manifests. */
private const val SOS_VERSION = "2026-11-26: deadline first (key output at once; the second picture only if its " +
    "predicted cost fits the slot, discarded if late), second cell by Em over the cells the key's reads reach " +
    "(lambda, saturation inheritance, other-read candidate), no waiting for a setting switch"
/** Second-picture cost start values, ms, per "path/k", until [SOS_COST_MIN] costs are in (desk estimates). */
private val SOS_COST_START_MS = mapOf("digital/1" to 25.0, "other_read/1" to 35.0, "gapfree_sum/2" to 35.0,
    "gapfree_sum/4" to 45.0, "aligned_sum/2" to 55.0, "aligned_sum/4" to 100.0)
private const val SOS_COST_WINDOW = 20
private const val SOS_COST_MIN = 5
/** [MeasurementController.runSense]'s version: the app spec it follows (manifest, decisions.jsonl). */
private const val SENSE_VERSION = "2026-11-04: key newest, key + 2-read sum after a key trace (aligned only across a gap), NMS union, CarPrior, choice off path"
/** [MeasurementController.runSense]: reads at most this far apart (previous end to next start) are
 *  gap-free and summed as they are; the S26's 1/60 and 1/30 reads are ~0.08 ms apart, its 1/120 ~8 ms
 *  (the RayNeo app's threshold, 1.5 ms). */
private const val SENSE_GAPFREE_NS = 1_500_000L

/** Fast PhysSweep ([MeasurementController.runPhysSweepFast]): sweep cells visited a window, next to
 *  the output's read (the detector fits 4 images in a 100 ms window). */
private const val PHYS_FAST_CANDIDATES = 3
/** Fast PhysSweep's queued requests kept outstanding (10-31 switch probe: 3 left the sensor ~40%
 *  idle, 5 about 2%). */
private const val PHYS_FAST_DEPTH = 5

/**
 * Who chooses (iso, exposure) in the AE / AE_quant modes.
 * PHONE is the HAL's CONTROL_AE_MODE_ON — vendor-tuned and closed. CUSTOM_BRIGHTNESS is
 * [CustomAeBrightness], which is deterministic and reproducible. Quantization in AE_quant
 * is identical either way; only the upstream decision differs.
 */
enum class AeStrategy { PHONE, CUSTOM_BRIGHTNESS }

fun AeStrategy.tag(): String = when (this) {
    AeStrategy.PHONE -> "phone"
    AeStrategy.CUSTOM_BRIGHTNESS -> "custom"
}

/** Short run-dir suffix. */
fun FallbackMetric.tag(): String = when (this) {
    FallbackMetric.ENTROPY -> "ent"
    FallbackMetric.LAPLACIAN_VAR -> "lap"
    FallbackMetric.TENENGRAD_NORM -> "ten"
    FallbackMetric.CRETE_ROFFET -> "cre"
    FallbackMetric.SAFE_CELL -> "safe"
}
/** Status-tag display char. */
fun FallbackMetric.shortTag(): String = when (this) {
    FallbackMetric.ENTROPY -> "E"
    FallbackMetric.LAPLACIAN_VAR -> "L"
    FallbackMetric.TENENGRAD_NORM -> "T"
    FallbackMetric.CRETE_ROFFET -> "C"
    FallbackMetric.SAFE_CELL -> "S"
}
/** Value written into the candidates.csv `tie_break` column when this strategy was used. */
fun FallbackMetric.tieBreakName(): String = when (this) {
    FallbackMetric.ENTROPY -> "entropy"
    FallbackMetric.LAPLACIAN_VAR -> "laplacian"
    FallbackMetric.TENENGRAD_NORM -> "tenengrad"
    FallbackMetric.CRETE_ROFFET -> "crete_roffet"
    FallbackMetric.SAFE_CELL -> "safe_cell"
}

/**
 * Drives every measurement mode (Fixed | AE | AE_quant | Proposed | Verify | VerifyProbe |
 * Bench | IsoDiag) over the RAW capturer, the detector, and the acquire core. Runs on a
 * worker thread — capture and inference both block.
 *
 * Conventions shared by all modes:
 *  - the detector floors at conf 0.01, keeping a tail for the offload signal
 *  - selection re-thresholds at [selectConf]
 *  - the same on-device YOLOv8n runs everywhere
 *
 * Per-run file layout is in [MeasurementLogger].
 */
class MeasurementController(
    private val raw: RawSensorCapturer,
    private val detector: Detector<Bitmap>,
    private val grid: Grid,
    private val sensors: SensorDataManager,
    private val logger: MeasurementLogger,
    private val health: DeviceHealthMonitor,
    /** Operating confidence cutoff, above the detector's 0.01 decode floor. Applied to
     *  sum_conf in frames.csv and to Proposed's selection. Set from the UI, recorded in
     *  manifest as detector.select_conf_threshold. */
    private val selectConf: Float = 0.25f,
    private val colorPipeline: ColorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB
) {
    @Volatile var running = false; private set
    fun stop() { running = false }

    /** The canonical per-pass frame index: the `f` that names img/frame_XXXX.jpg and fills
     *  frames.csv `idx`. Published by [logFrame] just before each onFrame callback so
     *  external listeners (OffloadClient) can tag their work with a joinable id. */
    @Volatile var lastFrameIdx: Int = -1; private set
    /** The last output's method, its read's sensor time and its decided time (elapsedRealtimeNanos),
     *  for the offload record (2026-11-27). */
    @Volatile var lastOutputMethod: String = ""; private set
    @Volatile var lastOutputReadTs: Long = -1L; private set
    @Volatile var lastOutputNs: Long = -1L; private set
    @Volatile var lastRoutingDecision: RoutingDecision = RoutingDecision.KEEP_LOCAL; private set

    /** Per-pass totals for the post-run banner. Vehicle classes only — the detector already
     *  filters. The at-floor count includes the 0.01 tail, which is mostly noise. */
    @Volatile var detectionTotalAboveThresh: Int = 0; private set
    @Volatile var detectionTotalAtFloor: Int = 0; private set
    @Volatile var totalFramesLogged: Int = 0; private set

    /** Mean luma target for SAFE_CELL, as a fraction of white. 0.50 is the AE mid-gray
     *  reference: the linear midpoint of 8-bit display space, ≈ 18% gray after sRGB gamma. */
    private val SAFE_TARGET_RATIO = 0.50

    private val regime = RegimeClassifier()
    private var passStartMs: Long = 0L
    /** The run's measured Limo speed, armed with the IMU log; into summary.json at the end. */
    private val speedMeter = LimoSpeedMeter()
    /** Recent gyro samples, fed with the IMU log, for Duel2's "gyro" speed source. */
    private val gyroWindow = com.example.activeperception.acquire.GyroWindow()

    private fun now() = System.nanoTime()
    private fun ms(t0: Long) = (now() - t0) / 1e6
    private fun log2Of(x: Double) = kotlin.math.ln(x) / kotlin.math.ln(2.0)

    /** Elapsed between two captured marks, for spans that do not end at "now" — the
     *  capture round trip is bracketed mid-step, so [ms] cannot express it. */
    private fun msBetween(t0: Long, t1: Long) = (t1 - t0) / 1e6

    // ---------- manifest + per-frame helpers shared by all modes ----------

    private fun headers() = listOf(
        "idx", "ts", "frame_number", "time_since_start", "lap", "heading_angle",
        "regime", "yaw_rate", "lux", "accel",
        "method", "chosen_cell", "gain", "exposure_us",
        "iso_req", "iso_applied", "exp_req", "exp_applied",
        "frame_duration_ns", "apply_delay_frames", "pending_commands",
        "black_r", "black_g1", "black_g2", "black_b", "row_stride", "pixel_stride",
        "wb_r", "wb_g", "wb_b",
        "ccm_00", "ccm_01", "ccm_02", "ccm_10", "ccm_11", "ccm_12",
        "ccm_20", "ccm_21", "ccm_22",
        "battery_temp_c", "thermal_status", "pss_kb",
        "K", "is_burst", "formation_ms", "infer_ms", "total_ms",
        "n_det", "sum_conf", "img_path",
        // Proposed only: which path picked the cell — conf | safe_cell | entropy |
        // laplacian | tenengrad | crete_roffet. Blank elsewhere.
        "tie_break",
        // AE_quant only: AE's continuous choice before quantization. The gain/exposure_us
        // columns above carry the quantized cell that was actually captured. Blank elsewhere.
        "ae_iso", "ae_exp_us",
        // Resource accounting. Appended rather than slotted next to their relatives so
        // every existing column keeps its index and older analysis scripts still parse.
        // capture_ms: the capture round trip (request issued -> frames in hand). It used
        // to be recoverable only as total-formation-infer, a residual that silently
        // absorbed bitmap alloc, JPEG enqueue, logging and GC — reading actuation cost out
        // of that residual is what produced a wrong lag estimate, so it is measured now.
        // cpu_pct: percent of ONE core (200 = two cores busy), whole process, 2 s window.
        // graphics_kb: GPU/texture/EGL memory, the one that actually moves with K.
        "capture_ms", "cpu_pct", "java_heap_kb", "native_heap_kb", "graphics_kb", "cpu_mhz",
        // Energy. Run energy = (batt_charge_uah at start - at end) x mean batt_voltage_mv,
        // which is far steadier than integrating batt_current_ua. batt_plugged MUST be 0
        // for any of it to mean anything: on USB the phone charges while the run drains
        // it, so a tethered run has to be rejected, not averaged in.
        "batt_charge_uah", "batt_current_ua", "batt_voltage_mv", "batt_pct", "batt_plugged"
    ) + StepClock.HEADERS + V3_FRAME_HEADERS +
        // Lap of the run this frame belongs to, 0 = the run's first lap, counted by the lap
        // session that switches runs (blank outside a lap session: -1).
        listOf("run_lap")


    /** proposed_v3cause's per-frame summary (device spec 6.4); blank for every other method.
     *  capture_ms / formation_ms / infer_ms are the shared columns above. */
    private val V3_FRAME_HEADERS = listOf("base_again", "weak_max", "k", "plan", "applied",
        "delta_d", "delta_l", "n_images", "n_captures", "t_capture_start", "t_capture2_start",
        "t_capture_end", "t_output", "flow_ms", "fusion_ms", "plan_ms")

    /** Per-step timeline shared by every method that logs through [logFrame]. */
    private val stepClock = StepClock()

    /** False for the short latency check that measures how much image saving costs: no
     *  JPEG is written, everything else is logged as usual. Recorded in the manifest. */
    @Volatile var saveImages: Boolean = true
    /** Parallel capture (2026-10-29, a "par_" run): capture and analysis on separate threads at
     *  10 fps ([RawSensorCapturer.startParallel]). Every capture call of the baselines then takes
     *  the newest fresh read of a continuous stream; their decision rules are unchanged. Set by
     *  the activity before the run starts. */
    @Volatile var parallelCapture: Boolean = false
    /** B (app request 2026-11-26 section 4): the output clock of the parallel structure, ms (the
     *  baselines' parallel take, sense, SoS). Methods slower than B output when they finish, as
     *  before. Set by the activity; recorded in the manifest. */
    @Volatile var outputPeriodMs: Long = 100L
    /** Tick record (section 3, [TickRecorder]): on for the runs the activity says. */
    @Volatile var tickRecord: Boolean = false
    /** Tick period, ms (default 100, independent of B). */
    @Volatile var tickPeriodMs: Long = 100L
    /** The running pass's tick record, if any. */
    @Volatile private var ticks: TickRecorder? = null
    private var tickFormer: ParallelRawCandidateSource? = null
    /** A method with its own read ring (SoS) hands the tick record its newest read here; otherwise
     *  the parallel stream's. */
    @Volatile private var tickSourceOverride: TickRecorder.TickSource? = null
    /** A method with its own capture thread (runAddl, runBudgetProbe): parallel whatever
     *  [parallelCapture] says; only the manifest reads it. */
    private var ownCaptureThread = false
    /** The parallel structure's capture layer: false (from 2026-10-31) = the camera's repeating
     *  request, one-shot requests for other settings; true = the queues of the 2026-10-29
     *  comparison (runAddl's 3-read bursts x 3 queued, the baselines' stream of 3 requests kept
     *  until decoded). Switch probe 2026-10-31: those took ~150 ms to bring a new setting to
     *  the sensor (runAddl) and left the sensor ~40% idle (the baselines'). Set by the activity. */
    @Volatile var legacyCapture: Boolean = false
        set(v) { field = v; raw.parallelRepeating = !v }
    /** Queued requests the legacy stream keeps outstanding (3 as on 2026-10-29; fast PhysSweep 5). */
    @Volatile var parallelDepth = 3
    /** Repeating capture layer: decode every read on arrival (true) instead of only the reads an
     *  output takes (false, from 2026-10-31: decoding is part of a method's own cost, and reads
     *  nobody uses would load the CPU and memory its analysis runs on). Kept for the A/B check
     *  of that load. Set by the activity. */
    @Volatile var decodeAll: Boolean = false
        set(v) { field = v; raw.parallelLazyDecode = !v }

    private fun saveImage(name: String, bmp: Bitmap): String =
        if (saveImages) logger.saveJpegAsync(name, bmp) else ""

    /** [methodParams] carries the mode's own configuration so a run variant is identifiable
     *  from the manifest alone, without parsing the run directory name. Nested so the
     *  top-level schema stays stable as modes come and go. */
    private fun writeManifest(method: String, isGtReference: Boolean,
                              captureWidth: Int, captureHeight: Int,
                              methodParams: JSONObject? = null) {
        val m = JSONObject()
        m.put("method", method)
        m.put("is_gt_reference", isGtReference)
        m.put("pass_start_ts", System.currentTimeMillis())
        m.put("device_model", Build.MODEL)
        m.put("os_sdk", Build.VERSION.SDK_INT)
        if (methodParams != null) m.put("method_params", methodParams)
        if (ExperimentSession.lighting.isNotEmpty()) m.put("lighting", ExperimentSession.lighting)
        if (ExperimentSession.session.isNotEmpty()) m.put("experiment_session", ExperimentSession.session)
        if (ExperimentSession.limoSpeed.isNotEmpty()) m.put("limo_speed_setting", ExperimentSession.limoSpeed)
        m.put("capture_structure", if (parallelCapture || ownCaptureThread) "parallel: capture thread streams, one output every 100 ms " +
            "from the newest fresh reads" else "serial: capture, then analysis, then the next capture")
        if (parallelCapture || ownCaptureThread) m.put("capture_layer", if (legacyCapture)
            "legacy: queued requests (runAddl 3-read bursts x 3; baselines $parallelDepth requests kept until decoded)"
            else "repeating request at the method's setting; other settings as one-shot requests; " +
                if (decodeAll) "every read decoded on arrival" else "only the reads an output takes are decoded")
        m.put("grid", JSONObject().apply {
            put("gains", JSONArray(grid.gains.toTypedArray()))
            put("exposures_us", JSONArray(grid.exposuresUs.toTypedArray()))
            put("n_gain", grid.nGain); put("n_shutter", grid.nShutter)
            // Uniform digital multiplier folded into gainRatio; see Grid.
            put("digital_boost", grid.digitalBoost)
        })
        m.put("capture_resolution", JSONObject().apply {
            put("width", captureWidth); put("height", captureHeight)
            put("downsampled_in_decode", true)
            // The RAW size above is NOT the space the logged boxes live in — decode()
            // bins each 4x4 block to a 2x2 quad and demosaic2x2 halves again. Every xyxy in dets.jsonl and
            // candidate_dets.jsonl is in the detector_input space recorded here.
            put("detector_input_width", raw.bitmapWidth)
            put("detector_input_height", raw.bitmapHeight)
        })
        m.put("image_pipeline", JSONObject()
            .put("decode", "each 4x4 sensor block -> one 2x2 Bayer quad; every site is the " +
                "mean of the block's 4 same-colour pixels (all pixels used); black removed, " +
                "signed, not clipped")
            .put("resample", "area average of whole quads in linear values, then gain, " +
                "then one clip to [0, white], then sRGB LUT")
            .put("white_balance", "none")
            .put("fixed_focus_diopters", raw.fixedFocusDiopters.toDouble())
            .put("lens_min_focus_diopters", raw.minFocusDiopters.toDouble())
            .put("save_images", saveImages))
        m.put("cfa_pattern", raw.cfaPattern)
        m.put("white_level", raw.maxDn)
        m.put("sync_max_latency", raw.syncMaxLatency)
        m.put("timestamp_source", raw.timestampSource)
        m.put("request_templates", runCatching { JSONObject(raw.templateReport) }.getOrElse { JSONObject() })
        m.put("output_period_ms", outputPeriodMs)
        m.put("tick_record", if (!tickRecord) JSONObject.NULL else JSONObject().put("period_ms", tickPeriodMs)
            .put("clock", "from the pass start (elapsedRealtimeNanos), independent of the method")
            .put("photo", "the newest read that has reached the app at the tick, formed as the output pictures " +
                "(one read, its own digital ratio, the 640 letterbox), JPEG quality 95; the output's own picture " +
                "when it is the output's read; the previous tick's when it is the same read")
            .put("output", "the newest output decided by the tick: every box (xyxy in the dets.jsonl box space, " +
                "conf, cls), its time, the sensor timestamp of its read; settled 300 ms after the tick")
            .put("file", "ticks.jsonl, img/tick_NNNNNN.jpg"))
        m.put("platform", platformTag)
        m.put("pairing", JSONObject()
            .put("drive_role", driveRole)
            .put("device_id", deviceId)
            .put("block_s", blockSeconds)
            .put("block_idx", blockIndex)
            .put("repeats", playlistRepeats)
            .put("rows", playlistRows))
        m.put("sensor_orientation", raw.sensorOrientation)
        m.put("sensor_iso_range", JSONObject()
            .put("min", raw.sensorIsoMin).put("max", raw.sensorIsoMax))
        m.put("sensor_max_analog_iso", raw.maxAnalogIso)
        m.put("image_formation", JSONObject().apply {
            put("pipeline", colorPipeline.tag)
            put("orientation_applied_clockwise_degrees", raw.sensorOrientation)
            put("white_balance", if (colorPipeline == ColorPipeline.RAYNEO_AWB_CCM)
                "per-frame CaptureResult.COLOR_CORRECTION_GAINS" else "not applied")
            put("color_transform", if (colorPipeline == ColorPipeline.RAYNEO_AWB_CCM)
                "per-frame CaptureResult.COLOR_CORRECTION_TRANSFORM" else "not applied")
            put("order", if (colorPipeline == ColorPipeline.RAYNEO_AWB_CCM)
                "black subtract -> burst sum -> demosaic -> digital gain -> AWB -> CCM -> sRGB OETF -> rotate"
                else "black subtract -> burst sum -> demosaic -> digital gain -> sRGB OETF -> rotate")
        })
        m.put("rayneo_profile", JSONObject().apply {
            put("camera_id", "0")
            put("measured_frame_period_ns", 33_329_000L)
            put("measured_setting_delay_frames", "9-10")
            put("setting_guard_frames", 0)
            put("setting_acceptance", "first timestamp-paired RAW with matching exposure/ISO metadata")
            put("metadata_verified_actuation", true)
            put("virtual_window", if (colorPipeline == ColorPipeline.ORIGINAL_GAIN_SRGB)
                "first_n_original_sos" else "centered_rayneo_legacy")
        })
        // Reads the loaded detector's actual configuration (device-profiled: COCO5 head on
        // RayNeo, 80-class + vehicle filter on the S25). Boxes in dets.jsonl are post-NMS,
        // post-class-filter, post-conf_floor.
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
        m.put("detector", JSONObject().apply {
            put("model", tfl?.modelName ?: "unknown")
            put("img_size", 640)
            put("conf_floor", 0.01)
            put("iou_thresh", 0.45)
            put("max_det_per_frame", 100)
            if (tfl?.usesClassIdMap == true) {
                put("class_filter", "coco5_head")
                put("allowed_classes", JSONArray(listOf(41, 40, 46, 5, 60)))
                put("class_names", JSONArray(listOf("cup", "wine glass", "banana", "bus", "dining table")))
            } else {
                put("class_filter", "allowed_set")
                put("allowed_classes", JSONArray(tfl?.configuredAllowed?.sorted() ?: emptyList<Int>()))
            }
            put("num_classes", tfl?.configuredNumClasses ?: -1)
            put("select_conf_threshold", selectConf)
            // sense/proxy.py V3 canon: vehicle-class, IoU-deduped sumconf.
            put("selection_signal", "v3_veh_dedup")
            put("signal_iou_match", Signal.IOU_MATCH)
            put("signal_classes", JSONArray(Signal.VEH_CLASSES.toTypedArray()))
            put("backend_by_batch",
                (detector as? com.example.activeperception.acquire.TfliteYoloDetector)
                    ?.backendSummary ?: "unknown")
        })
        logger.manifest(m)
    }

    /** V3 selection signal (sense/proxy.py canon): vehicle classes, dedup, then sum.
     *  Replaces the raw over-threshold sum used before 2026-08-27; recorded in the
     *  manifest as selection_signal so runs are attributable to their signal version. */
    private fun sumConf(dets: List<Detection>, sel: Float = selectConf) =
        Signal.sumConfV3(dets, sel)

    // ---------- shared optimized pipeline ----------

    /**
     * The capture/formation/inference path validated for the production controller, made
     * available to every other mode.
     *
     * Until 2026-08-28 only [runExp55FinalAdaptiveP5] used it; the baselines and the
     * Fixed/AE modes still ran the legacy route (one-shot `capture` with its per-call
     * listener arm and drain, `bitmapFromRaw`, Bitmap-preprocess `detectBatch`). On the
     * LIMO passes that cost 200-500 ms of capture round-trip per step, so per-step latency
     * across policies compared PIPELINE GENERATIONS rather than methods — the baselines
     * looked 3-6x slower for reasons unrelated to their exposure policy. Anything whose
     * cost is reported next to the controller's must run through here.
     *
     * Physical-visit policies (Fixed, AE, PhysSweep, ShinNM, NeuralAe) capture AT their
     * cell and form the single identity cell, exactly as [bitmapFromRaw] did; virtual-probe
     * policies (ShinSelect, NaeCollect) capture one base burst and form the whole grid.
     */
    private inner class FastPipeline(
        val tfl: com.example.activeperception.acquire.TfliteYoloDetector
    ) {
        val source = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        /** The cell whose formation is a plain demosaic of a capture already taken at the
         *  wanted setting (gain ratio 1 x digitalBoost, burst 1) — [bitmapFromRaw]'s cell. */
        val identityCell = intArrayOf(grid.cell(0, 0))

        fun open(onStatus: (String) -> Unit) {
            raw.configureDecodeThreads(4)
            raw.startFastCapture()
            if (parallelCapture) raw.startParallel(depth = parallelDepth, periodMs = outputPeriodMs)
            onStatus("warming FP16 GPU B=1/3/9…")
            tfl.warmUpAllBatches()
        }

        fun close() {
            runCatching { raw.stopFastCapture() }
            runCatching { source.shutdown() }
        }

        fun capture(exposureUs: Int, iso: Int, nBurst: Int = 1): List<RawFrame> =
            raw.captureFast(exposureUs, iso, nBurst)

        /** Fused RAW->tensor formation plus one batched inference over [cells]. */
        fun formAndDetect(frames: List<RawFrame>, cells: IntArray):
            Pair<Exp21TensorResult, List<List<Detection>>> {
            val tensor = source.formFusedNativeTensor(frames, cells)
            return tensor to tfl.detectTensorBatchOptimized(tensor.batch)
        }

        /** GPU run + decode of the last [formAndDetect]; preprocess is 0 on this path
         *  because formation wrote the tensor directly. */
        val inferMs: Double get() = tfl.lastRunMs + tfl.lastDecodeMs

        fun bitmap(tensor: Exp21TensorResult, lane: Int): Bitmap =
            source.selectedTensorBitmap(tensor, lane)

        /** Boxes remapped into the 640 tensor space the preview bitmap lives in. */
        fun previewDets(dets: List<Detection>, tensor: Exp21TensorResult, lane: Int) =
            source.detectionsForTensorPreview(dets, tensor, lane)
    }

    /** Runs [body] with the optimized pipeline open, tearing it down on every exit path. */
    private fun <T> withFastPipeline(onStatus: (String) -> Unit, body: (FastPipeline) -> T): T {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("optimized pipeline requires TfliteYoloDetector")
        val p = FastPipeline(tfl)
        p.open(onStatus)
        try { return body(p) } finally { p.close() }
    }

    private fun detJson(d: Detection): JSONObject {
        val xy = JSONArray()
        for (v in d.xyxy) xy.put(v.toDouble())
        return JSONObject().apply {
            put("xyxy", xy); put("conf", d.confidence.toDouble()); put("cls", d.classId)
        }
    }

    /** Full detection list including the sub-threshold tail. `method` keeps rows separable
     *  when a mode writes more than one per frame. */
    private fun writeDets(frame: Int, method: String, cell: Int, dets: List<Detection>) {
        val arr = JSONArray()
        for (d in dets) arr.put(detJson(d))
        logger.jsonl("dets", JSONObject().apply {
            put("frame", frame); put("method", method); put("cell", cell); put("dets", arr)
        })
    }

    /** Snap a continuous (iso, expUs) onto the discrete action set, each axis independently,
     *  by smallest |ln(target / grid)|. Log distance because the axes are geometric. */
    private fun quantizeToGrid(iso: Int, expUs: Int): Pair<Int, Int> {
        val isoSafe = iso.coerceAtLeast(1).toDouble()
        val expSafe = expUs.coerceAtLeast(1).toDouble()
        val gi = grid.gains.indices.minByOrNull {
            kotlin.math.abs(kotlin.math.ln(isoSafe / grid.gains[it]))
        } ?: 0
        val sj = grid.exposuresUs.indices.minByOrNull {
            kotlin.math.abs(kotlin.math.ln(expSafe / grid.exposuresUs[it]))
        } ?: 0
        return Pair(gi, sj)
    }

    /** Phone AE's setting when a run starts: the start point of the methods defined to start
     *  from the camera's current exposure (Duel, ShinNM, Neural-AE). Runs AE frames on the
     *  legacy one-shot path — so it must come before the fast pipeline opens — until two
     *  frames in a row agree within 5% in ISO x exposure (at least 6, at most 20 frames; AE
     *  can arrive far from the scene, e.g. from a previous dark run). */
    private class AeStart(val iso: Int, val expUs: Long, val frames: Int, val settled: Boolean) {
        fun json(): JSONObject = JSONObject().put("iso", iso).put("exposure_us", expUs)
            .put("frames", frames).put("settled", settled)
    }

    private fun meterAeStart(onStatus: (String) -> Unit): AeStart? {
        onStatus("metering the start setting with phone AE…")
        var iso = -1; var expUs = -1L; var prev = -1.0; var n = 0
        while (n < 20) {
            n++
            val m = runCatching { raw.captureAe(1) }.getOrNull()
                ?.let { raw.lastMeta.firstOrNull() } ?: continue
            iso = m.appliedIso; expUs = m.appliedExpUs
            val product = iso.toDouble() * expUs
            val settled = prev > 0 && kotlin.math.abs(product / prev - 1.0) <= 0.05
            prev = product
            if (n >= 6 && settled) return AeStart(iso, expUs, n, true)
        }
        return if (iso > 0 && expUs > 0) AeStart(iso, expUs, n, false) else null
    }

    /** Cell of [g] nearest to a continuous (iso, exposure), each axis by log distance;
     *  values beyond the lattice land on its edge. */
    private fun nearestCell(g: Grid, iso: Int, expUs: Long): Int {
        val i = iso.coerceAtLeast(1).toDouble(); val e = expUs.coerceAtLeast(1L).toDouble()
        val gi = g.gains.indices.minByOrNull { kotlin.math.abs(kotlin.math.ln(i / g.gains[it])) } ?: 0
        val sj = g.exposuresUs.indices.minByOrNull {
            kotlin.math.abs(kotlin.math.ln(e / g.exposuresUs[it])) } ?: 0
        return g.cell(gi, sj)
    }

    /** One imu.csv row per sensor sample, tagged by `source`, carrying only that sensor's
     *  channels and its own ns timestamp. Merging channels into one row would attach a stale
     *  timestamp to whichever sensor did not fire, which offline orientation fusion can't undo. */
    private fun wireImuLog() {
        logger.csv("imu", listOf("ts", "source", "ax", "ay", "az", "gx", "gy", "gz", "lux"))
        sensors.onAccelSample = { ts, ax, ay, az ->
            logger.row("imu", listOf(ts, "accel", ax, ay, az, "", "", "", ""))
        }
        speedMeter.start(sensors.totalYawDeg, System.currentTimeMillis())
        ExperimentSession.lastLapS = Double.NaN
        gyroWindow.clear()
        sensors.onGyroSample = { ts, gx, gy, gz ->
            logger.row("imu", listOf(ts, "gyro", "", "", "", gx, gy, gz, ""))
            speedMeter.add(sensors.currentYawRate)
            gyroWindow.add(ts, gx.toDouble(), gy.toDouble(), gz.toDouble())
        }
        sensors.onLuxSample = { ts, lux ->
            logger.row("imu", listOf(ts, "light", "", "", "", "", "", "", lux))
        }
    }

    private fun unwireImuLog() {
        sensors.onAccelSample = null
        sensors.onGyroSample = null
        sensors.onLuxSample = null
    }

    /**
     * Shared per-frame row writer.
     *
     * Two different ISO conventions land in the same row on purpose: `gain` is EFFECTIVE ISO
     * (physical × digitalBoost, matching the saved bitmap), while `iso_req` / `iso_applied`
     * stay physical so the camera metadata is faithful. digital_boost is in the manifest, so
     * physical = effective / boost.
     *
     * Note that `iso_req` / `exp_req` describe the capture that produced the pixels, which in
     * Proposed is the base capture — not the virtual cell named by `gain` / `exposure_us`.
     */
    private fun logFrame(
        idx: Int, method: String, chosenCell: Int, gainVal: Int, expUs: Int,
        k: Int, isBurst: Boolean, formationMs: Double, inferMs: Double, totalMs: Double,
        dets: List<Detection>, imgPath: String, tieBreak: String = "",
        aeIso: Int = -1, aeExpUs: Int = -1,
        /** v2 passes nominal rung ISO with no digital-boost concept behind it. */
        applyBoost: Boolean = true,
        /** Capture round trip in ms. Defaulted so call sites that do not time the capture
         *  separately keep compiling; they log it blank rather than a wrong number. */
        captureMs: Double = -1.0,
        /** proposed_v3cause's columns, in [V3_FRAME_HEADERS] order; blank otherwise. */
        v3Extra: List<Any?>? = null,
        /** False when the method writes its own, richer dets.jsonl line. */
        writeDetsLine: Boolean = true,
        /** The capture whose metadata the row describes, when it is not raw.lastMeta[0]. */
        metaOverride: RawSensorCapturer.RawMeta? = null,
        /** False when the method hands its outputs to the tick record itself (SoS). */
        publishTick: Boolean = true
    ) {
        // Published before the mode's onFrame callback fires, so listeners see the matching id.
        lastFrameIdx = idx
        detectionTotalAtFloor += dets.size
        detectionTotalAboveThresh += dets.count { it.confidence >= selectConf }
        totalFramesLogged += 1
        val m = metaOverride ?: raw.lastMeta.firstOrNull()
        val aeIsoCol = if (aeIso < 0) "" else aeIso.toString()
        val aeExpCol = if (aeExpUs < 0) "" else aeExpUs.toString()
        val healthNow = health.sample()
        lastOutputMethod = method
        lastOutputReadTs = m?.timestamp ?: -1L
        lastOutputNs = stepClock.decidedNs.takeIf { it > 0L } ?: StepClock.nowNs()
        if (publishTick) ticks?.let { t ->
            // The output's moment: its decided time when the method marks it, else now.
            val tOut = stepClock.decidedNs.takeIf { it > 0L } ?: StepClock.nowNs()
            t.publish(TickRecorder.Out(idx, tOut, m?.timestamp ?: -1L,
                JSONArray().also { a -> dets.forEach { a.put(detJson(it)) } }, imgPath,
                if (stepClock.decidedNs > 0L) "" else "time taken when logged (the method marks no decided time)"))
        }
        logger.row("frames", listOf(
            idx, m?.timestamp ?: -1L, m?.frameNumber ?: -1L,
            "%.3f".format((System.currentTimeMillis() - passStartMs) / 1000.0),
            sensors.getCurrentLap(), "%.3f".format(sensors.currentHeadingAngle),
            regime.update(sensors.currentYawRate),
            sensors.currentYawRate, sensors.currentLux, sensors.currentAccel,
            method, chosenCell, if (applyBoost) effIso(gainVal) else gainVal, expUs,
            m?.requestedIso ?: -1, m?.appliedIso ?: -1,
            m?.requestedExpUs ?: -1L, m?.appliedExpUs ?: -1L,
            m?.frameDurationNs ?: -1L, m?.applyDelayFrames ?: raw.lastApplyDelayFrames ?: -1L,
            raw.pendingCommandCount,
            m?.blackLevels?.getOrNull(0) ?: -1, m?.blackLevels?.getOrNull(1) ?: -1,
            m?.blackLevels?.getOrNull(2) ?: -1, m?.blackLevels?.getOrNull(3) ?: -1,
            m?.rowStrideBytes ?: -1, m?.pixelStrideBytes ?: -1,
            m?.whiteBalance?.getOrNull(0) ?: -1f,
            m?.whiteBalance?.getOrNull(1) ?: -1f,
            m?.whiteBalance?.getOrNull(2) ?: -1f,
            *(m?.cameraToSrgb ?: DoubleArray(9) { -1.0 }).toTypedArray(),
            healthNow.batteryTemperatureC, healthNow.thermalStatus, healthNow.totalPssKb,
            k, if (isBurst) 1 else 0,
            "%.1f".format(formationMs), "%.1f".format(inferMs), "%.1f".format(totalMs),
            dets.size, "%.3f".format(sumConf(dets)), imgPath, tieBreak,
            aeIsoCol, aeExpCol,
            if (captureMs < 0) "" else "%.1f".format(captureMs),
            if (healthNow.cpuPercent < 0) "" else "%.1f".format(healthNow.cpuPercent),
            healthNow.javaHeapKb, healthNow.nativeHeapKb,
            healthNow.graphicsKb, healthNow.cpuMaxMhz,
            if (healthNow.chargeUAh == Long.MIN_VALUE) "" else healthNow.chargeUAh,
            if (healthNow.currentUA == Int.MIN_VALUE) "" else healthNow.currentUA,
            healthNow.voltageMv, healthNow.batteryPct, healthNow.pluggedState,
            *stepClock.columns(StepClock.nowNs()).toTypedArray(),
            *(v3Extra ?: List(V3_FRAME_HEADERS.size) { "" }).map { it ?: "" }.toTypedArray(),
            ExperimentSession.runLap
        ))
        stepClock.reset()
        if (writeDetsLine) writeDets(idx, method, chosenCell, dets)
    }

    // ---------- Fixed ----------

    /** Every frame captured at one physical (gain, exposure) cell, AE off. */
    fun runFixed(gainIdx: Int, shutterIdx: Int, maxFrames: Int, isGtReference: Boolean,
                 onStatus: (String) -> Unit,
                 onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }) {
        val gainVal = grid.gains[gainIdx]; val expUs = grid.exposuresUs[shutterIdx]
        val cell = grid.cell(gainIdx, shutterIdx)
        startPass("fixed_g${gainVal}_e${expUs}", isGtReference, methodParams = JSONObject()
            .put("gain_idx", gainIdx).put("shutter_idx", shutterIdx).put("cell", cell))
        withFastPipeline(onStatus) { pipe ->
            var f = 0
            while (running && f < maxFrames) {
                val t0 = now()
                val frames = pipe.capture(expUs, gainVal, 1)
                if (frames.isEmpty()) break
                val tf = now()
                val (tensor, detsAll) = pipe.formAndDetect(frames, pipe.identityCell)
                val formMs = ms(tf)
                val dets = detsAll[0]
                val totalMs = ms(t0)
                val bmp = pipe.bitmap(tensor, 0)
                val path = logger.saveJpegAsync(
                    "${frameName(f)}_${isoExpTag(effIso(gainVal), expUs)}", bmp)
                logFrame(f, "fixed", cell, gainVal, expUs, 1, false, formMs,
                    pipe.inferMs, totalMs, dets, path,
                    captureMs = msBetween(t0, tf))
                onFrame(bmp, pipe.previewDets(dets, tensor, 0), effIso(gainVal), expUs)
                onStatus("Fixed f=$f g=${effIso(gainVal)} exp=${expUs}us ndet=${dets.size} " +
                    "${"%.0f".format(totalMs)}ms")
                f++
            }
        }
        endPass()
    }

    /** One cell of the v2 lattice every frame, realized as every other lattice method
     *  realizes it ([captureV2Cell]: analog up to the ceiling, the rest digital). The Duel
     *  experiments' reference "fixed_1600_240": the cell sos_cf_v1 found best in hindsight
     *  in all three lightings — a reference, not a method. */
    fun runFixedLattice(isoNominal: Int, expUs: Int, maxFrames: Int,
                        onStatus: (String) -> Unit,
                        onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }) {
        val name = "fixed_${isoNominal}_${Math.round(1e6 / expUs)}"
        val phys = minOf(isoNominal, v2AnalogCeil())
        startPass(name, isGtReference = false, methodParams = JSONObject()
            .put("reference", "hindsight-best fixed cell of sos_cf_v1 (not a method)")
            .put("iso", isoNominal).put("analog_iso", phys)
            .put("digital", isoNominal.toDouble() / phys).put("exposure_us", expUs)
            .put("space", "v2_lattice_5x5"))
        withFastPipeline(onStatus) { pipe ->
            var f = 0
            while (running && f < maxFrames) {
                val t0 = now()
                stepClock.begin()
                val r = pipe.captureV2Cell(isoNominal, expUs) ?: break
                val tf = now()
                val (tensor, dets) = r
                stepClock.decided()
                val totalMs = ms(t0)
                val bmp = pipe.bitmap(tensor, 0)
                val path = saveImage("${frameName(f)}_${isoExpTag(isoNominal, expUs)}", bmp)
                logFrame(f, name, -1, isoNominal, expUs, 1, false, ms(tf),
                    pipe.inferMs, totalMs, dets, path, applyBoost = false,
                    captureMs = msBetween(t0, tf))
                onFrame(bmp, pipe.previewDets(dets, tensor, 0), isoNominal, expUs)
                onStatus("Fixed ISO$isoNominal 1/${Math.round(1e6 / expUs)} f=$f ndet=${dets.size} " +
                    "${"%.0f".format(totalMs)}ms")
                f++
            }
        }
        endPass()
    }

    /**
     * Second-look check (2026-10-29): every frame the fixed key read ([keyIso] x [keyUs]) and ONE
     * more read in the next sensor slot (16.7 ms later) at [secondIso] x [secondUs]. Each read is
     * its own image (no merging), both are detected in one batch, and their detections are fused
     * into the output (every kept cluster). The second read at the key's setting = one more look
     * at the same moment; at another setting = another exposure. 16.7 ms moves a car ~1/10 of its
     * box, so boxes are fused without a shift. Records as Duel2's two-image frames
     * (candidate_dets roles base / neighbor, dets.jsonl clusters with each image's confidence r)
     * so the same tools read it.
     */
    fun runFixedPair(keyIso: Int, keyUs: Int, secondIso: Int, secondUs: Int, maxFrames: Int,
                     onStatus: (String) -> Unit,
                     onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit = { _, _, _, _ -> }) {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("the pair check requires TfliteYoloDetector")
        val name = "pair_${keyIso}_${Math.round(1e6 / keyUs)}_${secondIso}_${Math.round(1e6 / secondUs)}"
        val ceil = v2AnalogCeil()
        val isos = intArrayOf(keyIso, secondIso); val us = intArrayOf(keyUs, secondUs)
        val phys = IntArray(2) { minOf(isos[it], ceil) }
        val ratio = DoubleArray(2) { isos[it].toDouble() / phys[it] }
        startPass(name, isGtReference = false, methodParams = JSONObject()
            .put("rule", "key read + one more read in the next slot, each detected on its own, detections fused")
            .put("key", JSONObject().put("iso", keyIso).put("analog_iso", phys[0]).put("exposure_us", keyUs))
            .put("second", JSONObject().put("iso", secondIso).put("analog_iso", phys[1]).put("exposure_us", secondUs))
            .put("merging", false).put("out_rule", "union: every kept cluster"))
        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        raw.armNativeDecodeValidation()
        onStatus("warming FP16 GPU batches…")
        tfl.warmUpAllBatches()
        fun jsonBox(b: DoubleArray) = JSONArray(b.toList())
        try {
            var f = 0
            var failures = 0
            while (running && f < maxFrames) {
                val t0 = now()
                stepClock.begin()
                val handle = raw.beginBracketSequence(listOf(us[0] to phys[0], us[1] to phys[1]),
                    android.hardware.camera2.CameraDevice.TEMPLATE_STILL_CAPTURE)
                val got = ArrayList<Pair<RawFrame, RawSensorCapturer.RawMeta>>()
                if (!runCatching { for (i in 0..1) got += raw.takeBracketFrame(handle, i) }.isSuccess) {
                    raw.abortBracketSequence(handle)
                    failures++
                    onStatus("pair: capture failed ($failures)")
                    if (failures >= 5) break
                    continue
                }
                failures = 0
                if (f == 0) writeDecodeCheck()
                val metas = got.map { it.second }
                val frames = got.map { it.first }
                stepClock.captured(metas)
                val tCap = now()
                val captureMs = msBetween(t0, tCap)
                val tensor = src.formLanesTensor(frames.map { listOf(it) }, ratio)
                stepClock.formed()
                val dets = tfl.detectTensorBatchOptimized(tensor.batch)
                stepClock.detected()
                val inferMs = tfl.lastRunMs + tfl.lastDecodeMs
                val formMs = ms(tCap) - inferMs
                val samplers = (0..1).map { a -> com.example.activeperception.acquire.RawBoxSampler(frames[a],
                    metas[a].blackLevels, metas[a].white.toDouble(), emptyList()) }
                val per = (0..1).map { a ->
                    V.perImage(dets[a].filter { it.confidence >= 0.05f }.map { d ->
                        V.D(d.confidence.toDouble(), DoubleArray(4) { d.xyxy[it].toDouble() }, d.classId)
                    })
                }
                val clusters = if (per[0].out.isEmpty() && per[1].out.isEmpty()) emptyList() else V.fuse(listOf(
                    V.FuseImage(per[0].out, per[0].low) { box -> samplers[0].satFrac(box, ratio[0], Duel.SAT_SITES) },
                    V.FuseImage(per[1].out, per[1].low) { box -> samplers[1].satFrac(box, ratio[1], Duel.SAT_SITES) }))
                val kept = clusters.filter { it.status == "kept" }
                val outDets = kept.map { c -> Detection(FloatArray(4) { c.box[it].toFloat() }, c.evidence.toFloat(), c.cls) }
                stepClock.decided()
                val totalMs = ms(t0)
                val roles = listOf("base", "neighbor")
                for (a in 0..1) {
                    val arr = JSONArray()
                    for (d in dets[a]) {
                        if (d.confidence < 0.05f) continue
                        val box = DoubleArray(4) { d.xyxy[it].toDouble() }
                        arr.put(JSONObject().put("xyxy", jsonBox(box)).put("conf", d.confidence.toDouble())
                            .put("class", d.classId).put("sat", samplers[a].satFrac(box, ratio[a], Duel.SAT_SITES)))
                    }
                    val m = metas[a]
                    logger.jsonl("candidate_dets", JSONObject().put("frame", f).put("role", roles[a])
                        .put("made_by", "frame").put("n_frames", 1)
                        .put("iso", isos[a]).put("analog_gain", m.appliedIso).put("analog_gain_req", m.requestedIso)
                        .put("digital_gain", ratio[a]).put("exposure_us", m.appliedExpUs)
                        .put("frame_exposure_us", m.appliedExpUs).put("frame_exposure_us_req", m.requestedExpUs)
                        .put("sensor_ts", m.timestamp).put("dets", arr))
                }
                val outArr = JSONArray(); val dropArr = JSONArray()
                for (c in clusters) {
                    val o = JSONObject().put("xyxy", jsonBox(c.box)).put("evidence", c.evidence)
                        .put("peak", c.peak).put("class", c.cls).put("n_pic", c.nPic)
                        .put("r", JSONArray(c.r.toList())).put("w", JSONArray(c.w.toList()))
                        .put("to_nb", JSONArray(listOf(0.0, 0.0, 0)))
                        .put("out", c.status == "kept")
                    if (c.status == "kept") outArr.put(o) else dropArr.put(o.put("reason", c.status))
                }
                logger.jsonl("dets", JSONObject().put("frame", f).put("method", name)
                    .put("roles", JSONArray(roles)).put("dets", outArr).put("dropped", dropArr)
                    .put("second_after_ms", (metas[1].timestamp - metas[0].timestamp) / 1e6))
                val bmp = src.selectedTensorBitmap(tensor, 0)
                val path = saveImage("${frameName(f)}_base", bmp)
                if (saveImages) saveImage("${frameName(f)}_nb_second", src.selectedTensorBitmap(tensor, 1))
                logFrame(f, name, -1, keyIso, keyUs, 2, true, formMs, inferMs, totalMs, outDets, path,
                    applyBoost = false, captureMs = captureMs, writeDetsLine = false, metaOverride = metas[0])
                runCatching { onFrame(bmp, src.detectionsForTensorPreview(outDets, tensor, 0), keyIso, keyUs) }
                onStatus("pair ISO$keyIso 1/${Math.round(1e6 / keyUs)} + ISO$secondIso 1/${Math.round(1e6 / secondUs)} " +
                    "f=$f out=${outDets.size} ${"%.0f".format(totalMs)}ms")
                f++
            }
        } finally {
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown() }
        }
        endPass()
    }

    /**
     * Switch probe (2026-10-31, desk test, phone still): how long a new setting takes to reach the
     * sensor for each way of queueing the capture requests, and whether the sensor still reads
     * back to back. For each mode (b, q) of [SWITCH_MODES] a capture thread runs runAddl's loop:
     * q requests of b reads queued; take the oldest, queue one more at the requested setting, hand
     * its reads over as they are decoded. The requested setting alternates between ISO 1600 x
     * 1/240 and x 1/120 every 400-500 ms; the analysis thread detects the newest 4 reads every
     * 100 ms (the proposed method's load).
     *
     * Logs switch_reads.csv (every read: requested and applied exposure, submit / exposure start /
     * in-hand times on elapsedRealtimeNanos, reads requested and not yet in hand) and
     * switch_changes.csv (every switch: the new exposure and when it was requested).
     */
    fun runSwitchProbe(onStatus: (String) -> Unit) {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("the switch probe requires TfliteYoloDetector")
        val iso = 1600
        val phys = minOf(iso, v2AnalogCeil())
        val ratio = iso.toDouble() / phys
        ownCaptureThread = true
        startPass("switch_probe", isGtReference = false, withFrames = false, methodParams = JSONObject()
            .put("rule", "capture thread: runAddl's loop, q requests of b reads queued at the requested " +
                "setting, or a repeating request, or the parallel stream; the setting alternates every " +
                "switch_ms to 1.25 x switch_ms; analysis thread: the newest 4 reads detected every 100 ms")
            .put("modes", JSONArray(SWITCH_MODES.map { m -> JSONObject().put("name", m.name).put("b", m.b)
                .put("q", m.q).put("repeat", m.repeat).put("parallel_depth", m.parallel).put("insert", m.insert)
                .put("exposures_us", JSONArray(m.exposures)).put("switch_ms", m.switchMs)
                .put("template", if (m.parallel > 0 || m.preview) "preview" else "still capture") }))
            .put("alone", "q = 0: one request at a time, sent 20-60 ms after the previous read is in hand")
            .put("insert", "repeating at exposures[0]; every switch_ms one request at exposures[1] alongside " +
                "(its read: outstanding -2)")
            .put("mode_ms", SWITCH_MODE_MS).put("iso", iso).put("analog_iso", phys)
            .put("timestamp_source", raw.timestampSource)
            .put("detector_slots", tfl.backendSummary))
        legacyCapture = false
        logger.csv("switch_reads", listOf("mode", "seq", "req_exp_us", "exp_us", "iso", "submit_ns",
            "submit_ret_ns", "sensor_ts", "started_cb_ns", "completed_cb_ns", "in_hand_ns", "outstanding", "image_ns"))
        logger.csv("switch_results", listOf("mode", "sensor_ts", "req_exp_us", "exp_us", "completed_cb_ns"))
        logger.csv("switch_changes", listOf("mode", "idx", "to_exp_us", "t_ns"))
        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        onStatus("switch: warming FP16 GPU batches…")
        tfl.warmUpAllBatches()
        val ring = ArrayDeque<BudgetRead>()
        val lock = java.lang.Object()
        val requested = java.util.concurrent.atomic.AtomicInteger(0)
        try {
            for (sm in SWITCH_MODES) {
                if (!running) break
                val b = sm.b; val q = sm.q
                val mode = sm.name
                val exposures = sm.exposures
                requested.set(exposures[0])
                val template = if (sm.preview) android.hardware.camera2.CameraDevice.TEMPLATE_PREVIEW
                    else android.hardware.camera2.CameraDevice.TEMPLATE_STILL_CAPTURE
                onStatus("switch: $mode")
                val capturing = java.util.concurrent.atomic.AtomicBoolean(true)
                val capError = java.util.concurrent.atomic.AtomicReference<Throwable?>(null)
                val capThread = Thread({
                    val queued = ArrayDeque<RawSensorCapturer.BracketHandle>()
                    var submitted = 0; var inHand = 0; var seq = 0; var failures = 0
                    val pause = java.util.Random(11L)
                    fun submit() {
                        val us = requested.get()
                        queued.addLast(raw.beginBracketSequence(List(b) { us to phys }, template))
                        submitted += b
                    }
                    if (sm.parallel > 0) {
                        // The baselines' stream: its own thread keeps `parallel` requests until decoded.
                        try {
                            raw.parallelReadHook = { fr, m, req ->
                                val t = SystemClock.elapsedRealtimeNanos()
                                logger.row("switch_reads", listOf(mode, seq++, req, m.appliedExpUs, m.appliedIso,
                                    0, 0, m.timestamp, 0, 0, t, -1, raw.takeImageArrivalNs(m.timestamp)))
                                synchronized(lock) {
                                    ring.addLast(fr to m)
                                    while (ring.size > 6) ring.removeFirst()
                                }
                            }
                            raw.startParallel(depth = sm.parallel, periodMs = ADDL_PERIOD_MS, repeating = sm.parallelRepeating,
                                lazyDecode = false)
                            raw.parallelSetPattern(listOf(SensorState(requested.get().toLong(), phys)))
                            while (capturing.get() && running) Thread.sleep(20)
                        } catch (t: Throwable) {
                            android.util.Log.e("SwitchProbe", "parallel stopped", t)
                            capError.set(t)
                        } finally {
                            raw.stopParallel()
                            raw.parallelReadHook = null
                        }
                        return@Thread
                    }
                    if (sm.repeat) {
                        // No queue of ours: the switcher replaces the repeating request.
                        try {
                            raw.setRepeating(requested.get(), phys, template)
                            while (capturing.get() && running) {
                                val r = raw.pollRepeating(50) ?: continue
                                val t = SystemClock.elapsedRealtimeNanos()
                                logger.row("switch_reads", listOf(mode, seq++, r.reqExpUs, r.meta.appliedExpUs,
                                    r.meta.appliedIso, r.setNs, r.setReturnedNs, r.meta.timestamp,
                                    r.startedCallbackNs, r.completedCallbackNs, t, -1,
                                    raw.takeImageArrivalNs(r.meta.timestamp)))
                                synchronized(lock) {
                                    ring.addLast(r.frame to r.meta)
                                    while (ring.size > 6) ring.removeFirst()
                                }
                            }
                        } catch (t: Throwable) {
                            android.util.Log.e("SwitchProbe", "repeating stopped", t)
                            capError.set(t)
                        }
                        // Stopped by the probe once the switcher is done (it may still replace it).
                        return@Thread
                    }
                    try {
                        repeat(q) { submit() }
                        while (capturing.get() && running) {
                            // Alone: nothing is queued; the next request goes out once this read is in.
                            if (q == 0) submit()
                            val h = queued.removeFirst()
                            if (q > 0) submit()
                            try {
                                for (i in 0 until h.count) {
                                    val outstanding = submitted - inHand
                                    val (fr, m) = raw.takeBracketFrame(h, i)
                                    val t = SystemClock.elapsedRealtimeNanos()
                                    inHand++
                                    logger.row("switch_reads", listOf(mode, seq++, h.exposureUs[i], m.appliedExpUs,
                                        m.appliedIso, h.submittedSensorNs, h.submitReturnedNs, m.timestamp,
                                        h.startedCallbackNs[i], h.completedCallbackNs[i], t, outstanding,
                                        raw.takeImageArrivalNs(m.timestamp)))
                                    synchronized(lock) {
                                        ring.addLast(fr to m)
                                        while (ring.size > 6) ring.removeFirst()
                                    }
                                }
                                failures = 0
                                if (q == 0) Thread.sleep(20L + pause.nextInt(40))
                            } catch (t: Throwable) {
                                android.util.Log.e("SwitchProbe", "burst failed", t)
                                raw.abortBracketSequence(h)
                                inHand = submitted - queued.sumOf { it.count }
                                if (++failures >= 5) throw t
                            }
                        }
                    } catch (t: Throwable) {
                        android.util.Log.e("SwitchProbe", "capture stopped", t)
                        capError.set(t)
                    } finally {
                        queued.forEach { raw.abortBracketSequence(it) }
                    }
                }, "switch-capture")
                val switcher = Thread({
                    val rnd = java.util.Random(7L + b * 10 + q)
                    var k = 0
                    try {
                        Thread.sleep(1500)
                        while (capturing.get() && running) {
                            k++
                            if (sm.insert) {
                                // A probe read alongside the repeating stream, which stays at exposures[0].
                                val to = exposures[1]
                                logger.row("switch_changes", listOf(mode, k, to, SystemClock.elapsedRealtimeNanos()))
                                val h = raw.beginBracketSequence(listOf(to to phys), template)
                                val (_, m) = raw.takeBracketFrame(h, 0)
                                val t = SystemClock.elapsedRealtimeNanos()
                                logger.row("switch_reads", listOf(mode, 100_000 + k, to, m.appliedExpUs, m.appliedIso,
                                    h.submittedSensorNs, h.submitReturnedNs, m.timestamp, h.startedCallbackNs[0],
                                    h.completedCallbackNs[0], t, -2, raw.takeImageArrivalNs(m.timestamp)))
                            } else {
                                val to = exposures[k % 2]
                                logger.row("switch_changes", listOf(mode, k, to, SystemClock.elapsedRealtimeNanos()))
                                requested.set(to)
                                if (sm.repeat) raw.setRepeating(to, phys, template)
                                if (sm.parallel > 0) raw.parallelSetPattern(listOf(SensorState(to.toLong(), phys)))
                            }
                            Thread.sleep(sm.switchMs.toLong() + rnd.nextInt(sm.switchMs / 4))
                        }
                    } catch (_: InterruptedException) {
                    } catch (t: Throwable) {
                        android.util.Log.e("SwitchProbe", "switcher stopped", t)
                        capError.set(t)
                    }
                }, "switch-switcher")
                capThread.start()
                switcher.start()
                val t0Mode = now()
                var tick = now()
                while (running && capError.get() == null && now() - t0Mode < SWITCH_MODE_MS * 1_000_000L) {
                    val lead = tick - now()
                    if (lead > 0) Thread.sleep(lead / 1_000_000, (lead % 1_000_000).toInt())
                    tick = maxOf(tick, now()) + ADDL_PERIOD_MS * 1_000_000L
                    val reads = synchronized(lock) { ring.toList().takeLast(4) }
                    if (reads.size < 4) continue
                    val tensor = src.formLanesTensor(reads.map { listOf(it.first) }, DoubleArray(4) { ratio })
                    tfl.detectTensorBatchOptimized(tensor.batch)
                }
                capturing.set(false)
                switcher.interrupt()
                switcher.join(1000)
                capThread.join(5000)
                if (sm.repeat) {
                    // A row with idx -1 marks the stop: no result should arrive after it.
                    logger.row("switch_changes", listOf(mode, -1, 0, SystemClock.elapsedRealtimeNanos()))
                    for (a in raw.stopRepeating()) logger.row("switch_results", listOf(mode, a[0], a[1], a[2], a[3]))
                }
                synchronized(lock) { ring.clear() }
                capError.get()?.let { logger.jsonl("switch_errors", JSONObject().put("mode", mode)
                    .put("error", android.util.Log.getStackTraceString(it))) }
                // The aborted requests are still in the camera, and an aborted shot's image holds a
                // decode thread until its 2 s result wait ends; let both pass before the next mode.
                Thread.sleep(2500)
            }
        } finally {
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown() }
        }
        endPass()
        onStatus("switch probe done")
    }

    /**
     * Budget probe (2026-10-29, desk test, phone still): what one output can spend when capture
     * and analysis run on separate threads. A capture thread keeps the sensor reading back to back
     * (two bursts of [BUDGET_BURST] reads always queued, ISO 1600 x 1/240); the analysis thread
     * forms outputs from the newest unused reads, back to back, for each pattern of
     * [BUDGET_PATTERNS]: lane sizes, e.g. [2, 1] = a two-read tracking sum and one read, each its
     * own image, detected in one call. Merging as Duel2's track mode, but LK on every tile (an
     * upper bound: Duel2 tracks only the map's and the traces' tiles). Fusion and the setting
     * choice are not run (Duel2 logs their cost). Then the camera stops and the same work runs
     * on held reads, for the costs without capture.
     *
     * Logs budget_raws.csv (every read: sensor time, gap to the previous read, time from exposure
     * end to in hand), budget_outputs.csv (every output: wait, align, form, GPU run, decode,
     * total, latency from the last read's exposure end) and budget_summary.json (medians and
     * 90th percentiles per phase; each pattern's first 2 outputs left out as warm-up).
     */
    fun runBudgetProbe(onStatus: (String) -> Unit) {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("the budget probe requires TfliteYoloDetector")
        val iso = 1600; val us = 4167
        val phys = minOf(iso, v2AnalogCeil())
        val ratio = iso.toDouble() / phys
        ownCaptureThread = true
        startPass("budget_probe", isGtReference = false, withFrames = false, methodParams = JSONObject()
            .put("rule", "capture thread: reads back to back (two bursts of $BUDGET_BURST queued); analysis " +
                "thread: outputs from the newest unused reads, back to back, per lane pattern")
            .put("iso", iso).put("analog_iso", phys).put("exposure_us", us)
            .put("patterns", JSONArray(BUDGET_PATTERNS.map { JSONArray(it) }))
            .put("outputs_per_pattern", BUDGET_OUTPUTS).put("warmup_outputs", 2)
            .put("align", "BurstAlign on every tile (upper bound), 4 threads")
            .put("not_run", "fusion, How-to-Sense choice")
            .put("timestamp_source", raw.timestampSource)
            .put("detector_slots", tfl.backendSummary))
        logger.csv("budget_raws", listOf("phase", "seq", "sensor_ts", "exp_us", "frame_duration_ns",
            "since_prev_ms", "in_hand_ms"))
        logger.csv("budget_outputs", listOf("phase", "idx", "lanes", "n_raw", "n_img", "wait_ms",
            "align_ms", "form_ms", "run_ms", "dec_ms", "total_ms", "since_prev_output_ms",
            "latency_ms", "span_ms", "max_gap_ms", "skipped_reads", "n_dets"))
        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        onStatus("budget: warming FP16 GPU batches…")
        tfl.warmUpAllBatches()
        val alignPool = Executors.newFixedThreadPool(4)
        val ring = ArrayDeque<BudgetRead>()
        val lock = java.lang.Object()
        val phase = java.util.concurrent.atomic.AtomicReference("capture_only")
        val capturing = java.util.concurrent.atomic.AtomicBoolean(true)
        val capError = java.util.concurrent.atomic.AtomicReference<Throwable?>(null)
        // Per phase: raw gaps and in-hand delays; output rows for the summary.
        val rawStats = HashMap<String, MutableList<DoubleArray>>()
        val outStats = HashMap<String, MutableList<DoubleArray>>()
        val capThread = Thread({
            val queued = ArrayDeque<RawSensorCapturer.BracketHandle>()
            fun submit() { queued.addLast(raw.beginBracketSequence(List(BUDGET_BURST) { us to phys },
                android.hardware.camera2.CameraDevice.TEMPLATE_STILL_CAPTURE)) }
            var seq = 0; var prevTs = 0L; var failures = 0
            try {
                submit(); submit()
                while (capturing.get() && running) {
                    val h = queued.removeFirst()
                    submit()
                    try {
                        for (i in 0 until h.count) {
                            val (fr, m) = raw.takeBracketFrame(h, i)
                            val inHand = SystemClock.elapsedRealtimeNanos()
                            val since = if (prevTs == 0L) Double.NaN else (m.timestamp - prevTs) / 1e6
                            val inHandMs = (inHand - m.timestamp - m.appliedExpUs * 1000L) / 1e6
                            val ph = phase.get()
                            logger.row("budget_raws", listOf(ph, seq, m.timestamp, m.appliedExpUs,
                                m.frameDurationNs, "%.3f".format(since), "%.2f".format(inHandMs)))
                            synchronized(lock) {
                                rawStats.getOrPut(ph) { ArrayList() } += doubleArrayOf(since, inHandMs)
                                ring.addLast(fr to m)
                                while (ring.size > BUDGET_RING) ring.removeFirst()
                                lock.notifyAll()
                            }
                            prevTs = m.timestamp; seq++
                        }
                        failures = 0
                    } catch (t: Throwable) {
                        android.util.Log.e("BudgetProbe", "burst failed", t)
                        logger.jsonl("budget_errors", JSONObject().put("phase", phase.get()).put("seq", seq)
                            .put("error", android.util.Log.getStackTraceString(t)))
                        raw.abortBracketSequence(h)
                        if (++failures >= 5) throw t
                    }
                }
            } catch (t: Throwable) {
                android.util.Log.e("BudgetProbe", "capture stopped", t)
                capError.set(t)
            } finally {
                queued.forEach { raw.abortBracketSequence(it) }
                synchronized(lock) { capturing.set(false); lock.notifyAll() }
            }
        }, "budget-capture")

        class Parts(val alignMs: Double, val formMs: Double, val runMs: Double, val decMs: Double, val nDets: Int)
        /** One output's work on [reads] in time order: lanes of [lanes] reads, each lane's later
         *  reads moved back onto its first and summed, every lane detected in one call. */
        fun work(reads: List<BudgetRead>, lanes: List<Int>): Parts {
            val ta = now()
            var at = 0
            val laneFrames = lanes.map { k ->
                val rs = reads.subList(at, at + k).map { it.first }; at += k
                if (rs.size == 1) rs else {
                    val pyr = rs.map { fr -> BurstAlign.pyramid(fr.bayer, fr.width, fr.height, alignPool) }
                    val acc = BurstAlign.accumulate((1 until rs.size).map { j -> BurstAlign.step(pyr[j - 1], pyr[j], alignPool) })
                    listOf(rs[0]) + acc.withIndex().map { (j, m) ->
                        val fr = rs[j + 1]
                        RawFrame(BurstAlign.moveBack(fr.bayer, fr.width, fr.height, m, alignPool), fr.width, fr.height,
                            fr.cfaPattern, fr.maxDn, fr.sensorOrientation, fr.whiteBalance, fr.cameraToSrgb)
                    }
                }
            }
            val alignMs = ms(ta)
            val tf = now()
            val tensor = src.formLanesTensor(laneFrames, DoubleArray(lanes.size) { ratio })
            val formMs = ms(tf)
            val dets = tfl.detectTensorBatchOptimized(tensor.batch)
            return Parts(alignMs, formMs, tfl.lastRunMs, tfl.lastDecodeMs, dets.sumOf { d -> d.count { it.confidence >= 0.25f } })
        }
        fun logOut(ph: String, idx: Int, lanes: List<Int>, waitMs: Double, p: Parts, totalMs: Double,
                   sincePrev: Double, latency: Double, span: Double, maxGap: Double, skipped: Int) {
            logger.row("budget_outputs", listOf(ph, idx, lanes.joinToString("+"), lanes.sum(), lanes.size,
                "%.2f".format(waitMs), "%.2f".format(p.alignMs), "%.2f".format(p.formMs), "%.2f".format(p.runMs),
                "%.2f".format(p.decMs), "%.2f".format(totalMs), "%.2f".format(sincePrev), "%.2f".format(latency),
                "%.2f".format(span), "%.2f".format(maxGap), skipped, p.nDets))
            if (idx >= 2) outStats.getOrPut(ph) { ArrayList() } += doubleArrayOf(waitMs, p.alignMs, p.formMs,
                p.runMs, p.decMs, totalMs, sincePrev, latency, span, maxGap, skipped.toDouble())
        }

        var held: List<BudgetRead> = emptyList()
        try {
            capThread.start()
            onStatus("budget: capture only")
            Thread.sleep(3000)
            var lastUsed = 0L
            for (lanes in BUDGET_PATTERNS) {
                if (!running || capError.get() != null) break
                val r = lanes.sum()
                val ph = "p_" + lanes.joinToString("+")
                phase.set(ph)
                onStatus("budget: $ph")
                var prevOut = 0L
                for (idx in 0 until BUDGET_OUTPUTS) {
                    val t0 = now()
                    // The newest r reads newer than the last output's: same moment, freshest.
                    var skipped = 0
                    val reads: List<BudgetRead> = synchronized(lock) {
                        while (capturing.get() && ring.count { it.second.timestamp > lastUsed } < r) lock.wait(50)
                        val fresh = ring.filter { it.second.timestamp > lastUsed }
                        if (fresh.size < r) emptyList() else { skipped = fresh.size - r; fresh.takeLast(r) }
                    }
                    if (reads.isEmpty()) break
                    val waitMs = ms(t0)
                    lastUsed = reads.last().second.timestamp
                    val p = work(reads, lanes)
                    val outNs = SystemClock.elapsedRealtimeNanos()
                    val last = reads.last().second
                    val gaps = reads.zipWithNext { a, b -> (b.second.timestamp - a.second.timestamp) / 1e6 }
                    logOut(ph, idx, lanes, waitMs, p, ms(t0),
                        if (prevOut == 0L) Double.NaN else (outNs - prevOut) / 1e6,
                        (outNs - last.timestamp - last.appliedExpUs * 1000L) / 1e6,
                        (last.timestamp + last.appliedExpUs * 1000L - reads[0].second.timestamp) / 1e6,
                        gaps.maxOrNull() ?: 0.0, skipped)
                    prevOut = outNs
                }
            }
            held = synchronized(lock) { ring.toList().takeLast(6) }
            capturing.set(false)
            capThread.join(3000)
            raw.stopFastCapture()
            // The same work with the camera idle, on the last reads held in memory.
            if (held.size == 6) for (lanes in listOf(listOf(1), listOf(2), listOf(1, 1, 1), listOf(2, 2, 2), List(6) { 1 })) {
                if (!running) break
                val ph = "held_" + lanes.joinToString("+")
                onStatus("budget: $ph")
                for (idx in 0 until 8) {
                    val t0 = now()
                    val p = work(held.take(lanes.sum()), lanes)
                    logOut(ph, idx, lanes, 0.0, p, ms(t0), Double.NaN, Double.NaN, Double.NaN, Double.NaN, 0)
                }
            }
        } finally {
            capturing.set(false)
            runCatching { capThread.join(3000) }
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown() }
            alignPool.shutdown()
        }
        // Summary: medians and 90th percentiles per phase.
        fun q(v: List<Double>, p: Double): Any {
            val s = v.filter { !it.isNaN() }.sorted()
            return if (s.isEmpty()) JSONObject.NULL else Math.round(s[((s.size - 1) * p).toInt()] * 100) / 100.0
        }
        val summary = JSONObject().put("capture_error", capError.get()?.toString() ?: JSONObject.NULL)
        val names = listOf("wait_ms", "align_ms", "form_ms", "run_ms", "dec_ms", "total_ms",
            "since_prev_output_ms", "latency_ms", "span_ms", "max_gap_ms", "skipped_reads")
        for ((ph, rows) in outStats) {
            val o = JSONObject().put("n", rows.size)
            names.forEachIndexed { i, nm -> o.put(nm, JSONObject().put("median", q(rows.map { it[i] }, 0.5)).put("p90", q(rows.map { it[i] }, 0.9))) }
            rawStats[ph]?.let { rs ->
                val gaps = rs.map { it[0] }.filter { !it.isNaN() }
                o.put("raws", JSONObject().put("n", rs.size)
                    .put("gap_ms_median", q(gaps, 0.5))
                    .put("gaps_over_25ms", gaps.count { it > 25.0 })
                    .put("in_hand_ms_median", q(rs.map { it[1] }, 0.5)).put("in_hand_ms_p90", q(rs.map { it[1] }, 0.9)))
            }
            summary.put(ph, o)
        }
        rawStats["capture_only"]?.let { rs ->
            val gaps = rs.map { it[0] }.filter { !it.isNaN() }
            summary.put("capture_only", JSONObject().put("raws", JSONObject().put("n", rs.size)
                .put("gap_ms_median", q(gaps, 0.5)).put("gaps_over_25ms", gaps.count { it > 25.0 })
                .put("in_hand_ms_median", q(rs.map { it[1] }, 0.5)).put("in_hand_ms_p90", q(rs.map { it[1] }, 0.9))))
        }
        runCatching { java.io.File(logger.dir, "budget_summary.json").writeText(summary.toString(2)) }
        onStatus("budget: done" + (capError.get()?.let { " (capture error: ${it.message})" } ?: ""))
        endPass()
    }

    /**
     * Additional-exposure check (2026-10-29): how detection grows with the reads one output
     * spends on its moment, capture and analysis on separate threads at a fixed 10 fps. A capture
     * thread keeps the sensor reading back to back at the key exposure's setting; every
     * [ADDL_PERIOD_MS] the analysis thread forms one output from the newest reads:
     * - single exposure frame: the newest read alone (the key exposure);
     * - additional exposure frame (the frame after one whose image 0 had a weak trace): the newest
     *   [extra] + 1 consecutive reads at the key setting, the first the key exposure, the rest its
     *   additional exposures. [merge]: all moved onto the key ([BurstAlign], LK on the map's and
     *   the previous traces' tiles) and summed into one image, "key setting x k reads aligned" (the
     *   light of k reads, the blur of one; not a longer shutter). Otherwise each read is its own
     *   image, its boxes moved to the key's time by LK on the detector-input images, read to read,
     *   and the detections fused (every kept cluster).
     * Additional exposures share the key's setting, so they are already captured when a frame is
     * planned: nothing has to be requested. Fewer than [extra] when the key's reads would not fit
     * the window's sensor time ([sensorHoldMs]: a 1/30 key takes one, a 1/15 key none). The key's setting: How-to-Sense on the key read alone,
     * gyro curve, one read's blur (Duel2 sg's rule), applied at the capture thread's next burst
     * and chosen again only once reads at the requested setting arrive. The trace is image 0's
     * weak detections: the key alone, or under [merge] the key merged with its additional
     * exposures (the key alone is not detected there).
     *
     * Records as Duel2 (frames.csv, dets.jsonl with out flags, candidate_dets roles base /
     * neighbor, decisions.jsonl), so verify_eval.py reads it, plus addl_frames.csv (every frame:
     * kind, reads, timings, how late the output clock ran).
     */
    fun runAddl(extra: Int, merge: Boolean, curve: HowToSense.Curve, maxFrames: Int,
                onStatus: (String) -> Unit,
                onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit = { _, _, _, _ -> },
                /** Every frame an additional exposure frame, trace or not (run name suffix _every; also
                 *  desk tests, which have no traces). */
                everyFrameAdditional: Boolean = false,
                /** Desk tests only: start at this lattice cell instead of the phone AE's. */
                startCellOverride: Int? = null) {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("the additional-exposure check requires TfliteYoloDetector")
        require(extra in 0..5)
        val name = "addl_$extra" + (if (extra == 0) "" else if (merge) "_merge" else "_sep") +
            if (everyFrameAdditional && extra > 0) "_every" else ""
        val lattice = Grid(gains = Duel.ISOS, exposuresUs = Duel.SHUTTERS_US, digitalBoost = 1.0)
        val ceil = v2AnalogCeil()
        val ae = if (startCellOverride != null) null else meterAeStart(onStatus)
        val (g0, s0) = lattice.indices(startCellOverride
            ?: if (ae != null) nearestCell(lattice, ae.iso, ae.expUs) else lattice.cell(2, 2))
        // The requested key setting: the repeating request's (set at once when it changes), or,
        // legacy, read by the capture thread at every burst.
        val cell = java.util.concurrent.atomic.AtomicInteger(HowToSense.cell(g0, s0))
        ownCaptureThread = true
        startPass(name, isGtReference = false, methodParams = JSONObject()
            .put("mode", name).put("extra_reads", extra).put("merge", merge)
            .put("every_frame_additional", everyFrameAdditional)
            .put("structure", (if (legacyCapture) "capture thread: reads back to back at the key setting " +
                "(bursts of $ADDL_BURST, $ADDL_QUEUED queued)" else "the camera reads the key setting as a " +
                "repeating request, replaced as soon as the key setting changes; a capture thread keeps the " +
                "decoded reads") + "; analysis thread: one output every $ADDL_PERIOD_MS ms from the newest reads")
            .put("single_frame", "the newest read alone (key exposure)")
            .put("additional_frame", "after a frame whose image 0 had a weak trace: the newest ${extra + 1} " +
                "consecutive reads at the key setting, the first the key exposure")
            .put("use", if (extra == 0) "none" else if (merge) "every read moved onto the key (BurstAlign, map and " +
                "previous trace tiles) and summed: key setting x k reads aligned" else "each read its own image, " +
                "boxes moved to the key's time by LK read to read, fused (every kept cluster)")
            .put("trace", if (merge) "weak detections in image 0 (in an additional frame the key merged with its " +
                "additional exposures)" else "weak detections in the key image")
            .put("extra_cap", "additional exposures: at most extra_reads, and only as many as fit 100 ms of " +
                "sensor time with the key (1/240-1/60: 3+, 1/30: 1, 1/15: 0; read holds " +
                (if (legacyCapture) "16.7 / 50 / 170 ms" else "16.7 / 33.4 / 66.8 ms") + ")")
            .put("key_rule", "How-to-Sense on the key read alone, gyro curve, one read's blur (Duel2 sg); " +
                if (legacyCapture) "applied at the capture thread's next burst" else "applied at once (the " +
                    "repeating request is replaced)")
            .put("curve", curve.note)
            .put("start", JSONObject().put("ae", ae?.json() ?: JSONObject.NULL)
                .put("iso", Duel.ISOS[g0]).put("shutter_us", Duel.SHUTTERS_US[s0]))
            .put("isos", JSONArray(Duel.ISOS.toList())).put("shutters_us", JSONArray(Duel.SHUTTERS_US.toList()))
            .put("analog_ceiling", ceil).put("out_conf", V.OUT_THR).put("weak_conf", V.WEAK_LO)
            .put("detector", "yolov8n tflite, conf >= 0.05 kept, vehicles for decisions").put("input_size", 640))
        logger.csv("addl_frames", listOf("idx", "kind", "n_reads", "n_images", "iso", "shutter_us",
            "key_ts", "last_end_ts", "t_output", "wait_ms", "align_ms", "form_ms", "infer_ms", "shift_ms",
            "fusion_ms", "choose_ms", "total_ms", "clock_late_ms", "latency_ms", "max_gap_ms", "skipped_reads",
            "n_out", "n_weak", "moved_to_iso", "moved_to_shutter_us", "rawdec_ms"))
        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        raw.armNativeDecodeValidation()
        onStatus("warming FP16 GPU batches…")
        tfl.warmUpAllBatches()
        val alignPool = Executors.newFixedThreadPool(4)
        val chooseLead = Executors.newSingleThreadExecutor()

        /** A read in the ring: decoded on arrival, or (repeating, not [decodeAll]) still the
         *  camera's buffer, decoded when an output takes it and released unread when it falls
         *  out of the ring. */
        class Read(val ts: Long, val cell: Int, decoded: Pair<RawFrame, RawSensorCapturer.RawMeta>?,
                   val pending: RawSensorCapturer.PendingRead?) {
            @Volatile private var d = decoded
            @Volatile var taken = false
            val frame: RawFrame get() = d!!.first
            val meta: RawSensorCapturer.RawMeta get() = d!!.second
            fun take() { if (d == null) d = pending!!.decode() }
            fun release() { if (!taken && d == null) pending?.close() }
        }
        val lazyDecode = !legacyCapture && !decodeAll
        val ring = ArrayDeque<Read>()
        val lock = java.lang.Object()
        val capturing = java.util.concurrent.atomic.AtomicBoolean(true)
        val capError = java.util.concurrent.atomic.AtomicReference<Throwable?>(null)
        /** Makes [c] the key setting; with the repeating request the camera switches at once. */
        fun requestCell(c: Int) {
            cell.set(c)
            if (!legacyCapture) raw.setRepeating(Duel.SHUTTERS_US[c % 5], minOf(Duel.ISOS[c / 5], ceil),
                android.hardware.camera2.CameraDevice.TEMPLATE_STILL_CAPTURE, label = c, deferDecode = lazyDecode)
        }
        val capThread = if (!legacyCapture) Thread({
            // The repeating request reads the key setting; reads come out labelled with their cell.
            try {
                while (capturing.get() && running) {
                    val read = if (lazyDecode) raw.pollRepeatingPending(50)?.let { Read(it.pending.timestamp, it.label, null, it.pending) }
                        else raw.pollRepeating(50)?.let { Read(it.meta.timestamp, it.label, it.frame to it.meta, null) }
                    if (read == null) continue
                    synchronized(lock) {
                        // Arrivals come from several threads: keep the ring in sensor-time order.
                        var at = ring.size
                        while (at > 0 && ring[at - 1].ts > read.ts) at--
                        ring.add(at, read)
                        while (ring.size > ADDL_RING) ring.removeFirst().release()
                        lock.notifyAll()
                    }
                }
            } catch (t: Throwable) {
                android.util.Log.e("Addl", "capture stopped", t)
                capError.set(t)
            } finally {
                synchronized(lock) { capturing.set(false); lock.notifyAll() }
            }
        }, "addl-capture") else Thread({
            val queued = ArrayDeque<Pair<RawSensorCapturer.BracketHandle, Int>>()
            fun submit() {
                val c = cell.get()
                val us = Duel.SHUTTERS_US[c % 5]; val phys = minOf(Duel.ISOS[c / 5], ceil)
                queued.addLast(raw.beginBracketSequence(List(ADDL_BURST) { us to phys },
                    android.hardware.camera2.CameraDevice.TEMPLATE_STILL_CAPTURE) to c)
            }
            var failures = 0
            try {
                repeat(ADDL_QUEUED) { submit() }
                while (capturing.get() && running) {
                    val (h, c) = queued.removeFirst()
                    submit()
                    try {
                        for (i in 0 until h.count) {
                            val (fr, m) = raw.takeBracketFrame(h, i)
                            synchronized(lock) {
                                ring.addLast(Read(m.timestamp, c, fr to m, null))
                                while (ring.size > ADDL_RING) ring.removeFirst()
                                lock.notifyAll()
                            }
                        }
                        failures = 0
                    } catch (t: Throwable) {
                        android.util.Log.e("Addl", "burst failed", t)
                        raw.abortBracketSequence(h)
                        if (++failures >= 5) throw t
                    }
                }
            } catch (t: Throwable) {
                android.util.Log.e("Addl", "capture stopped", t)
                capError.set(t)
            } finally {
                queued.forEach { raw.abortBracketSequence(it.first) }
                synchronized(lock) { capturing.set(false); lock.notifyAll() }
            }
        }, "addl-capture")

        val map = HowToSense.ObjectMap()
        var prevTrace = false
        var prevTraceCells = BooleanArray(HowToSense.N)
        var lastUsed = 0L
        fun jsonBox(b: DoubleArray) = JSONArray(b.toList())
        fun median(v: List<Double>): Double {
            val s = v.sorted(); val m = s.size
            return if (m % 2 == 1) s[m / 2] else 0.5 * (s[m / 2 - 1] + s[m / 2])
        }
        try {
            if (!legacyCapture) requestCell(cell.get())
            capThread.start()
            var f = 0
            var tick = now()
            while (running && f < maxFrames && capError.get() == null) {
                // ---- the output clock: a frame ADDL_PERIOD_MS after the previous one started, at once
                // when that one overran (lateMs: by how much).
                val lead = tick - now()
                if (lead > 0) Thread.sleep(lead / 1_000_000, (lead % 1_000_000).toInt())
                val t0 = now()
                val lateMs = (t0 - tick) / 1e6
                tick = t0 + ADDL_PERIOD_MS * 1_000_000L
                stepClock.begin()
                // ---- 1. reads: the newest 1 or 1 + additional at the newest read's setting, never used
                // before. Additional exposures: [extra], or fewer when the key's reads would not fit
                // the window's sensor time (a 1/30 key: 1, a 1/15 key: none).
                val keyUs = Duel.SHUTTERS_US[synchronized(lock) { ring.lastOrNull()?.cell ?: cell.get() } % 5]
                val fit = maxOf(0, (ADDL_PERIOD_MS / sensorHoldMs(keyUs)).toInt() - 1)
                val additional = extra > 0 && fit > 0 && (prevTrace || everyFrameAdditional)
                val kind = if (additional) "additional" else "single"
                val need = if (additional) 1 + minOf(extra, fit) else 1
                var skipped = 0
                val reads: List<Read> = synchronized(lock) {
                    fun fresh(): List<Read> {
                        val newest = ring.lastOrNull() ?: return emptyList()
                        return ring.filter { it.ts > lastUsed && it.cell == newest.cell }
                    }
                    while (capturing.get() && fresh().size < need) lock.wait(20)
                    val fr = fresh()
                    if (fr.size < need) emptyList() else {
                        skipped = fr.size - need
                        fr.takeLast(need).also { picked -> picked.forEach { it.taken = true } }
                    }
                }
                if (reads.isEmpty()) break
                // Undecoded picks: decode them now, together.
                val tDec = now()
                if (lazyDecode) reads.map { r -> alignPool.submit { r.take() } }.forEach { it.get() }
                val rawDecMs = ms(tDec)
                val waitMs = ms(t0)
                lastUsed = reads.last().ts
                val key = reads[0]
                val metas = reads.map { it.meta }
                stepClock.captured(metas)
                val c = key.cell
                val gIdx = c / 5; val sIdx = c % 5
                val iso = Duel.ISOS[gIdx]; val phys = minOf(iso, ceil); val ratio = iso.toDouble() / phys
                val gaps = metas.zipWithNext { a, b -> (b.timestamp - a.timestamp) / 1e6 }

                // ---- 2. images. merge: one lane of every read, moved onto the key; else a lane a read.
                val tA = now()
                val orient = (key.frame.sensorOrientation % 360 + 360) % 360
                fun sensorTiles(cells: BooleanArray): BooleanArray? = when (orient) {
                    0 -> cells.copyOf()
                    180 -> BooleanArray(HowToSense.N) { t -> cells[HowToSense.N - 1 - t] }
                    else -> null
                }
                val mapTiles = HowToSense.flowCells(map.weights())
                val lanes: List<List<RawFrame>> = if (reads.size == 1 || !merge) reads.map { listOf(it.frame) } else {
                    val rs = reads.map { it.frame }
                    val tiles = sensorTiles(BooleanArray(HowToSense.N) { mapTiles[it] || prevTraceCells[it] })
                    val pyr = rs.map { fr -> BurstAlign.pyramid(fr.bayer, fr.width, fr.height, alignPool) }
                    val acc = BurstAlign.accumulate((1 until rs.size).map { j -> BurstAlign.step(pyr[j - 1], pyr[j], alignPool, tiles) })
                    listOf(listOf(rs[0]) + acc.withIndex().map { (j, mv) ->
                        val fr = rs[j + 1]
                        RawFrame(BurstAlign.moveBack(fr.bayer, fr.width, fr.height, mv, alignPool), fr.width, fr.height,
                            fr.cfaPattern, fr.maxDn, fr.sensorOrientation, fr.whiteBalance, fr.cameraToSrgb)
                    })
                }
                val alignMs = ms(tA)
                val n = lanes.size
                val tF = now()
                // The choice reads the key alone: a merged lane 0 gets the key's own picture first
                // (formLanesTensor reuses one buffer per lane count).
                val keyRgb: FloatArray? = if (lanes[0].size > 1) {
                    val kt = src.formLanesTensor(listOf(listOf(key.frame)), doubleArrayOf(ratio))
                    tensorRgbRows(kt, 0, kt.batch.transforms[0].padY.toInt())
                } else null
                val tensor = src.formLanesTensor(lanes, DoubleArray(n) { ratio })
                val formMs = ms(tF)
                stepClock.formed()
                val mp0 = tensor.batch.transforms[0]
                val top = mp0.padY.toInt()
                val rgb = keyRgb ?: tensorRgbRows(tensor, 0, top)
                val pre = chooseLead.submit(java.util.concurrent.Callable {
                    val pic = DoubleArray(HowToSense.W * HowToSense.H)
                    HowToSense.pictureRows(rgb, pic, 0 until HowToSense.H)
                    HowToSense.stats(pic, c)
                })

                // ---- 3. detect, every image in one call.
                val dets = tfl.detectTensorBatchOptimized(tensor.batch)
                stepClock.detected()
                val inferMs = tfl.lastRunMs + tfl.lastDecodeMs
                val per = (0 until n).map { a ->
                    V.perImage(dets[a].filter { it.confidence >= 0.05f }.map { d ->
                        V.D(d.confidence.toDouble(), DoubleArray(4) { d.xyxy[it].toDouble() }, d.classId)
                    })
                }
                val samplers = (0 until n).map { a -> com.example.activeperception.acquire.RawBoxSampler(lanes[a][0],
                    metas[0].blackLevels, metas[0].white.toDouble(), lanes[a].drop(1)) }

                // ---- 4. separate images: boxes to the key's time, then fusion.
                var shiftMs = 0.0; var fusionMs = 0.0
                val shiftLog = JSONArray()
                val outK = ArrayList<List<V.D>>()
                var clusters: List<V.Cluster> = emptyList()
                if (n > 1 && per.any { it.out.isNotEmpty() }) {
                    val tS = now()
                    val grays = (0 until n).map { SparseFlow.pyramid(tensorGrayHalf(tensor, it)) }
                    /** Median per-axis displacement (detector-input px) of [box]'s content from
                     *  image [from] to image [to] (as Duel2's shiftOf). */
                    fun shiftOf(box: DoubleArray, from: List<SparseFlow.Img>, to: List<SparseFlow.Img>): DoubleArray {
                        val gx0 = (box[0] * mp0.scale + mp0.padX) / 2; val gy0 = (box[1] * mp0.scale + mp0.padY) / 2
                        val gx1 = (box[2] * mp0.scale + mp0.padX) / 2; val gy1 = (box[3] * mp0.scale + mp0.padY) / 2
                        val pts = SparseFlow.corners(from[0], gx0, gy0, gx1, gy1, 4)
                        if (pts.isEmpty()) return doubleArrayOf(0.0, 0.0)
                        val tr = SparseFlow.track(to, from, pts).filterNotNull()
                        if (tr.isEmpty()) return doubleArrayOf(0.0, 0.0)
                        return doubleArrayOf(median(tr.map { it[0] }) * 2.0 / mp0.scale, median(tr.map { it[1] }) * 2.0 / mp0.scale)
                    }
                    fun moved(b: DoubleArray, s: DoubleArray) = doubleArrayOf(b[0] + s[0], b[1] + s[1], b[2] + s[0], b[3] + s[1])
                    // Image a's box at the key's time, tracked read to read (a -> a-1 -> ... -> 0):
                    // one read apart a car moves ~1/10 of its box, five reads apart about half.
                    fun shiftToKey(a: Int, b: DoubleArray): DoubleArray {
                        var x = b
                        for (k in a downTo 1) x = moved(x, shiftOf(x, grays[k], grays[k - 1]))
                        return doubleArrayOf(x[0] - b[0], x[1] - b[1])
                    }
                    val lowK = ArrayList<List<V.D>>()
                    outK += per[0].out; lowK += per[0].low
                    for (a in 1 until n) {
                        // Cars and the weak boxes near a car are tracked; other weak boxes never
                        // meet a cluster and take the image's median car shift.
                        val sh = java.util.IdentityHashMap<V.D, DoubleArray>()
                        for (d in per[a].out) sh[d] = shiftToKey(a, d.box)
                        val med = if (sh.isEmpty()) doubleArrayOf(0.0, 0.0)
                            else doubleArrayOf(median(sh.values.map { it[0] }), median(sh.values.map { it[1] }))
                        for (d in per[a].low) if (!sh.containsKey(d)) {
                            val same = per[a].out.firstOrNull { it.box.contentEquals(d.box) }
                            sh[d] = when {
                                same != null -> sh[same]!!
                                per[a].out.any { V.iou(it.box, d.box) >= 0.1 } -> shiftToKey(a, d.box)
                                else -> med
                            }
                        }
                        fun toKey(d: V.D) = V.D(d.conf, moved(d.box, sh[d]!!), d.cls)
                        outK += per[a].out.map(::toKey); lowK += per[a].low.map(::toKey)
                        shiftLog.put(JSONObject().put("image", a).put("n_out", per[a].out.size)
                            .put("median_dx", med[0]).put("median_dy", med[1]))
                    }
                    shiftMs = ms(tS)
                    val tFu = now()
                    // Saturation is read at the key-time box (in the dark it is ~0 either way).
                    clusters = V.fuse((0 until n).map { a ->
                        V.FuseImage(outK[a], lowK[a]) { box -> samplers[a].satFrac(box, ratio, Duel.SAT_SITES) } })
                    fusionMs = ms(tFu)
                }
                val kept = clusters.filter { it.status == "kept" }
                val outDets = if (n == 1) per[0].out.map { d -> Detection(FloatArray(4) { d.box[it].toFloat() }, d.conf.toFloat(), d.cls) }
                    else kept.map { k -> Detection(FloatArray(4) { k.box[it].toFloat() }, k.evidence.toFloat(), k.cls) }
                val tOutputNs = StepClock.nowNs()

                // ---- 5. the key setting for the next frames: map (key time), gyro over the key, curve.
                val tC = now()
                fun toPic(b: DoubleArray) = doubleArrayOf(b[0] * mp0.scale + mp0.padX, b[1] * mp0.scale + mp0.padY - top,
                    b[2] * mp0.scale + mp0.padX, b[3] * mp0.scale + mp0.padY - top)
                for (d in if (n == 1) per[0].out else outK.flatten()) map.add(toPic(d.box))
                val st = pre.get()
                val gyro = gyroWindow.mean(key.meta.timestamp, key.meta.timestamp + key.meta.appliedExpUs * 1_000L)
                val speed = HowToSense.gyroSpeeds(gyro.first, map.sizes())
                val choiceNote = JSONObject().put("gyro", JSONObject().put("w", JSONArray(gyro.first.toList()))
                    .put("samples", gyro.second))
                var moved = false
                if (c != cell.get()) choiceNote.put("rule", "the requested setting has not arrived: keep")
                else {
                    val ch = HowToSense.choose(curve, st, speed, map.weights(), map.sizes(), c, HowToSense.DENS)
                    moved = ch.next != c
                    if (moved) requestCell(ch.next)
                    choiceNote.put("rule", "argmax E, move if the gain exceeds the threshold")
                        .put("e", JSONArray(ch.e.toList()))
                        .put("best", JSONObject().put("iso", Duel.ISOS[ch.best / 5]).put("shutter_us", Duel.SHUTTERS_US[ch.best % 5]))
                        .put("e_gain", ch.e[ch.best] - ch.e[c]).put("threshold", ch.threshold).put("moved", moved)
                        .put("speed_median", median(speed.filter { !it.isNaN() }))
                }
                val chooseMs = ms(tC)
                // ---- 6. the trace: image 0's weak detections; the next frame is additional if any.
                prevTrace = per[0].weak.isNotEmpty()
                prevTraceCells = BooleanArray(HowToSense.N).also { cells ->
                    for (t in per[0].weak) {
                        val b = toPic(t.box)
                        for (gy in maxOf(0, (b[1] / HowToSense.CS).toInt())..minOf(HowToSense.GY - 1, (b[3] / HowToSense.CS).toInt()))
                            for (gx in maxOf(0, (b[0] / HowToSense.CS).toInt())..minOf(HowToSense.GX - 1, (b[2] / HowToSense.CS).toInt()))
                                cells[gy * HowToSense.GX + gx] = true
                    }
                }
                stepClock.decided()
                val totalMs = ms(t0)

                // ---- records.
                val roles = List(n) { if (it == 0) "base" else "neighbor" }
                for (a in 0 until n) {
                    val arr = JSONArray()
                    for (d in dets[a]) {
                        if (d.confidence < 0.05f) continue
                        val box = DoubleArray(4) { d.xyxy[it].toDouble() }
                        arr.put(JSONObject().put("xyxy", jsonBox(box)).put("conf", d.confidence.toDouble())
                            .put("class", d.classId).put("sat", samplers[a].satFrac(box, ratio, Duel.SAT_SITES)))
                    }
                    val m = metas[if (merge) 0 else a]
                    logger.jsonl("candidate_dets", JSONObject().put("frame", f).put("role", roles[a])
                        .put("made_by", if (lanes[a].size == 1) "frame" else "track_sum${lanes[a].size}")
                        .put("n_frames", lanes[a].size).put("iso", iso).put("analog_gain", m.appliedIso)
                        .put("analog_gain_req", m.requestedIso).put("digital_gain", ratio)
                        .put("exposure_us", m.appliedExpUs * lanes[a].size).put("frame_exposure_us", m.appliedExpUs)
                        .put("frame_exposure_us_req", m.requestedExpUs).put("sensor_ts", m.timestamp).put("dets", arr))
                }
                val outArr = JSONArray(); val dropArr = JSONArray()
                if (n == 1) for (d in per[0].out) outArr.put(JSONObject().put("xyxy", jsonBox(d.box))
                    .put("evidence", d.conf).put("class", d.cls).put("from", "base"))
                for (k in clusters) {
                    val o = JSONObject().put("xyxy", jsonBox(k.box)).put("evidence", k.evidence)
                        .put("peak", k.peak).put("class", k.cls).put("n_pic", k.nPic)
                        .put("r", JSONArray(k.r.toList())).put("w", JSONArray(k.w.toList()))
                        .put("out", k.status == "kept")
                    if (k.status == "kept") outArr.put(o) else dropArr.put(o.put("reason", k.status))
                }
                logger.jsonl("dets", JSONObject().put("frame", f).put("method", name)
                    .put("roles", JSONArray(roles)).put("dets", outArr).put("dropped", dropArr).put("shifts", shiftLog))
                logger.jsonl("decisions", JSONObject().put("frame", f).put("mode", name).put("kind", kind)
                    .put("n_reads", reads.size).put("n_images", n)
                    .put("reads_ts", JSONArray(metas.map { it.timestamp }))
                    .put("base", JSONObject().put("g_req", iso).put("g_analog_req", phys).put("g_applied", key.meta.appliedIso)
                        .put("digital", ratio).put("s_req", Duel.SHUTTERS_US[sIdx]).put("s_applied", key.meta.appliedExpUs))
                    .put("base_choice", choiceNote)
                    .put("next_key", JSONObject().put("iso", Duel.ISOS[cell.get() / 5]).put("shutter_us", Duel.SHUTTERS_US[cell.get() % 5]))
                    .put("trace", prevTrace).put("n_weak", per[0].weak.size).put("n_cars", per[0].out.size))
                val last = metas.last()
                val lastEnd = last.timestamp + last.appliedExpUs * 1_000L
                logger.row("addl_frames", listOf(f, kind, reads.size, n, iso, Duel.SHUTTERS_US[sIdx],
                    key.meta.timestamp, lastEnd, tOutputNs, "%.1f".format(waitMs), "%.1f".format(alignMs),
                    "%.1f".format(formMs), "%.1f".format(inferMs), "%.1f".format(shiftMs), "%.1f".format(fusionMs),
                    "%.1f".format(chooseMs), "%.1f".format(totalMs), "%.1f".format(lateMs),
                    "%.1f".format((tOutputNs - lastEnd) / 1e6), "%.1f".format(gaps.maxOrNull() ?: 0.0), skipped,
                    outDets.size, per[0].weak.size,
                    if (moved) Duel.ISOS[cell.get() / 5] else "", if (moved) Duel.SHUTTERS_US[cell.get() % 5] else "",
                    "%.1f".format(rawDecMs)))
                val bmp = src.selectedTensorBitmap(tensor, 0)
                val path = saveImage("${frameName(f)}_base", bmp)
                logFrame(f, name, lattice.cell(gIdx, sIdx), iso, Duel.SHUTTERS_US[sIdx], n, reads.size > 1,
                    formMs, inferMs, totalMs, outDets, path, tieBreak = kind, applyBoost = false,
                    captureMs = waitMs, writeDetsLine = false, metaOverride = key.meta)
                runCatching { onFrame(bmp, src.detectionsForTensorPreview(outDets, tensor, 0), iso, Duel.SHUTTERS_US[sIdx]) }
                onStatus("$name f=$f $kind ${reads.size} reads ISO$iso 1/${HowToSense.DENS[sIdx]} out=${outDets.size} " +
                    "${"%.0f".format(totalMs)}ms")
                f++
            }
        } finally {
            capturing.set(false)
            runCatching { capThread.join(3000) }
            synchronized(lock) { ring.forEach { it.release() }; ring.clear() }
            if (!legacyCapture) runCatching { raw.stopRepeating() }
            runCatching { chooseLead.shutdownNow(); alignPool.shutdownNow() }
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown() }
        }
        capError.get()?.let { onStatus("$name: capture stopped (${it.message})") }
        endPass()
    }

    /**
     * The proposed method of 2026-11-03 ("sense", app spec 2026-11-03 §1, B = 2), capture and
     * analysis on separate threads at a fixed 10 fps over the repeating request. Per output:
     * - key = the newest read at the requested key setting, never used before (reads of another
     *   setting, booked before a switch, are passed over);
     * - when the previous output's key image had a weak trace (a vehicle box .05-.25 at IoU < .3
     *   with every .25+ box of that key image, [V.perImage]; the phone's own detections only),
     *   the key and the sum of the key read and the read before it at the same setting go to the
     *   detector in one batch; otherwise the key alone. Gap-free reads ([SENSE_GAPFREE_NS]: 1/60,
     *   1/30) add as they are, a real exposure twice as long; across a gap (1/240, 1/120) the
     *   earlier read is first moved onto the key pixel by pixel ([BurstAlign]; no box moving). The sum needs two reads in the window's sensor time
     *   ([sensorHoldMs]: none at 1/15);
     * - output = the .25+ boxes of the detected images, highest first, NMS at IoU .3;
     * - the next key setting: How-to-Sense on the key picture, gyro curve, [CarPrior] weights,
     *   chosen on its own thread after the output (off the output path).
     * [runAddl] and its 10-29 modes are unchanged. Records: sense_frames.csv (read times, stage
     * times, alignment residual), sense_choices.csv and choices.jsonl (every lattice cell's
     * expected detections, the best, moved or not), candidate_dets in the RayNeo app's form (per
     * image, role key / sum2, every class, conf >= .01), dets.jsonl, decisions.jsonl (per-tile
     * residuals), and every output's key (and sum) as the JPEG an offload sends (the 640
     * detector input, quality [OffloadClient.JPEG_QUALITY]).
     */
    fun runSense(curve: HowToSense.Curve, maxFrames: Int,
                 onStatus: (String) -> Unit,
                 onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit = { _, _, _, _ -> },
                 /** Desk tests only (no traces indoors): every output detects the sum. */
                 everyFrameSum: Boolean = false,
                 /** Desk tests only: start at this lattice cell instead of the phone AE's. */
                 startCellOverride: Int? = null,
                 /** The asset [curve] came from, for the manifest. */
                 curveFile: String = "",
                 /** Measurement only (2026-11-12): after each output with an aligned sum, align the same
                  *  two reads again on the 10-29 runAddl tile subset (the car prior's heaviest cells and
                  *  the previous key's trace cells) and detect that sum too; align_ab.jsonl. The output
                  *  is always the full-tile one. */
                 alignAb: Boolean = false,
                 /** Diagnostics only (2026-11-12): per output, the alignment, analysis, capture and camera
                  *  threads' time on a core and waiting for one over the decode and the alignment, their
                  *  last core, every core's clock; all threads at the start and the end. core_log.jsonl. */
                 coreLog: Boolean = false) {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("sense requires TfliteYoloDetector")
        require(!legacyCapture) { "sense runs on the repeating capture layer only" }
        val name = "sense"
        val lattice = Grid(gains = Duel.ISOS, exposuresUs = Duel.SHUTTERS_US, digitalBoost = 1.0)
        val ceil = v2AnalogCeil()
        val ae = if (startCellOverride != null) null else meterAeStart(onStatus)
        val (g0, s0) = lattice.indices(startCellOverride
            ?: if (ae != null) nearestCell(lattice, ae.iso, ae.expUs) else lattice.cell(2, 2))
        val cell = java.util.concurrent.atomic.AtomicInteger(HowToSense.cell(g0, s0))
        val lazyDecode = !decodeAll
        ownCaptureThread = true
        startPass(name, isGtReference = false, methodParams = JSONObject()
            .put("mode", name).put("version", SENSE_VERSION).put("images_max", 2)
            .put("every_frame_sum", everyFrameSum)
            .put("structure", "the camera reads the key setting as a repeating request, replaced as soon as " +
                "the key setting changes; analysis thread: one output every $ADDL_PERIOD_MS ms from the newest " +
                "reads; the key setting is chosen on its own thread")
            .put("key", "the newest read at the requested key setting, never used before; reads of another " +
                "setting (booked before a switch) are passed over")
            .put("trace", "the previous output's key image: a vehicle box conf ${V.WEAK_LO}-${V.OUT_THR} at IoU < " +
                "${V.PLACE_IOU} with every box >= ${V.OUT_THR} of that key image (phone detections only)")
            .put("sum", "after a trace: the key read + the read before it at the same setting; gap-free reads " +
                "(previous end to key start <= ${SENSE_GAPFREE_NS / 1e6} ms: 1/60, 1/30) added as they are (a real " +
                "exposure twice as long), reads with a gap (1/240, 1/120) after moving the previous read onto the " +
                "key pixel by pixel (BurstAlign tiles); key and sum detected in one batch")
            .put("sum_cap", "only when two reads fit 100 ms of sensor time (1/240-1/30; not 1/15)")
            .put("union", "boxes >= ${V.OUT_THR} of the detected images, highest first, NMS at IoU ${V.PLACE_IOU}")
            .put("key_rule", "How-to-Sense on the key picture, gyro curve, one read's blur, car prior " +
                "(count + 2 x mean) / (outputs + 2) with each output box one car split by overlap / box area; " +
                "chosen off the output path, applied at once (the repeating request is replaced)")
            .put("residual", "per alignment tile, mean |key - read| of half-quad luma (each over its own " +
                "frame mean), before and after the move; and the RayNeo app's sum |key - moved read| / sum key " +
                "(every 7th site); computed beside the detector, off the output path (resid_ms)")
            .put("curve_file", curveFile)
            .put("align_ab", if (!alignAb) JSONObject.NULL else "after each aligned-sum output: the same reads " +
                "aligned on the 10-29 tile subset (HowToSense.flowCells of the car prior + the previous key's " +
                "trace cells) and that sum detected alone (B=1), off the output; align_ab.jsonl")
            .put("core_log", if (!coreLog) JSONObject.NULL else "per output: the alignment pool's 4 threads, the " +
                "analysis, capture and camera threads' time on a core / waiting for one (schedstat) over the decode " +
                "and over the alignment, their last core, every core's clock (read before and after each window, " +
                "outside dec_ms / align_ms); every thread of the app at the start and the end; core_log.jsonl")
            .put("curve_bins", JSONObject().put("blur", curve.blurLo.size).put("brightness", curve.brightLo.size))
            .put("curve", curve.note)
            .put("start", JSONObject().put("ae", ae?.json() ?: JSONObject.NULL)
                .put("iso", Duel.ISOS[g0]).put("shutter_us", Duel.SHUTTERS_US[s0]))
            .put("isos", JSONArray(Duel.ISOS.toList())).put("shutters_us", JSONArray(Duel.SHUTTERS_US.toList()))
            .put("analog_ceiling", ceil)
            .put("detector", "yolov8n tflite, every COCO class decoded (per-class NMS); the method uses the " +
                "vehicle boxes; candidate_dets keep every box of every class with conf >= 0.01")
            .put("input_size", 640)
            .put("saved_jpeg", "key (and sum): the 640 detector input, quality ${OffloadClient.JPEG_QUALITY}"))
        logger.csv("sense_frames", listOf("idx", "kind", "n_reads", "n_images", "iso", "shutter_us",
            "key_ts", "key_end_ts", "prev_ts", "prev_end_ts", "t_output", "wait_ms", "rawdec_ms", "align_ms",
            "resid_ms", "form_ms", "infer_ms", "union_ms", "total_ms", "clock_late_ms", "latency_ms",
            "skipped_reads", "other_setting_reads", "n_out", "n_out_sum_only", "n_weak_key",
            "resid_before_med", "resid_after_med", "resid_after_p90", "tiles_tracked", "resid_raw", "gap_ms", "aligned"))
        logger.csv("sense_choices", listOf("idx", "key_ts", "t_start", "stats_wait_ms", "choose_ms", "rule",
            "moved", "to_iso", "to_shutter_us", "e_gain", "threshold", "speed_median", "prior_outputs"))
        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        raw.armNativeDecodeValidation()
        onStatus("warming FP16 GPU batches…")
        tfl.warmUpAllBatches()
        // coreLog: the pool's threads report their ids (named, otherwise as the default factory makes them).
        val alignTids = java.util.concurrent.ConcurrentHashMap<String, Int>()
        val alignSeq = java.util.concurrent.atomic.AtomicInteger()
        val alignPool = if (!coreLog) Executors.newFixedThreadPool(4) else Executors.newFixedThreadPool(4) { r ->
            val i = alignSeq.getAndIncrement()
            Thread({ alignTids["align$i"] = android.os.Process.myTid(); r.run() }, "sense-align-$i").apply {
                isDaemon = false; priority = Thread.NORM_PRIORITY
            }
        }.also { (it as java.util.concurrent.ThreadPoolExecutor).prestartAllCoreThreads() }
        val chooseLead = Executors.newSingleThreadExecutor()
        val chooser = Executors.newSingleThreadExecutor()
        val residPool = Executors.newSingleThreadExecutor()
        val analysisTid = android.os.Process.myTid()
        val capTid = java.util.concurrent.atomic.AtomicInteger(-1)
        var core: CoreLog? = null

        /** A read in the ring: the camera's buffer until an output takes (decodes) it, or decoded
         *  on arrival under [decodeAll]; released unread when it falls out of the ring. */
        class Read(val ts: Long, val cell: Int, decoded: Pair<RawFrame, RawSensorCapturer.RawMeta>?,
                   val pending: RawSensorCapturer.PendingRead?) {
            @Volatile private var d = decoded
            @Volatile var taken = false
            val frame: RawFrame get() = d!!.first
            val meta: RawSensorCapturer.RawMeta get() = d!!.second
            fun take() { if (d == null) d = pending!!.decode() }
            fun release() { if (!taken && d == null) pending?.close() }
        }
        val ring = ArrayDeque<Read>()
        val lock = java.lang.Object()
        val capturing = java.util.concurrent.atomic.AtomicBoolean(true)
        val capError = java.util.concurrent.atomic.AtomicReference<Throwable?>(null)
        /** Makes [c] the key setting; the camera switches at once. */
        fun requestCell(c: Int) {
            cell.set(c)
            raw.setRepeating(Duel.SHUTTERS_US[c % 5], minOf(Duel.ISOS[c / 5], ceil),
                android.hardware.camera2.CameraDevice.TEMPLATE_STILL_CAPTURE, label = c, deferDecode = lazyDecode)
        }
        val capThread = Thread({
            capTid.set(android.os.Process.myTid())
            try {
                while (capturing.get() && running) {
                    val read = if (lazyDecode) raw.pollRepeatingPending(50)?.let { Read(it.pending.timestamp, it.label, null, it.pending) }
                        else raw.pollRepeating(50)?.let { Read(it.meta.timestamp, it.label, it.frame to it.meta, null) }
                    if (read == null) continue
                    synchronized(lock) {
                        // Arrivals come from several threads: keep the ring in sensor-time order.
                        var at = ring.size
                        while (at > 0 && ring[at - 1].ts > read.ts) at--
                        ring.add(at, read)
                        while (ring.size > ADDL_RING) ring.removeFirst().release()
                        lock.notifyAll()
                    }
                }
            } catch (t: Throwable) {
                android.util.Log.e("Sense", "capture stopped", t)
                capError.set(t)
            } finally {
                synchronized(lock) { capturing.set(false); lock.notifyAll() }
            }
        }, "sense-capture")

        /** Per alignment tile, the mean |a - b| of two half-quad luma images of one size. */
        fun tileResiduals(a: SparseFlow.Img, b: SparseFlow.Img): DoubleArray =
            DoubleArray(BurstAlign.TX * BurstAlign.TY) { t ->
                val tb = BurstAlign.tileBounds(t, a.w, a.h)
                var s = 0.0; var m = 0
                for (y in tb[1]..tb[3]) for (x in tb[0]..tb[2]) {
                    s += Math.abs(a.px[y * a.w + x] - b.px[y * a.w + x]); m++
                }
                if (m > 0) s / m else 0.0
            }
        /** One sum's alignment residual: per tile before and after the move, the RayNeo app's
         *  whole-frame one, and the time it took (beside the detector, off the output path). */
        class Resid(val before: DoubleArray, val after: DoubleArray, val raw: Double, val ms: Double)
        /** The RayNeo app's alignment residual: sum |a - b| over sum a, every 7th Bayer site. */
        fun rawResidual(a: IntArray, b: IntArray): Double {
            var dSum = 0.0; var sSum = 0.0; var i = 0
            val n = minOf(a.size, b.size)
            while (i < n) { dSum += Math.abs(a[i] - b[i]); sSum += a[i]; i += 7 }
            return if (sSum > 0) dSum / sSum else Double.NaN
        }
        fun q(v: List<Double>, p: Double): Double {
            val s = v.filter { !it.isNaN() }.sorted()
            return if (s.isEmpty()) Double.NaN else s[((s.size - 1) * p).toInt()]
        }
        fun jsonBox(b: DoubleArray) = JSONArray(b.toList())
        fun f1(x: Double) = if (x.isNaN()) "" else "%.1f".format(x)
        fun f4(x: Double) = if (x.isNaN()) "" else "%.4f".format(x)

        val prior = CarPrior()
        var prevTrace = false
        /** The previous key's trace cells (picture grid): the 10-29 tile subset's second part (alignAb). */
        var prevTraceCells = BooleanArray(HowToSense.N)
        var lastUsed = 0L
        try {
            requestCell(cell.get())
            capThread.start()
            var f = 0
            var tick = now()
            while (running && f < maxFrames && capError.get() == null) {
                if (coreLog && core == null && capTid.get() > 0 && alignTids.size == 4) {
                    val th = linkedMapOf<String, Int>()
                    for (i in 0 until 4) alignTids["align$i"]?.let { th["align$i"] = it }
                    th["analysis"] = analysisTid
                    capTid.get().takeIf { it > 0 }?.let { th["capture"] = it }
                    CoreLog.findTid("RayNeo-CameraRe")?.let { th["camera_result"] = it }
                    CoreLog.findTid("RayNeo-RawImage")?.let { th["camera_image"] = it }
                    core = CoreLog(th)
                    logger.jsonl("core_log", JSONObject().put("record", "start").put("tracked", core!!.tidsJson())
                        .put("cpus", CoreLog.cpus()).put("freq_mhz", CoreLog.freqsMhz()).put("threads", CoreLog.allThreads()))
                }
                val cl = core
                // ---- the output clock: ADDL_PERIOD_MS after the previous output started, at once
                // when that one overran (lateMs: by how much).
                val lead = tick - now()
                if (lead > 0) Thread.sleep(lead / 1_000_000, (lead % 1_000_000).toInt())
                val t0 = now()
                val lateMs = (t0 - tick) / 1e6
                tick = t0 + outputPeriodMs * 1_000_000L
                stepClock.begin()
                // ---- 1. reads: the newest at the requested setting, never used before (reads of
                // another setting, booked before a switch, are passed over); after a trace, the
                // newest two when two fit the window's sensor time.
                val keyUs = Duel.SHUTTERS_US[cell.get() % 5]
                val twoFit = (outputPeriodMs / sensorHoldMs(keyUs)).toInt() >= 2
                val traceUsed = prevTrace
                val sum = twoFit && (traceUsed || everyFrameSum)
                val kind = if (sum) "key+sum2" else "key"
                val need = if (sum) 2 else 1
                var skipped = 0
                var otherSetting = 0
                val reads: List<Read> = synchronized(lock) {
                    fun fresh(): List<Read> {
                        val want = cell.get()
                        return ring.filter { it.ts > lastUsed && it.cell == want }
                    }
                    while (capturing.get() && fresh().size < need) lock.wait(20)
                    val fr = fresh()
                    if (fr.size < need) emptyList() else {
                        skipped = fr.size - need
                        val want = fr.last().cell
                        otherSetting = ring.count { it.ts > lastUsed && it.cell != want }
                        fr.takeLast(need).also { picked -> picked.forEach { it.taken = true } }
                    }
                }
                if (reads.isEmpty()) break
                // Undecoded picks: decode them now, together.
                val cs0 = cl?.snap()
                val tDec = now()
                if (lazyDecode) reads.map { r -> alignPool.submit { r.take() } }.forEach { it.get() }
                val rawDecMs = ms(tDec)
                val waitMs = ms(t0)
                val cs1 = cl?.snap(); val cc1 = cl?.cores()
                // [reads] is in sensor-time order: the key is the last, the read before it the first.
                lastUsed = reads.last().ts
                val key = reads.last()
                val prev = if (sum) reads.first() else null
                val metas = reads.map { it.meta }
                stepClock.captured(metas)
                val c = key.cell
                val gIdx = c / 5; val sIdx = c % 5
                val iso = Duel.ISOS[gIdx]; val phys = minOf(iso, ceil); val ratio = iso.toDouble() / phys

                // ---- 2. the sum. Gap-free reads (the previous read's end to the key's start within
                // SENSE_GAPFREE_NS: 1/60, 1/30) add as they are, a real exposure of twice the length;
                // reads with a gap (1/240, 1/120) would double a moving car, so the previous read is
                // first moved onto the key tile by tile.
                val tA = now()
                val kf = key.frame
                var movedPrev: RawFrame? = null
                var pyrKey: List<SparseFlow.Img>? = null; var pyrPrev: List<SparseFlow.Img>? = null
                var motion: Array<DoubleArray>? = null
                val gapNs = prev?.let { key.meta.timestamp - (it.meta.timestamp + it.meta.appliedExpUs * 1_000L) }
                val gapFree = gapNs != null && gapNs <= SENSE_GAPFREE_NS
                var pyrMs = Double.NaN; var stepMs = Double.NaN; var moveMs = Double.NaN
                if (prev != null && gapFree) movedPrev = prev.frame
                else if (prev != null) {
                    val pf = prev.frame
                    pyrKey = BurstAlign.pyramid(kf.bayer, kf.width, kf.height, alignPool)
                    pyrPrev = BurstAlign.pyramid(pf.bayer, pf.width, pf.height, alignPool)
                    pyrMs = ms(tA); val tStep = now()
                    motion = BurstAlign.step(pyrKey, pyrPrev, alignPool)
                    stepMs = ms(tStep); val tMove = now()
                    movedPrev = RawFrame(BurstAlign.moveBack(pf.bayer, pf.width, pf.height, motion, alignPool),
                        pf.width, pf.height, pf.cfaPattern, pf.maxDn, pf.sensorOrientation, pf.whiteBalance, pf.cameraToSrgb)
                    moveMs = ms(tMove)
                }
                val alignMs = ms(tA)
                val cs2 = cl?.snap(); val cc2 = cl?.cores(); val fq2 = if (cl != null) CoreLog.freqsMhz() else null
                // alignAb: the 10-29 subset as it stood when this sum was made (prior before this output).
                val subsetCells = if (alignAb && motion != null) {
                    val heavy = HowToSense.flowCells(prior.prior())
                    BooleanArray(HowToSense.N) { heavy[it] || prevTraceCells[it] }
                } else null
                val tracked = motion?.count { it[2] > 0 } ?: 0

                // ---- 3. images: lane 0 the key alone, lane 1 the sum.
                val lanes: List<List<RawFrame>> = if (movedPrev == null) listOf(listOf(kf))
                    else listOf(listOf(kf), listOf(kf, movedPrev))
                val n = lanes.size
                val tF = now()
                val tensor = src.formLanesTensor(lanes, DoubleArray(n) { ratio })
                val formMs = ms(tF)
                stepClock.formed()
                val mp0 = tensor.batch.transforms[0]
                val top = mp0.padY.toInt()
                val rgb = tensorRgbRows(tensor, 0, top)
                // The key picture's statistics for the next setting, beside the detector.
                val pre = chooseLead.submit(java.util.concurrent.Callable {
                    val pic = DoubleArray(HowToSense.W * HowToSense.H)
                    HowToSense.pictureRows(rgb, pic, 0 until HowToSense.H)
                    HowToSense.stats(pic, c)
                })
                // The alignment residual is a record: computed beside the detector, read only after
                // the output.
                // Gap-free sums are not moved: their residual before and after is the same.
                val mpRead = movedPrev; val pk = pyrKey; val pp = pyrPrev; val prevFrame = prev?.frame
                val residF = if (mpRead == null || prevFrame == null) null else residPool.submit(java.util.concurrent.Callable {
                    val tR = now()
                    val keyL = pk?.get(0) ?: BurstAlign.lumaHalf(kf.bayer, kf.width, kf.height, alignPool)
                    val prevL = pp?.get(0) ?: BurstAlign.lumaHalf(prevFrame.bayer, prevFrame.width, prevFrame.height, alignPool)
                    val after = if (mpRead === prevFrame) prevL else BurstAlign.lumaHalf(mpRead.bayer, mpRead.width, mpRead.height, alignPool)
                    Resid(tileResiduals(keyL, prevL), tileResiduals(keyL, after), rawResidual(kf.bayer, mpRead.bayer), ms(tR))
                })

                // ---- 4. detect, key and sum in one call; the output = NMS over their .25+ vehicle
                // boxes. Every class is decoded for the record ([V.perImage] keeps the vehicles; the
                // decoder's NMS is per class, so the vehicle boxes are those of the vehicle decode).
                val dets = tfl.detectTensorBatchAllClasses(tensor.batch)
                stepClock.detected()
                val inferMs = tfl.lastRunMs + tfl.lastDecodeMs
                val per = (0 until n).map { a ->
                    V.perImage(dets[a].filter { it.confidence >= V.WEAK_LO }.map { d ->
                        V.D(d.confidence.toDouble(), DoubleArray(4) { d.xyxy[it].toDouble() }, d.classId)
                    })
                }
                val tU = now()
                val union = V.nms(per.flatMap { it.out }, V.PLACE_IOU)
                val unionMs = ms(tU)
                val outDets = union.map { d -> Detection(FloatArray(4) { d.box[it].toFloat() }, d.conf.toFloat(), d.cls) }
                val tOutputNs = StepClock.nowNs()
                stepClock.decided()
                val totalMs = ms(t0)
                prevTrace = per[0].weak.isNotEmpty()
                val resid = residF?.get()
                val residBefore = resid?.before; val residAfter = resid?.after
                val residRaw = resid?.raw ?: Double.NaN; val residMs = resid?.ms ?: 0.0

                // ---- 5. the next key setting, off the output path: prior with this output's cars.
                fun toPic(b: DoubleArray) = doubleArrayOf(b[0] * mp0.scale + mp0.padX, b[1] * mp0.scale + mp0.padY - top,
                    b[2] * mp0.scale + mp0.padX, b[3] * mp0.scale + mp0.padY - top)
                prior.addOutput(union.map { toPic(it.box) })
                val wPrior = prior.prior(); val szPrior = prior.sizes(); val nPrior = prior.frames
                prevTraceCells = BooleanArray(HowToSense.N).also { cells ->
                    for (t in per[0].weak) {
                        val b = toPic(t.box)
                        for (gy in maxOf(0, (b[1] / HowToSense.CS).toInt())..minOf(HowToSense.GY - 1, (b[3] / HowToSense.CS).toInt()))
                            for (gx in maxOf(0, (b[0] / HowToSense.CS).toInt())..minOf(HowToSense.GX - 1, (b[2] / HowToSense.CS).toInt()))
                                cells[gy * HowToSense.GX + gx] = true
                    }
                }
                val gyro = gyroWindow.mean(key.meta.timestamp, key.meta.timestamp + key.meta.appliedExpUs * 1_000L)
                val fIdx = f; val keyTs = key.meta.timestamp
                chooser.submit {
                    try {
                        val tC = now()
                        val st = pre.get()
                        val statsWaitMs = ms(tC)
                        val speed = HowToSense.gyroSpeeds(gyro.first, szPrior)
                        val speedMed = q(speed.toList(), 0.5)
                        val choice = JSONObject().put("frame", fIdx).put("key_ts", keyTs)
                            .put("cell", c).put("iso", Duel.ISOS[c / 5]).put("shutter_us", Duel.SHUTTERS_US[c % 5])
                            .put("gyro", JSONObject().put("w", JSONArray(gyro.first.toList())).put("samples", gyro.second))
                            .put("speed_median", if (speedMed.isNaN()) JSONObject.NULL else speedMed)
                            .put("prior_outputs", nPrior)
                        if (c != cell.get()) {
                            logger.row("sense_choices", listOf(fIdx, keyTs, tC, f1(statsWaitMs), f1(ms(tC)),
                                "the requested setting has not arrived: keep", 0, "", "", "", "", f1(speedMed), nPrior))
                            logger.jsonl("choices", choice.put("rule", "the requested setting has not arrived: keep")
                                .put("moved", false))
                        } else {
                            val ch = HowToSense.choose(curve, st, speed, wPrior, szPrior, c, HowToSense.DENS)
                            val mv = ch.next != c && running
                            if (mv) requestCell(ch.next)
                            logger.row("sense_choices", listOf(fIdx, keyTs, tC, f1(statsWaitMs), f1(ms(tC)),
                                "argmax E, move if the gain exceeds the threshold", if (mv) 1 else 0,
                                if (mv) Duel.ISOS[ch.next / 5] else "", if (mv) Duel.SHUTTERS_US[ch.next % 5] else "",
                                f4(ch.e[ch.best] - ch.e[c]), f4(ch.threshold), f1(speedMed), nPrior))
                            // The expected detections of every lattice cell (cell = ISO index x 5 + shutter index).
                            logger.jsonl("choices", choice.put("rule", "argmax E, move if the gain exceeds the curve's standard error")
                                .put("e", JSONArray(ch.e.toList()))
                                .put("best", JSONObject().put("cell", ch.best).put("iso", Duel.ISOS[ch.best / 5])
                                    .put("shutter_us", Duel.SHUTTERS_US[ch.best % 5]))
                                .put("e_gain", ch.e[ch.best] - ch.e[c]).put("threshold", ch.threshold).put("moved", mv)
                                .put("next", JSONObject().put("cell", if (mv) ch.next else c)
                                    .put("iso", Duel.ISOS[(if (mv) ch.next else c) / 5])
                                    .put("shutter_us", Duel.SHUTTERS_US[(if (mv) ch.next else c) % 5])))
                        }
                    } catch (t: Throwable) {
                        android.util.Log.e("Sense", "key choice failed", t)
                    }
                }

                // ---- records.
                // candidate_dets in the RayNeo app's form: one line per detected image, role key /
                // sum2, its reads newest first, every box of every class the detector returns
                // (conf >= .01), the alignment residual of the sum.
                val roles = lanes.map { k -> if (k.size == 1) "key" else "sum${k.size}" }
                val newestFirst = metas.reversed()
                for (a in 0 until n) {
                    val arr = JSONArray()
                    for (d in dets[a]) if (d.confidence >= 0.01f) arr.put(JSONObject()
                        .put("xyxy", jsonBox(DoubleArray(4) { d.xyxy[it].toDouble() }))
                        .put("conf", d.confidence.toDouble()).put("class", d.classId))
                    val m = key.meta
                    logger.jsonl("candidate_dets", JSONObject().put("frame", f).put("role", roles[a])
                        .put("made_by", if (a == 0) "frame" else if (gapFree) "gapfree_sum" else "aligned_sum")
                        .put("gap_ms", if (a == 0 || gapNs == null) JSONObject.NULL else Math.round(gapNs / 1e3) / 1e3)
                        .put("n_reads", lanes[a].size)
                        .put("reads_ts", JSONArray(newestFirst.take(lanes[a].size).map { it.timestamp }))
                        .put("reads_end_ts", JSONArray(newestFirst.take(lanes[a].size).map { it.timestamp + it.appliedExpUs * 1_000L }))
                        .put("iso", iso).put("analog_gain", m.appliedIso).put("analog_gain_req", m.requestedIso)
                        .put("digital_gain", ratio).put("frame_exposure_us", m.appliedExpUs)
                        .put("frame_exposure_us_req", m.requestedExpUs).put("sensor_ts", m.timestamp)
                        .put("align_residual", if (a == 0 || residRaw.isNaN()) JSONObject.NULL else JSONArray(listOf(residRaw)))
                        .put("dets", arr))
                }
                val keyOut = per[0].out
                val outArr = JSONArray()
                for (d in union) outArr.put(JSONObject().put("xyxy", jsonBox(d.box)).put("evidence", d.conf)
                    .put("class", d.cls).put("from", if (keyOut.any { it === d }) "key" else roles.last()).put("out", true))
                logger.jsonl("dets", JSONObject().put("frame", f).put("method", name)
                    .put("roles", JSONArray(roles)).put("dets", outArr))
                logger.jsonl("decisions", JSONObject().put("frame", f).put("mode", name).put("version", SENSE_VERSION)
                    .put("kind", kind).put("n_reads", reads.size).put("n_images", n)
                    .put("reads_ts", JSONArray(metas.map { it.timestamp }))
                    .put("reads_end_ts", JSONArray(metas.map { it.timestamp + it.appliedExpUs * 1_000L }))
                    .put("key_ts", key.meta.timestamp)
                    .put("base", JSONObject().put("g_req", iso).put("g_analog_req", phys).put("g_applied", key.meta.appliedIso)
                        .put("digital", ratio).put("s_req", Duel.SHUTTERS_US[sIdx]).put("s_applied", key.meta.appliedExpUs))
                    .put("trace", traceUsed).put("n_weak_key", per[0].weak.size).put("n_out", union.size)
                    .put("gap_ms", gapNs?.let { Math.round(it / 1e3) / 1e3 } ?: JSONObject.NULL)
                    .put("aligned", if (prev == null) JSONObject.NULL else !gapFree)
                    .put("residual", if (residAfter == null) JSONObject.NULL else JSONObject()
                        .put("before", JSONArray(residBefore!!.map { Math.round(it * 1e4) / 1e4 }))
                        .put("after", JSONArray(residAfter.map { Math.round(it * 1e4) / 1e4 }))
                        .put("tracked_points", motion?.let { m -> JSONArray(m.map { it[2] }) } ?: JSONObject.NULL)))
                val keyEnd = key.meta.timestamp + key.meta.appliedExpUs * 1_000L
                val prevMeta = prev?.meta
                logger.row("sense_frames", listOf(f, kind, reads.size, n, iso, Duel.SHUTTERS_US[sIdx],
                    key.meta.timestamp, keyEnd, prevMeta?.timestamp ?: "",
                    prevMeta?.let { it.timestamp + it.appliedExpUs * 1_000L } ?: "", tOutputNs,
                    f1(waitMs), f1(rawDecMs), f1(alignMs), f1(residMs), f1(formMs), f1(inferMs), "%.2f".format(unionMs),
                    f1(totalMs), f1(lateMs), f1((tOutputNs - keyEnd) / 1e6), skipped, otherSetting,
                    union.size, union.count { d -> keyOut.none { it === d } }, per[0].weak.size,
                    residBefore?.let { f4(q(it.toList(), 0.5)) } ?: "", residAfter?.let { f4(q(it.toList(), 0.5)) } ?: "",
                    residAfter?.let { f4(q(it.toList(), 0.9)) } ?: "", if (motion != null) tracked else "", f4(residRaw),
                    gapNs?.let { "%.3f".format(it / 1e6) } ?: "", if (prev == null) "" else if (gapFree) 0 else 1))
                val bmp = src.selectedTensorBitmap(tensor, 0)
                val path = logger.saveJpegAsync("${frameName(f)}_key", bmp, OffloadClient.JPEG_QUALITY)
                if (n > 1) logger.saveJpegAsync("${frameName(f)}_sum", src.selectedTensorBitmap(tensor, 1),
                    OffloadClient.JPEG_QUALITY)
                logFrame(f, name, lattice.cell(gIdx, sIdx), iso, Duel.SHUTTERS_US[sIdx], n, n > 1,
                    formMs, inferMs, totalMs, outDets, path, tieBreak = kind, applyBoost = false,
                    captureMs = waitMs, writeDetsLine = false, metaOverride = key.meta)
                runCatching { onFrame(bmp, src.detectionsForTensorPreview(outDets, tensor, 0), iso, Duel.SHUTTERS_US[sIdx]) }
                // ---- coreLog: this output's decode and alignment windows.
                if (cl != null && cs0 != null && cs1 != null && cs2 != null && cc1 != null && cc2 != null) {
                    fun num(x: Double): Any = if (x.isNaN()) JSONObject.NULL else Math.round(x * 100) / 100.0
                    logger.jsonl("core_log", JSONObject().put("record", "output").put("frame", f)
                        .put("key_ts", key.meta.timestamp).put("n_images", n).put("aligned", motion != null)
                        .put("gap_free", movedPrev != null && motion == null)
                        .put("dec_ms", num(rawDecMs)).put("align_ms", num(alignMs)).put("pyramid_ms", num(pyrMs))
                        .put("step_ms", num(stepMs)).put("move_ms", num(moveMs))
                        .put("dec", cl.window(cs0, cs1)).put("align", cl.window(cs1, cs2))
                        .put("cores_after_dec", cl.coresJson(cc1)).put("cores_after_align", cl.coresJson(cc2))
                        .put("freq_mhz", fq2))
                }
                // ---- alignAb: the same reads on the 10-29 tile subset, after the output.
                if (subsetCells != null && pyrKey != null && pyrPrev != null && motion != null && prev != null) {
                    val orient = (kf.sensorOrientation % 360 + 360) % 360
                    val tiles = when (orient) {
                        0 -> subsetCells
                        180 -> BooleanArray(HowToSense.N) { subsetCells[HowToSense.N - 1 - it] }
                        else -> null
                    }
                    val pf = prev.frame
                    val tSs = now()
                    val mvSub = BurstAlign.step(pyrKey, pyrPrev, alignPool, tiles)
                    val stepSubMs = ms(tSs); val tMs = now()
                    val movedSub = RawFrame(BurstAlign.moveBack(pf.bayer, pf.width, pf.height, mvSub, alignPool),
                        pf.width, pf.height, pf.cfaPattern, pf.maxDn, pf.sensorOrientation, pf.whiteBalance, pf.cameraToSrgb)
                    val moveSubMs = ms(tMs)
                    // Tiles whose whole-quad shift differs (moveBack rounds half-quad px x 2).
                    val shiftDiffer = motion.indices.count { t ->
                        Math.round(motion[t][0] * 2) != Math.round(mvSub[t][0] * 2) ||
                            Math.round(motion[t][1] * 2) != Math.round(mvSub[t][1] * 2)
                    }
                    val subTensor = src.formLanesTensor(listOf(listOf(kf, movedSub)), doubleArrayOf(ratio))
                    val detsSub = tfl.detectTensorBatchAllClasses(subTensor.batch)[0]
                    val perSub = V.perImage(detsSub.filter { it.confidence >= V.WEAK_LO }.map { d ->
                        V.D(d.confidence.toDouble(), DoubleArray(4) { d.xyxy[it].toDouble() }, d.classId)
                    })
                    val unionSub = V.nms(per[0].out + perSub.out, V.PLACE_IOU)
                    fun boxes(ds: List<Detection>) = JSONArray().also { a ->
                        for (d in ds) if (d.confidence >= 0.01f) a.put(JSONObject()
                            .put("xyxy", jsonBox(DoubleArray(4) { d.xyxy[it].toDouble() }))
                            .put("conf", d.confidence.toDouble()).put("class", d.classId))
                    }
                    logger.jsonl("align_ab", JSONObject().put("frame", f).put("key_ts", key.meta.timestamp)
                        .put("iso", iso).put("shutter_us", Duel.SHUTTERS_US[sIdx]).put("orientation", orient)
                        .put("subset_tiles", tiles?.count { it } ?: JSONObject.NULL)
                        .put("tracked_full", motion.count { it[2] > 0 }).put("tracked_subset", mvSub.count { it[2] > 0 })
                        .put("pyramid_ms", pyrMs).put("step_full_ms", stepMs).put("move_full_ms", moveMs)
                        .put("step_subset_ms", stepSubMs).put("move_subset_ms", moveSubMs)
                        .put("tiles_shift_differ", shiftDiffer)
                        .put("moved_diff", rawResidual(movedPrev!!.bayer, movedSub.bayer))
                        .put("n_out_full", union.size).put("n_out_subset", unionSub.size)
                        .put("key_out", per[0].out.size).put("sum_out_full", per[1].out.size)
                        .put("sum_out_subset", perSub.out.size)
                        .put("dets_sum_full", boxes(dets[1])).put("dets_sum_subset", boxes(detsSub)))
                }
                onStatus("$name f=$f $kind ISO$iso 1/${HowToSense.DENS[sIdx]} out=${outDets.size} " +
                    "${"%.0f".format(totalMs)}ms")
                f++
            }
        } finally {
            if (coreLog) runCatching {
                logger.jsonl("core_log", JSONObject().put("record", "end").put("freq_mhz", CoreLog.freqsMhz())
                    .put("threads", CoreLog.allThreads()))
            }
            capturing.set(false)
            // The chooser may still replace the repeating request: let it finish first.
            chooser.shutdown()
            runCatching { chooser.awaitTermination(2, java.util.concurrent.TimeUnit.SECONDS) }
            runCatching { capThread.join(3000) }
            synchronized(lock) { ring.forEach { it.release() }; ring.clear() }
            runCatching { raw.stopRepeating() }
            runCatching { chooseLead.shutdownNow(); residPool.shutdownNow(); alignPool.shutdownNow() }
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown() }
        }
        capError.get()?.let { onStatus("$name: capture stopped (${it.message})") }
        endPass()
    }

    // ---------- SoS, deadline first (app request 2026-11-26) ----------

    /**
     * SoS with the deadline first (app request 2026-11-26). One slot every [outputPeriodMs] (B) from
     * the first read. At the slot's start the newest read that has arrived — whatever its setting;
     * no waiting for a switch to land — is the key: decoded (RAW saturation counted), formed, detected
     * alone (B = 1), and output at once. If that key output has a hesitation (a vehicle box .05-.25 at
     * IoU < .3 with every box >= .25), a second picture is chosen ([HowToSense.second]: the cells the
     * key's reads reach, Em with lambda, saturation inheritance) and made only when the time left in
     * the slot exceeds its predicted cost (p90 of this run's recent costs on the same path); the merged
     * output (NMS .3 of the .25+ vehicle boxes) replaces the key output only if it is done before the
     * slot ends, else it is discarded. Gap reads (1/240, 1/120) are aligned before they are added;
     * gap-free reads (1/60, 1/30) are added as they are. The key setting (Key Exposure) is chosen after
     * the slot's output on its own thread, as in [runSense]; the camera reads only the key setting.
     */
    fun runSos(curve: HowToSense.Curve, maxFrames: Int,
               onStatus: (String) -> Unit,
               onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit = { _, _, _, _ -> },
               /** Desk tests only: start at this lattice cell instead of the phone AE's. */
               startCellOverride: Int? = null,
               /** The asset [curve] came from, for the manifest. */
               curveFile: String = "",
               /** How much the key's and the second picture's detections move together (request §2-3). */
               lambda: Double = 1.0,
               /** Desk tests only (no hesitations indoors): look at a second picture after every key. */
               everyFrameSecond: Boolean = false,
               /** Align every tile (the 11-26 form) instead of the tiles that matter. */
               alignAll: Boolean = false) {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("sos requires TfliteYoloDetector")
        require(!legacyCapture) { "sos runs on the repeating capture layer only" }
        val name = "sos"
        val lattice = Grid(gains = Duel.ISOS, exposuresUs = Duel.SHUTTERS_US, digitalBoost = 1.0)
        val ceil = v2AnalogCeil()
        val periodNs = outputPeriodMs * 1_000_000L
        val ae = if (startCellOverride != null) null else meterAeStart(onStatus)
        val (g0, s0) = lattice.indices(startCellOverride
            ?: if (ae != null) nearestCell(lattice, ae.iso, ae.expUs) else lattice.cell(2, 2))
        val cell = java.util.concurrent.atomic.AtomicInteger(HowToSense.cell(g0, s0))
        ownCaptureThread = true
        startPass(name, isGtReference = false, methodParams = JSONObject()
            .put("mode", name).put("version", SOS_VERSION)
            .put("slot", "one slot every B = $outputPeriodMs ms from the first read; the key output at once, " +
                "the second picture's merged output replaces it only if done before the slot ends (late: discarded)")
            .put("key", "the newest read that has arrived at the slot's start, whatever its setting (no waiting " +
                "for a setting switch to land); decoded with its RAW saturation counted; detected alone (B = 1)")
            .put("look", "the key output has a vehicle box conf ${V.WEAK_LO}-${V.OUT_THR} at IoU < ${V.PLACE_IOU} " +
                "with every box >= ${V.OUT_THR}" + if (everyFrameSecond) " (desk: every key)" else "")
            .put("every_frame_second", everyFrameSecond)
            .put("second_choice", "HowToSense.second: cells the key read and the reads before it at its setting " +
                "reach (shutter +0..2 steps = k 1, 2, 4 reads; any ISO; not the key's cell) and one other read at " +
                "the key's cell; P = curve(blur, brightness) x clip factor with brightness of the cell, blur k=1 key " +
                "read, gap-free sum k x key, aligned sum one key read (+0: the residual term is not measured), clip " +
                "+ the key read's RAW-saturated share when the cell's exposure is < ${HowToSense.CLIP} of the key's; " +
                "Em = A + lambda M + (1 - lambda) I (digital k = 1 at lambda 1); the pick (2026-11-27): the largest " +
                "Em among the candidates the reads reach, that add value (Em > A) and whose predicted cost fits the " +
                "time left; ties to larger k")
            .put("lambda", lambda)
            .put("second_make", "k = 1: the key read at digital ratio target ISO / the key's analog ISO; sums: the " +
                "newest k reads at the key's setting, gap-free (end-to-start <= ${SENSE_GAPFREE_NS / 1e6} ms) added as " +
                "they are, gap reads moved onto the key (BurstAlign, all tiles) then added; other read: decoded and " +
                "formed at the key's ratio, detected alone; sum -> demosaic -> downscale -> digital -> one clip -> sRGB")
            .put("second_cost", "predicted (2026-11-27) from parts measured all the time, each the p90 of its last " +
                "$SOS_COST_WINDOW: decode (key, every slot), one alignment step (every aligned sum's time / (k - 1), " +
                "and a warm-up alignment), forming and detecting (key and second); digital = form + det; other read " +
                "and gap-free sum = dec + form + det; aligned k-sum = dec + (k - 1) x step + form + det; + 2 ms. " +
                "Start values before any sample: dec 12, step 25, form 6, det 16 ms. The pick needs predicted < time " +
                "left; abandoned before the alignment or the detection when the rest no longer fits")
            .put("raw_saturation", "RAW pixels >= white level over a ${RawFrame.SAT_BX} x ${RawFrame.SAT_BY} sensor " +
                "grid (native count of every pixel), placed on the picture grid by bin centre")
            .put("union", "boxes >= ${V.OUT_THR} of the key and the second picture, highest first, NMS IoU ${V.PLACE_IOU}")
            .put("key_rule", "as sense: How-to-Sense on the key picture, gyro curve, one read's blur, car prior; " +
                "chosen after the slot's output on its own thread, applied at once (the repeating request is replaced)")
            .put("request_template", "PREVIEW (as the baselines' parallel stream)")
            .put("align_tiles", if (alignAll) "all ${BurstAlign.TX} x ${BurstAlign.TY} tiles" else "2026-11-27: only " +
                "the tiles that matter are tracked: the car prior's heaviest cells (HowToSense.flowCells, at most " +
                "${HowToSense.MAX_FLOW_CELLS}; an even sample while the prior is empty) and the cells under this key's " +
                "hesitation boxes; the other tiles take their neighbours' motion (BurstAlign.clean); the whole frame is " +
                "still moved. Picture cells map to sensor tiles at orientation 0 / 180; other orientations track all")
            .put("warm_up", "before the first slot, off the clock: one decode, formation, detection, statistics " +
                "and alignment on the first two reads (not an output)")
            .put("stats", "the key picture's statistics on the alignment pool beside the key detection, four bands")
            .put("curve_file", curveFile)
            .put("curve_bins", JSONObject().put("blur", curve.blurLo.size).put("brightness", curve.brightLo.size))
            .put("curve", curve.note)
            .put("start", JSONObject().put("ae", ae?.json() ?: JSONObject.NULL)
                .put("iso", Duel.ISOS[g0]).put("shutter_us", Duel.SHUTTERS_US[s0]))
            .put("analog_ceiling", ceil)
            .put("detector", "yolov8n tflite, every COCO class decoded (per-class NMS); vehicle boxes used")
            .put("saved_jpeg", "key and second picture: the 640 detector input, quality 95"))
        logger.csv("sos_frames", listOf("slot", "frame", "slot_start_ns", "slot_end_ns", "late_start_ms", "key_ts",
            "key_iso", "key_shutter_us", "req_iso", "req_shutter_us", "switching", "t_key_out_ns", "t_final_ns",
            "key_dec_ms", "key_form_ms", "key_infer_ms", "key_out_ms", "n_out_key", "n_weak_key", "look", "status",
            "reason", "path", "c_iso", "c_shutter_us", "k", "digital", "lambda", "em", "a", "m", "i", "predicted_ms",
            "predicted_from", "remaining_ms", "actual_ms", "sec_dec_ms", "sec_align_ms", "sec_form_ms", "sec_infer_ms",
            "union_ms", "n_out_final", "n_out_second_only", "reads_avail", "gap_ms", "raw_max", "raw_sat_cell_max", "note"))
        logger.csv("sense_choices", listOf("idx", "key_ts", "t_start", "stats_wait_ms", "choose_ms", "rule",
            "moved", "to_iso", "to_shutter_us", "e_gain", "threshold", "speed_median", "prior_outputs"))
        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        val src2 = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        raw.armNativeDecodeValidation()
        onStatus("warming FP16 GPU batches…")
        tfl.warmUpAllBatches()
        val alignPool = Executors.newFixedThreadPool(4)
        val chooseLead = Executors.newSingleThreadExecutor()
        val chooser = Executors.newSingleThreadExecutor()

        /** A read in the ring: the camera's buffer until it is decoded (once: the slot and the tick
         *  record share it); released unread when it falls out of the ring. */
        class Read(val ts: Long, val cell: Int, val expUs: Long, val pending: RawSensorCapturer.PendingRead) {
            @Volatile private var d: Pair<RawFrame, RawSensorCapturer.RawMeta>? = null
            @Volatile var taken = false
            val frame: RawFrame get() = d!!.first
            val meta: RawSensorCapturer.RawMeta get() = d!!.second
            fun take() { synchronized(this) { if (d == null) d = pending.decode(satCount = true) } }
            fun release() { if (!taken && d == null) pending.close() }
        }
        val ring = ArrayDeque<Read>()
        val lock = java.lang.Object()
        val capturing = java.util.concurrent.atomic.AtomicBoolean(true)
        val capError = java.util.concurrent.atomic.AtomicReference<Throwable?>(null)
        fun requestCell(c: Int) {
            cell.set(c)
            raw.setRepeating(Duel.SHUTTERS_US[c % 5], minOf(Duel.ISOS[c / 5], ceil),
                android.hardware.camera2.CameraDevice.TEMPLATE_PREVIEW, label = c, deferDecode = true)
        }
        val capThread = Thread({
            try {
                while (capturing.get() && running) {
                    val p = raw.pollRepeatingPending(50) ?: continue
                    val read = Read(p.pending.timestamp, p.label, p.pending.exposureUs, p.pending)
                    synchronized(lock) {
                        var at = ring.size
                        while (at > 0 && ring[at - 1].ts > read.ts) at--
                        ring.add(at, read)
                        while (ring.size > ADDL_RING) ring.removeFirst().release()
                        lock.notifyAll()
                    }
                }
            } catch (t: Throwable) {
                android.util.Log.e("Sos", "capture stopped", t)
                capError.set(t)
            } finally {
                synchronized(lock) { capturing.set(false); lock.notifyAll() }
            }
        }, "sos-capture")
        // The tick record's newest read is this ring's.
        tickSourceOverride = TickRecorder.TickSource {
            val r = synchronized(lock) { ring.lastOrNull() } ?: return@TickSource null
            val iso = Duel.ISOS[r.cell / 5]; val phys = minOf(iso, ceil)
            TickRecorder.TickRead(r.ts, iso, phys, r.expUs, iso.toDouble() / phys, "manual") {
                runCatching { r.take(); r.frame }.getOrNull()
            }
        }

        fun q(v: List<Double>, p: Double): Double {
            val s = v.filter { !it.isNaN() }.sorted()
            return if (s.isEmpty()) Double.NaN else s[((s.size - 1) * p).toInt()]
        }
        fun jsonBox(b: DoubleArray) = JSONArray(b.toList())
        fun f1(x: Double) = if (x.isNaN()) "" else "%.1f".format(x)
        fun f4(x: Double) = if (x.isNaN()) "" else "%.4f".format(x)
        fun detsOf(u: List<V.D>) = u.map { d -> Detection(FloatArray(4) { d.box[it].toFloat() }, d.conf.toFloat(), d.cls) }
        fun detsJson(ds: List<Detection>) = JSONArray().also { a -> ds.forEach { a.put(detJson(it)) } }
        fun vehicle(ds: List<Detection>) = V.perImage(ds.filter { it.confidence >= V.WEAK_LO }.map { d ->
            V.D(d.confidence.toDouble(), DoubleArray(4) { d.xyxy[it].toDouble() }, d.classId)
        })
        fun allDets(ds: List<Detection>) = JSONArray().also { a ->
            for (d in ds) if (d.confidence >= 0.01f) a.put(JSONObject()
                .put("xyxy", jsonBox(DoubleArray(4) { d.xyxy[it].toDouble() }))
                .put("conf", d.confidence.toDouble()).put("class", d.classId))
        }

        // Second-picture cost (2026-11-27): built from parts measured all the time, so a path never
        // made (a 4-read aligned sum) is still predicted from what the others measure:
        //   decode (the key's, every slot; the older reads decode in parallel), one alignment step
        //   (every aligned sum and the warm-up, per step), forming and detecting (key and second),
        //   each the p90 of its last SOS_COST_WINDOW; an aligned k-sum has k - 1 alignment steps.
        val decTimes = ArrayDeque<Double>(); val alignStepTimes = ArrayDeque<Double>()
        val formTimes = ArrayDeque<Double>(); val detTimes = ArrayDeque<Double>()
        // The second picture's own decode (older reads) and forming, used once 3 are in: the key's
        // decode competes at the slot start and ran 30-80 % slower at p90 on the desk (11-26/27).
        val secDecTimes = ArrayDeque<Double>(); val secFormTimes = ArrayDeque<Double>()
        fun push(d: ArrayDeque<Double>, v: Double) { if (!v.isNaN()) { d.addLast(v); while (d.size > SOS_COST_WINDOW) d.removeFirst() } }
        fun p90(d: ArrayDeque<Double>, start: Double) = if (d.isEmpty()) start else q(d.toList(), 0.9)
        val actualCosts = HashMap<String, ArrayDeque<Double>>()
        fun predicted(key: String): Pair<Double, String> {
            val path = key.substringBefore('/'); val k = key.substringAfter('/').toInt()
            val dec = if (secDecTimes.size >= 3) p90(secDecTimes, 12.0) else p90(decTimes, 12.0)
            val form = if (secFormTimes.size >= 3) p90(secFormTimes, 6.0) else p90(formTimes, 6.0)
            val det = p90(detTimes, 16.0)
            val step = p90(alignStepTimes, 25.0)
            val over = 2.0
            return when (path) {
                "digital" -> (form + det + over) to "form %.0f + det %.0f".format(form, det)
                "other_read", "gapfree_sum" -> (dec + form + det + over) to "dec %.0f + form %.0f + det %.0f".format(dec, form, det)
                else -> (dec + (k - 1) * step + form + det + over) to
                    "dec %.0f + %d x align %.0f + form %.0f + det %.0f".format(dec, k - 1, step, form, det)
            }
        }
        fun addCost(key: String, ms: Double) {
            val d = actualCosts.getOrPut(key) { ArrayDeque() }
            d.addLast(ms); while (d.size > SOS_COST_WINDOW) d.removeFirst()
        }

        val prior = CarPrior()
        var lastKeyTs = 0L
        try {
            requestCell(cell.get())
            capThread.start()
            // Warm-up, off the clock and not an output: the first decode (with the native decode's
            // one-time check), formation, detection, statistics and an alignment run once here, so
            // the first slot does not pay for code run the first time (~160 ms on the desk).
            synchronized(lock) { while (capturing.get() && running && ring.size < 2) lock.wait(20) }
            runCatching {
                val two = synchronized(lock) { ring.takeLast(2) }
                two.forEach { it.take() }
                val wf = two.map { it.frame }
                val wt = src.formLanesTensor(listOf(listOf(wf.last())), doubleArrayOf(1.0))
                tfl.detectTensorBatchAllClasses(wt.batch)
                val wtop = wt.batch.transforms[0].padY.toInt()
                val wpic = DoubleArray(HowToSense.W * HowToSense.H)
                HowToSense.pictureRows(tensorRgbRows(wt, 0, wtop), wpic, 0 until HowToSense.H)
                HowToSense.mergeStats(listOf(HowToSense.statsSums(wpic, cell.get(), 0 until HowToSense.H)))
                val wp = wf.map { fr -> BurstAlign.pyramid(fr.bayer, fr.width, fr.height, alignPool) }
                val mv = BurstAlign.step(wp[1], wp[0], alignPool)
                BurstAlign.moveBack(wf[0].bayer, wf[0].width, wf[0].height, mv, alignPool)
                // A second warm alignment is the first sample of one alignment step (the first ran cold).
                val tw2 = now()
                val wp2 = wf.map { fr -> BurstAlign.pyramid(fr.bayer, fr.width, fr.height, alignPool) }
                val wTiles = if (alignAll) null else HowToSense.flowCells(DoubleArray(HowToSense.N) { 1.0 / HowToSense.N }).let { c ->
                    when ((wf[0].sensorOrientation % 360 + 360) % 360) { 0 -> c; 180 -> BooleanArray(HowToSense.N) { t -> c[HowToSense.N - 1 - t] }; else -> null } }
                BurstAlign.moveBack(wf[0].bayer, wf[0].width, wf[0].height, BurstAlign.step(wp2[1], wp2[0], alignPool, wTiles), alignPool)
                push(alignStepTimes, ms(tw2))
                src2.formLanesTensor(listOf(wf), doubleArrayOf(1.0))
            }.onFailure { android.util.Log.w("Sos", "warm-up failed", it) }
            val clock0 = StepClock.nowNs()
            var slot = 0
            var f = 0
            while (running && f < maxFrames && capError.get() == null) {
                // ---- the slot: B after the first read's arrival; a late start (the previous slot's
                // key path overran) jumps to the slot the clock is in.
                slot = maxOf(slot, ((StepClock.nowNs() - clock0) / periodNs).toInt())
                val slotStart = clock0 + slot * periodNs
                val slotEnd = slotStart + periodNs
                val lead = slotStart - StepClock.nowNs()
                if (lead > 0) Thread.sleep(lead / 1_000_000, (lead % 1_000_000).toInt())
                val tStart = StepClock.nowNs()
                val lateMs = (tStart - slotStart) / 1e6
                val thisSlot = slot
                slot++
                val key: Read? = synchronized(lock) { ring.lastOrNull() }
                if (key == null || key.ts <= lastKeyTs) {
                    logger.row("sos_frames", listOf(thisSlot, "", slotStart, slotEnd, f1(lateMs), key?.ts ?: "") +
                        List(41) { "" } + listOf("no new read since the last slot"))
                    continue
                }
                key.taken = true
                lastKeyTs = key.ts
                stepClock.begin()
                val tDec = now()
                if (runCatching { key.take() }.isFailure) {
                    logger.row("sos_frames", listOf(thisSlot, "", slotStart, slotEnd, f1(lateMs), key.ts) +
                        List(41) { "" } + listOf("key read released before decode"))
                    continue
                }
                val keyDecMs = ms(tDec)
                push(decTimes, keyDecMs)
                val kf = key.frame; val km = key.meta
                val keyCell = key.cell
                val gIdx = keyCell / 5; val sIdx = keyCell % 5
                val iso = Duel.ISOS[gIdx]; val phys = minOf(iso, ceil); val ratio = iso.toDouble() / phys
                val reqCell = cell.get()
                val switching = keyCell != reqCell
                stepClock.captured(listOf(km))

                // ---- key: form, detect alone, output at once.
                val tF = now()
                val tensor = src.formLanesTensor(listOf(listOf(kf)), doubleArrayOf(ratio))
                val keyFormMs = ms(tF)
                push(formTimes, keyFormMs)
                stepClock.formed()
                val mp0 = tensor.batch.transforms[0]
                val top = mp0.padY.toInt()
                val rgb = tensorRgbRows(tensor, 0, top)
                // The key picture's statistics beside the detector, on the idle alignment pool: four
                // bands of whole grid rows.
                val pic = DoubleArray(HowToSense.W * HowToSense.H)
                val bandRows = HowToSense.H / 4
                val pre = (0 until 4).map { b ->
                    alignPool.submit(java.util.concurrent.Callable {
                        val rows = b * bandRows until (b + 1) * bandRows
                        HowToSense.pictureRows(rgb, pic, rows)
                        HowToSense.statsSums(pic, keyCell, rows)
                    })
                }
                val dets0 = tfl.detectTensorBatchAllClasses(tensor.batch)[0]
                val keyInferMs = tfl.lastRunMs + tfl.lastDecodeMs
                stepClock.detected()
                val per0 = vehicle(dets0)
                val keyOut = V.nms(per0.out, V.PLACE_IOU)
                val tKeyOut = StepClock.nowNs()
                stepClock.decided()
                push(detTimes, keyInferMs)
                val keyBmp = src.selectedTensorBitmap(tensor, 0)
                val keyPath = logger.saveJpegAsync("${frameName(f)}_key", keyBmp, 95)
                ticks?.publish(TickRecorder.Out(f, tKeyOut, key.ts, detsJson(detsOf(keyOut)), keyPath, "key"))

                // ---- second picture.
                val look = per0.weak.isNotEmpty() || everyFrameSecond
                var status = if (look) "" else "not looked"
                var reason = ""
                var choice: HowToSense.SecondChoice? = null
                var pick: HowToSense.SecondCand? = null
                var predMs = Double.NaN; var predFrom = ""; var remainingMs = Double.NaN; var actualMs = Double.NaN
                var secDecMs = Double.NaN; var secAlignMs = Double.NaN; var secFormMs = Double.NaN
                var secInferMs = Double.NaN; var unionMs = Double.NaN
                var finalOut = keyOut
                var tFinal = tKeyOut
                var secDets: List<Detection>? = null
                var secBmp: Bitmap? = null
                var secReads: List<Long> = emptyList()
                var digital = Double.NaN
                var rawSat: DoubleArray? = null
                val tSt = now()
                val st = HowToSense.mergeStats(pre.map { it.get() })
                val statsWaitMs = ms(tSt)
                val sizes = prior.sizes()
                val gyro = gyroWindow.mean(km.timestamp, km.timestamp + km.appliedExpUs * 1_000L)
                val speed = HowToSense.gyroSpeeds(gyro.first, sizes)
                val sameCell: List<Read> = synchronized(lock) {
                    val out = ArrayList<Read>()
                    var i = ring.indexOf(key)
                    while (i >= 0 && out.size < 4 && ring[i].cell == keyCell) { out += ring[i]; i-- }
                    out
                }
                val prevRead = sameCell.getOrNull(1)
                // The tiles an aligned sum tracks: the prior's heaviest cells + this key's hesitation cells.
                val orientK = (kf.sensorOrientation % 360 + 360) % 360
                val alignCells: BooleanArray? = if (alignAll) null else {
                    val c = HowToSense.flowCells(prior.prior())
                    for (d in per0.weak) {
                        val x0 = d.box[0] * mp0.scale + mp0.padX; val x1 = d.box[2] * mp0.scale + mp0.padX
                        val y0 = d.box[1] * mp0.scale + mp0.padY - top; val y1 = d.box[3] * mp0.scale + mp0.padY - top
                        for (gy in maxOf(0, (y0 / HowToSense.CS).toInt())..minOf(HowToSense.GY - 1, (y1 / HowToSense.CS).toInt()))
                            for (gx in maxOf(0, (x0 / HowToSense.CS).toInt())..minOf(HowToSense.GX - 1, (x1 / HowToSense.CS).toInt()))
                                c[gy * HowToSense.GX + gx] = true
                    }
                    c
                }
                val alignTiles: BooleanArray? = alignCells?.let { c -> when (orientK) {
                    0 -> c
                    180 -> BooleanArray(HowToSense.N) { t -> c[HowToSense.N - 1 - t] }
                    else -> null
                } }
                val gapNs = prevRead?.let { key.ts - (it.ts + it.expUs * 1_000L) }
                val gapFree = if (gapNs != null) gapNs <= SENSE_GAPFREE_NS else sIdx >= 2
                if (look) {
                    rawSat = kf.satBins?.let {
                        HowToSense.rawSatCells(it, RawFrame.SAT_BX, RawFrame.SAT_BY, kf.width * 2, kf.height * 2,
                            kf.sensorOrientation, mp0.scale, mp0.padX, mp0.padY, top)
                    } ?: DoubleArray(HowToSense.N)
                    val ch = HowToSense.second(curve, st, speed, prior.prior(), sizes, keyCell, rawSat, gapFree,
                        sameCell.size, prevRead != null, lambda)
                    choice = ch
                    // 2026-11-27 (user's call): the pick is the largest Em among the candidates the
                    // reads reach, that add value, and whose predicted cost fits the time left.
                    remainingMs = (slotEnd - StepClock.nowNs()) / 1e6
                    val gainers = ch.cands.filter { it.feasible && it.em - it.a > 1e-9 }
                    val left = remainingMs
                    val fit = HowToSense.pickSecond(gainers, keyCell) { predicted("${it.path.tag}/${it.k}").first < left }
                    pick = fit
                    val pk = fit
                    if (ch.pick == null) { status = "skipped"; reason = ch.note }
                    else if (gainers.isEmpty()) { status = "skipped"; reason = "no candidate adds value (Em = A)" }
                    else if (pk == null) {
                        val top = HowToSense.pickSecond(gainers, keyCell) { true }!!
                        status = "skipped"
                        reason = "nothing fits: best ${top.path.tag} k=${top.k} predicted %.0f ms >= %.0f ms left"
                            .format(predicted("${top.path.tag}/${top.k}").first, left)
                    } else {
                        val ck = "${pk.path.tag}/${pk.k}"
                        val (pm, pf) = predicted(ck)
                        predMs = pm; predFrom = pf
                        run {
                            val tMake = StepClock.nowNs()
                            fun leftMs() = (slotEnd - StepClock.nowNs()) / 1e6
                            fun spentMs() = (StepClock.nowNs() - tMake) / 1e6
                            val targetIso = if (pk.path == HowToSense.SecondPath.OTHER_READ) iso else Duel.ISOS[pk.cell / 5]
                            digital = targetIso.toDouble() / phys
                            var abandoned: String? = null
                            val lane: List<RawFrame>? = when (pk.path) {
                                HowToSense.SecondPath.DIGITAL -> { secReads = listOf(key.ts); listOf(kf) }
                                HowToSense.SecondPath.OTHER_READ -> {
                                    val r = prevRead!!
                                    val t = now()
                                    runCatching { r.take(); listOf(r.frame) }.getOrNull().also {
                                        secDecMs = ms(t); secReads = listOf(r.ts)
                                    }
                                }
                                else -> {
                                    val olds = sameCell.subList(1, pk.k)
                                    secReads = sameCell.take(pk.k).map { it.ts }
                                    val t = now()
                                    val ok = runCatching {
                                        olds.map { r -> alignPool.submit { r.take() } }.forEach { it.get() }
                                    }.isSuccess
                                    secDecMs = ms(t)
                                    push(secDecTimes, secDecMs)
                                    if (!ok) null
                                    else if (pk.path == HowToSense.SecondPath.GAPFREE_SUM) listOf(kf) + olds.map { it.frame }
                                    else if (pm - spentMs() > leftMs()) { abandoned = "before the alignment"; null }
                                    else {
                                        val ta = now()
                                        val rs = listOf(kf) + olds.map { it.frame }
                                        val pyr = rs.map { fr -> BurstAlign.pyramid(fr.bayer, fr.width, fr.height, alignPool) }
                                        val acc = BurstAlign.accumulate((1 until rs.size).map { j ->
                                            BurstAlign.step(pyr[j - 1], pyr[j], alignPool, alignTiles) })
                                        val moved = acc.withIndex().map { (j, mv) ->
                                            val fr = rs[j + 1]
                                            RawFrame(BurstAlign.moveBack(fr.bayer, fr.width, fr.height, mv, alignPool),
                                                fr.width, fr.height, fr.cfaPattern, fr.maxDn, fr.sensorOrientation,
                                                fr.whiteBalance, fr.cameraToSrgb)
                                        }
                                        secAlignMs = ms(ta)
                                        push(alignStepTimes, secAlignMs / (pk.k - 1))
                                        listOf(kf) + moved
                                    }
                                }
                            }
                            if (lane == null && abandoned == null) { status = "skipped"; reason = "reads released before decode" }
                            else if (lane != null) {
                                val tf2 = now()
                                val t2 = src2.formLanesTensor(listOf(lane), doubleArrayOf(digital))
                                secFormMs = ms(tf2)
                                push(secFormTimes, secFormMs)
                                val detP90 = q(detTimes.toList(), 0.9).let { if (it.isNaN()) 16.0 else it }
                                if (detP90 > leftMs()) abandoned = "before the detection"
                                else {
                                    val ti = now()
                                    val d2 = tfl.detectTensorBatchAllClasses(t2.batch)[0]
                                    secInferMs = ms(ti)
                                    push(detTimes, secInferMs)
                                    secDets = d2
                                    val tu = now()
                                    val merged = V.nms(keyOut + vehicle(d2).out, V.PLACE_IOU)
                                    unionMs = ms(tu)
                                    val tDone = StepClock.nowNs()
                                    actualMs = (tDone - tMake) / 1e6
                                    addCost(ck, actualMs)
                                    secBmp = src2.selectedTensorBitmap(t2, 0)
                                    if (tDone <= slotEnd) {
                                        status = "made"
                                        finalOut = merged
                                        tFinal = tDone
                                        stepClock.decided()
                                    } else {
                                        status = "discarded"
                                        reason = "done %.1f ms after the slot end".format((tDone - slotEnd) / 1e6)
                                    }
                                }
                            }
                            if (abandoned != null) { status = "discarded"; reason = "abandoned $abandoned" }
                        }
                    }
                }
                val secPath = secBmp?.let { logger.saveJpegAsync("${frameName(f)}_second", it, 95) } ?: ""
                if (status == "made") ticks?.publish(TickRecorder.Out(f, tFinal, key.ts, detsJson(detsOf(finalOut)),
                    keyPath, "merged with the second picture ($secPath)"))
                val outDets = detsOf(finalOut)

                // ---- the next key setting, off the output path (as sense).
                fun toPic(b: DoubleArray) = doubleArrayOf(b[0] * mp0.scale + mp0.padX, b[1] * mp0.scale + mp0.padY - top,
                    b[2] * mp0.scale + mp0.padX, b[3] * mp0.scale + mp0.padY - top)
                prior.addOutput(finalOut.map { toPic(it.box) })
                val wPrior = prior.prior(); val szPrior = prior.sizes(); val nPrior = prior.frames
                val fIdx = f; val keyTs = key.ts
                chooser.submit {
                    try {
                        val tC = now()
                        val sp = HowToSense.gyroSpeeds(gyro.first, szPrior)
                        val speedMed = q(sp.toList(), 0.5)
                        val ch = JSONObject().put("frame", fIdx).put("key_ts", keyTs)
                            .put("cell", keyCell).put("iso", iso).put("shutter_us", Duel.SHUTTERS_US[sIdx])
                            .put("gyro", JSONObject().put("w", JSONArray(gyro.first.toList())).put("samples", gyro.second))
                            .put("speed_median", if (speedMed.isNaN()) JSONObject.NULL else speedMed)
                            .put("prior_outputs", nPrior)
                        if (keyCell != cell.get()) {
                            logger.row("sense_choices", listOf(fIdx, keyTs, tC, "0.0", f1(ms(tC)),
                                "the requested setting has not arrived: keep", 0, "", "", "", "", f1(speedMed), nPrior))
                            logger.jsonl("choices", ch.put("rule", "the requested setting has not arrived: keep").put("moved", false))
                        } else {
                            val c = HowToSense.choose(curve, st, sp, wPrior, szPrior, keyCell, HowToSense.DENS)
                            val mv = c.next != keyCell && running
                            if (mv) requestCell(c.next)
                            logger.row("sense_choices", listOf(fIdx, keyTs, tC, "0.0", f1(ms(tC)),
                                "argmax E, move if the gain exceeds the threshold", if (mv) 1 else 0,
                                if (mv) Duel.ISOS[c.next / 5] else "", if (mv) Duel.SHUTTERS_US[c.next % 5] else "",
                                f4(c.e[c.best] - c.e[keyCell]), f4(c.threshold), f1(speedMed), nPrior))
                            logger.jsonl("choices", ch.put("rule", "argmax E, move if the gain exceeds the curve's standard error")
                                .put("e", JSONArray(c.e.toList())).put("best", c.best).put("moved", mv)
                                .put("next", if (mv) c.next else keyCell))
                        }
                    } catch (t: Throwable) {
                        android.util.Log.e("Sos", "key choice failed", t)
                    }
                }

                // ---- records.
                val keyEnd = km.timestamp + km.appliedExpUs * 1_000L
                logger.jsonl("candidate_dets", JSONObject().put("frame", f).put("role", "key").put("made_by", "frame")
                    .put("reads_ts", JSONArray(listOf(key.ts))).put("iso", iso).put("analog_gain", km.appliedIso)
                    .put("digital_gain", ratio).put("frame_exposure_us", km.appliedExpUs).put("sensor_ts", km.timestamp)
                    .put("dets", allDets(dets0)))
                val pk = pick
                if (secDets != null && pk != null) logger.jsonl("candidate_dets", JSONObject().put("frame", f)
                    .put("role", "second").put("made_by", pk.path.tag).put("n_reads", secReads.size)
                    .put("reads_ts", JSONArray(secReads))
                    .put("iso", if (pk.path == HowToSense.SecondPath.OTHER_READ) iso else Duel.ISOS[pk.cell / 5])
                    .put("shutter_us_total", Duel.SHUTTERS_US[sIdx].toLong() * pk.k).put("digital_gain", digital)
                    .put("status", status).put("dets", allDets(secDets!!)))
                val outArr = JSONArray()
                for (d in finalOut) outArr.put(JSONObject().put("xyxy", jsonBox(d.box)).put("evidence", d.conf)
                    .put("class", d.cls).put("from", if (keyOut.any { it === d }) "key" else "second").put("out", true))
                logger.jsonl("dets", JSONObject().put("frame", f).put("method", name).put("dets", outArr))
                logger.jsonl("decisions", JSONObject().put("frame", f).put("slot", thisSlot).put("mode", name)
                    .put("version", SOS_VERSION).put("key_ts", key.ts).put("key_cell", keyCell).put("req_cell", reqCell)
                    .put("switching", switching).put("look", look).put("status", status).put("reason", reason)
                    .put("lambda", lambda).put("reads_avail", sameCell.size)
                    .put("align_tiles", alignTiles?.count { it } ?: if (alignAll) BurstAlign.TX * BurstAlign.TY else JSONObject.NULL)
                    .put("gap_ms", gapNs?.let { Math.round(it / 1e3) / 1e3 } ?: JSONObject.NULL).put("gap_free", gapFree)
                    .put("candidates", choice?.let { c -> JSONArray().also { a ->
                        for (x in c.cands) a.put(JSONObject().put("iso", Duel.ISOS[x.cell / 5])
                            .put("shutter_us", Duel.SHUTTERS_US[x.cell % 5]).put("k", x.k).put("path", x.path.tag)
                            .put("a", x.a).put("m", x.m).put("i", x.i).put("lambda", x.lambda).put("em", x.em)
                            .put("feasible", x.feasible))
                    } } ?: JSONObject.NULL)
                    .put("best", choice?.best?.let { "${Duel.ISOS[it.cell / 5]}/${Duel.SHUTTERS_US[it.cell % 5]}/${it.path.tag}" } ?: JSONObject.NULL)
                    .put("pick", pk?.let { "${Duel.ISOS[it.cell / 5]}/${Duel.SHUTTERS_US[it.cell % 5]}/${it.path.tag}" } ?: JSONObject.NULL)
                    .put("pick_by_em", choice?.pick?.let { "${Duel.ISOS[it.cell / 5]}/${Duel.SHUTTERS_US[it.cell % 5]}/${it.path.tag}" } ?: JSONObject.NULL)
                    .put("pick_rule", "largest Em among reachable candidates that add value and whose predicted cost fits the time left")
                    .put("note", choice?.note ?: "")
                    .put("raw_max", kf.rawMax)
                    .put("raw_sat", rawSat?.let { r -> JSONArray(r.map { Math.round(it * 1e4) / 1e4 }) } ?: JSONObject.NULL)
                    .put("stats_wait_ms", Math.round(statsWaitMs * 10) / 10.0)
                    .put("decide_after_key_out_ms", if (remainingMs.isNaN()) JSONObject.NULL else
                        Math.round(((slotEnd - tKeyOut) / 1e6 - remainingMs) * 10) / 10.0)
                    .put("predicted_ms", if (predMs.isNaN()) JSONObject.NULL else predMs)
                    .put("remaining_ms", if (remainingMs.isNaN()) JSONObject.NULL else remainingMs)
                    .put("actual_ms", if (actualMs.isNaN()) JSONObject.NULL else actualMs))
                logger.row("sos_frames", listOf(thisSlot, f, slotStart, slotEnd, f1(lateMs), key.ts, iso,
                    Duel.SHUTTERS_US[sIdx], Duel.ISOS[reqCell / 5], Duel.SHUTTERS_US[reqCell % 5], if (switching) 1 else 0,
                    tKeyOut, tFinal, f1(keyDecMs), f1(keyFormMs), f1(keyInferMs), f1((tKeyOut - slotStart) / 1e6),
                    keyOut.size, per0.weak.size, if (look) 1 else 0, status, reason, pk?.path?.tag ?: "",
                    pk?.let { if (it.path == HowToSense.SecondPath.OTHER_READ) iso else Duel.ISOS[it.cell / 5] } ?: "",
                    pk?.let { Duel.SHUTTERS_US[sIdx].toLong() * it.k } ?: "", pk?.k ?: "", f4(digital),
                    pk?.lambda ?: "", pk?.let { f4(it.em) } ?: "", pk?.let { f4(it.a) } ?: "", pk?.let { f4(it.m) } ?: "",
                    pk?.let { f4(it.i) } ?: "", f1(predMs), predFrom, f1(remainingMs), f1(actualMs), f1(secDecMs),
                    f1(secAlignMs), f1(secFormMs), f1(secInferMs), if (unionMs.isNaN()) "" else "%.2f".format(unionMs),
                    finalOut.size, finalOut.count { d -> keyOut.none { it === d } }, sameCell.size,
                    gapNs?.let { "%.3f".format(it / 1e6) } ?: "", kf.rawMax,
                    rawSat?.let { r -> f4(r.maxOrNull() ?: 0.0) } ?: "", choice?.note ?: ""))
                logFrame(f, name, lattice.cell(gIdx, sIdx), iso, Duel.SHUTTERS_US[sIdx], if (status == "made") 2 else 1,
                    status == "made", keyFormMs, keyInferMs, (tFinal - tStart) / 1e6, outDets, keyPath,
                    tieBreak = status, applyBoost = false, captureMs = keyDecMs, writeDetsLine = false,
                    metaOverride = km, publishTick = false)
                runCatching { onFrame(keyBmp, src.detectionsForTensorPreview(outDets, tensor, 0), iso, Duel.SHUTTERS_US[sIdx]) }
                onStatus("$name f=$f ISO$iso 1/${HowToSense.DENS[sIdx]} out=${outDets.size} second=${status.ifEmpty { "-" }} " +
                    "key ${"%.0f".format((tKeyOut - slotStart) / 1e6)}ms")
                f++
            }
        } finally {
            tickSourceOverride = null
            capturing.set(false)
            chooser.shutdown()
            runCatching { chooser.awaitTermination(2, java.util.concurrent.TimeUnit.SECONDS) }
            runCatching { capThread.join(3000) }
            synchronized(lock) { ring.forEach { it.release() }; ring.clear() }
            runCatching { raw.stopRepeating() }
            runCatching { chooseLead.shutdownNow(); alignPool.shutdownNow() }
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown(); src2.shutdown() }
        }
        capError.get()?.let { onStatus("$name: capture stopped (${it.message})") }
        endPass()
    }

    // ---------- PhysSweep (Lens/ATI-style physical-sweep baseline, sense/baselines.py) ----------

    /** Lens-style physical sweep (Baek et al., ICLR 2025; `sense.baselines.PhysSweep`):
     *  candidate cells are VISITED physically, one capture per frame, and each captured
     *  frame is that frame's logged output — the sweep pays the real capture latency the
     *  virtual probe avoids (manuscript §3.2, T_phys >= N/f). After a sweep the
     *  best-observed cell (V3 sumconf, own captures only) holds for [hold] frames, then
     *  the sweep repeats. [full] sweeps every cell; otherwise the ISO column at the
     *  shutter row of the previous sweep's winner (row 0 cold start — the sim re-meters
     *  an AE shutter per frame, which would cost an extra capture here; deviation noted
     *  in the manifest). Scores are recorded the frame they are captured, which carries
     *  the same information as the sim's read-previous-frame convention. */
    fun runPhysSweep(full: Boolean, hold: Int, maxFrames: Int,
                     onStatus: (String) -> Unit,
                     v2: Boolean = false,
                     onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }) {
        val g = if (v2) v2SpaceCur else grid
        fun eff(iso: Int) = if (v2) iso else effIso(iso)
        val tag = (if (v2) "physsweep_v2" else "physsweep") +
            (if (full) "_full_h$hold" else "_col_h$hold")
        startPass(tag, isGtReference = false, methodParams = JSONObject()
            .put("baseline", "phys_sweep_lens_iclr25")
            .put("full", full).put("hold", hold)
            .put("space", if (v2) "v2_lattice_5x5" else "device_grid")
            .put("session", if (v2) v2SessionTag else "device_grid")
            .put("gain_rungs", JSONArray((if (v2) v2GainRungs else grid.gains).toList()))
            .put("col_shutter_rule", "previous_winner_row (sim uses per-frame AE metering)"))
        logger.csv("candidates", listOf("frame", "cell", "gain", "exposure_us",
            "sum_conf", "chosen", "tie_break"))
        withFastPipeline(onStatus) { pipe ->
            var sweepSh = 0
            var i = 0; var h = 0; var best = -1
            val obs = ArrayList<Pair<Double, Int>>()
            var f = 0
            while (running && f < maxFrames) {
                val cells: List<Int> = if (full) (0 until g.nGain * g.nShutter).toList()
                    else (0 until g.nGain).map { g.cell(it, sweepSh) }
                val sweeping = i < cells.size
                val cell: Int
                if (sweeping) {
                    cell = cells[i]; i++
                } else {
                    if (h == 0 && best < 0) {
                        best = obs.maxByOrNull { it.first }?.second ?: cells[0]
                        sweepSh = g.indices(best).second
                    }
                    cell = best; h++
                }
                val (gi, sj) = g.indices(cell)
                val gainVal = g.gains[gi]; val expUs = g.exposuresUs[sj]
                val t0 = now()
                stepClock.begin()
                val tf: Long
                val tensor: Exp21TensorResult
                val dets: List<Detection>
                if (v2) {
                    val r = pipe.captureV2Cell(gainVal, expUs) ?: break
                    tf = now(); tensor = r.first; dets = r.second
                } else {
                    val frames = pipe.capture(expUs, gainVal, 1)
                    if (frames.isEmpty()) break
                    tf = now()
                    val (t, all) = pipe.formAndDetect(frames, pipe.identityCell)
                    tensor = t; dets = all[0]
                }
                val formMs = ms(tf)
                stepClock.decided()
                val totalMs = ms(t0)
                val score = sumConf(dets)
                if (sweeping) obs.add(score to cell)
                logger.row("candidates", listOf(f, cell, eff(gainVal), expUs,
                    "%.5f".format(score), if (!sweeping) 1 else 0,
                    if (sweeping) "sweep" else "hold"))
                val bmp = pipe.bitmap(tensor, 0)
                val path = saveImage(
                    "${frameName(f)}_${isoExpTag(eff(gainVal), expUs)}", bmp)
                logFrame(f, "physsweep", cell, gainVal, expUs, 1, false, formMs,
                    pipe.inferMs, totalMs, dets, path,
                    tieBreak = if (sweeping) "sweep" else "hold", applyBoost = !v2,
                    captureMs = msBetween(t0, tf))
                onFrame(bmp, pipe.previewDets(dets, tensor, 0), eff(gainVal), expUs)
                onStatus("PhysSweep f=$f ${if (sweeping) "sweep" else "hold"} cell=$cell " +
                    "score=${"%.2f".format(score)} ${"%.0f".format(totalMs)}ms")
                if (!sweeping && h >= hold) { i = 0; h = 0; best = -1; obs.clear() }
                f++
            }
        }
        endPass()
    }

    /** Sensor time one read holds (ms). Repeating request (switch probe 2026-10-31, S26): frame
     *  interval = the exposure, 16.7 up to 1/60, 33.4 at 1/30, 66.7 at 1/15. Legacy queues
     *  (2026-10-29): a 1/30 read ~46 ms before the next read starts, a 1/15 read ~146 ms,
     *  budgeted a little above (50, 170): at 46 / 146 fast PhysSweep's windows after a long read
     *  still ran ~6% over 100 ms on average. */
    private fun sensorHoldMs(exposureUs: Int) = when (exposureUs) {
        in 0..16_667 -> 16.7
        in 16_668..33_334 -> if (legacyCapture) 50.0 else 33.4
        else -> if (legacyCapture) 170.0 else 66.8
    }

    /**
     * Fast PhysSweep (2026-10-29): [runPhysSweep] (Baek et al., ICLR 2025) in the parallel
     * structure. The sweep no longer takes output frames: every output is the best-scored cell's
     * read, and the window's spare sensor time visits the next sweep cells (at most
     * [PHYS_FAST_CANDIDATES] a window, within its 100 ms; a 1/30 read holds the sensor ~46 ms,
     * a 1/15 read ~146 ms, so a 1/15 cell goes alone and the windows after it visit fewer cells
     * until the time is paid back). Every visited image is detected only to score its cell (V3 sum of confidences of the
     * cell's own image, as PhysSweep); candidates never enter the output (no fusion). The sweep
     * runs on over the 25 v2 cells in PhysSweep's order with no hold (sweeping no longer costs an
     * output); best = the cell with the highest latest score. Cold start: cell 0, as PhysSweep's
     * first frame. Runs only with parallel capture.
     */
    fun runPhysSweepFast(maxFrames: Int, onStatus: (String) -> Unit,
                         onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit = { _, _, _, _ -> }) {
        check(parallelCapture) { "fast PhysSweep runs only with parallel capture" }
        // Fast PhysSweep plans every read of a window two windows ahead and needs each planned
        // read to come, so it runs on queued requests as on 2026-10-29, PHYS_FAST_DEPTH kept
        // outstanding so the sensor does not idle. On the repeating request a planned output
        // setting could be replaced before it was ever read (11-04 bright: two of three runs
        // stopped after 14 and 43 outputs; desk: 2 of 4).
        legacyCapture = true
        parallelDepth = PHYS_FAST_DEPTH
        val g = v2SpaceCur
        val nCells = g.nGain * g.nShutter
        val ceil = v2AnalogCeil()
        fun state(c: Int): SensorState {
            val (gi, sj) = g.indices(c)
            return SensorState(g.exposuresUs[sj].toLong(), minOf(g.gains[gi], ceil))
        }
        fun ratio(c: Int): Double { val gain = g.gains[g.indices(c).first]; return gain.toDouble() / minOf(gain, ceil) }
        fun holdMs(c: Int) = sensorHoldMs(g.exposuresUs[g.indices(c).second])
        startPass("physsweep_fast_v2", isGtReference = false, methodParams = JSONObject()
            .put("baseline", "phys_sweep_lens_iclr25 in the parallel structure (fast)")
            .put("rule", "output = the best-scored cell's read; spare slots of each window visit the next " +
                "sweep cells, detected only to score them; continuous sweep, no hold; best = highest latest score")
            .put("candidates_per_output", PHYS_FAST_CANDIDATES).put("slots_per_output", 6)
            .put("score", "V3 sum of confidences of the cell's own image (as PhysSweep)")
            .put("cold_start", "cell 0 (PhysSweep's first frame)")
            .put("space", "v2_lattice_5x5").put("session", v2SessionTag)
            .put("gain_rungs", JSONArray(g.gains.toList())).put("shutters_us", JSONArray(g.exposuresUs.toList())))
        logger.csv("candidates", listOf("frame", "cell", "gain", "exposure_us", "sum_conf", "role", "sensor_ts"))
        withFastPipeline(onStatus) { pipe ->
            val score = DoubleArray(nCells) { Double.NaN }
            var best = 0
            var cursor = 0
            // Sensor time a window took beyond its 100 ms (a 1/15 read), owed by the next windows.
            var debtMs = 0.0
            /** The next sweep cells after [cursor] (skipping [b]) whose reads fit the window's
             *  100 ms with [b]'s read and the debt; a cell longer than a whole window goes alone
             *  in a window with no debt. Returns them and how far the cursor moves. */
            fun window(b: Int): Pair<List<Int>, Int> {
                val out = ArrayList<Int>()
                val avail = ADDL_PERIOD_MS - holdMs(b) - debtMs
                var used = 0.0; var k = 0; var moved = 0
                while (out.size < PHYS_FAST_CANDIDATES && k < nCells) {
                    val c = (cursor + k) % nCells
                    k++
                    if (c == b) { moved = k; continue }
                    val fits = used + holdMs(c) <= avail || (out.isEmpty() && debtMs == 0.0)
                    if (!fits) break
                    out += c; used += holdMs(c); moved = k
                }
                debtMs = maxOf(0.0, debtMs + holdMs(b) + used - ADDL_PERIOD_MS)
                return out to moved
            }
            // Windows are planned two ahead and each queued once (candidates first, the output's
            // cell last, so the output's read is the window's freshest): the reads already in
            // flight are always the next window's, and no slot goes to a stale setting. A new
            // best therefore takes over two windows later.
            val planned = ArrayDeque<Pair<Int, List<Int>>>()
            fun planNext() {
                val (cands, moved) = window(best)
                cursor = (cursor + moved) % nCells
                planned.addLast(best to cands)
                raw.parallelEnqueue((cands + best).map(::state))
            }
            planNext(); planNext()
            var f = 0
            while (running && f < maxFrames) {
                val t0 = now()
                stepClock.begin()
                val (cellOut, cands) = planned.removeFirst()
                val cellsNow = listOf(cellOut) + cands
                val reads = raw.parallelTakeEach(cellsNow.map(::state))
                planNext()
                stepClock.captured(reads.map { it.second })
                val tf = now()
                val tensor = pipe.source.formLanesTensor(reads.map { listOf(it.first) },
                    DoubleArray(reads.size) { ratio(cellsNow[it]) })
                stepClock.formed()
                val dets = pipe.tfl.detectTensorBatchOptimized(tensor.batch)
                stepClock.detected()
                val formMs = ms(tf) - pipe.inferMs
                cellsNow.forEachIndexed { a, c ->
                    score[c] = sumConf(dets[a])
                    val (gi, sj) = g.indices(c)
                    logger.row("candidates", listOf(f, c, g.gains[gi], g.exposuresUs[sj], "%.5f".format(score[c]),
                        if (a == 0) "output" else "candidate", reads[a].second.timestamp))
                }
                val newBest = (0 until nCells).filter { !score[it].isNaN() }.maxByOrNull { score[it] } ?: best
                stepClock.decided()
                val totalMs = ms(t0)
                val (gi, sj) = g.indices(cellOut)
                val gainVal = g.gains[gi]; val expUs = g.exposuresUs[sj]
                val bmp = pipe.bitmap(tensor, 0)
                val path = saveImage("${frameName(f)}_${isoExpTag(gainVal, expUs)}", bmp)
                logFrame(f, "physsweep_fast", cellOut, gainVal, expUs, 1, false, formMs,
                    pipe.inferMs, totalMs, dets[0], path, tieBreak = "candidates=${cands.size}",
                    applyBoost = false, captureMs = msBetween(t0, tf), metaOverride = reads[0].second)
                onFrame(bmp, pipe.previewDets(dets[0], tensor, 0), gainVal, expUs)
                onStatus("PhysSweep fast f=$f cell=$cellOut ISO$gainVal 1/${Math.round(1e6 / expUs)} " +
                    "+${cands.size} candidates ${"%.0f".format(totalMs)}ms")
                best = newBest
                f++
            }
        }
        endPass()
    }

    // ---------- Shin IROS'19 baselines (sense/baselines.py ShinSelect / ShinNM) ----------

    /** Shin et al. IROS'19 Algorithm 1 (`sense.baselines.ShinNM` via [NelderMead]): NM over
     *  stop space, ONE physical capture per function evaluation — the captured frame is the
     *  frame's logged output, so search cost lands on the recording exactly as deployed.
     *  Modes: hold (never re-search) / restart_int (re-search when the hold cell's mean
     *  intensity drifts > 0.15*255 from the hold start) / always. Start point (lattice v2,
     *  since 2026-10-20): phone AE's setting at run start, as continuous stops — the paper
     *  starts at the camera's current exposure and gain. Until then it started at the
     *  (max gain, shortest shutter) corner, a leftover of the old 3x3 grid's "Proposed
     *  cold-start cell" that happened to be the best fixed cell. The device grid keeps it. */
    fun runShinNM(mode: String, maxFrames: Int, onStatus: (String) -> Unit,
                  v2: Boolean = false,
                  onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }) {
        require(mode == "hold" || mode == "restart_int" || mode == "always")
        val g = if (v2) v2SpaceCur else grid
        fun eff(iso: Int) = if (v2) iso else effIso(iso)
        // Stop-space search assumes power-of-2 spacing on both axes.
        val uMax = maxOf(g.nGain - 1, g.nShutter - 1).toDouble()
        // Stops are lattice indices: u = (log2(ISO / lowest ISO), log2(shutter / shortest)).
        val ae = if (v2) meterAeStart(onStatus) else null
        val u0 = if (ae != null) doubleArrayOf(
            log2Of(ae.iso / g.gains[0].toDouble()).coerceIn(0.0, uMax),
            log2Of(ae.expUs / g.exposuresUs[0].toDouble()).coerceIn(0.0, uMax))
        else if (v2) doubleArrayOf(2.0, 2.0)
        else doubleArrayOf((g.nGain - 1).toDouble(), 0.0)
        startPass((if (v2) "shin_nm_v2_" else "shin_nm_") + mode,
            isGtReference = false, methodParams = JSONObject()
            .put("baseline", "shin_iros19_nelder_mead").put("mode", mode).put("u_max", uMax)
            .put("space", if (v2) "v2_lattice_5x5" else "device_grid")
            .put("session", if (v2) v2SessionTag else "device_grid")
            .put("gain_rungs", JSONArray((if (v2) v2GainRungs else grid.gains).toList()))
            .put("start_rule", when {
                ae != null -> "phone AE at run start, continuous stops (Shin IROS'19: current exposure/gain)"
                v2 -> "AE gave nothing: centre of the lattice"
                else -> "proposed_cold_start_cell (device grid)" })
            .put("ae_start", ae?.json() ?: JSONObject.NULL)
            .put("u0", JSONArray(u0.toList())))
        logger.csv("candidates", listOf("frame", "cell", "gain", "exposure_us",
            "metric", "chosen", "tie_break"))
        withFastPipeline(onStatus) { pipe ->
            var nm: NelderMead? = null
            var holdU: DoubleArray? = null
            var holdI = -1.0
            var nRestart = 0
            var f = 0
            while (running && f < maxFrames) {
                val t0 = now()
                stepClock.begin()
                val machine = nm
                val proposal: DoubleArray
                val phase: String
                if (machine == null) { proposal = (holdU ?: u0).copyOf(); phase = "init" }
                else {
                    val p = machine.propose()
                    if (p == null) { proposal = machine.best(); phase = "hold" }
                    else { proposal = p; phase = "search" }
                }
                val cell = NelderMead.snapToGrid(proposal, g.nGain, g.nShutter)
                val (gi, sj) = g.indices(cell)
                val gainVal = g.gains[gi]; val expUs = g.exposuresUs[sj]
                val tf: Long
                val tensor: Exp21TensorResult
                val dets: List<Detection>
                if (v2) {
                    val r = pipe.captureV2Cell(gainVal, expUs) ?: break
                    tf = now(); tensor = r.first; dets = r.second
                } else {
                    val frames = pipe.capture(expUs, gainVal, 1)
                    if (frames.isEmpty()) break
                    tf = now()
                    val (t, all) = pipe.formAndDetect(frames, pipe.identityCell)
                    tensor = t; dets = all[0]
                }
                val formMs = ms(tf)
                val bmp = pipe.bitmap(tensor, 0)
                val px = IntArray(bmp.width * bmp.height)
                bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
                val lum = ShinMetric.lumFromArgb(px, bmp.width, bmp.height)
                val fI = ShinMetric.score(lum, bmp.width, bmp.height)
                val meanI = ShinMetric.meanIntensity(lum)
                when (phase) {
                    // The constructor's first simplex vertex IS the (clipped) start point, so
                    // this frame's capture doubles as its evaluation — one capture per eval,
                    // matching the sim's cache-free reading of Alg. 1.
                    "init" -> nm = NelderMead(proposal, meanI, uMax).also { it.observe(-fI) }
                    "search" -> machine!!.observe(-fI)
                    "hold" -> {
                        holdU = proposal
                        if (holdI < 0) holdI = meanI
                        if (mode == "always" ||
                            (mode == "restart_int" && kotlin.math.abs(meanI - holdI) > 0.15 * 255)) {
                            nm = null; holdI = -1.0; nRestart++
                        }
                    }
                }
                stepClock.decided()
                val totalMs = ms(t0)
                logger.row("candidates", listOf(f, cell, eff(gainVal), expUs,
                    "%.6f".format(fI), 1, phase))
                val path = saveImage(
                    "${frameName(f)}_${isoExpTag(eff(gainVal), expUs)}", bmp)
                logFrame(f, if (v2) "shin_nm_v2_$mode" else "shin_nm_$mode", cell, gainVal,
                    expUs, 1, false, formMs,
                    pipe.inferMs, totalMs, dets, path, tieBreak = phase, applyBoost = !v2,
                    captureMs = msBetween(t0, tf))
                onFrame(bmp, pipe.previewDets(dets, tensor, 0), eff(gainVal), expUs)
                onStatus("ShinNM[$mode] f=$f $phase cell=$cell f(I)=${"%.2f".format(fI)} " +
                    "evals=${nm?.nFeval ?: 0} restarts=$nRestart")
                f++
            }
        }
        endPass()
    }

    // ---------- Neural-AE (Onzon CVPR'21-style, sense/baselines.py NeuralAEController) ----------

    /** Neural-AE closed loop, hist_scalar/ema variant: capture the current cell (that frame
     *  is the output), build the 59x256 multi-scale histogram, predict a bounded exposure
     *  change (Eq. 4), EMA in log-exposure (Eq. 5), snap by the shutter-priority split
     *  (Eq. 6). [weights] is a nae-bin-v1 blob (since 2026-10-20 trained on the sos_cf_v1
     *  record, same-moment labels; see NaeTrainSosCfTest). On lattice v2 the run starts at
     *  phone AE's exposure (ISO x shutter) and splits with T_MAX = 15 ms, both as in the
     *  sim; before 2026-10-20 it started at the (max gain, shortest shutter) corner and
     *  split at the grid's longest shutter. */
    fun runNeuralAe(weights: ByteArray, maxFrames: Int, onStatus: (String) -> Unit,
                    v2: Boolean = false,
                    onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }) {
        val net = NeuralAeNet(weights)
        val g = if (v2) v2SpaceCur else grid
        fun eff(iso: Int) = if (v2) iso else effIso(iso)
        val tMaxUs = if (v2) 15_000 else -1
        val ae = if (v2) meterAeStart(onStatus) else null
        val weightsSha = java.security.MessageDigest.getInstance("SHA-256").digest(weights)
            .joinToString("") { "%02x".format(it) }.take(16)
        startPass(if (v2) "nae_v2_hist_scalar_ema" else "nae_hist_scalar_ema",
            isGtReference = false, methodParams = JSONObject()
            .put("baseline", "neural_ae_cvpr21_style").put("variant", "hist_scalar")
            .put("mode", "ema").put("weights_bytes", weights.size).put("weights_sha256_16", weightsSha)
            .put("space", if (v2) "v2_lattice_5x5" else "device_grid")
            .put("session", if (v2) v2SessionTag else "device_grid")
            .put("gain_rungs", JSONArray((if (v2) v2GainRungs else grid.gains).toList()))
            .put("t_max_us", if (tMaxUs > 0) tMaxUs else g.exposuresUs.maxOrNull())
            .put("start_rule", when {
                ae != null -> "phone AE at run start: log e = ln(ISO/100 x shutter s), split and snapped"
                v2 -> "AE gave nothing: ISO 400, 1/60 s"
                else -> "proposed_cold_start_cell (device grid)" })
            .put("ae_start", ae?.json() ?: JSONObject.NULL))
        withFastPipeline(onStatus) { pipe ->
            var logE: Double
            var cell: Int
            if (ae != null) {
                logE = Math.log(ae.iso / 100.0 * ae.expUs * 1e-6)
                cell = NaeSnap.splitAndSnap(Math.exp(logE), g.gains, g.exposuresUs, tMaxUs)
            } else {
                cell = if (v2) g.cell(2, 2) else g.cell(g.nGain - 1, 0)
                logE = Math.log(NaeSnap.cellE(cell, g.gains, g.exposuresUs))
            }
            var f = 0
            while (running && f < maxFrames) {
                val t0 = now()
                val (gi, sj) = g.indices(cell)
                val gainVal = g.gains[gi]; val expUs = g.exposuresUs[sj]
                val tf: Long
                val tensor: Exp21TensorResult
                val dets: List<Detection>
                if (v2) {
                    val r = pipe.captureV2Cell(gainVal, expUs) ?: break
                    tf = now(); tensor = r.first; dets = r.second
                } else {
                    val frames = pipe.capture(expUs, gainVal, 1)
                    if (frames.isEmpty()) break
                    tf = now()
                    val (t, all) = pipe.formAndDetect(frames, pipe.identityCell)
                    tensor = t; dets = all[0]
                }
                val formMs = ms(tf)
                val bmp = pipe.bitmap(tensor, 0)
                val px = IntArray(bmp.width * bmp.height)
                bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
                val lum = ShinMetric.lumFromArgb(px, bmp.width, bmp.height)
                val hist = NaeFeatures.multiScaleHist(lum, bmp.width, bmp.height)
                val logU = net.predictLogU(hist)
                val totalMs = ms(t0)
                val path = logger.saveJpegAsync(
                    "${frameName(f)}_${isoExpTag(eff(gainVal), expUs)}", bmp)
                logFrame(f, if (v2) "nae_v2_hist_scalar_ema" else "nae_hist_scalar_ema",
                    cell, gainVal, expUs, 1, false,
                    formMs, pipe.inferMs, totalMs, dets, path, applyBoost = !v2,
                    captureMs = msBetween(t0, tf))
                onFrame(bmp, pipe.previewDets(dets, tensor, 0), eff(gainVal), expUs)
                onStatus("NAE f=$f cell=$cell logU=${"%.3f".format(logU)} ${"%.0f".format(totalMs)}ms")
                val target = Math.log(NaeSnap.cellE(cell, g.gains, g.exposuresUs)) + logU
                logE = NaeSnap.emaLogE(logE, target)
                cell = NaeSnap.splitAndSnap(Math.exp(logE), g.gains, g.exposuresUs, tMaxUs)
                f++
            }
        }
        endPass()
    }

    /**
     * Neural-AE training-data collection. This is not a control policy — it exists to
     * manufacture the ONE thing training needs and a deployed run cannot give: a
     * counterfactual surface. Every step is a full-grid probe (one burst, all cells formed
     * virtually, one batched inference), so the whole grid is scored at every step; step
     * t's samples are then labelled from step t+1's argmax:
     *
     *     feature = multi-scale histogram of the image at cell c
     *     label   = ln( e(argmax S_{t+1}) / e(c) ), clamped to +-ln10
     *
     * [cellsPerStep] cells are sampled per step (the policy cell plus random others) rather
     * than only the cell a policy would sit on: a controller parked at the optimum would
     * only ever produce label 0, teaching "never move". Sampling across the grid is what
     * teaches "this image is too dark -> lengthen exposure", and it is free because the
     * burst already formed every cell.
     *
     * A step contributes nothing when the NEXT step's surface is all zero — with no
     * detection anywhere the argmax is arbitrary and the label would be noise. Scenes
     * without vehicles therefore yield no samples however long they run, which is why the
     * status line reports samples, not frames.
     *
     * Appends to [dataset] and returns how many samples were written.
     */
    fun runNaeCollect(dataset: java.io.File, targetSamples: Int, maxFrames: Int,
                      cellsPerStep: Int = 3,
                      onStatus: (String) -> Unit,
                      onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }): Int {
        startPass("nae_collect", isGtReference = false, methodParams = JSONObject()
            .put("purpose", "neural_ae_training_data")
            .put("probe", "full_grid_every_step")
            .put("cells_per_step", cellsPerStep)
            .put("target_samples", targetSamples)
            .put("label", "ln(e_argmax_next / e_cell) clamped to +-ln10")
            .put("supervision", "v3 sumconf surface"))
        logger.csv("candidates", listOf("frame", "cell", "gain", "exposure_us",
            "sum_conf", "chosen", "tie_break"))
        val allCells = IntArray(grid.nGain * grid.nShutter) { it }
        val lnM = 2.302585092994046
        // Samples held from the previous step, waiting for this step's surface to label them.
        var pending: List<Pair<Int, FloatArray>> = emptyList()
        var rng = 0x5DEECE66DL
        fun nextInt(bound: Int): Int {
            rng = (rng * 6364136223846793005L + 1442695040888963407L)
            return (((rng ushr 33).toInt() % bound) + bound) % bound
        }
        var anchor = grid.cell(grid.nGain - 1, 0)
        var written = 0
        withFastPipeline(onStatus) { pipe ->
            var f = 0
            while (running && f < maxFrames && written < targetSamples) {
                val t0 = now()
                val frames = pipe.capture(grid.fastestExposureUs, grid.baseGain, grid.maxBurst)
                if (frames.isEmpty()) break
                val tf = now()
                val (tensor, detsAll) = pipe.formAndDetect(frames, allCells)
                val formMs = ms(tf)
                val scores = DoubleArray(allCells.size) { Signal.sumConfV3(detsAll[it], selectConf) }

                // Label the previous step's samples from this step's argmax.
                var best = 0
                for (k in scores.indices) if (scores[k] > scores[best]) best = k
                if (pending.isNotEmpty() && scores[best] > 0.0) {
                    val eBest = NaeSnap.cellE(allCells[best], grid.gains, grid.exposuresUs)
                    val batch = pending.map { (cell, hist) ->
                        val e = NaeSnap.cellE(cell, grid.gains, grid.exposuresUs)
                        NaeTrainer.Sample(hist, Math.log(eBest / e).coerceIn(-lnM, lnM))
                    }
                    NaeDataset.append(dataset, batch)
                    written += batch.size
                }
                pending = emptyList()

                // Policy cell (argmax, hold on an empty surface) drives the preview and is
                // always one of the sampled cells.
                val chosen = if (scores[best] > 0.0) best
                             else allCells.indexOf(anchor).coerceAtLeast(0)
                anchor = allCells[chosen]
                val picks = LinkedHashSet<Int>()
                picks.add(chosen)
                var guard = 0
                while (picks.size < minOf(cellsPerStep, allCells.size) && guard++ < 64) {
                    picks.add(nextInt(allCells.size))
                }
                pending = picks.map { k ->
                    val b = pipe.bitmap(tensor, k)
                    val p = IntArray(b.width * b.height)
                    b.getPixels(p, 0, b.width, 0, 0, b.width, b.height)
                    val l = ShinMetric.lumFromArgb(p, b.width, b.height)
                    val h = NaeFeatures.multiScaleHist(l, b.width, b.height)
                    if (k != chosen) b.recycle()
                    allCells[k] to h
                }

                val totalMs = ms(t0)
                for (k in allCells.indices) {
                    val (gi, sj) = grid.indices(allCells[k])
                    logger.row("candidates", listOf(f, allCells[k], effIso(grid.gains[gi]),
                        grid.exposuresUs[sj], "%.5f".format(scores[k]),
                        if (k == chosen) 1 else 0, if (k == chosen) "collect" else ""))
                }
                val (gi, sj) = grid.indices(anchor)
                val gainVal = grid.gains[gi]; val expUs = grid.exposuresUs[sj]
                val bmp = pipe.bitmap(tensor, chosen)
                val path = logger.saveJpegAsync("${frameName(f)}_cell${anchor}", bmp)
                logFrame(f, "nae_collect", anchor, gainVal, expUs, allCells.size, true,
                    formMs, pipe.inferMs, totalMs, detsAll[chosen], path, tieBreak = "collect")
                onFrame(bmp, pipe.previewDets(detsAll[chosen], tensor, chosen),
                    effIso(gainVal), expUs)
                onStatus("NAE collect: $written/$targetSamples samples · frame $f/$maxFrames" +
                    if (scores[best] <= 0.0) " · no detections — point at vehicles" else
                        " · best=${"%.2f".format(scores[best])}")
                f++
            }
        }
        endPass()
        return written
    }

    /** V2 collection: every one of the 25 cells is captured PHYSICALLY each step (0-frame
     *  actuation makes the full sweep ~2.5 s). Surface scores, the label argmax and the
     *  sampled hists all come from real captures of their exact cells — no digital
     *  formation anywhere in the training data, and features match what deployment sees
     *  (the 1600 rung's x1.33 residual is the cell's own realization, identical at
     *  deployment). Labels as in [runNaeCollect]: ln(e_argmax_next / e_cell) clamped
     *  +-ln10 from the NEXT step's surface; all-zero surfaces contribute nothing.
     *  Sampling: previous step's argmax + randoms (this step's argmax is unknown until
     *  every capture is scored). */
    fun runNaeCollectV2(dataset: java.io.File, targetSamples: Int, maxFrames: Int,
                        cellsPerStep: Int = 3,
                        onStatus: (String) -> Unit,
                        onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }): Int {
        val g = v2SpaceCur
        startPass("nae_collect_v2", isGtReference = false, methodParams = JSONObject()
            .put("purpose", "neural_ae_training_data")
            .put("space", "v2_lattice_5x5")
            .put("session", v2SessionTag)
            .put("gain_rungs", JSONArray(g.gains.toList()))
            .put("rung_residuals", v2ResidualsJson())
            .put("probe", "fully physical 25-capture surface: every cell captured at its " +
                "own realization (min(nominal, analog ceiling) + residual), no digital " +
                "formation in labels or features")
            .put("cells_per_step", cellsPerStep)
            .put("target_samples", targetSamples)
            .put("label", "ln(e_argmax_next / e_cell) clamped to +-ln10")
            .put("supervision", "v3 sumconf surface")
            .put("sampling", "previous step's argmax + randoms"))
        logger.csv("candidates", listOf("frame", "cell", "gain", "exposure_us",
            "sum_conf", "chosen", "tie_break"))
        val lnM = 2.302585092994046
        var pending: List<Pair<Int, FloatArray>> = emptyList()
        var rng = 0x5DEECE66DL
        fun nextInt(bound: Int): Int {
            rng = (rng * 6364136223846793005L + 1442695040888963407L)
            return (((rng ushr 33).toInt() % bound) + bound) % bound
        }
        var prevChosenCell = g.cell(g.nGain - 1, 0)
        var written = 0
        withFastPipeline(onStatus) { pipe ->
            var f = 0
            while (running && f < maxFrames && written < targetSamples) {
                val t0 = now()
                val nCells = g.nGain * g.nShutter
                val picks = LinkedHashSet<Int>()
                if (cellsPerStep >= nCells) {
                    // Full harvest: every captured cell becomes a sample.
                    for (c in 0 until nCells) picks.add(c)
                } else {
                    picks.add(prevChosenCell)
                    var guard = 0
                    while (picks.size < minOf(cellsPerStep, nCells) && guard++ < 64) {
                        picks.add(nextInt(nCells))
                    }
                }
                val scores = DoubleArray(nCells) { -1.0 }
                val detsByCell = HashMap<Int, List<Detection>>()
                val histByCell = HashMap<Int, FloatArray>()
                var previewBmp: Bitmap? = null
                var previewCell = -1
                var previewTensor: Exp21TensorResult? = null
                var previewLane = 0
                var inferSum = 0.0
                for (cellId in 0 until nCells) {
                    if (!running) break
                    val (cgi, csj) = g.indices(cellId)
                    val r = pipe.captureV2Cell(g.gains[cgi], g.exposuresUs[csj]) ?: continue
                    inferSum += pipe.inferMs
                    scores[cellId] = sumConf(r.second)
                    detsByCell[cellId] = r.second
                    if (cellId in picks) {
                        val b = pipe.bitmap(r.first, 0)
                        val p = IntArray(b.width * b.height)
                        b.getPixels(p, 0, b.width, 0, 0, b.width, b.height)
                        val l = ShinMetric.lumFromArgb(p, b.width, b.height)
                        histByCell[cellId] = NaeFeatures.multiScaleHist(l, b.width, b.height)
                        if (cellId == prevChosenCell) {
                            previewBmp = b; previewCell = cellId
                            // Transforms are immutable; only the shared buffer is reused,
                            // and previewDets reads transforms alone.
                            previewTensor = r.first; previewLane = 0
                        } else b.recycle()
                    }
                }
                // Label the previous step's samples from this step's argmax.
                var best = 0
                for (k in scores.indices) if (scores[k] > scores[best]) best = k
                if (pending.isNotEmpty() && scores[best] > 0.0) {
                    val eBest = NaeSnap.cellE(best, g.gains, g.exposuresUs)
                    val batch = pending.map { (cell, hist) ->
                        val e = NaeSnap.cellE(cell, g.gains, g.exposuresUs)
                        NaeTrainer.Sample(hist, Math.log(eBest / e).coerceIn(-lnM, lnM))
                    }
                    NaeDataset.append(dataset, batch)
                    written += batch.size
                }
                pending = picks.mapNotNull { c -> histByCell[c]?.let { h -> c to h } }
                val chosen = if (scores[best] > 0.0) best else prevChosenCell
                for (k in 0 until nCells) {
                    val (cgi, csj) = g.indices(k)
                    logger.row("candidates", listOf(f, k, g.gains[cgi], g.exposuresUs[csj],
                        "%.5f".format(maxOf(0.0, scores[k])),
                        if (k == chosen) 1 else 0, if (k == chosen) "collect" else ""))
                    detsByCell[k]?.let { writeDets(f, "cand", k, it) }
                }
                val (cgi, csj) = g.indices(chosen)
                val totalMs = ms(t0)
                val bmp = previewBmp
                val path = if (bmp != null)
                    logger.saveJpegAsync("${frameName(f)}_cell$previewCell", bmp) else ""
                logFrame(f, "nae_collect_v2", chosen, g.gains[cgi], g.exposuresUs[csj],
                    nCells, true, 0.0, inferSum, totalMs,
                    detsByCell[chosen] ?: emptyList(), path, tieBreak = "collect",
                    applyBoost = false)
                if (bmp != null && previewTensor != null) {
                    runCatching {
                        onFrame(bmp, pipe.previewDets(
                            detsByCell[previewCell] ?: emptyList(), previewTensor!!,
                            previewLane), g.gains[cgi], g.exposuresUs[csj])
                    }
                }
                prevChosenCell = chosen
                onStatus("NAE collect v2: $written/$targetSamples samples · frame $f" +
                    if (scores[best] <= 0.0) " · no detections — point at vehicles"
                    else " · best=${"%.2f".format(scores[best])}")
                f++
            }
        }
        endPass()
        return written
    }

    // ---------- AE ----------

    /** Every frame captured under [aeStrategy], logging whichever (iso, exp) it chose. */
    fun runAe(maxFrames: Int, isGtReference: Boolean,
              aeStrategy: AeStrategy,
              onStatus: (String) -> Unit,
              onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }) {
        val customAe = if (aeStrategy == AeStrategy.CUSTOM_BRIGHTNESS) customAeForDevice() else null
        startPass("ae_${aeStrategy.tag()}", isGtReference, methodParams = JSONObject()
            .put("ae_strategy", aeStrategy.tag())
            .put("capture_path", "persistent fast routing, as the manual methods")
            .apply { if (customAe != null) put("custom_ae", customAe.toJson()) })
        // Custom AE seed; replaced every frame by the brightness feedback below.
        var nextIso = grid.baseGain
        var nextExpUs = grid.fastestExposureUs
        if (aeStrategy == AeStrategy.CUSTOM_BRIGHTNESS) {
            // Deterministic AE is manual-keyed capture, so it rides the optimized pipeline
            // and its per-step cost is comparable with the controller's.
            withFastPipeline(onStatus) { pipe ->
                var f = 0
                while (running && f < maxFrames) {
                    val t0 = now()
                    val frames = pipe.capture(nextExpUs, nextIso, 1)
                    if (frames.isEmpty()) break
                    val tf = now()
                    val (tensor, detsAll) = pipe.formAndDetect(frames, pipe.identityCell)
                    val formMs = ms(tf)
                    val dets = detsAll[0]
                    val totalMs = ms(t0)
                    val gainVal = nextIso; val expUs = nextExpUs
                    val bmp = pipe.bitmap(tensor, 0)
                    val path = logger.saveJpegAsync(
                        "${frameName(f)}_${isoExpTag(effIso(gainVal), expUs)}", bmp)
                    logFrame(f, "ae", -1, gainVal, expUs, 1, false, formMs,
                        pipe.inferMs, totalMs, dets, path,
                        captureMs = msBetween(t0, tf))
                    onFrame(bmp, pipe.previewDets(dets, tensor, 0), effIso(gainVal), expUs)
                    onStatus("AE[custom] f=$f iso=${effIso(gainVal)} exp=${expUs}us " +
                        "ndet=${dets.size} ${"%.0f".format(totalMs)}ms")
                    val ratio = meanRawRatio(frames[0])
                    val (newIso, newExp) = customAe!!.next(gainVal, expUs, ratio)
                    nextIso = newIso; nextExpUs = newExp
                    f++
                }
            }
            endPass()
            return
        }
        // PHONE AE sends the HAL's own AE-on request, on the same persistent capture routing
        // as prop_c and the v2 baselines (captureFastAe; until 2026-10-16 the one-shot
        // captureAe, which re-armed the reader every frame). The frame is decoded natively,
        // formed by the same fused tensor fill and detected by the same batched detector, so
        // the only difference left in the comparison is how the exposure was chosen,
        // including the HAL's 33 ms AE frame duration.
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        if (parallelCapture) raw.startParallel(depth = parallelDepth)
        tfl?.warmUpAllBatches()
        var f = 0
        try { while (running && f < maxFrames) {
            val t0 = now()
            stepClock.begin()
            val frames = raw.captureFastAe(1)
            if (frames.isEmpty()) break
            stepClock.captured(raw.lastMeta)
            val tf = now()
            val bmp: Bitmap
            val dets: List<Detection>
            val previewDets: List<Detection>
            val formMs: Double
            val infMs: Double
            if (tfl != null) {
                val tensor = src.formExplicitGainsTensor(frames[0], doubleArrayOf(1.0))
                stepClock.formed()
                dets = tfl.detectTensorBatchOptimized(tensor.batch)[0]
                stepClock.detected()
                infMs = tfl.lastRunMs + tfl.lastDecodeMs
                formMs = ms(tf) - infMs
                bmp = src.selectedTensorBitmap(tensor, 0)
                previewDets = src.detectionsForTensorPreview(dets, tensor, 0)
            } else {
                bmp = bitmapFromRaw(frames[0])
                formMs = ms(tf)
                stepClock.formed()
                val ti = now(); dets = detector.detectBatch(listOf(bmp))[0]; infMs = ms(ti)
                stepClock.detected()
                previewDets = dets
            }
            stepClock.decided()
            val totalMs = ms(t0)
            val applied = raw.lastMeta.firstOrNull()
            val gainVal = applied?.appliedIso ?: -1
            val expUs = (applied?.appliedExpUs ?: -1L).toInt()
            val path = saveImage("${frameName(f)}_${isoExpTag(gainVal, expUs)}", bmp)
            logFrame(f, "ae", -1, gainVal, expUs, 1, false, formMs, infMs, totalMs, dets, path,
                applyBoost = false, captureMs = msBetween(t0, tf))
            runCatching { onFrame(bmp, previewDets, gainVal, expUs) }
            onStatus("AE[phone] f=$f iso=$gainVal exp=${expUs}us ndet=${dets.size} ${"%.0f".format(totalMs)}ms")
            f++
        } } finally {
            runCatching { raw.stopFastCapture() }
        }
        endPass()
    }

    // ---------- AE_quant (AE restricted to the grid's action set) ----------

    /** AE picks (iso, exp), that choice is quantized to the nearest grid cell, and only the
     *  quantized cell is physically captured and detected on. AE's unquantized choice is kept
     *  as metadata in frames.csv (`ae_iso`, `ae_exp_us`).
     *
     *  With PHONE strategy this alternates AE-on and manual captures, which disturbs AE's
     *  convergence further than [runAe] already does. */
    fun runAeQuant(maxFrames: Int, isGtReference: Boolean,
                   aeStrategy: AeStrategy,
                   onStatus: (String) -> Unit,
                   onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }) {
        val customAe = if (aeStrategy == AeStrategy.CUSTOM_BRIGHTNESS) customAeForDevice() else null
        startPass("ae_paired_${aeStrategy.tag()}", isGtReference, methodParams = JSONObject()
            .put("ae_strategy", aeStrategy.tag())
            .apply { if (customAe != null) put("custom_ae", customAe.toJson()) })
        var nextIso = grid.baseGain
        var nextExpUs = grid.fastestExposureUs
        if (aeStrategy == AeStrategy.CUSTOM_BRIGHTNESS) {
            // Fully manual-keyed, so it rides the optimized pipeline — this is the
            // "AE custom" arm that appears in cost tables next to the controller.
            withFastPipeline(onStatus) { pipe ->
                var f = 0
                while (running && f < maxFrames) {
                    val t0 = now()
                    val aeIso = nextIso; val aeExpUs = nextExpUs
                    val (qGi, qSj) = quantizeToGrid(aeIso, aeExpUs)
                    val qGain = grid.gains[qGi]; val qExp = grid.exposuresUs[qSj]
                    val qCell = grid.cell(qGi, qSj)
                    val qFrames = pipe.capture(qExp, qGain, 1)
                    if (qFrames.isEmpty()) break
                    val tfQ = now()
                    val (tensor, detsAll) = pipe.formAndDetect(qFrames, pipe.identityCell)
                    val formQMs = ms(tfQ)
                    val detsQ = detsAll[0]
                    val totalMs = ms(t0)
                    val bmpQ = pipe.bitmap(tensor, 0)
                    val pathQ = logger.saveJpegAsync(
                        "frame_%04d_aequant_%s".format(f, isoExpTag(effIso(qGain), qExp)), bmpQ)
                    logFrame(f, "ae_quant", qCell, qGain, qExp, 1, false, formQMs,
                        pipe.inferMs, totalMs, detsQ, pathQ, aeIso = aeIso, aeExpUs = aeExpUs)
                    onFrame(bmpQ, pipe.previewDets(detsQ, tensor, 0), effIso(qGain), qExp)
                    onStatus("AE_quant[custom] f=$f AE→(iso=${effIso(aeIso)}, exp=${aeExpUs}us) " +
                        "→ cell=$qCell ${"%.0f".format(totalMs)}ms")
                    val ratio = meanRawRatio(qFrames[0])
                    val (newIso, newExp) = customAe!!.next(aeIso, aeExpUs, ratio)
                    nextIso = newIso; nextExpUs = newExp
                    f++
                }
            }
            endPass()
            return
        }
        // PHONE strategy stays on the legacy path: it must interleave AE-on captures,
        // which the persistent fast listener cannot host. Not cost-comparable.
        var f = 0
        while (running && f < maxFrames) {
            val t0 = now()
            val aeFrames = raw.captureAe(1)
            if (aeFrames.isEmpty()) break
            val aeMeta = raw.lastMeta.firstOrNull()
            val aeIso = aeMeta?.appliedIso ?: -1
            val aeExpUs = (aeMeta?.appliedExpUs ?: -1L).toInt()
            val aeRawForFeedback: RawFrame = aeFrames[0]

            if (!running) break

            val (qGi, qSj) = quantizeToGrid(aeIso, aeExpUs)
            val qGain = grid.gains[qGi]; val qExp = grid.exposuresUs[qSj]; val qCell = grid.cell(qGi, qSj)
            val qFrames = raw.capture(qExp, qGain, 1)
            if (qFrames.isEmpty()) break
            val tfQ = now()
            val bmpQ = bitmapFromRaw(qFrames[0])
            val formQMs = ms(tfQ)
            val tiQ = now(); val detsQ = detector.detectBatch(listOf(bmpQ))[0]; val infQMs = ms(tiQ)
            val totalMs = ms(t0)
            val pathQ = logger.saveJpegAsync("frame_%04d_aequant_%s".format(f, isoExpTag(effIso(qGain), qExp)), bmpQ)
            logFrame(f, "ae_quant", qCell, qGain, qExp, 1, false, formQMs, infQMs, totalMs,
                detsQ, pathQ, aeIso = aeIso, aeExpUs = aeExpUs)

            onFrame(bmpQ, detsQ, effIso(qGain), qExp)
            onStatus("AE_quant[phone] f=$f AE→(iso=${effIso(aeIso)}, exp=${aeExpUs}us) → cell=$qCell ${"%.0f".format(totalMs)}ms")
            f++
        }
        endPass()
    }

    // ---------- Proposed (acquire-and-select) ----------

    /** Keeps the rendered bitmaps and the render time visible without changing acquire/. */
    private class RecordingSource(private val inner: CandidateSource<Bitmap>) : CandidateSource<Bitmap> {
        var lastImages: List<Bitmap> = emptyList(); private set
        var lastRenderMs: Double = 0.0; private set
        override fun render(cells: IntArray): List<Bitmap> {
            val t0 = System.nanoTime()
            val imgs = inner.render(cells)
            lastRenderMs = (System.nanoTime() - t0) / 1e6
            lastImages = imgs
            return imgs
        }
    }
    private class TimingDetector(private val inner: Detector<Bitmap>) : Detector<Bitmap> {
        var lastInferMs: Double = 0.0; private set
        override fun detectBatch(images: List<Bitmap>): List<List<Detection>> {
            val t0 = System.nanoTime()
            val out = inner.detectBatch(images)
            lastInferMs = (System.nanoTime() - t0) / 1e6
            return out
        }
    }

    /** Lazy so it is not spun up unless a fallback metric is actually used. */
    private val fallbackPool by lazy { java.util.concurrent.Executors.newFixedThreadPool(4) }

    /** Per-candidate scores in input order. SAFE_CELL scores nothing — the caller picks by
     *  brightness target instead — so it returns zeros. */
    private fun fallbackScores(images: List<Bitmap>, metric: FallbackMetric): DoubleArray {
        if (metric == FallbackMetric.SAFE_CELL) return DoubleArray(images.size)
        val fn: (Bitmap) -> Double = when (metric) {
            FallbackMetric.ENTROPY -> ::pixelEntropy
            FallbackMetric.LAPLACIAN_VAR -> ::laplacianVariance
            FallbackMetric.TENENGRAD_NORM -> ::tenengradNorm
            FallbackMetric.CRETE_ROFFET -> ::creteRoffet
            FallbackMetric.SAFE_CELL -> error("unreachable")
        }
        if (images.size <= 1) return DoubleArray(images.size) { fn(images[it]) }
        val futures = images.map { bmp -> fallbackPool.submit<Double> { fn(bmp) } }
        return DoubleArray(images.size) { futures[it].get() }
    }

    /** Shannon entropy of the luminance histogram, 0..8 bits. See [FallbackMetric]. */
    private fun pixelEntropy(bmp: Bitmap): Double {
        val w = bmp.width; val h = bmp.height
        val px = IntArray(w * h); bmp.getPixels(px, 0, w, 0, 0, w, h)
        val hist = IntArray(256)
        for (p in px) {
            val r = (p ushr 16) and 0xFF
            val g = (p ushr 8) and 0xFF
            val b = p and 0xFF
            val lum = ((r * 299 + g * 587 + b * 114) / 1000).coerceIn(0, 255)
            hist[lum]++
        }
        val total = px.size.toDouble()
        val ln2 = Math.log(2.0)
        var ent = 0.0
        for (c in hist) if (c > 0) { val q = c / total; ent -= q * (Math.log(q) / ln2) }
        return ent
    }

    /** Variance of the 5-point Laplacian of luminance (Pech-Pacheco et al.; Krotkov
     *  autofocus). See [FallbackMetric]. Single pass: var = E[X²] - E[X]². */
    private fun laplacianVariance(bmp: Bitmap): Double {
        val w = bmp.width; val h = bmp.height
        val px = IntArray(w * h); bmp.getPixels(px, 0, w, 0, 0, w, h)
        // Luminance precomputed so the stencil doesn't unpack RGB 4× per inner pixel.
        val lum = IntArray(w * h)
        for (i in px.indices) {
            val p = px[i]
            val r = (p ushr 16) and 0xFF
            val g = (p ushr 8) and 0xFF
            val b = p and 0xFF
            lum[i] = (r * 299 + g * 587 + b * 114) / 1000
        }
        var sum = 0.0; var sumSq = 0.0; var n = 0
        for (y in 1 until h - 1) {
            val row = y * w
            for (x in 1 until w - 1) {
                val c = lum[row + x]
                val l = lum[row + x - 1]; val rr = lum[row + x + 1]
                val u = lum[row - w + x]; val d = lum[row + w + x]
                val v = (l + rr + u + d - 4 * c).toDouble()
                sum += v; sumSq += v * v; n++
            }
        }
        if (n == 0) return 0.0
        val mean = sum / n
        return sumSq / n - mean * mean
    }

    /** Normalized Tenengrad: Σ|∇I|² / Σ I² via Sobel 3×3. See [FallbackMetric]. */
    private fun tenengradNorm(bmp: Bitmap): Double {
        val w = bmp.width; val h = bmp.height
        val px = IntArray(w * h); bmp.getPixels(px, 0, w, 0, 0, w, h)
        val lum = IntArray(w * h)
        for (i in px.indices) {
            val p = px[i]
            val r = (p ushr 16) and 0xFF
            val g = (p ushr 8) and 0xFF
            val b = p and 0xFF
            lum[i] = (r * 299 + g * 587 + b * 114) / 1000
        }
        var sumG2 = 0.0; var sumI2 = 0.0
        for (y in 1 until h - 1) {
            val row = y * w
            val rowU = row - w; val rowD = row + w
            for (x in 1 until w - 1) {
                // Sobel 3×3, Gx = [-1 0 1; -2 0 2; -1 0 1], Gy transposed.
                val gx = -lum[rowU + x - 1] + lum[rowU + x + 1] +
                         -2 * lum[row  + x - 1] + 2 * lum[row  + x + 1] +
                         -lum[rowD + x - 1] + lum[rowD + x + 1]
                val gy = -lum[rowU + x - 1] - 2 * lum[rowU + x] - lum[rowU + x + 1] +
                          lum[rowD + x - 1] + 2 * lum[rowD + x] + lum[rowD + x + 1]
                sumG2 += (gx * gx + gy * gy).toDouble()
                val v = lum[row + x].toDouble()
                sumI2 += v * v
            }
        }
        return if (sumI2 == 0.0) 0.0 else sumG2 / sumI2
    }

    /** Crete-Roffet 2007 no-reference blur metric, returned as SHARPNESS so that, like every
     *  other metric here, higher is better. Re-blurs with a 9-tap separable box filter and
     *  measures the gradient lost: a sharp image loses a lot, an already-blurred one little.
     *  Sliding-sum box blur, so each pass is O(N) regardless of radius. */
    private fun creteRoffet(bmp: Bitmap): Double {
        val w = bmp.width; val h = bmp.height
        if (w < 3 || h < 3) return 0.0
        val px = IntArray(w * h); bmp.getPixels(px, 0, w, 0, 0, w, h)
        val I = FloatArray(w * h)
        for (i in px.indices) {
            val p = px[i]
            val r = (p ushr 16) and 0xFF
            val g = (p ushr 8) and 0xFF
            val b = p and 0xFF
            I[i] = ((r * 299 + g * 587 + b * 114) / 1000).toFloat()
        }
        val radius = 4   // 9-tap box (Crete-Roffet paper)
        val tmp = FloatArray(w * h)
        val B = FloatArray(w * h)
        // Horizontal box blur (sliding sum, edge-clamped count)
        for (y in 0 until h) {
            val rowOff = y * w
            var sum = 0f
            val initEnd = minOf(radius, w - 1)
            for (k in 0..initEnd) sum += I[rowOff + k]
            var count = initEnd + 1
            tmp[rowOff] = sum / count
            for (x in 1 until w) {
                val addIdx = x + radius; val rmvIdx = x - radius - 1
                if (addIdx < w) { sum += I[rowOff + addIdx]; count++ }
                if (rmvIdx >= 0) { sum -= I[rowOff + rmvIdx]; count-- }
                tmp[rowOff + x] = sum / count
            }
        }
        // Vertical box blur
        for (x in 0 until w) {
            var sum = 0f
            val initEnd = minOf(radius, h - 1)
            for (k in 0..initEnd) sum += tmp[k * w + x]
            var count = initEnd + 1
            B[x] = sum / count
            for (y in 1 until h) {
                val addIdx = y + radius; val rmvIdx = y - radius - 1
                if (addIdx < h) { sum += tmp[addIdx * w + x]; count++ }
                if (rmvIdx >= 0) { sum -= tmp[rmvIdx * w + x]; count-- }
                B[y * w + x] = sum / count
            }
        }
        // Horizontal and vertical diff comparison
        var sumDh = 0.0; var sumVh = 0.0
        for (y in 0 until h) {
            val rowOff = y * w
            for (x in 1 until w) {
                val dh = Math.abs(I[rowOff + x] - I[rowOff + x - 1])
                val dhB = Math.abs(B[rowOff + x] - B[rowOff + x - 1])
                sumDh += dh; sumVh += maxOf(0f, dh - dhB)
            }
        }
        var sumDv = 0.0; var sumVv = 0.0
        for (y in 1 until h) {
            val rowOff = y * w; val rowOffU = rowOff - w
            for (x in 0 until w) {
                val dv = Math.abs(I[rowOff + x] - I[rowOffU + x])
                val dvB = Math.abs(B[rowOff + x] - B[rowOffU + x])
                sumDv += dv; sumVv += maxOf(0f, dv - dvB)
            }
        }
        // ratio = sumV/sumD ∈ [0,1] is the fraction of gradient lost to re-blurring, so it
        // is ≈1 for a sharp image and ≈0 for a blurred one. The paper's blur_F is
        // max(1-ratioH, 1-ratioV), hence sharpness = 1 - blur_F = min(ratioH, ratioV).
        val ratioH = if (sumDh > 0) sumVh / sumDh else 0.0
        val ratioV = if (sumDv > 0) sumVv / sumDv else 0.0
        return minOf(ratioH, ratioV)
    }

    /**
     * The deployed acquire-select loop. Same as `AcquireSelectController` except for the
     * all-zero case: instead of holding the anchor when no candidate has any detection, it
     * picks by [metric] and anchors there, turning a dead step into exploration. That matters
     * on cold start and through brief occlusions.
     *
     * `acquire/AcquireSelectController` is deliberately left untouched as the reference.
     */
    private inner class EntropyFallbackController(
        private val source: CandidateSource<Bitmap>,
        private val detector: Detector<Bitmap>,
        private val period: Int,
        initAnchor: Int,
        private val metric: FallbackMetric = FallbackMetric.ENTROPY,
        private val selectConf: Float = this@MeasurementController.selectConf
    ) {
        var anchor: Int = initAnchor; private set
        var t: Int = 0; private set
        /** Empty when the conf path picked the cell. */
        var lastFallbackScores: DoubleArray = DoubleArray(0); private set
        var lastUsedFallback: Boolean = false; private set
        /** Every candidate's detections, indexed parallel to StepResult.cells, so the caller
         *  can log all of them and not just the chosen one. */
        var lastAllDets: List<List<Detection>> = emptyList(); private set

        fun step(): StepResult {
            val cells = acquirePlan(t, anchor, grid, period)
            val images = source.render(cells)
            val dets = detector.detectBatch(images)
            lastAllDets = dets
            val confScores = DoubleArray(dets.size) { i -> Signal.sumConfV3(dets[i], selectConf) }
            var chosen = 0
            for (i in confScores.indices) if (confScores[i] > confScores[chosen]) chosen = i

            lastFallbackScores = DoubleArray(0); lastUsedFallback = false
            if (confScores[chosen] == 0.0) {
                lastUsedFallback = true
                if (metric == FallbackMetric.SAFE_CELL) {
                    // Among shutter-row-0 cells (no motion-blur risk), take the one whose mean
                    // luma is nearest the target in log distance. That adapts: dim scenes land
                    // on high gain, bright ones on low gain instead of saturating.
                    val target = SAFE_TARGET_RATIO
                    var pick = -1; var bestDist = Double.MAX_VALUE
                    for (i in cells.indices) {
                        if (grid.indices(cells[i]).second != 0) continue
                        val mean = meanLumaRatio(images[i])
                        val d = kotlin.math.abs(kotlin.math.ln((mean + 1e-6) / target))
                        if (d < bestDist) { bestDist = d; pick = i }
                    }
                    if (pick < 0) {
                        // Off-probe step anchored off row 0, so no row-0 cell is a candidate.
                        // Fall back to the highest gain available; the next probe step brings
                        // row 0 back into range.
                        var bestGi = -1
                        for (i in cells.indices) {
                            val gi = grid.indices(cells[i]).first
                            if (gi > bestGi) { bestGi = gi; pick = i }
                        }
                        if (pick < 0) pick = 0
                    }
                    chosen = pick
                } else {
                    val scores = fallbackScores(images, metric)
                    lastFallbackScores = scores
                    chosen = 0
                    for (i in scores.indices) if (scores[i] > scores[chosen]) chosen = i
                }
            }

            anchor = cells[chosen]
            t += 1
            return StepResult(cells[chosen], dets[chosen], confScores, cells, chosen)
        }
    }

    /** Live acquire-select controller. Writes frames.csv + dets.jsonl + candidates.csv + img/.
     *  [fallback] selects which tie-break metric is used when sum_conf=0 across all cells.
     *  Full-grid steps use one base burst and virtual formation. Gain-column steps use the
     *  metadata-confirmed physical shutter row selected by the previous step. */
    fun runProposed(period: Int, maxFrames: Int, isGtReference: Boolean,
                    fallback: FallbackMetric,
                    /** Saves a bitmap for every candidate, not just the chosen one — useful for
                     *  visual inspection, but roughly +50% wall-clock on probe-heavy runs.
                     *  candidate_dets.jsonl records all per-cell boxes either way. */
                    saveAllCandidates: Boolean = false,
                    onStatus: (String) -> Unit,
                    onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }) {
        val initAnchor = grid.cell(grid.nGain - 1, 0)
        startPass("proposed_p${period}_${fallback.tag()}", isGtReference,
            methodParams = JSONObject()
                .put("period", period)
                .put("fallback_metric", fallback.tieBreakName())
                .put("init_anchor_cell", initAnchor)
                .put("save_all_candidates", saveAllCandidates))
        // fallback_score is blank unless the fallback fired; tie_break names the path that
        // picked the cell.
        logger.csv("candidates", listOf("frame", "cell", "gain", "exposure_us",
            "sum_conf", "fallback_score", "chosen", "tie_break"))
        logger.csv("router", listOf("frame", "score", "model_limited_clusters",
            "recovered_locally_clusters", "offload"))
        val source = RecordingSource(ParallelRawCandidateSource(grid, raw))
        val timing = TimingDetector(detector)
        // Anchor starts at (max gain, fastest shutter) so the very first preview is visible
        // whatever the lighting.
        val ctrl = EntropyFallbackController(source, timing, period, initAnchor, fallback)
        val router = CrossExposureRouter(selectConf)
        val fbName = fallback.tieBreakName()
        val fbShort = fallback.shortTag()
        var f = 0
        while (running && f < maxFrames) {
            val t0 = now(); val r = ctrl.step(); val totalMs = ms(t0)
            val isBurst = r.cells.size > grid.nGain
            val tieBreak = if (ctrl.lastUsedFallback) fbName else "conf"
            val fbScores = ctrl.lastFallbackScores
            val allDets = ctrl.lastAllDets
            lastRoutingDecision = router.decide(allDets)
            logger.row("router", listOf(f, "%.5f".format(lastRoutingDecision.score),
                lastRoutingDecision.modelLimitedClusters,
                lastRoutingDecision.recoveredLocallyClusters,
                if (lastRoutingDecision.shouldOffload) 1 else 0))
            var chosenPath = ""
            for (i in r.cells.indices) {
                val c = r.cells[i]; val (gi, sj) = grid.indices(c)
                val gainEff = effIso(grid.gains[gi]); val expU = grid.exposuresUs[sj]
                val scoreCell = if (i < fbScores.size) "%.3f".format(fbScores[i]) else ""
                logger.row("candidates", listOf(
                    f, c, gainEff, expU,
                    "%.4f".format(r.scores[i]), scoreCell,
                    if (r.cells[i] == r.cell) 1 else 0, tieBreak))
                val candBmp = source.lastImages.getOrNull(i) ?: continue
                val isChosen = (i == r.chosen)
                if (saveAllCandidates || isChosen) {
                    val candPath = logger.saveJpegAsync(
                        "${frameName(f)}_cell${c}_${isoExpTag(gainEff, expU)}", candBmp)
                    if (isChosen) chosenPath = candPath
                }
                // Joinable with frames.csv on `frame` and candidates.csv on (frame, cell).
                val detsArr = JSONArray()
                val cellDets = if (i < allDets.size) allDets[i] else emptyList()
                for (d in cellDets) detsArr.put(detJson(d))
                logger.jsonl("candidate_dets", JSONObject().apply {
                    put("frame", f); put("cell", c); put("chosen", isChosen)
                    put("gain", gainEff); put("exposure_us", expU)
                    put("sum_conf", r.scores[i])
                    put("tie_break", if (isChosen) tieBreak else "")
                    put("dets", detsArr)
                })
            }
            val (gi, sj) = grid.indices(r.cell)
            val gainVal = grid.gains[gi]; val expUs = grid.exposuresUs[sj]
            val bmp = source.lastImages.getOrNull(r.chosen)
            logFrame(f, "proposed", r.cell, gainVal, expUs,
                r.cells.size, isBurst, source.lastRenderMs, timing.lastInferMs, totalMs,
                r.detections, chosenPath, tieBreak)
            if (bmp != null) onFrame(bmp, r.detections, effIso(gainVal), expUs)
            val tag = if (ctrl.lastUsedFallback) " [$fbShort]" else ""
            onStatus("Proposed f=$f cell=${r.cell}$tag ndet=${r.detections.size} ${"%.0f".format(totalMs)}ms (form=${"%.0f".format(source.lastRenderMs)}, inf=${"%.0f".format(timing.lastInferMs)})")
            f++
        }
        endPass()
    }

    // ---------- Verify: physical half of the probing-realism pair ----------

    /** Physically visits every cell twice on a static scene, saving the RAW, a formed JPEG,
     *  and the detections for each. Pair with [runVerifyProbe] on the same scene to compare
     *  physically-visited cells against virtually-formed ones.
     *
     *  Both passes exist so the physical-vs-physical difference gives a null baseline for
     *  the physical-vs-virtual comparison. The detector runs here so the comparison can be
     *  made from the CSVs alone, without a round trip through offline Python. */
    fun runVerify(isGtReference: Boolean, onStatus: (String) -> Unit,
                  onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }) {
        startPass("verify", isGtReference, withFrames = false)
        logger.csv("verify", listOf(
            "ts", "scene", "pass", "cell", "gain", "iso_applied", "exp_applied",
            "black", "white", "raw_path", "img_path", "n_det", "sum_conf"))
        val base = raw.capture(grid.fastestExposureUs, grid.baseGain, grid.maxBurst)
        if (base.isNotEmpty()) {
            val p = logger.saveRaw("verify_simbase_${isoExpTag(effIso(grid.baseGain), grid.fastestExposureUs)}", base[0].bayer)
            val m = raw.lastMeta.firstOrNull()
            logger.row("verify", listOf(System.currentTimeMillis(), "static", "sim_base", -1,
                effIso(grid.baseGain), m?.appliedIso ?: -1, m?.appliedExpUs ?: -1,
                base[0].maxDn.toInt(), base[0].maxDn.toInt(), p, "", "", ""))
            val brightCell = grid.cell(grid.nGain - 1, grid.nShutter - 1)
            runCatching {
                val bmp = parallelFormation.formAllCells(base, intArrayOf(brightCell))[0]
                onFrame(bmp, emptyList(), effIso(grid.gains.last()), grid.exposuresUs.last())
            }
        }
        for (pass in listOf("phys1", "phys2")) {
            for (gi in 0 until grid.nGain) for (sj in 0 until grid.nShutter) {
                if (!running) { endPass(); return }
                val cell = grid.cell(gi, sj)
                val frames = raw.capture(grid.exposuresUs[sj], grid.gains[gi], 1)
                if (frames.isEmpty()) continue
                val m = raw.lastMeta.firstOrNull()
                // Effective ISO in the filename for consistency with the JPEG's content;
                // the physical value is recoverable via the manifest's digital_boost.
                val tag = isoExpTag(effIso(grid.gains[gi]), grid.exposuresUs[sj])
                val rawPath = logger.saveRaw("verify_${pass}_${cell}_$tag", frames[0].bayer)
                val bmp = bitmapFromRaw(frames[0])
                val dets = detector.detectBatch(listOf(bmp))[0]
                val imgPath = logger.saveJpeg("verify_${pass}_${cell}_$tag", bmp)
                logger.row("verify", listOf(System.currentTimeMillis(), "static", pass, cell,
                    effIso(grid.gains[gi]), m?.appliedIso ?: -1, m?.appliedExpUs ?: -1,
                    frames[0].maxDn.toInt(), frames[0].maxDn.toInt(),
                    rawPath, imgPath, dets.size, "%.3f".format(sumConf(dets))))
                // Per-box detail for the IoU comparison against runVerifyProbe.
                val detsArr = JSONArray()
                for (d in dets) detsArr.put(detJson(d))
                logger.jsonl("verify_dets", JSONObject().apply {
                    put("method", "verify_$pass"); put("scene", "static")
                    put("cell", cell)
                    put("gain", effIso(grid.gains[gi])); put("exposure_us", grid.exposuresUs[sj])
                    put("dets", detsArr)
                })
                runCatching { onFrame(bmp, dets, effIso(grid.gains[gi]), grid.exposuresUs[sj]) }
                onStatus("Verify $pass cell=$cell ndet=${dets.size}")
            }
        }
        endPass()
    }

    // ---------- VerifyProbe: virtual half of the probing-realism pair ----------

    /** The controller's probe step in isolation: one burst at (baseGain, fastestExposure),
     *  all N cells formed virtually, one batched inference, then a row per cell.
     *
     *  Pair with [runVerify] on the same static scene. The hypothesis is that per-cell pixel
     *  and detector statistics here match the physically-visited ones. */
    fun runVerifyProbe(isGtReference: Boolean, onStatus: (String) -> Unit,
                       onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit = { _, _, _, _ -> }) {
        startPass("verifyprobe", isGtReference, withFrames = false)
        logger.csv("probe", listOf(
            "ts", "cell", "gain", "exposure_us",
            "formation_ms_total", "infer_ms_total", "n_det", "sum_conf", "img_path"))
        val burst = raw.capture(grid.fastestExposureUs, grid.baseGain, grid.maxBurst)
        if (burst.isEmpty()) { endPass(); return }
        // Every burst RAW is saved so offline tools can reproduce the formation independently.
        val burstTag = isoExpTag(effIso(grid.baseGain), grid.fastestExposureUs)
        burst.forEachIndexed { k, f -> logger.saveRaw("probe_burst_${k}_$burstTag", f.bayer) }

        val allCells = IntArray(grid.nGain * grid.nShutter) { it }
        val tf = now()
        val bitmaps = parallelFormation.formAllCells(burst, allCells)
        val formMs = ms(tf)
        val ti = now()
        val detsAll = detector.detectBatch(bitmaps)
        val inferMs = ms(ti)
        val nowMs = System.currentTimeMillis()
        for (i in allCells.indices) {
            if (!running) break
            val c = allCells[i]; val (gi, sj) = grid.indices(c)
            val dets = detsAll[i]
            val path = logger.saveJpeg("probe_cell${c}_${isoExpTag(effIso(grid.gains[gi]), grid.exposuresUs[sj])}", bitmaps[i])
            logger.row("probe", listOf(nowMs, c, effIso(grid.gains[gi]), grid.exposuresUs[sj],
                "%.1f".format(formMs), "%.1f".format(inferMs),
                dets.size, "%.3f".format(sumConf(dets)), path))
            // Per-box detail for the IoU comparison against runVerify.
            val detsArr = JSONArray()
            for (d in dets) detsArr.put(detJson(d))
            logger.jsonl("probe_dets", JSONObject().apply {
                put("method", "verifyprobe"); put("cell", c)
                put("gain", effIso(grid.gains[gi])); put("exposure_us", grid.exposuresUs[sj])
                put("dets", detsArr)
            })
            runCatching { onFrame(bitmaps[i], dets, effIso(grid.gains[gi]), grid.exposuresUs[sj]) }
            onStatus("Probe cell=$c ndet=${dets.size} sumConf=${"%.2f".format(sumConf(dets))}")
        }
        endPass()
    }

    // ---------- ISO diagnostic ----------

    /** Sweeps ISO at one fixed exposure and logs mean/std of the black-subtracted RAW pixels,
     *  answering whether the sensor really amplifies when SENSOR_SENSITIVITY changes. The
     *  128× span is far too large to confuse with noise, and std should scale too, since
     *  analog gain amplifies read noise along with signal. Where mean stops scaling is the
     *  analog ceiling — beyond it the HAL is applying digital gain that bypasses RAW. */
    fun runIsoDiag(exposureUs: Int = 64000, framesPerIso: Int = 5,
                   // Fine around the declared analog ceiling (S26U reports 1200), so the
                   // response knee is measured rather than trusted. 64 ms lifts a dim-room
                   // signal off the black floor where ratio estimates go sub-linear.
                   isoList: List<Int> = listOf(
                       100, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 2000, 2400, 3200),
                   onStatus: (String) -> Unit) {
        writeManifest("iso_diag", isGtReference = false, raw.captureWidth, raw.captureHeight)
        logger.csv("iso_diag", listOf("iso_req", "iso_applied", "exp_req_us", "exp_applied_us",
            "frame_idx", "raw_mean", "raw_std", "raw_min", "raw_max", "black_subtracted"))
        running = true
        for (iso in isoList) {
            if (!running) break
            for (idx in 0 until framesPerIso) {
                if (!running) break
                val frames = raw.capture(exposureUs, iso, 1)
                if (frames.isEmpty()) continue
                val meta = raw.lastMeta.firstOrNull()
                val pixels = frames[0].bayer
                val mean = pixels.average()
                val variance = pixels.sumOf { (it - mean) * (it - mean) } / pixels.size
                val std = kotlin.math.sqrt(variance)
                var lo = Int.MAX_VALUE; var hi = Int.MIN_VALUE
                for (p in pixels) { if (p < lo) lo = p; if (p > hi) hi = p }
                logger.row("iso_diag", listOf(
                    iso, meta?.appliedIso ?: -1,
                    exposureUs, (meta?.appliedExpUs ?: -1L),
                    idx, "%.2f".format(mean), "%.2f".format(std), lo, hi, meta?.black ?: -1))
                onStatus("ISO $iso (applied ${meta?.appliedIso}): mean=${"%.0f".format(mean)} std=${"%.0f".format(std)}")
            }
        }
        logger.flush()
        onStatus("ISO diag done — see iso_diag.csv")
    }

    // ---------- Bench (latency vs K) ----------

    /** One paired visual/detection ablation. Both arms use the exact same captured RAW burst
     *  and centered shutter windows; only AWB+CCM differs. Saves lossless candidates, overlays,
     *  complete boxes/classes/confidences, and a four-class presence summary. */
    fun runAbVisual(onStatus: (String) -> Unit) {
        val targets = linkedMapOf("bus" to 5, "wine_glass" to 40, "cup" to 41, "banana" to 46)
        writeManifest("ab_visual", isGtReference = false, captureWidth = raw.captureWidth,
            captureHeight = raw.captureHeight, methodParams = JSONObject()
                .put("same_raw_for_A_B", true)
                .put("burst_window_both_arms", "centered")
                .put("target_classes", JSONObject(targets as Map<*, *>)))
        logger.csv("ab_visual", listOf(
            "pipeline", "cell", "effective_iso", "exposure_us", "selected",
            "n_det", "sum_conf", "bus_conf", "wine_glass_conf", "cup_conf",
            "banana_conf", "candidate_path", "overlay_path"))
        running = true
        onStatus("A/B Visual · capturing one shared RAW burst")
        val frames = raw.capture(grid.fastestExposureUs, grid.baseGain, grid.maxBurst)
        if (frames.isEmpty()) { logger.flush(); return }
        frames.forEachIndexed { i, frame -> logger.saveRaw("ab_visual_input_$i", frame.bayer) }
        val metaJson = JSONArray()
        raw.lastMeta.forEach { m -> metaJson.put(JSONObject().apply {
            put("frame_number", m.frameNumber); put("sensor_timestamp", m.timestamp)
            put("requested_iso", m.requestedIso); put("applied_iso", m.appliedIso)
            put("requested_exp_us", m.requestedExpUs); put("applied_exp_us", m.appliedExpUs)
            put("black_levels", JSONArray(m.blackLevels.toTypedArray()))
            put("white_balance", JSONArray(m.whiteBalance.toTypedArray()))
            put("camera_to_srgb", JSONArray(m.cameraToSrgb.toTypedArray()))
        }) }
        File(logger.dir, "ab_visual_capture.json").writeText(JSONObject().apply {
            put("frame_count", frames.size); put("width", frames[0].width)
            put("height", frames[0].height); put("cfa", frames[0].cfaPattern)
            put("white_level", frames[0].maxDn); put("sensor_orientation", frames[0].sensorOrientation)
            put("metadata", metaJson)
        }.toString(2))

        val sources = linkedMapOf(
            ColorPipeline.RAYNEO_AWB_CCM to ParallelRawCandidateSource(
                grid, raw, colorPipeline = ColorPipeline.RAYNEO_AWB_CCM,
                burstWindow = BurstWindow.CENTERED),
            ColorPipeline.ORIGINAL_GAIN_SRGB to ParallelRawCandidateSource(
                grid, raw, colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB,
                burstWindow = BurstWindow.CENTERED)
        )
        val cells = IntArray(grid.nGain * grid.nShutter) { it }
        val summaries = JSONObject()
        try {
            for ((mode, source) in sources) {
                if (!running) break
                onStatus("A/B Visual · forming ${mode.tag}")
                val images = source.formAllCells(frames, cells)
                val detsByCell = detector.detectBatch(images)
                val scores = detsByCell.map { sumConf(it) }
                val selectedIndex = scores.indices.maxByOrNull { scores[it] } ?: 0
                val selectedCell = cells[selectedIndex]
                for (i in cells.indices) {
                    val cell = cells[i]; val (gi, sj) = grid.indices(cell)
                    val dets = detsByCell[i]
                    val above = dets.filter { it.confidence >= selectConf }
                    fun targetConf(cls: Int): Double = above.asSequence()
                        .filter { it.classId == cls }.maxOfOrNull { it.confidence.toDouble() } ?: 0.0
                    val base = "${mode.tag}_cell${cell}_${isoExpTag(effIso(grid.gains[gi]), grid.exposuresUs[sj])}"
                    val candidatePath = logger.savePng(base, images[i])
                    val overlay = drawDetectionOverlay(images[i], above)
                    val overlayPath = logger.savePng("${base}_boxes", overlay)
                    overlay.recycle()
                    logger.row("ab_visual", listOf(
                        mode.tag, cell, effIso(grid.gains[gi]), grid.exposuresUs[sj],
                        if (cell == selectedCell) 1 else 0, above.size,
                        "%.5f".format(sumConf(above)),
                        "%.5f".format(targetConf(5)), "%.5f".format(targetConf(40)),
                        "%.5f".format(targetConf(41)), "%.5f".format(targetConf(46)),
                        candidatePath, overlayPath))
                    val arr = JSONArray(); dets.forEach { arr.put(detJson(it)) }
                    logger.jsonl("ab_visual_dets", JSONObject().apply {
                        put("pipeline", mode.tag); put("cell", cell)
                        put("selected", cell == selectedCell); put("dets", arr)
                    })
                }
                val selectedAbove = detsByCell[selectedIndex].filter { it.confidence >= selectConf }
                val targetResult = JSONObject()
                targets.forEach { (name, cls) -> targetResult.put(name,
                    selectedAbove.filter { it.classId == cls }.maxOfOrNull { it.confidence.toDouble() } ?: 0.0) }
                summaries.put(mode.tag, JSONObject().apply {
                    put("selected_cell", selectedCell); put("selected_sum_conf", scores[selectedIndex])
                    put("target_confidence", targetResult)
                    put("target_recall", targets.values.count { cls -> selectedAbove.any { it.classId == cls } } / 4.0)
                    put("detections_at_threshold", JSONArray(selectedAbove.map { detJson(it) }))
                })
                images.forEach { if (!it.isRecycled) it.recycle() }
            }
        } finally {
            sources.values.forEach { it.shutdown() }
        }
        File(logger.dir, "ab_visual_summary.json").writeText(summaries.toString(2))
        logger.flush()
        onStatus("A/B Visual done · saved candidates, boxes and target summary")
    }

    private fun drawDetectionOverlay(source: Bitmap, dets: List<Detection>): Bitmap {
        val out = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val box = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.GREEN; style = Paint.Style.STROKE; strokeWidth = 4f
        }
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.GREEN; style = Paint.Style.FILL; textSize = 24f
        }
        for (d in dets) {
            val p = d.xyxy
            canvas.drawRect(p[0], p[1], p[2], p[3], box)
            canvas.drawText("${CocoLabels.name(d.classId)} %.2f".format(d.confidence),
                p[0].coerceAtLeast(2f), (p[1] - 6f).coerceAtLeast(24f), textPaint)
        }
        return out
    }

    /** Paired A/B benchmark over one immutable RAW burst. Every measured call includes
     *  candidate formation, YOLO preprocessing, GPU execution and decode, but excludes the
     *  one-time capture and UI rendering. Alternating order limits thermal/order bias. */
    fun runAbBench(onStatus: (String) -> Unit, warmups: Int = 5, repetitions: Int = 20) {
        writeManifest("ab_bench", isGtReference = false, captureWidth = raw.captureWidth,
            captureHeight = raw.captureHeight, methodParams = JSONObject()
                .put("warmups", warmups).put("repetitions", repetitions)
                .put("same_raw_for_all_conditions", true)
                .put("deployed_pipeline", colorPipeline.tag))
        logger.csv("ab_bench", listOf(
            "phase", "rep", "pipeline", "k", "distinct_rows",
            "row_wall_ms", "sum_cpu_ms", "demosaic_cpu_ms",
            "pack_wall_ms", "pack_cpu_ms", "bitmap_ms", "formation_ms",
            "yolo_preprocess_ms", "gpu_run_ms", "decode_ms", "infer_total_ms",
            "pipeline_total_ms", "n_det", "sum_conf", "battery_temp_c",
            "thermal_status", "pss_kb"))
        running = true
        onStatus("A/B capture — one RAW burst for every condition")
        val captureStart = now()
        val frames = raw.capture(grid.fastestExposureUs, grid.baseGain, grid.maxBurst)
        val captureMs = ms(captureStart)
        if (frames.isEmpty()) { logger.flush(); return }
        frames.forEachIndexed { i, frame -> logger.saveRaw("ab_input_$i", frame.bayer) }
        File(logger.dir, "ab_capture.json").writeText(JSONObject().apply {
            put("capture_ms", captureMs)
            put("frame_count", frames.size)
            put("width", frames[0].width); put("height", frames[0].height)
            put("raw_metadata_matched_by", "SENSOR_TIMESTAMP")
            put("black_level", "per-CFA dynamic with static fallback")
        }.toString(2))

        val sources = linkedMapOf(
            ColorPipeline.RAYNEO_AWB_CCM to ParallelRawCandidateSource(
                grid, raw, colorPipeline = ColorPipeline.RAYNEO_AWB_CCM,
                burstWindow = BurstWindow.CENTERED),
            ColorPipeline.ORIGINAL_GAIN_SRGB to ParallelRawCandidateSource(
                grid, raw, colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB,
                burstWindow = BurstWindow.CENTERED)
        )
        val cellSets = linkedMapOf(
            1 to intArrayOf(grid.cell(0, 0)),
            grid.nGain to IntArray(grid.nGain) { grid.cell(it, 0) },
            grid.nGain * grid.nShutter to IntArray(grid.nGain * grid.nShutter) { it }
        )
        try {
            val totalReps = warmups + repetitions
            for (rep in 0 until totalReps) {
                if (!running) break
                val kOrder = if (rep % 2 == 0) cellSets.entries.toList()
                    else cellSets.entries.toList().asReversed()
                for ((k, cells) in kOrder) {
                    val modeOrder = if ((rep + k) % 2 == 0) sources.entries.toList()
                        else sources.entries.toList().asReversed()
                    for ((mode, source) in modeOrder) {
                        if (!running) break
                        val totalStart = now()
                        val images = source.formAllCells(frames, cells)
                        val inferStart = now()
                        val detections = detector.detectBatch(images)
                        val inferMs = ms(inferStart)
                        val totalMs = ms(totalStart)
                        val profile = requireNotNull(source.lastProfile)
                        val yolo = detector as? com.example.activeperception.acquire.TfliteYoloDetector
                        val healthNow = health.sample()
                        val allDets = detections.flatten()
                        logger.row("ab_bench", listOf(
                            if (rep < warmups) "warmup" else "measure",
                            if (rep < warmups) rep else rep - warmups,
                            mode.tag, k, profile.distinctRows,
                            "%.3f".format(profile.rowWallMs),
                            "%.3f".format(profile.sumCpuMs),
                            "%.3f".format(profile.demosaicCpuMs),
                            "%.3f".format(profile.packWallMs),
                            "%.3f".format(profile.packCpuMs),
                            "%.3f".format(profile.bitmapMs),
                            "%.3f".format(profile.totalMs),
                            "%.3f".format(yolo?.lastPreprocessMs ?: -1.0),
                            "%.3f".format(yolo?.lastRunMs ?: -1.0),
                            "%.3f".format(yolo?.lastDecodeMs ?: -1.0),
                            "%.3f".format(inferMs), "%.3f".format(totalMs),
                            allDets.size, "%.5f".format(sumConf(allDets)),
                            healthNow.batteryTemperatureC, healthNow.thermalStatus,
                            healthNow.totalPssKb))
                        images.forEach { if (!it.isRecycled) it.recycle() }
                    }
                }
                onStatus("A/B ${rep + 1}/$totalReps · paired B1/B3/B9")
            }
        } finally {
            sources.values.forEach { it.shutdown() }
        }
        logger.flush()
        onStatus("A/B done — capture=${"%.0f".format(captureMs)}ms")
    }

    /** EXP2.1 | RGB -> YOLO Tensor direct generation.
     *
     *  C keeps the deployed Bitmap path; D writes the model tensor directly. Both arms share
     *  one immutable RAW burst and one prepared set of demosaiced RGB planes. This is an
     *  experiment-only route: normal Fixed/AE/Proposed execution is not changed. */
    fun runExp21DirectTensor(onStatus: (String) -> Unit, warmups: Int = 5, repetitions: Int = 20) {
        val yolo = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("EXP2.1 requires TfliteYoloDetector")
        writeManifest("exp2_1_rgb_direct_tensor", isGtReference = false,
            captureWidth = raw.captureWidth, captureHeight = raw.captureHeight,
            methodParams = JSONObject()
                .put("title", "EXP2.1 | RGB -> YOLO Tensor direct generation")
                .put("control", "C_bitmap")
                .put("treatment", "E_native_neon")
                .put("native_impl", "C++17 + ARM NEON + striped CPU parallelism")
                .put("shared_raw", true).put("shared_demosaiced_rgb", true)
                .put("warmups", warmups).put("repetitions", repetitions)
                .put("production_pipeline_changed", false))
        logger.csv("exp21", listOf(
            "phase", "rep", "path", "k", "rgb_prepare_ms",
            "transform_wall_ms", "transform_cpu_ms", "bitmap_create_ms",
            "yolo_preprocess_ms", "gpu_run_ms", "decode_ms", "infer_total_ms",
            "detection_ready_ms", "selected_display_ms", "display_ready_ms",
            "n_det", "sum_conf", "battery_temp_c", "thermal_status", "pss_kb"))
        logger.csv("exp21_equivalence", listOf(
            "k", "bitmap_n", "direct_n", "matched_iou50", "reference_n",
            "mean_matched_iou", "mean_conf_abs_delta", "class_set_equal_lanes",
            "tensor_mae_k1", "tensor_rmse_k1", "tensor_max_abs_k1"))

        running = true
        onStatus("EXP2.1 capture — immutable RAW burst")
        val captureStart = now()
        val frames = raw.capture(grid.fastestExposureUs, grid.baseGain, grid.maxBurst)
        val captureMs = ms(captureStart)
        if (frames.isEmpty()) { logger.flush(); return }
        frames.forEachIndexed { i, frame -> logger.saveRaw("exp21_input_$i", frame.bayer) }

        val source = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB,
            burstWindow = BurstWindow.FIRST_N)
        val cellSets = linkedMapOf(
            1 to intArrayOf(grid.cell(0, 0)),
            grid.nGain to IntArray(grid.nGain) { grid.cell(it, 0) },
            grid.nGain * grid.nShutter to IntArray(grid.nGain * grid.nShutter) { it })

        fun iou(a: FloatArray, b: FloatArray): Double {
            val x1 = maxOf(a[0], b[0]); val y1 = maxOf(a[1], b[1])
            val x2 = minOf(a[2], b[2]); val y2 = minOf(a[3], b[3])
            val inter = maxOf(0f, x2 - x1) * maxOf(0f, y2 - y1)
            val aa = maxOf(0f, a[2] - a[0]) * maxOf(0f, a[3] - a[1])
            val bb = maxOf(0f, b[2] - b[0]) * maxOf(0f, b[3] - b[1])
            val union = aa + bb - inter
            return if (union > 0f) inter / union.toDouble() else 0.0
        }

        try {
            for ((k, cells) in cellSets) {
                if (!running) break
                onStatus("EXP2.1 preparing shared RGB K=$k")
                val prepared = source.prepareExp21Rgb(frames, cells)

                // Untimed one-off equivalence probe.
                val control = source.formExp21Bitmaps(prepared)
                val controlDets = yolo.detectBatch(control.images)
                val direct = source.formExp21NativeTensor(prepared)
                val directDets = yolo.detectTensorBatch(direct.batch)
                var referenceN = 0; var matched = 0; var iouSum = 0.0; var confDelta = 0.0
                var equalClassLanes = 0
                for (lane in 0 until k) {
                    val c = controlDets[lane].filter { it.confidence >= selectConf }
                    val d = directDets[lane].filter { it.confidence >= selectConf }
                    if (c.map { it.classId }.toSet() == d.map { it.classId }.toSet()) equalClassLanes++
                    for (box in c) {
                        referenceN++
                        val best = d.filter { it.classId == box.classId }
                            .maxByOrNull { iou(box.xyxy, it.xyxy) }
                        if (best != null) {
                            val overlap = iou(box.xyxy, best.xyxy)
                            if (overlap >= 0.5) {
                                matched++; iouSum += overlap
                                confDelta += kotlin.math.abs(box.confidence - best.confidence)
                            }
                        }
                    }
                }
                var tensorMae = -1.0; var tensorRmse = -1.0; var tensorMax = -1.0
                if (k == 1) {
                    val snapshot = yolo.snapshotBitmapTensor(control.images)
                    var absSum = 0.0; var sqSum = 0.0; var maxAbs = 0.0
                    for (i in snapshot.values.indices) {
                        val delta = kotlin.math.abs(snapshot.values[i] - direct.batch.input.getFloat(i * 4)).toDouble()
                        absSum += delta; sqSum += delta * delta; if (delta > maxAbs) maxAbs = delta
                    }
                    tensorMae = absSum / snapshot.values.size
                    tensorRmse = kotlin.math.sqrt(sqSum / snapshot.values.size)
                    tensorMax = maxAbs
                    fun tensorBitmap(read: (Int) -> Float): Bitmap {
                        val pixels = IntArray(640 * 640)
                        for (p in pixels.indices) {
                            val base = p * 3
                            val r = (read(base) * 255f).toInt().coerceIn(0, 255)
                            val g = (read(base + 1) * 255f).toInt().coerceIn(0, 255)
                            val b = (read(base + 2) * 255f).toInt().coerceIn(0, 255)
                            pixels[p] = Color.argb(255, r, g, b)
                        }
                        return Bitmap.createBitmap(pixels, 640, 640, Bitmap.Config.ARGB_8888)
                    }
                    val cTensor = tensorBitmap { snapshot.values[it] }
                    val dTensor = tensorBitmap { direct.batch.input.getFloat(it * 4) }
                    logger.savePng("exp21_C_bitmap_tensor_k1", cTensor)
                    logger.savePng("exp21_E_native_neon_tensor_k1", dTensor)
                    cTensor.recycle(); dTensor.recycle()
                }
                logger.row("exp21_equivalence", listOf(k,
                    controlDets.sumOf { it.count { d -> d.confidence >= selectConf } },
                    directDets.sumOf { it.count { d -> d.confidence >= selectConf } },
                    matched, referenceN,
                    "%.6f".format(if (matched > 0) iouSum / matched else 0.0),
                    "%.6f".format(if (matched > 0) confDelta / matched else 0.0),
                    equalClassLanes,
                    "%.8f".format(tensorMae), "%.8f".format(tensorRmse),
                    "%.8f".format(tensorMax)))
                logger.jsonl("exp21_dets", JSONObject().apply {
                    put("k", k)
                    put("C_bitmap", JSONArray(controlDets.map { lane -> JSONArray(lane.map { detJson(it) }) }))
                    put("E_native_neon", JSONArray(directDets.map { lane -> JSONArray(lane.map { detJson(it) }) }))
                })
                control.images.forEach { if (!it.isRecycled) it.recycle() }

                val totalReps = warmups + repetitions
                for (rep in 0 until totalReps) {
                    if (!running) break
                    val paths = if (rep % 2 == 0) listOf("C_bitmap", "E_native_neon")
                        else listOf("E_native_neon", "C_bitmap")
                    for (path in paths) {
                        val profile: Exp21PathProfile
                        val detections: List<List<Detection>>
                        val inferMs: Double
                        var selectedDisplayMs = 0.0
                        if (path == "C_bitmap") {
                            val formed = source.formExp21Bitmaps(prepared)
                            profile = formed.profile
                            val inferStart = now(); detections = yolo.detectBatch(formed.images)
                            inferMs = ms(inferStart)
                            formed.images.forEach { if (!it.isRecycled) it.recycle() }
                        } else {
                            val formed = source.formExp21NativeTensor(prepared)
                            profile = formed.profile
                            val inferStart = now(); detections = yolo.detectTensorBatch(formed.batch)
                            inferMs = ms(inferStart)
                            val selectedLane = detections.indices.maxByOrNull { lane ->
                                sumConf(detections[lane].filter { it.confidence >= selectConf })
                            } ?: 0
                            val displayPrepared = prepared.copy(
                                cells = intArrayOf(prepared.cells[selectedLane]))
                            val display = source.formExp21Bitmaps(displayPrepared)
                            selectedDisplayMs = display.profile.totalMs
                            display.images.forEach { if (!it.isRecycled) it.recycle() }
                        }
                        val detectionReadyMs = profile.totalMs + inferMs
                        val displayReadyMs = detectionReadyMs + selectedDisplayMs
                        val flat = detections.flatten().filter { it.confidence >= selectConf }
                        val h = health.sample()
                        logger.row("exp21", listOf(
                            if (rep < warmups) "warmup" else "measure",
                            if (rep < warmups) rep else rep - warmups,
                            path, k, "%.3f".format(prepared.prepareMs),
                            "%.3f".format(profile.transformWallMs),
                            "%.3f".format(profile.transformCpuMs),
                            "%.3f".format(profile.bitmapMs),
                            "%.3f".format(yolo.lastPreprocessMs),
                            "%.3f".format(yolo.lastRunMs),
                            "%.3f".format(yolo.lastDecodeMs),
                            "%.3f".format(inferMs), "%.3f".format(detectionReadyMs),
                            "%.3f".format(selectedDisplayMs), "%.3f".format(displayReadyMs),
                            flat.size, "%.5f".format(sumConf(flat)),
                            h.batteryTemperatureC, h.thermalStatus, h.totalPssKb))
                    }
                    onStatus("EXP2.1 K=$k ${rep + 1}/$totalReps")
                }
            }
        } finally {
            source.shutdown()
        }
        File(logger.dir, "exp21_capture.json").writeText(JSONObject()
            .put("capture_ms", captureMs).put("frames", frames.size)
            .put("excluded_from_exp21_latency", true).toString(2))
        logger.flush()
        onStatus("EXP2.1 done")
    }

    /** EXP2.2 | YOLO output decode/NMS optimization.
     *
     * A and B use the same immutable RAW burst, prepared RGB, native tensor generation,
     * TFLite model, batch interpreter, and GPU delegate. Only the CPU output decoder changes:
     * A is the deployed flatten/object decoder; B is direct-output + reusable primitive scratch
     * + pre-NMS Top-K + primitive NMS + parallel batch-lane decode. Production remains A. */
    fun runExp22DecodeOptimization(
        onStatus: (String) -> Unit, warmups: Int = 5, repetitions: Int = 20
    ) {
        val yolo = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("EXP2.2 requires TfliteYoloDetector")
        writeManifest("exp2_2_decode_nms_optimization", isGtReference = false,
            captureWidth = raw.captureWidth, captureHeight = raw.captureHeight,
            methodParams = JSONObject()
                .put("title", "EXP2.2 | Decode/NMS optimization")
                .put("control", "A_current_decode")
                .put("treatment", "B_optimized_decode")
                .put("shared_raw_rgb_tensor_model_gpu", true)
                .put("optimized_features", JSONArray(listOf(
                    "no_full_output_copy", "decode_array_reuse", "pre_nms_topk_1000",
                    "primitive_nms", "parallel_batch_lane_decode")))
                .put("warmups", warmups).put("repetitions", repetitions)
                .put("production_pipeline_changed", false))
        logger.csv("exp22", listOf(
            "phase", "rep", "path", "k", "tensor_transform_ms", "gpu_run_ms",
            "decode_ms", "gpu_decode_ms", "detection_ready_ms", "pre_nms_candidates",
            "topk_candidates", "n_det_floor", "n_det_select", "sum_conf_select",
            "battery_temp_c", "thermal_status", "pss_kb"))
        logger.csv("exp22_equivalence", listOf(
            "k", "threshold", "baseline_n", "optimized_n", "matched_iou50",
            "mean_matched_iou", "mean_conf_abs_delta", "class_set_equal_lanes",
            "missing_baseline", "extra_optimized"))

        running = true
        onStatus("EXP2.2 capture — immutable RAW burst")
        val captureStart = now()
        val frames = raw.capture(grid.fastestExposureUs, grid.baseGain, grid.maxBurst)
        val captureMs = ms(captureStart)
        if (frames.isEmpty()) { logger.flush(); return }

        val source = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB,
            burstWindow = BurstWindow.FIRST_N)
        val cellSets = linkedMapOf(
            1 to intArrayOf(grid.cell(0, 0)),
            grid.nGain to IntArray(grid.nGain) { grid.cell(it, 0) },
            grid.nGain * grid.nShutter to IntArray(grid.nGain * grid.nShutter) { it })

        fun overlap(a: FloatArray, b: FloatArray): Double {
            val x1 = maxOf(a[0], b[0]); val y1 = maxOf(a[1], b[1])
            val x2 = minOf(a[2], b[2]); val y2 = minOf(a[3], b[3])
            val inter = maxOf(0f, x2 - x1) * maxOf(0f, y2 - y1)
            val aa = maxOf(0f, a[2] - a[0]) * maxOf(0f, a[3] - a[1])
            val bb = maxOf(0f, b[2] - b[0]) * maxOf(0f, b[3] - b[1])
            val union = aa + bb - inter
            return if (union > 0f) inter / union.toDouble() else 0.0
        }

        fun logEquivalence(k: Int, threshold: Float,
                           baseline: List<List<Detection>>, optimized: List<List<Detection>>) {
            var baselineN = 0; var optimizedN = 0; var matched = 0
            var iouSum = 0.0; var confSum = 0.0; var equalLanes = 0
            for (lane in 0 until k) {
                val a = baseline[lane].filter { it.confidence >= threshold }
                val b = optimized[lane].filter { it.confidence >= threshold }
                baselineN += a.size; optimizedN += b.size
                if (a.map { it.classId }.toSet() == b.map { it.classId }.toSet()) equalLanes++
                val used = BooleanArray(b.size)
                for (reference in a.sortedByDescending { it.confidence }) {
                    var bestIndex = -1; var bestIou = -1.0
                    for (i in b.indices) {
                        if (used[i] || b[i].classId != reference.classId) continue
                        val iou = overlap(reference.xyxy, b[i].xyxy)
                        if (iou > bestIou) { bestIou = iou; bestIndex = i }
                    }
                    if (bestIndex >= 0 && bestIou >= 0.5) {
                        used[bestIndex] = true; matched++; iouSum += bestIou
                        confSum += kotlin.math.abs(reference.confidence - b[bestIndex].confidence)
                    }
                }
            }
            logger.row("exp22_equivalence", listOf(k, threshold,
                baselineN, optimizedN, matched,
                "%.6f".format(if (matched > 0) iouSum / matched else 0.0),
                "%.8f".format(if (matched > 0) confSum / matched else 0.0),
                equalLanes, baselineN - matched, optimizedN - matched))
        }

        try {
            for ((k, cells) in cellSets) {
                if (!running) break
                onStatus("EXP2.2 preparing shared tensor K=$k")
                val prepared = source.prepareExp21Rgb(frames, cells)
                val probe = source.formExp21NativeTensor(prepared)
                val baseline = yolo.detectTensorBatch(probe.batch)
                val optimized = yolo.detectTensorBatchOptimized(probe.batch)
                logEquivalence(k, 0.01f, baseline, optimized)
                logEquivalence(k, selectConf, baseline, optimized)
                logger.jsonl("exp22_dets", JSONObject().apply {
                    put("k", k)
                    put("A_current_decode", JSONArray(baseline.map { lane ->
                        JSONArray(lane.map { detJson(it) }) }))
                    put("B_optimized_decode", JSONArray(optimized.map { lane ->
                        JSONArray(lane.map { detJson(it) }) }))
                })

                val totalReps = warmups + repetitions
                for (rep in 0 until totalReps) {
                    if (!running) break
                    val paths = if (rep % 2 == 0)
                        listOf("A_current_decode", "B_optimized_decode")
                    else listOf("B_optimized_decode", "A_current_decode")
                    for (path in paths) {
                        val formed = source.formExp21NativeTensor(prepared)
                        val inferStart = now()
                        val detections = if (path == "A_current_decode")
                            yolo.detectTensorBatch(formed.batch)
                        else yolo.detectTensorBatchOptimized(formed.batch)
                        val inferMs = ms(inferStart)
                        val flatFloor = detections.flatten()
                        val flatSelect = flatFloor.filter { it.confidence >= selectConf }
                        val h = health.sample()
                        logger.row("exp22", listOf(
                            if (rep < warmups) "warmup" else "measure",
                            if (rep < warmups) rep else rep - warmups,
                            path, k, "%.3f".format(formed.profile.totalMs),
                            "%.3f".format(yolo.lastRunMs), "%.3f".format(yolo.lastDecodeMs),
                            "%.3f".format(inferMs),
                            "%.3f".format(formed.profile.totalMs + inferMs),
                            if (path == "B_optimized_decode") yolo.lastPreNmsCandidates else -1,
                            if (path == "B_optimized_decode") yolo.lastTopKCandidates else -1,
                            flatFloor.size, flatSelect.size, "%.5f".format(sumConf(flatSelect)),
                            h.batteryTemperatureC, h.thermalStatus, h.totalPssKb))
                    }
                    onStatus("EXP2.2 K=$k ${rep + 1}/$totalReps")
                }
            }
        } finally {
            source.shutdown()
        }
        File(logger.dir, "exp22_capture.json").writeText(JSONObject()
            .put("capture_ms", captureMs).put("frames", frames.size)
            .put("excluded_from_exp22_latency", true).toString(2))
        logger.flush()
        onStatus("EXP2.2 done")
    }

    /** EXP2.3 | Five-class decoder restriction vs five-output model head.
     *
     * Both arms use the EXP2.2 optimized decoder and the same five COCO classes. Arm A keeps
     * the [B,84,8400] All-COCO model and scans five class channels. Arm B uses a head-pruned
     * [B,9,8400] model whose local outputs map to the same COCO IDs. */
    fun runExp23Coco5Comparison(
        onStatus: (String) -> Unit, warmups: Int = 5, repetitions: Int = 20
    ) {
        val allCoco = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("EXP2.3 requires TfliteYoloDetector")
        val cocoIds = com.example.activeperception.acquire.TfliteYoloDetector.COCO5_CLASS_IDS
        val cocoNames = listOf("cup", "wine glass", "banana", "bus", "dining table")
        writeManifest("exp2_3_coco5_decoder_vs_head", isGtReference = false,
            captureWidth = raw.captureWidth, captureHeight = raw.captureHeight,
            methodParams = JSONObject()
                .put("title", "EXP2.3 | COCO decoder-5 vs five-output model")
                .put("arm_A", "All-COCO [B,84,8400], decoder scans five channels")
                .put("arm_B", "head-pruned [B,9,8400], five local class channels")
                .put("coco_class_ids", JSONArray(cocoIds.toList()))
                .put("coco_class_names", JSONArray(cocoNames))
                .put("head_pruned_not_retrained", true)
                .put("shared_raw_rgb_tensor", true)
                .put("optimized_exp22_decoder_both_arms", true)
                .put("warmups", warmups).put("repetitions", repetitions))
        logger.csv("exp23", listOf(
            "phase", "rep", "path", "k", "output_channels", "output_bytes",
            "tensor_transform_ms", "gpu_run_ms", "decode_ms", "gpu_decode_ms",
            "detection_ready_ms", "pre_nms_candidates", "topk_candidates",
            "n_det_floor", "n_det_select", "sum_conf_select",
            "battery_temp_c", "thermal_status", "pss_kb"))
        logger.csv("exp23_equivalence", listOf(
            "k", "threshold", "all_coco_n", "head5_n", "matched_iou50",
            "mean_matched_iou", "mean_conf_abs_delta", "class_set_equal_lanes",
            "missing_all_coco", "extra_head5"))
        logger.csv("exp23_model_load", listOf(
            "k", "asset", "load_ms", "backend", "all_coco_output_bytes",
            "head5_output_bytes"))

        running = true
        onStatus("EXP2.3 capture — immutable RAW burst")
        val captureStart = now()
        val frames = raw.capture(grid.fastestExposureUs, grid.baseGain, grid.maxBurst)
        val captureMs = ms(captureStart)
        if (frames.isEmpty()) { logger.flush(); return }
        val source = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB,
            burstWindow = BurstWindow.FIRST_N)
        val cellSets = linkedMapOf(
            1 to intArrayOf(grid.cell(0, 0)),
            grid.nGain to IntArray(grid.nGain) { grid.cell(it, 0) },
            grid.nGain * grid.nShutter to IntArray(grid.nGain * grid.nShutter) { it })
        val assets = mapOf(
            1 to "yolov8n_640_coco5_fp16.tflite",
            3 to "yolov8n_640_b3_coco5_fp16.tflite",
            9 to "yolov8n_640_b9_coco5_fp16.tflite")

        fun overlap(a: FloatArray, b: FloatArray): Double {
            val x1 = maxOf(a[0], b[0]); val y1 = maxOf(a[1], b[1])
            val x2 = minOf(a[2], b[2]); val y2 = minOf(a[3], b[3])
            val inter = maxOf(0f, x2 - x1) * maxOf(0f, y2 - y1)
            val aa = maxOf(0f, a[2] - a[0]) * maxOf(0f, a[3] - a[1])
            val bb = maxOf(0f, b[2] - b[0]) * maxOf(0f, b[3] - b[1])
            val union = aa + bb - inter
            return if (union > 0f) inter / union.toDouble() else 0.0
        }
        fun logEq(k: Int, threshold: Float,
                  a: List<List<Detection>>, b: List<List<Detection>>) {
            var an = 0; var bn = 0; var matched = 0
            var iouSum = 0.0; var confSum = 0.0; var equalLanes = 0
            for (lane in 0 until k) {
                val left = a[lane].filter { it.confidence >= threshold }
                val right = b[lane].filter { it.confidence >= threshold }
                an += left.size; bn += right.size
                if (left.map { it.classId }.toSet() == right.map { it.classId }.toSet()) equalLanes++
                val used = BooleanArray(right.size)
                for (reference in left.sortedByDescending { it.confidence }) {
                    var best = -1; var bestIou = -1.0
                    for (i in right.indices) {
                        if (used[i] || right[i].classId != reference.classId) continue
                        val iou = overlap(reference.xyxy, right[i].xyxy)
                        if (iou > bestIou) { best = i; bestIou = iou }
                    }
                    if (best >= 0 && bestIou >= 0.5) {
                        used[best] = true; matched++; iouSum += bestIou
                        confSum += kotlin.math.abs(reference.confidence - right[best].confidence)
                    }
                }
            }
            logger.row("exp23_equivalence", listOf(k, threshold, an, bn, matched,
                "%.6f".format(if (matched > 0) iouSum / matched else 0.0),
                "%.8f".format(if (matched > 0) confSum / matched else 0.0),
                equalLanes, an - matched, bn - matched))
        }

        try {
            for ((k, cells) in cellSets) {
                if (!running) break
                val asset = requireNotNull(assets[k])
                onStatus("EXP2.3 loading five-output GPU B=$k")
                val loadStart = now()
                val head5 = allCoco.createCoco5HeadDetector(asset, k)
                val loadMs = ms(loadStart)
                logger.row("exp23_model_load", listOf(
                    k, asset, "%.3f".format(loadMs), head5.backendSummary,
                    k * 84 * 8400 * 4, k * 9 * 8400 * 4))
                try {
                    val prepared = source.prepareExp21Rgb(frames, cells)
                    val probe = source.formExp21NativeTensor(prepared)
                    val aProbe = allCoco.detectTensorBatchOptimizedCoco5(probe.batch)
                    val bProbe = head5.detectTensorBatchOptimized(probe.batch)
                    logEq(k, 0.01f, aProbe, bProbe)
                    logEq(k, selectConf, aProbe, bProbe)
                    logger.jsonl("exp23_dets", JSONObject().apply {
                        put("k", k)
                        put("A_all_coco_decoder5", JSONArray(aProbe.map { lane ->
                            JSONArray(lane.map { detJson(it) }) }))
                        put("B_head5_model", JSONArray(bProbe.map { lane ->
                            JSONArray(lane.map { detJson(it) }) }))
                    })

                    val totalReps = warmups + repetitions
                    for (rep in 0 until totalReps) {
                        if (!running) break
                        val paths = if (rep % 2 == 0)
                            listOf("A_all_coco_decoder5", "B_head5_model")
                        else listOf("B_head5_model", "A_all_coco_decoder5")
                        for (path in paths) {
                            val formed = source.formExp21NativeTensor(prepared)
                            val active = if (path == "A_all_coco_decoder5") allCoco else head5
                            val inferStart = now()
                            val detections = if (path == "A_all_coco_decoder5")
                                allCoco.detectTensorBatchOptimizedCoco5(formed.batch)
                            else head5.detectTensorBatchOptimized(formed.batch)
                            val inferMs = ms(inferStart)
                            val floor = detections.flatten()
                            val selected = floor.filter { it.confidence >= selectConf }
                            val h = health.sample()
                            val channels = if (path == "A_all_coco_decoder5") 84 else 9
                            logger.row("exp23", listOf(
                                if (rep < warmups) "warmup" else "measure",
                                if (rep < warmups) rep else rep - warmups,
                                path, k, channels, k * channels * 8400 * 4,
                                "%.3f".format(formed.profile.totalMs),
                                "%.3f".format(active.lastRunMs),
                                "%.3f".format(active.lastDecodeMs),
                                "%.3f".format(inferMs),
                                "%.3f".format(formed.profile.totalMs + inferMs),
                                active.lastPreNmsCandidates, active.lastTopKCandidates,
                                floor.size, selected.size, "%.5f".format(sumConf(selected)),
                                h.batteryTemperatureC, h.thermalStatus, h.totalPssKb))
                        }
                        onStatus("EXP2.3 K=$k ${rep + 1}/$totalReps")
                    }
                } finally {
                    head5.close()
                }
            }
        } finally {
            source.shutdown()
        }
        File(logger.dir, "exp23_capture.json").writeText(JSONObject()
            .put("capture_ms", captureMs).put("frames", frames.size)
            .put("excluded_from_exp23_latency", true).toString(2))
        logger.flush()
        onStatus("EXP2.3 done")
    }

    /** EXP3 | Fully integrated optimized pipeline vs the original EXP1-A baseline.
     *
     * A: RayNeo AWB+CCM -> ARGB/Bitmap -> All-COCO GPU -> original decoder/NMS.
     * B: original gain+sRGB -> native RGB-to-tensor -> five-output GPU -> EXP2.2 decoder/NMS.
     * Both start from the same immutable RAW burst and include sum+demosaic on every call. */
    fun runExp3IntegratedVsExp1A(
        onStatus: (String) -> Unit, warmups: Int = 5, repetitions: Int = 20
    ) {
        val allCoco = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("EXP3 requires TfliteYoloDetector")
        val targetIds = com.example.activeperception.acquire.TfliteYoloDetector.COCO5_CLASS_IDS.toSet()
        writeManifest("exp3_integrated_vs_exp1a", isGtReference = false,
            captureWidth = raw.captureWidth, captureHeight = raw.captureHeight,
            methodParams = JSONObject()
                .put("title", "EXP3 | Integrated optimization vs EXP1-A baseline")
                .put("baseline", "AWB+CCM, Bitmap, All-COCO, original decode/NMS")
                .put("optimized", "gain+sRGB, native direct tensor, head5, optimized decode/NMS")
                .put("shared_immutable_raw", true)
                .put("burst_window_both", "CENTERED")
                .put("capture_excluded", true)
                .put("sum_and_demosaic_included_each_repetition", true)
                .put("warmups", warmups).put("repetitions", repetitions))
        logger.csv("exp3", listOf(
            "phase", "rep", "path", "k", "color_pipeline", "output_classes",
            "raw_rgb_prepare_ms", "representation_ms", "formation_total_ms",
            "yolo_preprocess_ms", "gpu_run_ms", "decode_ms", "infer_total_ms",
            "detection_ready_ms", "selected_bitmap_ms", "overlay_ms", "display_ready_ms",
            "n_det_floor", "n_target_select", "sum_conf_target", "selected_lane",
            "battery_temp_c", "thermal_status", "pss_kb"))
        logger.csv("exp3_model_load", listOf("k", "asset", "load_ms", "backend"))

        running = true
        onStatus("EXP3 capture — shared immutable RAW burst")
        val captureStart = now()
        val frames = raw.capture(grid.fastestExposureUs, grid.baseGain, grid.maxBurst)
        val captureMs = ms(captureStart)
        if (frames.isEmpty()) { logger.flush(); return }
        frames.forEachIndexed { i, frame -> logger.saveRaw("exp3_input_$i", frame.bayer) }
        val baselineSource = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.RAYNEO_AWB_CCM,
            burstWindow = BurstWindow.CENTERED)
        val optimizedSource = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB,
            burstWindow = BurstWindow.CENTERED)
        val cellSets = linkedMapOf(
            1 to intArrayOf(grid.cell(0, 0)),
            grid.nGain to IntArray(grid.nGain) { grid.cell(it, 0) },
            grid.nGain * grid.nShutter to IntArray(grid.nGain * grid.nShutter) { it })
        val assets = mapOf(
            1 to "yolov8n_640_coco5_fp16.tflite",
            3 to "yolov8n_640_b3_coco5_fp16.tflite",
            9 to "yolov8n_640_b9_coco5_fp16.tflite")

        try {
            for ((k, cells) in cellSets) {
                if (!running) break
                val asset = requireNotNull(assets[k])
                onStatus("EXP3 loading optimized head B=$k")
                val loadStart = now()
                val head5 = allCoco.createCoco5HeadDetector(asset, k)
                logger.row("exp3_model_load", listOf(
                    k, asset, "%.3f".format(ms(loadStart)), head5.backendSummary))
                try {
                    val totalReps = warmups + repetitions
                    for (rep in 0 until totalReps) {
                        if (!running) break
                        val paths = if (rep % 2 == 0)
                            listOf("A_EXP1_A_baseline", "B_integrated_optimized")
                        else listOf("B_integrated_optimized", "A_EXP1_A_baseline")
                        for (path in paths) {
                            var rawRgbMs: Double
                            var representationMs: Double
                            val formationMs: Double
                            val detections: List<List<Detection>>
                            val inferMs: Double
                            val active: com.example.activeperception.acquire.TfliteYoloDetector
                            var selectedBitmapMs = 0.0
                            var overlayMs: Double
                            val selectedLane: Int
                            var displayBitmap: Bitmap? = null

                            val totalStart = now()
                            if (path == "A_EXP1_A_baseline") {
                                val images = baselineSource.formAllCells(frames, cells)
                                val profile = requireNotNull(baselineSource.lastProfile)
                                rawRgbMs = profile.rowWallMs
                                representationMs = profile.packWallMs + profile.bitmapMs
                                formationMs = profile.totalMs
                                active = allCoco
                                val inferStart = now()
                                detections = allCoco.detectBatch(images)
                                inferMs = ms(inferStart)
                                selectedLane = detections.indices.maxByOrNull { lane ->
                                    sumConf(detections[lane].filter {
                                        it.classId in targetIds && it.confidence >= selectConf })
                                } ?: 0
                                displayBitmap = images[selectedLane]
                                val overlayStart = now()
                                val overlay = drawDetectionOverlay(displayBitmap,
                                    detections[selectedLane].filter { it.confidence >= selectConf })
                                overlayMs = ms(overlayStart)
                                overlay.recycle()
                                images.forEach { if (!it.isRecycled) it.recycle() }
                            } else {
                                val prepared = optimizedSource.prepareExp21Rgb(frames, cells)
                                rawRgbMs = prepared.prepareMs
                                val formed = optimizedSource.formExp21NativeTensor(prepared)
                                representationMs = formed.profile.totalMs
                                formationMs = prepared.prepareMs + formed.profile.totalMs
                                active = head5
                                val inferStart = now()
                                detections = head5.detectTensorBatchOptimized(formed.batch)
                                inferMs = ms(inferStart)
                                selectedLane = detections.indices.maxByOrNull { lane ->
                                    sumConf(detections[lane].filter { it.confidence >= selectConf })
                                } ?: 0
                                val displayPrepared = prepared.copy(
                                    cells = intArrayOf(prepared.cells[selectedLane]))
                                val bitmapStart = now()
                                val display = optimizedSource.formExp21Bitmaps(displayPrepared)
                                selectedBitmapMs = ms(bitmapStart)
                                displayBitmap = display.images[0]
                                val overlayStart = now()
                                val overlay = drawDetectionOverlay(displayBitmap,
                                    detections[selectedLane].filter { it.confidence >= selectConf })
                                overlayMs = ms(overlayStart)
                                overlay.recycle()
                                display.images.forEach { if (!it.isRecycled) it.recycle() }
                            }
                            val detectionReadyMs = formationMs + inferMs
                            val displayReadyMs = detectionReadyMs + selectedBitmapMs + overlayMs
                            val flat = detections.flatten()
                            val target = flat.filter {
                                it.classId in targetIds && it.confidence >= selectConf }
                            val h = health.sample()
                            logger.row("exp3", listOf(
                                if (rep < warmups) "warmup" else "measure",
                                if (rep < warmups) rep else rep - warmups,
                                path, k,
                                if (path == "A_EXP1_A_baseline") "AWB_CCM" else "GAIN_SRGB",
                                if (path == "A_EXP1_A_baseline") 80 else 5,
                                "%.3f".format(rawRgbMs), "%.3f".format(representationMs),
                                "%.3f".format(formationMs),
                                "%.3f".format(active.lastPreprocessMs),
                                "%.3f".format(active.lastRunMs),
                                "%.3f".format(active.lastDecodeMs),
                                "%.3f".format(inferMs), "%.3f".format(detectionReadyMs),
                                "%.3f".format(selectedBitmapMs), "%.3f".format(overlayMs),
                                "%.3f".format(displayReadyMs), flat.size, target.size,
                                "%.5f".format(sumConf(target)), selectedLane,
                                h.batteryTemperatureC, h.thermalStatus, h.totalPssKb))
                            if (rep == warmups && k == 1) {
                                logger.jsonl("exp3_dets", JSONObject().apply {
                                    put("path", path); put("k", k)
                                    put("detections", JSONArray(detections.map { lane ->
                                        JSONArray(lane.map { detJson(it) }) }))
                                })
                            }
                        }
                        onStatus("EXP3 K=$k ${rep + 1}/$totalReps")
                    }
                } finally {
                    head5.close()
                }
            }
        } finally {
            baselineSource.shutdown(); optimizedSource.shutdown()
        }
        File(logger.dir, "exp3_capture.json").writeText(JSONObject()
            .put("capture_ms", captureMs).put("frames", frames.size)
            .put("excluded_from_exp3_latency", true).toString(2))
        logger.flush()
        onStatus("EXP3 done")
    }

    /** EXP4 | Real P-period controller loop with overlapped, metadata-confirmed Camera2
     * actuation. Unlike EXP3, capture and physical exposure transitions are included.
     *
     * Probe: K=9 at base ISO / fastest exposure. The selected shutter row is requested as
     * soon as inference chooses it. Off-probe: K=3 at that physical exposure. While the
     * current pixels are processed, the next single capture (or return-to-probe burst) is
     * already running on the camera executor. */
    fun runExp4PipelinedPeriods(
        onStatus: (String) -> Unit,
        periods: IntArray = intArrayOf(5),
        cyclesPerCondition: Int = 3
    ) {
        val allCoco = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("EXP4 requires TfliteYoloDetector")
        val targetIds = com.example.activeperception.acquire.TfliteYoloDetector.COCO5_CLASS_IDS.toSet()
        writeManifest("exp4_pipelined_periods", isGtReference = false,
            captureWidth = raw.captureWidth, captureHeight = raw.captureHeight,
            methodParams = JSONObject()
                .put("title", "EXP4 | Pipelined physical sensor loop")
                .put("periods", JSONArray(periods.toTypedArray()))
                .put("cycles_per_condition", cyclesPerCondition)
                .put("baseline", "AWB+CCM, Bitmap, All-COCO, original decode/NMS")
                .put("optimized", "gain+sRGB, native tensor, head5, optimized decode/NMS")
                .put("capture_included", true)
                .put("metadata_first_acceptance", true)
                .put("fixed_guard_wait", false)
                .put("capture_processing_overlap", true))
        logger.csv("exp4", listOf(
            "path", "period", "step", "cycle", "phase", "k",
            "requested_exp_us", "applied_exp_us", "applied_iso", "apply_delay_frames",
            "capture_request_to_applied_ms", "capture_wall_ms", "capture_wait_ms",
            "capture_hidden_ms", "formation_ms", "gpu_ms", "decode_ms", "infer_ms",
            "detection_ready_step_ms", "selected_bitmap_ms", "overlay_ms",
            "display_ready_step_ms", "result_interval_ms", "next_request_phase",
            "next_request_queued_after_detection_us", "chosen_cell", "n_target", "sum_conf_target",
            "battery_temp_c", "thermal_status", "pss_kb"))

        data class CapturePacket(
            val requestedExpUs: Int,
            val requestedIso: Int,
            val queuedNs: Long,
            val startedNs: Long,
            val startedSensorClockNs: Long,
            val endedNs: Long,
            val frames: List<RawFrame>,
            val meta: List<RawSensorCapturer.RawMeta>
        )

        val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
        fun submitCapture(exposureUs: Int, nBurst: Int): Future<CapturePacket> {
            val queued = now()
            return cameraExecutor.submit<CapturePacket> {
                val started = now()
                val startedSensorClock = SystemClock.elapsedRealtimeNanos()
                val frames = raw.captureMetadataFirst(exposureUs, grid.baseGain, nBurst)
                val ended = now()
                CapturePacket(exposureUs, grid.baseGain, queued, started, startedSensorClock, ended,
                    frames, raw.lastMeta.map { it.copy(
                        blackLevels = it.blackLevels.copyOf(),
                        whiteBalance = it.whiteBalance.copyOf(),
                        cameraToSrgb = it.cameraToSrgb.copyOf()) })
            }
        }

        val baselineSource = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.RAYNEO_AWB_CCM,
            burstWindow = BurstWindow.CENTERED)
        val optimizedSource = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB,
            burstWindow = BurstWindow.CENTERED)
        var head3: com.example.activeperception.acquire.TfliteYoloDetector? = null
        var head9: com.example.activeperception.acquire.TfliteYoloDetector? = null
        running = true
        try {
            onStatus("EXP4 loading and warming B=3/9")
            head3 = allCoco.createCoco5HeadDetector("yolov8n_640_b3_coco5_fp16.tflite", 3)
            head9 = allCoco.createCoco5HeadDetector("yolov8n_640_b9_coco5_fp16.tflite", 9)
            allCoco.warmUpAllBatches()
            // Alternate arm order by period to reduce monotonic thermal-order bias.
            for ((periodIndex, period) in periods.withIndex()) {
                val paths = if (periodIndex % 2 == 0)
                    listOf("A_EXP1_A_baseline", "B_integrated_optimized")
                else listOf("B_integrated_optimized", "A_EXP1_A_baseline")
                for (path in paths) {
                    if (!running) break
                    val totalSteps = period * cyclesPerCondition
                    var anchor = grid.cell(grid.nGain - 1, 0)
                    var current: Future<CapturePacket> = submitCapture(
                        grid.fastestExposureUs, grid.maxBurst)
                    var previousResultNs = -1L
                    onStatus("EXP4 P=$period $path · $totalSteps steps")
                    for (step in 0 until totalSteps) {
                        if (!running) break
                        val stepStart = now()
                        val isProbe = step % period == 0
                        val cells = if (isProbe) {
                            IntArray(grid.nGain * grid.nShutter) { it }
                        } else {
                            val sj = grid.indices(anchor).second
                            IntArray(grid.nGain) { gi -> grid.cell(gi, sj) }
                        }
                        val waitStart = now()
                        val packet = current.get()
                        val captureWaitMs = ms(waitStart)
                        val captureWallMs = (packet.endedNs - packet.startedNs) / 1e6
                        val captureHiddenMs = (captureWallMs - captureWaitMs).coerceAtLeast(0.0)
                        val meta = packet.meta.firstOrNull()
                        val requestToAppliedMs = meta?.timestamp?.let {
                            (it - packet.startedSensorClockNs).coerceAtLeast(0L) / 1e6
                        } ?: Double.NaN

                        // For every off-probe frame the next physical state is already known.
                        // Queue it before formation/inference, including the single→burst edge.
                        var next: Future<CapturePacket>? = null
                        var nextPhase = "none"
                        var nextQueuedAfterDetectionUs = Double.NaN
                        if (!isProbe && step + 1 < totalSteps) {
                            val nextIsProbe = (step + 1) % period == 0
                            val nextExp = if (nextIsProbe) grid.fastestExposureUs
                                else grid.exposuresUs[grid.indices(anchor).second]
                            val n = if (nextIsProbe) grid.maxBurst else 1
                            next = submitCapture(nextExp, n)
                            nextPhase = if (nextIsProbe) "probe" else "single"
                        }

                        val formationStart = now()
                        val detections: List<List<Detection>>
                        val formationMs: Double
                        val active: com.example.activeperception.acquire.TfliteYoloDetector
                        var displayBitmap: Bitmap? = null
                        var selectedBitmapMs = 0.0
                        var optimizedPrepared: Exp21PreparedRgb? = null
                        var selectedLane = 0
                        if (path == "A_EXP1_A_baseline") {
                            val images = baselineSource.formAllCells(packet.frames, cells)
                            formationMs = ms(formationStart)
                            active = allCoco
                            detections = allCoco.detectBatch(images)
                            selectedLane = detections.indices.maxByOrNull { lane ->
                                sumConf(detections[lane].filter {
                                    it.classId in targetIds && it.confidence >= selectConf })
                            } ?: 0
                            anchor = cells[selectedLane]
                            displayBitmap = images[selectedLane]
                            // Recycle after overlay below; retain only the selected lane now.
                            images.forEachIndexed { i, bmp ->
                                if (i != selectedLane && !bmp.isRecycled) bmp.recycle()
                            }
                        } else {
                            val prepared = optimizedSource.prepareExp21Rgb(packet.frames, cells)
                            optimizedPrepared = prepared
                            val formed = optimizedSource.formExp21NativeTensor(prepared)
                            formationMs = ms(formationStart)
                            active = if (cells.size == 9) head9!! else head3!!
                            detections = active.detectTensorBatchOptimized(formed.batch)
                            selectedLane = detections.indices.maxByOrNull { lane ->
                                sumConf(detections[lane].filter { it.confidence >= selectConf })
                            } ?: 0
                            anchor = cells[selectedLane]
                        }
                        val detectionReadyNs = now()
                        val inferMs = active.lastPreprocessMs + active.lastRunMs + active.lastDecodeMs

                        // Probe→single cannot be predicted. Queue the selected exposure at the
                        // first instruction after selection, before display/overlay/logging.
                        if (isProbe && step + 1 < totalSteps) {
                            val selectedExp = grid.exposuresUs[grid.indices(anchor).second]
                            next = submitCapture(selectedExp, 1)
                            nextPhase = "single"
                            nextQueuedAfterDetectionUs = (now() - detectionReadyNs) / 1e3
                        }

                        if (path == "B_integrated_optimized") {
                            val prepared = requireNotNull(optimizedPrepared)
                            val bitmapStart = now()
                            val one = optimizedSource.formExp21Bitmaps(prepared.copy(
                                cells = intArrayOf(prepared.cells[selectedLane])))
                            selectedBitmapMs = ms(bitmapStart)
                            displayBitmap = one.images[0]
                        }

                        val overlayStart = now()
                        val selectedDets = detections.getOrElse(selectedLane) { emptyList() }
                        val overlay = drawDetectionOverlay(requireNotNull(displayBitmap),
                            selectedDets.filter { it.confidence >= selectConf })
                        val overlayMs = ms(overlayStart)
                        overlay.recycle()
                        displayBitmap.recycle()
                        val resultNs = now()
                        val h = health.sample()
                        val target = selectedDets.filter {
                            it.classId in targetIds && it.confidence >= selectConf
                        }
                        logger.row("exp4", listOf(
                            path, period, step, step / period,
                            if (isProbe) "burst_probe" else "single", cells.size,
                            packet.requestedExpUs, meta?.appliedExpUs ?: -1,
                            meta?.appliedIso ?: -1, meta?.applyDelayFrames ?: -1,
                            "%.3f".format(requestToAppliedMs), "%.3f".format(captureWallMs),
                            "%.3f".format(captureWaitMs), "%.3f".format(captureHiddenMs),
                            "%.3f".format(formationMs), "%.3f".format(active.lastRunMs),
                            "%.3f".format(active.lastDecodeMs), "%.3f".format(inferMs),
                            "%.3f".format((detectionReadyNs - stepStart) / 1e6),
                            "%.3f".format(selectedBitmapMs), "%.3f".format(overlayMs),
                            "%.3f".format((resultNs - stepStart) / 1e6),
                            if (previousResultNs < 0) "" else
                                "%.3f".format((resultNs - previousResultNs) / 1e6),
                            nextPhase,
                            if (nextQueuedAfterDetectionUs.isNaN()) "" else
                                "%.3f".format(nextQueuedAfterDetectionUs),
                            anchor, target.size, "%.5f".format(sumConf(target)),
                            h.batteryTemperatureC, h.thermalStatus, h.totalPssKb))
                        previousResultNs = resultNs
                        if (step + 1 < totalSteps) current = requireNotNull(next)
                        onStatus("EXP4 P=$period ${if (path.startsWith("A")) "A" else "B"} " +
                            "${step + 1}/$totalSteps ${if (isProbe) "burst" else "single"}")
                    }
                }
            }
        } finally {
            running = false
            cameraExecutor.shutdownNow()
            baselineSource.shutdown(); optimizedSource.shutdown()
            runCatching { head3?.close() }; runCatching { head9?.close() }
            logger.flush()
        }
        onStatus("EXP4 done")
    }

    /** EXP5.1 | Camera-only comparison of the current 12+N prequeue against two ways of
     * removing that fixed request window. Formation, inference, display, and file images are
     * deliberately absent so the measured wall time belongs to Camera2 + RAW decode only. */
    fun runExp51CaptureGuardComparison(
        onStatus: (String) -> Unit,
        repeats: Int = 5,
        strategyFilter: String? = null
    ) {
        val exposureSequence = intArrayOf(32_000, 64_000, 128_000, 64_000, 32_000, 128_000)
        val allStrategies = listOf("A_current_12plusN", "B_no_guard_N", "C_adaptive")
        val strategies = strategyFilter?.let { filter ->
            allStrategies.filter { it.startsWith(filter) }
        } ?: allStrategies
        require(strategies.isNotEmpty()) { "Unknown EXP5.1 strategy filter: $strategyFilter" }
        writeManifest("exp5_1_capture_guard", isGtReference = false,
            captureWidth = raw.captureWidth, captureHeight = raw.captureHeight,
            methodParams = JSONObject()
                .put("title", "EXP5.1 | RAW request guard comparison")
                .put("camera_only", true)
                .put("formation_inference_display", false)
                .put("strategies", JSONArray(strategies))
                .put("exposure_sequence_us", JSONArray(exposureSequence.toTypedArray()))
                .put("n_burst", JSONArray(arrayOf(1, 4)))
                .put("repeats", repeats))
        logger.csv("exp51", listOf(
            "strategy", "n_burst", "rep", "seq_idx", "transition",
            "exposure_req_us", "iso_req", "success", "wall_ms",
            "request_to_first_applied_ms", "applied_exp_first_us", "applied_exp_last_us",
            "applied_iso_first", "apply_delay_frames", "returned_frames",
            "all_metadata_match", "sensor_span_ms", "settling_meta_count", "error",
            "battery_temp_c", "thermal_status", "pss_kb"))
        running = true
        try {
            for (nBurst in intArrayOf(1, 4)) {
                for (strategy in strategies) {
                    var previousExp = -1
                    for (rep in 0 until repeats) {
                        for ((seqIdx, expUs) in exposureSequence.withIndex()) {
                            if (!running) break
                            val sensorClockStart = SystemClock.elapsedRealtimeNanos()
                            val wallStart = now()
                            var frames: List<RawFrame> = emptyList()
                            var error = ""
                            try {
                                frames = when (strategy) {
                                    "A_current_12plusN" ->
                                        raw.captureMetadataFirst(expUs, grid.baseGain, nBurst)
                                    "B_no_guard_N" ->
                                        raw.captureNoGuard(expUs, grid.baseGain, nBurst)
                                    else -> raw.captureAdaptive(expUs, grid.baseGain, nBurst)
                                }
                            } catch (t: Throwable) {
                                android.util.Log.e("EXP51", "$strategy N=$nBurst exp=$expUs failed", t)
                                error = (t.message ?: t.javaClass.simpleName)
                                    .replace(',', ';').replace('\n', ' ')
                            }
                            val wallMs = ms(wallStart)
                            val metas = raw.lastMeta
                            val first = metas.firstOrNull()
                            val last = metas.lastOrNull()
                            val requestToApplied = first?.timestamp?.let {
                                (it - sensorClockStart).coerceAtLeast(0L) / 1e6
                            } ?: Double.NaN
                            val allMatch = frames.size == nBurst && metas.size == nBurst &&
                                metas.all {
                                    kotlin.math.abs(it.appliedExpUs - expUs) <= 750L &&
                                        it.appliedIso == grid.baseGain
                                }
                            val sensorSpan = if (first != null && last != null)
                                (last.timestamp - first.timestamp).coerceAtLeast(0L) / 1e6
                            else Double.NaN
                            val h = health.sample()
                            logger.row("exp51", listOf(
                                strategy, nBurst, rep, seqIdx,
                                if (previousExp < 0) "initial" else "${previousExp}_to_$expUs",
                                expUs, grid.baseGain, if (error.isEmpty()) 1 else 0,
                                "%.3f".format(wallMs),
                                if (requestToApplied.isNaN()) "" else "%.3f".format(requestToApplied),
                                first?.appliedExpUs ?: -1, last?.appliedExpUs ?: -1,
                                first?.appliedIso ?: -1, first?.applyDelayFrames ?: -1,
                                frames.size, if (allMatch) 1 else 0,
                                if (sensorSpan.isNaN()) "" else "%.3f".format(sensorSpan),
                                raw.lastSettlingMeta.size, error,
                                h.batteryTemperatureC, h.thermalStatus, h.totalPssKb))
                            previousExp = expUs
                            onStatus("EXP5.1 ${strategy.substring(0, 1)} N=$nBurst " +
                                "${rep * exposureSequence.size + seqIdx + 1}/${repeats * exposureSequence.size}")
                        }
                    }
                }
            }
        } finally {
            running = false
            logger.flush()
        }
        onStatus("EXP5.1 done")
    }

    /** EXP5.1.1 | Fine-grained exact-N capture timing and native RAW decode comparison.
     * Run each [path] in a fresh process/camera session to avoid cross-arm HAL state. */
    fun runExp511NoGuardDecode(
        onStatus: (String) -> Unit,
        path: String,
        repeats: Int = 5
    ) {
        require(path == "B_kotlin" || path == "D_native_neon" || path == "E_native_preview")
        val exposureSequence = intArrayOf(32_000, 64_000, 128_000, 64_000, 32_000, 128_000)
        writeManifest("exp5_1_1_${path.lowercase()}", isGtReference = false,
            captureWidth = raw.captureWidth, captureHeight = raw.captureHeight,
            methodParams = JSONObject()
                .put("title", "EXP5.1.1 | exact-N RAW decode optimization")
                .put("path", path)
                .put("camera_only", true)
                .put("fixed_guard", false)
                .put("exposure_sequence_us", JSONArray(exposureSequence.toTypedArray()))
                .put("n_burst", JSONArray(arrayOf(1, 4)))
                .put("repeats", repeats))
        logger.csv("exp511", listOf(
            "path", "n_burst", "rep", "seq_idx", "exposure_req_us", "success",
            "wall_ms", "first_result_ms", "first_image_ms", "first_matched_ms",
            "decode_wall_ms", "decode_cpu_sum_ms", "cleanup_ms", "profile_total_ms",
            "request_to_applied_ms", "sensor_span_ms", "returned_frames",
            "all_metadata_match", "native_mismatch_count", "sample_checksum", "error",
            "battery_temp_c", "thermal_status", "pss_kb"))
        fun fmt(value: Double): String = if (value.isNaN()) "" else "%.3f".format(value)
        running = true
        try {
            for (nBurst in intArrayOf(1, 4)) {
                // One unmeasured warm-up per capture shape. The native warm-up also performs
                // a full per-pixel equivalence check against the Kotlin reference decoder.
                if (path != "B_kotlin") raw.armNativeDecodeValidation()
                when (path) {
                    "D_native_neon" -> raw.captureNoGuardNative(32_000, grid.baseGain, nBurst)
                    "E_native_preview" -> raw.captureNoGuardNativePreview(32_000, grid.baseGain, nBurst)
                    else -> raw.captureNoGuard(32_000, grid.baseGain, nBurst)
                }
                if (path != "B_kotlin") check(raw.lastNativeDecodeMismatchCount == 0) {
                    "Native RAW decode mismatch count=${raw.lastNativeDecodeMismatchCount}"
                }

                for (rep in 0 until repeats) {
                    for ((seqIdx, expUs) in exposureSequence.withIndex()) {
                        if (!running) break
                        val sensorStart = SystemClock.elapsedRealtimeNanos()
                        val wallStart = now()
                        var frames: List<RawFrame> = emptyList()
                        var error = ""
                        try {
                            frames = when (path) {
                                "D_native_neon" -> raw.captureNoGuardNative(expUs, grid.baseGain, nBurst)
                                "E_native_preview" -> raw.captureNoGuardNativePreview(expUs, grid.baseGain, nBurst)
                                else -> raw.captureNoGuard(expUs, grid.baseGain, nBurst)
                            }
                        } catch (t: Throwable) {
                            android.util.Log.e("EXP511", "$path N=$nBurst exp=$expUs failed", t)
                            error = (t.message ?: t.javaClass.simpleName)
                                .replace(',', ';').replace('\n', ' ')
                        }
                        val wallMs = ms(wallStart)
                        val metas = raw.lastMeta
                        val first = metas.firstOrNull(); val last = metas.lastOrNull()
                        val requestToApplied = first?.timestamp?.let {
                            (it - sensorStart).coerceAtLeast(0L) / 1e6
                        } ?: Double.NaN
                        val sensorSpan = if (first != null && last != null)
                            (last.timestamp - first.timestamp).coerceAtLeast(0L) / 1e6
                        else Double.NaN
                        val allMatch = frames.size == nBurst && metas.size == nBurst &&
                            metas.all { kotlin.math.abs(it.appliedExpUs - expUs) <= 750L &&
                                it.appliedIso == grid.baseGain }
                        var checksum = 0L
                        for (frame in frames) {
                            var i = 0
                            while (i < frame.bayer.size) {
                                checksum = (checksum * 1_000_003L + frame.bayer[i]) and 0x7fff_ffffL
                                i += 4096
                            }
                        }
                        val profile = raw.lastCaptureProfile
                        val h = health.sample()
                        logger.row("exp511", listOf(
                            path, nBurst, rep, seqIdx, expUs,
                            if (error.isEmpty()) 1 else 0, "%.3f".format(wallMs),
                            profile?.let { fmt(it.firstResultMs) } ?: "",
                            profile?.let { fmt(it.firstImageMs) } ?: "",
                            profile?.let { fmt(it.firstMatchedMs) } ?: "",
                            profile?.let { fmt(it.decodeWallMs) } ?: "",
                            profile?.let { fmt(it.decodeCpuSumMs) } ?: "",
                            profile?.let { fmt(it.cleanupMs) } ?: "",
                            profile?.let { fmt(it.totalMs) } ?: "",
                            fmt(requestToApplied), fmt(sensorSpan), frames.size,
                            if (allMatch) 1 else 0,
                            if (path != "B_kotlin") raw.lastNativeDecodeMismatchCount else "",
                            checksum, error, h.batteryTemperatureC, h.thermalStatus, h.totalPssKb))
                        onStatus("EXP5.1.1 ${if (path.startsWith("B")) "B" else "D"} " +
                            "N=$nBurst ${rep * exposureSequence.size + seqIdx + 1}/" +
                            "${repeats * exposureSequence.size}")
                    }
                }
            }
        } finally {
            running = false
            logger.flush()
        }
        onStatus("EXP5.1.1 $path done")
    }

    /** EXP5.2 | Compare the optimized exact-N on-demand path with a bounded persistent
     * Camera2 listener/repeating stream and a six-frame metadata-confirmed RAW ring. */
    fun runExp52CaptureMode(
        onStatus: (String) -> Unit,
        path: String,
        repeats: Int = 5
    ) {
        require(path == "A_on_demand" || path == "B_continuous_ring")
        val exposureSequence = intArrayOf(32_000, 64_000, 128_000, 64_000, 32_000, 128_000)
        writeManifest("exp5_2_${path.lowercase()}", isGtReference = false,
            captureWidth = raw.captureWidth, captureHeight = raw.captureHeight,
            methodParams = JSONObject()
                .put("title", "EXP5.2 | on-demand vs bounded continuous RAW")
                .put("path", path)
                .put("camera_only", true)
                .put("ring_capacity", 6)
                .put("native_decode", true)
                .put("metadata_match_before_decode", true)
                .put("exposure_sequence_us", JSONArray(exposureSequence.toTypedArray()))
                .put("n_burst", JSONArray(arrayOf(1, 4)))
                .put("repeats", repeats))
        logger.csv("exp52", listOf(
            "path", "n_burst", "rep", "seq_idx", "exposure_req_us", "success",
            "wall_ms", "first_result_ms", "first_matched_ms", "ready_ms",
            "decode_cpu_sum_ms", "stale_frames_dropped", "decoded_frames",
            "returned_frames", "all_metadata_match", "sensor_span_ms",
            "sample_checksum", "error", "battery_temp_c", "thermal_status", "pss_kb"))
        fun fmt(value: Double): String = if (value.isNaN()) "" else "%.3f".format(value)
        running = true
        try {
            if (path == "B_continuous_ring") raw.startContinuousCapture()
            for (nBurst in intArrayOf(1, 4)) {
                // Unmeasured warm-up ensures both paths begin after request/listener setup.
                if (path == "B_continuous_ring")
                    raw.captureContinuous(48_000, grid.baseGain, nBurst)
                else raw.captureExp511Best(48_000, grid.baseGain, nBurst)
                for (rep in 0 until repeats) {
                    for ((seqIdx, expUs) in exposureSequence.withIndex()) {
                        if (!running) break
                        val wallStart = now()
                        var frames: List<RawFrame> = emptyList()
                        var error = ""
                        try {
                            frames = if (path == "B_continuous_ring")
                                raw.captureContinuous(expUs, grid.baseGain, nBurst)
                            else raw.captureExp511Best(expUs, grid.baseGain, nBurst)
                        } catch (t: Throwable) {
                            android.util.Log.e("EXP52", "$path N=$nBurst exp=$expUs failed", t)
                            error = (t.message ?: t.javaClass.simpleName)
                                .replace(',', ';').replace('\n', ' ')
                        }
                        val wallMs = ms(wallStart)
                        val metas = raw.lastMeta
                        val first = metas.firstOrNull(); val last = metas.lastOrNull()
                        val sensorSpan = if (first != null && last != null)
                            (last.timestamp - first.timestamp).coerceAtLeast(0L) / 1e6
                        else Double.NaN
                        val allMatch = frames.size == nBurst && metas.size == nBurst &&
                            metas.all { kotlin.math.abs(it.appliedExpUs - expUs) <= 750L &&
                                it.appliedIso == grid.baseGain }
                        var checksum = 0L
                        for (frame in frames) {
                            var i = 0
                            while (i < frame.bayer.size) {
                                checksum = (checksum * 1_000_003L + frame.bayer[i]) and 0x7fff_ffffL
                                i += 4096
                            }
                        }
                        val cp = raw.lastCaptureProfile
                        val sp = raw.lastContinuousProfile
                        val firstResult = if (path == "B_continuous_ring")
                            sp?.firstResultMs ?: Double.NaN else cp?.firstResultMs ?: Double.NaN
                        val firstMatched = if (path == "B_continuous_ring")
                            sp?.firstMatchedMs ?: Double.NaN else cp?.firstMatchedMs ?: Double.NaN
                        val ready = if (path == "B_continuous_ring")
                            sp?.readyMs ?: Double.NaN else cp?.totalMs ?: Double.NaN
                        val decodeCpu = if (path == "B_continuous_ring")
                            sp?.decodeCpuSumMs ?: Double.NaN else cp?.decodeCpuSumMs ?: Double.NaN
                        val h = health.sample()
                        logger.row("exp52", listOf(
                            path, nBurst, rep, seqIdx, expUs,
                            if (error.isEmpty()) 1 else 0, "%.3f".format(wallMs),
                            fmt(firstResult), fmt(firstMatched), fmt(ready), fmt(decodeCpu),
                            if (path == "B_continuous_ring") sp?.staleFramesDropped ?: 0 else 0,
                            if (path == "B_continuous_ring") sp?.decodedFrames ?: 0 else nBurst,
                            frames.size, if (allMatch) 1 else 0, fmt(sensorSpan), checksum, error,
                            h.batteryTemperatureC, h.thermalStatus, h.totalPssKb))
                        onStatus("EXP5.2 ${if (path.startsWith("A")) "A" else "B"} " +
                            "N=$nBurst ${rep * exposureSequence.size + seqIdx + 1}/" +
                            "${repeats * exposureSequence.size}")
                    }
                }
            }
        } finally {
            if (path == "B_continuous_ring") runCatching { raw.stopContinuousCapture() }
            running = false
            logger.flush()
        }
        onStatus("EXP5.2 $path done")
    }

    /** EXP5.3 | Compare every Camera2-advertised public RAW encoding at its advertised
     * resolution. RAW12 is logged as unsupported instead of being synthesized. */
    fun runExp53RawFormats(
        onStatus: (String) -> Unit,
        formatFilter: Int? = null,
        repeats: Int = 12
    ) {
        val configs = raw.availableRawStreamConfigs()
        writeManifest("exp5_3_raw_formats", isGtReference = false,
            captureWidth = raw.captureWidth, captureHeight = raw.captureHeight,
            methodParams = JSONObject()
                .put("title", "EXP5.3 | RAW format and resolution")
                .put("repeats_per_format_and_n", repeats)
                .put("capture_exposure_us", grid.fastestExposureUs)
                .put("capture_iso", grid.baseGain)
                .put("format_filter", formatFilter ?: "all")
                .put("native_decode", true)
                .put("pixel_sample_stride", 64))
        logger.csv("exp53_capabilities", listOf(
            "format", "format_id", "supported", "width", "height",
            "min_frame_duration_ns", "stall_duration_ns", "estimated_buffer_bytes"))
        val desired = listOf(
            ImageFormat.RAW_SENSOR to "RAW_SENSOR",
            ImageFormat.RAW10 to "RAW10",
            ImageFormat.RAW12 to "RAW12")
        for ((format, name) in desired) {
            val found = configs.filter { it.format == format }
            if (found.isEmpty()) logger.row("exp53_capabilities",
                listOf(name, format, 0, "", "", "", "", ""))
            else found.forEach { c -> logger.row("exp53_capabilities", listOf(
                c.formatName, c.format, 1, c.width, c.height,
                c.minFrameDurationNs, c.stallDurationNs, c.estimatedBufferBytes)) }
        }
        logger.csv("exp53", listOf(
            "format", "format_id", "width", "height", "n_burst", "rep", "success",
            "wall_ms", "sensor_to_image_ms", "first_result_ms", "decode_wall_ms",
            "decode_cpu_sum_ms", "actual_buffer_bytes", "estimated_buffer_bytes",
            "effective_decode_mb_s", "pss_kb", "formation_ms", "inference_ms",
            "candidate_count", "chosen_cell", "n_det", "sum_conf",
            "class_ids", "confidences", "boxes_xyxy",
            "pixel_mean", "pixel_std", "pixel_min", "pixel_max", "pixel_checksum",
            "paired_sample_mae", "paired_sample_rmse", "paired_sample_corr",
            "all_metadata_match", "native_mismatch_count", "error",
            "battery_temp_c", "thermal_status"))

        fun stats(values: IntArray): DoubleArray {
            var sum = 0.0; var sq = 0.0; var min = Int.MAX_VALUE; var max = Int.MIN_VALUE
            var checksum = 0L
            for (i in values.indices step 64) {
                val v = values[i]
                sum += v; sq += v.toDouble() * v
                if (v < min) min = v; if (v > max) max = v
                checksum = (checksum * 1_000_003L + v) and 0x7fff_ffffL
            }
            val count = (values.size + 63) / 64
            val mean = sum / count
            return doubleArrayOf(mean,
                kotlin.math.sqrt((sq / count - mean * mean).coerceAtLeast(0.0)),
                min.toDouble(), max.toDouble(), checksum.toDouble())
        }
        fun sample(values: IntArray): IntArray = IntArray((values.size + 63) / 64) {
            values[minOf(it * 64, values.lastIndex)]
        }
        fun compare(a: IntArray, b: IntArray): DoubleArray {
            val count = minOf(a.size, b.size)
            var abs = 0.0; var sq = 0.0; var sa = 0.0; var sb = 0.0
            for (i in 0 until count) {
                val d = a[i].toDouble() - b[i]
                abs += kotlin.math.abs(d); sq += d * d; sa += a[i]; sb += b[i]
            }
            val ma = sa / count; val mb = sb / count
            var cov = 0.0; var va = 0.0; var vb = 0.0
            for (i in 0 until count) {
                val da = a[i] - ma; val db = b[i] - mb
                cov += da * db; va += da * da; vb += db * db
            }
            val corr = if (va > 0.0 && vb > 0.0) cov / kotlin.math.sqrt(va * vb) else 0.0
            return doubleArrayOf(abs / count, kotlin.math.sqrt(sq / count), corr)
        }
        fun fmt(value: Double): String = if (value.isNaN()) "" else "%.4f".format(value)

        val rawSensorSamples = HashMap<Int, IntArray>()
        val supported = configs.filter {
            (it.format == ImageFormat.RAW_SENSOR || it.format == ImageFormat.RAW10) &&
                it.width == raw.captureWidth && it.height == raw.captureHeight &&
                (formatFilter == null || it.format == formatFilter)
        }.sortedBy { if (it.format == ImageFormat.RAW_SENSOR) 0 else 1 }
        val source = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB,
            burstWindow = BurstWindow.FIRST_N)
        running = true
        try {
            for (config in supported) {
                if (!running) break
                onStatus("EXP5.3 configure ${config.formatName}")
                raw.reconfigureRawStream(config.format, config.width, config.height)
                for (nBurst in intArrayOf(1, 4)) {
                    raw.armNativeDecodeValidation()
                    raw.captureNoGuardNative(grid.fastestExposureUs, grid.baseGain, nBurst)
                    check(raw.lastNativeDecodeMismatchCount == 0) {
                        "${config.formatName} native decode mismatch=" +
                            raw.lastNativeDecodeMismatchCount
                    }
                    for (rep in 0 until repeats) {
                        if (!running) break
                        val wallStart = now()
                        var frames: List<RawFrame> = emptyList()
                        var error = ""
                        try {
                            frames = raw.captureNoGuardNative(
                                grid.fastestExposureUs, grid.baseGain, nBurst)
                        } catch (t: Throwable) {
                            error = (t.message ?: t.javaClass.simpleName)
                                .replace(',', ';').replace('\n', ' ')
                        }
                        val wallMs = ms(wallStart)
                        var formationMs = Double.NaN; var inferenceMs = Double.NaN
                        var detections: List<Detection> = emptyList()
                        var chosenCell = -1
                        var candidateCount = 0
                        if (frames.isNotEmpty()) {
                            val cells = if (nBurst == 1)
                                IntArray(grid.nGain) { grid.cell(it, 0) }
                            else IntArray(grid.nGain * grid.nShutter) { it }
                            candidateCount = cells.size
                            val tf = now()
                            val images = source.formAllCells(frames, cells)
                            formationMs = ms(tf)
                            val ti = now(); val byCell = detector.detectBatch(images)
                            inferenceMs = ms(ti)
                            val scores = DoubleArray(byCell.size) { i ->
                                byCell[i].sumOf {
                                    if (it.confidence >= selectConf) it.confidence.toDouble() else 0.0
                                }
                            }
                            var chosen = 0
                            for (i in 1 until scores.size) if (scores[i] > scores[chosen]) chosen = i
                            chosenCell = cells[chosen]
                            detections = byCell[chosen]
                            images.forEach { it.recycle() }
                        }
                        val frame = frames.lastOrNull()
                        val pixelStats = frame?.let { stats(it.bayer) }
                            ?: doubleArrayOf(Double.NaN, Double.NaN, Double.NaN,
                                Double.NaN, Double.NaN)
                        val key = nBurst * 1000 + rep
                        var paired = doubleArrayOf(Double.NaN, Double.NaN, Double.NaN)
                        if (frame != null) {
                            val sampled = sample(frame.bayer)
                            if (config.format == ImageFormat.RAW_SENSOR) {
                                rawSensorSamples[key] = sampled
                            } else {
                                rawSensorSamples[key]?.let { paired = compare(it, sampled) }
                            }
                        }
                        val profile = raw.lastCaptureProfile
                        val meta = raw.lastMeta.lastOrNull()
                        val actualBytes = meta?.rowStrideBytes?.toLong()?.times(config.height) ?: 0L
                        val bandwidth = if (profile != null && profile.decodeCpuSumMs > 0.0)
                            actualBytes / 1_048_576.0 / (profile.decodeCpuSumMs / 1000.0)
                        else Double.NaN
                        val allMatch = frames.size == nBurst && raw.lastMeta.size == nBurst &&
                            raw.lastMeta.all {
                                kotlin.math.abs(it.appliedExpUs - grid.fastestExposureUs) <= 750L &&
                                    it.appliedIso == grid.baseGain }
                        val kept = detections.filter { it.confidence >= selectConf }
                        val h = health.sample()
                        logger.row("exp53", listOf(
                            config.formatName, config.format, config.width, config.height,
                            nBurst, rep, if (error.isEmpty()) 1 else 0,
                            "%.3f".format(wallMs), profile?.let { fmt(it.firstImageMs) } ?: "",
                            profile?.let { fmt(it.firstResultMs) } ?: "",
                            profile?.let { fmt(it.decodeWallMs) } ?: "",
                            profile?.let { fmt(it.decodeCpuSumMs) } ?: "",
                            actualBytes, config.estimatedBufferBytes, fmt(bandwidth), h.totalPssKb,
                            fmt(formationMs), fmt(inferenceMs), candidateCount, chosenCell, kept.size,
                            fmt(kept.sumOf { it.confidence.toDouble() }),
                            kept.joinToString(";") { it.classId.toString() },
                            kept.joinToString(";") { "%.4f".format(it.confidence) },
                            kept.joinToString("|") { d -> d.xyxy.joinToString(";") { "%.1f".format(it) } },
                            fmt(pixelStats[0]), fmt(pixelStats[1]), pixelStats[2].toInt(),
                            pixelStats[3].toInt(), pixelStats[4].toLong(),
                            fmt(paired[0]), fmt(paired[1]), fmt(paired[2]),
                            if (allMatch) 1 else 0, raw.lastNativeDecodeMismatchCount, error,
                            h.batteryTemperatureC, h.thermalStatus))
                        onStatus("EXP5.3 ${config.formatName} N=$nBurst ${rep + 1}/$repeats")
                    }
                }
            }
        } finally {
            runCatching {
                val sensor = configs.firstOrNull { it.format == ImageFormat.RAW_SENSOR }
                if (sensor != null && raw.streamFormat != ImageFormat.RAW_SENSOR)
                    raw.reconfigureRawStream(sensor.format, sensor.width, sensor.height)
            }
            source.shutdown(); running = false; logger.flush()
        }
        onStatus("EXP5.3 done")
    }

    /** EXP5.4 | CPU contention and optional-work ablation on the best EXP5 capture path.
     * Stage 1 isolates Camera2 + RAW10 native decode. Stage 2 overlaps the next exact-N
     * capture with current K=3/K=9 formation, optional GPU, display bitmap, overlay and I/O. */
    fun runExp54CpuContention(
        onStatus: (String) -> Unit,
        confirmationOnly: Boolean = false,
        cameraN1Repeats: Int = 12,
        cameraN4Repeats: Int = 8,
        measuredCycles: Int = 3
    ) {
        data class Arm(
            val name: String,
            val decodeThreads: Int = 4,
            val formationThreads: Int = 4,
            val gpu: Boolean = true,
            val display: Boolean = false,
            val overlay: Boolean = false,
            val storage: Boolean = false
        )
        data class Packet(
            val startedNs: Long,
            val endedNs: Long,
            val frames: List<RawFrame>,
            val profile: RawSensorCapturer.CaptureProfile?
        )

        val baseArm = Arm("BASE_d4_f4_gpu_on_display_off")
        val bestArm = Arm("BEST_d2_f3_gpu_on_display_off",
            decodeThreads = 2, formationThreads = 3)
        val arms = if (confirmationOnly) listOf(baseArm, bestArm, bestArm, baseArm) else listOf(
            baseArm,
            Arm("DISPLAY_on", display = true),
            Arm("OVERLAY_on", display = true, overlay = true),
            Arm("STORAGE_raw_jpeg_on", display = true, storage = true),
            Arm("DECODE_t1", decodeThreads = 1),
            Arm("DECODE_t2", decodeThreads = 2),
            Arm("FORMATION_t2", formationThreads = 2),
            Arm("FORMATION_t3", formationThreads = 3),
            Arm("GPU_off", gpu = false))
        val configs = raw.availableRawStreamConfigs()
        val raw10 = configs.firstOrNull { it.format == ImageFormat.RAW10 }
            ?: error("EXP5.4 requires RAW10")
        val rawSensor = configs.firstOrNull { it.format == ImageFormat.RAW_SENSOR }
        writeManifest("exp5_4_cpu_contention", isGtReference = false,
            captureWidth = raw10.width, captureHeight = raw10.height,
            methodParams = JSONObject()
                .put("title", "EXP5.4 | CPU contention and optional work")
                .put("raw_format", "RAW10")
                .put("capture", "exact-N native on-demand")
                .put("camera_n1_repeats", cameraN1Repeats)
                .put("camera_n4_repeats", cameraN4Repeats)
                .put("measured_p5_cycles", measuredCycles)
                .put("warmup_p5_cycles", 1)
                .put("confirmation_only", confirmationOnly)
                .put("arms", JSONArray(arms.map { it.name })))
        logger.csv("exp54_camera", listOf(
            "decode_threads", "n_burst", "rep", "wall_ms", "first_result_ms",
            "sensor_to_image_ms", "decode_wall_ms", "decode_cpu_sum_ms",
            "actual_buffer_bytes", "pss_kb", "battery_temp_c", "thermal_status",
            "success", "all_metadata_match", "error"))
        logger.csv("exp54_overlap", listOf(
            "arm", "decode_threads", "formation_threads", "gpu_on", "display_on",
            "overlay_on", "storage_on", "step", "cycle", "phase", "k", "n_burst",
            "capture_wall_ms", "capture_wait_ms", "capture_hidden_ms",
            "first_image_ms", "decode_cpu_sum_ms", "formation_ms", "gpu_ms",
            "yolo_decode_ms", "inference_ms", "detection_ready_ms",
            "selected_bitmap_ms", "overlay_ms", "storage_ms", "post_detection_ms",
            "step_result_ms", "n_det", "sum_conf", "chosen_cell",
            "pss_kb", "battery_temp_c", "thermal_status"))
        fun fmt(value: Double): String = if (value.isNaN()) "" else "%.3f".format(value)
        val yolo = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("EXP5.4 requires TfliteYoloDetector")
        running = true
        try {
            raw.reconfigureRawStream(raw10.format, raw10.width, raw10.height)
            raw.armNativeDecodeValidation()
            raw.captureNoGuardNative(grid.fastestExposureUs, grid.baseGain, 1)
            check(raw.lastNativeDecodeMismatchCount == 0)

            // Stage 1: camera-only. No formation, GPU, Bitmap, overlay, or file output.
            if (!confirmationOnly) {
                for (threads in intArrayOf(1, 2, 4)) {
                    raw.configureDecodeThreads(threads)
                    for ((nBurst, repeats) in listOf(1 to cameraN1Repeats, 4 to cameraN4Repeats)) {
                        raw.captureNoGuardNative(grid.fastestExposureUs, grid.baseGain, nBurst)
                        for (rep in 0 until repeats) {
                        if (!running) break
                        val started = now(); var error = ""; var frames: List<RawFrame> = emptyList()
                        try {
                            frames = raw.captureNoGuardNative(
                                grid.fastestExposureUs, grid.baseGain, nBurst)
                        } catch (t: Throwable) {
                            error = (t.message ?: t.javaClass.simpleName)
                                .replace(',', ';').replace('\n', ' ')
                        }
                        val wall = ms(started); val profile = raw.lastCaptureProfile
                        val metas = raw.lastMeta
                        val allMatch = frames.size == nBurst && metas.size == nBurst && metas.all {
                            kotlin.math.abs(it.appliedExpUs - grid.fastestExposureUs) <= 750L &&
                                it.appliedIso == grid.baseGain }
                        val actualBytes = metas.firstOrNull()?.rowStrideBytes?.toLong()
                            ?.times(raw10.height) ?: 0L
                        val h = health.sample()
                        logger.row("exp54_camera", listOf(
                            threads, nBurst, rep, fmt(wall),
                            profile?.let { fmt(it.firstResultMs) } ?: "",
                            profile?.let { fmt(it.firstImageMs) } ?: "",
                            profile?.let { fmt(it.decodeWallMs) } ?: "",
                            profile?.let { fmt(it.decodeCpuSumMs) } ?: "",
                            actualBytes, h.totalPssKb, h.batteryTemperatureC, h.thermalStatus,
                            if (error.isEmpty()) 1 else 0, if (allMatch) 1 else 0, error))
                        onStatus("EXP5.4 camera d$threads N=$nBurst ${rep + 1}/$repeats")
                        }
                    }
                }
            }

            raw.configureDecodeThreads(4)
            yolo.warmUpAllBatches()
            val totalSteps = (measuredCycles + 1) * 5
            for ((armIndex, arm) in arms.withIndex()) {
                if (!running) break
                raw.configureDecodeThreads(arm.decodeThreads)
                val source = ParallelRawCandidateSource(grid, raw,
                    nThreads = arm.formationThreads,
                    colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB,
                    burstWindow = BurstWindow.FIRST_N)
                val cameraExecutor = Executors.newSingleThreadExecutor()
                fun submit(nBurst: Int): Future<Packet> = cameraExecutor.submit<Packet> {
                    val start = now()
                    val frames = raw.captureNoGuardNative(
                        grid.fastestExposureUs, grid.baseGain, nBurst)
                    Packet(start, now(), frames, raw.lastCaptureProfile)
                }
                try {
                    var current = submit(4)
                    for (step in 0 until totalSteps) {
                        if (!running) break
                        val stepStart = now()
                        val phaseIndex = step % 5
                        val isProbe = phaseIndex == 0
                        val nBurst = if (isProbe) 4 else 1
                        val cells = if (isProbe)
                            IntArray(grid.nGain * grid.nShutter) { it }
                        else IntArray(grid.nGain) { grid.cell(it, 0) }
                        val waitStart = now(); val packet = current.get(); val captureWait = ms(waitStart)
                        val captureWall = (packet.endedNs - packet.startedNs) / 1e6
                        val captureHidden = (captureWall - captureWait).coerceAtLeast(0.0)

                        // Queue next RAW before any formation/GPU/display/I/O work.
                        val nextN = if ((step + 1) % 5 == 0) 4 else 1
                        val next = if (step + 1 < totalSteps) submit(nextN) else null
                        val formationStart = now()
                        val prepared = source.prepareExp21Rgb(packet.frames, cells)
                        val tensor = source.formExp21NativeTensor(prepared)
                        val formationMs = ms(formationStart)
                        var detections: List<List<Detection>> = List(cells.size) { emptyList() }
                        var gpuMs = 0.0; var yoloDecodeMs = 0.0; var inferenceMs = 0.0
                        if (arm.gpu) {
                            detections = yolo.detectTensorBatchOptimized(tensor.batch)
                            gpuMs = yolo.lastRunMs; yoloDecodeMs = yolo.lastDecodeMs
                            inferenceMs = yolo.lastPreprocessMs + gpuMs + yoloDecodeMs
                        }
                        val scores = DoubleArray(cells.size) { lane ->
                            detections[lane].sumOf {
                                if (it.confidence >= selectConf) it.confidence.toDouble() else 0.0
                            }
                        }
                        var chosen = 0
                        for (i in 1 until scores.size) if (scores[i] > scores[chosen]) chosen = i
                        val detectionReadyNs = now()

                        var selectedBitmap: Bitmap? = null
                        var bitmapMs = 0.0; var overlayMs = 0.0; var storageMs = 0.0
                        if (arm.display || arm.overlay || arm.storage) {
                            val tb = now()
                            selectedBitmap = source.formExp21Bitmaps(prepared.copy(
                                cells = intArrayOf(cells[chosen]))).images[0]
                            bitmapMs = ms(tb)
                        }
                        if (arm.overlay) {
                            val to = now()
                            val overlay = drawDetectionOverlay(requireNotNull(selectedBitmap),
                                detections[chosen].filter { it.confidence >= selectConf })
                            overlay.recycle(); overlayMs = ms(to)
                        }
                        if (arm.storage) {
                            val ts = now()
                            val suffix = "a${armIndex}_s${step}"
                            logger.saveRaw("exp54_$suffix", packet.frames.last().bayer)
                            logger.saveJpeg("exp54_$suffix", requireNotNull(selectedBitmap), 90)
                            storageMs = ms(ts)
                        }
                        selectedBitmap?.recycle()
                        val resultNs = now()
                        if (step >= 5) {
                            val selected = detections[chosen].filter { it.confidence >= selectConf }
                            val h = health.sample()
                            logger.row("exp54_overlap", listOf(
                                arm.name, arm.decodeThreads, arm.formationThreads,
                                if (arm.gpu) 1 else 0, if (arm.display) 1 else 0,
                                if (arm.overlay) 1 else 0, if (arm.storage) 1 else 0,
                                step - 5, (step - 5) / 5,
                                if (isProbe) "burst" else "single", cells.size, nBurst,
                                fmt(captureWall), fmt(captureWait), fmt(captureHidden),
                                packet.profile?.let { fmt(it.firstImageMs) } ?: "",
                                packet.profile?.let { fmt(it.decodeCpuSumMs) } ?: "",
                                fmt(formationMs), fmt(gpuMs), fmt(yoloDecodeMs), fmt(inferenceMs),
                                fmt((detectionReadyNs - stepStart) / 1e6), fmt(bitmapMs),
                                fmt(overlayMs), fmt(storageMs),
                                fmt((resultNs - detectionReadyNs) / 1e6),
                                fmt((resultNs - stepStart) / 1e6), selected.size,
                                fmt(selected.sumOf { it.confidence.toDouble() }), cells[chosen],
                                h.totalPssKb, h.batteryTemperatureC, h.thermalStatus))
                        }
                        if (next != null) current = next
                        onStatus("EXP5.4 ${arm.name} ${step + 1}/$totalSteps")
                    }
                } finally {
                    cameraExecutor.shutdownNow(); source.shutdown()
                }
            }
        } finally {
            runCatching { raw.configureDecodeThreads(4) }
            runCatching {
                if (rawSensor != null && raw.streamFormat != ImageFormat.RAW_SENSOR)
                    raw.reconfigureRawStream(rawSensor.format, rawSensor.width, rawSensor.height)
            }
            running = false; logger.flush()
        }
        onStatus("EXP5.4 done")
    }

    /** Production entry point. It keeps the paper's P-period policy while selecting the
     * experimentally validated RayNeo fast path for every K=9/K=3 step. */
    fun runFinalProposed(
        period: Int,
        maxFrames: Int,
        fallback: FallbackMetric,
        onStatus: (String) -> Unit,
        onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit
    ) = runExp55FinalAdaptiveP5(
        onStatus = onStatus,
        warmupCycles = 0,
        measuredCycles = (maxFrames + period - 1) / period,
        persistentFastCapture = true,
        decodeThreads = 4,
        formationThreads = 4,
        deepSinglePrefetch = true,
        integratedOptimizations = true,
        productionMode = true,
        period = period,
        maxFrames = maxFrames,
        fallback = fallback,
        onFrame = onFrame
    )

    // ---------- proposed_v3cause (device spec "v3 cause 판") ----------

    /** App files dir (getExternalFilesDir), where the read-noise table lives across runs. */
    @Volatile var appFilesDir: java.io.File? = null

    /** Read noise in DN per analog gain, measured once per device by [runReadNoise]. Between
     *  measured gains it is interpolated linearly in log(gain); outside, the nearest holds. */
    private class ReadNoiseTable(val gains: DoubleArray, val rnDn: DoubleArray, val json: JSONObject) {
        fun at(gain: Double): Double {
            if (gains.isEmpty() || gain.isNaN()) return Double.NaN
            if (gain <= gains.first()) return rnDn.first()
            if (gain >= gains.last()) return rnDn.last()
            val i = gains.indexOfLast { it <= gain }
            val t = (kotlin.math.ln(gain) - kotlin.math.ln(gains[i])) /
                (kotlin.math.ln(gains[i + 1]) - kotlin.math.ln(gains[i]))
            return rnDn[i] + t * (rnDn[i + 1] - rnDn[i])
        }

        companion object {
            const val FILE = "read_noise.json"
            fun load(dir: java.io.File?): ReadNoiseTable? = runCatching {
                val j = JSONObject(java.io.File(requireNotNull(dir), FILE).readText())
                val g = j.getJSONArray("gains_req"); val r = j.getJSONArray("rn_dn")
                val pairs = (0 until g.length()).map { g.getDouble(it) to r.getDouble(it) }
                    .filter { it.second.isFinite() }.sortedBy { it.first }
                ReadNoiseTable(pairs.map { it.first }.toDoubleArray(),
                    pairs.map { it.second }.toDoubleArray(), j)
            }.getOrNull()
        }
    }

    /** Luma of a formed lane at half resolution (320x320 for the 640 input), divided by its
     *  mean so a base-gain change between frames does not look like motion. */
    /** Lane [lane]'s rows [top, top + HowToSense.H) as float r, g, b; HowToSense.pictureRows
     *  quantises them as the saved images are (ParallelRawCandidateSource.packArgbKotlin). */
    private fun tensorRgbRows(t: Exp21TensorResult, lane: Int, top: Int, imgsz: Int = 640): FloatArray {
        val w = HowToSense.W; val h = HowToSense.H
        require(w == imgsz && top >= 0 && top + h <= imgsz)
        val buf = t.batch.input.duplicate().order(java.nio.ByteOrder.nativeOrder())
        buf.position((lane * imgsz * imgsz + top * imgsz) * 3 * 4)
        val f = FloatArray(w * h * 3)
        buf.asFloatBuffer().get(f)
        return f
    }

    private fun tensorGrayHalf(t: Exp21TensorResult, lane: Int, imgsz: Int = 640):
        com.example.activeperception.acquire.SparseFlow.Img {
        val n = imgsz * imgsz * 3
        val buf = t.batch.input.duplicate().order(java.nio.ByteOrder.nativeOrder())
        buf.position(lane * n * 4)
        val f = FloatArray(n)
        buf.asFloatBuffer().get(f)
        val h = imgsz / 2
        val out = FloatArray(h * h)
        var sum = 0.0
        for (y in 0 until h) for (x in 0 until h) {
            var g = 0f
            for (dy in 0..1) for (dx in 0..1) {
                val p = ((2 * y + dy) * imgsz + 2 * x + dx) * 3
                g += 0.299f * f[p] + 0.587f * f[p + 1] + 0.114f * f[p + 2]
            }
            out[y * h + x] = g * 0.25f
            sum += out[y * h + x]
        }
        val mean = (sum / out.size).toFloat().coerceAtLeast(1e-6f)
        for (i in out.indices) out[i] /= mean
        return com.example.activeperception.acquire.SparseFlow.Img(h, h, out)
    }

    /** Writes decode_check.json once the first frame after [RawSensorCapturer.armNativeDecodeValidation]
     *  has been compared with the Kotlin reference decoder (mismatching sites; 0 = identical). */
    private fun writeDecodeCheck() = runCatching {
        java.io.File(logger.dir, "decode_check.json").writeText(JSONObject()
            .put("native_vs_kotlin_mismatch_sites", raw.lastNativeDecodeMismatchCount)
            .put("decode_mode", raw.decodeMode).toString(2))
    }

    /**
     * proposed_v3cause. Every frame: one base capture (fixed T0, analog base gain) plus the
     * extras planned on the previous frame, all in ONE capture request; every image detected
     * in one batch and fused. Then, from this frame's base alone: weak responses, which of
     * them flickered (recently output), why each was missed (saturated / blurred / too little
     * light / only too dark), and the cheapest image that fixes the most places, for the next
     * frame. The base gain moves slowly toward the largest gain that keeps output boxes from
     * saturating. Burst sums are never used. Decision rules: [V3Cause] (Appendix A port).
     *
     * [pilot]: after any frame whose weak max s >= 0.05 the next frame acquires all four
     * remedies at fixed deltas (digital x4, long x2) for the record; the output still fuses
     * only what v3cause would have chosen, and the delta table is not updated.
     * [theta] = +infinity is the no-extras arm (base rules only).
     */
    fun runV3Cause(
        theta: Double, pilot: Boolean, maxFrames: Int,
        onStatus: (String) -> Unit,
        onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit = { _, _, _, _ -> }
    ) {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("proposed_v3cause requires TfliteYoloDetector")
        val kappa = 5.0
        val dgainMax = 16.0
        // ---- start values: phone AE is metered here only and never used inside the method.
        onStatus("v3cause: metering the start values with phone AE…")
        var aeIso = -1; var aeExpUs = -1L
        repeat(6) {
            runCatching { raw.captureAe(1) }.getOrNull()?.let {
                raw.lastMeta.firstOrNull()?.let { m -> aeIso = m.appliedIso; aeExpUs = m.appliedExpUs }
            }
        }
        val isoMin = raw.sensorIsoMin.toDouble()
        val againMax = v2AnalogCeil().toDouble()
        val expMinUs = maxOf(1L, raw.exposureMinUs).toDouble()
        val expMaxUs = (if (raw.exposureMaxUs > 0) raw.exposureMaxUs else 176_000L).toDouble()
        val haveAe = aeIso > 0 && aeExpUs > 0
        // T0 = min(1/60 s, AE's exposure converted to the minimum ISO): fixed for the run.
        val t0Us = if (haveAe) minOf(16_667.0, aeExpUs.toDouble() * aeIso / isoMin)
            .coerceAtLeast(expMinUs) else 16_667.0
        val t0S = t0Us / 1e6
        val t0UsInt = Math.round(t0Us).toInt()
        val gainStart = (if (haveAe) aeIso * aeExpUs.toDouble() / t0Us else 400.0)
            .coerceIn(isoMin, againMax)
        val rn = ReadNoiseTable.load(appFilesDir)
        if (rn == null) onStatus("v3cause: no read_noise.json — run readnoise first; 'too little light' then uses the gain limit only")
        val mode = if (pilot) "proposed_v3cause_pilot" else "proposed_v3cause"
        val thetaTag = if (theta.isInfinite()) "inf" else "%03d".format(Math.round(theta * 100))
        startPass("${mode}_t$thetaTag", isGtReference = false, methodParams = JSONObject()
            .put("mode", mode).put("theta", if (theta.isInfinite()) "inf" else theta)
            .put("two_shot_threshold", V.TWO_SHOT_S).put("flicker_window", V.FLICKER_WINDOW)
            .put("saturated_place", V.SAT_PLACE).put("blur_ratio", V.BLUR_RATIO)
            .put("kappa", kappa).put("base_saturation", V.BASE_SAT)
            .put("hysteresis", V.HYST_WINDOW).put("delta_candidates", JSONArray(listOf(1, 2, 3, 4, 5)))
            .put("digital_gain_max", dgainMax)
            .put("T0_us", t0Us).put("T0_rule", "min(1/60 s, AE exposure x AE ISO / min ISO)")
            .put("start_gain", gainStart).put("start_gain_rule", "AE ISO x AE exposure / T0, clipped to analog range")
            .put("ae_start", JSONObject().put("iso", aeIso).put("exposure_us", aeExpUs))
            .put("analog_gain_range", JSONArray(listOf(isoMin, againMax)))
            .put("exposure_range_us", JSONArray(listOf(expMinUs, expMaxUs)))
            .put("long_cap_rule", "min(sensor max, T0 x 0.03 / blur ratio at T0 of the long-targeted places)")
            .put("read_noise", rn?.json ?: JSONObject.NULL)
            .put("saturation_rule", "(site - black) x scale >= (white - black) on decoded sites " +
                "(each the mean of 4 same-colour pixels)")
            .put("motion_rule", "pyramidal LK on half-res luma of the formed base, <= 8 corners " +
                "per box, median displacement, detector-input px")
            .put("pilot_fixed", if (pilot) JSONObject().put("digital_delta", 2).put("long_delta", 1)
                else JSONObject.NULL)
            .put("detector", "yolov8n tflite, vehicle classes, conf >= 0.05 kept")
            .put("input_size", 640))
        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        raw.armNativeDecodeValidation()
        onStatus("warming FP16 GPU batches…")
        tfl.warmUpAllBatches()

        // ---- state
        var baseGain = gainStart
        val targets = ArrayDeque<Double>()
        val outHist = ArrayDeque<List<com.example.activeperception.acquire.V3Cause.D>>()
        val dN = IntArray(6); val dS = DoubleArray(6)
        val lN = IntArray(6); val lS = DoubleArray(6)
        class PlanItem(val remedy: String, val delta: Int, val deltaMode: String, val longCapUs: Double)
        class Acq(val remedy: String, val delta: Int, val deltaMode: String, val expUs: Double,
                  val again: Double, val dgain: Double, val clamped: String, val inOutput: Boolean)
        var plan: List<PlanItem> = emptyList()
        var pilotAll = false
        var pilotCapUs = Double.POSITIVE_INFINITY
        var prevGray: List<com.example.activeperception.acquire.SparseFlow.Img>? = null
        var prevBaseStartNs = 0L
        class Pending(val json: JSONObject, val box: DoubleArray)
        var pending: List<Pending> = emptyList()
        var placeId = 0
        var failures = 0

        fun acquireSetting(p: PlanItem, inOutput: Boolean): Acq {
            val s = V.remedySetting(p.remedy, t0S, baseGain, p.delta, againMax, dgainMax)
            var expUs = s.exposureS * 1e6
            var clamped = "none"
            if (p.remedy == "digital" && Math.pow(2.0, p.delta.toDouble()) > dgainMax) clamped = "dgain_max"
            if (p.remedy == "short_blur" && baseGain * 2 > againMax) clamped = "gain_max"
            if (p.remedy != "digital") {
                if (expUs < expMinUs) { expUs = expMinUs; clamped = "exp_min" }
                if (expUs > expMaxUs) { expUs = expMaxUs; clamped = "exp_max" }
                if (p.remedy == "long" && expUs > p.longCapUs) { expUs = p.longCapUs; clamped = "blur_limit" }
            }
            return Acq(p.remedy, p.delta, p.deltaMode, expUs, s.again, s.dgain, clamped, inOutput)
        }
        fun jsonBox(b: DoubleArray) = JSONArray(b.toList())
        fun nul(v: Double) = if (v.isNaN() || v.isInfinite()) JSONObject.NULL else v

        try {
            var f = 0
            while (running && f < maxFrames) {
                val t0 = now()
                stepClock.begin()
                // ---- A1. One capture request: base + this frame's physical extras.
                val planned = plan.map { acquireSetting(it, inOutput = true) }
                val acquire: List<Acq> = if (pilot && pilotAll) {
                    val chosen = plan.map { it.remedy }.toSet()
                    V.ORDER.map { r ->
                        acquireSetting(PlanItem(r, if (r == "digital") 2 else if (r == "long") 1 else 0,
                            "fixed", pilotCapUs), inOutput = r in chosen)
                    }
                } else planned
                val physical = acquire.filter { it.remedy != "digital" }
                val shots = ArrayList<Pair<Int, Int>>()
                shots += t0UsInt to Math.round(baseGain).toInt()
                for (p in physical) shots += Math.round(p.expUs).toInt() to Math.round(p.again).toInt()
                val got = ArrayList<Pair<RawFrame, RawSensorCapturer.RawMeta>>()
                val handle = raw.beginBracketSequence(shots)
                val okCapture = runCatching {
                    for (i in shots.indices) got += raw.takeBracketFrame(handle, i)
                }.isSuccess
                if (!okCapture) {
                    raw.abortBracketSequence(handle)
                    failures++
                    onStatus("v3cause: capture failed ($failures)")
                    if (failures >= 5) break
                    continue
                }
                failures = 0
                if (f == 0) writeDecodeCheck()
                val metas = got.map { it.second }
                val frames = got.map { it.first }
                stepClock.captured(metas)
                val tCap = now()
                val captureMs = msBetween(t0, tCap)

                // ---- A2. Images: base, digital copies of the base RAW, physical extras.
                class Im(val role: String, val frameIdx: Int, val ratio: Double, val acq: Acq?)
                val imgs = ArrayList<Im>()
                imgs += Im("base", 0, 1.0, null)
                for (a in acquire) if (a.remedy == "digital") imgs += Im("digital", 0, a.dgain, a)
                physical.forEachIndexed { i, a -> imgs += Im(a.remedy, i + 1, 1.0, a) }
                val tensor = src.formFramesTensor(frames,
                    IntArray(imgs.size) { imgs[it].frameIdx }, DoubleArray(imgs.size) { imgs[it].ratio })
                stepClock.formed()
                val dets = tfl.detectTensorBatchOptimized(tensor.batch)
                stepClock.detected()
                val inferMs = tfl.lastRunMs + tfl.lastDecodeMs
                val formMs = ms(tCap) - inferMs
                val tFlow0 = now()
                val curGray = com.example.activeperception.acquire.SparseFlow.pyramid(tensorGrayHalf(tensor, 0))
                var flowMs = ms(tFlow0)
                val map0 = tensor.batch.transforms[0]
                val samplers = frames.mapIndexed { i, fr ->
                    com.example.activeperception.acquire.RawBoxSampler(fr, metas[i].blackLevels, metas[i].white.toDouble())
                }
                val per = imgs.indices.map { a ->
                    V.perImage(dets[a].filter { it.confidence >= 0.05f }.map { d ->
                        V.D(d.confidence.toDouble(), DoubleArray(4) { d.xyxy[it].toDouble() }, d.classId)
                    })
                }
                fun satOf(a: Int): (DoubleArray) -> Double =
                    { box -> samplers[imgs[a].frameIdx].satFrac(box, imgs[a].ratio) }

                // ---- A4. Delta table update from this frame's digital / long images.
                val deltaUpdates = JSONArray()
                for (a in imgs.indices) {
                    val acq = imgs[a].acq ?: continue
                    if (acq.remedy != "digital" && acq.remedy != "long") continue
                    val x = V.addedBoxes(per[a].out, per[0].out, satOf(a))
                    val update = !pilot
                    if (update) {
                        if (acq.remedy == "digital") { dN[acq.delta]++; dS[acq.delta] += x }
                        else { lN[acq.delta]++; lS[acq.delta] += x }
                    }
                    deltaUpdates.put(JSONObject().put("remedy", acq.remedy).put("delta", acq.delta)
                        .put("added_boxes", x).put("updated", update))
                }

                // ---- A3. Fuse (pilot: only what v3cause would have chosen).
                val tFuse0 = now()
                val fuseIdx = imgs.indices.filter { it == 0 || imgs[it].acq?.inOutput == true }
                val clusters = V.fuse(fuseIdx.map { V.FuseImage(per[it].out, per[it].low, satOf(it)) })
                val kept = clusters.filter { it.status == "kept" }
                val fusionMs = ms(tFuse0)
                val tOutputNs = StepClock.nowNs()
                val outDets = kept.map { c ->
                    Detection(FloatArray(4) { c.box[it].toFloat() }, c.evidence.toFloat(), c.cls)
                }

                // ---- Outcomes of the previous frame's places in this frame's images.
                for (p in pending) {
                    val oc = JSONObject()
                    for (a in 1 until imgs.size) oc.put(imgs[a].role,
                        per[a].low.filter { V.iou(it.box, p.box) >= V.PLACE_IOU }.maxOfOrNull { it.conf } ?: 0.0)
                    p.json.put("outcome", oc).put("outcome_frame", f)
                        .put("base_next", per[0].low.filter { V.iou(it.box, p.box) >= V.PLACE_IOU }
                            .maxOfOrNull { it.conf } ?: 0.0)
                    logger.jsonl("places", p.json)
                }
                pending = emptyList()

                // ---- B. Next frame's plan, from this frame's base alone.
                val tPlan0 = now()
                val baseStartNs = metas[0].timestamp
                val frameDtS = if (prevBaseStartNs > 0) (baseStartNs - prevBaseStartNs) / 1e9 else Double.NaN
                val againApplied = metas[0].appliedIso.toDouble()
                val rnNow = rn?.at(againApplied) ?: Double.NaN
                val againAtMax = baseGain >= againMax - 0.5
                val weak = per[0].weak
                val hist = outHist.toList()
                class Info(val d: com.example.activeperception.acquire.V3Cause.D, val sat: Double,
                           val signal: Double, val motion: Double, val blur: Double,
                           val cause: String, val flicker: Int)
                val infos = weak.map { w ->
                    val st = samplers[0].stats(w.box, doubleArrayOf(1.0))
                    val tFl = now()
                    val motion = prevGray?.let { pg ->
                        val gx0 = (w.box[0] * map0.scale + map0.padX) / 2
                        val gy0 = (w.box[1] * map0.scale + map0.padY) / 2
                        val gx1 = (w.box[2] * map0.scale + map0.padX) / 2
                        val gy1 = (w.box[3] * map0.scale + map0.padY) / 2
                        com.example.activeperception.acquire.SparseFlow.boxMotion(pg, curGray, gx0, gy0, gx1, gy1) *
                            2.0 / map0.scale
                    } ?: Double.NaN
                    flowMs += ms(tFl)
                    Info(w, st.satFrac[0], st.meanDn, motion,
                        V.blurRatio(w.box, motion, t0S, frameDtS),
                        V.cause(w.box, st.satFrac[0], motion, t0S, frameDtS, st.meanDn, rnNow, againAtMax, kappa),
                        V.flickerCount(w.box, hist))
                }
                val infoOf = java.util.IdentityHashMap<com.example.activeperception.acquire.V3Cause.D, Info>()
                infos.forEach { infoOf[it.d] = it }
                val pl = V.planNext(weak, hist, { infoOf[it]!!.cause }, theta)
                val placeSet = java.util.Collections.newSetFromMap(
                    java.util.IdentityHashMap<com.example.activeperception.acquire.V3Cause.D, Boolean>())
                placeSet.addAll(pl.places)
                // Long exposures stop where the targeted places would start to blur.
                val longCapUs = minOf(expMaxUs, pl.places.mapNotNull { d ->
                    val i = infoOf[d]!!
                    if (i.cause == "long" && i.blur > 0) t0Us * V.BLUR_RATIO / i.blur else null
                }.minOrNull() ?: Double.POSITIVE_INFINITY)
                val nextPlan = pl.chosen.map { r ->
                    when {
                        pilot -> PlanItem(r, if (r == "digital") 2 else if (r == "long") 1 else 0, "fixed", longCapUs)
                        r == "digital" -> V.pickDelta(dN, dS).let { (d, m) -> PlanItem(r, d, m, longCapUs) }
                        r == "long" -> V.pickDelta(lN, lS).let { (d, m) -> PlanItem(r, d, m, longCapUs) }
                        else -> PlanItem(r, 0, "none", longCapUs)
                    }
                }
                // Place records; outcomes are filled from the next frame.
                pending = infos.map { i ->
                    val inPlaces = i.d in placeSet
                    Pending(JSONObject().put("frame", f).put("place_id", placeId++)
                        .put("box", jsonBox(i.d.box)).put("conf", i.d.conf)
                        .put("flicker_count", i.flicker).put("in_places", inPlaces)
                        .put("sat_frac", i.sat).put("motion_px", nul(i.motion))
                        .put("blur_ratio", i.blur).put("frame_dt_s", nul(frameDtS))
                        .put("signal_dn", i.signal).put("read_noise_dn", nul(rnNow))
                        .put("signal_over_rn", nul(i.signal / rnNow))
                        .put("again_at_max", againAtMax).put("cause", i.cause)
                        .put("targeted_by", if (inPlaces && i.cause in pl.chosen) i.cause else JSONObject.NULL),
                        i.d.box)
                }
                outHist.addLast(per[0].out)
                while (outHist.size > V.FLICKER_WINDOW) outHist.removeFirst()

                // ---- 5. Base gain: slow, physical.
                val scales = DoubleArray(9) { Math.pow(2.0, (it - 4).toDouble()) }
                val satCache = HashMap<DoubleArray, DoubleArray>()
                val bt = V.baseTarget(per[0].out, { box, s ->
                    val fr = satCache.getOrPut(box) { samplers[0].stats(box, scales).satFrac }
                    fr[scales.indexOfFirst { kotlin.math.abs(it - s) < 1e-9 }]
                }, baseGain, isoMin, againMax)
                val gainUsed = baseGain
                var reason = "no_boxes"
                var changed = false
                if (bt != null) {
                    targets.addLast(bt.target)
                    while (targets.size > V.HYST_WINDOW) targets.removeFirst()
                    val (ng, r) = V.hysteresis(baseGain, targets.toList())
                    reason = r
                    if (ng != baseGain) { baseGain = ng; changed = true }
                }
                val planMs = ms(tPlan0)
                stepClock.decided()
                val totalMs = ms(t0)

                // ---- Records.
                for (a in imgs.indices) {
                    val im = imgs[a]
                    val arr = JSONArray()
                    for (d in dets[a]) {
                        if (d.confidence < 0.05f) continue
                        val box = DoubleArray(4) { d.xyxy[it].toDouble() }
                        arr.put(JSONObject().put("xyxy", jsonBox(box)).put("conf", d.confidence.toDouble())
                            .put("class", d.classId).put("sat", satOf(a)(box)))
                    }
                    val m = metas[im.frameIdx]
                    logger.jsonl("candidate_dets", JSONObject().put("frame", f).put("role", im.role)
                        .put("capture", im.frameIdx).put("exposure_us", m.appliedExpUs)
                        .put("exposure_us_req", m.requestedExpUs)
                        .put("analog_gain", m.appliedIso).put("analog_gain_req", m.requestedIso)
                        .put("digital_gain", im.ratio).put("sensor_ts", m.timestamp)
                        .put("in_output", a == 0 || im.acq?.inOutput == true)
                        .put("dets", arr))
                }
                val outArr = JSONArray(); val dropArr = JSONArray()
                val fuseRoles = JSONArray(fuseIdx.map { imgs[it].role })
                for (c in clusters) {
                    val o = JSONObject().put("xyxy", jsonBox(c.box)).put("evidence", c.evidence)
                        .put("peak", c.peak).put("class", c.cls).put("n_pic", c.nPic)
                        .put("r", JSONArray(c.r.toList())).put("w", JSONArray(c.w.toList()))
                    if (c.status == "kept") outArr.put(o) else dropArr.put(o.put("reason", c.status))
                }
                logger.jsonl("dets", JSONObject().put("frame", f).put("method", mode).put("cell", -1)
                    .put("roles", fuseRoles).put("dets", outArr).put("dropped", dropArr))
                fun tableJson(n: IntArray, s: DoubleArray) = JSONObject()
                    .put("n", JSONArray((1..5).map { n[it] })).put("sum", JSONArray((1..5).map { s[it] }))
                logger.jsonl("decisions", JSONObject().put("frame", f)
                    .put("base", JSONObject().put("exposure_us", t0UsInt)
                        .put("again_req", Math.round(gainUsed)).put("again_applied", metas[0].appliedIso)
                        .put("exp_applied", metas[0].appliedExpUs)
                        .put("target_again", bt?.target ?: JSONObject.NULL)
                        .put("target_j", bt?.j ?: JSONObject.NULL)
                        .put("hyst_window", JSONArray(targets.toList()))
                        .put("changed", changed).put("reason", reason).put("next_again", baseGain))
                    .put("applied", JSONArray(acquire.map { a -> JSONObject().put("remedy", a.remedy)
                        .put("delta", a.delta).put("delta_mode", a.deltaMode)
                        .put("exposure_us", Math.round(a.expUs)).put("again", a.again).put("dgain", a.dgain)
                        .put("clamped", a.clamped).put("in_output", a.inOutput) }))
                    .put("delta_update", deltaUpdates)
                    .put("delta_table", JSONObject().put("digital", tableJson(dN, dS)).put("long", tableJson(lN, lS)))
                    .put("plan_next", JSONObject().put("s", pl.s).put("k", pl.k)
                        .put("skip_reason", pl.skipReason).put("n_weak", pl.nWeak)
                        .put("n_places", pl.nPlaces ?: JSONObject.NULL)
                        .put("cause_counts", pl.causeCounts?.let { JSONObject(it as Map<*, *>) } ?: JSONObject.NULL)
                        .put("ranked", pl.ranked?.let { r -> JSONArray(r.map { JSONArray(listOf(it.first, it.second)) }) }
                            ?: JSONObject.NULL)
                        .put("chosen", JSONArray(pl.chosen))
                        .put("deltas", JSONArray(nextPlan.map { JSONObject().put("remedy", it.remedy)
                            .put("delta", it.delta).put("delta_mode", it.deltaMode) }))
                        .put("long_cap_us", nul(longCapUs))
                        .put("pilot_all_next", pilot && pl.s >= V.WEAK_LO))
                    .put("frame_dt_s", nul(frameDtS)).put("read_noise_dn", nul(rnNow)))

                val bmp = src.selectedTensorBitmap(tensor, 0)
                val path = saveImage("${frameName(f)}_base", bmp)
                if (saveImages) for (a in 1 until imgs.size) {
                    saveImage("${frameName(f)}_${imgs[a].role}", src.selectedTensorBitmap(tensor, a))
                }
                val lastEnd = metas.maxOf { it.timestamp + it.appliedExpUs * 1_000L }
                logFrame(f, mode, -1, metas[0].appliedIso, metas[0].appliedExpUs.toInt(), imgs.size,
                    physical.isNotEmpty(), formMs, inferMs, totalMs, outDets, path,
                    tieBreak = if (pl.chosen.isEmpty()) pl.skipReason else pl.chosen.joinToString("+"),
                    applyBoost = false, captureMs = captureMs,
                    v3Extra = listOf(Math.round(gainUsed), "%.4f".format(pl.s), pl.k,
                        pl.chosen.joinToString("+"), acquire.joinToString("+") { it.remedy },
                        acquire.firstOrNull { it.remedy == "digital" }?.delta ?: "",
                        acquire.firstOrNull { it.remedy == "long" }?.delta ?: "",
                        imgs.size, shots.size, metas[0].timestamp,
                        metas.getOrNull(1)?.timestamp ?: "", lastEnd, tOutputNs,
                        "%.1f".format(flowMs), "%.1f".format(fusionMs), "%.1f".format(planMs)),
                    writeDetsLine = false, metaOverride = metas[0])
                runCatching { onFrame(bmp, src.detectionsForTensorPreview(outDets, tensor, 0),
                    metas[0].appliedIso, t0UsInt) }
                onStatus("v3cause f=$f g=${Math.round(gainUsed)} s=${"%.2f".format(pl.s)} " +
                    "plan=${pl.chosen.joinToString("+").ifEmpty { pl.skipReason }} " +
                    "imgs=${imgs.size} ${"%.0f".format(totalMs)}ms")

                // ---- carry over
                plan = nextPlan
                pilotAll = pilot && pl.s >= V.WEAK_LO
                pilotCapUs = longCapUs
                prevGray = curGray
                prevBaseStartNs = baseStartNs
                f++
            }
        } finally {
            for (p in pending) logger.jsonl("places", p.json.put("outcome", JSONObject.NULL))
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown() }
        }
        endPass()
    }

    /**
     * Duel2 (top-down proposed, Actdiff revision/PROPOSED_TOPDOWN_2026-10-26.md). Every frame:
     * the base image at (base ISO, base shutter) and, on a comparison frame, one extra image,
     * detected in one batch, aligned by sparse flow and fused into the frame's output. Then
     * How-to-Sense ([HowToSense.choose]) picks the next base from this base picture: per lattice
     * cell, E = sum over the 16 x 12 grid of object-map weight x curve(blur, brightness) x clip
     * factor; the base moves only when E gains more than the curve's standard error.
     *
     * Variants (run name duel2[s|t][g]_trace|every):
     * - [baseMode] "naive" (duel2, the 2026-10-26 app): both images synthesized from one burst
     *   at the shorter shutter (the longer = the burst sum, with read gaps below 1/60); the
     *   neighbour's direction by Thompson draws ([com.example.activeperception.acquire.Duel]);
     *   output = clusters with evidence >= [V.OUT_THR].
     * - "single" (duel2s): each image is one real read at its own setting.
     * - "track" (duel2t): as single, but 1/120 = 2 x 1/240 and 1/60 = 2 x 1/120 reads, the
     *   second moved back onto the first ([BurstAlign]) and summed: the long exposure's
     *   brightness with one short read's blur. 1/240, 1/30 and 1/15 stay one read.
     *   single / track: the extra image's cell = the curve's best away from the next base's
     *   shutter; output = every kept cluster.
     * - [speedSource] "lk" (the 2026-10-26 curve) or "gyro" (suffix g: [HowToSense.gyroSpeeds]
     *   with assets/tolerance_curve_gyro.txt; with track, a sum's blur is one read's).
     * - [every]: an extra image every frame; otherwise only after the base caught a weak trace.
     *
     * The proposed method since 2026-10-28 is duel2tg_trace (live check: MeasurementActivity's
     * VERIFY_G_PLAN). Starts at the phone AE's setting snapped to the nearest cell. One request
     * in flight (depth 1): each frame is planned from the previous frame's results;
     * decisions.jsonl records which, and tools/duel_replay_check.py redoes every decision from
     * the logs.
     */
    fun runDuel(
        every: Boolean, curve: HowToSense.Curve, maxFrames: Int,
        onStatus: (String) -> Unit,
        onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit = { _, _, _, _ -> },
        baseMode: String = "naive",
        /** Desk tests only: start at this lattice cell instead of the phone AE's. */
        startCellOverride: Int? = null,
        /** Where the curve's blur takes its speed: "lk" = LK flow between consecutive base
         *  pictures (the 2026-10-26 app), "gyro" = [HowToSense.gyroSpeeds] over the base frame's
         *  exposure (2026-10-28; the curve must be the one built with that speed, and a tracking
         *  sum's blur is one read's). */
        speedSource: String = "lk",
        /** track only (2026-10-29): the base is the cell's first read alone, and its k aligned
         *  reads only on a frame after a base with a weak trace (Key Exposure one read; the burst
         *  only when the previous key left a car unsure). */
        mergeAfterTrace: Boolean = false
    ) {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("Duel requires TfliteYoloDetector")
        require(baseMode in listOf("naive", "single", "track"))
        require(speedSource in listOf("lk", "gyro"))
        require(!mergeAfterTrace || baseMode == "track")
        val gyroSpeed = speedSource == "gyro"
        // 2026-10-28 base-image experiment. naive: the 2026-10-26 app (burst-sum images, Thompson
        // neighbour, evidence-mean output). single / track: every image is real reads at its own
        // setting (track: a cell longer than 1/240 is realised as aligned 1/240 .. 1/60 reads, see
        // reads()), the extra image's cell is the curve's best away from the base shutter, and the
        // output is every kept cluster (union).
        val newRule = baseMode != "naive"
        val mode = (if (baseMode == "single") "duel2s" else if (baseMode == "track") "duel2t" else "duel2") +
            (if (gyroSpeed) "g" else "") + (if (mergeAfterTrace) "m" else "") + if (every) "_every" else "_trace"
        val lattice = Grid(gains = Duel.ISOS, exposuresUs = Duel.SHUTTERS_US, digitalBoost = 1.0)
        val analogCeil = v2AnalogCeil()
        // ---- start: phone AE's setting, nearest cell on each axis (AE is never used again).
        val ae = if (startCellOverride != null) null else meterAeStart(onStatus)
        val startCell = when {
            startCellOverride != null -> lattice.cell(startCellOverride / 5, startCellOverride % 5)
            ae != null -> nearestCell(lattice, ae.iso, ae.expUs)
            else -> lattice.cell(2, 2)
        }
        val (startG, startS) = lattice.indices(startCell)
        val seed = System.currentTimeMillis()
        startPass(mode, isGtReference = false, methodParams = JSONObject()
            .put("mode", mode).put("spec", "docs/SPEC_proposed_v4.md (proposed v4, named Duel)")
            .put("isos", JSONArray(Duel.ISOS.toList())).put("shutters_us", JSONArray(Duel.SHUTTERS_US.toList()))
            .put("analog_ceiling", analogCeil)
            .put("base_rule", "How-to-Sense (top-down proposed): from this base picture, next base = " +
                "argmax over the 25 cells of E = sum over the 16x12 grid of map weight x curve(blur, " +
                "brightness) x clip factor; moves only when E gains more than the curve's standard error")
            .put("curve", curve.note)
            .put("choice_timing", "picture, stats (all grid cells) and the speeds of the map's flow " +
                "cells before this frame's detections run on 4 threads while the detector runs; the " +
                "cells this frame's detections add are measured after; same choice as serial " +
                "(2026-10-26). ms_parts: background = that part's wall time, wait = time the frame " +
                "waited for it")
            .put("two_trace", "recorded in dets.jsonl two_trace, not in the output")
            .put("out_conf", V.OUT_THR).put("weak_conf", V.WEAK_LO)
            .put("seen_iou", Duel.SEEN_IOU).put("cluster_iou", 0.5)
            .put("flow", "pyramidal LK on half-res luma (each lane divided by its mean), <= 4 corners " +
                "per box, per-axis median displacement, detector-input px; no points -> no shift. " +
                "Tracked: neighbour car boxes, weak boxes with IoU >= 0.1 to any car box, base boxes " +
                "asked for by fusion/discord; other weak and map boxes take the matching car's shift " +
                "(IoU >= 0.5) or the median car shift (flow_log tracked=false)")
            .put("sat_sites", Duel.SAT_SITES)
            .put("thompson_seed", seed)
            .put("start", JSONObject().put("ae", ae?.json() ?: JSONObject.NULL)
                .put("iso", Duel.ISOS[startG]).put("shutter_us", Duel.SHUTTERS_US[startS])
                .put("rule", if (startCellOverride != null) "forced (desk test)"
                    else if (ae != null) "phone AE, nearest cell per axis (log distance)"
                    else "AE gave nothing: ISO 400, 1/60 s"))
            .put("pipeline_depth", 1)
            .put("capture_template", "preview for one frame, still for two (captureFast's rule)")
            .put("synthesis", "shutter neighbour by burst sum (changed from the spec's two physical " +
                "shots, 2026-10-20): a comparison frame takes 2 frames at the shorter shutter of the " +
                "pair; the longer image = their sum (FIRST_N), the shorter = the first frame. ISO: the " +
                "base cell's; analog follows it up to the ceiling, digital fills the rest")
            .put("detector", "yolov8n tflite, conf >= 0.05 kept, vehicles for decisions")
            .put("input_size", 640)
            .put("base_mode", baseMode)
            .put("speed_source", if (!gyroSpeed) "lk: flow between consecutive base pictures on the map's cells"
                else "gyro: per grid cell f |w_xy| + |w_z| r (f = ${HowToSense.F_PX} px, mean gyro over the base " +
                    "frame's exposure +- ${com.example.activeperception.acquire.GyroWindow.PAD_NS / 1_000_000} ms) " +
                    "+ ${HowToSense.TRANS_PER_S} car lengths/s; choices from the first frame")
            .put("blur_shutter", if (gyroSpeed && baseMode == "track") "one read's (a tracking sum blurs as one read)"
                else "the image's exposure")
            .put("merge_rule", if (mergeAfterTrace) "base = the cell's first read alone; its k aligned reads only " +
                "on a frame after a base with a weak trace; stats scaled from the image actually formed" else "the cell's reads")
            .apply {
                if (newRule) {
                    put("synthesis", if (baseMode == "single") "none: base and extra are each one real read at its own setting"
                        else "tracking sum for the gapped cells: 1/120 = 2 x 1/240, 1/60 = 2 x 1/120, the " +
                            "second read moved back onto the first (BurstAlign, 16 x 12 tiles; LK only on the " +
                            "map's flow cells and the previous frame's trace cells, other tiles from the tracked " +
                            "ones' median) and summed; 1/240, 1/30, 1/15 are one real read")
                    put("extra_rule", "the curve's E with weights = this frame's base traces (else the map), " +
                        "argmax over cells whose shutter differs from the next base's; taken when " +
                        (if (every) "always" else "the base had a trace") + "; no Thompson")
                    put("out_rule", "union: every kept cluster (evidence ranks NMS only)")
                    put("capture_template", "preview for one read, still for more")
                } else put("out_rule", "kept clusters with evidence >= ${V.OUT_THR}")
            })
        logger.csv("duel_frames", listOf("idx", "n_images", "n_captures", "reason", "base_iso",
            "base_shutter_us", "nb_shutter_us", "t_capture_start", "t_capture2_start",
            "t_capture_end", "t_output", "capture_ms", "formation_ms", "flow_ms", "infer_ms",
            "fusion_ms", "choose_ms", "iso_applied_lag_frames", "run_lap", "nothing", "nothing_run",
            "moved_to_iso", "moved_to_shutter_us"))
        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        raw.armNativeDecodeValidation()
        onStatus("warming FP16 GPU batches…")
        tfl.warmUpAllBatches()

        val pol = Duel.Policy(every, startG, startS, seed)
        val map = HowToSense.ObjectMap()
        // single / track: the extra image's cell for the next frame (chosen at the end of a frame).
        var nextExtra: Int? = null
        val alignPool = java.util.concurrent.Executors.newFixedThreadPool(4)
        /** Reads that realise shutter index [s]: (read shutter index, count). track: the cells
         *  whose shorter reads leave gaps (a read every 16.7 ms) are two reads at half the shutter,
         *  tracking-summed: 1/120 = 2 x 1/240, 1/60 = 2 x 1/120; 1/240, 1/30, 1/15 are one read. */
        fun reads(s: Int): Pair<Int, Int> = if (baseMode != "track") s to 1 else when (s) {
            1 -> 0 to 2; 2 -> 1 to 2; else -> s to 1 }
        // The curve's blur per shutter index: gyro + track = one read's (the tracking update
        // leaves each read's own motion only); otherwise the image's whole exposure.
        val blurDen = if (gyroSpeed && baseMode == "track") IntArray(5) { HowToSense.DENS[reads(it).first] }
            else HowToSense.DENS
        // Grid cells of the previous frame's base traces (picture grid), for the extra lane's tiles.
        var prevTraceCells = BooleanArray(HowToSense.N)
        var prevPic: DoubleArray? = null
        var prevExpo = 0.0
        var prevTs = 0L
        var nothingRun = 0
        var failures = 0
        fun jsonBox(b: DoubleArray) = JSONArray(b.toList())
        fun median(v: List<Double>): Double {
            val s = v.sorted(); val m = s.size
            return if (m % 2 == 1) s[m / 2] else 0.5 * (s[m / 2 - 1] + s[m / 2])
        }
        // How-to-Sense's detection-free part (picture, stats, speeds) runs on these threads while
        // the detector runs: one lead and four workers (see 2a below).
        val chooseLead = java.util.concurrent.Executors.newSingleThreadExecutor()
        val chooseWork = java.util.concurrent.Executors.newFixedThreadPool(4)
        class PreChoice(val pic: DoubleArray, val picMs: Double, val flow: HowToSense.Flow?,
                        val raw: DoubleArray?, val tried: BooleanArray?, val st: HowToSense.Stats?,
                        val flowStatsMs: Double, val totalMs: Double)

        try {
            var f = 0
            while (running && f < maxFrames) {
                val t0 = now()
                stepClock.begin()
                // ---- 1. plan (previous frame's information only).
                val tPlan0 = now()
                val gIdx = pol.baseG; val sBase = pol.baseS
                val plan = if (!newRule) pol.plan() else Duel.Plan(null,
                    if (every) "always" else if (pol.prevTrace) "trace" else "none", null)
                val isoNom = Duel.ISOS[gIdx]
                val phys = minOf(isoNom, analogCeil)
                val ratio = isoNom.toDouble() / phys
                // single / track: the extra image's cell (the previous frame's choice; the first
                // time the shutter neighbour at the base ISO).
                val exCell: Int? = if (!newRule || plan.reason == "none") null else
                    nextExtra?.takeIf { it % 5 != sBase } ?: HowToSense.cell(gIdx, if (sBase + 1 < 5) sBase + 1 else sBase - 1)
                val nbS = if (newRule) exCell?.let { it % 5 } else plan.nb?.let { sBase + it.step }
                // Burst-sum synthesis (naive): a comparison frame takes TWO frames at the shorter
                // shutter of the pair; the longer image is their sum, the shorter the first.
                // laneN = frames per image: lane 0 = base, lane 1 = neighbour / extra.
                // mergeAfterTrace: one read unless the previous base had a weak trace.
                val baseK = if (mergeAfterTrace && !pol.prevTrace) 1 else reads(sBase).second
                val laneN = if (newRule) {
                    if (exCell == null) intArrayOf(baseK)
                    else intArrayOf(baseK, reads(exCell % 5).second)
                } else when (plan.nb) {
                    null -> intArrayOf(1)
                    Duel.Dir.LONG -> intArrayOf(1, 2)
                    Duel.Dir.SHORT -> intArrayOf(2, 1)
                }
                val frameS = if (plan.nb == Duel.Dir.SHORT) nbS!! else sBase
                // Each lane's ISO: the base cell's, or (single / track) the extra cell's.
                val laneIso = IntArray(laneN.size) { a -> if (a == 1 && exCell != null) Duel.ISOS[exCell / 5] else isoNom }
                val lanePhys = IntArray(laneN.size) { minOf(laneIso[it], analogCeil) }
                val laneRatio = DoubleArray(laneN.size) { laneIso[it].toDouble() / lanePhys[it] }
                val laneReadS = IntArray(laneN.size) { a -> if (!newRule) frameS else reads(if (a == 0) sBase else exCell!! % 5).first }
                val shots = if (newRule) (0 until laneN.size).flatMap { a ->
                    List(laneN[a]) { Duel.SHUTTERS_US[laneReadS[a]] to lanePhys[a] } }
                    else List(laneN.maxOrNull()!!) { Duel.SHUTTERS_US[frameS] to phys }
                var planMs = ms(tPlan0)
                // ---- 3. capture: one request, one or two frames at one setting.
                val got = ArrayList<Pair<RawFrame, RawSensorCapturer.RawMeta>>()
                val handle = raw.beginBracketSequence(shots,
                    if (shots.size == 1) android.hardware.camera2.CameraDevice.TEMPLATE_PREVIEW
                    else android.hardware.camera2.CameraDevice.TEMPLATE_STILL_CAPTURE)
                val okCapture = runCatching {
                    for (i in shots.indices) got += raw.takeBracketFrame(handle, i)
                }.isSuccess
                if (!okCapture) {
                    raw.abortBracketSequence(handle)
                    failures++
                    onStatus("Duel: capture failed ($failures)")
                    if (failures >= 5) break
                    continue
                }
                failures = 0
                if (f == 0) writeDecodeCheck()
                val metas = got.map { it.second }
                val frames = got.map { it.first }
                stepClock.captured(metas)
                val tCap = now()
                val captureMs = msBetween(t0, tCap)
                val n = laneN.size
                val frameUs = metas[0].appliedExpUs
                // single / track: lane a's reads, in shot order (base reads first).
                val laneStart = IntArray(n) { a -> if (newRule) laneN.take(a).sum() else 0 }
                val laneMeta = List(n) { a -> metas[laneStart[a]] }
                // Equivalent exposure of each image, and how it was made.
                val imgUs = LongArray(n) { a -> if (newRule) laneMeta[a].appliedExpUs * laneN[a] else frameUs * laneN[a] }
                val gapped = metas[0].frameDurationNs > frameUs * 1_000L + 100_000L
                fun madeBy(a: Int) = if (laneN[a] == 1) "frame" else if (baseMode == "track") "track_sum${laneN[a]}"
                    else "sum${laneN[a]}" + if (gapped) "_gapped" else "_gapfree"

                // ---- 4. detect. naive: base and neighbour formed from the same frames (FIRST_N
                // sums), the same digital residual on each. single / track: each lane from its own
                // reads (track: reads 2..k moved back onto the first), its own ISO. One batch.
                var alignMs = 0.0
                // Tiles the tracking update measures: the map's flow cells, and for the extra lane
                // the previous frame's trace cells too (picture grid -> sensor tiles; 0 and 180
                // degrees map cell for tile, other orientations measure every tile).
                val orient = (frames[0].sensorOrientation % 360 + 360) % 360
                fun sensorTiles(cells: BooleanArray): BooleanArray? = when (orient) {
                    0 -> cells.copyOf()
                    180 -> BooleanArray(HowToSense.N) { t -> cells[HowToSense.N - 1 - t] }
                    else -> null
                }
                val mapTiles = HowToSense.flowCells(map.weights())
                val laneFrames: List<List<RawFrame>> = if (!newRule) emptyList() else (0 until n).map { a ->
                    val rs = frames.subList(laneStart[a], laneStart[a] + laneN[a])
                    if (rs.size == 1) rs else {
                        val ta = now()
                        val cells = if (a == 0) mapTiles else BooleanArray(HowToSense.N) { mapTiles[it] || prevTraceCells[it] }
                        val tiles = sensorTiles(cells)
                        // Each step's work split over alignPool's 4 threads (rows, tiles, tile rows).
                        val pyr = rs.map { fr -> BurstAlign.pyramid(fr.bayer, fr.width, fr.height, alignPool) }
                        val acc = BurstAlign.accumulate((1 until rs.size).map { k -> BurstAlign.step(pyr[k - 1], pyr[k], alignPool, tiles) })
                        val moved = listOf(rs[0]) + acc.withIndex().map { (k, m) ->
                            val fr = rs[k + 1]
                            RawFrame(BurstAlign.moveBack(fr.bayer, fr.width, fr.height, m, alignPool), fr.width, fr.height,
                                fr.cfaPattern, fr.maxDn, fr.sensorOrientation, fr.whiteBalance, fr.cameraToSrgb)
                        }
                        alignMs += ms(ta)
                        moved
                    }
                }
                val tensor = if (newRule) src.formLanesTensor(laneFrames, laneRatio)
                    else src.formExplicitBurstTensor(frames, laneN, DoubleArray(n) { ratio })
                stepClock.formed()
                // ---- 2a. How-to-Sense's part that needs no detection, started before the
                // detector and joined at 2: the base picture, its stats on every grid cell (the
                // choice reads only weighted cells, whose values do not depend on which others are
                // computed), and the speeds of the cells the map flows on before this frame's
                // detections. Cells those detections add are measured at 2; each cell's speed is
                // its own, so the choice is exactly the serial one's.
                val mp0 = tensor.batch.transforms[0]
                val top = mp0.padY.toInt()
                val curCell = HowToSense.cell(gIdx, sBase)
                // The base picture's own cell: one read of a k-read cell is the read shutter's cell.
                val picCell = if (newRule && laneN[0] < reads(sBase).second) HowToSense.cell(gIdx, reads(sBase).first) else curCell
                val expo = HowToSense.exposure(picCell)
                val ts = metas[0].timestamp
                val pp = prevPic
                val flowGain = expo / prevExpo
                val flowDt = (ts - prevTs) / 1e9
                val wBefore = map.weights()
                val pre = chooseLead.submit(java.util.concurrent.Callable {
                    val tPre0 = now()
                    val rgb = tensorRgbRows(tensor, 0, top)
                    val pic = DoubleArray(HowToSense.W * HowToSense.H)
                    val band = HowToSense.H / 4
                    val picJobs = (1 until 4).map { j ->
                        chooseWork.submit(Runnable { HowToSense.pictureRows(rgb, pic, j * band until (j + 1) * band) })
                    }
                    HowToSense.pictureRows(rgb, pic, 0 until band)
                    picJobs.forEach { it.get() }
                    val picMs = ms(tPre0)
                    // gyro: no flow, so stats (and a choice) from the first frame on.
                    if (pp == null && !gyroSpeed) PreChoice(pic, picMs, null, null, null, null, 0.0, ms(tPre0)) else {
                        val tFs0 = now()
                        val flow = if (gyroSpeed) null else HowToSense.Flow(pp!!, flowGain, pic, flowDt)
                        val tried = if (gyroSpeed) BooleanArray(HowToSense.N) else HowToSense.flowCells(wBefore)
                        val cells = (0 until HowToSense.N).filter { tried[it] }
                        val raw = DoubleArray(HowToSense.N) { Double.NaN }
                        val jobs = if (flow == null) emptyList() else (0 until 3).map { j ->
                            chooseWork.submit(Runnable { for (i in j until cells.size step 3) raw[cells[i]] = flow.cellSpeed(cells[i]) })
                        }
                        // Stats in two halves of the grid, one on the fourth worker; each grid
                        // cell's values are its own, so the halves join without a change.
                        val upperHalf = BooleanArray(HowToSense.N) { it < HowToSense.N / 2 }
                        val lowerJob = chooseWork.submit(java.util.concurrent.Callable {
                            HowToSense.stats(pic, picCell, BooleanArray(HowToSense.N) { !upperHalf[it] })
                        })
                        val upper = HowToSense.stats(pic, picCell, upperHalf)
                        val lower = lowerJob.get()
                        fun join(a: Array<DoubleArray>, b: Array<DoubleArray>) =
                            Array(25) { c -> DoubleArray(HowToSense.N) { k -> if (upperHalf[k]) a[c][k] else b[c][k] } }
                        val st = HowToSense.Stats(join(upper.bright, lower.bright), join(upper.clip, lower.clip))
                        jobs.forEach { it.get() }
                        PreChoice(pic, picMs, flow, raw, tried, st, ms(tFs0), ms(tPre0))
                    }
                })
                val dets = tfl.detectTensorBatchOptimized(tensor.batch)
                stepClock.detected()
                val inferMs = tfl.lastRunMs + tfl.lastDecodeMs
                val formMs = ms(tCap) - inferMs
                val samplers = (0 until n).map { a ->
                    if (newRule) com.example.activeperception.acquire.RawBoxSampler(laneFrames[a][0], metas[0].blackLevels,
                        metas[0].white.toDouble(), laneFrames[a].drop(1))
                    else com.example.activeperception.acquire.RawBoxSampler(frames[0], metas[0].blackLevels,
                        metas[0].white.toDouble(), frames.subList(1, laneN[a]))
                }
                val per = (0 until n).map { a ->
                    V.perImage(dets[a].filter { it.confidence >= 0.05f }.map { d ->
                        V.D(d.confidence.toDouble(), DoubleArray(4) { d.xyxy[it].toDouble() }, d.classId)
                    })
                }

                // ---- 5. output; 6-7. learn and move (two images only).
                var flowMs = 0.0
                var fusionMs = 0.0
                var wl: IntArray? = null
                val flowLog = JSONArray()
                // The neighbour's map detections and traces at the base's time.
                var nbMapB: List<DoubleArray> = emptyList()
                var nbWeakB: List<V.D> = emptyList()
                var nbAligned = false
                // Each base-time box's shift to the neighbour's time, logged so a replay can redo discord.
                val shiftB = java.util.IdentityHashMap<DoubleArray, DoubleArray>()
                val clusters: List<V.Cluster>
                if (n == 1) {
                    clusters = emptyList()
                } else if (per[0].out.isEmpty() && per[1].out.isEmpty()) {
                    // No car in either image: nothing to align, fuse or count (0:0). The
                    // flow pyramids alone cost ~7 ms a frame, so they are skipped.
                    clusters = emptyList()
                    wl = intArrayOf(0, 0)
                    pol.afterCompare(plan.nb, 0, 0)
                    nbWeakB = per[1].weak
                } else {
                    val tFlow0 = now()
                    val mp = tensor.batch.transforms[0]
                    val grayB = SparseFlow.pyramid(tensorGrayHalf(tensor, 0))
                    val grayN = SparseFlow.pyramid(tensorGrayHalf(tensor, 1))
                    /** Median per-axis displacement (detector-input px) of [box]'s content from
                     *  image [from] to image [to], and how many points it rests on. */
                    fun shiftOf(box: DoubleArray, from: List<SparseFlow.Img>, to: List<SparseFlow.Img>): DoubleArray {
                        val gx0 = (box[0] * mp.scale + mp.padX) / 2; val gy0 = (box[1] * mp.scale + mp.padY) / 2
                        val gx1 = (box[2] * mp.scale + mp.padX) / 2; val gy1 = (box[3] * mp.scale + mp.padY) / 2
                        // 4 points a box (was 8): the median of 4 holds, at half the tracking.
                        val pts = SparseFlow.corners(from[0], gx0, gy0, gx1, gy1, 4)
                        if (pts.isEmpty()) return doubleArrayOf(0.0, 0.0, 0.0)
                        // track(prev, cur): where cur's points sit in prev, as prev - cur.
                        val tr = SparseFlow.track(to, from, pts).filterNotNull()
                        if (tr.isEmpty()) return doubleArrayOf(0.0, 0.0, 0.0)
                        return doubleArrayOf(median(tr.map { it[0] }) * 2.0 / mp.scale,
                            median(tr.map { it[1] }) * 2.0 / mp.scale, tr.size.toDouble())
                    }
                    fun moved(b: DoubleArray, s: DoubleArray) =
                        doubleArrayOf(b[0] + s[0], b[1] + s[1], b[2] + s[0], b[3] + s[1])
                    // Neighbour boxes to the base's time, each by the flow inside it. Only the cars
                    // (out) and the weak boxes near a car are tracked; every other weak box never
                    // meets a cluster, so it takes the cars' median shift instead of its own.
                    val shiftNb = java.util.IdentityHashMap<V.D, DoubleArray>()
                    fun logShift(d: V.D, sh: DoubleArray, tracked: Boolean) {
                        flowLog.put(JSONObject().put("nb_box", jsonBox(d.box)).put("dx", sh[0])
                            .put("dy", sh[1]).put("n_pts", sh[2].toInt()).put("tracked", tracked))
                    }
                    for (d in per[1].out) shiftNb[d] = shiftOf(d.box, grayN, grayB).also { logShift(d, it, true) }
                    val trackedShifts = shiftNb.values.filter { it[2] > 0 }
                    val medianShift = if (trackedShifts.isEmpty()) doubleArrayOf(0.0, 0.0, 0.0)
                        else doubleArrayOf(median(trackedShifts.map { it[0] }), median(trackedShifts.map { it[1] }), 0.0)
                    val carBoxes = per[0].out.map { it.box } + per[1].out.map { it.box }
                    for (d in per[1].low) {
                        if (shiftNb.containsKey(d)) continue
                        val same = per[1].out.firstOrNull { it.box.contentEquals(d.box) }
                        shiftNb[d] = when {
                            same != null -> shiftNb[same]!!
                            carBoxes.any { V.iou(it, d.box) >= 0.1 } -> shiftOf(d.box, grayN, grayB).also { logShift(d, it, true) }
                            else -> medianShift.also { logShift(d, it, false) }
                        }
                    }
                    fun toBase(d: V.D) = V.D(d.conf, moved(d.box, shiftNb[d]!!), d.cls)
                    val nbOutB = per[1].out.map(::toBase)
                    val nbLowB = per[1].low.map(::toBase)
                    // Base-time boxes to the neighbour's time; fusion and discord ask for the same
                    // boxes, so each is tracked once. A box that came from the neighbour goes back
                    // by its own shift, untracked.
                    per[1].out.forEachIndexed { i, d ->
                        val sh = shiftNb[d]!!; shiftB[nbOutB[i].box] = doubleArrayOf(-sh[0], -sh[1], sh[2])
                    }
                    fun toNb(b: DoubleArray) = moved(b, shiftB.getOrPut(b) { shiftOf(b, grayB, grayN) })
                    nbWeakB = per[1].weak.map(::toBase)
                    nbAligned = true
                    // Map boxes are the neighbour's raw detections: the shift of the car box each
                    // belongs to, else the median.
                    nbMapB = dets[1].filter { it.classId in V.VEH && it.confidence >= V.OUT_THR }.map { d ->
                        val b = DoubleArray(4) { d.xyxy[it].toDouble() }
                        val own = per[1].out.maxByOrNull { V.iou(it.box, b) }?.takeIf { V.iou(it.box, b) >= 0.5 }
                        moved(b, own?.let { shiftNb[it] } ?: medianShift)
                    }
                    flowMs = ms(tFlow0)
                    val tFuse0 = now()
                    clusters = V.fuse(listOf(
                        V.FuseImage(per[0].out, per[0].low) { box -> samplers[0].satFrac(box, laneRatio[0], Duel.SAT_SITES) },
                        V.FuseImage(nbOutB, nbLowB) { box -> samplers[1].satFrac(toNb(box), laneRatio[1], Duel.SAT_SITES) }))
                    fusionMs = ms(tFuse0)
                    val tLearn0 = now()
                    wl = Duel.discord(clusters.filter { it.status == "kept" }.map { it.box },
                        per[0].out, per[1].out, ::toNb)
                    pol.afterCompare(plan.nb, wl[0], wl[1])
                    planMs += ms(tLearn0)
                }
                val kept = clusters.filter { it.status == "kept" }
                val outDets = if (n == 1) per[0].out.map { d ->
                    Detection(FloatArray(4) { d.box[it].toFloat() }, d.conf.toFloat(), d.cls)
                } else kept.map { c ->
                    Detection(FloatArray(4) { c.box[it].toFloat() }, c.evidence.toFloat(), c.cls)
                }
                // Two-trace rule, recorded only: a base trace with a neighbour trace at the same
                // place (IoU >= .3, the neighbour at the base's time) that no output box covers.
                val twoTrace = JSONArray()
                if (n == 2) {
                    val added = ArrayList<DoubleArray>()
                    for (t in per[0].weak) {
                        val hit = nbWeakB.filter { V.iou(t.box, it.box) >= V.PLACE_IOU }
                        if (hit.isEmpty() || kept.any { V.iou(t.box, it.box) >= V.PLACE_IOU } ||
                            added.any { V.iou(t.box, it) >= V.PLACE_IOU }) continue
                        added += t.box
                        twoTrace.put(JSONObject().put("xyxy", jsonBox(t.box)).put("conf_base", t.conf)
                            .put("conf_nb", hit.maxOf { it.conf }).put("aligned", nbAligned))
                    }
                }
                val tOutputNs = StepClock.nowNs()

                // ---- 2 (for the next frame). How-to-Sense: the next base from this base picture,
                // the speeds since the previous base and the object map (this frame included).
                val tChoose0 = now()
                fun toPic(b: DoubleArray) = doubleArrayOf(b[0] * mp0.scale + mp0.padX, b[1] * mp0.scale + mp0.padY - top,
                    b[2] * mp0.scale + mp0.padX, b[3] * mp0.scale + mp0.padY - top)
                for (d in dets[0]) if (d.classId in V.VEH && d.confidence >= V.OUT_THR)
                    map.add(toPic(DoubleArray(4) { d.xyxy[it].toDouble() }))
                for (b in nbMapB) map.add(toPic(b))
                val tWait0 = now()
                val pc = pre.get()
                val waitMs = ms(tWait0)
                val pic = pc.pic
                val choiceNote = JSONObject().put("from_frame", f)
                var moved = false
                // gyro: the rotation over this base image's reads, one speed field for every map.
                val gyroMean = if (!gyroSpeed) null else {
                    val last = metas[(if (newRule) laneN[0] else 1) - 1]
                    gyroWindow.mean(ts, last.timestamp + last.appliedExpUs * 1_000L)
                }
                val gyroField = gyroMean?.let { HowToSense.gyroSpeeds(it.first, map.sizes()) }
                if (gyroMean != null) choiceNote.put("gyro", JSONObject().put("w", JSONArray(gyroMean.first.toList()))
                    .put("samples", gyroMean.second))
                if (pp == null && !gyroSpeed) {
                    choiceNote.put("rule", "no previous base: keep")
                } else {
                    val wgt = map.weights()
                    // Cells this frame's detections brought into the flow set (lk only).
                    val sel = if (gyroSpeed) BooleanArray(HowToSense.N) else HowToSense.flowCells(wgt)
                    val late = (0 until HowToSense.N).filter { sel[it] && !pc.tried!![it] }
                    val tLate0 = now()
                    for (k in late) pc.raw!![k] = pc.flow!!.cellSpeed(k)
                    val lateMs = ms(tLate0)
                    val (speed, nMeasured, nTried) = if (gyroField != null) Triple(gyroField, HowToSense.N, 0)
                        else HowToSense.speedForMap(pc.raw!!, wgt)
                    val ch = HowToSense.choose(curve, pc.st!!, speed, wgt, map.sizes(), curCell, blurDen)
                    choiceNote.put("ms_parts", JSONObject().put("picture", pc.picMs)
                        .put("speed_stats", pc.flowStatsMs).put("background", pc.totalMs)
                        .put("wait", waitMs).put("late_cells", late.size).put("late", lateMs))
                        .put("flow_cells_tried", nTried)
                    moved = ch.next != curCell
                    pol.baseG = ch.next / 5
                    pol.baseS = ch.next % 5
                    choiceNote.put("rule", "argmax E, move if the gain exceeds the threshold")
                        .put("e", JSONArray(ch.e.toList()))
                        .put("best", JSONObject().put("iso", Duel.ISOS[ch.best / 5])
                            .put("shutter_us", Duel.SHUTTERS_US[ch.best % 5]))
                        .put("e_gain", ch.e[ch.best] - ch.e[curCell]).put("threshold", ch.threshold)
                        .put("moved", moved)
                        .put("speed_median", median(speed.filter { !it.isNaN() }))
                        .put("speed_cells", JSONObject().put("needed", wgt.count { it > 0.0 }).put("measured", nMeasured))
                        .put("dt_ms", (ts - prevTs) / 1e6).put("map_total", map.total)
                }
                // single / track: the next frame's extra cell from this frame's base traces (else
                // the map), away from the next base's shutter.
                if (newRule) {
                    val st = pc.st
                    if ((pp == null && !gyroSpeed) || st == null) {
                        nextExtra = null
                        choiceNote.put("extra_next", JSONObject().put("rule", "no stats yet: the shutter neighbour"))
                    } else {
                        val tm = HowToSense.ObjectMap()
                        for (t in per[0].weak) tm.add(toPic(t.box))
                        val fromTraces = tm.total > 0
                        val wT = if (fromTraces) tm.weights() else map.weights()
                        val speedT = gyroField ?: run {
                            val selT = HowToSense.flowCells(wT)
                            // Speeds already measured: the background's cells and the map's late cells.
                            val done = pc.tried!!.copyOf()
                            val selMap = HowToSense.flowCells(map.weights())
                            for (k in 0 until HowToSense.N) if (selMap[k]) done[k] = true
                            for (k in 0 until HowToSense.N) if (selT[k] && !done[k]) pc.raw!![k] = pc.flow!!.cellSpeed(k)
                            HowToSense.speedForMap(pc.raw!!, wT).first
                        }
                        val eT = HowToSense.choose(curve, st, speedT, wT, map.sizes(), curCell, blurDen).e
                        val nb = (0 until 25).filter { it % 5 != pol.baseS }.maxByOrNull { eT[it] }!!
                        nextExtra = nb
                        choiceNote.put("extra_next", JSONObject().put("cell", nb).put("iso", Duel.ISOS[nb / 5])
                            .put("shutter_us", Duel.SHUTTERS_US[nb % 5]).put("weights", if (fromTraces) "traces" else "map")
                            .put("n_traces", per[0].weak.size).put("e", JSONArray(eT.toList())))
                    }
                }
                prevPic = pic; prevExpo = expo; prevTs = ts
                val chooseMs = ms(tChoose0)
                choiceNote.put("ms", chooseMs)
                planMs += chooseMs
                // ---- 8. record for the next plan.
                val trace = per[0].weak.isNotEmpty()
                pol.prevTrace = trace
                prevTraceCells = BooleanArray(HowToSense.N).also { cells ->
                    for (t in per[0].weak) {
                        val b = toPic(t.box)
                        for (gy in maxOf(0, (b[1] / HowToSense.CS).toInt())..minOf(HowToSense.GY - 1, (b[3] / HowToSense.CS).toInt()))
                            for (gx in maxOf(0, (b[0] / HowToSense.CS).toInt())..minOf(HowToSense.GX - 1, (b[2] / HowToSense.CS).toInt()))
                                cells[gy * HowToSense.GX + gx] = true
                    }
                }
                val nothing = per[0].out.isEmpty() && per[0].weak.isEmpty()
                nothingRun = if (nothing) nothingRun + 1 else 0
                stepClock.decided()
                val totalMs = ms(t0)

                // ---- records (spec 5).
                val roles = if (n == 1) listOf("base") else listOf("base", "neighbor")
                for (a in 0 until n) {
                    val arr = JSONArray()
                    for (d in dets[a]) {
                        if (d.confidence < 0.05f) continue
                        val box = DoubleArray(4) { d.xyxy[it].toDouble() }
                        arr.put(JSONObject().put("xyxy", jsonBox(box)).put("conf", d.confidence.toDouble())
                            .put("class", d.classId).put("sat", samplers[a].satFrac(box, laneRatio[a], Duel.SAT_SITES)))
                    }
                    val m = if (newRule) laneMeta[a] else metas[0]
                    logger.jsonl("candidate_dets", JSONObject().put("frame", f).put("role", roles[a])
                        .put("made_by", madeBy(a)).put("n_frames", laneN[a])
                        .put("iso", laneIso[a]).put("analog_gain", m.appliedIso).put("analog_gain_req", m.requestedIso)
                        .put("digital_gain", laneRatio[a]).put("exposure_us", imgUs[a])
                        .put("frame_exposure_us", m.appliedExpUs).put("frame_exposure_us_req", m.requestedExpUs)
                        .put("sensor_ts", m.timestamp)
                        .put("dets", arr))
                }
                // One noise profile per captured frame (the HAL reports it per frame).
                metas.forEachIndexed { i, m ->
                    logger.jsonl("noise_profile", JSONObject().put("frame", f).put("capture", i)
                        .put("iso", isoNom).put("analog_gain", m.appliedIso).put("exposure_us", m.appliedExpUs)
                        .put("noise_profile", m.noiseProfile?.let { JSONArray(it.toList()) } ?: JSONObject.NULL))
                }
                val outArr = JSONArray(); val dropArr = JSONArray()
                if (n == 1) for (d in per[0].out) outArr.put(JSONObject().put("xyxy", jsonBox(d.box))
                    .put("evidence", d.conf).put("class", d.cls).put("from", "base"))
                for (c in clusters) {
                    val o = JSONObject().put("xyxy", jsonBox(c.box)).put("evidence", c.evidence)
                        .put("peak", c.peak).put("class", c.cls).put("n_pic", c.nPic)
                        .put("r", JSONArray(c.r.toList())).put("w", JSONArray(c.w.toList()))
                    shiftB[c.box]?.let { s -> o.put("to_nb", JSONArray(listOf(s[0], s[1], s[2]))) }
                    o.put("out", c.status == "kept" && (newRule || c.evidence >= V.OUT_THR))
                    if (c.status == "kept") outArr.put(o) else dropArr.put(o.put("reason", c.status))
                }
                logger.jsonl("dets", JSONObject().put("frame", f).put("method", mode)
                    .put("roles", JSONArray(roles)).put("dets", outArr).put("dropped", dropArr)
                    .put("nb_flow", flowLog).put("two_trace", twoTrace))
                fun votes(d: Duel.Dir) = JSONArray(listOf(pol.w[d.ordinal], pol.l[d.ordinal]))
                logger.jsonl("decisions", JSONObject().put("frame", f).put("mode", mode)
                    .put("info_from_frame", if (f == 0) JSONObject.NULL else f - 1).put("depth", 1)
                    .put("plan", JSONObject().put("reason", plan.reason)
                        .put("nb_dir", plan.nb?.key ?: JSONObject.NULL)
                        .put("extra_cell", exCell ?: JSONObject.NULL).put("align_ms", alignMs)
                        .put("base_reads", laneN[0]).put("pic_cell", picCell)
                        .put("thompson_draws", plan.draws?.let { dr ->
                            JSONObject().apply { for ((k, v) in dr) put(k.key, v) } } ?: JSONObject.NULL))
                    .put("base", JSONObject().put("g_req", isoNom).put("g_analog_req", phys)
                        .put("g_applied", metas[0].appliedIso).put("digital", ratio)
                        .put("s_req", Duel.SHUTTERS_US[sBase]).put("s_applied", imgUs[0]))
                    .put("base_choice", choiceNote)
                    .put("frames", JSONObject().put("n", shots.size).put("exposure_us_req", Duel.SHUTTERS_US[frameS])
                        .put("exposure_us_applied", JSONArray(metas.map { it.appliedExpUs }))
                        .put("frame_duration_ns", metas[0].frameDurationNs).put("gapped", shots.size > 1 && gapped))
                    .put("images", JSONArray((0 until n).map { a ->
                        JSONObject().put("role", roles[a]).put("made_by", madeBy(a)).put("n_frames", laneN[a])
                            .put("exposure_us", imgUs[a])
                            .put("iso", laneIso[a]).put("analog", (if (newRule) laneMeta[a] else metas[0]).appliedIso)
                            .put("digital", laneRatio[a]) }))
                    .put("discord", wl?.let { JSONObject().put("w_t", it[0]).put("l_t", it[1]) } ?: JSONObject.NULL)
                    .put("votes_after", JSONObject().put("short", votes(Duel.Dir.SHORT)).put("long", votes(Duel.Dir.LONG)))
                    .put("p_better", JSONObject().put("short", pol.pBetterNow(Duel.Dir.SHORT))
                        .put("long", pol.pBetterNow(Duel.Dir.LONG)))
                    .put("move", if (moved) JSONObject().put("from_iso", isoNom).put("from_s", Duel.SHUTTERS_US[sBase])
                        .put("to_iso", Duel.ISOS[pol.baseG]).put("to_s", Duel.SHUTTERS_US[pol.baseS]) else JSONObject.NULL)
                    .put("next_base", JSONObject().put("iso", Duel.ISOS[pol.baseG]).put("shutter_us", Duel.SHUTTERS_US[pol.baseS]))
                    .put("trace", trace).put("n_weak", per[0].weak.size).put("n_cars", per[0].out.size)
                    .put("nothing", nothing).put("nothing_run", nothingRun))
                val lastEnd = metas.maxOf { it.timestamp + it.appliedExpUs * 1_000L }
                logger.row("duel_frames", listOf(f, n, shots.size, plan.reason, isoNom, Duel.SHUTTERS_US[sBase],
                    nbS?.let { Duel.SHUTTERS_US[it] } ?: "", metas[0].timestamp, metas.getOrNull(1)?.timestamp ?: "",
                    lastEnd, tOutputNs, "%.1f".format(captureMs), "%.1f".format(formMs),
                    "%.1f".format(flowMs), "%.1f".format(inferMs), "%.1f".format(fusionMs), "%.1f".format(chooseMs),
                    metas[0].applyDelayFrames ?: "", ExperimentSession.runLap, if (nothing) 1 else 0, nothingRun,
                    if (moved) Duel.ISOS[pol.baseG] else "", if (moved) Duel.SHUTTERS_US[pol.baseS] else ""))

                val bmp = src.selectedTensorBitmap(tensor, 0)
                val path = saveImage("${frameName(f)}_base", bmp)
                if (n > 1 && saveImages) saveImage("${frameName(f)}_nb_${plan.nb?.key ?: "extra"}", src.selectedTensorBitmap(tensor, 1))
                logFrame(f, mode, lattice.cell(gIdx, sBase), isoNom, Duel.SHUTTERS_US[sBase], n, shots.size > 1,
                    formMs, inferMs, totalMs, outDets, path,
                    tieBreak = plan.reason, applyBoost = false, captureMs = captureMs,
                    v3Extra = listOf(phys, per[0].weak.maxOfOrNull { it.conf }?.let { "%.4f".format(it) } ?: "",
                        n - 1, plan.reason, plan.nb?.key ?: "", "", "", n, shots.size,
                        metas[0].timestamp, metas.getOrNull(1)?.timestamp ?: "", lastEnd, tOutputNs,
                        "%.1f".format(flowMs), "%.1f".format(fusionMs), "%.1f".format(planMs)),
                    writeDetsLine = false, metaOverride = metas[0])
                runCatching { onFrame(bmp, src.detectionsForTensorPreview(outDets, tensor, 0),
                    isoNom, Duel.SHUTTERS_US[sBase]) }
                onStatus("Duel[${if (every) "every" else "trace"}] f=$f ISO$isoNom 1/${1_000_000 / Duel.SHUTTERS_US[sBase]} " +
                    "${plan.reason}${plan.nb?.let { " vs ${it.key}" } ?: ""} " +
                    "${wl?.let { "w${it[0]} l${it[1]} " } ?: ""}" +
                    "${if (moved) "→ISO${Duel.ISOS[pol.baseG]} 1/${HowToSense.DENS[pol.baseS]} " else ""}" +
                    "${"%.0f".format(totalMs)}ms")
                f++
            }
        } finally {
            runCatching { chooseLead.shutdownNow(); chooseWork.shutdownNow(); alignPool.shutdownNow() }
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown() }
        }
        endPass()
    }

    /**
     * Read noise per analog gain, measured once per device with the LENS COVERED: for each
     * gain, [framesPerGain] dark frames; per raw pixel (unbinned, sensor centre crop) the
     * standard deviation over frames, averaged as RMS over pixels with hot pixels excluded.
     * Also the same on decoded sites (mean of 4 pixels) for reference. Writes
     * read_noise.json to the run and, only when every gain was measured (a stopped run must
     * not replace a full table), to the app files dir, where v3cause reads it.
     */
    fun runReadNoise(onStatus: (String) -> Unit, framesPerGain: Int = 20, exposureUs: Int = 16_667) {
        startPass("readnoise", isGtReference = false, withFrames = false, methodParams = JSONObject()
            .put("note", "lens covered").put("frames_per_gain", framesPerGain)
            .put("exposure_us", exposureUs).put("crop_px", 512).put("site_crop", 256))
        logger.csv("readnoise", listOf("gain_req", "gain_applied", "n_frames", "n_site_frames",
            "exposure_us", "rn_pixel_dn", "rn_site_dn", "offset_dn", "fpn_dn", "hot_frac"))
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        val ceil = v2AnalogCeil()
        val gains = listOf(raw.sensorIsoMin, 100, 200, 400, 800, ceil)
            .filter { it in raw.sensorIsoMin..ceil }.distinct().sorted()
        class Row(val gain: Int, val applied: Int, val n: Int, val ns: Int, val rn: Double,
                  val rnSite: Double, val offset: Double, val fpn: Double, val hot: Double)
        val rows = ArrayList<Row>()
        /** RMS over pixels of the temporal std, hot pixels (> 25x the median variance) out. */
        fun temporal(stack: List<IntArray>): DoubleArray {
            if (stack.size < 2) return doubleArrayOf(Double.NaN, Double.NaN, Double.NaN, Double.NaN)
            val m = stack[0].size
            val varr = DoubleArray(m); val mean = DoubleArray(m)
            for (p in 0 until m) {
                var s = 0.0; var s2 = 0.0
                for (fr in stack) { val v = fr[p].toDouble(); s += v; s2 += v * v }
                val mu = s / stack.size
                mean[p] = mu
                varr[p] = (s2 - stack.size * mu * mu) / (stack.size - 1)
            }
            val med = varr.sorted()[m / 2].coerceAtLeast(1e-9)
            val good = (0 until m).filter { varr[it] <= 25 * med }
            val rnv = kotlin.math.sqrt(good.sumOf { varr[it] } / good.size)
            val off = good.sumOf { mean[it] } / good.size
            val fpn = kotlin.math.sqrt(good.sumOf { (mean[it] - off) * (mean[it] - off) } / good.size)
            return doubleArrayOf(rnv, off, fpn, 1.0 - good.size.toDouble() / m)
        }
        try {
            for (g in gains) {
                if (!running) break
                val crops = java.util.Collections.synchronizedList(ArrayList<IntArray>())
                val applied = java.util.Collections.synchronizedList(ArrayList<Int>())
                raw.rawTap = RawSensorCapturer.RawTap(512, 512) { crop, meta ->
                    if (kotlin.math.abs(meta.appliedIso - g) <= maxOf(8, g / 100)) {
                        crops.add(crop); applied.add(meta.appliedIso)
                    }
                }
                val sites = ArrayList<IntArray>()
                var tries = 0
                while (running && crops.size < framesPerGain && tries < framesPerGain * 3) {
                    tries++
                    val fr = runCatching { raw.captureFast(exposureUs, g, 1) }.getOrNull() ?: continue
                    if (fr.isEmpty()) continue
                    val frame = fr[0]
                    val n = 256
                    val x0 = ((frame.width - n) / 2) and 1.inv(); val y0 = ((frame.height - n) / 2) and 1.inv()
                    sites += IntArray(n * n) { i -> frame.bayer[(y0 + i / n) * frame.width + x0 + i % n] }
                    onStatus("read noise ISO $g: ${crops.size}/$framesPerGain (cover the lens)")
                }
                raw.rawTap = null
                val px = temporal(crops.toList())
                val st = temporal(sites)
                val ap = applied.toList().sorted().let { if (it.isEmpty()) -1 else it[it.size / 2] }
                val row = Row(g, ap, crops.size, sites.size, px[0], st[0], px[1], px[2], px[3])
                rows += row
                logger.row("readnoise", listOf(g, ap, row.n, row.ns, exposureUs,
                    "%.4f".format(row.rn), "%.4f".format(row.rnSite), "%.4f".format(row.offset),
                    "%.4f".format(row.fpn), "%.5f".format(row.hot)))
            }
        } finally {
            raw.rawTap = null
            runCatching { raw.stopFastCapture() }
        }
        val j = JSONObject().put("device_model", Build.MODEL).put("measured_at_ms", System.currentTimeMillis())
            .put("exposure_us", exposureUs).put("frames_per_gain", framesPerGain)
            .put("gains_req", JSONArray(rows.map { it.gain })).put("gains_applied", JSONArray(rows.map { it.applied }))
            .put("rn_dn", JSONArray(rows.map { if (it.rn.isNaN()) JSONObject.NULL else it.rn }))
            .put("rn_site_dn", JSONArray(rows.map { if (it.rnSite.isNaN()) JSONObject.NULL else it.rnSite }))
            .put("offset_dn", JSONArray(rows.map { if (it.offset.isNaN()) JSONObject.NULL else it.offset }))
            .put("fpn_dn", JSONArray(rows.map { if (it.fpn.isNaN()) JSONObject.NULL else it.fpn }))
            .put("hot_frac", JSONArray(rows.map { if (it.hot.isNaN()) JSONObject.NULL else it.hot }))
            .put("n_frames", JSONArray(rows.map { it.n }))
            .put("complete", rows.size == gains.size && rows.all { it.n >= 2 })
        runCatching { java.io.File(logger.dir, ReadNoiseTable.FILE).writeText(j.toString(2)) }
        if (j.getBoolean("complete")) {
            runCatching { appFilesDir?.let { java.io.File(it, ReadNoiseTable.FILE).writeText(j.toString(2)) } }
        }
        onStatus("read noise: " + rows.joinToString(" ") { "ISO${it.gain}=${"%.2f".format(it.rn)}DN" })
        endPass()
    }

    // ---------- Continuous v2 (S26U): selection-following analog base ----------

    /** Nominal rungs of the 5x5 (gain x shutter) space. Every rung is captured at
     *  min(rung, analog ceiling); only the 1600 rung carries a digital residual (x1.33 on
     *  a 1200 capture). Consecutive shutter rungs are exact x2, so any window row is a
     *  same-ISO FIRST_N burst sum (1/2/4 frames) of the window-min exposure. */
    /** Session presets shift the 5-rung gain ladder's ANCHOR, not its width: the dark end
     *  is reachable only through ISO (shutter caps at 1/30), while the bright end is the
     *  shutter's job — so a night ladder pushes up without losing anything below. Rungs
     *  above the device's analog ceiling are digital-extension rungs (realized as
     *  ceiling-analog x residual); residuals are recorded per run. */
    private val v2Sessions = linkedMapOf(
        "indoor" to intArrayOf(100, 200, 400, 800, 1600),
        "outdoor_day" to intArrayOf(100, 200, 400, 800, 1600),
        "dim" to intArrayOf(200, 400, 800, 1600, 3200),
        "outdoor_night" to intArrayOf(400, 800, 1600, 3200, 6400)
    )
    /** Older tags from earlier notes keep working (walk = parking-lot dim, vehicle_* =
     *  outdoor_*): the session name doubles as the run's condition label in the manifest,
     *  so the canonical tags are scene-based. */
    private val v2SessionAliases = mapOf(
        "walk" to "dim", "vehicle_night" to "outdoor_night", "vehicle_day" to "outdoor_day")
    @Volatile private var v2SessionTag = "indoor"
    /** The rig this run rode (limo / car / rayneo), recorded in every manifest so a mixed
     *  pile of runs can be split by platform without parsing directory names. */
    @Volatile var platformTag: String = ""
    /** Two-phone pairing state. A drive is only interpretable if you can tell WHICH phone
     *  produced a run and WHICH block it belongs to; car_v1 recorded none of it, and the
     *  LEFT/RIGHT roles had to be recovered afterwards from an accident of fuel-gauge
     *  quantisation. Defaults mean "not a playlist run" rather than "unknown". */
    @Volatile var driveRole: String = ""
    @Volatile var blockSeconds: Int = -1
    @Volatile var blockIndex: Long = -1L
    @Volatile var playlistRepeats: Int = -1
    @Volatile var playlistRows: String = ""
    /** Stable per-install id, so two units of the same model are distinguishable. */
    @Volatile var deviceId: String = ""
    /** The v2 lattice as a Grid, so the space-generic baselines (PhysSweep, ShinNM,
     *  NeuralAE snap) can search the SAME space Prop-C lives on. Boost 1: v2 has no
     *  digital-boost concept — nominal ISO is the label. */
    @Volatile private var v2SpaceCur = Grid(
        gains = v2Sessions["indoor"]!!,
        exposuresUs = intArrayOf(4167, 8333, 16667, 33333, 66667),
        digitalBoost = 1.0
    )

    /** Select the session ladder before a run starts (per-run pipelines and manifests
     *  read it once at startPass). Unknown tags keep the current session. */
    fun setV2Session(rawTag: String) {
        val tag = v2SessionAliases[rawTag] ?: rawTag
        val gains = v2Sessions[tag] ?: return
        v2SessionTag = tag
        v2SpaceCur = Grid(gains = gains,
            exposuresUs = intArrayOf(4167, 8333, 16667, 33333, 66667), digitalBoost = 1.0)
    }

    private val v2GainRungs: IntArray get() = v2SpaceCur.gains
    private val v2ShutterRungsUs = intArrayOf(4167, 8333, 16667, 33333, 66667)
    private fun v2Cell(gi: Int, sj: Int) = gi * v2ShutterRungsUs.size + sj

    /** Per-rung digital residual (nominal / analog-realized) for the manifest. */
    private fun v2ResidualsJson(): JSONArray {
        val ceil = v2AnalogCeil()
        val arr = JSONArray()
        for (r in v2GainRungs) arr.put(
            "%.4f".format(r.toDouble() / minOf(r, ceil)).toDouble())
        return arr
    }
    private fun v2AnalogCeil() = if (raw.maxAnalogIso > 0) raw.maxAnalogIso else raw.sensorIsoMax

    /** Physical visit of one v2 cell, realized exactly as Prop-C realizes it: capture at
     *  the analog-clamped ISO, form one lane with the nominal/physical residual (only the
     *  1600 rung has one). Returns tensor + detections, or null when capture fails. */
    private fun FastPipeline.captureV2Cell(
        gainNominal: Int, expUs: Int
    ): Pair<Exp21TensorResult, List<Detection>>? {
        val phys = minOf(gainNominal, v2AnalogCeil())
        val frames = capture(expUs, phys, 1)
        if (frames.isEmpty()) return null
        stepClock.captured(raw.lastMeta)
        val tensor = source.formExplicitGainsTensor(frames[0],
            doubleArrayOf(gainNominal.toDouble() / phys))
        stepClock.formed()
        val dets = tfl.detectTensorBatchOptimized(tensor.batch)[0]
        stepClock.detected()
        return tensor to dets
    }

    /** Reachability audit of the v2 lattice: one capture per (rung, shutter) plus a
     *  4-frame probe burst per shutter, logging requested vs applied sensor state. A cell
     *  whose metadata never approves shows n_frames=0 / ok=0 instead of killing the run. */
    fun runV2LatticeDiag(onStatus: (String) -> Unit) {
        val analogCeil = if (raw.maxAnalogIso > 0) raw.maxAnalogIso else raw.sensorIsoMax
        startPass("v2_lattice_diag", isGtReference = false, withFrames = false,
            methodParams = JSONObject().put("analog_ceiling", analogCeil)
                .put("gain_rungs", JSONArray(v2GainRungs.toList()))
                .put("shutter_rungs_us", JSONArray(v2ShutterRungsUs.toList())))
        logger.csv("v2diag", listOf("kind", "gi", "sj", "nominal_iso", "iso_req",
            "iso_applied", "exp_req_us", "exp_applied_us", "frame_duration_ns",
            "n_frames", "ok", "apply_delay_frames", "wall_ms"))
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        try {
            for (sj in v2ShutterRungsUs.indices) for (gi in v2GainRungs.indices) {
                if (!running) return
                val rung = v2GainRungs[gi]; val phys = minOf(rung, analogCeil)
                val exp = v2ShutterRungsUs[sj]
                val t0 = now()
                val got = runCatching { raw.captureFast(exp, phys, 1) }.getOrNull()
                val wall = ms(t0)
                val m = raw.lastMeta.firstOrNull()
                logger.row("v2diag", listOf("single", gi, sj, rung, phys,
                    m?.appliedIso ?: -1, exp, m?.appliedExpUs ?: -1,
                    m?.frameDurationNs ?: -1, got?.size ?: 0,
                    if (!got.isNullOrEmpty()) 1 else 0,
                    m?.applyDelayFrames ?: raw.lastApplyDelayFrames ?: -1,
                    "%.1f".format(wall)))
                onStatus("v2diag g$gi s$sj: iso $phys -> ${m?.appliedIso}  " +
                    "exp $exp -> ${m?.appliedExpUs}us  delay=${m?.applyDelayFrames}")
            }
            for (sj in v2ShutterRungsUs.indices) {
                if (!running) return
                val exp = v2ShutterRungsUs[sj]
                val t0 = now()
                val got = runCatching { raw.captureFast(exp, 400, 4) }.getOrNull()
                val wall = ms(t0)
                val m = raw.lastMeta.firstOrNull()
                logger.row("v2diag", listOf("burst4", -1, sj, 400, 400,
                    m?.appliedIso ?: -1, exp, m?.appliedExpUs ?: -1,
                    m?.frameDurationNs ?: -1, got?.size ?: 0,
                    if (got != null && got.size == 4) 1 else 0,
                    m?.applyDelayFrames ?: raw.lastApplyDelayFrames ?: -1,
                    "%.1f".format(wall)))
                onStatus("v2diag burst4 s$sj: ${got?.size ?: 0}/4 frames")
            }
            onStatus("v2 lattice diag done")
        } finally {
            runCatching { raw.stopFastCapture() }
            endPass()
        }
    }

    /**
     * Continuity design: the SELECTED candidate becomes the next frame's physical base -
     * the same rule the shutter axis always followed, extended to gain. The original
     * failure was a base PINNED at the bottom rung, making every upward candidate a
     * multi-stop digital multiply of the weakest original; with the base riding the
     * selection, div2/x1/x2 are formed digitally from a mid-window original and the
     * digital span never exceeds one stop.
     *
     * SINGLE capture command per step: off-probe one frame at (base ISO, current
     * shutter); probe one burst at (base ISO, window-min shutter) whose same-ISO sums
     * realize the neighbor shutter rows (duty gaps below the frame period are the
     * accepted cost). Two consecutive same-direction wins (hysteresis) move the base one
     * rung; clipping self-corrects because a blown candidate scores low and selection
     * walks back down.
     */
    fun runContinuousProposed(
        period: Int, maxFrames: Int,
        onStatus: (String) -> Unit,
        onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit
    ) {
        require(period >= 2)
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("continuous v2 requires TfliteYoloDetector")
        val analogCeil = if (raw.maxAnalogIso > 0) raw.maxAnalogIso else raw.sensorIsoMax
        startPass("proposed_v2_continuous", isGtReference = false, methodParams = JSONObject()
            .put("title", "Continuous v2 | selection-following base, single-capture window")
            .put("session", v2SessionTag)
            .put("gain_rungs", JSONArray(v2GainRungs.toList()))
            .put("rung_residuals", v2ResidualsJson())
            .put("shutter_rungs_us", JSONArray(v2ShutterRungsUs.toList()))
            .put("analog_ceiling", analogCeil)
            .put("period", period).put("hysteresis", 2)
            .put("candidates", "div2 / x1 / x2 formed digitally from the step's single " +
                "capture; the moving base keeps the digital span within one stop")
            .put("probe", "one burst at the window-min shutter; neighbor shutter rows by " +
                "same-ISO burst sum (1/2/4 frames)")
            .put("frames_iso_caveat",
                "frames.csv iso_req/iso_applied are the step's capture; cont.csv carries " +
                "the rung bookkeeping"))
        logger.csv("candidates", listOf("frame", "cell", "gain", "exposure_us",
            "sum_conf", "chosen", "tie_break"))
        logger.csv("cont", listOf("frame", "rung_idx", "nominal_iso", "phys_iso", "residual",
            "shutter_idx", "probe", "gain_pend", "shutter_pend"))
        // Was missing: row() is a documented no-op on a stream csv() never opened, so every
        // router decision this method made was silently discarded — in the one method the
        // routing story is about. Header order must match the five values written below.
        logger.csv("router", listOf("frame", "score", "model_limited_clusters",
            "recovered_locally_clusters", "offload"))
        val router = CrossExposureRouter(selectConf)
        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        if (parallelCapture) raw.startParallel(depth = parallelDepth)
        onStatus("warming FP16 GPU batches...")
        tfl.warmUpAllBatches()
        var gi = 2; var sj = 2               // cold start: ISO 400 / rung 2 (1/60 s on the 1/240-1/15 rungs)
        var gainPend = 0; var shutterPend = 0
        var f = 0
        try {
            while (running && f < maxFrames) {
                val t0 = now()
                stepClock.begin()
                val probe = f % period == 0
                val rung = v2GainRungs[gi]
                val phys = minOf(rung, analogCeil)
                val res = rung.toDouble() / phys
                // The shutter this step outputs at; the hysteresis below may move sj for the
                // NEXT step, so logging must not read sj after that.
                val sjUsed = sj
                val rows = if (probe)
                    (maxOf(0, sj - 1)..minOf(v2ShutterRungsUs.size - 1, sj + 1)).toList()
                else listOf(sj)
                val gis = (maxOf(0, gi - 1)..minOf(v2GainRungs.size - 1, gi + 1)).toList()
                val baseExpUs = v2ShutterRungsUs[rows.first()]
                val nBurst = Math.round(
                    v2ShutterRungsUs[rows.last()].toDouble() / baseExpUs).toInt()
                // The step's ONE capture command.
                val frames = raw.captureFast(baseExpUs, phys, nBurst)
                if (frames.isEmpty()) break
                stepClock.captured(raw.lastMeta)
                val tForm = now()
                val laneCount = rows.size * gis.size
                val laneBurst = IntArray(laneCount); val laneRatio = DoubleArray(laneCount)
                val laneGi = IntArray(laneCount); val laneSj = IntArray(laneCount)
                var l = 0
                for (r in rows) for (g in gis) {
                    laneBurst[l] = Math.round(
                        v2ShutterRungsUs[r].toDouble() / baseExpUs).toInt()
                    laneRatio[l] = v2GainRungs[g].toDouble() / phys
                    laneGi[l] = g; laneSj[l] = r; l++
                }
                val tensor = src.formExplicitBurstTensor(frames, laneBurst, laneRatio)
                stepClock.formed()
                val dets = tfl.detectTensorBatchOptimized(tensor.batch)
                stepClock.detected()
                val inferMs = tfl.lastRunMs + tfl.lastDecodeMs
                val formMs = ms(tForm) - inferMs
                val scores = DoubleArray(laneCount) { sumConf(dets[it]) }
                // Gain decision on the current-shutter column only; probe rows feed the
                // shutter decision through their row sums.
                val colLanes = (0 until laneCount).filter { laneSj[it] == sj }
                val allZero = colLanes.all { scores[it] <= 0.0 }
                val centerLane = colLanes.first { laneGi[it] == gi }
                val bestLane = if (allZero) centerLane
                    else colLanes.maxByOrNull { scores[it] }!!
                val chosenGi = laneGi[bestLane]
                val chosenNominal = v2GainRungs[chosenGi]
                val chosenDets = dets[bestLane]
                val bmp = src.selectedTensorBitmap(tensor, bestLane)
                val previewDets = src.detectionsForTensorPreview(chosenDets, tensor, bestLane)
                for (i in 0 until laneCount) {
                    logger.row("candidates", listOf(f, v2Cell(laneGi[i], laneSj[i]),
                        v2GainRungs[laneGi[i]], v2ShutterRungsUs[laneSj[i]],
                        "%.5f".format(scores[i]), if (i == bestLane) 1 else 0,
                        if (laneSj[i] != sj) "probe" else if (allZero) "hold" else "conf"))
                    writeDets(f, "cand", v2Cell(laneGi[i], laneSj[i]), dets[i])
                }
                logger.row("cont", listOf(f, gi, rung, phys, "%.4f".format(res), sj,
                    if (probe) 1 else 0, gainPend, shutterPend))
                lastRoutingDecision = router.decide(colLanes.map { dets[it] })
                logger.row("router", listOf(f, "%.5f".format(lastRoutingDecision.score),
                    lastRoutingDecision.modelLimitedClusters,
                    lastRoutingDecision.recoveredLocallyClusters,
                    if (lastRoutingDecision.shouldOffload) 1 else 0))
                // Continuity with 2-step hysteresis on both axes.
                val rel = chosenGi - gi
                gainPend = when {
                    allZero || rel == 0 -> 0
                    rel > 0 -> maxOf(1, gainPend + 1)
                    else -> minOf(-1, gainPend - 1)
                }
                if (gainPend >= 2 && gi < v2GainRungs.size - 1) { gi++; gainPend = 0 }
                else if (gainPend <= -2 && gi > 0) { gi--; gainPend = 0 }
                if (probe && rows.size > 1) {
                    val rowSum = rows.associateWith { r ->
                        (0 until laneCount).filter { laneSj[it] == r }.sumOf { scores[it] }
                    }
                    val bestRow = rowSum.maxByOrNull { it.value }!!.key
                    // Strictly-better only: on ties (and all-zero frames) the shutter
                    // holds instead of drifting toward whichever row iterates first.
                    val srel = if ((rowSum[bestRow] ?: 0.0) > (rowSum[sj] ?: 0.0) + 1e-9)
                        Integer.signum(bestRow - sj) else 0
                    shutterPend = when {
                        srel == 0 -> 0
                        srel > 0 -> maxOf(1, shutterPend + 1)
                        else -> minOf(-1, shutterPend - 1)
                    }
                    if (shutterPend >= 2 && sj < v2ShutterRungsUs.size - 1) {
                        sj++; shutterPend = 0
                    } else if (shutterPend <= -2 && sj > 0) { sj--; shutterPend = 0 }
                }
                stepClock.decided()
                val totalMs = ms(t0)
                val path = saveImage(
                    "${frameName(f)}_cell${v2Cell(chosenGi, sjUsed)}", bmp)
                logFrame(f, "proposed_v2", v2Cell(chosenGi, sjUsed), chosenNominal,
                    v2ShutterRungsUs[sjUsed], laneCount, nBurst > 1, formMs, inferMs, totalMs,
                    chosenDets, path, tieBreak = if (allZero) "hold" else "conf",
                    applyBoost = false, captureMs = msBetween(t0, tForm))
                runCatching { onFrame(bmp, previewDets, chosenNominal, v2ShutterRungsUs[sjUsed]) }
                onStatus("V2 f=$f iso=$rung($phys) exp=${v2ShutterRungsUs[sjUsed] / 1000.0}ms " +
                    "conf=${"%.2f".format(scores[bestLane])}" +
                    (if (probe) " | probe" else "") + " | ${"%.0f".format(totalMs)}ms")
                f++
            }
        } finally {
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown() }
            endPass()
        }
    }

    /** EXP5.5 | Final adaptive validation after EXP5. The probe chooses a shutter row,
     * requests that physical exposure immediately, then runs four single-frame K=3 steps.
     * Display, overlay and image persistence stay outside detection-ready. */
    fun runExp55FinalAdaptiveP5(
        onStatus: (String) -> Unit,
        warmupCycles: Int = 2,
        measuredCycles: Int = 10,
        persistentFastCapture: Boolean = false,
        decodeThreads: Int = 4,
        formationThreads: Int = 4,
        deepSinglePrefetch: Boolean = false,
        integratedOptimizations: Boolean = false,
        productionMode: Boolean = false,
        period: Int = 5,
        maxFrames: Int = (warmupCycles + measuredCycles) * period,
        fallback: FallbackMetric = FallbackMetric.SAFE_CELL,
        onFrame: (Bitmap, List<Detection>, Int, Int) -> Unit = { _, _, _, _ -> }
    ) {
        require(period >= 2)
        data class Packet(
            val requestedExpUs: Int,
            val nBurst: Int,
            val startedNs: Long,
            val startedSensorNs: Long,
            val endedNs: Long,
            val frames: List<RawFrame>,
            val metas: List<RawSensorCapturer.RawMeta>,
            val profile: RawSensorCapturer.CaptureProfile?
        )
        val configs = raw.availableRawStreamConfigs()
        val rawSensor = configs.firstOrNull { it.format == ImageFormat.RAW_SENSOR }
        // Prefer RAW10 (RayNeo camera 0); fall back to RAW_SENSOR on devices whose main
        // camera exposes only RAW16 (e.g. Galaxy S25) — decode handles both formats.
        val raw10 = configs.firstOrNull { it.format == ImageFormat.RAW10 }
            ?: rawSensor
            ?: error("EXP5.5 requires RAW10 or RAW_SENSOR")
        val optimizedDetector = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("EXP5.5 requires TfliteYoloDetector")
        val fastEnabled = persistentFastCapture || deepSinglePrefetch
        writeManifest(if (productionMode) "rayneo_sos_final"
            else if (integratedOptimizations) "exp6_integrated_compute"
            else if (deepSinglePrefetch) "exp5_7_streaming_single_prefetch"
            else if (persistentFastCapture) "exp5_6_fast_capture_p5"
            else "exp5_5_final_adaptive_p5", isGtReference = false,
            captureWidth = raw10.width, captureHeight = raw10.height,
            methodParams = JSONObject()
                .put("title", if (productionMode)
                    "RayNeo SoS Final | optimized adaptive pipeline"
                    else if (integratedOptimizations)
                    "EXP6 | fused formation + async health + best available FP16 GPU"
                    else if (deepSinglePrefetch)
                    "EXP5.7 | four-single finite streaming prefetch"
                    else if (persistentFastCapture)
                    "EXP5.6 | persistent finite callback adaptive P=5"
                    else "EXP5.5 | final RAW10 adaptive P=5")
                .put("warmup_cycles", warmupCycles)
                .put("measured_cycles", measuredCycles)
                .put("period", period)
                .put("max_frames", maxFrames)
                .put("fallback_metric", fallback.tieBreakName())
                .put("capture", if (deepSinglePrefetch)
                    "N4 burst probe; argmax; one finite four-frame single sequence streamed into formation"
                    else if (persistentFastCapture)
                    "persistent finite exact-N; dedicated result/image callbacks; preview N1; still N4"
                    else "exact-N on-demand; preview N1; still N4")
                .put("decode_threads", decodeThreads)
                .put("formation_threads", formationThreads)
                .put("deep_single_prefetch", deepSinglePrefetch)
                .put("formation_path", if (integratedOptimizations)
                    "fused Bayer sum+demosaic+gain+sRGB+letterbox native"
                    else "shared RGB then native tensor")
                .put("health_sampling", if (integratedOptimizations)
                    "2s low-priority background cache" else "cached")
                .put("yolo_choice", "640 FP16 GPU ${optimizedDetector.modelName} B9/B3; B9 faster than 3xB3")
                .put("gpu_model", "${optimizedDetector.modelName} FP16 B3/B9")
                .put("display_overlay_image_save_in_critical_path", false)
                .put("physical_exposure_adaptation", true))
        // Production runs must keep the sos_control ground-truth files alongside exp55:
        // logger.row("frames", ...) inside logFrame is a silent no-op unless the csv is
        // opened, and the IMU wiring / passStartMs / summary.json otherwise only happen
        // through startPass/endPass, which this path does not use.
        if (productionMode) {
            passStartMs = System.currentTimeMillis()
            logger.csv("frames", headers())
            wireImuLog()
            detectionTotalAboveThresh = 0
            detectionTotalAtFloor = 0
            totalFramesLogged = 0
        }
        logger.csv("exp55", listOf(
            "measured", "cycle", "step", "phase", "k", "n_burst",
            "requested_exp_us", "applied_exp_us", "applied_iso", "metadata_match",
            "apply_delay_frames", "request_to_applied_ms", "capture_wall_ms",
            "capture_wait_ms", "capture_hidden_ms", "first_image_ms",
            "decode_wall_ms", "decode_cpu_sum_ms", "formation_ms", "gpu_ms",
            "yolo_decode_ms", "inference_ms", "detection_ready_step_ms",
            "result_interval_ms", "cycle_interval_ms", "cycle_fps",
            "chosen_cell", "chosen_shutter_idx", "next_exp_us", "n_det", "sum_conf",
            "pss_kb", "battery_temp_c", "thermal_status"))
        logger.csv("exp6_validation", listOf(
            "samples", "mismatch_gt_1e5", "mean_abs", "max_abs"))
        if (productionMode) {
            logger.csv("candidates", listOf("frame", "cell", "gain", "exposure_us",
                "sum_conf", "chosen", "tie_break"))
            logger.csv("router", listOf("frame", "score", "model_limited_clusters",
                "recovered_locally_clusters", "offload"))
        }
        fun fmt(v: Double): String = if (v.isNaN()) "" else "%.3f".format(v)
        val source = ParallelRawCandidateSource(grid, raw, nThreads = formationThreads,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB,
            burstWindow = BurstWindow.FIRST_N)
        val cameraExecutor = Executors.newSingleThreadExecutor()
        val router = CrossExposureRouter(selectConf)
        running = true
        try {
            raw.reconfigureRawStream(raw10.format, raw10.width, raw10.height)
            raw.configureDecodeThreads(decodeThreads)
            if (fastEnabled) raw.startFastCapture()
            raw.armNativeDecodeValidation()
            if (fastEnabled)
                raw.captureFast(grid.fastestExposureUs, grid.baseGain, 1)
            else raw.captureExp511Best(grid.fastestExposureUs, grid.baseGain, 1)
            check(raw.lastNativeDecodeMismatchCount == 0)
            onStatus("RayNeo SoS · warming FP16 GPU B=1/3/9")
            optimizedDetector.warmUpAllBatches()

            fun submit(exposureUs: Int, nBurst: Int): Future<Packet> =
                cameraExecutor.submit<Packet> {
                    val start = now(); val sensorStart = SystemClock.elapsedRealtimeNanos()
                    val frames = if (fastEnabled)
                        raw.captureFast(exposureUs, grid.baseGain, nBurst)
                    else raw.captureExp511Best(exposureUs, grid.baseGain, nBurst)
                    val snapshot = if (fastEnabled) raw.consumeCaptureSnapshot() else null
                    Packet(exposureUs, nBurst, start, sensorStart, now(), frames,
                        (snapshot?.metas ?: raw.lastMeta).map { it.copy(
                            blackLevels = it.blackLevels.copyOf(),
                            whiteBalance = it.whiteBalance.copyOf(),
                            cameraToSrgb = it.cameraToSrgb.copyOf()) },
                        snapshot?.profile ?: raw.lastCaptureProfile)
                }

            val totalCycles = (maxFrames + period - 1) / period
            val totalSteps = maxFrames
            var anchor = grid.cell(grid.nGain - 1, 0)
            var current = submit(grid.fastestExposureUs, 4)
            var singleSequence: RawSensorCapturer.FastSequenceHandle? = null
            var previousResultNs = -1L
            var previousCycleEndNs = -1L
            var fusedValidated = false
            for (globalStep in 0 until totalSteps) {
                if (!running) break
                val cycle = globalStep / period
                val phaseIndex = globalStep % period
                val isProbe = phaseIndex == 0
                val measured = cycle >= warmupCycles
                val stepStart = now()
                val cells = if (isProbe)
                    IntArray(grid.nGain * grid.nShutter) { it }
                else {
                    val sj = grid.indices(anchor).second
                    IntArray(grid.nGain) { gi -> grid.cell(gi, sj) }
                }
                val waitStart = now()
                val packet = if (!isProbe && deepSinglePrefetch) {
                    val handle = requireNotNull(singleSequence)
                    val frame = raw.takeFastSequenceFrame(handle)
                    Packet(handle.requestedExpUs, 1, handle.startedNs,
                        handle.startedSensorNs, now(), listOf(frame),
                        raw.lastMeta.map { it.copy(
                            blackLevels = it.blackLevels.copyOf(),
                            whiteBalance = it.whiteBalance.copyOf(),
                            cameraToSrgb = it.cameraToSrgb.copyOf()) },
                        raw.lastCaptureProfile)
                } else current.get()
                val captureWait = ms(waitStart)
                val captureWall = (packet.endedNs - packet.startedNs) / 1e6
                val captureHidden = (captureWall - captureWait).coerceAtLeast(0.0)
                val meta = packet.metas.firstOrNull()
                val metadataMatch = packet.metas.size == packet.nBurst && packet.metas.all {
                    kotlin.math.abs(it.appliedExpUs - packet.requestedExpUs) <= 750L &&
                        // The S25 HAL quantizes applied sensitivity (req 100 -> applied 99);
                        // mirror the scheduler's tolerance instead of exact base gain.
                        kotlin.math.abs(it.appliedIso - grid.baseGain) <= 8 }
                val requestToApplied = meta?.timestamp?.let {
                    (it - packet.startedSensorNs).coerceAtLeast(0L) / 1e6
                } ?: Double.NaN

                // For singles the next state is already known. Queue it before processing.
                var next: Future<Packet>? = null
                if (!isProbe && globalStep + 1 < totalSteps &&
                    !deepSinglePrefetch) {
                    val nextIsProbe = (phaseIndex == period - 1)
                    val nextExp = if (nextIsProbe) grid.fastestExposureUs
                        else grid.exposuresUs[grid.indices(anchor).second]
                    next = submit(nextExp, if (nextIsProbe) 4 else 1)
                }

                val formationStart = now()
                val tensor = if (integratedOptimizations) {
                    // The fused-vs-reference check must run in production too: it is the
                    // licence for calling the fused path "the same formation, faster", and
                    // gating it on !productionMode meant the S25 recorded experiment data
                    // without the kernel ever being certified on that device (the LIMO
                    // audit found exp6_validation.csv empty in every production run). One
                    // double formation on the first probe step is the entire cost.
                    if (!fusedValidated && isProbe) {
                        val reference = source.formExp21NativeTensor(
                            source.prepareExp21Rgb(packet.frames, cells))
                        val totalFloats = cells.size * 640 * 640 * 3
                        val sampleCount = minOf(20_000, totalFloats)
                        val indices = IntArray(sampleCount) { i ->
                            if (sampleCount == 1) 0 else
                                ((i.toLong() * (totalFloats - 1)) / (sampleCount - 1)).toInt()
                        }
                        val values = FloatArray(sampleCount) { i ->
                            reference.batch.input.getFloat(indices[i] * 4)
                        }
                        val fused = source.formFusedNativeTensor(packet.frames, cells)
                        var mismatch = 0; var sumAbs = 0.0; var maxAbs = 0.0
                        for (i in indices.indices) {
                            val d = kotlin.math.abs(
                                fused.batch.input.getFloat(indices[i] * 4) - values[i])
                            if (d > 1e-5) mismatch++
                            sumAbs += d; if (d > maxAbs) maxAbs = d.toDouble()
                        }
                        logger.row("exp6_validation", listOf(sampleCount, mismatch,
                            fmt(sumAbs / sampleCount), fmt(maxAbs)))
                        check(mismatch == 0) {
                            "EXP6 fused tensor mismatch=$mismatch/$sampleCount max=$maxAbs"
                        }
                        fusedValidated = true
                        fused
                    } else source.formFusedNativeTensor(packet.frames, cells)
                } else {
                    val prepared = source.prepareExp21Rgb(packet.frames, cells)
                    source.formExp21NativeTensor(prepared)
                }
                val formationMs = ms(formationStart)
                val active = optimizedDetector
                val detections = active.detectTensorBatchOptimized(tensor.batch)
                val scores = DoubleArray(cells.size) { lane ->
                    Signal.sumConfV3(detections[lane], selectConf)
                }
                var chosen = 0
                for (i in 1 until scores.size) if (scores[i] > scores[chosen]) chosen = i
                var tieBreak = "conf"
                var candidateBitmaps: List<Bitmap>? = null
                if (scores[chosen] == 0.0) {
                    tieBreak = fallback.tieBreakName()
                    if (fallback == FallbackMetric.SAFE_CELL) {
                        // SAFE_CELL needs only mean luma, which the tensor already holds —
                        // reading the floats directly skips materializing K ARGB Bitmaps
                        // (~10-15ms each, on the loop thread, EVERY zero-detection step).
                        // The image-metric fallbacks below still need real Bitmaps.
                        var pick = -1; var bestDist = Double.MAX_VALUE
                        for (i in cells.indices) {
                            if (grid.indices(cells[i]).second != 0) continue
                            val mean = meanLumaFromTensorLane(tensor.batch.input, i)
                            val distance = kotlin.math.abs(
                                kotlin.math.ln((mean + 1e-6) / SAFE_TARGET_RATIO))
                            if (distance < bestDist) { bestDist = distance; pick = i }
                        }
                        if (pick < 0) pick = cells.indices.maxByOrNull {
                            grid.indices(cells[it]).first
                        } ?: 0
                        chosen = pick
                    } else {
                        candidateBitmaps = cells.indices.map { source.selectedTensorBitmap(tensor, it) }
                        val fallbackValues = fallbackScores(requireNotNull(candidateBitmaps), fallback)
                        chosen = fallbackValues.indices.maxByOrNull { fallbackValues[it] } ?: 0
                    }
                }
                anchor = cells[chosen]
                val chosenSj = grid.indices(anchor).second
                val selected = detections[chosen].filter { it.confidence >= selectConf }
                val detectionReadyNs = now()

                // Probe→single is data-dependent and is queued at the first point after argmax.
                if (isProbe && globalStep + 1 < totalSteps) {
                    if (deepSinglePrefetch) {
                        val singles = minOf(period - 1, totalSteps - globalStep - 1)
                        singleSequence = raw.beginFastSequence(
                            grid.exposuresUs[chosenSj], grid.baseGain, singles)
                        // The four finite single requests are already ordered in Camera2.
                        // Queue the next known fastest-exposure burst directly behind them so
                        // all four single formation/inference steps hide its sensor delivery.
                        if (globalStep + singles + 1 < totalSteps)
                            next = submit(grid.fastestExposureUs, 4)
                    } else next = submit(grid.exposuresUs[chosenSj], 1)
                }
                val resultInterval = if (previousResultNs < 0L) Double.NaN
                    else (detectionReadyNs - previousResultNs) / 1e6
                val cycleInterval = if (phaseIndex == period - 1 && previousCycleEndNs > 0L)
                    (detectionReadyNs - previousCycleEndNs) / 1e6 else Double.NaN
                val cycleFps = if (cycleInterval.isFinite() && cycleInterval > 0.0)
                    period * 1_000.0 / cycleInterval else Double.NaN
                if (phaseIndex == period - 1) previousCycleEndNs = detectionReadyNs
                previousResultNs = detectionReadyNs
                val nextExp = if (phaseIndex == period - 1) grid.fastestExposureUs
                    else grid.exposuresUs[chosenSj]
                val h = health.sample()
                logger.row("exp55", listOf(
                    if (measured) 1 else 0, cycle - warmupCycles, phaseIndex,
                    if (isProbe) "burst_probe" else "single", cells.size, packet.nBurst,
                    packet.requestedExpUs, meta?.appliedExpUs ?: -1,
                    meta?.appliedIso ?: -1, if (metadataMatch) 1 else 0,
                    meta?.applyDelayFrames ?: -1, fmt(requestToApplied), fmt(captureWall),
                    fmt(captureWait), fmt(captureHidden),
                    packet.profile?.let { fmt(it.firstImageMs) } ?: "",
                    packet.profile?.let { fmt(it.decodeWallMs) } ?: "",
                    packet.profile?.let { fmt(it.decodeCpuSumMs) } ?: "",
                    fmt(formationMs), fmt(active.lastRunMs), fmt(active.lastDecodeMs),
                    fmt(active.lastPreprocessMs + active.lastRunMs + active.lastDecodeMs),
                    fmt((detectionReadyNs - stepStart) / 1e6), fmt(resultInterval),
                    fmt(cycleInterval), fmt(cycleFps), anchor, chosenSj, nextExp,
                    selected.size, fmt(selected.sumOf { it.confidence.toDouble() }),
                    h.totalPssKb, h.batteryTemperatureC, h.thermalStatus))
                if (productionMode) {
                    lastRoutingDecision = router.decide(detections)
                    logger.row("router", listOf(globalStep,
                        "%.5f".format(lastRoutingDecision.score),
                        lastRoutingDecision.modelLimitedClusters,
                        lastRoutingDecision.recoveredLocallyClusters,
                        if (lastRoutingDecision.shouldOffload) 1 else 0))
                    for (i in cells.indices) {
                        val (gi, sj) = grid.indices(cells[i])
                        logger.row("candidates", listOf(globalStep, cells[i],
                            effIso(grid.gains[gi]), grid.exposuresUs[sj],
                            "%.5f".format(scores[i]), if (i == chosen) 1 else 0,
                            if (i == chosen) tieBreak else ""))
                        val detArray = JSONArray()
                        for (d in detections[i]) detArray.put(detJson(d))
                        logger.jsonl("candidate_dets", JSONObject().apply {
                            put("frame", globalStep); put("cell", cells[i])
                            put("chosen", i == chosen); put("sum_conf", scores[i])
                            put("dets", detArray)
                        })
                    }
                    val bitmap = candidateBitmaps?.get(chosen)
                        ?: source.selectedTensorBitmap(tensor, chosen)
                    val previewDets = source.detectionsForTensorPreview(selected, tensor, chosen)
                    val imagePath = logger.saveJpegAsync(
                        "${frameName(globalStep)}_cell${anchor}", bitmap)
                    // dets.jsonl gets the chosen cell's FULL detections (0.01 tail included,
                    // source coordinate space) like every other mode — `previewDets` is
                    // filtered at selectConf and remapped to tensor space for the overlay
                    // only. The LIMO passes shipped previewDets here, silently truncating
                    // the proposed runs' floor tail at the operating threshold (provable:
                    // min conf 0.0517 with a 0-row sub-0.05 tail, ~1e-24 odds) and putting
                    // dets.jsonl in a different box space than candidate_dets.jsonl;
                    // candidate_dets' chosen rows are the repair for those runs.
                    logFrame(globalStep, "proposed_final", anchor,
                        grid.gains[grid.indices(anchor).first], grid.exposuresUs[chosenSj],
                        cells.size, isProbe, formationMs,
                        active.lastPreprocessMs + active.lastRunMs + active.lastDecodeMs,
                        (detectionReadyNs - stepStart) / 1e6,
                        detections[chosen], imagePath, tieBreak)
                    onFrame(bitmap, previewDets, effIso(grid.gains[grid.indices(anchor).first]),
                        grid.exposuresUs[chosenSj])
                }
                if (globalStep + 1 < totalSteps && next != null) current = next
                onStatus("RayNeo SoS · ${globalStep + 1}/$totalSteps · " +
                    "${if (isProbe) "K=9 burst" else "K=3 single"} · cell=$anchor")
            }
        } finally {
            cameraExecutor.shutdownNow(); source.shutdown()
            runCatching { raw.stopFastCapture() }
            runCatching {
                if (rawSensor != null && raw.streamFormat != ImageFormat.RAW_SENSOR)
                    raw.reconfigureRawStream(rawSensor.format, rawSensor.width, rawSensor.height)
            }
            // Unwires the IMU callbacks and writes summary.json for production runs.
            if (productionMode) runCatching { endPass() }
            running = false; logger.flush()
        }
        onStatus(if (productionMode) "RayNeo SoS · run complete" else "EXP5.5 done")
    }

    /** Formation, inference, and fallback-metric cost at each K the controller actually uses,
     *  followed by a sensor-control lag sweep.
     *
     *  `formation_ms` here excludes capture, since the frames are taken once up front and
     *  reused. The identically-named column in frames.csv DOES include capture — the two are
     *  not comparable. */
    fun runBench(onStatus: (String) -> Unit) {
        writeManifest("bench", isGtReference = false, captureWidth = -1, captureHeight = -1)
        logger.csv("bench", listOf("k", "imgsz", "quant", "batch_mode",
            "formation_ms", "infer_ms_p50", "infer_ms_p95",
            "entropy_ms_p50", "entropy_ms_p95",
            "laplacian_ms_p50", "laplacian_ms_p95",
            "tenengrad_ms_p50", "tenengrad_ms_p95",
            "crete_ms_p50", "crete_ms_p95"))
        running = true
        val frames = raw.capture(grid.fastestExposureUs, grid.baseGain, grid.maxBurst)
        if (frames.isEmpty()) { logger.flush(); return }
        // Candidate sets must mirror what plan() emits, NOT plain 0..K-1. The two axes cost
        // very different amounts in formAllCells — the shutter axis needs a burst-sum and a
        // demosaic per ROW, the gain axis is only a per-cell multiply — and since
        // cell = gi*nShutter + sj, numbering 0..K-1 walks the expensive axis.
        val cellSets = listOf(
            intArrayOf(grid.cell(0, 0)),                    // K=1     single cell
            IntArray(grid.nGain) { grid.cell(it, 0) },      // K=nGain off-probe: gain COLUMN
            IntArray(grid.nGain * grid.nShutter) { it }     // K=N     probe step: full grid
        ).distinctBy { it.size }
        for (cells in cellSets) {
            if (!running) break
            val k = cells.size
            val tf = now(); val imgs = formCells(frames, cells); val fms = ms(tf)
            val infers = ArrayList<Double>()
            repeat(5) { val ti = now(); detector.detectBatch(imgs); infers.add(ms(ti)) }
            // Same call shape as the Proposed tie-breaker, so these are the real cost added to
            // a step where the fallback fires. All four are timed to compare them side by side.
            fun timeMetric(metric: FallbackMetric): Pair<Double, Double> {
                val times = ArrayList<Double>(5)
                repeat(5) { val t = now(); fallbackScores(imgs, metric); times.add(ms(t)) }
                times.sort()
                val p50 = times[times.size / 2]
                val p95 = times[(times.size * 95 / 100).coerceAtMost(times.size - 1)]
                return p50 to p95
            }
            val (entP50, entP95) = timeMetric(FallbackMetric.ENTROPY)
            val (lapP50, lapP95) = timeMetric(FallbackMetric.LAPLACIAN_VAR)
            val (tenP50, tenP95) = timeMetric(FallbackMetric.TENENGRAD_NORM)
            val (creP50, creP95) = timeMetric(FallbackMetric.CRETE_ROFFET)
            infers.sort()
            val infP50 = infers[infers.size / 2]
            val infP95 = infers[(infers.size * 95 / 100).coerceAtMost(infers.size - 1)]
            logger.row("bench", listOf(k, 640, "fp16", "loop",
                "%.1f".format(fms), "%.1f".format(infP50), "%.1f".format(infP95),
                "%.1f".format(entP50), "%.1f".format(entP95),
                "%.1f".format(lapP50), "%.1f".format(lapP95),
                "%.1f".format(tenP50), "%.1f".format(tenP95),
                "%.1f".format(creP50), "%.1f".format(creP95)))
            onStatus("Bench K=$k infer=${"%.0f".format(infP50)}ms ent=${"%.0f".format(entP50)} lap=${"%.0f".format(lapP50)} ten=${"%.0f".format(tenP50)} cre=${"%.0f".format(creP50)}")
        }

        // Sensor control lag: cycle ISO across the grid and record wall-clock per capture,
        // whether the first result after each change already carries the requested value
        // (an empirical check on SYNC_MAX_LATENCY), and sensor timestamps for clock alignment.
        logger.csv("lag", listOf("step", "iso_req", "iso_applied",
            "exp_req_us", "exp_applied_us", "frame_number", "sensor_ts_ns", "wall_ms"))
        val gainsSorted = grid.gains.toList().distinct().sorted()
        val lo = gainsSorted.first()
        val mid = gainsSorted[gainsSorted.size / 2]
        val hi = gainsSorted.last()
        // Covers every pairwise transition plus a repeated value, which gives the baseline
        // pipeline time with no setting change at all.
        val isoSeq = listOf(lo, hi, lo, mid, hi, mid, lo, lo)
        val fixedExpUs = grid.exposuresUs[0]
        for ((step, iso) in isoSeq.withIndex()) {
            if (!running) break
            val tNs = System.nanoTime()
            val frames = raw.capture(fixedExpUs, iso, 1)
            val wallMs = (System.nanoTime() - tNs) / 1e6
            if (frames.isEmpty()) continue
            val m = raw.lastMeta.firstOrNull()
            logger.row("lag", listOf(step, iso, m?.appliedIso ?: -1,
                fixedExpUs, m?.appliedExpUs ?: -1L,
                m?.frameNumber ?: -1L, m?.timestamp ?: -1L,
                "%.1f".format(wallMs)))
            onStatus("Lag step=$step iso=$iso applied=${m?.appliedIso} ${"%.0f".format(wallMs)}ms")
        }
        logger.flush()
    }

    // ---------- Collect 5x3: the scheme's one burst plus the real photo of every cell ----------

    /** One shot of a collection frame. [burstK] is 0..3 for the scheme's own burst and -1
     *  for a shot taken only as the real photo of its cell. */
    private class CollectShot(val gi: Int, val sj: Int, val burstK: Int)

    /** Which base ISO [runCollect53] shoots its burst at, as a running count taken modulo
     *  the number of levels. Negative (the default) steps the base every frame. A lap
     *  session sets it once per lap, so each lap is one base ISO from start to finish.
     *  Read before every frame, so it may change while the run is going. */
    @Volatile var collectBaseOverride: Int = -1

    /**
     * Data collection for post-hoc analysis. Nothing is selected here.
     *
     * The scheme under test takes ONE burst — four back-to-back 1/60 s frames at a base
     * ISO — and makes a 5 x 3 grid from it: three shutters by summing 1, 2 and 4 frames
     * (gap-free, because 1/60 s fills this sensor's 16.67 ms frame interval), and five
     * brightness levels by multiplying or dividing. This mode captures that burst and,
     * in the same frame, the REAL photo of each of the same fifteen settings. Every
     * synthesized cell therefore has a real partner, and nothing is captured that has
     * none.
     *
     * The base ISO rotates through the five levels frame by frame. Over a run that fills
     * the whole base-versus-target table, which is what says where the base should sit
     * and how far a digital multiply can be trusted.
     *
     * Shot order puts the scheme's burst in the middle with the real photos on both
     * sides, shortest exposures nearest, so a synthesized cell and its partner are close
     * in time. Frames are consumed as they arrive: a decoded frame is 12.5 MB and
     * eighteen of them do not sit comfortably in a 512 MB heap.
     *
     * Every COCO class is kept, down to the 0.01 decode floor. Times are on
     * elapsedRealtimeNanos, the clock SENSOR_TIMESTAMP uses on this device.
     */
    fun runCollect53(
        maxFrames: Int,
        onStatus: (String) -> Unit,
        onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> }
    ) {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("collect requires TfliteYoloDetector")
        val gains = v2GainRungs.copyOf()
        val ceil = v2AnalogCeil()
        val shutters = intArrayOf(16_667, 33_333, 66_667)
        val nG = gains.size
        val nS = shutters.size
        fun captured(gi: Int) = minOf(gains[gi], ceil)
        startPass("collect_5x3", isGtReference = false, withFrames = false,
            methodParams = JSONObject()
                .put("purpose", "post-hoc analysis: every cell the scheme synthesizes from " +
                    "one burst, paired with the real capture of the same setting")
                .put("session", v2SessionTag)
                .put("gain_levels", JSONArray(gains.toList()))
                .put("gain_captured_at", JSONArray(gains.map { minOf(it, ceil) }))
                .put("analog_ceiling", ceil)
                .put("shutters_us", JSONArray(shutters.toList()))
                .put("scheme_burst", "4 x 1/60 s at the base ISO; shutters are FIRST_N sums " +
                    "of 1, 2, 4 frames; brightness is a digital ratio to the base")
                .put("base_iso_rotation", if (collectBaseOverride >= 0)
                    "one base ISO per lap, stepped by the lap session; see base_gi per frame"
                    else "frame index mod $nG")
                .put("shots_per_frame", 4 + (nS - 1) + (nG - 1) * nS)
                .put("cell_id", "gain_idx * $nS + shutter_idx")
                .put("class_filter", "none: every COCO class, 0.01 decode floor")
                .put("white_reference", "white level minus black, so a saturated pixel is " +
                    "full white in a real photo exactly as it is in a summed or multiplied " +
                    "one; the other modes divide by the white level alone")
                .put("clock", "elapsedRealtimeNanos, the SENSOR_TIMESTAMP clock"))
        logger.csv("collect_frames", listOf("frame", "base_gi", "base_iso", "base_iso_captured",
            "t_request_ns", "t_first_exposure_ns", "t_last_exposure_end_ns", "t_done_ns",
            "capture_span_ms", "wait_ms", "formation_ms", "infer_ms", "log_ms", "total_ms",
            "n_shots", "n_images", "yaw_rate", "total_yaw_deg", "lux", "accel",
            "battery_temp_c", "thermal_status", "cpu_pct", "cpu_mhz", "pss_kb",
            "java_heap_kb", "batt_charge_uah", "batt_plugged"))
        logger.csv("collect_shots", listOf("frame", "shot", "role", "gi", "sj", "nominal_iso",
            "iso_req", "iso_applied", "exp_req_us", "exp_applied_us", "sensor_ts_ns",
            "frame_duration_ns", "taken_ns", "focus_distance", "af_state", "lens_state",
            "raw_mean", "raw_clip_frac"))
        logger.csv("collect_cells", listOf("frame", "kind", "cell", "gi", "sj", "nominal_iso",
            "exposure_us", "base_gi", "source_iso_captured", "n_frames", "digital_ratio",
            "shot", "sensor_ts_ns", "mean_luma", "clip_frac", "n_det", "n_det_sel",
            "sum_conf_vehicle", "sum_conf_all", "img_path"))

        val detsWriter = java.util.concurrent.Executors.newSingleThreadExecutor()
        fun logCell(frame: Int, kind: String, gi: Int, sj: Int, baseGi: Int, sourceIso: Int,
                    nFrames: Int, ratio: Double, shot: Int, sensorTs: Long,
                    stats: DoubleArray, dets: List<Detection>, imgPath: String) {
            val cell = gi * nS + sj
            var sumAll = 0.0
            var nSel = 0
            for (d in dets) if (d.confidence >= selectConf) { sumAll += d.confidence; nSel++ }
            logger.row("collect_cells", listOf(frame, kind, cell, gi, sj, gains[gi],
                shutters[sj], baseGi, sourceIso, nFrames, "%.4f".format(ratio), shot, sensorTs,
                "%.4f".format(stats[0]), "%.5f".format(stats[1]), dets.size, nSel,
                "%.3f".format(sumConf(dets)), "%.3f".format(sumAll), imgPath))
            // Thirty images a frame with up to a hundred boxes each: building that JSON on
            // the loop thread cost more than a tenth of a second per frame. One writer
            // thread keeps the lines in order.
            detsWriter.execute {
                val arr = JSONArray()
                for (d in dets) arr.put(detJson(d))
                logger.jsonl("collect_dets", JSONObject().put("frame", frame).put("kind", kind)
                    .put("cell", cell).put("base_gi", baseGi).put("dets", arr))
            }
        }

        // Decoded values are black-subtracted, so they top out at white minus black. The
        // shared formation path divides by the white level alone, which leaves a saturated
        // real pixel at about 97% while a sum or a multiply of the same pixel clips to
        // 100%. That gap is an artifact, and it would be read as "synthesized differs from
        // real" wherever the scene clips. Here both are measured against the usable range.
        fun usableRange(f: RawFrame, black: Int) = RawFrame(f.bayer, f.width, f.height,
            f.cfaPattern, (f.maxDn - black).coerceAtLeast(1.0), f.sensorOrientation,
            f.whiteBalance, f.cameraToSrgb)

        // Turning a tensor lane into a Bitmap costs about 20 ms and there are fifteen per
        // frame, so it happens off the loop thread, from a private copy of the lane.
        val laneBytes = 640 * 640 * 3 * 4
        val jpegPool = java.util.concurrent.Executors.newFixedThreadPool(2)
        val copyPermits = java.util.concurrent.Semaphore(8)
        val copies = java.util.concurrent.ConcurrentLinkedQueue<java.nio.ByteBuffer>()
        fun saveLaneJpeg(tensor: Exp21TensorResult, lane: Int, name: String): String {
            // Writers far behind: this image is skipped and its path left blank, rather
            // than holding up capture or piling up 5 MB copies.
            if (!copyPermits.tryAcquire()) return ""
            val copy = copies.poll() ?: java.nio.ByteBuffer.allocateDirect(laneBytes)
                .order(java.nio.ByteOrder.nativeOrder())
            val view = tensor.batch.input.duplicate()
            view.position(lane * laneBytes)
            view.limit((lane + 1) * laneBytes)
            copy.clear()
            copy.put(view)
            jpegPool.execute {
                try {
                    val pixels = IntArray(640 * 640)
                    for (p in pixels.indices) {
                        val o = p * 12
                        val r = (copy.getFloat(o) * 255f).toInt().coerceIn(0, 255)
                        val g = (copy.getFloat(o + 4) * 255f).toInt().coerceIn(0, 255)
                        val bl = (copy.getFloat(o + 8) * 255f).toInt().coerceIn(0, 255)
                        pixels[p] = (0xFF shl 24) or (r shl 16) or (g shl 8) or bl
                    }
                    val bmp = Bitmap.createBitmap(pixels, 640, 640, Bitmap.Config.ARGB_8888)
                    logger.saveJpeg(name, bmp)
                    bmp.recycle()
                } catch (_: Throwable) {
                } finally {
                    copies.offer(copy)
                    copyPermits.release()
                }
            }
            return "img/$name.jpg"
        }

        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        onStatus("collect: warming GPU batches…")
        tfl.warmUpAllBatches()
        var f = 0
        var failures = 0
        try {
            while (running && f < maxFrames) {
                val tFrame = now()
                val held = collectBaseOverride
                val b = if (held >= 0) held % nG else f % nG
                // Half of the other ISOs before the scheme's burst and half after, each
                // side ordered so the short exposures sit next to the burst.
                val others = (0 until nG).filter { it != b }
                val shots = ArrayList<CollectShot>(4 + (nS - 1) + (nG - 1) * nS)
                for (g in others.take(others.size / 2))
                    for (s in nS - 1 downTo 0) shots += CollectShot(g, s, -1)
                for (k in 0 until 4) shots += CollectShot(b, 0, k)
                for (s in 1 until nS) shots += CollectShot(b, s, -1)
                for (g in others.drop(others.size / 2))
                    for (s in 0 until nS) shots += CollectShot(g, s, -1)

                val tRequestNs = SystemClock.elapsedRealtimeNanos()
                val handle = raw.beginBracketSequence(
                    shots.map { shutters[it.sj] to captured(it.gi) })
                var waitMs = 0.0
                var formMs = 0.0
                var inferMs = 0.0
                var logMs = 0.0
                var firstExposureNs = Long.MAX_VALUE
                var lastExposureEndNs = 0L
                var nImages = 0
                val burst = ArrayList<RawFrame>(4)
                var burstShot = -1
                var burstTs = -1L
                var preview: Bitmap? = null
                var previewDets: List<Detection> = emptyList()
                var ok = true
                try {
                    for (i in shots.indices) {
                        val shot = shots[i]
                        val tw = now()
                        val (taken, meta) = raw.takeBracketFrame(handle, i)
                        waitMs += ms(tw)
                        val takenNs = SystemClock.elapsedRealtimeNanos()
                        if (meta.timestamp in 1 until firstExposureNs) firstExposureNs = meta.timestamp
                        lastExposureEndNs = maxOf(lastExposureEndNs,
                            meta.timestamp + meta.appliedExpUs * 1_000L)
                        val tl0 = now()
                        val rawStats = rawMeanAndClip(taken, meta.black)
                        val frame = usableRange(taken, meta.black)
                        logger.row("collect_shots", listOf(f, i,
                            if (shot.burstK >= 0) "burst" else "real", shot.gi, shot.sj,
                            gains[shot.gi], meta.requestedIso, meta.appliedIso,
                            meta.requestedExpUs, meta.appliedExpUs, meta.timestamp,
                            meta.frameDurationNs, takenNs, handle.focusDistance[i],
                            handle.afState[i], handle.lensState[i],
                            "%.4f".format(rawStats[0]), "%.5f".format(rawStats[1])))
                        logMs += ms(tl0)

                        if (shot.burstK >= 0) {
                            if (shot.burstK == 0) { burstShot = i; burstTs = meta.timestamp }
                            burst += frame
                            if (shot.burstK < 3) continue
                            // All four frames are in hand: make the scheme's fifteen cells.
                            val laneN = IntArray(nG * nS) { 1 shl (it % nS) }
                            val laneRatio = DoubleArray(nG * nS) {
                                gains[it / nS].toDouble() / captured(b)
                            }
                            val tf = now()
                            val tensor = src.formExplicitBurstTensor(burst, laneN, laneRatio)
                            formMs += ms(tf)
                            val dets = tfl.detectTensorBatchAllClasses(tensor.batch)
                            inferMs += tfl.lastRunMs + tfl.lastDecodeMs
                            val tl = now()
                            var baseStats = doubleArrayOf(0.0, 0.0)
                            for (lane in 0 until nG * nS) {
                                val gi = lane / nS
                                val sj = lane % nS
                                val stats = lumaAndClipFromTensorLane(tensor, lane)
                                if (gi == b && sj == 0) baseStats = stats
                                logCell(f, "synth", gi, sj, b, captured(b), 1 shl sj,
                                    laneRatio[lane], burstShot, burstTs, stats, dets[lane], "")
                            }
                            // The base cell at 1/60 s is the first burst frame untouched, so
                            // it is also the real photo of itself.
                            val baseLane = b * nS
                            // The one bitmap made on this thread per frame, for the preview.
                            val bmp = src.selectedTensorBitmap(tensor, baseLane)
                            val path = saveLaneJpeg(tensor, baseLane,
                                "${frameName(f)}_g${gains[b]}_e${shutters[0]}")
                            logCell(f, "real", b, 0, b, captured(b), 1, laneRatio[baseLane],
                                burstShot, burstTs, baseStats, dets[baseLane], path)
                            detectionTotalAtFloor += dets[baseLane].size
                            detectionTotalAboveThresh +=
                                dets[baseLane].count { it.confidence >= selectConf }
                            preview = bmp
                            previewDets = src.detectionsForTensorPreview(
                                dets[baseLane], tensor, baseLane)
                            nImages += nG * nS + 1
                            burst.clear()
                            logMs += ms(tl)
                        } else {
                            // The real photo of one cell. Only the top level, captured at
                            // the analog ceiling, carries a ratio other than 1.
                            val ratio = gains[shot.gi].toDouble() / captured(shot.gi)
                            val tf = now()
                            val tensor = src.formExplicitGainsTensor(frame, doubleArrayOf(ratio))
                            formMs += ms(tf)
                            val dets = tfl.detectTensorBatchAllClasses(tensor.batch)[0]
                            inferMs += tfl.lastRunMs + tfl.lastDecodeMs
                            val tl = now()
                            val stats = lumaAndClipFromTensorLane(tensor, 0)
                            val path = saveLaneJpeg(tensor, 0,
                                "${frameName(f)}_g${gains[shot.gi]}_e${shutters[shot.sj]}")
                            logCell(f, "real", shot.gi, shot.sj, b, captured(shot.gi), 1,
                                ratio, i, meta.timestamp, stats, dets, path)
                            detectionTotalAtFloor += dets.size
                            detectionTotalAboveThresh += dets.count { it.confidence >= selectConf }
                            nImages++
                            logMs += ms(tl)
                        }
                    }
                } catch (t: Throwable) {
                    raw.abortBracketSequence(handle)
                    ok = false
                    failures++
                    onStatus("collect: frame $f failed (${t.message})")
                }
                if (!ok) {
                    // One lost frame is survivable; a camera that keeps failing is not.
                    if (failures >= 3) break
                    continue
                }
                failures = 0
                val tDoneNs = SystemClock.elapsedRealtimeNanos()
                val totalMs = ms(tFrame)
                val h = health.sample()
                logger.row("collect_frames", listOf(f, b, gains[b], captured(b),
                    tRequestNs, firstExposureNs, lastExposureEndNs, tDoneNs,
                    "%.1f".format((lastExposureEndNs - firstExposureNs) / 1e6),
                    "%.1f".format(waitMs), "%.1f".format(formMs), "%.1f".format(inferMs),
                    "%.1f".format(logMs), "%.1f".format(totalMs), shots.size, nImages,
                    sensors.currentYawRate, "%.2f".format(sensors.totalYawDeg),
                    sensors.currentLux, sensors.currentAccel,
                    h.batteryTemperatureC, h.thermalStatus,
                    if (h.cpuPercent < 0) "" else "%.1f".format(h.cpuPercent),
                    h.cpuMaxMhz, h.totalPssKb, h.javaHeapKb,
                    if (h.chargeUAh == Long.MIN_VALUE) "" else h.chargeUAh, h.pluggedState))
                lastFrameIdx = f
                totalFramesLogged += 1
                preview?.let { bmp ->
                    runCatching { onFrame(bmp, previewDets, gains[b], shutters[0]) }
                }
                onStatus("COLLECT f=$f base ISO ${gains[b]} | ${shots.size} shots, " +
                    "$nImages images | ${"%.0f".format(totalMs)}ms")
                f++
            }
        } finally {
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown() }
            // The logger closes as soon as this returns, so the last images must be on
            // disk first.
            runCatching {
                jpegPool.shutdown()
                detsWriter.shutdown()
                jpegPool.awaitTermination(10, java.util.concurrent.TimeUnit.SECONDS)
                detsWriter.awaitTermination(10, java.util.concurrent.TimeUnit.SECONDS)
            }
            endPass()
        }
    }

    // ---------- Collect 5x5: claim 1 on prop_c's own lattice ----------

    /** One request unit of a 5x5 collection frame: a burst of [n] frames at shutter [sj]
     *  and the base ISO, or one real shot of cell (gi, sj). */
    private class Unit55(val kind: String, val gi: Int, val sj: Int, val n: Int)

    /**
     * Claim 1 ("software synthesis reproduces the physical counterfactual") on the lattice
     * prop_c actually uses: ISO ladder x shutters 1/240..1/15. One frame holds
     *
     *  - the four bursts prop_c's probes take at the base ISO: 4 x 1/240, 4 x 1/120,
     *    4 x 1/60, 2 x 1/30. Each makes the rows prop_c makes from it by same-ISO sums of
     *    1, 2, 4 frames (the 1/240 and 1/120 sums have gaps between frames; flagged);
     *    every row at ratios to the neighbouring ISO rungs, and single frames at every ISO
     *    so large digital ratios are covered too;
     *  - the real photo of all 25 cells;
     *  - one repeat of the base ISO at 1/15 s. With the bursts' first frames (themselves
     *    real photos of the base row) this gives a real-versus-real pair at every shutter:
     *    the yardstick a synthesized-versus-real difference is judged against.
     *
     * Units are shuffled every frame, so no comparison always has the same time gap or the
     * same order. Every synthesized and real image is saved. [pipelineAB] alternates the
     * current image pipeline and the pre-2026-10-15 one frame by frame (for a static scene).
     *
     * [counterfactual] turns a frame into one moment of a replay record instead: four
     * back-to-back frames each at 1/240, 1/120 and 1/60 (about 200 ms), at the highest ISO
     * that does not clip, then one real cell. Every image is labelled with its use:
     * - "counterfactual": one image per cell built only from syntheses the 2026-10-16 claim-1
     *   analysis found faithful (1/240 and 1/120 from the first frame of their bursts; 1/60,
     *   1/30, 1/15 from 1, 2, 4 of the gap-free 1/60 frames; ISO by digital gain from the
     *   base, so darkening below it). What a baseline, or any method's physical output, sees.
     * - "proposed_input_only": sums of 2 and 4 of the 1/240 or 1/120 frames, the imperfect
     *   rows Sense-well's probe computes. For replaying the proposed's own decisions only;
     *   never a stand-in for a real capture (not faithful in the dark or in motion).
     * - "real_check": the one real cell, cycling through all 25, against which the
     *   counterfactual images keep being measured.
     *
     * [aligned] (collect_cf2, 2026-10-28) adds to a counterfactual moment, from the same
     * frames: every burst's 2- and 4-frame sums again after a tracking update
     * ([com.example.activeperception.acquire.BurstAlign]: each later frame moved back onto
     * the first, tile by tile, by the LK motion between consecutive frames), use "aligned";
     * digital ISO 3200 and 6400 (gain indices 5, 6) for every single frame and aligned sum,
     * use "gain_ext" for the single frames; and the tile motions (collect_motion.jsonl).
     */
    fun runCollect55(
        maxFrames: Int, pipelineAB: Boolean,
        onStatus: (String) -> Unit,
        onFrame: (Bitmap, List<Detection>, Int /*iso*/, Int /*expUs*/) -> Unit = { _, _, _, _ -> },
        counterfactual: Boolean = false,
        aligned: Boolean = false,
        /** collect_cf3 (2026-11-27): every burst read 2..n also on its own, at every lattice ISO,
         *  by the first read's path (read 1 is the n = 1 row already). */
        perRead: Boolean = false,
        /** collect_cf3: the 2- and 4-read sums of the 1/240 and 1/120 bursts again after the
         *  tracking update (lattice ISOs only), beside the plain sums. */
        alignShort: Boolean = false,
        /** collect_cf_lin (2026-11-27): every read as an exact linear picture (lin/), nothing
         *  detected; see the manifest's linear block. */
        linear: Boolean = false
    ) {
        val tfl = detector as? com.example.activeperception.acquire.TfliteYoloDetector
            ?: error("collect requires TfliteYoloDetector")
        val gains = v2GainRungs.copyOf()
        val ceil = v2AnalogCeil()
        val shutters = v2ShutterRungsUs.copyOf()
        val nG = gains.size
        // collect_cf2's digital rungs above the lattice: gain indices nG, nG + 1.
        val gainsExt = if (aligned) gains + intArrayOf(3200, 6400) else gains
        val nGx = gainsExt.size
        val nS = shutters.size
        val frameFloorUs = 16_750
        fun captured(gi: Int) = minOf(gains[gi], ceil)
        // Probe bursts by window-min shutter: (shutter index, frames).
        val bursts = if (counterfactual) listOf(0 to 4, 1 to 4, 2 to 4)
            else listOf(0 to 4, 1 to 4, 2 to 4, 3 to 2)
        // Counterfactual base: the highest rung whose 1/60 frame would clip on fewer than
        // this fraction of the sites, predicted from the previous moment's 1/60 frame.
        val cfClipLimit = 0.002
        // A counterfactual moment's 13 shots go in one request: a second request would wait
        // for the first one's last frame and open a gap in the middle of the moment.
        val CHUNK = if (counterfactual) 13 else 10
        val cf3 = perRead || alignShort
        startPass(if (linear) "collect_cf_lin" else if (cf3) "collect_cf3" else if (aligned) "collect_cf2" else if (counterfactual) "collect_cf" else if (pipelineAB) "collect_5x5_ab"
            else "collect_5x5", isGtReference = false,
            withFrames = false, methodParams = JSONObject()
                .put("purpose", "claim 1: every image prop_c synthesizes, beside the real " +
                    "capture of the same setting and a real-vs-real yardstick")
                .put("session", v2SessionTag)
                .put("gain_levels", JSONArray(gains.toList()))
                .put("gain_captured_at", JSONArray(gains.map { minOf(it, ceil) }))
                .put("shutters_us", JSONArray(shutters.toList()))
                .put("bursts", JSONArray(bursts.map { JSONArray(listOf(shutters[it.first], it.second)) }))
                .put("synth_rule", "rows by FIRST_N same-ISO sums of 1, 2, 4 burst frames; " +
                    "single-frame rows at every ISO, summed rows at the base ISO and its neighbours")
                .put("gapped_rule", "a sum of frames shorter than the ${frameFloorUs} us frame " +
                    "interval has gaps between its frames")
                .put("yardstick", "burst first frames and one base-ISO 1/15 s repeat vs the real shots")
                .put("order", "units shuffled per frame (seeded by frame index)")
                .put("pipeline_ab", pipelineAB)
                .put("base_iso_rotation", if (collectBaseOverride >= 0) "one base ISO per lap"
                    else "frame index mod $nG")
                .put("cell_id", "gain_idx * $nS + shutter_idx")
                .put("class_filter", "none: every COCO class, 0.01 decode floor")
                .put("white_reference", "white minus black, for synthesized and real alike")
                .apply {
                    if (counterfactual) {
                        put("purpose", "counterfactual record for offline replay: the whole " +
                            "5x5 lattice synthesized from one moment (captures ~100 ms apart)")
                        put("synth_rule", "four back-to-back frames each at 1/240, 1/120, 1/60; " +
                            "every burst gives sums of 1, 2, 4 frames at every ISO by digital gain " +
                            "from the base")
                        put("uses", JSONObject()
                            .put("counterfactual", "one faithful image per cell: 1/240 and 1/120 " +
                                "from the first frame of their bursts, 1/60, 1/30, 1/15 from 1, 2, 4 " +
                                "of the 1/60 frames; for baselines and every method's output")
                            .put("proposed_input_only", "sums of 2 and 4 of the 1/240 or 1/120 " +
                                "frames (Sense-well's probe rows); for replaying the proposed's " +
                                "decisions only, never as a real capture")
                            .put("real_check", "the one real cell per moment"))
                        put("yardstick", "one real cell per moment right after the bursts, " +
                            "cell = frame x 7 mod 25 (all 25 every 25 moments)")
                        put("order", "bursts back to back, then the real cell; not shuffled")
                        put("base_iso_rotation", "none")
                        put("base_rule", "highest rung whose first 1/60 frame would clip on " +
                            "fewer than $cfClipLimit of the sites, predicted from the previous " +
                            "moment's first 1/60 frame; the first moment starts at the top rung")
                        put("gapped_note", "1/60 sums are flagged gapped by the rule above, but " +
                            "the gap is 83 us of 16750 (0.5%)")
                    }
                    if (aligned) {
                        put("gain_levels_ext", JSONArray(gainsExt.toList()))
                        put("aligned_rule", "every burst's 2- and 4-frame sums again after a tracking " +
                            "update: frames k = 1..n-1 moved back onto frame 0 tile by tile " +
                            "(${BurstAlign.TX} x ${BurstAlign.TY} tiles, whole 2x2 quads, CFA kept) by the " +
                            "accumulated LK motion between consecutive frames (quad luma at half quad " +
                            "resolution, ${BurstAlign.PTS} corners a tile, ${BurstAlign.LEVELS} levels, " +
                            "untracked or outlying tiles from their 3x3 neighbours), then summed as FIRST_N")
                        put("uses_ext", JSONObject()
                            .put("aligned", "tracking-updated sums, at every ISO incl. 3200 and 6400")
                            .put("gain_ext", "single frames at digital ISO 3200 and 6400"))
                        put("motion_log", "collect_motion.jsonl: per burst, the consecutive-frame tile " +
                            "steps (dx, dy, points; half-quad px = 4 sites = 2 px of the 1020-wide image)")
                    }
                    if (linear) {
                        put("linear", JSONObject()
                            .put("spec", "phone capture spec 2026-11-27 (cf new capture), stored as linear pictures " +
                                "so the server makes every image; nothing is detected on the phone")
                            .put("files", "lin/f<frame>_s<shot>_<kind>.i16.z: zlib (deflate) of int16 little-endian " +
                                "RGB, row-major, nw x nh x 3 (the letterboxed content only; pad_x, pad_y, nw, nh in " +
                                "collect_lin.csv); kind r<k> = burst read k (1..4) of burst sj, mv<k> = read k moved onto " +
                                "read 1 (1/240, 1/120 bursts), real = the check cell")
                            .put("value", "8 x the linear value of the fused fill's mode 0 before its gain: per output " +
                                "pixel, R and B = 8 x (sum of its quads' sites) / n, G = 8 x (sum of G1 + G2) / (2 n), " +
                                "n its quad count (1, 2 or 4: exact integers); black removed, frame's usable white = " +
                                "white level - black (collect_lin.csv white)")
                            .put("remake", "image of n reads at ISO g: L = (sum of the n reads' values) / 8; v = L x " +
                                "(g / analog ISO of the reads); index = 0 if v <= 0 else floor(v), at most the LUT's last; " +
                                "pixel = lut[index] / 255 per channel; placed at (pad_x, pad_y) of a 640 x 640 canvas of " +
                                "114 / 255; that float tensor is the detector input (as the phone forms it)")
                            .put("lut", "lin/lut_w<white>.i32: int32 little-endian sRGB 8-bit codes for 0..white " +
                                "(Formation.srgbU8), one per usable white value")
                            .put("aligned", "mv<k>: BurstAlign as collect_cf2 (tiles ${BurstAlign.TX} x ${BurstAlign.TY}, " +
                                "accumulated consecutive steps), read k moved back onto read 1 at full resolution, then " +
                                "made linear; an aligned n-sum = r1 + mv2 + .. + mvn")
                            .put("jpeg", "the 25 counterfactual cells (cf_*) as JPEG 95 as in sos_cf_v1, not detected")
                            .put("check", "every 50th moment: lin/check_f<frame>_*.png, lossless 640 x 640 detector inputs " +
                                "formed on the phone (1/60 read 1 at the base ISO, 1/60 2- and 4-sums at the base ISO, 1/240 " +
                                "aligned 2-sum at the base ISO), to compare with the server's remake bit for bit"))
                    }
                    if (cf3) {
                        put("cf3", JSONObject()
                            .put("spec", "phone capture spec 2026-11-27 (cf new capture): sos_cf_v1 as it was, plus")
                            .put("per_read", if (!perRead) JSONObject.NULL else "every burst read k = 2..4 alone at " +
                                "every lattice ISO by digital gain from the base, the same path as read 1 (the n = 1 " +
                                "row); files *_rdK_s1x<shutter>_b<base>_g<iso>.jpg, collect_cells kind read, use read_K")
                            .put("aligned_short", if (!alignShort) JSONObject.NULL else "the 2- and 4-read sums of the " +
                                "1/240 and 1/120 bursts again after the tracking update (as collect_cf2: reads 2..n moved " +
                                "back onto read 1 tile by tile), at every lattice ISO; files *_al_s<n>x<shutter>_b<base>" +
                                "_g<iso>.jpg beside the plain *_pi_ sums; use aligned")
                            .put("raw", "not saved"))
                        put("motion_log", "collect_motion.jsonl: per aligned burst, the consecutive-frame tile steps")
                    }
                })
        logger.csv("collect_frames", listOf("frame", "base_gi", "base_iso", "base_iso_captured",
            "pipeline", "order", "t_request_ns", "t_first_exposure_ns", "t_last_exposure_end_ns",
            "t_done_ns", "capture_span_ms", "wait_ms", "formation_ms", "infer_ms", "log_ms",
            "total_ms", "n_shots", "n_images", "yaw_rate", "total_yaw_deg", "lux", "accel",
            "battery_temp_c", "thermal_status", "cpu_pct", "cpu_mhz", "pss_kb", "java_heap_kb",
            "batt_charge_uah", "batt_plugged"))
        logger.csv("collect_shots", listOf("frame", "shot", "unit", "role", "gi", "sj", "burst_k",
            "nominal_iso", "iso_req", "iso_applied", "exp_req_us", "exp_applied_us",
            "sensor_ts_ns", "frame_duration_ns", "taken_ns", "focus_distance", "af_state",
            "lens_state", "raw_mean", "raw_clip_frac"))
        if (counterfactual) logger.csv("collect_base", listOf("frame", "base_gi", "next_base_gi",
            "clip_g0", "clip_g1", "clip_g2", "clip_g3", "clip_g4"))
        logger.csv("collect_cells", listOf("frame", "pipeline", "kind", "cell", "gi", "sj",
            "nominal_iso", "exposure_us", "base_gi", "burst_sj", "source_iso_captured",
            "n_frames", "gapped", "digital_ratio", "shot", "sensor_ts_ns", "mean_luma",
            "clip_frac", "n_det", "n_det_sel", "sum_conf_vehicle", "sum_conf_all", "img_path",
            "use"))

        val detsWriter = java.util.concurrent.Executors.newSingleThreadExecutor()
        val alignPool = java.util.concurrent.Executors.newFixedThreadPool(4)
        // Runs a burst's tracking update (which fans out on alignPool) beside the detector.
        val alignLead = java.util.concurrent.Executors.newSingleThreadExecutor()
        val laneBytes = 640 * 640 * 3 * 4
        val jpegPool = java.util.concurrent.Executors.newFixedThreadPool(4)
        val copyPermits = java.util.concurrent.Semaphore(12)
        val copies = java.util.concurrent.ConcurrentLinkedQueue<java.nio.ByteBuffer>()
        fun saveLaneJpeg(tensor: Exp21TensorResult, lane: Int, name: String): String {
            if (!saveImages) return ""
            // Every image matters here, so wait for a writer rather than skip.
            if (!copyPermits.tryAcquire(5, java.util.concurrent.TimeUnit.SECONDS)) return ""
            val copy = copies.poll() ?: java.nio.ByteBuffer.allocateDirect(laneBytes)
                .order(java.nio.ByteOrder.nativeOrder())
            val view = tensor.batch.input.duplicate()
            view.position(lane * laneBytes); view.limit((lane + 1) * laneBytes)
            copy.clear(); copy.put(view)
            jpegPool.execute {
                try {
                    val pixels = IntArray(640 * 640)
                    for (p in pixels.indices) {
                        val o = p * 12
                        val r = (copy.getFloat(o) * 255f).toInt().coerceIn(0, 255)
                        val g = (copy.getFloat(o + 4) * 255f).toInt().coerceIn(0, 255)
                        val bl = (copy.getFloat(o + 8) * 255f).toInt().coerceIn(0, 255)
                        pixels[p] = (0xFF shl 24) or (r shl 16) or (g shl 8) or bl
                    }
                    val bmp = Bitmap.createBitmap(pixels, 640, 640, Bitmap.Config.ARGB_8888)
                    logger.saveJpeg(name, bmp)
                    bmp.recycle()
                } catch (_: Throwable) {
                } finally {
                    copies.offer(copy); copyPermits.release()
                }
            }
            return "img/$name.jpg"
        }
        fun usableRange(fr: RawFrame, black: Int) = RawFrame(fr.bayer, fr.width, fr.height,
            fr.cfaPattern, (fr.maxDn - black).coerceAtLeast(1.0), fr.sensorOrientation,
            fr.whiteBalance, fr.cameraToSrgb)

        val src = ParallelRawCandidateSource(grid, raw,
            colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
        raw.configureDecodeThreads(4)
        raw.startFastCapture()
        raw.armNativeDecodeValidation()
        onStatus("collect 5x5: warming GPU batches…")
        tfl.warmUpAllBatches()

        // ---- collect_cf_lin: exact linear pictures, written beside the capture (bounded in memory).
        val linDir = java.io.File(logger.dir, "lin").also { if (linear) it.mkdirs() }
        val linPool = java.util.concurrent.Executors.newFixedThreadPool(4)
        val linPermits = java.util.concurrent.Semaphore(14)
        val lutsWritten = java.util.concurrent.ConcurrentHashMap<Int, Boolean>()
        if (linear) logger.csv("collect_lin", listOf("frame", "shot", "kind", "burst_sj", "k", "base_gi",
            "analog_iso", "exposure_us", "sensor_ts_ns", "black", "white", "orientation", "nw", "nh", "pad_x",
            "pad_y", "bytes", "path", "lut"))
        /** Writes [fr]'s linear picture as lin/[name].i16.z on the pool; the row goes to collect_lin. */
        fun saveLinear(fr: RawFrame, name: String, row: List<Any?>) {
            linPermits.acquire()
            linPool.execute {
                try {
                    val w = fr.width / 2; val h = fr.height / 2
                    val deg = (fr.sensorOrientation % 360 + 360) % 360
                    val ow = if (deg == 90 || deg == 270) h else w
                    val oh = if (deg == 90 || deg == 270) w else h
                    val sc = minOf(640f / ow, 640f / oh)
                    val nw = Math.round(ow * sc); val nh = Math.round(oh * sc)
                    val out = ShortArray(nw * nh * 3)
                    check(NativeTensorPreprocessor.fillLinearX8(fr.bayer, fr.width, fr.height, fr.cfaPattern,
                        fr.sensorOrientation, 640, 0, nh, out)) { "linear fill failed" }
                    val bytes = java.nio.ByteBuffer.allocate(out.size * 2).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                    bytes.asShortBuffer().put(out)
                    val file = java.io.File(linDir, "$name.i16.z")
                    java.util.zip.DeflaterOutputStream(java.io.BufferedOutputStream(java.io.FileOutputStream(file)),
                        java.util.zip.Deflater(1)).use { it.write(bytes.array()) }
                    val white = fr.maxDn.toInt()
                    val lutName = "lut_w$white.i32"
                    if (lutsWritten.putIfAbsent(white, true) == null) {
                        val lut = java.nio.ByteBuffer.allocate((white + 1) * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                        for (v in 0..white) lut.putInt(com.example.activeperception.acquire.Formation.srgbU8(v.toDouble(), fr.maxDn))
                        java.io.File(linDir, lutName).writeBytes(lut.array())
                    }
                    logger.row("collect_lin", row + listOf(fr.sensorOrientation, nw, nh, (640 - nw) / 2, (640 - nh) / 2,
                        file.length(), "lin/$name.i16.z", "lin/$lutName"))
                } catch (t: Throwable) {
                    android.util.Log.e("SosCollect", "linear $name failed", t)
                } finally { linPermits.release() }
            }
        }
        /** Every 50th moment: a phone-formed detector input as a lossless PNG (lin/check_*). */
        fun saveCheckPng(tensor: Exp21TensorResult, lane: Int, name: String) {
            val bmp = src.selectedTensorBitmap(tensor, lane)
            java.io.FileOutputStream(java.io.File(linDir, "$name.png")).use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
            bmp.recycle()
        }
        /** Forms and detects lanes [laneN] x [ratio] of [frs] in chunks of at most [maxLanes]:
         *  the source caches one tensor buffer per lane count (17 lanes = 83 MB), so few small
         *  counts keep the 512 MB heap clear. Each lane goes to [each] (tensor, lane in that
         *  tensor, lane in the list, its detections) while its chunk's tensor is current.
         *  Returns the formation and inference ms. */
        fun formAndDetect(frs: List<RawFrame>, laneN: List<Int>, ratio: List<Double>, maxLanes: Int,
                          each: (Exp21TensorResult, Int, Int, List<Detection>) -> Unit): DoubleArray {
            var fMs = 0.0; var iMs = 0.0
            var start = 0
            while (start < laneN.size) {
                val end = minOf(laneN.size, start + maxLanes)
                val tf = now()
                val t = src.formExplicitBurstTensor(frs, laneN.subList(start, end).toIntArray(),
                    ratio.subList(start, end).toDoubleArray())
                fMs += ms(tf)
                val d = tfl.detectTensorBatchAllClasses(t.batch)
                iMs += tfl.lastRunMs + tfl.lastDecodeMs
                for (l in start until end) each(t, l - start, l, d[l - start])
                start = end
            }
            return doubleArrayOf(fMs, iMs)
        }
        // collect_cf2 forms up to 31 lanes a burst: in chunks of 7 (one 34 MB buffer).
        val maxLanes = if (aligned || cf3) 7 else Int.MAX_VALUE
        /** Fraction of a decoded frame's sampled sites (black removed) that would clip if its
         *  gain were multiplied by [scale]. */
        fun clipFractionAt(fr: RawFrame, scale: Double): Double {
            val px = fr.bayer
            val clipAt = (fr.maxDn - 4.0) / scale
            val step = (px.size / 100_000).coerceAtLeast(1) or 1
            var clipped = 0; var count = 0; var i = 0
            while (i < px.size) { if (px[i] >= clipAt) clipped++; count++; i += step }
            return if (count == 0) 0.0 else clipped.toDouble() / count
        }
        var cfBase = nG - 1
        var f = 0
        var failures = 0
        try {
            while (running && f < maxFrames) {
                val tFrame = now()
                val held = collectBaseOverride
                val b = when {
                    counterfactual -> cfBase
                    held >= 0 -> held % nG
                    else -> f % nG
                }
                val legacy = pipelineAB && f % 2 == 1
                val pipeline = if (legacy) "legacy" else "current"
                raw.decodeMode = if (legacy) 1 else 0
                src.resampleMode = if (legacy) 1 else 0

                val units = ArrayList<Unit55>()
                for ((sj, n) in bursts) units += Unit55("burst", b, sj, n)
                if (counterfactual) {
                    val cell = (f * 7) % (nG * nS)
                    units += Unit55("real", cell / nS, cell % nS, 1)
                } else {
                    for (gi in 0 until nG) for (sj in 0 until nS) units += Unit55("real", gi, sj, 1)
                    units += Unit55("repeat", b, nS - 1, 1)
                    units.shuffle(java.util.Random(f.toLong() * 7919L + 17L))
                }
                // Expand to shots, in requests of at most CHUNK shots (bursts never split). A
                // request is issued when the previous one's last frame has been taken, so at
                // most one request's decoded frames (12.5 MB each) wait in memory: 40 shots
                // in flight at once exhausted the 512 MB heap.
                class Shot(val unit: Int, val k: Int, val chunk: Int, val idx: Int)
                val shots = ArrayList<Shot>()
                val chunkSizes = ArrayList<Int>()
                run {
                    var chunk = 0; var inChunk = 0
                    for ((ui, u) in units.withIndex()) {
                        if (inChunk + u.n > CHUNK && inChunk > 0) { chunkSizes += inChunk; chunk++; inChunk = 0 }
                        repeat(u.n) { k -> shots += Shot(ui, k, chunk, inChunk); inChunk++ }
                    }
                    chunkSizes += inChunk
                }
                fun setting(s: Shot): Pair<Int, Int> { val u = units[s.unit]; return shutters[u.sj] to captured(u.gi) }
                val handles = arrayOfNulls<RawSensorCapturer.BracketHandle>(chunkSizes.size)
                fun issue(c: Int) {
                    if (c < chunkSizes.size && handles[c] == null)
                        handles[c] = raw.beginBracketSequence(shots.filter { it.chunk == c }.map(::setting))
                }
                val tRequestNs = SystemClock.elapsedRealtimeNanos()
                issue(0)

                var waitMs = 0.0; var formMs = 0.0; var inferMs = 0.0; var logMs = 0.0
                var firstExposureNs = Long.MAX_VALUE; var lastExposureEndNs = 0L
                var nImages = 0
                val burst = ArrayList<RawFrame>(4)
                var burstShot = -1; var burstTs = -1L
                var preview: Bitmap? = null
                var previewDets: List<Detection> = emptyList()
                var ok = true
                fun logCell(kind: String, gi: Int, sj: Int, burstSj: Int, sourceIso: Int, nFrames: Int,
                            gapped: Boolean, ratio: Double, shot: Int, ts: Long, stats: DoubleArray,
                            dets: List<Detection>, imgPath: String, use: String = "") {
                    val cell = gi * nS + sj
                    var sumAll = 0.0; var nSel = 0
                    for (d in dets) if (d.confidence >= selectConf) { sumAll += d.confidence; nSel++ }
                    logger.row("collect_cells", listOf(f, pipeline, kind, cell, gi, sj, gainsExt[gi],
                        shutters[sj], b, burstSj, sourceIso, nFrames, if (gapped) 1 else 0,
                        "%.4f".format(ratio), shot, ts, "%.4f".format(stats[0]), "%.5f".format(stats[1]),
                        dets.size, nSel, "%.3f".format(sumConf(dets)), "%.3f".format(sumAll), imgPath,
                        use))
                    val fr = f
                    detsWriter.execute {
                        val arr = JSONArray()
                        for (d in dets) arr.put(detJson(d))
                        logger.jsonl("collect_dets", JSONObject().put("frame", fr).put("pipeline", pipeline)
                            .put("kind", kind).put("cell", cell).put("base_gi", b).put("burst_sj", burstSj)
                            .put("n_frames", nFrames).put("use", use).put("dets", arr))
                    }
                }
                try {
                    for (i in shots.indices) {
                        val s = shots[i]
                        val u = units[s.unit]
                        val tw = now()
                        val handle = handles[s.chunk]!!
                        val hi = s.idx
                        val (taken, meta) = raw.takeBracketFrame(handle, hi)
                        // This request is fully in hand: start the next one now.
                        if (hi == chunkSizes[s.chunk] - 1) issue(s.chunk + 1)
                        waitMs += ms(tw)
                        val takenNs = SystemClock.elapsedRealtimeNanos()
                        if (meta.timestamp in 1 until firstExposureNs) firstExposureNs = meta.timestamp
                        lastExposureEndNs = maxOf(lastExposureEndNs, meta.timestamp + meta.appliedExpUs * 1_000L)
                        val tl0 = now()
                        val rawStats = rawMeanAndClip(taken, meta.black)
                        val frame = usableRange(taken, meta.black)
                        logger.row("collect_shots", listOf(f, i, s.unit, u.kind, u.gi, u.sj,
                            if (u.kind == "burst") s.k else -1, gains[u.gi], meta.requestedIso,
                            meta.appliedIso, meta.requestedExpUs, meta.appliedExpUs, meta.timestamp,
                            meta.frameDurationNs, takenNs, handle.focusDistance[hi],
                            handle.afState[hi], handle.lensState[hi],
                            "%.4f".format(rawStats[0]), "%.5f".format(rawStats[1])))
                        logMs += ms(tl0)
                        if (u.kind == "burst") {
                            if (s.k == 0) { burstShot = i; burstTs = meta.timestamp }
                            if (counterfactual && s.k == 0 && u.sj == 2) {
                                val clip = DoubleArray(nG) { g ->
                                    clipFractionAt(frame, captured(g).toDouble() / captured(b))
                                }
                                val next = (nG - 1 downTo 0).firstOrNull { clip[it] < cfClipLimit } ?: 0
                                logger.row("collect_base", listOf(f, b, next) +
                                    clip.map { "%.5f".format(it) })
                                cfBase = next
                            }
                            burst += frame
                            if (linear) {
                                val bTs = meta.timestamp
                                saveLinear(frame, "f%04d_s%02d_b%d_r%d".format(f, i, u.sj, s.k + 1),
                                    listOf(f, i, "read", u.sj, s.k + 1, b, meta.appliedIso, meta.appliedExpUs, bTs,
                                        meta.black, frame.maxDn.toInt()))
                                nImages++
                                if (s.k < u.n - 1) continue
                                val tl = now()
                                // The 25 counterfactual cells, as in sos_cf_v1, formed but not detected.
                                val cfN = ArrayList<Int>(); val cfR = ArrayList<Double>(); val cfG = ArrayList<Int>(); val cfS = ArrayList<Int>()
                                if (u.sj < 2) for (g in 0 until nG) { cfN += 1; cfR += gains[g].toDouble() / captured(b); cfG += g; cfS += u.sj }
                                else { var n = 1; var row = u.sj
                                    while (n <= u.n && row < nS) { for (g in 0 until nG) { cfN += n; cfR += gains[g].toDouble() / captured(b); cfG += g; cfS += row }; n *= 2; row++ } }
                                var st = 0
                                while (st < cfN.size) {
                                    val en = minOf(cfN.size, st + 7)
                                    val tf = now()
                                    val t = src.formExplicitBurstTensor(burst, cfN.subList(st, en).toIntArray(), cfR.subList(st, en).toDoubleArray())
                                    formMs += ms(tf)
                                    for (l in st until en) {
                                        val path = saveLaneJpeg(t, l - st, "${frameName(f)}_cf_s${cfN[l]}x${shutters[u.sj]}_b${gains[b]}_g${gains[cfG[l]]}")
                                        logCell("synth_nodet", cfG[l], cfS[l], u.sj, captured(b), cfN[l], cfN[l] > 1 && shutters[u.sj] < frameFloorUs,
                                            cfR[l], burstShot, burstTs, doubleArrayOf(Double.NaN, Double.NaN), emptyList(), path, "counterfactual")
                                    }
                                    nImages += en - st
                                    st = en
                                }
                                val check = f % 50 == 0
                                if (check && u.sj == 2) {
                                    val t = src.formExplicitBurstTensor(burst, intArrayOf(1, 2, 4), DoubleArray(3) { gains[b].toDouble() / captured(b) })
                                    for ((l, n) in listOf(1, 2, 4).withIndex()) saveCheckPng(t, l, "check_f%04d_s%dx%d_g%d".format(f, n, shutters[u.sj], gains[b]))
                                }
                                // 1/240, 1/120: reads 2..n moved onto read 1 (as collect_cf2), saved linear.
                                if (u.sj < 2 && u.n > 1) {
                                    val ta = now()
                                    val bw = burst[0].width; val bh = burst[0].height
                                    val pyr = burst.map { fr -> alignPool.submit(java.util.concurrent.Callable {
                                        BurstAlign.pyramid(fr.bayer, fr.width, fr.height) }) }.map { it.get() }
                                    val steps = (1 until burst.size).map { k -> BurstAlign.step(pyr[k - 1], pyr[k], alignPool) }
                                    val acc = BurstAlign.accumulate(steps)
                                    val moved = acc.withIndex().map { (k, m) -> alignPool.submit(java.util.concurrent.Callable {
                                        BurstAlign.moveBack(burst[k + 1].bayer, bw, bh, m) }) }.mapIndexed { k, job ->
                                        val fr = burst[k + 1]
                                        RawFrame(job.get(), fr.width, fr.height, fr.cfaPattern, fr.maxDn, fr.sensorOrientation,
                                            fr.whiteBalance, fr.cameraToSrgb)
                                    }
                                    val alignMs = ms(ta)
                                    moved.forEachIndexed { k, mfr ->
                                        saveLinear(mfr, "f%04d_s%02d_b%d_mv%d".format(f, burstShot + k + 1, u.sj, k + 2),
                                            listOf(f, burstShot + k + 1, "moved", u.sj, k + 2, b, meta.appliedIso, meta.appliedExpUs,
                                                -1L, meta.black, mfr.maxDn.toInt()))
                                    }
                                    nImages += moved.size
                                    if (check && u.sj == 0) {
                                        val t = src.formExplicitBurstTensor(listOf(burst[0], moved[0]), intArrayOf(2),
                                            doubleArrayOf(gains[b].toDouble() / captured(b)))
                                        saveCheckPng(t, 0, "check_f%04d_al_s2x%d_g%d".format(f, shutters[u.sj], gains[b]))
                                    }
                                    val fr0 = f; val bsj = u.sj
                                    val stepJson = JSONArray(steps.map { stp -> JSONArray(stp.map { t ->
                                        JSONArray(listOf(Math.round(t[0] * 1000) / 1000.0, Math.round(t[1] * 1000) / 1000.0, t[2].toInt())) }) })
                                    detsWriter.execute {
                                        logger.jsonl("collect_motion", JSONObject().put("frame", fr0).put("burst_sj", bsj)
                                            .put("tiles", JSONArray(listOf(BurstAlign.TX, BurstAlign.TY)))
                                            .put("align_ms", alignMs).put("steps", stepJson))
                                    }
                                }
                                logMs += ms(tl)
                                burst.clear()
                                continue
                            }
                            if (s.k < u.n - 1) continue
                            // Rows prop_c makes from this burst: n = 1, 2, 4 frames.
                            val laneBurst = ArrayList<Int>(); val laneRatio = ArrayList<Double>()
                            val laneGi = ArrayList<Int>(); val laneSj = ArrayList<Int>()
                            var n = 1; var row = u.sj
                            while (n <= u.n && row < nS) {
                                val gis = if (n == 1 && aligned) (0 until nGx).toList()
                                    else if (n == 1 || counterfactual) (0 until nG).toList()
                                    else (maxOf(0, b - 1)..minOf(nG - 1, b + 1)).toList()
                                for (g in gis) {
                                    laneBurst += n; laneRatio += gainsExt[g].toDouble() / captured(b)
                                    laneGi += g; laneSj += row
                                }
                                n *= 2; row++
                            }
                            // collect_cf2: the tracking update (CPU) runs while the plain sums are
                            // formed and detected (GPU), and is joined after them.
                            val frozen = ArrayList(burst)
                            val alignThis = (aligned || (alignShort && u.sj < 2)) && u.n > 1
                            val alignJob = if (alignThis) alignLead.submit(java.util.concurrent.Callable {
                                val ta = now()
                                val bw = frozen[0].width; val bh = frozen[0].height
                                val pyr = frozen.map { fr -> alignPool.submit(java.util.concurrent.Callable {
                                    BurstAlign.pyramid(fr.bayer, fr.width, fr.height) }) }.map { it.get() }
                                val steps = (1 until frozen.size).map { k -> BurstAlign.step(pyr[k - 1], pyr[k], alignPool) }
                                val acc = BurstAlign.accumulate(steps)
                                val movedJobs = acc.withIndex().map { (k, m) -> alignPool.submit(java.util.concurrent.Callable {
                                    BurstAlign.moveBack(frozen[k + 1].bayer, bw, bh, m) }) }
                                val moved = ArrayList<RawFrame>(frozen.size)
                                moved += frozen[0]
                                movedJobs.forEachIndexed { k, job ->
                                    val fr = frozen[k + 1]
                                    moved += RawFrame(job.get(), fr.width, fr.height, fr.cfaPattern, fr.maxDn,
                                        fr.sensorOrientation, fr.whiteBalance, fr.cameraToSrgb)
                                }
                                Triple(moved, steps, ms(ta))
                            }) else null
                            val tl = now()
                            val fi = formAndDetect(burst, laneBurst, laneRatio, maxLanes) { tensor, tLane, lane, laneDets ->
                                val gi = laneGi[lane]; val sj = laneSj[lane]
                                val stats = lumaAndClipFromTensorLane(tensor, tLane)
                                val gapped = laneBurst[lane] > 1 && shutters[u.sj] < frameFloorUs
                                // Sums of short frames are the proposed's imperfect probe rows.
                                val use = when {
                                    !counterfactual -> ""
                                    gi >= nG -> "gain_ext"
                                    laneBurst[lane] > 1 && u.sj < 2 -> "proposed_input_only"
                                    else -> "counterfactual"
                                }
                                val tag = when (use) {
                                    "counterfactual" -> "cf_"; "proposed_input_only" -> "pi_"; "gain_ext" -> "gx_"; else -> ""
                                }
                                val path = saveLaneJpeg(tensor, tLane, "${frameName(f)}_${tag}s${laneBurst[lane]}x" +
                                    "${shutters[u.sj]}_b${gains[b]}_g${gainsExt[gi]}")
                                logCell("synth", gi, sj, u.sj, captured(b), laneBurst[lane], gapped,
                                    laneRatio[lane], burstShot, burstTs, stats, laneDets, path, use)
                                if (laneBurst[lane] == 1 && gi == b && u.sj == 2) {
                                    preview = src.selectedTensorBitmap(tensor, tLane)
                                    previewDets = src.detectionsForTensorPreview(laneDets, tensor, tLane)
                                }
                            }
                            formMs += fi[0]; inferMs += fi[1]
                            nImages += laneBurst.size
                            logMs += ms(tl) - fi[0] - fi[1]
                            if (perRead) {
                                // cf3: reads 2..n of the burst alone, every lattice ISO (read 1 is the n = 1 row).
                                for (k in 1 until burst.size) {
                                    val tr = now()
                                    val rfi = formAndDetect(listOf(burst[k]), List(nG) { 1 },
                                        List(nG) { g -> gains[g].toDouble() / captured(b) }, maxLanes) { rTensor, tLane, lane, laneDets ->
                                        val stats = lumaAndClipFromTensorLane(rTensor, tLane)
                                        val path = saveLaneJpeg(rTensor, tLane, "${frameName(f)}_rd${k + 1}_s1x" +
                                            "${shutters[u.sj]}_b${gains[b]}_g${gains[lane]}")
                                        logCell("read", lane, u.sj, u.sj, captured(b), 1, false,
                                            gains[lane].toDouble() / captured(b), burstShot + k, burstTs, stats, laneDets,
                                            path, "read_${k + 1}")
                                    }
                                    formMs += rfi[0]; inferMs += rfi[1]
                                    nImages += nG
                                    logMs += ms(tr) - rfi[0] - rfi[1]
                                }
                            }
                            if (alignJob != null) {
                                // Tracking update: frames 1..n-1 moved back onto frame 0.
                                val tw0 = now()
                                val (moved, steps, alignMs) = alignJob.get()
                                val alignWaitMs = ms(tw0)
                                val aBurst = ArrayList<Int>(); val aRatio = ArrayList<Double>()
                                val aGi = ArrayList<Int>(); val aSj = ArrayList<Int>()
                                var an = 2; var arow = u.sj + 1
                                val aGains = if (aligned) nGx else nG
                                while (an <= u.n && arow < nS) {
                                    for (g in 0 until aGains) {
                                        aBurst += an; aRatio += gainsExt[g].toDouble() / captured(b)
                                        aGi += g; aSj += arow
                                    }
                                    an *= 2; arow++
                                }
                                val tal = now()
                                val afi = formAndDetect(moved, aBurst, aRatio, maxLanes) { aTensor, tLane, lane, laneDets ->
                                    val gi = aGi[lane]; val sj = aSj[lane]
                                    val stats = lumaAndClipFromTensorLane(aTensor, tLane)
                                    val gapped = shutters[u.sj] < frameFloorUs
                                    val path = saveLaneJpeg(aTensor, tLane, "${frameName(f)}_al_s${aBurst[lane]}x" +
                                        "${shutters[u.sj]}_b${gains[b]}_g${gainsExt[gi]}")
                                    logCell("aligned", gi, sj, u.sj, captured(b), aBurst[lane], gapped,
                                        aRatio[lane], burstShot, burstTs, stats, laneDets, path, "aligned")
                                }
                                formMs += afi[0]; inferMs += afi[1]
                                nImages += aBurst.size
                                val fr = f; val bsj = u.sj
                                val stepJson = JSONArray(steps.map { st -> JSONArray(st.map { t ->
                                    JSONArray(listOf(Math.round(t[0] * 1000) / 1000.0, Math.round(t[1] * 1000) / 1000.0, t[2].toInt())) }) })
                                detsWriter.execute {
                                    logger.jsonl("collect_motion", JSONObject().put("frame", fr).put("burst_sj", bsj)
                                        .put("tiles", JSONArray(listOf(BurstAlign.TX, BurstAlign.TY)))
                                        .put("align_ms", alignMs).put("align_wait_ms", alignWaitMs).put("steps", stepJson))
                                }
                                logMs += ms(tal) - afi[0] - afi[1]
                            }
                            burst.clear()
                        } else if (linear) {
                            saveLinear(frame, "f%04d_s%02d_real_g%d_e%d".format(f, i, gains[u.gi], shutters[u.sj]),
                                listOf(f, i, "real", u.sj, 1, u.gi, meta.appliedIso, meta.appliedExpUs, meta.timestamp,
                                    meta.black, frame.maxDn.toInt()))
                            nImages++
                        } else {
                            val ratio = gains[u.gi].toDouble() / captured(u.gi)
                            val tf = now()
                            val tensor = src.formExplicitGainsTensor(frame, doubleArrayOf(ratio))
                            formMs += ms(tf)
                            val dets = tfl.detectTensorBatchAllClasses(tensor.batch)[0]
                            inferMs += tfl.lastRunMs + tfl.lastDecodeMs
                            val tl = now()
                            val stats = lumaAndClipFromTensorLane(tensor, 0)
                            val path = saveLaneJpeg(tensor, 0, "${frameName(f)}_${u.kind}_g${gains[u.gi]}_e${shutters[u.sj]}")
                            logCell(u.kind, u.gi, u.sj, -1, captured(u.gi), 1, false, ratio, i,
                                meta.timestamp, stats, dets, path, if (counterfactual) "real_check" else "")
                            detectionTotalAtFloor += dets.size
                            detectionTotalAboveThresh += dets.count { it.confidence >= selectConf }
                            nImages++
                            logMs += ms(tl)
                        }
                    }
                } catch (t: Throwable) {
                    handles.forEach { h -> h?.let { raw.abortBracketSequence(it) } }
                    ok = false; failures++
                    android.util.Log.e("SosCollect", "frame $f failed", t)
                    onStatus("collect 5x5: frame $f failed (${t.message})")
                }
                if (!ok) {
                    // The failed frame keeps its own index (its partial rows stay in the
                    // shot and cell logs) and is marked here, so a retry never shares it.
                    logger.row("collect_frames", listOf(f, b, gains[b], captured(b), pipeline,
                        "failed", tRequestNs))
                    burst.clear()
                    f++
                    if (failures >= 3) break
                    continue
                }
                failures = 0
                if (f == 0) writeDecodeCheck()
                val tDoneNs = SystemClock.elapsedRealtimeNanos()
                val totalMs = ms(tFrame)
                val h = health.sample()
                logger.row("collect_frames", listOf(f, b, gains[b], captured(b), pipeline,
                    units.joinToString(" ") { "${it.kind[0]}${it.gi}${it.sj}" },
                    tRequestNs, firstExposureNs, lastExposureEndNs, tDoneNs,
                    "%.1f".format((lastExposureEndNs - firstExposureNs) / 1e6),
                    "%.1f".format(waitMs), "%.1f".format(formMs), "%.1f".format(inferMs),
                    "%.1f".format(logMs), "%.1f".format(totalMs), shots.size, nImages,
                    sensors.currentYawRate, "%.2f".format(sensors.totalYawDeg),
                    sensors.currentLux, sensors.currentAccel, h.batteryTemperatureC, h.thermalStatus,
                    if (h.cpuPercent < 0) "" else "%.1f".format(h.cpuPercent), h.cpuMaxMhz,
                    h.totalPssKb, h.javaHeapKb,
                    if (h.chargeUAh == Long.MIN_VALUE) "" else h.chargeUAh, h.pluggedState))
                lastFrameIdx = f
                totalFramesLogged += 1
                preview?.let { bmp -> runCatching { onFrame(bmp, previewDets, gains[b], shutters[2]) } }
                onStatus((if (linear) "COLLECT CF LIN" else if (cf3) "COLLECT CF3" else if (aligned) "COLLECT CF2" else if (counterfactual) "COLLECT CF" else "COLLECT55") +
                    " f=$f base ISO ${gains[b]} $pipeline | ${shots.size} shots, " +
                    "$nImages images | ${"%.0f".format(totalMs)}ms")
                f++
            }
        } finally {
            raw.decodeMode = 0
            src.resampleMode = 0
            runCatching { raw.stopFastCapture() }
            runCatching { src.shutdown() }
            runCatching { linPool.shutdown(); linPool.awaitTermination(60, java.util.concurrent.TimeUnit.SECONDS) }
            runCatching {
                jpegPool.shutdown(); detsWriter.shutdown(); alignPool.shutdownNow(); alignLead.shutdownNow()
                jpegPool.awaitTermination(30, java.util.concurrent.TimeUnit.SECONDS)
                detsWriter.awaitTermination(10, java.util.concurrent.TimeUnit.SECONDS)
            }
            endPass()
        }
    }

    /** Mean level and clipped fraction of a decoded Bayer frame, both relative to the
     *  usable range above black. Sampled, so it costs a fraction of a millisecond. */
    private fun rawMeanAndClip(frame: RawFrame, black: Int): DoubleArray {
        val px = frame.bayer
        val top = (frame.maxDn - black).coerceAtLeast(1.0)
        val clipAt = top - 4.0
        val step = (px.size / 100_000).coerceAtLeast(1) or 1   // odd, so all CFA sites are hit
        var sum = 0L
        var clipped = 0
        var count = 0
        var i = 0
        while (i < px.size) {
            val v = px[i]
            sum += v
            if (v >= clipAt) clipped++
            count++
            i += step
        }
        return if (count == 0) doubleArrayOf(0.0, 0.0)
        else doubleArrayOf(sum.toDouble() / count / top, clipped.toDouble() / count)
    }

    /** Mean luma and clipped fraction of one tensor lane, over the image area only: the
     *  letterbox padding is a flat gray that would otherwise pull every mean toward it. */
    private fun lumaAndClipFromTensorLane(tensor: Exp21TensorResult, lane: Int): DoubleArray {
        val input = tensor.batch.input
        val t = tensor.batch.transforms[lane]
        val size = 640
        val padX = Math.ceil(t.padX).toInt().coerceIn(0, size / 2 - 1)
        val padY = Math.ceil(t.padY).toInt().coerceIn(0, size / 2 - 1)
        val base = lane * size * size * 3 * 4
        var sum = 0.0
        var clipped = 0
        var count = 0
        var y = padY
        while (y < size - padY) {
            var x = padX + (y % 3)
            while (x < size - padX) {
                val o = base + (y * size + x) * 12
                val r = input.getFloat(o)
                val g = input.getFloat(o + 4)
                val bl = input.getFloat(o + 8)
                sum += r * 0.299 + g * 0.587 + bl * 0.114
                if (r >= 0.995f || g >= 0.995f || bl >= 0.995f) clipped++
                count++
                x += 3
            }
            y += 3
        }
        return if (count == 0) doubleArrayOf(0.0, 0.0)
        else doubleArrayOf(sum / count, clipped.toDouble() / count)
    }

    // ---------- shared helpers ----------

    /** Writes the manifest, opens the shared logs, and arms [running]. Modes with their own
     *  row schema pass `withFrames = false`. */
    private fun startPass(method: String, isGtReference: Boolean,
                          withFrames: Boolean = true,
                          methodParams: JSONObject? = null) {
        passStartMs = System.currentTimeMillis()
        val w = if (raw.captureWidth > 0) raw.captureWidth else -1
        val h = if (raw.captureHeight > 0) raw.captureHeight else -1
        writeManifest(method, isGtReference, w, h, methodParams)
        if (withFrames) logger.csv("frames", headers())
        wireImuLog()
        if (tickRecord) {
            val former = ParallelRawCandidateSource(grid, raw, nThreads = 2,
                colorPipeline = ColorPipeline.ORIGINAL_GAIN_SRGB, burstWindow = BurstWindow.FIRST_N)
            tickFormer = former
            val ceilNow = v2AnalogCeil()
            raw.tickNominalIsoFor = { p -> if (ceilNow > 0 && p >= ceilNow) Duel.ISOS.last() else p }
            ticks = TickRecorder(logger, former, StepClock.nowNs(), tickPeriodMs * 1_000_000L,
                { tickSourceOverride ?: raw.parallelTickSource() }).also { it.start() }
        }
        detectionTotalAboveThresh = 0
        detectionTotalAtFloor = 0
        totalFramesLogged = 0
        running = true
    }

    private fun endPass() {
        unwireImuLog()
        val tickSummary = ticks?.let { t -> runCatching { t.stop() }; t.summary() }
        ticks = null
        tickSourceOverride = null
        runCatching { tickFormer?.shutdown() }
        tickFormer = null
        logger.flush()
        // Written so the run's totals can be cited from the logs alone.
        runCatching {
            val summary = JSONObject()
                .put("total_frames_logged", totalFramesLogged)
                .put("total_dets_above_threshold", detectionTotalAboveThresh)
                .put("total_dets_at_floor", detectionTotalAtFloor)
                .put("select_conf_threshold", selectConf)
                .put("detector_conf_floor", 0.01)
                .put("ts_ms", System.currentTimeMillis())
                .put("tick_record", tickSummary ?: JSONObject.NULL)
            val sp = speedMeter.result(sensors.totalYawDeg, System.currentTimeMillis())
            ExperimentSession.lastLapS = sp.lapS
            fun num(v: Double): Any = if (v.isNaN()) JSONObject.NULL else Math.round(v * 1000) / 1000.0
            summary.put("limo_measured", JSONObject()
                .put("seconds", num(sp.seconds)).put("laps", num(sp.laps)).put("lap_s", num(sp.lapS))
                .put("turn_yaw_rate_rad_s", num(sp.turnRateRadS))
                .put("turn_threshold_rad_s", LimoSpeedMeter.TURN_RAD_S)
                .put("gravity_locked", sensors.gravityLocked))
            java.io.File(logger.dir, "summary.json").writeText(summary.toString(2))
        }
    }

    private fun frameName(idx: Int) = "frame_%04d".format(idx)

    /** Mean luma of a formed bitmap as a fraction of white, for SAFE_CELL's brightness target. */
    private fun meanLumaRatio(bmp: Bitmap): Double {
        val w = bmp.width; val h = bmp.height
        val px = IntArray(w * h); bmp.getPixels(px, 0, w, 0, 0, w, h)
        val step = (px.size / 100_000).coerceAtLeast(1)
        var sum = 0L; var count = 0
        var i = 0
        while (i < px.size) {
            val p = px[i]
            val r = (p ushr 16) and 0xFF
            val g = (p ushr 8) and 0xFF
            val b = p and 0xFF
            sum += (r * 299 + g * 587 + b * 114) / 1000
            count++
            i += step
        }
        return if (count == 0) 0.0 else (sum.toDouble() / count) / 255.0
    }

    /** [meanLumaRatio] computed straight from one 640x640x3 HWC float lane of the batch
     *  tensor, so SAFE_CELL never materializes a Bitmap. Same sampling stride and BT.601
     *  weights; differs from the Bitmap path only by its 8-bit quantization (<1/255 per
     *  sample), far below the ~2x brightness gaps the log-distance pick discriminates. */
    private fun meanLumaFromTensorLane(input: java.nio.ByteBuffer, lane: Int): Double {
        val pixels = 640 * 640
        val base = lane * pixels * 3 * 4
        val step = (pixels / 100_000).coerceAtLeast(1)
        var sum = 0.0; var count = 0
        var p = 0
        while (p < pixels) {
            val o = base + p * 3 * 4
            sum += input.getFloat(o) * 0.299 + input.getFloat(o + 4) * 0.587 +
                input.getFloat(o + 8) * 0.114
            count++
            p += step
        }
        return if (count == 0) 0.0 else sum / count
    }

    /** Mean RAW value as a fraction of white, for Custom AE's brightness feedback. */
    private fun meanRawRatio(frame: RawFrame): Double {
        val pixels = frame.bayer
        val step = (pixels.size / 100_000).coerceAtLeast(1)
        var sum = 0L; var count = 0
        var i = 0
        while (i < pixels.size) { sum += pixels[i].toLong(); count++; i += step }
        return if (count == 0 || frame.maxDn <= 0) 0.0
        else (sum.toDouble() / count) / frame.maxDn
    }

    /** Closed-loop AE driving mean brightness toward [targetRatio]. ISO absorbs the correction
     *  first and exposure only grows once ISO clamps, which keeps motion blur down. Unlike
     *  phone AE it is fully determined by the brightness sequence, so runs are reproducible. */
    /** Custom AE clamped to the device's real sensitivity range: a request past the range
     *  is never metadata-approved, so the capture times out ("obtained 0/N ... ISO1600
     *  failures=0"). Also capped at the analog ceiling when the HAL reports one — the S26U
     *  fine sweep measured RAW response linear to exactly ISO 1200 and DEAD above it, so
     *  requesting more only mislabels the exposure metadata without changing the pixels. */
    private fun customAeForDevice(): CustomAeBrightness {
        val rawCeiling = if (raw.maxAnalogIso > 0) raw.maxAnalogIso else raw.sensorIsoMax
        return CustomAeBrightness(
            isoMin = maxOf(100, raw.sensorIsoMin),
            isoMax = minOf(1600, rawCeiling))
    }

    private class CustomAeBrightness(
        val targetRatio: Double = 0.40,    // bright but short of clipping
        val isoMin: Int = 100,
        val isoMax: Int = 1600,
        // Exposure clamps aligned to the v2 lattice envelope (1/480..1/30), so every
        // method shares one operating range; 33 ms doubles as the motion-blur cap.
        val expMinUs: Int = 2083,
        val expMaxUs: Int = 33_333,
        val maxStep: Double = 4.0          // per-call scale limit, damps dim -> bright swings
    ) {
        fun next(currentIso: Int, currentExpUs: Int, lastRatio: Double): Pair<Int, Int> {
            if (lastRatio < 0.001) return Pair(currentIso, currentExpUs)  // no signal — hold
            val scale = (targetRatio / lastRatio).coerceIn(1.0 / maxStep, maxStep)
            val newIso = (currentIso * scale).toInt().coerceIn(isoMin, isoMax)
            val resScale = scale * currentIso / newIso       // what ISO could not absorb
            val newExp = (currentExpUs * resScale).toInt().coerceIn(expMinUs, expMaxUs)
            return Pair(newIso, newExp)
        }

        fun toJson(): JSONObject = JSONObject()
            .put("target_ratio", targetRatio)
            .put("iso_min", isoMin).put("iso_max", isoMax)
            .put("exp_min_us", expMinUs).put("exp_max_us", expMaxUs)
            .put("max_step", maxStep)
    }

    /** ISO + exposure tag for filenames. Milliseconds when the exposure is whole, microseconds
     *  otherwise, so it is always lossless. No dots — they confuse extension parsing. */
    private fun isoExpTag(iso: Int, expUs: Int): String =
        if (expUs % 1000 == 0) "iso${iso}_exp${expUs / 1000}ms"
        else "iso${iso}_exp${expUs}us"

    /** Physical ISO × digitalBoost. Every bitmap goes through a formation path that applies
     *  the boost, so this is the number that matches what a JPEG actually looks like, and it
     *  is what JPEG filenames and the cell-grid UI use. RAW files keep physical ISO. */
    private fun effIso(iso: Int): Int = (iso * grid.digitalBoost).toInt()

    /** One bitmap from one capture that was already taken at the requested cell, so no digital
     *  re-gain beyond digitalBoost. Goes through the parallel path for the LUT and worker pool. */
    private fun bitmapFromRaw(frame: RawFrame): Bitmap =
        parallelFormation.formAllCells(listOf(frame), intArrayOf(grid.cell(0, 0)))[0]

    /** Shared formation path for the modes that capture separately from forming. Same
     *  implementation Proposed uses, so Bench measures the deployed cost. */
    private val parallelFormation by lazy {
        ParallelRawCandidateSource(grid, raw, colorPipeline = colorPipeline)
    }
    private fun formCells(frames: List<RawFrame>, cells: IntArray): List<Bitmap> =
        parallelFormation.formAllCells(frames, cells)
}

/**
 * Lap-session state that the activity sets and every run reads: the activity builds a new
 * MeasurementController for each run, so it cannot live on the controller (it did until
 * 2026-10-20, and a run's first lap was logged as -1 and the lighting was lost).
 */
object ExperimentSession {
    /** 0 when a block's run starts, the block's completed laps at every new lap, -1
     *  outside a lap session. */
    @Volatile var runLap: Int = -1
    /** The lighting the operator pressed (bright / dim / dark), and the session id; written
     *  into every run's manifest while set. */
    @Volatile var lighting: String = ""
    @Volatile var session: String = ""
    /** The Limo speed the operator picked (slow / avg / fast, "" for none); kept across runs
     *  until changed and written into every run's manifest while set. */
    @Volatile var limoSpeed: String = ""
    /** The last run's lap time from the gyro, s; NaN when it turned under half a lap. */
    @Volatile var lastLapS: Double = Double.NaN
}
