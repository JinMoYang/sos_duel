package com.example.activeperception

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Diagnostics only (2026-11-12): where a run's threads ran and whether they got a core.
 *
 * On 11-04 the sense alignment took 43-105 ms on the Limo, on 11-12 14-22 ms with the same
 * code, tiles and similar clocks (frames.csv `cpu_mhz` is the fastest core's clock, not the
 * one the work ran on). This records, per thread, from /proc/self/task/<tid>/:
 *  - schedstat: time on a core, time runnable but waiting for one (ns), times it was run;
 *  - stat field 39: the core it last ran on;
 * and every core's current clock (cpufreq scaling_cur_freq). The S26 Ultra has two clusters:
 * cpu0-5 (capacity 741, up to 3.63 GHz) and cpu6-7 (1024, up to 4.74 GHz).
 */
class CoreLog(threads: Map<String, Int>) {
    private val names = threads.keys.toList()
    private val ids = names.map { threads.getValue(it) }.toIntArray()

    class Snap(val runNs: LongArray, val waitNs: LongArray, val slices: LongArray)

    fun snap(): Snap {
        val r = LongArray(ids.size); val w = LongArray(ids.size); val s = LongArray(ids.size)
        for (i in ids.indices) schedstat(ids[i])?.let { r[i] = it[0]; w[i] = it[1]; s[i] = it[2] }
        return Snap(r, w, s)
    }

    /** The core each tracked thread last ran on, -1 where unreadable. */
    fun cores(): IntArray = IntArray(ids.size) { lastCpu(ids[it]) }

    /** Per thread over [a]..[b]: [ms on a core, ms waiting for one, times run]. */
    fun window(a: Snap, b: Snap): JSONObject = JSONObject().also { o ->
        for (i in ids.indices) o.put(names[i], JSONArray()
            .put(r2((b.runNs[i] - a.runNs[i]) / 1e6)).put(r2((b.waitNs[i] - a.waitNs[i]) / 1e6))
            .put(b.slices[i] - a.slices[i]))
    }

    fun coresJson(c: IntArray): JSONObject = JSONObject().also { o -> for (i in ids.indices) o.put(names[i], c[i]) }

    fun tidsJson(): JSONObject = JSONObject().also { o -> for (i in ids.indices) o.put(names[i], ids[i]) }

    companion object {
        private fun r2(x: Double) = Math.round(x * 100) / 100.0

        private val cpuDirs: List<File> by lazy {
            (File("/sys/devices/system/cpu").listFiles { f -> f.name.matches(Regex("cpu\\d+")) } ?: emptyArray())
                .sortedBy { it.name.removePrefix("cpu").toInt() }
        }

        private fun readOrNull(f: File): String? = runCatching { f.readText().trim() }.getOrNull()

        fun schedstat(tid: Int): LongArray? = runCatching {
            File("/proc/self/task/$tid/schedstat").readText().trim().split(' ').map { it.toLong() }.toLongArray()
        }.getOrNull()

        /** stat field 39 (processor). Field 2 (comm) may hold spaces: split after the last ')'. */
        fun lastCpu(tid: Int): Int = runCatching {
            val s = File("/proc/self/task/$tid/stat").readText()
            s.substring(s.lastIndexOf(')') + 2).split(' ')[36].toInt()
        }.getOrDefault(-1)

        /** Every core's current clock, MHz (-1 where unreadable), cpu0 first. */
        fun freqsMhz(): JSONArray = JSONArray().also { a ->
            for (d in cpuDirs) a.put(readOrNull(File(d, "cpufreq/scaling_cur_freq"))?.toLongOrNull()?.div(1000) ?: -1)
        }

        /** Once per run: each core's capacity, top clock and cluster. */
        fun cpus(): JSONArray = JSONArray().also { a ->
            for (d in cpuDirs) a.put(JSONObject().put("cpu", d.name)
                .put("capacity", readOrNull(File(d, "cpu_capacity")) ?: JSONObject.NULL)
                .put("max_mhz", readOrNull(File(d, "cpufreq/cpuinfo_max_freq"))?.toLongOrNull()?.div(1000) ?: JSONObject.NULL)
                .put("related", readOrNull(File(d, "cpufreq/related_cpus")) ?: JSONObject.NULL))
        }

        /** The thread whose name starts with [prefix] (names are cut to 15 characters), or null. */
        fun findTid(prefix: String): Int? = runCatching {
            File("/proc/self/task").listFiles()?.firstOrNull { readOrNull(File(it, "comm"))?.startsWith(prefix) == true }
                ?.name?.toInt()
        }.getOrNull()

        /** Every thread of the app now: tid, name, ms on a core and waiting since it started, last core,
         *  cgroup cpuset and allowed cores. The run's start and end records; their difference per tid
         *  is who used the cores during the run. */
        fun allThreads(): JSONArray = JSONArray().also { a ->
            for (t in File("/proc/self/task").listFiles() ?: emptyArray()) {
                val tid = t.name.toIntOrNull() ?: continue
                val ss = schedstat(tid)
                val allowed = readOrNull(File(t, "status"))?.lineSequence()
                    ?.firstOrNull { it.startsWith("Cpus_allowed_list") }?.substringAfter(':')?.trim()
                a.put(JSONObject().put("tid", tid).put("name", readOrNull(File(t, "comm")) ?: "")
                    .put("run_ms", ss?.let { r2(it[0] / 1e6) } ?: JSONObject.NULL)
                    .put("wait_ms", ss?.let { r2(it[1] / 1e6) } ?: JSONObject.NULL)
                    .put("slices", ss?.get(2) ?: JSONObject.NULL)
                    .put("cpu", lastCpu(tid))
                    .put("cpuset", readOrNull(File(t, "cpuset")) ?: JSONObject.NULL)
                    .put("cpus_allowed", allowed ?: JSONObject.NULL))
            }
        }
    }
}
