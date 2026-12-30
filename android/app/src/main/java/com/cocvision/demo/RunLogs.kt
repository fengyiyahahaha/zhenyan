package com.cocvision.demo

import java.io.File
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/** Only named app diagnostics may be exported. Leave the old place directory intact. */
internal class RunLogs(base: File) {
    private val root = File(base, "diagnostics")
    private val legacy = File(base, "place")
    private val oldFiles = listOf("report.json", "log.txt")
    private val textFiles = oldFiles + listOf("info.txt", "result.txt", "stock.jsonl")
    private val strips = listOf("tray-before.png", "tray-after.png")
    private val paths = Regex("""(?:content://|file://|/storage/|/data/|/sdcard/)[^\s"']+""")
    private fun time(ms: Long) = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.CHINA).format(Date(ms))
    private fun runs() = root.listFiles().orEmpty().filter {
        it.isDirectory && it.name.matches(Regex("""\d{13}"""))
    }.sortedByDescending { it.name }

    fun begin(task: String, details: String): File? = runCatching {
        val current = runs()
        val now = maxOf(System.currentTimeMillis(), (current.firstOrNull()?.name?.toLong() ?: 0L) + 1)
        val dir = File(root, now.toString())
        check(dir.mkdirs())
        File(dir, "info.txt").writeText("$task\n${time(now)}\n$details\n")
        for (expired in current.drop(7)) {
            for (name in textFiles + strips + "report.json.tmp") File(expired, name).delete()
            expired.delete()
        }
        dir
    }.getOrNull()

    fun finish(dir: File?, result: String) {
        if (dir != null) runCatching {
            File(dir, "result.txt").writeText(paths.replace(result.take(8192), "[本地路径]"))
        }
    }

    fun entries(): List<File> {
        val current = runs()
        return if (oldFiles.any { File(legacy, it).isFile }) current + legacy else current
    }

    private fun stamp(dir: File) = dir.name.toLongOrNull()
        ?: maxOf(File(legacy, "report.json").lastModified(), File(legacy, "log.txt").lastModified())

    fun name(dir: File) = "Zhenyan-" + SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date(stamp(dir))) + ".zip"

    private fun note(dir: File, name: String): String = runCatching {
        File(dir, name).takeIf { it.isFile && it.length() <= 65536 }?.readText()?.trim().orEmpty()
    }.getOrDefault("")

    fun title(dir: File): String {
        val date = time(stamp(dir)).drop(5)
        if (dir == legacy) return "$date　升级前摆阵"
        val task = note(dir, "info.txt").substringBefore('\n')
        val text = note(dir, "result.txt")
        val state = when {
            text.isBlank() -> "无结束记录"
            listOf("停止", "停下", "出错", "失败", "未核实", "未完成", "核对最后").any { it in text } -> "需检查"
            else -> "已记录"
        }
        return "$date　$task · $state"
    }

    fun summary(dir: File): String {
        if (dir == legacy) return "升级前摆阵　${time(stamp(dir))}\n仅有旧版最后留下的记录，可能不完整。"
        val detail = note(dir, "result.txt").ifBlank { "没有结束记录，可以导出已有内容。" }
        return paths.replace(note(dir, "info.txt") + "\n\n" + detail, "[本地路径]")
    }

    fun hasStrips(dir: File) = dir != legacy && strips.any { File(dir, it).isFile }

    fun oldReport(dir: File) = if (dir == legacy) note(dir, "report.json") else ""

    fun write(dir: File, output: OutputStream, includeStrips: Boolean) {
        require(dir in entries()) { "该记录已过期" }
        ZipOutputStream(output.buffered()).use { zip ->
            fun add(name: String, data: ByteArray) {
                zip.putNextEntry(ZipEntry(name))
                zip.write(data)
                zip.closeEntry()
            }
            add("summary.txt", summary(dir).toByteArray())
            for (name in if (dir == legacy) oldFiles else textFiles) {
                val file = File(dir, name)
                if (!file.isFile) continue
                val long = file.length() > 2_097_152L
                val content = if (!long) file.readText() else {
                    file.inputStream().use { input ->
                        input.channel.position(file.length() - 2_097_152L)
                        input.bufferedReader().readText().substringAfter('\n')
                    }
                }
                add(if (long) "$name.tail.txt" else name, paths.replace(content, "[本地路径]").toByteArray())
            }
            if (includeStrips && dir != legacy) for (name in strips) {
                val file = File(dir, name)
                if (file.isFile && file.length() in 1..1_000_000L) add(name, file.readBytes())
            }
        }
    }
}
