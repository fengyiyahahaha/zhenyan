package com.cocvision.demo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Typeface
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.provider.Settings
import android.util.Base64
import android.view.View
import android.widget.CheckBox
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.IntentCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import com.cocvision.demo.databinding.ActivityMainBinding
import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

    private companion object {

        val worker: ExecutorService = Executors.newSingleThreadExecutor()
        var namesJson: String = "[]"
        var inputSize: Int = 1280
        const val CHINA = "com.tencent.tmgp.supercell.clashofclans"
        const val WAIT = 8
        const val PHONE_READY = false
        const val FAST_READY = true
    }

    private var sampleIndex = 0
    private var busy = false
    private var waiting: Uri? = null
    private var counted = 101
    @Volatile private var shown: File? = null
    private var layoutPath = ""
    private var reviewDialog: ReviewDialog? = null
    private var lookSeconds = 0.0
    private val logs by lazy { RunLogs(filesDir) }
    private var recognitionLog: File? = null
    private var pendingLog: String? = null
    private var attachTray = false
    private val saveLog = registerForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
        val id = pendingLog
        pendingLog = null
        if (uri != null) {
            val entry = logs.entries().firstOrNull { it.name == id }
            if (entry == null) notifyLog("记录不存在，请重新选择") else exportLog(entry, attachTray, uri)
        }
    }
    private var shareRequest: Pair<Intent, Boolean>? = null
    private val authorize = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        val request = shareRequest ?: return@registerForActivityResult
        val grant = result.data
        if (result.resultCode != RESULT_OK || grant == null || Build.VERSION.SDK_INT < 30) {
            shareRequest = null
            binding.status.text = "未授权屏幕共享，未操作游戏"
        } else {
            CaptureService.request(this, grant) { capture, error ->
                shareRequest = null
                if (isDestroyed || isFinishing) capture?.finish()
                else if (capture == null) binding.status.text = error
                else startPlacement(request.first, request.second, capture)
            }
        }
    }

    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) startAlignment { copyUriToCache(uri) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        binding = ActivityMainBinding.inflate(layoutInflater)
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { root, insets ->
            val safe = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            root.setPadding(safe.left, safe.top, safe.right, safe.bottom)
            insets
        }
        setContentView(binding.root)
        title = getString(R.string.app_name) + "  " + PlaceService.version
        pendingLog = savedInstanceState?.getString("pendingLog")
        attachTray = savedInstanceState?.getBoolean("attachTray") == true
        binding.logButton.setOnClickListener { showLogs() }

        binding.pickButton.setOnClickListener { if (!expired()) pickImage.launch("image/*") }
        if (BuildConfig.EXPIRES > 0) binding.intro.text = getString(R.string.trial, lastDay()) + "\n\n" + binding.intro.text
        if (!expired()) mustRead()
        binding.sampleButton.setOnClickListener {
            if (expired()) return@setOnClickListener
            val samples = assets.list("samples")?.filter { it.endsWith(".jpg") }?.sorted().orEmpty()
            if (samples.isEmpty()) {
                binding.status.text = "安装包里没有示例图"
            } else {
                val name = samples[sampleIndex % samples.size]
                sampleIndex++
                startAlignment { copyAssetToCache("samples/$name", "sample.jpg") }
            }
        }

        val view = binding.boundaryView
        binding.moveUpLeft.setOnClickListener { view.nudge(-1, 0) }
        binding.moveDownRight.setOnClickListener { view.nudge(1, 0) }
        binding.moveUpRight.setOnClickListener { view.nudge(0, -1) }
        binding.moveDownLeft.setOnClickListener { view.nudge(0, 1) }
        binding.grow.setOnClickListener { view.resize(1) }
        binding.shrink.setOnClickListener { view.resize(-1) }
        binding.confirmButton.setOnClickListener { startRecognition(view.boundaryJson()) }
        binding.skipButton.setOnClickListener { startRecognition("") }

        binding.placeButton.setOnClickListener { askAndPlace() }
        binding.inspectButton.visibility = if (cannot() == null) View.VISIBLE else View.GONE
        binding.shareScreen.visibility = binding.inspectButton.visibility
        binding.inspectButton.setOnClickListener { askAndPlace(inspect = true) }
        binding.reviewButton.setOnClickListener { reviewLayout() }
        binding.slotButton.isClickable = false
        binding.modeFast.isEnabled = FAST_READY && cannot() == null && !phone()
        binding.modeSteady.isEnabled = cannot() == null
        binding.slotButton.visibility = if (cannot() == null && screen() == (2800 to 1840)) View.VISIBLE else View.GONE
        binding.modeGroup.isSingleSelection = true
        binding.modeGroup.isSelectionRequired = true
        binding.modeGroup.check(if (mode() == "fast") R.id.modeFast else R.id.modeSteady)
        binding.modeGroup.addOnButtonCheckedListener { _, id, on ->
            if (on) { getPreferences(MODE_PRIVATE).edit().putString("mode", if (id == R.id.modeFast) "fast" else "steady").apply(); showMode() }
        }
        showMode()
        binding.realignButton.setOnClickListener { binding.placePanel.visibility = View.GONE; binding.alignPanel.visibility = View.VISIBLE }
        binding.slotButton.setText(R.string.slot_none)
        if (savedInstanceState == null) takeShared(intent)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        outState.putString("pendingLog", pendingLog)
        outState.putBoolean("attachTray", attachTray)
        super.onSaveInstanceState(outState)
    }

    private fun logInfo(): String {
        val d = resources.displayMetrics
        val (w, h) = if (Build.VERSION.SDK_INT >= 30) screen() else d.widthPixels to d.heightPixels
        return "阵眼 " + PlaceService.version + " · Android API " + Build.VERSION.SDK_INT + " · $w×$h"
    }

    private fun notifyLog(message: String) {
        Toast.makeText(applicationContext, message, Toast.LENGTH_LONG).show()
    }

    private fun showLogs() {
        if (busy || PlaceService.live?.working == true) return notifyLog("请等本次任务结束后再导出")
        val list = logs.entries()
        val dialog = AlertDialog.Builder(this).setTitle(R.string.run_logs).setNegativeButton("关闭", null)
        if (list.isEmpty()) {
            dialog.setMessage("暂时没有记录。识别、检测或摆阵后会保留最近 8 次任务。")
        } else {
            dialog.setItems(list.map(logs::title).toTypedArray()) { _, index -> showLog(list[index]) }
        }
        dialog.show()
    }

    private fun showLog(dir: File) {
        val previous = logs.oldReport(dir).takeIf { it.isNotEmpty() }?.let {
            runCatching { JSONObject(it).optString("text") }.getOrNull()
        }.orEmpty()
        val summary = (logs.summary(dir) + if (previous.isBlank()) "" else "\n" + previous).take(650)
        val strips = CheckBox(this).apply {
            text = "附带最后一次仓库底栏局部图，便于核对图标与数量"
            isChecked = false
        }
        val dialog = AlertDialog.Builder(this).setTitle("导出这次记录")
            .setMessage(summary + "\n\n仅导出所选任务的诊断信息，不含整屏和导入原图。文件由你自行发送。")
            .setNegativeButton("返回") { _, _ -> showLogs() }
        if (logs.hasStrips(dir)) dialog.setView(strips)
        val choose = android.content.DialogInterface.OnClickListener { _, _ ->
            pendingLog = dir.name
            attachTray = strips.isChecked
            try {
                saveLog.launch(logs.name(dir))
            } catch (_: android.content.ActivityNotFoundException) {
                pendingLog = null
                notifyLog("系统文件选择器不可用，请尝试导出到下载目录")
            }
        }
        if (Build.VERSION.SDK_INT >= 29) {
            dialog.setPositiveButton("导出 ZIP") { _, _ -> exportLog(dir, strips.isChecked, null) }
            dialog.setNeutralButton("另存为", choose)
        } else dialog.setPositiveButton("导出 ZIP", choose)
        dialog.show()
    }

    private fun exportLog(dir: File, images: Boolean, chosen: Uri?) {
        worker.execute {
            val resolver = applicationContext.contentResolver
            var created: Uri? = null
            val message = try {
                val name = logs.name(dir)
                if (chosen == null && Build.VERSION.SDK_INT >= 29) {
                    val values = ContentValues().apply {
                        put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                        put(MediaStore.MediaColumns.MIME_TYPE, "application/zip")
                        put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/Zhenyan")
                        put(MediaStore.MediaColumns.IS_PENDING, 1)
                    }
                    created = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                }
                val uri = checkNotNull(chosen ?: created)
                check(uri.scheme == "content")
                checkNotNull(resolver.openOutputStream(uri, "w")).use { logs.write(dir, it, images) }
                if (created != null && Build.VERSION.SDK_INT >= 29) {
                    val values = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
                    check(resolver.update(uri, values, null, null) > 0)
                    val column = MediaStore.MediaColumns.DISPLAY_NAME
                    val saved = runCatching {
                        resolver.query(uri, arrayOf(column), null, null, null)?.use {
                            if (it.moveToFirst()) it.getString(0) else null
                        }
                    }.getOrNull() ?: name
                    "已导出到 Download/Zhenyan/$saved"
                } else "已导出到所选位置"
            } catch (_: Exception) {
                created?.let { runCatching { resolver.delete(it, null, null) } }
                "导出失败，请检查空间或使用另一种保存方式"
            }
            runOnUiThread { notifyLog(message) }
        }
    }

    private fun lastDay() = java.text.SimpleDateFormat("M 月 d 日 HH:mm", java.util.Locale.CHINA).format(java.util.Date(BuildConfig.EXPIRES))

    private fun mustRead() {
        val memo = getPreferences(MODE_PRIVATE)
        if (maxOf(memo.getInt("read", 0), memo.getInt("skippedIntro", 0)) >= BuildConfig.VERSION_CODE) return
        val ok = AlertDialog.Builder(this).setTitle(R.string.must_title).setMessage(R.string.must).setCancelable(false)
            .setNegativeButton(R.string.must_skip) { _, _ -> memo.edit().putInt("skippedIntro", BuildConfig.VERSION_CODE).apply() }
            .setPositiveButton(R.string.must_ok) { _, _ -> memo.edit().putInt("read", BuildConfig.VERSION_CODE).apply() }.show()
            .getButton(AlertDialog.BUTTON_POSITIVE)
        ok.isEnabled = false
        for (left in WAIT downTo 0) ok.postDelayed({
            ok.text = getString(R.string.must_ok) + if (left > 0) "（$left）" else ""
            ok.isEnabled = left == 0
        }, (WAIT - left) * 1000L)
    }

    private fun expired(): Boolean {
        if (BuildConfig.EXPIRES == 0L) return false
        val memo = getPreferences(MODE_PRIVATE)
        val now = maxOf(System.currentTimeMillis(), memo.getLong("seen", 0L), BuildConfig.BUILT)
        memo.edit().putLong("seen", now).apply()
        if (now < BuildConfig.EXPIRES) return false
        AlertDialog.Builder(this).setTitle(R.string.over_title).setMessage(getString(R.string.over, lastDay())).setPositiveButton(R.string.over_ok, null).show()
        return true
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        takeShared(intent)
    }

    private fun takeShared(intent: Intent) {
        if (intent.action != Intent.ACTION_SEND || expired()) return
        val uri = IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java) ?: return

        if (busy) { waiting = uri; Toast.makeText(this, R.string.next_image, Toast.LENGTH_LONG).show() } else startAlignment { copyUriToCache(uri) }
    }

    private fun startAlignment(getImage: () -> File) {
        if (busy) return
        if (PlaceService.live?.working == true) {
            binding.status.setText(R.string.place_busy)
            return
        }
        setBusy(true, getString(R.string.preparing))
        binding.comparison.visibility = View.GONE
        binding.menuPreview.setImageDrawable(null)
        binding.menuPreview.visibility = View.GONE
        shown = null
        layoutPath = ""
        binding.boundaryView.clearImage()
        binding.results.removeAllViews()
        binding.alignPanel.visibility = View.GONE
        binding.placePanel.visibility = View.GONE
        val info = logInfo()
        worker.execute {
            recognitionLog = logs.begin("截图识别", info)
            try {
                val image = getImage()
                ensureReady()
                val mobile = Python.getInstance().getModule("coc_vision.mobile")
                val started = System.currentTimeMillis()
                lookAt(image)
                if (isDestroyed) return@execute
                val preview = File(cacheDir, "aligned_input.png")
                runOnUiThread { binding.status.setText(R.string.comparing) }
                val proposal = withModel("walls.onnx") {
                    val wall = WallModel(it, File(filesDir, "wall_ms.txt"))
                    JSONObject(mobile.callAttr("propose", image.absolutePath, preview.absolutePath, wall).toString())
                }
                lookSeconds = (System.currentTimeMillis() - started) / 1000.0
                val aligned = if (proposal.optBoolean("normalized")) preview else image
                val bitmap = if (proposal.optBoolean("ok")) loadSampled(aligned, 1600) else null
                if (bitmap == null) logs.finish(recognitionLog, proposal.optString("error", "打开图片失败"))
                else logs.finish(recognitionLog, "等待地图对齐\n" + proposal.optString("comparison"))
                runOnUiThread {
                    if (isDestroyed) return@runOnUiThread
                    setBusy(false, "")
                    if (bitmap == null) {
                        binding.status.text = proposal.optString("error", "打不开这张图片")
                    } else {
                        shown = aligned
                        binding.comparison.text = proposal.optString("comparison")
                        binding.comparison.visibility = if (binding.comparison.text.isEmpty()) View.GONE else View.VISIBLE
                        binding.boundaryView.setup(bitmap, proposal)
                        binding.alignHint.setText(
                            when {
                                proposal.optBoolean("sure") -> R.string.align_hint
                                proposal.optBoolean("auto") -> R.string.align_hint_check
                                else -> R.string.align_hint_manual
                            }
                        )

                        proposal.optJSONArray("screen_notes")?.let { hints ->
                            for (i in 0 until hints.length()) binding.alignHint.append("\n" + hints.getString(i))
                        }
                        if (proposal.optBoolean("sure")) {
                            startRecognition(binding.boundaryView.boundaryJson(), proposal.optBoolean("selected"))
                        } else binding.alignPanel.visibility = View.VISIBLE
                    }
                }
            } catch (e: Throwable) {
                logs.finish(recognitionLog, "识别准备失败 " + e.javaClass.simpleName + "\n" + e.message)
                runOnUiThread { setBusy(false, "出错了：${e.javaClass.simpleName}: ${e.message}") }
            }
        }
    }

    private fun startRecognition(boundaryJson: String, selected: Boolean = false) {
        if (expired() || PlaceService.live?.working == true) return
        if (busy) return
        binding.alignPanel.visibility = View.GONE
        binding.placePanel.visibility = View.GONE
        setBusy(true, getString(R.string.working))
        binding.results.removeAllViews()
        worker.execute {
            val started = System.currentTimeMillis()
            val result: JSONObject = try {
                recognize(boundaryJson, selected = selected).also { lookForHoles(it) }
            } catch (e: Throwable) {
                JSONObject().put("ok", false).put("error", "出错了：${e.javaClass.simpleName}: ${e.message}")
            }
            val seconds = lookSeconds + (System.currentTimeMillis() - started) / 1000.0
            val notes = result.optJSONArray("notes")?.toString().orEmpty()
            val message = if (result.optBoolean("ok")) result.optString("summary") else result.optString("error")
            logs.finish(recognitionLog, message + "\n" + notes + "\n择优识别 " + selected + " · 用时 " + seconds + " 秒")
            runOnUiThread { showResult(result, seconds) }
        }
    }

    private fun lookAt(image: File) {
        val mobile = Python.getInstance().getModule("coc_vision.mobile")
        withModel("detector.onnx") { session ->
            fun detect(first: ByteArray, label: Int) {
                var input = first
                var times = 0
                while (input.isNotEmpty() && !isDestroyed) {
                    val message = getString(label, ++times)
                    runOnUiThread { binding.status.text = message }
                    input = mobile.callAttr("step", runModel(session, input)).toJava(ByteArray::class.java)
                }
            }
            detect(mobile.callAttr("prepare", image.absolutePath, namesJson, inputSize, true)
                .toJava(ByteArray::class.java), R.string.looking)
            if (isDestroyed) return
            runOnUiThread { binding.status.setText(R.string.restoring) }
            try {
                detect(mobile.callAttr("begin_repair").toJava(ByteArray::class.java), R.string.looking_hd)
            } catch (_: Exception) {
                mobile.callAttr("skip_repair")
            }
        }
    }

    private fun recognize(payload: String, editing: Boolean = false, selected: Boolean = false): JSONObject {
        val target = if (editing && File(layoutPath).parentFile?.name == "result") "revised" else "result"
        val dir = File(cacheDir, target).apply { mkdirs() }.absolutePath
        val mobile = Python.getInstance().getModule("coc_vision.mobile")
        fun run(model: WallModel?) = if (editing) mobile.callAttr("edit", payload, dir, model)
            else mobile.callAttr("finish", dir, payload, model, selected)
        val said = if (selected || "walls.onnx" !in (assets.list("") ?: emptyArray())) run(null)
            else withModel("walls.onnx") { run(WallModel(it, File(filesDir, "wall_ms.txt"))) }
        return JSONObject(said.toString())
    }

    private fun reviewLayout() {
        val image = shown ?: return
        if (busy || layoutPath.isEmpty() || expired()) return
        if (PlaceService.live?.working == true) {
            binding.status.setText(R.string.place_busy)
            return
        }
        val status = binding.status.text.toString()
        setBusy(true, "正在载入核对图…")
        worker.execute {
            val bitmap = runCatching { loadSampled(image, 2400) }.getOrNull()
            runOnUiThread {
                if (isDestroyed || isFinishing) return@runOnUiThread
                if (bitmap == null) {
                    setBusy(false, "原图不可用，请重新选图。")
                    return@runOnUiThread
                }
                val dialog = ReviewDialog(this, bitmap, worker, binding.placeButton.isEnabled,
                    save = { edits -> recognize(edits, editing = true).also { lookForHoles(it) } },
                    finish = { result, seconds, place ->
                        if (result != null) {
                            binding.results.removeAllViews()
                            showResult(result, seconds)
                            binding.root.post { binding.root.scrollTo(0, 0) }
                        }
                        if (place && binding.placeButton.isEnabled && waiting == null) askAndPlace()
                    })
                reviewDialog = dialog
                dialog.setOnDismissListener {
                    reviewDialog = null
                    if (busy && !isDestroyed) setBusy(false, status)
                }
                dialog.show()
            }
        }
    }

    override fun onDestroy() {
        reviewDialog?.dismiss()
        super.onDestroy()
    }

    private fun lookForHoles(result: JSONObject) {
        val layout = result.optString("layout"); val image = shown ?: return
        if (layout.isEmpty()) return
        try {
            val found = JSONObject(Python.getInstance().getModule("autoplace.phone").callAttr("look", layout, image.absolutePath, File(filesDir, "place").absolutePath).toString())
            result.put("count", found.optInt("count", 101))
            if (found.optInt("n") > 0) result.put("holes", found)
        } catch (e: Exception) { }
    }

    private inline fun <T> withModel(name: String, use: (OrtSession) -> T): T {
        val file = copyAssetToCache(name, name, overwrite = false)
        val session = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(4)
            OrtEnvironment.getEnvironment().createSession(file.absolutePath, options)
        }
        return session.use(use)
    }

    private fun ensureReady() {
        if (!Python.isStarted()) {
            Python.start(AndroidPlatform(applicationContext))
        }
        if (namesJson == "[]") {
            val meta = JSONObject(assets.open("detector.json").bufferedReader().use { it.readText() })
            namesJson = meta.getJSONArray("names").toString()
            inputSize = meta.getInt("size")
        }
    }

    inner class MenuModel(private val session: OrtSession) {
        fun run(input: ByteArray) = runModel(session, input, 160)
    }

    private fun runModel(activeSession: OrtSession, inputBytes: ByteArray, size: Int = inputSize): ByteArray {
        val env = OrtEnvironment.getEnvironment()
        val floats = ByteBuffer.wrap(inputBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val shape = longArrayOf(1, 3, size.toLong(), size.toLong())
        OnnxTensor.createTensor(env, floats, shape).use { tensor ->
            val inputName = activeSession.inputNames.first()
            activeSession.run(mapOf(inputName to tensor)).use { outputs ->
                val out = (outputs[0] as OnnxTensor).floatBuffer
                val bytes = ByteBuffer.allocate(out.remaining() * 4).order(ByteOrder.LITTLE_ENDIAN)
                bytes.asFloatBuffer().put(out)
                return bytes.array()
            }
        }
    }

    class WallModel(private val session: OrtSession, private val note: File) {
        fun run(picture: ByteArray, around: ByteArray): ByteArray {
            val began = android.os.SystemClock.elapsedRealtime(); val env = OrtEnvironment.getEnvironment()
            fun tensor(bytes: ByteArray, vararg shape: Long) = OnnxTensor.createTensor(env, ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(), shape)
            tensor(picture, 1, 3, 1200, 1200).use { a -> tensor(around, 1, 5, 50, 50).use { b ->
                session.run(mapOf("picture" to a, "around" to b)).use { outputs ->
                    val out = (outputs[0] as OnnxTensor).floatBuffer
                    try { note.appendText("${android.os.SystemClock.elapsedRealtime() - began}\n") } catch (e: Exception) { }
                    return ByteBuffer.allocate(out.remaining() * 4).order(ByteOrder.LITTLE_ENDIAN).also { it.asFloatBuffer().put(out) }.array()
                }
            } }
        }
    }

    private fun showResult(result: JSONObject, seconds: Double) {
        setBusy(false, "")
        if (!result.optBoolean("ok")) {
            binding.status.text = result.optString("error", "识别失败")
            return
        }
        binding.status.text = result.optString("summary") + String.format("（用时 %.1f 秒）", seconds)

        layoutPath = result.optString("layout")
        counted = result.optInt("count", 101)

        val warnings = result.optJSONArray("notes")?.toString().orEmpty()
        val aligned = !warnings.contains("没有对齐地图边界") && !warnings.contains("重新对齐边界")
        binding.placePanel.visibility = if (layoutPath.isNotEmpty()) View.VISIBLE else View.GONE
        val checks = result.optJSONArray("doubtful")?.length() ?: 0
        val gaps = result.optJSONArray("glow")?.length() ?: 0
        binding.reviewButton.text = getString(R.string.review) +
            if (checks + gaps > 0) "  ·  待核对 $checks 处，疑似漏建 $gaps 处" else ""
        binding.placeButton.isEnabled = aligned && cannot() == null
        if (!aligned) addText(getString(R.string.place_align_first), bold = false)

        result.optJSONObject("holes")?.let {
            addText(it.optString("text"), bold = true)
            addImage(File(it.optString("image")))
        }

        val notes = result.optJSONArray("notes")
        if (notes != null) {
            for (i in 0 until notes.length()) addText("提醒：" + notes.getString(i), bold = false)
        }
        val images = result.getJSONArray("images")
        for (i in 0 until images.length()) {
            val item = images.getJSONObject(i)
            addText(item.getString("title"), bold = true)
            addImage(File(item.getString("path")))
        }
        val report = result.optString("report")
        if (report.isNotEmpty()) {
            addText("详细记录", bold = true)
            addText(report, bold = false, mono = true)
        }
    }

    private fun mode() = if (FAST_READY && !phone() && getPreferences(MODE_PRIVATE).getString("mode", "") == "fast") "fast" else "steady"

    private fun showMode() {
        val words = getString(if (mode() == "fast") R.string.mode_fast_hint else R.string.mode_steady_hint)
        binding.modeHint.text = cannot() ?: ((if (FAST_READY) words else words + getString(R.string.mode_fast_later)) + careful())
    }

    private fun cannot(): String? {
        if (Build.VERSION.SDK_INT < 30) return getString(R.string.old_android)
        val (long, short) = screen()
        return when {
            long < short * 1.39 || long > short * 2.4 -> getString(R.string.wrong_screen, long, short)
            phone() && !PHONE_READY -> getString(R.string.phone_later)
            phone() && short < 1000 -> getString(R.string.too_coarse, long, short)
            else -> null
        }
    }

    private fun phone() = Build.VERSION.SDK_INT >= 30 && screen().let { (long, short) -> long > short * 1.68 }

    private fun screen(): Pair<Int, Int> {
        val b = windowManager.maximumWindowMetrics.bounds
        return maxOf(b.width(), b.height()) to minOf(b.width(), b.height())
    }

    private fun careful(): String {
        val (long, short) = screen()
        return (if (phone()) getString(R.string.phone_screen) else if (long != 2800 || short != 1840) getString(R.string.other_screen) else "") + (if (short < 1500) getString(R.string.low_screen) else "")
    }

    private fun askAndPlace(sure: Boolean = false, inspect: Boolean = false) {
        if (expired() || (!inspect && (layoutPath.isEmpty() || !binding.placeButton.isEnabled))) return
        cannot()?.let { binding.status.text = it; return }
        val service = PlaceService.live
        if (service == null) {
            AlertDialog.Builder(this).setTitle(R.string.need_service_title)
                .setMessage(if (inspect) R.string.inspect_permission else R.string.need_service)
                .setPositiveButton(R.string.need_service_go) { _, _ -> startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) }
                .setNegativeButton(R.string.cancel, null).show()
            return
        }
        if (service.working) { binding.status.setText(R.string.place_busy); return }

        if (!inspect && counted < 90 && !sure) {
            AlertDialog.Builder(this).setTitle(R.string.few_title).setMessage(getString(R.string.few, counted))
                .setPositiveButton(R.string.few_go) { _, _ -> askAndPlace(sure = true) }.setNegativeButton(R.string.cancel, null).show()
            return
        }
        val games = listOf(R.string.game_cn to CHINA, R.string.game_global to "com.supercell.clashofclans")
            .mapNotNull { (name, id) -> packageManager.getLaunchIntentForPackage(id)?.let { getString(name) to it } }
        when (games.size) {
            0 -> binding.status.setText(R.string.no_game)
            1 -> place(games[0].second, inspect)
            else -> AlertDialog.Builder(this).setTitle(R.string.which_game)
                .setItems(games.map { it.first }.toTypedArray()) { _, i -> place(games[i].second, inspect) }.show()
        }
    }

    private fun place(game: Intent, inspect: Boolean) {
        if (shareRequest != null) return
        if (!binding.shareScreen.isChecked) return startPlacement(game, inspect, null)
        shareRequest = game to inspect
        try {
            val manager = getSystemService(MediaProjectionManager::class.java)
            authorize.launch(manager.createScreenCaptureIntent())
        } catch (e: Exception) {
            shareRequest = null
            binding.status.text = "系统未提供屏幕共享，未操作游戏"
        }
    }

    private fun startPlacement(game: Intent, inspect: Boolean, capture: CaptureService?) {
        val service = PlaceService.live
        if (service == null || busy || (!inspect && layoutPath.isEmpty())) {
            capture?.finish()
            binding.status.text = "请检查无障碍服务和识别结果后重试"
            return
        }
        val folder = File(filesDir, "place").absolutePath
        val layout = layoutPath; val id = game.`package` ?: game.component?.packageName ?: ""; val mode = mode()
        val source = if (capture == null) "无障碍" else "兼容截图"
        val speed = if (inspect) "只读" else if (mode == "fast") "快速" else "稳定"
        val region = if (id == CHINA) "国服" else "国际服"
        val info = logInfo() + "\n$source · $speed · $region"
        var record: File? = null
        val started = service.start({
            record = logs.begin(if (inspect) "编辑画面检测" else "摆阵", info)
            if (!Python.isStarted()) Python.start(AndroidPlatform(applicationContext))

            val phone = Python.getInstance().getModule("autoplace.phone")
            check(phone.get("ENGINE_REV")?.toString() == BuildConfig.VERSION_CODE.toString()) {
                "应用与摆阵组件版本不一致，请完全退出阵型识别后重开"
            }
            withModel("editor.onnx") { session ->
                val model = MenuModel(session)
                if (inspect) phone.callAttr("inspect_editor", service, model).toString()
                else phone.callAttr("run", service, layout, folder, 0, id, mode, model, record?.absolutePath.orEmpty()).toString()
            }
        }, capture) { text ->
            val result = try { JSONObject(text) } catch (e: JSONException) { JSONObject().put("text", text) }
            val detail = result.optString("text").let {
                if (capture == null) it else it.replace("请在阵眼勾选「MuMu 兼容截图」后重试", "请检查共享范围和游戏画面，未完成勿保存")
            }
            val message = PlaceService.version + " · " + source + "  " + detail
            logs.finish(record, detail)
            service.finishBar(message)
            if (!isDestroyed) {
                binding.status.text = message
                val preview = result.optString("panel").takeIf { it.isNotEmpty() }?.let {
                    val bytes = Base64.decode(it, Base64.DEFAULT)
                    BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                }
                binding.menuPreview.setImageBitmap(preview)
                binding.menuPreview.visibility = if (preview != null) View.VISIBLE else View.GONE
            }
        }
        if (started) {
            binding.menuPreview.setImageDrawable(null)
            binding.menuPreview.visibility = View.GONE
            startActivity(game.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        } else {
            capture?.finish()
            binding.status.setText(R.string.place_busy)
        }
    }

    private fun addText(text: String, bold: Boolean, mono: Boolean = false) {
        val view = TextView(this).apply {
            this.text = text
            textSize = if (mono) 12f else 15f
            setTextIsSelectable(true)
            if (bold) setTypeface(typeface, Typeface.BOLD)
            if (mono) typeface = Typeface.MONOSPACE
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = if (bold) dp(20) else dp(6) }
        }
        binding.results.addView(view)
    }

    private fun addImage(file: File) {
        val bitmap = loadSampled(file, 2200) ?: return
        val view = ImageView(this).apply {
            setImageBitmap(bitmap)
            adjustViewBounds = true
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(6) }
        }
        binding.results.addView(view)
    }

    private fun loadSampled(file: File, maxWidth: Int): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / sample > maxWidth) sample *= 2
        return BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply { inSampleSize = sample })
    }

    private fun setBusy(busy: Boolean, message: String) {
        this.busy = busy
        binding.progress.visibility = if (busy) View.VISIBLE else View.GONE
        binding.pickButton.isEnabled = !busy
        binding.inspectButton.isEnabled = !busy
        binding.shareScreen.isEnabled = !busy
        binding.sampleButton.isEnabled = !busy
        binding.confirmButton.isEnabled = !busy
        binding.skipButton.isEnabled = !busy
        binding.status.text = message
        if (!busy && waiting != null) binding.root.post { nextShared() }
    }

    private fun nextShared() {
        if (waiting == null || busy || isDestroyed || binding.alignPanel.visibility == View.VISIBLE) return
        val go = { waiting?.let { uri -> if (!busy) { waiting = null; startAlignment { copyUriToCache(uri) } } } }
        if (binding.results.childCount == 0) { go(); return }
        AlertDialog.Builder(this).setTitle(R.string.next_title).setMessage(R.string.next_ask).setCancelable(false)
            .setPositiveButton(R.string.next_go) { _, _ -> go() }.setNegativeButton(R.string.next_no) { _, _ -> waiting = null }.show()
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private fun copyUriToCache(uri: Uri): File {
        val target = File(cacheDir, "picked_image")
        contentResolver.openInputStream(uri).use { input ->
            requireNotNull(input) { "打不开这张图片" }
            target.outputStream().use { out ->
                val buffer = ByteArray(65536)
                var total = 0L
                while (true) {
                    val n = input.read(buffer)
                    if (n < 0) break
                    total += n
                    require(total <= 64L * 1024 * 1024) { "图片超过 64 MB，请选择单张手机截图。" }
                    out.write(buffer, 0, n)
                }
            }
        }
        return target
    }

    private fun copyAssetToCache(assetPath: String, name: String, overwrite: Boolean = true): File {
        val target = File(cacheDir, name)

        val installedAt = packageManager.getPackageInfo(packageName, 0).lastUpdateTime
        val upToDate = !overwrite && target.exists() && target.lastModified() >= installedAt && try {
            assets.openFd(assetPath).use { it.length == target.length() }
        } catch (e: Exception) {
            false
        }
        if (!upToDate) {
            assets.open(assetPath).use { input -> target.outputStream().use { input.copyTo(it) } }
        }
        return target
    }
}
