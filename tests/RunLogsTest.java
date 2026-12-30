package com.cocvision.demo;

import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.zip.*;

/** Desktop JVM check of the Android release classes. Use a temporary test folder only. */
public class RunLogsTest {
    private static void require(boolean ok) {
        if (!ok) throw new AssertionError();
    }

    private static Map<String, byte[]> dump(RunLogs logs, File record, boolean photos, Path path) throws Exception {
        try (var out = Files.newOutputStream(path)) {
            logs.write(record, out, photos);
        }
        Map<String, byte[]> entries = new HashMap<>();
        try (var zip = new ZipInputStream(Files.newInputStream(path))) {
            for (ZipEntry e; (e = zip.getNextEntry()) != null; ) {
                require(entries.put(e.getName(), zip.readAllBytes()) == null);
            }
        }
        return entries;
    }

    public static void main(String[] args) throws Exception {
        Path base = Files.createTempDirectory(Path.of(args[0]), "export-");
        var book = new RunLogs(base.toFile());
        require(book.entries().isEmpty());
        Path legacy = Files.createDirectory(base.resolve("place"));
        Files.writeString(legacy.resolve("report.json"), "{\"text\":\"撤回后库存与抓取前不符\"}");
        Files.writeString(legacy.resolve("log.txt"), "old /data/user/0/app/files/item\n");
        Files.writeString(legacy.resolve("icons_own.npz"), "do not export");
        Files.writeString(legacy.resolve("screen.png"), "do not export");
        Files.writeString(legacy.resolve("tray-before.png"), "do not export");
        require(book.title(legacy.toFile()).contains("升级前摆阵"));
        require(book.oldReport(legacy.toFile()).contains("撤回后库存与抓取前不符"));
        var old = dump(book, legacy.toFile(), true, base.resolve("old.zip"));
        require(old.keySet().equals(Set.of("summary.txt", "report.json", "log.txt")));
        require(!new String(old.get("log.txt")).contains("/data/user"));
        var first = book.begin("检测", "V1.6.3");
        for (int n = 0; n < 10; ++n) {
            var dir = book.begin("截图识别", "V1.6.3");
            book.finish(dir, "第 " + n + " 次");
        }
        var run = book.begin("摆阵", "V1.6.3 · 18 · 兼容截图");
        require(book.oldReport(run).isEmpty());
        require(!first.exists() && book.entries().size() == 9 && book.entries().get(0).equals(run));
        require(book.entries().get(8).equals(legacy.toFile()) && Files.exists(legacy.resolve("screen.png")));
        require(book.title(run).contains("无结束记录") && book.summary(run).contains("没有结束记录"));
        require(book.name(run).matches("Zhenyan-\\d{8}-\\d{6}\\.zip"));
        book.finish(run, "补摆停止，最后一件请核实 content://local/user /storage/0/profile.png");
        require(book.title(run).contains("需检查") && !book.summary(run).contains("local/user"));
        var persisted = new RunLogs(base.toFile());
        require(persisted.entries().equals(book.entries()));
        Path folder = run.toPath();
        for (String name : List.of("report.json", "log.txt", "stock.jsonl", "tray-before.png", "tray-after.png")) {
            if (args.length > 1) Files.copy(Path.of(args[1]).resolve(name), folder.resolve(name));
            else Files.writeString(folder.resolve(name), "样本");
        }
        for (String name : List.of("arbitrary.png", "debug.keystore", "settings", "layout.json", "holes.jpg")) {
            Files.writeString(folder.resolve(name), "private");
        }
        require(persisted.hasStrips(run));
        var text = dump(book, run, false, base.resolve("text.zip"));
        require(text.keySet().equals(Set.of("summary.txt", "info.txt", "report.json", "result.txt", "log.txt", "stock.jsonl")));
        var full = dump(book, run, true, base.resolve("tray.zip"));
        require(full.size() == 8 && full.containsKey("tray-after.png") && full.containsKey("tray-before.png"));
        for (var data : text.values()) require(!new String(data).contains("private"));
        Files.writeString(folder.resolve("log.txt"), "line\n".repeat(500000) + "final line");
        var capped = dump(book, run, false, base.resolve("tail.zip"));
        var tail = capped.get("log.txt.tail.txt");
        require(tail.length <= 2097152 && new String(tail).endsWith("final line"));
        for (File reject : List.of(first, base.toFile())) {
            try {
                book.write(reject, new ByteArrayOutputStream(), false);
                throw new AssertionError("foreign or expired record");
            } catch (IllegalArgumentException expected) {}
        }
        require(Files.readString(legacy.resolve("report.json")).contains("库存"));
        require(new RunLogs(folder.resolve("log.txt").toFile()).begin("不可写", "测试") == null);
        System.out.println(base);
        System.out.println("PASS empty, legacy, retention, restart, interrupted, summary, allowlist, optional crops, redaction, cap, invalid paths, read-only");
    }
}
