package org.hexagonqwen4.hexa;

import android.os.Environment;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Deque;
import java.util.List;
import java.util.Locale;

/**
 * Sandboxed external-storage file tools for Hexa (/storage/emulated/0/...).
 * Uses MANAGE_EXTERNAL_STORAGE so the model can inspect, search, and (with approval) edit phone files.
 */
public final class FileTools {

    private static final int MAX_LIST_ITEMS = 80;
    private static final int MAX_READ_CHARS = 6000;
    private static final int MAX_SEARCH_RESULTS = 30;

    private FileTools() {}

    public static boolean hasAccess() {
        return Environment.isExternalStorageManager();
    }

    public static File resolveSafePath(String rawPath) throws SecurityException {
        File extRoot = Environment.getExternalStorageDirectory();
        String rootCanon;
        try {
            rootCanon = extRoot.getCanonicalPath();
        } catch (Exception e) {
            rootCanon = extRoot.getAbsolutePath();
        }

        String p = rawPath == null ? "" : rawPath.trim();
        File target;
        if (p.isEmpty() || ".".equals(p) || "/".equals(p) || "/sdcard".equals(p) || "/sdcard/".equals(p)) {
            target = extRoot;
        } else if (p.startsWith("/sdcard/")) {
            target = new File(extRoot, p.substring(8));
        } else if (p.startsWith(rootCanon)) {
            target = new File(p);
        } else if (p.startsWith("/")) {
            throw new SecurityException("Only files inside /sdcard (internal storage) can be accessed.");
        } else {
            target = new File(extRoot, p);
        }

        try {
            String canon = target.getCanonicalPath();
            if (!canon.equals(rootCanon) && !canon.startsWith(rootCanon + File.separator)) {
                throw new SecurityException("Access outside storage root is blocked.");
            }
            return new File(canon);
        } catch (SecurityException se) {
            throw se;
        } catch (Exception e) {
            return target;
        }
    }

    public static String listDir(String rawPath) {
        if (!hasAccess()) return "Error: phone file access permission is not granted.";
        try {
            File dir = resolveSafePath(rawPath);
            if (!dir.exists()) return "Error: folder not found: " + rawPath;
            if (!dir.isDirectory()) return "Error: not a folder: " + rawPath;
            File[] list = dir.listFiles();
            if (list == null || list.length == 0) return "Folder is empty: " + displayPath(dir);

            List<File> dirs = new ArrayList<>();
            List<File> files = new ArrayList<>();
            for (File f : list) {
                if (f.getName().startsWith(".")) continue;
                if (f.isDirectory()) dirs.add(f);
                else files.add(f);
            }
            Collections.sort(dirs, (a, b) -> a.getName().compareToIgnoreCase(b.getName()));
            Collections.sort(files, (a, b) -> a.getName().compareToIgnoreCase(b.getName()));

            StringBuilder sb = new StringBuilder();
            sb.append("Folder: ").append(displayPath(dir)).append('\n');
            int shown = 0;
            for (File d : dirs) {
                if (shown++ >= MAX_LIST_ITEMS) break;
                sb.append("[DIR] ").append(d.getName()).append("/\n");
            }
            for (File f : files) {
                if (shown++ >= MAX_LIST_ITEMS) break;
                sb.append(f.getName()).append(" (").append(formatSize(f.length())).append(")\n");
            }
            int total = dirs.size() + files.size();
            if (total > MAX_LIST_ITEMS) {
                sb.append("... ").append(total).append(" items total");
            }
            return sb.toString().trim();
        } catch (Exception e) {
            return "Error: " + e.getMessage();
        }
    }

    public static String readFile(String rawPath, int offsetChars) {
        if (!hasAccess()) return "Error: phone file access permission is not granted.";
        try {
            File f = resolveSafePath(rawPath);
            if (!f.exists() || !f.isFile()) return "Error: file not found: " + rawPath;
            if (f.length() > 8 * 1024 * 1024L) {
                return "Error: file is too large (" + formatSize(f.length()) + ").";
            }

            int maxBytes = Math.min((int) f.length(), 512 * 1024);
            byte[] buf = new byte[maxBytes];
            int got = 0;
            try (FileInputStream fis = new FileInputStream(f)) {
                while (got < maxBytes) {
                    int r = fis.read(buf, got, maxBytes - got);
                    if (r <= 0) break;
                    got += r;
                }
            }
            int nulls = 0;
            for (int i = 0; i < Math.min(got, 1024); i++) {
                if (buf[i] == 0) nulls++;
            }
            if (nulls > 8) {
                return "Error: binary file cannot be read as text (" + formatSize(f.length()) + ").";
            }
            String text = new String(buf, 0, got, StandardCharsets.UTF_8);

            int off = Math.max(0, offsetChars);
            if (off >= text.length()) {
                return "Reached end of file (" + text.length() + " chars total).";
            }
            int end = Math.min(text.length(), off + MAX_READ_CHARS);
            String slice = text.substring(off, end);
            StringBuilder sb = new StringBuilder();
            sb.append("File: ").append(displayPath(f));
            if (end < text.length()) {
                sb.append(" [").append(off).append('-').append(end).append(" / ").append(text.length()).append(" chars]");
            }
            sb.append('\n').append(slice);
            return sb.toString();
        } catch (Exception e) {
            return "Error: " + e.getMessage();
        }
    }

    public static String searchFiles(String query, String rawRoot) {
        if (!hasAccess()) return "Error: phone file access permission is not granted.";
        if (query == null || query.trim().isEmpty()) return "Error: search query is empty.";
        String needle = query.trim().toLowerCase(Locale.ROOT);
        try {
            File start = resolveSafePath(rawRoot == null || rawRoot.trim().isEmpty() ? "Documents" : rawRoot);
            if (!start.exists() || !start.isDirectory()) return "Error: search folder not found.";

            Deque<File> q = new ArrayDeque<>();
            Deque<Integer> depths = new ArrayDeque<>();
            q.add(start);
            depths.add(0);

            List<String> hits = new ArrayList<>();
            long deadline = System.currentTimeMillis() + 2500L;
            int visited = 0;

            while (!q.isEmpty() && hits.size() < MAX_SEARCH_RESULTS && visited < 2500
                    && System.currentTimeMillis() < deadline) {
                File cur = q.poll();
                int depth = depths.poll();
                File[] children = cur.listFiles();
                if (children == null) continue;
                for (File f : children) {
                    visited++;
                    String name = f.getName();
                    if (name.startsWith(".") || "Android".equals(name)) continue;
                    String lowName = name.toLowerCase(Locale.ROOT);
                    if (lowName.contains(needle)) {
                        hits.add((f.isDirectory() ? "[DIR] " : "") + displayPath(f));
                    } else if (f.isFile() && f.length() > 0 && f.length() <= 128 * 1024
                            && (lowName.endsWith(".md") || lowName.endsWith(".txt") || lowName.endsWith(".json"))) {
                        String body = readSmallUtf8(f);
                        int idx = body.toLowerCase(Locale.ROOT).indexOf(needle);
                        if (idx >= 0) {
                            int s = Math.max(0, idx - 30);
                            int e = Math.min(body.length(), idx + needle.length() + 50);
                            String snip = body.substring(s, e).replaceAll("\\s+", " ").trim();
                            hits.add(displayPath(f) + " -> \"" + snip + "\"");
                        }
                    }
                    if (hits.size() >= MAX_SEARCH_RESULTS) break;
                    if (f.isDirectory() && depth < 5) {
                        q.add(f);
                        depths.add(depth + 1);
                    }
                }
            }
            if (hits.isEmpty()) return "No matching files found: " + query;
            StringBuilder sb = new StringBuilder();
            for (String h : hits) sb.append("- ").append(h).append('\n');
            return sb.toString().trim();
        } catch (Exception e) {
            return "Error: " + e.getMessage();
        }
    }

    public static String writeFile(String rawPath, String content, String mode) {
        if (!hasAccess()) return "Error: phone file access permission is not granted.";
        try {
            File f = resolveSafePath(rawPath);
            if (f.isDirectory()) return "Error: target is a directory.";
            File parent = f.getParentFile();
            if (parent != null && !parent.exists()) parent.mkdirs();
            boolean append = "append".equalsIgnoreCase(mode);
            byte[] data = (content != null ? content : "").getBytes(StandardCharsets.UTF_8);
            try (FileOutputStream fos = new FileOutputStream(f, append)) {
                fos.write(data);
            }
            return (append ? "Appended: " : "Written: ") + displayPath(f) + " (" + data.length + " bytes)";
        } catch (Exception e) {
            return "Error: " + e.getMessage();
        }
    }

    public static String displayPath(File f) {
        String root = Environment.getExternalStorageDirectory().getAbsolutePath();
        String abs = f.getAbsolutePath();
        if (abs.equals(root)) return "/sdcard";
        if (abs.startsWith(root + "/")) return "/sdcard/" + abs.substring(root.length() + 1);
        return abs;
    }

    private static String readSmallUtf8(File f) {
        try {
            byte[] b = new byte[(int) f.length()];
            try (FileInputStream fis = new FileInputStream(f)) {
                int r = fis.read(b);
                return r > 0 ? new String(b, 0, r, StandardCharsets.UTF_8) : "";
            }
        } catch (Exception e) {
            return "";
        }
    }

    private static String formatSize(long bytes) {
        if (bytes < 1024) return bytes + " B";
        if (bytes < 1024 * 1024) return (bytes / 1024) + " KB";
        return String.format(Locale.US, "%.1f MB", bytes / (1024.0 * 1024.0));
    }
}
