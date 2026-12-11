package org.hexagonqwen4.hexa;

import android.content.Context;
import android.content.SharedPreferences;
import android.os.Environment;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

/**
 * Manages the user-accessible Markdown workspace for Hexa:
 *   /storage/emulated/0/Documents/Hexa/system.md
 *   /storage/emulated/0/Documents/Hexa/skills/*.md
 *
 * Falls back cleanly to app-internal files/workspace/ when All Files Access
 * is not granted yet, and copies internal files over once access is enabled.
 */
public final class WorkspaceStore {

    private static final String PREFS = "hexa_workspace";
    private static final String KEY_SYS_ON = "sys_on";
    private static final String KEY_SKILL_PREFIX = "skill_on:";
    private static final int MAX_COMBINED_CHARS = 24000;

    public static final class SkillItem {
        public final String fileName;
        public final String title;
        public final File file;
        public boolean enabled;

        public SkillItem(String fileName, String title, File file, boolean enabled) {
            this.fileName = fileName;
            this.title = title;
            this.file = file;
            this.enabled = enabled;
        }
    }

    private final Context appCtx;
    private final SharedPreferences prefs;

    public WorkspaceStore(Context ctx) {
        this.appCtx = ctx.getApplicationContext();
        this.prefs = appCtx.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        ensureStructure();
    }

    public boolean hasExternalAccess() {
        return Environment.isExternalStorageManager();
    }

    public File getRootDir() {
        if (hasExternalAccess()) {
            File docs = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOCUMENTS);
            return new File(docs, "Hexa");
        }
        return new File(appCtx.getFilesDir(), "workspace");
    }

    public String getDisplayPath() {
        return hasExternalAccess() ? "Documents/Hexa" : "App-internal";
    }

    public File getSystemFile() {
        return new File(getRootDir(), "system.md");
    }

    public File getSkillsDir() {
        return new File(getRootDir(), "skills");
    }

    public void ensureStructure() {
        try {
            File root = getRootDir();
            File skills = new File(root, "skills");
            if (!root.exists()) root.mkdirs();
            if (!skills.exists()) skills.mkdirs();

            // Migrate internal fallback files to Documents/Hexa once permission is granted
            if (hasExternalAccess()) {
                File internal = new File(appCtx.getFilesDir(), "workspace");
                if (internal.exists()) {
                    copyMissing(new File(internal, "system.md"), new File(root, "system.md"));
                    File intSkills = new File(internal, "skills");
                    File[] arr = intSkills.listFiles();
                    if (arr != null) {
                        for (File f : arr) {
                            if (f.isFile() && f.getName().toLowerCase(Locale.ROOT).endsWith(".md")) {
                                copyMissing(f, new File(skills, f.getName()));
                            }
                        }
                    }
                }
            }

            File sys = new File(root, "system.md");
            if (!sys.exists()) {
                writeUtf8(sys, "");
            }
        } catch (Exception ignored) {
        }
    }

    public boolean isSystemEnabled() {
        return prefs.getBoolean(KEY_SYS_ON, true);
    }

    public void setSystemEnabled(boolean enabled) {
        prefs.edit().putBoolean(KEY_SYS_ON, enabled).apply();
    }

    public boolean isSkillEnabled(String fileName) {
        return prefs.getBoolean(KEY_SKILL_PREFIX + fileName, false);
    }

    public void setSkillEnabled(String fileName, boolean enabled) {
        prefs.edit().putBoolean(KEY_SKILL_PREFIX + fileName, enabled).apply();
    }

    public String readSystemPrompt() {
        ensureStructure();
        return readUtf8(getSystemFile());
    }

    public boolean writeSystemPrompt(String text) {
        ensureStructure();
        return writeUtf8(getSystemFile(), text != null ? text : "");
    }

    public List<SkillItem> listSkills() {
        ensureStructure();
        List<SkillItem> out = new ArrayList<>();
        File dir = getSkillsDir();
        File[] files = dir.listFiles();
        if (files == null) return out;
        for (File f : files) {
            if (!f.isFile()) continue;
            String name = f.getName();
            if (!name.toLowerCase(Locale.ROOT).endsWith(".md")) continue;
            String content = readUtf8(f);
            String title = extractTitle(name, content);
            out.add(new SkillItem(name, title, f, isSkillEnabled(name)));
        }
        Collections.sort(out, (a, b) -> a.title.compareToIgnoreCase(b.title));
        return out;
    }

    public String readSkill(String fileName) {
        ensureStructure();
        return readUtf8(new File(getSkillsDir(), fileName));
    }

    public boolean writeSkill(String fileName, String content) {
        ensureStructure();
        return writeUtf8(new File(getSkillsDir(), fileName), content != null ? content : "");
    }

    public SkillItem createSkill(String rawName, String content) {
        ensureStructure();
        String slug = slugify(rawName);
        if (slug.isEmpty()) slug = "skill-" + (System.currentTimeMillis() % 10000);
        String fileName = slug + ".md";
        File target = new File(getSkillsDir(), fileName);
        int idx = 2;
        while (target.exists() && idx < 100) {
            fileName = slug + "-" + idx + ".md";
            target = new File(getSkillsDir(), fileName);
            idx++;
        }
        writeUtf8(target, content != null ? content : "");
        setSkillEnabled(fileName, true);
        return new SkillItem(fileName, extractTitle(fileName, content != null ? content : ""), target, true);
    }

    public boolean deleteSkill(String fileName) {
        File f = new File(getSkillsDir(), fileName);
        prefs.edit().remove(KEY_SKILL_PREFIX + fileName).apply();
        return !f.exists() || f.delete();
    }

    public int countActiveInstructions() {
        int n = 0;
        if (isSystemEnabled() && !readSystemPrompt().trim().isEmpty()) n++;
        for (SkillItem s : listSkills()) {
            if (s.enabled && !readSkill(s.fileName).trim().isEmpty()) n++;
        }
        return n;
    }

    public String buildEffectiveSystemPrompt() {
        ensureStructure();
        StringBuilder sb = new StringBuilder();
        if (isSystemEnabled()) {
            String sys = stripFrontmatter(readSystemPrompt()).trim();
            if (!sys.isEmpty()) sb.append(sys);
        }
        for (SkillItem s : listSkills()) {
            if (!s.enabled) continue;
            String body = stripFrontmatter(readSkill(s.fileName)).trim();
            if (body.isEmpty()) continue;
            if (sb.length() > 0) sb.append("\n\n");
            sb.append(body);
            if (sb.length() >= MAX_COMBINED_CHARS) break;
        }
        if (sb.length() > MAX_COMBINED_CHARS) {
            return sb.substring(0, MAX_COMBINED_CHARS);
        }
        return sb.toString();
    }

    private static String extractTitle(String fileName, String content) {
        if (content != null && !content.isEmpty()) {
            String[] lines = content.split("\\r?\\n");
            int i = 0;
            if (lines.length > 0 && lines[0].trim().equals("---")) {
                i = 1;
                while (i < lines.length && !lines[i].trim().equals("---")) {
                    String l = lines[i].trim();
                    if (l.toLowerCase(Locale.ROOT).startsWith("name:")) {
                        String v = l.substring(5).trim().replaceAll("^[\"']|[\"']$", "");
                        if (!v.isEmpty()) return v;
                    }
                    i++;
                }
                i++;
            }
            for (; i < Math.min(lines.length, 12); i++) {
                String l = lines[i].trim();
                if (l.startsWith("#")) {
                    String h = l.replaceFirst("^#+\\s*", "").trim();
                    if (!h.isEmpty()) return h;
                }
            }
        }
        String base = fileName.endsWith(".md") ? fileName.substring(0, fileName.length() - 3) : fileName;
        base = base.replace('-', ' ').replace('_', ' ').trim();
        if (base.isEmpty()) return fileName;
        return Character.toUpperCase(base.charAt(0)) + base.substring(1);
    }

    private static String stripFrontmatter(String s) {
        if (s == null) return "";
        String t = s.trim();
        if (!t.startsWith("---")) return s;
        int nl = t.indexOf('\n');
        if (nl < 0) return s;
        int end = t.indexOf("\n---", nl);
        if (end < 0) return s;
        int after = t.indexOf('\n', end + 4);
        return after >= 0 ? t.substring(after + 1) : "";
    }

    private static String slugify(String raw) {
        if (raw == null) return "";
        String s = raw.trim()
            .replace('İ', 'i').replace('I', 'i')
            .toLowerCase(Locale.ROOT)
            .replace('ç', 'c').replace('ğ', 'g').replace('ı', 'i')
            .replace('ö', 'o').replace('ş', 's').replace('ü', 'u');
        if (s.endsWith(".md")) s = s.substring(0, s.length() - 3);
        StringBuilder sb = new StringBuilder();
        boolean prevDash = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                sb.append(c);
                prevDash = false;
            } else if (!prevDash && sb.length() > 0) {
                sb.append('-');
                prevDash = true;
            }
        }
        String res = sb.toString();
        while (res.endsWith("-")) res = res.substring(0, res.length() - 1);
        return res;
    }

    private static void copyMissing(File src, File dst) {
        if (!src.exists() || src.length() == 0) return;
        if (dst.exists() && dst.length() > 0) return;
        writeUtf8(dst, readUtf8(src));
    }

    private static String readUtf8(File f) {
        if (f == null || !f.exists() || !f.isFile()) return "";
        try {
            long len = Math.min(f.length(), 256 * 1024L);
            byte[] buf = new byte[(int) len];
            try (FileInputStream fis = new FileInputStream(f)) {
                int off = 0;
                while (off < buf.length) {
                    int r = fis.read(buf, off, buf.length - off);
                    if (r <= 0) break;
                    off += r;
                }
                return new String(buf, 0, off, StandardCharsets.UTF_8);
            }
        } catch (Exception e) {
            return "";
        }
    }

    private static boolean writeUtf8(File f, String text) {
        try {
            File parent = f.getParentFile();
            if (parent != null && !parent.exists()) parent.mkdirs();
            try (FileOutputStream fos = new FileOutputStream(f)) {
                fos.write(text.getBytes(StandardCharsets.UTF_8));
            }
            return true;
        } catch (Exception e) {
            return false;
        }
    }
}
