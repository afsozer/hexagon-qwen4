package org.hexagonqwen4.hexa;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Calendar;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * Multi-session persistence for Hexa:
 *   files/sessions.json      - session metadata index (id, title, archived, timestamps)
 *   files/chats/<id>.json    - per-session message log
 *   files/states/<id>.q4st   - binary KV/DeltaNet/MTP checkpoint managed with the C engine
 */
public final class SessionStore {

    public static final class Message {
        public final boolean isUser;
        public String text;
        public String think;
        public double tokS;
        public double loopTAvg;
        public String imagePath;
        public String toolLog;

        public Message(boolean isUser, String text, String think, double tokS) {
            this(isUser, text, think, tokS, null, null, 0.0);
        }

        public Message(boolean isUser, String text, String think, double tokS, String imagePath) {
            this(isUser, text, think, tokS, imagePath, null, 0.0);
        }

        public Message(boolean isUser, String text, String think, double tokS,
                       String imagePath, String toolLog) {
            this(isUser, text, think, tokS, imagePath, toolLog, 0.0);
        }

        public Message(boolean isUser, String text, String think, double tokS,
                       String imagePath, String toolLog, double loopTAvg) {
            this.isUser = isUser;
            this.text = text != null ? text : "";
            this.think = think != null ? think : "";
            this.tokS = tokS;
            this.loopTAvg = loopTAvg;
            this.imagePath = imagePath;
            this.toolLog = toolLog != null ? toolLog : "";
        }
    }

    public static final class Session {
        public final String id;
        public String title;
        public boolean autoTitled;
        public boolean archived;
        public long createdAt;
        public long updatedAt;

        public Session(String id, String title, boolean autoTitled, boolean archived,
                       long createdAt, long updatedAt) {
            this.id = id;
            this.title = title;
            this.autoTitled = autoTitled;
            this.archived = archived;
            this.createdAt = createdAt;
            this.updatedAt = updatedAt;
        }
    }

    private final File filesDir;
    private final File chatsDir;
    private final File statesDir;
    private final File indexFile;
    private final List<Session> sessions = new ArrayList<>();

    public SessionStore(Context ctx) {
        this.filesDir = ctx.getFilesDir();
        this.chatsDir = new File(filesDir, "chats");
        this.statesDir = new File(filesDir, "states");
        this.indexFile = new File(filesDir, "sessions.json");
        if (!chatsDir.exists()) chatsDir.mkdirs();
        if (!statesDir.exists()) statesDir.mkdirs();
        loadIndex();
        migrateLegacyIfNeeded();
    }

    public synchronized String newDraftId() {
        return "s_" + System.currentTimeMillis();
    }

    public synchronized Session findById(String id) {
        if (id == null) return null;
        for (Session s : sessions) {
            if (s.id.equals(id)) return s;
        }
        return null;
    }

    public synchronized List<Session> listActive() {
        List<Session> out = new ArrayList<>();
        for (Session s : sessions) {
            if (!s.archived) out.add(s);
        }
        Collections.sort(out, (a, b) -> Long.compare(b.updatedAt, a.updatedAt));
        return out;
    }

    public synchronized List<Session> listArchived() {
        List<Session> out = new ArrayList<>();
        for (Session s : sessions) {
            if (s.archived) out.add(s);
        }
        Collections.sort(out, (a, b) -> Long.compare(b.updatedAt, a.updatedAt));
        return out;
    }

    public synchronized Session ensureSession(String id, String fallbackTitle) {
        Session s = findById(id);
        long now = System.currentTimeMillis();
        if (s == null) {
            String t = (fallbackTitle != null && !fallbackTitle.trim().isEmpty())
                ? fallbackTitle.trim() : "New chat";
            s = new Session(id, t, false, false, now, now);
            sessions.add(0, s);
            saveIndex();
        } else {
            s.updatedAt = now;
            saveIndex();
        }
        return s;
    }

    public synchronized void updateTitle(String id, String title, boolean markAutoTitled) {
        Session s = findById(id);
        if (s == null || title == null) return;
        String clean = title.trim();
        if (clean.isEmpty()) return;
        s.title = clean;
        if (markAutoTitled) s.autoTitled = true;
        saveIndex();
    }

    public synchronized void setArchived(String id, boolean archived) {
        Session s = findById(id);
        if (s == null) return;
        s.archived = archived;
        saveIndex();
    }

    public synchronized void deleteSession(String id) {
        Session target = findById(id);
        // Clean up thumbnails belonging to this session
        List<Message> msgs = loadMessages(id);
        for (Message m : msgs) {
            if (m.imagePath != null && !m.imagePath.isEmpty()) {
                File f = new File(m.imagePath);
                if (f.exists()) f.delete();
            }
        }
        File cf = chatFile(id);
        if (cf.exists()) cf.delete();
        File sf = new File(statesDir, id + ".q4st");
        if (sf.exists()) sf.delete();
        File kvf = new File(statesDir, id + ".kvlog");
        if (kvf.exists()) kvf.delete();
        File prevf = new File(statesDir, id + ".prev.q4st");
        if (prevf.exists()) prevf.delete();
        if (target != null) {
            sessions.remove(target);
            saveIndex();
        }
    }

    public synchronized void saveMessages(String id, List<Message> list) {
        try {
            JSONArray arr = new JSONArray();
            for (Message m : list) {
                if (!m.isUser && m.text.isEmpty()) continue;
                JSONObject o = new JSONObject();
                o.put("u", m.isUser);
                o.put("t", m.text);
                o.put("th", m.think);
                o.put("s", m.tokS);
                if (m.loopTAvg > 1.01) o.put("lt", m.loopTAvg);
                if (m.imagePath != null) o.put("img", m.imagePath);
                if (m.toolLog != null && !m.toolLog.isEmpty()) o.put("tl", m.toolLog);
                arr.put(o);
            }
            writeAtomic(chatFile(id), arr.toString().getBytes(StandardCharsets.UTF_8));
            Session s = findById(id);
            if (s != null) {
                s.updatedAt = System.currentTimeMillis();
                saveIndex();
            }
        } catch (Exception ignored) {
        }
    }

    public synchronized List<Message> loadMessages(String id) {
        List<Message> out = new ArrayList<>();
        if (id == null || id.isEmpty()) return out;
        File f = chatFile(id);
        if (!f.exists()) return out;
        try {
            String raw = readText(f);
            if (raw.isEmpty()) return out;
            JSONArray arr = new JSONArray(raw);
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                out.add(new Message(
                    o.optBoolean("u", false),
                    o.optString("t", ""),
                    o.optString("th", ""),
                    o.optDouble("s", 0.0),
                    o.has("img") ? o.optString("img", null) : null,
                    o.optString("tl", ""),
                    o.optDouble("lt", 0.0)
                ));
            }
        } catch (Exception ignored) {
        }
        return out;
    }

    public static String fallbackTitle(String firstUserText, boolean hasImage) {
        if (firstUserText != null) {
            String s = firstUserText.replaceAll("\\s+", " ").trim();
            if (s.startsWith("Document: ")) s = s.substring(10).trim();
            if (!s.isEmpty()) {
                if (s.length() > 38) s = s.substring(0, 37).trim() + "…";
                return s;
            }
        }
        return hasImage ? "Image chat" : "New chat";
    }

    public static String formatRelativeTime(long epochMs) {
        if (epochMs <= 0) return "";
        Calendar now = Calendar.getInstance();
        Calendar t = Calendar.getInstance();
        t.setTimeInMillis(epochMs);
        Locale loc = Locale.US;
        if (now.get(Calendar.YEAR) == t.get(Calendar.YEAR)
                && now.get(Calendar.DAY_OF_YEAR) == t.get(Calendar.DAY_OF_YEAR)) {
            return new SimpleDateFormat("HH:mm", loc).format(new Date(epochMs));
        }
        now.add(Calendar.DAY_OF_YEAR, -1);
        if (now.get(Calendar.YEAR) == t.get(Calendar.YEAR)
                && now.get(Calendar.DAY_OF_YEAR) == t.get(Calendar.DAY_OF_YEAR)) {
            return "Yesterday";
        }
        now = Calendar.getInstance();
        if (now.get(Calendar.YEAR) == t.get(Calendar.YEAR)) {
            return new SimpleDateFormat("MMM d", loc).format(new Date(epochMs));
        }
        return new SimpleDateFormat("MMM d, yyyy", loc).format(new Date(epochMs));
    }

    private File chatFile(String id) {
        return new File(chatsDir, id + ".json");
    }

    private void loadIndex() {
        sessions.clear();
        if (!indexFile.exists()) return;
        try {
            String raw = readText(indexFile);
            if (raw.isEmpty()) return;
            JSONArray arr = new JSONArray(raw);
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                String id = o.optString("id", "");
                if (id.isEmpty()) continue;
                sessions.add(new Session(
                    id,
                    o.optString("title", "Chat"),
                    o.optBoolean("auto", false),
                    o.optBoolean("arch", false),
                    o.optLong("c", 0L),
                    o.optLong("u", 0L)
                ));
            }
        } catch (Exception ignored) {
        }
    }

    private void saveIndex() {
        try {
            JSONArray arr = new JSONArray();
            for (Session s : sessions) {
                JSONObject o = new JSONObject();
                o.put("id", s.id);
                o.put("title", s.title);
                o.put("auto", s.autoTitled);
                o.put("arch", s.archived);
                o.put("c", s.createdAt);
                o.put("u", s.updatedAt);
                arr.put(o);
            }
            writeAtomic(indexFile, arr.toString().getBytes(StandardCharsets.UTF_8));
        } catch (Exception ignored) {
        }
    }

    private void migrateLegacyIfNeeded() {
        File legacy = new File(filesDir, "chat.json");
        if (!sessions.isEmpty() || !legacy.exists() || legacy.length() < 4) return;
        try {
            String raw = readText(legacy);
            JSONArray arr = new JSONArray(raw);
            if (arr.length() == 0) return;

            String firstUser = "";
            boolean hasImg = false;
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                if (o.optBoolean("u", false)) {
                    firstUser = o.optString("t", "");
                    hasImg = o.has("img");
                    break;
                }
            }
            long ts = legacy.lastModified() > 0 ? legacy.lastModified() : System.currentTimeMillis();
            String id = "s_" + ts;
            writeAtomic(chatFile(id), raw.getBytes(StandardCharsets.UTF_8));

            File legacyState = new File(statesDir, "active.q4st");
            if (legacyState.exists()) {
                legacyState.renameTo(new File(statesDir, id + ".q4st"));
            }
            sessions.add(new Session(id, fallbackTitle(firstUser, hasImg), false, false, ts, ts));
            saveIndex();
            legacy.delete();
        } catch (Exception ignored) {
        }
    }

    private static String readText(File f) throws Exception {
        byte[] data = new byte[(int) f.length()];
        try (FileInputStream fis = new FileInputStream(f)) {
            int off = 0;
            while (off < data.length) {
                int r = fis.read(data, off, data.length - off);
                if (r <= 0) break;
                off += r;
            }
            return new String(data, 0, off, StandardCharsets.UTF_8);
        }
    }

    private static void writeAtomic(File target, byte[] bytes) throws Exception {
        File tmp = new File(target.getParentFile(), target.getName() + ".tmp");
        try (FileOutputStream fos = new FileOutputStream(tmp)) {
            fos.write(bytes);
        }
        if (!tmp.renameTo(target)) {
            try (FileOutputStream fos = new FileOutputStream(target)) {
                fos.write(bytes);
            }
            tmp.delete();
        }
    }
}
