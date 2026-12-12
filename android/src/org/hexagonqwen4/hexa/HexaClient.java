package org.hexagonqwen4.hexa;

import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;

/**
 * Minimal HTTP/1.1 + SSE client for the local Hexagon Qwen4 engine on 127.0.0.1:8765.
 */
public final class HexaClient {

    public static final String BASE_URL = "http://127.0.0.1:8765";

    public static final class Status {
        public final boolean reachable;
        public final boolean loaded;
        public final boolean loading;
        public final boolean busy;
        public final String mode;
        public final double tokS;
        public final int pos;
        public final int maxSeq;
        public final double cacheHit;
        public final long memAvailMb;
        public final boolean mtp;
        public final double mtpAccept;
        public final boolean npuReady;
        public final boolean standaloneNpu;
        public final boolean qsaActive;
        public final boolean visionReady;
        public final boolean loopAvailable;
        public final String loopMode;
        public final String stateId;

        public Status(boolean reachable, boolean loaded, boolean loading, boolean busy,
                      String mode, double tokS, int pos, int maxSeq, double cacheHit,
                      long memAvailMb, boolean mtp, double mtpAccept,
                      boolean npuReady, boolean standaloneNpu, boolean qsaActive,
                      boolean visionReady, boolean loopAvailable, String loopMode, String stateId) {
            this.reachable = reachable;
            this.loaded = loaded;
            this.loading = loading;
            this.busy = busy;
            this.mode = mode;
            this.tokS = tokS;
            this.pos = pos;
            this.maxSeq = maxSeq;
            this.cacheHit = cacheHit;
            this.memAvailMb = memAvailMb;
            this.mtp = mtp;
            this.mtpAccept = mtpAccept;
            this.npuReady = npuReady;
            this.standaloneNpu = standaloneNpu;
            this.qsaActive = qsaActive;
            this.visionReady = visionReady;
            this.loopAvailable = loopAvailable;
            this.loopMode = (loopMode != null && !loopMode.isEmpty()) ? loopMode : "off";
            this.stateId = stateId != null ? stateId : "";
        }

        public static Status offline() {
            return new Status(false, false, false, false, "4bit", 0, 0, 131072, 0, 0,
                true, 0, false, false, false, false, false, "off", "");
        }
    }

    public interface StreamListener {
        void onStatus(String status);
        void onPrefillProgress(int done, int total);
        void onThink(String chunk);
        void onText(String chunk);
        void onToolCallChunk(String chunk);
        void onToolCallEnd();
        default void onLoopMeta(String loopMode, double loopTAvg) {}
        void onDone(int tokens, double tokS, int pos, long memAvailMb);
        void onError(String message);
    }

    public Status getStatus() {
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL(BASE_URL + "/v1/status").openConnection();
            conn.setRequestMethod("GET");
            conn.setConnectTimeout(1200);
            conn.setReadTimeout(2000);
            if (conn.getResponseCode() != 200) return Status.offline();
            String body = readAll(conn.getInputStream());
            JSONObject j = new JSONObject(body);
            return new Status(
                true,
                j.optBoolean("loaded", false),
                j.optBoolean("loading", false),
                j.optBoolean("busy", false),
                j.optString("mode", "4bit"),
                j.optDouble("tok_s", 0.0),
                j.optInt("pos", 0),
                j.optInt("max_seq", 131072),
                j.optDouble("cache_hit", 0.0),
                j.optLong("mem_avail_mb", 0),
                j.optBoolean("mtp", false),
                j.optDouble("mtp_accept", 0.0),
                j.optBoolean("npu_ready", false),
                j.optBoolean("standalone_npu", false),
                j.optBoolean("qsa_active", false),
                j.optBoolean("vision_ready", false),
                j.optBoolean("loop_available", false),
                j.optString("loop_mode", "off"),
                j.optString("state_id", "")
            );
        } catch (Exception e) {
            return Status.offline();
        } finally {
            if (conn != null) conn.disconnect();
        }
    }

    public void postSimple(String path, String jsonBody) {
        postJson(path, jsonBody, 4000);
    }

    public JSONObject postJson(String path, String jsonBody, int readTimeoutMs) {
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL(BASE_URL + path).openConnection();
            conn.setRequestMethod("POST");
            conn.setConnectTimeout(1500);
            conn.setReadTimeout(readTimeoutMs);
            conn.setDoOutput(true);
            byte[] payload = (jsonBody == null ? "{}" : jsonBody).getBytes(StandardCharsets.UTF_8);
            conn.setRequestProperty("Content-Type", "application/json; charset=utf-8");
            conn.setFixedLengthStreamingMode(payload.length);
            try (OutputStream os = conn.getOutputStream()) {
                os.write(payload);
            }
            int code = conn.getResponseCode();
            if (code == 200) {
                return new JSONObject(readAll(conn.getInputStream()));
            }
        } catch (Exception ignored) {
        } finally {
            if (conn != null) conn.disconnect();
        }
        return null;
    }

    public boolean saveState(String id) {
        JSONObject r = postJson("/v1/state/save", "{\"id\":" + JSONObject.quote(id) + "}", 8000);
        return r != null && r.optBoolean("saved", false);
    }

    public boolean loadState(String id) {
        JSONObject r = postJson("/v1/state/load", "{\"id\":" + JSONObject.quote(id) + "}", 15000);
        return r != null && r.optBoolean("loaded", false);
    }

    public boolean deleteState(String id) {
        JSONObject r = postJson("/v1/state/delete", "{\"id\":" + JSONObject.quote(id) + "}", 4000);
        return r != null && r.optBoolean("deleted", false);
    }

    public String generateTitle(String userText, String assistantText, String restoreId) {
        StringBuilder sb = new StringBuilder(512);
        sb.append("{\"restore_id\":").append(JSONObject.quote(restoreId != null ? restoreId : ""))
          .append(",\"user\":").append(JSONObject.quote(userText != null ? userText : ""))
          .append(",\"assistant\":").append(JSONObject.quote(assistantText != null ? assistantText : ""))
          .append('}');
        JSONObject r = postJson("/v1/title", sb.toString(), 20000);
        if (r != null && r.optBoolean("ok", false)) {
            String t = r.optString("title", "").trim();
            if (!t.isEmpty()) return t;
        }
        return null;
    }

    public void streamChat(String sessionId, String systemPrompt, String role, String message,
                           String imageRgbB64, int imageW, int imageH,
                           boolean think, boolean reset, float temp, int maxTokens,
                           StreamListener listener) {
        HttpURLConnection conn = null;
        try {
            int cap = message.length() + 280
                + (systemPrompt != null ? systemPrompt.length() : 0)
                + (imageRgbB64 != null ? imageRgbB64.length() : 0);
            StringBuilder sb = new StringBuilder(cap);
            sb.append("{\"think\":").append(think)
              .append(",\"reset\":").append(reset)
              .append(",\"temp\":").append(String.format(java.util.Locale.US, "%.2f", temp))
              .append(",\"max_tokens\":").append(maxTokens);
            if (sessionId != null && !sessionId.isEmpty()) {
                sb.append(",\"session_id\":").append(JSONObject.quote(sessionId));
            }
            if (role != null && !role.isEmpty() && !"user".equals(role)) {
                sb.append(",\"role\":").append(JSONObject.quote(role));
            }
            if (imageRgbB64 != null && imageW >= 32 && imageH >= 32) {
                sb.append(",\"image_w\":").append(imageW)
                  .append(",\"image_h\":").append(imageH);
            }
            if (systemPrompt != null && !systemPrompt.isEmpty()) {
                sb.append(",\"system\":").append(JSONObject.quote(systemPrompt));
            }
            sb.append(",\"message\":").append(JSONObject.quote(message));
            if (imageRgbB64 != null && imageW >= 32 && imageH >= 32) {
                sb.append(",\"image_b64\":\"").append(imageRgbB64).append('"');
            }
            sb.append('}');
            byte[] payload = sb.toString().getBytes(StandardCharsets.UTF_8);

            conn = (HttpURLConnection) new URL(BASE_URL + "/v1/chat").openConnection();
            conn.setRequestMethod("POST");
            conn.setConnectTimeout(2500);
            conn.setReadTimeout(0);
            conn.setDoOutput(true);
            conn.setRequestProperty("Content-Type", "application/json; charset=utf-8");
            conn.setRequestProperty("Accept", "text/event-stream");
            conn.setFixedLengthStreamingMode(payload.length);
            try (OutputStream os = conn.getOutputStream()) {
                os.write(payload);
                os.flush();
            }

            int code = conn.getResponseCode();
            if (code != 200) {
                listener.onError("Server error (" + code + ")");
                return;
            }

            boolean gotDone = false;
            try (BufferedReader br = new BufferedReader(
                    new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) {
                    if (!line.startsWith("data: ")) continue;
                    String jsonStr = line.substring(6).trim();
                    if (jsonStr.isEmpty()) continue;
                    JSONObject ev = new JSONObject(jsonStr);
                    if (ev.has("error")) {
                        listener.onError(ev.optString("error", "Error"));
                        return;
                    }
                    if (ev.has("status")) {
                        String st = ev.optString("status", "");
                        if ("prefill".equals(st) && ev.has("total")) {
                            listener.onPrefillProgress(ev.optInt("done", 0), ev.optInt("total", 0));
                        } else {
                            listener.onStatus(st);
                        }
                    }
                    if (ev.has("think")) {
                        listener.onThink(ev.optString("think", ""));
                    }
                    if (ev.has("tc")) {
                        listener.onToolCallChunk(ev.optString("tc", ""));
                    }
                    if (ev.optBoolean("tc_end", false)) {
                        listener.onToolCallEnd();
                    }
                    if (ev.has("t")) {
                        listener.onText(ev.optString("t", ""));
                    }
                    if (ev.optBoolean("done", false)) {
                        gotDone = true;
                        double ltAvg = ev.optDouble("loop_t_avg", 0.0);
                        String lMode = ev.optString("loop_mode", "off");
                        if (ltAvg > 1.01) {
                            listener.onLoopMeta(lMode, ltAvg);
                        }
                        listener.onDone(
                            ev.optInt("tokens", 0),
                            ev.optDouble("tok_s", 0.0),
                            ev.optInt("pos", 0),
                            ev.optLong("mem_avail_mb", 0)
                        );
                        break;
                    }
                }
            }
            if (!gotDone) {
                listener.onDone(0, 0.0, 0, 0);
            }
        } catch (Exception e) {
            listener.onError("Cannot reach local engine");
        } finally {
            if (conn != null) conn.disconnect();
        }
    }

    private static String readAll(InputStream is) throws Exception {
        StringBuilder sb = new StringBuilder();
        try (BufferedReader br = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) sb.append(line);
        }
        return sb.toString();
    }
}
