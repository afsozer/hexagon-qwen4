package org.hexagonqwen4.hexa;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Qwen4 native XML tool protocol builder, parser, safety classifier, and dispatcher.
 * Matches Qwen4's encoding_qwen4.py schema bit-for-bit.
 */
public final class AgentTools {

    public static final class ToolCall {
        public final String name;
        public final Map<String, String> params;

        public ToolCall(String name, Map<String, String> params) {
            this.name = name;
            this.params = params;
        }

        public String param(String key) {
            String v = params.get(key);
            return v != null ? v : "";
        }
    }

    private static final Pattern FN_RE = Pattern.compile(
        "<function=([^>\\r\\n]+)>\\s*(.*?)\\s*</function>",
        Pattern.DOTALL);
    private static final Pattern PARAM_RE = Pattern.compile(
        "<parameter=([^>\\r\\n]+)>\\r?\\n?(.*?)\\r?\\n?</parameter>",
        Pattern.DOTALL);

    private AgentTools() {}

    /**
     * Appends Qwen4's exact native # Tools block (with <tool_call> control tokens)
     * when at least one capability toggle is enabled.
     */
    public static String composeSystemPrompt(String baseSystem, boolean webOn, boolean filesOn, boolean shellOn) {
        StringBuilder sb = new StringBuilder();
        if (baseSystem != null && !baseSystem.trim().isEmpty()) {
            sb.append(baseSystem.trim());
        }

        List<String> schemas = new ArrayList<>();
        if (webOn) {
            schemas.add("{\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"description\":\"Search the web for up-to-date information, news, weather, or facts.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"Search query\"}},\"required\":[\"query\"]}}}");
            schemas.add("{\"type\":\"function\",\"function\":{\"name\":\"web_fetch\",\"description\":\"Read the plain text content of a public http/https webpage URL.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"url\":{\"type\":\"string\",\"description\":\"Full http or https URL\"}},\"required\":[\"url\"]}}}");
        }
        if (filesOn) {
            schemas.add("{\"type\":\"function\",\"function\":{\"name\":\"list_dir\",\"description\":\"List files and folders inside the phone's /sdcard storage.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Folder path under /sdcard (e.g. Documents or /sdcard/Download)\"}},\"required\":[\"path\"]}}}");
            schemas.add("{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read a text, markdown, or json file from the phone's /sdcard storage.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path under /sdcard\"},\"offset\":{\"type\":\"integer\",\"description\":\"Optional character offset for long files\"}},\"required\":[\"path\"]}}}");
            schemas.add("{\"type\":\"function\",\"function\":{\"name\":\"search_files\",\"description\":\"Search files by name or text snippet inside a folder on /sdcard.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"Keyword to search for\"},\"path\":{\"type\":\"string\",\"description\":\"Folder to search (default Documents)\"}},\"required\":[\"query\"]}}}");
            schemas.add("{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"description\":\"Create, overwrite, or append to a text/markdown file under /sdcard (requires user approval).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Target file path under /sdcard\"},\"content\":{\"type\":\"string\",\"description\":\"UTF-8 text content\"},\"mode\":{\"type\":\"string\",\"description\":\"overwrite or append\"}},\"required\":[\"path\",\"content\"]}}}");
        }
        if (shellOn) {
            schemas.add("{\"type\":\"function\",\"function\":{\"name\":\"shell\",\"description\":\"Run an Android shell command via Shizuku (uid=2000) to inspect or change device settings, battery, packages, or system state. Write commands require user approval.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\",\"description\":\"Shell command to run (e.g. settings get system screen_off_timeout or dumpsys battery)\"}},\"required\":[\"command\"]}}}");
        }

        if (schemas.isEmpty()) {
            return sb.toString();
        }

        if (sb.length() > 0) sb.append("\n\n");
        sb.append("Use available tools whenever you need external information, verification, or device actions. Skip tools when you can answer directly with confidence.\n\n");
        sb.append("# Tools\n\n");
        sb.append("You may call one or more functions to assist with the user query.\n\n");
        sb.append("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (String sc : schemas) {
            sb.append(sc).append('\n');
        }
        sb.append("</tools>\n\n");
        sb.append("If you choose to call a function, use exactly this format:\n");
        sb.append("<tool_call>\n");
        sb.append("<function={function-name}>\n");
        sb.append("<parameter={parameter-name}>\n");
        sb.append("{parameter-value}\n");
        sb.append("</parameter>\n");
        sb.append("</function>\n");
        sb.append("</tool_call>");
        return sb.toString();
    }

    public static ToolCall parseCall(String rawBody) {
        if (rawBody == null || rawBody.trim().isEmpty()) return null;
        Matcher fm = FN_RE.matcher(rawBody);
        if (!fm.find()) return null;
        String name = fm.group(1).trim();
        String body = fm.group(2);
        Map<String, String> params = new LinkedHashMap<>();
        Matcher pm = PARAM_RE.matcher(body);
        while (pm.find()) {
            String k = pm.group(1).trim();
            String v = pm.group(2);
            params.put(k, v);
        }
        return name.isEmpty() ? null : new ToolCall(name, params);
    }

    public static boolean needsApproval(ToolCall tc) {
        if (tc == null) return false;
        switch (tc.name) {
            case "web_search":
            case "web_fetch":
            case "list_dir":
            case "read_file":
            case "search_files":
                return false;
            case "write_file":
                return true;
            case "shell":
                return !isSafeReadOnlyShell(tc.param("command"));
            default:
                return true;
        }
    }

    /**
     * Strictly allows single read-only inspection commands without chaining, pipes, or redirection.
     * Everything else (settings put, pm, am, rm, pipes, compound commands) requires 1-tap approval.
     */
    private static boolean isSafeReadOnlyShell(String cmd) {
        if (cmd == null) return false;
        String c = cmd.trim();
        if (c.isEmpty() || c.length() > 160) return false;
        if (c.contains(";") || c.contains("&") || c.contains("|") || c.contains(">")
                || c.contains("<") || c.contains("`") || c.contains("$") || c.contains("\n") || c.contains("\r")) {
            return false;
        }
        String low = c.toLowerCase(Locale.ROOT);
        return low.startsWith("settings get ")
            || low.startsWith("settings list ")
            || low.equals("dumpsys battery")
            || low.equals("dumpsys power")
            || low.equals("dumpsys wifi")
            || low.equals("dumpsys audio")
            || low.equals("dumpsys connectivity")
            || low.startsWith("getprop")
            || low.equals("wm size")
            || low.equals("wm density")
            || low.startsWith("pm list packages")
            || low.equals("df -h")
            || low.equals("uptime")
            || low.equals("date")
            || low.equals("id");
    }

    public static String describeCall(ToolCall tc) {
        if (tc == null) return "Tool";
        switch (tc.name) {
            case "web_search":   return "Web search: " + clip(tc.param("query"), 42);
            case "web_fetch":    return "Fetch page: " + clip(tc.param("url"), 42);
            case "list_dir":     return "Folder: " + clip(tc.param("path").isEmpty() ? "/sdcard" : tc.param("path"), 42);
            case "read_file":    return "Read file: " + clip(tc.param("path"), 42);
            case "search_files": return "Search files: " + clip(tc.param("query"), 42);
            case "write_file":   return "Write file: " + clip(tc.param("path"), 42);
            case "shell":        return "Shell command: " + clip(tc.param("command"), 42);
            default:             return tc.name;
        }
    }

    public static String approvalTitle(ToolCall tc) {
        if ("write_file".equals(tc.name)) return "Approve file write";
        if ("shell".equals(tc.name)) return "Approve shell command";
        return "Approve action";
    }

    public static String approvalDetail(ToolCall tc) {
        if ("write_file".equals(tc.name)) {
            String mode = "append".equalsIgnoreCase(tc.param("mode")) ? "Append" : "Write";
            String preview = clip(tc.param("content").replace("\n", " "), 180);
            return mode + ": " + tc.param("path") + "\n\n" + preview;
        }
        if ("shell".equals(tc.name)) {
            return tc.param("command").trim();
        }
        return tc.name + " " + tc.params.toString();
    }

    public static String execute(ToolCall tc, boolean webOn, boolean filesOn, boolean shellOn) {
        if (tc == null) return "Error: invalid tool call.";
        switch (tc.name) {
            case "web_search":
                return webOn ? WebTools.search(tc.param("query")) : "Error: web access is disabled.";
            case "web_fetch":
                return webOn ? WebTools.fetch(tc.param("url")) : "Error: web access is disabled.";
            case "list_dir":
                return filesOn ? FileTools.listDir(tc.param("path")) : "Error: file access is disabled.";
            case "read_file": {
                if (!filesOn) return "Error: file access is disabled.";
                int off = 0;
                try { off = Integer.parseInt(tc.param("offset").trim()); } catch (Exception ignored) {}
                return FileTools.readFile(tc.param("path"), off);
            }
            case "search_files":
                return filesOn ? FileTools.searchFiles(tc.param("query"), tc.param("path")) : "Error: file access is disabled.";
            case "write_file":
                return filesOn ? FileTools.writeFile(tc.param("path"), tc.param("content"), tc.param("mode")) : "Error: file access is disabled.";
            case "shell":
                if (!shellOn) return "Error: Shizuku/Shell tool is disabled.";
                return ShizukuBridge.exec(tc.param("command"), 15000);
            default:
                return "Error: unknown tool: " + tc.name;
        }
    }

    private static String clip(String s, int max) {
        if (s == null) return "";
        String t = s.trim();
        return t.length() <= max ? t : (t.substring(0, max - 1) + "…");
    }
}
