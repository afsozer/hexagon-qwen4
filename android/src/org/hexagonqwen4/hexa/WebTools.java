package org.hexagonqwen4.hexa;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.InetAddress;
import java.net.URL;
import java.net.URLDecoder;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Zero-dependency Web Search and safe URL Fetch tools for Hexa.
 * Uses DuckDuckGo HTML (with Wikipedia API fallback) and blocks private/loopback SSRF.
 */
public final class WebTools {

    private static final String UA =
        "Mozilla/5.0 (Linux; Android 16; Mobile) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36";
    private static final int MAX_RAW_BYTES = 262144;
    private static final int MAX_TEXT_CHARS = 5500;

    private static final Pattern DDG_LINK = Pattern.compile(
        "<a[^>]*class=\"[^\"]*result__a[^\"]*\"[^>]*href=\"([^\"]+)\"[^>]*>(.*?)</a>",
        Pattern.CASE_INSENSITIVE | Pattern.DOTALL);
    private static final Pattern DDG_SNIP = Pattern.compile(
        "class=\"[^\"]*result__snippet[^\"]*\"[^>]*>(.*?)</(?:a|div|span)>",
        Pattern.CASE_INSENSITIVE | Pattern.DOTALL);

    private WebTools() {}

    public static String search(String query) {
        if (query == null || query.trim().isEmpty()) {
            return "Error: search query is empty.";
        }
        String q = query.trim();
        String ddg = searchDuckDuckGo(q);
        if (ddg != null && !ddg.isEmpty()) return ddg;

        String wiki = searchWikipedia(q);
        if (wiki != null && !wiki.isEmpty()) return wiki;

        return "Web search returned no results (offline or no response).";
    }

    private static String searchDuckDuckGo(String query) {
        try {
            String url = "https://html.duckduckgo.com/html/?q=" + URLEncoder.encode(query, "UTF-8");
            String html = httpGet(url, 10000);
            if (html == null || html.isEmpty()) return null;
            // Respect anti-bot / challenge gates: never attempt bypass
            String low = html.toLowerCase(Locale.ROOT);
            if (low.contains("anomaly.js") || low.contains("captcha") || low.contains("bots use duckduckgo")) {
                return null;
            }

            Matcher lm = DDG_LINK.matcher(html);
            Matcher sm = DDG_SNIP.matcher(html);
            StringBuilder sb = new StringBuilder();
            int count = 0;
            while (lm.find() && count < 6) {
                String rawHref = unescapeHtml(lm.group(1));
                String title = cleanInline(stripTags(lm.group(2)));
                String href = decodeDdgUrl(rawHref);
                String snip = sm.find(lm.end()) ? cleanInline(stripTags(sm.group(1))) : "";
                if (title.isEmpty()) continue;
                count++;
                sb.append(count).append(". ").append(title).append('\n');
                if (!href.isEmpty()) sb.append("   URL: ").append(href).append('\n');
                if (!snip.isEmpty()) sb.append("   ").append(snip).append('\n');
            }
            return count > 0 ? sb.toString().trim() : null;
        } catch (Exception e) {
            return null;
        }
    }

    private static String searchWikipedia(String query) {
        try {
            String enc = URLEncoder.encode(query, "UTF-8");
            return queryWikiLang("en", enc);
        } catch (Exception e) {
            return null;
        }
    }

    private static String queryWikiLang(String lang, String encodedQuery) {
        try {
            String url = "https://" + lang + ".wikipedia.org/w/api.php?action=query&list=search&format=json&utf8=1&srlimit=5&srsearch=" + encodedQuery;
            String raw = httpGet(url, 8000);
            if (raw == null || raw.isEmpty()) return null;
            JSONObject root = new JSONObject(raw);
            JSONArray arr = root.getJSONObject("query").getJSONArray("search");
            if (arr.length() == 0) return null;
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                String title = o.optString("title", "");
                String snip = cleanInline(stripTags(o.optString("snippet", "")));
                String pageUrl = "https://" + lang + ".wikipedia.org/wiki/" + URLEncoder.encode(title.replace(' ', '_'), "UTF-8");
                sb.append(i + 1).append(". ").append(title).append('\n')
                  .append("   URL: ").append(pageUrl).append('\n');
                if (!snip.isEmpty()) sb.append("   ").append(snip).append('\n');
            }
            return sb.toString().trim();
        } catch (Exception e) {
            return null;
        }
    }

    public static String fetch(String urlStr) {
        if (urlStr == null || urlStr.trim().isEmpty()) {
            return "Error: URL is empty.";
        }
        String u = urlStr.trim();
        if (!u.startsWith("http://") && !u.startsWith("https://")) {
            return "Error: only http:// or https:// URLs are supported.";
        }
        try {
            String raw = httpGet(u, 12000);
            if (raw == null || raw.isEmpty()) {
                return "Error: could not fetch page or access blocked.";
            }
            String text = htmlToText(raw);
            if (text.isEmpty()) return "No readable text found on page.";
            if (text.length() > MAX_TEXT_CHARS) {
                return text.substring(0, MAX_TEXT_CHARS) + "\n...(truncated)";
            }
            return text;
        } catch (SecurityException se) {
            return "Error: " + se.getMessage();
        } catch (Exception e) {
            return "Error: could not read page (" + e.getClass().getSimpleName() + ").";
        }
    }

    private static String httpGet(String urlStr, int timeoutMs) throws Exception {
        String current = urlStr;
        for (int hop = 0; hop < 4; hop++) {
            URL url = new URL(current);
            String proto = url.getProtocol().toLowerCase(Locale.ROOT);
            if (!"http".equals(proto) && !"https".equals(proto)) {
                throw new SecurityException("unsupported protocol");
            }
            checkPublicHost(url.getHost());

            HttpURLConnection conn = (HttpURLConnection) url.openConnection();
            try {
                conn.setRequestMethod("GET");
                conn.setInstanceFollowRedirects(false);
                conn.setConnectTimeout(timeoutMs);
                conn.setReadTimeout(timeoutMs);
                conn.setRequestProperty("User-Agent", UA);
                conn.setRequestProperty("Accept", "text/html,application/json,text/plain;q=0.9,*/*;q=0.5");
                conn.setRequestProperty("Accept-Language", "en-US,en;q=0.9");

                int code = conn.getResponseCode();
                if (code >= 300 && code < 400) {
                    String loc = conn.getHeaderField("Location");
                    if (loc == null || loc.isEmpty()) return null;
                    current = new URL(url, loc).toString();
                    continue;
                }
                if (code < 200 || code >= 300) return null;

                try (InputStream is = conn.getInputStream()) {
                    ByteArrayOutputStream bos = new ByteArrayOutputStream();
                    byte[] buf = new byte[8192];
                    int r, total = 0;
                    while ((r = is.read(buf)) > 0) {
                        int take = Math.min(r, MAX_RAW_BYTES - total);
                        if (take > 0) {
                            bos.write(buf, 0, take);
                            total += take;
                        }
                        if (total >= MAX_RAW_BYTES) break;
                    }
                    return bos.toString(StandardCharsets.UTF_8.name());
                }
            } finally {
                conn.disconnect();
            }
        }
        return null;
    }

    private static void checkPublicHost(String host) throws Exception {
        if (host == null || host.isEmpty()) throw new SecurityException("invalid host");
        String h = host.toLowerCase(Locale.ROOT);
        if ("localhost".equals(h) || h.endsWith(".local") || h.endsWith(".internal")) {
            throw new SecurityException("access to local network addresses is blocked");
        }
        InetAddress[] addrs = InetAddress.getAllByName(host);
        for (InetAddress a : addrs) {
            if (a.isAnyLocalAddress() || a.isLoopbackAddress() || a.isLinkLocalAddress()
                    || a.isSiteLocalAddress() || a.isMulticastAddress()) {
                throw new SecurityException("access to private/local IP addresses is blocked");
            }
            byte[] b = a.getAddress();
            if (b != null && b.length == 4) {
                int b0 = b[0] & 0xFF, b1 = b[1] & 0xFF;
                // Block 100.64.0.0/10 (CGNAT)
                if (b0 == 100 && (b1 & 0xC0) == 64) {
                    throw new SecurityException("access to private network addresses is blocked");
                }
            }
        }
    }

    private static String decodeDdgUrl(String href) {
        if (href == null) return "";
        int idx = href.indexOf("uddg=");
        if (idx >= 0) {
            String sub = href.substring(idx + 5);
            int amp = sub.indexOf('&');
            if (amp >= 0) sub = sub.substring(0, amp);
            try {
                return URLDecoder.decode(sub, "UTF-8");
            } catch (Exception ignored) {
            }
        }
        if (href.startsWith("//")) return "https:" + href;
        return href;
    }

    private static String htmlToText(String raw) {
        String s = raw;
        if (!s.contains("<") || !s.contains(">")) {
            return s.trim();
        }
        s = s.replaceAll("(?is)<!--.*?-->", " ");
        s = s.replaceAll("(?is)<(script|style|noscript|svg|head|nav|footer)[^>]*>.*?</\\1>", " ");
        s = s.replaceAll("(?i)<(br|hr|p|div|li|tr|h[1-6]|article|section)[^>]*>", "\n");
        s = stripTags(s);
        s = unescapeHtml(s);
        String[] lines = s.split("\\r?\\n");
        StringBuilder out = new StringBuilder();
        int blanks = 0;
        for (String line : lines) {
            String t = line.replaceAll("[ \\t\\u00A0]+", " ").trim();
            if (t.isEmpty()) {
                if (++blanks <= 1 && out.length() > 0) out.append('\n');
            } else {
                blanks = 0;
                out.append(t).append('\n');
            }
        }
        return out.toString().trim();
    }

    private static String stripTags(String s) {
        return s == null ? "" : s.replaceAll("(?s)<[^>]+>", " ");
    }

    private static String cleanInline(String s) {
        return unescapeHtml(s).replaceAll("\\s+", " ").trim();
    }

    private static String unescapeHtml(String s) {
        if (s == null) return "";
        return s.replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&apos;", "'")
                .replace("&nbsp;", " ")
                .replace("&#x27;", "'")
                .replace("&#x2F;", "/");
    }
}
