package org.hexagonqwen4.hexa;

import android.content.ContentResolver;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.zip.InflaterInputStream;

/**
 * Zero-dependency document text extractor for .txt, .md, and text-based .pdf files.
 */
public final class DocumentParser {

    public static final int MAX_CHARS = 440_000;
    private static final int MAX_BYTES = 16 * 1024 * 1024;

    public static final class Result {
        public final String name;
        public final String text;
        public final int rawBytes;
        public final String error;

        private Result(String name, String text, int rawBytes, String error) {
            this.name = name;
            this.text = text;
            this.rawBytes = rawBytes;
            this.error = error;
        }
    }

    public static Result parse(Context ctx, Uri uri) {
        String name = queryDisplayName(ctx.getContentResolver(), uri);
        String lower = name.toLowerCase(Locale.ROOT);
        try (InputStream is = ctx.getContentResolver().openInputStream(uri)) {
            if (is == null) return new Result(name, "", 0, "Could not read file");
            byte[] raw = readBounded(is, MAX_BYTES);
            String extracted;
            if (lower.endsWith(".pdf")) {
                extracted = extractPdf(raw);
                if (extracted.trim().isEmpty()) {
                    return new Result(name, "", raw.length, "This PDF appears to be scanned images; no text could be extracted");
                }
            } else {
                extracted = new String(raw, StandardCharsets.UTF_8);
            }
            extracted = normalizeText(extracted);
            if (extracted.isEmpty()) {
                return new Result(name, "", raw.length, "No readable text found in document");
            }
            if (extracted.length() > MAX_CHARS) {
                extracted = extracted.substring(0, MAX_CHARS) + "\n\n[Text truncated to fit 128K context limit]";
            }
            return new Result(name, extracted, raw.length, null);
        } catch (Exception e) {
            return new Result(name, "", 0, "Could not read document");
        }
    }

    private static String extractPdf(byte[] pdf) {
        StringBuilder out = new StringBuilder();
        byte[] streamStart = "stream".getBytes(StandardCharsets.US_ASCII);
        byte[] streamEnd = "endstream".getBytes(StandardCharsets.US_ASCII);
        int pos = 0;
        while (pos < pdf.length) {
            int sIdx = indexOf(pdf, streamStart, pos);
            if (sIdx < 0) break;
            int dataStart = sIdx + streamStart.length;
            if (dataStart < pdf.length && pdf[dataStart] == '\r') dataStart++;
            if (dataStart < pdf.length && pdf[dataStart] == '\n') dataStart++;
            int eIdx = indexOf(pdf, streamEnd, dataStart);
            if (eIdx < 0) break;

            int len = eIdx - dataStart;
            if (len > 0 && len < 4 * 1024 * 1024) {
                // Check dictionary before stream for FlateDecode
                int dictStart = Math.max(0, sIdx - 512);
                String dict = new String(pdf, dictStart, sIdx - dictStart, StandardCharsets.ISO_8859_1);
                byte[] content = null;
                if (dict.contains("/FlateDecode")) {
                    content = tryInflate(pdf, dataStart, len);
                } else if (!dict.contains("/DCTDecode") && !dict.contains("/JPXDecode") && !dict.contains("/Image")) {
                    content = new byte[len];
                    System.arraycopy(pdf, dataStart, content, 0, len);
                }
                if (content != null) {
                    parsePdfTextOperators(content, out);
                }
            }
            pos = eIdx + streamEnd.length;
            if (out.length() > MAX_CHARS) break;
        }
        return out.toString();
    }

    private static byte[] tryInflate(byte[] src, int off, int len) {
        try (InflaterInputStream iis = new InflaterInputStream(new ByteArrayInputStream(src, off, len))) {
            return readBounded(iis, 4 * 1024 * 1024);
        } catch (Exception e) {
            return null;
        }
    }

    private static void parsePdfTextOperators(byte[] content, StringBuilder out) {
        String s = new String(content, StandardCharsets.ISO_8859_1);
        int n = s.length();
        boolean inText = false;
        for (int i = 0; i < n; i++) {
            char c = s.charAt(i);
            if (!inText) {
                if (c == 'B' && i + 1 < n && s.charAt(i + 1) == 'T'
                    && (i == 0 || isWs(s.charAt(i - 1)))
                    && (i + 2 >= n || isWs(s.charAt(i + 2)))) {
                    inText = true;
                    i++;
                }
                continue;
            }
            if (c == 'E' && i + 1 < n && s.charAt(i + 1) == 'T'
                && (i == 0 || isWs(s.charAt(i - 1)))
                && (i + 2 >= n || isWs(s.charAt(i + 2)))) {
                inText = false;
                if (out.length() > 0 && out.charAt(out.length() - 1) != '\n') out.append('\n');
                i++;
                continue;
            }
            if (c == '(') {
                int depth = 1;
                i++;
                StringBuilder lit = new StringBuilder();
                while (i < n && depth > 0) {
                    char ch = s.charAt(i);
                    if (ch == '\\' && i + 1 < n) {
                        char nx = s.charAt(++i);
                        if (nx == 'n') lit.append('\n');
                        else if (nx == 'r') lit.append('\r');
                        else if (nx == 't') lit.append('\t');
                        else if (nx >= '0' && nx <= '7') {
                            int oct = nx - '0';
                            for (int k = 0; k < 2 && i + 1 < n; k++) {
                                char d = s.charAt(i + 1);
                                if (d >= '0' && d <= '7') { oct = oct * 8 + (d - '0'); i++; }
                                else break;
                            }
                            lit.append((char) (oct & 0xff));
                        } else lit.append(nx);
                    } else if (ch == '(') {
                        depth++;
                        lit.append(ch);
                    } else if (ch == ')') {
                        depth--;
                        if (depth > 0) lit.append(ch);
                    } else {
                        lit.append(ch);
                    }
                    i++;
                }
                i--;
                appendPdfString(lit.toString(), out);
            } else if (c == '<' && i + 1 < n && s.charAt(i + 1) != '<') {
                int end = s.indexOf('>', i + 1);
                if (end > i + 1) {
                    String hex = s.substring(i + 1, end).replaceAll("\\s+", "");
                    appendPdfHex(hex, out);
                    i = end;
                }
            } else if (c == 'T' && i + 1 < n && (s.charAt(i + 1) == '*' || s.charAt(i + 1) == 'd' || s.charAt(i + 1) == 'D')) {
                if (out.length() > 0 && out.charAt(out.length() - 1) != '\n' && out.charAt(out.length() - 1) != ' ') {
                    out.append(' ');
                }
            }
        }
    }

    private static void appendPdfString(String raw, StringBuilder out) {
        if (raw.length() >= 2 && raw.charAt(0) == 0xFE && raw.charAt(1) == 0xFF) {
            byte[] b = raw.getBytes(StandardCharsets.ISO_8859_1);
            out.append(new String(b, 2, b.length - 2, StandardCharsets.UTF_16BE));
            return;
        }
        for (int i = 0; i < raw.length(); i++) {
            char ch = raw.charAt(i);
            if (ch == '\n' || ch == '\t' || (ch >= 0x20 && ch != 0x7f)) out.append(ch);
        }
    }

    private static void appendPdfHex(String hex, StringBuilder out) {
        if ((hex.length() & 1) == 1) hex += "0";
        int len = hex.length() / 2;
        if (len == 0) return;
        byte[] b = new byte[len];
        for (int i = 0; i < len; i++) {
            int hi = Character.digit(hex.charAt(2 * i), 16);
            int lo = Character.digit(hex.charAt(2 * i + 1), 16);
            if (hi < 0 || lo < 0) return;
            b[i] = (byte) ((hi << 4) | lo);
        }
        if (len >= 2 && (b[0] & 0xff) == 0xFE && (b[1] & 0xff) == 0xFF) {
            out.append(new String(b, 2, len - 2, StandardCharsets.UTF_16BE));
        } else if ((len & 1) == 0 && len >= 2 && b[0] == 0 && b[1] >= 0x20) {
            out.append(new String(b, StandardCharsets.UTF_16BE));
        } else {
            for (byte v : b) {
                int u = v & 0xff;
                if (u >= 0x20 && u < 0x7f) out.append((char) u);
            }
        }
    }

    private static boolean isWs(char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    }

    private static int indexOf(byte[] data, byte[] pat, int from) {
        outer:
        for (int i = from; i <= data.length - pat.length; i++) {
            for (int j = 0; j < pat.length; j++) {
                if (data[i + j] != pat[j]) continue outer;
            }
            return i;
        }
        return -1;
    }

    private static byte[] readBounded(InputStream is, int maxBytes) throws Exception {
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        byte[] buf = new byte[16384];
        int total = 0, r;
        while ((r = is.read(buf)) > 0) {
            int take = Math.min(r, maxBytes - total);
            if (take > 0) {
                bos.write(buf, 0, take);
                total += take;
            }
            if (total >= maxBytes) break;
        }
        return bos.toByteArray();
    }

    private static String normalizeText(String s) {
        if (s == null) return "";
        return s.replace("\r\n", "\n").replace('\r', '\n').trim();
    }

    private static String queryDisplayName(ContentResolver cr, Uri uri) {
        try (Cursor c = cr.query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                String n = c.getString(0);
                if (n != null && !n.isEmpty()) return n;
            }
        } catch (Exception ignored) {
        }
        String last = uri.getLastPathSegment();
        return (last != null && !last.isEmpty()) ? last : "document.txt";
    }
}
