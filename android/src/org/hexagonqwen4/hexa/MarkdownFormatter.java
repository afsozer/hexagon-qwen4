package org.hexagonqwen4.hexa;

import android.graphics.Typeface;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.BackgroundColorSpan;
import android.text.style.ForegroundColorSpan;
import android.text.style.RelativeSizeSpan;
import android.text.style.StyleSpan;
import android.text.style.TypefaceSpan;

/**
 * Lightweight, streaming-safe Markdown to Android Spanned converter.
 * Handles headings (#..###), fenced code blocks, inline code, **bold**, *italic*, and bullets.
 */
public final class MarkdownFormatter {

    private MarkdownFormatter() {}

    public static CharSequence format(String raw, int codeBgColor, int mutedColor) {
        if (raw == null || raw.isEmpty()) return "";
        SpannableStringBuilder out = new SpannableStringBuilder();
        String[] lines = raw.split("\n", -1);
        boolean inCode = false;
        int codeStart = -1;

        for (int i = 0; i < lines.length; i++) {
            String line = lines[i];
            String trimmed = line.trim();

            if (trimmed.startsWith("```")) {
                if (!inCode) {
                    inCode = true;
                    codeStart = out.length();
                } else {
                    inCode = false;
                    if (codeStart >= 0 && out.length() > codeStart) {
                        out.setSpan(new TypefaceSpan("monospace"), codeStart, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                        out.setSpan(new RelativeSizeSpan(0.88f), codeStart, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                        out.setSpan(new BackgroundColorSpan(codeBgColor), codeStart, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    }
                    codeStart = -1;
                }
                continue;
            }

            if (inCode) {
                if (out.length() > codeStart) out.append('\n');
                out.append("  ").append(line);
                continue;
            }

            if (out.length() > 0) out.append('\n');

            // Headings
            if (trimmed.startsWith("### ")) {
                int s = out.length();
                appendInline(out, trimmed.substring(4), codeBgColor);
                out.setSpan(new StyleSpan(Typeface.BOLD), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                out.setSpan(new RelativeSizeSpan(1.06f), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                continue;
            }
            if (trimmed.startsWith("## ")) {
                int s = out.length();
                appendInline(out, trimmed.substring(3), codeBgColor);
                out.setSpan(new StyleSpan(Typeface.BOLD), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                out.setSpan(new RelativeSizeSpan(1.13f), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                continue;
            }
            if (trimmed.startsWith("# ")) {
                int s = out.length();
                appendInline(out, trimmed.substring(2), codeBgColor);
                out.setSpan(new StyleSpan(Typeface.BOLD), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                out.setSpan(new RelativeSizeSpan(1.20f), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                continue;
            }

            // Bullet list
            if ((trimmed.startsWith("- ") || trimmed.startsWith("* ")) && trimmed.length() > 2) {
                int bs = out.length();
                out.append("• ");
                out.setSpan(new ForegroundColorSpan(mutedColor), bs, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                appendInline(out, trimmed.substring(2), codeBgColor);
                continue;
            }

            appendInline(out, line, codeBgColor);
        }

        // Unclosed code block while streaming
        if (inCode && codeStart >= 0 && out.length() > codeStart) {
            out.setSpan(new TypefaceSpan("monospace"), codeStart, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            out.setSpan(new RelativeSizeSpan(0.88f), codeStart, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            out.setSpan(new BackgroundColorSpan(codeBgColor), codeStart, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        }

        return out;
    }

    private static void appendInline(SpannableStringBuilder out, String text, int codeBgColor) {
        int n = text.length();
        int i = 0;
        while (i < n) {
            char c = text.charAt(i);
            // Inline `code`
            if (c == '`') {
                int end = text.indexOf('`', i + 1);
                if (end > i + 1) {
                    int s = out.length();
                    out.append(' ').append(text, i + 1, end).append(' ');
                    out.setSpan(new TypefaceSpan("monospace"), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    out.setSpan(new RelativeSizeSpan(0.90f), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    out.setSpan(new BackgroundColorSpan(codeBgColor), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            }
            // **bold**
            if (c == '*' && i + 1 < n && text.charAt(i + 1) == '*') {
                int end = text.indexOf("**", i + 2);
                if (end > i + 2) {
                    int s = out.length();
                    out.append(text, i + 2, end);
                    out.setSpan(new StyleSpan(Typeface.BOLD), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 2;
                    continue;
                }
            }
            // *italic*
            if (c == '*' && (i + 1 >= n || text.charAt(i + 1) != ' ')) {
                int end = text.indexOf('*', i + 1);
                if (end > i + 1 && text.charAt(end - 1) != ' ') {
                    int s = out.length();
                    out.append(text, i + 1, end);
                    out.setSpan(new StyleSpan(Typeface.ITALIC), s, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            }
            out.append(c);
            i++;
        }
    }
}
