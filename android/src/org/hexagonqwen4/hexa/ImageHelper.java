package org.hexagonqwen4.hexa;

import android.content.ContentResolver;
import android.content.Context;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.net.Uri;
import android.provider.OpenableColumns;
import android.util.Base64;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.Locale;

/**
 * Pure-Android zero-dependency image loader for Qwen4 Vision:
 *   - Detects image URIs by MIME or extension
 *   - Decodes safely (subsampled for huge 50MP camera photos) + applies EXIF rotation
 *   - Smart-resizes to exact multiples of 32 (~220K pixels -> ~210 visual tokens, sharp OCR + fast prefill)
 *   - Extracts row-major RGB24 bytes -> Base64 + saves compact thumbnail for chat bubbles
 */
public final class ImageHelper {

    private static final int TARGET_PIXELS = 215000; // ~210 merged visual tokens (e.g. 352x608, 480x448)
    private static final int MIN_EDGE = 64;
    private static final int MAX_EDGE = 768;

    public static final class LoadedImage {
        public final String name;
        public final int width;
        public final int height;
        public final String rgbBase64;
        public final Bitmap preview;
        public final String thumbPath;
        public final String error;

        private LoadedImage(String name, int width, int height, String rgbBase64,
                            Bitmap preview, String thumbPath, String error) {
            this.name = name;
            this.width = width;
            this.height = height;
            this.rgbBase64 = rgbBase64;
            this.preview = preview;
            this.thumbPath = thumbPath;
            this.error = error;
        }

        static LoadedImage err(String msg) {
            return new LoadedImage(null, 0, 0, null, null, null, msg);
        }
    }

    public static boolean isImageUri(Context ctx, Uri uri) {
        try {
            ContentResolver cr = ctx.getContentResolver();
            String mime = cr.getType(uri);
            if (mime != null && mime.toLowerCase(Locale.US).startsWith("image/")) return true;
        } catch (Exception ignored) {
        }
        String name = queryDisplayName(ctx, uri).toLowerCase(Locale.US);
        return name.endsWith(".jpg") || name.endsWith(".jpeg") || name.endsWith(".png")
            || name.endsWith(".webp") || name.endsWith(".bmp") || name.endsWith(".heic")
            || name.endsWith(".heif");
    }

    public static LoadedImage load(Context ctx, Uri uri) {
        String name = queryDisplayName(ctx, uri);
        ContentResolver cr = ctx.getContentResolver();

        try {
            // 1. Read bounds first to avoid OOM on 50MP phone photos
            BitmapFactory.Options bounds = new BitmapFactory.Options();
            bounds.inJustDecodeBounds = true;
            try (InputStream is = cr.openInputStream(uri)) {
                if (is == null) return LoadedImage.err("Could not open image");
                BitmapFactory.decodeStream(is, null, bounds);
            }
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
                return LoadedImage.err("Invalid image format");
            }

            // 2. Read EXIF orientation
            int rotDeg = 0;
            try (InputStream is = cr.openInputStream(uri)) {
                if (is != null) {
                    ExifInterface exif = new ExifInterface(is);
                    int orient = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
                    if (orient == ExifInterface.ORIENTATION_ROTATE_90) rotDeg = 90;
                    else if (orient == ExifInterface.ORIENTATION_ROTATE_180) rotDeg = 180;
                    else if (orient == ExifInterface.ORIENTATION_ROTATE_270) rotDeg = 270;
                }
            } catch (Exception ignored) {
            }

            // 3. Subsample to <= ~1500px on long edge while decoding
            int sample = 1;
            int maxDim = Math.max(bounds.outWidth, bounds.outHeight);
            while (maxDim / (sample * 2) >= 1024) sample *= 2;

            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inSampleSize = sample;
            opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
            Bitmap decoded;
            try (InputStream is = cr.openInputStream(uri)) {
                if (is == null) return LoadedImage.err("Could not read image");
                decoded = BitmapFactory.decodeStream(is, null, opts);
            }
            if (decoded == null) return LoadedImage.err("Could not decode image");

            if (rotDeg != 0) {
                Matrix mx = new Matrix();
                mx.postRotate(rotDeg);
                Bitmap rotated = Bitmap.createBitmap(decoded, 0, 0, decoded.getWidth(), decoded.getHeight(), mx, true);
                if (rotated != decoded) decoded.recycle();
                decoded = rotated;
            }

            // 4. Smart resize to exact multiples of 32 preserving aspect ratio
            int srcW = decoded.getWidth();
            int srcH = decoded.getHeight();
            double scale = Math.sqrt((double) TARGET_PIXELS / Math.max(1.0, (double) srcW * srcH));
            if (scale > 1.0) scale = 1.0;
            int w = round32((int) Math.round(srcW * scale));
            int h = round32((int) Math.round(srcH * scale));
            if (w > MAX_EDGE) {
                double s2 = (double) MAX_EDGE / w;
                w = MAX_EDGE;
                h = round32((int) Math.round(h * s2));
            }
            if (h > MAX_EDGE) {
                double s2 = (double) MAX_EDGE / h;
                h = MAX_EDGE;
                w = round32((int) Math.round(w * s2));
            }

            Bitmap scaled = (w == srcW && h == srcH)
                ? decoded
                : Bitmap.createScaledBitmap(decoded, w, h, true);
            if (scaled != decoded) decoded.recycle();

            // 5. Extract RGB24 bytes -> Base64
            int nPix = w * h;
            int[] argb = new int[nPix];
            scaled.getPixels(argb, 0, w, 0, 0, w, h);
            byte[] rgb = new byte[nPix * 3];
            for (int i = 0, o = 0; i < nPix; i++) {
                int p = argb[i];
                rgb[o++] = (byte) ((p >> 16) & 0xff);
                rgb[o++] = (byte) ((p >> 8) & 0xff);
                rgb[o++] = (byte) (p & 0xff);
            }
            String b64 = Base64.encodeToString(rgb, Base64.NO_WRAP);

            // 6. Save lightweight JPEG thumbnail for chat history display
            String thumbPath = saveThumbnail(ctx, scaled);
            return new LoadedImage(name, w, h, b64, scaled, thumbPath, null);
        } catch (OutOfMemoryError oom) {
            return LoadedImage.err("Image exceeds available memory");
        } catch (Exception e) {
            return LoadedImage.err("Could not process image");
        }
    }

    private static int round32(int v) {
        int r = ((v + 16) / 32) * 32;
        if (r < MIN_EDGE) r = MIN_EDGE;
        if (r > MAX_EDGE) r = MAX_EDGE;
        return r;
    }

    private static String saveThumbnail(Context ctx, Bitmap bmp) {
        try {
            File dir = new File(ctx.getFilesDir(), "thumbs");
            if (!dir.exists()) dir.mkdirs();
            File f = new File(dir, "img_" + System.currentTimeMillis() + ".jpg");
            try (FileOutputStream fos = new FileOutputStream(f)) {
                bmp.compress(Bitmap.CompressFormat.JPEG, 85, fos);
            }
            return f.getAbsolutePath();
        } catch (Exception e) {
            return null;
        }
    }

    private static String queryDisplayName(Context ctx, Uri uri) {
        try (Cursor c = ctx.getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                String s = c.getString(0);
                if (s != null && !s.isEmpty()) return s;
            }
        } catch (Exception ignored) {
        }
        String last = uri.getLastPathSegment();
        return (last != null && !last.isEmpty()) ? last : "image.jpg";
    }
}
