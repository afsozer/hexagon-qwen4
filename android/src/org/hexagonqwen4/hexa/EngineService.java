package org.hexagonqwen4.hexa;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;

/**
 * Standalone Foreground Service that embeds Hexagon v79 NPU inference
 * directly inside the Hexa APK process (libhexa_engine.so + assets/libqwen4_skel.so).
 */
public final class EngineService extends Service {

    private static final String TAG = "HexaEngineService";
    private static final String CHANNEL_ID = "hexa_engine";
    private static final int NOTIF_ID = 1001;
    private static final int PORT = 8765;

    private static volatile boolean nativeLoaded = false;
    private static volatile boolean serverRunning = false;
    private static final Object WAKE_LOCK_SYNC = new Object();
    private static PowerManager.WakeLock busyWakeLock = null;
    private Thread serverThread;

    public static void setBusyWakeLock(Context ctx, boolean active) {
        synchronized (WAKE_LOCK_SYNC) {
            try {
                if (active) {
                    if (busyWakeLock == null && ctx != null) {
                        PowerManager pm = ctx.getApplicationContext().getSystemService(PowerManager.class);
                        if (pm != null) {
                            busyWakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Hexa:Inference");
                            busyWakeLock.setReferenceCounted(false);
                        }
                    }
                    if (busyWakeLock != null) busyWakeLock.acquire(10L * 60L * 1000L);
                } else if (busyWakeLock != null && busyWakeLock.isHeld()) {
                    busyWakeLock.release();
                }
            } catch (Throwable ignored) {
            }
        }
    }

    private static native int startServerNative(int port, String modelDir, String skelDir, String stateDir);
    private static native void stopServerNative();

    @Override
    public void onCreate() {
        super.onCreate();
        ensureNotificationChannel();
        Notification notif = buildNotification();
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        } else {
            startForeground(NOTIF_ID, notif);
        }
        startEmbeddedEngineIfNeeded();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        startEmbeddedEngineIfNeeded();
        return START_STICKY;
    }

    @Override
    public void onDestroy() {
        super.onDestroy();
        if (nativeLoaded && serverRunning) {
            try {
                stopServerNative();
            } catch (Throwable ignored) {
            }
            serverRunning = false;
        }
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private synchronized void startEmbeddedEngineIfNeeded() {
        if (serverRunning || (serverThread != null && serverThread.isAlive())) return;

        serverThread = new Thread(() -> {
            // If an external CLI daemon is already serving 127.0.0.1:8765, stay out of its way.
            if (isPortAlive()) {
                Log.i(TAG, "Port " + PORT + " already active, reusing existing daemon.");
                return;
            }

            File filesDir = getFilesDir();
            File stateDir = new File(filesDir, "states");
            if (!stateDir.exists()) stateDir.mkdirs();

            String skelDir = extractSkelTo(filesDir);
            String modelDir = resolveModelDir();
            Log.i(TAG, "Starting standalone Hexagon engine: modelDir=" + modelDir + " skelDir=" + skelDir);

            try {
                if (!nativeLoaded) {
                    System.loadLibrary("hexa_engine");
                    nativeLoaded = true;
                }
                serverRunning = true;
                int rc = startServerNative(PORT, modelDir, skelDir, stateDir.getAbsolutePath());
                Log.i(TAG, "Embedded server exited with rc=" + rc);
            } catch (Throwable t) {
                Log.e(TAG, "Failed to start embedded engine", t);
            } finally {
                serverRunning = false;
            }
        }, "HexaEngine");
        serverThread.start();
    }

    private String extractSkelTo(File dir) {
        File out = new File(dir, "libqwen4_skel.so");
        File tmp = new File(dir, "libqwen4_skel.so.tmp");
        try (InputStream is = getAssets().open("libqwen4_skel.so")) {
            byte[] data = is.readAllBytes();
            try (FileOutputStream fos = new FileOutputStream(tmp)) {
                fos.write(data);
            }
            tmp.setReadable(true, false);
            if (!tmp.renameTo(out)) {
                try (FileOutputStream fos = new FileOutputStream(out)) {
                    fos.write(data);
                }
                tmp.delete();
            }
            out.setReadable(true, false);
            return dir.getAbsolutePath();
        } catch (Exception e) {
            Log.w(TAG, "Could not extract libqwen4_skel.so from assets, falling back", e);
            return "/data/local/tmp";
        }
    }

    private String resolveModelDir() {
        File[] candidates = new File[]{
            new File(getFilesDir(), "qwen4"),
            new File("/data/local/tmp/qwen4"),
            getExternalFilesDir("qwen4")
        };
        for (File dir : candidates) {
            if (dir != null && new File(dir, "qwen4_tok.bin").canRead()) {
                return dir.getAbsolutePath();
            }
        }
        File ext = getExternalFilesDir("qwen4");
        return (ext != null) ? ext.getAbsolutePath() : "/data/local/tmp/qwen4";
    }

    private static boolean isPortAlive() {
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL("http://127.0.0.1:" + PORT + "/health").openConnection();
            conn.setConnectTimeout(400);
            conn.setReadTimeout(400);
            return conn.getResponseCode() == 200;
        } catch (Exception e) {
            return false;
        } finally {
            if (conn != null) conn.disconnect();
        }
    }

    private void ensureNotificationChannel() {
        NotificationManager nm = getSystemService(NotificationManager.class);
        if (nm == null) return;
        NotificationChannel ch = new NotificationChannel(
            CHANNEL_ID, "Hexa Local Engine", NotificationManager.IMPORTANCE_LOW);
        ch.setShowBadge(false);
        ch.setSound(null, null);
        nm.createNotificationChannel(ch);
    }

    private Notification buildNotification() {
        Intent open = new Intent(this, MainActivity.class);
        open.setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
        PendingIntent pi = PendingIntent.getActivity(
            this, 0, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);

        return new Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("Hexa")
            .setContentText("Local NPU engine ready")
            .setSmallIcon(R.drawable.ic_hexa_mark)
            .setContentIntent(pi)
            .setOngoing(true)
            .build();
    }
}
