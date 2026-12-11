package org.hexagonqwen4.hexa;

import android.os.Binder;
import android.os.Bundle;
import android.os.IBinder;
import android.os.Parcel;
import android.os.ParcelFileDescriptor;
import android.os.RemoteException;
import android.util.Log;

import java.io.ByteArrayOutputStream;
import java.io.FileInputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Pure-Android zero-Gradle client for Shizuku v13 (moe.shizuku.server.IShizukuService).
 * Executes privileged uid=2000 (shell) or uid=0 (root) commands via Binder IPC.
 */
public final class ShizukuBridge {

    private static final String TAG = "HexaShizuku";
    private static final String SVC_DESC = "moe.shizuku.server.IShizukuService";
    private static final String APP_DESC = "moe.shizuku.server.IShizukuApplication";
    private static final String PROC_DESC = "moe.shizuku.server.IRemoteProcess";

    // IShizukuService.aidl: FIRST_CALL_TRANSACTION (1) + method id
    private static final int TX_GET_VERSION = 3;          // = 2
    private static final int TX_GET_UID = 4;              // = 3
    private static final int TX_NEW_PROCESS = 8;          // = 7
    private static final int TX_REQUEST_PERMISSION = 15;  // = 14
    private static final int TX_CHECK_SELF_PERM = 16;     // = 15
    private static final int TX_ATTACH_APP_V13 = 18;      // = 17

    // IRemoteProcess.aidl: sequential from FIRST_CALL_TRANSACTION (1)
    private static final int PROC_TX_GET_STDIN = 1;
    private static final int PROC_TX_GET_STDOUT = 2;
    private static final int PROC_TX_GET_STDERR = 3;
    private static final int PROC_TX_WAIT_FOR = 4;
    private static final int PROC_TX_EXIT_VALUE = 5;
    private static final int PROC_TX_DESTROY = 6;
    private static final int PROC_TX_WAIT_TIMEOUT = 8;

    // IShizukuApplication.aidl: FIRST_CALL_TRANSACTION (1) + method id
    private static final int APP_TX_BIND_APP = 2;         // = 1
    private static final int APP_TX_PERM_RESULT = 3;      // = 2

    private static final int MAX_OUTPUT_BYTES = 16384;
    private static final int MAX_OUTPUT_CHARS = 5800;

    private static volatile IBinder remoteBinder;
    private static volatile int serverUid = -1;
    private static volatile int serverVersion = -1;
    private static volatile boolean permissionGranted = false;
    private static volatile boolean attached = false;

    private static final CopyOnWriteArrayList<Runnable> stateListeners = new CopyOnWriteArrayList<>();

    private static final IBinder.DeathRecipient DEATH_RECIPIENT = () -> {
        Log.w(TAG, "Shizuku binder died");
        remoteBinder = null;
        serverUid = -1;
        serverVersion = -1;
        permissionGranted = false;
        attached = false;
        notifyListeners();
    };

    private static final Binder APP_STUB = new Binder() {
        @Override
        protected boolean onTransact(int code, Parcel data, Parcel reply, int flags) throws RemoteException {
            if (code == APP_TX_BIND_APP) {
                data.enforceInterface(APP_DESC);
                Bundle b = (data.readInt() != 0) ? Bundle.CREATOR.createFromParcel(data) : null;
                if (b != null) {
                    serverUid = b.getInt("shizuku:attach-reply-uid", -1);
                    serverVersion = b.getInt("shizuku:attach-reply-version", -1);
                    permissionGranted = b.getBoolean("shizuku:attach-reply-permission-granted", false);
                    attached = true;
                    Log.i(TAG, "Attached to Shizuku v" + serverVersion + " uid=" + serverUid + " perm=" + permissionGranted);
                    notifyListeners();
                }
                return true;
            }
            if (code == APP_TX_PERM_RESULT) {
                data.enforceInterface(APP_DESC);
                int reqCode = data.readInt();
                Bundle b = (data.readInt() != 0) ? Bundle.CREATOR.createFromParcel(data) : null;
                boolean allowed = (b != null) && b.getBoolean("shizuku:request-permission-reply-allowed", false);
                permissionGranted = allowed;
                Log.i(TAG, "Shizuku permission result req=" + reqCode + " allowed=" + allowed);
                notifyListeners();
                return true;
            }
            return super.onTransact(code, data, reply, flags);
        }
    };

    private ShizukuBridge() {}

    public static void addListener(Runnable r) {
        if (r != null) stateListeners.addIfAbsent(r);
    }

    public static void removeListener(Runnable r) {
        if (r != null) stateListeners.remove(r);
    }

    private static void notifyListeners() {
        for (Runnable r : stateListeners) {
            try { r.run(); } catch (Throwable ignored) {}
        }
    }

    public static IBinder getRawBinder() {
        return remoteBinder;
    }

    public static synchronized void onBinderReceived(IBinder newBinder, String packageName) {
        if (newBinder == null) return;
        if (remoteBinder == newBinder && newBinder.pingBinder()) return;
        if (remoteBinder != null) {
            try { remoteBinder.unlinkToDeath(DEATH_RECIPIENT, 0); } catch (Throwable ignored) {}
        }
        remoteBinder = newBinder;
        attached = false;
        try {
            newBinder.linkToDeath(DEATH_RECIPIENT, 0);
        } catch (Throwable ignored) {}

        try {
            attachV13(newBinder, packageName);
        } catch (Throwable t) {
            Log.e(TAG, "attachV13 failed", t);
        }
        notifyListeners();
    }

    private static void attachV13(IBinder b, String packageName) throws RemoteException {
        Bundle args = new Bundle();
        args.putInt("shizuku:attach-api-version", 13);
        args.putString("shizuku:attach-package-name", packageName);
        Parcel data = Parcel.obtain();
        Parcel reply = Parcel.obtain();
        try {
            data.writeInterfaceToken(SVC_DESC);
            data.writeStrongBinder(APP_STUB);
            data.writeInt(1);
            args.writeToParcel(data, 0);
            b.transact(TX_ATTACH_APP_V13, data, reply, 0);
            reply.readException();
        } finally {
            reply.recycle();
            data.recycle();
        }
    }

    public static boolean isBinderAlive() {
        IBinder b = remoteBinder;
        return b != null && b.pingBinder();
    }

    public static boolean isPermissionGranted() {
        if (!isBinderAlive()) return false;
        if (permissionGranted) return true;
        return checkPermissionRemote();
    }

    public static int getServerUid() {
        if (serverUid >= 0) return serverUid;
        IBinder b = remoteBinder;
        if (b == null || !b.pingBinder()) return -1;
        Parcel data = Parcel.obtain();
        Parcel reply = Parcel.obtain();
        try {
            data.writeInterfaceToken(SVC_DESC);
            b.transact(TX_GET_UID, data, reply, 0);
            reply.readException();
            serverUid = reply.readInt();
            return serverUid;
        } catch (Throwable ignored) {
            return -1;
        } finally {
            reply.recycle();
            data.recycle();
        }
    }

    public static boolean checkPermissionRemote() {
        IBinder b = remoteBinder;
        if (b == null || !b.pingBinder()) return false;
        Parcel data = Parcel.obtain();
        Parcel reply = Parcel.obtain();
        try {
            data.writeInterfaceToken(SVC_DESC);
            b.transact(TX_CHECK_SELF_PERM, data, reply, 0);
            reply.readException();
            permissionGranted = (reply.readInt() != 0);
            return permissionGranted;
        } catch (Throwable ignored) {
            return false;
        } finally {
            reply.recycle();
            data.recycle();
        }
    }

    public static boolean requestPermission() {
        IBinder b = remoteBinder;
        if (b == null || !b.pingBinder()) return false;
        Parcel data = Parcel.obtain();
        Parcel reply = Parcel.obtain();
        try {
            data.writeInterfaceToken(SVC_DESC);
            data.writeInt(1001);
            b.transact(TX_REQUEST_PERMISSION, data, reply, 0);
            reply.readException();
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "requestPermission failed", t);
            return false;
        } finally {
            reply.recycle();
            data.recycle();
        }
    }

    public static String statusLabel() {
        if (!isBinderAlive()) return "Shizuku inactive";
        if (isPermissionGranted()) {
            int uid = getServerUid();
            return uid == 0 ? "Authorized (root)" : "Authorized (shell)";
        }
        return "Permission required";
    }

    public static String exec(String command, int timeoutMs) {
        if (command == null || command.trim().isEmpty()) {
            return "Error: command is empty.";
        }
        IBinder b = remoteBinder;
        if (b == null || !b.pingBinder()) {
            return "Error: Shizuku service is not running. Start the Shizuku app first.";
        }
        if (!isPermissionGranted()) {
            return "Error: Shizuku permission not granted for Hexa. Grant permission in Settings -> Shizuku.";
        }

        IBinder proc = null;
        ParcelFileDescriptor pfdOut = null;
        ParcelFileDescriptor pfdErr = null;
        try {
            Parcel data = Parcel.obtain();
            Parcel reply = Parcel.obtain();
            try {
                data.writeInterfaceToken(SVC_DESC);
                data.writeStringArray(new String[]{"sh", "-c", command});
                data.writeStringArray(null);
                data.writeString("/sdcard");
                b.transact(TX_NEW_PROCESS, data, reply, 0);
                reply.readException();
                proc = reply.readStrongBinder();
            } finally {
                reply.recycle();
                data.recycle();
            }
            if (proc == null) return "Error: Shizuku could not start process.";

            closeQuietly(getProcessStream(proc, PROC_TX_GET_STDIN));
            pfdOut = getProcessStream(proc, PROC_TX_GET_STDOUT);
            pfdErr = getProcessStream(proc, PROC_TX_GET_STDERR);

            final String[] outHolder = new String[]{""};
            final String[] errHolder = new String[]{""};
            final ParcelFileDescriptor fOut = pfdOut;
            final ParcelFileDescriptor fErr = pfdErr;

            Thread tOut = new Thread(() -> outHolder[0] = readPfd(fOut), "ShizukuOut");
            Thread tErr = new Thread(() -> errHolder[0] = readPfd(fErr), "ShizukuErr");
            tOut.start();
            tErr.start();

            boolean exited = waitForTimeout(proc, timeoutMs);
            int code = -1;
            if (!exited) {
                destroyProcess(proc);
            } else {
                code = getExitValue(proc);
            }

            tOut.join(1500);
            tErr.join(1500);

            StringBuilder sb = new StringBuilder();
            if (!exited) sb.append("[Timeout: ").append(timeoutMs / 1000).append(" s]\n");
            if (!outHolder[0].isEmpty()) sb.append(outHolder[0].trim()).append('\n');
            if (!errHolder[0].isEmpty()) sb.append("[stderr]\n").append(errHolder[0].trim()).append('\n');
            if (sb.length() == 0) {
                sb.append(code == 0 ? "(No output, completed successfully)" : ("(No output, exit code: " + code + ")"));
            } else if (code != 0 && exited) {
                sb.append("(Exit code: ").append(code).append(')');
            }
            String res = sb.toString().trim();
            if (res.length() > MAX_OUTPUT_CHARS) {
                return res.substring(0, MAX_OUTPUT_CHARS) + "\n...(truncated)";
            }
            return res;
        } catch (Throwable t) {
            return "Error: Shizuku command failed (" + t.getMessage() + ").";
        } finally {
            closeQuietly(pfdOut);
            closeQuietly(pfdErr);
        }
    }

    private static ParcelFileDescriptor getProcessStream(IBinder proc, int tx) throws RemoteException {
        Parcel data = Parcel.obtain();
        Parcel reply = Parcel.obtain();
        try {
            data.writeInterfaceToken(PROC_DESC);
            proc.transact(tx, data, reply, 0);
            reply.readException();
            if (reply.readInt() != 0) {
                return ParcelFileDescriptor.CREATOR.createFromParcel(reply);
            }
            return null;
        } finally {
            reply.recycle();
            data.recycle();
        }
    }

    private static boolean waitForTimeout(IBinder proc, long timeoutMs) throws RemoteException {
        Parcel data = Parcel.obtain();
        Parcel reply = Parcel.obtain();
        try {
            data.writeInterfaceToken(PROC_DESC);
            data.writeLong(timeoutMs);
            data.writeString("MILLISECONDS");
            proc.transact(PROC_TX_WAIT_TIMEOUT, data, reply, 0);
            reply.readException();
            return reply.readInt() != 0;
        } finally {
            reply.recycle();
            data.recycle();
        }
    }

    private static int getExitValue(IBinder proc) throws RemoteException {
        Parcel data = Parcel.obtain();
        Parcel reply = Parcel.obtain();
        try {
            data.writeInterfaceToken(PROC_DESC);
            proc.transact(PROC_TX_EXIT_VALUE, data, reply, 0);
            reply.readException();
            return reply.readInt();
        } finally {
            reply.recycle();
            data.recycle();
        }
    }

    private static void destroyProcess(IBinder proc) {
        Parcel data = Parcel.obtain();
        Parcel reply = Parcel.obtain();
        try {
            data.writeInterfaceToken(PROC_DESC);
            proc.transact(PROC_TX_DESTROY, data, reply, 0);
            reply.readException();
        } catch (Throwable ignored) {
        } finally {
            reply.recycle();
            data.recycle();
        }
    }

    private static String readPfd(ParcelFileDescriptor pfd) {
        if (pfd == null) return "";
        try (InputStream is = new FileInputStream(pfd.getFileDescriptor())) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[4096];
            int r, total = 0;
            while ((r = is.read(buf)) > 0) {
                int take = Math.min(r, MAX_OUTPUT_BYTES - total);
                if (take > 0) {
                    bos.write(buf, 0, take);
                    total += take;
                }
                if (total >= MAX_OUTPUT_BYTES) break;
            }
            return bos.toString(StandardCharsets.UTF_8.name());
        } catch (Throwable ignored) {
            return "";
        }
    }

    private static void closeQuietly(ParcelFileDescriptor pfd) {
        if (pfd != null) {
            try { pfd.close(); } catch (Throwable ignored) {}
        }
    }
}
