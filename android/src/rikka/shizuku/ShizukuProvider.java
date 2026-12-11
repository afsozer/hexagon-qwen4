package rikka.shizuku;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.os.IBinder;
import android.util.Log;

import org.hexagonqwen4.hexa.ShizukuBridge;
import moe.shizuku.api.BinderContainer;

/**
 * Minimal Shizuku ContentProvider registered at authority "<pkg>.shizuku".
 * Receives the privileged IShizukuService binder from shizuku_server automatically.
 */
public final class ShizukuProvider extends ContentProvider {

    private static final String TAG = "HexaShizukuProvider";
    private static final String METHOD_SEND_BINDER = "sendBinder";
    private static final String METHOD_GET_BINDER = "getBinder";
    private static final String EXTRA_BINDER = "moe.shizuku.privileged.api.intent.extra.BINDER";

    @Override
    public boolean onCreate() {
        return true;
    }

    @Override
    public Bundle call(String method, String arg, Bundle extras) {
        if (extras == null) return null;
        extras.setClassLoader(BinderContainer.class.getClassLoader());
        Bundle reply = new Bundle();
        if (METHOD_SEND_BINDER.equals(method)) {
            BinderContainer c = extras.getParcelable(EXTRA_BINDER);
            if (c != null && c.binder != null) {
                Context ctx = getContext();
                String pkg = ctx != null ? ctx.getPackageName() : "org.hexagonqwen4.hexa";
                Log.i(TAG, "Received Shizuku binder for " + pkg);
                ShizukuBridge.onBinderReceived(c.binder, pkg);
            }
            return reply;
        }
        if (METHOD_GET_BINDER.equals(method)) {
            IBinder b = ShizukuBridge.getRawBinder();
            if (b == null || !b.pingBinder()) return null;
            reply.putParcelable(EXTRA_BINDER, new BinderContainer(b));
            return reply;
        }
        return reply;
    }

    @Override public Cursor query(Uri uri, String[] p, String s, String[] sa, String so) { return null; }
    @Override public String getType(Uri uri) { return null; }
    @Override public Uri insert(Uri uri, ContentValues v) { return null; }
    @Override public int delete(Uri uri, String s, String[] sa) { return 0; }
    @Override public int update(Uri uri, ContentValues v, String s, String[] sa) { return 0; }
}
