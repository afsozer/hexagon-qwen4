package org.hexagonqwen4.hexa;

import android.app.Activity;
import android.app.Dialog;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.text.TextUtils;
import android.util.DisplayMetrics;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.widget.EditText;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.util.List;

/**
 * Minimal slide-in left drawer listing active and archived Hexa sessions,
 * with rename / archive / delete actions and a footer shortcut to Instructions.
 */
public final class SessionsDrawer {

    public interface Callbacks {
        String getCurrentSessionId();
        int getTopInsetPx();
        int getNavBottomInsetPx();
        void onSelectSession(String sessionId);
        void onNewSession();
        void onRenameSession(String sessionId, String newTitle);
        void onArchiveSession(String sessionId, boolean archived);
        void onDeleteSession(String sessionId);
        void onOpenWorkspace();
    }

    private final Activity act;
    private final SessionStore store;
    private final WorkspaceStore workspace;
    private final Callbacks cb;
    private final float density;
    private final int drawerWidthPx;
    private final int cBg, cSurface, cBorder, cInk, cInkMuted, cAccent, cDanger;
    private boolean archiveExpanded = false;

    public SessionsDrawer(Activity act, SessionStore store, WorkspaceStore workspace, Callbacks cb) {
        this.act = act;
        this.store = store;
        this.workspace = workspace;
        this.cb = cb;
        DisplayMetrics dm = act.getResources().getDisplayMetrics();
        this.density = dm.density;
        this.drawerWidthPx = Math.min(Math.round(dm.widthPixels * 0.84f), dp(340));
        this.cBg       = act.getColor(R.color.hexa_bg);
        this.cSurface  = act.getColor(R.color.hexa_surface);
        this.cBorder   = act.getColor(R.color.hexa_border);
        this.cInk      = act.getColor(R.color.hexa_ink);
        this.cInkMuted = act.getColor(R.color.hexa_ink_muted);
        this.cAccent   = act.getColor(R.color.hexa_accent);
        this.cDanger   = act.getColor(R.color.hexa_danger);
    }

    public void show() {
        Dialog dialog = new Dialog(act, R.style.Theme_Hexa_Sheet);
        Window dw = dialog.getWindow();
        if (dw != null) {
            dw.setGravity(Gravity.START | Gravity.TOP);
            dw.setLayout(drawerWidthPx, WindowManager.LayoutParams.MATCH_PARENT);
            dw.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        }

        LinearLayout panel = new LinearLayout(act);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.setBackgroundColor(cBg);
        panel.setLayoutParams(new ViewGroup.LayoutParams(drawerWidthPx, ViewGroup.LayoutParams.MATCH_PARENT));

        // Top header
        LinearLayout header = new LinearLayout(act);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        int topPad = Math.max(dp(18), cb.getTopInsetPx() + dp(12));
        header.setPadding(dp(18), topPad, dp(10), dp(12));

        ImageView mark = new ImageView(act);
        mark.setImageResource(R.drawable.ic_hexa_mark);
        LinearLayout.LayoutParams mLp = new LinearLayout.LayoutParams(dp(20), dp(20));
        mLp.setMarginEnd(dp(10));
        header.addView(mark, mLp);

        TextView hTitle = new TextView(act);
        hTitle.setText("Sessions");
        hTitle.setTextColor(cInk);
        hTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        hTitle.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        header.addView(hTitle, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        ImageButton newBtn = new ImageButton(act);
        newBtn.setImageResource(R.drawable.ic_plus);
        newBtn.setContentDescription("New chat");
        newBtn.setBackgroundResource(selectableBorderlessBg());
        newBtn.setScaleType(ImageView.ScaleType.CENTER_INSIDE);
        newBtn.setOnClickListener(v -> {
            dialog.dismiss();
            cb.onNewSession();
        });
        header.addView(newBtn, new LinearLayout.LayoutParams(dp(40), dp(40)));
        panel.addView(header);

        View topDiv = new View(act);
        topDiv.setBackgroundColor(cBorder);
        panel.addView(topDiv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 1));

        // Scrollable list container
        ScrollView sv = new ScrollView(act);
        sv.setVerticalScrollBarEnabled(false);
        LinearLayout listBox = new LinearLayout(act);
        listBox.setOrientation(LinearLayout.VERTICAL);
        listBox.setPadding(dp(10), dp(10), dp(10), dp(14));
        sv.addView(listBox, new ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        panel.addView(sv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        Runnable[] populateRef = new Runnable[1];
        populateRef[0] = () -> {
            listBox.removeAllViews();
            String activeId = cb.getCurrentSessionId();
            List<SessionStore.Session> active = store.listActive();
            List<SessionStore.Session> archived = store.listArchived();

            if (active.isEmpty() && archived.isEmpty()) {
                TextView empty = new TextView(act);
                empty.setText("No sessions yet");
                empty.setTextColor(cInkMuted);
                empty.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
                empty.setPadding(dp(10), dp(18), dp(10), dp(12));
                listBox.addView(empty);
                return;
            }

            for (SessionStore.Session s : active) {
                listBox.addView(makeSessionRow(s, s.id.equals(activeId), dialog, populateRef[0]));
            }

            if (!archived.isEmpty()) {
                LinearLayout archHdr = new LinearLayout(act);
                archHdr.setOrientation(LinearLayout.HORIZONTAL);
                archHdr.setGravity(Gravity.CENTER_VERTICAL);
                archHdr.setPadding(dp(10), dp(16), dp(10), dp(8));

                TextView archLbl = new TextView(act);
                archLbl.setText((archiveExpanded ? "Archived ▾  " : "Archived ▸  ") + archived.size());
                archLbl.setTextColor(cInkMuted);
                archLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
                archLbl.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
                archHdr.addView(archLbl);
                archHdr.setOnClickListener(v -> {
                    archiveExpanded = !archiveExpanded;
                    populateRef[0].run();
                });
                listBox.addView(archHdr);

                if (archiveExpanded) {
                    for (SessionStore.Session s : archived) {
                        listBox.addView(makeSessionRow(s, s.id.equals(activeId), dialog, populateRef[0]));
                    }
                }
            }
        };
        populateRef[0].run();

        // Bottom footer: Instructions shortcut
        View botDiv = new View(act);
        botDiv.setBackgroundColor(cBorder);
        panel.addView(botDiv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 1));

        LinearLayout footer = new LinearLayout(act);
        footer.setOrientation(LinearLayout.HORIZONTAL);
        footer.setGravity(Gravity.CENTER_VERTICAL);
        footer.setPadding(dp(18), dp(14), dp(18), Math.max(dp(18), cb.getNavBottomInsetPx() + dp(14)));

        TextView wsTitle = new TextView(act);
        wsTitle.setText("Instructions");
        wsTitle.setTextColor(cInk);
        wsTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        wsTitle.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        footer.addView(wsTitle, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        int activeCount = workspace.countActiveInstructions();
        TextView wsMeta = new TextView(act);
        wsMeta.setText(activeCount > 0 ? (activeCount + " active  ›") : "›");
        wsMeta.setTextColor(activeCount > 0 ? cAccent : cInkMuted);
        wsMeta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        footer.addView(wsMeta);

        footer.setOnClickListener(v -> {
            dialog.dismiss();
            cb.onOpenWorkspace();
        });
        panel.addView(footer);

        panel.setTranslationX(-drawerWidthPx);
        dialog.setContentView(panel);
        dialog.show();
        panel.animate().translationX(0f).setDuration(180).start();
    }

    private View makeSessionRow(SessionStore.Session s, boolean selected, Dialog drawerDlg, Runnable refreshList) {
        LinearLayout row = new LinearLayout(act);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        if (selected) {
            row.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        }
        row.setPadding(dp(12), dp(10), dp(4), dp(10));
        LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rLp.bottomMargin = dp(4);
        row.setLayoutParams(rLp);

        LinearLayout textCol = new LinearLayout(act);
        textCol.setOrientation(LinearLayout.VERTICAL);

        TextView tvTitle = new TextView(act);
        tvTitle.setText(s.title);
        tvTitle.setTextColor(s.archived ? cInkMuted : cInk);
        tvTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        if (selected) tvTitle.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        tvTitle.setSingleLine(true);
        tvTitle.setEllipsize(TextUtils.TruncateAt.END);
        textCol.addView(tvTitle);

        String timeStr = SessionStore.formatRelativeTime(s.updatedAt);
        if (!timeStr.isEmpty()) {
            TextView tvTime = new TextView(act);
            tvTime.setText(timeStr);
            tvTime.setTextColor(cInkMuted);
            tvTime.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            LinearLayout.LayoutParams tLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            tLp.topMargin = dp(2);
            textCol.addView(tvTime, tLp);
        }

        row.addView(textCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView moreBtn = new TextView(act);
        moreBtn.setText("···");
        moreBtn.setTextColor(cInkMuted);
        moreBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        moreBtn.setGravity(Gravity.CENTER);
        moreBtn.setPadding(dp(10), dp(6), dp(10), dp(6));
        moreBtn.setOnClickListener(v -> showSessionActions(s, refreshList));
        row.addView(moreBtn);

        row.setOnClickListener(v -> {
            drawerDlg.dismiss();
            cb.onSelectSession(s.id);
        });
        row.setOnLongClickListener(v -> {
            showSessionActions(s, refreshList);
            return true;
        });
        return row;
    }

    private void showSessionActions(SessionStore.Session s, Runnable refreshList) {
        Dialog dlg = new Dialog(act, R.style.Theme_Hexa_Sheet);
        Window dw = dlg.getWindow();
        if (dw != null) {
            dw.setGravity(Gravity.BOTTOM);
            dw.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
            dw.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        }

        LinearLayout sheet = new LinearLayout(act);
        sheet.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(cBg);
        float r = dp(22);
        bg.setCornerRadii(new float[]{r, r, r, r, 0, 0, 0, 0});
        bg.setStroke(1, cBorder);
        sheet.setBackground(bg);
        sheet.setPadding(dp(20), dp(16), dp(20), Math.max(dp(24), cb.getNavBottomInsetPx() + dp(16)));

        TextView head = new TextView(act);
        head.setText(s.title);
        head.setTextColor(cInkMuted);
        head.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        head.setSingleLine(true);
        head.setEllipsize(TextUtils.TruncateAt.END);
        LinearLayout.LayoutParams hLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        hLp.bottomMargin = dp(12);
        sheet.addView(head, hLp);

        sheet.addView(makeActionBtn("Rename", cInk, () -> {
            dlg.dismiss();
            showRenameDialog(s, refreshList);
        }));
        sheet.addView(makeActionBtn(s.archived ? "Unarchive" : "Archive", cInk, () -> {
            dlg.dismiss();
            cb.onArchiveSession(s.id, !s.archived);
            refreshList.run();
        }));
        sheet.addView(makeActionBtn("Delete", cDanger, () -> {
            dlg.dismiss();
            showDeleteConfirmDialog(s, refreshList);
        }));

        dlg.setContentView(sheet);
        dlg.show();
    }

    private void showDeleteConfirmDialog(SessionStore.Session s, Runnable refreshList) {
        Dialog dlg = new Dialog(act, R.style.Theme_Hexa_Sheet);
        Window dw = dlg.getWindow();
        if (dw != null) {
            dw.setGravity(Gravity.BOTTOM);
            dw.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
            dw.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        }

        LinearLayout sheet = new LinearLayout(act);
        sheet.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(cBg);
        float r = dp(22);
        bg.setCornerRadii(new float[]{r, r, r, r, 0, 0, 0, 0});
        bg.setStroke(1, cBorder);
        sheet.setBackground(bg);
        sheet.setPadding(dp(20), dp(18), dp(20), Math.max(dp(24), cb.getNavBottomInsetPx() + dp(16)));

        TextView head = new TextView(act);
        head.setText("Permanently delete \"" + s.title + "\"?");
        head.setTextColor(cInk);
        head.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        head.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        LinearLayout.LayoutParams hLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        hLp.bottomMargin = dp(14);
        sheet.addView(head, hLp);

        sheet.addView(makeActionBtn("Delete session", cDanger, () -> {
            dlg.dismiss();
            cb.onDeleteSession(s.id);
            refreshList.run();
        }));
        sheet.addView(makeActionBtn("Cancel", cInkMuted, dlg::dismiss));

        dlg.setContentView(sheet);
        dlg.show();
    }

    private void showRenameDialog(SessionStore.Session s, Runnable refreshList) {
        Dialog dlg = new Dialog(act, R.style.Theme_Hexa_Sheet);
        Window dw = dlg.getWindow();
        if (dw != null) {
            dw.setGravity(Gravity.BOTTOM);
            dw.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
            dw.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            dw.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        }

        LinearLayout sheet = new LinearLayout(act);
        sheet.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(cBg);
        float r = dp(22);
        bg.setCornerRadii(new float[]{r, r, r, r, 0, 0, 0, 0});
        bg.setStroke(1, cBorder);
        sheet.setBackground(bg);
        sheet.setPadding(dp(20), dp(18), dp(20), Math.max(dp(24), cb.getNavBottomInsetPx() + dp(16)));

        LinearLayout hdr = new LinearLayout(act);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = new TextView(act);
        title.setText("Rename");
        title.setTextColor(cInk);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16.5f);
        title.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        hdr.addView(title, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView saveBtn = new TextView(act);
        saveBtn.setText("Save");
        saveBtn.setTextColor(cAccent);
        saveBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        saveBtn.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        saveBtn.setPadding(dp(12), dp(4), dp(2), dp(4));
        hdr.addView(saveBtn);
        LinearLayout.LayoutParams hLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        hLp.bottomMargin = dp(12);
        sheet.addView(hdr, hLp);

        EditText et = new EditText(act);
        et.setText(s.title);
        et.setSelection(s.title.length());
        et.setTextColor(cInk);
        et.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        et.setSingleLine(true);
        et.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        et.setPadding(dp(14), dp(12), dp(14), dp(12));
        sheet.addView(et, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        saveBtn.setOnClickListener(v -> {
            String nt = et.getText().toString().trim();
            if (!nt.isEmpty()) {
                cb.onRenameSession(s.id, nt);
                refreshList.run();
            }
            dlg.dismiss();
        });

        dlg.setContentView(sheet);
        dlg.show();
    }

    private View makeActionBtn(String label, int color, Runnable onClick) {
        TextView tv = new TextView(act);
        tv.setText(label);
        tv.setTextColor(color);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        tv.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        tv.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        tv.setPadding(dp(16), dp(13), dp(16), dp(13));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(8);
        tv.setLayoutParams(lp);
        tv.setOnClickListener(v -> onClick.run());
        return tv;
    }

    private int dp(float v) {
        return Math.round(v * density);
    }

    private GradientDrawable roundedRect(int fillColor, int radiusDp, int strokeColor, int strokePx) {
        GradientDrawable gd = new GradientDrawable();
        gd.setShape(GradientDrawable.RECTANGLE);
        gd.setColor(fillColor);
        gd.setCornerRadius(dp(radiusDp));
        if (strokePx > 0) gd.setStroke(strokePx, strokeColor);
        return gd;
    }

    private int selectableBorderlessBg() {
        TypedValue tv = new TypedValue();
        act.getTheme().resolveAttribute(android.R.attr.selectableItemBackgroundBorderless, tv, true);
        return tv.resourceId;
    }
}
