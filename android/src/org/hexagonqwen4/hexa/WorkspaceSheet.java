package org.hexagonqwen4.hexa;

import android.app.Activity;
import android.app.Dialog;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.provider.Settings;
import android.text.InputType;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;

import java.util.List;

/**
 * Clean bottom sheet and Markdown editor for Documents/Hexa/system.md and skills/*.md.
 */
public final class WorkspaceSheet {

    public interface Host {
        WorkspaceStore getWorkspace();
        int getNavBottomInsetPx();
        void onWorkspaceChanged();
    }

    private final Activity act;
    private final Host host;
    private final float density;
    private final int cBg, cSurface, cBorder, cInk, cInkMuted, cAccent, cAccentInk, cDanger;

    public WorkspaceSheet(Activity act, Host host) {
        this.act = act;
        this.host = host;
        this.density = act.getResources().getDisplayMetrics().density;
        this.cBg       = act.getColor(R.color.hexa_bg);
        this.cSurface  = act.getColor(R.color.hexa_surface);
        this.cBorder   = act.getColor(R.color.hexa_border);
        this.cInk      = act.getColor(R.color.hexa_ink);
        this.cInkMuted = act.getColor(R.color.hexa_ink_muted);
        this.cAccent   = act.getColor(R.color.hexa_accent);
        this.cAccentInk = act.getColor(R.color.hexa_accent_ink);
        this.cDanger   = act.getColor(R.color.hexa_danger);
    }

    public void show() {
        WorkspaceStore ws = host.getWorkspace();
        ws.ensureStructure();

        Dialog dialog = new Dialog(act, R.style.Theme_Hexa_Sheet);
        Window dw = dialog.getWindow();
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
        sheet.setPadding(dp(22), dp(12), dp(22), Math.max(dp(26), host.getNavBottomInsetPx() + dp(18)));

        View handle = new View(act);
        handle.setBackground(roundedRect(cBorder, 2, 0, 0));
        LinearLayout.LayoutParams hLp = new LinearLayout.LayoutParams(dp(36), dp(4));
        hLp.gravity = Gravity.CENTER_HORIZONTAL;
        hLp.bottomMargin = dp(16);
        sheet.addView(handle, hLp);

        // Header row: title + workspace path
        LinearLayout hdr = new LinearLayout(act);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams hdrLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        hdrLp.bottomMargin = dp(16);

        TextView title = new TextView(act);
        title.setText("Instructions");
        title.setTextColor(cInk);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        title.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        hdr.addView(title, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView pathTv = new TextView(act);
        pathTv.setText(ws.getDisplayPath());
        pathTv.setTextColor(cInkMuted);
        pathTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        hdr.addView(pathTv);
        sheet.addView(hdr, hdrLp);

        // Container rebuilt on every create/edit/delete
        LinearLayout contentWrap = new LinearLayout(act);
        contentWrap.setOrientation(LinearLayout.VERTICAL);

        ScrollView sv = new ScrollView(act);
        sv.setVerticalScrollBarEnabled(false);
        sv.addView(contentWrap, new ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        int maxH = Math.round(act.getResources().getDisplayMetrics().heightPixels * 0.62f);
        LinearLayout.LayoutParams svLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        sv.setLayoutParams(svLp);
        sheet.addView(sv);

        Runnable[] rebuildRef = new Runnable[1];
        rebuildRef[0] = () -> {
            contentWrap.removeAllViews();
            ws.ensureStructure();
            pathTv.setText(ws.getDisplayPath());

            if (!ws.hasExternalAccess()) {
                TextView permBtn = new TextView(act);
                permBtn.setText("Enable Documents/Hexa access");
                permBtn.setTextColor(cAccent);
                permBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
                permBtn.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
                permBtn.setGravity(Gravity.CENTER);
                permBtn.setBackground(roundedRect(cSurface, 12, cBorder, 1));
                permBtn.setPadding(dp(14), dp(11), dp(14), dp(11));
                permBtn.setOnClickListener(v -> {
                    dialog.dismiss();
                    openAllFilesPermission();
                });
                LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                pLp.bottomMargin = dp(16);
                contentWrap.addView(permBtn, pLp);
            }

            // system.md row
            String sysBody = ws.readSystemPrompt().trim();
            String sysSub = sysBody.isEmpty() ? "Empty" : firstLine(sysBody);
            contentWrap.addView(makeToggleRow(
                "system.md",
                sysSub,
                ws.isSystemEnabled(),
                () -> openEditor("system.md", ws.readSystemPrompt(), false, (newText) -> {
                    ws.writeSystemPrompt(newText);
                    host.onWorkspaceChanged();
                    rebuildRef[0].run();
                }, null),
                (checked) -> {
                    ws.setSystemEnabled(checked);
                    host.onWorkspaceChanged();
                }
            ), bottomMarginLp(dp(14)));

            // Divider
            View div = new View(act);
            div.setBackgroundColor(cBorder);
            contentWrap.addView(div, bottomMarginLp(dp(12), 1));

            // Skills header row: "Skills" + "+ New"
            LinearLayout skHdr = new LinearLayout(act);
            skHdr.setOrientation(LinearLayout.HORIZONTAL);
            skHdr.setGravity(Gravity.CENTER_VERTICAL);
            TextView skTitle = new TextView(act);
            skTitle.setText("Skills");
            skTitle.setTextColor(cInkMuted);
            skTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            skTitle.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
            skHdr.addView(skTitle, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            TextView newSkillBtn = new TextView(act);
            newSkillBtn.setText("+ New");
            newSkillBtn.setTextColor(cAccent);
            newSkillBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
            newSkillBtn.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
            newSkillBtn.setPadding(dp(10), dp(4), dp(2), dp(4));
            newSkillBtn.setOnClickListener(v -> openCreateSkillDialog(() -> {
                host.onWorkspaceChanged();
                rebuildRef[0].run();
            }));
            skHdr.addView(newSkillBtn);
            contentWrap.addView(skHdr, bottomMarginLp(dp(10)));

            List<WorkspaceStore.SkillItem> skills = ws.listSkills();
            if (skills.isEmpty()) {
                TextView emptyTv = new TextView(act);
                emptyTv.setText("No skills yet");
                emptyTv.setTextColor(cInkMuted);
                emptyTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
                emptyTv.setPadding(dp(2), dp(6), dp(2), dp(12));
                contentWrap.addView(emptyTv);
            } else {
                for (WorkspaceStore.SkillItem item : skills) {
                    contentWrap.addView(makeToggleRow(
                        item.title,
                        item.fileName,
                        item.enabled,
                        () -> openEditor(item.fileName, ws.readSkill(item.fileName), true, (newText) -> {
                            ws.writeSkill(item.fileName, newText);
                            host.onWorkspaceChanged();
                            rebuildRef[0].run();
                        }, () -> {
                            ws.deleteSkill(item.fileName);
                            host.onWorkspaceChanged();
                            rebuildRef[0].run();
                        }),
                        (checked) -> {
                            ws.setSkillEnabled(item.fileName, checked);
                            host.onWorkspaceChanged();
                        }
                    ), bottomMarginLp(dp(8)));
                }
            }

            sv.post(() -> {
                if (sv.getHeight() > maxH) {
                    ViewGroup.LayoutParams lp = sv.getLayoutParams();
                    lp.height = maxH;
                    sv.setLayoutParams(lp);
                }
            });
        };

        rebuildRef[0].run();
        dialog.setContentView(sheet);
        dialog.show();
    }

    private View makeToggleRow(String titleText, String subText, boolean checked,
                               Runnable onEdit, java.util.function.Consumer<Boolean> onToggle) {
        LinearLayout row = new LinearLayout(act);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        row.setPadding(dp(14), dp(10), dp(10), dp(10));

        LinearLayout left = new LinearLayout(act);
        left.setOrientation(LinearLayout.VERTICAL);
        left.setOnClickListener(v -> onEdit.run());

        TextView tvTitle = new TextView(act);
        tvTitle.setText(titleText);
        tvTitle.setTextColor(cInk);
        tvTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        tvTitle.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        tvTitle.setSingleLine(true);
        tvTitle.setEllipsize(TextUtils.TruncateAt.END);
        left.addView(tvTitle);

        if (subText != null && !subText.isEmpty()) {
            TextView tvSub = new TextView(act);
            tvSub.setText(subText);
            tvSub.setTextColor(cInkMuted);
            tvSub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
            tvSub.setSingleLine(true);
            tvSub.setEllipsize(TextUtils.TruncateAt.END);
            LinearLayout.LayoutParams sLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            sLp.topMargin = dp(2);
            left.addView(tvSub, sLp);
        }

        LinearLayout.LayoutParams lLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        lLp.setMarginEnd(dp(10));
        row.addView(left, lLp);

        Switch sw = new Switch(act);
        sw.setChecked(checked);
        sw.setOnCheckedChangeListener((b, isChecked) -> onToggle.accept(isChecked));
        row.addView(sw);
        return row;
    }

    private void openCreateSkillDialog(Runnable onCreated) {
        Dialog dlg = new Dialog(act, R.style.Theme_Hexa_Sheet);
        Window dw = dlg.getWindow();
        if (dw != null) {
            dw.setGravity(Gravity.BOTTOM);
            dw.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
            dw.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            dw.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        }

        LinearLayout box = makeSheetContainer();

        LinearLayout hdr = new LinearLayout(act);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = new TextView(act);
        title.setText("New skill");
        title.setTextColor(cInk);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17);
        title.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        hdr.addView(title, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView saveBtn = new TextView(act);
        saveBtn.setText("Save");
        saveBtn.setTextColor(cAccent);
        saveBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        saveBtn.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        saveBtn.setPadding(dp(12), dp(4), dp(2), dp(4));
        hdr.addView(saveBtn);
        box.addView(hdr, bottomMarginLp(dp(14)));

        EditText nameEt = new EditText(act);
        nameEt.setHint("Name (e.g. code-review)");
        nameEt.setHintTextColor(cInkMuted);
        nameEt.setTextColor(cInk);
        nameEt.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        nameEt.setSingleLine(true);
        nameEt.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        nameEt.setPadding(dp(14), dp(11), dp(14), dp(11));
        box.addView(nameEt, bottomMarginLp(dp(10)));

        EditText bodyEt = new EditText(act);
        bodyEt.setHint("Markdown instructions...");
        bodyEt.setHintTextColor(cInkMuted);
        bodyEt.setTextColor(cInk);
        bodyEt.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        bodyEt.setLineSpacing(0f, 1.35f);
        bodyEt.setGravity(Gravity.TOP | Gravity.START);
        bodyEt.setMinLines(7);
        bodyEt.setMaxLines(14);
        bodyEt.setInputType(InputType.TYPE_CLASS_TEXT
            | InputType.TYPE_TEXT_FLAG_MULTI_LINE
            | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        bodyEt.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        bodyEt.setPadding(dp(14), dp(12), dp(14), dp(12));
        box.addView(bodyEt, bottomMarginLp(dp(6)));

        saveBtn.setOnClickListener(v -> {
            String nm = nameEt.getText().toString().trim();
            String bd = bodyEt.getText().toString();
            if (nm.isEmpty() && bd.trim().isEmpty()) {
                dlg.dismiss();
                return;
            }
            host.getWorkspace().createSkill(nm.isEmpty() ? "skill" : nm, bd);
            dlg.dismiss();
            onCreated.run();
        });

        dlg.setContentView(box);
        dlg.show();
    }

    private void openEditor(String fileName, String initialText, boolean canDelete,
                            java.util.function.Consumer<String> onSave, Runnable onDelete) {
        Dialog dlg = new Dialog(act, R.style.Theme_Hexa_Sheet);
        Window dw = dlg.getWindow();
        if (dw != null) {
            dw.setGravity(Gravity.BOTTOM);
            dw.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
            dw.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            dw.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        }

        LinearLayout box = makeSheetContainer();

        LinearLayout hdr = new LinearLayout(act);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);

        TextView title = new TextView(act);
        title.setText(fileName);
        title.setTextColor(cInk);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        title.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        title.setSingleLine(true);
        title.setEllipsize(TextUtils.TruncateAt.END);
        hdr.addView(title, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        if (canDelete && onDelete != null) {
            TextView delBtn = new TextView(act);
            delBtn.setText("Delete");
            delBtn.setTextColor(cDanger);
            delBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
            delBtn.setPadding(dp(12), dp(4), dp(12), dp(4));
            delBtn.setOnClickListener(v -> {
                dlg.dismiss();
                onDelete.run();
            });
            hdr.addView(delBtn);
        }

        TextView saveBtn = new TextView(act);
        saveBtn.setText("Save");
        saveBtn.setTextColor(cAccent);
        saveBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        saveBtn.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        saveBtn.setPadding(dp(8), dp(4), dp(2), dp(4));
        hdr.addView(saveBtn);
        box.addView(hdr, bottomMarginLp(dp(12)));

        EditText bodyEt = new EditText(act);
        bodyEt.setText(initialText != null ? initialText : "");
        bodyEt.setHint("Markdown...");
        bodyEt.setHintTextColor(cInkMuted);
        bodyEt.setTextColor(cInk);
        bodyEt.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        bodyEt.setLineSpacing(0f, 1.38f);
        bodyEt.setGravity(Gravity.TOP | Gravity.START);
        bodyEt.setMinLines(10);
        bodyEt.setMaxLines(18);
        bodyEt.setInputType(InputType.TYPE_CLASS_TEXT
            | InputType.TYPE_TEXT_FLAG_MULTI_LINE
            | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        bodyEt.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        bodyEt.setPadding(dp(14), dp(12), dp(14), dp(12));
        box.addView(bodyEt, bottomMarginLp(dp(4)));

        saveBtn.setOnClickListener(v -> {
            onSave.accept(bodyEt.getText().toString());
            dlg.dismiss();
        });

        dlg.setContentView(box);
        dlg.show();
    }

    private void openAllFilesPermission() {
        try {
            Intent i = new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                Uri.parse("package:" + act.getPackageName()));
            act.startActivity(i);
        } catch (Exception e) {
            try {
                act.startActivity(new Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION));
            } catch (Exception ignored) {
            }
        }
    }

    private LinearLayout makeSheetContainer() {
        LinearLayout box = new LinearLayout(act);
        box.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(cBg);
        float r = dp(22);
        bg.setCornerRadii(new float[]{r, r, r, r, 0, 0, 0, 0});
        bg.setStroke(1, cBorder);
        box.setBackground(bg);
        box.setPadding(dp(20), dp(16), dp(20), Math.max(dp(24), host.getNavBottomInsetPx() + dp(16)));
        return box;
    }

    private static String firstLine(String s) {
        String[] lines = s.split("\\r?\\n");
        for (String l : lines) {
            String t = l.trim();
            if (!t.isEmpty() && !t.equals("---")) return t;
        }
        return "";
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

    private LinearLayout.LayoutParams bottomMarginLp(int mb) {
        return bottomMarginLp(mb, ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    private LinearLayout.LayoutParams bottomMarginLp(int mb, int height) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, height);
        lp.bottomMargin = mb;
        return lp;
    }
}
