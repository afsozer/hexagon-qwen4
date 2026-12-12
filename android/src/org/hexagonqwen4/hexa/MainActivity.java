package org.hexagonqwen4.hexa;

import android.app.Activity;
import android.app.Dialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.Editable;
import android.text.InputType;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.util.DisplayMetrics;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {

    private static final String PREFS = "hexa_prefs";
    private static final String KEY_THINK = "think";
    private static final String KEY_TEMP = "temp";
    private static final String KEY_WEB = "tool_web";
    private static final String KEY_FILES = "tool_files";
    private static final String KEY_SHELL = "tool_shell";
    private static final String KEY_LOOP_MODE = "loop_mode";
    private static final String KEY_LAST_SESSION = "last_session";
    private static final int REQ_PICK_DOC = 101;
    private static final int MAX_TOOL_ROUNDS = 6;

    private final HexaClient client = new HexaClient();
    private final ExecutorService ioExec = Executors.newCachedThreadPool();
    private final Handler main = new Handler(Looper.getMainLooper());
    private final List<SessionStore.Message> messages = new ArrayList<>();

    private SessionStore sessionStore;
    private WorkspaceStore workspace;
    private SessionsDrawer sessionsDrawer;
    private WorkspaceSheet workspaceSheet;
    private String currentSessionId;

    private float density;
    private int screenWidthPx;
    private int topInsetPx = 0;
    private int navBottomInsetPx = 0;

    // Theme colors
    private int cBg, cSurface, cUserBg, cBorder, cInk, cInkSec, cInkMuted, cAccent, cAccentInk, cCodeBg, cDanger;

    // Core views
    private LinearLayout topBar;
    private TextView topTitleView;
    private LinearLayout statusBanner;
    private TextView statusBannerText;
    private TextView statusBannerAction;
    private ScrollView scrollView;
    private LinearLayout chatContainer;
    private LinearLayout emptyState;
    private LinearLayout composerWrap;
    private LinearLayout attachChip;
    private ImageView attachChipThumb;
    private TextView attachChipText;
    private ImageButton attachBtn;
    private EditText inputEdit;
    private ImageButton sendBtn;

    // Pending attached document (.txt/.md/.pdf) or image (RGB24 Vision)
    private String pendingDocName = null;
    private String pendingDocText = null;
    private int pendingDocBytes = 0;
    private ImageHelper.LoadedImage pendingImage = null;

    // Active streaming state
    private volatile boolean generating = false;
    private volatile boolean stopRequested = false;
    private volatile CountDownLatch activeApprovalLatch = null;
    private volatile boolean activeApprovalGranted = false;
    private HexaClient.Status lastStatus = HexaClient.Status.offline();
    private boolean prefThink = false;
    private float prefTemp = 0.60f;
    private boolean prefWeb = true;
    private boolean prefFiles = true;
    private boolean prefShell = true;
    private String prefLoopMode = "off";
    private volatile boolean loopBootSynced = false;
    private long lastRenderMs = 0;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        DisplayMetrics dm = getResources().getDisplayMetrics();
        density = dm.density;
        screenWidthPx = dm.widthPixels;

        loadColors();
        loadPrefs();

        sessionStore = new SessionStore(this);
        workspace = new WorkspaceStore(this);
        workspaceSheet = new WorkspaceSheet(this, new WorkspaceSheet.Host() {
            @Override public WorkspaceStore getWorkspace() { return workspace; }
            @Override public int getNavBottomInsetPx() { return navBottomInsetPx; }
            @Override public void onWorkspaceChanged() {}
        });
        sessionsDrawer = new SessionsDrawer(this, sessionStore, workspace, new SessionsDrawer.Callbacks() {
            @Override public String getCurrentSessionId() { return currentSessionId; }
            @Override public int getTopInsetPx() { return topInsetPx; }
            @Override public int getNavBottomInsetPx() { return navBottomInsetPx; }
            @Override public void onSelectSession(String sessionId) { switchToSession(sessionId); }
            @Override public void onNewSession() { onNewChat(); }
            @Override public void onRenameSession(String sessionId, String newTitle) {
                sessionStore.updateTitle(sessionId, newTitle, true);
                if (sessionId.equals(currentSessionId)) updateTopTitle();
            }
            @Override public void onArchiveSession(String sessionId, boolean archived) {
                sessionStore.setArchived(sessionId, archived);
                if (archived && sessionId.equals(currentSessionId)) {
                    openMostRecentOrDraft();
                }
            }
            @Override public void onDeleteSession(String sessionId) {
                deleteSessionAndState(sessionId);
            }
            @Override public void onOpenWorkspace() {
                workspaceSheet.show();
            }
        });

        Window w = getWindow();
        w.setDecorFitsSystemWindows(false);

        setContentView(buildRootView());
        setupInsets();
        restoreInitialSession();
        startStandaloneEngine();
        refreshStatus(null);
        main.postDelayed(() -> { if (!lastStatus.reachable) refreshStatus(null); }, 450);
        main.postDelayed(() -> { if (!lastStatus.reachable) refreshStatus(null); }, 1200);
    }

    private void startStandaloneEngine() {
        try {
            startForegroundService(new Intent(this, EngineService.class));
        } catch (Throwable ignored) {
        }
    }

    private void openDocumentPicker() {
        if (generating) return;
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        startActivityForResult(intent, REQ_PICK_DOC);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_DOC && resultCode == RESULT_OK && data != null) {
            Uri uri = data.getData();
            if (uri == null) return;
            boolean isImg = ImageHelper.isImageUri(this, uri);
            showBanner(isImg ? "Preparing image..." : "Reading document...", false);
            ioExec.execute(() -> {
                if (isImg) {
                    ImageHelper.LoadedImage img = ImageHelper.load(this, uri);
                    main.post(() -> {
                        if (img.error != null) {
                            showBanner(img.error, false);
                            main.postDelayed(() -> { if (lastStatus.reachable) showBanner(null, false); }, 3500);
                            return;
                        }
                        showBanner(null, false);
                        pendingDocName = null;
                        pendingDocText = null;
                        pendingDocBytes = 0;
                        pendingImage = img;
                        updateAttachmentChip();
                        updateSendButton();
                    });
                } else {
                    DocumentParser.Result res = DocumentParser.parse(this, uri);
                    main.post(() -> {
                        if (res.error != null) {
                            showBanner(res.error, false);
                            main.postDelayed(() -> { if (lastStatus.reachable) showBanner(null, false); }, 3500);
                            return;
                        }
                        showBanner(null, false);
                        pendingImage = null;
                        pendingDocName = res.name;
                        pendingDocText = res.text;
                        pendingDocBytes = res.rawBytes;
                        updateAttachmentChip();
                        updateSendButton();
                    });
                }
            });
        }
    }

    private void clearAttachment() {
        pendingDocName = null;
        pendingDocText = null;
        pendingDocBytes = 0;
        pendingImage = null;
        updateAttachmentChip();
        updateSendButton();
    }

    private void updateAttachmentChip() {
        if (pendingImage != null) {
            attachChipThumb.setImageBitmap(pendingImage.preview);
            attachChipThumb.setVisibility(View.VISIBLE);
            attachChipText.setText(String.format(Locale.US, "%s · %d×%d",
                pendingImage.name, pendingImage.width, pendingImage.height));
            attachChip.setVisibility(View.VISIBLE);
        } else if (pendingDocName != null) {
            attachChipThumb.setVisibility(View.GONE);
            String sizeLabel = pendingDocBytes >= 1024
                ? String.format(Locale.US, "%d KB", Math.max(1, pendingDocBytes / 1024))
                : String.format(Locale.US, "%d B", pendingDocBytes);
            attachChipText.setText(pendingDocName + " · " + sizeLabel);
            attachChip.setVisibility(View.VISIBLE);
        } else {
            attachChipThumb.setVisibility(View.GONE);
            attachChip.setVisibility(View.GONE);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (workspace != null) workspace.ensureStructure();
        if (!generating) refreshStatus(null);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        ioExec.shutdownNow();
    }

    private void loadColors() {
        cBg       = getColor(R.color.hexa_bg);
        cSurface  = getColor(R.color.hexa_surface);
        cUserBg   = getColor(R.color.hexa_user_bg);
        cBorder   = getColor(R.color.hexa_border);
        cInk      = getColor(R.color.hexa_ink);
        cInkSec   = getColor(R.color.hexa_ink_secondary);
        cInkMuted = getColor(R.color.hexa_ink_muted);
        cAccent   = getColor(R.color.hexa_accent);
        cAccentInk = getColor(R.color.hexa_accent_ink);
        cCodeBg   = getColor(R.color.hexa_code_bg);
        cDanger   = getColor(R.color.hexa_danger);
    }

    private void loadPrefs() {
        SharedPreferences sp = getSharedPreferences(PREFS, MODE_PRIVATE);
        prefThink = sp.getBoolean(KEY_THINK, false);
        prefTemp  = sp.getFloat(KEY_TEMP, 0.60f);
        prefWeb   = sp.getBoolean(KEY_WEB, true);
        prefFiles = sp.getBoolean(KEY_FILES, true);
        prefShell = sp.getBoolean(KEY_SHELL, true);
        String lm = sp.getString(KEY_LOOP_MODE, "off");
        prefLoopMode = ("auto".equals(lm) || "t3".equals(lm)) ? lm : "off";
    }

    private void savePrefs() {
        getSharedPreferences(PREFS, MODE_PRIVATE).edit()
            .putBoolean(KEY_THINK, prefThink)
            .putFloat(KEY_TEMP, prefTemp)
            .putBoolean(KEY_WEB, prefWeb)
            .putBoolean(KEY_FILES, prefFiles)
            .putBoolean(KEY_SHELL, prefShell)
            .putString(KEY_LOOP_MODE, prefLoopMode)
            .apply();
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

    private GradientDrawable circleBg(int fillColor) {
        GradientDrawable gd = new GradientDrawable();
        gd.setShape(GradientDrawable.OVAL);
        gd.setColor(fillColor);
        return gd;
    }

    private int selectableBorderlessBg() {
        TypedValue tv = new TypedValue();
        getTheme().resolveAttribute(android.R.attr.selectableItemBackgroundBorderless, tv, true);
        return tv.resourceId;
    }

    private View buildRootView() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(cBg);
        root.setLayoutParams(new ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        // 1. Top bar
        topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setBackgroundColor(cBg);
        topBar.setPadding(dp(10), dp(12), dp(10), dp(12));

        ImageButton menuBtn = makeTopIconButton(R.drawable.ic_menu, "Sessions");
        menuBtn.setOnClickListener(v -> {
            if (!generating) sessionsDrawer.show();
        });
        topBar.addView(menuBtn);

        topTitleView = new TextView(this);
        topTitleView.setText("Hexa");
        topTitleView.setTextColor(cInk);
        topTitleView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17.5f);
        topTitleView.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        topTitleView.setLetterSpacing(-0.015f);
        topTitleView.setSingleLine(true);
        topTitleView.setEllipsize(TextUtils.TruncateAt.END);
        topTitleView.setPadding(dp(4), dp(4), dp(8), dp(4));
        topTitleView.setOnClickListener(v -> {
            if (!generating) sessionsDrawer.show();
        });
        LinearLayout.LayoutParams titleLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        topBar.addView(topTitleView, titleLp);

        ImageButton newChatBtn = makeTopIconButton(R.drawable.ic_plus, "New chat");
        newChatBtn.setOnClickListener(v -> onNewChat());
        topBar.addView(newChatBtn);

        ImageButton settingsBtn = makeTopIconButton(R.drawable.ic_more, "Settings");
        settingsBtn.setOnClickListener(v -> openSettingsSheet());
        topBar.addView(settingsBtn);

        root.addView(topBar, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Hairline divider under top bar
        View topDiv = new View(this);
        topDiv.setBackgroundColor(cBorder);
        root.addView(topDiv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 1));

        // 2. Conditional subtle status banner (hidden unless offline or loading)
        statusBanner = new LinearLayout(this);
        statusBanner.setOrientation(LinearLayout.HORIZONTAL);
        statusBanner.setGravity(Gravity.CENTER_VERTICAL);
        statusBanner.setBackgroundColor(cSurface);
        statusBanner.setPadding(dp(18), dp(9), dp(14), dp(9));
        statusBanner.setVisibility(View.GONE);

        statusBannerText = new TextView(this);
        statusBannerText.setTextColor(cInkMuted);
        statusBannerText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        statusBanner.addView(statusBannerText, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        statusBannerAction = new TextView(this);
        statusBannerAction.setText("Refresh");
        statusBannerAction.setTextColor(cAccent);
        statusBannerAction.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        statusBannerAction.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        statusBannerAction.setPadding(dp(10), dp(4), dp(6), dp(4));
        statusBannerAction.setOnClickListener(v -> refreshStatus(null));
        statusBanner.addView(statusBannerAction);

        root.addView(statusBanner, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // 3. Center chat viewport (FrameLayout holds empty state + scrollView)
        FrameLayout center = new FrameLayout(this);
        center.setLayoutParams(new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        emptyState = new LinearLayout(this);
        emptyState.setOrientation(LinearLayout.VERTICAL);
        emptyState.setGravity(Gravity.CENTER);
        emptyState.setPadding(dp(32), dp(32), dp(32), dp(56));

        ImageView emptyMark = new ImageView(this);
        emptyMark.setImageResource(R.drawable.ic_hexa_mark);
        emptyMark.setAlpha(0.75f);
        emptyState.addView(emptyMark, new LinearLayout.LayoutParams(dp(42), dp(42)));

        TextView emptyLabel = new TextView(this);
        emptyLabel.setText("Hexa");
        emptyLabel.setTextColor(cInkMuted);
        emptyLabel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        emptyLabel.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        LinearLayout.LayoutParams elLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        elLp.topMargin = dp(12);
        emptyState.addView(emptyLabel, elLp);

        center.addView(emptyState, new FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        scrollView = new ScrollView(this);
        scrollView.setFillViewport(false);
        scrollView.setClipToPadding(false);
        scrollView.setVerticalScrollBarEnabled(false);

        chatContainer = new LinearLayout(this);
        chatContainer.setOrientation(LinearLayout.VERTICAL);
        chatContainer.setPadding(dp(18), dp(18), dp(18), dp(22));
        scrollView.addView(chatContainer, new FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        center.addView(scrollView, new FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        root.addView(center);

        // 4. Bottom composer
        View botDiv = new View(this);
        botDiv.setBackgroundColor(cBorder);
        root.addView(botDiv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 1));

        composerWrap = new LinearLayout(this);
        composerWrap.setOrientation(LinearLayout.VERTICAL);
        composerWrap.setBackgroundColor(cBg);
        composerWrap.setPadding(dp(14), dp(8), dp(14), dp(12));

        // Optional attachment chip above composer pill
        attachChip = new LinearLayout(this);
        attachChip.setOrientation(LinearLayout.HORIZONTAL);
        attachChip.setGravity(Gravity.CENTER_VERTICAL);
        attachChip.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        attachChip.setPadding(dp(10), dp(6), dp(8), dp(6));
        attachChip.setVisibility(View.GONE);

        attachChipThumb = new ImageView(this);
        attachChipThumb.setScaleType(ImageView.ScaleType.CENTER_CROP);
        attachChipThumb.setClipToOutline(true);
        attachChipThumb.setBackground(roundedRect(cBg, 6, 0, 0));
        attachChipThumb.setVisibility(View.GONE);
        LinearLayout.LayoutParams thLp = new LinearLayout.LayoutParams(dp(34), dp(34));
        thLp.setMarginEnd(dp(10));
        attachChip.addView(attachChipThumb, thLp);

        attachChipText = new TextView(this);
        attachChipText.setTextColor(cInk);
        attachChipText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        attachChipText.setSingleLine(true);
        attachChip.addView(attachChipText, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView chipClose = new TextView(this);
        chipClose.setText("×");
        chipClose.setTextColor(cInkMuted);
        chipClose.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17);
        chipClose.setPadding(dp(10), 0, dp(4), 0);
        chipClose.setOnClickListener(v -> clearAttachment());
        attachChip.addView(chipClose);

        LinearLayout.LayoutParams chipLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        chipLp.bottomMargin = dp(8);
        composerWrap.addView(attachChip, chipLp);

        LinearLayout pill = new LinearLayout(this);
        pill.setOrientation(LinearLayout.HORIZONTAL);
        pill.setGravity(Gravity.BOTTOM);
        pill.setBackground(roundedRect(cSurface, 24, cBorder, Math.max(1, dp(0.75f))));
        pill.setPadding(dp(6), dp(6), dp(6), dp(6));

        attachBtn = new ImageButton(this);
        attachBtn.setImageResource(R.drawable.ic_attach);
        attachBtn.setContentDescription("Attach image or document");
        attachBtn.setBackgroundResource(selectableBorderlessBg());
        attachBtn.setScaleType(ImageView.ScaleType.CENTER_INSIDE);
        attachBtn.setOnClickListener(v -> openDocumentPicker());
        LinearLayout.LayoutParams abLp = new LinearLayout.LayoutParams(dp(36), dp(36));
        abLp.gravity = Gravity.BOTTOM;
        abLp.setMarginEnd(dp(4));
        pill.addView(attachBtn, abLp);

        inputEdit = new EditText(this);
        inputEdit.setHint("Message...");
        inputEdit.setHintTextColor(cInkMuted);
        inputEdit.setTextColor(cInk);
        inputEdit.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        inputEdit.setBackground(null);
        inputEdit.setMaxLines(5);
        inputEdit.setMinHeight(dp(36));
        inputEdit.setPadding(0, dp(6), dp(8), dp(6));
        inputEdit.setInputType(InputType.TYPE_CLASS_TEXT
            | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        inputEdit.setImeOptions(EditorInfo.IME_FLAG_NO_EXTRACT_UI);
        inputEdit.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            @Override public void onTextChanged(CharSequence s, int start, int before, int count) { updateSendButton(); }
            @Override public void afterTextChanged(Editable s) {}
        });
        inputEdit.setOnKeyListener((v, keyCode, event) -> {
            if (keyCode == KeyEvent.KEYCODE_ENTER && event.getAction() == KeyEvent.ACTION_DOWN
                && (event.getMetaState() & KeyEvent.META_CTRL_ON) != 0) {
                onSendOrStop();
                return true;
            }
            return false;
        });

        LinearLayout.LayoutParams editLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        editLp.gravity = Gravity.CENTER_VERTICAL;
        pill.addView(inputEdit, editLp);

        sendBtn = new ImageButton(this);
        sendBtn.setScaleType(ImageView.ScaleType.CENTER_INSIDE);
        sendBtn.setContentDescription("Send");
        sendBtn.setOnClickListener(v -> onSendOrStop());
        LinearLayout.LayoutParams sbLp = new LinearLayout.LayoutParams(dp(36), dp(36));
        sbLp.gravity = Gravity.BOTTOM;
        pill.addView(sendBtn, sbLp);

        composerWrap.addView(pill, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        root.addView(composerWrap, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        updateSendButton();
        return root;
    }

    private ImageButton makeTopIconButton(int drawableRes, String desc) {
        ImageButton btn = new ImageButton(this);
        btn.setImageResource(drawableRes);
        btn.setContentDescription(desc);
        btn.setBackgroundResource(selectableBorderlessBg());
        btn.setScaleType(ImageView.ScaleType.CENTER_INSIDE);
        btn.setLayoutParams(new LinearLayout.LayoutParams(dp(42), dp(42)));
        return btn;
    }

    private void setupInsets() {
        View root = findViewById(android.R.id.content);
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            int topInset = insets.getInsets(WindowInsets.Type.statusBars()).top;
            int navBottom = insets.getInsets(WindowInsets.Type.navigationBars()).bottom;
            int imeBottom = insets.getInsets(WindowInsets.Type.ime()).bottom;
            topInsetPx = topInset;
            navBottomInsetPx = navBottom;
            int bottomInset = Math.max(navBottom, imeBottom);

            topBar.setPadding(dp(10), topInset + dp(10), dp(10), dp(10));
            composerWrap.setPadding(dp(14), dp(10), dp(14), bottomInset + dp(10));

            if (imeBottom > 0) {
                scrollView.post(this::scrollToBottom);
            }
            return WindowInsets.CONSUMED;
        });
    }

    private void updateSendButton() {
        if (generating) {
            sendBtn.setBackground(circleBg(cInk));
            sendBtn.setImageResource(R.drawable.ic_stop);
            sendBtn.setContentDescription("Stop");
            sendBtn.setAlpha(1f);
            sendBtn.setEnabled(true);
        } else {
            boolean hasText = (inputEdit.getText() != null && inputEdit.getText().toString().trim().length() > 0)
                || pendingDocText != null || pendingImage != null;
            sendBtn.setBackground(circleBg(cAccent));
            sendBtn.setImageResource(R.drawable.ic_send);
            sendBtn.setContentDescription("Send");
            sendBtn.setAlpha(hasText ? 1f : 0.35f);
            sendBtn.setEnabled(hasText);
            if (attachBtn != null) attachBtn.setEnabled(true);
        }
        if (generating && attachBtn != null) attachBtn.setEnabled(false);
    }

    private void updateEmptyState() {
        boolean empty = messages.isEmpty();
        emptyState.setVisibility(empty ? View.VISIBLE : View.GONE);
        scrollView.setVisibility(empty ? View.GONE : View.VISIBLE);
    }

    private void showBanner(String text, boolean showRefresh) {
        if (text == null || text.isEmpty()) {
            statusBanner.setVisibility(View.GONE);
        } else {
            statusBannerText.setText(text);
            statusBannerAction.setVisibility(showRefresh ? View.VISIBLE : View.GONE);
            statusBanner.setVisibility(View.VISIBLE);
        }
    }

    private void refreshStatus(Runnable after) {
        ioExec.execute(() -> {
            HexaClient.Status st = client.getStatus();
            if (st.reachable && st.loopAvailable && !loopBootSynced && !st.busy) {
                loopBootSynced = true;
                if (!prefLoopMode.equals(st.loopMode)) {
                    client.postSimple("/v1/loop", "{\"mode\":\"" + prefLoopMode + "\"}");
                    st = client.getStatus();
                }
            }
            final HexaClient.Status finalSt = st;
            main.post(() -> {
                lastStatus = finalSt;
                if (!finalSt.reachable) {
                    showBanner("Local engine offline", true);
                } else if (finalSt.loading) {
                    showBanner("Loading model...", false);
                } else {
                    showBanner(null, false);
                }
                if (after != null) after.run();
            });
        });
    }

    private void updateTopTitle() {
        SessionStore.Session s = sessionStore.findById(currentSessionId);
        if (s != null && s.title != null && !s.title.isEmpty()) {
            topTitleView.setText(s.title);
        } else {
            topTitleView.setText("Hexa");
        }
    }

    private void saveLastSessionPref(String id) {
        getSharedPreferences(PREFS, MODE_PRIVATE).edit()
            .putString(KEY_LAST_SESSION, id != null ? id : "")
            .apply();
    }

    private void restoreInitialSession() {
        String savedId = getSharedPreferences(PREFS, MODE_PRIVATE).getString(KEY_LAST_SESSION, "");
        SessionStore.Session target = sessionStore.findById(savedId);
        if (target == null) {
            List<SessionStore.Session> active = sessionStore.listActive();
            if (!active.isEmpty()) target = active.get(0);
        }
        if (target != null) {
            renderSession(target.id, false);
        } else {
            startFreshDraft(false);
        }
    }

    private void openMostRecentOrDraft() {
        List<SessionStore.Session> active = sessionStore.listActive();
        if (!active.isEmpty()) {
            switchToSession(active.get(0).id);
        } else {
            startFreshDraft(true);
        }
    }

    private void startFreshDraft(boolean resetEngineIfLoaded) {
        currentSessionId = sessionStore.newDraftId();
        saveLastSessionPref("");
        clearAttachment();
        messages.clear();
        chatContainer.removeAllViews();
        updateTopTitle();
        updateEmptyState();
        if (resetEngineIfLoaded && lastStatus.loaded) {
            ioExec.execute(() -> {
                client.postSimple("/v1/reset", "{}");
                refreshStatus(null);
            });
        }
    }

    private void switchToSession(String sessionId) {
        if (generating || sessionId == null || sessionId.equals(currentSessionId)) return;
        renderSession(sessionId, true);
    }

    private void renderSession(String sessionId, boolean syncEngineIfLoaded) {
        currentSessionId = sessionId;
        saveLastSessionPref(sessionId);
        clearAttachment();
        messages.clear();
        chatContainer.removeAllViews();

        List<SessionStore.Message> loaded = sessionStore.loadMessages(sessionId);
        for (SessionStore.Message m : loaded) {
            messages.add(m);
            if (m.isUser) addUserBubbleView(m);
            else addAssistantView(m, false);
        }
        updateTopTitle();
        updateEmptyState();
        scrollToBottom();

        if (syncEngineIfLoaded && lastStatus.loaded && !messages.isEmpty()) {
            final String sid = sessionId;
            ioExec.execute(() -> {
                client.loadState(sid);
                refreshStatus(null);
            });
        }
    }

    private void deleteSessionAndState(String sessionId) {
        if (sessionId == null) return;
        boolean wasCurrent = sessionId.equals(currentSessionId);
        sessionStore.deleteSession(sessionId);
        ioExec.execute(() -> client.deleteState(sessionId));
        if (wasCurrent) {
            openMostRecentOrDraft();
        }
    }

    private void requestStopActive() {
        stopRequested = true;
        CountDownLatch latch = activeApprovalLatch;
        if (latch != null) {
            activeApprovalGranted = false;
            latch.countDown();
        }
        ioExec.execute(() -> client.postSimple("/v1/stop", "{}"));
    }

    private void onNewChat() {
        if (generating) {
            requestStopActive();
        }
        if (messages.isEmpty() && sessionStore.findById(currentSessionId) == null) return;
        startFreshDraft(true);
    }

    private void onSendOrStop() {
        if (generating) {
            requestStopActive();
            return;
        }
        String text = inputEdit.getText().toString().trim();
        if (text.isEmpty() && pendingDocText == null && pendingImage == null) return;
        String docName = pendingDocName;
        String docText = pendingDocText;
        ImageHelper.LoadedImage img = pendingImage;
        inputEdit.setText("");
        clearAttachment();

        String displayText;
        String promptText;
        if (img != null) {
            displayText = text.isEmpty() ? "" : text;
            promptText = text.isEmpty() ? "What do you see in this image?" : text;
        } else if (docText != null) {
            displayText = text.isEmpty() ? ("Document: " + docName) : ("Document: " + docName + "\n\n" + text);
            promptText = "[Attached document: " + docName + "]\n" + docText
                + (text.isEmpty() ? "\n\nPlease summarize this document concisely." : ("\n\n" + text));
        } else {
            displayText = text;
            promptText = text;
        }
        sendMessage(displayText, promptText, img);
    }

    private void sendMessage(String displayText, String promptText, ImageHelper.LoadedImage img) {
        boolean isFirstTurn = messages.isEmpty();
        final String sid = currentSessionId;
        final String fallbackTitle = SessionStore.fallbackTitle(displayText, img != null);
        sessionStore.ensureSession(sid, fallbackTitle);
        saveLastSessionPref(sid);
        if (isFirstTurn) updateTopTitle();

        SessionStore.Message userMsg = new SessionStore.Message(
            true, displayText, "", 0.0, img != null ? img.thumbPath : null);
        messages.add(userMsg);
        addUserBubbleView(userMsg);

        SessionStore.Message asstMsg = new SessionStore.Message(false, "", "", 0.0);
        messages.add(asstMsg);
        AssistantViews av = addAssistantView(asstMsg, true);

        updateEmptyState();
        sessionStore.saveMessages(sid, messages);
        scrollToBottom();

        generating = true;
        stopRequested = false;
        updateSendButton();

        final List<SessionStore.Message> turnMsgs = new ArrayList<>(messages);
        final boolean thinkMode = prefThink;
        final float temp = prefTemp;
        final boolean webOn = prefWeb;
        final boolean filesOn = prefFiles && FileTools.hasAccess();
        final boolean shellOn = prefShell && ShizukuBridge.isBinderAlive() && ShizukuBridge.isPermissionGranted();
        final String systemPrompt = isFirstTurn
            ? AgentTools.composeSystemPrompt(workspace.buildEffectiveSystemPrompt(), webOn, filesOn, shellOn)
            : null;
        final String imgB64 = img != null ? img.rgbBase64 : null;
        final int imgW = img != null ? img.width : 0;
        final int imgH = img != null ? img.height : 0;
        final String titleUserInput = displayText.isEmpty() ? promptText : displayText;
        final StringBuilder textBuf = new StringBuilder();
        final StringBuilder thinkBuf = new StringBuilder();
        final StringBuilder toolLogBuf = new StringBuilder();

        ioExec.execute(() -> {
            EngineService.setBusyWakeLock(this, true);
            try {
                String nextRole = "user";
                String nextMsg = promptText;
                String roundImgB64 = imgB64;
                int roundImgW = imgW;
                int roundImgH = imgH;
                boolean roundReset = isFirstTurn;
                String roundSys = systemPrompt;
                double finalTokS = 0.0;
                double finalLoopTAvg = 0.0;
                String errorMsg = null;

                for (int round = 0; round < MAX_TOOL_ROUNDS && !stopRequested; round++) {
                    if (round > 0 && textBuf.length() > 0 && textBuf.charAt(textBuf.length() - 1) != '\n') {
                        textBuf.append("\n\n");
                    }
                    final StringBuilder curTcBuf = new StringBuilder();
                    final List<String> roundCalls = new ArrayList<>();
                    final String[] roundErr = new String[]{null};
                    final double[] roundTokS = new double[]{0.0};
                    final double[] roundLoopTAvg = new double[]{0.0};

                    client.streamChat(sid, roundSys, nextRole, nextMsg,
                        roundImgB64, roundImgW, roundImgH,
                        thinkMode, roundReset, temp, 0,
                        new HexaClient.StreamListener() {
                            @Override
                            public void onStatus(String status) {
                                main.post(() -> {
                                    if (!sid.equals(currentSessionId)) return;
                                    if ("loading".equals(status)) {
                                        showBanner("Loading model...", false);
                                        av.body.setText("Loading model...");
                                        av.body.setTextColor(cInkMuted);
                                    } else if ("vision".equals(status)) {
                                        showBanner(null, false);
                                        av.body.setText("Encoding image...");
                                        av.body.setTextColor(cInkMuted);
                                    } else if ("prefill".equals(status)) {
                                        showBanner(null, false);
                                        if (textBuf.length() == 0 && thinkBuf.length() == 0) {
                                            av.body.setText("...");
                                            av.body.setTextColor(cInkMuted);
                                        }
                                    }
                                });
                            }

                            @Override
                            public void onPrefillProgress(int done, int total) {
                                main.post(() -> {
                                    if (!sid.equals(currentSessionId)) return;
                                    showBanner(null, false);
                                    if (textBuf.length() == 0 && thinkBuf.length() == 0) {
                                        av.body.setText(total > 32
                                            ? String.format(Locale.US, "Prefill: %d / %d", done, total)
                                            : "...");
                                        av.body.setTextColor(cInkMuted);
                                    }
                                });
                            }

                            @Override
                            public void onThink(String chunk) {
                                thinkBuf.append(chunk);
                                asstMsg.think = thinkBuf.toString();
                                long now = System.currentTimeMillis();
                                if (now - lastRenderMs >= 75) {
                                    lastRenderMs = now;
                                    final String snap = asstMsg.think;
                                    main.post(() -> {
                                        if (!sid.equals(currentSessionId)) return;
                                        av.thinkWrap.setVisibility(View.VISIBLE);
                                        av.thinkBody.setText(snap.trim());
                                        if (isNearBottom()) scrollToBottom();
                                    });
                                }
                            }

                            @Override
                            public void onToolCallChunk(String chunk) {
                                curTcBuf.append(chunk);
                            }

                            @Override
                            public void onToolCallEnd() {
                                String raw = curTcBuf.toString().trim();
                                curTcBuf.setLength(0);
                                if (!raw.isEmpty()) roundCalls.add(raw);
                            }

                            @Override
                            public void onText(String chunk) {
                                textBuf.append(chunk);
                                asstMsg.text = textBuf.toString();
                                long now = System.currentTimeMillis();
                                if (now - lastRenderMs >= 75 || textBuf.length() <= 6) {
                                    lastRenderMs = now;
                                    final String snap = asstMsg.text;
                                    main.post(() -> {
                                        if (!sid.equals(currentSessionId)) return;
                                        av.body.setTextColor(cInk);
                                        av.body.setText(MarkdownFormatter.format(snap, cCodeBg, cInkMuted));
                                        if (isNearBottom()) scrollToBottom();
                                    });
                                }
                            }

                            @Override
                            public void onLoopMeta(String loopMode, double loopTAvg) {
                                if (loopTAvg > 1.01) roundLoopTAvg[0] = loopTAvg;
                            }

                            @Override
                            public void onDone(int tokens, double tokS, int pos, long memAvailMb) {
                                if (curTcBuf.length() > 0) {
                                    roundCalls.add(curTcBuf.toString().trim());
                                    curTcBuf.setLength(0);
                                }
                                roundTokS[0] = tokS;
                            }

                            @Override
                            public void onError(String message) {
                                roundErr[0] = message;
                            }
                        });

                    if (roundTokS[0] > 0.05) finalTokS = roundTokS[0];
                    if (roundLoopTAvg[0] > 1.01) finalLoopTAvg = roundLoopTAvg[0];
                    if (roundErr[0] != null) {
                        errorMsg = roundErr[0];
                        break;
                    }
                    if (roundCalls.isEmpty() || stopRequested) {
                        break;
                    }

                    // Execute requested tool calls cleanly (auto-run read-only, 1-tap approval for write/shell)
                    StringBuilder toolReply = new StringBuilder();
                    for (int ci = 0; ci < roundCalls.size() && !stopRequested; ci++) {
                        AgentTools.ToolCall tc = AgentTools.parseCall(roundCalls.get(ci));
                        if (tc == null) continue;

                        String desc = AgentTools.describeCall(tc);
                        String result;
                        boolean approved = true;

                        if (AgentTools.needsApproval(tc)) {
                            approved = requestInlineApproval(sid, av, tc);
                            if (!approved) {
                                result = "User denied this action.";
                            } else {
                                TextView[] pillHolder = addLiveToolPill(sid, av, desc);
                                result = AgentTools.execute(tc, webOn, filesOn, shellOn);
                                updateLiveToolPill(sid, pillHolder, desc, result);
                            }
                        } else {
                            TextView[] pillHolder = addLiveToolPill(sid, av, desc);
                            result = AgentTools.execute(tc, webOn, filesOn, shellOn);
                            updateLiveToolPill(sid, pillHolder, desc, result);
                        }

                        if (toolLogBuf.length() > 0) toolLogBuf.append('\n');
                        toolLogBuf.append(desc).append(approved ? "" : " (denied)");

                        if (toolReply.length() > 0) toolReply.append("\n\n");
                        if (roundCalls.size() > 1) toolReply.append('[').append(tc.name).append("]\n");
                        toolReply.append(result);
                    }

                    if (stopRequested) break;
                    if (toolReply.length() == 0) break;

                    nextRole = "tool";
                    nextMsg = toolReply.toString();
                    roundImgB64 = null;
                    roundImgW = 0;
                    roundImgH = 0;
                    roundReset = false;
                    roundSys = null;
                }

                if (errorMsg != null) {
                    final String fErr = errorMsg;
                    main.post(() -> {
                        generating = false;
                        updateSendButton();
                        showBanner("Local engine offline", true);
                        if (!sid.equals(currentSessionId)) return;
                        av.body.setTextColor(cDanger);
                        av.body.setText(fErr);
                        asstMsg.text = "";
                    });
                    return;
                }

                asstMsg.text = textBuf.toString().trim();
                asstMsg.think = thinkBuf.toString().trim();
                asstMsg.toolLog = toolLogBuf.toString().trim();
                asstMsg.tokS = finalTokS;
                asstMsg.loopTAvg = finalLoopTAvg;
                sessionStore.saveMessages(sid, turnMsgs);

                main.post(() -> {
                    generating = false;
                    updateSendButton();
                    showBanner(null, false);
                    if (!sid.equals(currentSessionId)) return;

                    if (!asstMsg.think.isEmpty()) {
                        av.thinkWrap.setVisibility(View.VISIBLE);
                        av.thinkBody.setText(asstMsg.think);
                    }
                    if (asstMsg.text.isEmpty()) {
                        av.body.setTextColor(cInkMuted);
                        av.body.setText("Generation stopped.");
                    } else {
                        av.body.setTextColor(cInk);
                        av.body.setText(MarkdownFormatter.format(asstMsg.text, cCodeBg, cInkMuted));
                    }
                    bindAssistantFooter(av, asstMsg);
                    if (isNearBottom()) scrollToBottom();
                });

                if (isFirstTurn && !asstMsg.text.isEmpty() && !stopRequested) {
                    SessionStore.Session s = sessionStore.findById(sid);
                    if (s != null && !s.autoTitled) {
                        String genTitle = client.generateTitle(titleUserInput, asstMsg.text, sid);
                        if (genTitle != null && !genTitle.isEmpty()) {
                            SessionStore.Session cur = sessionStore.findById(sid);
                            if (cur != null && !cur.autoTitled) {
                                sessionStore.updateTitle(sid, genTitle, true);
                                main.post(() -> {
                                    if (sid.equals(currentSessionId)) updateTopTitle();
                                });
                            }
                        }
                    }
                }
                refreshStatus(null);
            } finally {
                activeApprovalLatch = null;
                EngineService.setBusyWakeLock(this, false);
            }
        });
    }

    private TextView[] addLiveToolPill(String sid, AssistantViews av, String label) {
        final TextView[] out = new TextView[2]; // [0]=header, [1]=detail body
        CountDownLatch uiLatch = new CountDownLatch(1);
        main.post(() -> {
            try {
                if (!sid.equals(currentSessionId)) return;
                av.toolsWrap.setVisibility(View.VISIBLE);

                LinearLayout pill = new LinearLayout(this);
                pill.setOrientation(LinearLayout.VERTICAL);
                pill.setBackground(roundedRect(cSurface, 10, cBorder, 1));
                pill.setPadding(dp(11), dp(7), dp(11), dp(7));

                TextView hdr = new TextView(this);
                hdr.setText(label + "...");
                hdr.setTextColor(cInkMuted);
                hdr.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
                hdr.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
                hdr.setSingleLine(true);
                hdr.setEllipsize(TextUtils.TruncateAt.END);
                pill.addView(hdr);

                TextView det = new TextView(this);
                det.setTextColor(cInkMuted);
                det.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
                det.setTypeface(Typeface.MONOSPACE);
                det.setPadding(0, dp(6), 0, 0);
                det.setVisibility(View.GONE);
                pill.addView(det);

                pill.setOnClickListener(v -> {
                    if (det.getText().length() == 0) return;
                    det.setVisibility(det.getVisibility() == View.VISIBLE ? View.GONE : View.VISIBLE);
                });

                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                lp.bottomMargin = dp(6);
                av.toolsWrap.addView(pill, lp);
                out[0] = hdr;
                out[1] = det;
                if (isNearBottom()) scrollToBottom();
            } finally {
                uiLatch.countDown();
            }
        });
        try { uiLatch.await(); } catch (InterruptedException ignored) {}
        return out;
    }

    private void updateLiveToolPill(String sid, TextView[] pillHolder, String label, String result) {
        if (pillHolder == null || pillHolder[0] == null) return;
        final String clipped = result != null && result.length() > 1400
            ? (result.substring(0, 1400) + "\n...") : (result != null ? result : "");
        main.post(() -> {
            if (!sid.equals(currentSessionId)) return;
            pillHolder[0].setText(label + " ▸");
            if (pillHolder[1] != null) pillHolder[1].setText(clipped);
        });
    }

    private boolean requestInlineApproval(String sid, AssistantViews av, AgentTools.ToolCall tc) {
        CountDownLatch latch = new CountDownLatch(1);
        activeApprovalGranted = false;
        activeApprovalLatch = latch;

        main.post(() -> {
            if (!sid.equals(currentSessionId) || stopRequested) {
                latch.countDown();
                return;
            }
            av.toolsWrap.setVisibility(View.VISIBLE);

            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setBackground(roundedRect(cSurface, 12, cAccent, Math.max(1, dp(1))));
            card.setPadding(dp(12), dp(10), dp(12), dp(10));

            TextView title = new TextView(this);
            title.setText(AgentTools.approvalTitle(tc));
            title.setTextColor(cInk);
            title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            title.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
            card.addView(title);

            TextView code = new TextView(this);
            code.setText(AgentTools.approvalDetail(tc));
            code.setTextColor(cInk);
            code.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
            code.setTypeface(Typeface.MONOSPACE);
            code.setBackground(roundedRect(cCodeBg, 8, 0, 0));
            code.setPadding(dp(10), dp(8), dp(10), dp(8));
            LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            cLp.topMargin = dp(8);
            cLp.bottomMargin = dp(10);
            card.addView(code, cLp);

            LinearLayout btns = new LinearLayout(this);
            btns.setOrientation(LinearLayout.HORIZONTAL);

            TextView denyBtn = new TextView(this);
            denyBtn.setText("Deny");
            denyBtn.setGravity(Gravity.CENTER);
            denyBtn.setTextColor(cInkMuted);
            denyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
            denyBtn.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
            denyBtn.setBackground(roundedRect(cBg, 10, cBorder, 1));
            denyBtn.setPadding(dp(12), dp(9), dp(12), dp(9));

            TextView allowBtn = new TextView(this);
            allowBtn.setText("Allow");
            allowBtn.setGravity(Gravity.CENTER);
            allowBtn.setTextColor(cAccentInk);
            allowBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
            allowBtn.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
            allowBtn.setBackground(roundedRect(cAccent, 10, 0, 0));
            allowBtn.setPadding(dp(12), dp(9), dp(12), dp(9));

            LinearLayout.LayoutParams dLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
            dLp.setMarginEnd(dp(8));
            btns.addView(denyBtn, dLp);
            btns.addView(allowBtn, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            card.addView(btns);

            denyBtn.setOnClickListener(v -> {
                activeApprovalGranted = false;
                av.toolsWrap.removeView(card);
                latch.countDown();
            });
            allowBtn.setOnClickListener(v -> {
                activeApprovalGranted = true;
                av.toolsWrap.removeView(card);
                latch.countDown();
            });

            LinearLayout.LayoutParams cardLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            cardLp.bottomMargin = dp(8);
            av.toolsWrap.addView(card, cardLp);
            scrollToBottom();
        });

        try { latch.await(); } catch (InterruptedException ignored) {}
        activeApprovalLatch = null;
        return activeApprovalGranted && !stopRequested;
    }

    private void addUserBubbleView(SessionStore.Message msg) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.END);
        LinearLayout.LayoutParams rowLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rowLp.topMargin = chatContainer.getChildCount() == 0 ? 0 : dp(16);
        rowLp.bottomMargin = dp(8);

        LinearLayout bubble = new LinearLayout(this);
        bubble.setOrientation(LinearLayout.VERTICAL);
        bubble.setBackground(roundedRect(cUserBg, 18, 0, 0));
        bubble.setPadding(dp(12), dp(10), dp(12), dp(10));

        if (msg.imagePath != null && new File(msg.imagePath).exists()) {
            Bitmap bmp = BitmapFactory.decodeFile(msg.imagePath);
            if (bmp != null) {
                ImageView iv = new ImageView(this);
                iv.setImageBitmap(bmp);
                iv.setAdjustViewBounds(true);
                iv.setMaxWidth((int) (screenWidthPx * 0.62f));
                iv.setMaxHeight(dp(240));
                iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                iv.setClipToOutline(true);
                iv.setBackground(roundedRect(cBg, 12, 0, 0));
                LinearLayout.LayoutParams ivLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                if (msg.text != null && !msg.text.isEmpty()) ivLp.bottomMargin = dp(8);
                bubble.addView(iv, ivLp);
            }
        }

        if (msg.text != null && !msg.text.isEmpty()) {
            TextView tv = new TextView(this);
            tv.setText(msg.text);
            tv.setTextColor(cInk);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
            tv.setLineSpacing(0f, 1.32f);
            tv.setTextIsSelectable(true);
            tv.setMaxWidth((int) (screenWidthPx * 0.76f));
            tv.setPadding(dp(3), 0, dp(3), 0);
            bubble.addView(tv, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        }

        row.addView(bubble, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        chatContainer.addView(row, rowLp);
    }

    private static final class AssistantViews {
        LinearLayout thinkWrap;
        TextView thinkToggle;
        TextView thinkBody;
        LinearLayout toolsWrap;
        TextView body;
        LinearLayout footer;
        TextView meta;
        TextView copyBtn;
    }

    private AssistantViews addAssistantView(SessionStore.Message msg, boolean live) {
        AssistantViews av = new AssistantViews();

        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams wrapLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        wrapLp.topMargin = dp(6);
        wrapLp.bottomMargin = dp(10);

        // Collapsible think section (only visible if <think> output exists)
        av.thinkWrap = new LinearLayout(this);
        av.thinkWrap.setOrientation(LinearLayout.VERTICAL);
        av.thinkWrap.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        av.thinkWrap.setPadding(dp(12), dp(8), dp(12), dp(8));
        av.thinkWrap.setVisibility(msg.think != null && !msg.think.isEmpty() ? View.VISIBLE : View.GONE);

        av.thinkToggle = new TextView(this);
        av.thinkToggle.setText("Thinking ▸");
        av.thinkToggle.setTextColor(cInkMuted);
        av.thinkToggle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        av.thinkToggle.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        av.thinkWrap.addView(av.thinkToggle);

        av.thinkBody = new TextView(this);
        av.thinkBody.setText(msg.think != null ? msg.think : "");
        av.thinkBody.setTextColor(cInkMuted);
        av.thinkBody.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        av.thinkBody.setLineSpacing(0f, 1.35f);
        av.thinkBody.setPadding(0, dp(6), 0, 0);
        av.thinkBody.setVisibility(View.GONE);
        av.thinkWrap.addView(av.thinkBody);

        av.thinkWrap.setOnClickListener(v -> {
            boolean open = av.thinkBody.getVisibility() == View.VISIBLE;
            av.thinkBody.setVisibility(open ? View.GONE : View.VISIBLE);
            av.thinkToggle.setText(open ? "Thinking ▸" : "Thinking ▾");
        });

        LinearLayout.LayoutParams twLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        twLp.bottomMargin = dp(8);
        wrap.addView(av.thinkWrap, twLp);

        // Tool steps & inline approval container
        av.toolsWrap = new LinearLayout(this);
        av.toolsWrap.setOrientation(LinearLayout.VERTICAL);
        if (msg.toolLog != null && !msg.toolLog.isEmpty()) {
            av.toolsWrap.setVisibility(View.VISIBLE);
            for (String line : msg.toolLog.split("\\r?\\n")) {
                String t = line.trim();
                if (t.isEmpty()) continue;
                TextView pill = new TextView(this);
                pill.setText(t);
                pill.setTextColor(cInkMuted);
                pill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
                pill.setBackground(roundedRect(cSurface, 10, cBorder, 1));
                pill.setPadding(dp(11), dp(6), dp(11), dp(6));
                pill.setSingleLine(true);
                pill.setEllipsize(TextUtils.TruncateAt.END);
                LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                pLp.bottomMargin = dp(6);
                av.toolsWrap.addView(pill, pLp);
            }
        } else {
            av.toolsWrap.setVisibility(View.GONE);
        }
        LinearLayout.LayoutParams tlLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tlLp.bottomMargin = dp(4);
        wrap.addView(av.toolsWrap, tlLp);

        // Editorial body text (no outer bubble box)
        av.body = new TextView(this);
        av.body.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        av.body.setLineSpacing(0f, 1.44f);
        av.body.setTextIsSelectable(true);
        if (live) {
            av.body.setText("...");
            av.body.setTextColor(cInkMuted);
        } else {
            av.body.setText(MarkdownFormatter.format(msg.text, cCodeBg, cInkMuted));
            av.body.setTextColor(cInk);
        }
        wrap.addView(av.body, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Subtle footer (speed + copy)
        av.footer = new LinearLayout(this);
        av.footer.setOrientation(LinearLayout.HORIZONTAL);
        av.footer.setGravity(Gravity.CENTER_VERTICAL);
        av.footer.setPadding(0, dp(8), 0, 0);
        av.footer.setVisibility(View.GONE);

        av.meta = new TextView(this);
        av.meta.setTextColor(cInkMuted);
        av.meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        av.footer.addView(av.meta, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        av.copyBtn = new TextView(this);
        av.copyBtn.setText("Copy");
        av.copyBtn.setTextColor(cInkMuted);
        av.copyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        av.copyBtn.setPadding(dp(8), dp(2), dp(2), dp(2));
        av.footer.addView(av.copyBtn);

        wrap.addView(av.footer, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        if (!live && msg.text != null && !msg.text.isEmpty()) {
            bindAssistantFooter(av, msg);
        }

        chatContainer.addView(wrap, wrapLp);
        return av;
    }

    private void bindAssistantFooter(AssistantViews av, SessionStore.Message msg) {
        if (msg.text == null || msg.text.isEmpty()) {
            av.footer.setVisibility(View.GONE);
            return;
        }
        av.footer.setVisibility(View.VISIBLE);
        if (msg.tokS > 0.05) {
            if (msg.loopTAvg > 1.01) {
                av.meta.setText(String.format(Locale.US, "%.1f tok/s · %.1fx", msg.tokS, msg.loopTAvg));
            } else {
                av.meta.setText(String.format(Locale.US, "%.1f tok/s", msg.tokS));
            }
        } else if (msg.loopTAvg > 1.01) {
            av.meta.setText(String.format(Locale.US, "%.1fx", msg.loopTAvg));
        } else {
            av.meta.setText("");
        }
        av.copyBtn.setText("Copy");
        av.copyBtn.setOnClickListener(v -> {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("Hexa", msg.text));
                av.copyBtn.setText("Copied");
                main.postDelayed(() -> av.copyBtn.setText("Copy"), 1500);
            }
        });
    }

    private boolean isNearBottom() {
        if (scrollView.getChildCount() == 0) return true;
        int bottom = scrollView.getChildAt(0).getBottom();
        int diff = bottom - (scrollView.getScrollY() + scrollView.getHeight());
        return diff < dp(120);
    }

    private void scrollToBottom() {
        scrollView.post(() -> scrollView.fullScroll(View.FOCUS_DOWN));
    }

    // ---------------- Settings Bottom Sheet ----------------

    private void openSettingsSheet() {
        Dialog dialog = new Dialog(this, R.style.Theme_Hexa_Sheet);
        Window dw = dialog.getWindow();
        if (dw != null) {
            dw.setGravity(Gravity.BOTTOM);
            dw.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
            dw.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        }

        LinearLayout sheet = new LinearLayout(this);
        sheet.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(cBg);
        float r = dp(22);
        bg.setCornerRadii(new float[]{r, r, r, r, 0, 0, 0, 0});
        bg.setStroke(1, cBorder);
        sheet.setBackground(bg);
        sheet.setPadding(dp(22), dp(12), dp(22), Math.max(dp(24), navBottomInsetPx + dp(16)));

        // Grab handle
        View handle = new View(this);
        handle.setBackground(roundedRect(cBorder, 2, 0, 0));
        LinearLayout.LayoutParams hLp = new LinearLayout.LayoutParams(dp(36), dp(4));
        hLp.gravity = Gravity.CENTER_HORIZONTAL;
        hLp.bottomMargin = dp(16);
        sheet.addView(handle, hLp);

        // Title
        TextView title = new TextView(this);
        title.setText("Settings");
        title.setTextColor(cInk);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        title.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        LinearLayout.LayoutParams tLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tLp.bottomMargin = dp(16);
        sheet.addView(title, tLp);

        ScrollView sheetScroll = new ScrollView(this);
        sheetScroll.setVerticalScrollBarEnabled(false);
        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        sheetScroll.addView(body, new ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        sheet.addView(sheetScroll, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // 1. Dense precision (4-bit / 8-bit)
        body.addView(makeSheetLabel("Precision"));
        LinearLayout modeRow = makeSegmentedContainer();
        TextView btn4 = makeSegmentButton("4-bit");
        TextView btn8 = makeSegmentButton("8-bit");
        modeRow.addView(btn4, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        modeRow.addView(btn8, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        body.addView(modeRow, bottomMarginLp(dp(16)));

        Runnable paintMode = () -> {
            boolean is8 = "8bit".equals(lastStatus.mode);
            styleSegment(btn4, !is8);
            styleSegment(btn8, is8);
        };
        paintMode.run();

        // 2. Thinking switch
        LinearLayout thinkRow = new LinearLayout(this);
        thinkRow.setOrientation(LinearLayout.HORIZONTAL);
        thinkRow.setGravity(Gravity.CENTER_VERTICAL);
        TextView thinkLbl = new TextView(this);
        thinkLbl.setText("Thinking");
        thinkLbl.setTextColor(cInk);
        thinkLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        thinkRow.addView(thinkLbl, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        Switch thinkSw = new Switch(this);
        thinkSw.setChecked(prefThink);
        thinkSw.setOnCheckedChangeListener((b, checked) -> {
            prefThink = checked;
            savePrefs();
        });
        thinkRow.addView(thinkSw);
        body.addView(thinkRow, bottomMarginLp(dp(12)));

        // 2b. MTP speculative decoding switch
        LinearLayout mtpRow = new LinearLayout(this);
        mtpRow.setOrientation(LinearLayout.HORIZONTAL);
        mtpRow.setGravity(Gravity.CENTER_VERTICAL);
        TextView mtpLbl = new TextView(this);
        mtpLbl.setText("MTP acceleration");
        mtpLbl.setTextColor(cInk);
        mtpLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        mtpRow.addView(mtpLbl, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        Switch mtpSw = new Switch(this);
        mtpSw.setChecked(lastStatus.mtp);
        mtpRow.addView(mtpSw);
        body.addView(mtpRow, bottomMarginLp(dp(16)));

        // 2c. Looped sidecar selector (visible when qwen4_loop.bin is present)
        LinearLayout loopBlock = new LinearLayout(this);
        loopBlock.setOrientation(LinearLayout.VERTICAL);
        loopBlock.addView(makeSheetLabel("Loop"));
        LinearLayout loopRow = makeSegmentedContainer();
        TextView btnLoopOff  = makeSegmentButton("Off");
        TextView btnLoopAuto = makeSegmentButton("Auto");
        TextView btnLoopT3   = makeSegmentButton("3x");
        loopRow.addView(btnLoopOff,  new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        loopRow.addView(btnLoopAuto, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        loopRow.addView(btnLoopT3,   new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        loopBlock.addView(loopRow, bottomMarginLp(dp(16)));
        body.addView(loopBlock);

        // 3. Sampling style (temp)
        body.addView(makeSheetLabel("Sampling"));
        LinearLayout tempRow = makeSegmentedContainer();
        TextView tExact = makeSegmentButton("Precise");
        TextView tBal   = makeSegmentButton("Balanced");
        TextView tFree  = makeSegmentButton("Creative");
        tempRow.addView(tExact, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        tempRow.addView(tBal,   new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        tempRow.addView(tFree,  new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        body.addView(tempRow, bottomMarginLp(dp(18)));

        Runnable paintTemp = () -> {
            styleSegment(tExact, prefTemp < 0.20f);
            styleSegment(tBal,   prefTemp >= 0.20f && prefTemp <= 0.72f);
            styleSegment(tFree,  prefTemp > 0.72f);
        };
        paintTemp.run();
        tExact.setOnClickListener(v -> { prefTemp = 0.0f;  savePrefs(); paintTemp.run(); });
        tBal.setOnClickListener(v   -> { prefTemp = 0.60f; savePrefs(); paintTemp.run(); });
        tFree.setOnClickListener(v  -> { prefTemp = 0.85f; savePrefs(); paintTemp.run(); });

        // 3a. Tools (Web, Files, Shizuku)
        body.addView(makeSheetLabel("Tools"));
        body.addView(makeSimpleSwitchRow("Web access", null, prefWeb, checked -> {
            prefWeb = checked;
            savePrefs();
        }), bottomMarginLp(dp(10)));
        body.addView(makeSimpleSwitchRow("Files", null, prefFiles, checked -> {
            prefFiles = checked;
            savePrefs();
        }), bottomMarginLp(dp(10)));

        LinearLayout shizRow = new LinearLayout(this);
        shizRow.setOrientation(LinearLayout.HORIZONTAL);
        shizRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout shizLeft = new LinearLayout(this);
        shizLeft.setOrientation(LinearLayout.VERTICAL);
        TextView shizLbl = new TextView(this);
        shizLbl.setText("Shizuku / Shell");
        shizLbl.setTextColor(cInk);
        shizLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        shizLeft.addView(shizLbl);
        TextView shizSub = new TextView(this);
        shizSub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        shizLeft.addView(shizSub);
        shizRow.addView(shizLeft, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView shizPermBtn = new TextView(this);
        shizPermBtn.setText("Authorize");
        shizPermBtn.setTextColor(cAccent);
        shizPermBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        shizPermBtn.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        shizPermBtn.setPadding(dp(10), dp(6), dp(10), dp(6));
        shizPermBtn.setOnClickListener(v -> ShizukuBridge.requestPermission());
        shizRow.addView(shizPermBtn);

        Switch shizSw = new Switch(this);
        shizSw.setChecked(prefShell);
        shizSw.setOnCheckedChangeListener((b, checked) -> {
            prefShell = checked;
            savePrefs();
            if (checked && ShizukuBridge.isBinderAlive() && !ShizukuBridge.isPermissionGranted()) {
                ShizukuBridge.requestPermission();
            }
        });
        shizRow.addView(shizSw);
        body.addView(shizRow, bottomMarginLp(dp(16)));

        Runnable paintShizuku = () -> main.post(() -> {
            boolean alive = ShizukuBridge.isBinderAlive();
            boolean granted = alive && ShizukuBridge.isPermissionGranted();
            shizSub.setText(ShizukuBridge.statusLabel());
            shizSub.setTextColor(granted ? cAccent : cInkMuted);
            shizPermBtn.setVisibility(alive && !granted ? View.VISIBLE : View.GONE);
        });
        paintShizuku.run();
        ShizukuBridge.addListener(paintShizuku);
        dialog.setOnDismissListener(d -> ShizukuBridge.removeListener(paintShizuku));

        // 3b. Instructions & Skills row
        LinearLayout wsRow = new LinearLayout(this);
        wsRow.setOrientation(LinearLayout.HORIZONTAL);
        wsRow.setGravity(Gravity.CENTER_VERTICAL);
        wsRow.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        wsRow.setPadding(dp(14), dp(12), dp(14), dp(12));

        TextView wsLbl = new TextView(this);
        wsLbl.setText("Instructions & Skills");
        wsLbl.setTextColor(cInk);
        wsLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        wsLbl.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        wsRow.addView(wsLbl, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        int activeInstr = workspace.countActiveInstructions();
        TextView wsCount = new TextView(this);
        wsCount.setText(activeInstr > 0 ? (activeInstr + " active  ›") : "›");
        wsCount.setTextColor(activeInstr > 0 ? cAccent : cInkMuted);
        wsCount.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        wsRow.addView(wsCount);

        wsRow.setOnClickListener(v -> {
            dialog.dismiss();
            workspaceSheet.show();
        });
        body.addView(wsRow, bottomMarginLp(dp(16)));

        // Hairline
        View div = new View(this);
        div.setBackgroundColor(cBorder);
        body.addView(div, bottomMarginLp(dp(14), 1));

        // 4. Live measured system line
        TextView infoTv = new TextView(this);
        infoTv.setTextColor(cInkMuted);
        infoTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        body.addView(infoTv, bottomMarginLp(dp(14)));

        // 5. Unload RAM button
        TextView unloadBtn = new TextView(this);
        unloadBtn.setText("Unload model");
        unloadBtn.setGravity(Gravity.CENTER);
        unloadBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        unloadBtn.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        unloadBtn.setTextColor(cInk);
        unloadBtn.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        unloadBtn.setPadding(dp(14), dp(12), dp(14), dp(12));
        body.addView(unloadBtn, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        int maxSheetScrollH = Math.round(getResources().getDisplayMetrics().heightPixels * 0.74f);
        sheetScroll.post(() -> {
            if (sheetScroll.getHeight() > maxSheetScrollH) {
                ViewGroup.LayoutParams lp = sheetScroll.getLayoutParams();
                lp.height = maxSheetScrollH;
                sheetScroll.setLayoutParams(lp);
            }
        });

        Runnable paintInfo = () -> {
            paintMode.run();
            loopBlock.setVisibility(lastStatus.loopAvailable ? View.VISIBLE : View.GONE);
            if (lastStatus.loopAvailable) {
                String activeLm = lastStatus.reachable ? lastStatus.loopMode : prefLoopMode;
                boolean lmAuto = "auto".equals(activeLm);
                boolean lmT3   = "t3".equals(activeLm);
                styleSegment(btnLoopOff,  !lmAuto && !lmT3);
                styleSegment(btnLoopAuto, lmAuto);
                styleSegment(btnLoopT3,   lmT3);
                boolean loopEn = lastStatus.reachable && !generating;
                float loopAlpha = loopEn ? 1.0f : 0.45f;
                btnLoopOff.setEnabled(loopEn);  btnLoopOff.setAlpha(loopAlpha);
                btnLoopAuto.setEnabled(loopEn); btnLoopAuto.setAlpha(loopAlpha);
                btnLoopT3.setEnabled(loopEn);   btnLoopT3.setAlpha(loopAlpha);
            }
            mtpSw.setOnCheckedChangeListener(null);
            mtpSw.setChecked(lastStatus.mtp);
            mtpSw.setEnabled(lastStatus.reachable && !generating);
            mtpSw.setOnCheckedChangeListener((b, checked) -> {
                if (generating || !lastStatus.reachable) return;
                ioExec.execute(() -> {
                    client.postSimple("/v1/mtp", "{\"enabled\":" + checked + "}");
                    refreshStatus(null);
                });
            });
            if (!lastStatus.reachable) {
                infoTv.setText("Status: Offline");
                unloadBtn.setEnabled(false);
                unloadBtn.setAlpha(0.4f);
            } else if (lastStatus.loaded) {
                String hw = (lastStatus.npuReady ? "Hexagon NPU" : "CPU")
                    + (lastStatus.visionReady ? " · Vision" : "");
                String qsa = lastStatus.qsaActive ? " (QSA)" : "";
                infoTv.setText(String.format(Locale.US,
                    "%s · Context: %d / %d%s · Free RAM: %d MB",
                    hw, lastStatus.pos, lastStatus.maxSeq, qsa, lastStatus.memAvailMb));
                unloadBtn.setEnabled(!generating);
                unloadBtn.setAlpha(generating ? 0.4f : 1f);
            } else {
                String vis = lastStatus.visionReady ? " · Vision" : "";
                infoTv.setText(String.format(Locale.US,
                    "Standby%s · Free RAM: %d MB", vis, lastStatus.memAvailMb));
                unloadBtn.setEnabled(false);
                unloadBtn.setAlpha(0.4f);
            }
        };
        paintInfo.run();

        View.OnClickListener switchMode = v -> {
            if (generating || !lastStatus.reachable) return;
            String m = (v == btn8) ? "8bit" : "4bit";
            ioExec.execute(() -> {
                client.postSimple("/v1/mode", "{\"mode\":\"" + m + "\"}");
                refreshStatus(paintInfo);
            });
        };
        btn4.setOnClickListener(switchMode);
        btn8.setOnClickListener(switchMode);

        View.OnClickListener switchLoop = v -> {
            if (generating || !lastStatus.reachable) return;
            String lm = (v == btnLoopT3) ? "t3" : ((v == btnLoopAuto) ? "auto" : "off");
            prefLoopMode = lm;
            savePrefs();
            ioExec.execute(() -> {
                client.postSimple("/v1/loop", "{\"mode\":\"" + lm + "\"}");
                refreshStatus(paintInfo);
            });
        };
        btnLoopOff.setOnClickListener(switchLoop);
        btnLoopAuto.setOnClickListener(switchLoop);
        btnLoopT3.setOnClickListener(switchLoop);

        unloadBtn.setOnClickListener(v -> {
            if (generating) return;
            unloadBtn.setEnabled(false);
            ioExec.execute(() -> {
                client.postSimple("/v1/unload", "{}");
                refreshStatus(paintInfo);
            });
        });

        refreshStatus(paintInfo);

        dialog.setContentView(sheet);
        dialog.show();
    }

    private LinearLayout makeSimpleSwitchRow(String label, String sub, boolean checked,
                                             java.util.function.Consumer<Boolean> onChange) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);

        LinearLayout left = new LinearLayout(this);
        left.setOrientation(LinearLayout.VERTICAL);
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(cInk);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        left.addView(tv);
        if (sub != null && !sub.isEmpty()) {
            TextView stv = new TextView(this);
            stv.setText(sub);
            stv.setTextColor(cInkMuted);
            stv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
            left.addView(stv);
        }
        row.addView(left, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        Switch sw = new Switch(this);
        sw.setChecked(checked);
        sw.setOnCheckedChangeListener((b, isChecked) -> onChange.accept(isChecked));
        row.addView(sw);
        return row;
    }

    private TextView makeSheetLabel(String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(cInkMuted);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(8);
        tv.setLayoutParams(lp);
        return tv;
    }

    private LinearLayout makeSegmentedContainer() {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setBackground(roundedRect(cSurface, 12, cBorder, 1));
        row.setPadding(dp(3), dp(3), dp(3), dp(3));
        return row;
    }

    private TextView makeSegmentButton(String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setGravity(Gravity.CENTER);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        tv.setPadding(dp(8), dp(9), dp(8), dp(9));
        return tv;
    }

    private void styleSegment(TextView tv, boolean active) {
        if (active) {
            tv.setBackground(roundedRect(cBg, 9, cBorder, 1));
            tv.setTextColor(cInk);
            tv.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        } else {
            tv.setBackground(null);
            tv.setTextColor(cInkMuted);
            tv.setTypeface(Typeface.DEFAULT);
        }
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
