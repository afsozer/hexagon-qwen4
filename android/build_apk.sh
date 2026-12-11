#!/bin/zsh
# Compiles standalone Hexa Android APK with embedded Hexagon v79 NPU engine:
#   - lib/arm64-v8a/libhexa_engine.so (JNI server + Oryon i8mm/bf16 + QSA + MTP + f2fs checkpoints)
#   - assets/libqwen4_skel.so         (Hexagon v79 HVX 128B Unsigned PD DSP skeleton)
# Zero Gradle overhead; builds a signed standalone APK embedding the C/NPU engine.
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
PROJ="$(cd "$ROOT/.." && pwd)"
OUT="$ROOT/build"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
BT="${ANDROID_BUILD_TOOLS:-$(ls -d "$SDK/build-tools"/* 2>/dev/null | sort -V | tail -n1)}"
ANDROID_JAR="${ANDROID_JAR:-$(ls -d "$SDK/platforms"/android-* 2>/dev/null | sort -V | tail -n1)/android.jar}"
if [ -z "${NDK_CLANG:-}" ]; then
  if [ -n "${ANDROID_NDK_HOME:-}" ]; then
    NDK_CLANG="$(find "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" -name 'aarch64-linux-android35-clang' 2>/dev/null | head -n1)"
  else
    NDK_CLANG="$(find /opt/homebrew/share/android-commandlinetools/ndk "$SDK/ndk" -name 'aarch64-linux-android35-clang' 2>/dev/null | sort -V | tail -n1)"
  fi
fi
JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@21}"
[ -d "$JAVA_HOME/bin" ] && export PATH="$JAVA_HOME/bin:$PATH"

rm -rf "$OUT"
mkdir -p "$OUT/res_flat" "$OUT/gen" "$OUT/classes" "$OUT/dex" "$OUT/pkg/lib/arm64-v8a" "$OUT/pkg/assets"

# 0. Compile JNI native engine shared library + stage Hexagon v79 DSP skeleton
"$NDK_CLANG" -O3 -march=armv8.4-a+fp16+i8mm+dotprod+bf16 -shared -fPIC -DHEXA_JNI_LIB \
  -Wall -Wextra -o "$OUT/pkg/lib/arm64-v8a/libhexa_engine.so" \
  "$PROJ/src/qwen4_engine.c" -lm -ldl -llog
cp "$PROJ/build/libqwen4_skel.so" "$OUT/pkg/assets/libqwen4_skel.so"

# 1. Compile resources with aapt2
"$BT/aapt2" compile --dir "$ROOT/res" -o "$OUT/res_flat/res.zip"

# 2. Link resources + manifest -> R.java + base APK
"$BT/aapt2" link \
  -I "$ANDROID_JAR" \
  --manifest "$ROOT/AndroidManifest.xml" \
  --java "$OUT/gen" \
  -o "$OUT/base.apk" \
  "$OUT/res_flat/res.zip"

# 3. Compile Java sources (target Java 17 bytecode supported by d8)
JAVA_FILES=("$OUT/gen/org/hexagonqwen4/hexa/R.java" ${(f)"$(find "$ROOT/src" -name '*.java' | sort)"})
javac --release 17 \
  -classpath "$ANDROID_JAR" \
  -d "$OUT/classes" \
  "${JAVA_FILES[@]}"

# 4. Dex classes with d8
CLASS_FILES=(${(f)"$(find "$OUT/classes" -name '*.class' | sort)"})
"$BT/d8" --min-api 31 --lib "$ANDROID_JAR" --output "$OUT/dex" \
  "${CLASS_FILES[@]}"

# 5. Package classes.dex + uncompressed native .so + DSP skeleton into APK
cp "$OUT/base.apk" "$OUT/unaligned.apk"
(cd "$OUT/dex" && zip -q -u "$OUT/unaligned.apk" classes.dex)
(cd "$OUT/pkg" && zip -q -0 -u "$OUT/unaligned.apk" lib/arm64-v8a/libhexa_engine.so assets/libqwen4_skel.so)

# 6. Page-align APK (-p for 4KB/16KB native .so alignment on Android 15/16)
"$BT/zipalign" -p -f 4 "$OUT/unaligned.apk" "$OUT/aligned.apk"

# 7. Create persistent debug keystore if needed, then sign
KS="$ROOT/debug.keystore"
if [ ! -f "$KS" ]; then
  keytool -genkeypair -v -keystore "$KS" -storepass android -alias hexa \
    -keypass android -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=Hexa, O=HexagonQwen4, C=US" >/dev/null 2>&1
fi

"$BT/apksigner" sign \
  --ks "$KS" --ks-pass pass:android --key-pass pass:android --ks-key-alias hexa \
  --out "$OUT/Hexa.apk" \
  "$OUT/aligned.apk"

"$BT/apksigner" verify "$OUT/Hexa.apk"
ls -lh "$OUT/Hexa.apk" "$OUT/pkg/lib/arm64-v8a/libhexa_engine.so" "$OUT/pkg/assets/libqwen4_skel.so"
