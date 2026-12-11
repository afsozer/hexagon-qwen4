#!/usr/bin/env python3
"""
Build compact Planar 6-bit HVX MTP Draft Head (qwen4_mtp_head.bin) with a smart
EN + Code + Turkish 65,536-token shortlist (4x smaller & ~5x faster than full 248,320 vocab!).

Output binary format ("Q4MHEAD1", all tensors 128B aligned for zero-copy Hexagon rpcmem):
  Header (64 bytes):
    magic[8]    = "Q4MHEAD1"
    uint32_t v_short     (e.g. 65536)
    uint32_t in_dim      (2048)
    uint32_t w_off       (offset of Planar 6-bit W: v_short * 1536 B)
    uint32_t s_off       (offset of BF16 scales S:  v_short * 64 B)
    uint32_t b_off       (offset of BF16 biases B:  v_short * 64 B)
    uint32_t id_map_off  (offset of int32_t id_map[v_short]: maps shortlist idx -> true vocab ID)
    reserved[32]

NOTE: Verifier ALWAYS uses the full 248,320 lm_head, so speculative decoding remains
100% mathematically lossless for EVERY language and token in the full vocabulary!
"""
import json, math, os, re, struct, sys, time
from pathlib import Path
import numpy as np

REPO_ROOT  = Path(__file__).resolve().parent.parent
PACKED_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("QWEN4_PACKED_DIR", str(REPO_ROOT / "packed")))
TOK_PATH   = PACKED_DIR / "qwen4_tok.bin"
DENSE_PATH = PACKED_DIR / "qwen4_dense_q4.bin"
OUT_PATH   = PACKED_DIR / "qwen4_mtp_head.bin"

V_SHORT = 65536
IN_DIM  = 2048

# Representative Turkish text sample to train an accurate character-trigram Turkish likelihood model
# (generic Turkish grammar, daily prose, tech, and legal terminology — zero personal data).
TR_CORPUS = """
turkiye cumhuriyeti anayasasi turk borclar kanunu turk ceza kanunu turk medeni kanunu
hukuk muhakemeleri kanunu icra ve iflas kanunu is kanunu ticaret kanunu idari yargilama
kira sozlesmesinin feshi sartlari kiraya veren kiraci konut ve catili isyeri kiralarinda
belirli sureli belirsiz sureli bildirim ihtar tahliye taahhutnamesi hakli sebep onemli sebep
gecerli bir sebep bulunmasi gerekir makul surede yazili bildirimle yapilmasi gerekir
taraflardan biri sozlesmeyi tek tarafli olarak sona erdirebilir mahkeme karari yargitay
bolge adliye mahkemesi istinaf temyiz dilekce dava acma suresi zamanaasimi hak dusurucu
tazminat maddi manevi zarar kusur sorumluluk borc alacak faiz temerrut sozlesme hukumleri
kanun maddesi fikra bent kapsaminda uyarinca gore olarak icin ile veya ancak fakat cunku
ancak bununla birlikte dolayisiyla ozellikle genellikle ayrica ornegin sonucta kisaca
yapilmasi edilmesi olmasi bulunmasi verilmesi alinmasi gorulmesi bilinmesi istenmesi
yapilir edilir olur bulunur verilir alinir gorulur bilinir istenir gerekir saglar olusturur
hakkinda uzerinde arasinda icinde disinda karsisinda yaninda altinda ustunde oncesinde
sonrasinda tarafindan nedeniyle sebebiyle vasitasiyla araciliyla birlikte beraber
insan toplum devlet millet hukuk adalet ozgurluk esitlik guvenlik saglik egitim ekonomi
bilim teknoloji yazilim donanim bilgisayar telefon internet uygulama sistem veri model
islemci bellek hiz performans kalite cozum sorun yontem arac surec adim sonuc analiz
bir iki uc dort bes alti yedi sekiz dokuz on yirmi otuz kirk elli yuz bin milyon milyar
ocak subat mart nisan mayis haziran temmuz agustos eylul ekim kasim aralik
pazartesi sali carsamba persembe cuma cumartesi pazar bugun yarin dun simdi sonra once
ben sen o biz siz onlar benim senin onun bizim sizin onlarin bana sana ona bize size
bu su o bunlar sunlar onlar burada surada orada boyle soyle oyle nasil neden nicin kim ne
cok daha en pek az fazla butun tum her hicbiri bazilari bircok birkac diger baska ayni
farkli yeni eski buyuk kucuk uzun kisa yuksek dusuk hizli yavas kolay zor iyi kotu dogru
yanlis acik kapali kesin belirsiz genel ozel temel ana baslica onemli gerekli zorunlu
mumkun imkansiz uygun elverisli yeterli yetersiz eksik tam yarim kisim bolum baslik madde
kitap makale rapor belge kayit dosya klasor sayfa satir kelime cumle metin yazi konusma
merhaba tesekkur ederim rica ederim lutfen yardimci olabilirim tabii elbette kesinlikle
maalesef uzgunum anliyorum biliyorum dusunuyorum saniyorum istiyorum bekliyorum bakiyorum
calisiyor calismiyor basladi bitti devam ediyor hazirlandi gonderildi yuklendi indirildi
"""

def load_vocab(tok_path: Path):
    data = tok_path.read_bytes()
    magic, max_id, n_toks = struct.unpack("<8sII", data[:16])
    assert magic == b"Q4TOK001"
    off = 16
    toks = {}
    for _ in range(n_toks):
        tid, ln = struct.unpack("<IH", data[off:off+6])
        off += 6
        toks[tid] = data[off:off+ln]
        off += ln
    return toks

def build_tr_scorer():
    from collections import Counter
    bi = Counter()
    tri = Counter()
    words = TR_CORPUS.lower().split()
    for w in words:
        pw = "^" + w + "$"
        for i in range(len(pw) - 1):
            bi[pw[i:i+2]] += 1
        for i in range(len(pw) - 2):
            tri[pw[i:i+3]] += 1
    tot_bi = sum(bi.values()) + 26 * 26
    tot_tri = sum(tri.values()) + 26 * 26 * 26
    tr_suffixes = (
        "lar", "ler", "lik", "luk", "mak", "mek", "yor", "sin", "dir", "tir", "dur", "tur",
        "den", "dan", "ten", "tan", "ini", "ina", "unu", "una", "eri", "ari", "esi", "asi",
        "mis", "mus", "bil", "bul", "ver", "gel", "yap", "ger", "seb", "sah", "gen", "kan",
        "mah", "huk", "mad", "dav", "kir", "fes", "kar", "siz", "suz", "sal", "sel", "cil",
        "ici", "ucu", "ici", "dak", "dek", "tak", "tek", "lik", "luk", "nin", "nun", "yin",
        "yun", "mas", "mes", "yan", "yen", "rak", "rek", "ken", "cas", "ces", "tir", "dir",
    )

    def score(s: str) -> float:
        sl = s.lstrip(" ").lower()
        if not sl:
            return -1e9
        if any(c in "qwx" for c in sl):
            return -50.0
        # Penalize camelCase / weird digits
        if not re.fullmatch(r"[a-z]+", sl):
            return -30.0
        # Character trigram + bigram log-likelihood
        pw = ("^" if s.startswith(" ") else "") + sl
        sc = 0.0
        n = 0
        for i in range(len(pw) - 1):
            sc += math.log((bi.get(pw[i:i+2], 0) + 0.25) / tot_bi)
            n += 1
        for i in range(len(pw) - 2):
            sc += 1.5 * math.log((tri.get(pw[i:i+3], 0) + 0.1) / tot_tri)
            n += 1.5
        avg = sc / max(n, 1)
        # Bonus for Turkish vowel harmony / common Turkish suffixes / short-medium length
        if any(sl.endswith(sf) or sl.startswith(sf) for sf in tr_suffixes):
            avg += 1.4
        if len(sl) <= 7:
            avg += 0.5
        # Penalize common non-Turkish English/French/German clusters
        for bad in ("th", "sh", "ch", "wh", "ph", "gh", "ck", "qu", "sch", "tz", "eau", "ion", "ght", "ough", "tion"):
            if bad in sl:
                avg -= 2.5
        return avg

    return score

def select_shortlist(toks: dict, v_short: int):
    tr_diac = set("çğıöşüÇĞİÖŞÜâîûÂÎÛ")
    picked = set()

    # 1. All special tokens (>= 248000)
    for tid in toks:
        if tid >= 248000:
            picked.add(tid)

    # 2. All Turkish-diacritic tokens across the entire 248K vocab!
    for tid, b in toks.items():
        if tid >= 248000:
            continue
        try:
            s = b.decode("utf-8")
        except Exception:
            continue
        if any(c in tr_diac for c in s) and all(ord(c) < 128 or c in tr_diac or c in " \n\t.,;:!?-–—'\"()[]{}’‘“”•…" for c in s):
            picked.add(tid)

    # 3. Top 44,000 ASCII/code/English tokens by lowest BPE merge rank
    ascii_sorted = [tid for tid in sorted(toks) if tid < 248000 and all(x < 128 for x in toks[tid])]
    for tid in ascii_sorted[:44000]:
        picked.add(tid)

    # 4. All short ASCII punctuation / markdown tokens (e.g. ':**', '---', '##', '...') in 44K..248K
    for tid in ascii_sorted[44000:]:
        s = toks[tid].decode("ascii")
        if len(s) <= 6 and not any(c.isalpha() for c in s):
            picked.add(tid)

    # 5. Fill remaining slots up to v_short with highest Turkish-scored ASCII tokens from 44K..248K!
    scorer = build_tr_scorer()
    rem_cands = []
    for tid in ascii_sorted[44000:]:
        if tid in picked:
            continue
        s = toks[tid].decode("ascii")
        # Combine Turkish linguistic score + mild rank prior (lower IDs are more frequent in BPE)
        rank_bonus = -0.35 * math.log((tid - 43000) / 10000.0 + 1.0)
        rem_cands.append((scorer(s) + rank_bonus, tid))
    rem_cands.sort(reverse=True)
    need = v_short - len(picked)
    for _, tid in rem_cands[:need]:
        picked.add(tid)

    # Sort final IDs ascending for clean memory locality & cache-friendly lookups
    id_list = sorted(picked)[:v_short]
    assert len(id_list) == v_short, f"Got {len(id_list)} != {v_short}"
    return id_list

def repack_q6_rows_planar(w_raw: np.ndarray) -> np.ndarray:
    """
    Exact vectorization of repack_q6_to_planar() from src/qwen4_engine.c:
    Input:  w_raw shape [V, 384] uint32 (384 uint32s = 1536 bytes/row = 4 chunks x 32 quads x 3 uint32s)
    Output: shape [V, 4, 3, 32] uint32 -> [V, 1536] uint8 (exact HVX Planar 6-bit layout!)
    """
    V = w_raw.shape[0]
    # Reshape [V, 4 chunks, 32 quads, 3 words] -> transpose to [V, 4 chunks, 3 words, 32 quads]
    planar = np.ascontiguousarray(w_raw.reshape(V, 4, 32, 3).transpose(0, 1, 3, 2))
    return planar.view(np.uint8).reshape(V, 1536)

def main():
    t0 = time.time()
    toks = load_vocab(TOK_PATH)
    id_list = select_shortlist(toks, V_SHORT)
    id_set = set(id_list)

    # Verify coverage on our live Turkish + EN benchmarks!
    tr_test1 = [2,173695,462,3001,3001,26030,710,8565,222966,155666,8561,62267,426,4148,72,271,550,220,16,13,29564,15244,426,31987,6996,318,30140,42,295,13,220,18,16,21,59451,5946,271,332,94544,12227,184860,258,318,14228,216224,8,281,4148,72,32070,195994,205964,13400,64700,198,12,2972,9219,3031,261,719,14804,234542,332,161029,73327,206549,318,30140,42,295,13,220,18,16,21,14,16,553,198,12,426,4148,258,2972,46945,355,57723,88501,75437,50420,68794,59299,273,332,167599,73327,206549,13,198]
    tr_test2 = [2,173695,462,3001,3001,26030,710,8565,222966,155666,8561,62267,426,4148,72,271,550,220,16,13,29564,15244,426,31987,6996,318,51,299,9688,8739,443,13729,45215,8,271,13962,264,8,74898,1388,258,23483,73327,198,12,7580,396,719,161354,719,191180,240348,191940,26111,161354,292,69328,223340,11,202950,1435,174564,184505,2972,21,18328,204250,13729,68794,59299,442,161029,19686,71809,332,259,9619,396,442,240348,2573,69310,3789,10689,56260,4292,64,2627,261,13,271,13962,292,8,43014,59299,318,46186,81723,8]
    en_test  = [11751,13,561,6511,314,9564,369,19241,13,561,6511,314,14898,369,21047,13,561,6511,314,17163,369,23327,13,561,6511,314,32208,369,77916,13,561,6511,314,23655,369,44299,13,561,6511,314]
    h1 = sum(1 for t in tr_test1 if t in id_set)
    h2 = sum(1 for t in tr_test2 if t in id_set)
    he = sum(1 for t in en_test  if t in id_set)
    m1 = [f"{t}({toks[t].decode('utf-8','replace')!r})" for t in tr_test1 if t not in id_set]
    m2 = [f"{t}({toks[t].decode('utf-8','replace')!r})" for t in tr_test2 if t not in id_set]
    print(f"[Shortlist V={V_SHORT}] EN={he}/{len(en_test)} | TR1={h1}/{len(tr_test1)} (miss={m1}) | TR2={h2}/{len(tr_test2)} (miss={m2})")

    # Read lm_head.{weight, scales, biases} from qwen4_dense_q4.bin
    with open(DENSE_PATH, "rb") as f:
        magic = f.read(8)
        assert magic == b"Q4DENSE1"
        hlen = struct.unpack("<Q", f.read(8))[0]
        ents = {e["name"]: e for e in json.loads(f.read(hlen))}

        ew = ents["language_model.lm_head.weight"]
        es = ents["language_model.lm_head.scales"]
        eb = ents["language_model.lm_head.biases"]

        f.seek(ew["offset"])
        w_all = np.frombuffer(f.read(ew["size"]), dtype=np.uint32).reshape(248320, 384)
        f.seek(es["offset"])
        s_all = np.frombuffer(f.read(es["size"]), dtype=np.uint16).reshape(248320, 32)
        f.seek(eb["offset"])
        b_all = np.frombuffer(f.read(eb["size"]), dtype=np.uint16).reshape(248320, 32)

    idx = np.array(id_list, dtype=np.int32)
    w_sub = repack_q6_rows_planar(w_all[idx])  # [V_SHORT, 1536] uint8 Planar HVX!
    s_sub = np.ascontiguousarray(s_all[idx])   # [V_SHORT, 32] uint16
    b_sub = np.ascontiguousarray(b_all[idx])   # [V_SHORT, 32] uint16

    def align128(x): return (x + 127) & ~127
    w_off      = 128
    s_off      = align128(w_off + w_sub.nbytes)
    b_off      = align128(s_off + s_sub.nbytes)
    id_map_off = align128(b_off + b_sub.nbytes)
    total_sz   = align128(id_map_off + idx.nbytes)

    hdr = struct.pack("<8sIIIIII32s", b"Q4MHEAD1", V_SHORT, IN_DIM, w_off, s_off, b_off, id_map_off, b"\x00" * 32)
    assert len(hdr) == 64

    with open(OUT_PATH, "wb") as f:
        f.write(hdr)
        f.write(b"\x00" * (w_off - len(hdr)))
        f.write(w_sub.tobytes())
        f.write(b"\x00" * (s_off - (w_off + w_sub.nbytes)))
        f.write(s_sub.tobytes())
        f.write(b"\x00" * (b_off - (s_off + s_sub.nbytes)))
        f.write(b_sub.tobytes())
        f.write(b"\x00" * (id_map_off - (b_off + b_sub.nbytes)))
        f.write(idx.tobytes())
        f.write(b"\x00" * (total_sz - (id_map_off + idx.nbytes)))

    print(f"[Packed] {OUT_PATH} ({OUT_PATH.stat().st_size / (1024*1024):.2f} MB) in {time.time()-t0:.2f}s "
          f"| w_off={w_off} s_off={s_off} b_off={b_off} id_map_off={id_map_off}")

if __name__ == "__main__":
    main()
