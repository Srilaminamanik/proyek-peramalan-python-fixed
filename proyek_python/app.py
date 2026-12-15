
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import loader
from model import DEFAULTS, FN, MN, SAMPLE, rule_text, run_model

st.set_page_config(page_title="Peramalan Bisnis dengan XGBoost", page_icon="📈", layout="wide")

# ---------- tampilan ----------
st.markdown("""
<style>
.hero{padding:26px 28px;border-radius:18px;color:#fff;margin-bottom:18px;
  background:linear-gradient(120deg,#0F6B6B,#1F4E79);box-shadow:0 8px 24px -12px rgba(0,0,0,.35)}
.hero .badge{display:inline-block;font-size:.72rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
  padding:4px 10px;border-radius:99px;background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.3);margin-bottom:10px}
.hero h1{color:#fff;margin:0 0 6px;font-size:2.1rem;padding:0}
.hero p{color:rgba(255,255,255,.88);margin:0;max-width:62ch}
.card{position:relative;border-radius:14px;padding:12px 14px 12px 18px;border:1px solid rgba(128,140,155,.35);
  background:rgba(128,140,155,.08);overflow:hidden;margin-bottom:10px}
.card::before{content:"";position:absolute;left:0;top:0;bottom:0;width:5px;background:linear-gradient(#0F6B6B,#1F4E79)}
.card.fc{background:rgba(242,169,59,.14);border-color:#E08A00}
.card.fc::before{background:linear-gradient(#F2A93B,#E0603A)}
.card .k{font-size:.7rem;font-weight:700;text-transform:uppercase;letter-spacing:.05em;opacity:.7}
.card .v{font-size:1.6rem;font-weight:700;margin:2px 0}
.card .s{font-size:.75rem;opacity:.7}
div.stButton>button,div.stDownloadButton>button{border-radius:10px;font-weight:600}
</style>
<div class="hero"><span class="badge">Forecasting • XGBoost • Python</span>
<h1>Peramalan bisnis dengan XGBoost</h1>
<p>Masukkan data bulanan, atur parameter model, dan lihat ramalan serta metrik akurasinya.</p></div>
""", unsafe_allow_html=True)


def nf(x, d=2):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pc(x):
    return nf(x * 100, 2) + "%"


def sg(x):
    return ("+" if x >= 0 else "−") + nf(abs(x))


# ---------- state ----------
ss = st.session_state
ss.setdefault("data_text", "\n".join(str(v) for v in SAMPLE))
ss.setdefault("sy_in", 2021)
ss.setdefault("sm_in", 1)
for k, v in DEFAULTS.items():
    ss.setdefault("p_" + k, v)

# ---------- sidebar ----------
with st.sidebar:
    st.header("1. Data bulanan")
    up = st.file_uploader("Unggah file Excel atau CSV", type=["xlsx", "xls", "csv"],
                          help="File diproses di server aplikasi ini saja.")
    if up is not None:
        sig = (up.name, up.size)
        if ss.get("up_sig") != sig:
            try:
                grids = loader.read_grids(up.name, up.getvalue())
                cands = {n: loader.candidates(g) for n, g in grids.items()}
                cands = {n: c for n, c in cands.items() if c}
                if not cands:
                    st.error("Tidak ditemukan deret angka minimal 12 bulan. Pastikan data berurutan dalam "
                             "satu baris atau satu kolom, atau tempel manual.")
                    ss.pop("cands", None)
                else:
                    ss["cands"], ss["up_sig"] = cands, sig
                    ss["sheet_sel"] = next((n for n, c in cands.items()
                                            if any("indeks total" in s["label"].lower() for s in c)),
                                           list(cands)[0])
                    ss.pop("series_sel", None)
                    ss["series_applied"] = None
            except Exception as e:
                st.error(f"File tidak bisa diproses ({e}). Coba simpan ulang sebagai .xlsx atau .csv.")
    elif ss.get("up_sig"):
        for k in ("up_sig", "cands", "series_sel", "sheet_sel", "series_applied"):
            ss.pop(k, None)

    if ss.get("cands"):
        cands = ss["cands"]
        sheet = st.selectbox("Sheet", list(cands), key="sheet_sel")
        lst = cands[sheet]
        labels = [f'{s["label"]} ({len(s["vals"])} nilai)' for s in lst]
        if "series_sel" not in ss or ss["series_sel"] not in labels:
            ss["series_sel"] = labels[loader.pick_default(lst)]
        sel = st.selectbox("Baris atau kolom data", labels, key="series_sel")
        s = lst[labels.index(sel)]
        if ss.get("series_applied") != (sheet, sel):
            ss["data_text"] = "\n".join(str(v) for v in s["vals"])
            if s["start"]:
                ss["sy_in"], ss["sm_in"] = s["start"][0], s["start"][1] + 1
                ss["file_msg"] = (f'Terbaca {len(s["vals"])} nilai dari “{s["label"]}”, '
                                                f'mulai {MN[s["start"][1]]} {s["start"][0]}.')
            else:
                ss["file_msg"] = (f'Terbaca {len(s["vals"])} nilai dari “{s["label"]}”. Bulan pertama tidak '
                                  "terbaca, periksa isian bulan data pertama.")
            ss["series_applied"] = (sheet, sel)
        st.caption(ss.get("file_msg", ""))

    c1, c2 = st.columns(2)
    sy = c1.number_input("Tahun awal", 1990, 2100, step=1, key="sy_in")
    sm = c2.selectbox("Bulan awal", list(range(1, 13)), format_func=lambda m: MN[m - 1], key="sm_in")
    st.caption("Tahun awal hanya mengatur label periode, tidak memengaruhi model. Bulan awal memengaruhi model karena menentukan pola musiman.")
    st.text_area("Nilai per bulan, berurutan", key="data_text", height=160,
                 help="Terisi otomatis dari file. Bisa juga ditempel manual, satu nilai per baris.")
    def _sample():
        ss["data_text"] = "\n".join(str(v) for v in SAMPLE)
        ss["sy_in"], ss["sm_in"] = 2021, 1
        for k in ("cands", "up_sig", "series_applied"):
            ss.pop(k, None)
    st.button("Muat data contoh", on_click=_sample)

    st.header("2. Parameter model")
    a, b = st.columns(2)
    a.number_input("Learning rate (η)", 0.01, 1.0, step=0.05, key="p_eta", help="Besar tiap koreksi")
    b.number_input("Lambda (λ)", 0.0, 50.0, step=0.5, key="p_lam", help="Peredam bobot daun")
    a.number_input("Gamma (γ)", 0.0, 100.0, step=0.5, key="p_gamma", help="Gain minimum untuk memecah")
    b.number_input("Min child weight", 1, 30, step=1, key="p_mcw", help="Data minimum per cabang")
    a.number_input("Jumlah ronde", 1, 300, step=1, key="p_rounds", help="Jumlah pohon")
    b.number_input("Kedalaman pohon", 1, 5, step=1, key="p_depth", help="1 = satu aturan per ronde")
    a.number_input("Data uji (bulan)", 0, 24, step=1, key="p_hold", help="0 = semua data untuk latih")
    b.number_input("Horizon (bulan)", 1, 36, step=1, key="p_h", help="Berapa bulan ke depan")

    def _reset():
        for k, v in DEFAULTS.items():
            ss["p_" + k] = v
    st.button("Kembalikan ke pengaturan Excel", on_click=_reset)

# ---------- hitung ----------
y = loader.parse_text(ss["data_text"])
st.caption(f"{len(y)} bulan data terbaca.")
if len(y) < 12:
    st.error("Data terlalu sedikit. Isi minimal 12 bulan nilai.")
    st.stop()

P = dict(eta=float(ss["p_eta"]), lam=float(ss["p_lam"]), gamma=float(ss["p_gamma"]), mcw=int(ss["p_mcw"]),
         rounds=int(ss["p_rounds"]), depth=int(ss["p_depth"]), hold=int(ss["p_hold"]), h=int(ss["p_h"]))
R = run_model(y, int(sy), int(sm) - 1, P)
mt, mv, fc, n = R.metrics_train, R.metrics_test, R.forecast, R.n

avg_f = sum(f["v"] for f in fc) / len(fc)
avg_l = sum(y[-12:]) / 12
chg = avg_f / avg_l - 1


def card(k, v, s, cls=""):
    return f'<div class="card {cls}"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'


cols = st.columns(7)
items = [
    ("MAPE data latih", pc(mt["mape"]), f'{mt["n"]} bulan', ""),
    ("MAPE data uji", pc(mv["mape"]) if mv else "–", f'{mv["n"]} bulan terakhir' if mv else "Atur data uji", ""),
    ("MAE", nf(mt["mae"]), "Uji: " + nf(mv["mae"]) if mv else "poin indeks, latih", ""),
    ("RMSE", nf(mt["rmse"]), "Uji: " + nf(mv["rmse"]) if mv else "poin indeks, latih", ""),
    ("R² perubahan", nf(mt["r2"], 3) if mt["r2"] == mt["r2"] else "–",
     "Uji: " + nf(mv["r2"], 3) if mv and mv["r2"] == mv["r2"] else "data latih", ""),
    ("Rata-rata ramalan", nf(avg_f), f'{P["h"]} bulan ke depan', "fc"),
    ("Vs 12 bulan terakhir", ("+" if chg >= 0 else "−") + pc(abs(chg)), "rata-rata aktual " + nf(avg_l), "fc"),
]
for c, it in zip(cols, items):
    c.markdown(card(*it), unsafe_allow_html=True)

# ---------- grafik ----------
st.subheader("Grafik indeks: aktual, model, dan ramalan")
lab = [R.label(i, short=True) for i in range(n + P["h"])]
fig = go.Figure()
fig.add_scatter(x=lab[:n], y=y, name="Aktual", line=dict(color="#4C9BE8", width=2.5))
fig.add_scatter(x=[lab[t] for t in R.fit], y=list(R.fit.values()), name="Model (data latih)",
                line=dict(color="#8696A8", width=1.5))
if R.fit_test:
    t0 = R.test[0]["t"] - 1
    xs = [lab[t0]] + [lab[t] for t in R.fit_test]
    ys = [R.fit.get(t0)] + list(R.fit_test.values())
    fig.add_scatter(x=xs, y=ys, name="Model (data uji)", line=dict(color="#8696A8", width=1.5, dash="dot"))
fig.add_scatter(x=[lab[n - 1]] + [lab[f["i"]] for f in fc], y=[y[-1]] + [f["v"] for f in fc],
                name="Ramalan", line=dict(color="#F2A93B", width=3, dash="dash"))
fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                  legend=dict(orientation="h", y=1.08, x=1, xanchor="right"), yaxis_title="Indeks")
fig.update_xaxes(nticks=12)
st.plotly_chart(fig, width="stretch")

# ---------- tabel & unduh ----------
st.subheader("Tabel ramalan")
df = pd.DataFrame({
    "Bulan": [R.label(f["i"]) for f in fc],
    "Ramalan indeks": [round(f["v"], 2) for f in fc],
    "Perubahan dari bulan lalu": [round(f["d"], 2) for f in fc],
})
t_idx = [R.start_year * 12 + R.start_month0 + f["i"] for f in fc]
csv_df = df.copy()
csv_df["Bulan"] = [f"{t // 12}-{t % 12 + 1:02d}" for t in t_idx]

d1, d2 = st.columns([1, 2])
fmt = d2.radio("Format CSV", ["Excel Indonesia (pemisah ; desimal koma)", "Standar (pemisah , desimal titik)"],
               horizontal=True, label_visibility="collapsed")
if fmt.startswith("Excel"):
    csv_bytes = csv_df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
else:
    csv_bytes = csv_df.to_csv(index=False).encode("utf-8-sig")
d1.download_button("⬇ Unduh ramalan (CSV)", csv_bytes, "hasil_peramalan_xgboost.csv", "text/csv",
                   type="primary")
st.dataframe(df.style.format({"Ramalan indeks": lambda v: nf(v),
                              "Perubahan dari bulan lalu": lambda v: sg(v)}),
             width="stretch", hide_index=True)

# ---------- penjelasan model ----------
e1, e2 = st.columns([1, 1.6])
with e1:
    st.subheader("Fitur paling berpengaruh")
    tot = sum(R.importance)
    if tot <= 0:
        st.info("Tidak ada pemisahan pohon. Turunkan gamma atau min child weight.")
    else:
        for nm, v in zip(FN, R.importance):
            st.write(f"{nm}: **{nf(v / tot * 100, 1)}%**")
            st.progress(min(1.0, v / tot))
    st.caption("Dihitung dari total gain tiap fitur pada semua pohon.")
with e2:
    st.subheader("Aturan tiap ronde")
    rules = pd.DataFrame([
        dict(Ronde=i + 1, Aturan=("Tanpa pemisahan: " + ("+" if t.w >= 0 else "−") + nf(abs(t.w))) if t.f is None
             else rule_text(t), Gain=nf(t.gain) if t.f is not None else "–")
        for i, t in enumerate(R.trees[:60])])
    st.dataframe(rules, width="stretch", hide_index=True, height=300)

st.caption("Cara kerja: tebakan awal adalah rata-rata kenaikan indeks per bulan. Tiap ronde membuat pohon yang "
           "mengoreksi sisa kesalahan, lalu hasilnya dikali learning rate. Indeks bulan depan = indeks bulan ini "
           "+ prediksi kenaikan, dan hasil ramalan dipakai lagi untuk bulan berikutnya. "
           "Fitur model: nomor bulan, indeks bulan lalu, dan urutan bulan (tren). "
           "Jika data uji diisi 0, "
           "metrik dihitung pada data latih dan cenderung lebih optimis.")
