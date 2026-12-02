import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution

st.set_page_config(page_title="Simulator COVID-19 Indonesia (SIR + Euler)", layout="wide")

# ------------------------------------------------------------------ data
START, END = "2021-06-01", "2021-11-05"
DEF_BETA, DEF_GAMMA, DEF_NEFF = 0.19, 0.0753, 5_600_000


@st.cache_data
def load_data():
    df = pd.read_csv("data/covid_nasional.csv", parse_dates=["Date"])
    w = df[(df["Date"] >= START) & (df["Date"] <= END)].reset_index(drop=True)
    return w


w = load_data()
N_TOTAL = int(w["Population"].iloc[0])
I_data = w["Total Active Cases"].values.astype(float)
R_data = (w["Total Recovered"] + w["Total Deaths"]).values.astype(float)
N_DAYS = len(w)
dates = w["Date"]


# ------------------------------------------------------------------ model
def sir_euler(beta, gamma, N, S0, I0, R0, n_days, h=1.0, intervensi=None):
    steps = int(round(n_days / h))
    S, I, R = [S0], [I0], [R0]
    for k in range(steps):
        t = k * h
        b, g = beta, gamma
        if intervensi is not None and t >= intervensi[0]:
            b, g = beta * intervensi[1], gamma * intervensi[2]
        s, i, r = S[-1], I[-1], R[-1]
        infeksi = b * s * i / N
        pulih = g * i
        S.append(s - h * infeksi)
        I.append(i + h * (infeksi - pulih))
        R.append(r + h * pulih)
    return np.arange(steps + 1) * h, np.array(S), np.array(I), np.array(R)


def sir_ode(t, y, b, g, N):
    S, I, R = y
    inf = b * S * I / N
    return [-inf, inf - g * I, g * I]


def harian(t, I):
    """Interpolasi hasil simulasi ke grid harian agar bisa dibandingkan dengan data."""
    return np.interp(np.arange(N_DAYS), t, I)


def rmse(sim, data):
    return float(np.sqrt(np.mean((sim - data) ** 2)))


def kalibrasi():
    dR = np.diff(R_data)
    gamma = float((dR * I_data[:-1]).sum() / (I_data[:-1] ** 2).sum())

    def f(p):
        b, Ne = p
        _, _, Is, _ = sir_euler(b, gamma, Ne, Ne - I_data[0] - R_data[0],
                                I_data[0], R_data[0], N_DAYS - 1, h=1.0)
        return rmse(Is, I_data)

    hasil = differential_evolution(
        f, [(0.01, 1.0), (I_data[0] + R_data[0] + 1e5, N_TOTAL)],
        seed=1, maxiter=200, tol=1e-8)
    return float(hasil.x[0]), gamma, int(hasil.x[1])


# ------------------------------------------------------------------ session state
for key, val in {"beta": DEF_BETA, "gamma": DEF_GAMMA, "neff": DEF_NEFF}.items():
    st.session_state.setdefault(key, val)

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Parameter Model")

c1, c2 = st.sidebar.columns(2)
if c1.button("Kalibrasi otomatis"):
    with st.spinner("Mencari parameter terbaik..."):
        b, g, ne = kalibrasi()
    st.session_state.beta, st.session_state.gamma, st.session_state.neff = b, g, ne
if c2.button("Reset"):
    st.session_state.beta, st.session_state.gamma, st.session_state.neff = DEF_BETA, DEF_GAMMA, DEF_NEFF

beta = st.sidebar.slider("β (laju penularan)", 0.01, 1.00, step=0.005, key="beta", format="%.3f")
gamma = st.sidebar.slider("γ (laju pemulihan)", 0.01, 0.50, step=0.001, key="gamma", format="%.4f")
neff = st.sidebar.slider("N efektif (populasi rentan awal)", 2_000_000, N_TOTAL, step=100_000, key="neff")
h = st.sidebar.selectbox("Step size h (hari)", [0.1, 0.5, 1.0, 2.0, 5.0, 10.0], index=2)

st.sidebar.header("Skenario What-If")
pot_beta = st.sidebar.slider("Perubahan β (%)", -70, 70, -30, step=5,
                             help="Negatif = pembatasan mobilitas, positif = pelonggaran")
pot_gamma = st.sidebar.slider("Perubahan γ (%)", -50, 100, 0, step=5,
                              help="Positif = pemulihan lebih cepat")
hari_mulai = st.sidebar.slider("Intervensi mulai hari ke-", 0, N_DAYS - 1, 20)

# ------------------------------------------------------------------ simulasi
S0 = neff - I_data[0] - R_data[0]
if S0 <= 0:
    st.error("N efektif terlalu kecil: harus lebih besar dari I awal + R awal.")
    st.stop()

t, S_sim, I_sim, R_sim = sir_euler(beta, gamma, neff, S0, I_data[0], R_data[0], N_DAYS - 1, h=h)
I_hari = harian(t, I_sim)

iv = (hari_mulai, 1 + pot_beta / 100, 1 + pot_gamma / 100)
t_w, _, I_wi, _ = sir_euler(beta, gamma, neff, S0, I_data[0], R_data[0], N_DAYS - 1, h=h, intervensi=iv)
I_wi_hari = harian(t_w, I_wi)

# ------------------------------------------------------------------ halaman utama
st.title("Simulator Penyebaran COVID-19 Indonesia (Gelombang Delta)")
st.caption("Model SIR dengan Metode Euler | Data: COVID-19 Indonesia (Kaggle), "
           f"{START} s/d {END}")

m1, m2, m3, m4 = st.columns(4)
m1.metric("R₀ = β/γ", f"{beta / gamma:.2f}")
m2.metric("Puncak simulasi", f"{I_hari.max():,.0f}")
m3.metric("Puncak data asli", f"{I_data.max():,.0f}")
m4.metric("RMSE", f"{rmse(I_hari, I_data):,.0f}")

tab1, tab2, tab3, tab4 = st.tabs(["Data vs Simulasi", "Pengaruh Step Size h", "What-If", "Tentang Model"])

with tab1:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.scatter(dates, I_data, s=10, color="blue", label="Data asli")
    ax.plot(dates, I_hari, color="red", label=f"Simulasi SIR (Euler, h={h})")
    ax.set_xlabel("Tanggal"); ax.set_ylabel("Kasus aktif"); ax.grid(True); ax.legend()
    st.pyplot(fig)
    st.write("Geser parameter di sidebar untuk melihat bagaimana kurva merah mendekati atau menjauhi data. "
             "Tekan **Kalibrasi otomatis** untuk mencari β dan N efektif yang meminimalkan RMSE "
             "(γ diestimasi langsung dari data).")

with tab2:
    sol = solve_ivp(sir_ode, (0, N_DAYS - 1), [S0, I_data[0], R_data[0]],
                    args=(beta, gamma, neff), t_eval=np.arange(N_DAYS), rtol=1e-8)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.scatter(np.arange(N_DAYS), I_data, s=8, color="gray", label="Data asli")
    ax.plot(sol.t, sol.y[1], "k--", lw=2, label="solve_ivp (pembanding)")
    baris = []
    for hh in [0.1, 1, 5, 10]:
        th, _, Ih, _ = sir_euler(beta, gamma, neff, S0, I_data[0], R_data[0], N_DAYS - 1, h=hh)
        ax.plot(th, Ih, label=f"Euler h={hh}")
        baris.append({"h": hh, "Puncak Euler": round(Ih.max()),
                      "Selisih puncak vs solve_ivp": round(abs(Ih.max() - sol.y[1].max()))})
    ax.set_xlabel("Hari ke-"); ax.set_ylabel("Kasus aktif"); ax.grid(True); ax.legend()
    st.pyplot(fig)
    st.dataframe(pd.DataFrame(baris), hide_index=True)
    st.write("Semakin kecil h, hasil Euler semakin mendekati solusi referensi. "
             "Semakin besar h, error menumpuk sehingga puncak dan waktunya bergeser.")

with tab3:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.scatter(dates, I_data, s=10, color="gray", label="Data asli")
    ax.plot(dates, I_hari, color="tab:blue", label="Baseline")
    ax.plot(dates, I_wi_hari, color="tab:orange",
            label=f"What-If (β {pot_beta:+d}%, γ {pot_gamma:+d}%)")
    ax.axvline(dates.iloc[hari_mulai], color="k", ls=":", label="Mulai intervensi")
    ax.set_xlabel("Tanggal"); ax.set_ylabel("Kasus aktif"); ax.grid(True); ax.legend()
    st.pyplot(fig)
    selisih = (I_wi_hari.max() - I_hari.max()) / I_hari.max() * 100
    st.metric("Perubahan puncak vs baseline", f"{selisih:+.1f}%",
              delta=f"{I_wi_hari.max() - I_hari.max():,.0f} kasus", delta_color="inverse")

with tab4:
    st.markdown(r"""
**Stock:** S (rentan), I (terinfeksi aktif = `Total Active Cases`), R (sembuh + meninggal).

$$\frac{dS}{dt} = -\beta \frac{SI}{N}, \qquad
\frac{dI}{dt} = \beta \frac{SI}{N} - \gamma I, \qquad
\frac{dR}{dt} = \gamma I$$

**Metode Euler:** $y_{t+1} = y_t + h\,f(t,y_t)$

**Feedback loop:** *reinforcing* (makin banyak I, infeksi baru makin banyak) dan
*balancing* (S menipis dan pemulihan $\gamma I$ menekan I).

**Keterbatasan:** hanya meniru satu gelombang, β dan γ dianggap konstan, kematian digabung
dengan pemulihan, tanpa kompartemen *Exposed*, dan data kasus dipengaruhi jumlah testing.
""")