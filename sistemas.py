import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ------------------------------------------------------------------
# Importación de python-control con diagnóstico preciso
# ------------------------------------------------------------------
# Se comprueba símbolo por símbolo: si falta uno, el mensaje dice cuál,
# en vez de afirmar que la librería entera no está instalada.
try:
    import control
except ImportError:
    st.error("Falta la librería **python-control**. Instalala con `pip install control` "
             "o agregá `control` a tu requirements.txt.")
    st.stop()

_faltantes = [n for n in ("tf", "feedback", "margin", "step_response",
                          "impulse_response", "forced_response", "step_info")
              if not hasattr(control, n)]
if _faltantes:
    try:
        _ver = control.__version__
    except AttributeError:
        try:
            from importlib.metadata import version as _pkg_version
            _ver = _pkg_version("control")
        except Exception:
            _ver = "desconocida"
    st.error(f"Tu versión de python-control ({_ver}) no expone: "
             f"{', '.join(_faltantes)}. Actualizá con `pip install -U control`.")
    st.stop()

from control import tf, feedback, margin, step_response, impulse_response, forced_response

st.set_page_config(page_title="Bode · Nyquist · Root Locus · Temporal",
                   page_icon="📉", layout="wide")
st.title("📉 Análisis de control: Bode · Nyquist · Lugar de raíces · Respuesta temporal")
st.caption(
    "Realimentación unitaria con lazo abierto L(s) = K·G(s). La ganancia K afecta a "
    "todos los diagramas y a los márgenes, porque L(s) es lo que efectivamente se "
    "realimenta."
)


# ==================================================================
# Utilidades
# ==================================================================
def parse_coeffs(s, nombre):
    """Convierte '1, 3, 2' en [1.0, 3.0, 2.0], en orden descendente."""
    s = s.strip()
    if not s:
        raise ValueError(f"{nombre}: no puede estar vacío.")
    try:
        partes = [float(x) for x in s.replace(";", ",").split(",") if x.strip() != ""]
    except ValueError:
        raise ValueError(f"{nombre}: formato inválido. Usá números separados por comas, "
                         "por ejemplo `1, 3, 2`.")
    if not partes:
        raise ValueError(f"{nombre}: no se leyó ningún coeficiente.")
    while len(partes) > 1 and partes[0] == 0.0:      # quitar ceros a la izquierda
        partes.pop(0)
    return partes


def coef_lazo_cerrado(num, den, K):
    """Coeficientes del polinomio característico den(s) + K·num(s)."""
    n = max(len(den), len(num))
    d = np.concatenate([np.zeros(n - len(den)), np.asarray(den, dtype=float)])
    u = np.concatenate([np.zeros(n - len(num)), np.asarray(num, dtype=float)])
    return d + K * u


def polos_lazo_cerrado(num, den, K):
    c = coef_lazo_cerrado(num, den, K)
    c = np.trim_zeros(c, "f")
    return np.roots(c) if len(c) > 1 else np.array([])


def clasificar_estabilidad(polos, tol_rel=1e-9):
    """'estable' | 'marginal' | 'inestable' | 'indefinido'.

    Exactamente en el K crítico los polos caen sobre el eje imaginario y el
    signo del cero numérico es arbitrario: se declara 'marginal' en una banda
    de tolerancia en vez de decidir por redondeo. Sin polos (caso degenerado en
    que el coeficiente líder se anula) el concepto no aplica.
    """
    finitos = np.asarray(polos)
    finitos = finitos[np.isfinite(finitos)] if finitos.size else finitos
    if finitos.size == 0:
        return "indefinido"
    escala = max(1.0, float(np.max(np.abs(finitos))))
    tol = tol_rel * escala
    max_re = float(np.max(np.real(finitos)))
    if max_re > tol:
        return "inestable"
    if max_re > -tol:
        return "marginal"
    return "estable"


def es_estable(num, den, K):
    return clasificar_estabilidad(polos_lazo_cerrado(num, den, K)) == "estable"


def matriz_loci(num, den, Ks):
    """Matriz (len(Ks) × grado) con los polos de lazo cerrado para cada K.

    El grado se fija de antemano: si para algún K el coeficiente líder se anula
    (posible cuando num y den tienen signos opuestos), np.roots devuelve menos
    raíces y las faltantes se rellenan con NaN. Plotly las dibuja como corte de
    la rama, que es exactamente lo que ocurre: la raíz se va al infinito.
    """
    grado = max(len(num), len(den)) - 1
    M = np.full((len(Ks), max(grado, 1)), np.nan + 0j, dtype=complex)
    for i, k in enumerate(Ks):
        r = polos_lazo_cerrado(num, den, k)
        if len(r):
            M[i, :min(len(r), M.shape[1])] = r[:M.shape[1]]
    return M


def ordenar_ramas(loci):
    """Reordena las raíces de cada K para que las ramas queden continuas.

    np.roots devuelve las raíces en orden arbitrario, así que unir columnas
    directamente produce saltos entre ramas. Se empareja cada raíz con la más
    cercana del paso anterior (asignación voraz), ignorando los NaN.
    """
    L = loci.copy()
    for i in range(1, len(L)):
        prev, act = L[i - 1], L[i].copy()
        libres = [m for m in range(len(act)) if np.isfinite(act[m])]
        orden = [None] * len(act)
        for j, p in enumerate(prev):
            if not np.isfinite(p) or not libres:
                continue
            k = min(libres, key=lambda m: abs(act[m] - p))
            orden[j] = k
            libres.remove(k)
        # las posiciones sin asignar reciben las raíces sobrantes, luego NaN
        sobrantes = libres + [m for m in range(len(act)) if not np.isfinite(act[m])]
        for j in range(len(orden)):
            if orden[j] is None and sobrantes:
                orden[j] = sobrantes.pop(0)
        L[i] = np.array([act[o] if o is not None else np.nan + 0j for o in orden])
    return L


def k_criticos(num, den, kmin=1e-3, kmax=1e4, n=400):
    """Valores de K donde cambia la estabilidad del lazo cerrado.

    Barre K en escala logarítmica, detecta cambios de estado y afina cada
    cruce por bisección.
    """
    ks = np.logspace(np.log10(kmin), np.log10(kmax), n)
    est = np.array([es_estable(num, den, k) for k in ks])
    cruces = []
    for i in range(1, len(ks)):
        if est[i] != est[i - 1]:
            lo, hi = ks[i - 1], ks[i]
            e_lo = est[i - 1]
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if es_estable(num, den, mid) == e_lo:
                    lo = mid
                else:
                    hi = mid
            cruces.append((0.5 * (lo + hi), "pierde estabilidad" if e_lo else "gana estabilidad"))
    return cruces, ks, est


def params_polo(p):
    """(ωn, ζ) de un polo. Para p = -ζωn ± jωd resulta ζ = -Re(p)/|p|."""
    wn = abs(p)
    zeta = (-np.real(p) / wn) if wn > 1e-15 else np.nan
    return wn, zeta


# ------------------------------------------------------------------
# Cacheo: ni los K críticos ni el lugar de raíces dependen de K, así que
# mover el slider no vuelve a calcularlos.
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def calcular_k_criticos(num_t, den_t):
    return k_criticos(list(num_t), list(den_t))[0]


@st.cache_data(show_spinner=False)
def calcular_locus(num_t, den_t, k_max):
    Ks = np.concatenate([[0.0], np.logspace(-3, np.log10(max(k_max, 1e-2)), 500)])
    return Ks, ordenar_ramas(matriz_loci(list(num_t), list(den_t), Ks))


BASE_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   margin=dict(l=50, r=20, t=40, b=45), hovermode="closest")
AX = dict(gridcolor="rgba(128,128,128,0.25)", zerolinecolor="rgba(128,128,128,0.5)")

# ==================================================================
# Sidebar
# ==================================================================
st.sidebar.header("Función de transferencia G(s)")
num_str = st.sidebar.text_input("Numerador (coef. en orden descendente)", value="1")
den_str = st.sidebar.text_input("Denominador (coef. en orden descendente)", value="1, 6, 11, 6")

st.sidebar.header("Ganancia")
# Slider y campo numérico comparten un único valor en session_state. Sin este
# enlace son dos widgets independientes que se sobrescriben entre sí: mover el
# slider descartaba el valor tipeado y viceversa.
if "K_val" not in st.session_state:
    st.session_state.K_val = 1.0


def _k_desde_slider():
    st.session_state.K_val = st.session_state.K_slider


def _k_desde_campo():
    st.session_state.K_val = st.session_state.K_num


st.sidebar.slider("K", 0.0, 200.0, key="K_slider",
                  value=min(float(st.session_state.K_val), 200.0),
                  step=0.1, on_change=_k_desde_slider)
st.sidebar.number_input("K (valor exacto)", min_value=0.0, max_value=1e6, key="K_num",
                        value=float(st.session_state.K_val), step=0.1, format="%.4f",
                        on_change=_k_desde_campo,
                        help="Permite ir más allá del rango del slider.")
K = float(st.session_state.K_val)

st.sidebar.header("Rango de frecuencia")
w_min = st.sidebar.number_input("ω mín (rad/s)", value=1e-2, min_value=1e-9, format="%.4g")
w_max = st.sidebar.number_input("ω máx (rad/s)", value=1e2, min_value=1e-9, format="%.4g")
n_w = st.sidebar.slider("Puntos en ω (log)", 200, 4000, 1000, step=100)

st.sidebar.header("Respuesta temporal")
t_max = st.sidebar.number_input("Tiempo máximo (s)", value=8.0, min_value=0.1)
n_t = st.sidebar.slider("Puntos en tiempo", 200, 5000, 1000, step=100)
tipo_entrada = st.sidebar.selectbox("Entrada",
                                    ["Escalón unitario", "Impulso unitario", "Senoidal A·sen(ωt)"])
sen_A, sen_w = 1.0, 1.0
if tipo_entrada == "Senoidal A·sen(ωt)":
    sen_A = st.sidebar.number_input("A", value=1.0)
    sen_w = st.sidebar.number_input("ω de la entrada (rad/s)", value=1.0)
lazo_cerrado = st.sidebar.checkbox("Respuesta en lazo cerrado", True)

st.sidebar.header("Visualización")
ver_pz = st.sidebar.checkbox("Marcar polos y ceros", True)
ver_dom = st.sidebar.checkbox("Resaltar polos dominantes", True)

if w_max <= w_min:
    st.error("ω máx debe ser mayor que ω mín.")
    st.stop()

# ==================================================================
# Construcción del sistema
# ==================================================================
try:
    num = parse_coeffs(num_str, "Numerador")
    den = parse_coeffs(den_str, "Denominador")
    if all(c == 0 for c in den):
        raise ValueError("Denominador: no puede ser idénticamente cero.")
    if len(num) > len(den):
        raise ValueError("El sistema no es propio: el grado del numerador supera al del "
                         "denominador. No es realizable físicamente.")
    G = tf(num, den)
except Exception as e:
    st.error(f"No se pudo construir G(s): {e}")
    st.stop()

L = G * K                                   # lazo abierto realmente realimentado

polos_G = np.atleast_1d(G.poles())
ceros_G = np.atleast_1d(G.zeros())
polos_T = polos_lazo_cerrado(num, den, K)

# El lazo es idénticamente nulo si K = 0 o si el numerador es cero: no hay
# realimentación que analizar y la respuesta en frecuencia carece de sentido.
lazo_nulo = (K == 0.0) or all(c == 0.0 for c in num)

# ==================================================================
# Estabilidad y márgenes
# ==================================================================
estado = clasificar_estabilidad(polos_T)
estable = (estado == "estable")
cruces = calcular_k_criticos(tuple(num), tuple(den))

try:
    gm, pm, wg, wp = margin(L)
    gm = gm if (gm is not None and np.isfinite(gm)) else None
    pm = pm if (pm is not None and np.isfinite(pm)) else None
    wg = wg if (wg is not None and np.isfinite(wg)) else None
    wp = wp if (wp is not None and np.isfinite(wp)) else None
except Exception:
    gm = pm = wg = wp = None

ETIQUETA_ESTADO = {"estable": "ESTABLE", "marginal": "MARGINAL",
                   "inestable": "INESTABLE", "indefinido": "INDEFINIDO"}
st.subheader("Estado del sistema")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Lazo cerrado", ETIQUETA_ESTADO[estado],
          f"máx Re(polo) = {np.max(np.real(polos_T)):+.4f}" if len(polos_T) else "sin polos",
          delta_color="normal" if estado == "estable" else "inverse")
m2.metric("Margen de ganancia",
          f"{20*np.log10(gm):.2f} dB" if (gm is not None and gm > 0) else "∞",
          f"ωg = {wg:.4g} rad/s" if wg is not None else "sin cruce de −180°")
m3.metric("Margen de fase", f"{pm:.2f}°" if pm is not None else "∞",
          f"ωp = {wp:.4g} rad/s" if wp is not None else "sin cruce de 0 dB")
if cruces:
    k_txt = ", ".join(f"{k:.4g}" for k, _ in cruces)
    m4.metric("K crítico", k_txt, cruces[0][1])
else:
    m4.metric("K crítico", "—", "sin cambios en 1e-3…1e4")
m5.metric("K actual", f"{K:.4g}")

if lazo_nulo:
    st.info(
        "**Lazo abierto nulo** (K = 0 o numerador cero): no hay realimentación efectiva. "
        "Bode y Nyquist no tienen sentido en esta condición; el lugar de raíces sí, y su "
        "punto de partida son los polos de G(s)."
    )
elif estado == "indefinido":
    st.warning(
        "**Caso degenerado.** Con este K el coeficiente líder de den(s) + K·num(s) se "
        "anula y el polinomio característico pierde grado: una raíz se va al infinito y "
        "la estabilidad no queda definida. Ocurre cuando el numerador y el denominador "
        "tienen coeficientes líderes de signo opuesto."
    )
elif estado == "inestable":
    st.error(
        "**El lazo cerrado es inestable con este K.** Polos en el semiplano derecho: "
        + ", ".join(f"{p:.4g}" for p in polos_T if np.real(p) > 0)
        + (f". La estabilidad se pierde en K ≈ {cruces[0][0]:.4g}." if cruces else "")
    )
elif estado == "marginal":
    st.warning(
        "**Estabilidad marginal.** Hay polos sobre el eje imaginario: el sistema queda "
        "en oscilación sostenida, sin crecer ni amortiguarse. Es justamente el K crítico, "
        "donde el signo de la parte real es cero y cualquier perturbación del modelo "
        "decide el resultado."
    )
elif cruces:
    prox = [k for k, tipo in cruces if k > K]
    if prox:
        st.info(f"Estable ahora, pero la estabilidad se pierde a partir de K ≈ "
                f"{min(prox):.4g} (margen de {min(prox)/K:.2f}× sobre el K actual)."
                if K > 0 else f"La estabilidad cambia en K ≈ {min(prox):.4g}.")

st.markdown("---")

# ==================================================================
# Respuesta en frecuencia de L(s) = K·G(s)
# ==================================================================
w = np.logspace(np.log10(w_min), np.log10(w_max), n_w)
H = np.atleast_1d(np.asarray(L(1j * w)).ravel())     # evaluación directa: sin API deprecada
mag_db = 20 * np.log10(np.maximum(np.abs(H), 1e-300))
fase_deg = np.degrees(np.unwrap(np.angle(H)))        # unwrap evita saltos de ±360°

tabs = st.tabs(["📈 Bode", "🌀 Nyquist", "🌱 Lugar de raíces",
                "⏱️ Respuesta temporal", "📋 Polos y ceros"])

# ------------------------------------------------------------------
# TAB 0 — Bode
# ------------------------------------------------------------------
with tabs[0]:
    st.subheader(f"Diagrama de Bode de L(s) = {K:.4g}·G(s)")
    if lazo_nulo:
        st.info("Con el lazo abierto nulo la magnitud es −∞ dB en todo el rango: "
                "no hay nada que graficar. Subí K por encima de cero.")
    else:
        figb = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                             subplot_titles=("Magnitud", "Fase"))
        figb.add_trace(go.Scatter(x=w, y=mag_db, mode="lines", name="|L| (dB)",
                                  line=dict(color="#22a884", width=2),
                                  hovertemplate="ω = %{x:.4g}<br>%{y:.2f} dB<extra></extra>"), 1, 1)
        figb.add_trace(go.Scatter(x=w, y=fase_deg, mode="lines", name="∠L (°)",
                                  line=dict(color="#e69f00", width=2),
                                  hovertemplate="ω = %{x:.4g}<br>%{y:.2f}°<extra></extra>"), 2, 1)
        figb.add_hline(y=0, row=1, col=1, line=dict(color="#888", dash="dash", width=1))
        figb.add_hline(y=-180, row=2, col=1, line=dict(color="#888", dash="dash", width=1))

        if wp is not None:      # cruce de ganancia: donde se mide el margen de fase
            figb.add_vline(x=wp, line=dict(color="#7ad151", dash="dot", width=1.5))
            figb.add_annotation(x=np.log10(wp), y=-180 + (pm or 0), row=2, col=1,
                                text=f"PM = {pm:.1f}°", showarrow=True, arrowhead=2,
                                font=dict(color="#7ad151", size=11), ax=30, ay=-25)
        if wg is not None:      # cruce de fase: donde se mide el margen de ganancia
            figb.add_vline(x=wg, line=dict(color="#d62728", dash="dot", width=1.5))
            gm_db = 20 * np.log10(gm) if (gm is not None and gm > 0) else None
            if gm_db is not None:
                figb.add_annotation(x=np.log10(wg), y=-gm_db, row=1, col=1,
                                    text=f"GM = {gm_db:.1f} dB", showarrow=True, arrowhead=2,
                                    font=dict(color="#d62728", size=11), ax=30, ay=-25)

        figb.update_xaxes(type="log", title_text="ω (rad/s)", row=2, col=1, **AX)
        figb.update_xaxes(type="log", row=1, col=1, **AX)
        figb.update_yaxes(title_text="dB", row=1, col=1, **AX)
        figb.update_yaxes(title_text="grados", row=2, col=1, **AX)
        figb.update_layout(height=620, showlegend=False, **BASE_LAYOUT)
        st.plotly_chart(figb, use_container_width=True, config={"displaylogo": False})
        st.caption("El margen de ganancia se mide donde la fase cruza −180°; el de fase, "
                   "donde la magnitud cruza 0 dB. Ambos se calculan sobre L(s) = K·G(s), "
                   "por lo que cambian al mover K.")
        if int(np.sum(np.real(polos_G) > 0)) > 0:
            st.warning(
                "G(s) tiene polos en el semiplano derecho. En ese caso el margen de "
                "ganancia **no** se lee como «cuánto puedo subir K antes de inestabilizar»: "
                "la inestabilidad aparece al *bajar* K, así que un GM negativo puede "
                "convivir con un lazo cerrado perfectamente estable. Usá el criterio de "
                "Nyquist o el K crítico para decidir."
            )

# ------------------------------------------------------------------
# TAB 1 — Nyquist
# ------------------------------------------------------------------
with tabs[1]:
    st.subheader(f"Diagrama de Nyquist de L(s) = {K:.4g}·G(s)")
    if lazo_nulo:
        st.info("Con el lazo abierto nulo el trazo de Nyquist colapsa en el origen: "
                "no puede rodear el punto −1. Subí K por encima de cero.")
    else:
        fign = go.Figure()
        fign.add_trace(go.Scatter(x=H.real, y=H.imag, mode="lines", name="ω > 0",
                                  line=dict(color="#22a884", width=2),
                                  customdata=w,
                                  hovertemplate="ω = %{customdata:.4g}<br>%{x:.3f} %{y:+.3f}j<extra></extra>"))
        fign.add_trace(go.Scatter(x=H.real, y=-H.imag, mode="lines", name="ω < 0 (conjugado)",
                                  line=dict(color="#22a884", width=1.5, dash="dash"), opacity=0.6,
                                  hoverinfo="skip"))
        th = np.linspace(0, 2 * np.pi, 400)
        fign.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines", name="|L| = 1",
                                  line=dict(color="#888", width=1, dash="dot"), hoverinfo="skip"))
        fign.add_trace(go.Scatter(x=[-1], y=[0], mode="markers+text", name="punto −1",
                                  marker=dict(color="#d62728", size=12, symbol="x"),
                                  text=["−1"], textposition="bottom center"))

        lim = float(np.nanpercentile(np.abs(np.concatenate([H.real, H.imag])), 99))
        lim = max(min(lim * 1.4, 50.0), 2.0)
        fign.update_xaxes(title_text="Re", range=[-lim, lim], **AX)
        fign.update_yaxes(title_text="Im", range=[-lim, lim], scaleanchor="x", scaleratio=1, **AX)
        fign.update_layout(height=560, legend=dict(font=dict(size=10)), **BASE_LAYOUT)
        st.plotly_chart(fign, use_container_width=True, config={"displaylogo": False})

        n_rhp = int(np.sum(np.real(polos_G) > 0))
        st.caption(
            f"Criterio de Nyquist: Z = N + P, con P = {n_rhp} polo(s) de lazo abierto en el "
            f"semiplano derecho. Para estabilidad el trazo debe rodear el punto −1 exactamente "
            f"{n_rhp} vez(ces) en sentido antihorario. Estado actual del lazo cerrado: "
            f"**{ETIQUETA_ESTADO[estado].lower()}**."
        )

# ------------------------------------------------------------------
# TAB 2 — Lugar de raíces
# ------------------------------------------------------------------
with tabs[2]:
    st.subheader("Lugar de las raíces")
    st.caption("Trayectoria de los polos de lazo cerrado al variar K de 0 a ∞. "
               "Los rombos marcan la posición correspondiente al K actual.")

    k_max_locus = max(200.0, K * 2, (max(k for k, _ in cruces) * 2) if cruces else 0.0)
    Ks, loci = calcular_locus(tuple(num), tuple(den), float(k_max_locus))

    figr = go.Figure()
    colores = ["#22a884", "#e69f00", "#9467bd", "#d62728", "#7ad151", "#2a788e"]
    for j in range(loci.shape[1]):
        figr.add_trace(go.Scatter(
            x=np.real(loci[:, j]), y=np.imag(loci[:, j]), mode="lines",
            name=f"rama {j+1}", line=dict(color=colores[j % len(colores)], width=2),
            customdata=Ks,
            hovertemplate="K = %{customdata:.4g}<br>s = %{x:.4f} %{y:+.4f}j<extra></extra>"))

    if ver_pz:
        figr.add_trace(go.Scatter(x=np.real(polos_G), y=np.imag(polos_G), mode="markers",
                                  name="polos de G", marker=dict(symbol="x", size=12,
                                                                 color="#d62728", line=dict(width=2))))
        if len(ceros_G):
            figr.add_trace(go.Scatter(x=np.real(ceros_G), y=np.imag(ceros_G), mode="markers",
                                      name="ceros de G",
                                      marker=dict(symbol="circle-open", size=12,
                                                  color="#7ad151", line=dict(width=2))))
    if len(polos_T):
        figr.add_trace(go.Scatter(x=np.real(polos_T), y=np.imag(polos_T), mode="markers",
                                  name=f"polos en K = {K:.4g}",
                                  marker=dict(symbol="diamond", size=11, color="#ff5fd2",
                                              line=dict(color="#fff", width=1))))
        if ver_dom:
            reales = np.real(polos_T)
            umbral = np.max(reales) - 0.05 * max(1.0, abs(np.max(reales)))
            dom = polos_T[reales >= umbral]
            figr.add_trace(go.Scatter(
                x=np.real(dom), y=np.imag(dom), mode="markers", name="dominantes",
                marker=dict(symbol="circle-open", size=22, color="#fff", line=dict(width=2)),
                hovertemplate="dominante<br>s = %{x:.4f} %{y:+.4f}j<extra></extra>"))

    figr.add_vline(x=0, line=dict(color="#888", width=1))
    figr.update_xaxes(title_text="Re(s)", **AX)
    figr.update_yaxes(title_text="Im(s)", scaleanchor="x", scaleratio=1, **AX)
    figr.update_layout(height=560, legend=dict(font=dict(size=10)), **BASE_LAYOUT)
    st.plotly_chart(figr, use_container_width=True, config={"displaylogo": False})

    if cruces:
        st.info("Cruces del eje imaginario: " +
                "; ".join(f"K ≈ {k:.4g} ({tipo})" for k, tipo in cruces))

# ------------------------------------------------------------------
# TAB 3 — Respuesta temporal
# ------------------------------------------------------------------
with tabs[3]:
    etiqueta = "lazo cerrado" if lazo_cerrado else "lazo abierto"
    st.subheader(f"Respuesta temporal en {etiqueta}")

    sys_t = feedback(L, 1) if lazo_cerrado else L
    t = np.linspace(0, float(t_max), int(n_t))
    u = None
    try:
        if tipo_entrada == "Escalón unitario":
            tt, y = step_response(sys_t, T=t)
            u = np.ones_like(t)
        elif tipo_entrada == "Impulso unitario":
            tt, y = impulse_response(sys_t, T=t)
        else:
            u = sen_A * np.sin(sen_w * t)
            tt, y = forced_response(sys_t, T=t, U=u)
        tt = np.asarray(tt).ravel()
        y = np.asarray(y).ravel()
    except Exception as e:
        st.error(f"No se pudo calcular la respuesta temporal: {e}")
        tt, y = t, np.zeros_like(t)

    figt = go.Figure()
    if u is not None:
        figt.add_trace(go.Scatter(x=t, y=u, mode="lines", name="Entrada",
                                  line=dict(color="#888", width=1.5, dash="dash")))
    figt.add_trace(go.Scatter(x=tt, y=y, mode="lines", name="Salida",
                              line=dict(color="#22a884", width=2.5),
                              hovertemplate="t = %{x:.3f} s<br>y = %{y:.4f}<extra></extra>"))
    figt.update_xaxes(title_text="t (s)", **AX)
    figt.update_yaxes(title_text="Salida", **AX)
    figt.update_layout(height=460, legend=dict(font=dict(size=10)), **BASE_LAYOUT)
    st.plotly_chart(figt, use_container_width=True, config={"displaylogo": False})

    if lazo_cerrado and estado == "inestable":
        st.warning("El lazo cerrado es inestable: la respuesta diverge y las métricas de "
                   "desempeño no tienen sentido en este punto de operación.")
    elif lazo_cerrado and estado == "marginal":
        st.warning("Estabilidad marginal: la respuesta oscila de forma sostenida, sin "
                   "alcanzar régimen permanente.")
    elif tipo_entrada == "Escalón unitario" and lazo_cerrado and estable:
        try:
            info = control.step_info(sys_t)
            c = st.columns(5)
            c[0].metric("Sobrepico", f"{info['Overshoot']:.2f} %")
            c[1].metric("T. de subida", f"{info['RiseTime']:.3f} s")
            c[2].metric("T. de establecimiento", f"{info['SettlingTime']:.3f} s")
            c[3].metric("Valor final", f"{info['SteadyStateValue']:.4f}")
            c[4].metric("Error de régimen", f"{1 - info['SteadyStateValue']:+.4f}")
        except Exception:
            pass

# ------------------------------------------------------------------
# TAB 4 — Polos y ceros
# ------------------------------------------------------------------
with tabs[4]:
    st.subheader("G(s) definida")
    st.code(str(G))

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Lazo abierto G(s)**")
        df_ol = pd.DataFrame([{
            "Polo": f"{p.real:+.4f} {p.imag:+.4f}j",
            "ωn (rad/s)": params_polo(p)[0], "ζ": params_polo(p)[1],
            "Semiplano": "derecho" if p.real > 0 else ("eje jω" if abs(p.real) < 1e-12 else "izquierdo"),
        } for p in polos_G])
        st.dataframe(df_ol.style.format({"ωn (rad/s)": "{:.4f}", "ζ": "{:.4f}"}),
                     use_container_width=True, hide_index=True)
        if len(ceros_G):
            st.dataframe(pd.DataFrame([{"Cero": f"{z.real:+.4f} {z.imag:+.4f}j"}
                                       for z in ceros_G]),
                         use_container_width=True, hide_index=True)
        else:
            st.caption("G(s) no tiene ceros finitos.")

    with col_b:
        st.markdown(f"**Lazo cerrado con K = {K:.4g}**")
        if len(polos_T):
            reales = np.real(polos_T)
            umbral = np.max(reales) - 0.05 * max(1.0, abs(np.max(reales)))
            df_cl = pd.DataFrame([{
                "Polo": f"{p.real:+.4f} {p.imag:+.4f}j",
                "ωn (rad/s)": params_polo(p)[0], "ζ": params_polo(p)[1],
                "τ (s)": (1.0 / abs(p.real)) if abs(p.real) > 1e-12 else np.inf,
                "Dominante": "sí" if np.real(p) >= umbral else "",
            } for p in polos_T])
            st.dataframe(df_cl.style.format({"ωn (rad/s)": "{:.4f}", "ζ": "{:.4f}",
                                             "τ (s)": "{:.4f}"}),
                         use_container_width=True, hide_index=True)
            st.download_button("⬇ Descargar polos de lazo cerrado (CSV)",
                               df_cl.round(6).to_csv(index=False).encode("utf-8"),
                               file_name="polos_lazo_cerrado.csv", mime="text/csv")
        else:
            st.info("Con K = 0 no hay lazo cerrado que analizar.")

    with st.expander("📖 Definiciones empleadas"):
        st.markdown("Para un polo $p = -\\zeta\\omega_n \\pm j\\omega_d$:")
        st.latex(r"\omega_n = |p|, \qquad \zeta = \frac{-\mathrm{Re}(p)}{|p|}, "
                 r"\qquad \tau = \frac{1}{|\mathrm{Re}(p)|}")
        st.markdown("**Lazo cerrado** con realimentación unitaria y lazo abierto "
                    "$L(s) = K\\,G(s)$:")
        st.latex(r"T(s) = \frac{L(s)}{1 + L(s)}, \qquad "
                 r"\text{polinomio característico: } \mathrm{den}(s) + K\,\mathrm{num}(s)")
        st.markdown("**Polos dominantes**: los de mayor parte real, es decir los más "
                    "próximos al eje imaginario, que gobiernan la dinámica más lenta. "
                    "**K crítico**: valor de K donde algún polo cruza el eje imaginario; "
                    "se localiza barriendo K y afinando cada cruce por bisección.")
