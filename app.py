import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from modelo_yogur import (
    RK4,
    bootstrap_tiempo_objetivo,
    calibrar_mu_sintetico,
    optimizar_volumen_kkt,
    solucion_analitica,
    tabla_convergencia,
    tiempo_alcanzar_objetivo,
    tiempo_analitico_objetivo,
)

st.set_page_config(page_title="Asistente de Fermentación de Yogur", layout="wide")
st.title("Asistente Predictivo y de Volumen para Fermentación de Yogur")
st.caption("Modelo híbrido (EDO logística + RK4 + calibración SciPy + Bootstrap) y optimización del volumen del biorreactor (Lagrange / SciPy / KKT).")

# --- Barra lateral ---
st.sidebar.header("1. Cinética microbiana")
X0 = st.sidebar.number_input("Biomasa inicial X0 (g/L)", value=0.5, min_value=0.01, step=0.1)
K = st.sidebar.number_input("Capacidad máxima K (g/L)", value=8.0, min_value=1.0, step=0.5)
mu_teorico = st.sidebar.number_input("Tasa teórica mu (h^-1)", value=0.65, min_value=0.05, step=0.01)
X_obj = st.sidebar.number_input("Biomasa objetivo (g/L)", value=6.0, min_value=0.1, step=0.5)
t_final = st.sidebar.number_input("Tiempo de simulación (h)", value=8.0, min_value=1.0, step=0.5)
h_rk4 = st.sidebar.selectbox("Paso RK4 para pronóstico (h)", options=[0.25, 0.5, 1.0], index=0)
n_boot = st.sidebar.number_input("Réplicas Bootstrap", value=500, min_value=100, max_value=2000, step=50)
ruido_std = st.sidebar.number_input("Ruido gaussiano sigma (g/L)", value=0.12, min_value=0.0, max_value=1.0, step=0.02)

st.sidebar.header("2. Operación y costos del reactor")
V_max = st.sidebar.number_input("Volumen máximo V_max (L)", value=12.0, min_value=1.0, step=0.5)
V_real = st.sidebar.number_input("Volumen actual V_real (L)", value=7.5, min_value=0.1, step=0.5)
a = st.sidebar.number_input("Costo cuadrático a", value=0.15, min_value=0.0, step=0.01)
b = st.sidebar.number_input("Costo variable b ($/L)", value=1.20, min_value=0.0, step=0.1)
c = st.sidebar.number_input("Costo fijo c ($)", value=5.00, min_value=0.0, step=0.5)
p = st.sidebar.number_input("Precio de venta p ($/L)", value=4.50, min_value=0.1, step=0.1)

st.info(
    "Recordatorio de control en planta: la biomasa estimada y la ventana de tiempo son indicadores complementarios. "
    "Valida siempre pH, acidez titulable y temperatura antes de iniciar el enfriamiento."
)

if not (X0 < X_obj < K):
    st.warning("Ajusta la biomasa objetivo para que cumpla: X0 < objetivo < K.")
    st.stop()

# --- Cálculos ---
cal = calibrar_mu_sintetico(
    t_final=t_final,
    ruido_std=ruido_std,
    X0=X0,
    K=K,
    mu_real=mu_teorico,
)
boot = bootstrap_tiempo_objetivo(
    cal["t_train"],
    cal["X_train"],
    X0=X0,
    K=K,
    X_obj=X_obj,
    n_boot=int(n_boot),
)
t_rk4, X_rk4 = RK4(h_rk4, t_final=t_final, X0=X0, K=K, mu=cal["mu_estimado"])
t_est_rk4 = tiempo_alcanzar_objetivo(t_rk4, X_rk4, objetivo=X_obj)
t_teo = tiempo_analitico_objetivo(X_obj=X_obj, X0=X0, K=K, mu=mu_teorico)

vol = optimizar_volumen_kkt(a=a, b=b, c=c, p=p, V_max=V_max, V_real=V_real)

# --- Métricas principales ---
m1, m2, m3, m4 = st.columns(4)
m1.metric("mu calibrado", f"{cal['mu_estimado']:.5f} h⁻¹", delta=f"{cal['mu_estimado'] - mu_teorico:+.5f} vs. teórico")
m2.metric("Tiempo estimado (RK4)", f"{t_est_rk4:.4f} h" if t_est_rk4 else "No alcanzado", delta=f"Teórico: {t_teo:.4f} h")
m3.metric("IC 95% Bootstrap", f"{boot['li_95']:.4f} – {boot['ls_95']:.4f} h")
m4.metric("Volumen óptimo", f"{vol['V_scipy']:.2f} L", delta=f"${vol['utilidad_opt'] - vol['utilidad_real']:+.2f} utilidad")

# --- Pestañas ---
tab1, tab2, tab3 = st.tabs(["Cinética y Bootstrap", "Volumen del biorreactor (KKT)", "Registro de lote en planta"])

with tab1:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    t_grid = np.linspace(0, t_final, 300)
    ax.plot(t_grid, solucion_analitica(t_grid, X0=X0, K=K, mu=cal["mu_estimado"]), label="Curva calibrada (SciPy)")
    ax.plot(t_rk4, X_rk4, "--", label=f"Pronóstico RK4 (h={h_rk4})")
    ax.scatter(cal["t_train"], cal["X_train"], label="Datos train")
    ax.scatter(cal["t_test"], cal["X_test"], marker="x", s=60, label="Datos test")
    ax.axhline(X_obj, linestyle=":", color="gray", label=f"Objetivo: {X_obj} g/L")
    ax.axvspan(boot["li_95"], boot["ls_95"], alpha=0.18, label="IC 95% Bootstrap")
    ax.set_xlabel("Tiempo (horas)")
    ax.set_ylabel("Biomasa (g/L)")
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)

    st.subheader("Validación en conjunto de prueba (RMSE)")
    st.write(f"**RMSE (test):** {cal['rmse_test']:.5f} g/L")
    st.dataframe(cal["tabla_validacion"].round(4), use_container_width=True)

    st.subheader("Convergencia numérica RK3 vs. RK4 (parámetros teóricos)")
    st.dataframe(tabla_convergencia(t_final=t_final, X0=X0, K=K, mu=mu_teorico), use_container_width=True)

with tab2:
    V_grid = np.linspace(0.5, max(V_max * 1.15, vol["V_scipy"] * 1.1), 300)
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(V_grid, vol["utilidad_fn"](V_grid), label="Utilidad U(V)")
    ax1.axvline(V_real, linestyle="--", color="red", label=f"Real ({V_real} L)")
    ax1.axvline(vol["V_scipy"], linestyle=":", color="orange", label=f"Óptimo ({vol['V_scipy']:.2f} L)")
    ax1.axvspan(V_max, V_grid.max(), alpha=0.15, color="gray", label="V > V_max")
    ax1.set_title("Utilidad vs. Volumen")
    ax1.set_xlabel("Volumen (L)")
    ax1.set_ylabel("Utilidad ($)")
    ax1.grid(True)
    ax1.legend()

    ax2.plot(V_grid, vol["costo_unitario_fn"](V_grid) / 1000.0, label="Costo unitario ($/mL)")
    ax2.axvline(V_real, linestyle="--", color="red", label="Real")
    ax2.axvline(vol["V_scipy"], linestyle=":", color="orange", label="Óptimo")
    ax2.set_title("Costo unitario por mL")
    ax2.set_xlabel("Volumen (L)")
    ax2.set_ylabel("Costo ($/mL)")
    ax2.grid(True)
    ax2.legend()

    st.pyplot(fig2)
    st.subheader("Verificación de condiciones KKT")
    st.dataframe(vol["kkt_df"], use_container_width=True)

with tab3:
    st.subheader("Registro de control fisicoquímico del lote")
    with st.form("form_lote"):
        c1, c2, c3, c4 = st.columns(4)
        lote_id = c1.text_input("Código de lote", value="LOTE-001")
        hora_obs = c2.number_input("Hora de muestreo (h)", value=5.5, min_value=0.0, step=0.25)
        ph_obs = c3.number_input("pH medido", value=4.65, min_value=3.0, max_value=7.5, step=0.05)
        acidez_d = c4.number_input("Acidez (°Dornic)", value=78.0, min_value=10.0, max_value=150.0, step=1.0)
        temp_c = st.number_input("Temperatura (°C)", value=42.0, min_value=2.0, max_value=60.0, step=0.5)
        enviado = st.form_submit_button("Registrar lectura")

    if enviado:
        st.success(
            f"Lectura registrada para **{lote_id}** a las **{hora_obs:.2f} h**: "
            f"pH = {ph_obs:.2f}, Acidez = {acidez_d:.1f} °D, Temp = {temp_c:.1f} °C."
        )
