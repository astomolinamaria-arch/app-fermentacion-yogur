from datetime import datetime
import os
import smtplib
from email.message import EmailMessage

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from fpdf import FPDF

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

st.set_page_config(
    page_title="LactoSmart AI | Control Predictivo de Yogur",
    page_icon="🥛",
    layout="wide",
)

# --- Estilos CSS personalizados para apariencia SaaS vendible ---
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0F766E 0%, #0369A1 55%, #1E3A8A 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 25px rgba(15, 118, 110, 0.22);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-bottom: 0.5rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0.2rem 0 0.4rem 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 1rem;
        opacity: 0.92;
        margin: 0;
    }
    .kpi-card {
        background: white;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        border-left: 6px solid #0F766E;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        margin-bottom: 0.8rem;
    }
    .kpi-card.blue { border-left-color: #0284C7; }
    .kpi-card.amber { border-left-color: #D97706; }
    .kpi-card.purple { border-left-color: #7C3AED; }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 700;
        color: #475569;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-delta {
        font-size: 0.84rem;
        font-weight: 600;
        color: #0F766E;
        margin-top: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Banner comercial ---
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">PLATAFORMA AGROINDUSTRIAL INTELIGENTE • IA + BIOPROCESOS</div>
        <div class="hero-title">🥛 LactoSmart AI — Control Predictivo y Rentabilidad de Lote</div>
        <p class="hero-sub">
            Optimiza el momento exacto de enfriamiento mediante cinética microbiana híbrida (RK4 + Bootstrap)
            y maximiza la utilidad por lote respetando la capacidad física de tu biorreactor.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Barra lateral ---
st.sidebar.markdown("## ⚙️ Configuración de Planta")
st.sidebar.subheader("1. Cinética microbiana")
X0 = st.sidebar.number_input("Biomasa inicial X0 (g/L)", value=0.5, min_value=0.01, step=0.1)
K = st.sidebar.number_input("Capacidad máxima K (g/L)", value=8.0, min_value=1.0, step=0.5)
mu_teorico = st.sidebar.number_input("Tasa teórica mu (h⁻¹)", value=0.65, min_value=0.05, step=0.01)
X_obj = st.sidebar.number_input("Biomasa objetivo (g/L)", value=6.0, min_value=0.1, step=0.5)
t_final = st.sidebar.number_input("Tiempo de simulación (h)", value=8.0, min_value=1.0, step=0.5)
h_rk4 = st.sidebar.selectbox("Paso RK4 para pronóstico (h)", options=[0.25, 0.5, 1.0], index=0)
n_boot = st.sidebar.number_input("Réplicas Bootstrap", value=500, min_value=100, max_value=2000, step=50)
ruido_std = st.sidebar.number_input("Ruido gaussiano sigma (g/L)", value=0.12, min_value=0.0, max_value=1.0, step=0.02)

st.sidebar.subheader("2. Operación y costos del reactor")
V_max = st.sidebar.number_input("Volumen máximo V_max (L)", value=12.0, min_value=1.0, step=0.5)
V_real = st.sidebar.number_input("Volumen actual V_real (L)", value=7.5, min_value=0.1, step=0.5)
a = st.sidebar.number_input("Costo cuadrático a", value=0.15, min_value=0.0, step=0.01)
b = st.sidebar.number_input("Costo variable b ($/L)", value=1.20, min_value=0.0, step=0.1)
c = st.sidebar.number_input("Costo fijo c ($)", value=5.00, min_value=0.0, step=0.5)
p = st.sidebar.number_input("Precio de venta p ($/L)", value=4.50, min_value=0.1, step=0.1)

if not (X0 < X_obj < K):
    st.warning("Ajusta la biomasa objetivo para que cumpla: X0 < objetivo < K.")
    st.stop()

# --- Cálculos del modelo ---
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

# --- Tarjetas KPI personalizadas (sin textos cortados) ---
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Tasa μ Calibrada</div>
            <div class="kpi-value">{cal['mu_estimado']:.5f} h⁻¹</div>
            <div class="kpi-delta">Dif. vs teórico: {cal['mu_estimado'] - mu_teorico:+.5f} h⁻¹</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    t_txt = f"{t_est_rk4:.4f} h" if t_est_rk4 else "No alcanzado"
    st.markdown(
        f"""
        <div class="kpi-card blue">
            <div class="kpi-label">Tiempo Estimado (RK4)</div>
            <div class="kpi-value">{t_txt}</div>
            <div class="kpi-delta">Analítico teórico: {t_teo:.4f} h</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="kpi-card amber">
            <div class="kpi-label">Ventana Enfriamiento (IC 95%)</div>
            <div class="kpi-value">{boot['li_95']:.3f} – {boot['ls_95']:.3f} h</div>
            <div class="kpi-delta">{int(n_boot)} remuestreos Bootstrap</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""
        <div class="kpi-card purple">
            <div class="kpi-label">Volumen Óptimo Sugerido</div>
            <div class="kpi-value">{vol['V_scipy']:.2f} L</div>
            <div class="kpi-delta">+{vol['utilidad_opt'] - vol['utilidad_real']:.2f} $ utilidad vs. actual</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.info(
    "🔬 **Protocolo de inocuidad y calidad:** La biomasa estimada y la ventana Bootstrap son indicadores "
    "predictivos de apoyo. Confirma siempre **pH, acidez titulable (°Dornic) y temperatura** antes de detener la fermentación."
)


# --- Función generadora del Reporte PDF ---
def generar_pdf_reporte(datos_lote):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Encabezado con color corporativo
    pdf.set_fill_color(15, 118, 110)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, "LactoSmart AI - Reporte Tecnico de Fermentacion", ln=True, align="L")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        f"Fecha de emision: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Lote: {datos_lote['lote_id']}",
        ln=True,
        align="L",
    )
    pdf.ln(10)

    def seccion(titulo):
        pdf.set_text_color(15, 118, 110)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, titulo, ln=True)
        pdf.set_draw_color(15, 118, 110)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(3)
        pdf.set_text_color(20, 20, 20)
        pdf.set_font("Helvetica", "", 10)

    def fila(clave, valor):
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(95, 7, clave, border=1)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(95, 7, str(valor), border=1, ln=True)

    seccion("1. Parametros de Entrada del Proceso")
    fila("Biomasa inicial (X0)", f"{X0:.2f} g/L")
    fila("Capacidad maxima microbiana (K)", f"{K:.2f} g/L")
    fila("Tasa teorica de crecimiento (mu)", f"{mu_teorico:.4f} h^-1")
    fila("Biomasa objetivo", f"{X_obj:.2f} g/L")
    fila("Paso de integracion RK4 / Simulación", f"h = {h_rk4} h | T = {t_final} h")
    fila("Volumen actual vs. Capacidad reactor", f"{V_real:.2f} L / {V_max:.2f} L")
    fila("Parametros economicos (a, b, c, p)", f"a={a}, b=${b}/L, c=${c}, p=${p}/L")
    pdf.ln(5)

    seccion("2. Resultados Cineticos e Incertidumbre (IA + EDO)")
    fila("Tasa mu calibrada (SciPy)", f"{cal['mu_estimado']:.5f} h^-1")
    fila("Error de validacion en prueba (RMSE)", f"{cal['rmse_test']:.5f} g/L")
    fila("Tiempo estimado al objetivo (RK4)", f"{t_est_rk4:.4f} horas" if t_est_rk4 else "No alcanzado")
    fila("Intervalo de confianza 95% (Bootstrap)", f"{boot['li_95']:.4f} a {boot['ls_95']:.4f} horas ({int(n_boot)} repl.)")
    pdf.ln(5)

    seccion("3. Optimizacion Economica del Volumen (Lagrange / KKT)")
    fila("Volumen optimo sugerido", f"{vol['V_scipy']:.2f} L")
    fila("Utilidad actual vs. Utilidad optima", f"${vol['utilidad_real']:.2f}  -->  ${vol['utilidad_opt']:.2f}")
    fila("Costo unitario actual vs. optimo", f"${vol['costo_unitario_real']:.4f}/L  -->  ${vol['costo_unitario_opt']:.4f}/L")
    fila("Multiplicador de Lagrange (lambda*)", f"{vol['lambda_opt']:.4f}")
    pdf.ln(5)

    seccion("4. Registro Fisicoquimico de Planta")
    fila("Codigo de lote", datos_lote["lote_id"])
    fila("Hora de muestreo / Temperatura", f"{datos_lote['hora']:.2f} h  |  {datos_lote['temp']:.1f} C")
    fila("pH medido / Acidez titulable", f"pH {datos_lote['ph']:.2f}  |  {datos_lote['acidez']:.1f} Dornic")
    pdf.ln(5)

    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(80, 80, 80)
    pdf.multi_cell(
        0,
        5,
        "Nota tecnica: La biomasa calculada es un indicador complementario de apoyo operativo y no sustituye las mediciones directas de pH, acidez titulable y temperatura en planta.",
    )

    return bytes(pdf.output())


# --- Función de envío por SMTP (Gmail) ---
def enviar_correo_pdf(destinatario, asunto, cuerpo, pdf_bytes, nombre_archivo):
    remitente = st.secrets.get("EMAIL_REMITENTE", os.getenv("EMAIL_REMITENTE", ""))
    clave_app = st.secrets.get("EMAIL_APP_PASSWORD", os.getenv("EMAIL_APP_PASSWORD", ""))

    if not remitente or not clave_app:
        return False, "Falta configurar EMAIL_REMITENTE y EMAIL_APP_PASSWORD en Secrets de Streamlit."

    msg = EmailMessage()
    msg["Subject"] = asunto
    msg["From"] = remitente
    msg["To"] = destinatario
    msg.set_content(cuerpo)
    msg.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename=nombre_archivo)

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(remitente, clave_app)
            smtp.send_message(msg)
        return True, f"Reporte PDF enviado correctamente a {destinatario}."
    except Exception as e:
        return False, f"No se pudo enviar el correo: {e}"


# --- Pestañas principales ---
tab1, tab2, tab3 = st.tabs(
    [
        "📈 Cinética y Ventana Bootstrap",
        "💰 Rentabilidad y Volumen (KKT)",
        "📄 Reporte PDF y Envío por Correo",
    ]
)

with tab1:
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    t_grid = np.linspace(0, t_final, 300)
    ax.plot(t_grid, solucion_analitica(t_grid, X0=X0, K=K, mu=cal["mu_estimado"]), color="#0F766E", lw=2.5, label="Curva calibrada (SciPy)")
    ax.plot(t_rk4, X_rk4, "--", color="#0284C7", lw=2, label=f"Pronóstico RK4 (h={h_rk4})")
    ax.scatter(cal["t_train"], cal["X_train"], color="#1E3A8A", s=45, label="Datos entrenamiento (train)")
    ax.scatter(cal["t_test"], cal["X_test"], color="#E11D48", marker="X", s=70, label="Datos prueba (test)")
    ax.axhline(X_obj, linestyle=":", color="#D97706", lw=2, label=f"Objetivo: {X_obj} g/L")
    ax.axvspan(boot["li_95"], boot["ls_95"], color="#F59E0B", alpha=0.18, label="IC 95% Bootstrap")
    ax.set_xlabel("Tiempo de fermentación (horas)")
    ax.set_ylabel("Biomasa bacteriana (g/L)")
    ax.set_title("Simulación Híbrida de Crecimiento Microbiano en Yogur")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(f"Validación en test (RMSE: {cal['rmse_test']:.5f} g/L)")
        st.dataframe(cal["tabla_validacion"].round(4), use_container_width=True)
    with col_b:
        st.subheader("Convergencia RK3 vs. RK4")
        st.dataframe(tabla_convergencia(t_final=t_final, X0=X0, K=K, mu=mu_teorico), use_container_width=True)

with tab2:
    V_grid = np.linspace(0.5, max(V_max * 1.15, vol["V_scipy"] * 1.1), 300)
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(V_grid, vol["utilidad_fn"](V_grid), color="#0F766E", lw=2.5, label="Utilidad U(V)")
    ax1.axvline(V_real, linestyle="--", color="#E11D48", lw=2, label=f"Real ({V_real} L)")
    ax1.axvline(vol["V_scipy"], linestyle=":", color="#D97706", lw=2.5, label=f"Óptimo ({vol['V_scipy']:.2f} L)")
    ax1.axvspan(V_max, V_grid.max(), alpha=0.15, color="gray", label="Capacidad excedida")
    ax1.set_title("Maximización de Utilidad por Lote")
    ax1.set_xlabel("Volumen de llenado (L)")
    ax1.set_ylabel("Utilidad ($)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(V_grid, vol["costo_unitario_fn"](V_grid) / 1000.0, color="#0369A1", lw=2.5, label="Costo unitario ($/mL)")
    ax2.axvline(V_real, linestyle="--", color="#E11D48", lw=2, label="Real")
    ax2.axvline(vol["V_scipy"], linestyle=":", color="#D97706", lw=2.5, label="Óptimo")
    ax2.set_title("Costo Unitario por Mililitro")
    ax2.set_xlabel("Volumen de operación (L)")
    ax2.set_ylabel("Costo ($/mL)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    st.pyplot(fig2)
    st.subheader("Validación Matemática de Condiciones KKT")
    st.dataframe(vol["kkt_df"], use_container_width=True)

with tab3:
    st.subheader("📋 Datos del Lote y Envío de Reporte Ejecutivo")
    col_f1, col_f2, col_f3, col_f4, col_f5 = st.columns(5)
    lote_id = col_f1.text_input("Código de lote", value="LOTE-001")
    hora_obs = col_f2.number_input("Hora muestreo (h)", value=5.5, min_value=0.0, step=0.25)
    ph_obs = col_f3.number_input("pH medido", value=4.65, min_value=3.0, max_value=7.5, step=0.05)
    acidez_d = col_f4.number_input("Acidez (°D)", value=78.0, min_value=10.0, max_value=150.0, step=1.0)
    temp_c = col_f5.number_input("Temp. (°C)", value=42.0, min_value=2.0, max_value=60.0, step=0.5)

    datos_lote = {
        "lote_id": lote_id,
        "hora": hora_obs,
        "ph": ph_obs,
        "acidez": acidez_d,
        "temp": temp_c,
    }
    pdf_bytes = generar_pdf_reporte(datos_lote)
    nombre_pdf = f"Reporte_{lote_id}_{datetime.now().strftime('%Y%m%d')}.pdf"

    st.download_button(
        label="⬇️ Descargar Reporte Completo en PDF",
        data=pdf_bytes,
        file_name=nombre_pdf,
        mime="application/pdf",
        use_container_width=True,
    )

    st.markdown("---")
    st.markdown("### 📧 Enviar este reporte PDF por correo electrónico")
    with st.form("form_correo"):
        correo_dest = st.text_input("Correo electrónico del destinatario", placeholder="cliente@planta-lactea.com")
        asunto_correo = st.text_input("Asunto", value=f"Reporte de Fermentación y Optimización - {lote_id}")
        mensaje_correo = st.text_area(
            "Mensaje adicional",
            value=(
                f"Hola,\n\nAdjunto el reporte técnico generado por LactoSmart AI para el lote {lote_id}.\n"
                f"- Ventana estimada de enfriamiento (IC 95%): {boot['li_95']:.4f} a {boot['ls_95']:.4f} h\n"
                f"- Volumen óptimo recomendado: {vol['V_scipy']:.2f} L (Utilidad estimada: ${vol['utilidad_opt']:.2f})\n\n"
                "Saludos cordiales."
            ),
            height=130,
        )
        btn_enviar = st.form_submit_button("Enviar PDF por Correo 🚀")

    if btn_enviar:
        if not correo_dest or "@" not in correo_dest:
            st.error("Ingresa un correo electrónico válido.")
        else:
            ok, msg_res = enviar_correo_pdf(correo_dest, asunto_correo, mensaje_correo, pdf_bytes, nombre_pdf)
            if ok:
                st.success(msg_res)
            else:
                st.warning(msg_res)
