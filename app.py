from datetime import datetime
from email.message import EmailMessage
import os
import smtplib

from fpdf import FPDF
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from modelo_yogur import (
    RK4,
    bootstrap_tiempo_objetivo,
    calibrar_mu_sintetico,
    optimizar_volumen_kkt,
    solucion_analitica,
    tiempo_alcanzar_objetivo,
)

st.set_page_config(
    page_title="LactoSmart AI | Guía Simple de Fermentación",
    page_icon="🥛",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0F766E 0%, #0369A1 100%);
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0 0 0.3rem 0;
    }
    .hero-sub {
        font-size: 0.98rem;
        margin: 0;
        opacity: 0.95;
    }
    .kpi-card {
        background: white;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        border-left: 5px solid #0F766E;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.06);
        margin-bottom: 0.7rem;
    }
    .kpi-label {
        font-size: 0.85rem;
        font-weight: 700;
        color: #475569;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.15rem 0;
    }
    .kpi-help {
        font-size: 0.82rem;
        color: #0F766E;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🥛 LactoSmart AI — Control Fácil de Yogur</div>
        <p class="hero-sub">
            Revisa cuándo conviene enfriar tu lote, cuántos litros preparar para ganar más y genera tu reporte en PDF en segundos.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Barra lateral simple ---
st.sidebar.markdown("## 🛠️ Datos de tu proceso")
st.sidebar.caption("Puedes dejar los valores actuales y cambiar solo lo que necesites.")

X0 = st.sidebar.number_input("Cultivo inicial (g/L)", value=0.5, min_value=0.01, step=0.1)
K = st.sidebar.number_input("Crecimiento máximo del cultivo (g/L)", value=8.0, min_value=1.0, step=0.5)
mu_teorico = st.sidebar.number_input("Velocidad normal del cultivo (1/h)", value=0.65, min_value=0.05, step=0.01)
X_obj = st.sidebar.number_input("Punto listo para enfriar (g/L)", value=6.0, min_value=0.1, step=0.5)
t_final = st.sidebar.number_input("Horas totales a observar (h)", value=8.0, min_value=1.0, step=0.5)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🛢️ Tanque y costos")
V_max = st.sidebar.number_input("Capacidad máxima del tanque (L)", value=12.0, min_value=1.0, step=0.5)
V_real = st.sidebar.number_input("Litros que preparas hoy (L)", value=7.5, min_value=0.1, step=0.5)
b = st.sidebar.number_input("Costo por litro ($/L)", value=1.20, min_value=0.0, step=0.1)
c = st.sidebar.number_input("Costo fijo por lote ($)", value=5.00, min_value=0.0, step=0.5)
p = st.sidebar.number_input("Precio de venta por litro ($/L)", value=4.50, min_value=0.1, step=0.1)
a = st.sidebar.number_input("Gasto extra por volumen", value=0.15, min_value=0.0, step=0.01)

with st.sidebar.expander("Ajustes avanzados (opcional)"):
    h_rk4 = st.selectbox("Intervalo de cálculo (h)", options=[0.25, 0.5, 1.0], index=0)
    n_boot = st.number_input("Simulaciones de precisión", value=500, min_value=100, max_value=2000, step=50)
    ruido_std = st.number_input("Variación normal de medición", value=0.12, min_value=0.0, max_value=1.0, step=0.02)

if not (X0 < X_obj < K):
    st.warning("Revisa que 'Punto listo para enfriar' esté entre el 'Cultivo inicial' y el 'Crecimiento máximo'.")
    st.stop()

# --- Cálculos ---
cal = calibrar_mu_sintetico(t_final=t_final, ruido_std=ruido_std, X0=X0, K=K, mu_real=mu_teorico)
boot = bootstrap_tiempo_objetivo(cal["t_train"], cal["X_train"], X0=X0, K=K, X_obj=X_obj, n_boot=int(n_boot))
t_rk4, X_rk4 = RK4(h_rk4, t_final=t_final, X0=X0, K=K, mu=cal["mu_estimado"])
t_est_rk4 = tiempo_alcanzar_objetivo(t_rk4, X_rk4, objetivo=X_obj)
vol = optimizar_volumen_kkt(a=a, b=b, c=c, p=p, V_max=V_max, V_real=V_real)

# --- Resumen en 4 tarjetas claras ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Hora sugerida para enfriar</div>
            <div class="kpi-value">{boot['li_95']:.2f} a {boot['ls_95']:.2f} h</div>
            <div class="kpi-help">Rango recomendado con alta confianza</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    t_txt = f"{t_est_rk4:.2f} h" if t_est_rk4 else "Aún no llega"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Tiempo estimado al punto</div>
            <div class="kpi-value">{t_txt}</div>
            <div class="kpi-help">Velocidad ajustada: {cal['mu_estimado']:.2f} 1/h</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Litros ideales por lote</div>
            <div class="kpi-value">{vol['V_scipy']:.1f} L</div>
            <div class="kpi-help">Hoy usas {V_real:.1f} L (máx. {V_max:.1f} L)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    dif_util = vol["utilidad_opt"] - vol["utilidad_real"]
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Ganancia estimada ideal</div>
            <div class="kpi-value">${vol['utilidad_opt']:.2f}</div>
            <div class="kpi-help">Cambio vs. hoy: {dif_util:+.2f} $</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.info(
    "✅ **Importante en planta:** Usa estas horas y litros como guía. Antes de enfriar, revisa siempre **pH, acidez (°Dornic) y temperatura**."
)


def _limpiar_texto_pdf(texto: str) -> str:
    reemplazos = {
        "—": "-",
        "–": "-",
        "•": "*",
        "→": "->",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "μ": "mu",
        "σ": "sigma",
        "λ": "lambda",
        "°": " deg ",
        "≥": ">=",
        "≤": "<=",
    }
    for k, v in reemplazos.items():
        texto = texto.replace(k, v)
    return texto.encode("latin-1", errors="replace").decode("latin-1")


def generar_pdf_reporte(datos_lote):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_fill_color(15, 118, 110)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 12, _limpiar_texto_pdf("LactoSmart AI - Resumen del Lote"), ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        _limpiar_texto_pdf(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Lote: {datos_lote['lote_id']}"),
        ln=True,
    )
    pdf.ln(10)

    def fila(k_txt, v_txt):
        pdf.set_text_color(20, 20, 20)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(100, 7, _limpiar_texto_pdf(k_txt), border=1)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(90, 7, _limpiar_texto_pdf(str(v_txt)), border=1, ln=True)

    fila("Rango sugerido para enfriar", f"{boot['li_95']:.2f} a {boot['ls_95']:.2f} horas")
    fila("Tiempo estimado al punto objetivo", f"{t_est_rk4:.2f} horas" if t_est_rk4 else "Aun no alcanza")
    fila("Litros ideales por lote", f"{vol['V_scipy']:.2f} L (actual: {V_real:.2f} L)")
    fila("Ganancia actual vs. ideal", f"${vol['utilidad_real']:.2f}  -->  ${vol['utilidad_opt']:.2f}")
    fila("Medicion en planta", f"Hora {datos_lote['hora']:.2f} h | pH {datos_lote['ph']:.2f} | {datos_lote['acidez']:.1f} deg D | {datos_lote['temp']:.1f} deg C")
    return bytes(pdf.output())


def generar_manual_pdf() -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_fill_color(3, 105, 161)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 12, _limpiar_texto_pdf("LactoSmart AI - Guia Rapida de Uso"), ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _limpiar_texto_pdf("Manual sencillo para el dia a dia en planta"), ln=True)
    pdf.ln(10)

    pdf.set_text_color(20, 20, 20)
    pdf.set_font("Helvetica", "", 10)
    pasos = [
        "1. Revisa los datos de tu lote y tanque en la barra lateral izquierda.",
        "2. Mira los cuadros superiores para saber a que hora conviene enfriar y cuantos litros preparar.",
        "3. En 'Cuando enfriar', observa como avanza el cultivo hasta el punto de enfriamiento.",
        "4. En 'Ganancia y litros', compara cuanto ganas con tu volumen actual frente al volumen ideal.",
        "5. En 'Reporte y Manual', anota pH, acidez y temperatura, descarga el PDF o envialo por correo.",
        "6. Antes de enfriar el lote, confirma siempre en planta el pH, la acidez y la temperatura reales.",
    ]
    for p_txt in pasos:
        pdf.multi_cell(0, 6, _limpiar_texto_pdf(p_txt))
        pdf.ln(2)
    return bytes(pdf.output())


def enviar_correo_pdf(destinatario, asunto, cuerpo, pdf_bytes, nombre_archivo):
    remitente = st.secrets.get("EMAIL_REMITENTE", os.getenv("EMAIL_REMITENTE", ""))
    clave_app = st.secrets.get("EMAIL_APP_PASSWORD", os.getenv("EMAIL_APP_PASSWORD", ""))
    if not remitente or not clave_app:
        return False, "Aún no está configurado el correo de envío en Secrets."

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
        return True, f"Reporte enviado a {destinatario}."
    except Exception as e:
        return False, f"No se pudo enviar el correo: {e}"


tab1, tab2, tab3 = st.tabs(["⏱️ Cuándo enfriar", "💰 Ganancia y litros", "📄 Reporte y Manual"])

with tab1:
    st.markdown("### Avance estimado del cultivo")
    fig, ax = plt.subplots(figsize=(9, 4))
    t_grid = np.linspace(0, t_final, 250)
    ax.plot(t_grid, solucion_analitica(t_grid, X0=X0, K=K, mu=cal["mu_estimado"]), color="#0F766E", lw=2.5, label="Curva estimada")
    ax.plot(t_rk4, X_rk4, "--", color="#0284C7", lw=2, label="Proyección por tramos")
    ax.axhline(X_obj, linestyle=":", color="#D97706", lw=2, label=f"Punto de enfriamiento ({X_obj} g/L)")
    ax.axvspan(boot["li_95"], boot["ls_95"], color="#F59E0B", alpha=0.2, label="Ventana recomendada")
    ax.set_xlabel("Horas de fermentación")
    ax.set_ylabel("Nivel del cultivo (g/L)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)

with tab2:
    st.markdown("### Ganancia según los litros del lote")
    V_grid = np.linspace(0.5, max(V_max * 1.15, vol["V_scipy"] * 1.1), 250)
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    ax2.plot(V_grid, vol["utilidad_fn"](V_grid), color="#0F766E", lw=2.5, label="Ganancia estimada ($)")
    ax2.axvline(V_real, linestyle="--", color="#E11D48", lw=2, label=f"Litros actuales ({V_real} L)")
    ax2.axvline(vol["V_scipy"], linestyle=":", color="#D97706", lw=2.5, label=f"Litros ideales ({vol['V_scipy']:.1f} L)")
    ax2.axvspan(V_max, V_grid.max(), alpha=0.15, color="gray", label="Supera el tanque")
    ax2.set_xlabel("Litros por lote (L)")
    ax2.set_ylabel("Ganancia ($)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    st.pyplot(fig2)
    st.write(
        f"**Resumen simple:** Con **{V_real:.1f} L** ganas aprox. **${vol['utilidad_real']:.2f}**. "
        f"Con **{vol['V_scipy']:.1f} L** ganarías aprox. **${vol['utilidad_opt']:.2f}**."
    )

with tab3:
    st.markdown("### Registro rápido del lote")
    c_a, c_b, c_c, c_d, c_e = st.columns(5)
    lote_id = c_a.text_input("Código de lote", value="LOTE-001")
    hora_obs = c_b.number_input("Hora actual (h)", value=5.5, min_value=0.0, step=0.25)
    ph_obs = c_c.number_input("pH", value=4.65, min_value=3.0, max_value=7.5, step=0.05)
    acidez_d = c_d.number_input("Acidez (°D)", value=78.0, min_value=10.0, max_value=150.0, step=1.0)
    temp_c = c_e.number_input("Temperatura (°C)", value=42.0, min_value=2.0, max_value=60.0, step=0.5)

    datos_lote = {"lote_id": lote_id, "hora": hora_obs, "ph": ph_obs, "acidez": acidez_d, "temp": temp_c}
    pdf_bytes = generar_pdf_reporte(datos_lote)
    manual_bytes = generar_manual_pdf()
    nombre_pdf = f"Reporte_{lote_id}_{datetime.now().strftime('%Y%m%d')}.pdf"

    b1, b2 = st.columns(2)
    b1.download_button(
        "⬇️ Descargar Reporte del Lote (PDF)",
        data=pdf_bytes,
        file_name=nombre_pdf,
        mime="application/pdf",
        use_container_width=True,
    )
    b2.download_button(
        "📘 Descargar Guía Rápida (PDF)",
        data=manual_bytes,
        file_name="Guia_Rapida_LactoSmart.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

    st.markdown("---")
    st.markdown("### Enviar reporte por correo")
    with st.form("form_simple_correo"):
        correo_dest = st.text_input("Correo de destino", placeholder="ejemplo@correo.com")
        asunto_correo = st.text_input("Asunto", value=f"Reporte de yogur - {lote_id}")
        mensaje_correo = st.text_area(
            "Mensaje",
            value=f"Hola, adjunto el reporte del {lote_id}. Hora sugerida para enfriar: {boot['li_95']:.2f} a {boot['ls_95']:.2f} h.",
            height=90,
        )
        enviar_btn = st.form_submit_button("Enviar PDF por Correo 🚀")

    if enviar_btn:
        if not correo_dest or "@" not in correo_dest:
            st.error("Escribe un correo válido.")
        else:
            ok, res = enviar_correo_pdf(correo_dest, asunto_correo, mensaje_correo, pdf_bytes, nombre_pdf)
            st.success(res) if ok else st.warning(res)
