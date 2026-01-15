from flask import Flask, request, send_file, send_from_directory, url_for
import cv2
import numpy as np
import os
import uuid
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

app = Flask(__name__)

# ==========================
# RUTAS BASE
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTADOS = os.path.join(BASE_DIR, "static", "resultados")
os.makedirs(RESULTADOS, exist_ok=True)

# ==========================
# FUNCIÓN NDVI
# ==========================
def analizar_ndvi(imagen):
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    ndvi = (gris.astype(float) / 255.0) * 2 - 1

    rangos = [
        (-1.000, -0.941, (119, 0, 0)),
        (-0.940, -0.824, (136, 0, 0)),
        (-0.823, -0.706, (153, 0, 0)),
        (-0.705, -0.588, (170, 0, 0)),
        (-0.587, -0.471, (187, 0, 0)),
        (-0.470, -0.353, (204, 0, 0)),
        (-0.352, -0.235, (221, 0, 0)),
        (-0.234, -0.118, (238, 0, 0)),
        (-0.117,  0.000, (255, 0, 0)),
        (0.010,  0.118, (255, 136, 0)),
        (0.119,  0.235, (255, 204, 0)),
        (0.236,  0.353, (255, 255, 0)),
        (0.354,  0.471, (204, 255, 0)),
        (0.472,  0.588, (0, 255, 0)),
        (0.589,  0.706, (0, 187, 0)),
        (0.707,  0.824, (0, 136, 0)),
        (0.825,  0.941, (0, 102, 0)),
        (0.942,  1.000, (0, 68, 0)),
    ]

    imagen_ndvi = np.zeros((*ndvi.shape, 3), dtype=np.uint8)

    total = ndvi.size
    saludable = moderado = severo = 0

    for minimo, maximo, color in rangos:
        m = (ndvi >= minimo) & (ndvi <= maximo)
        imagen_ndvi[m] = color

        if minimo >= 0.472:
            saludable += np.sum(m)
        elif minimo >= 0.119:
            moderado += np.sum(m)
        else:
            severo += np.sum(m)

    s = round(saludable / total * 100, 2)
    m = round(moderado / total * 100, 2)
    se = round(severo / total * 100, 2)

    if s > m and s > se:
        estado = "BUENO"
        reco = "Mantener manejo actual del cultivo."
    elif m > se:
        estado = "ESTRÉS MODERADO"
        reco = "Revisar riego, nutrición y plagas."
    else:
        estado = "ESTRÉS SEVERO"
        reco = "Aplicar medidas urgentes."

    return imagen_ndvi, s, m, se, estado, reco

# ==========================
# PDF (DESDE MEMORIA)
# ==========================
def generar_pdf(imagen_ndvi, datos, ruta_pdf):
    pdf = canvas.Canvas(ruta_pdf, pagesize=A4)
    ancho, alto = A4

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, alto - 50, "Reporte de Análisis NDVI")

    _, buffer = cv2.imencode(".png", imagen_ndvi)
    img_mem = BytesIO(buffer)

    pdf.drawImage(
        ImageReader(img_mem),
        50,
        alto - 420,
        width=400,
        preserveAspectRatio=True
    )

    pdf.setFont("Helvetica", 12)
    y = alto - 460

    textos = [
        f"Área saludable: {datos[0]} %",
        f"Estrés moderado: {datos[1]} %",
        f"Estrés severo: {datos[2]} %",
        f"Estado del cultivo: {datos[3]}",
        f"Recomendación: {datos[4]}"
    ]

    for t in textos:
        pdf.drawString(50, y, t)
        y -= 25

    pdf.save()

# ==========================
# RUTA PRINCIPAL (HTML EN RAÍZ)
# ==========================
@app.route("/", methods=["GET"])
def home():
    return send_from_directory(BASE_DIR, "index.html")

# ==========================
# PROCESAR IMAGEN
# ==========================
@app.route("/analizar", methods=["POST"])
def analizar():
    archivo = request.files["imagen"]
    uid = str(uuid.uuid4())

    imagen = cv2.imdecode(
        np.frombuffer(archivo.read(), np.uint8),
        cv2.IMREAD_COLOR
    )

    imagen_ndvi, s, m, se, estado, reco = analizar_ndvi(imagen)

    img_nombre = f"ndvi_{uid}.png"
    ruta_img = os.path.join(RESULTADOS, img_nombre)
    cv2.imwrite(ruta_img, imagen_ndvi)

    pdf_nombre = f"reporte_{uid}.pdf"
    ruta_pdf = os.path.join(RESULTADOS, pdf_nombre)
    generar_pdf(imagen_ndvi, (s, m, se, estado, reco), ruta_pdf)

    return {
        "imagen": url_for("static", filename=f"resultados/{img_nombre}"),
        "pdf": pdf_nombre,
        "saludable": s,
        "moderado": m,
        "severo": se,
        "estado": estado,
        "recomendacion": reco
    }

# ==========================
# DESCARGAR PDF
# ==========================
@app.route("/descargar_pdf/<nombre>")
def descargar_pdf(nombre):
    return send_file(
        os.path.join(RESULTADOS, nombre),
        as_attachment=True
    )

if __name__ == "__main__":
    app.run(debug=True)
