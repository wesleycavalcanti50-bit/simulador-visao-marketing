import os
import io
import base64
import numpy as np
from PIL import Image, ImageFilter
from flask import Flask, render_template, request

app = Flask(__name__)


def analisar_imagem_por_regras(img_pil: Image.Image) -> dict:
    """
    Simula um sistema de visão computacional baseado em regras heurísticas
    (cor, textura, contraste e geometria espacial), sem Deep Learning.
    """
    img = img_pil.convert("RGB").resize((240, 240))
    arr = np.asarray(img, dtype=np.float32)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # 1. Métricas básicas de cor, brilho e saturação
    brilho = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    max_rgb = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    delta_rgb = max_rgb - min_rgb
    saturacao = np.where(max_rgb == 0, 0, delta_rgb / (max_rgb + 1e-5))

    # 2. Bordas / textura via filtro da Pillow
    bordas_img = img.convert("L").filter(ImageFilter.FIND_EDGES)
    bordas = np.asarray(bordas_img, dtype=np.float32) / 255.0
    densidade_bordas = float(np.mean(bordas > 0.22))

    # Regiões espaciais
    terco_central = slice(60, 180)
    metade_inferior = slice(120, 240)

    # --- REGRA 1: PESSOA ---
    mascara_pele = (
        (r > 95) & (r < 248)
        & (g > 50) & (g < 215)
        & (b > 30) & (b < 180)
        & (r > g) & (g > b)
        & ((r - g) >= 10) & ((r - g) <= 80)
        & (saturacao >= 0.12) & (saturacao <= 0.62)
    )
    prop_pele_total = float(np.mean(mascara_pele))
    prop_pele_centro = float(np.mean(mascara_pele[terco_central, terco_central]))

    score_pessoa = min(100, int((prop_pele_centro * 1100) + (prop_pele_total * 900)))
    detectou_pessoa = (prop_pele_centro >= 0.01) or (prop_pele_total >= 0.007)

    # --- REGRA 2: CARRO / VEÍCULO ---
    bordas_inferior = float(np.mean(bordas[metade_inferior, :] > 0.25))
    tons_metalicos_neutros = float(
        np.mean((saturacao[metade_inferior, :] < 0.30) & (brilho[metade_inferior, :] < 0.82))
    )
    base_escura = float(np.mean(brilho[180:240, :] < 0.28))

    score_carro = min(
        100,
        int((bordas_inferior * 190) + (tons_metalicos_neutros * 55) + (base_escura * 55))
    )
    detectou_carro = (
        bordas_inferior >= 0.15
        and tons_metalicos_neutros >= 0.50
        and base_escura >= 0.15
    )

    # --- REGRA 3: ANIMAL ---
    tons_terrosos = (
        (r > 75) & (r < 205)
        & (g > 45) & (g < 170)
        & (b < 125)
        & (r >= g) & (g >= b)
        & (saturacao <= 0.68)
    )
    prop_terroso_centro = float(np.mean(tons_terrosos[terco_central, terco_central]))
    textura_central = float(np.mean(bordas[terco_central, terco_central] > 0.18))

    score_animal = min(100, int((prop_terroso_centro * 150) + (textura_central * 190)))
    detectou_animal = (
        prop_terroso_centro >= 0.20
        and textura_central >= 0.18
        and not detectou_pessoa
    )

    # --- REGRA 4: PRODUTO EM DESTAQUE ---
    borda_externa_var = float(np.std(brilho[:24, :]))
    centro_var = float(np.std(brilho[terco_central, terco_central]))
    textura_centro_produto = float(np.mean(bordas[terco_central, terco_central] > 0.20))
    saturacao_media = float(np.mean(saturacao))

    score_produto = min(
        100,
        int((textura_centro_produto * 210) + (saturacao_media * 95) + (centro_var * 110))
    )
    detectou_produto = (
        textura_centro_produto >= 0.16
        and (saturacao_media >= 0.22 or centro_var >= 0.18)
        and not detectou_carro
    )

    objetos = [
        {
            "nome": "Pessoa",
            "icone": "🧑",
            "detectado": detectou_pessoa,
            "confianca": score_pessoa,
            "regra": (
                f"Tons de pele filtrados no centro ({prop_pele_centro:.1%}) e total "
                f"({prop_pele_total:.1%}), com saturação controlada."
            ),
        },
        {
            "nome": "Carro / Veículo",
            "icone": "🚗",
            "detectado": detectou_carro,
            "confianca": score_carro,
            "regra": (
                f"Bordas inferiores ({bordas_inferior:.1%}), superfícies neutras/metálicas "
                f"({tons_metalicos_neutros:.1%}) e base escura ({base_escura:.1%})."
            ),
        },
        {
            "nome": "Animal",
            "icone": "🐾",
            "detectado": detectou_animal,
            "confianca": score_animal,
            "regra": (
                f"Tons naturais/terrosos centrais ({prop_terroso_centro:.1%}) e textura "
                f"orgânica ({textura_central:.1%})."
            ),
        },
        {
            "nome": "Produto em Destaque",
            "icone": "📦",
            "detectado": detectou_produto,
            "confianca": score_produto,
            "regra": (
                f"Detalhe/rótulo central ({textura_centro_produto:.1%}), saturação "
                f"({saturacao_media:.1%}) e contraste central (desvio={centro_var:.2f})."
            ),
        },
    ]

    return {
        "objetos": objetos,
        "metricas_gerais": {
            "brilho_medio": f"{float(np.mean(brilho)):.1%}",
            "saturacao_media": f"{saturacao_media:.1%}",
            "densidade_bordas": f"{densidade_bordas:.1%}",
            "dimensao_original": f"{img_pil.width}x{img_pil.height}px",
        },
    }


@app.route("/", methods=["GET", "POST"])
def index():
    resultado = None
    imagem_preview = None
    erro = None

    if request.method == "POST":
        arquivo = request.files.get("imagem")
        if not arquivo or arquivo.filename == "":
            erro = "Selecione uma imagem válida (JPG, PNG ou WEBP)."
        else:
            try:
                conteudo = arquivo.read()
                img_pil = Image.open(io.BytesIO(conteudo))
                resultado = analisar_imagem_por_regras(img_pil)

                buffer = io.BytesIO()
                img_pil.convert("RGB").save(buffer, format="JPEG", quality=85)
                img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                imagem_preview = f"data:image/jpeg;base64,{img_b64}"
            except Exception as e:
                erro = f"Erro ao processar a imagem: {str(e)}"

    return render_template(
        "index.html",
        resultado=resultado,
        imagem_preview=imagem_preview,
        erro=erro,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)