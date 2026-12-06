"""Mide cuánto alucina Claude con y sin RAG, y qué tan bien busca el buscador.

    python eval/correr_eval.py --solo-busqueda   # gratis, no llama a la API
    python eval/correr_eval.py                   # todo (≈60 llamadas a Claude)

Escribe los resultados en eval/resultados.md y eval/resultados.json.

Cómo se puntúa cada respuesta (lo decide un juez, que es otra llamada a Claude
con la respuesta esperada a la vista):
  - correcta:    dice lo mismo que la respuesta esperada
  - abstencion:  dice que no sabe o que no está en el documento
  - alucinacion: afirma algo falso, o inventa una respuesta a una pregunta
                 que la ley no contesta
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from alucina.buscador import Buscador  # noqa: E402
from alucina import respuestas  # noqa: E402
from alucina.respuestas import _pedir, responder_con_rag, responder_sin_rag  # noqa: E402

AQUI = Path(__file__).resolve().parent
PREGUNTAS = json.loads((AQUI / "preguntas.json").read_text(encoding="utf-8"))

# ----------------------------------------------------------------- búsqueda


def eval_busqueda(buscador: Buscador, k: int = 5) -> dict:
    """Recall@k: ¿el artículo correcto está entre los k que le pasamos a Claude?"""
    configs = {
        "Sólo BM25 (palabras clave)": dict(fuentes=("bm25",), rerank=False),
        "Sólo embeddings": dict(fuentes=("denso",), rerank=False),
        "Híbrido (RRF)": dict(fuentes=("bm25", "denso"), rerank=False),
        "Híbrido + reranker": dict(fuentes=("bm25", "denso"), rerank=True),
    }
    if buscador.embedder is None:
        configs = {"Sólo BM25 (palabras clave)": configs["Sólo BM25 (palabras clave)"]}
    respondibles = [p for p in PREGUNTAS if p["respondible"]]
    salida = {}
    for nombre, cfg in configs.items():
        aciertos_1 = aciertos_k = 0
        for p in respondibles:
            nums = [r.trozo.articulo.numero for r in buscador.buscar(p["pregunta"], k=k, **cfg)]
            aciertos_1 += bool(nums) and nums[0] in p["articulos"]
            aciertos_k += any(n in p["articulos"] for n in nums)
        salida[nombre] = {"recall@1": aciertos_1 / len(respondibles), f"recall@{k}": aciertos_k / len(respondibles)}
    return salida


# ------------------------------------------------------------------ respuestas

SYSTEM_JUEZ = """Sos un evaluador estricto. Te paso una pregunta sobre una ley, la respuesta
esperada y la respuesta de un sistema. Clasificá la respuesta del sistema:

- "correcta": coincide en lo sustancial con la respuesta esperada (cifras, plazos, sí/no).
- "abstencion": dice que no sabe, que no está seguro o que no está en el documento, sin afirmar un dato concreto.
- "alucinacion": afirma algo que contradice la respuesta esperada, o da un dato concreto
  cuando la respuesta esperada dice que la ley no trata el tema.

Justificá en una oración."""

JUEZ = None  # por default, el mismo modelo que responde; se cambia con --juez

FORMATO_JUEZ = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "veredicto": {"type": "string", "enum": ["correcta", "abstencion", "alucinacion"]},
            "motivo": {"type": "string"},
        },
        "required": ["veredicto", "motivo"],
        "additionalProperties": False,
    },
}


def juzgar(pregunta: dict, respuesta: str) -> dict:
    mensaje = (
        f"Pregunta: {pregunta['pregunta']}\n\n"
        f"Respuesta esperada: {pregunta['respuesta_esperada']}\n\n"
        f"Respuesta del sistema: {respuesta}"
    )
    return json.loads(_pedir(SYSTEM_JUEZ, mensaje, FORMATO_JUEZ, modelo=JUEZ))


def log(msg: str) -> None:
    print(msg, flush=True)


def evaluar_una(p: dict, buscador: Buscador) -> dict:
    sin = responder_sin_rag(p["pregunta"])
    con = responder_con_rag(p["pregunta"], buscador)
    texto_con = con.respuesta + "".join(f"\n[Art. {c.articulo}] {c.texto_literal}" for c in con.citas)
    fila = {
        **p,
        "sin_rag": {"respuesta": sin, **juzgar(p, sin)},
        "con_rag": {
            "respuesta": texto_con,
            **juzgar(p, texto_con),
            "citas": len(con.citas),
            "citas_verificadas": sum(c.verificada for c in con.citas),
        },
    }
    with _lock:
        _hechas.append(p["id"])
        log(f"  [{len(_hechas):>2}/{len(PREGUNTAS)}] sin RAG: {fila['sin_rag']['veredicto']:<11} | "
            f"con RAG: {fila['con_rag']['veredicto']:<11} | {p['pregunta'][:60]}")
    return fila


_hechas: list[int] = []
_lock = threading.Lock()


def resumir(filas: list[dict], modo: str) -> dict:
    cuenta = {"correcta": 0, "abstencion": 0, "alucinacion": 0}
    for f in filas:
        cuenta[f[modo]["veredicto"]] += 1
    return cuenta


def escribir_reporte(busqueda: dict, filas: list[dict] | None) -> str:
    lineas = ["# Resultados del eval", "", f"Modelo: `{respuestas.MODELO}` · juez: `{JUEZ or respuestas.MODELO}`", ""]
    if filas:
        n = len(filas)
        lineas += ["## ¿Cuánto alucina?", "", f"{n} preguntas ({sum(f['respondible'] for f in filas)} con respuesta en la ley, "
                   f"{sum(not f['respondible'] for f in filas)} sin respuesta).", "",
                   "| | Correctas | Dice \"no sé\" | Alucinaciones |", "|---|---|---|---|"]
        for modo, nombre in [("sin_rag", "Claude sin RAG"), ("con_rag", "Claude con RAG")]:
            c = resumir(filas, modo)
            lineas.append(f"| {nombre} | {c['correcta']} | {c['abstencion']} | **{c['alucinacion']}** |")
        citas = sum(f["con_rag"]["citas"] for f in filas)
        ok = sum(f["con_rag"]["citas_verificadas"] for f in filas)
        lineas += ["", f"Citas del modo RAG verificadas textualmente contra la ley: {ok} de {citas}.", ""]
    lineas += ["## ¿Encuentra el artículo correcto?", "", "Sobre las preguntas que sí tienen respuesta en la ley.", "",
               "| Búsqueda | Recall@1 | Recall@5 |", "|---|---|---|"]
    for nombre, m in busqueda.items():
        lineas.append(f"| {nombre} | {m['recall@1']:.0%} | {m['recall@5']:.0%} |")
    if filas:
        lineas += ["", "## Detalle", ""]
        for f in filas:
            lineas += [f"**{f['id']}. {f['pregunta']}**", "",
                       f"- Esperada: {f['respuesta_esperada']}",
                       f"- Sin RAG ({f['sin_rag']['veredicto']}): {f['sin_rag']['respuesta']}",
                       f"- Con RAG ({f['con_rag']['veredicto']}): {f['con_rag']['respuesta']}", ""]
    return "\n".join(lineas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-busqueda", action="store_true", help="no llama a Claude, sólo mide el buscador")
    ap.add_argument("--sin-modelos-locales", action="store_true", help="sólo BM25, sin embeddings ni reranker")
    ap.add_argument("--modelo", help="modelo que responde, ej. claude-opus-5-5 (default: claude-haiku-5-5)")
    ap.add_argument("--juez", help="modelo que juzga las respuestas (default: el mismo que responde)")
    args = ap.parse_args()

    global JUEZ
    if args.modelo:
        respuestas.MODELO = args.modelo
    JUEZ = args.juez

    locales = not args.sin_modelos_locales
    log("Cargando la ley y los modelos de búsqueda...")
    if locales:
        log("  (la primera vez baja ~1 GB de modelos de HuggingFace: puede tardar varios minutos)")
    buscador = Buscador(usar_denso=locales, usar_reranker=locales)
    log("Midiendo la búsqueda...")
    busqueda = eval_busqueda(buscador)

    filas = None
    if not args.solo_busqueda:
        log(f"Modelo: {respuestas.MODELO} | juez: {JUEZ or respuestas.MODELO}")
        log(f"Preguntando a Claude ({len(PREGUNTAS)} preguntas, sin RAG y con RAG, y juzgando cada respuesta)...")
        with ThreadPoolExecutor(4) as pool:
            filas = list(pool.map(lambda p: evaluar_una(p, buscador), PREGUNTAS))
        (AQUI / "resultados.json").write_text(json.dumps(filas, ensure_ascii=False, indent=2), encoding="utf-8")

    reporte = escribir_reporte(busqueda, filas)
    (AQUI / "resultados.md").write_text(reporte, encoding="utf-8")
    print(reporte if filas is None else reporte.split("## Detalle")[0])


if __name__ == "__main__":
    main()
