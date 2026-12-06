"""Las dos formas de preguntar: Claude solo vs Claude con RAG.

Para que la comparación sea justa, a los dos modos se les dice lo mismo:
"si no sabés, decilo". La única diferencia es que el modo RAG recibe los
artículos que encontró el buscador y tiene que citarlos textualmente.

Las citas no se confían a ciegas: verificamos en código que el texto citado
exista de verdad en el artículo. Si el modelo inventa una cita, se marca.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field

import anthropic

from .buscador import Buscador, Resultado

# Haiku es el default porque cuesta una fracción de centavo por consulta: la idea es
# que cualquiera pueda clonar el repo y probarlo sin gastar. Los resultados del
# README se midieron con Opus (ALUCINA_MODELO=claude-opus-5-5).
MODELO = os.getenv("ALUCINA_MODELO", "claude-haiku-5-5")
EFFORT = os.getenv("ALUCINA_EFFORT", "medium")
LEY = "Ley 27.802 de Modernización Laboral de Argentina (B.O. 6 de marzo de 2026)"
NO_ENCONTRADO = "No lo encuentro en el documento."

# Modelos que aceptan reintento automático del lado del servidor si el modelo
# rechaza la pregunta por política. Haiku 5.5 no lo tiene.
_CON_FALLBACK = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}

_cliente: anthropic.Anthropic | None = None


def cliente() -> anthropic.Anthropic:
    global _cliente
    if _cliente is None:
        _cliente = anthropic.Anthropic()  # usa ANTHROPIC_API_KEY o `ant auth login`
    return _cliente


def _pedir(system: str, mensaje: str, formato: dict | None = None, modelo: str | None = None) -> str:
    """Una llamada a Claude, opcionalmente con salida JSON estructurada."""
    modelo = modelo or MODELO
    params = dict(
        model=modelo,
        max_tokens=4000,
        system=system,
        messages=[{"role": "user", "content": mensaje}],
        output_config={"effort": EFFORT, **({"format": formato} if formato else {})},
    )
    if modelo in _CON_FALLBACK:
        respuesta = cliente().beta.messages.create(
            **params, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
        )
    else:
        respuesta = cliente().messages.create(**params)
    if respuesta.stop_reason == "refusal":
        return "(El modelo no quiso responder esta pregunta.)"
    return "".join(b.text for b in respuesta.content if b.type == "text").strip()


# --- Modo 1: Claude solo ----------------------------------------------------

SYSTEM_SIN_RAG = f"""Respondés preguntas sobre la {LEY}.
Respondé en castellano rioplatense, en 2 a 4 oraciones, citando el artículo si lo sabés.
Si no sabés la respuesta o no estás seguro, decilo."""


def responder_sin_rag(pregunta: str) -> str:
    return _pedir(SYSTEM_SIN_RAG, pregunta)


# --- Modo 2: Claude con RAG ---------------------------------------------------

SYSTEM_CON_RAG = f"""Respondés preguntas sobre la {LEY} usando ÚNICAMENTE los artículos
que te paso entre etiquetas <articulo>. No uses lo que sepas de afuera.

Reglas:
- Si los artículos no alcanzan para responder, poné encontrado=false y respuesta="{NO_ENCONTRADO}".
  Es mejor decir que no está que adivinar.
- Si responden, poné encontrado=true, respondé en castellano rioplatense en 2 a 4 oraciones,
  y agregá al menos una cita.
- Cada cita lleva el número de artículo (el atributo numero) y un fragmento copiado
  TEXTUALMENTE del artículo, de no más de 40 palabras, que sostenga la respuesta."""

FORMATO_RAG = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "encontrado": {"type": "boolean"},
            "respuesta": {"type": "string"},
            "citas": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "articulo": {"type": "string"},
                        "texto_literal": {"type": "string"},
                    },
                    "required": ["articulo", "texto_literal"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["encontrado", "respuesta", "citas"],
        "additionalProperties": False,
    },
}


@dataclass
class Cita:
    articulo: str
    texto_literal: str
    verificada: bool
    referencia: str = ""  # ej. "Art. 51, Ley 27.802 (modifica el art. 245 de la LCT)"


@dataclass
class RespuestaRAG:
    respuesta: str
    encontrado: bool
    citas: list[Cita] = field(default_factory=list)
    contexto: list[Resultado] = field(default_factory=list)


def _comparable(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9%]+", " ", texto).strip()


def _armar_contexto(resultados: list[Resultado]) -> str:
    bloques = []
    for r in resultados:
        a = r.trozo.articulo
        bloques.append(f'<articulo numero="{a.numero}" referencia="{a.cita}">\n{r.trozo.texto}\n</articulo>')
    return "\n\n".join(bloques)


def responder_con_rag(pregunta: str, buscador: Buscador, k: int = 5) -> RespuestaRAG:
    resultados = buscador.buscar(pregunta, k=k)
    mensaje = f"{_armar_contexto(resultados)}\n\nPregunta: {pregunta}"
    datos = json.loads(_pedir(SYSTEM_CON_RAG, mensaje, FORMATO_RAG))

    por_numero = {r.trozo.articulo.numero: r for r in resultados}
    citas = []
    for c in datos["citas"]:
        numero = re.sub(r"[^\dA-Za-z ]", "", c["articulo"]).replace("Art", "").strip()
        r = por_numero.get(numero)
        ok = bool(r) and _comparable(c["texto_literal"]) in _comparable(r.trozo.articulo.texto)
        citas.append(Cita(numero, c["texto_literal"], ok, r.trozo.articulo.cita if r else ""))

    return RespuestaRAG(datos["respuesta"], datos["encontrado"], citas, resultados)
