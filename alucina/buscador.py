"""Búsqueda híbrida: palabras clave (BM25) + significado (embeddings) + reranking.

¿Por qué las tres cosas?

- BM25 encuentra coincidencias exactas: "artículo 245", "FAL", "RIMI". Los
  embeddings suelen fallar con siglas y números.
- Los embeddings encuentran sinónimos y paráfrasis: "me echaron" ~ "despido".
  BM25 no sabe que son lo mismo.
- Ninguno de los dos lee la pregunta y el artículo *juntos*. El reranker
  (un cross-encoder) sí: recibe el par (pregunta, artículo) y puntúa qué tan bien
  uno responde al otro. Es más lento, así que sólo lo corremos sobre los mejores
  candidatos de los dos primeros.

Las dos listas se combinan con Reciprocal Rank Fusion (RRF): no hace falta
normalizar puntajes que viven en escalas distintas, sólo usa la posición.
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .documento import Trozo, cargar_articulos, partir_en_trozos

MODELO_EMBEDDINGS = os.getenv("ALUCINA_EMBEDDINGS", "intfloat/multilingual-e5-small")
MODELO_RERANKER = os.getenv("ALUCINA_RERANKER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
CACHE = Path(__file__).resolve().parent.parent / ".cache"

_STOPWORDS = set(
    """a al algo ante antes como con contra cual cuando de del desde donde durante e el ella ellas ellos
    en entre era es esa ese eso esta este esto fue ha hay la las le les lo los mas me mi muy no nos o
    os para pero por que quien se sea segun ser si sin sobre son su sus te tiene tu un una uno unos y ya
    cuanto cuantos cuanta cuantas puede pueden debe deben""".split()
)


def _normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


def tokenizar(texto: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", _normalizar(texto))
    return [t for t in tokens if t not in _STOPWORDS]


@dataclass
class Resultado:
    trozo: Trozo
    puntaje: float  # puntaje del reranker (o de RRF si no hay reranker)
    rank_bm25: int | None = None
    rank_denso: int | None = None


class Buscador:
    def __init__(self, trozos: list[Trozo] | None = None, usar_denso: bool = True, usar_reranker: bool = True):
        self.trozos = trozos or partir_en_trozos(cargar_articulos())
        textos = [self._texto_indexado(t) for t in self.trozos]

        self.bm25 = BM25Okapi([tokenizar(t) for t in textos])

        self.embedder = None
        self.matriz = None
        if usar_denso:
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer(MODELO_EMBEDDINGS)
            self.matriz = self._embeddings_con_cache(textos)

        self.reranker = None
        if usar_reranker:
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(MODELO_RERANKER)

    @staticmethod
    def _texto_indexado(t: Trozo) -> str:
        a = t.articulo
        return "\n".join(p for p in [a.titulo, a.capitulo, a.cita, t.texto] if p)

    def _embeddings_con_cache(self, textos: list[str]) -> np.ndarray:
        """Calcular los embeddings de toda la ley tarda un rato: los guardamos."""
        firma = hashlib.sha1(("\n".join(textos) + MODELO_EMBEDDINGS).encode()).hexdigest()[:12]
        ruta = CACHE / f"embeddings-{firma}.npy"
        if ruta.exists():
            return np.load(ruta)
        # Los modelos e5 esperan el prefijo "passage: " en documentos y "query: " en preguntas.
        matriz = self.embedder.encode(
            [f"passage: {t}" for t in textos], normalize_embeddings=True, show_progress_bar=True
        )
        CACHE.mkdir(exist_ok=True)
        np.save(ruta, matriz)
        return matriz

    def _ranking_bm25(self, pregunta: str, n: int) -> list[int]:
        puntajes = self.bm25.get_scores(tokenizar(pregunta))
        return [int(i) for i in np.argsort(-puntajes)[:n] if puntajes[i] > 0]

    def _ranking_denso(self, pregunta: str, n: int) -> list[int]:
        q = self.embedder.encode([f"query: {pregunta}"], normalize_embeddings=True)[0]
        similitud = self.matriz @ q
        return [int(i) for i in np.argsort(-similitud)[:n]]

    def buscar(
        self,
        pregunta: str,
        k: int = 5,
        candidatos: int = 30,
        fuentes: tuple[str, ...] = ("bm25", "denso"),
        rerank: bool = True,
    ) -> list[Resultado]:
        """`fuentes` y `rerank` existen para el eval: permiten medir cuánto
        aporta cada pieza por separado."""
        listas = {}
        if "bm25" in fuentes:
            listas["bm25"] = self._ranking_bm25(pregunta, candidatos)
        if "denso" in fuentes and self.embedder is not None:
            listas["denso"] = self._ranking_denso(pregunta, candidatos)

        # Reciprocal Rank Fusion: cada lista aporta 1 / (60 + posición).
        fusion: dict[int, float] = {}
        for ranking in listas.values():
            for pos, i in enumerate(ranking):
                fusion[i] = fusion.get(i, 0.0) + 1.0 / (60 + pos + 1)
        ids = sorted(fusion, key=fusion.get, reverse=True)[:candidatos]
        if not ids:
            return []

        if rerank and self.reranker is not None:
            pares = [(pregunta, self._texto_indexado(self.trozos[i])) for i in ids]
            puntajes = [float(p) for p in self.reranker.predict(pares)]
        else:
            puntajes = [fusion[i] for i in ids]

        def pos(lista: str, i: int) -> int | None:
            r = listas.get(lista, [])
            return r.index(i) + 1 if i in r else None

        resultados = [
            Resultado(self.trozos[i], s, pos("bm25", i), pos("denso", i)) for i, s in zip(ids, puntajes)
        ]
        resultados.sort(key=lambda r: r.puntaje, reverse=True)

        # Un artículo largo puede aparecer partido en varios trozos: nos quedamos
        # con el mejor de cada artículo para no gastar contexto en repetidos.
        vistos, unicos = set(), []
        for r in resultados:
            clave = r.trozo.articulo.numero
            if clave not in vistos:
                vistos.add(clave)
                unicos.append(r)
        return unicos[:k]
