"""Carga la ley y la parte en artículos.

El chunking es la decisión más subestimada de un RAG. Cortar el texto cada N
caracteres es fácil, pero parte artículos por la mitad y mezcla temas. Una ley
ya viene con su propia unidad de sentido: el artículo. Así que cortamos por ahí.

La Ley 27.802 tiene una trampa: casi todos sus artículos dicen "Sustitúyese el
artículo 245 de la Ley de Contrato de Trabajo por el siguiente: Artículo 245:
...". O sea, hay artículos *adentro* de artículos. Si cortás por cualquier
"Artículo N", terminás con el texto nuevo del art. 245 de la LCT separado de la
frase que dice de dónde viene. Acá distinguimos los dos casos:

  - "Artículo 51.- ..."  (guion o punto)  -> artículo de la Ley 27.802
  - "Artículo 245: ..."  (dos puntos)     -> texto que esa ley mete en otra ley

y guardamos en cada chunk qué artículo de qué ley modifica, para poder citarlo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

RUTA_LEY = Path(__file__).resolve().parent.parent / "data" / "ley-27802.md"

# "Artículo 51.-", "Artículo 1°-", "Artículo 5º-", "Artículo 92 bis.-"
_ARTICULO_PROPIO = re.compile(
    # Sin IGNORECASE a propósito: "artículo 47." en minúscula es una cita dentro
    # de otro artículo, no el comienzo de uno nuevo.
    r"^Art[íi]culo\s+(\d+(?:\s*(?:bis|ter|quater))?)\s*[°º]?\s*(?:\.\s*-|-|–|\.)\s*",
)
_TITULO = re.compile(r"^T[ÍI]TULO\s+([IVXL]+)$", re.IGNORECASE)
_CAPITULO = re.compile(r"^Cap[íi]tulo\s+([IVXL]+)$", re.IGNORECASE)
# "Sustitúyese el artículo 245 de la Ley de Contrato de Trabajo ..."
_MODIFICA = re.compile(
    r"(Sustit[úu]yese|Incorp[óo]rase|Der[óo]gase|Modif[íi]case)\s+(?:como\s+)?"
    r"(?:el\s+)?(?:art[íi]culo|inciso[s]?)\s+([\w°º ]+?)\s+(?:de\s+la|a\s+la|del)\s+"
    r"((?:Ley|ley|Régimen|R[ée]gimen)[^,:]{0,80}?)(?:,|\s+y\s+sus|\s+por\s+el|:)",
)


@dataclass
class Articulo:
    numero: str  # número dentro de la Ley 27.802, ej. "51"
    texto: str  # texto completo del artículo, en una sola pieza
    titulo: str = ""  # ej. "TÍTULO I - Modificaciones a la Ley de Contrato de Trabajo"
    capitulo: str = ""
    modifica: str = ""  # ej. "artículo 245 de la Ley de Contrato de Trabajo"
    extra: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"Art. {self.numero}"

    @property
    def cita(self) -> str:
        """Cómo lo mostramos al usuario."""
        base = f"Art. {self.numero}, Ley 27.802"
        return f"{base} (modifica el {self.modifica})" if self.modifica else base

    def texto_para_indexar(self) -> str:
        """Lo que ven los buscadores: el contexto ayuda a encontrar el artículo."""
        partes = [self.titulo, self.capitulo, self.cita, self.texto]
        return "\n".join(p for p in partes if p)


def _limpiar_lineas(markdown: str) -> list[str]:
    """El markdown de origen corta cada renglón del Boletín Oficial en un párrafo
    y a veces marca como título un renglón cualquiera. Lo normalizamos a líneas
    de texto plano sin marcas."""
    cuerpo = markdown.split("---", 2)[2] if markdown.startswith("---") else markdown
    lineas = []
    for linea in cuerpo.splitlines():
        linea = re.sub(r"^#+\s*", "", linea).replace("**", "").strip()
        if linea and linea != "[IMG]":
            lineas.append(linea)
    return lineas


def cargar_articulos(ruta: Path = RUTA_LEY) -> list[Articulo]:
    lineas = _limpiar_lineas(ruta.read_text(encoding="utf-8"))

    articulos: list[Articulo] = []
    titulo = capitulo = ""
    actual: Articulo | None = None
    buffer: list[str] = []

    def cerrar() -> None:
        if actual is not None:
            actual.texto = " ".join(buffer).strip()
            m = _MODIFICA.search(actual.texto[:400])
            if m:
                ley = m.group(3)
                if "Contrato de Trabajo" in ley:
                    ley = "Ley de Contrato de Trabajo"
                ley = re.sub(r"\s+y\s+su[s]?\s+modificatoria[s]?$", "", ley).strip()
                actual.modifica = re.sub(r"\s+", " ", f"art. {m.group(2).strip()} de la {ley}")
            articulos.append(actual)

    i = 0
    while i < len(lineas):
        linea = lineas[i]
        siguiente = lineas[i + 1] if i + 1 < len(lineas) else ""

        if _TITULO.match(linea):
            titulo = f"{linea} - {siguiente}" if not _ARTICULO_PROPIO.match(siguiente) else linea
            capitulo = ""
            i += 1 if _ARTICULO_PROPIO.match(siguiente) else 2
            continue
        if _CAPITULO.match(linea):
            capitulo = f"{linea} - {siguiente}" if not _ARTICULO_PROPIO.match(siguiente) else linea
            i += 1 if _ARTICULO_PROPIO.match(siguiente) else 2
            continue

        m = _ARTICULO_PROPIO.match(linea)
        if m:
            cerrar()
            actual = Articulo(numero=re.sub(r"\s+", " ", m.group(1)), texto="", titulo=titulo, capitulo=capitulo)
            buffer = [linea]
        elif actual is not None:
            buffer.append(linea)
        i += 1

    cerrar()
    return articulos


@dataclass
class Trozo:
    """Lo que realmente se indexa. Casi siempre es un artículo entero; sólo los
    artículos muy largos (el último trae un anexo enorme) se parten en varios
    trozos, y todos siguen apuntando al mismo artículo para la cita."""

    articulo: Articulo
    texto: str
    parte: int = 0


def partir_en_trozos(articulos: list[Articulo], max_chars: int = 2500) -> list[Trozo]:
    trozos: list[Trozo] = []
    for art in articulos:
        if len(art.texto) <= max_chars:
            trozos.append(Trozo(art, art.texto))
            continue
        oraciones = re.split(r"(?<=[.;:])\s+", art.texto)
        actual, parte = "", 0
        for o in oraciones:
            if actual and len(actual) + len(o) > max_chars:
                trozos.append(Trozo(art, actual.strip(), parte))
                actual, parte = "", parte + 1
            actual += " " + o
        if actual.strip():
            trozos.append(Trozo(art, actual.strip(), parte))
    return trozos


if __name__ == "__main__":
    arts = cargar_articulos()
    print(f"{len(arts)} artículos")
    for a in arts:
        print(a.cita)
