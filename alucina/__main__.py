"""Demo: la misma pregunta, lado a lado, sin RAG y con RAG.

    python -m alucina "¿Me pueden pagar el sueldo en una billetera virtual?"
    python -m alucina              # modo interactivo
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from .buscador import Buscador
from .respuestas import RespuestaRAG, responder_con_rag, responder_sin_rag

consola = Console()


def panel_rag(r: RespuestaRAG) -> Panel:
    cuerpo = Text(r.respuesta + "\n")
    for c in r.citas:
        marca, estilo = ("✓ cita verificada", "green") if c.verificada else ("✗ cita NO encontrada en el texto", "red")
        cuerpo.append(f"\n{c.referencia or 'Art. ' + c.articulo}\n", style="bold")
        cuerpo.append(f"“{c.texto_literal}”\n", style="italic")
        cuerpo.append(f"{marca}\n", style=estilo)
    if not r.encontrado:
        cuerpo.append("\nEn vez de inventar, avisa que no está.", style="yellow")
    return Panel(cuerpo, title="[bold green]Con RAG[/]", border_style="green")


def comparar(pregunta: str, buscador: Buscador) -> None:
    consola.rule(f"[bold]{pregunta}")
    with consola.status("Preguntando a los dos..."), ThreadPoolExecutor(2) as pool:
        sin = pool.submit(responder_sin_rag, pregunta)
        con = pool.submit(responder_con_rag, pregunta, buscador)
        texto_sin, rag = sin.result(), con.result()
    consola.print(
        Columns(
            [Panel(texto_sin, title="[bold red]Sin RAG[/] (de memoria)", border_style="red"), panel_rag(rag)],
            equal=True,
            expand=True,
        )
    )
    encontrados = ", ".join(f"Art. {x.trozo.articulo.numero}" for x in rag.contexto)
    consola.print(f"[dim]Artículos que encontró el buscador: {encontrados}[/]\n")


def main() -> None:
    with consola.status("Cargando la ley y los modelos de búsqueda..."):
        buscador = Buscador()
    if len(sys.argv) > 1:
        comparar(" ".join(sys.argv[1:]), buscador)
        return
    consola.print("Preguntá algo sobre la reforma laboral (Ley 27.802). Enter vacío para salir.\n")
    while pregunta := consola.input("[bold]> [/]").strip():
        comparar(pregunta, buscador)


if __name__ == "__main__":
    main()
