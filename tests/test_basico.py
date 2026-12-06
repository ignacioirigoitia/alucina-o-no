"""Tests que corren sin API key y sin bajar modelos."""

import json

import pytest

from alucina import respuestas
from alucina.buscador import Buscador, tokenizar
from alucina.documento import cargar_articulos, partir_en_trozos


@pytest.fixture(scope="module")
def articulos():
    return cargar_articulos()


@pytest.fixture(scope="module")
def buscador():
    return Buscador(usar_denso=False, usar_reranker=False)


def test_la_ley_tiene_218_articulos_sin_repetir(articulos):
    numeros = [a.numero for a in articulos]
    assert len(numeros) == 218
    assert numeros == [str(i) for i in range(1, 219)]


def test_no_confunde_el_articulo_que_se_sustituye_con_uno_nuevo(articulos):
    art51 = articulos[50]
    assert art51.numero == "51"
    assert art51.modifica == "art. 245 de la Ley de Contrato de Trabajo"
    # El texto nuevo del art. 245 queda adentro del art. 51, no como chunk aparte.
    assert "Indemnización por antigüedad o despido" in art51.texto


def test_los_articulos_largos_se_parten_pero_siguen_citando_igual(articulos):
    trozos = partir_en_trozos(articulos)
    assert all(len(t.texto) <= 3000 for t in trozos)
    assert {t.articulo.numero for t in trozos} == {a.numero for a in articulos}


def test_tokenizar_ignora_tildes_y_stopwords():
    assert tokenizar("¿Cuál es la indemnización?") == ["indemnizacion"]


def test_bm25_encuentra_el_articulo_de_indemnizacion(buscador):
    resultados = buscador.buscar("tope de la indemnización por despido")
    assert resultados[0].trozo.articulo.numero == "51"


def test_verifica_citas_reales_y_marca_las_inventadas(buscador, monkeypatch):
    falsa = {
        "encontrado": True,
        "respuesta": "No más del 20%.",
        "citas": [
            {"articulo": "37", "texto_literal": "no podrá insumir en conjunto más del veinte por ciento (20%)"},
            {"articulo": "37", "texto_literal": "podrá descontarse hasta el cincuenta por ciento"},
        ],
    }
    monkeypatch.setattr(respuestas, "_pedir", lambda *a, **k: json.dumps(falsa))
    r = respuestas.responder_con_rag("porcentaje máximo de retención por adelanto de remuneraciones", buscador)
    assert [c.verificada for c in r.citas] == [True, False]
    assert "art. 133" in r.citas[0].referencia
