# ¿Alucina o no?

**La misma pregunta, dos veces. Una respuesta sale de la memoria de la IA. La otra, de leer la ley.**

"La IA alucina" es verdad: cuando no sabe algo, a veces no dice "no sé". Te contesta algo que suena perfecto y está mal. RAG (*Retrieval-Augmented Generation*) es la técnica que más se usa para frenar eso. Antes de responder, el sistema **busca** los fragmentos relevantes de tus documentos y le pide al modelo que conteste **sólo con eso**, citando de dónde lo sacó.

Esta demo usa la **Ley 27.802 de Modernización Laboral** (la reforma laboral de marzo 2026). Es un buen caso porque es nueva, larga (218 artículos), y está llena de cifras y plazos. Ahí es donde un modelo que responde de memoria se equivoca con más seguridad.

```
──────── ¿Mi empleador me puede pagar el sueldo en una billetera virtual? ────────
╭──────── Sin RAG (de memoria) ────────╮ ╭──────────────── Con RAG ────────────────╮
│ ...                                  │ │ No. El sueldo se paga únicamente por    │
│                                      │ │ acreditación en una cuenta sueldo...    │
│                                      │ │                                         │
│                                      │ │ Art. 35, Ley 27.802 (modifica el art.   │
│                                      │ │ 124 de la Ley de Contrato de Trabajo)   │
│                                      │ │ "únicamente mediante la acreditación en │
│                                      │ │ cuenta abierta a su nombre en entidad   │
│                                      │ │ bancaria..."                            │
│                                      │ │ ✓ cita verificada                       │
╰──────────────────────────────────────╯ ╰─────────────────────────────────────────╯
```

Y cuando la respuesta **no está** en la ley (por ejemplo, "¿cuántos días de vacaciones me tocan con 6 años de antigüedad?", que esta ley no modifica), el modo RAG responde *"No lo encuentro en el documento"* en vez de inventar.

## Resultados

Eval de 20 preguntas (14 que la ley responde y 6 trampa que no). Estos números se midieron con **Claude Opus 5.5** (`--modelo claude-opus-5-5`), respondiendo y juzgando. El repo usa Haiku por default para que probarlo sea casi gratis (ver [Costos](#costos)):

| | Correctas | Dice "no sé" | Alucinaciones |
|---|---|---|---|
| Claude sin RAG | 7 | 9 | **4** |
| Claude con RAG | 16 | 4 | **0** |

- **Las alucinaciones bajan de 4 a 0.** Sin RAG, 1 de cada 5 respuestas afirma algo falso con total seguridad.
- **Las 24 citas del modo RAG se verificaron textualmente contra la ley: 24 de 24.**
- Sin RAG, el modelo es bastante prudente (dice "no sé" 9 veces), pero cuando se anima, se equivoca 4 veces de 11. Con RAG casi duplica las respuestas correctas.
- Con RAG todavía dice "no sé" 4 veces. Para una ley prefiero eso a que invente, pero queda margen para mejorar la búsqueda (ver abajo). El detalle de cada respuesta está en `eval/resultados.md` cuando corrés el eval.

¿Encuentra el artículo correcto? (sobre las 14 preguntas con respuesta):

| Búsqueda | Recall@1 | Recall@5 |
|---|---|---|
| Sólo BM25 (palabras clave) | 79% | **100%** |
| Sólo embeddings | 79% | 86% |
| Híbrido (RRF) | 86% | 86% |
| Híbrido + reranker | **86%** | 93% |

Un resultado que no esperaba: **en esta ley, BM25 solo encuentra el artículo correcto entre los 5 primeros en el 100% de los casos, mejor que la búsqueda híbrida.** Tiene sentido: un texto legal usa vocabulario exacto y repetido ("indemnización", "preaviso", "vacaciones") y la gente pregunta con esas mismas palabras. Ahí las palabras clave rinden muchísimo, y un modelo de embeddings chico y multilingüe a veces mete ruido en la fusión. El híbrido con reranker gana en Recall@1 (pone el artículo correcto primero más seguido), pero se le escapa uno del top 5.

Dos aclaraciones. Con 14 preguntas, cada pregunta mueve 7 puntos, así que esto es una señal y no una conclusión. Y en otros documentos (mails, tickets, documentación escrita por distintas personas) los embeddings suelen aportar mucho más. La lección es medir antes de asumir que "híbrido siempre es mejor".

## Probarlo

Necesitás **Python 3.10 o más nuevo** y acceso a la API de Claude.

> En Mac, el `python3` que viene con el sistema es 3.9 y con ese no anda: pip no encuentra el SDK de Anthropic. Fijate con `python3 --version`. Si te da 3.9, instalá uno nuevo con `brew install python@3.12` y usá `python3.12` para crear el entorno.

```bash
git clone https://github.com/ignacioirigoitia/alucina-o-no
cd alucina-o-no
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

ant auth login            # o: export ANTHROPIC_API_KEY=...

python -m alucina "¿Cuál es el tope para calcular la indemnización por despido?"
python -m alucina         # modo interactivo
```

Por default usa **Claude Haiku 5.5**, el modelo más barato. Para usar otro: `ALUCINA_MODELO=claude-opus-5-5 python -m alucina "..."`.

La primera vez baja dos modelos chicos de búsqueda (cerca de 1 GB entre los dos) y calcula los embeddings de la ley. Después queda todo en caché.

## Cómo funciona

```
pregunta ─┬─> BM25 (palabras clave) ──┐
          │                           ├─> fusión RRF ─> reranker ─> top 5 artículos ─> Claude ─> respuesta + citas ─> verificación
          └─> embeddings (significado) ┘
```

**1. Chunking por artículo** ([`alucina/documento.py`](alucina/documento.py)). Lo más común es cortar el texto cada 500 caracteres. En una ley eso parte artículos por la mitad. Acá la unidad es el artículo, que es la unidad de sentido que ya trae el documento. Hay un detalle: la reforma dice cosas como *"Sustitúyese el artículo 245 de la Ley de Contrato de Trabajo por el siguiente: Artículo 245: ..."*, o sea, artículos adentro de artículos. El parser distingue `Artículo 51.-` (de esta ley) de `Artículo 245:` (texto que esta ley mete en la LCT) y guarda qué artículo de qué ley modifica cada uno, para citarlo bien.

**2. Búsqueda híbrida** ([`alucina/buscador.py`](alucina/buscador.py)). BM25 es bueno para coincidencias exactas ("FAL", "artículo 245", "RIMI"). Los embeddings son buenos para paráfrasis ("me echaron" ≈ "despido"). Cada uno falla donde el otro acierta, así que se combinan con *Reciprocal Rank Fusion*, que usa sólo las posiciones y no necesita normalizar puntajes.

**3. Reranking.** Un *cross-encoder* lee la pregunta y cada artículo candidato *juntos* y los vuelve a ordenar. Es más preciso que los dos anteriores, pero más lento, así que sólo corre sobre los 30 mejores.

**4. Respuesta con citas verificables** ([`alucina/respuestas.py`](alucina/respuestas.py)). Claude responde en JSON estructurado: si encontró la respuesta, el texto y las citas textuales. Después **el código verifica** que cada cita exista literalmente en el artículo. Si el modelo inventa una cita, se marca en rojo. No hace falta confiar en el modelo.

**5. Comparación justa.** A los dos modos se les dice lo mismo: "si no sabés, decilo". La única diferencia es si leen la ley o no.

## El eval

Una demo con una pregunta elegida a mano no prueba nada. [`eval/preguntas.json`](eval/preguntas.json) tiene 20 preguntas con su respuesta esperada y el artículo que la contiene:

- 14 que **sí** se responden con la ley (indemnización, vacaciones, preaviso, FAL, repartidores de apps, servicios esenciales...)
- 6 que **no** (licencia por paternidad, teletrabajo, monto del salario mínimo...). Son trampas: la respuesta correcta es "no está".

```bash
python eval/correr_eval.py --solo-busqueda   # gratis: mide sólo si el buscador encuentra el artículo correcto
python eval/correr_eval.py                   # completo con Haiku: 80 llamadas, menos de 5 centavos de dólar
python eval/correr_eval.py --modelo claude-opus-5-5   # como se midieron los resultados de arriba
```

Mide dos cosas:

- **Búsqueda**: recall@1 y recall@5 (¿el artículo correcto está entre los que se le pasan a Claude?), comparando BM25 solo, embeddings solos, híbrido e híbrido + reranker. Así se ve cuánto aporta cada pieza.
- **Respuestas**: un juez (otra llamada a Claude, con la respuesta esperada a la vista) clasifica cada respuesta como *correcta*, *abstención* ("no sé") o *alucinación* (dato falso, o dato inventado para una pregunta que la ley no responde).

El juez también es un modelo y puede equivocarse. Por eso el reporte guarda cada respuesta completa en `eval/resultados.md` para revisarlas a mano.

## Estructura

```
alucina/
  documento.py    parsea la ley y la parte en artículos
  buscador.py     BM25 + embeddings + RRF + reranker
  respuestas.py   Claude sin RAG / con RAG + verificación de citas
  __main__.py     la demo lado a lado
eval/
  preguntas.json  20 preguntas con respuesta esperada
  correr_eval.py  mide alucinaciones y calidad de búsqueda
data/
  ley-27802.md    el texto de la ley (ver data/FUENTE.md)
tests/            corren sin API key: pytest
```

## Configuración

| Variable | Default | Para qué |
|---|---|---|
| `ALUCINA_MODELO` | `claude-haiku-5-5` | Modelo que responde (y juzga, salvo `--juez`) |
| `ALUCINA_EFFORT` | `medium` | Cuánto piensa el modelo (`low` a `max`) |
| `ALUCINA_EMBEDDINGS` | `intfloat/multilingual-e5-small` | Modelo de embeddings (local) |
| `ALUCINA_RERANKER` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Reranker multilingüe (local) |

Los embeddings y el reranker corren en tu máquina, así que la única API key que hace falta es la de Claude.

## Costos

Los embeddings y el reranker corren en tu máquina y no cuestan nada. Lo único que se paga es Claude. Haiku 5.5 sale USD 0,10 por millón de tokens de entrada y USD 0,50 por millón de salida. Una comparación lado a lado manda unos 5.000 tokens (los artículos encontrados + la pregunta), así que:

| | Haiku 5.5 (default) | Opus 5.5 |
|---|---|---|
| Una pregunta en la demo (sin RAG + con RAG) | ~USD 0,001 | ~USD 0,04 |
| Eval completo (20 preguntas × 4 llamadas) | menos de USD 0,05 | ~USD 1,50 |

Son estimaciones: el costo real depende de cuánto piense el modelo en cada respuesta. La key se saca en [console.anthropic.com](https://console.anthropic.com/settings/keys) y se paga por uso, aparte de cualquier suscripción a Claude.

## Aviso

Es una demo técnica, no asesoramiento legal. El documento es el texto de la Ley 27.802 tal como se publicó, no el texto consolidado de la Ley de Contrato de Trabajo.

Texto de la ley: SAIJ / InfoLEG, CC BY 4.0 (ver [`data/FUENTE.md`](data/FUENTE.md)). Código: MIT.
