RAPANUI INTELLIGENCE SYSTEM
==========================

API multiagente para consultas generales, preguntas sobre el catálogo y
cotizaciones con revisión humana. Usa FastAPI, LangGraph, Ollama y RAG
con Pinecone.


ARQUITECTURA
------------

    Cliente HTTP
        |
        v
    FastAPI (main.py)
        |
        v
    API de tareas (api/routes.py)
        |
        v
    Grafo LangGraph (agents/graph.py)
        |
        v
    Supervisor -- busca contexto comercial en Pinecone (tools/rag.py)
        |
        +-- consulta general o de catálogo --> Answer --> END
        |
        +-- cotización --> Budget --> Approval --> Finalizer --> END
                              |          |
                              |          +-- importe < $10.000: aprobación automática
                              |          +-- importe >= $10.000 o desconocido:
                              |              pausa para revisión humana
                              +-- genera una propuesta estructurada con Ollama

El estado compartido por los nodos está definido en agents/state.py. Las
tareas y los checkpoints de LangGraph se guardan en memoria del proceso.
La configuración se lee desde variables de entorno y .env.


ESTRUCTURA
----------

    main.py           Aplicación FastAPI y endpoint de salud
    api/routes.py     Endpoints y ciclo de vida de las tareas
    api/schemas.py    Modelos de entrada, salida y estados
    agents/graph.py   Nodos, enrutamiento y grafo multiagente
    agents/state.py   Estado del grafo
    tools/rag.py      Embeddings y búsqueda vectorial en Pinecone
    core/config.py    Configuración de la aplicación
    core/callbacks.py Callback de seguimiento de tokens
    tests/            Pruebas automatizadas
    requirements.txt  Dependencias de Python
    .env.example      Plantilla de configuración local


REQUISITOS
----------

- Windows y Python 3.12.
- Ollama instalado y en ejecución, con el modelo configurado descargado.
- Una cuenta, una clave y un índice de Pinecone para las consultas de
  catálogo y las cotizaciones.
- Las dependencias de requirements.txt.

El índice de Pinecone debe tener dimensión 768 para el modelo de
embeddings BAAI/bge-base-en-v1.5. Cada vector debe incluir el texto del
documento en el metadato "text".


INSTALACION Y CONFIGURACION
---------------------------

Desde PowerShell, en la carpeta del proyecto:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    Copy-Item .env.example .env

Edita .env y agrega tu clave de Pinecone. No compartas ni versionés el
archivo .env con credenciales reales. La plantilla .env.example no
contiene secretos y puede permanecer en el repositorio.

Descarga el modelo local predeterminado:

    ollama pull qwen2.5:3b

Ollama debe estar disponible normalmente en http://localhost:11434.
Las consultas generales usan Ollama; las consultas de catálogo y
cotizaciones también necesitan Pinecone.

Variables de entorno:

    OLLAMA_BASE_URL=http://localhost:11434
    OLLAMA_MODEL=qwen2.5:3b
    PINECONE_API_KEY=tu_clave_de_pinecone
    PINECONE_INDEX_NAME=rag-pinecone-768

LangSmith es opcional. Para habilitar trazas, configura LANGSMITH_TRACING
como true y completa LANGSMITH_API_KEY. LANGSMITH_ENDPOINT y
LANGSMITH_PROJECT tienen valores predeterminados en la plantilla.


EJECUCION
---------

Inicio rápido en Windows:

    run.bat

El script crea .venv si hace falta, instala los paquetes y ejecuta
Uvicorn en modo de recarga.

Inicio manual:

    python -m uvicorn main:app --reload

La API estará disponible en http://127.0.0.1:8000. La documentación
interactiva está en http://127.0.0.1:8000/docs y el estado del servicio
se consulta en GET /health.


ENDPOINTS
---------

Crear una tarea:

    POST /tasks
    Content-Type: application/json

    {
      "query": "¿Qué chocolates tienen?"
    }

La respuesta incluye un task_id. Consultar el estado y resultado:

    GET /tasks/{task_id}

Si requiere revisión, el estado será AWAITING_APPROVAL. Aprobar o
rechazar la cotización:

    POST /tasks/{task_id}/approve
    Content-Type: application/json

    {
      "approved": true,
      "feedback": "Aprobado"
    }

Para rechazarla, usar "approved": false. Las cotizaciones con importe
estimado de $10.000 o más requieren aprobación; si no se puede calcular
el importe con el catálogo, también se solicita revisión humana.


PRUEBAS
-------

    python -m unittest discover -s tests -v


LIMITACIONES
------------

- Las tareas y los checkpoints se guardan en memoria: se pierden al
  reiniciar el proceso y no se comparten entre instancias de la API.
- La API no incluye autenticación. No la expongas públicamente sin
  agregar controles de acceso.
- Las cotizaciones dependen de la información del índice y de la
  respuesta del modelo; verifica los importes antes de usarlos como
  precios definitivos.
