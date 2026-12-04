# Diagnóstico Multi-Orquestrador com Agente LLM e Analisador Determinístico

Projeto de TCC para detecção e diagnóstico estruturado de anomalias de capacidade e provisionamento em clusters **Kubernetes (KWOK)** e **Slurm** a partir de métricas do **Prometheus**, comparando um **analisador determinístico** (baseline baseado em regras) e um **agente LLM** orientado a *tool-calling*.

---

## 1. Visão Geral da Arquitetura

O sistema separa a coleta de métricas nativas do raciocínio diagnóstico por meio de uma camada de abstração comum:

```text
Prometheus (Kubernetes/KWOK + Slurm)
        │
        ▼
  tcc.prometheus            (cliente HTTP /api/v1/query e /api/v1/query_range)
        │
        ▼
  tcc.adapters              (KubernetesAdapter + SlurmAdapter -> schema normalizado)
        │
        ├───────────────────────────────────────┐
        ▼                                       ▼
  tcc.baseline                            tcc.tools + tcc.agent
  (analisador determinístico)             (ferramentas JSON Schema / tool-calling + loop LLM)
        │                                       │
        └───────────────────┬───────────────────┘
                            ▼
                tcc.schema (DiagnosisReport / Finding)
```

### Componentes principais

- **Camada de abstração (`src/tcc/adapters.py`)**:
  - `discover_clusters()`: descobre automaticamente clusters ativos no Prometheus via séries `kube_node_info` (Kubernetes) e `slurm_node_cpus` (Slurm), rotulados por `cluster`.
  - `KubernetesAdapter` e `SlurmAdapter` (subclasses de `ClusterAdapter`): traduzem métricas nativas (PromQL) para um schema normalizado com `envelope()`, expondo `overview(window_s)` e `list_nodes(state, sort_by, limit, window_s)`, além de `data_quality.missing_series` e agregações temporais (`window_sustained`).
- **Schema normalizado e thresholds (`src/tcc/schema.py`)**:
  - Estados normalizados (`NodeState`, `WorkloadState`), classificações suportadas por orquestrador (`ORCHESTRATOR_DIAGNOSES`) e limiares compartilhados (`Thresholds` / `DEFAULT_THRESHOLDS`):
    - **Kubernetes**: `over_provisioned`, `under_provisioned`, `capacity_pressure`, `stranded_capacity`.
    - **Slurm**: `capacity_pressure`, `stranded_capacity`, `capacity_unavailable`.
  - Saída estruturada validada via Pydantic em `DiagnosisReport` e `Finding`.
- **Ferramentas de tool-calling (`src/tcc/tools.py`)**:
  - Define o conjunto de ferramentas em formato OpenAI function/tool-calling (`TOOLS`), compatível com exposição via MCP ou loop direto do agente:
    - `list_clusters`
    - `get_cluster_overview`
    - `list_nodes`
    - `submit_diagnosis` (valida o schema `DiagnosisReport` e restringe classificações às suportadas pelo orquestrador de cada cluster via `validate_diagnosis`).
- **Analisador determinístico (`src/tcc/baseline.py`)**:
  - Implementa `analyze_cluster()` e `run_deterministic()` diretamente sobre o schema retornado pelos adapters usando os mesmos `Thresholds` do agente, servindo como braço de comparação (*baseline*).
- **Agente LLM (`src/tcc/agent.py` + `src/tcc/llm.py`)**:
  - `LLMClient` conversa com qualquer endpoint compatível com OpenAI (`/chat/completions`) com *retry* e *backoff* exponencial.
  - `build_system_prompt()` injeta os `Thresholds` e as regras de diagnóstico no `SYSTEM_PROMPT`, e `run_agent()` executa o loop de chamadas de ferramentas até `submit_diagnosis`.
- **Rastreabilidade (`src/tcc/runlog.py`)**:
  - Registra cada execução em JSONL com hashes de reprodutibilidade (`prompt_hash`, `thresholds_hash`, `schema_hash`, `git_commit`, `git_dirty`, latência e contagem de tokens).

---

## 2. Pré-requisitos e Configuração de Ambiente

### Pré-requisitos

- Python `>= 3.14` e [`uv`](https://docs.astral.sh/uv/)
- Docker e Docker Compose (v2)
- `kwokctl` e `kubectl` (para simular clusters Kubernetes via KWOK)
- Acesso a uma API LLM compatível com o formato OpenAI (ex.: OpenRouter, Gemini OpenAI-compatible endpoint ou Ollama)

Instale as dependências do projeto com:

```bash
uv sync
```

### Variáveis de ambiente (`.env`)

Crie um arquivo `.env` na raiz do repositório (carregado automaticamente por `python-dotenv` em `src/tcc/llm.py` e `src/tcc/prometheus.py`):

```env
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sua-chave-aqui
LLM_MODEL=seu-modelo-aqui
PROMETHEUS_URL=http://localhost:9090
```

- `LLM_BASE_URL`: URL base da API compatível com OpenAI (padrão: `https://openrouter.ai/api/v1`).
- `LLM_API_KEY`: chave de autenticação Bearer (obrigatória ao executar o braço `agent`).
- `LLM_MODEL`: identificador do modelo (obrigatório ao executar o braço `agent`).
- `PROMETHEUS_URL`: URL do servidor Prometheus (padrão: `http://localhost:9090`).

---

## 3. Como Subir a Infraestrutura Local

O script [`infra/up.sh`](infra/up.sh) sobe o ambiente completo com **Slurm** (OpenMetrics na porta `6817`), **KWOK** (`kube-state-metrics` + `metrics-server`) e **Prometheus** (porta `9090`):

```bash
bash infra/up.sh
```

Também é possível subir apenas um dos ambientes:

```bash
bash infra/up.sh hpc   # apenas Slurm (infra/slurm/up.sh)
bash infra/up.sh k8s   # apenas KWOK + Prometheus (infra/kwok/create_cluster.sh)
```

> **Nota para a avaliação experimental**: os cenários em `scripts/run_evaluation.py` utilizam o cluster Kubernetes `tcc-a` (contexto `kwok-tcc-a`) e o cluster Slurm `hpc-1`. Caso deseje subir apenas `tcc-a` no KWOK antes da avaliação:
> ```bash
> bash infra/slurm/up.sh
> bash infra/kwok/create_cluster.sh tcc-a
> ```

Para encerrar a infraestrutura quando terminar:

```bash
bash infra/slurm/down.sh
bash infra/kwok/destroy_cluster.sh
```

---

## 4. Como Executar os Testes Unitários

A suíte de testes unitários usa mocks/fixtures e não requer o Prometheus ou uma chave LLM ativa:

```bash
uv run pytest -v
```

---

## 5. Como Reproduzir a Avaliação Experimental e Sumarizar Resultados

### Executar a bateria de avaliação

O script [`scripts/run_evaluation.py`](scripts/run_evaluation.py) reseta os clusters entre cenários, injeta as anomalias controladas, aguarda a estabilização da janela temporal e executa os braços selecionados (`deterministic` e/ou `agent`), gravando os resultados em JSONL:

```bash
PYTHONPATH=src uv run python scripts/run_evaluation.py --orchestrator all --arms deterministic agent --repeats 5 --out results/eval_runs.jsonl
```

Opções úteis:
- `--orchestrator {all,slurm,kubernetes,multi}`: filtra os cenários por orquestrador.
- `--arms {deterministic,agent}`: seleciona quais braços executar.
- `--only <scenario_id ...>`: executa apenas cenários específicos.
- `--repeats N`: número de repetições completas da suíte.
- `--out <caminho>`: arquivo JSONL de saída (padrão: `results/eval_runs.jsonl`).

### Sumarizar os resultados

O script [`scripts/summarize.py`](scripts/summarize.py) agrega métricas por braço, por categoria de cenário e por cenário individual (acurácia exata, precisão, recall, F1, taxa de falsos positivos, taxa de falhas, média/desvio/IC95% de latência e tokens):

```bash
uv run python scripts/summarize.py --input results/eval_runs.jsonl
```

Para filtrar um `run_id` específico:

```bash
uv run python scripts/summarize.py --input results/eval_runs.jsonl --run-id <RUN_ID>
```
