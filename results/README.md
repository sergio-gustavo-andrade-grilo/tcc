# Registros Experimentais (`results/`)

Esta pasta reúne os logs JSONL e artefatos de saída gerados por `scripts/run_evaluation.py` e `scripts/summarize.py` ao longo das etapas de desenvolvimento e avaliação experimental.

## Arquivos e versões

| Arquivo(s) | Etapa | Escopo e observações |
| --- | --- | --- |
| `eval_runs.v1.jsonl` (e `eval_runs.jsonl`, `runs.jsonl`) | **Piloto inicial** | Primeira bateria completa sobre os 16 cenários `base` (5 repetições x 2 braços = 160 execuções). `runs.jsonl` contém 5 testes iniciais avulsos do loop do agente. |
| `eval_runs.v2.jsonl`, `eval_runs.v2_clean.jsonl`, `eval_runs.v2_patch1.jsonl`, `eval_runs.v2_patch2.jsonl` (e `eval_runs_clean_agent.jsonl`, `eval_runs_v2_merged.jsonl`) | **Iterações intermediárias** | Ciclos de depuração e refinamento sobre os 16 cenários `base`, incluindo limpezas de logs e re-execuções parciais (*patches*) apenas do braço `agent`. |
| `eval_runs.v3.jsonl` (com `summary_v3.txt` e `v3_run.log`) | **Pré-congelamento** | Bateria anterior ao congelamento de código com 21 cenários (`base` + `extended` + 4 `holdout`, 5 repetições x 2 braços = 210 execuções) e seu resumo consolidado em `summary_v3.txt`. |
| `eval_runs.v4.jsonl` (com `v4_run.log`) | **Validação intermediária (hotfix)** | Execução parcial de verificação durante os ajustes pós-congelamento (semântica de `allocatable`, `pending_min`, `thresholds_hash` e novos cenários `holdout`). |
| `eval_runs.v5.jsonl` | **Bateria final consolidada (artigo)** | Execução final consolidada após a refatoração completa sobre a suíte de 23 cenários (16 `base`, 1 `extended`, 6 `holdout`), utilizada como fonte oficial dos resultados reportados no artigo. |

## Reprodução e sumarização

Para gerar a sumarização de qualquer arquivo JSONL desta pasta:

```bash
uv run python scripts/summarize.py --input results/eval_runs.v5.jsonl
```
