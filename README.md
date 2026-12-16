# Tech Challenge 4 — Observabilidade Contínua, Qualidade de Dados, Detecção de Drift e Governança (LGPD)

Camada de **Sustentação e Confiabilidade** em produção para um modelo de **Credit Scoring** de uma fintech, cobrindo contratos de dados (Data Contracts), detecção estatística de *Data Drift* e *Concept Drift*, observabilidade operacional de pipelines e conformidade com a LGPD (*Privacy by Design & by Default*).

---

## Estrutura do Projeto

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml                       # Pipeline de CI (Ruff + Pytest)
├── configs/
│   └── config.yaml                      # Configurações de paths, contratos, modelo, drift e observabilidade
├── data/
│   ├── production/                      # Lotes de produção (base, com drift, corrompido e predições)
│   ├── raw/                             # Dataset bruto consolidado (>= 5.000 amostras)
│   └── reference/                       # Dataset de Referência limpo usado no treino
├── docker/
│   ├── Dockerfile                       # Imagem do pipeline MLOps
│   ├── docker-compose.yml               # Orquestração local (Pipeline + MLflow + Prometheus)
│   └── prometheus.yml                   # Configuração de scrape de métricas
├── logs/                                # Logs JSON estruturados de execução do pipeline
├── models/                              # Artefatos do modelo baseline treinados (.joblib)
├── pipelines/
│   ├── run_all.py                       # Orquestrador completo (Etapas 1 -> 2 -> 3)
│   ├── stage1_validation_and_train.py   # Etapa 1: Data Contracts (Pandera) + Treino Baseline
│   ├── stage2_drift_detection.py        # Etapa 2: Simulação de Drift + Evidently AI (PSI / KS)
│   └── stage3_observability.py          # Etapa 3: Logs centralizados + MLflow + Prometheus + Dashboard
├── reports/                             # Relatórios HTML gerados (Evidently AI e Observabilidade)
├── src/
│   ├── contracts/
│   │   └── credit_schema.py             # Contrato de qualidade Pandera (>= 5 regras rígidas)
│   ├── data/
│   │   └── loader.py                    # Geração/carga, split Referência vs Produção e lote corrompido
│   ├── drift/
│   │   ├── detector.py                  # Testes estatísticos (PSI, Kolmogorov-Smirnov) + Evidently AI
│   │   └── simulator.py                 # Simulação controlada de Data Drift e Concept Drift
│   ├── models/
│   │   ├── predictor.py                 # Inferência em lote no dataset de produção
│   │   └── trainer.py                   # Pipeline Scikit-Learn + XGBClassifier
│   ├── monitoring/
│   │   └── observability.py             # Coletor Prometheus, logging MLflow e gerador de dashboard HTML
│   └── utils/
│       ├── config.py                    # Loader centralizado do configs/config.yaml
│       └── logger.py                    # Logger JSON estruturado
├── tests/
│   ├── integration/
│   │   └── test_pipeline.py             # Teste end-to-end das Etapas 1, 2 e 3
│   └── unit/
│       ├── test_contracts.py            # Testes unitários dos contratos Pandera
│       └── test_drift.py                # Testes unitários de simulação e detecção de drift
├── .env.example                         # Variáveis de ambiente de referência
├── .gitignore
├── Makefile                             # Atalhos de execução, lint e testes
├── poetry.lock                          # Lockfile reproduzível das dependências
└── pyproject.toml                       # Definição do projeto e dependências (Poetry / Python 3.12)
```

---

## Como Executar

### Pré-requisitos
- Python `3.12`
- [Poetry](https://python-poetry.org/) `>= 2.0`

### Instalação e Execução Local

```bash
# 1. Instalar dependências
poetry install

# 2. Executar todas as etapas (Etapa 1 -> Etapa 2 -> Etapa 3)
poetry run python -m pipelines.run_all

# Ou executar etapa por etapa:
make stage1
make stage2
make stage3

# 3. Abrir a interface do MLflow
make mlflow-ui

# 4. Rodar lint e testes automatizados
make lint
make test
```

### Execução com Docker (MLflow + Prometheus + Pipeline)

```bash
docker compose -f docker/docker-compose.yml up --build
```

---

## Arquitetura das Etapas Técnicas

### Etapa 1 — Validação de Dados e Contratos (`Pandera`) + Modelo Baseline
- **Separação Referência vs Produção**: o dataset (`>= 5.000` amostras) é particionado de forma explícita entre `data/reference/` (treino limpo) e `data/production/`.
- **Regras Rígidas de Qualidade** ([credit_schema.py](file:///home/daniel/git/Tech-challenge-4/src/contracts/credit_schema.py)):
  1. `customer_id`: não nulo e único (sem duplicatas).
  2. `age`: inteiro obrigatório com `idade > 18` e `<= 100`.
  3. `income`: numérico obrigatório (`nullable=False`) dentro de faixa válida (`[500.0, 500000.0]`).
  4. `employment_status`: restrito ao domínio permitido (`employed`, `self_employed`, `unemployed`, `retired`).
  5. `credit_utilization` e `payment_history_score`: faixas válidas (`[0, 1]` e `[0, 100]`).
- **Bloqueio de Ingestão**: um lote corrompido intencionalmente (`data/production/credit_corrupted.csv`) é submetido ao contrato e interceptado antes de chegar ao modelo (`DataContractViolationError`).
- **Modelo Baseline**: pipeline `Scikit-Learn` (`StandardScaler` + `OneHotEncoder`) com `XGBClassifier` treinado exclusivamente nos dados válidos de Referência.

### Etapa 2 — Simulação e Detecção de Drift (`Evidently AI`, `PSI` e `Kolmogorov-Smirnov`)
- **Simulação Temporal**: `src/drift/simulator.py` introduz *Data Drift* (redução da renda média por inflação/perda de poder de compra, aumento do desemprego e elevação da utilização de crédito) e *Concept Drift* (aumento da propensão de inadimplência mesmo para perfis intermediários).
- **Detecção Estatística**: comparação Referência vs Produção via **Evidently AI** (`DataDriftPreset`) e métricas explícitas por feature:
  - **PSI (*Population Stability Index*)**: alerta quando `PSI >= 0.20`.
  - **Teste Kolmogorov-Smirnov (KS)**: alerta para variáveis numéricas quando `p-value < 0.05`.
- **Entregáveis Gerados**: `reports/drift_report.html` (relatório interativo Evidently) e `reports/drift_summary.json`.

### Etapa 3 — Observabilidade de Pipelines e Modelos (`MLflow`, `Prometheus` e Logs JSON)
- **Logs Centralizados**: todas as etapas gravam eventos estruturados em `logs/pipeline.log` (formato JSON com timestamp UTC, nível, módulo e mensagem).
- **Rastreamento MLflow**: métricas do modelo baseline, taxa de drift, bloqueios de contrato e artefatos HTML/JSON são versionados no experimento `credit-scoring-observability`.
- **Métricas Operacionais Documentadas** (`prometheus-client`):

| Métrica | Tipo | Objetivo Operacional |
| :--- | :--- | :--- |
| `credit_pipeline_runs_total` | Counter | Status (`SUCCESS`/`FAILED`) por etapa do pipeline |
| `credit_pipeline_stage_duration_seconds` | Histogram | Latência de execução por etapa |
| `credit_records_processed_total` | Counter | Volume de registros processados por etapa |
| `credit_data_contract_failures_total` | Counter | Quantidade de anomalias interceptadas pelo Data Contract |
| `credit_drift_alerts_total` | Counter | Quantidade de alertas críticos de drift disparados |
| `credit_drifted_features_share` | Gauge | Proporção de features degradadas em produção (`0.0` a `1.0`) |

- **Entregável Visual**: dashboard consolidado em `reports/observability_summary.html` + experimento no MLflow UI.

---

## Etapa 4 — Governança, Privacidade (LGPD) e Análise Causal

### 1. Plano de Proteção de Dados (*Privacy by Design & by Default*)
- **Minimização e Pseudonimização de PII**: o pipeline de modelagem não coleta nem armazena Dados Pessoais Identificáveis diretos (nome, CPF, e-mail, telefone ou endereço). O único identificador presente nos datasets é `customer_id` (token pseudonimizado sem significado externo), impedindo a reidentificação direta do titular no ambiente de ML.
- **Segregação de Ambientes**: a chave de ligação entre `customer_id` e dados cadastrais permanece isolada em cofre corporativo separado, fora da camada analítica e dos artefatos de treinamento/monitoramento.
- **Prevenção de Vazamento em Logs**: o logger estruturado registra apenas contagens agregadas, métricas estatísticas e tipos de violação de schema, nunca expondo valores sensíveis de clientes individuais.

### 2. Base Legal (LGPD — Lei nº 13.709/2018)
- **Proteção ao Crédito (Art. 7º, inciso X)** e **Execução de Contrato / Procedimentos Preliminares (Art. 7º, inciso V)**: fundamentam o tratamento de dados estritamente necessários à análise de risco e concessão de crédito.
- **Direito à Revisão de Decisões Automatizadas (Art. 20)**: o registro de predições (`predicted_probability`), versões de modelo no MLflow e contratos de qualidade garante auditabilidade e rastreabilidade caso o titular solicite explicação ou revisão humana da decisão de crédito.
- **Mitigação de Vieses**: exclusão de atributos protegidos (gênero, raça, religião, CEP granular) e monitoramento contínuo de *drift* por variável para evitar discriminação indireta decorrente de mudanças econômicas.

### 3. Plano de Retenção e Descarte
| Ativo | Prazo de Retenção | Justificativa / Destinação |
| :--- | :--- | :--- |
| Dados de Referência / Treino (pseudonimizados) | 24 meses | Reprodutibilidade de auditorias e comparação histórica de drift; expurgo ou anonimização irreversível após o prazo. |
| Lotes de Produção e Predições | 12 meses | Análise de performance pós-concessão e investigação de degradação; anonimização após fechamento da safra. |
| Lotes Rejeitados pelo Data Contract | 30 dias | Apenas para depuração de falhas na origem de ingestão; descarte automático após correção. |
| Logs Operacionais e Métricas Agregadas | 5 anos | Auditoria de segurança, compliance regulatório e rastreabilidade operacional (sem PII). |

### 4. Análise Causal da Degradação Silenciosa e Prescrição
- **Causa Raiz**: alterações macroeconômicas (inflação persistente e aumento do desemprego) comprimem a renda real (`income`), elevam a proporção de solicitantes desempregados (`employment_status = unemployed`) e pressionam a utilização de limite (`credit_utilization`). Além do deslocamento das covariáveis (*Data Drift*), o poder preditivo dos pesos antigos muda sob estresse financeiro (*Concept Drift*), gerando falsos negativos na aprovação de crédito.
- **Plano de Ação Prescritivo**:
  1. **Interceptação Preventiva**: manter o Data Contract em modo estrito bloqueando dados malformados antes da inferência.
  2. **Gatilho de Retreino**: disparar retreino automatizado e recalibração de limiares quando `drifted_features_share >= 30%` ou `PSI >= 0.20` em variáveis críticas (`income`, `credit_utilization`, `employment_status`).
  3. **Monitoramento Contínuo**: acompanhar alertas no dashboard de observabilidade e Prometheus com revisão periódica pela equipe de Risco e Governança.

---

## Vídeo de Apresentação (Método STAR — ≤ 5 min)

- **Link do Vídeo**: `[Adicionar link do vídeo após gravação]`
- **Roteiro Resumido**:
  - **Situation**: degradação silenciosa de modelo de Credit Scoring em produção após mudanças econômicas.
  - **Task**: construir camada de confiabilidade com Data Contracts, detecção estatística de drift, observabilidade e governança LGPD.
  - **Action**: pipeline automatizado com `Pandera`, `XGBoost`, `Evidently AI` (PSI/KS), `MLflow` e `Prometheus`.
  - **Result**: bloqueio comprovado de lote corrompido, identificação clara das features degradadas no relatório HTML e plano de governança/ação causal.
