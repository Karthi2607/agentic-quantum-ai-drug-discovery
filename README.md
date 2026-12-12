# Agentic Quantum-AI Framework for Autonomous Drug Discovery and Molecular Optimization

**Final-year Computer Science and Engineering capstone · Research-stage software · Full-stack AI platform**

A containerized research platform that coordinates AI agents, molecular generation and screening, graph neural networks, hybrid quantum-classical optimization and protein–ligand docking to support early-stage drug discovery.

The project addresses a software engineering challenge: integrating heterogeneous scientific tools, external data sources, asynchronous compute workloads and reproducible experiments into a unified application with a web interface.

> **Portfolio scope:** This repository is a source-code snapshot of an ongoing academic project. Trained model checkpoints, generated docking files, raw datasets, private configuration and unpublished research materials are not distributed here. A fresh-clone end-to-end run has not yet been validated. The platform is for computational research, not clinical or prescribing use.

## Project highlights

- **Full-stack architecture:** React and Vite frontend, FastAPI backend, REST APIs and WebSocket communication.
- **Agentic orchestration:** Eight logical stages coordinate research, screening, optimization, docking and reporting.
- **Scientific computing:** RDKit, graph neural networks and AutoDock Vina support computational molecular evaluation.
- **Hybrid quantum-classical computing:** Qiskit-based VQE and QAOA modules explore optimization on simulators.
- **Backend engineering:** Redis-backed Arq workers, caching, PostgreSQL persistence and Neo4j knowledge graph integration.
- **Security and reliability:** JWT authentication, role-based access, session handling, rate limiting, health probes and configuration validation.
- **DevOps and research tooling:** Docker Compose, MLflow, Prometheus, Grafana, automated tests and reproducibility utilities.

## System architecture

```mermaid
flowchart TB
    U[Researcher] --> UI[React dashboard]
    UI <-->|REST and WebSocket| API[FastAPI backend]
    API --> PG[(PostgreSQL)]
    API --> R[(Redis queue and cache)]
    R --> W[Arq background worker]
    W --> P[Eight-stage agent pipeline]
    P --> KG[(Neo4j knowledge graph)]
    P --> V[FAISS retrieval layer]
    P --> ML[ML and molecular screening]
    P --> Q[Quantum simulator]
    P --> D[AutoDock Vina]
    API --> E[Experiment tracking / MLflow]
    API --> M[Prometheus / Grafana monitoring]
```

*Conceptual architecture based on the project documentation and service configuration. The nine Compose services are frontend, backend, worker, PostgreSQL, Redis, Neo4j, MLflow, Prometheus and Grafana.*

## Eight-agent workflow

```mermaid
flowchart TD
    A[1. Planner] --> B[2. Research]
    B --> C[3. Knowledge graph]
    C --> D[4. Screening]
    D --> E[5. Optimization]
    E --> F[6. Quantum]
    F --> G[7. Docking]
    G --> H[8. Report]
```

| Stage | Responsibility | Main technologies / methods |
| --- | --- | --- |
| Planner | Interpret the research objective and coordinate the workflow | Claude API, agent orchestration |
| Research | Retrieve literature and relevant scientific context | PubMed, RAG, FAISS |
| Knowledge graph | Organize target and compound relationships | Neo4j, graph analytics |
| Screening | Evaluate molecular properties and toxicity endpoints | RDKit, PyTorch GNNs, ensemble scoring |
| Optimization | Explore and refine molecular candidates | Generative design and classical optimization modules |
| Quantum | Explore candidate selection and descriptor-based optimization | Qiskit VQE and QAOA, simulator |
| Docking | Estimate protein–ligand binding using prepared structures | AutoDock Vina, protein and ligand preparation |
| Report | Summarize ranked candidates and research outputs | Reporting and explainability modules |

The stages describe the intended orchestration; availability and execution depend on configuration, model assets, target preparation and external services. Not every optional method described in the original design has been independently validated in this snapshot.

## Selected development results

The following values were reported in local development and validation runs. The underlying model checkpoints and complete experimental evidence are not included in this source-only snapshot; the results have not been independently reproduced from this repository.

| Experiment | Metric | Reported result |
| --- | --- | ---: |
| ESOL solubility prediction | Validation MAE (log-solubility scale) | 0.3466 |
| ESOL solubility prediction | Validation RMSE | 0.4738 |
| Tox21 toxicity prediction | Macro ROC-AUC | 0.7772 |
| Tox21 toxicity prediction | Macro average precision | 0.3525 |
| Tox21 toxicity prediction | Macro Brier score | 0.07645 |
| Tox21 screening | Prediction endpoints | 12 |
| 5KIR / RCX docking test | Best AutoDock Vina score | -10.176 kcal/mol |

The development project has also explored EGFR and COX-2 target workflows (including PDB structures 1M17 and 5KIR). The original NSCLC/EGFR/ALK design scope should not be interpreted as validated support for every target or a simultaneous multi-target optimization claim.

**Interpretation:** Model evaluation metrics characterize predictive performance on the reported validation data. Docking scores are computational estimates, not measured binding free energies or experimental evidence of therapeutic activity. Simulator-based quantum experiments do not establish quantum advantage.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Languages | Python, JavaScript |
| Frontend | React, Vite, Tailwind CSS |
| API | FastAPI, Pydantic, SQLAlchemy |
| Agentic AI | LangGraph, LangChain, Claude API |
| Machine learning | PyTorch, PyTorch Geometric, GNNs |
| Chemistry | RDKit, AutoDock Vina, protein and ligand preparation |
| Quantum computing | Qiskit, Aer simulator, VQE, QAOA |
| Retrieval | FAISS, PubMed and scientific data clients |
| Storage | PostgreSQL, Neo4j, Redis |
| Background processing | Arq |
| Experiment tracking | MLflow |
| Observability | Prometheus, Grafana |
| Testing and deployment | pytest, Docker Compose |

## Repository structure

```text
agentic-quantum-ai-drug-discovery/
├── backend/
│   ├── agents/              # Agent orchestration
│   ├── api/                 # FastAPI endpoints
│   ├── auth/                # Authentication and access control
│   ├── cache/               # Redis integration
│   ├── data_ingestion/      # Scientific data clients
│   ├── data_storage/        # Database integration
│   ├── docking/             # Molecular docking
│   ├── knowledge_graph/     # Graph-based research context
│   ├── ml_core/             # Prediction and optimization
│   ├── models/              # Model implementations
│   ├── quantum/             # Quantum-classical methods
│   ├── rag/                 # Retrieval-augmented research
│   ├── reproducibility/    # Experiment reproducibility
│   ├── research/           # Research evaluation tools
│   ├── tests/              # Backend tests
│   ├── vector_store/       # Vector storage implementation
│   ├── workers/            # Background processing
│   ├── xai/                # Explainability and reporting
│   ├── config.py
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/               # React application
├── monitoring/             # Observability configuration
├── scripts/                # Development and research utilities
├── tests/                  # Project-level tests
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

## Local configuration and execution

These instructions describe the development setup. They are not a guarantee that the source-only snapshot can execute a complete scientific workflow without additional assets.

### Prerequisites

- Docker Desktop or Docker Engine with a Compose version supporting `gpus: all`.
- NVIDIA-compatible GPU access for the current backend and worker configuration. A CPU-only path has not been verified.
- Python and Node.js for development outside containers; consult the included dependency files for exact requirements.
- Authorized access to required external data services and an AI provider key where applicable.
- Compatible trained checkpoints, target structures, target configuration/registry assets and scientific data for the selected workflow. The exact fresh-clone asset provisioning process remains to be validated.

### 1. Configure a local environment

From the repository root in PowerShell:

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally and set unique, strong values for `JWT_SECRET`, `POSTGRES_PASSWORD`, `NEO4J_PASSWORD` and `GRAFANA_PASSWORD`. Generate a JWT secret locally with:

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

Use separate randomly generated passwords for the other services. Enter an authorized `ANTHROPIC_API_KEY` if required by the selected workflow. Keep `DEBUG=false` and `DEMO_MODE=false`. Never commit `.env` or paste credentials into issue reports.

### 2. Validate configuration

```powershell
docker compose config --quiet
docker compose config --services
```

These commands validate Compose configuration, not application startup. Avoid printing expanded configuration into public logs because it may contain secrets.

### 3. Start only in an isolated development environment

The Compose configuration uses fixed container names and host ports. Do not start it alongside another copy of this project; doing so can create container-name and port conflicts. Use a separate machine or first arrange a deliberate isolation plan. Do not stop an active research run merely to test this snapshot.

Once credentials, assets, GPU access and isolation are ready, the intended startup procedure is:

```powershell
docker compose up -d --build
docker compose ps
```

The original development documentation also provides database initialization and demo-data utilities. Review `Makefile` and `scripts/init_db.py` before using them on a new database. Do not seed default accounts or attach an existing research database to an unvalidated deployment.

### 4. Local service endpoints

| Service | Default local endpoint |
| --- | --- |
| Frontend | http://localhost:3000 |
| FastAPI / OpenAPI | http://localhost:8000/docs |
| API liveness | http://localhost:8000/health/live |
| Neo4j browser | http://localhost:7474 |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3001 |
| Prometheus | http://localhost:9090 |

The application is not configured as an internet-facing production service. Public hosting requires a separate security review, network isolation, access controls and TLS.

## API and security

The existing application documentation describes JWT authentication, refresh tokens, role-based access control and authenticated pipeline execution. Use the running FastAPI OpenAPI documentation to verify exact request schemas and current routes before integration.

| Documented route | Purpose |
| --- | --- |
| `POST /auth/register` | Register an account |
| `POST /auth/login` | Authenticate |
| `POST /api/v1/pipeline/start` | Submit a research run |
| `GET /api/v1/pipeline/{run_id}` | Inspect run status |
| `GET /health/live` | Liveness probe |
| `GET /health/ready` | Readiness probe |

WebSocket and report-download interfaces are also part of the application design. Verify their current authorization and ticket requirements in the source rather than assuming the older documentation's routes are unchanged.

Development security work includes session renewal, role checks, rate limiting and admission/concurrency safeguards. A preliminary Gitleaks scan of the prepared source snapshot reported no detected leaks. This is not a comprehensive security certification; manual review and a final scan of the exact committed content are still required.

## Testing and reproducibility

The repository includes automated tests and utilities for research evaluation, experiment tracking and reproducibility. The original project documentation describes uncertainty estimation, ablation studies and statistical analysis modules; the presence of these modules does not by itself establish that every planned study is complete.

Once development dependencies and relevant assets are available, review `pytest.ini`, `requirements-dev.txt`, `Makefile` and the test suites to choose the appropriate unit and integration tests. Some tests may require live services, credentials or scientific assets. Fresh-clone test execution remains pending.

## Limitations and future work

- The public-source snapshot excludes trained models, runtime stores and generated experiments. Some required assets may need separate approved distribution or regeneration instructions.
- Real Vina docking requires prepared receptors, ligands and suitable search grids. Simulated or fallback outputs must not be reported as real docking results.
- Quantum methods use simulators; hardware validation and benchmarking against strong classical baselines remain future evaluation work.
- Predicted toxicity and solubility are model estimates, not clinical safety evidence.
- Wider target coverage, prospective experimental validation and reproducible asset provisioning remain development priorities.

## Academic context and contributions

Developed as a final-year Computer Science and Engineering group capstone at Sathyabama Institute of Science and Technology. The repository represents a team project; individual ownership and contributions should be documented with the contributors' approval before public release.

## License and third-party materials

No open-source license is asserted by this README. Confirm the rights to publish the group project and select an appropriate license with the team and academic guide before public release. Third-party libraries, data and pretrained models retain their own terms; inclusion in the technology stack does not grant redistribution rights.
