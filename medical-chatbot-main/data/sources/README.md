# Multi-Source Medical Knowledge Directory

Place approved clinical guideline files (`.pdf`, `.md`, `.txt`, `.html`) in the corresponding subdirectories before running the offline ingestion pipeline:

- `who/` — WHO Clinical Guidelines (`CC BY-NC-SA 3.0 IGO`)
- `icmr/` — ICMR Standard Treatment Workflows (`Open Government / Educational Reference`)
- `medlineplus/` — MedlinePlus Health Topics (`Public Domain (NLM/NIH)`)
- `pmc/` — PubMed Central Open Access Reviews (`CC BY 4.0`)

Then build the unified FAISS + BM25 + `index_manifest.json` index from `medical-chatbot-main/`:

```powershell
.venv\Scripts\python.exe ingestion\build_index.py
```
